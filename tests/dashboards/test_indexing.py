"""Exercise the dashboard adapter with real Crystal Resolver detection and indexing."""

# ruff: noqa: PLR2004

import numpy as np
from fastapi.testclient import TestClient
from pymatgen.core import Lattice, Structure

from nomad_tem_crystallography.dashboards.hello import (
    _analyze,
    hello_dashboard_entry_point,
)
from nomad_tem_crystallography.dashboards.indexing import IndexInput, index_selected


def _index_payload():
    y, x = np.mgrid[:256, :256]
    image = (
        np.cos(2 * np.pi * 16 * x / 256)
        + np.cos(2 * np.pi * 16 * y / 256)
        + 0.8 * np.cos(2 * np.pi * 16 * (x + y) / 256)
        + 0.6 * np.cos(2 * np.pi * 32 * x / 256)
    )
    result = _analyze(image, 'TEM', 0.25, 0.25, 5)
    peaks = [
        dict(p, index=i)
        for i, p in enumerate(result['peaks'])
        if p['relative'] >= 0.05
    ]
    cif = Structure(Lattice.cubic(4), ['Si'], [[0, 0, 0]]).to(fmt='cif')
    return {
        'peaks': peaks,
        'cifs': [{'name': 'cubic.cif', 'text': cif}],
        'kind': result['kind'],
        'center': result['center'],
        'center_source': result['center_source'],
        'pixel_size': result['pixel_size'],
    }


def test_fft_to_zone_axis():
    payload = _index_payload()
    assert len(payload['peaks']) == 8
    indexed = index_selected(IndexInput.model_validate(payload))
    assert indexed['reflection_group_count'] == 4
    assert indexed['solutions']
    best = indexed['solutions'][0]
    assert sorted(abs(v) for v in best['zone_axis']) == [0, 0, 1]
    assert best['support_groups'] == 4
    assert best['rms_q_error'] < 0.002
    assert best['phase_label'] == 'cubic.cif'
    assert indexed['unassigned_peak_indices'] == []
    ids = {p['index'] for p in payload['peaks']}
    assert {i for m in best['matches'] for i in m['peak_indices']} == ids


def test_index_filtered_friedel_partners_and_multiple_cifs():
    payload = _index_payload()
    removed = payload['peaks'].pop()
    payload['cifs'].append({
        'name': 'second.cif',
        'text': Structure(Lattice.cubic(5.3), ['Si'], [[0, 0, 0]]).to(fmt='cif'),
    })
    indexed = index_selected(IndexInput.model_validate(payload))
    assert len(indexed['structures']) == 2
    assert indexed['reflection_group_count'] == 4
    assert indexed['solutions'][0]['phase_label'] == 'cubic.cif'
    for hypothesis in indexed['hypotheses']:
        assert all(removed['index'] not in m['peak_indices'] for m in hypothesis['matches'])


def test_index_endpoint():
    app = hello_dashboard_entry_point.load()
    app.dependency_overrides[app.state.login_dependency] = lambda: None
    with TestClient(app) as client:
        payload = _index_payload()
        response = client.post('/index', json=payload)
        assert response.status_code == 200, response.text
        assert response.json()['solutions'][0]['support_groups'] == 4
        payload['cifs'][0]['text'] = 'not a CIF'
        response = client.post('/index', json=payload)
        assert response.status_code == 400
        assert 'cubic.cif' in response.json()['detail']
