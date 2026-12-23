"""Ring indexing adapter: manual CIF matching and automatic element search."""

# ruff: noqa: PLR2004

import pytest
from fastapi.testclient import TestClient
from pymatgen.core import Lattice, Structure

from nomad_tem_crystallography.dashboards import indexing as indexing_mod
from nomad_tem_crystallography.dashboards.hello import hello_dashboard_entry_point
from nomad_tem_crystallography.dashboards.indexing import RingIndexInput, index_rings


def _si():
    return Structure(Lattice.cubic(5.43), ['Si', 'Si'], [[0, 0, 0], [0.25, 0.25, 0.25]])


def _rings_for(structure, q_max=3.0):
    from crystal_resolver.tools import predict_reflections

    return [
        {'index': i, 'q': float(r.q), 'amplitude': float(r.intensity), 'fwhm': 0.02, 'rms': 0.0}
        for i, r in enumerate(predict_reflections(structure, q_max))
    ]


def _payload(cifs=None, elements=None):
    structure = _si()
    return {
        'rings': _rings_for(structure),
        'cifs': cifs if cifs is not None else [{'name': 'si.cif', 'text': structure.to(fmt='cif')}],
        'elements': elements or [],
        'center': [128.0, 128.0],
        'center_source': 'test',
        'pixel_size': [0.02, 0.02],
        'q_step': 0.02,
    }


def test_ring_indexing_with_cif():
    payload = _payload()
    out = index_rings(RingIndexInput.model_validate(payload))
    assert out['mode'] == 'cifs'
    assert out['structures'][0]['name'] == 'si.cif'
    assert out['solutions']
    best = out['solutions'][0]
    assert best['phase_label'] == 'si.cif'
    assert best['matches']
    assert all(m['hkls'] for m in best['matches'])
    assert all('ring_index' in m for m in best['matches'])
    assert out['unassigned_ring_indices'] == []


def test_ring_indexing_requires_a_phase_source():
    payload = _payload(cifs=[], elements=[])
    with pytest.raises(ValueError, match='CIFs or a list of elements'):
        index_rings(RingIndexInput.model_validate(payload))


def test_ring_indexing_rejects_bad_element():
    payload = _payload(cifs=[], elements=['Xx'])
    with pytest.raises(ValueError, match='Unknown element symbol'):
        index_rings(RingIndexInput.model_validate(payload))


def test_ring_indexing_auto_elements(monkeypatch):
    structure = _si()
    monkeypatch.setattr(indexing_mod, '_auto_phases', lambda elements, limit: (
        'elements HAS ALL "Si" AND nelements = 1',
        [{'label': 'cod:1000000', 'formula': 'Si', 'structure': structure,
          'provider': 'cod', 'structure_id': '1000000'}],
        [], {'https://example.org': 'timeout'}, ['fallback used'],
    ))
    payload = _payload(cifs=[], elements=['Si'])
    out = index_rings(RingIndexInput.model_validate(payload))
    assert out['mode'] == 'elements'
    assert out['filter'].startswith('elements HAS ALL')
    assert out['provider_errors'] == {'https://example.org': 'timeout'}
    assert out['structures'][0]['source'] == 'database'
    assert out['solutions'][0]['phase_label'] == 'cod:1000000'
    assert out['unassigned_ring_indices'] == []


def test_index_rings_endpoint():
    app = hello_dashboard_entry_point.load()
    app.dependency_overrides[app.state.login_dependency] = lambda: None
    with TestClient(app) as client:
        response = client.post('/index_rings', json=_payload())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['solutions'][0]['phase_label'] == 'si.cif'
        response = client.post('/index_rings', json=_payload(cifs=[], elements=[]))
        assert response.status_code == 400
        assert 'CIFs or a list of elements' in response.json()['detail']
        bad = _payload()
        bad['rings'] = bad['rings'][:1]
        response = client.post('/index_rings', json=bad)
        assert response.status_code == 422
