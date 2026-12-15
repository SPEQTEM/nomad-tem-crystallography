"""Tests for the first dashboard. Run in an environment with NOMAD and Crystal Resolver."""

# ruff: noqa: PLR2004

import io

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nomad_tem_crystallography.dashboards.hello import (
    _analyze,
    _demo,
    _list_datasets,
    _read_image,
    hello_dashboard_entry_point,
)


def nexus_bytes():
    buffer = io.BytesIO()
    with h5py.File(buffer, 'w') as f:
        f.create_dataset('entry/image', data=_demo())
        f.create_dataset('entry/axis', data=np.arange(256))
        f['external'] = h5py.ExternalLink('/no/such/file.h5', '/image')
    return buffer.getvalue()


def test_nexus_dataset_selection():
    data = nexus_bytes()
    assert _list_datasets(data) == [
        {'path': '/entry/image', 'shape': [256, 256], 'dtype': 'float64'}
    ]
    np.testing.assert_array_equal(_read_image(data, '/entry/image'), _demo())
    with pytest.raises(ValueError):
        _read_image(data, '/external')
    with pytest.raises(ValueError):
        _read_image(data, '/entry/axis')


def test_synthetic_peak_selection():
    result = _analyze(_demo(), 'TEM', 0.2, 0.2, 5)
    selected = [p for p in result['peaks'] if p['relative'] >= 1e-3]
    actual = sorted((p['qx'], p['qy']) for p in selected)
    expected = sorted([(-0.3125, 0), (0.3125, 0), (0, -0.46875), (0, 0.46875)])
    # Match each expected point independently; near-zero numerical noise can change sort order.
    assert len(actual) == 4
    for point in expected:
        assert min(np.linalg.norm(np.asarray(point) - q) for q in actual) < 0.002
    assert len(result['peaks']) >= len(selected)


def test_dp_requires_explicit_center():
    with pytest.raises(ValueError, match='diffraction center'):
        _analyze(_demo(), 'DP', 0.01, 0.01, 5)


def test_dashboard_routes():
    app = hello_dashboard_entry_point.load()
    # Isolate application behavior from NOMAD's external authentication service.
    app.dependency_overrides[app.state.login_dependency] = lambda: None
    with TestClient(app) as client:
        assert 'TEM crystallography' in client.get('/').text
        payload = nexus_bytes()
        assert client.post('/datasets', content=payload).status_code == 200
        r = client.post('/analyze', params={'dataset': '/entry/image', 'kind': 'TEM',
                                           'sx': 0.2, 'sy': 0.2}, content=payload)
        assert r.status_code == 200, r.text
        assert r.json()['shape'] == [256, 256]
        assert client.post('/datasets', content=b'invalid').status_code == 400
