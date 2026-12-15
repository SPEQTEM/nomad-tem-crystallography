"""Exercise NXdata calibration with converter-style axis indices."""

# ruff: noqa: PLR2004

import io

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nomad_tem_crystallography.dashboards.hello import (
    _analyze_nexus,
    _demo,
    _list_datasets,
    _preview_nexus,
    hello_dashboard_entry_point,
)

SIGNAL = '/entry1/measurement/event1/image1/image_2d/real'


def nexus_image(*, kind='TEM', descending=False, bad_units=False, irregular=False):
    buffer = io.BytesIO()
    with h5py.File(buffer, 'w') as f:
        entry = f.create_group('entry1')
        entry.attrs['NX_class'] = 'NXentry'
        entry.create_dataset('definition', data='NXem')
        g = f.create_group(SIGNAL.rsplit('/', 1)[0])
        g.attrs['NX_class'] = 'NXdata'
        g.attrs['signal'] = 'real'
        # Velox-style declaration: index attributes govern array dimensions.
        g.attrs['axes'] = ['axis_i', 'axis_j']
        g.attrs['axis_i_indices'] = np.uint32(1)
        g.attrs['axis_j_indices'] = np.uint32(0)
        g.create_dataset('real', data=_demo())
        g.create_dataset('auxiliary', data=_demo())
        x = np.arange(256, dtype=np.float64) * 0.02
        y = np.arange(256, dtype=np.float64) * 0.03
        units = 'nm'
        if kind == 'DP':
            x -= x.mean()
            y -= y.mean()
            units = '1 / nanometer'
        if descending:
            x = x[::-1].copy()
        if irregular:
            x[120] += 0.008
        a = g.create_dataset('axis_i', data=x.astype(np.float32))
        a.attrs['units'] = 'pixels' if bad_units else units
        g.create_dataset('axis_j', data=y.astype(np.float32)).attrs['units'] = units
    return buffer.getvalue()


def test_calibrated_signal_and_dimension_indices():
    entries = _list_datasets(nexus_image(descending=True))
    calibrated = [d for d in entries if 'calibration' in d]
    assert len(calibrated) == 1
    assert calibrated[0]['path'] == SIGNAL
    c = calibrated[0]['calibration']
    assert c['kind'] == 'TEM'
    np.testing.assert_allclose(c['pixel_size'], [0.2, 0.3], rtol=1e-5)
    assert c['axis_sign'] == [-1, 1]
    assert c['axes'][0]['path'].endswith('/axis_i')
    assert c['axes'][1]['path'].endswith('/axis_j')


def test_reciprocal_units_and_center():
    c = next(d['calibration'] for d in _list_datasets(
        nexus_image(kind='DP', descending=True)
    ) if 'calibration' in d)
    assert c['kind'] == 'DP'
    np.testing.assert_allclose(c['pixel_size'], [0.002, 0.003], rtol=1e-5)
    np.testing.assert_allclose(c['center_xy'], [127.5, 127.5], atol=1e-4)


@pytest.mark.parametrize('kwargs', [{'bad_units': True}, {'irregular': True}])
def test_invalid_calibration_rejected(kwargs):
    payload = nexus_image(**kwargs)
    entry = next(d for d in _list_datasets(payload) if d['path'] == SIGNAL)
    assert 'calibration_error' in entry
    with pytest.raises(ValueError):
        _analyze_nexus(payload, SIGNAL, 5)


def test_automatic_calibration_and_provenance():
    payload = nexus_image()
    result = _analyze_nexus(payload, SIGNAL, 5)
    assert result['kind'] == 'TEM'
    assert len(result['source_sha256']) == 64
    assert result['calibration']['axes'][0]['units'] == 'nm'
    assert result['algorithm']['name'] == 'Crystal Resolver'
    peaks = [p for p in result['peaks'] if p['relative'] >= 1e-3]
    assert len(peaks) == 4
    expected = [(-0.3125, 0), (0.3125, 0), (0, -0.3125), (0, 0.3125)]
    for point in expected:
        assert min(np.linalg.norm(np.asarray(point) - [p['qx'], p['qy']]) for p in peaks) < 0.002


def test_automatic_endpoint():
    app = hello_dashboard_entry_point.load()
    app.dependency_overrides[app.state.login_dependency] = lambda: None
    with TestClient(app) as client:
        response = client.post('/analyze_nexus', params={'dataset': SIGNAL}, content=nexus_image())
        assert response.status_code == 200, response.text
        np.testing.assert_allclose(response.json()['pixel_size'], [0.2, 0.3], rtol=1e-5)
        response = client.post('/analyze_nexus', params={'dataset': SIGNAL}, content=nexus_image(bad_units=True))
        assert response.status_code == 400


def test_preview_independent_of_peak_detection():
    payload = nexus_image()
    preview = _preview_nexus(payload, SIGNAL)
    assert 'peaks' not in preview
    assert preview['shape'] == [256, 256]
    assert preview['image']['width'] == 256
    assert preview['reciprocal']['width'] == 256
    result = _analyze_nexus(payload, SIGNAL, 5)
    assert preview['image'] == result['image']
    assert preview['reciprocal'] == result['reciprocal']


def test_uncalibrated_signal_can_still_be_previewed():
    preview = _preview_nexus(nexus_image(bad_units=True), SIGNAL)
    assert preview['image']['width'] == 256
    assert preview['reciprocal'] is None


def test_preview_endpoints():
    app = hello_dashboard_entry_point.load()
    app.dependency_overrides[app.state.login_dependency] = lambda: None
    with TestClient(app) as client:
        response = client.post('/preview_nexus', params={'dataset': SIGNAL}, content=nexus_image())
        assert response.status_code == 200
        assert 'peaks' not in response.json()
        assert response.json()['reciprocal'] is not None
        response = client.post('/preview_demo')
        assert response.status_code == 200
        assert response.json()['image']['width'] == 256
