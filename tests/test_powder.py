"""Regression cases for calibrated diffraction measurements."""

# ruff: noqa: PLR2004
import numpy as np

from nomad_tem_crystallography.dashboards.hello import _analyze
from nomad_tem_crystallography.dashboards.powder import powder_profile


def test_anisotropic_rings():
    y, x = np.ogrid[:512, :512]
    center = (242.3, 251.6)
    q = np.hypot((x - center[0]) * .002, (y - center[1]) * .0025)
    image = np.random.default_rng(42).normal(10, 2, q.shape) + 100 * np.exp(-10 * q)
    for radius in (.18, .32):
        image += 40 * np.exp(-.5 * ((q - radius) / .006)**2)
    result = powder_profile(image, center, (.002, .0025), 5)
    np.testing.assert_allclose([r['q'] for r in result['rings']], [.18, .32], atol=.0002)
    for ring in result['rings']:
        assert abs(ring['fwhm'] - 2.35482 * .006) < .001


def test_unpaired_is_optional():
    y, x = np.ogrid[:256, :256]
    image = 100 * np.exp(-((x - 55)**2 + (y - 90)**2) / 7)
    for flag in (False, True):
        result = _analyze(image, 'DP', .01, .01, 5, cx=127, cy=127, unpaired=flag)
        assert result['unpaired_count'] == 1
        assert len(result['peaks']) == int(flag)
