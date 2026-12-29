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


def test_seeded_friedel_and_stop():
    from nomad_tem_crystallography.dashboards.centering import prepare_dp

    y, x = np.ogrid[:512, :512]
    cx, cy = 265.4, 249.3
    image = np.random.default_rng(42).normal(50, 1, (512, 512))
    for dx, dy in [(90, 10), (40, 65), (32, 110), (92, -72), (147, 42), (160, -120), (100, 0)]:
        for sign in (-1, 1):
            image += 400 * np.exp(-((x-cx-sign*dx)**2 + (y-cy-sign*dy)**2) / 14)
    image[(np.hypot(x-cx, y-cy) < 22) | ((x < cx) & (abs(y-cy) < 7))] = 0
    center, source, mask, _ = prepare_dp(
        image, [256, 256], (.001, .001), 5, False, True, True, None, 512
    )
    assert source.startswith('Friedel')
    np.testing.assert_allclose(center, [cx, cy], atol=.3)
    result = _analyze(image, 'DP', .001, .001, 5, cx=center[0], cy=center[1], mask=mask)
    flags = [p['friedel'] for p in result['peaks']]
    assert flags.count('matched') == 12
    assert flags.count('occluded') == 1
    assert 'unpaired' not in flags


def test_sparse_seed_retained():
    from nomad_tem_crystallography.dashboards.centering import prepare_dp

    seed = [64, 63]
    center, source, mask, _ = prepare_dp(
        np.ones((128, 128)), seed, (.001, .001), 5, False, True, True, None, 512
    )
    assert center == seed and mask is None and 'retained' in source


def test_masked_radial_background():
    from nomad_tem_crystallography.dashboards.centering import prepare_dp

    y, x = np.ogrid[:512, :512]
    cx, cy = 265.4, 249.3
    q = np.hypot(x-cx, y-cy)
    image = 50 + 300*np.exp(-q/60) + sum(
        100*np.exp(-.5*((q-r)/3)**2) for r in (65, 115, 171)
    )
    image[(q < 22) | ((x < cx) & (abs(y-cy) < 7))] = 0
    center, _, mask, _ = prepare_dp(
        image, [cx-1.6, cy+1.3], (.001, .001), 5, True, True, True, None, 512
    )
    np.testing.assert_allclose(center, [cx, cy], atol=.2)
    result = powder_profile(image, center, (.001, .001), 5, mask=mask, subtract=True)
    np.testing.assert_allclose([r['q'] for r in result['rings']], [.065, .115, .171], atol=.0002)
    np.testing.assert_allclose(np.add(result['profile'], result['background']), result['raw_profile'])
