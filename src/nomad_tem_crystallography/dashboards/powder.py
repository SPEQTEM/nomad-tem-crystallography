"""Calibrated powder profiles from full-resolution diffraction data."""

# ruff: noqa: PLR2004
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks


def _model(x, baseline, slope, amplitude, offset, sigma):
    return baseline + slope * x + amplitude * np.exp(-0.5 * ((x - offset) / sigma)**2)


def _fit(profile, i, width, step, noise):
    half = int(np.clip(np.ceil(width * 1.4), 5, 64))
    start, stop = max(0, i - half), min(len(profile), i + half + 1)
    x = np.arange(start, stop) - i
    y = profile[start:stop]
    baseline = float(np.min(y))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', OptimizeWarning)
            params, _ = curve_fit(
                _model, x, y, p0=[baseline, 0, profile[i] - baseline, 0,
                                  np.clip(width / 2.355, 0.6, half / 2)],
                bounds=([-np.inf, -np.inf, 0, -2, 0.4],
                        [np.inf, np.inf, np.inf, 2, half / 1.5]),
                max_nfev=300,
            )
    except (ValueError, RuntimeError, OptimizeWarning, FloatingPointError):
        return None
    _, _, amplitude, offset, sigma = params
    rms = float(np.mean((_model(x, *params) - y)**2)**0.5)
    if amplitude <= max(noise, 2 * rms) or abs(offset) >= 1.99:
        return None
    q = float((i + offset) * step)
    return {'q': q, 'd': 1 / q, 'amplitude': float(amplitude),
            'fwhm': float(2.35482 * sigma * step), 'rms': rms}


def powder_profile(image, center, pixel_size, sensitivity, *, mask=None, subtract=False):
    """Mean intensity in nearest-q bins. Limit to fully covered annuli."""
    cx, cy = center
    sx, sy = pixel_size
    h, w = image.shape
    step = max(sx, sy)
    limit = min(cx * sx, (w - 1 - cx) * sx, cy * sy, (h - 1 - cy) * sy)
    size = int(limit / step + 0.5)
    if size < 16:
        raise ValueError('Too few complete annuli. Check the center and calibration.')
    y, x = np.ogrid[:h, :w]
    radius = np.hypot((x - cx) * sx, (y - cy) * sy) / step
    bins = np.minimum(np.rint(radius), size).astype(np.intp).ravel()
    if mask is not None:
        bins[mask.ravel()] = size
    counts = np.bincount(bins, minlength=size + 1)[:size]
    sums = np.bincount(bins, weights=image.ravel(), minlength=size + 1)[:size]
    profile = sums / np.maximum(counts, 1)
    valid = np.flatnonzero(counts)
    if len(valid) < 16:
        raise ValueError('Too few valid annuli outside the mask.')
    profile = np.interp(np.arange(size), valid, profile[valid])
    raw = profile.copy()
    if subtract:
        # Descending-window SNIP clipping, on the linear intensity scale.
        background = profile.copy()
        for k in range(min(32, (size - 1) // 2), 0, -1):
            background[k:-k] = np.minimum(background[k:-k],
                                          (background[:-2*k] + background[2*k:]) / 2)
        profile = raw - background
    delta = np.diff(profile[4:])[np.minimum(counts[4:-1], counts[5:]) > 0]
    if not len(delta):
        raise ValueError('No adjacent valid radial bins.')
    noise = np.median(np.abs(delta - np.median(delta))) / 0.95387
    cutoff = max(noise * sensitivity, np.finfo(float).eps)
    seeds, props = find_peaks(gaussian_filter1d(profile, 1), prominence=cutoff,
                              distance=4, width=1.5)
    rings = []
    for j in np.argsort(-props['prominences'])[:64]:
        if seeds[j] < 5 or seeds[j] >= size - 3:
            continue
        if not counts[seeds[j]-4:seeds[j]+4].all():
            continue
        fit = _fit(profile, seeds[j], props['widths'][j], step, cutoff)
        if fit:
            rings.append(fit)
    return {'raw_profile': raw.tolist(), 'valid_counts': counts.tolist(),
            'background': (raw - profile).tolist() if subtract else None,
            'background_method': 'linear SNIP, up to 32 bins' if subtract else 'none',
            'rings': sorted(rings, key=lambda r: r['q']), 'profile': profile.tolist(),
            'q_step': step, 'prominence_threshold': float(cutoff),
            'model': 'Gaussian + linear background, inscribed annuli'}
