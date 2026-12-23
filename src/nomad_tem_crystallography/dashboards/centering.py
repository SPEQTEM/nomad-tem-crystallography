"""Seeded diffraction geometry and beam-stop handling."""

# ruff: noqa: PLR2004, PLR0913
import base64

import numpy as np
from crystal_resolver.tools import (
    detect_reciprocal_peaks,
    estimate_beam_stop_mask,
    refine_center,
)
from scipy.spatial import cKDTree


def masked(mask, peak):
    return mask is not None and mask[round(peak.y), round(peak.x)]


def detection_image(image, mask):
    """Suppress the dark edge response without changing any observed pixel."""
    if mask is None:
        return image
    return np.where(mask, np.median(image[~mask]), image)


def _spot_center(image, seed, mask, sensitivity):
    # Resolver's automatic search is detector-centered. Keep both matched and
    # unmatched maxima here, since the current seed can be several pixels off.
    initial = detect_reciprocal_peaks(
        detection_image(image, mask), 'DP', center_xy=tuple(seed), threshold_sigma=sensitivity,
        beam_stop_mask=mask, infer_beam_stop=False, center_exclusion_radius_px=0,
    )
    peaks = sorted((p for p in initial.peaks + initial.rejected_peaks if not masked(mask, p)),
                   key=lambda p: p.response, reverse=True)[:160]
    points = np.array([(p.x, p.y) for p in peaks]).reshape(-1, 2)
    i, j = np.triu_indices(len(points), 1)
    mid = (points[i] + points[j]) / 2
    distance = np.linalg.norm(mid - seed, axis=1)
    # A three-pixel partner tolerance corresponds to 1.5 px at the midpoint.
    mid = mid[distance <= min(64, max(8, min(image.shape) * .04))]
    if len(mid) >= 3:
        tree = cKDTree(mid)
        votes = tree.query_ball_point(mid, 1.5, return_length=True)
        best = np.lexsort((np.linalg.norm(mid - seed, axis=1), -votes))[0]
        center = np.median(mid[tree.query_ball_point(mid[best], 1.5)], axis=0)
        # Only count reciprocal nearest neighbours, once per pair.
        dist, partner = cKDTree(points).query(2 * center - points)
        idx = np.arange(len(points))
        good = (dist <= 3) & (partner > idx) & (partner[partner] == idx)
        pairs = (points[good] + points[partner[good]]) / 2
        if len(pairs) >= 3:
            return np.median(pairs, axis=0).tolist(), f'Friedel ({len(pairs)} pairs)'
    return seed, 'seed retained: insufficient Friedel pairs'


def prepare_dp(image, seed, steps, sensitivity, rings, refine, beamstop, dark, preview_side, pad=2):
    from dataclasses import asdict

    mask = None
    info = {'seed_xy': seed, 'refine': refine, 'beamstop': beamstop, 'dark_threshold': dark, 'mask_padding_px': pad}
    if beamstop:
        mask = estimate_beam_stop_mask(image, tuple(seed), dark_threshold=dark, dilation_px=pad)
        info['masked_pixels'] = int(mask.sum())
        if not mask.any():
            mask = None
        elif mask.mean() > .5:
            raise ValueError('Mask covers more than half the frame. Check the dark threshold.')
        else:
            step = max(1, int(np.ceil(max(image.shape) / preview_side)))
            info['mask_preview'] = base64.b64encode(mask[::step, ::step].tobytes()).decode()
    center, source = seed, 'fixed seed'
    if refine and rings:
        fit = refine_center(image, seed_xy=tuple(seed), pixel_size=steps, mask=mask)
        center = list(fit.center_xy)
        info['ring_audit'] = asdict(fit.refinement)
        info['ring_audit']['ring_centers_xy'] = [
            list(c) if np.isfinite(c).all() else None for c in fit.refinement.ring_centers_xy
        ]
        source = 'rings: ' + fit.refinement.status
        if not fit.refinement.status.startswith('accepted'):
            source = 'seed retained: ' + fit.refinement.status
    elif refine:
        center, source = _spot_center(image, seed, mask, sensitivity)
    return center, source, mask, info
