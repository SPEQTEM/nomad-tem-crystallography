"""Adapt selected detector peaks and CIF files to Crystal Resolver's indexer."""

import hashlib
import threading
from dataclasses import asdict
from typing import Literal

import numpy as np
from crystal_resolver.tools import (
    PeakDetectionResult,
    ReciprocalPeak,
    ZoneAxisIndexingConfig,
    index_zone_axes,
)
from pydantic import BaseModel, Field
from pymatgen.io.cif import CifParser

MAX_CIFS = 8
MAX_CIF_BYTES = 1024**2
MAX_INDEX_PEAKS = 128
_INDEX_LOCK = threading.Lock()
REVISION = 'e4012b8d0cbb61d8b1c9501467c9aa2617f74720'


class CifInput(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1, max_length=MAX_CIF_BYTES)


class PeakInput(BaseModel):
    index: int = Field(ge=0)
    x: float
    y: float
    qx: float
    qy: float
    amplitude: float
    response: float
    friedel: Literal['matched', 'occluded', 'unpaired']
    partner: int | None = None


class IndexInput(BaseModel):
    peaks: list[PeakInput] = Field(min_length=3, max_length=MAX_INDEX_PEAKS)
    cifs: list[CifInput] = Field(min_length=1, max_length=MAX_CIFS)
    kind: Literal['TEM', 'DP']
    center: tuple[float, float]
    center_source: str
    pixel_size: tuple[float, float]


def _structure(cif):
    if len(cif.text.encode('utf-8')) > MAX_CIF_BYTES:
        raise ValueError(f'{cif.name}: CIF exceeds 1 MiB.')
    try:
        # Keep the crystallographic cell convention in the CIF for reported hkl/uvw.
        structures = CifParser.from_str(cif.text).parse_structures(primitive=False)
    except Exception as exc:
        raise ValueError(f'{cif.name}: cannot parse CIF: {exc}') from exc
    if len(structures) != 1:
        raise ValueError(f'{cif.name}: expected one periodic structure per CIF.')
    return structures[0]


def index_selected(data: IndexInput):
    if not _INDEX_LOCK.acquire(blocking=False):
        raise RuntimeError('Another indexing calculation is running.')
    try:
        return _index(data)
    finally:
        _INDEX_LOCK.release()


def _index(data):
    ids = [p.index for p in data.peaks]
    positions = {value: i for i, value in enumerate(ids)}
    if len(positions) != len(ids):
        raise ValueError('Duplicate peak indices.')
    if not np.isfinite([*data.center, *data.pixel_size]).all() or min(data.pixel_size) <= 0:
        raise ValueError('Invalid center or sampling.')
    peaks = []
    for p in data.peaks:
        if not np.isfinite([p.x, p.y, p.qx, p.qy, p.response, p.amplitude]).all():
            raise ValueError('Invalid peak coordinates or response.')
        partner = positions.get(p.partner)
        if partner == positions[p.index] or (
            partner is not None and data.peaks[partner].partner != p.index
        ):
            raise ValueError('Inconsistent Friedel partners.')
        dx, dy = p.x - data.center[0], p.y - data.center[1]
        q = float(np.hypot(p.qx, p.qy))
        if q <= 0:
            raise ValueError('The central beam is not a reflection.')
        peaks.append(ReciprocalPeak(
            x=p.x, y=p.y, intensity=p.amplitude, response=p.response,
            dx=dx, dy=dy, radius=float(np.hypot(dx, dy)),
            angle_rad=float(np.arctan2(dy, dx)), qx=p.qx, qy=p.qy, q=q,
            friedel_status=p.friedel if partner is not None or p.friedel != 'matched' else 'unpaired',
            friedel_partner=partner,
        ))
    detected = PeakDetectionResult(
        image_kind=data.kind, center_xy=data.center, center_source=data.center_source,
        peaks=peaks, rejected_peaks=[], pixel_size_xy=data.pixel_size,
        reciprocal_unit='1/angstrom',
    )
    structures = [_structure(cif) for cif in data.cifs]
    config = ZoneAxisIndexingConfig()
    indexed = index_zone_axes(detected, structures, config=config)
    phases = [
        {'name': cif.name, 'sha256': hashlib.sha256(cif.text.encode('utf-8')).hexdigest(),
         'formula': structure.composition.reduced_formula,
         'lattice': asdict_lattice(structure.lattice)}
        for cif, structure in zip(data.cifs, structures, strict=True)
    ]

    def serialize(hypothesis):
        out = asdict(hypothesis)
        out['support_groups'] = hypothesis.support_groups
        out['support_families'] = hypothesis.support_families
        out['matched_peak_count'] = len(hypothesis.matched_peak_indices)
        out['hkl_families'] = sorted(list(family) for family in hypothesis.hkl_families)
        out['phase_label'] = phases[hypothesis.phase_index]['name']
        for match in out['matches']:
            match['peak_indices'] = [ids[i] for i in match['peak_indices']]
        return out

    return {
        'algorithm': {'name': 'Crystal Resolver / index_zone_axes', 'revision': REVISION,
                      'method': 'geometric (no structure factors)', 'config': asdict(config)},
        'structures': phases,
        'selected_peak_indices': ids,
        'reflection_group_count': indexed.reflection_group_count,
        'hypotheses': [serialize(h) for h in indexed.hypotheses],
        'solutions': [serialize(h) for h in indexed.solutions],
        'unassigned_peak_indices': [ids[i] for i in indexed.unassigned_peak_indices],
    }


def asdict_lattice(lattice):
    return {'abc_angstrom': list(lattice.abc), 'angles_deg': list(lattice.angles)}


MAX_INDEX_RINGS = 128
MAX_ELEMENTS = 8
MAX_AUTO_CANDIDATES = 25
_RING_INDEX_LOCK = threading.Lock()


class RingInput(BaseModel):
    index: int = Field(ge=0)
    q: float = Field(gt=0)
    amplitude: float = Field(ge=0)
    fwhm: float = Field(ge=0)
    rms: float = Field(default=0.0, ge=0)


class RingIndexInput(BaseModel):
    rings: list[RingInput] = Field(min_length=2, max_length=MAX_INDEX_RINGS)
    cifs: list[CifInput] = Field(default_factory=list, max_length=MAX_CIFS)
    elements: list[str] = Field(default_factory=list, max_length=MAX_ELEMENTS)
    center: tuple[float, float]
    center_source: str
    pixel_size: tuple[float, float]
    q_step: float = Field(gt=0)
    max_candidates: int = Field(default=8, ge=1, le=MAX_AUTO_CANDIDATES)


def _validate_elements(elements):
    from pymatgen.core import Element

    cleaned = list(dict.fromkeys(str(e).strip().capitalize() for e in elements if str(e).strip()))
    if not cleaned or len(cleaned) > MAX_ELEMENTS:
        raise ValueError(f'Provide between 1 and {MAX_ELEMENTS} element symbols.')
    for symbol in cleaned:
        try:
            Element(symbol)
        except Exception as exc:
            raise ValueError(f'Unknown element symbol: {symbol}') from exc
    return cleaned


def _ring_detection(data: RingIndexInput):
    """Adapt dashboard ring fits to Crystal Resolver's PowderRingDetectionResult."""
    from crystal_resolver.tools import PowderRing, PowderRingDetectionResult

    rings = [
        PowderRing(
            radius_px=r.q / data.q_step,
            q=r.q,
            d_angstrom=1.0 / r.q,
            intensity=r.amplitude,
            prominence=r.amplitude,
            width_px=max(r.fwhm / data.q_step, 1e-6),
            # Dashboard rings use complete annuli only.
            angular_coverage=1.0,
        )
        for r in data.rings
    ]
    qs = np.array([r.q for r in data.rings], dtype=float)
    return PowderRingDetectionResult(
        image_kind='DP',
        center_xy=data.center,
        center_source=data.center_source,
        rings=rings,
        radial_coordinate_px=np.array([r.radius_px for r in rings], dtype=float),
        radial_coordinate_q=qs,
        # index_powder_pattern consumes only the calibrated ring list.
        radial_profile=np.zeros_like(qs),
        radial_background=np.zeros_like(qs),
        radial_residual=np.zeros_like(qs),
        pixel_size_xy=data.pixel_size,
    )


def _auto_phases(elements, limit):
    """Candidate phases from a federated OPTIMADE/COD search by exact element set."""
    import concurrent.futures

    from optimade.adapters.structures import Structure as OptimadeStructure
    from pymatgen.core import Structure

    from crystal_resolver.search import OptimadeSearch

    # Same budgets as catalog_worker.acquire: bounded per-request timeout and
    # retries, plus a 90 s global deadline, so a stalling provider cannot hang
    # the request indefinitely. The orphaned thread still finishes on its own
    # thanks to http_timeout; the caller is released immediately on timeout.
    search = OptimadeSearch(http_timeout=12, max_attempts=2, max_results_per_provider=limit)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(search.search_elements, elements)
        try:
            filter_string, records = future.result(timeout=90)
        except concurrent.futures.TimeoutError as exc:
            raise ValueError(
                'Structure database search exceeded the 90 s global budget; '
                'retry or narrow the element set.'
            ) from exc
    finally:
        pool.shutdown(wait=False)
    phases, skipped = [], []
    for record in records[:limit]:
        try:
            structure = OptimadeStructure(record.resource).as_pymatgen
        except Exception as exc:
            skipped.append(f'{record.key}: {exc}')
            continue
        if not isinstance(structure, Structure):
            skipped.append(f'{record.key}: not a periodic structure')
            continue
        phases.append({'label': record.key, 'formula': record.formula,
                       'structure': structure, 'provider': record.provider,
                       'structure_id': record.structure_id})
    return (filter_string, phases, skipped,
            dict(search.provider_errors), list(search.provider_notes))


def index_rings(data: RingIndexInput):
    if not data.cifs and not data.elements:
        raise ValueError('Provide candidate CIFs or a list of elements.')
    if (not np.isfinite([*data.center, *data.pixel_size, data.q_step]).all()
            or min(data.pixel_size) <= 0 or data.q_step <= 0):
        raise ValueError('Invalid center, sampling or q step.')
    if not _RING_INDEX_LOCK.acquire(blocking=False):
        raise RuntimeError('Another indexing calculation is running.')
    try:
        return _index_rings(data)
    finally:
        _RING_INDEX_LOCK.release()


def _index_rings(data: RingIndexInput):
    from crystal_resolver.tools import PowderIndexingConfig, index_powder_pattern

    phases = []
    structures_meta = []
    filter_string = None
    provider_errors: dict = {}
    provider_notes: list = []
    skipped: list = []
    if data.cifs:
        for cif in data.cifs:
            structure = _structure(cif)
            phases.append(structure)
            structures_meta.append({
                'name': cif.name,
                'sha256': hashlib.sha256(cif.text.encode('utf-8')).hexdigest(),
                'formula': structure.composition.reduced_formula,
                'lattice': asdict_lattice(structure.lattice), 'source': 'cif',
            })
    if data.elements:
        elements = _validate_elements(data.elements)
        filter_string, auto, skipped, provider_errors, provider_notes = _auto_phases(
            elements, data.max_candidates)
        for phase in auto:
            phases.append(phase['structure'])
            structures_meta.append({
                'name': phase['label'], 'formula': phase['formula'],
                'provider': phase['provider'], 'structure_id': phase['structure_id'],
                'source': 'database',
            })
    if not phases:
        raise ValueError('No usable candidate structure: check the CIFs or the element search.')
    mode = 'cifs' if data.cifs and not data.elements else (
        'elements' if data.elements and not data.cifs else 'cifs+elements')
    detection = _ring_detection(data)
    config = PowderIndexingConfig()
    indexed = index_powder_pattern(detection, phases, config=config)
    ids = [r.index for r in data.rings]

    def serialize(hypothesis):
        out = asdict(hypothesis)
        out['phase_label'] = structures_meta[hypothesis.phase_index]['name']
        for match in out['matches']:
            match['ring_index'] = ids[match['observed_ring_index']]
        return out

    return {
        'algorithm': {'name': 'Crystal Resolver / index_powder_pattern', 'revision': REVISION,
                      'method': 'powder phase matching (positional + XRD intensity prior)',
                      'config': asdict(config)},
        'mode': mode,
        'filter': filter_string,
        'provider_errors': provider_errors,
        'provider_notes': provider_notes,
        'skipped_candidates': skipped,
        'structures': structures_meta,
        'selected_ring_indices': ids,
        'hypotheses': [serialize(h) for h in indexed.hypotheses],
        'solutions': [serialize(h) for h in indexed.solutions],
        'unassigned_ring_indices': [ids[i] for i in indexed.unassigned_ring_indices],
    }
