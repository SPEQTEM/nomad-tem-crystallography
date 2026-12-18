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
