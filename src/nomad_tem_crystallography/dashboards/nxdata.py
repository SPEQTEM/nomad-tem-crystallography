"""Calibration from NXdata signal, axes, units and dimension indices."""

import h5py
import numpy as np
from pint import UnitRegistry
from pint.errors import PintError

_UREG = UnitRegistry()
_IMAGE_DIMENSIONS = 2


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _axis_names(group):
    axes = group.attrs.get('axes', [])
    if isinstance(axes, (str, bytes)):
        axes = _text(axes).split(':')
    names = [_text(a) for a in axes]
    # Some NXem converters omit axes or use axis_i, axis_j in a different
    # order from the array. Explicit NXdata dimension indices take precedence.
    indexed = [key[:-8] for key in group.attrs if key.endswith('_indices')]
    return list(dict.fromkeys(names + indexed))


def _read_axis(group, name, size):
    if not name or name in ('.', '..') or '/' in name or '\x00' in name:
        raise ValueError('NXdata axes must name direct internal datasets.')
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise ValueError(f'Axis {name} must be an internal dataset.')
    axis = group[name]
    if not isinstance(axis, h5py.Dataset) or axis.shape != (size,):
        raise ValueError(f'Axis {name} must have one coordinate per pixel.')
    if axis.is_virtual or axis.external or axis.dtype.kind not in 'iuf':
        raise ValueError(f'Unsupported storage or dtype for axis {name}.')
    values = np.asarray(axis[...], dtype=np.float64)
    units = _text(axis.attrs.get('units', ''))
    if not units or not np.isfinite(values).all():
        raise ValueError(f'Missing units or invalid coordinates on axis {name}.')
    try:
        quantity = _UREG.Quantity(values, _UREG.parse_units(units))
        if quantity.check('[length]'):
            kind, target = 'TEM', 'angstrom'
        elif quantity.check('1/[length]'):
            kind, target = 'DP', '1/angstrom'
        else:
            raise ValueError(f'Unsupported calibration units: {units}')
        values = quantity.to(target).magnitude
    except (PintError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f'Cannot convert axis {name} units {units!r}.') from exc
    step = float((values[-1] - values[0]) / (size - 1))
    if not np.isfinite(step) or step == 0 or not np.allclose(
        np.diff(values), step, rtol=0.005, atol=abs(step) * 1e-6
    ):
        raise ValueError(f'Axis {name} is not uniformly sampled.')
    return {'path': axis.name, 'units': units, 'kind': kind,
            'signed_step': step, 'origin': float(values[0]),
            'end': float(values[-1])}


def is_nxdata_signal(dataset):
    group = dataset.parent
    return (
        _text(group.attrs.get('NX_class', '')) == 'NXdata'
        and _text(group.attrs.get('signal', '')) == dataset.name.rsplit('/', 1)[-1]
    )


def calibration_for(dataset):
    """Return calibration in x,y order, with signed physical axis directions.

    Only the declared NXdata signal is interpreted as an image. Explicit
    dimension indices override axes order; unsupported data fail closed.
    """
    group = dataset.parent
    if not is_nxdata_signal(dataset):
        raise ValueError('Not the declared NXdata signal.')
    axes = _axis_names(group)
    if len(axes) != _IMAGE_DIMENSIONS or '.' in axes:
        raise ValueError('Two calibrated NXdata axes are required.')
    mapped = {}
    for position, name in enumerate(axes):
        indices = np.asarray(group.attrs.get(name + '_indices', position))
        if indices.size != 1:
            raise ValueError('Multidimensional coordinate axes are unsupported.')
        index = int(indices.item())
        if index not in (0, 1) or index in mapped:
            raise ValueError('Invalid NXdata dimension indices.')
        mapped[index] = _read_axis(group, name, dataset.shape[index])
    x, y = mapped[1], mapped[0]
    if x['kind'] != y['kind']:
        raise ValueError('Spatial and reciprocal axes cannot be mixed.')
    kind = x['kind']
    center = None
    if kind == 'DP' and all(a['origin'] * a['end'] < 0 for a in (x, y)):
        center = [-a['origin'] / a['signed_step'] for a in (x, y)]
    return {'kind': kind, 'pixel_size': [abs(a['signed_step']) for a in (x, y)],
            'axis_sign': [int(np.sign(a['signed_step'])) for a in (x, y)],
            'axes': [x, y], 'center_xy': center,
            'units': 'angstrom/pixel' if kind == 'TEM' else '1/angstrom/pixel'}
