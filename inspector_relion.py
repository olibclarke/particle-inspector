"""Adapt a RELION particle STAR and its original micrographs to Particle Inspector."""
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

from inspector_star import read_star
from relion_mrc import open_micrographs


_MIC = 'rlnMicrographName'
_GROUP = 'rlnOpticsGroup'
_XY = ('rlnCoordinateX', 'rlnCoordinateY')
_MISSING = {'', '.', '?', 'nan', 'n/a', 'none', 'null'}
_IDS = {_GROUP, 'rlnClassNumber'}
_NUMERIC = _IDS | {
    *_XY, 'rlnMicrographPixelSize', 'rlnMicrographOriginalPixelSize', 'rlnMicrographBinning',
    'rlnImagePixelSize', 'rlnMagnification', 'rlnDetectorPixelSize',
    'rlnOriginX', 'rlnOriginY', 'rlnOriginXAngst', 'rlnOriginYAngst',
}


def _numbers(key, cells, start=0):
    """Return floats with missing data as NaN. Leave text columns in the STAR."""
    try:
        values = np.asarray(cells, dtype=np.float64)
    except ValueError:
        values = np.empty(len(cells), dtype=np.float64)
        for i, cell in enumerate(cells):
            try:
                values[i] = np.nan if cell.lower() in _MISSING else float(cell)
            except ValueError:
                # Discarding a whole scale column for one typo would silently
                # switch every field to the fallback sampling.
                if key in _NUMERIC:
                    raise ValueError(f'Expected numeric _{key} on row {start+i+1}.') from None
                return None
    if key in _NUMERIC and np.isinf(values).any():
        raise ValueError(f'Expected finite _{key} values.')
    if key in _IDS:
        # Keep distinct IDs exactly representable in the browser.
        bad = np.isfinite(values) & ((values != np.floor(values)) | (np.abs(values) >= 2**53))
        if bad.any():
            raise ValueError(f'Expected integer _{key} on row {start+np.flatnonzero(bad)[0]+1}.')
    values[~np.isfinite(values)] = np.nan
    return values


def _columns(table):
    # Bound temporary string allocations to a few thousand rows. Particle
    # indices stay in source order, independent of the grouping by micrograph.
    count = len(table)
    names = {}
    fields = np.empty(count, dtype=np.intp)
    columns = {}
    text = {'rlnImageName', 'rlnOriginalParticleName', 'rlnOpticsGroupName'}
    iterator = iter(table.particles())
    for start in range(0, count, 4096):
        batch = list(islice(iterator, 4096))
        end = start + len(batch)
        for key, cells in zip(table.columns, zip(*batch)):
            if key == _MIC:
                for row, name in enumerate(cells, start):
                    if not name.strip() or name in ('.', '?'):
                        raise ValueError(f'Missing _{_MIC} on particle row {row+1}.')
                    fields[row] = names.setdefault(name, len(names))
            elif key not in text:
                values = _numbers(key, cells, start)
                if values is None:
                    text.add(key)
                    columns.pop(key, None)
                else:
                    if key not in columns:
                        columns[key] = np.empty(count, dtype=np.float64)
                    columns[key][start:end] = values
    for key in _XY:
        if key not in columns or not np.isfinite(columns[key]).all():
            raise ValueError(f'Expected finite _{key} on every particle row.')
    return list(names), fields, columns


def _join_optics(optics, columns, count):
    if not optics:
        return
    try:
        keys = _numbers(_GROUP, [row[_GROUP] for row in optics])
    except KeyError as exc:
        raise ValueError('Expected an integer _rlnOpticsGroup for each optics row.') from exc
    if not np.isfinite(keys).all() or len(set(keys)) != len(keys) or min(keys) < 1:
        raise ValueError('Expected unique positive _rlnOpticsGroup values in data_optics.')
    groups = columns.get(_GROUP)
    if groups is None:
        if len(keys) != 1:
            raise ValueError('A particle _rlnOpticsGroup is required with multiple optics groups.')
        groups = columns[_GROUP] = np.full(count, keys[0])
    order = np.argsort(keys)
    idx = order[np.minimum(np.searchsorted(keys[order], groups), len(keys)-1)]
    if np.any(keys[idx] != groups):
        raise ValueError('A particle has a missing or unknown _rlnOpticsGroup.')
    for key in optics[0]:
        if key in (_GROUP, 'rlnOpticsGroupName'):
            continue
        values = _numbers(key, [row[key] for row in optics])
        if values is not None:
            joined = values[idx]
            if key in columns:
                # Prefer particle-specific values, filling only missing entries.
                joined = np.where(np.isfinite(columns[key]), columns[key], joined)
            columns[key] = joined


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'Expected positive finite {name}.')
    return value


def _legacy_sampling(columns, pixel):
    if 'rlnDetectorPixelSize' not in columns or 'rlnMagnification' not in columns:
        return pixel
    pitch, magnification = columns['rlnDetectorPixelSize'], columns['rlnMagnification']
    with np.errstate(divide='ignore', invalid='ignore'):
        legacy = np.where((pitch > 0) & (magnification > 0), 1e4 * pitch / magnification, np.nan)
    return legacy if pixel is None else np.where(np.isfinite(pixel), pixel, legacy)


def _sampling(columns, fields, planes, override):
    if override is not None:
        return np.full(len(fields), _positive(override, 'micrograph pixel size'))
    # An extracted image may have been Fourier cropped. Its image pixel size
    # must never set the scale of the micrograph coordinate grid.
    pixel = np.full(len(fields), np.nan)
    if 'rlnMicrographPixelSize' in columns:
        pixel[:] = columns['rlnMicrographPixelSize']
    if 'rlnMicrographOriginalPixelSize' in columns and 'rlnMicrographBinning' in columns:
        binned = columns['rlnMicrographOriginalPixelSize'] * columns['rlnMicrographBinning']
        pixel = np.where(np.isfinite(pixel), pixel, binned)
    header = np.asarray([mic.pixel for mic in planes], dtype=float)[fields]
    pixel = np.where(np.isfinite(pixel), pixel, header)
    pixel = _legacy_sampling(columns, pixel)
    if not np.all(np.isfinite(pixel) & (pixel > 0)):
        raise ValueError('Cannot determine micrograph sampling. Supply --micrograph-pixel-size in Å/px.')
    return pixel


def _origins(columns):
    for suffix in ('Angst', ''):
        keys = ['rlnOrigin' + axis + suffix for axis in 'XY']
        if not all(key in columns for key in keys):
            continue
        xy = np.column_stack([columns[key] for key in keys])
        if not suffix:
            # RELION 3.0 and earlier express origins in extracted image pixels.
            pixel = _legacy_sampling(columns, columns.get('rlnImagePixelSize'))
            if pixel is None:
                return None
            xy *= np.where(np.isfinite(pixel) & (pixel > 0), pixel, np.nan)[:, None]
        return xy
    return None


def open_relion(star_path, *, diameter, project_dir=None, micrograph_pixel_size=None,
                apply_origins=False):
    diameter = _positive(diameter, 'particle diameter in Å')
    # A STAR symlink and its target may have different nearby micrographs.
    # Keep both locations for discovery and ambiguity checks.
    path = Path(star_path).expanduser().absolute()
    table = read_star(path)
    names, fields, columns = _columns(table)
    _join_optics(table.optics, columns, len(table))
    planes, lookup, aliases = [], {}, []
    for mic in open_micrographs(names, path, project_dir):
        if mic.path not in lookup:
            lookup[mic.path] = len(planes)
            planes.append(mic)
        else:
            index = lookup[mic.path]
            planes[index] = planes[index].with_alias(mic)
        aliases.append(lookup[mic.path])
    fields = np.asarray(aliases, dtype=np.intp)[fields]
    pixels = _sampling(columns, fields, planes, micrograph_pixel_size)
    xy = np.column_stack([columns[k] for k in _XY])
    shifts = _origins(columns)
    if shifts is not None:
        columns['Origin shift (Å)'] = np.hypot(*shifts.T)
    if apply_origins:
        if shifts is None or not np.isfinite(shifts).all():
            raise ValueError('Applying origins requires X/Y origins in Å or legacy origins with image sampling.')
        xy -= shifts / pixels[:, None]
    if 'rlnDefocusU' in columns and 'rlnDefocusV' in columns:
        u, v = columns['rlnDefocusU'], columns['rlnDefocusV']
        columns['defocus_A'] = (u + v) / 2
        columns['Astigmatism (Å)'] = np.abs(u - v)

    digest = sha256(f'relion-v1/{table.digest}/{diameter}/{apply_origins}'.encode())
    images, factors = [], []
    order = fields.argsort(kind='stable')
    counts = np.bincount(fields)
    bounds = np.r_[0, np.cumsum(counts)]
    for i, mic in enumerate(planes):
        rows = order[bounds[i]:bounds[i+1]]
        pixel = float(pixels[rows[0]])
        if not np.allclose(pixels[rows], pixel, rtol=1e-6, atol=0):
            raise ValueError(f'Inconsistent micrograph pixel sizes for {mic.path.name}.')
        h, w = mic.shape
        if diameter > min(w, h) * pixel:
            raise ValueError(f'Particle diameter exceeds the extent of {mic.path.name}. Check Å units.')
        # RELION coordinates are zero-based pixel centers. Average complete
        # pixel bins just as in the connected adapter, retaining edge picks.
        centers = xy[rows] + .5
        inside = ((centers >= 0) & (centers < (w, h))).all(axis=1)
        if not inside.all():
            bad = rows[np.flatnonzero(~inside)[0]] + 1
            raise ValueError(f'Particle row {bad} lies outside {mic.path.name}. Check coordinates and origins.')
        factor = max(1, round(diameter / (96 * pixel)))
        high = centers.max(axis=0)
        while factor > 1 and np.any(high >= np.array([w, h]) // factor * factor):
            factor -= 1
        xy[rows] = centers / factor - .5
        factors.append(factor)
        images.append(dict(uid=f'mic:{i+1}', name=mic.path.name, shape=[h//factor, w//factor],
                           psize_A=pixel*factor, extent_A=(w*pixel, h*pixel)))
        digest.update(json.dumps([mic.identity, pixel, factor]).encode())

    columns['Micrograph pixel size (Å)'] = pixels
    columns['Picks on field'] = counts[fields]
    # App.update_geometry fills this and the nearest-neighbor distances on
    # construction and recomputes the affected fields after manual edits.
    metrics = {k: v for k, v in columns.items() if np.isfinite(v).any()}
    metrics['Edge distance (Å)'] = np.full(len(table), np.nan)

    def read(index, kind):
        if kind != 'raw':
            raise ValueError('RELION input uses original micrographs.')
        return planes[index].read(factors[index])

    def verify_images(indices=None, *, kind='raw'):
        if kind != 'raw':
            raise ValueError('RELION input uses original micrographs.')
        for i in range(len(planes)) if indices is None else indices:
            planes[i].verify()

    def verify_selection(keep):
        # Include only exported fields. A missing image on another field
        # should not prevent saving a valid subset from this review.
        selected = np.frombuffer(keep, dtype=np.bool_)
        verify_images(None if selected.all() else np.unique(fields[selected]))

    table.verify_selection = verify_selection
    return dict(name=path.name + (' · origins applied' if apply_origins else ''),
                identity=digest.hexdigest(), images=images, diameter=diameter, sources=['raw'],
                fields=fields, xy=xy, uids=[f'star:{i+1}' for i in range(len(table))],
                metrics=metrics, read=read, verify_images=verify_images, publish=None,
                star=table, star_name=path.stem)
