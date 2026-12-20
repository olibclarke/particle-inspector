"""Resolve RELION micrograph paths. Inspect headers now and bin pixels on demand."""
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral
import os
from pathlib import Path
import re
import stat
import unicodedata

from mrcfile.dtypes import HEADER_DTYPE
from mrcfile.utils import byte_order_from_machine_stamp, data_dtype_from_header
import numpy as np


def _roots(star_path, project_dir):
    if project_dir is not None:
        root = Path(project_dir).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f'RELION project directory does not exist: {root}')
        return [root]
    star = Path(star_path).expanduser().absolute()
    resolved = star.resolve()
    roots = [star.parent, resolved.parent, Path.cwd()]
    for parent in dict.fromkeys((*star.parents, *resolved.parents)):
        if re.fullmatch(r'job[0-9]+.*', parent.name):
            # E.g. Select/job004/particles.star refers to MotionCorr/job002/...
            roots.append(parent.parent.parent)
        if (parent / 'default_pipeline.star').is_file():
            roots.append(parent)
    return list(dict.fromkeys(roots))


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class Micrograph:
    path: Path
    shape: tuple
    pixel: float | None
    _reference: Path
    _stamp: tuple
    _dtype: np.dtype
    _offset: int

    @property
    def identity(self):
        return f'{self.path}:{self._stamp}'

    def read(self, factor):
        """Return a private float32 plane, trimming incomplete bottom and right bins."""
        if (not isinstance(factor, Integral) or isinstance(factor, bool)
                or not 1 <= factor <= min(self.shape)):
            raise ValueError(f'Invalid binning factor for {self.path}')
        factor = int(factor)
        with self._reference.open('rb') as stream:
            # Use the checked descriptor for the mapping, including through job aliases.
            def check():
                if _stamp(os.fstat(stream.fileno())) != self._stamp:
                    raise ValueError(f'RELION micrograph changed. Reopen the STAR file: {self.path}')
            check()
            plane = np.memmap(stream, dtype=self._dtype, mode='r', offset=self._offset,
                               shape=self.shape)
            if factor == 1:
                result = np.array(plane, dtype=np.float32, copy=True)
            else:
                h, w = (side // factor for side in self.shape)
                bins = np.asarray(plane[:h*factor, :w*factor]).reshape(h, factor, w, factor)
                result = bins.mean((1, 3), dtype=np.float32)
            check()
            return result


def _inspect(reference, path, info):
    # Only the fixed MRC header is needed. Skip extended headers and map their
    # following data block only upon the first crop or descriptor request.
    with reference.open('rb', buffering=0) as stream:
        raw = stream.read(HEADER_DTYPE.itemsize)
        if _stamp(os.fstat(stream.fileno())) != _stamp(info):
            raise ValueError(f'RELION micrograph changed while reading: {path}')
    if len(raw) != HEADER_DTYPE.itemsize:
        raise ValueError(f'Truncated MRC header: {path}')
    header = np.frombuffer(raw, HEADER_DTYPE).reshape(()).view(np.recarray)
    # Older little-endian MRC files can leave MAP and MACHST entirely blank.
    # Only accept these when every byte is accounted for by the header.
    legacy = not any(raw[208:216])
    if not legacy and not bytes(header.map).startswith(b'MAP'):
        raise ValueError(f'Invalid MRC header: {path}')
    try:
        order = '<' if legacy else byte_order_from_machine_stamp(header.machst)
        header.dtype = HEADER_DTYPE.newbyteorder(order)
        dtype = data_dtype_from_header(header)
    except ValueError as exc:
        raise ValueError(f'Invalid MRC header in {path}: {exc}') from exc
    h, w = int(header.ny), int(header.nx)
    if int(header.nz) != 1 or h <= 0 or w <= 0 or dtype.kind not in 'fiu':
        raise ValueError(f'Expected a single real-valued micrograph plane in {path}')
    if (header.mapc, header.mapr, header.maps) != (1, 2, 3):
        raise ValueError(f'Unsupported MRC axis order in {path}')
    offset = HEADER_DTYPE.itemsize + int(header.nsymbt)
    size = offset + h*w*dtype.itemsize
    if offset < HEADER_DTYPE.itemsize or size > info.st_size:
        raise ValueError(f'Invalid or truncated MRC data in {path}')
    if legacy and (size != info.st_size or offset % 4 or int(header.ispg) not in (0, 1)):
        raise ValueError(f'Invalid legacy MRC layout in {path}')
    pixel = None
    if header.mx > 0 and header.my > 0:
        x = float(header.cella.x) / int(header.mx)
        y = float(header.cella.y) / int(header.my)
        if math.isfinite(x) and x > 0 and math.isclose(x, y, rel_tol=1e-4):
            pixel = x
    return Micrograph(path, (h, w), pixel, reference, _stamp(info), dtype, offset)


def open_micrographs(names, star_path, project_dir=None):
    """Resolve exact _rlnMicrographName paths in input order, without basename search."""
    roots = _roots(star_path, project_dir)

    @lru_cache(maxsize=None)
    def directories(parent):
        # Thousands of rows can share the same path prefix on a network mount.
        paths = [parent] if parent.is_absolute() else [root / parent for root in roots]
        return [(p, p.resolve()) for p in paths if p.is_dir()]

    images = []
    for name in names:
        # isprintable() excludes valid Unicode spaces such as a nonbreaking
        # space. They remain literal filename characters in STAR.
        if not isinstance(name, str) or any(not c.isprintable() and unicodedata.category(c) != 'Zs'
                                            for c in name):
            raise ValueError('Expected a valid _rlnMicrographName path.')
        match = re.fullmatch(r'(\d+)@(.+)', name)
        if match and int(match[1]) != 1:
            raise ValueError(f'Expected a single micrograph plane in _rlnMicrographName: {name}')
        entry = Path(match[2] if match else name)
        if entry.suffix.lower() not in ('.mrc', '.mrcs'):
            raise ValueError(f'Expected an MRC micrograph in _rlnMicrographName: {name}')
        matches = {}
        for parent, resolved in directories(entry.parent):
            path = resolved / entry.name
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                target = path.resolve() if path.is_symlink() else path
                matches[(info.st_dev, info.st_ino)] = (parent / entry.name, target, info)
        if not matches:
            raise ValueError(f'Missing RELION micrograph {name}. Check --project-dir and the STAR paths.')
        if len(matches) > 1:
            raise ValueError(f'Ambiguous RELION micrograph {name}. Specify --project-dir.')
        images.append(_inspect(*next(iter(matches.values()))))
    return images
