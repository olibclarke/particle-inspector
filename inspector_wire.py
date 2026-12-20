"""Local browser transport for Particle Inspector arrays. See inspector_wire.js."""
from dataclasses import dataclass
import json
import struct

import numpy as np


MIME = 'application/vnd.particle-inspector.v1'
_PREFIX = struct.Struct('<4sI')
_MAGIC = b'PC01'


@dataclass(frozen=True)
class _Array:
    kind: str
    data: np.ndarray


def positions(xy):
    """Preserve the five decimal places used by the gallery, including wide fields."""
    scaled = np.rint(np.asarray(xy, dtype=np.float64) * 100000)
    if np.max(np.abs(scaled), initial=0) <= np.iinfo(np.int32).max:
        return _Array('xy5', scaled.astype('<i4'))
    return _Array('xy64', scaled / 100000)


def ids(uids):
    """Numeric CryoSPARC UIDs need all 64 bits. Other sources use string keys."""
    if all(isinstance(u, str) and u.isascii() and u.isdecimal()
           and (len(u) == 1 or not u.startswith('0')) and len(u) <= 20 for u in uids):
        try:
            return _Array('uid', np.asarray(uids, dtype='<u8'))
        except (ValueError, OverflowError):
            pass
    return uids


def encode(obj):
    """Frame JSON control data and aligned little-endian numerical buffers.

    Offsets are relative to the start of the binary section. The header never
    contains NaNs. Float arrays retain missing values until decoded by the UI.
    """
    buffers = []
    offset = 0

    def record(value):
        nonlocal offset
        if isinstance(value, _Array):
            tag, a = value.kind, value.data
        elif isinstance(value, np.ndarray):
            a = value
            if a.ndim == 2 and a.shape[1] == 2:
                tag, a = 'xy64', a.astype('<f8', copy=False)
            elif a.ndim != 1 or a.dtype.kind not in 'biuf':
                raise TypeError('Expected a numerical column or an XY array.')
            elif a.dtype.kind == 'b':
                tag = 'bool'
            elif a.dtype.kind == 'f':
                tag = 'f4' if a.itemsize <= 4 else 'f8'
                a = a.astype('<' + tag, copy=False)
            else:
                # Counts and field indices rarely need the original int64 width.
                lo, hi = int(a.min(initial=0)), int(a.max(initial=0))
                tag = ('u1' if 0 <= lo and hi < 256 else
                       'i1' if -128 <= lo and hi < 128 else
                       'u2' if 0 <= lo and hi < 65536 else
                       'i4' if -(1 << 31) <= lo and hi < 1 << 31 else 'f8')
                a = a.astype('<' + tag, copy=False)
        else:
            raise TypeError(f'Unsupported binary response type {type(value).__name__}')
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))
        entry = {'$pc': [offset, tag, a.size]}
        buffers.append(a.tobytes())
        offset += a.nbytes + (-a.nbytes % 8)
        return entry

    header = json.dumps(obj, default=record, allow_nan=False, ensure_ascii=False,
                        separators=(',', ':')).encode()
    parts = [_PREFIX.pack(_MAGIC, len(header)), header, bytes(-len(header) % 8)]
    for buf in buffers:
        parts.extend((buf, bytes(-len(buf) % 8)))
    return b''.join(parts)


def decode_request(path, data, count):
    """Accept one purpose-specific attachment, never client-supplied dtypes or offsets."""
    if len(data) < _PREFIX.size or path not in ('/star', '/save'):
        raise ValueError('Unexpected binary request.')
    magic, size = _PREFIX.unpack_from(data)
    end = _PREFIX.size + size
    if magic != _MAGIC or not size or end >= len(data):
        raise ValueError('Invalid binary request header.')
    body = json.loads(data[_PREFIX.size:end])
    if not isinstance(body, dict):
        raise ValueError('Expected request settings.')
    if path == '/star':
        if 'rows' in body or (len(data) - end) % 4 or len(data) - end > 4 * count:
            raise ValueError('Invalid selection length.')
        body['rows'] = np.frombuffer(data, dtype='<u4', offset=end).tolist()
    else:
        patch = body.get('patch')
        if (not isinstance(patch, dict) or 'packedLabels' in patch or 'labels' in patch
                or len(data) - end > count + (count + 7) // 8):
            raise ValueError('Invalid decision attachment.')
        patch['packedLabels'] = data[end:]
    return body
