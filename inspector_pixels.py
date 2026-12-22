"""Pixel failures that can be isolated to one registered micrograph."""
import math
from pathlib import Path

import numpy as np


# These compact codes are also part of the descriptor cache format. Zero
# means usable. A zero descriptor by itself can be a legitimate flat crop.
REASONS = (None, 'constant', 'near_constant', 'nonfinite')
_DETAIL = {
    'constant': 'all pixels are equal',
    'near_constant': 'the intensity range is within float32 rounding error',
    'nonfinite': 'contains NaN or infinity',
}


class UnusableImage(ValueError):
    """Only raised after the file, plane index and geometry have been checked."""
    def __init__(self, reason, filename=''):
        if not isinstance(reason, str) or reason not in _DETAIL:
            raise ValueError('Unknown image problem.')
        self.reason = reason
        self.code = REASONS.index(reason)
        name = f' {Path(filename).name}' if filename else ''
        super().__init__(f'Invalid or constant image{name} ({_DETAIL[reason]}).')


def check_pixels(array, filename=''):
    if array.ndim != 2 or not array.size or array.dtype.kind not in 'fiu':
        raise ValueError('Expected a nonempty real-valued micrograph plane.')
    # Range, not standard deviation. The mean of a constant float32 image
    # can round away from the constant. No absolute floor on weak signals.
    if array.dtype.kind == 'f' and array.itemsize == 2:
        # Native half-precision movies can be hundreds of MiB. Cast only
        # short strips for vectorized reductions, including discarded edges.
        step = max(1, (1 << 20) // array.shape[1])
        lo, hi = math.inf, -math.inf
        for i in range(0, len(array), step):
            strip = np.asarray(array[i:i+step], dtype=np.float32)
            a, b = float(strip.min()), float(strip.max())
            if not math.isfinite(a) or not math.isfinite(b):
                raise UnusableImage('nonfinite', filename)
            lo, hi = min(lo, a), max(hi, b)
    else:
        lo, hi = float(array.min()), float(array.max())
    check_range(lo, hi, filename)


def check_range(lo, hi, filename=''):
    """Validate the native range after a bounded, strip-wise read."""
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise UnusableImage('nonfinite', filename)
    if lo == hi:
        raise UnusableImage('constant', filename)
    if hi - lo <= 4 * float(np.finfo(np.float32).eps) * max(abs(lo), abs(hi)):
        raise UnusableImage('near_constant', filename)
