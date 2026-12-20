"""CPU ranking for existing particle centres, adapted from Live Picker.

Images cover 1.5 particle diameters. Descriptors retain the first 16 angular
harmonics of each radial bin. This makes a 64-angle NCC search possible with
1 KiB of cached data per particle. All preprocessing is independent per row.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter


SIDE = 96
ANGLES = 64
RADII = 16
HARMONICS = 16
DESCRIPTOR_SHAPE = (HARMONICS, RADII, 2)
DESCRIPTOR_DTYPE = np.float16
DEFAULT_RADII = (0.30, 0.38, 0.50, 0.57, 0.70)
RADIAL = ("Interior − shell", "Interior − background", "Shell − background", "Background SD")
SHAPE = ("Signal offset (% D)", "Outer signal fraction", "Gradient coherence", "Peak contrast (σ)")
METRICS = RADIAL + SHAPE
MAX_EXAMPLES = 64
_CENTER = (SIDE - 1) / 2
_DIAMETER = SIDE / 1.5
_BATCH = 128
_RIDGE = 0.05


def _polar_grid():
    """Bilinear interpolation table and tapered polar area weights."""
    theta = np.arange(ANGLES)[:, None] * (2 * np.pi / ANGLES)
    r = (np.arange(RADII) + 0.5) * (0.70 / RADII)
    y = _CENTER + np.sin(theta) * r * _DIAMETER
    x = _CENTER + np.cos(theta) * r * _DIAMETER
    j, i = y.astype(np.intp), x.astype(np.intp)
    v, u = y - j, x - i
    base = j * SIDE + i
    terms = ((base, (1 - v) * (1 - u)), (base + 1, (1 - v) * u),
             (base + SIDE, v * (1 - u)), (base + SIDE + 1, v * u))
    taper = 0.5 + 0.5 * np.cos(np.pi * np.clip((r - 0.49) / 0.21, 0, 1))
    weights = r * taper**2
    return tuple((idx, coeff.astype(np.float32)) for idx, coeff in terms), weights


_TERMS, _WEIGHTS = _polar_grid()
_AXIS = (np.arange(SIDE) - _CENTER) / _DIAMETER
_R = np.hypot(_AXIS[:, None], _AXIS)

# Sample the already smoothed NCC image at the centers of 3 x 3 cells.
# Fixed physical regions give the same definition at every input sampling.
_SMALL_R = _R[1::3, 1::3]
_DISK = _SMALL_R < .70
_BACKGROUND = _SMALL_R[_DISK] >= .57
_FRINGE = _SMALL_R[_DISK] >= .50
_GX, _GY = np.meshgrid(_AXIS[1::3], _AXIS[1::3])
_DX, _DY = _GX[_DISK], _GY[_DISK]


def _regions(radii):
    r = np.asarray(radii, dtype=np.float64)
    if (r.shape != (5,) or not np.isfinite(r).all() or not 0 < r[0] or
            r[-1] > 0.75 or np.any(np.diff(r) < 0)):
        raise ValueError("Use five increasing radii in (0, 0.75] particle diameters.")
    masks = (_R < r[0], (_R >= r[1]) & (_R < r[2]), (_R >= r[3]) & (_R < r[4]))
    if not all(mask.any() for mask in masks):
        raise ValueError("Each radial region must contain pixels at this sampling.")
    return masks


def _contrasts(images, regions):
    inside, shell, outside = regions
    core = images[:, inside].mean(axis=1, dtype=np.float64)
    ring = images[:, shell].mean(axis=1, dtype=np.float64)
    background = images[:, outside]
    base = background.mean(axis=1, dtype=np.float64)
    sd = background.std(axis=1, dtype=np.float64)
    # A constant exterior occurs with clipped, synthetic or padded fields.
    # Bound near-zero denominators and keep a flat crop at zero contrast.
    scale = np.maximum(sd, 0.1 * images.std(axis=(1, 2), dtype=np.float64))
    scale[scale == 0] = 1
    return (core - ring) / scale, (core - base) / scale, (ring - base) / scale, sd


def _shape(smooth):
    """Unsigned, offset- and polarity-invariant context measurements.

    Include the surroundings out to 0.70 D so a strong neighboring feature
    can displace the centroid. This is a review cue, never a center correction.
    """
    small = smooth[:, 1::3, 1::3]
    pixels = small[:, _DISK].astype(np.float64)
    background = pixels[:, _BACKGROUND]
    weights = np.abs(pixels - background.mean(axis=1, keepdims=True))
    total = weights.sum(axis=1)
    total[total == 0] = 1
    x = np.einsum('ij,j->i', weights, _DX)
    y = np.einsum('ij,j->i', weights, _DY)
    offset = 100 * np.hypot(x, y) / total
    outer = weights[:, _FRINGE].sum(axis=1) / total
    scale = np.maximum(background.std(axis=1), .1 * pixels.std(axis=1))
    scale[scale == 0] = 1
    peak = weights.max(axis=1) / scale

    # Structure tensor from central differences. The factor 1/2 cancels.
    mask = _DISK[1:-1, 1:-1]
    dx = (small[:, 1:-1, 2:] - small[:, 1:-1, :-2])[:, mask]
    dy = (small[:, 2:, 1:-1] - small[:, :-2, 1:-1])[:, mask]
    xx = np.einsum('ij,ij->i', dx, dx, dtype=np.float64)
    yy = np.einsum('ij,ij->i', dy, dy, dtype=np.float64)
    xy = np.einsum('ij,ij->i', dx, dy, dtype=np.float64)
    coherence = np.hypot(xx - yy, 2 * xy) / np.where(xx + yy > 0, xx + yy, 1)
    return offset, outer, coherence, peak


def _encode(images):
    # Rescale before filtering to keep the result independent of the detector's
    # offset and gain, including for nearly uniform images with a large DC term.
    x = images - images.mean(axis=(1, 2), keepdims=True, dtype=np.float64)
    peak = np.max(np.abs(x), axis=(1, 2), keepdims=True)
    x /= np.where(peak > 0, peak, 1)
    smooth = gaussian_filter(x.astype(np.float32), (0, 1.5, 1.5), mode="reflect")
    flat = smooth.reshape(len(images), -1)
    polar = np.zeros((len(images), ANGLES, RADII), dtype=np.float32)
    for index, coeff in _TERMS:
        polar += flat[:, index] * coeff
    mean = (polar * _WEIGHTS).sum(axis=(1, 2)) / (ANGLES * _WEIGHTS.sum())
    polar -= mean[:, None, None]
    polar *= np.sqrt(_WEIGHTS)
    # The omitted negative frequencies contribute the same energy as the
    # nonzero positive frequencies. Drop the Nyquist bin along with high modes.
    z = fft.rfft(polar, axis=1, norm="ortho")[:, :HARMONICS].copy()
    z[:, 1:] *= np.sqrt(2.0)
    out = z.view(np.float32).reshape(len(images), *DESCRIPTOR_SHAPE)
    norm = np.linalg.norm(out.reshape(len(out), -1), axis=1)
    out[norm < 1e-6] = 0
    out /= np.maximum(norm, 1e-6)[:, None, None, None]
    return out, _shape(smooth)


def describe(crops, *, radii=DEFAULT_RADII):
    """Return descriptors and sortable image metrics for N × 96 × 96 crops.

    radii are the interior limit, two shell bounds and two background bounds
    in particle diameters. Signed contrasts use the original intensity polarity
    and exterior SD units, with a floor of 10% of the whole-crop SD. Background
    SD itself is in input units. Changes to the radii leave NCC unchanged.
    """
    images = np.asarray(crops)
    if images.ndim != 3 or images.shape[1:] != (SIDE, SIDE) or images.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric N × 96 × 96 array of particle crops.")
    regions = _regions(radii)
    descriptors = np.empty((len(images), *DESCRIPTOR_SHAPE), dtype=DESCRIPTOR_DTYPE)
    metrics = {name: np.empty(len(images), dtype=np.float32) for name in METRICS}
    for start in range(0, len(images), _BATCH):
        sl = slice(start, start + _BATCH)
        block = np.asarray(images[sl], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError("Particle crops must contain finite intensities.")
        descriptors[sl], shape = _encode(block)
        for name, column in zip(METRICS, _contrasts(block, regions) + shape, strict=True):
            metrics[name][sl] = column
    return descriptors, metrics


def example_indices(n, positive, negative):
    """Validate example rows for n particles. Return (positive-first indices, positive count)."""
    p, q = list(positive), list(negative)
    ids = p + q
    if not p or len(ids) > MAX_EXAMPLES:
        raise ValueError("Provide a positive example and up to 64 examples in total.")
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n
            for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Examples must be distinct particle row indices within the dataset.")
    return np.asarray(ids, dtype=np.intp), len(p)


def _checked(descriptors):
    z = np.asarray(descriptors)
    if z.ndim != 4 or z.shape[1:] != DESCRIPTOR_SHAPE or z.dtype.kind != "f":
        raise ValueError(f"Expected floating-point descriptors with trailing shape {DESCRIPTOR_SHAPE}.")
    return z


def _decode(block):
    # Re-normalize after float16 storage. Always copy before changing the data,
    # including when the source is a read-only float32 memmap.
    a = np.array(block, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(a).all():
        raise ValueError("Cached descriptors contain non-finite values.")
    norm = np.linalg.norm(a.reshape(len(a), -1), axis=1)
    a /= np.where(norm > 0, norm, 1)[:, None, None, None]
    return a.view(np.complex64).reshape(len(a), HARMONICS, RADII)


def _references(examples):
    refs = _decode(examples).conj().transpose(1, 0, 2)
    # irfft reconstructs both signs, so halve the paired frequencies.
    refs[1:] *= 0.5
    return refs


def _ncc(refs, candidates):
    """Evaluate each truncated angular correlation at 64 rotations."""
    cross = refs @ _decode(candidates).transpose(1, 2, 0)
    corr = fft.irfft(cross, n=ANGLES, axis=0, norm="forward")
    return np.clip(corr.max(axis=0), -1, 1)


def _blocks(z, refs):
    # At most 16,384 example/candidate pairs or 4,096 descriptors per block.
    step = min(4096, 16384 // refs.shape[1])
    for start in range(0, len(z), step):
        sl = slice(start, min(start + step, len(z)))
        yield sl, _ncc(refs, z[sl])


def similarities(descriptors, reference_indices):
    """Return an exemplar-by-particle float32 NCC matrix for caching or replay."""
    z = _checked(descriptors)
    ids, _ = example_indices(len(z), reference_indices, ())
    result = np.empty((len(ids), len(z)), dtype=np.float32)
    for sl, values in _blocks(z, _references(z[ids])):
        result[:, sl] = values
    return result


def _fit(marked, p):
    """Fit a unit score gap between every marked positive and counterexample."""
    if marked is None:
        return np.full(p, 1 / p)
    basis = marked.T.astype(np.float64)
    d = (basis[:p, None, :] - basis[None, p:, :]).reshape(-1, len(marked))
    return np.linalg.solve(d.T @ d + np.eye(len(marked)) * (_RIDGE * len(d)), d.sum(axis=0))


def _score(values, weights, p):
    # Keep a best-view term for positives with distinct poses.
    return (0.5 * (values[:p].max(axis=0) + weights @ values)).astype(np.float32)


def fit_score(similarity_to_examples, positive, negative):
    """Replay scores from similarities(descriptors, positive + negative).

    Rows must be in the given example order. Indices refer to particle columns.
    """
    values = np.asarray(similarity_to_examples)
    if values.ndim != 2 or values.dtype.kind != "f":
        raise ValueError("Expected a floating-point example-by-particle matrix.")
    ids, p = example_indices(values.shape[1], positive, negative)
    if values.shape[0] != len(ids):
        raise ValueError("Expected one similarity row per example, positives first.")
    weights = _fit(values[:, ids] if p < len(ids) else None, p)
    result = np.empty(values.shape[1], dtype=np.float32)
    for start in range(0, len(result), 4096):
        sl = slice(start, start + 4096)
        if not np.isfinite(values[:, sl]).all():
            raise ValueError("Expected finite example similarities.")
        result[sl] = _score(values[:, sl], weights, p)
    return result


class Scorer:
    """Fit once on example descriptors, positives first, then score incoming rows."""

    def __init__(self, example_vectors, positive_count):
        examples = _checked(example_vectors)
        if (isinstance(positive_count, bool) or not isinstance(positive_count, (int, np.integer))
                or not 1 <= positive_count <= len(examples) <= MAX_EXAMPLES):
            raise ValueError("Provide a positive example and up to 64 examples in total.")
        self._p = int(positive_count)
        self._refs = _references(examples)
        marked = _ncc(self._refs, examples) if self._p < len(examples) else None
        self._weights = _fit(marked, self._p)

    def score(self, candidate_vectors, *, on_batch=None):
        """Return float32 scores in candidate order. Report each completed slice."""
        z = _checked(candidate_vectors)
        scores = np.empty(len(z), dtype=np.float32)
        for sl, values in _blocks(z, self._refs):
            block = _score(values, self._weights, self._p)
            scores[sl] = block
            if on_batch is not None:
                on_batch(sl, block)
        return scores


def rank(descriptors, positive, negative, *, on_batch=None):
    """Rank with bounded memory and optional on_batch(slice, scores) updates."""
    z = _checked(descriptors)
    ids, p = example_indices(len(z), positive, negative)
    return Scorer(z[ids], p).score(z, on_batch=on_batch)
