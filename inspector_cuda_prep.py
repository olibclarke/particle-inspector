"""Optional bounded CUDA binning and crops. The caller owns the CuPy context and pool."""
from functools import lru_cache
import math
import shutil

import numpy as np


_SIDE = 96
_THREADS = 256


def _supported(plane, count, width):
    # Two full float32 buffers (32 MiB together), at most 4.5 MiB of crops.
    return (isinstance(plane, np.ndarray) and plane.ndim == 2 and plane.dtype == np.float32
            and 0 < plane.nbytes <= 16 << 20 and 1 <= count <= 128 and 0 < width <= 768)


def eligible(plane, count, width):
    """Prefer CPU for isolated picks and sparsely sampled large fields."""
    return (_supported(plane, count, width) and count >= 8
            and 8 * count * max(width, _SIDE) ** 2 >= plane.size)


def _taps(step):
    """Positive half of SciPy's symmetric order-zero filter, including its center."""
    if step <= 1.05:
        return None
    sigma = .5 * math.sqrt(step * step - 1)
    radius = int(4 * sigma + .5)
    weights = np.exp(-.5 / (sigma * sigma) * np.arange(-radius, radius + 1) ** 2)
    return (weights / weights.sum())[radius:]


_SOURCE = r"""
#include <cuda_fp16.h>

__device__ float pair_sum(unsigned int packed) {
    return __half2float(__ushort_as_half((unsigned short)packed)) +
           __half2float(__ushort_as_half((unsigned short)(packed >> 16)));
}

extern "C" __global__ void bin_half(const half *src, float *dst, int size,
                                    int width, int cols, int factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int x = i % cols, y = i / cols;
    // One thread owns each output pixel. Match the CPU's order within
    // each row (pairwise for eight columns), then sum the rows in order.
    float total = 0.f;
    if (factor == 8 && width % 8 == 0) {
        // Each native row of the bin is one aligned 16-byte load.
        const uint4 *row = reinterpret_cast<const uint4 *>(src) + 8*y*cols + x;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 v = row[j*cols];
            total += (pair_sum(v.x) + pair_sum(v.y)) + (pair_sum(v.z) + pair_sum(v.w));
        }
    } else {
        for (int j = 0; j < factor; ++j) {
            const half *row = src + (y*factor+j)*width + x*factor;
            float sum = __half2float(row[0]) + __half2float(row[1]);
            if (factor == 8) {
                sum += __half2float(row[2]) + __half2float(row[3]);
                sum += (__half2float(row[4]) + __half2float(row[5])) +
                       (__half2float(row[6]) + __half2float(row[7]));
            } else {
                for (int k = 2; k < factor; ++k) sum += __half2float(row[k]);
            }
            total += sum;
        }
    }
    dst[i] = __fdiv_rn(total, (float)(factor * factor));
}

// Half-sample symmetric boundary, including axes shorter than the filter.
__device__ int reflect_index(int i, int n) {
    if (i < 0) i = -1 - i;
    if (i >= 2*n) i %= 2*n;
    return i < n ? i : 2*n - 1 - i;
}

extern "C" __global__ void smooth(const float *src, float *dst, int size,
                                  int length, int stride, const double *taps, int radius) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int pos = stride == 1 ? i % length : i / stride;
    // Match ndimage.correlate1d: center first, then symmetric pairs from
    // the outside in, with double accumulation and a float store per axis.
    double result = (double)src[i] * taps[0];
    for (int k = radius; k > 0; --k) {
        int a = pos - k, b = pos + k;
        if (a < 0) a = reflect_index(a, length);
        if (b >= length) b = reflect_index(b, length);
        double pair = (double)src[i + (a - pos)*stride] + (double)src[i + (b - pos)*stride];
        result += pair * taps[k];
    }
    dst[i] = (float)result;
}

extern "C" __global__ void sample(const float *src, const double *axes, float *dst,
                                  int h, int w, int size, int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    axes += 2 * side * (i / (side * side));
    double x = axes[i % side], y = axes[side + (i / side) % side];
    int u = (int)floor(x), v = (int)floor(y);
    double wx = 1.0 - (x - u), wy = 1.0 - (y - v);
    int x0 = min(max(u, 0), w-1), x1 = min(max(u+1, 0), w-1);
    int y0 = min(max(v, 0), h-1)*w, y1 = min(max(v+1, 0), h-1)*w;
    // Apply the row weight before the column weight, as in map_coordinates.
    double t = src[y0+x0] * wy * wx;
    t += src[y0+x1] * wy * (1.0-wx);
    t += src[y1+x0] * (1.0-wy) * wx;
    t += src[y1+x1] * (1.0-wy) * (1.0-wx);
    dst[i] = (float)t;
}
"""


@lru_cache(maxsize=1)
def _kernels(cp):
    module = cp.RawModule(code=_SOURCE, options=('--fmad=false',),
                          backend='nvcc' if shutil.which('nvcc') else 'nvrtc')
    return module.get_function('smooth'), module.get_function('sample'), module.get_function('bin_half')


def _grid(size):
    return ((size + _THREADS - 1) // _THREADS,)


def _upload(cp, array):
    device = cp.empty(array.shape, dtype=array.dtype)
    device.set(np.ascontiguousarray(array))
    return device


def bin_strip(cp, strip, factor):
    """Average a complete strip of native half-precision rows in float32.

    Discard incomplete rightmost columns without changing the native stride.
    At most 16 MiB input and 8 MiB output reside on the device at once.
    """
    if (not isinstance(strip, np.ndarray) or strip.ndim != 2 or strip.dtype != np.float16
            or not strip.flags.c_contiguous or not 0 < strip.nbytes <= 16 << 20
            or not isinstance(factor, (int, np.integer)) or not 2 <= factor <= 8):
        raise ValueError('Expected a contiguous float16 strip up to 16 MiB and bin factor 2 to 8.')
    factor = int(factor)
    h, w = strip.shape
    bh, bw = h // factor, w // factor
    if h % factor or not bw:
        raise ValueError('Expected complete groups of native rows and at least one whole bin.')
    if bw == 1:
        # NumPy can collapse both reduction axes for a one-column result.
        return strip[:, :factor].reshape(bh, factor, 1, factor).mean((1, 3), dtype=np.float32)
    _, _, kernel = _kernels(cp)
    src = _upload(cp, strip)
    dst = cp.empty((bh, bw), dtype=np.float32)
    kernel(_grid(dst.size), (_THREADS,),
           (src, dst, np.int32(dst.size), np.int32(w), np.int32(bw), np.int32(factor)))
    return cp.asnumpy(dst)


def crop_batch(cp, plane, centers, width):
    """Return scoring crops in input order, or None outside the bounded path.

    All picks share one width. The CPU crops include padding beyond the filter
    support, so filtering the registered field once gives the same samples.
    The unchanged CPU descriptor and measurement code consumes the host array.
    """
    n = len(centers)
    if not _supported(plane, n, width):
        return None
    h, w = plane.shape
    xy = np.asarray(centers, dtype=np.float64)
    limits = np.array([w, h]) - .5
    if xy.shape != (n, 2) or not np.all((xy >= -.5) & (xy < limits)):
        raise ValueError('Expected particle centers inside the registered field.')
    step = width / _SIDE
    offsets = (np.arange(_SIDE) - (_SIDE - 1) / 2) * step
    axes = np.ascontiguousarray(xy[:, :, None] + offsets)
    taps = _taps(step)
    smooth, sample, _ = _kernels(cp)
    src = _upload(cp, plane)
    if taps is not None:
        weights = _upload(cp, taps)
        tmp = cp.empty_like(src)
        for a, b, length, stride in ((src, tmp, h, w), (tmp, src, w, 1)):
            smooth(_grid(src.size), (_THREADS,),
                   (a, b, np.int32(src.size), np.int32(length), np.int32(stride),
                    weights, np.int32(len(taps) - 1)))
    dst = cp.empty((n, _SIDE, _SIDE), dtype=np.float32)
    sample(_grid(dst.size), (_THREADS,),
           (src, _upload(cp, axes), dst, np.int32(h), np.int32(w),
            np.int32(dst.size), np.int32(_SIDE)))
    crops = cp.asnumpy(dst)
    # Keep NumPy's exact float32 summation order for partially visible picks.
    outside = (axes < -.5) | (axes >= limits[:, None])
    for i in np.flatnonzero(outside.any(axis=(1, 2))):
        outer = outside[i, 1, :, None] | outside[i, 0, None, :]
        tile = crops[i]
        tile[outer] = tile[~outer].mean() if not outer.all() else 0.
    return crops
