"""Host tests plus an explicit --cuda-device PCI_ID check of the real helper."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import correlate1d, map_coordinates

import inspector_cuda_prep as prep
from cs_bridge import _bin_raw
from inspector_images import _crop
from inspector_rank import describe


def check_bin(cp, run=prep.bin_strip):
    """Check both GPU paths on finite half values spanning the full exponent range."""
    rng = np.random.default_rng(672)
    cases = [(factor, 37, width) for factor in range(2, 9)
             for width in (factor * 2, factor * 83 + 1)]
    cases.append((8, 80, 11520))
    for factor, rows, width in cases:
        bits = rng.integers(0, 65536, (rows * factor, width), dtype=np.uint16)
        strip = bits.view(np.float16)
        strip[~np.isfinite(strip)] = 0
        strip.setflags(write=False)
        expected = _bin_raw(strip, factor)
        actual = run(cp, strip, factor)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected, err_msg=f'factor {factor}, width {width}')
    return len(cases)


def check_cuda(cp, run=prep.crop_batch):
    """Compare every pixel, half-precision descriptor and measurement to SciPy."""
    rng = np.random.default_rng(672)
    plane = rng.normal(size=(377, 523)).astype(np.float32)
    xy = rng.uniform((-.5, -.5), (522.5, 376.5), size=(128, 2))
    xy[:6] = [(-.5, -.5), (522.4999, 376.4999), (191.5, 108.25),
              (0., 376.), (191.5, 108.25), (522., 0.)]
    cases = [(plane, xy[:9], width) for width in (63., 100.8, 100.81, 141.371, 216., 768.)]
    cases.extend([
        (plane, xy, 151.375),
        (plane[:, ::-1] + np.float32(10000), xy[:9], 205.21),
        (plane[:, ::-1], xy[1:2], 123.),
        (plane[:3, :1], np.array([[0., 1.]]), 400.),
        (np.ones((97, 99), np.float32), np.array([[49., 48.]]), 143.),
    ])
    for field, centers, width in cases:
        original = field.copy()
        expected = np.stack([_crop(field, center, width, 96, False) for center in centers])
        actual = run(cp, field, centers, width)
        np.testing.assert_array_equal(field, original)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected, err_msg=f'crop width {width}')
        vectors, columns = describe(actual)
        ref, stats = describe(expected)
        np.testing.assert_array_equal(vectors, ref)
        for name, values in stats.items():
            np.testing.assert_array_equal(columns[name], values, err_msg=name)
    return sum(len(centers) for _, centers, _ in cases)


class CropBatchTests(unittest.TestCase):
    def test_bin_limits_and_single_column(self):
        a = np.arange(64, dtype=np.float16).reshape(8, 8)
        for src, factor in ((a, 1), (a, 9), (a, 4.), (a, 3), (a.T, 4), (a[:0], 2),
                            (a[:1], 2), (a.reshape(32, 2), 4), (a.astype('f4'), 2),
                            (np.empty((2048, 4097), np.float16), 2)):
            with self.assertRaises(ValueError):
                prep.bin_strip(None, src, factor)
        for factor in range(2, 9):
            src = np.arange(2 * factor * (factor+1), dtype=np.float16).reshape(2 * factor, -1)
            np.testing.assert_array_equal(prep.bin_strip(None, src, factor), _bin_raw(src, factor))

    def test_bin_launch_geometry_on_host(self):
        cp = SimpleNamespace(empty=np.empty, asnumpy=np.asarray)

        def bin_half(grid, block, args):
            src, out, size, width, cols, factor = args
            self.assertGreaterEqual(grid[0]*block[0], size)
            self.assertEqual(src.shape[1], width)
            self.assertEqual((out.size, out.shape[1]), (size, cols))
            cells = src[:, :cols*factor].reshape(len(out), factor, cols, factor)
            out[:] = cells.mean((1, 3), dtype=np.float32)

        with patch.object(prep, '_kernels', return_value=(None, None, bin_half)), \
                patch.object(prep, '_upload', side_effect=lambda cp, arr: arr):
            self.assertEqual(check_bin(cp), 15)

    def test_sparse_and_oversize_batches(self):
        a = np.zeros((100, 120), np.float32)
        self.assertTrue(prep.eligible(a, 8, 96))
        self.assertTrue(prep.eligible(a, 128, 768))
        self.assertFalse(prep.eligible(a, 7, 192))
        large = np.broadcast_to(a[0, 0], (2048, 2048))
        self.assertFalse(prep.eligible(large, 8, 144))
        self.assertTrue(prep.eligible(large, 64, 144))
        for field, count, width in ((a, 0, 96), (a, 129, 96), (a, 8, 769),
                                    (a, 8, np.nan), (a, 8, 0), (a[:0], 8, 96),
                                    (a.astype(np.float64), 8, 96),
                                    (np.broadcast_to(a[0, 0], (2048, 2049)), 64, 144)):
            self.assertFalse(prep.eligible(field, count, width))
            self.assertIsNone(prep.crop_batch(None, field, [(1., 1.)]*count, width))
        for bad in [[(-.6, 1.)], [(np.nan, 0.)], [(1., 99.5)], [(4.,)]]:
            with self.assertRaises(ValueError):
                prep.crop_batch(None, a, bad, 120)

    def test_geometry_and_padding_on_host(self):
        # Exercise the host-side control flow without importing any GPU library.
        cp = SimpleNamespace(asarray=np.array, empty=np.empty, empty_like=np.empty_like,
                             asnumpy=np.asarray)

        def smooth(grid, block, args):
            src, out, size, length, stride, taps, radius = args
            self.assertGreaterEqual(grid[0]*block[0], size)
            axis = 0 if stride == src.shape[1] and length == src.shape[0] else 1
            self.assertEqual(len(taps), radius + 1)
            correlate1d(src, np.r_[taps[:0:-1], taps], axis=axis, output=out)

        def sample(grid, block, args):
            src, axes, out, h, w, size, side = args
            self.assertGreaterEqual(grid[0]*block[0], size)
            self.assertEqual((h, w), src.shape)
            self.assertEqual(out.shape[1:], (side, side))
            for tile, (x, y) in zip(out, axes, strict=True):
                coords = np.broadcast_arrays(y[:, None], x[None, :])
                map_coordinates(src, coords, output=tile, order=1, mode='nearest', prefilter=False)

        with patch.object(prep, '_kernels', return_value=(smooth, sample, None)), \
                patch.object(prep, '_upload', side_effect=lambda cp, arr: cp.asarray(arr)):
            self.assertGreater(check_cuda(cp), 128)


def check_device(bus):
    """Run small bounded jobs and fail explicitly if CPU fallback was used."""
    from inspector_cuda import Accelerator, POOL
    from inspector_rank import rank

    acc = Accelerator(bus, prepare=True)
    try:
        with acc._lock:
            bins = check_bin(None, lambda _, strip, factor: acc._request('bin', strip, factor))
            crops = check_cuda(None, lambda _, a, xy, width: acc._request('crop', a, xy, width))
        rng = np.random.default_rng(397)
        vectors = rng.normal(size=(2061, 16, 16, 2)).astype('f2')
        vectors[0] = 0
        vectors[5] = vectors[1]
        peak = 0.
        for p, m in [(1, 1), (3, 5), (32, 64)]:
            positive, negative = list(range(1, p+1)), list(range(p+1, m+1))
            expected = rank(vectors, positive, negative)
            actual = acc.rank(vectors, positive, negative)
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
            peak = max(peak, float(np.max(np.abs(actual-expected))))
        if acc.score_rows != 3*len(vectors) or not 0 < acc.peak_pool <= POOL:
            raise RuntimeError('CUDA was unavailable or exceeded the allocation limit.')
        print(f'{bins} binning cases, {crops} crops and {acc.score_rows} scores passed. '
              f'Max score difference {peak:.3g}. Peak pool {acc.peak_pool:,} bytes.')
    finally:
        acc.close()


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == '--cuda-device':
        check_device(sys.argv[2])
    else:
        unittest.main()
