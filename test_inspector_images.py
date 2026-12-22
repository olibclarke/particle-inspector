"""Local image and Live Picker manifest checks, independent of a CS login."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock
import unittest
from unittest.mock import Mock, patch

import mrcfile
import numpy as np
from PIL import Image

from inspector_images import Images, _class_crop, checked_center, load_preview, variable_metrics
from cs_bridge import ClassStack
from teach_display import render


def unpack(data, n):
    result = []
    for _ in range(n):
        assert len(data) >= 4
        size = int.from_bytes(data[:4], 'little')
        assert size <= len(data) - 4
        result.append(data[4:4+size])
        data = data[4+size:]
    assert not data
    return result


def decode(data):
    with Image.open(BytesIO(data)) as image:
        assert image.format == 'PNG'
        return np.array(image)


def fixture():
    y, x = np.mgrid[:241, :321].astype(np.float32)
    a = x + 10 * y
    planes = [a, 10000 + a]
    reads = []

    def read(index, kind):
        reads.append((index, kind))
        return planes[index] * (1 if kind == 'raw' else -1)

    src = dict(images=[dict(shape=a.shape, psize_A=pixel) for pixel in (1., 2.)],
               fields=np.array([0, 1, 0, 0]), diameter=64.,
               xy=np.array([[80.25, 80.75], [80.25, 80.75], [190., 170.], [0., 0.]]),
               read=read, sources=['raw', 'denoised'])
    return src, reads


class ImageTests(unittest.TestCase):
    def test_class_stack_fetches_one_file_and_recovers_after_it_disappears(self):
        data = np.arange(3*16*16, dtype='f').reshape(3, 16, 16)
        with TemporaryDirectory() as root:
            def download(name, target):
                self.assertEqual(name, 'job/classes.mrc')
                with mrcfile.new(target, data=data):
                    pass
            project = Mock(dir=root, download_file=Mock(side_effect=download))
            read = ClassStack(project, None)
            first = dict(file='job/classes.mrc', native_shape=[16, 16], idx=1)
            np.testing.assert_array_equal(read(first), data[1])
            np.testing.assert_array_equal(read(dict(first, idx=2)), data[2])
            with self.assertRaisesRegex(ValueError, 'index'):
                read(dict(first, idx=5))
            project.download_file.assert_called_once()
            cached = project.download_file.call_args.args[1]
            cached.unlink()
            with self.assertRaises(OSError):
                read(first)
            np.testing.assert_array_equal(read(first), data[1])
            self.assertEqual(project.download_file.call_count, 2)

    def test_class_pose_sign_and_pixel_size(self):
        # A class landmark 10 Å to the right rotates up by 90 degrees.
        plane = np.zeros((41, 41), dtype='f')
        plane[20, 25] = 1
        for pose, offset, loc in [(0, (0, 0), (32, 42)),
                                  (np.pi / 2, (0, 0), (22, 32)),
                                  (np.pi / 2, (4, -2), (24, 28)),
                                  (-np.pi / 2, (0, 0), (42, 32))]:
            tile = _class_crop(plane, pose, offset, pixel=2., width_A=65., side=65)
            self.assertEqual(np.unravel_index(tile.argmax(), tile.shape), loc)
            self.assertEqual(tile[0, 0], 0.)

    def test_class_reference_tracks_the_crop_without_double_shifting(self):
        src, reads = fixture()
        y, x = np.indices((65, 65))
        plane = np.exp(-((x-32)**2+(y-32)**2)/30.).astype('f')
        info = dict(file='classes.mrc', idx=14, native_shape=[65, 65], native_psize_A=1.)
        assignment = dict(class_id=14, pose=1., shift_A=[8., -4.], info=info)
        seen = []
        src.update(class2d=lambda i: assignment, class_origins=src['xy'],
                   read_class=lambda info: seen.append(info) or plane)
        images = Images(src)
        # Field 1 is sampled at 2 Å/px. The current crop width is 64 Å.
        current = src['xy'][1]
        aligned = current - [4., -2.]
        def centroid(center):
            _, png = images.class_average(1, 1., center)
            weights = np.maximum(127. - decode(png), 0.)
            return np.average(np.indices(weights.shape).reshape(2, -1), axis=1, weights=weights.ravel())
        np.testing.assert_allclose(centroid(current), [143.5, 95.5], atol=.25)
        src['positions'] = {'2D': src['xy'] - [4., -2.]}
        np.testing.assert_allclose(centroid(aligned), [127.5, 127.5], atol=.25)
        np.testing.assert_allclose(centroid(aligned + [1., 3.]), [103.5, 119.5], atol=.25)
        self.assertEqual(seen, [info])
        self.assertEqual(reads, [])

    @contextmanager
    def hold_reads(self, kind, n):
        """Block each source read until released, observing requests in queue order."""
        started, registered = Queue(), Event()
        release = [Event() for _ in range(n)]
        plane = np.arange(128**2, dtype=np.float32).reshape(128, 128)

        def read(i, source):
            started.put(i)
            if not release[i].wait(5):
                raise TimeoutError('source read was not released')
            return plane

        viewer = Images(dict(images=[dict(shape=plane.shape, psize_A=1.)]*n, sources=[kind],
                             read=read, fields=np.arange(n), diameter=64., xy=np.full((n, 2), 64.)))
        alternate = copy(viewer)
        request = viewer._reads.request

        def observe(key, owner):
            request(key, owner)
            registered.set()

        def prepare(i):
            with alternate.preparing():
                return alternate.crops([i], kind)

        with patch.object(viewer._reads, 'request', observe), ThreadPoolExecutor(n+2) as pool:
            jobs = []

            def submit(i, gallery=False):
                registered.clear()
                job = pool.submit(viewer.field, i, kind) if gallery else pool.submit(prepare, i)
                jobs.append(job)
                self.assertTrue(registered.wait(2))
                return job

            try:
                yield viewer, submit, started, release
            finally:
                for event in release:
                    event.set()
            for job in jobs:
                job.result(2)
        self.assertFalse(viewer._reads.waiting or viewer._reads.active or viewer._loading)

    def test_denoised_worker_limit_updates_across_coordinate_views(self):
        with self.hold_reads('denoised', 9) as (viewer, submit, started, release):
            self.assertEqual(viewer.workers, 4)
            for invalid in (None, True, 4., '8', 0, 9):
                with self.assertRaises(ValueError):
                    viewer.workers = invalid
            scans = [submit(i) for i in range(9)]
            self.assertEqual({started.get(timeout=2) for _ in range(4)}, set(range(4)))
            self.assertTrue(started.empty())
            viewer.workers = 8
            self.assertEqual({started.get(timeout=2) for _ in range(4)}, set(range(4, 8)))
            self.assertTrue(started.empty())
            # Existing reads finish. New requests must respect the lower limit.
            viewer.workers = 4
            for i in range(4):
                release[i].set()
                scans[i].result(2)
            self.assertTrue(started.empty())
            release[4].set()
            self.assertEqual(started.get(timeout=2), 8)

    def test_gallery_prioritizes_new_and_coalesced_reads_under_raw_limit(self):
        with self.hold_reads('raw', 5) as (viewer, submit, started, release):
            viewer.workers = 8
            for i in range(4):
                submit(i)
            self.assertEqual({started.get(timeout=2) for _ in range(2)}, {0, 1})
            # Field 3 already has a queued owner. Field 4 is a fresh request.
            # Both must come before field 2, without ever exceeding two reads.
            joined = submit(3, gallery=True)
            new = submit(4, gallery=True)
            self.assertTrue(started.empty())
            release[0].set()
            release[1].set()
            self.assertEqual({started.get(timeout=2) for _ in range(2)}, {3, 4})
            self.assertTrue(started.empty())
            release[3].set()
            release[4].set()
            self.assertEqual(started.get(timeout=2), 2)
            for job in (joined, new):
                self.assertEqual(decode(job.result(2)).shape, (128, 128))
        self.assertTrue(started.empty())

    def test_preparation_stop_is_checked_per_field_and_scoped(self):
        src, reads = fixture()
        viewer = Images(src)

        def check_stop():
            if reads:
                raise InterruptedError()

        with self.assertRaises(InterruptedError), viewer.preparing(check_stop):
            viewer.crops([0, 2, 1], 'raw')
        self.assertEqual(reads, [(0, 'raw')])
        self.assertFalse(viewer._loading)
        viewer.crops([1], 'raw')
        self.assertEqual(reads, [(0, 'raw'), (1, 'raw')])

    def test_batched_tiles_share_fields_and_respect_every_parameter(self):
        src, reads = fixture()
        viewer = Images(src)
        reference = Images(fixture()[0])
        # Even when fields cannot fit in the cache, a batch reads each once.
        viewer.planes.limit = viewer.displays.limit = viewer.pngs.limit = 0
        items = [[0], [1], [2, 123.25, 34.75], [3], [0], [2], [1, 80.25, 80.75]]
        for kind, lp, contrast, scale in [('raw', 0, 1., 1.5), ('denoised', 20, 2., 2.2)]:
            expected = [reference.tile(row, kind, lp, contrast, scale, center=xy or None)
                        for row, *xy in items]
            body = dict(items=items, kind=kind, lp=lp, contrast=contrast, scale=scale)
            reads.clear()
            with patch('inspector_images.render', wraps=render) as draw:
                self.assertEqual(unpack(viewer.tiles(body), len(items)), expected)
                self.assertEqual(draw.call_count, 5)
            self.assertEqual(reads, [(0, kind), (1, kind)])
            self.assertEqual(viewer.pngs.used, 0)

    def test_batch_validation_before_io(self):
        src, reads = fixture()
        viewer = Images(src)
        body = dict(kind='raw', lp=0., contrast=1., scale=1.5, items=[[0]])
        self.assertEqual(viewer.tile_batch, 16)
        for invalid in [None, [], {}, dict(body, items=[]), dict(body, items='0'),
                        dict(body, items=[[0]]*17), dict(body, kind='bad'), dict(body, kind=[]),
                        dict(body, lp=1.), dict(body, lp=float('nan')), dict(body, lp='0'),
                        dict(body, contrast=True), dict(body, contrast=.1),
                        dict(body, scale=False), dict(body, scale=float('inf'))]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                viewer.tiles(invalid)
        invalid = [[], '1', None, [0, 1], [0, 1, 2, 3], [None], [-1], [4], [True], [1.],
                   [0, 0, None], [0, 0, True], [0, 0, 250], [0, -.6, 0], [0, float('nan'), 1], [[0]]]
        self.assertEqual(viewer.tiles(dict(body, items=invalid)), bytes(4 * len(invalid)))
        self.assertEqual(reads, [])

    def test_batch_missing_field_retains_cached_rows_and_retries_only_misses(self):
        src, reads = fixture()
        viewer = Images(src)
        viewer.planes.limit = viewer.displays.limit = 0
        cached = viewer.tile(0, 'raw')
        body = dict(kind='raw', lp=0, contrast=1, scale=1.5, items=[[2], [1], [-1], [0], [3]])
        read = src['read']

        def fail_first(index, kind):
            if index == 0:
                raise OSError('broken field')
            return read(index, kind)

        with patch.dict(src, read=fail_first):
            tiles = unpack(viewer.tiles(body), 5)
        self.assertEqual(tiles, [b'', viewer.tile(1, 'raw'), b'', cached, b''])
        self.assertEqual(reads, [(0, 'raw'), (1, 'raw')])
        good = unpack(viewer.tiles(body), 5)
        self.assertEqual(good, [viewer.tile(2, 'raw'), tiles[1], b'', cached, viewer.tile(3, 'raw')])
        self.assertEqual(unpack(viewer.tiles(body), 5), good)
        self.assertEqual(reads, [(0, 'raw'), (1, 'raw'), (0, 'raw')])
        self.assertFalse(viewer._loading)

    def test_batch_render_failure_does_not_poison_next_item_or_retry(self):
        src, _ = fixture()
        viewer = Images(src)
        body = dict(kind='raw', lp=0, contrast=1, scale=1.5, items=[[0], [2], [0]])
        reference = Images(fixture()[0])
        right = reference.tile(2, 'raw')
        with patch('inspector_images.render', side_effect=[OSError('encoder failed'), right]):
            self.assertEqual(unpack(viewer.tiles(body), 3), [b'', right, b''])
        left = reference.tile(0, 'raw')
        self.assertEqual(unpack(viewer.tiles(body), 3), [left, right, left])

    def test_batch_limit_allows_immediate_warm_hits(self):
        src, _ = fixture()
        viewer = Images(src)
        body = dict(kind='raw', lp=0, contrast=1, scale=1.5, items=[[0]])
        expected = viewer.tiles(body)
        three, overflow, release = Event(), Event(), Event()
        lock = Lock()
        active = 0

        def slow(*args):
            nonlocal active
            with lock:
                active += 1
                if active == 3:
                    three.set()
                if active > 3:
                    overflow.set()
            try:
                if not release.wait(5):
                    raise TimeoutError('render not released')
                return render(*args)
            finally:
                with lock:
                    active -= 1

        with patch('inspector_images.render', side_effect=slow), ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(viewer.tiles, dict(body, items=[[0, x, 90]])) for x in range(5)]
            try:
                self.assertTrue(three.wait(2))
                self.assertEqual(pool.submit(viewer.tiles, body).result(2), expected)
                self.assertFalse(overflow.wait(.1))
            finally:
                release.set()
            for job in jobs:
                self.assertEqual(decode(unpack(job.result(2), 1)[0]).shape, (176, 176))
        self.assertFalse(overflow.is_set())

    def test_field_png_eviction_is_independent_of_thumbnails(self):
        src, _ = fixture()
        viewer = Images(src)
        viewer.pngs.limit = len(viewer.tile(0, 'raw'))
        viewer.field_pngs.limit = len(viewer.field(0, 'raw'))
        viewer.field(1, 'raw')
        with patch('inspector_images.render', side_effect=AssertionError('lost cached thumbnail')):
            self.assertTrue(viewer.tile(0, 'raw'))
        viewer.tile(1, 'raw')
        for cache in (viewer.pngs, viewer.field_pngs):
            self.assertLessEqual(cache.used, cache.limit)
            self.assertLessEqual(len(cache.items), 1)

    def test_overlapping_batch_and_single_share_inflight_render(self):
        src, _ = fixture()
        viewer = Images(src)
        started, joined = Event(), Event()

        class ObservedFuture(Future):
            def result(self, timeout=None):
                joined.set()
                return super().result(timeout)

        def slow(*args):
            started.set()
            if not joined.wait(5):
                raise TimeoutError('thumbnail request did not join render')
            return render(*args)

        body = dict(kind='raw', lp=0, contrast=1, scale=1.5, items=[[2]])
        with patch('inspector_images.Future', ObservedFuture), patch('inspector_images.render', side_effect=slow) as draw:
            with ThreadPoolExecutor(2) as pool:
                pack = pool.submit(viewer.tiles, body)
                self.assertTrue(started.wait(2))
                tile = pool.submit(viewer.tile, 2, 'raw')
                self.assertEqual(unpack(pack.result(2), 1), [tile.result(2)])
                self.assertEqual(draw.call_count, 1)
        self.assertFalse(viewer._loading)

    def test_checked_center_uses_each_fields_pixel_edges(self):
        src, _ = fixture()
        src['images'][1]['shape'] = [45, 50]
        point = checked_center(src, np.int64(1), [np.float32(-.5), np.int64(44)])
        self.assertEqual(point, (-.5, 44.))
        self.assertTrue(all(isinstance(value, float) for value in point))
        self.assertEqual(checked_center(src, 0, np.array([320.49, 240.49])), (320.49, 240.49))
        for row in (False, -1, 4, 1.0, '0'):
            with self.subTest(row=row), self.assertRaises(ValueError):
                checked_center(src, row, (0, 0))
        for point in (None, 8, np.array(1), [(1,), (2,)], [], [1], [1, 2, 3],
                      '12', ('1', 2), (False, 0), (np.bool_(True), 1), (1j, 2),
                      (np.nan, 2), (1, np.inf), (-.51, 1), (0, -.51), (49.5, 0), (0, 44.5)):
            with self.subTest(point=point), self.assertRaises(ValueError):
                checked_center(src, 1, point)

    def test_sparse_center_overrides_are_shared_by_tile_and_scoring(self):
        src, reads = fixture()
        viewer = Images(src)
        original = src['xy'].copy()
        rows = [2, 0, 1, 0]
        overrides = {0: original[2].tolist(), 1: (90.5, 75.25)}
        for kind in src['sources']:
            first = viewer.tile(0, kind)
            changed = viewer.tile(0, kind, center=overrides[0])
            self.assertNotEqual(first, changed)
            self.assertEqual(changed, viewer.tile(2, kind))
            self.assertEqual(first, viewer.tile(0, kind))
            baseline = viewer.crops(rows, kind)
            moved = viewer.crops(rows, kind, centers=overrides)
            np.testing.assert_array_equal(moved[[0, 1, 3]], baseline[[0, 0, 0]])
            expected = 10000 + 90.5 + 10 * 75.25
            if kind == 'denoised':
                expected *= -1
            self.assertAlmostEqual(float(moved[2, 47:49, 47:49].mean()), expected)
            np.testing.assert_array_equal(baseline, viewer.crops(rows, kind))
        self.assertEqual(len(reads), 4)
        np.testing.assert_array_equal(src['xy'], original)

    def test_invalid_overrides_rejected_before_read(self):
        src, reads = fixture()
        viewer = Images(src)
        with self.assertRaises(ValueError):
            viewer.tile(0, 'raw', center=(np.nan, 2))
        for centers in ([(0, 0)], {1: None}, {1: (123, 250)}):
            with self.assertRaises(ValueError):
                viewer.crops([0, 1], 'raw', centers=centers)
        self.assertEqual(reads, [])

    def test_fractional_centers_physical_scale_order_and_grouping(self):
        src, reads = fixture()
        viewer = Images(src)
        a = viewer.crops([0, 1, 2, 1], 'raw')
        self.assertEqual((4, 96, 96), a.shape)
        self.assertEqual(np.float32, a.dtype)
        self.assertEqual([(0, 'raw'), (1, 'raw')], reads)
        np.testing.assert_array_equal(a[1], a[3])
        np.testing.assert_allclose(a[:, 47:49, 47:49].mean((1, 2)),
                                   [887.75, 10887.75, 1890., 10887.75])
        np.testing.assert_allclose(np.diff(a[:, 25, 25:27], axis=1).ravel(), [1, .5, 1, .5])
        np.testing.assert_array_equal(a, -viewer.crops([0, 1, 2, 1], 'denoised'))
        self.assertEqual(viewer.crops([], 'raw').shape, (0, 96, 96))

    def test_padding_is_visible_and_never_enters_scoring(self):
        src, _ = fixture()
        viewer = Images(src)
        im = decode(viewer.tile(3, 'raw', 0, 1., 1.5))
        self.assertEqual((176, 176), im.shape)
        self.assertEqual(2, len(np.unique(im[:80, :80])))
        a = viewer.crops([3], 'raw')[0]
        np.testing.assert_allclose(a[:40], a[47:, 47:].mean(), atol=.01)
        self.assertTrue(np.isfinite(a).all())

    def test_shared_display_scale_no_scoring_side_effects(self):
        src, reads = fixture()
        viewer = Images(src)
        initial = viewer.crops([0], 'raw')
        dark = decode(viewer.tile(0, 'raw'))
        light = decode(viewer.tile(2, 'raw'))
        self.assertLess(dark.mean(), light.mean())
        field = decode(viewer.field(0, 'raw'))
        self.assertEqual((241, 321), field.shape)
        self.assertLess(abs(float(field[170, 190]) - light[87:89, 87:89].mean()), 1)
        self.assertFalse(np.array_equal(dark, decode(viewer.tile(0, 'raw', 20, 2., 2.))))
        np.testing.assert_array_equal(initial, viewer.crops([0], 'raw'))
        self.assertEqual([(0, 'raw')], reads)
        self.assertEqual((4., 200.), (viewer.min_lowpass, viewer.max_lowpass))

    def test_maximum_display_dimension_and_invalid_requests(self):
        src, _ = fixture()
        src['images'][0]['shape'] = [128, 2048]
        src['read'] = lambda i, k: np.arange(128*2048, dtype=np.float32).reshape(128, 2048)
        viewer = Images(src)
        self.assertEqual(1800, max(decode(viewer.field(0, 'raw')).shape))
        for args in [(-1, 'raw'), (1, 'invalid'), (0, 'raw', 1),
                     (0, 'raw', 0, .1), (0, 'raw', 0, 1., np.nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                viewer.tile(*args)
        with self.assertRaises(ValueError):
            viewer.field(1, 'raw')  # Source shape disagrees.

    def test_parallel_cache_hits_and_bounded_eviction(self):
        src, reads = fixture()
        viewer = Images(src)
        with ThreadPoolExecutor(8) as pool:
            tiles = list(pool.map(lambda i: viewer.tile(i, 'raw'), [0, 2] * 16))
        self.assertEqual([(0, 'raw')], reads)
        self.assertEqual(2, len(set(tiles)))
        viewer.planes.limit = 241 * 321 * 4
        viewer.crops([1, 0], 'denoised')
        self.assertLessEqual(viewer.planes.used, viewer.planes.limit)
        self.assertEqual(viewer.tile(2, 'raw'), tiles[1])
        self.assertEqual(3, len(reads))

    def test_slow_background_field_allows_cached_and_new_gallery_tiles(self):
        src, reads = fixture()
        read = src['read']
        started, release = Event(), Event()

        def slow(index, kind):
            if (index, kind) == (0, 'raw'):
                started.set()
                if not release.wait(5):
                    raise TimeoutError('background read was not released')
            return read(index, kind)

        viewer = Images(dict(src, read=slow))
        cached = viewer.tile(0, 'denoised')
        with ThreadPoolExecutor(3) as pool:
            scan = pool.submit(viewer.crops, [0], 'raw')
            try:
                self.assertTrue(started.wait(2))
                same = pool.submit(viewer.tile, 0, 'raw')
                self.assertEqual(pool.submit(viewer.tile, 0, 'denoised').result(2), cached)
                fresh = pool.submit(viewer.tile, 1, 'raw', 20.).result(2)
                self.assertEqual(decode(fresh).shape, (176, 176))
                self.assertFalse(scan.done())
            finally:
                release.set()
            self.assertEqual(scan.result(2).shape, (1, 96, 96))
            self.assertEqual(decode(same.result(2)).shape, (176, 176))
        self.assertEqual(reads.count((0, 'raw')), 1)

    def test_read_concurrency_is_bounded(self):
        src, reads = fixture()
        read = src['read']
        two, overflow, release = Event(), Event(), Event()
        lock = Lock()
        active = 0

        def slow(index, kind):
            nonlocal active
            with lock:
                active += 1
                if active == 2:
                    two.set()
                if active > 2:
                    overflow.set()
            try:
                if not release.wait(5):
                    raise TimeoutError('read was not released')
                return read(index, kind)
            finally:
                with lock:
                    active -= 1

        viewer = Images(dict(src, read=slow))
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(viewer.crops, [i], k) for i in (0, 1) for k in src['sources']]
            try:
                self.assertTrue(two.wait(2))
                self.assertFalse(overflow.wait(.1))
            finally:
                release.set()
            for job in jobs:
                job.result(2)
        self.assertEqual(len(reads), 4)
        self.assertFalse(overflow.is_set())

    def test_read_error_is_shared_and_retried(self):
        src, reads = fixture()
        read = src['read']
        started, joined = Event(), Event()

        class ObservedFuture(Future):
            def result(self, timeout=None):
                joined.set()
                return super().result(timeout)

        def fail_once(index, kind):
            if not started.is_set():
                started.set()
                if not joined.wait(5):
                    raise TimeoutError('no gallery request joined the read')
                raise OSError('failed read')
            return read(index, kind)

        viewer = Images(dict(src, read=fail_once))
        with patch('inspector_images.Future', ObservedFuture), ThreadPoolExecutor(2) as pool:
            scan = pool.submit(viewer.crops, [0], 'raw')
            self.assertTrue(started.wait(2))
            tile = pool.submit(viewer.tile, 0, 'raw')
            for job in (scan, tile):
                with self.assertRaisesRegex(OSError, 'failed read'):
                    job.result(2)
        self.assertFalse(viewer._loading)
        self.assertEqual(decode(viewer.tile(0, 'raw')).shape, (176, 176))
        self.assertEqual(reads, [(0, 'raw')])

    def test_live_preview_display_eviction_keeps_scoring_planes(self):
        src, reads = fixture()
        viewer = Images(dict(src, endpoints={'particles': 'J12:particles'}, publish=None))
        plane_bytes = 241 * 321 * 4
        viewer.planes.limit = 4 * plane_bytes
        viewer.displays.limit = plane_bytes
        initial = viewer.crops([0, 1], 'raw')
        for kind in ('denoised', 'raw', 'denoised', 'raw'):
            viewer.tile(1, kind, 20.)
            viewer.field(0, kind)
        np.testing.assert_array_equal(initial, viewer.crops([0, 1], 'raw'))
        self.assertEqual(len(reads), 4)
        self.assertLessEqual(viewer.displays.used, plane_bytes)
        self.assertLessEqual(viewer.planes.used, 4 * plane_bytes)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'manifest.json'
        self.uid = str(2**64 - 1)
        self.row = dict(uid=self.uid, native_shape=[201, 301], native_psize_A=2.,
                        shape=[100, 150], psize_A=4., idx=0, file='source.mrc',
                        raw='raw.npy', refs=[[.5, .25]] * 2,
                        ref_uids=[self.uid, str(2**64 - 2)])
        self.data = dict(version=1, project='P2', job='J8', group='exposures',
                         diameter_A=150, bin=2, images=[self.row])
        np.save(self.root / 'raw.npy', np.ones((100, 150), np.float32))

    def load(self):
        self.manifest.write_text(json.dumps(self.data))
        return load_preview(self.root)

    def test_changed_preview_file_keeps_row_identity_and_invalidates_pixels(self):
        self.row['denoised'] = 'clean.npy'
        a = np.arange(15000, dtype=np.float32).reshape(100, 150)
        raw, clean = self.root / 'raw.npy', self.root / 'clean.npy'
        np.save(raw, a)
        np.save(clean, -a)
        src = self.load()
        images = Images(src)
        images.tile(0, 'raw')
        stat = raw.stat()
        replacement = self.root / 'replacement.npy'
        np.save(replacement, a[::-1])
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(raw)
        with self.assertRaisesRegex(ValueError, 'changed'):
            images.tile(0, 'raw')
        with self.assertRaisesRegex(ValueError, 'changed'):
            src['read'](0, 'raw')
        self.assertTrue(images.tile(0, 'denoised'))
        fresh = self.load()
        self.assertEqual(src['identity'], fresh['identity'])
        self.assertNotEqual(src['source_revision'], fresh['source_revision'])

    def test_reject_aliased_duplicate_or_partial_denoised_previews(self):
        self.row['denoised'] = 'alias.npy'
        (self.root / 'alias.npy').symlink_to('raw.npy')
        with self.assertRaisesRegex(ValueError, 'original image'):
            self.load()
        self.row['denoised'] = 'other.npy'
        np.save(self.root / 'other.npy', np.ones((100, 150), np.float32))
        self.data['images'].append(dict(self.row, uid='5', ref_uids=['2', '3']))
        with self.assertRaisesRegex(ValueError, 'share'):
            self.load()
        del self.row['denoised']
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.load()

    def test_source_variation_is_exact_and_ignores_nonfinite_values(self):
        metadata = {
            'missing': np.array([np.nan, np.inf, -np.inf]),
            'one': np.array([np.nan, 5, np.inf], dtype=np.float32),
            'same': np.array([-0., 0., np.nan]),
            'constant flag': np.ones(3, dtype=bool),
            'constant index': np.full(3, -10, dtype=np.int32),
            'close': np.array([1., np.nan, np.nextafter(1., 2.)]),
            'large': np.array([2**63, 2**63, 2**63+1], dtype=np.uint64),
            'flag': np.array([True, False, True]),
        }
        result = variable_metrics(metadata)
        self.assertEqual(list(result), ['close', 'large', 'flag'])
        self.assertIs(result['close'], metadata['close'])

    def test_constant_preview_defocus_is_hidden_but_geometry_is_kept(self):
        self.row.update(df1_A=12500., df2_A=13500.)
        src = self.load()
        self.assertEqual(set(variable_metrics(src['metrics'])), {'Edge distance (Å)', 'Picks on field'})
        np.testing.assert_allclose(src['metrics']['Mean defocus (µm)'], [1.3, 1.3])

    def test_distinct_uint64_ids_at_same_location_on_nondivisible_grid(self):
        src = self.load()
        self.assertEqual(self.row['ref_uids'], src['uids'])
        self.assertEqual(['raw'], src['sources'])
        np.testing.assert_allclose(src['xy'], [[75., 24.875]] * 2)
        self.assertIsNone(src['publish'])
        self.assertEqual(src['identity'], load_preview(self.manifest)['identity'])
        self.row['refs'][0] = [.55, .25]
        self.assertNotEqual(src['identity'], self.load()['identity'])

    def test_duplicate_missing_or_off_grid_rows(self):
        self.row['ref_uids'] = [self.uid, self.uid]
        with self.assertRaises(ValueError):
            self.load()
        self.row['ref_uids'] = [self.uid]
        with self.assertRaises(ValueError):
            self.load()
        del self.row['ref_uids']
        self.assertEqual(len(set(self.load()['uids'])), 2)
        self.row['refs'][0] = [.999, .25]
        with self.assertRaises(ValueError):
            self.load()


if __name__ == '__main__':
    unittest.main()
