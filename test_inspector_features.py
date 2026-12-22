"""Feature cache tests using deterministic micrographs and real descriptors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from inspector_features import Features, Preparation
from inspector_images import Images
from inspector_rank import METRICS, describe, rank


class FeatureFixture(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        rng = np.random.default_rng(42)
        self.src = dict(identity='test', diameter=40., sources=['raw', 'denoised'],
                        fields=np.array([2, 0, 0, 2, 1, 1, 0, 2, 1]),
                        xy=rng.uniform(45, 110, size=(9, 2)),
                        images=[dict(shape=(160, 160), psize_A=1.) for _ in range(3)])
        planes = rng.normal(size=(3, 160, 160)).astype('f')
        self.src['read'] = lambda i, kind: planes[i] * (1 if kind == 'raw' else -1)
        self.images = Images(self.src)
        self.features = Features(self.src, self.images, self.root)


class FeatureTests(FeatureFixture):
    @patch('inspector_features._BATCH', 4)
    def test_order_memmap_cache_and_progress(self):
        history = []
        with patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            vectors, columns = self.features.get('raw', 40, lambda i, n: history.append((i, n)))
            self.features.get('raw', 40.)
        # Worker start order may vary. Publication order is checked on the stream.
        self.assertCountEqual(np.concatenate([call.args[0] for call in pull.call_args_list]), range(9))
        self.assertEqual(history, [(0, 9), (4, 9), (8, 9), (9, 9)])
        self.assertIsInstance(vectors, np.memmap)
        self.assertFalse(vectors.flags.writeable)
        expected, metrics = describe(self.images.crops(range(9), 'raw'))
        np.testing.assert_array_equal(vectors, expected)
        np.testing.assert_allclose(rank(vectors, [1], [5]), rank(expected, [1], [5]))
        for name, values in metrics.items():
            self.assertFalse(columns[name].flags.writeable)
            np.testing.assert_array_equal(columns[name], values)

    @patch('inspector_features._BATCH', 4)
    def test_resumes_after_interrupt(self):
        def interrupt(done, n):
            if done == 4:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.features.get('raw', 40, interrupt)
        self.assertEqual([], list(self.root.glob('*.npy')))
        history = []
        resumed = Features(self.src, self.images, self.root)
        vectors, _ = resumed.get('raw', 40, lambda i, n: history.append(i))
        self.assertEqual([4, 8, 9], history)
        expected, _ = describe(self.images.crops(range(9), 'raw'))
        np.testing.assert_array_equal(vectors, expected)
        self.assertEqual([], list(self.root.glob('*.partial')))
        self.assertEqual([], list(self.root.glob('*.count')))

    def test_streamed_order_and_cache_hit(self):
        history, batches = [], []

        def collect(rows, vectors):
            batches.append((rows, vectors))

        cached, _ = self.features.get('raw', 40, lambda i, n: history.append((i, n)),
                                      on_batch=collect)
        self.assertEqual(history, [(0, 9), (8, 9), (9, 9)])
        order = np.argsort(self.src['fields'], kind='stable')
        np.testing.assert_array_equal(np.concatenate([r for r, _ in batches]), order)
        np.testing.assert_array_equal(np.concatenate([v for _, v in batches]), cached[order])
        history.clear()
        self.features.get('raw', 40, lambda i, n: history.append((i, n)),
                          on_batch=lambda *_: self.fail('Cache hits should skip the stream'))
        self.assertEqual(history, [(9, 9)])

    def test_dense_stream_keeps_full_batches_after_first_update(self):
        n = 271
        src = dict(self.src, fields=np.zeros(n, dtype=int), xy=np.tile([80., 80.], (n, 1)))
        images = Images(src)
        batches = []
        features = Features(src, images, self.root)
        with patch.object(images, 'crops', wraps=images.crops) as pull:
            features.get('raw', 45, on_batch=lambda rows, _: batches.append(len(rows)))
        self.assertEqual(batches, [8, 128, 128, 7])
        self.assertEqual(len(batches), pull.call_count)
        self.assertTrue(all(c.kwargs['diameter'] == 45 for c in pull.call_args_list))

    def test_sparse_progress_limits_fields_per_crop_batch(self):
        fields = np.tile(np.arange(32), 3)
        src = dict(self.src, fields=fields, images=[self.src['images'][0]] * 32,
                   xy=np.tile([80., 80.], (len(fields), 1)),
                   read=lambda i, kind: self.src['read'](i % 3, kind))
        images = Images(src)
        batches = []
        features = Features(src, images, self.root)
        with patch.object(images, 'crops', wraps=images.crops) as pull:
            vectors, _ = features.get('raw', 40, on_batch=lambda rows, _: batches.append(rows))
        self.assertEqual(len(batches), pull.call_count)
        self.assertGreater(len(batches), 1)
        for rows in batches:
            self.assertLessEqual(len(np.unique(fields[rows])), 4)
        np.testing.assert_array_equal(np.concatenate(batches), np.argsort(fields, kind='stable'))
        expected, _ = describe(images.crops(range(len(fields)), 'raw'))
        np.testing.assert_array_equal(vectors, expected)

    @patch('inspector_features._BATCH', 4)
    def test_stream_replays_checkpoint_without_reading_images_again(self):
        def interrupt(rows, vectors):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.features.get('raw', 40, on_batch=interrupt)
        history, batches = [], []
        with patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            cached, _ = self.features.get('raw', 40, lambda i, n: history.append(i),
                                          on_batch=lambda rows, v: batches.append((rows, v)))
        self.assertEqual(history, [4, 8, 9])
        order = np.argsort(self.src['fields'], kind='stable')
        self.assertCountEqual(np.concatenate([c.args[0] for c in pull.call_args_list]), order[4:])
        np.testing.assert_array_equal(np.concatenate([r for r, _ in batches]), order)
        np.testing.assert_array_equal(np.concatenate([v for _, v in batches]), cached[order])

    def test_version_identity_source_and_diameter(self):
        a, _ = self.features.get('raw', 40)
        b, _ = self.features.get('raw', 45)
        c, _ = self.features.get('denoised', 40)
        d, _ = Features(dict(self.src, identity='other'), self.images, self.root).get('raw', 40)
        with patch('inspector_features._VERSION', 999):
            e, _ = self.features.get('raw', 40)
        self.assertEqual(5, len({x.filename for x in [a, b, c, d, e]}))
        self.assertFalse(np.array_equal(a, b))
        self.assertFalse(np.array_equal(c, a))
        self.assertEqual(40., self.src['diameter'])

    def test_truncated_and_wrong_shape_cache_rebuilt(self):
        a, _ = self.features.get('raw', 40)
        path, expected = Path(a.filename), np.array(a)
        del a
        path.write_bytes(b'broken')
        b, _ = self.features.get('raw', 40)
        np.testing.assert_array_equal(b, expected)
        del b
        np.save(path, np.arange(5))
        c, _ = self.features.get('raw', 40)
        np.testing.assert_array_equal(c, expected)

    def test_parallel_instances_share_commit(self):
        with patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            with ThreadPoolExecutor(4) as pool:
                values = list(pool.map(lambda i: Features(self.src, self.images, self.root).get('raw', 40)[0],
                                       range(4)))
            self.assertEqual(1, pull.call_count)
        for other in values[1:]:
            np.testing.assert_array_equal(other, values[0])

    def test_invalid_requests(self):
        for args in [('raw', 0), ('raw', np.nan), ('other', 40)]:
            with self.assertRaises(ValueError):
                self.features.get(*args)


@patch('inspector_features._BATCH', 4)
class MeasurementTests(FeatureFixture):
    def setUp(self):
        super().setUp()
        self.order = np.argsort(self.src['fields'], kind='stable')
        self.reference = describe(self.images.crops(range(9), 'raw'))[1]

    def assert_page(self, page, start, end, available, expected=None):
        ids = self.order[start:end]
        self.assertEqual((page['start'], page['done']), (start, available))
        self.assertEqual(page['rows'].dtype, np.int32)
        np.testing.assert_array_equal(page['rows'], ids)
        self.assertEqual(set(page['metrics']), set(METRICS))
        for name, values in page['metrics'].items():
            self.assertEqual(values.dtype, np.float32)
            np.testing.assert_array_equal(values, (expected or self.reference)[name][ids])

    def test_no_cache_or_invalid_cursor(self):
        with patch.object(self.images, 'crops', side_effect=AssertionError('unexpected read')):
            self.assert_page(self.features.measurements('raw', 40, 3, done=9), 0, 0, 0)
            for invalid in (-1, 10, True, 1., None):
                with self.assertRaises(ValueError):
                    self.features.measurements('raw', 40, invalid)
                with self.assertRaises(ValueError):
                    self.features.measurements('raw', 40, 0, done=invalid)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_read_live_writer_before_checkpoint_then_tail_after_publication(self):
        entered, release = Event(), Event()

        def progress(done, _):
            if done == 4:
                entered.set()
                self.assertTrue(release.wait(5))

        with ThreadPoolExecutor(2) as pool:
            writer = pool.submit(self.features.get, 'raw', 40, progress, on_batch=lambda *_: None)
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(list(self.root.glob('*.count')))
                # The reader must not acquire the writer's lock. Even stale
                # progress must never reveal a row beyond the committed prefix.
                page = pool.submit(self.features.measurements, 'raw', 40, 0, done=9)
                self.assert_page(page.result(timeout=2), 0, 4, 4)
                self.assert_page(self.features.measurements('raw', 45, 0, done=4), 0, 0, 0)
                self.assert_page(self.features.measurements('denoised', 40, 0, done=4), 0, 0, 0)
                other = Features(self.src, self.images, self.root)
                self.assert_page(other.measurements('raw', 40, 0, done=4), 0, 0, 0)
            finally:
                release.set()
            writer.result(timeout=5)
        self.assert_page(self.features.measurements('raw', 40, 4), 4, 9, 9)
        self.assert_page(self.features.measurements('raw', 40, 9), 9, 9, 9)

    def test_checkpoint_pages_crop_only_edits_on_requested_rows(self):
        def interrupt(rows, vectors):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.features.get('raw', 40, on_batch=interrupt)
        other = Features(self.src, self.images, self.root)
        centers = {1: (65., 51.), 4: (101., 62.), 0: (80., 70.)}
        expected = describe(self.images.crops(range(9), 'raw', centers=centers))[1]
        with patch('inspector_features._MEASUREMENT_LIMIT', 3), \
                patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            self.assert_page(other.measurements('raw', 40, 6, centers=centers), 0, 3, 4, expected)
            self.assertEqual(pull.call_args.args[0], [1])
            self.assert_page(other.measurements('raw', 40, 3, centers=centers), 3, 4, 4, expected)
            self.assertEqual(pull.call_args.args[0], [4])
            self.assertEqual(pull.call_count, 2)
        self.assert_page(other.measurements('raw', 40, 0), 0, 4, 4)
        next(self.root.glob('*.count')).write_text('10')
        self.assert_page(other.measurements('raw', 40, 4), 0, 0, 0)

    def test_completed_cache_renamed_during_checkpoint_read(self):
        # The writer can replace the staged file between the marker check
        # and the reader opening it. A completed bank should still be visible.
        from inspector_features import _load
        self.features.get('raw', 40)
        target = next(self.root.glob('*.npy'))
        staging, marker = target.with_suffix('.partial'), target.with_suffix('.count')
        target.replace(staging)
        marker.write_text('4')

        def publish(path, n, mode):
            if path == staging:
                staging.replace(target)
                marker.unlink()
            return _load(path, n, mode)

        with patch('inspector_features._load', publish):
            self.assert_page(self.features.measurements('raw', 40, 4), 4, 9, 9)

    def test_reader_waiting_for_foreign_writer_observes_persisted_prefix(self):
        entered, release, observed = Event(), Event(), Event()

        def hold(done, _):
            if done == 4:
                entered.set()
                self.assertTrue(release.wait(5))

        def progress(done, _):
            if done == 4:
                observed.set()

        other = Features(self.src, self.images, self.root)
        # Force the timed flush on the first batch.
        clock = Mock(side_effect=[0.] + [31.] * 10)
        with patch('inspector_features.monotonic', clock), ThreadPoolExecutor(2) as pool:
            writer = pool.submit(self.features.get, 'raw', 40, hold)
            try:
                self.assertTrue(entered.wait(5))
                follower = pool.submit(other.get, 'raw', 40, progress, stop=Event())
                self.assertTrue(observed.wait(3))
                self.assert_page(other.measurements('raw', 40, 0), 0, 4, 4)
            finally:
                release.set()
            writer.result(timeout=5)
            follower.result(timeout=5)
        self.assert_page(other.measurements('raw', 40, 4), 4, 9, 9)


class EditTests(FeatureFixture):
    def test_only_missing_centers_cropped_independently_of_base_build(self):
        centers = {1: (50.25, 66.5), 7: (91., 83.)}
        with patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            with ThreadPoolExecutor(1) as pool, self.features.lock:
                first = pool.submit(self.features.edits, 'raw', 40, centers).result(timeout=5)
            self.assertEqual(pull.call_count, 1)
            self.assertCountEqual(pull.call_args.args[0], centers)
            centers[1] = (50.5, 66.5)
            moved = self.features.edits('raw', 40, centers)
            self.assertEqual(pull.call_args.args[0], [1])
            self.assertFalse(np.array_equal(first[1][0], moved[1][0]))
            restored = self.features.edits('raw', 40, {1: (50.25, 66.5)})
            self.assertEqual(set(restored), {1})
            np.testing.assert_array_equal(first[1][0], restored[1][0])
            self.assertEqual(self.features.edits('raw', 40, {}), {})
            self.assertEqual(pull.call_count, 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_settings_and_lru_eviction(self):
        centers = {4: (52.5, 65.)}
        with patch('inspector_features._EDIT_LIMIT', 2), \
                patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
            for kind, diameter in [('raw', 40), ('raw', 50), ('raw', 40),
                                   ('denoised', 50), ('raw', 40), ('raw', 50)]:
                vector, stats = self.features.edits(kind, diameter, centers)[4]
                self.assertFalse(vector.flags.writeable)
                self.assertEqual(set(stats), set(METRICS))
                self.assertTrue(all(type(x) is float for x in stats.values()))
            self.assertEqual([(c.args[1], c.kwargs['diameter']) for c in pull.call_args_list],
                             [('raw', 40), ('raw', 50), ('denoised', 50), ('raw', 50)])
        v, m = describe(self.images.crops([4], 'raw', diameter=50, centers=centers))
        np.testing.assert_array_equal(vector, v[0])
        self.assertEqual(stats, {k: float(a[0]) for k, a in m.items()})

    def test_warm_overlay_is_private_and_can_be_restored(self):
        original, before = self.features.get('denoised', 45)
        path = Path(original.filename)
        disk = path.read_bytes()
        centers = {0: (72.4, 56.7), 5: (112., 91.)}
        expected, stats = describe(self.images.crops(range(9), 'denoised', diameter=45,
                                                    centers=centers))
        for features in (self.features, Features(self.src, self.images, self.root)):
            with patch.object(self.images, 'crops', wraps=self.images.crops) as pull:
                edits = features.edits('denoised', 45, centers)
                modified, metrics = features.get('denoised', 45, edits=edits,
                                                 on_batch=lambda *_: self.fail('cache miss'))
                self.assertEqual(pull.call_count, 1)
                self.assertCountEqual(pull.call_args.args[0], centers)
            self.assertIsInstance(modified, np.memmap)
            self.assertEqual(modified.mode, 'c')
            self.assertFalse(modified.flags.writeable)
            np.testing.assert_array_equal(modified, expected)
            for name in METRICS:
                self.assertFalse(metrics[name].flags.writeable)
                np.testing.assert_array_equal(metrics[name], stats[name])
            modified.flush()
            self.assertEqual(path.read_bytes(), disk)
            base, columns = features.get('denoised', 45, edits={})
            np.testing.assert_array_equal(base, original)
            self.assertFalse(np.array_equal(modified[0], base[0]))
            for name in METRICS:
                np.testing.assert_array_equal(columns[name], before[name])

    @patch('inspector_features._BATCH', 4)
    def test_cold_and_replayed_batches_use_current_overlay_only(self):
        order = np.argsort(self.src['fields'], kind='stable')
        centers = {1: (70., 71.), 0: (112., 59.), 7: (96., 90.)}
        edits = self.features.edits('raw', 40, centers)
        observed = []

        def interrupt(rows, vectors):
            observed.append(vectors)
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.features.get('raw', 40, edits=edits, on_batch=interrupt)
        np.testing.assert_array_equal(observed[0][0], edits[1][0])
        # Change a center in the already checkpointed prefix before resuming.
        centers[1] = (52.25, 64.)
        current = self.features.edits('raw', 40, centers)
        batches = []
        actual, columns = self.features.get('raw', 40, edits=current,
                                            on_batch=lambda r, v: batches.append(v))
        expected, stats = describe(self.images.crops(range(9), 'raw', centers=centers))
        np.testing.assert_array_equal(np.concatenate(batches), expected[order])
        np.testing.assert_array_equal(actual, expected)
        for name in METRICS:
            np.testing.assert_array_equal(columns[name], stats[name])
        base, base_stats = self.features.get('raw', 40)
        unedited, plain = describe(self.images.crops(range(9), 'raw'))
        np.testing.assert_array_equal(base, unedited)
        for name in METRICS:
            np.testing.assert_array_equal(base_stats[name], plain[name])

    def test_invalid_edits_do_not_read_images(self):
        with patch.object(self.images, 'crops', side_effect=AssertionError('unexpected crop')):
            for centers in ([], {-1: (1, 1)}, {9: (1, 1)}, {True: (1, 1)},
                            {1: (5., 6.), 2: (np.nan, 0)}, {3: (160., 99.)}):
                with self.subTest(centers=centers), self.assertRaises(ValueError):
                    self.features.edits('raw', 40, centers)
            with self.assertRaises(ValueError):
                self.features.get('raw', 40, edits={-1: None})


@patch('inspector_features._BATCH', 4)
class PreparationTests(FeatureFixture):
    """Hold a real crop read so worker transitions have a known ordering."""

    def setUp(self):
        super().setUp()
        self.order = np.argsort(self.src['fields'], kind='stable')
        self.entered, self.release = Event(), Event()
        self.read = self.src['read']
        self.src['read'] = self.blocked_read
        self.images.crops = Mock(wraps=self.images.crops)
        self.worker = Preparation(self.features, 'raw', 40, paused=True)
        self.addCleanup(self.worker.close)
        self.addCleanup(self.release.set)

    def blocked_read(self, i, kind):
        if i == 0 and kind == 'raw':
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError('Test did not release the first micrograph')
        return self.read(i, kind)

    def start_read(self):
        self.worker.pause(False)
        self.assertTrue(self.entered.wait(5))
        self.assertEqual(self.worker.status()['state'], 'preparing')

    def wait_state(self, state):
        with self.worker.condition:
            self.assertTrue(self.worker.condition.wait_for(
                lambda: self.worker.state == state, timeout=5), self.worker.status())

    def assert_single_pass(self):
        calls = self.images.crops.call_args_list
        self.assertCountEqual(np.concatenate([c.args[0] for c in calls]), self.order)
        self.assertEqual(list(self.root.glob('*.count')), [])
        self.assertEqual(list(self.root.glob('*.partial')), [])

    def test_search_takes_over_blocked_preparation_and_replays_prefix(self):
        self.start_read()
        self.worker.begin_search()
        self.assertEqual(self.worker.status()['state'], 'searching')
        self.assertTrue(self.worker.status()['foreground'])
        started, streamed, progress = Event(), [], []

        def search():
            started.set()
            return self.features.get('raw', 40, lambda done, n: progress.append(done),
                                     on_batch=lambda rows, v: streamed.append((rows, v)))

        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(search)
            try:
                self.assertTrue(started.wait(5))
                self.assertFalse(result.done())
            finally:
                self.release.set()
            vectors, _ = result.result(timeout=5)
        self.worker.end_search('raw', 40, True)
        self.assertEqual(self.worker.status()['state'], 'ready')
        self.assertFalse(self.worker.status().get('foreground'))
        self.assertEqual(progress, [4, 8, 9])
        np.testing.assert_array_equal(np.concatenate([r for r, _ in streamed]), self.order)
        np.testing.assert_array_equal(np.concatenate([v for _, v in streamed]), vectors[self.order])
        self.assert_single_pass()

    def test_pause_checkpoints_and_resume_continues(self):
        self.assertTrue(self.worker.status()['paused'])
        self.images.crops.assert_not_called()
        self.start_read()
        self.worker.pause(True)
        self.release.set()
        # Wait for the interrupted build to flush its marker and relinquish the cache.
        self.assertTrue(self.features.lock.acquire(timeout=5))
        try:
            self.assertEqual(self.worker.status()['state'], 'paused')
            self.assertEqual(self.worker.status()['statistics']['done'], 4)
            self.assertEqual(next(self.root.glob('*.count')).read_text(), '4')
            self.assertEqual(self.images.crops.call_count, 1)
        finally:
            self.features.lock.release()
        self.worker.pause(False)
        self.wait_state('ready')
        self.assertEqual(self.worker.status()['done'], 9)
        self.assert_single_pass()

    def test_reopen_paused_with_cached_descriptors_and_partial_statistics(self):
        self.features.get('denoised', 40)
        self.start_read()
        self.worker.pause(True)
        self.release.set()
        self.worker.close()
        with patch.object(self.images, 'crops', side_effect=AssertionError('unexpected crop')):
            other = Preparation(self.features, 'denoised', 40, stats_kind='raw', paused=True)
            self.addCleanup(other.close)
            status = other.status()
            self.assertEqual((status['state'], status['done']), ('ready', 9))
            self.assertEqual((status['statistics']['state'], status['statistics']['done']), ('paused', 4))
            self.assertEqual(self.features.measurements('raw', 40, 0)['done'], 4)

    def test_matching_selection_leaves_inflight_and_ready_work_alone(self):
        self.start_read()
        stop = self.worker.stop
        self.worker.select('raw', 40.)
        self.assertFalse(stop.is_set())
        self.assertEqual(self.worker.status()['state'], 'preparing')
        self.release.set()
        self.wait_state('ready')
        self.worker.select('raw', 40)
        self.assertIs(self.worker.stop, stop)
        self.assertFalse(stop.is_set())
        self.assertEqual(self.worker.status()['state'], 'ready')
        self.assert_single_pass()

    def test_only_latest_setting_starts_after_pending_read(self):
        self.start_read()
        self.worker.select('denoised', 40)
        self.worker.select('raw', 45)
        self.worker.select('denoised', 55)
        self.assertEqual(self.worker.status()['state'], 'queued')
        self.release.set()
        self.wait_state('ready')
        state = self.worker.status()
        self.assertEqual((state['kind'], state['diameter'], state['done']), ('denoised', 55, 9))
        calls = self.images.crops.call_args_list
        self.assertEqual([(c.args[1], c.kwargs['diameter']) for c in calls],
                         [('raw', 40)] + [('denoised', 55)] * 3)
        self.assertEqual(len(list(self.root.glob('*.npy'))), 1)
        self.assertEqual(next(self.root.glob('*.count')).read_text(), '4')

    def test_close_while_reading_stops_at_checkpoint(self):
        self.start_read()
        with ThreadPoolExecutor(1) as pool:
            closed = pool.submit(self.worker.close)
            try:
                self.assertTrue(self.worker.stop.wait(5))
            finally:
                self.release.set()
            closed.result(timeout=5)
        self.assertFalse(self.worker.thread.is_alive())
        self.assertEqual(next(self.root.glob('*.count')).read_text(), '4')
        self.assertEqual(list(self.root.glob('*.npy')), [])
        Features(self.src, self.images, self.root).get('raw', 40)
        self.assert_single_pass()

    def test_failed_read_keeps_checkpoint_for_explicit_retry(self):
        def fail_second_batch(i, kind):
            if i == 2:
                raise OSError('Transient read error')
            return self.read(i, kind)

        self.src['read'] = fail_second_batch
        with patch('inspector_features.print'):
            self.worker.pause(False)
            self.wait_state('error')
        self.assertEqual(next(self.root.glob('*.count')).read_text(), '4')
        self.assertEqual(list(self.root.glob('*.npy')), [])
        self.src['read'] = self.read
        self.worker.begin_search()
        progress = []
        vectors, _ = self.features.get('raw', 40, lambda done, n: progress.append(done))
        self.worker.end_search('raw', 40, True)
        self.assertEqual(progress, [4, 8, 9])
        self.assertEqual(self.worker.status()['state'], 'ready')
        expected, _ = describe(self.images.crops(range(9), 'raw'))
        np.testing.assert_array_equal(vectors, expected)


if __name__ == '__main__':
    unittest.main()
