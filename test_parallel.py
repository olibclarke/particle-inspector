"""Exercise the ordered descriptor writer with real crops and forced worker interleavings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident, local
import unittest
from unittest.mock import patch

import numpy as np

import inspector_features as cf
from inspector_images import Images
from inspector_rank import describe


class ParallelFeaturesTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(131)
        # Two picks per field, four fields per streaming batch. Source and
        # processing order differ, and even eight workers need another wave.
        planes = rng.normal(size=(44, 96, 96)).astype('f')
        fields = np.tile(np.arange(len(planes))[::-1], 2)
        self.src = dict(identity='parallel', diameter=36., sources=['denoised'],
                        images=[dict(shape=(96, 96), psize_A=1.) for _ in planes],
                        fields=fields, xy=rng.uniform(30, 66, size=(len(fields), 2)),
                        read=lambda i, kind: planes[i])
        self.order = fields.argsort(kind='stable')
        self.expected, self.metrics = describe(Images(self.src).crops(range(len(fields)), 'denoised'))

    def check_stream(self, bank, streamed=None):
        owner = get_ident()
        if streamed is None:
            streamed = []

        def collect(rows, vectors):
            self.assertEqual(get_ident(), owner)
            np.testing.assert_array_equal(vectors, self.expected[rows])
            streamed.extend(rows)

        vectors, columns = bank.get('denoised', 36, on_batch=collect)
        np.testing.assert_array_equal(streamed, self.order)
        np.testing.assert_array_equal(vectors, self.expected)
        self.assertEqual(set(columns), set(self.metrics))
        for name, expected in self.metrics.items():
            np.testing.assert_array_equal(columns[name], expected)
        self.assertFalse(list(bank.directory.glob('*.partial')))
        self.assertFalse(list(bank.directory.glob('*.count')))

    def interleave(self, images, *, fail=False):
        # Block the first concurrent batch until the next one has finished
        # encoding. The writer must keep later results private in the meantime.
        wave = Barrier(images.workers, timeout=5)
        later_done, thread = Event(), local()
        crops = images.crops

        def crop(rows, *args, **kwargs):
            thread.batch = self.src['fields'][rows[0]] // 4
            if 1 <= thread.batch <= images.workers:
                wave.wait()
            return crops(rows, *args, **kwargs)

        def encode(block):
            if thread.batch == 1:
                self.assertTrue(later_done.wait(5))
                if fail:
                    raise OSError('worker failed')
            result = describe(block)
            if thread.batch == 2:
                later_done.set()
            return result

        images.crops = crop
        return patch.object(cf, 'describe', encode)

    def test_out_of_order_results_are_published_in_field_order(self):
        for workers in (4, 8):
            with self.subTest(workers=workers):
                images = Images(self.src, workers=workers)
                bank = cf.Features(self.src, images, self.root / str(workers))
                with self.interleave(images):
                    self.check_stream(bank)

    def test_change_worker_count_during_the_same_build(self):
        images = Images(self.src)
        bank = cf.Features(self.src, images, self.root)
        wave, crops = Barrier(8, timeout=5), images.crops

        def change(done, total):
            if done == 8:
                images.workers = 8
            elif done == 16:
                images.workers = 4

        def wait_for_eight(rows, *args, **kwargs):
            if 4 <= self.src['fields'][rows[0]] < 36:
                wave.wait()
            return crops(rows, *args, **kwargs)

        with patch.object(images, 'crops', wait_for_eight):
            vectors, _ = bank.get('denoised', 36, progress=change, stop=Event())
        self.assertEqual(images.workers, 4)
        np.testing.assert_array_equal(vectors, self.expected)

    def test_worker_failure_replays_only_the_committed_prefix(self):
        images = Images(self.src, workers=8)
        bank = cf.Features(self.src, images, self.root)
        published = []
        with self.interleave(images, fail=True), self.assertRaisesRegex(OSError, 'worker failed'):
            self.check_stream(bank, published)
        np.testing.assert_array_equal(published, self.order[:8])
        self.assertEqual(next(self.root.glob('*.count')).read_text(), '8')
        self.assertFalse(list(self.root.glob('*.npy')))

        # The same checkpoint works with a different width and cold images.
        retry = Images(self.src, workers=4)
        with patch.object(retry, 'crops', wraps=retry.crops) as calls:
            self.check_stream(cf.Features(self.src, retry, self.root))
        recropped = np.concatenate([call.args[0] for call in calls.call_args_list])
        np.testing.assert_array_equal(np.sort(recropped), np.sort(self.order[8:]))

    def interrupt_wave(self, *, pause):
        images = Images(self.src)
        self.assertEqual(images.workers, 4)
        bank = cf.Features(self.src, images, self.root)
        prep = cf.Preparation(bank, 'denoised', 36, paused=True)
        self.addCleanup(prep.close)
        release, wave = Event(), Barrier(5, timeout=5)
        crops = images.crops

        def hold(rows, *args, **kwargs):
            if self.src['fields'][rows[0]] >= 4 and not release.is_set():
                wave.wait()
                self.assertTrue(release.wait(5))
            return crops(rows, *args, **kwargs)

        with patch.object(images, 'crops', hold):
            prep.pause(False)
            try:
                wave.wait()
                if pause:
                    prep.pause(True)
                else:
                    prep.begin_search()
                self.assertEqual(prep.status()['state'], 'paused' if pause else 'searching')
            finally:
                release.set()
            self.assertTrue(bank.lock.acquire(timeout=5))
            try:
                prefix = int(next(self.root.glob('*.count')).read_text())
                self.assertIn(prefix, range(8, 41, 8))
            finally:
                bank.lock.release()
        return prep, bank

    def test_search_takes_over_with_four_batches_in_flight(self):
        prep, bank = self.interrupt_wave(pause=False)
        self.check_stream(bank)
        prep.end_search('denoised', 36, True)
        self.assertEqual(prep.status()['state'], 'ready')

    def test_pause_and_resume_with_four_batches_in_flight(self):
        prep, bank = self.interrupt_wave(pause=True)
        prep.pause(False)
        with prep.condition:
            self.assertTrue(prep.condition.wait_for(lambda: prep.state == 'ready', timeout=5))
        vectors, _ = bank.get('denoised', 36, on_batch=lambda *_: self.fail('Expected a cache hit'))
        np.testing.assert_array_equal(vectors, self.expected)

    def prepare_sources(self, stats_kind='raw'):
        self.src['sources'].append('raw')
        bank = cf.Features(self.src, Images(self.src), self.root)
        prep = cf.Preparation(bank, 'denoised', 36, stats_kind=stats_kind, paused=True)
        self.addCleanup(prep.close)
        return prep, bank

    def wait_statistics(self, prep, state='ready'):
        with prep.condition:
            self.assertTrue(prep.condition.wait_for(
                lambda: prep.status()['statistics']['state'] == state, timeout=5), prep.status())
        self.assertEqual(prep.status()['state'], 'ready')

    def test_shared_source_is_one_pass(self):
        prep, bank = self.prepare_sources('denoised')
        with patch.object(bank, 'get', wraps=bank.get) as calls:
            prep.pause(False)
            self.wait_statistics(prep)
            self.assertEqual(calls.call_count, 1)
            status = prep.status()
            for key in ('kind', 'state', 'done', 'total'):
                self.assertEqual(status['statistics'][key], status[key])
            prep.select('denoised', 36, stats_kind='raw')
            self.wait_statistics(prep)
            self.assertEqual(prep.status()['statistics']['kind'], 'raw')
            self.assertEqual([c.args[0] for c in calls.call_args_list], ['denoised', 'raw'])

    def interrupt_statistics(self, *, pause):
        prep, bank = self.prepare_sources()
        entered, get = Event(), bank.get

        # Stop the real statistics builder after the first committed batch,
        # before speculative crops can make checkpoint lengths variable.
        def build(kind, diameter, progress, *, stop):
            def report(done, total):
                progress(done, total)
                if kind == 'raw' and 0 < done < total and not entered.is_set():
                    entered.set()
                    if not stop.wait(5):
                        raise TimeoutError('Statistics did not yield')
            return get(kind, diameter, progress=report, stop=stop)

        with patch.object(bank, 'get', build):
            prep.pause(False)
            self.assertTrue(entered.wait(5), prep.status())
            status = prep.status()
            self.assertEqual((status['kind'], status['state'], status['done']),
                             ('denoised', 'ready', len(self.order)))
            stats = status['statistics']
            self.assertEqual((stats['kind'], stats['state'], stats['done'], stats['total']),
                             ('raw', 'preparing', 8, len(self.order)))
            if pause:
                prep.pause(True)
            else:
                prep.begin_search()
            self.assertTrue(bank.lock.acquire(timeout=5))
            try:
                self.assertEqual(next(self.root.glob('*.count')).read_text(), '8')
                self.assertEqual(prep.status()['statistics']['done'], 8)
            finally:
                bank.lock.release()

        # Either resume path should read only the missing raw rows.
        with patch.object(bank.images, 'crops', wraps=bank.images.crops) as crops:
            if pause:
                self.assertEqual(prep.status()['statistics']['state'], 'paused')
                prep.pause(False)
            else:
                vectors, _ = bank.get('denoised', 36)
                np.testing.assert_array_equal(vectors, self.expected)
                prep.end_search('denoised', 36, True)
            self.wait_statistics(prep)
        self.assertTrue(all(c.args[1] == 'raw' for c in crops.call_args_list))
        self.assertCountEqual(np.concatenate([c.args[0] for c in crops.call_args_list]), self.order[8:])
        self.assertEqual(prep.status()['statistics']['done'], len(self.order))

    def test_pause_resumes_only_statistics(self):
        self.interrupt_statistics(pause=True)

    def test_foreground_search_yields_back_to_statistics(self):
        self.interrupt_statistics(pause=False)

    def test_statistics_retry_does_not_restart_similarity(self):
        prep, bank = self.prepare_sources()
        read = self.src['read']

        def fail_raw(i, kind):
            if kind == 'raw':
                raise OSError('Original micrograph unavailable')
            return read(i, kind)

        with patch.dict(self.src, read=fail_raw), patch('inspector_features.print'):
            prep.pause(False)
            self.wait_statistics(prep, 'error')
        with patch.object(bank, 'get', wraps=bank.get) as calls:
            prep.pause(False)
            self.wait_statistics(prep)
            self.assertEqual([c.args[0] for c in calls.call_args_list], ['raw'])
