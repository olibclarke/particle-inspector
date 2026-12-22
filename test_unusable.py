"""End-to-end regressions for isolated bad pixels and interrupted preparation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from inspector_pixels import check_pixels, UnusableImage
import particle_inspector as pc
import test_app


class PixelTests(unittest.TestCase):
    def test_range_is_relative_and_checks_the_last_strip(self):
        half = np.ones((1025, 1024), np.float16)
        half[-1, -1] = np.nan
        for plane, reason in [
            (np.full((512, 512), .1, np.float32), 'constant'),
            (np.array([[-100., -100.00001]], np.float32), 'near_constant'),
            (np.array([[0., np.inf]]), 'nonfinite'),
            (half, 'nonfinite'),
        ]:
            with self.subTest(reason=reason), self.assertRaises(UnusableImage) as caught:
                check_pixels(plane)
            self.assertEqual(caught.exception.reason, reason)
        check_pixels(np.array([[2.e-23, -1.e-23]], np.float32))
        check_pixels(np.array([[1., 1.00001]], np.float32))
        for invalid in (np.zeros(4), np.empty((1, 0)), np.ones((2, 2), complex)):
            with self.assertRaises(ValueError) as caught:
                check_pixels(invalid)
            self.assertNotIsInstance(caught.exception, UnusableImage)


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pc.imports()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.src = test_app.fake_source()
        self.read = self.src['read']
        self.src['images'][0]['denoised_source_index'] = 16
        self.src['read'] = Mock(side_effect=self.masked)
        self.http = test_app.AppTests()
        self.app = self.http.app = pc.App(self.src, self.root)
        self.search = dict(kind='denoised', diameter=72., positive=[0], negative=[4], run='test')
        self.doc = dict(identity=self.src['identity'], classes=[], labels=[1, 1, -1, 0, 0, 0],
                        positive=[0], negative=[], kind='denoised', statsKind='raw', diameter=72.)

    def masked(self, field, kind):
        plane = self.read(field, kind)
        if field == 0 and kind == 'denoised':
            plane.fill(.1)
        return plane

    def checked(self):
        args = SimpleNamespace(data=self.root, workers=4, score_on=None, stats_on='raw',
                               offline=False, star=None)
        return pc.checked_app(self.src, args, None)

    def test_check_first_occupied_field_both_sources_then_stop_at_good_field(self):
        def read(field, kind):
            return np.zeros((172, 192)) if field == 0 else self.read(field, kind)
        self.src['read'] = Mock(side_effect=read)
        result = self.checked()
        self.assertEqual(result.metadata()['uids'], self.src['uids'])
        self.assertEqual([c.args[0] for c in self.src['read'].call_args_list], [0, 0, 1, 1])
        self.assertEqual(result.images.unavailable('raw')['particles'], 3)
        self.src['read'] = Mock(return_value=np.full((172, 192), np.nan))
        with self.assertRaisesRegex(ValueError, 'No usable micrographs'):
            self.checked()
        self.assertEqual(self.src['read'].call_count, 6)

    def test_fatal_reads_never_classified_by_message(self):
        self.src['read'] = Mock(side_effect=ValueError('Invalid or constant image (fake).'))
        with self.assertRaisesRegex(ValueError, 'fake'):
            self.checked()
        self.src['read'] = Mock(return_value=np.zeros((10, 10)))
        with self.assertRaisesRegex(ValueError, 'shape'):
            self.app.features.get('raw', 72)
        self.assertIsNone(self.app.images.unavailable('raw'))
        self.src['read'] = self.read
        self.assertEqual(len(self.app.features.get('raw', 72)[0]), 6)

    @patch('inspector_features._BATCH', 2)
    def test_cold_stream_and_cached_ranking_exclude_missing_rows(self):
        with patch.object(pc, '_add_matches', wraps=pc._add_matches) as add:
            cold = self.http.post('analysis', **self.search)
        self.assertTrue(add.called)
        self.assertTrue(all(np.isnan(score) for call in add.call_args_list
                            for i, score in zip(call.args[1], call.args[2]) if i in (1, 2, 5)))
        self.assertEqual(cold['unavailable'], dict(fields=1, particles=3, reasons={'constant': 1},
                         examples=[dict(reason='constant', field=0, sourceIndex=16)]))
        self.assertEqual([i for i, s in enumerate(cold['scores']) if s is None], [1, 2, 5])
        for values in cold['metrics'].values():
            self.assertTrue(all(values[i] is None for i in (1, 2, 5)))
        raw = self.http.post('analysis', **dict(self.search, kind='raw'))
        self.assertNotIn('unavailable', raw)
        self.assertTrue(np.isfinite(raw['scores']).all())
        self.src['read'] = Mock(side_effect=AssertionError('Unexpected warm read'))
        app = self.http.app = pc.App(self.src, self.root)
        app.images.accelerator = Mock()
        app.images.accelerator.ranker.return_value = pc.ncc.rank
        self.assertEqual(cold, self.http.post('analysis', **self.search))
        app.images.accelerator.ranker.assert_called_once_with(6)
        self.src['read'].assert_not_called()

    @patch('inspector_features._BATCH', 2)
    def test_interruption_inside_bad_field_restores_prefix_and_finishes_in_order(self):
        def interrupt(done, total):
            if done == 2:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.app.features.get('denoised', 72, interrupt)
        self.src['read'].reset_mock()
        resumed = pc.App(self.src, self.root)
        resumed.start_preparation(paused=True)
        self.addCleanup(resumed.preparation.close)
        status = resumed.preparation.status()
        self.assertEqual((status['state'], status['done']), ('paused', 2))
        self.assertEqual(status['unavailable']['particles'], 3)
        self.assertNotIn('unavailable', status['statistics'])
        prefix = resumed.features.measurements('denoised', 72, 0)
        np.testing.assert_array_equal(prefix['rows'], [1, 2])
        self.assertTrue(all(np.isnan(v).all() for v in prefix['metrics'].values()))
        self.src['read'].assert_not_called()
        streamed = []
        resumed.features.get('denoised', 72, on_batch=lambda rows, block: streamed.extend(rows))
        self.assertEqual(streamed, [1, 2, 5, 0, 3, 4])
        self.assertCountEqual([c.args[0] for c in self.src['read'].call_args_list], [1, 2])
        warm = pc.App(self.src, self.root)
        self.assertEqual(warm.features.available('denoised', 72), 6)
        self.assertEqual(warm.images.unavailable('denoised'), status['unavailable'])
        result = warm.analyze(self.search, binary=True)
        np.testing.assert_array_equal(np.isnan(result['scores']), [False, True, True, False, False, True])

    @patch('inspector_features._BATCH', 2)
    def test_bad_example_is_actionable_and_does_not_poison_the_pass(self):
        self.app.start_preparation(paused=True)
        prep = self.app.preparation
        self.addCleanup(prep.close)
        for mark in ('positive', 'negative'):
            error = self.http.post('analysis', status=400, **dict(self.search, **{mark: [1]}))
            self.assertIn('Particle #2 on M1 has no usable denoised image', error['error'])
            self.assertNotEqual(prep.status()['state'], 'error')
            self.http.post('analysis', **self.search)
        self.assertEqual(prep.status()['state'], 'ready')
        self.http.post('analysis', **dict(self.search, kind='raw', positive=[1]))

    def test_moved_pick_and_review_groups_survive_missing_source(self):
        doc = dict(self.doc, centers={'1': [70., 65.]})
        self.http.post('save', doc=doc)
        result = self.http.post('analysis', **self.search)
        self.assertIsNone(result['scores'][1])
        raw = self.http.post('analysis', **dict(self.search, kind='raw'))
        self.assertTrue(np.isfinite(raw['scores'][1]))
        self.assertNotEqual(raw['metrics']['Background SD'][1], raw['metrics']['Background SD'][2])
        plan = self.http.post('prepare', workspace='W1')
        self.assertEqual(plan['counts'], dict(accepted=2, rejected=1, undecided=3))
        self.assertEqual(plan['micrographs'], dict(accepted=2, rejected=1, undecided=3))
        np.testing.assert_array_equal(self.src['preview'].call_args.args[0]['accepted'], [0, 1])
        self.src['publish'].assert_not_called()
        self.assertEqual(pc.App(self.src, self.root).doc, doc)

    def test_flat_crop_on_textured_plane_is_usable(self):
        def read(field, kind):
            plane = np.zeros((172, 192), np.float32)
            plane[0, 0] = 1.
            return plane
        self.src['read'] = read
        vectors, metrics = self.app.features.get('raw', 72)
        self.assertIsNone(self.app.images.unavailable('raw'))
        self.assertFalse(vectors.any())
        self.assertTrue(np.isfinite(metrics['Background SD']).all())

    def test_rerun_blocks_warm_and_inflight_banks_but_preserves_labels(self):
        self.src['source_revision'] = 'first'
        verify = self.src['verify_revision'] = Mock()
        self.http.post('save', doc=self.doc)
        self.app.features.get('raw', 72)
        self.assertEqual(verify.call_count, 2)
        verify.side_effect = ValueError('Job changed')
        page = self.http.request('/', status=409)
        self.assertIn(b'Job changed', page)
        self.assertNotIn(self.app.token.encode(), page)
        with self.assertRaisesRegex(ValueError, 'Job changed'):
            self.app.features.get('raw', 72)
        verify.side_effect = [None, ValueError('Job changed')]
        with self.assertRaisesRegex(ValueError, 'Job changed'):
            self.app.features.get('denoised', 72)
        self.assertEqual(len(list(self.app.directory.glob('features-*.npy'))), 1)
        self.src['source_revision'] = 'second'
        verify.side_effect = None
        reopened = pc.App(self.src, self.root)
        self.assertEqual(reopened.features.available('raw', 72), 0)
        self.assertEqual(reopened.doc, self.doc)


if __name__ == '__main__':
    unittest.main()
