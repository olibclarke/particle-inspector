"""Resource limits, numerical fallback and opt-in policy without a GPU or driver."""
from contextlib import redirect_stderr
from io import StringIO
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cs_bridge
import inspector_cuda as cuda
from inspector_images import Images
import inspector_rank as rank
import particle_inspector as app


BUS = "0000:01:00.0"
UUID = "GPU-01234567-abcd-1234-abcd-0123456789ab"


class DeviceTests(unittest.TestCase):
    def test_cli_opt_in(self):
        with patch.object(app, 'launch') as launch, patch.object(app, 'imports'), \
                patch.object(os, 'umask'), redirect_stderr(StringIO()):
            app.main([])
            self.assertIsNone(getattr(launch.call_args.args[0], 'accelerator', None))
            for args in [['--cuda-prep'], ['--cuda-device', '0'], ['--cuda-device', 'auto'],
                         ['--cuda-device', BUS, '--offline', 'test.html']]:
                with self.assertRaises(SystemExit):
                    app.main(args)
            app.main(['--cuda-device', '0000'+BUS, '--cuda-prep'])
            args = launch.call_args.args[0]
            self.assertTrue(args.choose and args.accelerator.prepare)
            self.assertEqual(args.accelerator.bus, BUS)
            self.assertTrue(args.accelerator._closed)

    @patch('inspector_cuda.sys.platform', 'linux')
    @patch('inspector_cuda.subprocess.check_output')
    def test_telemetry_and_mask(self, query):
        with patch.dict(os.environ, {}, clear=True):
            for tail in ['4095,8192,0,55', '8192,49140,0,51', '20000,49140,25,70',
                         '20000,49140,7,78', '20000,49140,N/A,50', '20000,49140,-1,50']:
                query.return_value = f'0000{BUS},{UUID},{tail}'
                with self.assertRaises((RuntimeError, ValueError)):
                    cuda._probe(BUS)
            query.return_value = f'0000{BUS},{UUID},20000,49140,5,60'
            self.assertEqual(cuda._probe(BUS), UUID)
            with self.assertRaises(RuntimeError):
                cuda._probe('0000:02:00.0')
            for mask in ('', '0', '0,1', UUID + ',0', UUID[:-1]+'c'):
                os.environ['CUDA_VISIBLE_DEVICES'] = mask
                with self.assertRaises(RuntimeError):
                    cuda._probe(BUS)
            os.environ['CUDA_VISIBLE_DEVICES'] = UUID
            self.assertEqual(cuda._probe(BUS), UUID)

    def test_invalid_inputs_rejected_before_launch(self):
        acc = cuda.Accelerator(BUS)
        for args in [('score', 8193, 1), ('score', 8192, 9), ('score', 1, 65),
                     ('score', -1, 4), ('score', 1, True), ('score', 1.0, 1),
                     ('crop', 1, 129), ('crop', cuda.MAX_PLANE//4+1, 1),
                     ('bin', cuda.MAX_PLANE//2+1, 8), ('bin', 32, 1), ('bad', 1, 1)]:
            with self.assertRaises(ValueError):
                cuda._validate(*args)
        with patch.object(acc, '_start') as start:
            for args in [('bin', np.zeros((5, 8), 'f2'), 2),
                         ('score', np.zeros((10, 16, 16, 2), 'f2'), np.zeros((1, 3), 'f4')),
                         ('crop', np.zeros((4, 4), 'f4'), np.zeros((1, 2), 'f8'), 769)]:
                with self.assertRaises(ValueError):
                    acc._request(*args)
            start.assert_not_called()

    def test_idle_and_stale_process_cleanup(self):
        acc = cuda.Accelerator(BUS)
        proc, buf = acc._proc, acc._buf = Mock(), Mock()
        acc._reap(Mock())
        buf.close.assert_not_called()
        acc._reap(proc)
        proc.stdin.close.assert_called_once()
        proc.stdout.close.assert_called_once()
        buf.close.assert_called_once()
        self.assertFalse(acc.status()['active'])
        acc.close()


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.acc = cuda.Accelerator(BUS)
        self.addCleanup(self.acc.close)
        self.z = np.random.default_rng(52).normal(size=(2077,16,16,2)).astype('f2')
        self.z[1] = self.z[0]
        self.z[4] = 0

    def test_interrupted_feedback_and_batch_size(self):
        pos, neg = list(range(33)), list(range(33, 64))
        expected = rank.rank(self.z, pos, neg)
        starts = []
        def report(sl, values):
            starts.extend(range(sl.start, sl.stop))
            np.testing.assert_allclose(values, expected[sl], atol=2e-6, rtol=0)

        def simulate(op, x, refs):
            self.assertEqual(op, 'score')
            self.assertLessEqual(len(x) * len(refs), cuda.MAX_PAIRS)
            if self.acc.score_rows:
                raise BrokenPipeError()
            return rank._ncc(rank._references(refs), x)

        with patch.object(self.acc, '_request', side_effect=simulate), redirect_stderr(StringIO()):
            result = self.acc.rank(self.z, pos, neg, on_batch=report)
        self.assertEqual(starts, list(range(len(self.z))))
        np.testing.assert_allclose(result, expected, atol=2e-6, rtol=0)
        self.assertEqual(self.acc.score_rows, 1024)
        self.assertTrue(self.acc.status()['cooling_down'])
        self.assertIs(self.acc.ranker(1_000_000), rank.rank)

    def test_contended_and_small_queries(self):
        acc = self.acc
        with patch.object(acc, '_request') as req, acc._lock:
            self.assertIs(acc.ranker(100_000), rank.rank)
            np.testing.assert_array_equal(acc.rank(self.z, [7], []), rank.rank(self.z, [7], []))
            req.assert_not_called()
        self.assertIs(acc.ranker(5_000), rank.rank)
        with patch.object(acc, '_request') as req:
            self.assertIs(acc.ranker(100_000), rank.rank)
            self.assertTrue(acc._lock.acquire(timeout=3))
            acc._lock.release()
            req.assert_called_once()
        self.assertEqual(acc.ranker(1_700_000), acc.rank)
        acc.close()
        self.assertIs(acc.ranker(1_700_000), rank.rank)


class PreparationTests(unittest.TestCase):
    def test_strips_and_contention(self):
        acc = cuda.Accelerator(BUS, prepare=True)
        raw = np.arange(29*23, dtype='f2').reshape(29, 23)
        self.assertIsNone(cuda.Accelerator(BUS).bin_raw(raw, 4))
        with patch.object(acc, '_active', return_value=True), \
                patch('inspector_cuda.MAX_PLANE', 8*23*2), \
                patch.object(acc, '_request', side_effect=lambda op, a, m: cs_bridge._bin_raw(a,m)) as req:
            with acc._lock:
                self.assertIsNone(acc.bin_raw(raw, 4))
            self.assertIsNone(acc.bin_raw(raw[:, ::2], 4))
            self.assertIsNone(acc.bin_raw(raw.astype('f4'), 4))
            np.testing.assert_array_equal(acc.bin_raw(raw, 4), cs_bridge._bin_raw(raw, 4))
            self.assertEqual(req.call_count, 4)
            self.assertTrue(all(c.args[1].nbytes <= cuda.MAX_PLANE for c in req.call_args_list))
            req.side_effect = TimeoutError()
            with redirect_stderr(StringIO()):
                self.assertIsNone(acc.bin_raw(raw, 4))
            self.assertEqual(acc.bin_fields, 1)
            self.assertTrue(acc.status()['cooling_down'])

    def test_only_prepare_can_offload(self):
        plane = np.arange(128*128, dtype='f4').reshape(128,128)
        src = dict(sources=['raw'], images=[dict(shape=plane.shape, psize_A=1.)], read=Mock(return_value=plane),
                   read_accelerated=Mock(return_value=plane), diameter=64, fields=np.zeros(8, int),
                   xy=np.array([(i+30,32) for i in range(8)]))
        rows = [4,3,2,0,5,7,6,1]
        images = Images(src)
        images.accelerator = cuda.Accelerator(BUS, prepare=True)
        with patch.object(images.accelerator, 'crops', return_value=None) as crops:
            expected = images.crops(rows, 'raw')
            crops.assert_not_called()
            src['read_accelerated'].assert_not_called()
        images = Images(src)
        images.accelerator = cuda.Accelerator(BUS, prepare=True)
        with patch.object(images.accelerator, '_active', return_value=True), \
                patch.object(images.accelerator, '_request', return_value=expected) as submit, \
                images.preparing():
            np.testing.assert_array_equal(images.crops(rows, 'raw'), expected)
            src['read_accelerated'].assert_called_once()
            np.testing.assert_array_equal(submit.call_args.args[2], src['xy'][rows])
            self.assertEqual(images.accelerator.crop_rows, 8)


if __name__ == '__main__':
    unittest.main()
