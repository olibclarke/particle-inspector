"""Coordinate, sampling, metadata and selection checks for RELION imports."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import mrcfile
import numpy as np

import particle_inspector as pc
from inspector_relion import open_relion
import test_app


OPTICS = """data_optics
loop_
_rlnOpticsGroup
_rlnImagePixelSize
_rlnMicrographPixelSize
_rlnVoltage
2 6 2 300
1 3 1 200

"""
LOOP = """data_particles
loop_
_rlnMicrographName
_rlnCoordinateX
_rlnCoordinateY
"""
HEADER = LOOP + """_rlnOpticsGroup
_rlnOriginXAngst
_rlnOriginYAngst
_rlnDefocusU
_rlnDefocusV
_rlnCustom
_rlnLabel
"""
ROWS = ["a.mrc 40 60 1 1.5 -2.0 10000 11000 0.000005 'particle one'\n",
        "b.mrc 40 60 2 -2 4 14000 12000 ? second\n",
        "a.mrc 80 60 1 0 0 11000 9000 -4 third\n"]


class RelionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pc.imports()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / 'picks.star'
        self.path.write_text(OPTICS + HEADER + ''.join(ROWS))
        self.image = np.arange(241 * 241, dtype=np.float32).reshape(241, 241)
        for file, scale in [('a.mrc', 1.), ('b.mrc', 2.)]:
            with mrcfile.new(self.root / file, data=self.image) as m:
                m.voxel_size = scale

    def load(self, **options):
        return open_relion(self.path, diameter=160., **options)

    def test_optics_centers_derived_metrics_and_binning(self):
        src = self.load()
        self.assertIsNone(src['publish'])
        np.testing.assert_array_equal(src['fields'], [0, 1, 0])
        np.testing.assert_allclose(src['xy'], [[19.75, 29.75], [40, 60], [39.75, 29.75]])
        self.assertEqual([row['psize_A'] for row in src['images']], [2., 2.])
        np.testing.assert_array_equal(src['read'](0, 'raw'),
            self.image[:-1, :-1].reshape(120,2,120,2).mean((1,3)))
        app = pc.App(src, self.root)
        self.assertFalse(app.metadata()['livePreview'] or app.metadata()['connected'])
        self.assertEqual(app.metadata()['starName'], 'picks')
        self.assertNotIn('rlnLabel', app.metrics)
        self.assertNotIn('rlnCoordinateY', app.metadata()['keys'])
        self.assertIn('rlnCoordinateX', app.metadata()['keys'])
        for key, expected in [('rlnCustom', [5e-6, np.nan, -4]),
                              ('rlnVoltage', [200, 300, 200]),
                              ('rlnImagePixelSize', [3, 6, 3]),
                              ('Picks on field', [2, 1, 2]),
                              ('Nearest neighbor (Å)', [40, np.nan, 40]),
                              ('Edge distance (Å)', [40.5, 81, 60.5]),
                              ('defocus_A', [10500, 13000, 10000]),
                              ('Astigmatism (Å)', [1000, 2000, 2000]),
                              ('Origin shift (Å)', [2.5, np.sqrt(20), 0])]:
            np.testing.assert_allclose(app.metrics[key], expected, err_msg=key)
        aligned = self.load(apply_origins=True)
        self.assertNotEqual(aligned['identity'], src['identity'])
        np.testing.assert_allclose(aligned['xy'], [[19, 30.75], [41, 58], [39.75, 29.75]])
        self.assertEqual(aligned['star'].subset([1]), (OPTICS + HEADER + ROWS[1]).encode())
        self.assertEqual(self.load()['identity'], src['identity'])

    def test_pixel_origins_use_image_sampling_and_edges_are_retained(self):
        head = HEADER.replace('Angst', '')
        self.path.write_text(OPTICS + head + ''.join(ROWS) + 'a.mrc 240 240 1 0 0 100 200 1 last\n')
        source = self.load(apply_origins=True)
        self.assertEqual(source['images'][0]['shape'], [241,241])
        np.testing.assert_allclose(source['xy'], [[35.5, 66], [46, 48], [80,60], [240,240]])

    def test_image_sampling_is_not_coordinate_sampling(self):
        self.path.write_text(LOOP + '_rlnImagePixelSize\na.mrc 80 40 7\n')
        self.assertEqual(self.load()['metrics']['Micrograph pixel size (Å)'][0], 1.)
        with mrcfile.open(self.root / 'a.mrc', mode='r+') as m:
            m.voxel_size = 0
        with self.assertRaisesRegex(ValueError, 'micrograph-pixel-size'):
            self.load()
        src = self.load(micrograph_pixel_size=2)
        self.assertEqual(src['images'][0]['psize_A'], 2)
        self.path.write_text(LOOP + '_rlnDetectorPixelSize\n_rlnMagnification\na.mrc 80 40 5 40000\n')
        self.assertEqual(self.load()['metrics']['Micrograph pixel size (Å)'][0], 1.25)

    def test_symlinked_star_preserves_both_path_roots(self):
        other = self.root / 'inputs'
        other.mkdir()
        target = self.path.rename(other / 'original.star')
        self.path.symlink_to(target)
        self.assertEqual(len(self.load()['images']), 2)
        with mrcfile.new(other / 'a.mrc', data=self.image) as mic:
            mic.voxel_size = 2
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            self.load()
        self.assertEqual(len(self.load(project_dir=self.root)['images']), 2)

    def test_legacy_origin_sampling_falls_back_per_particle(self):
        self.path.write_text(LOOP + '_rlnOriginX\n_rlnOriginY\n_rlnImagePixelSize\n'
                             '_rlnDetectorPixelSize\n_rlnMagnification\n'
                             'a.mrc 40 60 1 -2 3 5 40000\n'
                             'b.mrc 40 60 1 -2 ? 5 40000\n')
        src = self.load(apply_origins=True)
        np.testing.assert_allclose(src['xy'], [[18.25, 32.75], [39.375, 61.25]])

    def test_bad_sampling_or_class_never_discards_a_whole_column(self):
        for label, bad in [('rlnMicrographPixelSize', 'oops'), ('rlnMicrographPixelSize', 'inf'),
                           ('rlnClassNumber', 'oops'), ('rlnClassNumber', '1.5')]:
            self.path.write_text(LOOP + f'_{label}\na.mrc 40 60 2\nb.mrc 40 60 {bad}\n')
            with self.subTest(label=label, bad=bad), self.assertRaisesRegex(ValueError, label):
                self.load()
        self.path.write_text(OPTICS.replace('2 6 2 300', '2 6 oops 300') + HEADER + ''.join(ROWS))
        with self.assertRaisesRegex(ValueError, 'rlnMicrographPixelSize'):
            self.load()

    def test_mixed_classes_and_optics_across_batches(self):
        optics = OPTICS.replace('2 6', '2.0 6')
        header = optics + LOOP + '_rlnOpticsGroup\n_rlnClassNumber\n_rlnCustom\n'
        first = 'a.mrc 1 2 1 2 4\n'
        last = 'b.mrc 4 5 2 ? text\n'
        self.path.write_text(header + first * 4096 + last)
        src = self.load()
        self.assertNotIn('rlnCustom', src['metrics'])
        self.assertEqual(src['metrics']['rlnClassNumber'][4095], 2)
        self.assertTrue(np.isnan(src['metrics']['rlnClassNumber'][4096]))
        self.assertEqual(src['metrics']['rlnVoltage'][4096], 300)
        # Missing assignments remain selectable even with just one known class.
        server = test_app.AppTests()
        server.app = pc.App(src, self.root)
        info = server.app.metadata()
        self.assertNotIn('rlnClassNumber', info['keys'])
        self.assertIn('rlnVoltage', info['keys'])
        self.assertTrue(info['partialClasses'])
        self.assertEqual(server.request('/column?key=rlnClassNumber'), [2] * 4096 + [None])
        self.assertEqual(src['star'].subset([4096, 0]), (header + first + last).encode())

    def test_constant_optics_and_classes_stay_in_star(self):
        header = OPTICS + LOOP + '_rlnOpticsGroup\n_rlnClassNumber\n'
        first = 'a.mrc 40 60 1 3\n'
        self.path.write_text(header + first + 'a.mrc 80 60 1 3\n')
        src = self.load()
        server = test_app.AppTests()
        server.app = pc.App(src, self.root)
        info = server.app.metadata()
        self.assertFalse(info['partialClasses'])
        for key in ['rlnVoltage', 'rlnClassNumber', 'rlnOpticsGroup', 'Micrograph pixel size (Å)']:
            self.assertNotIn(key, info['keys'])
        server.request('/column?key=rlnVoltage', status=400)
        self.assertIn('Edge distance (Å)', info['keys'])
        self.assertEqual(src['star'].subset([0]), (header + first).encode())

    def test_reject_bad_geometry_and_optics(self):
        for text, error in [
            (LOOP + 'a.mrc ? 10\n', 'finite'),
            (LOOP + 'a.mrc 241 12\n', 'outside'),
            (LOOP + '? 12 12\n', 'Missing'),
            (OPTICS + LOOP + 'a.mrc 50 60\n', 'OpticsGroup'),
            (OPTICS + HEADER + ROWS[0].replace('60 1 ', '60 9 '), 'OpticsGroup'),
            (OPTICS + HEADER + ROWS[0].replace('60 1 ', '60 X '), 'OpticsGroup'),
            (OPTICS + HEADER + ROWS[0] + ROWS[1].replace('b.mrc', 'a.mrc'), 'Inconsistent')]:
            self.path.write_text(text)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.load()
        self.path.write_text(LOOP + 'a.mrc 60 12\n')
        with self.assertRaisesRegex(ValueError, 'origins'):
            self.load(apply_origins=True)

    def test_export_endpoint_never_reads_a_path_from_browser(self):
        server = test_app.AppTests()
        server.app = pc.App(self.load(), self.root)
        self.assertEqual(server.post('star', rows=[2,0]), (OPTICS + HEADER + ROWS[0] + ROWS[2]).encode())
        for bad in ([], [-1], [True], [2,2], [3], None, 'a.mrc'):
            self.assertIn('error', server.post('star', 400, rows=bad))
        self.assertIn('error', server.post('star', 400, token='bad', rows=[1]))
        self.assertIn('error', server.post('publish', 400))
        server.app = pc.App(test_app.fake_source(), self.root)
        self.assertIn('error', server.post('star', 400, rows=[0]))

    def test_export_rechecks_selected_file_after_cached_read(self):
        src = self.load()
        server = test_app.AppTests()
        server.app = pc.App(src, self.root)
        images, features = server.app.images, server.app.features
        images.tile(0, 'raw')
        features.get('raw', 160.)
        path = self.root / 'a.mrc'
        original = path.stat()
        replacement = self.root / 'replacement.mrc'
        replacement.write_bytes((self.root / 'b.mrc').read_bytes())
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(path)
        self.assertEqual(path.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertEqual(path.stat().st_size, original.st_size)
        self.assertNotEqual(self.load()['identity'], src['identity'])
        for read, args in [(src['read'], (0, 'raw')), (images.tile, (0, 'raw')),
                           (features.get, ('raw', 160.)), (features.measurements, ('raw', 160., 0))]:
            with self.subTest(read=read), self.assertRaisesRegex(ValueError, 'a.mrc changed'):
                read(*args)
        batch = images.tiles(dict(kind='raw', items=[[0], [1]], lp=0., contrast=1., scale=1.5))
        self.assertEqual(batch[:4], bytes(4))
        self.assertGreater(int.from_bytes(batch[4:8], 'little'), 0)
        for rows in [[0, 1, 2], [2]]:
            self.assertIn('a.mrc changed', server.post('star', 400, rows=rows)['error'])
        # The last measurement belongs to b.mrc in field order. A change
        # to a.mrc must not block independent reads or exports of b.mrc.
        self.assertTrue(images.tile(1, 'raw'))
        np.testing.assert_array_equal(features.measurements('raw', 160., 2)['rows'], [1])
        self.assertEqual(server.post('star', rows=[1]), (OPTICS + HEADER + ROWS[1]).encode())
        (self.root / 'b.mrc').unlink()
        self.assertIn('b.mrc', server.post('star', 400, rows=[1])['error'])

    def test_changed_checkpoint_prefix_is_not_replayed(self):
        self.path.write_text(OPTICS + HEADER + ROWS[0] * 12 + ROWS[1])
        src = self.load()
        features = pc.App(src, self.root).features

        def pause(rows, vectors):
            self.assertTrue(0 < len(rows) < len(src['uids']))
            raise InterruptedError('Pause after one batch')

        with self.assertRaises(InterruptedError):
            features.get('raw', 160., on_batch=pause)
        reopened = pc.App(self.load(), self.root).features
        self.assertGreater(reopened.available('raw', 160.), 0)
        replacement = self.root / 'new.mrc'
        replacement.write_bytes((self.root / 'b.mrc').read_bytes())
        replacement.replace(self.root / 'a.mrc')
        with self.assertRaisesRegex(ValueError, 'a.mrc changed'):
            reopened.get('raw', 160., on_batch=lambda *_: self.fail('Replayed stale rows'))

    def test_reassigned_duplicate_alias_invalidates_the_field(self):
        alias = self.root / 'alias.mrc'
        alias.symlink_to(self.root / 'a.mrc')
        self.path.write_text(LOOP + 'a.mrc 70 80\nalias.mrc 40 20\n')
        src = self.load()
        self.assertEqual(len(src['images']), 1)
        self.assertEqual(src['star'].subset([0, 1]), self.path.read_bytes())
        alias.unlink()
        alias.symlink_to(self.root / 'b.mrc')
        with self.assertRaisesRegex(ValueError, 'alias.mrc changed'):
            src['read'](0, 'raw')
        with self.assertRaisesRegex(ValueError, 'alias.mrc changed'):
            src['star'].subset([1])


if __name__ == '__main__':
    unittest.main()
