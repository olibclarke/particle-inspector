"""Local, synthetic MRC micrographs for the RELION STAR input path."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mrcfile
import numpy as np

from inspector_pixels import UnusableImage
import relion_mrc
from relion_mrc import open_micrographs


class RelionMRCTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.star = self.root / 'Select/job005/particles.star'
        self.star.parent.mkdir(parents=True)
        self.star.touch()
        self.pixels = np.arange(17*19).reshape(17, 19).astype(np.float32)

    def write(self, path, data=None, pixel=1.25, **fields):
        path.parent.mkdir(parents=True, exist_ok=True)
        with mrcfile.new(path) as mrc:
            mrc.set_data(self.pixels if data is None else data)
            mrc.voxel_size = pixel
            mrc.set_extended_header(np.zeros(32, dtype='V1'))
            for name, value in fields.items():
                setattr(mrc.header, name, value)
        return path

    def test_paths_and_lazy_read(self):
        rel = 'MotionCorr/job002/Movie one.mrc'
        first = self.write(self.root / rel, self.pixels.astype(np.float16))
        second = self.write(self.star.parent / 'field.mrcs', self.pixels.astype(np.int16))
        third = self.write(self.root / 'other' / 'absolute.mrc', pixel=2.)
        with patch('relion_mrc.np.fromfile', side_effect=AssertionError('read pixels at startup')):
            images = open_micrographs([rel, '1@field.mrcs', str(third)], self.star)
        self.assertEqual([row.path for row in images], [first, second, third])
        self.assertEqual([row.pixel for row in images], [1.25, 1.25, 2.])
        self.assertEqual(len({row.identity for row in images}), 3)
        for row in images:
            self.assertEqual(row.shape, self.pixels.shape)
            full = row.read(1)
            self.assertEqual(full.dtype, np.float32)
            np.testing.assert_array_equal(full, self.pixels)
            full[:] = -9
            binned = row.read(3)
            self.assertEqual(binned.dtype, np.float32)
            np.testing.assert_array_equal(binned, self.pixels[1:15:3, 1:18:3])
            for factor in [0, -1, True, 1.5, 18]:
                with self.assertRaises(ValueError):
                    row.read(factor)

    def test_native_and_binned_pixels(self):
        # One float32 step at the corner is not sufficient texture. A faint
        # but real signal should pass even at a very small absolute scale.
        flat = np.full_like(self.pixels, .1)
        nearly_flat = flat.copy()
        nearly_flat[-1, -1] = np.nextafter(flat[0, 0], np.float32(0))
        checker = (np.indices(self.pixels.shape).sum(axis=0) % 2).astype(np.float32)
        for name, data, reason in [('masked', flat, 'constant'),
                                   ('roundoff', nearly_flat, 'near_constant'),
                                   ('binned', checker, 'constant')]:
            path = self.write(self.root / (name + '.mrc'), data)
            image, = open_micrographs([path.name], self.star)
            with self.assertRaises(UnusableImage) as error:
                image.read(2)
            self.assertEqual(error.exception.reason, reason)
            self.assertIn(path.name, str(error.exception))
        weak = self.pixels * np.float32(1e-26)
        self.write(self.root / 'weak.mrc', weak)
        image, = open_micrographs(['weak.mrc'], self.star)
        np.testing.assert_array_equal(image.read(1), weak)
        self.assertGreater(np.ptp(image.read(2)), 0)

    def test_nonfinite_discarded_edge_is_still_reported(self):
        for i, bad in enumerate([np.nan, np.inf, -np.inf]):
            path = self.write(self.root / f'edge{i}.mrc')
            with path.open('r+b') as handle:
                handle.seek(-4, os.SEEK_END)
                handle.write(np.float32(bad).tobytes())
            image, = open_micrographs([path.name], self.star)
            for factor in (1, 3):
                with self.assertRaises(UnusableImage) as error:
                    image.read(factor)
                self.assertEqual(error.exception.reason, 'nonfinite')

    def test_strip_reads_match_full_plane_averages(self):
        pixels = np.random.default_rng(457).normal(size=(2049, 2051)).astype('f2')
        self.write(self.root / 'large.mrc', pixels)
        image, = open_micrographs(['large.mrc'], self.star)
        with patch('relion_mrc.np.fromfile', wraps=np.fromfile) as reader:
            actual = image.read(3)
            self.assertGreater(reader.call_count, 1)
        expected = pixels[:, :2049].reshape(683, 3, 683, 3).mean((1, 3), dtype=np.float32)
        np.testing.assert_array_equal(actual, expected)

    def test_recheck_open_file_and_project_alias_after_binning(self):
        path = self.write(self.root / 'first/image.mrc')
        self.write(self.root / 'second/image.mrc')
        alias = self.root / 'current'
        alias.symlink_to(path.parent, target_is_directory=True)
        image, = open_micrographs(['image.mrc'], self.star, alias)
        original = relion_mrc._read_binned

        def change_alias(*args):
            result = original(*args)
            alias.unlink()
            alias.symlink_to(self.root / 'second', target_is_directory=True)
            return result

        with patch('relion_mrc._read_binned', change_alias), self.assertRaisesRegex(ValueError, 'changed'):
            image.read(3)

        def edit(*args):
            result = original(*args)
            stamp = path.stat()
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
            return result

        image, = open_micrographs([str(path)], self.star)
        with patch('relion_mrc._read_binned', edit), self.assertRaisesRegex(ValueError, 'changed'):
            image.read(3)

    def test_short_read_is_structural(self):
        path = self.write(self.root / 'shortread.mrc')
        image, = open_micrographs([str(path)], self.star)
        with patch('relion_mrc.np.fromfile', return_value=np.zeros(8)), \
                self.assertRaisesRegex(ValueError, 'truncated') as error:
            image.read(3)
        self.assertNotIsInstance(error.exception, UnusableImage)

    def test_ambiguous_paths_and_explicit_project(self):
        near = self.write(self.star.parent / 'image.mrc')
        far = self.write(self.root / 'image.mrc', pixel=2.)
        with self.assertRaisesRegex(ValueError, 'Ambiguous.*project-dir'):
            open_micrographs(['image.mrc'], self.star)
        image, = open_micrographs(['image.mrc'], self.star, self.root)
        self.assertEqual(image.path, far)
        with self.assertRaisesRegex(ValueError, 'Missing.*project-dir'):
            open_micrographs(['nested/image.mrc'], self.star, near.parent)
        with self.assertRaisesRegex(ValueError, 'directory'):
            open_micrographs(['image.mrc'], self.star, self.root / 'absent')

    def test_unicode_spaces_and_big_endian_data(self):
        path = self.write(self.root / 'Field\u00a01_µm.mrc', self.pixels.astype('>f4'))
        image, = open_micrographs([path.name], self.star)
        np.testing.assert_array_equal(image.read(1), self.pixels)
        with self.assertRaisesRegex(ValueError, 'valid _rlnMicrographName'):
            open_micrographs(['invalid\x00.mrc'], self.star)

    def test_sampling_fallback(self):
        for index, pixel in enumerate([0., (1.25, 1.27, 0.)]):
            target = self.write(self.root / f'{index}.mrc', pixel=pixel)
            image, = open_micrographs([target.name], self.star)
            self.assertIsNone(image.pixel)

    def test_legacy_blank_map_and_stamp_require_exact_layout(self):
        path = self.write(self.root / 'legacy.mrc')
        original = path.read_bytes()
        legacy = original[:208] + bytes(8) + original[216:]
        path.write_bytes(legacy)
        image, = open_micrographs([path.name], self.star)
        np.testing.assert_array_equal(image.read(1), self.pixels)
        invalid = [legacy[:-4], legacy + b'junk', original[:212] + legacy[212:],
                   legacy[:212] + original[212:], legacy[:64] + bytes(4) + legacy[68:]]
        for bad in invalid:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                open_micrographs([path.name], self.star)

    def test_reject_stacks_unsupported_axes_and_truncation(self):
        self.write(self.root / 'stack.mrcs', np.stack([self.pixels]*2))
        self.write(self.root / 'bad.mrc', mapr=1, mapc=2)
        self.write(self.root / 'complex.mrc', self.pixels.astype(np.complex64))
        path = self.write(self.root / 'short.mrc')
        path.write_bytes(path.read_bytes()[:-1])
        for name, message in [('stack.mrcs', 'single'), ('1@stack.mrcs', 'single'),
                              ('2@stack.mrcs', 'single'), ('bad.mrc', 'axis order'),
                              ('complex.mrc', 'real-valued'), ('short.mrc', 'truncated'),
                              ('field.png', 'MRC'), ('?', 'MicrographName')]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                open_micrographs([name], self.star)

    def test_job_alias_and_file_changes(self):
        path = self.write(self.root / 'MotionCorr/job001/image.mrc')
        other = self.write(self.root / 'MotionCorr/job002/image.mrc')
        alias = self.root / 'MotionCorr/aligned'
        alias.symlink_to(path.parent, target_is_directory=True)
        direct, linked = open_micrographs(['MotionCorr/job001/image.mrc',
                                            'MotionCorr/aligned/image.mrc'], self.star)
        self.assertEqual(linked.identity, direct.identity)
        alias.unlink()
        alias.symlink_to(other.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'changed'):
            linked.read(1)
        other.replace(path)
        with self.assertRaisesRegex(ValueError, 'changed'):
            direct.read(1)
        updated, = open_micrographs([str(path)], self.star)
        self.assertNotEqual(updated.identity, direct.identity)


if __name__ == '__main__':
    unittest.main()
