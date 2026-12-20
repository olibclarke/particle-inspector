"""Local, synthetic MRC micrographs for the RELION STAR input path."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mrcfile
import numpy as np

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
        with patch('relion_mrc.np.memmap', side_effect=AssertionError('read pixels at startup')):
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
