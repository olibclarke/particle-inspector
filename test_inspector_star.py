"""Tests for RELION particle indexing and byte-preserving subset downloads."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from inspector_star import read_star


HEADER = b'loop_\n_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n'
LEGACY = b'data_images\n' + HEADER
OPTICS = (
    b'\xef\xbb\xbf# version 30001\r\ndata_optics\r\n\r\nloop_\r\n'
    b'_rlnOpticsGroupName #1\r\n_rlnOpticsGroup #2\r\n_rlnImagePixelSize #3\r\n'
    b'"First group" 1 1.2345678912\r\nGroup2 2 2.50000\r\n\r\n'
)


class StarTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'particles.star'

    def parse(self, content):
        self.path.write_bytes(content)
        return read_star(self.path)

    def test_modern_snapshot_and_original_rows(self):
        prefix = (OPTICS + b'data_particles\n' + HEADER + b'_rlnImageName #4\n'
                  b'_rlnOpticsGroup #5\n_rlnCustomField #6\n')
        first = b"  'a #1.mrc' 2.340000 55.0 000001@stack.mrcs 1 ? # one\n"
        middle = b' b.mrc 3.4 33.5 000012@stack.mrcs 2 7.8e-7\n'
        last = b'  "d\\mic 3.mrc" 1.2312345678901  122 000345@stack.mrcs 1 "x y" \n'
        suffix = b'stop_\n\ndata_general\n_rlnInfo "unrelated field"\n'
        original = prefix + first + middle + last + suffix
        table = self.parse(original)
        self.path.write_bytes(LEGACY + b'other.mrc 55 66\n')
        self.assertEqual(table.digest, sha256(original).hexdigest())
        self.assertEqual(len(table), 3)
        self.assertEqual(table.optics[0], dict(rlnOpticsGroupName='First group',
                                               rlnOpticsGroup='1', rlnImagePixelSize='1.2345678912'))
        self.assertEqual(len(table.optics), 2)
        self.assertEqual(table.columns, ('rlnMicrographName', 'rlnCoordinateX', 'rlnCoordinateY',
                                         'rlnImageName', 'rlnOpticsGroup', 'rlnCustomField'))
        rows = list(table.particles())
        self.assertEqual(rows[0], ('a #1.mrc', '2.340000', '55.0', '000001@stack.mrcs', '1', '?'))
        self.assertEqual(rows[-1][0], 'd\\mic 3.mrc')
        self.assertEqual(rows[-1][-1], 'x y')
        self.assertEqual(list(table.particles()), rows)
        self.assertEqual(table.subset([2, 0, 1]), original)
        selected = table.subset([2, 0])
        self.assertEqual(selected, prefix + first + last + suffix)
        self.assertEqual(list(self.parse(selected).particles()), [rows[0], rows[2]])

    def test_legacy_and_duplicate_particle_data(self):
        for block in [b'data_images\n', b'data_\n', b'data_particles\n']:
            header = block + HEADER
            table = self.parse(header + b'mic.mrc 10 20\nother.mrc 12 3\nmic.mrc 10 20')
            self.assertEqual(table.optics, [])
            self.assertEqual(table.subset([2]), header + b'mic.mrc 10 20')
            self.assertEqual(table.subset([2, 0]), header + b'mic.mrc 10 20\nmic.mrc 10 20')

    def test_unicode_paths_have_the_same_width_when_indexed_and_decoded(self):
        name = 'Field\u00a01_µm.mrc'
        table = self.parse(LEGACY + f'{name} 10 20\n'.encode())
        self.assertEqual(list(table.particles()), [(name, '10', '20')])

    def test_control_separator_cannot_shift_coordinates(self):
        table = self.parse(LEGACY + b'mic.mrc\x1c9 10 20\n')
        with self.assertRaisesRegex(ValueError, 'row width'):
            list(table.particles())

    def test_wrapped_and_shared_rows(self):
        table = self.parse(LEGACY + b"mic.mrc 10 # wrapped\n  20  'two mic.mrc'  2  3\n"
                           b"# divider\nx.mrc 1 2  y.mrc 3 4\n")
        rows = list(table.particles())
        self.assertEqual(rows, [('mic.mrc', '10', '20'), ('two mic.mrc', '2', '3'),
                                ('x.mrc', '1', '2'), ('y.mrc', '3', '4')])
        for ids in ([0], [3], [1, 2], [2, 0], [3, 1]):
            with self.subTest(ids=ids):
                selected = self.parse(table.subset(ids))
                self.assertEqual(list(selected.particles()), [rows[i] for i in sorted(ids)])

    def test_invalid_rows(self):
        table = self.parse(LEGACY + b'mic.mrc 1 2\nx.mrc 3 4\n')
        for ids in (None, 0, [], {}, '0', b'\x00', [0, 0], [False], [1.0], ['0'], [2], [-1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                table.subset(ids)

    def test_bad_tables(self):
        valid = LEGACY + b'mic.mrc 10 20\n'
        for data in (b'', HEADER + b'mic.mrc 1 2\n', LEGACY, valid + valid,
                     OPTICS + OPTICS[3:] + valid, LEGACY + b'mic.mrc 10 20 30\n',
                     LEGACY + b'mic.mrc 10\n' + valid, LEGACY + b'_rlnCoordinateY #4\n',
                     LEGACY + b"'mic.mrc 10 20\n", LEGACY + b';mic.mrc 10 20\n',
                     valid.replace(b'_rlnCoordinateX', b'_rlnOther'), b'\0' + valid):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.parse(data)


if __name__ == '__main__':
    unittest.main()
