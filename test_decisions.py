"""Sparse decision and manual-center updates on a temporary, offline review."""
from tempfile import TemporaryDirectory
import unittest

import particle_inspector as pc
from test_app import fake_source


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pc.imports()

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name
        self.src = fake_source()
        self.app = pc.App(self.src, self.directory)

    def save(self, **patch):
        patch.setdefault('identity', self.src['identity'])
        return self.app.post('save', dict(token=self.app.token, revision=self.app.rev, patch=patch))

    def test_changes_round_trip_and_keep_unrelated_rows(self):
        first = self.save(classes=['Full'], labels=[[1, 2, 2], [5, 1, -1]], positive=[3],
                          centers={'0': [56., 70.], '3': [63., 80.]}, kind='denoised')
        self.assertEqual(first['revision'], 1)
        self.assertEqual(self.app.doc['labels'], [0, 2, 2, 0, 0, -1])
        self.assertIn('geometry', first)
        original = self.app.doc
        self.assertEqual(self.save(labels=[[2, 1, 1]], negative=[0]), {'revision': 2})
        self.assertEqual(original['labels'][2], 2)
        third = self.save(centers={'0': None}, labels=[[5, 1, 0]], feedback=False)
        self.assertIn('geometry', third)
        self.assertIn('0', original['centers'])
        resumed = pc.App(self.src, self.directory)
        self.assertEqual(resumed.rev, 3)
        self.assertEqual(resumed.doc, dict(identity=self.src['identity'], labels=[0, 2, 1, 0, 0, 0],
                         classes=['Full'], positive=[3], negative=[0], centers={'3': [63., 80.]},
                         kind='denoised', diameter=72., feedback=False))
        with self.assertRaisesRegex(ValueError, 'Another tab'):
            self.app.post('save', dict(token=self.app.token, revision=2, patch={}))

    def test_packed_mask_little_bit_first_and_signed_values(self):
        self.save(labels=[[0, 6, 1]])
        self.save(packedLabels=bytes([0b100101, 255, 0, 2]), classes=['Other'])
        self.assertEqual(self.app.doc['labels'], [-1, 1, 0, 1, 1, 2])
        # Preserve source indices across both byte boundaries and the last partial byte.
        src = dict(identity='large', uids=range(100028), diameter=72.)
        bitmap = bytearray((len(src['uids'])+7)//8)
        bitmap[0], bitmap[1], bitmap[-1] = 128, 1, 8
        doc = pc.merge_review_patch(None, dict(identity='large', packedLabels=bytes(bitmap)+b'\x01\xff\x01'), src)
        self.assertEqual(doc['labels'][7:9], [1, -1])
        self.assertEqual(doc['labels'][-1], 1)
        self.assertEqual(doc['labels'].count(0), 100025)

    def test_invalid_patches_cannot_partially_apply(self):
        self.save(labels=[[0, 1, 1]], centers={'0': [50., 51.]})
        saved = self.app.session.read_bytes()
        for patch in (
                dict(identity='other'), dict(unknown=1), dict(classes=['Bad name']),
                dict(centers={'6': None}), dict(centers={'01': None}), dict(centers={'0': [999, 3]}),
                dict(centers=[]), dict(feedback=0), dict(labels=None), dict(labels=[[0, 2]]),
                dict(labels=[[False, 1, 1]]), dict(labels=[[1, 1, True]]), dict(labels=[[1, 1, 2]]),
                dict(labels=[[-1, 2, 1]]), dict(labels=[[0, 0, 1]]), dict(labels=[[5, 2, 1]]),
                dict(labels=[[0, 2, -1], [1, 1, 0]]), dict(labels=[[2, 1, 0], [0, 1, -1]]),
                dict(labels=[], packedLabels=b'\x01\x00'), dict(packedLabels='bad'),
                dict(packedLabels=b'\x40\x01'), dict(packedLabels=b'\x01\xfe'),
                dict(packedLabels=b'\x01\x01\x00'), dict(packedLabels=b'\x03\x00')):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.save(**patch)
            self.assertEqual(self.app.session.read_bytes(), saved)
            self.assertEqual(self.app.rev, 1)
            self.assertEqual(self.app.doc['labels'], [1, 0, 0, 0, 0, 0])
            self.assertEqual(self.app.doc['centers'], {'0': [50., 51.]})


if __name__ == '__main__':
    unittest.main()
