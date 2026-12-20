"""Numerical and cache checks for Particle Inspector's centred-particle ranking."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import rotate

import inspector_rank as cr


Y, X = np.mgrid[:96, :96] - 47.5
R = np.hypot(X, Y) / 64


def texture():
    a = np.sin(0.12 * X - 0.16 * Y) + 0.6 * np.cos(0.21 * X + 0.07 * Y)
    return (a + 1.5 * np.exp(-((X - 11)**2 + (Y + 9)**2) / 45)).astype(np.float32)


def brute_force(descriptors, ids):
    """Reconstruct the band-limited polar images and rotate in real space."""
    z = descriptors.astype(np.float64)
    c = z[..., 0] + 1j * z[..., 1]
    c[:, 1:] /= np.sqrt(2)
    real = np.fft.irfft(c, n=64, axis=1)
    norm = np.linalg.norm(real.reshape(len(real), -1), axis=1)
    real /= np.where(norm > 0, norm, 1)[:, None, None]
    rotations = [np.roll(real[ids], t, axis=1).reshape(len(ids), -1) for t in range(64)]
    return np.max(np.stack(rotations) @ real.reshape(len(real), -1).T, axis=0)


class ParticleRankTests(unittest.TestCase):
    def test_rotation_offset_and_gain(self):
        a = texture()
        crops = np.stack([a, np.rot90(a), rotate(a, 33.75, reshape=False, mode="reflect"),
                          2.3 * a + 20, np.cos(30 * R)])
        z, metrics = cr.describe(crops)
        self.assertEqual(z.dtype, np.float16)
        self.assertEqual(z.shape, (5, 16, 16, 2))
        scores = cr.rank(z, [0], [])
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_allclose(scores[[0, 1, 3]], 1, atol=2e-6)
        self.assertGreater(scores[2], 0.998)
        self.assertLess(scores[4], 0.5)
        np.testing.assert_allclose(metrics["Interior − shell"][:2],
                                   metrics["Interior − shell"][3], atol=1e-6)

    def test_direct_ncc_oracle_and_feedback_against_least_squares(self):
        rng = np.random.default_rng(391)
        z, _ = cr.describe(rng.normal(size=(19, 96, 96)))
        pos, neg = [6, 12, 3], [13, 5, 0, 10]
        ids = pos + neg
        oracle = brute_force(z, ids)
        sims = cr.similarities(z, ids)
        self.assertEqual(sims.shape, (len(ids), len(z)))
        self.assertEqual(sims.dtype, np.float32)
        np.testing.assert_allclose(sims, oracle, atol=7e-7)
        delta = np.stack([oracle[:, i] - oracle[:, j] for i in pos for j in neg])
        lhs = np.vstack([delta, np.eye(len(ids)) * np.sqrt(0.05 * len(delta))])
        rhs = np.r_[np.ones(len(delta)), np.zeros(len(ids))]
        weights = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        best = oracle[:len(pos)].max(axis=0)
        expected = 0.5 * (best + weights @ oracle)
        np.testing.assert_allclose(cr.rank(z, pos, neg), expected, atol=1e-6)
        np.testing.assert_allclose(cr.fit_score(sims, pos, neg), expected, atol=1e-6)
        positive_only = 0.5 * (best + oracle[:len(pos)].mean(axis=0))
        np.testing.assert_allclose(cr.rank(z, pos, []), positive_only, atol=1e-6)
        np.testing.assert_allclose(cr.fit_score(sims[:len(pos)], pos, []), positive_only, atol=1e-6)

    def test_counterexample_demotes_similar_particle(self):
        rng = np.random.default_rng(302)
        target = texture()
        wrong = 0.65 * target + 0.7 * np.cos(25 * R)
        crops = np.stack([target, wrong, np.rot90(target), np.rot90(wrong)])
        crops += 0.1 * rng.normal(size=crops.shape)
        z, _ = cr.describe(crops)
        baseline = cr.rank(z, [0], [])
        revised = cr.rank(z, [0], [1])
        self.assertGreater(baseline[3], 0.55)
        self.assertGreater(revised[2] - revised[3], baseline[2] - baseline[3])
        self.assertLess(revised[3], baseline[3])

    def test_streamed_candidates_match_full_ranking_in_source_order(self):
        rng = np.random.default_rng(458)
        z, _ = cr.describe(rng.normal(size=(47, 96, 96)))
        pos = [9, 40, 2]
        for neg in ([], [39, 7, 1, 22]):
            with self.subTest(negative=neg):
                ids, p = cr.example_indices(len(z), pos, neg)
                np.testing.assert_array_equal(ids, pos + neg)
                self.assertEqual(p, len(pos))
                scorer = cr.Scorer(z[ids], p)
                expected = cr.rank(z, pos, neg)
                scores = np.empty_like(expected)
                for rows in np.array_split(rng.permutation(len(z)), 6):
                    scores[rows] = scorer.score(z[rows])
                np.testing.assert_allclose(scores, expected, atol=1e-6)
                np.testing.assert_array_equal(scorer.score(z), expected)
                self.assertEqual(scorer.score(z[:0]).shape, (0,))

    def test_scorer_validates_example_count(self):
        z = np.zeros((65, *cr.DESCRIPTOR_SHAPE), dtype=np.float16)
        for examples, p in [(z[:0], 1), (z, 1), (z[:2], 3), (z[:2], 0),
                            (z[:2], -1), (z[:2], True), (z[:2], 1.0)]:
            with self.subTest(n=len(examples), p=p), self.assertRaises(ValueError):
                cr.Scorer(examples, p)

    def test_known_shell_and_interior_contrast(self):
        # Symmetric +/- 2 exterior gives an exactly known background SD.
        shell = ((R >= 0.38) & (R < 0.50)).astype(float)
        exterior = (R >= 0.57) * np.sign(X)
        hollow = 6 * shell + 2 * exterior
        filled = hollow + 4 * (R < 0.30)
        crops = np.stack([hollow, filled, -filled])
        z, m = cr.describe(crops)
        np.testing.assert_allclose(m["Interior − shell"], [-3, -1, 1])
        np.testing.assert_allclose(m["Interior − background"], [0, 2, -2])
        np.testing.assert_allclose(m["Shell − background"], [3, 3, -3])
        np.testing.assert_allclose(m["Background SD"], 2)
        other, m2 = cr.describe(crops, radii=(0.35, 0.38, 0.5, 0.6, 0.70))
        self.assertLess(m2["Interior − shell"][1], m["Interior − shell"][1])
        np.testing.assert_array_equal(z, other)
        # Noise-free synthetic background must not produce infinities.
        _, m3 = cr.describe(shell[None])
        self.assertTrue(np.isfinite(m3["Interior − shell"]).all())
        self.assertLess(m3["Interior − shell"][0], 0)

    def test_shape_measurements_on_displaced_peaks_edges_and_rings(self):
        def spot(x, y):
            return np.exp(-((X-x)**2 + (Y-y)**2) / 26)

        ring = np.abs(R-.4) < .04
        crops = np.stack([spot(0, 0), spot(12, 8), spot(-12, -8), spot(36, 0),
                          X > 0, ring, texture(), np.rot90(texture()), 15 - 2*texture()])
        z, metrics = cr.describe(crops)
        offset, outer, coherence, peak = (metrics[key] for key in cr.SHAPE)
        self.assertLess(offset[0], .001)
        np.testing.assert_allclose(offset[1:3], 100 * np.hypot(12, 8) / 64, atol=.02)
        self.assertLess(outer[0], .001)
        self.assertGreater(outer[3], .5)
        self.assertAlmostEqual(coherence[4], 1., places=6)
        self.assertLess(coherence[5], .001)
        self.assertGreater(peak[0], peak[4])
        self.assertTrue(((outer >= 0) & (outer <= 1)).all())
        self.assertTrue(((coherence >= 0) & (coherence <= 1)).all())
        for key in cr.SHAPE:
            np.testing.assert_allclose(metrics[key][7:], metrics[key][6], rtol=2e-6)
        # A context measurement must never alter the NCC vector.
        from unittest.mock import patch
        with patch.object(cr, '_shape', return_value=(0.,)*len(cr.SHAPE)):
            original = cr.describe(crops)[0]
        np.testing.assert_array_equal(z, original)

    def test_blank_crops_and_duplicate_images(self):
        a = texture()
        z, m = cr.describe(np.stack([a, a, np.zeros_like(a), np.full_like(a, 7.2)]))
        np.testing.assert_array_equal(z[2:], 0)
        for values in m.values():
            np.testing.assert_array_equal(values[2:], 0)
        np.testing.assert_allclose(cr.rank(z, [0], []), [1, 1, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(cr.rank(z, [3], []), 0)
        np.testing.assert_allclose(cr.rank(z, [0], [1]), [0.5, 0.5, 0, 0], atol=1e-6)
        empty, metrics = cr.describe(np.empty((0, 96, 96)))
        self.assertEqual(empty.shape, (0, *cr.DESCRIPTOR_SHAPE))
        self.assertTrue(all(len(col) == 0 for col in metrics.values()))

    def test_memmap_and_batches_match_single_crops(self):
        rng = np.random.default_rng(85)
        crops = rng.normal(size=(131, 96, 96)).astype(np.float32)
        z, metrics = cr.describe(crops)
        last, last_metrics = cr.describe(crops[-1:])
        np.testing.assert_array_equal(z[-1:], last)
        for key in metrics:
            np.testing.assert_allclose(metrics[key][-1:], last_metrics[key], atol=1e-7)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "descriptors.npy"
            np.save(path, np.concatenate([z, z, last]))
            cache = np.load(path, mmap_mode="r")
            pos = list(range(0, 64, 2))
            neg = list(range(1, 64, 2))
            updates = []
            scores = cr.rank(cache, pos, neg, on_batch=lambda sl, block: updates.append((sl, block)))
            self.assertEqual([sl for sl, block in updates], [slice(0, 256), slice(256, 263)])
            for sl, block in updates:
                self.assertEqual(block.dtype, np.float32)
                np.testing.assert_array_equal(block, scores[sl])
            sim = cr.similarities(cache, pos + neg)
            np.testing.assert_allclose(scores, cr.fit_score(sim, pos, neg), atol=2e-6)
            np.testing.assert_allclose(scores[:131], scores[131:262], atol=2e-6)
            self.assertAlmostEqual(float(scores[-1]), float(scores[130]), places=6)
            np.testing.assert_array_equal(cache[:131], z)

    def test_validation(self):
        crops = np.stack([texture(), texture()])
        z, _ = cr.describe(crops)
        for pos, neg in [([], [0]), ([0], [0]), ([0, 0], []), ([1], [2]),
                         ([-1], []), ([1.0], []), ([True], [])]:
            with self.subTest(pos=pos, neg=neg), self.assertRaises(ValueError):
                cr.rank(z, pos, neg)
        with self.assertRaises(ValueError):
            cr.rank(np.repeat(z, 33, axis=0), range(65), [])
        with self.assertRaises(ValueError):
            cr.describe(crops[:, :-1])
        with self.assertRaises(ValueError):
            cr.describe(crops, radii=(0.3, 0.5, 0.4, 0.6, 0.7))
        with self.assertRaises(ValueError):
            cr.fit_score(np.ones((2, 2)), [1], [])
        crops[-1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            cr.describe(crops)
        z[1, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            cr.rank(z, [0], [])


if __name__ == "__main__":
    unittest.main()
