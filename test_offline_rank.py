"""Compare the self-contained gallery's JS scores with the server's scores."""
import base64
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from inspector_rank import describe, rank


HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
DRIVER = """
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
const result = data.map(args => {
    try {
        const scores = offlineRank(...args);
        if (!Array.isArray(scores) || !scores.every(Number.isFinite)) throw Error("Bad scores");
        return scores;
    } catch (error) {
        return {error: error.message};
    }
});
process.stdout.write(JSON.stringify(result));
"""


def encode(descriptors):
    return base64.b64encode(descriptors.astype("<f2", copy=False).tobytes()).decode("ascii")


def offline(cases):
    script = (HERE / "inspector_rank.js").read_text(encoding="utf8") + "\n" + DRIVER
    run = subprocess.run([NODE, "-e", script], text=True, input=json.dumps(cases),
                         capture_output=True, check=True, timeout=30)
    return json.loads(run.stdout)


@unittest.skipUnless(NODE, "Node.js 16+ required for the offline gallery parity test")
class OfflineRankTests(unittest.TestCase):
    def compare(self, descriptors, examples):
        encoded = encode(descriptors)
        result = offline([[encoded, len(descriptors), pos, neg] for pos, neg in examples])
        for actual, (pos, neg) in zip(result, examples, strict=True):
            self.assertIsInstance(actual, list)
            np.testing.assert_allclose(actual, rank(descriptors, pos, neg), rtol=2e-6, atol=2e-6)
        return result

    def test_rotation_feedback_and_flat_images(self):
        images = np.random.default_rng(17).normal(size=(70, 96, 96)).astype(np.float32)
        images[1] = np.rot90(images[0])
        images[2] = 0
        images[3] = images[0]
        descriptors = describe(images)[0]
        scores = self.compare(descriptors, [
            ([0], []), ([5, 2, 3], []), ([0], [3]), ([9, 18, 3], [6, 44, 1]),
            (list(range(32)), list(range(32, 64)))])
        self.assertAlmostEqual(scores[0][1], 1, places=5)
        self.assertTrue(all(row[2] == 0 for row in scores))

    def test_invalid_examples_and_payload(self):
        desc = np.zeros((2, 16, 16, 2), dtype="<f2")
        good = encode(desc)
        desc[1, 0, 0, 0] = np.inf
        cases = [[good, 2, pos, neg] for pos, neg in (
            ([], []), ([1], [1]), ([0, 0], []), ([False], []), ([0.5], []),
            ([2], []), ([1], [-1]), ([1], "0"), ([0], [1] * 64))]
        cases += [[good[4:], 2, [0], []], [good, 3, [0], []], [encode(desc), 2, [0], []]]
        for row in offline(cases):
            self.assertIn("error", row)


if __name__ == "__main__":
    unittest.main()
