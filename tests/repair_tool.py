"""Check the optional repair experiment with tiny generated images and no downloads."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import repair_study as study  # noqa: E402

from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402


class Experiment(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="gs-repair-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "a.png"
        self.other = self.root / "b.png"
        self.third = self.root / "c.png"
        y, x = np.indices((112, 144))
        pixels = np.stack((x, y, (3 * x + y) % 256), -1).astype("uint8")
        Image.fromarray(pixels).save(self.source)
        Image.fromarray(pixels[:, ::-1]).save(self.other)
        Image.fromarray(255 - pixels).save(self.third)

    def test_comparison_alone_writes_nothing(self):
        before = set(self.root.iterdir())
        result = study.study([], [self.source, self.other], quick=True)
        self.assertEqual(before, set(self.root.iterdir()))
        self.assertEqual(set(result["mean_mae"]), {"nearest", "mean", "bundled"})
        self.assertGreater(result["test_pixels"], 0)
        self.assertTrue(all(np.isfinite(value) for value in result["mean_mae"].values()))

    def test_training_ignores_test_pixels_and_preserves_installed_weights(self):
        baseline = study.repair.WEIGHTS
        before = baseline.read_bytes()
        for test, label in ((self.other, "one"), (self.third, "two")):
            out = self.root / label
            result = study.study([self.source], [test], out, quick=True)
            self.assertEqual(result["training"]["parameters"], 721)
            self.assertIn("candidate", result["mean_mae"])
            self.assertEqual(json.loads((out / "scores.json").read_bytes()), result)
            self.assertEqual(study.repair.WEIGHTS, baseline)
            self.assertEqual(before, baseline.read_bytes())
        with np.load(self.root / "one/candidate.npz", allow_pickle=False) as first:
            with np.load(self.root / "two/candidate.npz", allow_pickle=False) as second:
                for key in first.files:
                    np.testing.assert_allclose(first[key], second[key], rtol=1e-6, atol=1e-7)

    def test_no_overwrite(self):
        before = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            study.study([self.source], [self.other], self.root, quick=True)
        self.assertEqual(before, self.source.read_bytes())
        self.assertFalse((self.root / "candidate.npz").exists())

    def test_rejects_duplicate_pixels(self):
        renamed = self.root / "copy.bmp"
        with Image.open(self.source) as image:
            image.save(renamed)
        out = self.root / "unused"
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            study.study([self.source], [renamed], out, quick=True)
        self.assertFalse(out.exists())

    def test_ids_and_missing_destination(self):
        for ids in ([1], [3, 3], [-1, 4]):
            with self.assertRaisesRegex(ValueError, "mask ID"):
                study.study([], [self.source, self.other], quick=True, mask_ids=ids)
        with self.assertRaisesRegex(ValueError, "out"):
            study.study([self.source], [self.other], quick=True)


if __name__ == "__main__":
    study.torch.set_num_threads(min(4, study.torch.get_num_threads()))
    unittest.main(verbosity=2)
