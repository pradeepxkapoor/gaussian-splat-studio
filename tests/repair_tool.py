"""Check the optional repair experiment with tiny generated images and no downloads."""

import json
import os
from unittest.mock import patch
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
            self.assertEqual(
                result["training"]["parameters"],
                sum(p.numel() for p in study.repair.network().parameters()),
            )
            self.assertIn("candidate", result["mean_mae"])
            self.assertEqual(json.loads((out / "scores.json").read_bytes()), result)
            self.assertEqual(study.repair.WEIGHTS, baseline)
            self.assertEqual(before, baseline.read_bytes())
        with np.load(self.root / "one/candidate.npz", allow_pickle=False) as first:
            with np.load(self.root / "two/candidate.npz", allow_pickle=False) as second:
                for key in first.files:
                    np.testing.assert_allclose(first[key], second[key], rtol=1e-6, atol=1e-7)

    def test_existing_models_on_identical_masks(self):
        legacy = self.root / "legacy.npz"
        net = study.repair.network(16)
        np.savez(legacy, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
        current = study.repair.WEIGHTS
        report = study.study([], [self.source], quick=True, reference=legacy, compare=current)
        self.assertEqual(set(report["mean_mae"]), {"reference", "candidate", "mean", "nearest"})
        self.assertNotEqual(report["candidate_sha256"], report["reference_sha256"])
        standalone = study.study([], [self.source], quick=True)
        self.assertAlmostEqual(report["mean_mae"]["candidate"], standalone["mean_mae"]["bundled"])
        with self.assertRaises(ValueError):
            study.study([self.other], [self.source], self.root / "out", compare=current)

    def test_weight_override_and_reload(self):
        import workflow

        target = self.root / "custom.npz"
        target.write_bytes(study.repair.WEIGHTS.read_bytes())
        with patch.dict(os.environ, GS_REPAIR_MODEL=str(target)):
            original = study.repair.learned()
            key = workflow.engine_version()
            net = study.repair.network(16)
            np.savez(target, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
            self.assertIsNot(study.repair.learned(), original)
            self.assertNotEqual(workflow.engine_version(), key)
            self.assertEqual(study.repair.learned()[0].in_features, 16)
            np.savez(target, **{"0.weight": np.full((4, 22), np.nan)})
            with self.assertRaises(ValueError):
                study.repair.learned()

    def test_augmented_training(self):
        result = study.study(
            [self.source], [self.other], self.root / "aug", quick=True, augment=1, textures=1
        )
        self.assertEqual(result["training"]["images"], 3)
        self.assertEqual(result["training"]["sha256"], result["candidate_sha256"])
        with self.assertRaises(ValueError):
            study.study([], [self.source], quick=True, augment=1)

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
