"""Exercise local review output, input isolation and handoff without a provider."""

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "gaussian-splat-studio" / "adapters"))
sys.path.insert(0, str(HOME / "opencode"))
import review  # noqa: E402
import loop  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402


class LocalReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(
            dir=os.environ.get("GS_WORKDIR", "."), prefix=".qa-"
        )
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.saved = self.root / "pending.json"
        self.saved.write_bytes(b"no actions")
        self.token = "12aa34567890"
        self.parts = [
            dict(id=1, name="light", motion="glow"),
            dict(id=2, name="second", motion="sway"),
        ]
        self.masks = np.zeros((2, 13, 21), dtype=bool)
        self.masks[0, 1:5, 8:16] = True
        self.masks[1, 6:10, 2:9] = True
        self.masks[1, 7, 3:6] = False
        np.savez_compressed(self.root / "regions.npz", masks=self.masks)
        Image.new("RGB", (21, 13), (50, 110, 70)).save(self.root / "source.png")
        groups = [
            dict(request="existing", options=[dict(id=1, motion="glow")]),
            dict(
                request="question", uncertain=True, options=[dict(id=2, motion="sway")]
            ),
            dict(request="lock camera", skip=True),
            dict(request="missing", review=True),
        ]
        mock = patch.object(
            review.revisions,
            "load",
            return_value=(dict(task="create"), self.token, groups, self.parts),
        )
        self.load = mock.start()
        self.addCleanup(mock.stop)

    def test_roundtrip_cropped_masks(self):
        data = review.payload(self.root, self.token)
        self.load.assert_called_once_with(self.root, self.token)
        self.assertEqual([r["slot"] for r in data["questions"]], [2, 4])
        self.assertEqual([r["id"] for r in data["kept"]], [1])
        for part, m in zip(data["parts"], self.masks):
            blob = base64.b64decode(part["pixels"].split(",", 1)[1])
            with Image.open(io.BytesIO(blob)) as bitmap:
                p = np.asarray(bitmap)
            mask = np.zeros_like(m)
            x, y = part["x"], part["y"]
            mask[y : y + p.shape[0], x : x + p.shape[1]] = p
            np.testing.assert_array_equal(mask, m)
            self.assertEqual(int(m.sum()), part["area"])

    def test_escape_and_no_external_template_assets(self):
        self.parts[0]["name"] = "</script><img src='https://example.invalid/'>\u2028 &"
        p = review.build(self.root, self.token)
        self.assertEqual(p.parent, self.root)
        out = p.read_text(encoding="utf8")
        self.assertEqual(out.count("</script>"), 1)
        self.assertNotIn("<img", out)
        self.assertIn("connect-src 'none'", out)
        self.assertNotIn("/*REVIEW*/{}", out)
        self.assertIn("\\u003c/script\\u003e", out)

    def test_reopens_without_changing_decisions(self):
        a = review.build(self.root, self.token)
        initial = a.stat().st_mtime_ns
        second = review.build(self.root, self.token)
        self.assertEqual(a, second)
        self.assertEqual(second.stat().st_mtime_ns, initial)
        self.assertEqual(self.saved.read_bytes(), b"no actions")
        self.assertFalse(list(self.root.rglob("*.mp4")))

    def test_preserve_existing_unrelated_file(self):
        target = self.root / f"review-{self.token}.html"
        target.write_bytes(b"notes")
        with self.assertRaises(ValueError):
            review.build(self.root, self.token)
        self.assertEqual(target.read_bytes(), b"notes")

    def test_reject_mismatched_shapes_or_ids(self):
        self.parts[0]["id"] = 8
        with self.assertRaises(ValueError):
            review.build(self.root, self.token)
        self.parts[0]["id"] = 1
        np.savez(self.root / "regions.npz", masks=self.masks[:1])
        with self.assertRaises(ValueError):
            review.build(self.root, self.token)

    def test_command_omitted_for_ambiguous_paths(self):
        for name in ("don't", "q\u2019n", "$args", "part&job", "x\ny"):
            self.assertIsNone(review.local_prefix(self.root / name))
        self.assertIsNone(review.payload(self.root, copy_command=False)["prefix"])

    def test_launcher_keeps_pending_on_failure(self):
        record = dict(review_id=self.token, status="review", project=str(self.root))
        before = dict(record)
        with patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess([], 1, b"")
        ):
            loop.review_page(record)
        self.assertEqual(record, before)
        self.assertNotIn("movie", record)

    def test_launcher_checks_output_and_passes_id(self):
        record = dict(review_id=self.token, status="review", project=str(self.root))

        def command(path):
            return subprocess.CompletedProcess(
                [], 0, json.dumps(dict(review_page=str(path))).encode()
            )

        with patch.object(subprocess, "run") as run:
            run.return_value = command(self.saved)
            with self.assertRaises(ValueError):
                loop.review_page(record)
            path = review.build(self.root, self.token)
            run.return_value = command(path)
            loop.review_page(record)
            self.assertEqual(Path(record["review_page"]).resolve(), path)
            self.assertEqual(run.call_args[0][0][-2:], ["--review-id", self.token])
            self.assertIn("review_page", record)
            self.assertNotIn("movie", record)


if __name__ == "__main__":
    unittest.main(verbosity=2)
