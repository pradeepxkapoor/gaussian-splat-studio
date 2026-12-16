"""Local job intake, receipt and failure tests. No inference server or model required."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "opencode"))
import loop  # noqa: E402


class Input(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get("GS_WORKDIR", "."), prefix=".in-")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.image = self.base / "A test's Ü.PNG"
        self.image.write_bytes(b"original")
        self.job = self.base / "new job"

    def test_original_is_local_and_exact(self):
        raw = b"\xef\xbb\xbfA \xc3\xbc\r\nDon't move the camera.  \r\n"
        text = self.base / "brief.txt"
        text.write_bytes(raw)
        folder = loop.prepare(self.image, request_file=text, output=self.job)
        self.assertEqual(folder, self.job)
        self.assertEqual((folder / "request.txt").read_bytes(), raw)
        self.assertEqual((folder / "input.png").read_bytes(), b"original")
        self.assertEqual(loop.prepare(folder), folder)
        self.image.write_bytes(b"edited")
        self.assertEqual((folder / "input.png").read_bytes(), b"original")
        self.assertEqual(
            loop.jobs.bind(folder)[-1], "--intent-file=" + str(folder / "request.txt")
        )

    def test_keep_prior_files_and_single_input(self):
        one = loop.prepare(self.image, output=self.job)
        self.assertEqual(loop.jobs.bind(one)[-1], "--auto")
        with self.assertRaises(FileExistsError):
            loop.prepare(self.image, "Change", output=self.job)
        for key in ("output", "request_file", "request"):
            with self.assertRaises(ValueError):
                loop.prepare(one, **{key: "extra"})
        (one / "studio.json").write_text('{"task":"analyze"}', encoding="utf8")
        with self.assertRaises(ValueError):
            loop.prepare(one)
        self.assertFalse((one / "request.txt").exists())

    def test_bad_request_does_not_create_a_job(self):
        for value in ("", "   \n", "\0"):
            with self.assertRaises(ValueError):
                loop.prepare(self.image, value, output=self.job)
        with self.assertRaises(ValueError):
            loop.prepare(self.image, "a", request_file=self.image, output=self.job)
        with self.assertRaises(FileNotFoundError):
            loop.prepare(self.base / "absent.png", output=self.job)
        self.assertFalse(self.job.exists())

    def test_folder_is_new_and_default_path_is_reusable(self):
        old = Path.cwd()
        os.chdir(self.base)
        try:
            a = loop.prepare(self.image, "Sway the left tree.")
            b = loop.prepare(self.image, "Sway the left tree.")
            self.assertNotEqual(a, b)
            self.assertTrue(a.is_relative_to(self.base))
            self.assertEqual(loop.prepare(a), a)
            self.assertEqual(loop.display_path(a), a.name)
        finally:
            os.chdir(old)

    def test_receipt_checks_paths_and_preserves_warnings(self):
        job = loop.prepare(self.image, "Stop. 'double quotes' & --extra", output=self.job)
        movie = job / "clip.mp4"
        movie.write_bytes(b"example")
        verification = dict(frames=72, fps=24, height=256, width=256, same_adjacent=0)
        result = dict(
            movie=str(movie),
            verified=verification,
            warnings=["Look at the pivot."],
            motions=[dict(id=3, motion="sway")],
        )
        with patch.object(subprocess, "run") as start:
            start.return_value = subprocess.CompletedProcess([], 0, json.dumps(result).encode())
            info, code = loop.run(job, "direct")
            self.assertEqual(code, 0)
            self.assertEqual(info["actions"], ["3:sway"])
            self.assertEqual(info["warnings"], result["warnings"])
            self.assertEqual(Path(info["movie"]).resolve(), movie)
            self.assertNotIn("--extra", repr(start.call_args))
            start.return_value = subprocess.CompletedProcess([], 0, b'{"text":"DONE"}')
            with self.assertRaises(ValueError):
                loop.run(job, "small")
        for rel in (self.image, job / "missing.mp4"):
            with self.assertRaises(ValueError):
                loop.compact(job, dict(status="done", movie=str(rel)))

    def test_review_stays_unfinished(self):
        job = loop.prepare(self.image, output=self.job)
        result = dict(status="review", review_id="test", unresolved=[dict(slot=1)])
        with patch.object(subprocess, "run") as start:
            start.return_value = subprocess.CompletedProcess([], 2, json.dumps(result).encode())
            info, code = loop.run(job, "medium")
            self.assertNotEqual(code, 0)
            self.assertEqual(info["status"], "review")
            self.assertEqual(info["unresolved"], result["unresolved"])
            self.assertNotIn("movie", info)


if __name__ == "__main__":
    unittest.main(verbosity=2)
