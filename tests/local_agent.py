"""Receipt checks for the optional OpenCode runner. No server or weights needed."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "opencode"))
import local_job as agent  # noqa: E402


def event(receipt):
    call = dict(
        tool="studio_run", state=dict(status="completed", input={}, output=json.dumps(receipt))
    )
    return dict(model="test", text="DONE", seconds=1.25, calls=[call])


class Local(unittest.TestCase):
    def setUp(self):
        buf = tempfile.TemporaryDirectory(dir=os.environ.get("GS_WORKDIR", "."), prefix=".host-")
        self.addCleanup(buf.cleanup)
        self.root = Path(buf.name).resolve()
        self.image = self.root / "photo.png"
        self.image.write_bytes(b"source")
        self.job = agent.Prepared(self.root)
        self.movie = self.root / "run" / "loop.mp4"
        self.movie.parent.mkdir()
        self.movie.write_bytes(b"movie")
        meta = dict(frames=24, width=256, height=256, fps=24, same_adjacent=0)
        self.proof = dict(**meta, sha256=agent.checksum(self.movie))
        self.movie.with_suffix(".check.json").write_text(json.dumps(self.proof), encoding="utf8")
        self.record = dict(status="done", task="create", movie="run/loop.mp4", verified=meta)

    def test_receipt_beats_model_prose(self):
        complete = event(self.record)
        complete["text"] = "some-made-up-file.mp4"
        verified = agent.evidence(complete, self.root, self.job)
        self.assertEqual(verified["movie"], str(self.movie))
        self.assertEqual(verified["sha256"], self.proof["sha256"])
        self.assertNotIn("text", verified)
        for calls in (
            [],
            [dict(tool="another_tool")],
            [dict(tool="studio_run", state=dict(status="completed", input={"path": "other"}))],
            [complete["calls"][0], event(dict(status="review"))["calls"][0]],
        ):
            with self.assertRaises(ValueError):
                agent.evidence(dict(text="DONE", calls=calls), self.root, self.job)

    def test_changed_inputs_receipt_or_movie_fail(self):
        for patch in [
            dict(movie="../file.mp4"),
            dict(verified=dict(self.record["verified"], fps=60)),
            dict(task="analyze"),
        ]:
            with self.assertRaises(ValueError):
                agent.evidence(event(dict(self.record, **patch)), self.root, self.job)
        self.movie.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Movie bytes"):
            agent.evidence(event(self.record), self.root, self.job)
        self.image.write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "source or job arguments"):
            agent.evidence(event(self.record), self.root, self.job)

    def test_review_and_preview_are_never_movies(self):
        dry = agent.Prepared(self.root, dry=True)
        for status in ("review", "error"):
            msg = dict(status=status, task="create")
            self.assertEqual(agent.evidence(event(msg), self.root, self.job), msg)
        checked = dict(status="checked", task="create", executed=False)
        self.assertFalse(agent.evidence(event(checked), self.root, dry)["executed"])
        with self.assertRaises(ValueError):
            agent.evidence(event(self.record), self.root, dry)
        with self.assertRaises(ValueError):
            agent.evidence(event(checked), self.root, self.job)


if __name__ == "__main__":
    unittest.main(verbosity=2)
