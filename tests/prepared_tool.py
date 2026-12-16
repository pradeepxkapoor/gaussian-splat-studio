"""Protocol tests for the optional one-folder Studio adapter. No OpenCode install needed."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "adapters"))
import prepared  # noqa: E402


def message(method, key=1, **params):
    d = dict(jsonrpc="2.0", method=method, params=params)
    if key is not None:
        d["id"] = key
    return d


class Protocol(unittest.TestCase):
    def setUp(self):
        buf = tempfile.TemporaryDirectory(dir=os.environ.get("GS_WORKDIR", "."), prefix=".job-")
        self.addCleanup(buf.cleanup)
        self.job = Path(buf.name).resolve()
        (self.job / "input.png").write_bytes(b"no decoder required for a dry run")
        (self.job / "request.txt").write_text("please do not echo this", encoding="utf8")
        self.call = message("tools/call", name="run", arguments={})

    def started(self, dry=True):
        proc = prepared.Prepared(self.job, dry=dry)
        result = proc.handle(message("initialize", protocolVersion="2025-11-25"))
        self.assertEqual(result["result"]["capabilities"], dict(tools=dict(listChanged=False)))
        self.assertIsNone(proc.handle(message("notifications/initialized", None)))
        return proc

    def test_discovery(self):
        obj = prepared.config(self.job, dry=True)["mcp"]["servers"]["studio"]
        self.assertEqual(obj["protocol"], "legacy")
        self.assertFalse(obj["codemode"])
        self.assertEqual(obj["command"][-2:], [str(self.job), "--dry-run"])
        for dry in (False, True):
            already = self.started(dry)
            catalog = already.handle(message("tools/list"))["result"]["tools"]
            self.assertEqual(len(catalog), 1)
            self.assertEqual(catalog[0]["name"], "run")
            self.assertFalse(catalog[0]["inputSchema"]["additionalProperties"])
            self.assertEqual(catalog[0]["annotations"]["readOnlyHint"], dry)

    def test_no_untrusted_arguments(self):
        session = prepared.Prepared(self.job)
        self.assertIn("error", session.handle(self.call))
        with patch("prepared.subprocess.run") as mock:
            session = self.started(False)
            for wrong in (
                None,
                False,
                [],
                {"folder": ".."},
                {"task": "export"},
                {"run": "anything"},
            ):
                result = session.handle(message("tools/call", name="run", arguments=wrong))
                self.assertEqual(result["error"]["code"], -32602)
            self.assertIn("error", session.handle(message("tools/call", name="other")))
            self.assertIn("error", session.handle(message("unknown")))
            self.assertIsNone(session.handle(message("tools/call", None, name="run")))
            (self.job / "request.txt").write_text("new request", encoding="utf8")
            self.assertTrue(session.handle(self.call)["result"]["isError"])
            mock.assert_not_called()

    def test_no_repeated_execution_or_path_leak(self):
        session = self.started(False)
        movie = self.job / "run" / "abc.mp4"
        data = dict(
            movie=str(movie),
            motions=[dict(id=3, motion="sway", part="private")],
            intent="private",
            verified={"frames": 60, "fps": 30, "height": 480, "width": 640, "same_adjacent": 0},
        )
        complete = subprocess.CompletedProcess(["studio"], 0, json.dumps(data), "")
        with patch("prepared.subprocess.run", return_value=complete) as mock:
            first = session.handle(self.call)
            again = session.handle(self.call)
            self.assertEqual(first, again)
            mock.assert_called_once()
            args, kwargs = mock.call_args
            self.assertEqual(args[0][-2:], ["run", str(self.job)])
            self.assertFalse(kwargs.get("shell"))
        text = first["result"]["content"][0]["text"]
        self.assertNotIn("private", text)
        self.assertEqual(json.loads(text)["movie"], "run/abc.mp4")
        self.assertNotIn(self.job.name, text)

    def test_review_never_exposes_original_text(self):
        session = self.started(False)
        data = dict(
            status="review",
            review_id="01ab23cd4567",
            project=str(self.job / "run"),
            reason="private reason",
            unresolved=[
                dict(
                    slot=2,
                    request="private part",
                    choices=[dict(id=8, motion="bob", part="private")],
                ),
                dict(slot=4, request="private part", needs="ID:motion"),
            ],
        )
        complete = subprocess.CompletedProcess(["studio"], 2, json.dumps(data), "")
        with patch("prepared.subprocess.run", return_value=complete):
            packet = session.handle(self.call)["result"]
        self.assertFalse(packet["isError"])
        text = packet["content"][0]["text"]
        self.assertNotIn("private", text)
        record = json.loads(text)
        self.assertEqual(record["review_id"], data["review_id"])
        self.assertEqual(
            record["unresolved"], [dict(slot=2, choices=["8:bob"]), dict(slot=4, choices=[])]
        )

    def test_stdio_and_malformed_messages(self):
        inputs = [
            b"not json",
            b"x" * 70000,
            b'{"jsonrpc":"2.0","id":1,"id":2,"method":"tools/list"}',
            json.dumps(message("initialize", protocolVersion="2025-06-18")).encode(),
            json.dumps(message("notifications/initialized", None)).encode(),
            json.dumps(message("tools/list", 2)).encode(),
            json.dumps(message("ping", 3)).encode(),
        ]
        src = BytesIO(b"\n".join(inputs) + b"\n")
        dst = BytesIO()
        prepared.serve(prepared.Prepared(self.job, dry=True), src, dst)
        lines = [json.loads(line) for line in dst.getvalue().splitlines()]
        self.assertEqual(len(lines), 6)
        self.assertTrue(all("error" in obj for obj in lines[:3]))
        self.assertEqual(lines[3]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(lines[-1]["result"], {})

    def test_real_dry_run(self):
        session = self.started()
        record = session.handle(self.call)["result"]
        self.assertFalse(record["isError"])
        self.assertEqual(
            json.loads(record["content"][0]["text"]),
            dict(status="checked", task="create", executed=False),
        )
        self.assertFalse((self.job / "run").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
