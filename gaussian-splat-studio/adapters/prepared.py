"""Optional one-job MCP tool over stdio. No network listener and no agent-supplied paths."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import jobs  # noqa: E402

VERSION = "2025-11-25"
LIMIT = 65536


def config(folder, *, dry=False):
    """Produce a configuration fragment suitable for merging by the operator."""
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        str(Path(folder).resolve()),
    ]
    if dry:
        cmd.append("--dry-run")
    return dict(
        mcp=dict(
            servers=dict(studio=dict(type="local", command=cmd, protocol="legacy", codemode=False))
        )
    )


def signature(folder):
    """Bind only inputs. Completed outputs and logs are deliberately outside the signature."""
    argv = jobs.bind(folder)
    paths = [folder / "studio.json"]
    if argv[0] in ("analyze", "create"):
        paths.append(Path(argv[1]))
    for option in argv:
        if option.startswith(("--intent-file=", "--recipe=", "--depth=")):
            paths.append(Path(option.split("=", 1)[1]))
    h = hashlib.sha256(json.dumps(argv, ensure_ascii=False).encode())
    for path in paths:
        if not path.exists():
            continue
        with path.open("rb") as src:
            block_hash = hashlib.sha256()
            for block in iter(lambda: src.read(1048576), b""):
                block_hash.update(block)
            h.update(block_hash.digest())
    return argv[0], h.digest()


def concise(folder, data, task):
    """Return paths relative to the operator's job, with no source data or prompt text."""
    if data.get("dry_run"):
        return dict(status="checked", task=task, executed=False)
    result = dict(status=data.get("status", "done"), task=task)
    for name in (
        "movie",
        "parts",
        "preview",
        "seam_sheet",
        "project",
        "directory",
        "sheet",
        "recipe",
    ):
        if data.get(name):
            result[name] = Path(data[name]).resolve().relative_to(folder).as_posix()
    if result["status"] == "review" and data.get("review_id"):
        result["review_id"] = data["review_id"]
        # The task and query fragments can contain private details. A model or host
        # can still see how many choices remain and where to find the evidence.
        result["unresolved"] = [
            dict(slot=g["slot"], choices=[f"{m['id']}:{m['motion']}" for m in g.get("choices", [])])
            for g in data.get("unresolved", [])
        ]
    if data.get("verified"):
        result["verified"] = {
            k: data["verified"][k] for k in ("frames", "fps", "width", "height", "same_adjacent")
        }
    if data.get("motions") is not None:
        result["actions"] = [f"{m['id']}:{m['motion']}" for m in data["motions"]]
    for key in ("camera_only", "warnings", "next"):
        if data.get(key):
            result[key] = data[key]
    return result


class Prepared:
    """The calling application picks the job at launch. Each server handles it at most once."""

    def __init__(self, folder, *, dry=False):
        self.folder = Path(folder).resolve()
        self.task, self.stamp = signature(self.folder)
        self.dry = dry
        self.result = None
        self.initialized = False
        self.ready = False

    def tool(self):
        action = dict(
            create="Create and check a looping MP4",
            analyze="List parts in a still",
            plan="Plan the requested movement",
            preview="Build the preview",
            export="Export the approved take",
        )[self.task]
        if self.dry:
            action = "Validate the prepared job without making any files"
        return dict(
            name="run",
            description=action + ". All inputs and settings are fixed. Call once with {}.",
            inputSchema=dict(type="object", properties={}, additionalProperties=False),
            annotations=dict(
                readOnlyHint=self.dry,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ),
        )

    def execute(self):
        if (self.task, self.stamp) != signature(self.folder):
            raise ValueError("Job inputs changed. Reconnect the prepared tool.")
        if self.result is None:
            cmd = [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(SCRIPTS / "studio.py"),
                "run",
                str(self.folder),
            ]
            if self.dry:
                cmd.append("--dry-run")
            # No shell, no strings from the language model. Diagnostics go to stderr only.
            proc = subprocess.run(
                cmd,
                capture_output=True,
                encoding="utf8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.stderr:
                print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
            try:
                data = json.loads(proc.stdout)
            except ValueError:
                data = {}
            if (
                not isinstance(data, dict)
                or not data
                or (proc.returncode and data.get("status") != "review")
            ):
                self.result = dict(
                    status="error",
                    task=self.task,
                    next="Check the local Studio log and the prepared job. Reconnect after correcting it.",
                )
            else:
                self.result = concise(self.folder, data, self.task)
        return self.result

    def handle(self, req):
        if (
            not isinstance(req, dict)
            or req.get("jsonrpc") != "2.0"
            or not isinstance(req.get("method"), str)
        ):
            return fault(None, -32600, "Invalid request")
        method = req["method"]
        if "id" not in req:
            if method == "notifications/initialized" and self.initialized:
                self.ready = True
            return None
        key = req["id"]
        if type(key) not in (int, str):
            return fault(None, -32600, "Expected string or integer request ID")
        params = req.get("params", {})
        if not isinstance(params, dict):
            return fault(key, -32602, "Expected object parameters")
        if method == "initialize":
            version = params.get("protocolVersion")
            if version not in ("2024-11-05", "2025-03-26", "2025-06-18", VERSION):
                version = VERSION
            self.initialized = True
            result = dict(
                protocolVersion=version,
                capabilities=dict(tools=dict(listChanged=False)),
                serverInfo=dict(name="gaussian-splat-studio", version="5.0"),
            )
        elif method == "ping":
            result = {}
        elif method not in ("tools/list", "tools/call"):
            return fault(key, -32601, "Method not found")
        elif not self.ready:
            return fault(key, -32600, "Initialize the tool first")
        elif method == "tools/list":
            result = dict(tools=[self.tool()])
        else:
            if (
                params.get("name") != "run"
                or params.get("arguments", {}) != {}
                or set(params) - {"name", "arguments", "_meta"}
            ):
                return fault(key, -32602, "Only run with empty arguments is supported")
            try:
                record = self.execute()
            except (ValueError, OSError, RuntimeError) as e:
                print(str(e), file=sys.stderr, flush=True)
                record = dict(
                    status="error", next="Review the job and reconnect the prepared tool."
                )
            result = dict(
                content=[
                    dict(
                        type="text",
                        text=json.dumps(record, ensure_ascii=False, separators=(",", ":")),
                    )
                ],
                # Review is a valid, non-final result. OpenCode can hide the structured
                # choices when a server labels a normal review as a protocol failure.
                isError=record.get("status") == "error",
            )
        return dict(jsonrpc="2.0", id=key, result=result)


def fault(key, code, message):
    return dict(jsonrpc="2.0", id=key, error=dict(code=code, message=message))


def serve(session, src, dst):
    while True:
        buf = src.readline(LIMIT + 1)
        if not buf:
            return
        if len(buf) > LIMIT:
            while buf and not buf.endswith(b"\n"):
                buf = src.readline(LIMIT + 1)
            answer = fault(None, -32600, "Message too long")
        else:
            try:
                answer = session.handle(json.loads(buf, object_pairs_hook=jobs.distinct))
            except (ValueError, RecursionError):
                answer = fault(None, -32700, "Parse error")
        if answer is not None:
            dst.write((json.dumps(answer, separators=(",", ":")) + "\n").encode("utf8"))
            dst.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Operator-prepared job folder")
    p.add_argument("--dry-run", action="store_true", help="Validate settings without rendering")
    p.add_argument(
        "--config", action="store_true", help="Print an OpenCode v2 configuration fragment and exit"
    )
    a = p.parse_args()
    try:
        job = Prepared(a.folder, dry=a.dry_run)
        if a.config:
            print(json.dumps(config(job.folder, dry=job.dry), indent=2))
        else:
            serve(job, sys.stdin.buffer, sys.stdout.buffer)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit("Studio tool: " + str(error))
