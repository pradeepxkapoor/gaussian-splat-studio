"""Execute one prepared Studio job through OpenCode and a local Qwen model.

The caller supplies a local folder. Language-model output never becomes shell arguments.
Each run uses a fresh, short-lived OpenCode configuration and a loopback CPU server.
"""

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib import error, request

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("STUDIO_LOCAL_MODELS", str(HERE / "local"))).resolve()
SKILL = HERE.parent / "gaussian-splat-studio"
sys.path.insert(0, str(SKILL / "adapters"))
from prepared import Prepared, config  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


MODELS = {
    "small": (
        "qwen2.5-0.5b-instruct-q4_k_m",
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
    "medium": (
        "qwen2.5-1.5b-instruct-q4_k_m",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    ),
}
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RULES = [dict(action="*", resource="*", effect="deny")]
SYSTEM = "You operate a prepared job. First call studio_run with no arguments. Do not send any text before the tool returns. Only after a successful result, reply DONE."


def named(goal):
    return goal + " Call the studio_run tool now with {}."


def invoke_model(client, folder, model, message, env):
    start = time.monotonic()
    args = [client, "run", "--agent", "planner", "--archived", "--format", "json", "-m", model]
    args.append("--standalone")
    args.append((" " if message.startswith("-") else "") + message)
    try:
        result = subprocess.run(
            args,
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=3600,
            creationflags=FLAGS,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("OpenCode request timed out. No response accepted.") from None
    chunks = []
    tokens = []
    failures = []
    calls = []
    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "tool_use":
            part = event.get("part", {})
            calls.append(
                {
                    k: part[k]
                    for k in ("type", "tool", "name", "state", "input", "output")
                    if k in part
                }
            )
        if event.get("type") == "text":
            chunks.append(event["part"]["text"])
        if event.get("type") == "step_finish":
            tokens.append(event.get("part", {}).get("tokens", {}))
        if event.get("type") == "error":
            info = event.get("error", {})
            message = info.get("message", "OpenCode could not complete the request.")
            if info.get("retryAfterMs"):
                message += (
                    f" Retry in about {int((info['retryAfterMs'] + 59999) // 60000)} minutes."
                )
            failures.append(message)
    if result.returncode or failures or not (chunks or calls):
        if "PermissionDenied" in result.stderr:
            failures.append(
                "OpenCode needs access to its own working files. Run from a normal terminal."
            )
        raise RuntimeError(
            " | ".join(failures)
            or "The local client did not return a usable event. Check OpenCode v2."
        )
    answer = {
        "model": model,
        "text": "".join(chunks).strip(),
        "seconds": round(time.monotonic() - start, 3),
        "tokens": tokens,
    }
    answer.update(calls=calls)
    return answer


def executable():
    choices = [
        os.getenv("OPENCODE_EXE"),
        shutil.which("opencode"),
        shutil.which("opencode-cli"),
        Path.home() / "AppData/Local/Programs/ai.opencode.desktop/resources/opencode-cli.exe",
    ]
    for x in choices:
        if x and Path(x).is_file():
            return str(Path(x).resolve())
    raise RuntimeError("Set OPENCODE_EXE to the OpenCode v2 CLI.")


def checksum(f):
    h = hashlib.sha256()
    with f.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def runner(which, workspace, job, dry):
    slug, digest = MODELS[which]
    gguf = BASE / (which + ".gguf")
    if not gguf.is_file() or checksum(gguf) != digest:
        raise RuntimeError("Run prepare-local.ps1 first. No verified model for " + which)
    exe = BASE / "cpu" / "llama-server.exe"
    if os.getenv("LLAMA_SERVER"):
        exe = Path(os.environ["LLAMA_SERVER"]).resolve()
        if not exe.is_file():
            raise RuntimeError("LLAMA_SERVER must point to your llama-server executable")
    elif (
        not exe.is_file()
        or checksum(exe) != "278a3c3aee89ad6c34e6d3d7b00aa00bfde4acd6c011054a620c66d5478d7847"
    ):
        raise RuntimeError(
            "Run prepare-local.ps1 or set LLAMA_SERVER to a trusted llama-server binary"
        )
    client = executable()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    origin = "http://127.0.0.1:" + str(port)
    folder = workspace / "job"
    folder.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    env["GS_WORKDIR"] = str(Path(env.get("GS_WORKDIR", ".")).resolve())
    for key in (
        "GS_DEPTH_MODEL",
        "GS_MASK_MODEL",
        "GS_LABEL_MODEL",
        "GS_DETECT_MODEL",
        "NUMBA_CACHE_DIR",
    ):
        if env.get(key):
            env[key] = str(Path(env[key]).resolve())
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    for suffix, name in zip(("d", "c", "p", "s"), ("DATA", "CACHE", "CONFIG", "STATE")):
        env["XDG_" + name + "_HOME"] = str(workspace / suffix)
    for k in list(env):
        if k.startswith("OPENCODE_"):
            del env[k]
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["STUDIO_LOCAL_ONLY"] = secrets.token_hex(20)
    cfg = {
        "providers": {
            "studio": {
                "name": "Local CPU",
                "env": ["STUDIO_LOCAL_ONLY"],
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": origin + "/v1"},
                "models": {slug: {"name": slug, "limit": {"context": 8192, "output": 64}}},
            }
        },
        "permissions": RULES,
        "agents": {},
        "model": "studio/" + slug,
    }
    rules = [*RULES, dict(action="studio_run", resource="*", effect="allow")]
    cfg.update(config(job, dry=dry))
    cfg["permissions"] = rules
    cfg["agents"]["planner"] = dict(mode="primary", permissions=rules, system=SYSTEM, steps=2)
    (folder / "opencode.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    cmd = [
        str(exe),
        "-m",
        str(gguf),
        "-a",
        slug,
        "-t",
        "4",
        "-tb",
        "4",
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "--parallel",
        "1",
        "-c",
        "8192",
        "-n",
        "384",
        "--temp",
        "0",
        "--seed",
        "211",
        "--jinja",
        "-ngl",
        "0",
        "--api-key",
        env["STUDIO_LOCAL_ONLY"],
    ]
    with (folder / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=workspace, creationflags=FLAGS
        )
        try:
            http = request.build_opener(request.ProxyHandler({}))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        "Local llama-server failed to start. Check CPU support and available memory."
                    )
                try:
                    with http.open(origin + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except (error.URLError, OSError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Server did not become healthy")
            yield lambda message: invoke_model(client, folder, "studio/" + slug, message, env)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def evidence(response, folder, check):
    calls = response.get("calls", [])
    if not calls:
        raise ValueError(
            "The model did not call Studio. No completion can be verified. Use studio.py run on the same folder."
        )
    records = []
    for call in calls:
        state = call.get("state", {})
        if (
            call.get("tool") != "studio_run"
            or state.get("status") != "completed"
            or state.get("input") != {}
        ):
            raise ValueError(
                "Unexpected or unfinished tool invocation. Inspect the prepared folder."
            )
        data = json.loads(state["output"])
        if not isinstance(data, dict):
            raise ValueError("Expected a local Studio receipt.")
        records.append(data)
    record = records[0]
    if any(r != record for r in records):
        raise ValueError("Inconsistent receipts. Inspect the job.")
    if record.get("status") == "error":
        return record
    review = record.get("status") == "review"
    if check.dry and record != dict(task=check.task, status="checked", executed=False):
        raise ValueError("Expected a settings check only")
    if not check.dry and (
        record.get("status") not in ("done", "review") or record.get("task") != check.task
    ):
        raise ValueError("The requested job has no completion record")
    folder = folder.resolve()
    if check.stamp != Prepared(folder, dry=check.dry).stamp:
        raise ValueError("The source or job arguments changed during the run.")
    for k in ("movie", "parts", "preview", "sheet", "project", "directory", "recipe", "seam_sheet"):
        if k in record:
            path = (folder / record[k]).resolve()
            if not path.is_relative_to(folder) or not path.exists():
                raise ValueError(f"Missing or invalid {k} in the tool receipt.")
            record[k] = str(path)
    if review:
        if "movie" in record or "verified" in record:
            raise ValueError("Unexpected movie in a review-only receipt")
        return record
    if not check.dry and check.task in ("create", "export"):
        if "movie" not in record or "verified" not in record:
            raise ValueError("The movie is missing")
        movie = Path(record["movie"])
        proof = read(movie.with_suffix(".check.json"))
        if checksum(movie) != proof["sha256"] or any(
            record["verified"].get(k) != proof[k]
            for k in ("frames", "width", "height", "fps", "same_adjacent")
        ):
            raise ValueError("Movie bytes or frame information do not match the checked export.")
        record["sha256"] = proof["sha256"]
    record["opencode"] = dict(
        model=response["model"], calls=len(calls), seconds=response["seconds"]
    )
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=tuple(MODELS))
    p.add_argument("folder", type=Path, help="A Studio job folder chosen by the operator")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    job = Prepared(args.folder, dry=args.dry_run)
    # One temporary directory per call prevents simultaneous jobs switching each other's configurations.
    with tempfile.TemporaryDirectory(prefix="gs-oc-") as scratch:
        with runner(args.model, Path(scratch), job.folder, job.dry) as ask:
            reply = ask(named("Run the prepared job now."))
    result = evidence(reply, args.folder, job)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] not in ("done", "checked"):
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
        sys.exit("Studio tool: " + str(exc))
