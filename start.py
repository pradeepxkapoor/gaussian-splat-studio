"""From a fresh checkout to a checked splat and loop. Uses only stdlib at startup."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "gaussian-splat-studio" / "scripts"


def setup(vision):
    folder = ROOT / ".studio-env"
    owner = folder / "studio-managed"
    if not folder.exists():
        folder.mkdir()
        owner.touch()
    if not owner.is_file():
        raise ValueError(
            "Choose a clean checkout or use --current with an existing environment."
        )
    exe = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    requirements = SCRIPTS / "requirements.txt"
    pins = requirements.read_bytes()
    if vision:
        requirements = SCRIPTS / "depth.txt"
        pins += requirements.read_bytes()
    stamp = folder / ("vision.sha" if vision else "base.sha")
    key = hashlib.sha256(pins + str(sys.version_info[:2]).encode()).hexdigest()
    if exe.is_file() and stamp.is_file() and stamp.read_text() == key:
        return exe
    ready = folder / "pip-ready"
    if (
        not exe.is_file()
        or not (folder / "pyvenv.cfg").is_file()
        or not ready.is_file()
    ):
        print("Creating a local Python environment in .studio-env", file=sys.stderr)
        venv.create(folder, with_pip=True)
        ready.touch()
    else:
        version = subprocess.check_output(
            [str(exe), "-c", "import sys; print(sys.version_info[:2])"], text=True
        ).strip()
        if version != str(sys.version_info[:2]):
            raise ValueError(
                f"Use Python {version} for this checkout or try a fresh folder."
            )
    pip = [str(exe), "-m", "pip", "--disable-pip-version-check"]
    install = pip + ["install", "--only-binary=:all:"]
    if sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64"):
        subprocess.run(
            install
            + [
                "--no-deps",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "torch==2.9.1+cpu",
            ],
            check=True,
            stdout=sys.stderr,
        )
    subprocess.run(install + ["-r", str(requirements)], check=True, stdout=sys.stderr)
    subprocess.run(pip + ["check"], check=True, stdout=sys.stderr)
    stamp.write_text(key, encoding="ascii")
    return exe


def studio(exe, *args):
    cmd = [str(exe), "-B", "-X", "utf8", str(SCRIPTS / "studio.py"), *map(str, args)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE)
    if proc.returncode:
        # Structured review requests include the choices, project and next steps.
        sys.stdout.buffer.write(proc.stdout)
        raise SystemExit(proc.returncode)
    return json.loads(proc.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", nargs="?", type=Path, default=ROOT / "docs" / "sunseed.png")
    p.add_argument(
        "--vision",
        action="store_true",
        help="Enable object motion. Installs optional dependencies and ~1.76 GB of weights.",
    )
    p.add_argument("--intent", help="Original motion instructions. Requires --vision.")
    p.add_argument(
        "--current",
        action="store_true",
        help="Use this Python and existing models only. Skip all installs and downloads.",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New project folder. Default is a fresh folder in runs/.",
    )
    a = p.parse_args()
    if not (
        (3, 10) <= sys.version_info[:2] <= (3, 12)
        and sys.maxsize > 2**32
        and platform.python_implementation() == "CPython"
    ):
        p.error("Use 64-bit CPython 3.10, 3.11 or 3.12.")
    if not a.image.is_file():
        p.error("Supply an existing image file.")
    if a.intent is not None and (not a.vision or not a.intent.strip()):
        p.error("For object motion use --vision and a nonempty --intent.")
    if a.out and a.out.exists():
        p.error("--out must name a new folder. Use studio.py for an existing project.")
    exe = Path(sys.executable) if a.current else setup(a.vision)
    if a.vision:
        if not a.current:
            available = studio(exe, "models")["models"]
            missing = [k for k, v in available.items() if not v.get("installed")]
            if missing:
                print("Downloading missing vision models", file=sys.stderr)
                studio(exe, "models", "--download", *missing)
        modes = ["--vision", "required", "--size", "512"]
        modes += ["--intent=" + a.intent] if a.intent else ["--auto"]
    else:
        modes = [
            "--camera-only",
            "--vision",
            "off",
            "--arc",
            "2",
            "--size",
            "320",
            "--analysis-size",
            "384",
            "--seconds",
            "2",
            "--fps",
            "12",
        ]
    if a.out:
        dest = a.out.resolve()
        dest.mkdir(parents=True)
    else:
        runs = Path.cwd() / "runs"
        runs.mkdir(exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix="shot-", dir=runs))
    # Receipts add extra suffixes to already nested paths on Windows.
    sys.path.insert(0, str(SCRIPTS))
    from runtime import native

    target = native(dest)
    if target.drive != dest.drive:
        # Keep FFmpeg staging on the same drive using the same Windows namespace.
        work = Path(os.environ.get("GS_WORKDIR", ".")).resolve()
        if len(work.drive) == 2:
            os.environ["GS_WORKDIR"] = str(Path("//?/" + work.as_posix()))
    result = studio(exe, "create", native(a.image), target, *modes)
    if result.get("status") == "review":
        print(json.dumps(result, indent=2))
        return 2
    take = Path(result["directory"])
    if not result.get("verified") or not Path(result["movie"]).is_file():
        raise ValueError("No verified movie. Inspect the project at " + str(dest))
    files = {
        f: str(take / f) for f in ("scene.ply", "rig.npz", "camera.json", "motion.json")
    }
    if not all(Path(f).is_file() for f in files.values()):
        raise ValueError("Incomplete editable project at " + str(dest))
    fields = (
        "project",
        "movie",
        "points",
        "depth",
        "motions",
        "camera_only",
        "verified",
        "warnings",
        "preview",
        "parts",
        "seam_sheet",
        "recipe",
        "verification",
    )
    print(
        json.dumps(
            dict(
                status="done",
                python=str(exe),
                files=files,
                **{k: result[k] for k in fields if k in result},
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Studio setup or render failed. {exc}")
