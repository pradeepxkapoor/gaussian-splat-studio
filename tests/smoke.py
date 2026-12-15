"""Exercise the installed CLI and actual video codec. No network unless --download-depth."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

CLI = Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "scripts" / "studio.py"


def exercise(work, download):
    def run(*args):
        print("studio.py", *args, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", CLI, *args],
            cwd=work,
            check=True,
            timeout=180,
            env={**os.environ, "GS_WORKDIR": "."},
        )

    # Supply paths containing both Unicode and whitespace as separate arguments.
    scene = Path("Café 01")
    film = scene / "small orbit.mp4"
    run("example", scene, "--density", "16", "--width", "160", "--height", "120")
    run("turntable", scene, film, "--full", "--seconds", "2", "--fps", "8")
    run("verify", film)
    receipt = json.loads((work / film.with_suffix(".video.json")).read_text(encoding="utf8"))
    if [receipt[k] for k in ("width", "height", "frames", "fps")] != [160, 120, 16, 8]:
        raise ValueError("Wrong movie dimensions, frame count or frame rate")
    if not receipt["phase_check"] or receipt["adjacent_median"] <= 0:
        raise ValueError("No verified periodic animation")

    # The synthetic ramp exercises input handling and fitting. It is not scene depth.
    source = "download" if download else "ramp.pgm"
    if not download:
        (work / source).write_bytes(b"P5\n160 120\n255\n" + bytes(range(160)) * 120)
    run(
        "image",
        scene / "still.png",
        "fit",
        "--depth",
        source,
        "--steps",
        "6",
        "--points",
        "800",
        "--limit",
        "1200",
        "--size",
        "96",
    )
    run("inspect", Path("fit") / "after.ply")
    for required in (scene / "scene.ply", scene / "rig.npz", film, Path("fit/after.png")):
        if (work / required).stat().st_size == 0:
            raise ValueError(f"Empty output {required}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["arm64", "x64"])
    parser.add_argument("--python", help="Expected major.minor")
    parser.add_argument(
        "--download-depth", action="store_true", help="Use the optional public model"
    )
    args = parser.parse_args()
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(machine, machine)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(platform.system(), machine, platform.python_version(), flush=True)
    if args.arch and args.arch != arch:
        raise SystemExit(f"Expected {args.arch}, got {arch}")
    if args.python and args.python != version:
        raise SystemExit(f"Expected Python {args.python}, got {version}")
    # Use the same long-path handling during cleanup of deep JIT cache names.
    sys.path.insert(0, str(CLI.parent))
    from runtime import native

    with tempfile.TemporaryDirectory(dir=native(Path.cwd()), prefix=".gs-") as tmp:
        exercise(Path.cwd() / Path(tmp).name, args.download_depth)


if __name__ == "__main__":
    main()
