"""A lightweight environment check, usable before installing Studio's dependencies."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from runtime import configure, encoder


def check():
    configure()
    work = Path(os.getenv("GS_WORKDIR", ".")).resolve()
    base = "numpy torch scipy Pillow numba llvmlite imageio-ffmpeg".split()
    optional = "transformers safetensors tokenizers huggingface-hub certifi PyYAML".split()
    packages = {}
    errors = []
    if not ((3, 10) <= sys.version_info[:2] <= (3, 12) and sys.maxsize > 2**32):
        errors.append("Use 64-bit CPython 3.10 through 3.12")
    for name in base + optional:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    if any(not packages[name] for name in base):
        errors.append("Install scripts/requirements.txt in this Python environment")
    free = None
    try:
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work):
            pass
        free = round(shutil.disk_usage(work).free / 2**30, 2)
    except OSError as e:
        errors.append(f"Select a writable GS_WORKDIR. {e}")
    video = None
    if packages["imageio-ffmpeg"]:
        try:
            video = encoder()
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            errors.append(str(e))
    return dict(
        ready=not errors,
        issues=errors,
        python=platform.python_version(),
        system=platform.system(),
        architecture=platform.machine(),
        directory=str(work),
        free_GiB=free,
        ffmpeg=video,
        packages=packages,
        vision_dependencies=all(packages[n] for n in optional[:-1]),
        next="Run studio.py check to test rendering, then studio.py models to check optional weights.",
    )


if __name__ == "__main__":
    result = check()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ready"] else 1)
