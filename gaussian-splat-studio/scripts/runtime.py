"""CPU limits, project-local kernel cache and cross-platform video discovery."""

import os
from pathlib import Path
import shutil
import sys
import tempfile


def native(path):
    """Extended drive paths are only for unusually deep Windows installations."""
    path = Path(path).resolve()
    if os.name == "nt" and len(path.drive) == 2 and len(str(path)) > 140:
        return Path("//?/" + path.as_posix())
    return path


def cli_paths(args):
    """Leave ordinary arguments alone. Allow room for nested Windows projects."""
    if os.name != "nt":
        return

    def expand(value):
        # Preserve the lexical path. In particular, do not follow symlinks
        # before the caller checks an output or validates a project boundary.
        absolute = Path(os.path.abspath(value))
        if len(absolute.drive) == 2 and len(str(absolute)) > 140:
            return Path("//?/" + absolute.as_posix())
        return value

    for key, value in vars(args).items():
        if isinstance(value, Path) and key != "script":
            setattr(args, key, expand(value))
    if getattr(args, "depth", None) and args.depth != "download":
        args.depth = str(expand(args.depth))
    for i, item in enumerate(getattr(args, "mask", None) or []):
        tag, sep, file = item.partition("=")
        args.mask[i] = tag + sep + str(expand(file)) if sep else str(expand(item))


def configure():
    """Call before importing native libraries. No device or global OS configuration."""
    count = int(os.environ.get("GS_THREADS", "4"))
    if not 1 <= count <= 64:
        raise ValueError("GS_THREADS must be 1 through 64")
    for key in (
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        if "GS_THREADS" in os.environ:
            os.environ[key] = str(count)
        else:
            os.environ.setdefault(key, str(count))
    if sys.platform == "darwin":
        # The built-in worker pool does not require a separate OpenMP installation.
        os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    # Numba otherwise tries to cache compiled kernels in the installed skill.
    work = Path(os.environ.get("GS_WORKDIR", "."))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(native(work / ".gs-cache")))
    if os.name == "nt":
        for entry in (Path(sys.prefix) / "Lib" / "site-packages", Path(__file__).parent):
            if len(str(entry)) > 140:
                name = str(native(entry))
                if name not in sys.path:
                    sys.path.insert(0, name)


def encoder():
    """Use an explicit FFmpeg, the imageio wheel's native build, or FFmpeg on PATH."""
    import imageio_ffmpeg

    explicit = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if explicit:
        executable = shutil.which(explicit)
        if not executable:
            raise FileNotFoundError("IMAGEIO_FFMPEG_EXE must name an executable")
        return str(Path(executable).resolve())

    if os.name == "nt":
        # Some CreateProcess builds reject a very long executable name.
        # Keep the private staging directory alive until the decoder also exits.
        bins = list((Path(imageio_ffmpeg.__file__).parent / "binaries").glob("ffmpeg-*.exe"))
        if len(bins) == 1 and len(str(bins[0])) >= 250:
            global _staging
            _staging = tempfile.TemporaryDirectory(prefix=".gs-")
            path = Path(_staging.name) / "encode.exe"
            if len(str(path)) >= 250:
                raise ValueError("Use a shorter working directory for the video encoder")
            shutil.copyfile(bins[0], path)
            os.environ["IMAGEIO_FFMPEG_EXE"] = str(path)
            return str(path)
    # get_ffmpeg_exe probes the bundled executable and then searches PATH.
    try:
        candidate = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as error:
        raise FileNotFoundError(
            "Install imageio-ffmpeg or provide FFmpeg with libx264 on PATH"
        ) from error
    executable = shutil.which(candidate)
    if not executable:
        raise FileNotFoundError("Cannot run FFmpeg. Check the native executable and permissions.")
    return str(Path(executable).resolve())
