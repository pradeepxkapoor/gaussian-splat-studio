"""Render trusted Python motion programs in separate output folders."""

from pathlib import Path
import hashlib
import importlib.util
import math
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

from direction import Frame, Scene
from regions import digest, get, put
import raster
from splats import pixels


def program(path):
    """Execute only the explicitly supplied, trusted Python source."""
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".py":
        raise ValueError("Use a trusted Python .py file defining build(scene)")
    name = "studio_shot_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        # Avoid stale bytecode when iterating on a module several times per second.
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    finally:
        sys.path.remove(str(path.parent))
    if not callable(getattr(module, "build", None)):
        raise ValueError("The motion program must define build(scene)")
    return module.build


class Shot:
    """A callback receives phase in [0,1) and returns a field or a Frame."""

    def __init__(
        self,
        scene,
        build=None,
        *,
        device="cpu",
        size=None,
        lock=False,
        seconds=3.0,
        fps=30,
        samples=1,
        shutter=0.5,
    ):
        from workflow import encode_options

        self.scene = s = scene
        self.device = device
        self.device_name = "CPU" if device == "cpu" else raster.accelerator(device).name
        self.timing = encode_options(seconds, fps, {})
        self.count = round(seconds * fps)
        if not isinstance(samples, int) or samples < 1 or not 0 <= shutter <= 1:
            raise ValueError("Use a positive shutter sample count and exposure in [0, 1]")
        self.samples = samples
        self.shutter = shutter
        self.lock = lock
        self.cam = s.cam
        if size is not None:
            if not isinstance(size, int) or size < 2:
                raise ValueError("Expected a positive long edge in pixels")
            mag = size / max(s.w, s.h)
            self.cam = s.cam.resized(
                max(2, round(s.w * mag / 2) * 2), max(2, round(s.h * mag / 2) * 2)
            )
        self.sample = s.pose if build is None else build(s)
        if not callable(self.sample):
            raise ValueError("build(scene) must return frame(t)")
        self.aligned = True
        self.low = math.inf
        self.high = 0

    def render(self, t):
        s = self.scene
        t = float(t) % 1.0
        item = self.sample(t)
        if not isinstance(item, Frame):
            item = Frame(item)
        cam = s.cam if self.lock else (item.camera or s.camera(t))
        if cam.width != self.cam.width or cam.height != self.cam.height:
            cam = cam.resized(self.cam.width, self.cam.height)
        if self.aligned and cam is not self.cam:
            base = self.cam
            self.aligned = bool(
                base.projection == cam.projection
                and np.allclose(
                    [base.fx, base.fy, base.cx, base.cy], [cam.fx, cam.fy, cam.cx, cam.cy]
                )
                and np.allclose(base.world_to_camera, cam.world_to_camera, atol=1.0e-6)
            )
        count = len(item.field[0])
        self.low = min(count, self.low)
        self.high = max(count, self.high)
        return s.render(item, camera=cam, device=self.device)

    def frame(self, t):
        if self.samples == 1 or self.shutter == 0:
            return pixels(self.render(t))
        # Re-evaluate geometry and camera at each sub-frame in a centered shutter.
        result = np.zeros((self.cam.height, self.cam.width, 3), np.float32)
        for i in range(self.samples):
            dt = ((i + 0.5) / self.samples - 0.5) * self.shutter / self.count
            result += self.render((float(t) % 1.0) + dt)
        return pixels(result / self.samples)


def direct(a):
    import quality
    from workflow import verified_encode, engine_version, encode_options

    dest = a.out.resolve()
    if dest.exists():
        raise FileExistsError("Choose a new output folder. Previous takes are preserved.")
    scene = Scene(a.project)
    mask = None
    if a.protect:
        with Image.open(a.protect) as im:
            if abs(im.width / im.height * scene.h / scene.w - 1) > 0.03:
                raise ValueError("Protection mask and scene aspect ratio differ")
            mask = np.asarray(im.convert("L")) >= 128
    recipe = scene.folder / "recipe.json"
    loop = get(recipe).get("loop", {}) if recipe.is_file() else {}
    timing = encode_options(a.seconds, a.fps, dict({"seconds": 3.0, "fps": 30}, **loop))
    callback = program(a.program) if a.program else None
    view = Shot(
        scene,
        callback,
        device=a.device,
        size=a.size,
        lock=a.lock,
        **timing,
        samples=a.samples,
        shutter=a.shutter,
    )
    report = dict(
        source_ply=digest(scene.ply),
        engine=engine_version(),
        program_sha256=digest(a.program) if a.program else None,
        device=view.device,
        renderer=view.device_name,
        size=[view.cam.width, view.cam.height],
        lock=a.lock,
        **view.timing,
        samples=a.samples,
        shutter=a.shutter,
        preview="proof.png",
        warnings=[],
    )
    if not 0 <= a.crf <= 51:
        raise ValueError("Use CRF between 0 and 51")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gs-", dir=dest.parent) as tmp:
        work = Path(tmp) / "shot"
        work.mkdir()
        if a.program:
            shutil.copyfile(a.program, work / "program.py")
        stats = quality.proof(view, work / "proof.png", a.phases, protect=mask)
        report["measurements"] = stats
        report["warnings"].extend(stats["warnings"])
        if not a.preview:
            movie = work / "loop.mp4"
            check = verified_encode(view, movie, dict(**view.timing, crf=a.crf))
            if check["frames"] != view.count or check["fps"] != timing["fps"]:
                raise ValueError("Unexpected movie timing")
            report["warnings"].extend(check["warnings"])
            report.update(verified=check, movie=movie.name, seam_sheet="loop.png")
            if not a.keep_frames:
                movie.with_suffix(".rgb").unlink(missing_ok=True)
        report.update(points_min=int(view.low), points_max=int(view.high))
        put(work / "shot.json", report)
        if dest.exists():
            raise FileExistsError("Destination appeared during the render")
        work.rename(dest)
    keys = ("preview", "movie", "seam_sheet")
    return dict(
        **{k: v for k, v in report.items() if k not in keys},
        **{k: str(dest / report[k]) for k in keys if k in report},
        directory=str(dest),
        take=str(scene.folder),
        receipt=str(dest / "shot.json"),
    )


def devices(a):
    from accelerator import devices as available

    try:
        pool = available()
    except RuntimeError as e:
        return dict(cpu=True, gpus=[], note=str(e))
    return dict(
        cpu=True,
        gpus=[
            dict(
                device=f"gpu:{i}",
                name=g.name.strip(),
                driver=g.driver_version,
                units=g.max_compute_units,
            )
            for i, g in enumerate(pool)
        ],
    )


def attach(sub):
    sub.add_parser("devices", help="List optional OpenCL graphics devices").set_defaults(
        action=devices
    )
    p = sub.add_parser("direct", help="Make a new take with a trusted per-frame Python program")
    p.set_defaults(action=direct)
    p.add_argument("project", type=Path, help="Studio project or take folder")
    p.add_argument("out", type=Path, help="New destination directory")
    p.add_argument(
        "--program",
        type=Path,
        help="Trusted Python file. Executes locally with full Python privileges.",
    )
    p.add_argument("--device", default="cpu", help="cpu, gpu or gpu:INDEX")
    p.add_argument(
        "--preview", action="store_true", help="Sample phases without encoding an entire movie"
    )
    p.add_argument("--phases", type=int, default=6)
    p.add_argument("--seconds", type=float)
    p.add_argument("--fps", type=int)
    p.add_argument("--size", type=int, help="Output long edge in pixels, preserving aspect ratio")
    p.add_argument(
        "--lock",
        action="store_true",
        help="Keep the source camera fixed, even for a camera program",
    )
    p.add_argument(
        "--protect", type=Path, help="Check that the white areas of this mask stay still"
    )
    p.add_argument("--samples", type=int, default=1, help="Temporal samples per output frame")
    p.add_argument("--shutter", type=float, default=0.5, help="Fraction of frame interval exposed")
    p.add_argument("--crf", type=int, default=15)
    p.add_argument(
        "--keep-frames", action="store_true", help="Retain any raw RGB spool made for codec retries"
    )
