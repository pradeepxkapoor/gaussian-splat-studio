"""Gaussian Splat Studio. CPU reconstruction and optional OpenCL animation rendering."""

# Set CPU thread limits and a writable cache before importing native libraries.
# ruff: noqa: E402
import argparse
from contextlib import closing
from dataclasses import replace
import json
import math
from pathlib import Path
import os
import sys

from runtime import cli_paths, configure, encoder

configure()
if __name__ == "__main__" and sys.argv[1:] == ["doctor"]:
    from doctor import check

    report = check()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ready"] else 1)
import numpy as np
import torch
from cinema import pose_at, read_camera, read_rig, save_camera, turn, turntable
from data import load_views, initialize
from fit import fit, quality, ssim_map
from motion import snapshot
from plyio import read_ply, write_ply
from splats import render, save_image


def show(data):
    print(json.dumps(data, indent=2, allow_nan=False), flush=True)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def record(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def canvas(w, h):
    if min(w, h) < 16 or max(w, h) > 1920 or min(w, h) > 1080:
        raise ValueError("Use dimensions from 16 pixels up to 1920 × 1080 or portrait")


def model_path(path):
    p = Path(path)
    if p.is_file():
        return p
    if (p / "current.json").is_file():
        from workflow import take_path

        p = take_path(p, load(p / "current.json")["take"])
    for file in ("after.ply", "scene.ply"):
        if (p / file).is_file():
            return p / file
    raise ValueError("Pass a Gaussian PLY or a folder containing after.ply or scene.ply")


def train(a):
    cfg = load(a.data / "cameras.json")
    views, bg = load_views(a.data)
    if not views:
        raise ValueError("No training cameras")
    for v in views:
        canvas(v.cam.width, v.cam.height)
    if a.seed_ply:
        c = read_ply(a.seed_ply)
    else:
        c = initialize(
            views,
            bg,
            a.points,
            a.degree,
            seed=a.seed,
            bounds=cfg.get("depth_range"),
            width=a.radius,
        )
    for v in views:
        v.depth = None
    val, _ = load_views(a.data, "validation", False)
    if {v.name for v in val} & {v.name for v in views}:
        raise ValueError("Repeated file in train and validation")
    opts = {}
    if (a.data / "camera.json").exists():
        camera, opts = read_camera(a.data / "camera.json")
    else:
        camera = views[len(views) // 2].cam
    centre = c.xyz.detach().median(0).values.tolist()
    up = (-np.array(camera.world_to_camera)[1, :3]).tolist()
    a.out.mkdir(parents=True, exist_ok=True)
    save_camera(
        a.out / "camera.json",
        camera,
        bg,
        blur=a.blur,
        target=opts.get("target", centre),
        up=opts.get("up", up),
        arc=opts.get("arc", 10.0),
    )
    final, log = fit(
        c,
        views,
        bg,
        a.out,
        steps=a.steps,
        seed=a.seed,
        limit=len(c) if a.fixed else a.limit,
        refine=not a.fixed,
        validation=val,
        interval=max(1, a.steps // 8),
        blur=a.blur,
    )
    with torch.no_grad():
        save_image(a.out / "still.png", render(final, camera, bg, blur=a.blur))
    show(dict(n=len(final), fit_seconds=log["fit_seconds"], validation_views=len(val)))


def image(a):
    from single import single_view, join

    c, b, views, bg = single_view(
        a.source,
        a.depth,
        a.out,
        n=a.points,
        size=a.size,
        relief=a.relief,
        angle=a.angle,
        fill=not a.no_fill,
        seed=a.seed,
    )
    save_camera(a.out / "camera.json", views[0].cam, bg, blur=a.blur, arc=a.angle)

    def write(model, name):
        cloud = join(model, b)
        write_ply(a.out / (name + ".ply"), cloud)
        q = quality(cloud, views[:1], bg, a.out / (name + ".png"), blur=a.blur)
        return dict(count=len(cloud), source_psnr=q[0], source_ssim=q[1])

    result = dict(before=write(c, "before"))
    final, log = fit(
        c,
        views,
        bg,
        a.out / "fit",
        steps=a.steps,
        seed=a.seed,
        limit=len(c) if a.fixed else a.limit,
        refine=not a.fixed,
        anchor=0.003,
        blur=a.blur,
        strength=0.72,
        progressive=False,
        interval=max(1, a.steps // 8),
    )
    if a.fixed:
        addresses = np.load(a.out / "seed-pixels.npy", allow_pickle=False)
        backing = len(b) if b is not None else 0
        np.save(a.out / "after-pixels.npy", np.pad(addresses, (0, backing), constant_values=-1))
    result.update(
        row_identity=a.fixed,
        after=write(final, "after"),
        seconds=log["fit_seconds"],
        warning="One real view. These are source fidelity scores only. Keep the arc small.",
    )
    record(a.out / "source-fit.json", result)
    show(result)


@torch.no_grad()
def deliver(a):
    folder = a.model
    if folder.is_dir() and (folder / "current.json").exists():
        from workflow import take_path

        folder = take_path(folder, load(folder / "current.json")["take"])
    p = model_path(folder)
    player = None
    animation = p.with_name("motion.json")
    if (
        not a.static
        and not a.rig
        and p.name == "scene.ply"
        and animation.is_file()
        and "effects" in load(animation)
    ):
        from kinetics import Player

        player = Player(p.parent)
    cloud = player.c if player else read_ply(p)
    rig_path = a.rig
    if not player and not rig_path and a.model.is_dir() and p.name == "scene.ply":
        auto = p.with_name("rig.npz")
        if auto.is_file():
            rig_path = auto
    rig = read_rig(rig_path, len(cloud)) if rig_path and not a.static else None
    if a.command == "pose":
        if rig is None and not player:
            raise ValueError("Supply a rig or a procedural folder")
        if a.out.resolve() == p.resolve():
            raise ValueError("Save a posed snapshot under a new name")
        write_ply(
            a.out,
            player.snapshot(a.phase) if player else snapshot(cloud, pose_at(cloud, rig, a.phase)),
        )
        show(dict(count=len(cloud), phase=a.phase))
        return
    cam, cfg = read_camera(a.camera or p.with_name("camera.json"))
    w, h = a.width or cam.width, a.height or cam.height
    canvas(w, h)
    if w != cam.width or h != cam.height:
        # Preserve the vertical field of view when changing aspect ratio.
        k = h / cam.height
        cam = replace(
            cam,
            width=w,
            height=h,
            fx=cam.fx * k,
            fy=cam.fy * k,
            cx=(cam.cx - 0.5 * cam.width) * k + 0.5 * w,
            cy=cam.cy * k,
        )
    if player:
        if a.command == "render":
            from PIL import Image

            Image.fromarray(player.frame(a.phase, camera=cam, yaw=a.yaw, pitch=a.pitch)).save(a.out)
            show(dict(count=len(cloud), width=w, height=h, animated=True))
        else:
            from cinema import encode

            if a.full:
                raise ValueError(
                    "Single-image projects support small arcs only. Use a calibrated or procedural scene for a full orbit."
                )
            show(
                encode(
                    a.out,
                    lambda t: player.frame(t, camera=cam, arc=a.arc, tilt=a.tilt),
                    seconds=a.seconds,
                    fps=a.fps,
                    crf=a.crf,
                )
            )
        return
    if a.command == "render":
        cam = turn(
            cam,
            math.radians(a.yaw),
            math.radians(a.pitch),
            cfg.get("target", [0, 0, 0]),
            cfg.get("up", [0, 1, 0]),
        )
        frame = render(
            cloud,
            cam,
            cfg.get("background", [0, 0, 0]),
            pose=pose_at(cloud, rig, a.phase),
            blur=cfg.get("blur", 0.3),
        )
        save_image(a.out, frame)
        show(dict(count=len(cloud), width=w, height=h, animated=bool(rig)))
    else:
        arc = None if a.full else a.arc if a.arc is not None else cfg.get("arc", 15.0)
        show(
            turntable(
                cloud,
                cam,
                cfg,
                a.out,
                rig=rig,
                seconds=a.seconds,
                fps=a.fps,
                crf=a.crf,
                arc=arc,
                tilt=a.tilt or 0.0,
            )
        )


@torch.no_grad()
def evaluate(a):
    p = model_path(a.model)
    cloud = read_ply(p)
    views, bg = load_views(a.data, a.split, False)
    if not views:
        raise ValueError("No frames for split " + a.split)
    cfg = p.with_name("camera.json")
    blur = a.blur if a.blur is not None else load(cfg).get("blur", 0.3) if cfg.is_file() else 0.3
    if a.lpips:
        import lpips

        distance = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).to("cpu").eval()
    rows = []
    for i, v in enumerate(views):
        canvas(v.cam.width, v.cam.height)
        im = render(cloud, v.cam, bg, blur=blur).clamp(0, 1)
        mse = float((im - v.rgb).square().mean())
        row = dict(
            image=v.name,
            psnr=-10 * math.log10(max(mse, 1e-14)),
            ssim=float(ssim_map(im, v.rgb).mean()),
        )
        if a.lpips:

            def norm(x):
                return x.permute(2, 0, 1).contiguous()[None] * 2 - 1

            row["lpips"] = float(distance(norm(im), norm(v.rgb)))
        rows.append(row)
        if a.out:
            save_image(a.out / f"view-{i:03d}.png", im)
    avg = {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "image"}
    info = dict(n=len(cloud), split=a.split, blur=blur, mean=avg, views=rows)
    if a.out:
        record(a.out / "scores.json", info)
    show(info)


def verify(path):
    import imageio_ffmpeg

    encoder()
    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
        meta = next(frames)
        means = []
        start = prev = None
        for buf in frames:
            cur = np.frombuffer(buf, "u1")
            if prev is None:
                start = cur
            else:
                means.append(float(np.abs(cur.astype("i2") - prev).mean()))
            prev = cur
    if not means:
        raise ValueError("Need two or more frames")
    seam = float(np.abs(cur.astype("i2") - start).mean())
    summary = dict(
        width=meta["size"][0],
        height=meta["size"][1],
        fps=meta["fps"],
        seconds=meta["duration"],
        frames=len(means) + 1,
        wrap=seam,
        interior_peak=max(means),
        interior_median=float(np.median(means)),
    )
    show(summary)
    receipt = path.with_suffix(".video.json")
    if receipt.exists():
        ref = load(receipt)
        for k in ("width", "height", "fps", "frames"):
            if abs(ref[k] - summary[k]) > 0.01:
                raise ValueError("Decoded " + k + " differs from encoder receipt")
    if max(means) == 0 or seam > max(means) * 1.5:
        raise ValueError(
            "Static movie or unusual jump. Inspect the motion and the last/first frames."
        )


def starter(path):
    """Copy the editable example with a relative path to the installed library."""
    if path.suffix.lower() != ".py":
        raise ValueError("Choose a new .py file")
    folder = Path(__file__).resolve().parent
    try:
        relative = Path(os.path.relpath(folder, path.resolve().parent)).as_posix()
    except ValueError as error:
        raise ValueError("Install the skill on the same volume as your project") from error
    source = (folder.parent / "examples" / "beacon.py").read_text(encoding="utf8")
    key = 'SCRIPTS = "../scripts"'
    if source.count(key) != 1:
        raise ValueError("Check that the complete matching example is installed")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as destination:
        destination.write(source.replace(key, "SCRIPTS = " + json.dumps(relative)))
    print(
        "Edit the surfaces and bindings, then run",
        "python",
        json.dumps(path.as_posix(), ensure_ascii=False),
        "runs/custom",
    )


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    from workflow import attach

    attach(sub)
    import jobs

    jobs.attach(sub)
    import shot

    shot.attach(sub)
    sub.add_parser("doctor", help="Check setup, dependencies and storage")

    def cmd(key, hint):
        return sub.add_parser(key, help=hint, description=hint)

    def dims(p, w=None, h=None):
        p.add_argument("--width", type=int, default=w)
        p.add_argument("--height", type=int, default=h)

    cmd("new", "Create an editable starter .py file with imports set up").add_argument(
        "script", type=Path
    )
    cmd("check", "Verify footprint, overlap, gradients and PLY")
    cmd("verify", "Decode a loop, check its receipt and compare the join").add_argument(
        "movie", type=Path
    )
    cmd("inspect", "Read a PLY and report parameters").add_argument("model", type=Path)
    p = cmd("example", "Build Sunseed, a mechanical flower with animated petals")
    p.add_argument("out", type=Path)
    dims(p, 720, 720)
    p.add_argument("--density", type=int, default=66)
    p = cmd(
        "dataset", "Ray-trace a small calibrated planet, keeping training and test folders separate"
    )
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=240)
    p.add_argument(
        "--samples", type=int, choices=(1, 2), default=2, help="Subpixel samples along each axis"
    )
    p.add_argument("--split", choices=("train", "test"), default="train")
    for key in ("image", "train"):
        p = cmd(
            key, "Fit a single source view" if key == "image" else "Train a calibrated data folder"
        )
        p.add_argument("source" if key == "image" else "data", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--seed", type=int, default=37)
        p.add_argument("--steps", type=int, default=240 if key == "image" else 500)
        p.add_argument("--points", type=int, default=24000 if key == "image" else 12000)
        p.add_argument(
            "--limit", type=int, help="Final count ceiling, defaults to twice the starting count"
        )
        p.add_argument("--blur", type=float, default=0.12, help="Added pixel variance")
        if key == "image":
            p.add_argument(
                "--fixed", action="store_true", help="Retain Gaussian row order and count"
            )
            p.add_argument(
                "--depth", required=True, help="Near-bright map, local model folder, or download"
            )
            p.add_argument("--size", type=int, default=448)
            p.add_argument("--relief", type=float, default=0.72)
            p.add_argument("--angle", type=float, default=4.0, help="Proxy yaw in degrees")
            p.add_argument("--no-fill", action="store_true", help="Suppress background edge donors")
        else:
            p.add_argument("--degree", type=int, choices=(0, 1, 2, 3), default=1)
            p.add_argument(
                "--radius",
                type=float,
                default=0.49,
                help="Initial width relative to neighbour spacing",
            )
            p.add_argument("--seed-ply", type=Path)
            p.add_argument("--fixed", action="store_true", help="Disable all population changes")
    p = cmd("evaluate", "Score calibrated validation or held-out test images")
    p.add_argument("data", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--blur", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--lpips", action="store_true", help="Optional SqueezeNet model download")
    for key, hint in [
        ("pose", "Bake a joint pose into a PLY"),
        ("render", "Render a still"),
        ("turntable", "Stream a seamless H.264 orbit or arc"),
    ]:
        p = cmd(key, hint)
        p.add_argument("model", type=Path, help="Output directory or individual Gaussian PLY")
        p.add_argument("out", type=Path)
        p.add_argument("--rig", type=Path)
        if key != "pose":
            p.add_argument("--static", action="store_true", help="Ignore the rig")
            p.add_argument("--camera", type=Path)
            dims(p)
        else:
            p.set_defaults(static=False)
        if key == "turntable":
            p.add_argument("--fps", type=int, default=24)
            p.add_argument("--seconds", type=float, default=4)
            p.add_argument("--crf", type=int, default=16)
            p.add_argument("--tilt", type=float, help="Pitch amplitude in degrees")
            group = p.add_mutually_exclusive_group()
            group.add_argument(
                "--arc",
                type=float,
                help="Left-right yaw amplitude in degrees. Set 0 for fixed camera",
            )
            group.add_argument("--full", action="store_true", help="One complete revolution")
        else:
            p.add_argument("--phase", type=float, default=0.0, help="Fraction of one loop")
        if key == "render":
            p.add_argument("--yaw", type=float, default=0.0)
            p.add_argument("--pitch", type=float, default=0.0)
    return parser.parse_args(argv)


def main():
    a = cli()
    cli_paths(a)
    torch.set_num_threads(min(int(os.getenv("GS_THREADS", "4")), torch.get_num_threads()))
    torch.set_num_interop_threads(1)
    if hasattr(a, "action"):
        show(a.action(a))
    elif a.command == "new":
        starter(a.script)
    elif a.command == "example":
        import sunseed

        canvas(a.width, a.height)
        show(dict(gaussians=sunseed.make(a.out, a.density, a.width, a.height)))
    elif a.command == "dataset":
        import eclipse

        canvas(a.size, a.size)
        config = a.out / "cameras.json"
        if config.exists() and any(
            r.get("split", "train") != a.split for r in load(config)["frames"]
        ):
            raise ValueError("Choose separate train and test folders")
        eclipse.dataset(a.out, a.size, a.split, a.samples)
        show(dict(split=a.split, views=len(load(config)["frames"])))
    elif a.command == "image":
        image(a)
    elif a.command == "train":
        train(a)
    elif a.command == "evaluate":
        evaluate(a)
    elif a.command == "verify":
        verify(a.movie)
    elif a.command == "inspect":
        c = read_ply(model_path(a.model))
        show(
            dict(
                n=len(c),
                degree=c.degree,
                low=c.xyz.amin(0).tolist(),
                high=c.xyz.amax(0).tolist(),
                median_radius=float(c.log_s.detach().exp().median()),
            )
        )
    elif a.command == "check":
        from selftest import run

        show(run())
    else:
        deliver(a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        if hasattr(error, "report"):
            show(error.report)
        sys.exit("Studio: " + str(error))
