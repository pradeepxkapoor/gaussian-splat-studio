"""Time the same prepared pose with the fitting renderer, fast CPU and optional OpenCL."""

import argparse
import json
import os

# ruff: noqa: E402
# Configure thread limits and platform paths before importing numeric libraries.
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "scripts"))
import runtime

runtime.configure()

import numpy as np
import torch
from direction import Scene
from regions import digest
import raster
from splats import DC, render


@torch.no_grad()
def measure(scene, size, phase=0.41, repeats=9, device=None):
    if repeats < 1 or size < 16:
        raise ValueError("Use a positive repeat count and a long edge of at least 16 px")
    field = scene.pose(phase)
    xyz, B, rgb, a = map(torch.from_numpy, field)
    # Use exactly the same view-independent appearance for all three paths.
    sh = (rgb[:, None, :] - 0.5) / DC
    alpha = torch.logit(a[:, None])
    scale = size / max(scene.w, scene.h)
    cam = scene.cam.resized(round(scene.w * scale), round(scene.h * scale))
    bg = scene.bg
    blur = scene.blur

    def classic():
        return render(scene._cloud, cam, bg, pose=(xyz, B), sh=sh, alpha=alpha, blur=blur).numpy()

    def cpu():
        return raster.draw(field, cam, bg, blur=blur)

    def gpu():
        return raster.draw(field, cam, bg, blur=blur, device=device)

    paths = {"fitting": classic, "cpu": cpu}
    if device:
        paths["gpu"] = gpu
    frames = {name: fn() for name, fn in paths.items()}
    times = {name: [] for name in paths}
    keys = list(paths)
    for j in range(repeats):
        k = j % len(keys)
        for name in keys[k:] + keys[:k]:
            start = time.perf_counter_ns()
            out = paths[name]()
            times[name].append((time.perf_counter_ns() - start) / 1e6)
            if not np.all(np.isfinite(out)):
                raise ValueError(f"Nonfinite output from {name}")
    results = dict(
        ply_sha256=digest(scene.ply),
        points=len(xyz),
        width=cam.width,
        height=cam.height,
        median_ms={k: round(float(np.median(v)), 4) for k, v in times.items()},
        samples_ms={k: [round(t, 4) for t in v] for k, v in times.items()},
    )
    for key in frames:
        if key == "cpu":
            continue
        delta = 255 * np.abs(frames[key] - frames["cpu"])
        results[key + "_vs_cpu"] = dict(mean=float(delta.mean()), maximum=float(delta.max()))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("projects", type=Path, nargs="+")
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 1440])
    p.add_argument("--phase", type=float, default=0.41)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--device", help="Add OpenCL timings, e.g. gpu:0")
    a = p.parse_args()
    torch.set_num_threads(int(os.getenv("GS_THREADS", "4")))
    rows = []
    for project in a.projects:
        s = Scene(project)
        for size in a.sizes:
            result = measure(s, size, a.phase, a.repeats, a.device)
            rows.append(result)
            print(len(rows), size, result["median_ms"], file=sys.stderr, flush=True)
    report = dict(threads=torch.get_num_threads(), phase=a.phase, repeats=a.repeats, rows=rows)
    if a.device:
        report["gpu"] = raster.accelerator(a.device).name
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
