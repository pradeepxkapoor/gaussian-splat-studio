"""Calibrated training frames, multi-view initialization and optional RGB stereo."""

from pathlib import Path
from dataclasses import dataclass
import json
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from splats import Camera, Cloud


@dataclass
class View:
    cam: Camera
    rgb: torch.Tensor
    depth: np.ndarray | None
    weight: torch.Tensor | None
    name: str
    quality: float = 1.0

    def resized(self, scale):
        if scale == 1:
            return self
        h, w = max(12, round(scale * self.cam.height)), max(12, round(scale * self.cam.width))

        def size(t):
            if t is None:
                return None
            return (
                torch.nn.functional.interpolate(t.movedim(-1, 0)[None], (h, w), mode="area")[0]
                .movedim(0, -1)
                .contiguous()
            )

        return View(
            self.cam.resized(w, h), size(self.rgb), None, size(self.weight), self.name, self.quality
        )


def load_views(folder, split="train", depth=True):
    folder = Path(folder)
    cfg = json.loads((folder / "cameras.json").read_text(encoding="utf8"))
    bg = cfg.get("background", [0.0, 0.0, 0.0])
    if len(bg) != 3 or not all(0 <= x <= 1 for x in bg):
        raise ValueError("Use three background channels in [0,1]")
    out = []
    for row in cfg["frames"]:
        if row.get("split", "train") != split:
            continue
        cam = Camera.from_dict(row)

        def source(key):
            p = (folder / row[key]).resolve()
            if not p.is_relative_to(folder.resolve()):
                raise ValueError("Image paths must be relative to the dataset")
            return p

        with Image.open(source("file")) as im:
            if im.size != (cam.width, cam.height):
                raise ValueError("Camera size does not match " + row["file"])
            rgba = np.asarray(im.convert("RGBA"), np.float32) / 255
        rgb = rgba[..., :3] * rgba[..., 3:] + np.float32(bg) * (1 - rgba[..., 3:])
        weight = None
        if "weight" in row:
            with Image.open(source("weight")) as im:
                if im.size != (cam.width, cam.height):
                    raise ValueError("Weight map size does not match")
                weight = torch.from_numpy(np.asarray(im.convert("L"), np.float32) / 255)[..., None]
        z = None
        if depth and "depth" in row:
            z = np.load(source("depth"), allow_pickle=False).astype(np.float32)
            if z.shape != rgb.shape[:2]:
                raise ValueError("Expected a depth map in camera Z units")
        quality = float(row.get("quality", 1))
        if not 0 < quality <= 1:
            raise ValueError("Camera quality must be in (0,1]")
        out.append(View(cam, torch.from_numpy(rgb), z, weight, row["file"], quality))
    return out, bg


def sweep(views, bounds, bg, planes=64):
    """Calibrated RGB-only fallback. Match patches across up to four cameras.
    bounds gives a near/far interval in forward camera Z, not Euclidean range.
    """
    low, high = bounds
    if not 0 < low < high or len(views) < 2:
        raise ValueError("Provide ordered positive depth_range and at least two calibrated views")
    reduced = [v.resized(min(1.0, 192 / max(v.cam.width, v.cam.height))) for v in views]
    cams = [np.array(v.cam.world_to_camera) for v in reduced]
    centres = np.array([-m[:3, :3].T @ m[:3, 3] for m in cams])
    depth_planes = (
        1 / np.linspace(1 / low, 1 / high, planes)
        if reduced[0].cam.projection == "perspective"
        else np.linspace(low, high, planes)
    )
    selected = np.unique(np.linspace(0, len(views) - 1, min(12, len(views))).round().astype(int))
    result = []
    for idx in selected:
        ref = reduced[idx]
        c = ref.cam
        y, x = np.indices((c.height, c.width))
        grid = np.stack([x + 0.5, y + 0.5], -1)
        best = np.full(x.shape, 1.0e3)
        z = np.zeros_like(best)
        others = [
            k for k in np.argsort(np.linalg.norm(centres - centres[idx], axis=1)) if k != idx
        ][:4]
        for plane in depth_planes:
            world = c.unproject(grid, np.full_like(x, plane, dtype=float))
            scores = []
            for j in others:
                v, m = reduced[j], cams[j]
                a, b, d = np.moveaxis(world @ m[:3, :3].T + m[:3, 3], -1, 0)
                cc = v.cam
                f = np.maximum(0.001, d) if cc.projection == "perspective" else 1
                u, r = cc.fx * a / f + cc.cx - 0.5, cc.fy * b / f + cc.cy - 0.5
                warped = np.stack(
                    [
                        map_coordinates(ch, [r, u], order=1, cval=-1)
                        for ch in v.rgb.numpy().transpose(2, 0, 1)
                    ],
                    axis=-1,
                )
                error = np.abs(warped - ref.rgb.numpy()).mean(-1)
                error[d <= 0] = 1
                scores.append(uniform_filter(error, 5))
            scores = np.sort(np.stack(scores), axis=0)
            cost = scores[: min(2, len(others))].mean(0)
            z[cost < best] = plane
            best = np.minimum(best, cost)
        z[best > 0.18] = 0
        z[np.max(np.abs(ref.rgb.numpy() - bg), axis=-1) < 0.025] = 0
        ref.depth = z.astype(np.float32)
        result.append(ref)
    return result


def _voxels(points, colors, n):
    # Sort once per resolution, then take one weighted mean per voxel.
    lo = points.min(0)
    step = max(float(np.ptp(points, axis=0).max()) / np.sqrt(n) * 1.55, 1.0e-7)
    for _ in range(5):
        q = np.floor((points - lo) / step).astype("int64")
        edge = int(q.max()) + 1
        idx = q[:, 0] + edge * (q[:, 1] + q[:, 2] * edge)
        keys, back, weight = np.unique(idx, return_inverse=True, return_counts=True)
        if n <= len(keys) < n * 1.28:
            break
        step *= np.clip((len(keys) / (n * 1.12)) ** 0.45, 0.5, 2.0)

    def reduce(values):
        return np.stack([np.bincount(back, weights=a) / weight for a in values.T], axis=1)

    return reduce(points), reduce(colors), weight


def from_points(xyz, rgb, degree=1, width=0.49, opacity=0.69):
    """Estimate an oriented local ellipsoid from neighbours."""
    xyz = np.asarray(xyz, np.float64)
    if len(xyz) < 8:
        raise ValueError("Need at least eight points")
    ds, idx = cKDTree(xyz).query(xyz, k=min(12, len(xyz)), workers=2)
    patch = xyz[idx] - xyz[:, None]
    vals, axes = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
    # First two columns span the best-fit tangent plane.
    axes = axes[:, :, [2, 1, 0]]
    axes[:, :, 2] = np.cross(axes[:, :, 0], axes[:, :, 1])
    q = np.roll(Rotation.from_matrix(axes).as_quat(), 1, axis=1)
    d = np.mean(ds[:, 1:4], axis=1)
    m = max(np.median(d), 1e-6)
    s = np.clip(d, 0.45 * m, 2.25 * m) * width
    radii = s[:, None] * np.stack(
        [
            np.full_like(s, 1.07),
            np.full_like(s, 0.91),
            np.clip(
                np.sqrt(np.maximum(vals[:, 0], 0) / np.maximum(vals[:, 1], 1e-14)) + 0.2, 0.38, 0.91
            ),
        ],
        1,
    )
    return Cloud.rgb(xyz, radii, rgb, opacity, q, degree)


def initialize(views, bg, n, degree=1, seed=37, bounds=None, width=0.49):
    """Only pass the training split. Depth maps can be sparse."""
    if n < 16:
        raise ValueError("Request at least 16 marks")
    rng = np.random.default_rng(seed)
    usable = [v for v in views if v.depth is not None]
    if not usable:
        if bounds is None:
            raise ValueError("Supply depth, a seed PLY, or a calibrated depth_range")
        usable = sweep(views, bounds, bg)
    points, colors = [], []
    for v in usable:
        z, c = v.depth, v.cam
        keep = (z > c.near) & (z < c.far) & np.isfinite(z)
        if v.weight is not None:
            keep &= v.weight.numpy()[..., 0] > 0.4
        y, x = np.where(keep)
        limit = max(2048, min(1_500_000, 16 * n) // len(usable))
        if len(x) > limit:
            take = rng.choice(len(x), limit, replace=False)
            x, y = x[take], y[take]
        points.append(c.unproject(np.column_stack([x + 0.5, y + 0.5]), z[y, x]))
        colors.append(v.rgb.numpy()[y, x])
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    if len(xyz) < 16:
        raise ValueError("Insufficient unmasked depth values")
    if len(xyz) > n:
        xyz, rgb, votes = _voxels(xyz, rgb, n)
        if len(xyz) > n:
            p = votes.astype(float) ** 0.5
            take = rng.choice(len(xyz), n, replace=False, p=p / p.sum())
            xyz, rgb = xyz[take], rgb[take]
    return from_points(xyz, rgb, degree, width)
