"""An explicitly bounded, single-view prior. Hidden surfaces are unknown."""

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, minimum_filter, gaussian_filter
from scipy.spatial.transform import Rotation
import torch
from splats import Camera, Cloud, save_image
from data import View


def relative_depth(image, source):
    """Larger values mean nearer. Never execute remote model code."""
    if source is None:
        raise ValueError(
            "Pass a near-bright map, a local Depth Anything V2 Small folder, "
            "or 'download' for the pinned public model"
        )
    if source == "download" or Path(source).is_dir():
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        from depth_model import download
        from runtime import native

        path = str(download() if source == "download" else native(source))
        opts = dict(local_files_only=True, trust_remote_code=False, token=False)
        proc = AutoImageProcessor.from_pretrained(path, use_fast=False, **opts)
        model = (
            AutoModelForDepthEstimation.from_pretrained(path, use_safetensors=True, **opts)
            .to("cpu")
            .eval()
        )
        with torch.inference_mode():
            inputs = proc(images=image, return_tensors="pt").to("cpu")
            x = model(**inputs).predicted_depth[0].cpu().numpy()
    elif Path(source).suffix.lower() == ".npy":
        x = np.load(source, allow_pickle=False).astype("f")
    else:
        with Image.open(source) as img:
            x = np.asarray(img.convert("F"), np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Need a finite H x W depth map")
    if abs((x.shape[1] / x.shape[0]) / (image.width / image.height) - 1) > 0.06:
        raise ValueError("Depth aspect ratio differs from the photograph")
    x = np.asarray(Image.fromarray(x).resize(image.size, Image.Resampling.BILINEAR), np.float32)
    lo, hi = np.percentile(x, [1, 99])
    if hi - lo < 1e-8:
        raise ValueError("No useful depth variation")
    return np.clip((x - lo) / (hi - lo), 0, 1).astype("f")


def source_camera(w, h, yaw=0.0, pitch=0.0):
    # A guessed, moderate focal length. Keep the centre of rotation at z=0.
    a, b = np.deg2rad([yaw, pitch])
    eye = 3 * np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    fov = np.rad2deg(2 * np.arctan(0.5 * h / (1.5 * max(w, h))))
    return Camera.look_at(eye, [0, 0, 0], [0, 1, 0], w, h, fov=fov)


def reproject(world, rgb, cam):
    """Forward splat only measured samples. Reject farther points at collisions."""
    m = np.array(cam.world_to_camera)
    x, y, z = (world.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).T
    u = x * cam.fx / z + cam.cx - 0.5
    v = y * cam.fy / z + cam.cy - 0.5
    size = cam.width * cam.height
    near = np.full(size, np.inf)
    passes = []
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        i = np.floor(u).astype(int) + dx
        j = np.floor(v).astype(int) + dy
        ok = (i >= 0) & (j >= 0) & (i < cam.width) & (j < cam.height) & (z > cam.near)
        index = (j * cam.width + i)[ok]
        np.minimum.at(near, index, z[ok])
        passes.append((ok, index, ((1 - np.abs(i - u)) * (1 - np.abs(j - v)))[ok]))
    total = np.zeros((size, 3))
    w = np.zeros(size)
    for ok, index, contribution in passes:
        contribution *= z[ok] - near[index] < 0.019
        np.add.at(w, index, contribution)
        np.add.at(total, index, rgb.reshape(-1, 3)[ok] * contribution[:, None])
    infer = total / np.maximum(1e-12, w[:, None])
    confidence = np.clip((w.reshape(cam.height, cam.width) - 0.27) / 0.55, 0, 1)
    return (
        torch.from_numpy(infer.reshape(cam.height, cam.width, 3).astype("f")),
        torch.from_numpy(confidence.astype("f"))[..., None],
    )


def _local_axis(x, axis):
    # Prefer the neighbour on the same side of a depth jump.
    a = x - np.roll(x, 1, axis)
    b = np.roll(x, -1, axis) - x
    return np.where(np.abs(a) < np.abs(b), a, b)


def _seed(world, z, rgb, n, rng, cam, *, return_pixels=False):
    # A stratified sample and local foreshortening-aware tangent frames.
    h, w = z.shape
    step = max(1.0, np.sqrt(w * h / n))
    nx, ny = max(1, int(w / step)), max(1, int(h / step))
    v, u = np.indices((ny, nx))
    y = ((v + 0.5 + 0.51 * (rng.random(v.shape) - 0.5)) * h / ny).astype(int).ravel()
    x = ((u + 0.5 + 0.51 * (rng.random(u.shape) - 0.5)) * w / nx).astype(int).ravel()
    zz = z[y, x]
    a = np.stack([(x + 0.5 - cam.cx) / cam.fx, -(y + 0.5 - cam.cy) / cam.fy, -np.ones_like(x)], 1)
    factor = zz[:, None] / cam.fx

    def tangent(axis, unit):
        slope = _local_axis(z, axis)[y, x, None] / factor
        return unit + np.clip(slope, -1.2, 1.2) * a

    e, f = tangent(1, [1, 0, 0]), tangent(0, [0, -1, 0])
    normal = np.cross(e, f)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1.0e-8)
    B = np.stack([e, f, 0.26 * normal], 2)
    R, S, _ = np.linalg.svd(B)
    R[:, :, 2] *= np.where(np.linalg.det(R) < 0, -1.0, 1.0)[:, None]
    q = np.roll(Rotation.from_matrix(R).as_quat(), 1, axis=1)
    cloud = Cloud.rgb(world[y, x], S * factor * step * 0.68, rgb[y, x], 0.83, q, 0)
    return (cloud, (y * w + x).astype("i")) if return_pixels else cloud


def backing(cam, z, rgb, reach, step):
    """Sparse, low-opacity donors behind discontinuities, never used as labels."""
    threshold = 0.065
    edge = (z - minimum_filter(z, 5)) > threshold
    if not edge.any():
        return None
    r, (j, i) = distance_transform_edt(~edge, return_indices=True)
    donor = z[j, i]
    keep = (r > 0) & (r <= reach) & (donor - z > threshold)
    y, x = np.where(keep[::step, ::step])
    x, y = x * step, y * step
    if not len(x):
        return None
    d = donor[y, x] + 0.015
    points = cam.unproject(np.stack([x + 0.5, y + 0.5], 1), d)
    colour = gaussian_filter(rgb, (0.7, 0.7, 0))[j[y, x], i[y, x]]
    radii = d[:, None] / cam.fx * step * np.array([1.06, 1.06, 0.44])
    return Cloud.rgb(points, radii, colour, 0.42, degree=0)


@torch.no_grad()
def join(a, b):
    if b is None:
        return a
    return Cloud(**{key: torch.cat([getattr(a, key), getattr(b, key)]) for key in Cloud.names})


def single_view(source, depth, out, n=24000, size=448, seed=37, relief=0.72, angle=4.0, fill=True):
    if not 48 <= size <= 1080 or not 0 < relief <= 1.5 or not 0 < angle <= 10 or n < 64:
        raise ValueError("Use size 48–1080, relief (0,1.5], angle (0,10] and at least 64 samples")
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    w, h = image.size
    if min(w, h) < 24:
        raise ValueError("Use an image at least 24 pixels on its short side")
    d = relative_depth(image, depth)
    rgb = np.asarray(image, np.float32) / 255
    z = 3.0 + (0.5 - d) * relief
    bg = np.median(np.vstack([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0).tolist()
    save_image(dest / "depth.png", np.repeat(d[..., None], 3, axis=2))
    save_image(dest / "source.png", rgb)
    front = source_camera(w, h)
    y, x = np.indices((h, w))
    world = front.unproject(np.stack([x + 0.5, y + 0.5], 2), z)
    samples, addresses = _seed(
        world, z, rgb, n, np.random.default_rng(seed), front, return_pixels=True
    )
    np.save(dest / "seed-pixels.npy", addresses)
    support = backing(front, z, rgb, round(2 + angle * max(w, h) / 145), 2) if fill else None
    anchor = View(front, torch.from_numpy(rgb), None, None, "source.png")
    views = [anchor, anchor, anchor]
    coverage = []
    for j, sign in enumerate([-1, 1]):
        cam = source_camera(w, h, sign * angle, sign * angle * 0.21)
        proxy, mask = reproject(world, rgb, cam)
        views.append(View(cam, proxy, None, mask, "proxy%d.png" % j, 0.18))
        coverage.append(float((mask > 0.4).float().mean()))
        save_image(dest / ("proxy%d.png" % j), proxy)
        save_image(dest / ("confidence%d.png" % j), mask.expand(-1, -1, 3))
    report = dict(
        observed=1,
        inferred=2,
        proxy_quality=0.18,
        coverage=coverage,
        angle=angle,
        relief=relief,
        front_count=len(samples),
        backing_count=0 if support is None else len(support),
        note="Depth scale and focal length are guesses. Edge donors are visual padding.",
    )
    (dest / "prior.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return samples, support, views, bg
