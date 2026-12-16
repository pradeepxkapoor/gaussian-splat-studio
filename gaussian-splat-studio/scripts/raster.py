"""Fast forward rendering for directly animated, RGB Gaussian arrays.

Use splats.render for differentiable fitting and spherical harmonics.
"""

from functools import lru_cache

import numpy as np
from numba import njit, prange

from tiles import CACHE, TILE, _draw, _tiles


@njit(cache=CACHE, parallel=True)
def _project(xyz, B, rgb, opacity, matrix, fx, fy, cx, cy, near, far, perspective, blur):
    n = len(xyz)
    # Keep depth and colour in a separate format only during projection.
    z = np.empty(n, np.float32)
    out = np.empty((n, 9), np.float32)
    for i in prange(n):
        x, y, d = xyz[i, 0], xyz[i, 1], xyz[i, 2]
        u = x * matrix[0, 0] + y * matrix[0, 1] + d * matrix[0, 2] + matrix[0, 3]
        v = x * matrix[1, 0] + y * matrix[1, 1] + d * matrix[1, 2] + matrix[1, 3]
        depth = x * matrix[2, 0] + y * matrix[2, 1] + d * matrix[2, 2] + matrix[2, 3]
        z[i] = depth
        valid = near < depth < far
        inv = np.float32(1) / depth if valid and perspective else np.float32(1)
        u, v = u * inv, v * inv
        xx = yy = xy = np.float32(0)
        for j in range(3):
            a, b, c = B[i, 0, j], B[i, 1, j], B[i, 2, j]
            du = a * matrix[0, 0] + b * matrix[0, 1] + c * matrix[0, 2]
            dv = a * matrix[1, 0] + b * matrix[1, 1] + c * matrix[1, 2]
            if perspective:
                dz = a * matrix[2, 0] + b * matrix[2, 1] + c * matrix[2, 2]
                du -= u * dz
                dv -= v * dz
            du *= fx * inv
            dv *= fy * inv
            xx += du * du
            xy += du * dv
            yy += dv * dv
        xx += blur
        yy += blur
        det = max(np.float32(1e-14), xx * yy - xy * xy)
        out[i, 0] = fx * u + cx
        out[i, 1] = fy * v + cy
        out[i, 2] = yy / det
        out[i, 3] = -xy / det
        out[i, 4] = xx / det
        out[i, 5] = opacity[i] if valid else np.float32(0)
        for k in range(3):
            out[i, k + 6] = rgb[i, k]
    return out, z


@njit(cache=CACHE)
def _order(positive_depth):
    """Stable, linear-time LSD radix sort for finite, nonnegative float32 depth."""
    values = positive_depth.view(np.uint32)
    idx = np.arange(len(values), dtype=np.int32)
    tmp = np.empty_like(idx)
    for shift in (0, 11, 22):
        start = np.zeros(2048, np.int32)
        for i in idx:
            start[(values[i] >> shift) & 2047] += 1
        total = 0
        for i in range(len(start)):
            count = start[i]
            start[i] = total
            total += count
        for i in idx:
            pos = (values[i] >> shift) & 2047
            tmp[start[pos]] = i
            start[pos] += 1
        idx, tmp = tmp, idx
    return idx


def buffers(arrays):
    """Check shapes, domains and finiteness before calling any compiled kernel."""
    xyz, B, rgb, opacity = (np.ascontiguousarray(a, dtype=np.float32) for a in arrays)
    n = len(xyz)
    if (
        not n
        or xyz.shape != (n, 3)
        or B.shape != (n, 3, 3)
        or rgb.shape != (n, 3)
        or opacity.shape not in ((n,), (n, 1))
    ):
        raise ValueError("Expected nonempty N×3 centers, N×3×3 factors, N×3 RGB and N opacities")
    if not all(np.isfinite(a).all() for a in (xyz, B, rgb, opacity)):
        raise ValueError("A frame contains infinite or NaN values")
    if opacity.min() < 0 or opacity.max() > 1:
        raise ValueError("Use opacity in [0, 1], not logits")
    return xyz, B, rgb, opacity.reshape(n)


def project(arrays, cam, blur):
    if not np.isfinite(blur) or blur < 0:
        raise ValueError("Expected finite nonnegative pixel variance")
    args = map(np.float32, (cam.fx, cam.fy, cam.cx, cam.cy, cam.near, cam.far))
    packed, z = _project(
        *buffers(arrays),
        np.asarray(cam.world_to_camera, "f"),
        *args,
        cam.projection == "perspective",
        np.float32(blur),
    )
    if not (np.isfinite(packed).all() and np.isfinite(z).all()):
        raise ValueError("Nonfinite projection. Check scale and depth.")
    return packed, z


def draw(arrays, camera, bg=(0, 0, 0), *, blur=0.3, device="cpu"):
    bg = np.asarray(bg, dtype="f")
    if bg.shape != (3,) or not np.isfinite(bg).all():
        raise ValueError("Expected a finite RGB background")
    p, z = project(arrays, camera, blur)
    return composite(p, z, camera.width, camera.height, bg, device)


def composite(p, z, w, h, bg, device="cpu"):
    cutoff, stop = 1 / 255, 1e-4
    # Behind-camera splats have zero opacity and never enter the bins.
    order = _order(np.maximum(z, np.float32(0)))
    boxes, offsets, ids = _tiles(p, order, w, h, cutoff)
    if device == "cpu":
        return _draw(p, boxes, offsets, ids, w, h, bg, cutoff, stop)
    return accelerator(device).draw(p, offsets, ids, w, h, bg, cutoff, stop)


@lru_cache(2)
def accelerator(device="gpu"):
    from accelerator import Compositor

    return Compositor(device, TILE)
