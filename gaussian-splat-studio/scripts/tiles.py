"""CPU tile rasterizer and its piecewise analytic adjoint.

Input columns: centre x,y, inverse covariance xx,xy,yy, peak alpha, RGB.
The camera and the 3D parameters live in splats.py. Each tile owns its
pixels. In reverse mode it writes one contribution per (tile, splat) pair.
"""

import math
import os
import numpy as np
import torch
from numba import njit, prange

# An unconfigured library import should never write into the installed skill.
CACHE = bool(os.environ.get("NUMBA_CACHE_DIR"))
TILE = 16
MAX_PAIRS = 12_000_000


@njit(cache=CACHE)
def _tiles(p, order, w, h, cutoff):
    nx, ny = (w + TILE - 1) // TILE, (h + TILE - 1) // TILE
    n = len(p)
    boxes = np.zeros((n, 4), np.int32)
    offsets = np.zeros(nx * ny + 1, np.int64)
    for j in range(len(order)):
        i = order[j]
        a, b, c, alpha = p[i, 2], p[i, 3], p[i, 4], p[i, 5]
        det = a * c - b * b
        if alpha <= cutoff or det <= 0.0 or a <= 0.0 or c <= 0.0:
            continue
        # Exact axis-aligned bound of the ellipse at the cutoff.
        r2 = 2 * math.log(alpha / cutoff) / det
        rx, ry = math.sqrt(c * r2), math.sqrt(a * r2)
        u, v = p[i, 0] - 0.5, p[i, 1] - 0.5
        x0, y0 = max(0, math.floor(u - rx)), max(0, math.floor(v - ry))
        x1, y1 = min(w, math.ceil(u + rx) + 1), min(h, math.ceil(v + ry) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3] = x0, y0, x1, y1
        for y in range(y0 // TILE, (y1 - 1) // TILE + 1):
            for x in range(x0 // TILE, (x1 - 1) // TILE + 1):
                offsets[1 + y * nx + x] += 1
    for i in range(1, len(offsets)):
        offsets[i] += offsets[i - 1]
    if offsets[-1] > MAX_PAIRS:
        raise MemoryError("Too many tile references. Check units, camera and near clip.")
    ids = np.empty(offsets[-1], np.int32)
    cursor = offsets[:-1].copy()
    # Stable near-to-far order is inherited in every tile.
    for j in range(len(order)):
        i = order[j]
        x0, y0, x1, y1 = boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3]
        if x1 == 0:
            continue
        for y in range(y0 // TILE, (y1 - 1) // TILE + 1):
            for x in range(x0 // TILE, (x1 - 1) // TILE + 1):
                t = y * nx + x
                ids[cursor[t]] = i
                cursor[t] += 1
    return boxes, offsets, ids


@njit(cache=CACHE, parallel=True)
def _draw(p, boxes, offsets, ids, w, h, bg, cutoff, stop):
    nx = (w + TILE - 1) // TILE
    img = np.zeros((h, w, 3), p.dtype)
    trans = np.ones((h, w), p.dtype)
    for t in prange(len(offsets) - 1):
        x0, y0 = (np.int64(t) % nx) * TILE, (np.int64(t) // nx) * TILE
        for j in range(offsets[t], offsets[t + 1]):
            i = ids[j]
            u, v, a, b, c, opacity = p[i, 0], p[i, 1], p[i, 2], p[i, 3], p[i, 4], p[i, 5]
            lo, hi = max(x0, boxes[i, 0]), min(x0 + TILE, boxes[i, 2])
            for y in range(max(y0, boxes[i, 1]), min(y0 + TILE, boxes[i, 3])):
                dy = y + 0.5 - v
                t0, t1 = 0.5 * c * dy * dy, b * dy
                for x in range(lo, hi):
                    T = trans[y, x]
                    if T < stop:
                        continue
                    dx = x + 0.5 - u
                    power = t0 + dx * (t1 + 0.5 * a * dx)
                    alpha = min(0.99, opacity * math.exp(-power))
                    if alpha < cutoff:
                        continue
                    weight = T * alpha
                    img[y, x, 0] += weight * p[i, 6]
                    img[y, x, 1] += weight * p[i, 7]
                    img[y, x, 2] += weight * p[i, 8]
                    trans[y, x] = T * (1 - alpha)
        for y in range(y0, min(y0 + TILE, h)):
            for x in range(x0, min(x0 + TILE, w)):
                for k in range(3):
                    img[y, x, k] += trans[y, x] * bg[k]
    return img


@njit(cache=CACHE, parallel=True)
def _reverse(p, boxes, offsets, ids, img, grad, cutoff, stop):
    h, w, _ = img.shape
    nx = (w + TILE - 1) // TILE
    # Recompute prefix transmittance, retaining no N x H x W tape.
    trans = np.ones((h, w), p.dtype)
    remaining = img.copy()
    part = np.zeros((len(ids), 9), p.dtype)
    for t in prange(len(offsets) - 1):
        x0, y0 = (np.int64(t) % nx) * TILE, (np.int64(t) // nx) * TILE
        for j in range(offsets[t], offsets[t + 1]):
            i = ids[j]
            u, v, a, b, c, o = p[i, 0], p[i, 1], p[i, 2], p[i, 3], p[i, 4], p[i, 5]
            r, g, bl = p[i, 6], p[i, 7], p[i, 8]
            lo, hi = max(x0, boxes[i, 0]), min(x0 + TILE, boxes[i, 2])
            du = dv = da = db = dc = do = dr = dg = dblue = 0.0
            for y in range(max(y0, boxes[i, 1]), min(y0 + TILE, boxes[i, 3])):
                dy = y + 0.5 - v
                t0, t1 = 0.5 * c * dy * dy, b * dy
                for x in range(lo, hi):
                    T = trans[y, x]
                    if T < stop:
                        continue
                    dx = x + 0.5 - u
                    e = math.exp(-(t0 + dx * (t1 + 0.5 * a * dx)))
                    alpha = min(0.99, o * e)
                    if alpha < cutoff:
                        continue
                    weight = T * alpha
                    gr, gg, gb = grad[y, x, 0], grad[y, x, 1], grad[y, x, 2]
                    dr += gr * weight
                    dg += gg * weight
                    dblue += gb * weight
                    if o * e < 0.99:
                        # remaining = T * (alpha * colour + (1-alpha) * behind)
                        s = (
                            gr * (T * r - remaining[y, x, 0])
                            + gg * (T * g - remaining[y, x, 1])
                            + gb * (T * bl - remaining[y, x, 2])
                        ) / (1 - alpha)
                        do += s * e
                        d = s * alpha
                        du += d * (a * dx + b * dy)
                        dv += d * (b * dx + c * dy)
                        da -= 0.5 * d * dx * dx
                        db -= d * dx * dy
                        dc -= 0.5 * d * dy * dy
                    remaining[y, x, 0] -= weight * r
                    remaining[y, x, 1] -= weight * g
                    remaining[y, x, 2] -= weight * bl
                    trans[y, x] = T * (1 - alpha)
            part[j, 0], part[j, 1], part[j, 2] = du, dv, da
            part[j, 3], part[j, 4], part[j, 5] = db, dc, do
            part[j, 6], part[j, 7], part[j, 8] = dr, dg, dblue
    # Deterministic reduction, no scatter races.
    result = np.zeros_like(p)
    for j in range(len(ids)):
        for k in range(9):
            result[ids[j], k] += part[j, k]
    return result


class AlphaOver(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, depth, width, height, background, cutoff, stop):
        if projected.device.type != "cpu" or projected.dtype not in (torch.float32, torch.float64):
            raise ValueError("Use CPU float32 or float64.")
        if not (0 < cutoff < 1 and 0 <= stop < 1):
            raise ValueError("Invalid visibility thresholds")
        bg = np.asarray(background, dtype=np.float64)
        if bg.shape != (3,) or not np.isfinite(bg).all():
            raise ValueError("Expected a finite RGB triple")
        p = projected.detach().contiguous().numpy()
        z = depth.detach().numpy()
        if not np.isfinite(p).all() or not np.isfinite(z).all():
            raise ValueError("Nonfinite projection")
        order = np.argsort(z, kind="stable").astype(np.int32)
        boxes, offsets, ids = _tiles(p, order, width, height, cutoff)
        rgb = _draw(
            p,
            boxes,
            offsets,
            ids,
            width,
            height,
            np.asarray(background, dtype=p.dtype),
            cutoff,
            stop,
        )
        out = torch.from_numpy(rgb)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(projected, out)
            ctx.bins = boxes, offsets, ids, cutoff, stop
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        p, out = ctx.saved_tensors
        boxes, offsets, ids, cutoff, stop = ctx.bins
        g = _reverse(
            p.detach().contiguous().numpy(),
            boxes,
            offsets,
            ids,
            out.detach().numpy(),
            gradient.contiguous().numpy(),
            cutoff,
            stop,
        )
        # Visibility order is piecewise constant. Camera projection, hence
        # the depth dependence of the footprint, lives upstream in PyTorch.
        return torch.from_numpy(g), None, None, None, None, None, None
