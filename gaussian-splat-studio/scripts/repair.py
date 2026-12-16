"""Fill disocclusions with observed donors. Shared learned weights see no image identities."""

import hashlib
import os
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as nd
import torch

WEIGHTS = Path(__file__).with_name("repair.npz")
NFEATURES = 32


def network(features=NFEATURES):
    if features not in (16, NFEATURES):
        raise ValueError("Unsupported repair model")
    a, b = (24, 12) if features == 16 else (40, 20)
    return torch.nn.Sequential(
        torch.nn.Linear(features, a),
        torch.nn.SiLU(),
        torch.nn.Linear(a, b),
        torch.nn.SiLU(),
        torch.nn.Linear(b, 1),
    )


def weights():
    return Path(os.getenv("GS_REPAIR_MODEL") or WEIGHTS).resolve()


@lru_cache(3)
def _load(path, digest):
    with np.load(path, allow_pickle=False) as data:
        net = network(data["0.weight"].shape[1])
        state = {k: torch.from_numpy(data[k]) for k in net.state_dict()}
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Repair weights must be finite")
    net.load_state_dict(state)
    return net.eval()


def learned(model=None):
    path = Path(model) if model else weights()
    return _load(path, hashlib.sha256(path.read_bytes()).digest())


def donors(visible, hole):
    """Nearest visible boundary and a multiscale estimate, strictly excluding hidden pixels."""
    dist, (v, u) = nd.distance_transform_edt(hole, return_indices=True)
    y, x = np.where(hole)
    nearest = visible[v[y, x], u[y, x]]
    near = dist[y, x].astype("f")
    blend = nearest.copy()
    data = np.concatenate([visible, (~hole)[..., None]], axis=2).astype("f")
    size = 2
    while size <= max(4, near.max() * 4):
        kernel = 2 * size + 1
        use = (near <= size) & (near > size * 0.5 if size > 2 else near > 0)
        if use.any():
            sm = nd.uniform_filter(data, (kernel, kernel, 1), mode="constant")[y[use], x[use]]
            blend[use] = sm[:, :-1] / np.maximum(1e-6, sm[:, -1:])
        size *= 2
    return y, x, near, nearest, blend


def samples(visible, hole, y, x, near, nearest, blend, features=NFEATURES):
    """Directional samples plus two fallbacks. Features are symmetric under mirroring."""
    n = len(x)
    h, w = hole.shape
    dirs = np.array([[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]], int)
    if features == NFEATURES:
        # Bisect each sector. Sample the nearest lattice site at every step,
        # avoiding jumps across single-pixel boundaries.
        dirs = np.stack([dirs, dirs + np.roll(dirs, -1, axis=0)], axis=1).reshape(-1, 2)
    count = len(dirs)
    half = count // 2
    dy, dx = dirs.T
    den = np.abs(dirs).max(axis=1)
    d = np.ones((n, count), np.int32)
    valid = np.zeros_like(d, bool)
    yy = np.broadcast_to(y[:, None], d.shape).copy()
    xx = np.broadcast_to(x[:, None], d.shape).copy()
    i, j = np.indices(d.shape).reshape(2, -1)
    # Cost is proportional to hidden area. Cap extreme rays well past the local support.
    for step in range(1, min(max(h, w), int(near.max() * 5) + 32, 256) + 1):
        if i.size == 0:
            break
        ys = np.rint(dy * step / den).astype(int)
        xs = np.rint(dx * step / den).astype(int)
        ya, xa = y[i] + ys[j], x[i] + xs[j]
        ok = (ya >= 0) & (ya < h) & (xa >= 0) & (xa < w)
        ya, xa, i, j = ya[ok], xa[ok], i[ok], j[ok]
        found = ~hole[ya, xa]
        a, b = i[found], j[found]
        valid[a, b] = True
        yy[a, b], xx[a, b], d[a, b] = ya[found], xa[found], step
        i, j = i[~found], j[~found]
    c = np.where(valid[..., None], visible[yy, xx], nearest[:, None])
    r = (
        np.hypot(yy - y[:, None], xx - x[:, None])
        if features == NFEATURES
        else d * np.hypot(dy, dx).astype("f")[None, :]
    )
    r = np.where(valid, r, near[:, None] * 10 + 30).astype("f")
    inv = valid.astype("f") / np.maximum(1, r)
    avg = (c * inv[..., None]).sum(1) / np.maximum(inv.sum(1, keepdims=True), 1e-6)
    avg = np.where(valid.any(1, keepdims=True), avg, nearest)
    candidates = np.concatenate([c, nearest[:, None], blend[:, None]], 1)

    def diff(a, b):
        return np.abs(a[..., :3] - b[..., :3]).mean(-1)

    def pad(a, b=0):
        return np.pad(a, ((0, 0), (0, 2)), constant_values=b)

    def across(x):
        return np.broadcast_to(x[:, None], (n, count + 2))

    def edge(s):
        y2, x2 = (yy + s * dy).clip(0, h - 1), (xx + s * dx).clip(0, w - 1)
        return pad(np.where(hole[y2, x2], 1, diff(c, visible[y2, x2])))

    rr = pad(r)
    rr[:, count:] = near[:, None]
    rd = rr / near[:, None]
    opposed = pad(diff(c, np.roll(c, half, axis=1)))
    f = [
        np.log1p(rr) * 0.3,
        np.log1p(rd),
        1 / rd,
        pad(valid),
        pad(np.roll(valid, half, 1)),
        np.log1p(pad(np.roll(r, half, 1)) / near[:, None]),
        opposed * 5,
        diff(candidates, avg[:, None]) * 5,
        diff(candidates, nearest[:, None]) * 5,
        diff(candidates, blend[:, None]) * 5,
        edge(1) * 5,
        edge(3) * 4,
        across(diff(avg, blend)) * 5,
        across(valid.mean(1)),
        across(np.ones(n)) * np.eye(count + 2)[count],
        across(np.ones(n)) * np.eye(count + 2)[count + 1],
    ]
    if features == NFEATURES:
        # Score the continuity of an edge along a ray and across the hole. Only
        # observed pixels can contribute, even when an arm crosses another gap.
        def along(d):
            a, b = (yy + d * dy).clip(0, h - 1), (xx + d * dx).clip(0, w - 1)
            return np.where(hole[a, b, None], c, visible[a, b])

        def side(sign):
            a = (yy + sign * dx).clip(0, h - 1)
            b = (xx - sign * dy).clip(0, w - 1)
            return np.where(hole[a, b, None], c, visible[a, b])

        def opposite(value):
            return np.roll(value, half, axis=1)

        def transverse(step):
            other = np.roll(c, step, axis=1)
            return np.where(np.roll(valid, step, axis=1), diff(c, other), 1)

        cc, far = along(1), along(4)
        lateral = diff(side(1), side(-1))
        mid = (cc + opposite(cc)) * 0.5
        scale = r / (r + opposite(r))
        interp = c + (opposite(c) - c) * scale[..., None]
        consensus = diff(c, blend[:, None])
        left, right = transverse(-1), transverse(1)
        f += [
            pad(scale),
            pad(lateral * 6),
            pad(opposite(lateral) * 6),
            pad(opposite(diff(c, cc)) * 6),
            pad(diff(cc, far) * 5),
            pad(diff(cc, opposite(cc)) * 5),
            pad(diff(far, opposite(far)) * 4),
            pad(diff(interp, mid) * 5),
            pad(diff(interp, blend[:, None]) * 7),
            pad(np.minimum(left, right) * 4),
            pad(np.maximum(left, right) * 3),
            pad(np.minimum(transverse(-2), transverse(2)) * 5),
            pad(opposite(consensus) * 5),
            across(np.log1p(near) * 0.5),
            pad(np.minimum(transverse(-4), transverse(4)) * 5),
            pad(diff(interp, avg[:, None]) * 7),
        ]
    return np.stack(f, 2).astype("f"), candidates.astype("f"), pad(valid, True)


@torch.no_grad()
def restore(surface, hole, *, mode="learned", model=None):
    """Input H x W x C. The first three channels are RGB. Additional maps share the blend."""
    if mode not in ("learned", "mean", "nearest"):
        raise ValueError("Use learned, mean or nearest repair")
    if not hole.any():
        return surface.copy()
    if hole.all():
        raise ValueError("No background pixels remain for repair")
    out = surface.copy()
    observed = np.where(hole[..., None], 0.0, surface).astype("f")
    y, x, near, nearest, blend = donors(observed, hole)
    if mode != "learned":
        out[y, x] = blend if mode == "mean" else nearest
    else:
        net = learned(model)
        for start in range(0, len(y), 16384):
            s = slice(start, start + 16384)
            f, c, valid = samples(
                observed, hole, y[s], x[s], near[s], nearest[s], blend[s], net[0].in_features
            )
            logits = (
                net(torch.from_numpy(f)).squeeze(-1).masked_fill(~torch.from_numpy(valid), -1e5)
            )
            weights = logits.softmax(-1).numpy()
            out[y[s], x[s]] = (weights[..., None] * c).sum(1)
    return out
