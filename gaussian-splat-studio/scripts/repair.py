"""Fill disocclusions with observed donors. Shared learned weights see no image identities."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as nd
import torch

WEIGHTS = Path(__file__).with_name("repair.npz")
NFEATURES = 16


def network():
    return torch.nn.Sequential(
        torch.nn.Linear(NFEATURES, 24),
        torch.nn.SiLU(),
        torch.nn.Linear(24, 12),
        torch.nn.SiLU(),
        torch.nn.Linear(12, 1),
    )


@lru_cache(1)
def learned():
    net = network()
    with np.load(WEIGHTS, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
    return net.eval()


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


def samples(visible, hole, y, x, near, nearest, blend):
    """Eight directional samples plus two fallbacks. Features are symmetric under mirroring."""
    n = len(x)
    h, w = hole.shape
    dirs = np.array([[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]], int)
    dy, dx = dirs.T
    stride = np.hypot(dy, dx).astype("f")
    d = np.ones((n, 8), np.int32)
    valid = np.zeros_like(d, bool)
    yy = np.broadcast_to(y[:, None], d.shape).copy()
    xx = np.broadcast_to(x[:, None], d.shape).copy()
    i, j = np.indices(d.shape).reshape(2, -1)
    # Cost is proportional to hidden area. Cap extreme rays well past the local support.
    for step in range(1, min(max(h, w), int(near.max() * 5) + 32, 256) + 1):
        if i.size == 0:
            break
        ya, xa = y[i] + dy[j] * step, x[i] + dx[j] * step
        ok = (ya >= 0) & (ya < h) & (xa >= 0) & (xa < w)
        ya, xa, i, j = ya[ok], xa[ok], i[ok], j[ok]
        found = ~hole[ya, xa]
        a, b = i[found], j[found]
        valid[a, b] = True
        yy[a, b], xx[a, b], d[a, b] = ya[found], xa[found], step
        i, j = i[~found], j[~found]
    c = np.where(valid[..., None], visible[yy, xx], nearest[:, None])
    r = d * stride[None, :]
    r = np.where(valid, r, near[:, None] * 10 + 30).astype("f")
    inv = valid.astype("f") / np.maximum(1, r)
    avg = (c * inv[..., None]).sum(1) / np.maximum(inv.sum(1, keepdims=True), 1e-6)
    avg = np.where(valid.any(1, keepdims=True), avg, nearest)
    candidates = np.concatenate([c, nearest[:, None], blend[:, None]], 1)

    def diff(a, b):
        return np.abs(a[..., :3] - b[..., :3]).mean(-1)

    def pad(a, b=0):
        return np.pad(a, ((0, 0), (0, 2)), constant_values=b)

    def all10(x):
        return np.broadcast_to(x[:, None], (n, 10))

    def edge(s):
        y2, x2 = (yy + s * dy).clip(0, h - 1), (xx + s * dx).clip(0, w - 1)
        return pad(np.where(hole[y2, x2], 1, diff(c, visible[y2, x2])))

    rr = pad(r)
    rr[:, 8:] = near[:, None]
    rd = rr / near[:, None]
    opposed = pad(diff(c, np.roll(c, 4, axis=1)))
    f = [
        np.log1p(rr) * 0.3,
        np.log1p(rd),
        1 / rd,
        pad(valid),
        pad(np.roll(valid, 4, 1)),
        np.log1p(pad(np.roll(r, 4, 1)) / near[:, None]),
        opposed * 5,
        diff(candidates, avg[:, None]) * 5,
        diff(candidates, nearest[:, None]) * 5,
        diff(candidates, blend[:, None]) * 5,
        edge(1) * 5,
        edge(3) * 4,
        all10(diff(avg, blend)) * 5,
        all10(valid.mean(1)),
        all10(np.ones(n)) * np.eye(10)[8],
        all10(np.ones(n)) * np.eye(10)[9],
    ]
    return np.stack(f, 2).astype("f"), candidates.astype("f"), pad(valid, True)


@torch.no_grad()
def restore(surface, hole, *, mode="learned"):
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
        net = learned()
        for start in range(0, len(y), 16384):
            s = slice(start, start + 16384)
            f, c, valid = samples(observed, hole, y[s], x[s], near[s], nearest[s], blend[s])
            logits = (
                net(torch.from_numpy(f)).squeeze(-1).masked_fill(~torch.from_numpy(valid), -1e5)
            )
            weights = logits.softmax(-1).numpy()
            out[y[s], x[s]] = (weights[..., None] * c).sum(1)
    return out
