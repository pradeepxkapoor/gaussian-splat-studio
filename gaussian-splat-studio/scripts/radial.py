"""Recover long components and fine edges on a sparse, approximately symmetric spinning part."""

import numpy as np
from scipy import ndimage as nd


def refine(raw, moving, center, parts, rgb):
    """Use independent masks only for long components with opposed geometric support."""
    y, x = np.where(moving)
    origin = center - 0.5
    r = np.hypot(x - origin[0], y - origin[1])
    scale = r.max()
    if scale < 24 or len(x) < 120:
        return moving, {}
    height, width = raw.shape
    py = np.rint(2 * origin[1] - y).astype(int)
    px = np.rint(2 * origin[0] - x).astype(int)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    opposed = np.zeros_like(moving)
    opposed[py[inside], px[inside]] = True
    support = nd.binary_dilation(opposed, iterations=max(2, round(scale * 0.045)))
    out = moving.copy()
    joined = 0
    for part in parts:
        sy, sx = np.where(part)
        if not 0.018 * len(x) < len(sx) < 0.32 * len(x) or not np.mean(moving[sy, sx]) > 0.26:
            continue
        if np.mean(support[sy, sx]) < 0.69:
            continue
        a, b = np.linalg.eigh(np.cov(np.stack([sx, sy])))
        mid = np.array([sx.mean(), sy.mean()]) - origin
        if (
            a[1] < 7.5 * max(a[0], 1.0)
            or abs(mid @ b[:, 0]) > 0.15 * scale
            or not 0.32 * scale < np.linalg.norm(mid) < scale
        ):
            continue
        if np.quantile(np.hypot(sx - origin[0], sy - origin[1]), 0.99) > 1.09 * scale:
            continue
        out |= part
        joined += 1
    # Only bridge enclosed gaps smaller than a local cross section. The larger
    # openings between spokes must remain transparent, even inside the convex hull.
    filled = nd.binary_fill_holes(out)
    ids, count = nd.label(filled & ~out)
    if count:
        areas = np.bincount(ids.ravel())
        out |= (areas[ids] <= max(3, (scale * 0.048) ** 2)) & (ids > 0)
    base = out.copy()
    change = matte(out, rgb, scale)
    if change is not None:
        out = change
    if joined >= 2:
        y, x = np.where(out)
        iy = np.rint(2 * origin[1] - y).astype(int)
        ix = np.rint(2 * origin[0] - x).astype(int)
        valid = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
        mirror = np.zeros_like(out)
        mirror[iy[valid], ix[valid]] = True
        # A near-hub bracket often hides among the spokes. Trim broad asymmetries
        # while allowing progressively more perspective error near the tips.
        dist = nd.distance_transform_edt(~mirror)[y, x]
        r = np.hypot(x - origin[0], y - origin[1]) / scale
        bad = (dist > np.maximum(2.25, (0.011 + 0.030 * r**2) * scale)) & (r < 0.70)
        bad |= dist > np.maximum(3.0, scale * 0.075)
        candidate = out.copy()
        candidate[y[bad], x[bad]] = False
        if candidate.sum() > 0.82 * out.sum():
            out = candidate
    if not 0.70 * moving.sum() <= out.sum() <= 1.36 * moving.sum():
        return moving, {}
    return out, dict(
        radial_parts=joined,
        edge_added=int((out & ~base).sum()),
        edge_removed=int((base & ~out).sum()),
    )


def matte(mask, rgb, radius):
    """When a smooth, shared backdrop is visible through a spoke, keep it stationary."""
    y, x = np.where(mask)
    pad = max(8, round(radius * 0.16))
    sy = slice(max(0, y.min() - pad), y.max() + pad + 1)
    sx = slice(max(0, x.min() - pad), x.max() + pad + 1)
    m = mask[sy, sx]
    img = rgb[sy, sx]
    dist = nd.distance_transform_edt(~m)
    ring = (dist > max(radius * 0.047, 3)) & (dist < max(radius * 0.11, 6))
    if ring.sum() < 100:
        return None
    values = img[ring]
    code = (values * 24).astype(int).clip(0, 23)
    keys = code @ np.array([1, 24, 24 * 24])
    bucket = np.bincount(keys)
    if bucket.max() < len(values) * 0.18:
        return None
    guess = np.median(values[keys == bucket.argmax()], axis=0)
    good = np.max(abs(values - guess), axis=1) < 0.043
    if good.mean() < 0.39:
        return None
    center = np.median(values[good], axis=0)
    delta = np.max(abs(img - center), axis=2)
    tolerance = min(0.044, max(0.018, np.quantile(delta[ring][good], 0.93) * 1.15))
    flat = delta < tolerance
    bg = nd.binary_propagation(ring & flat, mask=delta < tolerance * 1.4)
    if bg[m].mean() > 0.43 or bg[ring].mean() < 0.34:
        return None
    gap = nd.distance_transform_edt(~bg)
    # Do not grow into the supporting object. Growth needs background on its far side.
    step = max(2.0, radius * 0.032)
    outer = (dist > 0) & (dist <= step) & (delta > 1.15 * tolerance) & (gap <= step)
    eligible = nd.uniform_filter((bg & ~m).astype("f"), size=max(5, round(2 * step))) > 0.19
    refined = (m & ~(bg & (delta < tolerance))) | (outer & eligible)
    structure = np.ones((3, 3), bool)
    label, num = nd.label(refined, structure)
    if num > 0:
        masses = np.bincount(label.ravel())
        refined &= masses[label] >= max(4, 0.04 * radius)
    dst = mask.copy()
    dst[sy, sx] = refined
    return dst
