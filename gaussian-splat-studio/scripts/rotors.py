"""Recover an approximate 3D bearing and complete occluded disks from rotational support."""

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import ConvexHull
from scipy.signal import fftconvolve
from scipy.optimize import least_squares


def main_component(mask):
    ids, n = nd.label(mask)
    if n == 0:
        raise ValueError("Part vanished at this resolution. Increase preview size.")
    sizes = np.bincount(ids.ravel())
    return ids == np.argmax(sizes[1:]) + 1 if sizes[1:].max() > 0.92 * mask.sum() else mask


def wheel(mask):
    y, x = np.where(mask)
    if len(x) < 35 or min(np.ptp(x), np.ptp(y)) < 7:
        return None
    border = mask & ~nd.binary_erosion(mask)
    yb, xb = np.where(border)
    all_points = np.stack([xb, yb], 1).astype(float)
    pts = all_points[ConvexHull(all_points).vertices]
    if len(pts) < 8:
        return None
    scale = max(np.ptp(x), np.ptp(y))
    start = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
    eigen, vec = np.linalg.eigh(np.cov(np.stack([x, y])))
    a, b = 2 * np.sqrt(eigen[::-1].clip(1))
    theta = np.arctan2(vec[1, -1], vec[0, -1])

    def radial(param, points):
        u, v, ax, ay, t = param
        c, s = np.cos(t), np.sin(t)
        x, y = (points - [u, v]).T
        return np.sqrt(((c * x + s * y) / ax) ** 2 + ((c * y - s * x) / ay) ** 2)

    limits = (
        [*(start - 0.23 * scale), 0.2 * scale, 0.12 * scale, -8],
        [*(start + 0.23 * scale), 0.85 * scale, 0.85 * scale, 8],
    )
    p = np.array([*start, a, b, theta])
    res = least_squares(
        lambda p: radial(p, pts) - 1.0,
        np.clip(p, *limits),
        bounds=limits,
        loss="soft_l1",
        f_scale=0.043,
        max_nfev=45,
    )
    u, v, ax, ay, t = res.x
    score = np.mean(np.abs(radial(res.x, pts) - 1))
    if score > 0.125 or not 0.32 < len(x) / (np.pi * ax * ay) < 1.18:
        return None
    if ay > ax:
        ax, ay, t = ay, ax, t + np.pi / 2
    minor = np.array([-np.sin(t), np.cos(t)])
    return (
        np.array([u, v]),
        minor,
        float(np.clip(ay / ax, 0.42, 1)),
        float(ax),
        float(ay),
        float(score),
    )


def estimate(m, z, opts, children=()):
    m = main_component(m)
    y, x = np.where(m)
    if len(x) < 12:
        raise ValueError("Part too small for a bearing")
    x0, x1 = x.min(), x.max() + 1
    y0, y1 = y.min(), y.max() + 1
    wide = max(x1 - x0, y1 - y0)
    box = np.s_[y0:y1, x0:x1]
    crop = m[box].astype("f")
    corr = fftconvolve(crop, crop)
    fy, fx = np.unravel_index(corr.argmax(), corr.shape)
    symmetry = float(np.clip(corr[fy, fx] / len(x), 0, 1))
    pivot = np.array([fx / 2 + x0, fy / 2 + y0])
    middle = np.array([(x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2])
    if symmetry < 0.28 or np.linalg.norm(pivot - middle) > 0.18 * wide:
        pivot = middle
    if "pivot" in opts:
        pivot = np.array(opts["pivot"]) * m.shape[::-1] - 0.5
    fill = crop.mean()
    opposite = np.zeros_like(m)

    def reverse(p):
        return (
            (2 * p[1] - y).round().astype(int).clip(0, m.shape[0] - 1),
            (2 * p[0] - x).round().astype(int).clip(0, m.shape[1] - 1),
        )

    opposite[reverse(pivot)] = True
    prop = m.copy()
    more = np.zeros_like(m)
    radius = max(1, round(wide * 0.018))
    geometry = wheel(m) if fill >= 0.51 else None
    hint = "direct"
    axis = np.array([0.0, 0.0, 1.0])
    if geometry:
        center, minor, ratio, major_len, minor_len, err = geometry
        if "pivot" not in opts:
            pivot = center
        if np.ptp(z[m]) > 1e-6:
            slope = np.dot(
                (x - pivot[0]) * minor[0] + (y - pivot[1]) * minor[1], z[m] - z[m].mean()
            )
            if slope < 0:
                minor = -minor
        axis = np.array(
            [minor[0] * np.sqrt(1 - ratio**2), -minor[1] * np.sqrt(1 - ratio**2), ratio]
        )
        uy, ux = np.ogrid[: m.shape[0], : m.shape[1]]
        yy = uy - pivot[1]
        xx = ux - pivot[0]
        distance = ((xx * minor[0] + yy * minor[1]) / minor_len) ** 2 + (
            (xx * minor[1] - yy * minor[0]) / major_len
        ) ** 2
        disk = distance <= 1.0
        prop = m & (distance <= 1.065)
        # Mirror only the supported fraction of the ellipse. Keep persistent holes open.
        opposite[:] = False
        opposite[reverse(pivot)] = True
        more = disk & opposite & ~m
        if more.sum() > 0.38 * m.sum():
            more[:] = False
        hint = "elliptical bearing"
    elif symmetry > 0.40 and fill < 0.51:
        # Reject asymmetrical contamination adjacent to thin opposed arms.
        prop = m & nd.binary_dilation(opposite, iterations=radius)
        prop = nd.binary_closing(prop, iterations=max(1, radius // 2)) & m
        prop = main_component(prop)
        # Small independent masks often delineate tips and cut-outs better than the
        # aggregate segmentation. Require support in both the original and the opposite arm.
        reach = np.hypot(x - pivot[0], y - pivot[1]).max()
        support = nd.binary_dilation(opposite, iterations=radius + 1)
        for sub in children:
            n = sub.sum()
            if not 0.035 * m.sum() < n < 0.24 * m.sum():
                continue
            j, i = np.where(sub)
            radius_fraction = np.median(np.hypot(i - pivot[0], j - pivot[1])) / reach
            if (
                radius_fraction > 0.38
                and np.mean(m[j, i]) > 0.51
                and np.mean(prop[j, i]) > 0.43
                and np.mean(support[j, i]) > 0.55
            ):
                prop |= sub
        # Far tips are frequently asymmetric and may project beyond their opposite.
        tips = np.hypot(x - pivot[0], y - pivot[1]) > 0.72 * reach
        prop[y[tips], x[tips]] = True
        if prop.sum() < 0.49 * m.sum():
            prop = m.copy()
        hint = "opposed arms"
    if "axis" in opts:
        axis = np.array(opts["axis"], float)
    axis /= np.linalg.norm(axis)
    return (
        prop,
        more,
        pivot + 0.5,
        axis,
        dict(
            fit=hint,
            symmetry=round(symmetry, 3),
            inferred_pixels=int(more.sum()),
            trimmed_pixels=int((m & ~prop).sum()),
        ),
    )


def convergence(m, rgb, geometry):
    """Find a spoke hub by voting along strong edge tangents, inside the measured silhouette."""
    center, minor, ratio, R, b, err = geometry
    if R < 22 or ratio > 0.9 or err > 0.08:
        return None
    # Work in a padded crop and bound the cost of the line vote.
    x0, y0 = np.maximum(0, (center - 1.4 * R).astype(int))
    x1, y1 = np.minimum(m.shape[::-1], (center + 1.4 * R + 1).astype(int))
    local = m[y0:y1, x0:x1]
    frame = rgb[y0:y1, x0:x1].mean(axis=2)
    y, x = np.where(nd.binary_erosion(local))
    if len(x) > 36000:
        idx = np.linspace(0, len(x) - 1, 36000, dtype=int)
        x, y = x[idx], y[idx]
    if len(x) < 60:
        return None
    density = np.zeros_like(local, dtype="f")
    inner = nd.gaussian_filter(local.astype("f"), R * 0.04)[y, x] > 0.96
    for scale in (0.008, 0.018, 0.026):
        gy, gx = np.gradient(nd.gaussian_filter(frame, max(0.7, R * scale)))
        mag = np.hypot(gx, gy)[y, x]
        w = mag.clip(0, np.percentile(mag, 96)) * inner
        ax, ay = gy[y, x] / np.maximum(mag, 1e-6), -gx[y, x] / np.maximum(mag, 1e-6)
        rate = np.hypot((ax * minor[0] + ay * minor[1]) / b, (ax * minor[1] - ay * minor[0]) / R)
        span = 1 / np.maximum(rate, 1 / R)
        for r in np.arange(0.16, 0.81, 0.015):
            for sign in (1, -1):
                X = np.rint(x + ax * r * sign * span).astype(int)
                Y = np.rint(y + ay * r * sign * span).astype(int)
                ok = (X >= 0) & (X < local.shape[1]) & (Y >= 0) & (Y < local.shape[0])
                np.add.at(density, (Y[ok], X[ok]), w[ok])
    votes = nd.gaussian_filter(density, 0.035 * R)
    yy, xx = np.indices(local.shape)
    inner = np.hypot(yy + y0 - center[1], xx + x0 - center[0]) < 0.37 * R
    j, i = np.unravel_index(np.argmax(votes * inner), votes.shape)
    peak = votes[j, i]
    sharpness = (peak - votes[inner].mean()) / max(float(votes[inner].std()), 1e-6)
    hub = np.array([i + x0, j + y0])
    shift = hub - center
    delta = abs(minor @ shift)
    if (
        sharpness < 2.1
        or delta < 0.068 * R
        or delta > 0.31 * R
        or delta < 0.52 * np.linalg.norm(shift)
    ):
        return None
    return hub, minor * np.sign(minor @ shift), float(sharpness), float(delta)


def drum(cam, m, z, rgb, opts):
    """An offset radial hub can indicate a thick drum. Intersect rays with disk and cylinder."""
    if "pivot" in opts or "axis" in opts or "thickness" in opts:
        return None
    geometry = wheel(m)
    if not geometry:
        return None
    vote = convergence(m, rgb, geometry)
    if vote is None:
        return None
    hub, vote_dir, confidence, shift = vote
    _, _, _, major, minor, _ = geometry
    y, x = np.where(m)
    eye = np.array([0.0, 0.0, 3.0])
    center = hub + 0.5
    z0 = float(np.median(z[m]))
    px = z0 / cam.fx
    pivot = cam.unproject(center, z0)
    towards = eye - pivot
    towards /= np.linalg.norm(towards)
    normal = np.array([vote_dir[0], -vote_dir[1], 0.0])
    normal -= towards * np.dot(normal, towards)
    normal /= np.linalg.norm(normal)
    projected = major - 0.53 * shift
    ratio = np.clip((minor - 1.65 * shift) / projected, 0.32, 0.87)
    axis = towards * ratio + normal * np.sqrt(1 - ratio**2)
    radius = px * projected
    rays = cam.unproject(np.stack([x + 0.5, y + 0.5], 1), np.ones(len(x))) - eye
    den = rays @ axis
    if np.any(den > -0.13):
        return None
    offset = eye - pivot
    front = -np.dot(offset, axis) / den
    hit = offset + front[:, None] * rays
    length = np.linalg.norm(hit, axis=1)
    ortho = rays - den[:, None] * axis
    perp = offset - axis * np.dot(offset, axis)
    qa = (ortho**2).sum(1)
    qb = ortho @ perp
    qc = np.dot(perp, perp) - radius**2
    discr = qb**2 - qa * qc
    # A narrow silhouette tolerance avoids hard cuts on imperfect ellipses.
    depth = (-qb - np.sqrt(discr.clip(0))) / np.maximum(qa, 1e-8)
    thick = 3.1 * shift * px / np.sqrt(1 - ratio**2)
    side = (
        (length > radius)
        & (depth > front)
        & ((depth - front) * (-den) < thick * 1.35)
        & (discr >= 0)
    )
    useful = (length < radius * 1.048) | side
    if np.mean(useful) < 0.76 or np.mean(side) < 0.065:
        return None
    # A central housing projects toward the near end of the axle when a stationary object
    # cuts into the hub. Protect that material from rotating with the disk.
    near = np.stack([x, y], 1) - hub
    span = np.clip(near @ vote_dir, 0, min(2.45 * shift, 0.37 * major))
    shaft = np.linalg.norm(near - span[:, None] * vote_dir, axis=1) < 0.151 * major
    yy, xx = np.where(~m)
    penetration = np.min(np.hypot(xx - hub[0], yy - hub[1])) < 0.43 * major
    if penetration:
        # Preserve attached material extending from visible openings near the bearing.
        separation = nd.distance_transform_edt(m)[y, x]
        inboard = (length < 0.86 * radius) & (near @ vote_dir > -0.2 * major)
        notch = inboard & (separation < max(0.085 * major, 2))
        useful &= ~(shaft | notch)
    prop = np.zeros_like(m)
    prop[y[useful], x[useful]] = True
    dist = np.where(side, depth, front)[useful]
    guide = dict(
        fit="cylinder from radial edges",
        hub_contrast=round(confidence, 3),
        radius=float(radius),
        thickness=float(thick),
        side_pixels=int(side.sum()),
        trimmed_pixels=int((m & ~prop).sum()),
    )
    return prop, (center, axis, pivot, dist.astype("f")), guide


def complete_drum(scene, cam, m, pose, fit, rgb, joint, tag):
    """Complete a cylinder in its own radial and axial coordinates. Keep inferred splats separate."""
    from splats import Cloud
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    center, axis, pivot, d = pose
    r, height = fit["radius"], fit["thickness"]
    px = (3.0 - pivot[2]) / cam.fx
    xdir = np.cross(axis, [0, 0, 1])
    xdir /= np.linalg.norm(xdir)
    ydir = np.cross(axis, xdir)
    B = np.stack([xdir, ydir, axis])
    y, x = np.where(m)
    relative = (cam.unproject(np.stack([x + 0.5, y + 0.5], 1), d) - pivot) @ B.T
    xy = relative[:, :2]
    a = relative[:, 2]
    observed = rgb[m]
    face = np.abs(a) < 0.3 * px
    side = ~face
    if not side.any() or not face.any():
        return

    # Start with a front disk just behind observed samples. Prefer rotational counterparts
    # to distant donors. This is a prior on covered surfaces, never new measurements.
    def choose(samples, colors, queries):
        tree = cKDTree(samples)
        points = queries[0]
        best, idx = tree.query(points)
        for penalty, pts in enumerate(queries[1:], 1):
            distance, j = tree.query(pts)
            distance += px * (1.65 + 0.16 * penalty)
            update = distance < best
            idx[update] = j[update]
            best[update] = distance[update]
        return colors[idx]

    p = np.arange(-r, r, px * 0.96)
    X, Y = np.meshgrid(p, p)
    keep = X**2 + Y**2 < r**2
    uv = np.stack([X[keep], Y[keep]], 1)
    ortho = uv[:, ::-1] * [-1, 1]
    color = choose(xy[face], observed[face], [uv, -uv, ortho, -ortho])
    disk = pivot + uv @ B[:2] - axis * px * 0.94
    q = np.roll(Rotation.from_matrix(B.T).as_quat(), 1)
    block = Cloud.rgb(disk, np.array([0.66, 0.66, 0.33]) * px, color * 0.94, 0.96, q, degree=0)
    scene.add(block, name=tag + " / inferred face", kind=3, bind=joint)
    # Unroll the tread. Repeat samples about the bearing, retaining their axial position.
    n = max(32, int(np.ceil(2 * np.pi * r / (0.90 * px))))
    theta, z = np.meshgrid(
        np.arange(n) * 2 * np.pi / n, np.linspace(-height, 0, max(3, int(height / px) + 1))
    )
    z = z.ravel()
    vec = np.stack([np.cos(theta.ravel()), np.sin(theta.ravel())], 1)
    radial = vec @ B[:2]
    tread = pivot + radial * (r - 0.48 * px) + z[:, None] * axis
    reference = relative[side]
    queries = []
    for angle in [0, np.pi, -np.pi / 2, np.pi / 2, -np.pi / 3, np.pi / 3]:
        c, s = np.cos(angle), np.sin(angle)
        queries.append(np.column_stack([r * vec @ np.array([[c, s], [-s, c]]), z]))
    color = choose(reference, observed[side], queries)
    tangent = np.cross(axis, radial)
    axes = np.stack([tangent, np.broadcast_to(axis, radial.shape), radial], 2)
    q = np.roll(Rotation.from_matrix(axes).as_quat(), 1, axis=1)
    block = Cloud.rgb(tread, np.array([0.71, 0.69, 0.36]) * px, color * 0.92, 0.97, q, degree=0)
    scene.add(block, name=tag + " / inferred tread", kind=3, bind=joint)


def protect_contour(cam, m, used, pose, fit, base_z):
    """Bound the visible silhouette by occluders wherever a completed cylinder would overdraw it."""
    center, axis, pivot, _ = pose
    r, height = fit["radius"], fit["thickness"]
    px = (3.0 - pivot[2]) / cam.fx
    # A concave contour in the measured mask can hide a portion of the front disk.
    gap = nd.distance_transform_edt(~m)
    y, x = np.where((gap > 0) & (gap < 1.2 * r / px) & ~used)
    if not len(y):
        return
    eye = np.array([0.0, 0.0, 3.0])
    rays = cam.unproject(np.stack([x + 0.5, y + 0.5], 1), np.ones(len(x))) - eye
    den = rays @ axis
    offset = eye - pivot
    front = -np.dot(offset, axis) / np.minimum(-1.0e-4, den)
    cover = np.linalg.norm(offset + rays * front[:, None], axis=1) < r + 2.4 * px
    ortho = rays - den[:, None] * axis
    perp = offset - axis * np.dot(offset, axis)
    qa = (ortho**2).sum(1)
    qb = ortho @ perp
    qc = np.dot(perp, perp) - (r + 2.4 * px) ** 2
    discr = qb**2 - qa * qc
    body = (-qb - np.sqrt(discr.clip(0))) / np.maximum(qa, 1.0e-8)
    side = (discr >= 0) & (body >= front) & ((body - front) * (-den) <= height + px * 2)
    points = side | cover
    z = np.where(cover, front, body)[points]
    # Feather extrapolated depths into surrounding observed structure.
    index = (y[points], x[points])
    delta = np.zeros_like(base_z)
    delta[index] = np.maximum(0, base_z[index] - (z - 4 * px))
    extent = max(1, round(0.075 * r / px))
    pad = nd.maximum_filter(delta, size=2 * extent + 1)
    delta = np.maximum(delta, nd.gaussian_filter(pad, extent) * 0.87)
    base_z[~used] -= delta[~used]
