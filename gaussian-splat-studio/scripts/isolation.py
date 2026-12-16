"""Selection tools in source coordinates. All scores are local to the given image."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize


def snap(rgb, mask, depth=None, band=2):
    """Reassign ambiguous boundary pixels only where the two local surfaces disagree.

    Thin features without a confident interior keep their label. Limit the
    work to a box around the existing selection. No object classes required.
    """
    mask = np.asarray(mask, bool)
    if mask.shape != rgb.shape[:2] or not 1 <= band <= 12:
        raise ValueError("Expected one source-sized mask and band in 1..12")
    if not mask.any() or mask.all():
        return mask.copy()
    pad = band * 4
    where = nd.find_objects(mask.astype("u1"), max_label=1)[0]
    window = tuple(slice(max(0, a.start - pad), a.stop + pad) for a in where)
    m = mask[window]
    kernel = nd.generate_binary_structure(2, 1)
    inside = nd.binary_erosion(m, kernel, iterations=band, border_value=1)
    outside = ~nd.binary_dilation(m, kernel, iterations=band)
    if not inside.any() or not outside.any():
        return mask.copy()
    features = np.asarray(rgb[window], dtype="f")
    if depth is not None:
        features = np.dstack((features, 0.6 * np.asarray(depth[window], dtype="f")))
    sites = ~inside & ~outside

    def prototype(valid):
        center = nd.gaussian_filter(valid.astype("f"), band * 1.5)
        field = nd.gaussian_filter(features * valid[..., None], (band * 1.5, band * 1.5, 0))
        return field[sites] / np.maximum(center[sites, None], 1e-6), center[sites]

    a, wa = prototype(inside)
    b, wb = prototype(outside)
    da = np.linalg.norm(features[sites] - a, axis=1)
    db = np.linalg.norm(features[sites] - b, axis=1)
    flag = (
        (np.minimum(wa, wb) > 0.045)
        & (np.linalg.norm(a - b, axis=1) > 0.14)
        & (np.minimum(da, db) < 0.43 * np.maximum(da, db))
    )
    out = mask.copy()
    out[window][sites] = np.where(flag, da < db, m[sites])
    return out


def select(rgb, include, exclude, *, depth=None, detail=12.0, connected=True):
    """A seeded minimum cut. Provide foreground/background boolean strokes.

    The graph has one vertex per source pixel. Expensive edges connect similar
    colours at similar depths. Soft terms use colour and depth examples on
    the strokes. Keep only foreground components touched by a positive
    stroke unless connected=False. Hard constraints keep every user stroke.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order

    rgb = np.asarray(rgb, dtype="f")
    fg, bg = (np.asarray(z, dtype=bool) for z in (include, exclude))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a height × width × 3 RGB image")
    h, w = rgb.shape[:2]
    if (
        fg.shape != (h, w)
        or bg.shape != fg.shape
        or (fg & bg).any()
        or not fg.any()
        or not bg.any()
    ):
        raise ValueError("Provide separate nonempty positive and negative strokes")
    if not np.isfinite(detail) or detail <= 0 or not np.isfinite(rgb).all():
        raise ValueError("Expected finite color and positive detail")
    n = h * w
    ids = np.arange(n, dtype=np.int32).reshape(h, w)
    field = rgb if depth is None else np.dstack((rgb, np.asarray(depth, dtype="f")))
    if field.shape[:2] != (h, w) or not np.isfinite(field).all():
        raise ValueError("Depth must be finite and registered with RGB")
    pairs = [(ids[1:].ravel(), ids[:-1].ravel()), (ids[:, 1:].ravel(), ids[:, :-1].ravel())]
    a, b = (np.concatenate(x) for x in zip(*pairs))
    feature = field.reshape(n, -1)
    contrast = np.linalg.norm(feature[a] - feature[b], axis=1)
    cost = np.rint(1 + 512 * np.exp(-detail * contrast)).astype(np.int32)
    # Without terminal costs, a tiny stroke on a broad soft-edged shape
    # tends to be cheaper to cut out than the shape itself. Vote only when
    # a pixel is close to a supplied example and the two classes differ.
    from scipy.spatial import cKDTree

    def distance(strokes):
        indices = ids[strokes]
        if len(indices) > 512:
            indices = indices[np.linspace(0, len(indices) - 1, 512, dtype=int)]
        tree = cKDTree(np.unique(feature[indices], axis=0))
        return tree.query(feature)[0].astype("f")

    df, db = distance(fg), distance(bg)
    preference = (db - df) / (db + df + 0.035)
    confidence = np.exp(-0.5 * (detail * np.minimum(df, db)) ** 2)
    vote = np.rint(120 * preference * confidence).astype(np.int32)
    vote[fg.ravel()] = 4096
    vote[bg.ravel()] = -4096
    u, v = np.flatnonzero(vote > 0).astype(np.int32), np.flatnonzero(vote < 0).astype(np.int32)
    rows = np.concatenate([a, b, np.full_like(u, n), v])
    cols = np.concatenate([b, a, u, np.full_like(v, n + 1)])
    data = np.concatenate([cost, cost, vote[u], -vote[v]])
    graph = coo_matrix((data, (rows, cols)), shape=(n + 2, n + 2)).tocsr()
    residual = graph - maximum_flow(graph, n, n + 1).flow
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, n, directed=True, return_predecessors=False)
    chosen = np.zeros(n + 2, bool)
    chosen[reached] = True
    mask = chosen[:n].reshape(h, w)
    if connected:
        mask = nd.binary_propagation(fg, mask=mask)
    return mask


def ring(rgb, mask):
    """Find an internal, continuous high-contrast rim with a visible hub.

    Return pixel center (x,y), radii and confidence, or None for weak evidence.
    Require support across opposite quadrants, rejecting partial arcs and edges.
    """
    y, x = np.where(mask)
    if len(x) < 150:
        return None
    w, h = np.ptp(x) + 1, np.ptp(y) + 1
    if min(w, h) < 19 or min(w, h) / max(w, h) < 0.70 or len(x) < 0.50 * w * h:
        return None
    mid = np.array([0.5 * (x.max() + x.min() + 1), 0.5 * (y.max() + y.min() + 1)])
    size = (w + h) / 4.0
    angles = 2 * np.pi * np.arange(80) / 80
    dx, dy = np.cos(angles), np.sin(angles)
    luminance = nd.gaussian_filter(
        np.asarray(rgb, dtype="f") @ np.array([0.299, 0.587, 0.114], "f"), 0.47
    )
    span = np.array([-1.65, -0.8, 1.0, 1.9])[:, None] * np.clip(size / 28, 1.0, 2.5)

    def sample(p):
        u, v, r, aspect = p
        radial = span + r
        vals = nd.map_coordinates(
            luminance, [v - 0.5 + dy * radial, u - 0.5 + dx * aspect * radial], order=1
        )
        return 0.4 * vals[0] + 0.6 * vals[1] - 0.6 * vals[2] - 0.4 * vals[3]

    def score(p):
        diff = sample(p)
        return abs(np.tanh(3.5 * diff).mean()) - 0.10 * abs(1 - p[3])

    # A coarse-to-fine search with a quadrant test for continuous support.
    radius_grid = np.linspace(0.45, 0.92, 11)
    guesses = [
        (mid[0] + a * size, mid[1] + b * size, size * r, 1.0)
        for a in np.linspace(-0.32, 0.32, 9)
        for b in np.linspace(-0.20, 0.20, 6)
        for r in radius_grid
    ]
    first = max(guesses, key=score)
    bounds = [
        (mid[0] - 0.36 * size, mid[0] + 0.36 * size),
        (mid[1] - 0.25 * size, mid[1] + 0.25 * size),
        (0.40 * size, 0.97 * size),
        (0.83, 1.13),
    ]
    best = minimize(
        lambda p: -score(p),
        first,
        method="Powell",
        bounds=bounds,
        options={"xtol": 1e-4, "ftol": 1e-4},
    ).x
    u, v, r, ratio = candidate = max([best, first], key=score)
    diff = sample(candidate)
    coverage = (diff * np.sign(diff.mean()) > 0.057).reshape(4, -1).mean(axis=1)
    quality = score(candidate)
    if np.min(coverage) < 0.48 or quality < 0.33:
        return None
    return dict(
        center=[float(u), float(v)], radii=[float(r * ratio), float(r)], confidence=float(quality)
    )
