"""Recognize a flat matte around a still without treating uniform skies as borders."""

import numpy as np


def content_box(image):
    """Return an interior (l,t,r,b) only for a strong pair of opposing full-length edges.

    Test uniformity against the outer line, then demand a sharp discontinuity over
    most of the image. White product backgrounds and smooth gradients generally
    have no such straight boundary and should stay in the analysis.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    h, w = rgb.shape[:2]

    def trim(view):
        n = view.shape[0]
        stop = max(2, round(n * 0.26))
        base = np.median(view[0], axis=0).astype(np.int16)
        delta = np.abs(view[: stop + 2] - base).max(axis=2)
        fraction = (delta > 6).mean(axis=1)
        active = np.flatnonzero(fraction > 0.012)
        if not len(active):
            return 0
        j = int(active[0])
        if j < max(2, round(n * 0.004)):
            return 0
        # A short transition is common after resampling a compressed image.
        for k in range(j, min(j + 3, len(fraction))):
            row = delta[k]
            if (row > 12).mean() > 0.48 or ((row > 3).mean() > 0.62 and (row > 8).mean() > 0.15):
                return k
        return 0

    cols = rgb.transpose(1, 0, 2)
    left_edge, r = trim(cols), trim(cols[::-1])
    t, b = trim(rgb), trim(rgb[::-1])
    if not ((left_edge and r) or (t and b)):
        return None
    # Reject a hairline frame or an unusually small inset.
    ratio = (w - left_edge - r) * (h - t - b) / (w * h)
    if not 0.48 <= ratio <= 0.965 or min(w - left_edge - r, h - t - b) < 64:
        return None
    return left_edge, t, w - r, h - b


def remap(box, bounds, canvas_size):
    left_edge, t, r, b = bounds
    w, h = canvas_size
    x, y, u, v = box
    return [
        round(k, 6)
        for k in (
            (left_edge + x * (r - left_edge)) / w,
            (t + y * (b - t)) / h,
            (left_edge + u * (r - left_edge)) / w,
            (t + v * (b - t)) / h,
        )
    ]


def reframe(data, bounds, size, *, extend=False):
    left_edge, t, r, b = bounds
    w, h = size
    return np.pad(data, ((t, h - b), (left_edge, w - r)), mode="edge" if extend else "constant")
