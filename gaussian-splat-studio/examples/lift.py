"""Gentle exhibit loop for a still-only project. Set REGION after viewing regions.png."""

import math
import numpy as np
from scipy import ndimage
from cinema import turn
from direction import Frame, join
from dynamics import rotation, transform

REGION = None


def choose(s):
    # Prefer a well-separated, sizeable region with room to move. For a named
    # object, inspect the proposals and use the actual ID in REGION instead.
    if REGION is not None:
        return s.region(REGION)
    scores = {}
    for row in s.candidates:
        mask = s.region(row["id"])
        area = mask.mean()
        if not 0.012 < area < 0.35 or row.get("largest", 1.0) < 0.90:
            continue
        y, x = np.where(mask)
        if min(x.min(), y.min(), s.w - 1 - x.max(), s.h - 1 - y.max()) < 2:
            continue
        radius = math.sqrt(area)
        central = np.hypot(x.mean() / s.w - 0.5, y.mean() / s.h - 0.48)
        # Penalize masks that enclose large unselected interiors or sit
        # behind other objects. Revealing those edges is rarely convincing.
        solid = mask.sum() / ndimage.binary_fill_holes(mask).sum()
        foreground = 0.35 + row.get("near", 0.5)
        scores[row["id"]] = radius * (1.0 - central) * row.get("quality", 1.0) * solid * foreground
    return s.region(max(scores, key=scores.get)) if scores else None


def build(s):
    m = choose(s)
    if m is not None:
        take = (s.pixel >= 0) & m.ravel()[s.pixel.clip(min=0)]
        if take.any():
            lifted = s.field.select(take)
            pivot = np.median(lifted.xyz, axis=0)
            size = np.clip(np.ptp(lifted.xyz[:, :2], axis=0).max(), 0.25, 1.4)
            # Fill only the newly exposed patch. Keep the rest of the original
            # surface, including its calibrated colors and relief.
            back = s.background(m, z=float(s.xyz[:, 2].min() - 0.05))
            patch = ndimage.binary_dilation(m, iterations=3).ravel()
            base = join(s.field.select(~take), back.select(patch))
        else:
            m = None

    def frame(t):
        phi = math.tau * t
        height = (0.5 - 0.5 * math.cos(phi)) ** 1.35
        cam = turn(
            s.cam,
            0.026 * math.sin(phi),
            0.008 * height,
            target=s.config["target"],
            up=s.config["up"],
        )
        if m is None:
            return Frame(s.field, camera=cam)
        R = rotation((0, 1, 0), 0.15 * math.sin(phi) * height) @ rotation(
            (1, 0, 0), -0.095 * height
        )
        slide = (0.014 * math.sin(phi) * size, 0.044 * height * size, 0.13 * height * size)
        subject = transform(lifted, pivot, R, slide)
        return Frame(join(base, subject), camera=cam)

    return frame
