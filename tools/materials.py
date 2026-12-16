"""Procedural material samples for background-repair training. No scene identities."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def synthesize(seed, side=400):
    """Layers of structured grain, smooth fields, lines and sharp boundaries."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:side, :side].astype("f") / side
    canvas = np.zeros((side, side, 3), "f")
    for index in range(int(rng.integers(3, 9))):

        def noise(scale):
            return np.asarray(
                Image.fromarray(rng.normal(size=(scale, scale)).astype("f")).resize(
                    (side, side), Image.Resampling.BICUBIC
                )
            )

        theta = rng.uniform(0, 2 * np.pi)
        u = np.cos(theta) * x + np.sin(theta) * y
        v = np.sin(theta) * x - np.cos(theta) * y
        a = noise(int(rng.integers(4, 13)))
        b = noise(int(rng.integers(25, 90)))
        mid = rng.random(3)
        tint = rng.random(3) - 0.5
        phase = (u + 0.03 * a + 0.009 * b) * rng.uniform(8, 160)
        value = 0.17 * a + 0.09 * b + rng.uniform(0, 0.25) * np.cos(phase)
        if rng.random() < 0.4:
            value = np.tanh(value * 9) * 0.32
        layer = mid + value[..., None] * tint + rng.uniform(-0.28, 0.28) * v[..., None]
        if not index:
            canvas[:] = layer
            continue
        if rng.random() < 0.52:
            mask = (a + rng.uniform(0.0, 0.7) * b > rng.uniform(0.0, 1.6)).astype("f")
        else:
            hull = Image.new("L", (side, side))
            pen = ImageDraw.Draw(hull)
            for _ in range(int(rng.integers(4, 24))):
                corners = rng.integers(0, side, (2, 2))
                if rng.random() < 0.74:
                    pen.line([tuple(p) for p in corners], fill=1, width=int(rng.integers(1, 12)))
                else:
                    pen.ellipse([tuple(p) for p in np.sort(corners, axis=0)], fill=1)
            mask = np.asarray(hull, "f")
        opacity = gaussian_filter(mask, rng.uniform(0.15, 2.1))[..., None]
        canvas += (layer - canvas) * opacity
    canvas += rng.normal(0, rng.uniform(0.002, 0.035), canvas.shape)
    return canvas.clip(0, 1)
