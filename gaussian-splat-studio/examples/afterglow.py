"""A low camera pass around a rigged subject over dark reflective water.

Try the bundled Sunseed rig. Scale and framing use the supplied geometry.
The reflection is a second, mirrored Gaussian field with a moving tangent map.
"""

import numpy as np
from direction import Field, Frame, join
from dynamics import particles, ripple, transform
from optics import focus, path
from splats import Camera


def build(s):
    rng = np.random.default_rng(812)
    lo, hi = np.percentile(s.xyz, [0.05, 99.95], axis=0)
    center = (lo + hi) * 0.5
    unit = float((hi - lo).max() / 2)
    floor = float(lo[1] - 0.01 * unit)
    c = center.copy()
    c[1] = floor
    up = (0, 1, 0)
    eyes = center + unit * np.array(
        [
            [2.4, 1.32, 3.35],
            [1.1, 0.62, 4.3],
            [-1.35, 0.52, 4.5],
            [-0.4, 2.4, 3.55],
            [1.4, 2.38, 3.2],
        ]
    )
    aims = center + unit * np.array(
        [[0, -0.1, 0], [0, -0.05, 0], [0, -0.12, 0], [0, 0.32, 0], [0, 0.39, 0]]
    )
    cam = Camera.look_at(eyes[0], aims[0], up, s.w, s.h, fov=34)
    camera = path(cam, eyes, aims, zoom=[1, 1.03, 0.98, 1.54, 1.49])

    # A soft wash behind the sculpture and pinpoints suspended in the air.
    def marks(p, rgb, radius, opacity):
        x = center + unit * np.array(p, "f")
        B = np.broadcast_to(np.eye(3, dtype="f"), (len(x), 3, 3)).copy()
        B *= unit * np.broadcast_to(np.asarray(radius, "f"), (len(x),))[:, None, None]
        return Field(
            x,
            B,
            np.broadcast_to(np.asarray(rgb, "f"), x.shape),
            np.broadcast_to(np.asarray(opacity, "f"), (len(x),)),
        )

    haze = marks(
        [[-2.5, 0.3, -5], [2, -0.7, -5], [0, 3.0, -5]],
        [[0.02, 0.32, 0.34], [0.04, 0.22, 0.26], [0.08, 0.15, 0.18]],
        [1.95, 2.15, 2.8],
        [0.56, 0.48, 0.43],
    )
    n = 800
    p = rng.uniform([-4, -1, -4], [4, 0.2, 1.8], (n, 3))
    dust = particles(
        center + p * unit,
        unit * rng.uniform([-0.2, 0.23, -0.1], [0.08, 0.64, 0.2], (n, 3)),
        lifetime=6,
        gravity=(0, 0, 0),
        drag=0.18,
        seed=730,
        radius=unit * rng.uniform(0.0025, 0.009, n),
        opacity=rng.uniform(0.12, 0.86, n),
        color=(1.0, 0.78, 0.36),
    )
    # Fine glints at the waterline. Orient the factors along the tangent.
    x, z = rng.uniform(-4, 4, (2, 24000))
    keep = x * x + z * z > 0.29
    points = np.column_stack([x[keep], np.full(keep.sum(), (floor - center[1]) / unit), z[keep]])
    water = marks(points, [0.12, 0.58, 0.61], 0.013, rng.uniform(0.01, 0.16, len(points)))
    water.B[:, 0, 0] *= 3.8
    water.B[:, 1, 1] *= 0.12
    phase = (
        points[:, 2] * 16
        + 1.6 * np.sin(points[:, 0] * 4.1 + points[:, 2] * 6)
        + 0.78 * np.cos(points[:, 2] * 19 + points[:, 0] * 7)
    )
    warmth = np.exp(-2.9 * points[:, 0] ** 2)[:, None]
    water = water._replace(
        rgb=(water.rgb * (1.0 - warmth) + [0.98, 0.56, 0.15] * warmth).astype("f")
    )

    def frame(t):
        camera_now = camera(t)
        pose = s.pose(t)
        # Reflect centers and the full factors, then bend the reflection.
        x, b, rgb, a = transform(pose, c, np.diag([1.0, -1.0, 1.0]))
        freq = 43 / unit
        wave = (x[:, 1] - floor) * freq + np.pi * 4 * t
        x[:, 0] += 0.012 * unit * np.sin(wave)
        b[:, 0] += (0.012 * unit * freq * np.cos(wave))[:, None] * b[:, 1]
        mirror = (x, b, rgb * np.array([0.22, 0.36, 0.42], "f"), a * 0.93)
        x, b, rgb, a = ripple(
            water, t, center=c, wavelength=0.39 * unit, amplitude=0.02 * unit, decay=0.28 / unit
        )
        glints = (x, b, rgb, a * (0.5 + 0.5 * np.sin(phase - 4 * np.pi * t)) ** 9)
        optical = np.asarray(camera_now.world_to_camera)[2]
        distance = float(optical[:3] @ center + optical[3])
        flecks = focus(dust(t), camera_now, distance, 0.028 * unit)
        return Frame(
            join(haze, mirror, glints, pose, flecks),
            camera_now,
            background=(0.008, 0.028, 0.049),
            blur=0.17,
        )

    return frame
