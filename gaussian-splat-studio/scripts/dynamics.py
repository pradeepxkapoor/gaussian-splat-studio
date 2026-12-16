"""Small independent tools for animation in world space. Times are normalized loop phases."""

import numpy as np
from scipy.spatial.transform import Rotation


def _unit(x):
    x = np.asarray(x, dtype="f")
    if x.shape != (3,) or not np.isfinite(x).all() or np.linalg.norm(x) < 1e-9:
        raise ValueError("Use a finite nonzero 3-vector")
    return x / np.linalg.norm(x)


def rotation(axis, radians):
    """Proper 3×3 rotation acting on column vectors."""
    return Rotation.from_rotvec(float(radians) * _unit(axis)).as_matrix().astype("f")


def transform(field, pivot=(0, 0, 0), matrix=None, offset=(0, 0, 0), *, select=slice(None)):
    """Apply a local affine map to both centers and covariance factors."""
    xyz, B, rgb, alpha = field
    x, b = xyz.copy(), B.copy()
    m = np.eye(3, dtype="f") if matrix is None else np.asarray(matrix, "f")
    o = np.asarray(pivot, "f")
    x[select] = (x[select] - o) @ m.T + o + offset
    b[select] = m @ b[select]
    return x, b, rgb, alpha


def pendulum(acceleration, length, seconds, *, gravity=9.81, damping=0.27):
    """Periodic steady state of a small-angle driven hanger in the XY plane.

    Pass one period of horizontal pivot accelerations (world units/s², +X to
    the right). Return a sampler giving radians away from downward vertical
    towards +X. Frequency-domain solution avoids a discontinuous warm start.
    """
    a = np.asarray(acceleration, float)
    if a.ndim != 1 or a.size < 4 or not np.isfinite(a).all():
        raise ValueError("Sample at least four finite accelerations")
    if (
        min(length, seconds, gravity, damping) <= 0
        or not np.isfinite([length, seconds, gravity, damping]).all()
    ):
        raise ValueError("Length, duration, gravity and damping ratio must be positive")
    w = 2 * np.pi * np.fft.rfftfreq(len(a), seconds / len(a))
    w0 = np.sqrt(gravity / length)
    coef = -np.fft.rfft(a) / (length * (w0**2 - w**2 + 2j * damping * w0 * w))
    angle = np.fft.irfft(coef, n=len(a))
    from scipy.interpolate import CubicSpline

    spline = CubicSpline(np.linspace(0, 1, len(a) + 1), np.r_[angle, angle[0]], bc_type="periodic")
    return lambda phase: spline(np.asarray(phase) % 1)


def particles(
    origin,
    velocity,
    *,
    lifetime=1.0,
    gravity=(0, -9.81, 0),
    drag=0.0,
    radius=0.012,
    color=(1, 1, 1),
    opacity=0.8,
    phase=None,
    seed=0,
    cycles=1,
):
    """Seeded, looping ballistic particles with linear drag. Each lives lifetime seconds.

    Provide per-particle launch velocities. Opacity tapers to zero at birth
    and death. A resampled closure always evaluates from the initial state.
    """
    v = np.array(velocity, dtype="f", copy=True)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v):
        raise ValueError("Velocity must be N×3")
    if (
        drag < 0
        or lifetime <= 0
        or not isinstance(cycles, int)
        or cycles < 1
        or not np.isfinite([lifetime, drag]).all()
    ):
        raise ValueError("Use positive lifetime, nonnegative drag and whole cycles")
    n = len(v)
    p, g, rgb = [
        np.broadcast_to(np.asarray(a, "f"), v.shape).copy() for a in (origin, gravity, color)
    ]
    width = np.broadcast_to(np.asarray(radius, "f"), (n,)).copy()
    alpha = np.broadcast_to(np.asarray(opacity, "f"), (n,)).copy()
    rng = np.random.default_rng(seed)
    phase = rng.random(n) if phase is None else phase
    start = np.broadcast_to(np.asarray(phase, float), (n,)).copy()
    if (
        (width <= 0).any()
        or (alpha < 0).any()
        or (alpha > 1).any()
        or not all(np.isfinite(a).all() for a in (p, v, g, rgb, width, alpha, start))
    ):
        raise ValueError("Check particle inputs, radius and opacity")

    def sample(t):
        life = (start + cycles * (float(t) % 1)) % 1
        age = lifetime * life[:, None]
        if drag * lifetime > 1e-5:
            decay = -np.expm1(-drag * age) / drag
            pos = p + v * decay + g * ((age - decay) / drag)
        else:
            pos = p + v * age + g * (0.5 * age**2)
        envelope = np.minimum(1.0, np.minimum(life * 9, (1 - life) * 5))
        envelope = envelope * envelope * (3 - 2 * envelope)
        B = width[:, None, None] * np.eye(3, dtype="f")
        return pos.astype("f"), B, rgb.copy(), (alpha * envelope).astype("f")

    return sample


def flow(points, velocity, *, seconds=1.0, steps=24):
    """Trace a time-dependent 3D velocity field by midpoint integration.

    Return a reusable interpolator of the open trajectories, sampled at ages
    0..1. Use staggered ages and fade the endpoints for circulating material.
    """
    x = np.array(points, dtype="f", copy=True)
    if x.ndim != 2 or x.shape[1] != 3 or steps < 1 or not isinstance(steps, int) or not seconds > 0:
        raise ValueError("Use N×3 centers, positive seconds and integer steps")
    path = np.empty((steps + 1, *x.shape), dtype="f")
    path[0] = x
    dt = seconds / steps
    for j in range(steps):
        mid = x + 0.5 * dt * np.asarray(velocity(x, j * dt))
        x = x + dt * np.asarray(velocity(mid, (j + 0.5) * dt))
        path[j + 1] = x
    if not np.isfinite(path).all():
        raise ValueError("Nonfinite flow. Check the field and integration step.")

    def sample(age):
        f = np.broadcast_to(np.asarray(age, float), (len(x),)) * steps
        if not np.isfinite(f).all() or np.any((f < 0) | (f > steps)):
            raise ValueError("Use ages in [0, 1]")
        j = np.minimum(f.astype(int), steps - 1)
        i = np.arange(len(x))
        return path[j, i] + (path[j + 1, i] - path[j, i]) * (f - j).astype("f")[:, None]

    return sample


def ripple(field, t, *, center=(0, 0, 0), wavelength=0.4, amplitude=0.02, cycles=2, decay=0.6):
    """An outward, decaying wave on an XZ surface including its deformation Jacobian."""
    if not wavelength > 0 or decay < 0 or int(cycles) != cycles:
        raise ValueError("Use positive wavelength, nonnegative decay and integer cycle count")
    xyz, B, rgb, opacity = field
    x, _, z = (xyz - np.asarray(center, "f")).T
    r = np.sqrt(x * x + z * z + 1e-10)
    k = 2 * np.pi / wavelength
    phi = k * r - 2 * np.pi * cycles * (t % 1)
    mag = amplitude * np.exp(-decay * r)
    slope = mag * (k * np.cos(phi) - decay * np.sin(phi)) / r
    moved, factors = xyz.copy(), B.copy()
    moved[:, 1] += mag * np.sin(phi)
    factors[:, 1] += slope[:, None] * (x[:, None] * B[:, 0] + z[:, None] * B[:, 2])
    return moved, factors, rgb, opacity
