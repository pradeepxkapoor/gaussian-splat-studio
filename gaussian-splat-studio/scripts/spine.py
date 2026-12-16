"""Estimate a swimming body's long axis, then bend material cross-sections in 3D."""

import math
import numpy as np
from scipy import ndimage as nd
import torch


def estimate(points, mask):
    """Orient the spine towards the narrow end. Interior radii downweight thin fins."""
    xy = np.asarray(points, dtype=float)[:, :2]
    if len(xy) < 3:
        raise ValueError("Swimming needs a larger mask")
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    axis = vectors[:, -1]
    along = xy @ axis
    midpoint = (along.min() + along.max()) * 0.5
    length = np.ptp(along)
    if length < 1e-6:
        raise ValueError("Cannot estimate a swimming axis")
    # A padded mask gives a correct edge distance for a clipped silhouette.
    radius = nd.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][mask]
    offset = (np.average(along, weights=radius**2) - midpoint) / length
    if offset > 0:
        axis = -axis
        midpoint = -midpoint
    return dict(
        axis=[float(axis[0]), float(axis[1]), 0.0],
        midpoint=float(midpoint),
        length=float(length),
        taper=float(abs(offset)),
    )


def bend(pts, par, t):
    """Apply a traveling wave and its spatial derivative, exactly zero at rest.

    The head travels along the body axis. Each lateral offset rotates with its
    centerline tangent, keeping the width of that section constant. The analytic
    Jacobian updates each Gaussian's orientation and footprint along the curve.
    """
    body = par["spine"]
    length = body["length"]
    sign = par.get("direction", 1)
    axis = pts.new_tensor(body["axis"]) * sign
    normal = torch.stack((-axis[1], axis[0], axis[2]))
    center = pts.new_tensor(par["center"])
    # Recenter the transverse axis on the measured body instead of a corner.
    n = (pts - center) @ normal
    u = (pts @ axis - sign * body["midpoint"]) / length + 0.5
    a = par["strength"]
    arg = par["phase"] - 5.6 * u
    phase = math.tau * t
    cur = arg + phase * par["cycles"]
    s = torch.sin(cur) - torch.sin(arg)
    c = torch.cos(cur) - torch.cos(arg)
    amp = a * (0.006 + 0.046 * u.square())
    slope = a * 0.092 * u
    # Derivatives with respect to world distance along the spine.
    shift = length * amp * s
    first = slope * s - 5.6 * amp * c
    second = ((a * 0.092 - 5.6**2 * amp) * s - 11.2 * slope * c) / length
    cos = (1 + first.square()).rsqrt()
    sin = cos * first
    angle_rate = second * cos.square()
    depth = 0.010 * a * length * s
    depth_rate = -0.056 * a * c
    advance = -length * a * 0.047 * math.sin(phase)
    dz = pts.new_tensor([0.0, 0.0, 1.0])

    def vec(x, y, z):
        return x[:, None] * axis + y[:, None] * normal + z[:, None] * dz

    moved = pts + vec(advance - n * sin, shift + n * (cos - 1), depth)
    d_along = vec(-n * cos * angle_rate, first - n * sin * angle_rate, depth_rate)
    d_across = vec(-sin, cos - 1, torch.zeros_like(cos))
    J = (
        torch.eye(3, dtype=pts.dtype, device=pts.device)
        + d_along[:, :, None] * axis
        + d_across[:, :, None] * normal
    )
    return moved, J
