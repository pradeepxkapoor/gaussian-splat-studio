"""Camera paths, thin-lens defocus and optional lighting on Gaussian geometry."""

from dataclasses import replace
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter
from splats import Camera
from dynamics import _unit


def path(camera, eyes, targets, *, phases=None, up=(0, 1, 0), zoom=1.0):
    """C² periodic camera through eye/aim keys. Do not duplicate the final key."""
    eyes = np.asarray(eyes, float)
    if eyes.ndim != 2 or eyes.shape[1] != 3 or len(eyes) < 2:
        raise ValueError("Use two or more eye positions")
    n = len(eyes)
    knots = np.arange(n) / n if phases is None else np.asarray(phases, float)
    if knots.shape != (n,) or knots[0] != 0 or knots[-1] >= 1 or np.any(np.diff(knots) <= 0):
        raise ValueError("Use increasing phases starting at zero and below one")
    focus = np.broadcast_to(targets, eyes.shape)
    scale = np.broadcast_to(zoom, (n,))
    if not np.all(scale > 0):
        raise ValueError("Zoom must be positive")
    data = np.column_stack((eyes, focus, np.log(scale)))
    curve = CubicSpline(np.r_[knots, 1], np.vstack([data, data[0]]), bc_type="periodic")

    def at(t):
        a = curve(t % 1)
        p = Camera.look_at(a[:3], a[3:6], up, camera.width, camera.height)
        gain = np.exp(a[6])
        return replace(
            camera, fx=camera.fx * gain, fy=camera.fy * gain, world_to_camera=p.world_to_camera
        )

    return at


def focus(field, camera, distance, aperture, *, limit=10.0):
    """Spread out-of-focus splats in camera X/Y with first-order opacity compensation.

    Distance and aperture radius use world units. Limit is a cap in output
    pixels on the extra standard deviation, not a blur on a rendered frame.
    """
    if camera.projection != "perspective" or distance <= 0 or aperture < 0 or limit <= 0:
        raise ValueError("Use a perspective camera, positive focus and nonnegative aperture")
    if aperture == 0:
        return field
    x, b, c, a = field
    m = np.asarray(camera.world_to_camera, "f")
    z = (x @ m[2, :3] + m[2, 3]).clip(camera.near)
    radius = np.minimum(
        0.5 * aperture * np.abs(1.0 - z / distance), z * limit / max(camera.fx, camera.fy)
    )
    cov = b @ b.transpose(0, 2, 1)
    sensor = m[:2, :3]
    prior = sensor @ cov @ sensor.T
    eye = np.eye(2, dtype="f")
    variance = radius[:, None, None] ** 2
    base = prior + eye * (0.45 * z[:, None, None] / min(camera.fx, camera.fy)) ** 2

    def det(p):
        return np.maximum(1e-25, p[:, 0, 0] * p[:, 1, 1] - p[:, 0, 1] ** 2)

    weight = np.sqrt(det(base) / det(base + eye * variance)).clip(0.0, 1.0)
    sigma = cov + (sensor.T @ sensor) * variance
    # Near-singular factors are legal for planar primitives.
    value, axes = np.linalg.eigh(sigma)
    return x, axes * np.sqrt(value.clip(0))[:, None, :], c, a.reshape(-1) * weight


def shadow(field, light, *, resolution=512, bias=0.005, softness=1.6):
    """Single directional light visibility from a filtered orthographic depth map.

    Approximation for opaque marks. Bias in world units, softness in texels.
    """
    if resolution < 8 or resolution > 8192 or softness < 0 or bias < 0:
        raise ValueError("Use 8..8192 shadow texels and nonnegative bias and softness")
    xyz, B, _, alpha = field
    normal = _unit(light)
    side = _unit(np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))]))
    plane = np.stack([side, np.cross(normal, side)], 1)
    uv = xyz @ plane
    origin = uv.min(0)
    scale = (resolution - 3) / max(1e-6, float(np.ptp(uv, axis=0).max()))
    uv = np.rint((uv - origin) * scale + 1).astype(np.int32)
    x, y = uv.T
    z = xyz @ normal
    cast = alpha.reshape(-1) > 0.18
    buffer = np.full((resolution, resolution), -np.inf, "f")
    np.maximum.at(buffer, (y[cast], x[cast]), z[cast])
    depth = maximum_filter(buffer, 3)
    extent = np.linalg.norm(normal @ B, axis=1)
    # PCF compares neighboring blockers against each receiver's actual depth.
    visibility = np.zeros(len(x), "f")
    offsets = [(0.0, 0.0)] if softness == 0 else [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    for i, j in offsets:
        u = (x + round(i * softness)).clip(0, resolution - 1)
        v = (y + round(j * softness)).clip(0, resolution - 1)
        visibility += depth[v, u] <= z + bias + 1.25 * extent
    return visibility / len(offsets)


def light(
    field,
    normals=None,
    *,
    eye=(0, 0, 3),
    source=(-0.4, 0.8, 1),
    tint=(1, 1, 1),
    ambient=0.38,
    diffuse=0.7,
    specular=0.2,
    gloss=45,
    visibility=1.0,
    environment=None,
    reflection=0.0,
):
    """Two-sided diffuse and Blinn highlights, with a callable environment map.

    Prefer authored normals for thick or isotropic marks. Otherwise estimate
    the thinnest axis from each covariance. Pass shadow(...) for visibility.
    """
    xyz, b, rgb, alpha = field

    def unit(q):
        return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)

    view = unit(np.asarray(eye, "f") - xyz)
    if normals is None:
        normals = np.linalg.eigh(b @ b.transpose(0, 2, 1))[1][:, :, 0]
    n = unit(np.broadcast_to(np.asarray(normals, "f"), xyz.shape))

    def dot(x, y):
        return (x * y).sum(axis=1, keepdims=True)

    n = np.where(dot(n, view) < 0, -n, n)
    sun = _unit(source)
    front = dot(n, sun).clip(0, 1)
    half = unit(view + sun)
    spec = dot(n, half).clip(0, 1) ** gloss * (front > 0)
    direct = np.asarray(tint, "f") * np.broadcast_to(
        np.asarray(visibility, "f").reshape(-1, 1), (len(xyz), 1)
    )
    radiance = rgb * ambient + direct * (diffuse * front * rgb + specular * spec)
    if environment is not None:
        ray = 2 * dot(n, view) * n - view
        fresnel = reflection + (1 - reflection) * (1 - dot(n, view).clip(0, 1)) ** 5
        radiance = radiance * (1 - fresnel) + np.asarray(environment(ray), "f") * fresnel
    return xyz, b, radiance.clip(0, 1).astype("f"), alpha
