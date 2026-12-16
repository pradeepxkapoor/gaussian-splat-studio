"""Small procedural surface sampler. Coordinates are right-handed, Y up."""

# Set CPU thread limits and a writable cache before importing native libraries.
# ruff: noqa: E402
from pathlib import Path
from runtime import configure

configure()
import numpy as np
from scipy.spatial.transform import Rotation
from splats import Cloud, render, save_image
from motion import Joint
from cinema import pose_at, save_rig, save_camera
from plyio import write_ply
import torch

TAU = 2 * np.pi


def unit(vec):
    return vec / np.maximum(1e-12, np.linalg.norm(vec, axis=-1, keepdims=True))


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def basis(axis):
    z = unit(np.asarray(axis, dtype=float))
    if np.linalg.norm(z) < 0.99:
        raise ValueError("Empty axis")
    x = unit(np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [0, 0, 1], z))
    return x, np.cross(z, x), z


class Studio:
    """Each sample receives a proper frame, three radii, colour and two joints.
    Pass a joint index, or (first,second,weight_of_second) to bind.
    """

    def __init__(self, density=55, seed=7):
        if not 4 <= density <= 200:
            raise ValueError("Choose a surface density between 4 and 200")
        self.density = density
        self.rng = np.random.default_rng(seed)
        self.chunks = []
        self.joints = []

    def joint(self, pivot, axis, **settings):
        self.joints.append(
            Joint(tuple(float(v) for v in pivot), tuple(float(v) for v in axis), **settings)
        )
        return len(self.joints)

    def surface(
        self, fn, nu, nv, colour, *, bind=0, opacity=0.87, light=1.0, soft=0.565, jitter=0.39
    ):
        """fn(u,v) returns [...,3] positions for u,v in [0,1]. Order u,v for
        outward normals. A callable colour gets u,v,point,normal arrays.
        """
        nu, nv = max(3, round(nu)), max(3, round(nv))
        if nu * nv > 500000:
            raise ValueError("Use fewer samples per patch")
        v, u = np.indices((nv, nu), dtype=float).reshape(2, -1)
        u = (u + 0.5 + jitter * (self.rng.random(u.shape) - 0.5)) / nu
        v = (v + 0.5 + jitter * (self.rng.random(v.shape) - 0.5)) / nv

        def tangent(i):
            delta = 0.04 / (nu if i == 0 else nv)
            a, b = np.clip((u if i == 0 else v)[None] + np.array([[-delta], [delta]]), 0, 1)
            step = fn(b, v) - fn(a, v) if i == 0 else fn(u, b) - fn(u, a)
            return step / ((b - a) * (nu if i == 0 else nv))[:, None]

        p = fn(u, v)
        du, dv = tangent(0), tangent(1)
        n = unit(np.cross(du, dv))
        # SVD retains skew on doubly-curved patches.
        factors = np.stack([du, dv, 0.3 * n / self.density], axis=2)
        R, s, _ = np.linalg.svd(factors)
        R[:, :, 2] *= np.where(np.linalg.det(R) < 0, -1, 1)[:, None]
        q = np.roll(Rotation.from_matrix(R).as_quat(), 1, axis=1)
        widths = s.clip(0.14 / self.density) * soft
        if isinstance(colour, str):
            code = colour.removeprefix("#")
            if len(code) != 6 or not all(c in "0123456789aAbBcCdDeEfF" for c in code):
                raise ValueError("Expected #RRGGBB or numeric RGB")
            colour = np.array(list(bytes.fromhex(code))) / 255.0
        rgb = colour(u, v, p, n) if callable(colour) else np.asarray(colour)
        key = np.maximum(0.0, n @ unit(np.array([-0.54, 0.9, 0.48])))
        rim = np.maximum(0.0, n @ unit(np.array([0.6, 0.2, -0.65])))
        brightness = 0.29 + 0.74 * key + 0.39 * rim + 0.12 * n[:, 1]
        brightness += self.rng.normal(0, 0.088, len(p))
        shine = np.maximum(0.0, n @ unit(np.array([-0.27, 0.65, 0.7]))) ** 27
        rgb = (
            np.broadcast_to(rgb, p.shape) * (1 + light * (brightness - 1))[:, None]
            + light * 0.41 * shine[:, None]
        )
        k = bind(u, v) if callable(bind) else bind
        a, b, t = k if isinstance(k, tuple) else (k, 0, 0.0)
        ids = np.stack([np.broadcast_to(x, u.shape) for x in (a, b)], 1)
        if (
            not np.isfinite(ids).all()
            or np.any(ids != np.floor(ids))
            or np.any(ids < 0)
            or np.any(ids > len(self.joints))
        ):
            raise ValueError("Bindings must refer to world 0 or an existing joint")
        ids = ids.astype("i")
        second = np.broadcast_to(t, u.shape)
        if not np.isfinite(second).all() or np.any((second < 0) | (second > 1)):
            raise ValueError("Binding weights must fall in [0,1]")
        weights = np.stack([1 - second, second], 1)
        self.chunks.append((p, widths, q, rgb, np.full((len(p), 1), opacity), ids, weights))

    def sphere(self, centre, radii, colour, **kw):
        radii = np.broadcast_to(np.asarray(radii, float), 3)

        def point(u, v):
            t = np.pi * (v - 0.5)
            r = np.cos(t)
            return centre + radii * xyz(np.cos(TAU * u) * r, np.sin(t), -np.sin(TAU * u) * r)

        size = TAU * max(radii) * self.density
        self.surface(point, max(9, size * 0.84), max(6, size * 0.5), colour, **kw)

    def ring(self, centre, axis, r, tube, colour, **kw):
        a, b, c = basis(axis)

        def point(u, v):
            out = np.cos(TAU * u[:, None]) * a + np.sin(TAU * u[:, None]) * b
            return (
                centre
                + (r + tube * np.cos(TAU * v[:, None])) * out
                + tube * np.sin(TAU * v[:, None]) * c
            )

        self.surface(
            point, max(12, TAU * r * self.density), max(4, TAU * tube * self.density), colour, **kw
        )

    def rod(self, start, end, r, colour, **kw):
        axis = np.subtract(end, start)
        a, b, _ = basis(axis)

        def point(u, v):
            return (
                start
                + v[:, None] * axis
                + r * (a * np.cos(TAU * u[:, None]) + b * np.sin(TAU * u[:, None]))
            )

        self.surface(
            point, max(5, TAU * r * self.density), np.linalg.norm(axis) * self.density, colour, **kw
        )

    def finish(self):
        if not self.chunks:
            raise ValueError("Sample at least one surface")
        p, s, q, c, o, ids, w = (np.concatenate(parts) for parts in zip(*self.chunks))
        cloud = Cloud.rgb(p, s, c, o, q, degree=0)
        return cloud, (
            self.joints,
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(w, dtype=torch.float32),
        )

    @torch.no_grad()
    def save(self, folder, cam, bg=(0.03, 0.07, 0.1), target=(0, 0, 0), blur=0.18):
        dest = Path(folder)
        dest.mkdir(parents=True, exist_ok=True)
        cloud, rig = self.finish()
        pose = pose_at(cloud, rig, 0.0)
        save_image(dest / "still.png", render(cloud, cam, bg, pose=pose, blur=blur))
        write_ply(dest / "scene.ply", cloud)
        save_rig(dest / "rig.npz", *rig)
        save_camera(dest / "camera.json", cam, bg, target=target, blur=blur, arc=None)
        return len(cloud)
