"""Custom Gaussian animation. Rest arrays are read-only. A frame owns its edits."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch

import cinema
import isolation
import raster
from kinetics import Player
from plyio import read_ply
from regions import get
from splats import Camera, DC


class Field(NamedTuple):
    xyz: np.ndarray
    B: np.ndarray
    rgb: np.ndarray
    a: np.ndarray

    def copy(self):
        return Field(*(v.copy() for v in self))

    def select(self, indices):
        return Field(*(v[indices].copy() for v in self))


def join(*parts):
    """Combine complete Gaussian fields. Dynamic counts are supported."""
    if not parts:
        raise ValueError("Supply one or more fields")
    return Field(*(np.concatenate(a, axis=0) for a in zip(*(Field(*p) for p in parts))))


@dataclass
class Frame:
    field: tuple
    camera: Camera | None = None
    background: tuple | None = None
    blur: float | None = None


def locate(project):
    path = Path(project)
    if (path / "current.json").is_file():
        from workflow import take_path

        path = take_path(path, get(path / "current.json")["take"])
    if not (path / "camera.json").is_file() or not any(
        (path / name).is_file() for name in ("scene.ply", "after.ply")
    ):
        raise ValueError(
            "Pass a Studio project or take with camera.json and scene.ply or after.ply"
        )
    return path


def _arrays(xyz, B, sh, alpha):
    return Field(
        xyz.detach().numpy().copy(),
        B.detach().numpy().copy(),
        (sh.detach().numpy()[:, 0] * DC + 0.5).clip(0.0, None),
        torch.sigmoid(alpha.detach()[:, 0]).numpy(),
    )


class Scene:
    """Open a single-image take or a folder with scene.ply, camera.json and optional rig.npz.

    Direction uses diffuse RGB. For SH-aware view synthesis see splats.render.
    Coordinates and time are independent of the selected output resolution.
    """

    @torch.no_grad()
    def __init__(self, project):
        self.folder = locate(project)
        self._player = self._rig = None
        self.ply = self.folder / "scene.ply"
        self.candidates, self._regions = [], None
        self.actions, self.masks, self.ranges, self.spans = [], [], [], []
        if (self.folder / "motion.json").is_file():
            p = self._player = Player(self.folder)
            self.cam, self.config = p.cam, p.cfg
            self._cloud = p.c
            self.actions = p.info["actions"]
            self.field = _arrays(p.c.xyz, p.rest, p.c.sh, p.c.alpha)
            with np.load(self.folder / "layers.npz", allow_pickle=False) as layers:
                self.pixel = layers["pixel"].copy()
                if "candidates" in layers:
                    self.candidates = p.info["candidates"]
                    self._regions = layers["candidates"]
                    if self._regions.shape != (
                        len(self.candidates),
                        (self.cam.width * self.cam.height + 7) // 8,
                    ):
                        raise ValueError("Invalid saved candidate masks")
            self.parts = p.info["parts"]
        else:
            self.cam, self.config = cinema.read_camera(self.folder / "camera.json")
            if (self.folder / "after.ply").is_file():
                self.ply = self.folder / "after.ply"
            c = self._cloud = read_ply(self.ply)
            self.field = _arrays(c.xyz, c.factors(), c.sh, c.alpha)
            if (self.folder / "rig.npz").exists():
                self._rig = cinema.read_rig(self.folder / "rig.npz", len(c))
            self.pixel = np.full(len(c), -1, np.int64)
            self.parts = []
        self.xyz, self.B, self.rgb, self.a = self.field
        self.w, self.h, self.fx, self.fy = self.cam.width, self.cam.height, self.cam.fx, self.cam.fy
        self.bg = tuple(self.config["background"])
        self.blur = float(self.config["blur"])
        self.uv, self.depth = self.project(self.xyz, depth=True)
        self.mask = np.zeros((self.h, self.w), bool)
        for i, action in enumerate(self.actions):
            lo, hi = action["start"], action["end"]
            self.ranges.append((lo, hi))
            self.spans.append(self._player.span(i))
            ids = self.pixel[lo:hi]
            m = np.zeros_like(self.mask)
            m.ravel()[ids[ids >= 0]] = True
            self.masks.append(m)
            self.mask |= m
        ref = self.folder / "reference.png"
        if ref.exists():
            with Image.open(ref) as src:
                self.ref = np.asarray(src.convert("RGB"), dtype="f") / 255.0
            if self.ref.shape != (self.h, self.w, 3):
                raise ValueError("Reference resolution and camera do not match")
        else:
            self.ref = self.render(self.field)
        for a in (*self.field, self.pixel, self.uv, self.depth, self.mask, *self.masks, self.ref):
            a.setflags(write=False)

    def region(self, region_id):
        """Unpack an independent reference-sized mask using the ID on regions.png."""
        for i, row in enumerate(self.candidates):
            if row["id"] == region_id:
                bits = np.unpackbits(self._regions[i], count=self.w * self.h)
                return bits.reshape(self.h, self.w).view(bool)
        raise ValueError(f"Unknown region {region_id}. Check s.candidates on this take.")

    def rest(self):
        return self.field.copy()

    @torch.no_grad()
    def pose(self, t):
        if self._player is not None:
            p = self._player
            return _arrays(*p.pose(t), p.sh, p.alpha)
        if self._rig is None:
            return self.rest()
        c = self._cloud
        return _arrays(*cinema.pose_at(c, self._rig, t % 1.0), c.sh, c.alpha)

    def project(self, xyz, *, depth=False):
        m = np.asarray(self.cam.world_to_camera, "f")
        q = np.asarray(xyz, "f") @ m[:3, :3].T + m[:3, 3]
        uv = q[..., :2].copy()
        if self.cam.projection == "perspective":
            uv /= np.maximum(q[..., 2:3], self.cam.near)
        uv *= [self.cam.fx, self.cam.fy]
        uv += [self.cam.cx, self.cam.cy]
        return (uv, q[..., 2]) if depth else uv

    def unproject(self, uv, z):
        """Intersection with a world-Z plane. Use cam.unproject for camera-space depth."""
        uv = np.asarray(uv, "f").reshape(-1, 2)
        z = np.broadcast_to(np.asarray(z, "f").ravel(), (len(uv),))
        p = self.cam.unproject(uv, np.ones(len(uv)))
        m = np.asarray(self.cam.world_to_camera)
        if self.cam.projection == "perspective":
            delta = p + m[:3, 3] @ m[:3, :3]
        else:
            delta = np.broadcast_to(m[2, :3], p.shape)
        if np.any(abs(delta[:, 2]) < 1.0e-8):
            raise ValueError("Ray parallel to world-Z plane. Use cam.unproject with optical depth.")
        return (p + delta * ((z - p[:, 2]) / delta[:, 2])[:, None]).astype("f")

    def camera(self, t):
        tilt = self._player.info["tilt"] if self._player else 0.0
        return cinema.orbit(
            self.cam,
            t,
            arc=self.config["arc"],
            tilt=tilt,
            target=self.config["target"],
            up=self.config["up"],
        )

    def render(self, field, *, camera=None, device="cpu"):
        spec = field if isinstance(field, Frame) else Frame(field)
        return raster.draw(
            spec.field,
            camera or spec.camera or self.cam,
            self.bg if spec.background is None else spec.background,
            device=device,
            blur=self.blur if spec.blur is None else spec.blur,
        )

    def isolate(self, include, exclude, **options):
        return isolation.select(self.ref, include, exclude, **options)

    def layer(self, mask, *, z=0.0, color=None, radius=0.55, opacity=0.97):
        """Make a flat or depth-varying field at the selected reference pixels."""
        m = np.asarray(mask, bool)
        if m.shape != (self.h, self.w) or not m.any():
            raise ValueError("Expected a nonempty reference-sized mask")
        y, x = np.where(m)
        xyz = self.unproject(np.column_stack((x + 0.5, y + 0.5)), np.broadcast_to(z, m.shape)[m])
        rgb = np.broadcast_to(self.ref if color is None else color, self.ref.shape)[m].astype("f")
        a = np.broadcast_to(opacity, m.shape)[m].astype("f")
        _, depth = self.project(xyz, depth=True)
        if np.any(depth <= self.cam.near):
            raise ValueError("Selected pixels are behind or too close to the camera")
        size = depth if self.cam.projection == "perspective" else np.ones_like(depth)
        mtx = np.asarray(self.cam.world_to_camera, "f")[:3, :3]
        axes = mtx.T @ np.diag(
            np.array([radius / self.fx, radius / self.fy, 0.36 * radius / self.fx], "f")
        )
        return Field(xyz, size[:, None, None] * axes, rgb, a)

    def visibility(self, field, others, *, camera=None, device="cpu"):
        """Fraction of a group's projected opacity left after adding occluders.

        Accounts for overlap and depth sorting. Returns zero if off camera.
        Pass the groups at the same phase and camera. Ties draw `field` first.
        """
        white = Field(*field)._replace(rgb=np.ones_like(field[2]))
        black = Field(*others)._replace(rgb=np.zeros_like(others[2]))

        def mass(points):
            return float(
                raster.draw(points, camera or self.cam, device=device, blur=self.blur)[:, :, 0].sum(
                    dtype=np.float64
                )
            )

        full = mass(white)
        return min(1.0, mass(join(white, black)) / full) if full else 0.0

    def background(self, remove, *, z=None, grow=1, behind=None):
        """Repair a clean plate. Optionally set its depth behind sampled 3D poses.

        With behind=, supply an iterable of fields spanning the expected motion.
        The placement applies in the reference camera. Recheck moving cameras.
        """
        if behind is not None:
            if z is not None:
                raise ValueError("Choose z or behind, not both")
            axis = np.asarray(self.cam.world_to_camera, "f")[2]
            far = None
            for xyz, B, _, _ in behind:
                if not len(xyz):
                    continue
                depth = xyz @ axis[:3] + axis[3]
                spread = np.linalg.norm(axis[:3] @ B, axis=1)
                edge = float(np.max(depth + 3 * spread))
                if not np.isfinite(edge):
                    raise ValueError("Nonfinite foreground depth")
                far = edge if far is None else max(far, edge)
            if far is None or far <= self.cam.near or far * 1.02 >= self.cam.far:
                raise ValueError("No room behind the supplied fields in this camera")
            y, x = np.indices((self.h, self.w), dtype="f")
            uv = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5))
            z = self.cam.unproject(uv, np.full(len(uv), far * 1.02, "f"))[:, 2].reshape(y.shape)
        elif z is None:
            z = -0.4
        from scipy.ndimage import binary_dilation
        from repair import restore

        hole = np.asarray(remove, bool)
        if hole.shape != (self.h, self.w) or grow < 0:
            raise ValueError("Use a reference-sized mask and a nonnegative expansion")
        clean = restore(self.ref, binary_dilation(hole, iterations=grow) if grow else hole)
        return self.layer(np.ones_like(hole), z=z, color=clean)
