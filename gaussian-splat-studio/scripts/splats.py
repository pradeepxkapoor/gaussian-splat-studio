"""A small CPU 3DGS implementation. World coordinates are right-handed.
Camera coordinates are right, down, forward. Pixel centres are (x+.5,y+.5).
"""

from dataclasses import dataclass, replace
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tiles import AlphaOver

DC = 0.28209479177387814
K1 = 0.4886025119029199


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera: list
    projection: str = "perspective"
    near: float = 0.01
    far: float = 1e5

    def __post_init__(self):
        if not isinstance(self.width, int) or not isinstance(self.height, int):
            raise ValueError("Expected integer dimensions")
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy, self.near, self.far]).all():
            raise ValueError("Nonfinite camera parameter")
        if self.projection not in ("orthographic", "perspective"):
            raise ValueError("Use perspective or orthographic")
        if min(self.width, self.height, self.fx, self.fy, self.near) <= 0 or self.near >= self.far:
            raise ValueError("Invalid camera extent")
        m = np.asarray(self.world_to_camera)
        if (
            m.shape != (4, 4)
            or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-5)
        ):
            raise ValueError("Expected a 4 x 4 world_to_camera matrix")
        R = m[:3, :3]
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
            raise ValueError("Use a proper rotation with right, down, forward rows")

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def resized(self, w, h):
        sx, sy = w / self.width, h / self.height
        return replace(
            self,
            width=w,
            height=h,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )

    def unproject(self, uv, z):
        uv = (np.asarray(uv) - [self.cx, self.cy]) / [self.fx, self.fy]
        z = np.asarray(z)[..., None]
        xy = uv * z if self.projection == "perspective" else uv
        m = np.asarray(self.world_to_camera)
        return (np.concatenate([xy, z], -1) - m[:3, 3]) @ m[:3, :3]

    @classmethod
    def look_at(cls, eye, target, up, w, h, *, fov=46, span=None):
        """Give a vertical fov in degrees or an orthographic vertical span."""
        eye = np.asarray(eye, dtype=float)

        def unit(x):
            if np.linalg.norm(x) < 1e-10:
                raise ValueError("Degenerate camera frame")
            return x / np.linalg.norm(x)

        forward = unit(np.asarray(target) - eye)
        right = unit(np.cross(forward, up))
        m = np.eye(4)
        m[:3, :3] = np.stack([right, np.cross(forward, right), forward])
        m[:3, 3] = -m[:3, :3] @ eye
        f = h / span if span else 0.5 * h / math.tan(math.radians(fov) * 0.5)
        return cls(
            w, h, f, f, 0.5 * w, 0.5 * h, m.tolist(), "orthographic" if span else "perspective"
        )


def rotation(q):
    """Scalar-first unit quaternions to local-to-world column frames."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def sh_basis(d, degree):
    """Real SH in 3DGS order. d is a unit vector from eye to centre."""
    x, y, z = d.unbind(-1)
    out = [torch.full_like(x, DC)]
    if degree >= 1:
        out += [-K1 * y, K1 * z, -K1 * x]
    if degree >= 2:
        u, v, t = x * x, y * y, z * z
        out += [
            1.09254843059 * x * y,
            -1.09254843059 * y * z,
            0.31539156525 * (2 * t - u - v),
            -1.09254843059 * x * z,
            0.5462742153 * (u - v),
        ]
    if degree >= 3:
        out += [
            -0.5900435899 * y * (3 * u - v),
            2.8906114426 * x * y * z,
            -0.4570457995 * y * (4 * t - u - v),
            0.3731763326 * z * (2 * t - 3 * u - 3 * v),
            -0.4570457995 * x * (4 * t - u - v),
            1.4453057213 * z * (u - v),
            -0.5900435899 * x * (u - 3 * v),
        ]
    return torch.stack(out, dim=-1)


class Cloud(torch.nn.Module):
    """Unconstrained parameters, N x K x 3 SH (including DC)."""

    names = ("xyz", "log_s", "rot", "alpha", "sh")

    def __init__(self, xyz, log_s, rot, alpha, sh):
        super().__init__()
        n = len(xyz)
        for key, data, shape in zip(
            self.names, (xyz, log_s, rot, alpha, sh), ((n, 3), (n, 3), (n, 4), (n, 1), (n, -1, 3))
        ):
            val = torch.as_tensor(data)
            if val.dtype not in (torch.float32, torch.float64):
                val = val.float()
            if n == 0 or not torch.isfinite(val).all():
                raise ValueError("Empty cloud or nonfinite " + key)
            setattr(self, key, torch.nn.Parameter(val.detach().reshape(shape).contiguous()))
        if self.sh.shape[1] not in (1, 4, 9, 16):
            raise ValueError("Expected SH degree 0, 1, 2 or 3")
        if (self.rot.norm(dim=-1) < 1e-9).any():
            raise ValueError("Degenerate quaternion")

    @property
    def degree(self):
        return math.isqrt(self.sh.shape[1]) - 1

    def __len__(self):
        return len(self.xyz)

    @classmethod
    def rgb(cls, xyz, widths, rgb, opacity=0.6, q=(1, 0, 0, 0), degree=1):
        n = len(xyz)
        if degree not in range(4):
            raise ValueError("Choose degree 0 to 3")

        def field(x, d):
            a = torch.as_tensor(x, dtype=torch.float32)
            if d == 1 and a.ndim == 1 and len(a) == n:
                a = a[:, None]
            return a.expand(n, d).clone()

        sh = torch.zeros(n, (degree + 1) ** 2, 3)
        sh[:, 0] = (field(rgb, 3) - 0.5) / DC
        return cls(
            field(xyz, 3),
            field(widths, 3).log(),
            field(q, 4),
            torch.logit(field(opacity, 1), eps=1e-6),
            sh,
        )

    def factors(self):
        return rotation(self.rot) * self.log_s.exp().unsqueeze(1)

    def covariance(self):
        f = self.factors()
        return f @ f.transpose(1, 2)


def project(
    cloud, camera, *, blur=0.3, compensate=False, degree=None, pose=None, sh=None, alpha=None
):
    """Compute mean and inverse screen covariance. blur is variance in pixels².
    Optional pose is (world centres, deformed 3 x 3 covariance factors).
    """
    if blur < 0:
        raise ValueError("Negative pixel variance")
    xyz, B = (cloud.xyz, cloud.factors()) if pose is None else pose
    V = xyz.new_tensor(camera.world_to_camera)
    R = V[:3, :3]
    p = xyz @ R.T + V[:3, 3]
    x, y, z = p.unbind(-1)
    valid = (z > camera.near) & (z < camera.far)
    fx, fy = camera.fx, camera.fy
    if camera.projection == "perspective":
        iz = torch.where(valid, z, torch.ones_like(z)).reciprocal()
        u, v = x * iz, y * iz
        # J_camera R B, where J_camera has rows (fx/z,0,-fx*x/z²), etc.
        C = R @ B
        a = (C[:, 0] - u[:, None] * C[:, 2]) * (fx * iz)[:, None]
        b = (C[:, 1] - v[:, None] * C[:, 2]) * (fy * iz)[:, None]
        d = F.normalize(p @ R, dim=1)
    else:
        u, v = x, y
        C = R[:2] @ B
        a, b = fx * C[:, 0], fy * C[:, 1]
        d = R[2:3]
    uv = torch.stack((u * fx + camera.cx, v * fy + camera.cy), -1)
    xx, yy, xy = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    det0 = xx * yy - xy.square()
    xx, yy = xx + blur, yy + blur
    det = (xx * yy - xy.square()).clamp_min(1e-14)
    conic = torch.stack((yy / det, -xy / det, xx / det), -1)
    alpha = cloud.alpha if alpha is None else alpha
    sh = cloud.sh if sh is None else sh
    if alpha.shape != cloud.alpha.shape or sh.shape != cloud.sh.shape:
        raise ValueError("Override arrays must match the field")
    opacity = alpha[:, 0].sigmoid() * valid.to(xyz.dtype)
    if compensate:
        opacity = opacity * (det0.clamp_min(1e-15) / det).clamp(max=1).sqrt()
    k = cloud.degree if degree is None else min(degree, cloud.degree)
    if k == 0:
        rgb = 0.5 + DC * sh[:, 0]
    else:
        basis = sh_basis(d, k)
        rgb = 0.5 + (sh[:, : basis.shape[1]] * basis[..., None]).sum(1)
    packed = torch.cat((uv, conic, opacity[:, None], rgb.clamp_min(0)), 1)
    return packed, z


def render(cloud, camera, bg=(0.0, 0.0, 0.0), *, cutoff=1 / 255, stop=1e-4, trace=False, **options):
    packed, z = project(cloud, camera, **options)
    if trace and packed.requires_grad:
        packed.retain_grad()
    im = AlphaOver.apply(packed, z, camera.width, camera.height, bg, float(cutoff), float(stop))
    return (im, packed) if trace else im


def pixels(rgb):
    a = rgb.detach().cpu().numpy() if torch.is_tensor(rgb) else rgb
    return np.rint(np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)


def save_image(path, rgb):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(pixels(rgb)).save(path)
