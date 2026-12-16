"""Replay the saved static field, articulated rig, continuous deformations and emitters."""

from pathlib import Path
import math
import torch
import numpy as np
from splats import Cloud, render, pixels, DC
from motion import transforms, skin
from cinema import read_camera, read_rig, orbit, turn
from plyio import read_ply
from regions import digest, get
from assembly import check_rig, subset

TAU = math.tau


def normalized(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def plume(info, t):
    """Loop deterministic 3D particles along ballistic or buoyant paths. Fade before wrap."""
    a = info["motion"]
    n = info["count"]
    amp = info["strength"]
    p = np.random.default_rng(info["seed"]).uniform(-1, 1, (n, 9))
    u = (0.5 * p[:, 0] + 0.5 + t * info["cycles"] + info["phase"] / TAU) % 1.0
    width, height, px = info["extent"]
    r = np.array(info["origin"])
    fade = np.minimum(1, u * 9) * np.minimum(1, (1 - u) * 6)
    if a == "spray":
        speed = height * (0.2 + 0.22 * (1 + p[:, 1])) * amp
        x = width * (0.5 * p[:, 3] + 0.33 * p[:, 4] * u * amp)
        y = 4 * speed * u * (1 - u)
        z = height * 0.1 * (p[:, 6] + p[:, 5] * u)
        v = np.stack(
            [width * 0.33 * p[:, 4] * amp, 4 * speed * (1 - 2 * u), height * 0.1 * p[:, 5]], 1
        )
        size = px * (0.55 + 0.3 * p[:, 7])
        ratio = 2.6
        alpha = 0.68
    elif a == "snow":
        x = width * (0.48 * p[:, 1] + 0.06 * np.sin(p[:, 4] * 4 + u * TAU))
        y = height * (0.5 - u)
        z = width * p[:, 2] * 0.12
        v = np.stack(
            [0.06 * TAU * width * np.cos(p[:, 4] * 4 + u * TAU), np.full(n, -height), np.zeros(n)],
            1,
        )
        size = px * (0.92 + 0.45 * p[:, 7]) * amp
        ratio = 1.25
        alpha = 0.8
    else:
        mist = a == "mist"
        speed = height * (0.85 + 0.3 * p[:, 3]) * amp
        s = TAU * (u * 1.1 + p[:, 4])
        drift = width * (0.15 * p[:, 2] + 0.08)
        x = width * p[:, 1] * (0.19 + 0.19 * u) + u * drift + 0.07 * width * np.sin(s) * u
        y = speed * u
        z = width * p[:, 7] * (0.04 + 0.09 * u)
        v = np.stack(
            [
                width * p[:, 1] * 0.19
                + drift
                + 0.07 * width * (np.sin(s) + u * 1.1 * TAU * np.cos(s)),
                speed,
                0.09 * width * p[:, 7],
            ],
            1,
        )
        size = (px * (2.8 + 6 * u) if mist else px * 0.7) * (1 + 0.28 * p[:, 5])
        ratio = 1.33 if mist else 2.5
        alpha = 0.08 if mist else 0.92
    pts = r + np.stack([x, y, z], 1)
    ax = normalized(v)
    second = normalized(np.cross(ax, [0, 0, 1]))
    B = np.stack([ax * ratio, second, np.cross(ax, second)], axis=2) * size[:, None, None]
    return (
        pts.astype("f"),
        B.astype("f"),
        (fade * alpha * (0.8 + 0.19 * p[:, 8])).clip(1e-5, 0.98).astype("f"),
    )


def effect_cloud(info):
    from scipy.spatial.transform import Rotation

    p, B, alpha = plume(info, 0.0)
    s = np.linalg.norm(B, axis=1)
    q = np.roll(Rotation.from_matrix(B / s[:, None, :]).as_quat(), 1, axis=1)
    return Cloud.rgb(p, s, info["rgb"], alpha, q, degree=0)


def continuous(pts, par, t):
    """Return world-space position and analytic derivative of a deformation in rest space."""
    mode = par["motion"]
    a = par["strength"]
    w, h = par["world_size"]
    if mode == "swim" and "spine" in par:
        from spine import bend

        return bend(pts, par, t)
    q = pts - pts.new_tensor(par["center"])
    x, y = q[:, 0] / w, q[:, 1] / h
    t1 = TAU * par["cycles"] * t * par.get("direction", 1)
    phase = par["phase"]
    p = pts.clone()
    J = torch.eye(3, dtype=pts.dtype).expand(len(pts), 3, 3).clone()

    # Evaluate absolute offsets from rest. Subtract the zero pose, including spatial phase.
    def field(k):
        return torch.sin(k + phase + t1) - torch.sin(k + phase), torch.cos(
            k + phase + t1
        ) - torch.cos(k + phase)

    if mode == "sway":
        u = y + 0.5
        k = 2.0 * x + 0.83 * u
        s, c = field(k)
        gain = h * 0.047 * a
        p[:, 0] += gain * s * u.square()
        J[:, 0, 0] += 2 * gain * c * u.square() / w
        J[:, 0, 1] += gain * (u * 2 * s + 0.83 * c * u.square()) / h
        p[:, 2] += gain * 0.32 * s * u.square()
        J[:, 2, 0] += 0.32 * (J[:, 0, 0] - 1)
        J[:, 2, 1] += 0.32 * J[:, 0, 1]
    elif mode == "wave":
        for i, (kx, ky, gain) in enumerate(((21.0, 8.0, 1.0), (-9.0, 15.0, 0.52))):
            k = kx * x + ky * y
            s, c = field(k)
            z = gain * a * 0.009 * min(w, h * 2)
            for j, f in ((1, 0.72), (2, 1.0), (0, 0.24 if i else -0.22)):
                p[:, j] += f * z * s
                J[:, j, 0] += f * z * c * kx / w
                J[:, j, 1] += f * z * c * ky / h
    elif mode == "swim":
        major = int(h > w)
        minor = 1 - major
        u = (x, y)[major] * par.get("direction", 1)
        length = max(w, h)
        s, c = field(5.2 * u)
        z = 0.065 * a * length
        p[:, minor] += s * z * (u + 0.55) ** 2
        J[:, minor, major] += (
            par.get("direction", 1) * z / length * (5.2 * c * (u + 0.55) ** 2 + 2 * (u + 0.55) * s)
        )
        p[:, major] += length * a * 0.083 * math.sin(TAU * t) * par.get("direction", 1)
        p[:, 2] += 0.28 * s * z
        J[:, 2, major] += 0.28 * c * z * 5.2 / length * par.get("direction", 1)
    elif mode in ("stream", "smoke"):
        k = (10 if mode == "stream" else -5) * y + 3 * x
        s, c = field(k)
        gain = a * (0.008 if mode == "stream" else 0.016)
        for j, length in ((0, 0.49 * w), (1, h), (2, 0.23 * h)):
            p[:, j] += gain * s * length
            J[:, j, 0] += gain * c * length * 3 / w
            J[:, j, 1] += gain * c * length * (10 if mode == "stream" else -5) / h
    elif mode == "breathe":
        s = math.sin(t1 + phase) - math.sin(phase)
        p[:, 1] += (q[:, 1] + 0.5 * h) * 0.036 * a * s
        p[:, 0] += q[:, 0] * 0.015 * a * s
        J[:, 1, 1] += 0.036 * a * s
        J[:, 0, 0] += 0.015 * a * s
    else:
        raise ValueError("Unknown warp " + mode)
    return p, J


class Player:
    """Only transform bound marks. Evaluate every frame from rest and keep the PLY immutable."""

    @torch.no_grad()
    def __init__(self, folder, *, check=True, device="cpu"):
        self.device = device
        self.folder = Path(folder)
        self.info = get(self.folder / "motion.json")
        if self.info.get("version") != 1:
            raise ValueError("Unsupported motion format")
        if check:
            for name in ("scene.ply", "camera.json", "rig.npz", "layers.npz"):
                if self.info["sha256"][name] != digest(self.folder / name):
                    raise ValueError(
                        f"{name} differs from this rig. Rebuild preview before export."
                    )
        self.cam, self.cfg = read_camera(self.folder / "camera.json")
        self.c = read_ply(self.folder / "scene.ply")
        self.joints, ids, w = read_rig(self.folder / "rig.npz", len(self.c))
        check_rig((self.joints, ids, w), len(self.c))
        self.idx = torch.where(((ids != 0) & (w > 0)).any(1))[0]
        self.ids = ids[self.idx]
        self.w = w[self.idx]
        self.rest = self.c.factors()
        self.xy = self.c.xyz.detach().clone()
        self.B = self.rest.clone()
        self.sh = self.c.sh.detach().clone()
        self.alpha = self.c.alpha.detach().clone()
        self.effects = self.info["effects"]
        for entry in self.effects:
            if not 0 <= entry["start"] < entry["end"] <= len(self.c):
                raise ValueError("Invalid effect span")
        self.dynamic = subset(self.c, self.idx) if len(self.idx) else None

    @torch.no_grad()
    def pose(self, phase):
        t = float(phase) % 1.0
        mats = transforms(self.joints, t)
        if self.dynamic is not None:
            xyz, b = skin(self.dynamic, mats, self.ids, self.w)
            self.xy[self.idx] = xyz
            self.B[self.idx] = b
        for item in self.effects:
            s = slice(item["start"], item["end"])
            k = item["motion"]
            if k in ("spray", "mist", "snow", "sparks"):
                xyz, b, alpha = plume(item, t)
                pos, fac = torch.from_numpy(xyz), torch.from_numpy(b)
                self.alpha[s, 0] = torch.logit(torch.from_numpy(alpha))
            elif k == "glow":
                a = item["phase"]
                value = 0.5 * (math.sin(TAU * item["cycles"] * t + a) + 1)
                strength = (value**2 - (0.5 * (math.sin(a) + 1)) ** 2) * item["strength"]
                rgb = self.c.sh[s, 0] * DC + 0.5
                self.sh[s, 0] = ((rgb + strength * (0.13 + 0.53 * rgb)).clamp(0, 1) - 0.5) / DC
                continue
            else:
                pos, J = continuous(self.c.xyz[s], item, t)
                fac = J @ self.rest[s]
                if k in ("stream", "wave"):
                    # Vary a weak reflection with the change of surface slope. The original
                    # radiance is unchanged at rest and the Jacobian also moves the ellipsoids.
                    slope = (
                        J[:, 2, 0] + 0.7 * J[:, 2, 1]
                        if k == "wave"
                        else 0.45 * J[:, 0, 1] + J[:, 1, 1] - 1
                    )
                    scale = 0.19 if k == "wave" else 0.28
                    rgb = self.c.sh[s, 0] * DC + 0.5
                    lit = rgb + scale * torch.tanh(slope[:, None] * 2.25) * (0.34 + 0.68 * rgb)
                    self.sh[s, 0] = (lit.clamp(0, 1) - 0.5) / DC
            if item.get("joint"):
                tr = mats[item["joint"]]
                pos = pos @ tr[:3, :3].T + tr[:3, 3]
                fac = tr[:3, :3] @ fac
            self.xy[s] = pos
            self.B[s] = fac
        return self.xy, self.B

    @torch.no_grad()
    def frame(
        self,
        phase,
        *,
        camera=None,
        arc=None,
        tilt=None,
        yaw=None,
        pitch=0.0,
        lock=False,
        mask=False,
        only=None,
    ):
        cam = camera or self.cam
        common = {"target": self.cfg["target"], "up": self.cfg["up"]}
        if yaw is None:
            cam = orbit(
                cam,
                0 if lock else phase,
                arc=self.cfg["arc"] if arc is None else arc,
                tilt=self.info["tilt"] if tilt is None else tilt,
                **common,
            )
        else:
            cam = turn(cam, math.radians(yaw), math.radians(pitch), **common)
        pose = self.pose(phase)
        opts = dict(sh=self.sh, alpha=self.alpha)
        if only is not None:
            lo, hi = self.span(only)

            def isolated(rest, changed):
                block = rest.clone()
                block[lo:hi] = changed[lo:hi]
                return block

            pose = isolated(self.c.xyz, self.xy), isolated(self.rest, self.B)
            opts = dict(sh=isolated(self.c.sh, self.sh), alpha=isolated(self.c.alpha, self.alpha))
        bg = self.cfg["background"]
        if mask:
            opts["sh"] = torch.full_like(self.sh, 0.5 / DC)
            bg = [0.0, 0.0, 0.0]
        if opts["sh"].shape[1] == 1:
            # Single-view takes use diffuse DC colors. Preserve any radiance
            # above one until after compositing, exactly as in splats.render.
            from raster import draw

            rgb = (0.5 + DC * opts["sh"][:, 0]).clamp_min(0)
            field = (*pose, rgb, opts["alpha"][:, 0].sigmoid())
            return pixels(
                draw(
                    tuple(v.detach().numpy() for v in field),
                    cam,
                    bg,
                    blur=self.cfg["blur"],
                    device=self.device,
                )
            )
        if self.device != "cpu":
            raise ValueError("Use CPU for spherical harmonics")
        return pixels(render(self.c, cam, bg, pose=pose, blur=self.cfg["blur"], **opts))

    def span(self, index):
        """Include attached generated returns, but exclude independent child layers."""
        items = self.info["actions"]
        if not 0 <= index < len(items):
            raise ValueError("Invalid layer number")
        return items[index]["start"], items[index + 1]["start"] if index + 1 < len(items) else len(
            self.c
        )

    @torch.no_grad()
    def snapshot(self, phase):
        from motion import snapshot

        cloud = snapshot(self.c, self.pose(phase))
        cloud.sh.copy_(self.sh)
        cloud.alpha.copy_(self.alpha)
        return cloud
