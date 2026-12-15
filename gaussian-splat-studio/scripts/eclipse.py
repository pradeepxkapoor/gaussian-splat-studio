"""Tiny independent RGB-only calibration set. Analytic ray intersections, no splats."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from splats import Camera
from cinema import save_camera

BG = np.array([10, 20, 32]) / 255.0
CENTER = np.array([0.0, 0.14, 0.0])
UP = np.array([0.0, 1.0, 0.0])


def unit(a):
    return a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))


def camera(yaw, pitch, size):
    a, b = np.deg2rad([yaw, pitch])
    eye = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]) * 4.5
    return Camera.look_at(eye, [0.0, 0.0, 0.0], UP, size, size, fov=28.0)


def rgb(cam, dx, dy):
    h, w = cam.height, cam.width
    y, x = np.indices((h, w))
    R = np.asarray(cam.world_to_camera)
    origin = -R[:3, :3].T @ R[:3, 3]
    rays = unit(
        np.stack([(x + dx - cam.cx) / cam.fx, (y + dy - cam.cy) / cam.fy, 1.0 + 0 * x], 2)
        @ R[:3, :3]
    )
    z = np.full((h, w), np.inf)
    normals = np.zeros_like(rays)
    paint = np.zeros_like(rays)
    kind = np.zeros_like(z)
    gold = [0.95, 0.56, 0.195]
    blue = [0.145, 0.47, 0.52]
    base = [0.19, 0.285, 0.345]

    def put(t, N, color, tag=1, mask=True):
        hit = (t > 0) & (t < z) & mask
        paint[hit] = color
        kind[hit] = tag
        z[hit] = t[hit]
        normals[hit] = N if N.ndim == 1 else N[hit]

    def sphere(p, r, c, tag=1):
        rel = origin - p
        b = rays @ rel
        disc = b * b - rel @ rel + r * r
        t = -b - np.sqrt(np.maximum(0.0, disc))
        put(t, (rel + rays * t[..., None]) / r, c, tag, disc > 0)

    def ring(p, axis, r1, r2, c, tag=1):
        D = rays @ axis
        t = (axis @ (p - origin)) / np.where(abs(D) < 1.0e-8, 1.0e-8, D)
        d = np.sum((rays * t[..., None] + (origin - p)) ** 2, axis=2)
        put(t, axis * np.sign(axis @ (origin - p)), c, tag, (d >= r1 * r1) & (d <= r2 * r2))

    def drum(top, bottom, r, c):
        b = origin[0] * rays[..., 0] + origin[2] * rays[..., 2]
        a = 1.0 - rays[..., 1] ** 2
        disc = b * b - a * (origin[0] ** 2 + origin[2] ** 2 - r * r)
        t = (-b - np.sqrt(np.maximum(0.0, disc))) / a
        n = origin + rays * t[..., None]
        inside = (n[..., 1] < top) & (n[..., 1] > bottom) & (disc > 0)
        n[..., 1] = 0.0
        put(t, n / r, c, 1, inside)
        ring(np.array([0.0, top, 0.0]), UP, 0.0, r, c)

    axis = unit(np.array([-0.36, 0.92, 0.18]))
    east = unit(np.cross(axis, [0.0, 0.0, 1.0]))
    other = np.cross(axis, east)
    sphere(CENTER, 0.53, blue, 2)
    for r1, r2, col in [
        (0.623, 0.645, gold),
        (0.674, 0.767, [0.95, 0.78, 0.47]),
        (0.778, 0.79, gold),
        (0.89, 0.897, gold),
    ]:
        ring(CENTER, axis, r1, r2, col, 3)
    for angle, radius, col in [
        (18, 0.113, [0.99, 0.30, 0.115]),
        (149, 0.081, gold),
        (263, 0.054, [0.89, 0.89, 0.75]),
    ]:
        s = np.radians(angle)
        sphere(CENTER + 0.894 * (east * np.cos(s) + other * np.sin(s)), radius, col)
    drum(-0.32, -0.75, 0.079, gold)
    drum(-0.50, -0.56, 0.126, base)
    drum(-0.685, -0.756, 0.275, blue)
    drum(-0.738, -0.81, 0.42, gold)
    drum(-0.769, -0.895, 0.453, base)
    drum(-0.85, -0.88, 0.46, gold)
    # Surface pigment and lighting are fixed functions of world position.
    hit = kind > 0
    pos = origin + np.where(hit, z, 0.0)[..., None] * rays
    n = normals
    lat = n @ axis
    stripe = 30 * lat + 1.9 * np.sin(4 * n[..., 0] - 2 * n[..., 2] + 5 * lat)
    cloud = np.sin(stripe) + 0.4 * np.sin(3 * stripe + 2 * lat) + np.sin(11 * lat)
    planet = kind == 2
    patina = (0.78 + 0.16 * cloud)[..., None] * np.array(blue)
    patina[cloud > 1.69] = [0.54, 0.79, 0.73]
    patina[(abs(lat) < 0.032) | (abs(lat + 0.55) < 0.013) | (abs(lat - 0.65) < 0.018)] = gold
    paint[planet] = patina[planet]
    light = unit(np.array([0.72, 1.0, 0.58]))
    diffuse = np.maximum(0.0, n @ light)
    rim = np.maximum(0.0, 1 + np.sum(rays * n, 2))
    half = unit(light - rays)
    spec = np.maximum(0.0, (half * n).sum(2)) ** 28
    shadow = (
        ((pos - CENTER) @ light < 0)
        & (np.linalg.norm(np.cross(pos - CENTER, light), axis=2) < 0.53)
        & (~planet)
    )
    value = 0.29 + 0.76 * diffuse + 0.11 * n[..., 1]
    value[shadow] *= 0.47
    spec[shadow] = 0.0
    result = (
        paint * value[..., None]
        + 0.39 * spec[..., None]
        + (0.26 * rim**2)[..., None] * [0.76, 0.86, 1.0]
    )
    result[~hit] = BG
    return result.clip(0.0, 1.0)


def dataset(out, size=240, split="train", samples=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if split == "train":
        angles = [(i, p) for i in range(-60, 61, 8) for p in (9, 28)]
    elif split == "test":
        angles = [(-53, 14), (-31, 22), (-9, 18), (6, 24), (25, 14), (41, 20), (56, 17)]
    else:
        raise ValueError("Use train or test")
    frames = []
    for i, (yaw, pitch) in enumerate(angles):
        cam = camera(yaw, pitch, size)
        coords = (np.arange(samples) + 0.5) / samples
        im = sum(rgb(cam, x, y) for x in coords for y in coords) / (samples * samples)
        name = split + str(i) + ".png"
        Image.fromarray(np.rint(im * 255).astype("u1")).save(out / name)
        frames.append(dict(**vars(cam), file=name, split=split, yaw=yaw, pitch=pitch))
    cfg = dict(background=BG.tolist(), depth_range=[3.45, 5.55], frames=frames)
    (out / "cameras.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
    save_camera(out / "camera.json", camera(13, 19, size), BG, blur=0.12, arc=48)
    return out
