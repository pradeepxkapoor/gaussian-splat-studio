"""General-purpose single-image construction. RGB and depth are sampled along perspective rays."""

from pathlib import Path
import math
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation
from assembly import Assembly
from planning import RIG, FLEX, EFFECT
from kinetics import effect_cloud
from single import source_camera, backing
from cinema import save_rig, save_camera
from splats import Cloud, save_image, render, DC
from plyio import write_ply
from regions import put, digest, box_of
from repair import restore
from rotors import estimate, drum, complete_drum, protect_contour


def unit(v):
    return np.asarray(v) / max(np.linalg.norm(v), 1e-8)


def layer(cam, z, rgb, mask=None, sigma=0.548, alpha=0.97):
    """Tangent ellipsoids with a thin normal axis. Keep full pixel addresses in the sidecar."""
    if mask is None:
        y, x = np.indices(z.shape).reshape(2, -1)
    else:
        y, x = np.where(mask)
    uv = np.stack([x + 0.5, y + 0.5], axis=1)
    distances = z[y, x] if z.ndim == 2 else z
    p = cam.unproject(uv, distances)
    unit_px = distances.astype("f") / cam.fx
    px = y * cam.width + x
    col = rgb[y, x]
    if z.ndim == 1:
        return Cloud.rgb(
            p, unit_px[:, None] * np.array([sigma, sigma, 0.24], "f"), col, alpha, degree=0
        ), px

    # Use the smaller one-sided derivative at a depth edge. Don't tilt into another layer.
    def diff(axis):
        a = (z - np.roll(z, 1, axis))[y, x]
        b = (np.roll(z, -1, axis) - z)[y, x]
        return (np.where(np.abs(a) < np.abs(b), a, b) / unit_px).clip(-1.05, 1.05)

    dx, dy = diff(1), diff(0)
    ax = np.stack([(x + 0.5 - cam.cx) / cam.fx, -(y + 0.5 - cam.cy) / cam.fy, -np.ones_like(x)], 1)
    e = dx[:, None] * ax + [1, 0, 0]
    f = dy[:, None] * ax + [0, -1, 0]
    n = np.cross(e, f)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    B = np.stack([e, f, n * 0.42], 2)
    R, s, _ = np.linalg.svd(B)
    R[:, :, 2] *= np.where(np.linalg.det(R) < 0, -1, 1)[:, None]
    q = np.roll(Rotation.from_matrix(R).as_quat(), 1, axis=1)
    return Cloud.rgb(p, unit_px[:, None] * sigma * s, col, alpha, q, degree=0), px


def infer_plane(cam, m, z, item):
    """Approximate an oblique circular bearing from the silhouette. User axis wins."""
    y, x = np.where(m)
    x0, y0, x1, y1 = box_of(m)
    uv = np.stack([x + 0.5, y + 0.5], axis=1)
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    axis = [0, 0, 1]
    kind = item["motion"]
    if kind == "swing":
        band = y <= np.percentile(y, 6)
        center = [np.median(x[band]) + 0.5, y0 + 0.5]
    if "pivot" in item:
        center = np.array(item["pivot"]) * [cam.width, cam.height]
    center = np.asarray(center)
    axis = unit(item.get("axis", axis))
    nominal = float(np.median(z[y, x]))
    pivot = cam.unproject(center, nominal)
    if kind == "spin":
        eye = np.array([0.0, 0.0, 3.0])
        rays = cam.unproject(uv, np.ones(len(x))) - eye
        den = rays @ axis
        if abs(axis[2]) < 0.2 or np.any(np.abs(den) < 0.15):
            raise ValueError("Spin plane is edge-on. Give an axis with a visible front.")
        zpart = (np.dot(pivot - eye, axis) / den).clip(nominal * 0.72, nominal * 1.28)
    else:
        amount = 0.12 if kind in RIG or kind in ("swim", "breathe") else 1.0
        zpart = nominal + (z[y, x] - nominal) * amount
    return center, axis, pivot, zpart.astype("f")


def joint_for(scene, settings, pivot, axis, width, height, scale, parent):
    k = settings["motion"]
    amplitude = settings["strength"]
    cycles = settings["cycles"]
    sign = settings.get("direction", 1)
    kw = dict(parent=parent, phase=settings["phase"], cycles=cycles, rest_at_zero=True)
    if k == "spin":
        kw.update(turns=cycles * sign)
    elif k == "swing":
        kw.update(swing=sign * settings.get("amplitude_degrees", 8 * amplitude))
    elif k == "bob":
        kw.update(
            swing=sign * settings.get("amplitude_degrees", 3.2 * amplitude),
            travel=[0, amplitude * 0.068 * height, 0],
        )
    elif k == "slide":
        kw.update(travel=[sign * amplitude * width * 0.12, 0, 0])
    elif k == "drift":
        kw.update(
            travel=[
                sign * amplitude * width * 0.22,
                amplitude * height * 0.08,
                amplitude * width * 0.025,
            ]
        )
    else:
        return parent
    if "travel" in settings:
        kw["travel"] = (np.asarray(settings["travel"]) * scale).tolist()
    return scene.joint(pivot, axis, **kw)


def shell(scene, cam, m, d, col, axis, size, joint, tag):
    """Back and bevel remain attached to the moving surface. Shade the invented returns separately."""
    y, x = np.where(m)
    edge = ~nd.binary_erosion(m)[y, x]
    scale = float(np.median(d) / cam.fx)
    depth = size / scale
    if depth < 0.1:
        return
    p = cam.unproject(np.stack([x + 0.5, y + 0.5], 1), d)
    rgb = col[y, x]
    count = min(12, max(1, math.ceil(depth / 1.3)))
    pts = []
    colors = []
    for step in range(1, count + 1):
        pts.append(p[edge] - axis * step * size / count)
        colors.append(rgb[edge] * (0.86 - 0.33 * step / count))
    pts.append(p - axis * size)
    colors.append(rgb * 0.53)
    c = Cloud.rgb(
        np.concatenate(pts),
        np.array([0.62, 0.62, 0.57]) * scale,
        np.concatenate(colors),
        0.91,
        degree=0,
    )
    scene.add(c, name=tag + " / inferred sides", kind=3, bind=joint)


def prepare(project, entries, rgb, d, ms, relief, fill, *, automatic=()):
    """Separate moving layers before repair. Explicit earlier selections own overlapping pixels."""
    h, w = d.shape
    cam = source_camera(w, h)
    z = 3.0 + (0.5 - d) * relief
    used = np.zeros_like(d, bool)
    layers = []
    remove = used.copy()
    surfaces = {"wave", "stream", "smoke", "glow"}
    # A nested feature with an explicit parent owns its visible pixels. Reserve
    # them before binding the parent. Unrelated overlaps still require review.
    reserved = {}
    for child in entries:
        if child["motion"] in EFFECT:
            continue
        ancestor = child.get("parent", 0)
        while ancestor:
            reserved.setdefault(ancestor, np.zeros_like(d, bool))
            reserved[ancestor] |= ms[child["id"] - 1]
            ancestor = entries[ancestor - 1].get("parent", 0)
    for index, item in enumerate(entries, 1):
        k = item["motion"]
        zone = ms[item["id"] - 1]
        if index in reserved:
            zone = zone & ~reserved[index]
        if not zone.any():
            raise ValueError(
                f"Part {item['id']} is empty at the output resolution. Check size or overlapping children."
            )
        if k in EFFECT:
            layers.append((item, zone, None, None, {}))
            continue
        m = zone & ~used
        if m.sum() < max(8, 0.22 * zone.sum()):
            raise ValueError(
                f"Region {item['id']} is hidden by a previous selection. Use separate, non-nested parts."
            )
        extra = None
        fit = {}
        if k == "spin":
            # For an automatically selected near-circular part, trust a
            # continuous internal rim over a box that includes its housing.
            if (
                item["id"] in automatic
                and index not in reserved
                and not {"pivot", "axis", "thickness"} & item.keys()
            ):
                from isolation import ring

                ridge = ring(rgb, m)
                if ridge and ridge["confidence"] >= 0.62:
                    px, py = ridge["center"]
                    radius = min(ridge["radii"])
                    yy, xx = np.ogrid[:h, :w]
                    distance = np.hypot(xx + 0.5 - px, yy + 0.5 - py)
                    disc = distance < radius * 1.19
                    fraction = (m & disc).sum() / m.sum()
                    if (
                        0.39 <= fraction
                        and (disc & m).sum() > 0.94 * disc.sum()
                        and not (disc & used).any()
                        and max(ridge["radii"]) < 1.06 * radius
                    ):
                        fit = dict(
                            fit="continuous rim", rim=ridge, trimmed_pixels=int((m & ~disc).sum())
                        )
                        item = dict(item, pivot=[px / w, py / h], axis=[0.0, 0.0, 1.0])
                        used |= disc
                        remove |= disc
                        layers.append((item, disc, infer_plane(cam, disc, z, item), None, fit))
                        continue
            y, x = np.where(m)
            result = (
                drum(cam, m, z, rgb, item)
                if index not in reserved and m.sum() > 0.51 * (np.ptp(x) + 1) * (np.ptp(y) + 1)
                else None
            )
            if result:
                m, pose, fit = result
                used |= m
                remove |= m
                layers.append((item, m, pose, None, fit))
                continue
            raw = m
            m, extra, pivot, axis, fit = estimate(m, z, item, ms)
            if fit["fit"] == "opposed arms" and "pivot" not in item and index not in reserved:
                from radial import refine

                m, measured = refine(raw, m, pivot, ms, rgb)
                fit.update(measured, trimmed_pixels=int((raw & ~m).sum()))
            m &= ~used
            extra &= ~used
            if index in reserved:
                if (m & reserved[index]).any():
                    raise ValueError(
                        "Set an explicit rotation pivot and axis for this nested rotor"
                    )
                extra &= ~reserved[index]
            item = dict(item, pivot=(pivot / [w, h]).tolist(), axis=axis.tolist())
        used |= m
        if k not in surfaces or item.get("parent"):
            remove |= m
        layers.append((item, m, infer_plane(cam, m, z, item), extra, fit))
    hole = (
        nd.binary_dilation(remove, iterations=max(1, round(max(w, h) / 660)))
        if remove.any()
        else remove.copy()
    )
    for item, m, info, extra, fit in layers:
        if fit.get("fit") == "opposed arms":
            hole |= nd.binary_dilation(m, iterations=max(2, round(max(w, h) / 265)))
    if hole.mean() > 0.82:
        raise ValueError("Too little visible background. Use more selective masks.")
    repaired = restore(np.dstack([rgb, z]), hole, mode=fill)
    clean = repaired[:, :, :3].copy()
    base_z = repaired[:, :, 3].copy()
    for item, m, info, extra, fit in layers:
        if info is None:
            continue
        center, axis, pivot, dist = info
        px = np.median(dist) / cam.fx
        space = 3.4
        if item["motion"] in surfaces:
            lo, top, hi, bot = box_of(m)
            space += 0.047 * max(hi - lo, bot - top) * item["strength"]
        base_z[m] = np.maximum(base_z[m], dist + px * space)
        if "side_pixels" in fit:
            # Keep the measured occlusion contour in front as the hidden tread passes it.
            protect_contour(cam, m, used, info, fit, base_z)
            guard = nd.binary_dilation(m, iterations=2) & ~used
            clean[guard] = rgb[guard]
        if extra is not None and extra.any():
            ey, ex = np.where(extra)
            eye = np.array([0.0, 0.0, 3.0])
            rays = cam.unproject(np.stack([ex + 0.5, ey + 0.5], axis=1), np.ones(len(ex))) - eye
            plane_z = np.dot(pivot - eye, axis) / (rays @ axis)
            base_z[extra] = np.minimum(base_z[extra], plane_z - px * 3.0)
    return cam, clean, base_z, layers, hole, used


def light_detail(rgb):
    detail = rgb - nd.gaussian_filter(rgb, (0.85, 0.85, 0))
    return (rgb + 0.51 * detail).clip(0, 1)


@torch.no_grad()
def calibrate(cloud, cam, background, metadata, target, rounds=3):
    """Match the rest view with bounded residuals on identified source samples.

    No training gradients, row changes, or colors baked into invented geometry. Suppress
    emitters while fitting so particles in phase zero leave no negative afterimages.
    """
    active = torch.from_numpy(np.flatnonzero(metadata["pixel"] >= 0))
    addresses = torch.from_numpy(metadata["pixel"][active.numpy()]).long()
    ref = torch.from_numpy(target)
    alpha = cloud.alpha.clone()
    for part in metadata.get("emitters", []):
        alpha[part["start"] : part["end"]] = -25.0
    scores = []
    for step in range(rounds + 1):
        image = render(cloud, cam, background, blur=0.075, alpha=alpha).clamp(0.0, 1.0)
        diff = ref - image
        score = -10.0 * math.log10(max(1.0e-10, float(diff.square().mean())))
        scores.append(round(score, 4))
        if step == rounds:
            break
        error = diff.reshape(-1, 3)[addresses].clamp(-0.075, 0.075)
        color = (cloud.sh[active, 0] + error * (0.85 / DC)).clamp(-0.5 / DC, 0.5 / DC)
        cloud.sh[active, 0] = color
    return scores


@torch.no_grad()
def build(
    project, dest, entries, *, size=640, relief=0.69, arc=3.0, tilt=0.38, fill="learned", seed=37
):
    project = Path(project)
    dest = Path(dest)
    from regions import get

    info = get(project / "analysis.json")
    for name in ("source.png", "depth.npy", "regions.npz"):
        if digest(project / name) != info["checksums"][name]:
            raise ValueError(f"{name} changed. Analyze into a new directory.")
    img = Image.open(project / "source.png").convert("RGB")
    if not 96 <= size <= 1080 or not 0 < relief <= 1.5 or not 0 <= arc <= 15 or not 0 <= tilt <= 8:
        raise ValueError("Use size 96–1080, relief (0,1.5], arc 0–15 and tilt 0–8")
    ratio = min(size / max(img.size), 1.0)
    w, h = [int(round(n * ratio * 0.5)) * 2 for n in img.size]
    if min(w, h) < 24:
        raise ValueError("Shorter edge must be at least 24 pixels")
    rgb = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS), "f") / 255.0
    d = np.asarray(
        Image.fromarray(np.load(project / "depth.npy", allow_pickle=False)).resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        "f",
    )
    with np.load(project / "regions.npz", allow_pickle=False) as z:
        ms = [
            np.asarray(Image.fromarray(m).resize((w, h), Image.Resampling.NEAREST))
            for m in z["masks"]
        ]
    if len(ms) != len(info["regions"]) or not np.isfinite(d).all():
        raise ValueError("Invalid analysis assets")
    dest.mkdir(parents=True, exist_ok=True)
    automatic = {
        row["id"] for row in info["regions"] if row.get("origin") not in (None, "mask", "box")
    }
    cam, clean, z, layers, hole, used = prepare(
        project, entries, rgb, d, ms, relief, fill, automatic=automatic
    )
    save_image(dest / "clean.png", clean)
    save_image(dest / "reference.png", rgb)
    assembly = Assembly()
    main, indices = layer(cam, z, light_detail(clean))
    kind = np.where((hole | used).ravel(), 2, 0)
    assembly.add(main, name="Static field", kind=kind, pixels=np.where(kind, -1, indices))
    bg = np.median(np.vstack([clean[0], clean[-1], clean[:, 0], clean[:, -1]]), axis=0)
    if arc or tilt:
        donors = backing(cam, z, clean, max(3, round(2 + arc * max(w, h) / 145)), 2)
        if donors is not None:
            assembly.add(donors, name="Disocclusion padding", kind=2)
        # Overscan along real edge rays. A reflected collar is never tagged as measured.
        reach = max(4, math.ceil(max(w, h) * 0.007 * (arc + tilt)))
        yp, xp = np.indices((h + 2 * reach, w + 2 * reach))
        keep = (xp < reach) | (xp >= w + reach) | (yp < reach) | (yp >= h + reach)
        yp, xp = yp[keep] - reach, xp[keep] - reach
        cy, cx = yp.clip(0, h - 1), xp.clip(0, w - 1)
        dist = z[cy, cx] + 0.015
        p = cam.unproject(np.stack([xp + 0.5, yp + 0.5], 1), dist)
        pad = Cloud.rgb(
            p, dist[:, None] / cam.fx * np.array([0.71, 0.71, 0.38]), clean[cy, cx], 0.93, degree=0
        )
        assembly.add(pad, name="Frame extension", kind=2)
    moving = light_detail(rgb)
    effects = []
    links = [0]
    specs = []
    for index, (item, m, pose, extra, fit) in enumerate(layers):
        i = item["id"]
        row = info["regions"][i - 1]
        k = item["motion"]
        tag = f"{i} / {row['name']}"
        lo, top, hi, bot = box_of(m)
        mid = np.array([(lo + hi) / 2, (top + bot) / 2])
        parent = links[item.get("parent", 0)]
        nominal = float(np.median((3.0 + (0.5 - d[m]) * relief)))
        px = nominal / cam.fx
        extent = [(hi - lo) * px, (bot - top) * px]
        center = cam.unproject(mid, nominal)
        if k in EFFECT:
            joint = parent
            base = center.copy()
            if k in ("mist", "sparks", "spray"):
                base[1] -= 0.34 * extent[1]
            base[2] += max(0.015, px * 3)
            sizes = [extent[0], max(extent[1], 0.045), px]
            info_fx = dict(
                **item,
                seed=seed + index,
                count=min(2400, max(96, int(0.045 * m.sum()))),
                origin=base.tolist(),
                extent=sizes,
                rgb=[1.0, 0.63, 0.24] if k == "sparks" else [0.89, 0.94, 1.0],
                joint=joint,
            )
            block = assembly.add(effect_cloud(info_fx), name=tag + " / " + k, kind=3, bind=joint)
            effects.append({**info_fx, **block})
            specs.append({**item, **block})
        else:
            center_px, axis, pivot, dist = pose
            joint = joint_for(assembly, item, pivot, axis, *extent, px * max(w, h), parent)
            if k == "spin":
                # Correct the projected tangent axes for the local plane.
                pl = z.copy()
                pl[m] = dist
                c, idx = layer(cam, pl, moving, m)
            else:
                c, idx = layer(cam, dist, moving, m)
            block = assembly.add(c, name=tag, kind=1, bind=joint, pixels=idx)
            if extra is not None and extra.any():
                ey, ex = np.where(extra)
                sy = (2 * center_px[1] - 1 - ey).round().astype(int).clip(0, h - 1)
                sx = (2 * center_px[0] - 1 - ex).round().astype(int).clip(0, w - 1)
                eye = np.array([0.0, 0.0, 3.0])
                rays = cam.unproject(np.stack([ex + 0.5, ey + 0.5], axis=1), np.ones(len(ex))) - eye
                v = np.dot(pivot - eye, axis) / (rays @ axis)
                patch = Cloud.rgb(
                    eye + rays * v[:, None],
                    v[:, None] / cam.fx * np.array([0.6, 0.6, 0.29]),
                    moving[sy, sx] * 0.95,
                    0.96,
                    degree=0,
                )
                assembly.add(patch, name=tag + " / inferred disk", kind=3, bind=joint)
            if k in FLEX:
                effect = {
                    **item,
                    **block,
                    "center": center.tolist(),
                    "world_size": extent,
                    "joint": joint,
                }
                if k == "swim":
                    from spine import estimate as body_axis

                    points = c.xyz.detach().numpy()
                    effect["spine"] = body_axis(points, m)
                    effect["center"] = points.mean(0).tolist()
                    fit["spine"] = effect["spine"]
                effects.append(effect)
            if "side_pixels" in fit:
                complete_drum(assembly, cam, m, pose, fit, moving, joint, tag)
            if k in RIG and "side_pixels" not in fit:
                thick = item.get("thickness", 0.047 if k == "spin" else 0.025)
                shell(
                    assembly,
                    cam,
                    m,
                    dist,
                    moving,
                    axis,
                    min(max(extent) * thick, px * 12),
                    joint,
                    tag,
                )
            specs.append(
                {
                    **item,
                    **block,
                    **fit,
                    "pivot_uv": (center_px / [w, h]).tolist(),
                    "axis_world": axis.tolist(),
                    "joint": joint,
                }
            )
        links.append(joint)
    cloud, rig, metadata = assembly.finish()
    emitters = [a for a in effects if a["motion"] in EFFECT]
    calibration = calibrate(cloud, cam, bg.tolist(), dict(metadata, emitters=emitters), rgb)
    write_ply(dest / "scene.ply", cloud)
    save_rig(dest / "rig.npz", *rig)
    save_camera(dest / "camera.json", cam, bg.tolist(), blur=0.075, arc=arc)
    # Keep every proposed region available to a custom program. Pack the binary
    # masks individually so opening a take need not allocate H x W x K bytes.
    packed = np.empty((len(ms), (w * h + 7) // 8), np.uint8)
    for index, candidate in enumerate(ms):
        packed[index] = np.packbits(candidate.astype(bool))
    np.savez_compressed(dest / "layers.npz", candidates=packed, **metadata)
    cfg = dict(
        version=1,
        sha256={
            file: digest(dest / file)
            for file in ("scene.ply", "camera.json", "rig.npz", "layers.npz")
        },
        source=info["source_hash"],
        candidates=info["regions"],
        depth=info["depth"],
        tilt=tilt,
        parts=assembly.parts,
        actions=specs,
        effects=effects,
        color_fit_psnr=calibration,
        points=len(cloud),
        counts=np.bincount(metadata["kind"], minlength=4).tolist(),
        size=[w, h],
        fill=fill,
        repair_fraction=float(hole.mean()),
        unit="world",
        seed=seed,
        relief=relief,
    )
    put(dest / "motion.json", cfg)
    return cfg
