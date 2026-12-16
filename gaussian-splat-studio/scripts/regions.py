"""Project-local evidence and compact region reports. Object names are hints, never bindings."""

import json
import hashlib
import time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageOps, ImageDraw, ImageFont
import vision
import detect


def digest(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def put(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def get(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def scaled(m, maxside):
    s = maxside / max(m.shape)
    return np.asarray(
        Image.fromarray(m).resize(
            (max(1, round(s * m.shape[1])), max(1, round(s * m.shape[0]))),
            Image.Resampling.NEAREST,
        )
    )


def overlap(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def box_of(m):
    y, x = np.where(m)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def region_info(m, q, origin, rgb, depth):
    h, w = m.shape
    x0, y0, x1, y1 = box_of(m)
    bh, bw = y1 - y0, x1 - x0
    y, x = np.where(m)
    area = len(x) / (h * w)
    mask = scaled(m, 180)
    ids, n = nd.label(mask)
    largest = np.bincount(ids.ravel())[1:].max(initial=0) / max(1, mask.sum())
    border = int(x0 == 0) + int(y0 == 0) + int(x1 == w) + int(y1 == h)
    density = len(x) / (bh * bw)
    rgb8 = np.round(np.median(rgb[y, x], axis=0) * 255).astype(int)
    sat = (int(max(rgb8)) - int(min(rgb8))) / 255.0
    hue = ["red", "green", "blue"][int(rgb8.argmax())]
    if sat < 0.1:
        hue = "dark" if max(rgb8) < 85 else "light" if min(rgb8) > 165 else "neutral"
    elif rgb8[0] > rgb8[2] and rgb8[1] > rgb8[2] and abs(int(rgb8[1] - rgb8[0])) < 70:
        hue = "gold"
    elif rgb8[2] > rgb8[0] and rgb8[1] > rgb8[0] and abs(int(rgb8[1] - rgb8[2])) < 60:
        hue = "teal"
    score = (
        0.50 * min(1, q)
        + 0.21 * min(1, (area / 0.023) ** 0.55)
        + 0.2 * largest
        + 0.09 * min(1, density * 2)
        - 0.045 * border
        - 0.34 * max(0, (area - 0.22) / 0.45)
    )
    return dict(
        origin=origin,
        area=round(area, 6),
        box=[round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
        centroid=[round(float((x.mean() + 0.5) / w), 4), round(float((y.mean() + 0.5) / h), 4)],
        color=hue,
        rgb=rgb8.tolist(),
        near=round(float(np.median(depth[y, x])), 4),
        quality=round(float(q), 3),
        fill=round(density, 3),
        largest=round(float(largest), 3),
        border=border,
        priority=round(float(score), 4),
    )


def plate(img, masks, rows, path):
    """One tile per candidate keeps overlapping and nested masks unambiguous."""
    cols = min(5, max(1, len(rows)))
    n = max(1, len(rows))
    w = 188
    h = 164
    frame = Image.new("RGB", (w * cols, 42 + h * ((n + cols - 1) // cols)), (15, 19, 29))
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=13)
    draw.text(
        (12, 12),
        "REGIONS    /    Review inferred selections and motion",
        fill="#dce9ee",
        font=font,
    )
    small = ImageOps.contain(img, (w - 8, h - 34), Image.Resampling.LANCZOS)
    src = np.asarray(small, "f")
    for i, (m, row) in enumerate(zip(masks, rows)):
        a = np.asarray(Image.fromarray(m).resize(small.size, Image.Resampling.NEAREST))
        edge = nd.binary_dilation(a) & ~nd.binary_erosion(a)
        tile = np.where(a[..., None], src, src * 0.32)
        tile[edge] = [109, 246, 213]
        x, y = w * (i % cols), 42 + h * (i // cols)
        frame.paste(
            Image.fromarray(tile.astype("u1")),
            (x + (w - small.width) // 2, y + (h - 34 - small.height) // 2),
        )
        draw.text(
            (x + 8, y + h - 30),
            f"{i + 1:02d}   {row['color']}   {row['motion']}",
            font=font,
            fill="#e7f1f5",
        )
    if not rows:
        draw.text((10, 60), "No distinct part", font=font, fill="white")
    frame.save(path)


def analyze(
    source,
    folder,
    *,
    size=768,
    depth=None,
    vision_mode="auto",
    grid=12,
    maximum=24,
    masks=(),
    boxes=(),
    queries=(),
):
    start = time.perf_counter()
    if not 96 <= size <= 1080 or not 6 <= grid <= 24 or not 1 <= maximum <= 64:
        raise ValueError("Use size 96–1080, grid 6–24 and 1–64 candidate regions")
    out = Path(folder)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            "Use an empty output folder. Existing projects support preview and export."
        )
    with Image.open(source) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
    original = img.size
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    w, h = img.size
    if min(w, h) < 32:
        raise ValueError("Image is too narrow")
    # An outer matte can dominate the detector or be classified as the subject.
    # Keep the full frame, normalized user coordinates and pixel addresses intact.
    from framing import content_box, remap, reframe

    canvas = img
    bounds = None if masks or boxes else content_box(canvas)
    if bounds:
        img = canvas.crop(bounds)
        w, h = img.size
    rgb = np.asarray(img, dtype="f") / 255.0
    models = {
        name: vision.model_dir(name, vision_mode) if name != "depth" or not depth else None
        for name in vision.ASSETS
    }
    if depth and bounds:
        full, source_depth = vision.depth_for(canvas, depth, models["depth"])
        left_edge, t, r, b = bounds
        d = full[t:b, left_edge:r]
    else:
        d, source_depth = vision.depth_for(img, depth, models["depth"])
    pool = []
    small = []

    def add(m, q, origin, label=None, det=None):
        if m.sum() < 12 or m.mean() > 0.90:
            if origin in ("mask", "box"):
                raise ValueError("Selection is empty or covers over 90% of the frame")
            return
        s = scaled(m, 128)
        if origin not in ("mask", "box") and any(overlap(s, old) > 0.77 for old in small):
            return
        adjusted = 0
        if origin not in ("mask", "box"):
            from isolation import snap

            candidate = snap(rgb, m, d)
            changed = np.count_nonzero(m != candidate)
            if 0 < changed <= 0.12 * m.sum() and 12 <= candidate.sum() <= 0.90 * m.size:
                adjusted = int(changed)
                m = candidate
        row = region_info(m, q, origin, rgb, d)
        if adjusted:
            row["edge_adjusted"] = adjusted
        if label:
            row["name"] = label[:64]
        if origin in ("mask", "box"):
            row["priority"] += 3
        if det:
            if detect.iou(det["box"], row["box"]) < 0.32 or q < 0.42:
                return
            row["detection"] = det
            row["priority"] += 0.1 + det["score"] * 0.37
            if det.get("requested"):
                row["priority"] += 0.55
        small.append(s)
        pool.append((row, m))

    for item in masks:
        tag, sep, file = str(item).partition("=")
        with Image.open(file if sep else tag) as raw:
            mask = ImageOps.exif_transpose(raw).convert("L")
            if abs(mask.width / mask.height * h / w - 1) > 0.03:
                raise ValueError("Mask aspect ratio does not match")
            m = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST)) >= 128
        add(m, 1.0, "mask", tag if sep else "selection")
    if len(masks) + len(boxes) > maximum:
        raise ValueError("Increase the number of regions for these selections")
    if boxes:
        if not models["mask"]:
            raise ValueError("A box needs the mask model. Otherwise supply --mask.")
        if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1) for b in boxes):
            raise ValueError("Boxes use fractional left top right bottom in [0,1]")
        for item in vision.prompted_masks(img, models["mask"], boxes=boxes):
            add(*item)
    if len(pool) < maximum:
        if models["mask"] and models["detect"]:
            detections = []
            if queries:
                for r in detect.locate(img, models["detect"], queries, limit=10, threshold=0.17):
                    detections.append(dict(r, requested=True))
            generic = detect.locate(
                img, models["detect"], detect.DEFAULTS, limit=18, threshold=0.235
            )
            detections.extend(generic)
            if detections:
                regions = vision.prompted_masks(
                    img, models["mask"], boxes=[r["box"] for r in detections]
                )
                for (m, q, _), r in zip(regions, detections):
                    add(m, q, "detector", r["label"], r)
        it = (
            vision.prompted_masks(img, models["mask"], grid)
            if models["mask"]
            else vision.segments(rgb, d)
        )
        for item in it:
            add(*item)
    # Manual masks and boxes have stable IDs in input order, ahead of proposed parts.
    supplied = len(masks) + len(boxes)
    if len(pool) < supplied:
        raise ValueError("A supplied mask or box did not yield a usable part")
    pool[supplied:] = sorted(pool[supplied:], key=lambda z: -z[0]["priority"])
    # Reserve space for small parts. Whole structures otherwise dominate.
    selected = pool[:maximum]
    if maximum >= 8:
        extra = [z for z in pool[maximum:] if z[0]["area"] < 0.015 and z[0]["quality"] > 0.76]
        count = min(
            len(extra),
            max(0, maximum - len(masks) - len(boxes)),
            max(0, maximum // 4 - sum(z[0]["area"] < 0.015 for z in selected)),
        )
        if count:
            selected = selected[:-count] + extra[:count]
    rows = [z[0] for z in selected]
    ms = [z[1] for z in selected]
    vec = None
    if models["label"] and rows:
        labels, vec = vision.classify(models["label"], rgb, ms)
        for row, hints in zip(rows, labels):
            row.update(
                hints=hints, name=row.get("name", hints[0]["label"]), motion=hints[0]["motion"]
            )
        if queries:
            scores = vec @ vision.encode_words(models["label"], list(queries)).T
            for i, row in enumerate(rows):
                row["queries"] = {word: round(float(v), 5) for word, v in zip(queries, scores[i])}
    elif queries and not (models["detect"] and models["mask"]):
        raise ValueError("Text queries need either label weights or the detector and mask models")
    for j, row in enumerate(rows):
        row["id"] = j + 1
        row.setdefault("name", row["color"] + " region")
        row.setdefault("motion", "review")
        if "detection" in row:
            det = row["detection"]
            proposal = detect.DEFAULTS.get(row["name"], "review")
            agreement = proposal == row["motion"]
            if det["score"] > 0.36 or "hints" not in row or det.get("requested"):
                if proposal != "review":
                    row["motion"] = proposal
            if (
                not agreement
                and not det.get("requested")
                and det["score"] < 0.33
                and row.get("hints")
            ):
                row["name"] = row["hints"][0]["label"]
            row["agreement"] = agreement
        row["separation"] = round(row["hints"][1]["gap"], 2) if "hints" in row else 0.0
    if bounds:
        w, h = canvas.size
        img = canvas
        ms = [reframe(m, bounds, canvas.size) for m in ms]
        d = full if depth else reframe(d, bounds, canvas.size, extend=True)
        for row in rows:
            row["box"] = remap(row["box"], bounds, canvas.size)
            row["centroid"] = remap(row["centroid"] * 2, bounds, canvas.size)[:2]
            if "detection" in row:
                row["detection"]["box"] = remap(row["detection"]["box"], bounds, canvas.size)
    out.mkdir(parents=True, exist_ok=True)
    img.save(out / "source.png")
    Image.fromarray(np.rint(d * 255).astype("u1")).save(out / "depth.png")
    np.save(out / "depth.npy", d)
    np.savez_compressed(out / "regions.npz", masks=np.asarray(ms, bool).reshape(len(ms), h, w))
    if vec is not None:
        np.save(out / "features.npy", vec)
    plate(img, ms, rows, out / "regions.png")
    report = dict(
        version=1,
        size=[w, h],
        original_size=list(original),
        source_hash=digest(source),
        depth=source_depth,
        models=[k for k, v in models.items() if v],
        grid=grid,
        regions=rows,
        seconds=round(time.perf_counter() - start, 3),
        warnings=[
            "Local labels, depth and proposed movement are estimates. Review the selection before export."
        ],
    )
    if bounds:
        report["content_box"] = list(bounds)
        report["area_basis"] = "inside matte"
    report["checksums"] = {
        file: digest(out / file) for file in ("source.png", "depth.npy", "regions.npz")
    }
    import subjects

    subjects.opposing_parts(rows, ms)
    report["assembly_version"] = 1
    if (out / "features.npy").exists():
        report["checksums"]["features.npy"] = digest(out / "features.npy")
    put(out / "analysis.json", report)
    return report
