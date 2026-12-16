"""Request-guided second pass. An extended inventory is append-only, never renumbered."""

from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import re
import numpy as np
from PIL import Image
import detect
import vision
import planning
import subjects
import regions
from regions import get, put, digest


def active(project):
    root = Path(project)
    index = root / "inventory.json"
    if not index.is_file():
        return root
    token = get(index).get("active")
    if not isinstance(token, str) or not re.fullmatch(r"i[a-f0-9]{12}", token):
        raise ValueError("Invalid inventory ID")
    current = root / token
    if current.resolve().parent != root.resolve():
        raise ValueError("Invalid inventory path")
    if (
        get(current / "analysis.json")["source_hash"]
        != get(root / "analysis.json")["source_hash"]
    ):
        raise ValueError("Inventory source mismatch")
    return current


def target(text):
    """Keep short object phrases, never send the instruction or path to the local detector."""
    t = planning.words(text)
    left = bool(t & {"left", "leftmost"})
    right = bool(t & {"right", "rightmost"})
    top = bool(t & {"top", "upper", "highest"})
    bottom = bool(t & {"bottom", "lower", "lowest"})
    if left and right or top and bottom:
        return None
    crop = [
        0.5 if right else 0.0,
        0.5 if bottom else 0.0,
        0.5 if left else 1.0,
        0.5 if top else 1.0,
    ]
    if not (left or right or top or bottom) and t & {"middle", "center", "central", "centre"}:
        crop = [0.22, 0.22, 0.78, 0.78]
    omit = set(
        "a an the my and on in that at with of to them this i let make have should please can it near for along over us give just up down into their add look like some any animate two both three one small big large smallest biggest largest top bottom central center centre middle left leftmost right rightmost upper lower highest lowest far all keep set would want do once twice slowly fast faster clockwise counterclockwise gently".split()
    )
    verbs = {w for group in planning.ACTIONS.values() for w in group.split()}
    omit |= planning.MODIFIERS
    parts = [
        w
        for w in re.findall("[a-z]+", text.casefold())
        if w not in omit and (w not in verbs or planning.keywords(w))
    ]
    if not parts or len(parts) > 5 or len(" ".join(parts)) > 70:
        return None
    return " ".join(parts), crop


def local_boxes(img, path, phrase, crop):
    left_edge, t, r, b = crop
    frame = img.crop(
        (
            round(left_edge * img.width),
            round(t * img.height),
            round(r * img.width),
            round(b * img.height),
        )
    )
    terms = [phrase]
    # A detector phrase and a shorter canonical noun are often complementary.
    # Keep them together so that a broad object can compete with its own detail.
    if crop == [0.22, 0.22, 0.78, 0.78] or len(phrase.split()) > 1:
        for name in detect.DEFAULTS:
            if planning.keywords(phrase) & planning.keywords(name):
                terms.append(name)
    found = detect.locate(frame, path, list(dict.fromkeys(terms))[:5], limit=6, threshold=0.225)
    candidates = []
    for row in found:
        u, v, x, y = row["box"]
        box = [
            left_edge + u * (r - left_edge),
            t + v * (b - t),
            left_edge + x * (r - left_edge),
            t + y * (b - t),
        ]
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.45:
            continue
        candidates.append(dict(row, box=box, requested=True, window=crop))
    return candidates


def weak_evidence(group, rows):
    """Retry a plausible label when box and appearance disagree on a small or contested part."""
    if group.get("review") or group.get("uncertain"):
        return True
    if not group.get("options"):
        return False
    row = rows[group["options"][0]["id"] - 1]
    if row["origin"] != "detector" or not row.get("hints") or row.get("matches"):
        return False
    det = row["detection"]
    if det.get("requested"):
        return False
    nouns = planning.keywords(group["request"])
    if not nouns:
        return False
    localized = bool(nouns & planning.keywords(det["label"]))
    recognized = bool(nouns & planning.keywords(row["hints"][0]["label"]))
    if localized and recognized:
        return False
    if localized:
        if row["area"] < 0.0006:
            return True
        return (
            det["score"] < 0.39 and row["hints"][0]["motion"] != group["options"][0]["motion"]
        )
    if recognized:
        return row["area"] > 0.085 or row["separation"] < 0.8
    return False


def same_part(mask, prior, candidate, existing, score):
    """Separate a tighter outline from a distinct instance, without changing known IDs."""
    if score > 0.78:
        return True
    if score < 0.60 or prior.get("origin") in ("mask", "box"):
        return False
    if prior["name"].casefold() != candidate["label"].casefold():
        return False
    intersection = np.count_nonzero(existing & mask)
    return intersection >= 0.95 * min(np.count_nonzero(existing), np.count_nonzero(mask))


def extend(project, brief):
    """Retry unresolved noun phrases on a spatially scoped crop. The old inventory remains intact."""
    origin = active(project)
    info = get(origin / "analysis.json")
    if not {"mask", "detect"}.issubset(info["models"]):
        return origin, []
    rows = info["regions"]
    pending = []
    tried = info.get("searched", [])
    descriptions = {}
    verified = info.get("subject_queries", [])

    def descriptor(key):
        return (key[0], tuple(key[1]))

    for item in planning.propose(rows, brief):
        if item.get("skip") or item.get("reason") or not weak_evidence(item, rows):
            continue
        query = target(item["request"])
        if not query:
            continue
        phrase = subjects.subject(item["request"])
        if phrase:
            if len(phrase.split()) > 5 or len(phrase) > 70:
                continue
            descriptions[descriptor(query)] = (item["request"], phrase)
        key = [*query]
        if key not in pending and (key not in tried or (phrase and key not in verified)):
            pending.append(key)
    if not pending:
        return origin, []
    pending = pending[:4]
    mask = vision.model_dir("mask")
    detector = vision.model_dir("detect")
    if not mask or not detector:
        return origin, []
    img = Image.open(origin / "source.png").convert("RGB")
    d = np.load(origin / "depth.npy", allow_pickle=False)
    rgb = np.asarray(img, dtype="f") / 255
    with np.load(origin / "regions.npz", allow_pickle=False) as f:
        ms = list(f["masks"])
    new = []
    label = vision.model_dir("label") if "label" in info["models"] else None
    feature_file = origin / "features.npy"
    cached = None
    if feature_file.is_file():
        expected = info["checksums"].get("features.npy")
        if expected and digest(feature_file) != expected:
            raise ValueError("features.npy changed. Use a fresh analysis.")
        cached = np.load(feature_file, allow_pickle=False)
    qualified = [key for key in pending if descriptor(key) in descriptions]
    needed = [descriptions[descriptor(key)][1] for key in qualified]
    if needed and label and rows:
        if cached is None:
            _, cached = vision.classify(label, rgb, ms)
        subjects.apply(rows, cached, label, needed)
        subjects.named_parts(rows, needed)
    found = []
    for phrase, region in pending:
        request = descriptions.get((phrase, tuple(region)))
        if request:
            proposed = planning.propose(rows, request[0])
            if proposed and all(g.get("options") and not g.get("uncertain") for g in proposed):
                continue
        found.extend(local_boxes(img, detector, phrase, region))
    if found:
        for m, row, hit in focused_masks(img, mask, label, found, rgb, d, ms, rows):
            if len(rows) >= 64:
                break
            overlaps = [regions.overlap(m, old) for old in ms]
            nearest = int(np.argmax(overlaps)) if overlaps else None
            if nearest is not None and same_part(
                m, rows[nearest], hit, ms[nearest], overlaps[nearest]
            ):
                # Preserve high-confidence existing names. A new query may alias the same mask.
                prior = rows[nearest]
                if (
                    prior["origin"] not in ("mask", "box")
                    and hit["score"] > 0.3
                    and (
                        not prior.get("agreement")
                        or planning.keywords(hit["label"]) & planning.keywords(prior["name"])
                    )
                ):
                    prior["matches"] = sorted(set(prior.get("matches", [])) | {hit["label"]})
                    confidence = prior.setdefault("match_scores", {})
                    confidence[hit["label"]] = max(
                        hit["score"], confidence.get(hit["label"], 0)
                    )
                continue
            row.update(
                id=len(rows) + 1,
                detection=hit,
                name=hit["label"],
                motion=detect.DEFAULTS.get(hit["label"], "review"),
                separation=0.0,
            )
            new.append(row)
            rows.append(row)
            ms.append(m)
    vectors = None
    if label and new:
        details, vectors = vision.classify(label, rgb, ms[-len(new) :])
        for row, hints in zip(new, details):
            row.update(
                hints=hints,
                separation=hints[1]["gap"],
                agreement=row["motion"] == hints[0]["motion"],
            )
            if row["motion"] == "review":
                row["motion"] = hints[0]["motion"]
    if new and label and vectors is not None and needed:
        subjects.apply(new, vectors, label, needed)
    if needed:
        subjects.named_parts(rows, needed)
        info["subject_queries"] = verified + [key for key in qualified if key not in verified]
    if new or not info.get("assembly_version"):
        subjects.opposing_parts(rows, ms)
        info["assembly_version"] = 1
    info.update(searched=tried + [key for key in pending if key not in tried])
    token = "i" + hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(project)
    dest = root / token
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".add-") as work:
            out = Path(work) / "i"
            out.mkdir()
            for name in ("source.png", "depth.npy", "depth.png"):
                shutil.copyfile(origin / name, out / name)
            np.savez_compressed(
                out / "regions.npz",
                masks=np.asarray(ms, dtype=bool).reshape(-1, img.height, img.width),
            )
            if cached is not None and (not new or vectors is not None):
                np.save(
                    out / "features.npy", np.concatenate([cached, vectors]) if new else cached
                )
                info["checksums"]["features.npy"] = digest(out / "features.npy")
            else:
                info["checksums"].pop("features.npy", None)
            info["checksums"]["regions.npz"] = digest(out / "regions.npz")
            put(out / "analysis.json", info)
            regions.plate(img, ms, rows, out / "regions.png")
            (out / "candidates.txt").write_text(planning.prompt(rows) + "\n", encoding="utf8")
            out.rename(dest)
    put(root / "inventory.json", dict(active=token))
    return dest, pending


def variations(hit):
    """Tighten a broad target at the requested edge, allowing either endpoint of the other axis."""
    u, v, x, y = hit["box"]
    left_edge, t, r, b = hit["window"]
    yield hit["box"]
    if (x - u) * (y - v) < 0.085:
        return
    horizontal = (left_edge > 0) != (r < 1)
    vertical = (t > 0) != (b < 1)
    if not (horizontal or vertical):
        for k in (0.1, 0.19):
            yield [u + k * (x - u), v + k * (y - v), x - k * (x - u), y - k * (y - v)]
        return

    def intervals(a, z, low, high):
        if low > 0:
            return [(a + s * (z - a), z) for s in (0, 0.16, 0.32, 0.44)]
        if high < 1:
            return [(a, z - s * (z - a)) for s in (0, 0.16, 0.32, 0.44)]
        return [
            (a, z),
            (a, z - 0.33 * (z - a)),
            (a + 0.33 * (z - a), z),
            (a + 0.16 * (z - a), z - 0.16 * (z - a)),
        ]

    for x1, x2 in intervals(u, x, left_edge, r):
        for y1, y2 in intervals(v, y, t, b):
            if [x1, y1, x2, y2] != hit["box"]:
                yield [x1, y1, x2, y2]


def focused_masks(img, mask, label, found, rgb, d, ms, rows):
    """Use the whole frame for segmentation so that crop boundaries are not cut lines."""
    boxes = []
    sources = []
    for j, hit in enumerate(found):
        for box in variations(hit):
            if len(boxes) >= 64:
                break
            sources.append(j)
            boxes.append(box)

    def candidates():
        raw = vision.prompted_masks(img, mask, boxes=boxes)
        for (m, q, _), k, box in zip(raw, sources, boxes):
            yield m, q, k, box
        # Broad detections can leak into adjacent surfaces. A reflected pass gives a
        # second set of mask hypotheses, both ranked in the original coordinate system.
        if len(boxes) > 4 and label:
            mirror = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            reflected = [[1 - b[2], b[1], 1 - b[0], b[3]] for b in boxes]
            raw = vision.prompted_masks(mirror, mask, boxes=reflected)
            for (m, q, _), k, box in zip(raw, sources, boxes):
                yield np.fliplr(m).copy(), q, k, box

    pools = [[] for _ in found]
    for m, q, k, box in candidates():
        if q < 0.54 or m.sum() < 18 or m.mean() > 0.32:
            continue
        row = regions.region_info(m, q, "search", rgb, d)
        left_edge, t, r, b = found[k]["window"]
        x, y = row["centroid"]
        if not (left_edge <= x <= r and t <= y <= b):
            continue
        iou = detect.iou(box, row["box"])
        if iou < 0.36 or row["largest"] < 0.35:
            continue
        if any(regions.overlap(a[0], m) > 0.96 for a in pools[k]):
            continue
        pools[k].append((m, row, box, iou))
    for hit, pool in zip(found, pools):
        if not pool:
            continue
        details = [None] * len(pool)
        scores = np.zeros(len(pool))
        if label:
            details, vectors = vision.classify(label, rgb, [p[0] for p in pool])
            scores = vectors @ vision.encode_words(label, [hit["label"]])[0]
        ranks = []
        for j, (m, row, box, iou) in enumerate(pool):
            # Partial overlap between two competing objects is more suspicious than
            # containment in a larger assembly or a contained detail.
            spill = 0.0
            for old, existing in zip(ms, rows):
                if planning.keywords(hit["label"]) & planning.keywords(existing["name"]):
                    continue
                shared = np.count_nonzero(m & old)
                frac = shared / max(1, old.sum())
                if 0.06 < frac < 0.7 and old.sum() < m.sum() * 3.0:
                    spill = max(spill, shared / m.sum())
            hint = details[j][0] if details[j] else {}
            match = bool(
                planning.keywords(hit["label"]) & planning.keywords(hint.get("label", ""))
            )
            rank = (
                0.57 * row["quality"]
                + 0.11 * row["largest"]
                + 0.10 * iou
                + 0.12 * detect.iou(hit["box"], row["box"])
                + 0.19 * match
                + float(scores[j]) * 4.0
                - 0.50 * spill
            )
            ranks.append(rank)
        best = int(np.argmax(ranks))
        m, row, box, _ = pool[best]
        evidence = dict(
            hit, proposal=box, alternatives=len(pool), similarity=round(float(scores[best]), 5)
        )
        yield m, row, evidence
