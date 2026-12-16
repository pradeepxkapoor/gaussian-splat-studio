"""Use the complete subject description when a broad category loses information."""

import re
from functools import lru_cache
import numpy as np
import planning


# Grammar and geometric modifiers are handled by the planner. Keep material,
# species and other content words for the independent visual check.
_OMIT = frozenset(
    """
a an the this that these those which at on of to in into with by above below behind near next
over inside under along around across from as any some my their your its his her every each
on up down out off or and for through there here together using like than
i we us you me it them lets let want need wish should can could would please make give get just have
has be is are do does so add only also look show start set animate animation animated part parts
main foreground background central center centre middle left right upper top highest bottom lower
lowest leftmost rightmost far furthest closest nearer near front back side middlemost uppermost lowermost
small smaller smallest large larger largest little biggest big tall tallest tiny widest prominent
hanging suspended mechanical swaying falling pair both all twice double once slow slowly quick quickly
fast faster rapidly clockwise counterclockwise anticlockwise cw ccw again bit slightly very more less
soft gentle
""".split()
)


@lru_cache(1)
def grammar():
    return (
        _OMIT
        | set(planning.COUNT_WORDS)
        | planning.MODIFIERS
        | planning.NEGATIVE
        | (planning.COLORS - {"light"})
        | {
            word
            for actions in planning.ACTIONS.values()
            for word in actions.split()
            if not planning.keywords(word)
        }
    )


def subject(request):
    """Return a phrase only when classification alone would discard subject detail."""
    text = re.sub(r"['’]s\b", "", request.casefold())
    text = re.sub(r"\b(left|right)[ -]hand\b", r"\1", text)
    groups = re.split(r"\bof\b", text, maxsplit=1)
    # Keep the target as the final noun for both possessives and "A of B".
    targets = [
        w
        for group in reversed(groups)
        for w in re.findall("[a-z]+", group)
        if w not in grammar()
    ]
    if len(targets) > 1 and "light" in targets and targets[0] == "light":
        targets = targets[1:]
    if not targets:
        return ""
    unknown = any(not planning.keywords(w) for w in targets)
    # Distinct components in a compound name can otherwise select just a support.
    compound = len({k for term in targets for k in planning.keywords(term)}) > 1
    if not unknown and not compound:
        return ""
    terms = [
        w[:-1]
        if w.endswith("s")
        and planning.keywords(w[:-1]) == planning.keywords(w)
        and planning.keywords(w)
        and not w.endswith("ss")
        else w
        for w in targets
    ]
    return " ".join(terms)


def trusted(row, phrase):
    """A caller-supplied part name is direct evidence. A queried detector label is not."""
    if row["origin"] not in ("mask", "box"):
        return False
    return set(phrase.split()).issubset(planning.words(row["name"]))


def apply(rows, vectors, path, phrases):
    """Compare a natural-language phrase to saved crops and their strongest generic labels."""
    if not len(rows) or not phrases:
        return
    import vision

    _, reference = vision.vocabulary(path)
    if vectors.shape != (len(rows), reference.shape[1]) or not np.isfinite(vectors).all():
        raise ValueError("Invalid visual feature array. Reanalyze in a fresh project.")
    net = vision.label_model(path)[0]
    scale = float(net.logit_scale.detach().exp())
    keys = sorted(set(phrases))
    query = vision.encode_words(path, ["a " + p for p in keys])
    score = vectors @ query.T * scale
    base = (vectors @ reference.T * scale).max(axis=1)
    for column, phrase in enumerate(keys):
        for index, row in enumerate(rows):
            value = float(score[index, column])
            margin = value - float(base[index])
            # SigLIP's raw pre-bias logits. Strong positive context can still
            # appear beside an incorrect part, so the full request must also
            # compete with the most likely class for the *same* region.
            if value < 8.0 or margin < -3.0:
                continue
            rank = 0.14 * min(6.0, value - 8.0) + 0.09 * min(5.0, margin)
            if row.get("border", 0):
                rank -= 0.3
            row.setdefault("subjects", {})[phrase] = dict(
                logit=round(value, 3), gap=round(margin, 3), rank=round(rank, 3)
            )


def related_labels(row, phrase):
    """A named part and its owner can both be present in the independent crop labels."""
    if not all(planning.keywords(term) for term in phrase.split()):
        return False
    needs = planning.keywords(phrase)
    if len(needs) < 2:
        return False
    seen = set()
    for hint in row.get("hints", [])[:2]:
        if hint.get("gap", 100) > 4.5:
            break
        seen.update(planning.keywords(hint["label"]))
    return needs <= seen


def opposing_parts(rows, masks):
    """Register off-centre fragments with supported counterparts across a common axle."""
    from scipy.ndimage import binary_dilation
    from scipy.signal import fftconvolve

    group = [
        (r, m)
        for r, m in zip(rows, masks)
        if r.get("motion") == "spin"
        or any(h["motion"] == "spin" and h["gap"] < 2 for h in r.get("hints", [])[:2])
    ]
    if len(group) < 2:
        return
    sizes = {row["id"]: mask.sum() for row, mask in group}
    for row, big in group:
        size = sizes[row["id"]]
        subs = [
            (other, mask)
            for other, mask in group
            if 0.02 * size < sizes[other["id"]] < 0.35 * size
            and (big & mask).sum() > 0.5 * sizes[other["id"]]
        ]
        if not subs or size < 30:
            continue
        y, x = np.where(big)
        # A single thin bar can look symmetric about its own midpoint.
        minor, major = np.linalg.eigvalsh(np.cov(x, y))
        if minor < 0.10 * major:
            continue
        crop = big[y.min() : y.max() + 1, x.min() : x.max() + 1].astype("f")
        corr = fftconvolve(crop, crop)
        if corr.max() < 0.48 * size:
            continue
        v, u = np.unravel_index(corr.argmax(), corr.shape)
        cx, cy = x.min() + u / 2, y.min() + v / 2
        reach = np.max(np.hypot(x - cx, y - cy))
        support = binary_dilation(big, iterations=max(1, round(0.025 * reach)))
        for other, part in subs:
            b, a = np.where(part)
            if np.median(np.hypot(a - cx, b - cy)) < 0.35 * reach:
                continue
            i, j = (2 * cy - b).astype(int), (2 * cx - a).astype(int)
            valid = (i >= 0) & (i < big.shape[0]) & (j >= 0) & (j < big.shape[1])
            if support[i[valid], j[valid]].sum() >= 0.55 * len(a):
                contains = row.setdefault("rotating_components", [])
                if other["id"] not in contains:
                    contains.append(other["id"])


def label_head(label):
    """Keep the last class-bearing word so an adjective cannot replace its noun."""
    for token in reversed(re.findall("[a-z]+", label.casefold())):
        keys = planning.keywords(token)
        if keys:
            return keys
    return set()


def supports_category(row, category):
    """Seek a class label independent of a requested detector phrase."""
    hint = next(iter(row.get("hints", [])), {})
    if label_head(hint.get("label", "")) & category:
        return True
    det = row.get("detection", {})
    if not det.get("requested") and category & (
        label_head(row["name"]) | label_head(det.get("label", ""))
    ):
        return True
    # A follow-up search often repeats the requested noun. When the crop
    # class differs, require a separate vote for the same motion before a
    # generic class from this search can count as evidence for that noun.
    if det.get("label") and row.get("agreement"):
        import detect

        if det["label"] in detect.DEFAULTS and label_head(det["label"]) & category:
            return True
    return False


def named_parts(rows, phrases):
    """Link specific object parts to an enclosing object with separate evidence."""
    for phrase in set(phrases):
        terms = phrase.split()
        if len(terms) < 2 or not all(planning.keywords(t) for t in terms):
            continue
        head = planning.keywords(terms[-1])
        owner = planning.keywords(" ".join(terms[:-1])) - head
        if len(owner) != 1:
            continue
        for big in rows:
            if not supports_category(big, owner):
                continue
            a, b, c, d = big["box"]
            for small in rows:
                if small["area"] * 2 > big["area"] or not supports_category(small, head):
                    continue
                x, y = small["centroid"]
                if not (a < x < c and b < y < d):
                    continue
                u, v, r, s = small["box"]
                share = (
                    max(0, min(r, c) - max(u, a))
                    * max(0, min(s, d) - max(v, b))
                    / max(1e-8, (r - u) * (s - v))
                )
                if share < 0.6:
                    continue
                if small.get("detection", {}).get("score", 0) < 0.25 and not small.get(
                    "agreement"
                ):
                    continue
                small.setdefault("subjects", {}).setdefault(
                    phrase, dict(owner=big["id"], rank=0.25)
                )
