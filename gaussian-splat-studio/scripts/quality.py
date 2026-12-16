"""Diagnostics for animated shots. Measurements describe pixels, never intent."""

import numpy as np
from scipy.ndimage import binary_dilation
from PIL import Image

from inspection import sheet


def _resize(mask, w, h):
    return np.asarray(
        Image.fromarray(np.asarray(mask, bool)).resize((w, h), Image.Resampling.NEAREST)
    )


def assess(frames, *, selected=None, protect=None, source=None, reframed=False):
    """Return JSON measurements and a motion heat map. Samples must be evenly spaced."""
    if len(frames) < 3:
        raise ValueError("Inspect three or more distinct phases")
    first = np.asarray(frames[0])
    h, w = first.shape[:2]
    if first.dtype != np.uint8 or first.shape != (h, w, 3):
        raise ValueError("Inspect RGB bytes")
    peak = np.zeros((h, w), "u1")
    prev = frames[-1]
    energy, light = [], []
    for frame in frames:
        if frame.shape != first.shape or frame.dtype != np.uint8:
            raise ValueError("Frame size or format changed")
        delta = np.abs(frame.astype("i2") - prev)
        energy.append(round(float(delta.mean()), 5))
        np.maximum(peak, delta.max(axis=-1).astype("u1"), out=peak)
        light.append(float(frame.mean()))
        prev = frame
    moved = peak >= 8
    q = dict(
        phases=len(frames),
        moving_pixels=int(moved.sum()),
        motion_fraction=round(float(moved.mean()), 6),
        step_mae=energy,
    )
    warnings = []
    median = float(np.median(energy))
    if not moved.any():
        warnings.append(
            "No material motion in sampled phases. Check timing or try a different sample count."
        )
    if max(energy) > max(median * 3, median + 0.55):
        warnings.append(f"Inspect abrupt change before sample {int(np.argmax(energy))}.")
    q["brightness_range"] = round(max(light) - min(light), 3)
    if q["brightness_range"] > 24:
        warnings.append(
            "Framing and brightness change together. Check the camera move."
            if reframed
            else "Large exposure variation across the sampled loop."
        )
    if protect is not None:
        keep = _resize(protect, w, h)
        count = int((moved & keep).sum())
        q.update(protected_pixels=int(keep.sum()), changed_protected=count)
        if count:
            warnings.append(
                f"{count} protected pixels moved. Check the camera and attachment points."
            )
    if selected is not None and np.any(selected):
        inner = _resize(selected, w, h)
        halo = binary_dilation(inner, iterations=max(1, round(max(w, h) * 0.016)))
        q.update(
            moving_inside=int((moved & inner).sum()),
            moving_outside_margin=int((moved & ~halo).sum()),
        )
        if moved.any() and q["moving_inside"] < 0.02 * int(inner.sum()):
            warnings.append("Almost none of the selected area changed. Check the moving part.")
    if source is not None:
        ref = np.asarray(Image.fromarray(source).resize((w, h), Image.Resampling.LANCZOS))
        q["source_mae"] = round(float(np.abs(ref.astype("i2") - first).mean()), 3)
        # Loss of bright material can indicate foreground cutouts from depth ordering.
        bright = ref.max(axis=2) > 140
        if bright.mean() > 0.01:
            counts = [int((x.max(axis=2) > 140).sum()) for x in frames]
            ratio = min(counts) / int(bright.sum())
            q["min_bright_area_ratio"] = round(ratio, 4)
            if ratio < 0.72:
                warnings.append(
                    "Bright area shrinks substantially. Check occlusion, cropping and lighting."
                )
    q["warnings"] = warnings
    a = peak.astype("f")
    heat = np.stack([a * 1.8, a * 3.1, a * 4.4], -1).clip(0, 255).astype("u1")
    return q, heat


def proof(shot, path, count=6, *, protect=None):
    """Small, representative samples only. Verify the complete export separately."""
    if not 3 <= count <= 32:
        raise ValueError("Choose 3..32 preview samples")
    s = shot.scene
    ref = np.rint(s.ref.clip(0, 1) * 255).astype("u1")
    # Bound preview memory independently of the requested movie resolution.
    # Hash the full frame for exact-repeat checks even when inspecting a proxy.
    import hashlib

    frames = []
    for k in range(count):
        frame = shot.frame(k / count)
        if not k:
            first = hashlib.sha256(frame.tobytes()).digest()
        if max(frame.shape[:2]) > 1280:
            im = Image.fromarray(frame)
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            frame = np.asarray(im)
        frames.append(frame)
    # A source-space mask or brightness ratio has no fixed meaning after
    # reframing. Explicit protection masks remain in output screen space.
    stats, heat = assess(
        frames,
        selected=s.mask if shot.aligned else None,
        protect=protect,
        source=ref if shot.aligned else None,
        reframed=not shot.aligned,
    )
    stats["reference_aligned"] = shot.aligned
    stats["inspection_size"] = list(frames[0].shape[:2][::-1])
    if first != hashlib.sha256(shot.frame(1.0).tobytes()).digest():
        raise ValueError("The same loop phase changed. Reset state or seed randomness in build().")
    rows = [
        ("Reference", ref),
        *((f"{j}/{count}", z) for j, z in enumerate(frames)),
        ("Motion", heat),
    ]
    sheet(
        rows,
        path,
        cols=4 if count >= 5 else 3,
        width=314,
        title="STUDIO    /    Motion and coverage",
    )
    return stats
