"""Measurements for stills, change across seams, and angular coverage."""

from pathlib import Path
import math
from contextlib import closing
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
import imageio_ffmpeg
from runtime import encoder
from regions import get, put, digest


def sheet(tiles, dest, cols=3, width=252, title="STUDIO    /    Motion proof"):
    pad = 12
    height = round(width * 0.89)
    nrows = math.ceil(len(tiles) / cols)
    output = Image.new(
        "RGB", (cols * (width + pad) + pad, 60 + nrows * (height + 36 + pad)), (16, 20, 25)
    )
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default(size=14)
    draw.text((pad, 18), title, fill="#b5eade", font=ImageFont.load_default(size=18))
    for i, (label, x) in enumerate(tiles):
        image = Image.fromarray(x) if isinstance(x, np.ndarray) else x
        image = ImageOps.contain(image.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
        x0 = pad + (i % cols) * (width + pad)
        y0 = 55 + (i // cols) * (height + 36 + pad)
        output.paste(image, (x0 + (width - image.width) // 2, y0 + (height - image.height) // 2))
        draw.text((x0 + 4, y0 + height + 7), label, fill="#e7ecec", font=font)
    output.save(dest)


def difference(a, b):
    return float(np.mean(np.abs(a.astype("i2") - b)))


class CompressionError(ValueError):
    """The sampled loop is sound but the encoded frames fail the continuity check."""


def decode(path, proof=None):
    """Decode the full video. Keep only small join thumbnails and the fastest pair."""
    path = Path(path)
    encoder()
    first = []
    last = []
    diffs = []
    peak = -1
    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
        meta = next(frames)
        w, h = meta["size"]
        prev = None
        for i, buf in enumerate(frames):
            rgb = np.frombuffer(buf, "u1").reshape(h, w, 3)
            if i == 0:
                start = rgb
            else:
                diff = difference(rgb, prev)
                diffs.append(diff)
                if diff > peak:
                    peak = diff
                    fast = i
                    if proof:
                        pair = [prev, rgb]
            if i < 3:
                first.append(rgb)
            last = (last + [rgb])[-3:]
            prev = rgb
    if not diffs:
        raise ValueError("Expected at least two decoded frames")
    wrap = difference(last[-1], start)
    median = float(np.median(diffs))
    stats = dict(
        width=w,
        height=h,
        fps=meta["fps"],
        seconds=meta["duration"],
        frames=len(diffs) + 1,
        wrap=wrap,
        interior_peak=peak,
        interior_median=median,
        fastest_frame=fast,
        first_steps=diffs[:3],
        last_steps=diffs[-3:],
        same_adjacent=int(np.sum(np.asarray(diffs) == 0)),
        warnings=[],
    )
    raw = path.with_suffix(".video.json")
    if raw.is_file():
        receipt = get(raw)
        for k in ("width", "height", "frames", "fps"):
            if abs(receipt[k] - stats[k]) > 0.011:
                raise ValueError("Decoded " + k + " differs from receipt")
        stats["raw_wrap"] = receipt["wrap"]
        if receipt["wrap"] <= 0.12 * receipt["adjacent_median"]:
            stats["warnings"].append("Raw endpoint may repeat the first frame")
    if wrap <= 0.28 * median:
        stats["warnings"].append("Small decoded wrap. Inspect a possible duplicate endpoint")
    if len(diffs) > 3:

        def bend(a, b, c):
            return float(np.mean(np.abs(a.astype("i2") + c.astype("i2") - 2 * b.astype("i2"))))

        ref = (bend(*first) + bend(*last)) * 0.5
        seam = (bend(last[-2], last[-1], start) + bend(last[-1], start, first[1])) * 0.5
        stats.update(boundary_second_difference=seam, nearby_second_difference=ref)
        if seam > 2.3 * ref + 0.25:
            stats["warnings"].append("Inspect cadence at the seam")
    if proof:
        count = len(diffs) + 1
        tiles = [(f"Frame {count - len(last) + i}", x) for i, x in enumerate(last)]
        tiles += [(f"Frame {i}", x) for i, x in enumerate(first)]
        tiles += [(f"Fastest / {fast - 1 + i}", x) for i, x in enumerate(pair)]
        sheet(tiles, proof, cols=4, width=214, title="LOOP    /    End, start and fastest movement")
    if peak <= 0:
        raise CompressionError("The entire movie is static")
    if wrap > peak * 1.5:
        raise CompressionError(
            f"Decoded wrap {wrap:.5g} exceeds interior peak {peak:.5g} by over 50%"
        )
    if stats["same_adjacent"]:
        stats["warnings"].append(
            "Repeated adjacent frames. Check for very subtle or undersampled motion."
        )
    return stats


@torch.no_grad()
def still_check(source, front):
    """Source-camera reconstruction fidelity only, measured in display RGB."""
    from fit import ssim_map

    diff = source.astype("f") - front
    psnr = -10.0 * math.log10(max(1e-10, float(np.mean(diff * diff)) / 255**2))
    quality = float(
        ssim_map(
            torch.from_numpy(front.copy()).float() / 255,
            torch.from_numpy(source.copy()).float() / 255,
        ).mean()
    )
    return psnr, quality


def preview(player, auto_arc=True):
    dest = player.folder
    cfg = player.info
    source = np.asarray(Image.open(dest / "reference.png").convert("RGB"))
    warnings = []
    # White Gaussian rendering distinguishes uncovered areas from genuine dark paint.
    tests = []
    for attempt in range(3):
        masks = [player.frame(t, mask=True)[:, :, 0] for t in (0, 0.25, 0.75)]
        low = max(float((m < 148).mean()) for m in masks)
        tests.append(dict(arc=player.cfg["arc"], fraction_below_58pct=low))
        if low < 0.0015 or not auto_arc or player.cfg["arc"] < 0.25 or attempt == 2:
            break
        player.cfg["arc"] *= 0.64
    if len(tests) > 1:
        from cinema import save_camera

        change = player.cfg["arc"]
        save_camera(
            dest / "camera.json",
            player.cam,
            player.cfg["background"],
            target=player.cfg["target"],
            up=player.cfg["up"],
            blur=player.cfg["blur"],
            arc=change,
        )
        cfg["sha256"]["camera.json"] = digest(dest / "camera.json")
        put(dest / "motion.json", cfg)
        warnings.append("Reduced camera arc for incomplete coverage")
    if low > 0.003:
        warnings.append("Inspect thin or uncovered boundaries")
    ticks = (0, 0.125, 0.25, 0.375, 0.5, 0.75, 0.875)
    front = player.frame(0)
    if not np.array_equal(front, player.frame(1)):
        raise ValueError("Duplicate phase check failed")
    Image.fromarray(front).save(dest / "still.png")
    t0 = time.perf_counter()
    frames = [player.frame(t) for t in ticks[1:]]
    seconds = (time.perf_counter() - t0) / len(frames)
    # Check motion relative to a fixed camera so parallax cannot count as articulation.
    active = [player.frame(t, lock=True) for t in (0.09375, 0.23, 0.417)]
    peak = np.max([np.abs(rgb.astype("i2") - front) for rgb in active], axis=(0, 3))
    moving_pixels = int((peak >= 5).sum())
    if cfg["actions"]:
        if moving_pixels < 4:
            raise ValueError(
                "No visible change at a locked camera. Check the region or increase strength."
            )
        if moving_pixels < 0.001 * peak.size:
            warnings.append("Motion affects few pixels. Inspect the locked-camera proof.")
    else:
        if moving_pixels:
            raise ValueError("Unexpected object motion in a camera-only shot")
        if max(difference(frame, front) for frame in frames) < 0.02:
            raise ValueError("Camera motion is invisible. Adjust the relief or arc.")
    psnr, quality = still_check(source, front)
    if psnr < 24:
        warnings.append("Check the rest pose against the source")
    if cfg["repair_fraction"] > 0.12:
        warnings.append("Large hidden area. Inspect the inferred fill")
    for act in cfg["actions"]:
        if act.get("trimmed_pixels", 0) > 0.16 * (act["end"] - act["start"]):
            warnings.append(
                f"Part {act['id']} was trimmed using rotational symmetry. Check the axle."
            )
    heat = heatmap(peak)
    if cfg["actions"]:
        actions, notices = check_layers(player, front)
        warnings.extend(notices)
    else:
        actions = []
        sheet(
            [
                ("Left / quarter cycle", frames[1]),
                ("Rest", front),
                ("Right / three quarters", frames[4]),
            ],
            dest / "parts.png",
            title="CAMERA    /    No object motion",
        )
    sheet(
        [
            ("Input", source),
            ("Rendered rest pose", front),
            ("Inferred background", Image.open(dest / "clean.png")),
            ("One eighth", frames[0]),
            ("Camera extreme A", frames[1]),
            ("Camera extreme B", frames[4]),
            ("Three eighths", frames[2]),
            ("Half cycle", frames[3]),
            ("Motion / locked view", heat),
        ],
        dest / "preview.png",
    )
    stats = dict(
        camera_only=not bool(cfg["actions"]),
        width=source.shape[1],
        height=source.shape[0],
        phase_check=True,
        active_pixels=moving_pixels,
        actions=actions,
        motion_fraction=moving_pixels / peak.size,
        source_psnr=psnr,
        source_ssim=quality,
        coverage=tests,
        render_seconds_per_frame=round(seconds, 4),
        warnings=warnings,
        source_only=True,
    )
    put(dest / "preview.json", stats)
    return stats


def heatmap(peak):
    bins = [peak * 3 - 190, peak * 4, peak * 3]
    return np.clip(np.stack(bins, -1), 0, 255).astype("u1")


@torch.no_grad()
def check_layers(player, front):
    """Render each action alone at its largest sampled displacement or radiance change."""
    items = player.info["actions"]
    choices = [(0.0, 0.0) for _ in items]
    # A nonuniform phase set avoids regular aliases with integer cycles.
    for t in (0.031, 0.094, 0.178, 0.237, 0.327, 0.469, 0.61, 0.822):
        player.pose(t)
        for i, act in enumerate(items):
            span = slice(act["start"], act["end"])
            rate = player.cam.fx / 3.0
            dist = (player.xy[span] - player.c.xyz[span]).norm(dim=1) * rate
            color = (player.sh[span, 0] - player.c.sh[span, 0]).abs().amax(1) * 20
            alpha = (player.alpha[span, 0].sigmoid() - player.c.alpha[span, 0].sigmoid()).abs() * 5
            score = float(torch.mean(dist + color + alpha))
            choices[i] = max(choices[i], (score, t))
    images = []
    results = []
    warnings = []
    for i, act in enumerate(items):
        phase = choices[i][1]
        actual = player.frame(phase, lock=True, only=i)
        peak = np.abs(actual.astype("i2") - front).max(2)
        y, x = np.where(peak >= 5)
        info = dict(
            id=act["id"],
            motion=act["motion"],
            phase=phase,
            active_pixels=len(y),
            max_difference=int(peak.max()),
            total_difference=int(peak.sum()),
        )
        results.append(info)
        if not len(y):
            raise ValueError(
                f"Part {act['id']} has no isolated visible motion. Check occlusion, motion or strength."
            )
        if len(y) < max(5, min(40, 0.018 * (act["end"] - act["start"]))):
            warnings.append(f"Part {act['id']} has limited visible motion. Inspect parts.png.")
        margin = max(12, round(max(np.ptp(y), np.ptp(x)) * 0.16))
        window = np.s_[
            max(0, y.min() - margin) : y.max() + margin + 1,
            max(0, x.min() - margin) : x.max() + margin + 1,
        ]
        images.extend(
            [
                (f"{act['id']}   /   {act['motion']}   /   rest", front[window]),
                (f"Phase {phase:.3f}", actual[window]),
                (f"{len(y):,} changed pixels", heatmap(peak[window])),
            ]
        )
    sheet(
        images,
        player.folder / "parts.png",
        width=222,
        title="PARTS    /    Each motion in isolation, camera locked",
    )
    return results, warnings
