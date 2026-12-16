"""Check release records and recompute summaries without any source art or service access."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "evidence"


def check(condition, error):
    if not condition:
        raise ValueError(error)


def same(a, b):
    return math.isclose(a, b, rel_tol=1.0e-8, abs_tol=1.0e-7)


def load(key):
    raw = (FOLDER / (key + ".json")).read_text("utf8")
    check(
        not re.search(r"([A-Za-z]:\\\\|/Users/|/home/|https?://)", raw),
        "Private location or URL in evidence",
    )
    return json.loads(raw)


def digest(value):
    check(re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def validate():
    repair = load("repair")
    shots = load("shots")
    speed = load("speed")
    blob = (ROOT / "gaussian-splat-studio" / "scripts" / "repair.npz").read_bytes()
    check(
        sha256(blob).hexdigest() == repair["training"]["sha256"], "Bundled repair weight mismatch"
    )
    check(
        digest(repair["reference_sha256"]) != repair["training"]["sha256"], "Identical checkpoints"
    )
    rows = repair["rows"]
    check(len(rows) == len(shots["rows"]) == 24, "Expected 24 paired scenes")
    check(len({digest(row["source_sha256"]) for row in rows}) == 24, "Duplicate test input")
    check([r["mask_id"] for r in rows] == list(range(101, 125)), "Unexpected evaluation seeds")
    pixels = sum(row["pixels"] for row in rows)
    check(repair["test"]["pixels"] == pixels, "Masked pixel count differs")
    mae = {}
    for key in ("nearest", "mean", "reference", "candidate"):
        values = [row["scores"][key]["mae"] for row in rows]
        check(all(0 <= x <= 255 for x in values), "Invalid repair error")
        mae[key] = mean(values)
        check(same(mae[key], repair["test"]["mae"][key]), "Repair mean differs")
    wins = sum(
        row["scores"]["candidate"]["mae"] < row["scores"]["reference"]["mae"] for row in rows
    )
    delta = 100 * (1.0 - mae["candidate"] / mae["reference"])
    check(wins == 23 and round(delta, 1) == 12.2, "Update the published repair comparison")
    counts = Counter(r["family"] for r in rows)
    check(len(counts) == 6 and set(counts.values()) == {4}, "Missing subject group or variation")

    programs = {}
    for group in shots["programs"]:
        key = (group["author"], group["family"])
        check(key not in programs, "Duplicate motion program entry")
        selected = [digest(p["program_sha256"]) for p in group["passes"] if p["used"]]
        check(len(selected) == 1, "Each group needs one selected program")
        programs[key] = selected[0]
    check(len(set(programs.values())) == 12, "Expected 12 reusable programs")
    frames = 0
    movies = set()
    flags = Counter()
    for index, (row, shot) in enumerate(zip(rows, shots["rows"], strict=True), start=1):
        check(index == row["id"] == shot["id"], "Scene IDs differ")
        check(
            row["source_sha256"] == shot["source_sha256"] and row["family"] == shot["family"],
            "Scene mismatch",
        )
        digest(shot["shared_ply_sha256"])
        digest(shot["base_ply_sha256"])
        for author in ("studio", "codex", "opus"):
            result = shot[author]
            movies.add(digest(result["file_sha256"]))
            check(result["frames"] == 90 and result["fps"] == 30, "Unexpected frame count")
            check(result["same_adjacent"] == 0, "Duplicate adjacent frames")
            check(0 <= result["wrap"] <= 1.5 * result["interior_peak"] + 0.0001, "Check seam")
            check(
                (result["width"], result["height"])
                == (shot["studio"]["width"], shot["studio"]["height"]),
                "Size mismatch",
            )
            if author != "studio":
                check(
                    result["program_sha256"] == programs[author, row["family"]],
                    "Inconsistent per-group program",
                )
                check(result["motion"]["moving_pixels"] > 0, "No sampled movement")
            flags[author] += bool(result["warnings"])
            frames += result["frames"]
    check(frames == 6480 and len(movies) == 72, "Expected 72 different decoded movies")
    timings = {}
    check(len(speed["rows"]) == 12, "Expected two resolutions for six poses")
    for size in [512, 1440]:
        group = [r for r in speed["rows"] if max(r["width"], r["height"]) == size]
        check({r["id"] for r in group} == {1, 5, 9, 13, 17, 21}, "Missing speed sample")
        for r in group:
            check(
                r["ply_sha256"] == shots["rows"][r["id"] - 1]["shared_ply_sha256"],
                "Different timed PLY",
            )
            for key, t in r["samples_ms"].items():
                check(
                    len(t) == speed["repeats"]
                    and min(t) > 0
                    and same(median(t), r["median_ms"][key]),
                    "Timing median differs",
                )
            check(r["gpu_vs_cpu"]["maximum"] < 0.001, "Review CPU / GPU difference")
        timings[size] = {
            k: round(median(r["median_ms"][k] for r in group), 2) for k in ("fitting", "cpu", "gpu")
        }
    return dict(
        average_masked_mae=mae,
        improved=wins,
        average_error_reduction_pct=round(delta, 2),
        masked_pixels=pixels,
        base_psnr=round(mean(q["base"]["source_psnr"] for q in shots["rows"]), 3),
        base_ssim=round(mean(q["base"]["source_ssim"] for q in shots["rows"]), 5),
        movies=len(movies),
        frames=frames,
        movies_with_warnings=flags,
        median_frame_ms=timings,
    )


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2, allow_nan=False))
