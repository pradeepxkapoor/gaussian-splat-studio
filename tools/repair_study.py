"""Train an optional donor scorer and compare it with Studio on separate stills."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import runtime  # noqa: E402

runtime.configure()

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402
import repair  # noqa: E402


def inputs(paths, ids):
    """Reject identical decoded inputs even if files were renamed or re-encoded."""
    seen = set()
    images = []
    for path, number in zip(paths, ids, strict=True):
        with Image.open(path) as original:
            image = original.convert("RGB")
            image.thumbnail((448, 448), Image.Resampling.LANCZOS)
        if min(image.size) < 64:
            raise ValueError("Each image needs a short side of at least 64 px after resizing")
        key = (image.size, hashlib.sha256(image.tobytes()).digest())
        if key in seen:
            raise ValueError("Duplicate image. Keep training and test scenes separate.")
        seen.add(key)
        images.append((number, np.asarray(image, dtype="f") / 255))
    return images


def masks(item, *, testing, quick):
    """Six evaluation masks follow the sixteen reserved for fitting."""
    number, rgb = item
    rng = np.random.default_rng(10575 + number)
    size = rgb.shape[1], rgb.shape[0]
    offset = 16 if testing else 0
    count = 1 if quick else (6 if testing else 16)
    for index in range(offset + count):
        mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(mask)
        for _ in range(9):
            centre = rng.uniform(0.04, 0.96, 2) * size
            delta = rng.normal(0, 23, 2)
            width = int(rng.integers(3, 22))
            if rng.random() < 0.4:
                draw.ellipse([tuple(centre - width), tuple(centre + width)], fill=255)
            else:
                draw.line([tuple(centre - delta), tuple(centre + delta)], width=width, fill=255)
        if index >= offset:
            hole = np.asarray(mask) > 0
            if not hole.any() or hole.all():
                raise ValueError("Degenerate mask. Try larger images or a new mask ID.")
            yield hole


def fit(images, destination, quick):
    torch.manual_seed(356)
    rng = np.random.default_rng(9944)
    net = repair.network()
    batches = []
    for item in images:
        _, rgb = item
        for hole in masks(item, testing=False, quick=quick):
            visible = np.where(hole[..., None], 0.0, rgb)
            y, x, distance, nearest, blend = repair.donors(visible, hole)
            take = rng.choice(len(y), min(4200, len(y)), replace=False)
            y, x = y[take], x[take]
            features = repair.samples(
                visible, hole, y, x, distance[take], nearest[take], blend[take]
            )
            batches.append((*features, rgb[y, x]))
    features, colors, valid, targets = (
        torch.from_numpy(np.concatenate(group)) for group in zip(*batches)
    )
    del batches
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006)
    epochs = 1 if quick else 12
    for _ in range(epochs):
        for idx in torch.randperm(len(targets)).split(1536):
            optimizer.zero_grad(set_to_none=True)
            logits = net(features[idx]).squeeze(-1).masked_fill(~valid[idx], -1e5)
            predicted = (colors[idx] * logits.softmax(1)[..., None]).sum(1)
            error = (predicted - targets[idx]).abs()
            loss = (error + 2 * error.square()).mean()
            if not torch.isfinite(loss):
                raise ValueError("The training loss is not finite")
            loss.backward()
            optimizer.step()
    with destination.open("xb") as output:
        np.savez_compressed(output, **{k: t.detach().numpy() for k, t in net.state_dict().items()})
    return dict(
        images=len(images), epochs=epochs, pixels=len(targets),
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


def score(images, quick, model=None):
    """The correct pixels enter the score only after repair has finished."""
    baseline = repair.WEIGHTS
    modes = {"candidate": "learned"} if model else {
        "nearest": "nearest", "mean": "mean", "bundled": "learned"
    }
    results = []
    try:
        if model:
            repair.WEIGHTS = model
            repair.learned.cache_clear()
        for item in images:
            number, rgb = item
            errors = {name: [] for name in modes}
            for hole in masks(item, testing=True, quick=quick):
                observed = np.where(hole[..., None], np.nan, rgb)
                for name, mode in modes.items():
                    filled = repair.restore(observed, hole, mode=mode)
                    if not np.isfinite(filled).all() or not np.array_equal(filled[~hole], rgb[~hole]):
                        raise ValueError("Repair failed to fill holes or changed visible pixels")
                    errors[name].append(filled[hole] - rgb[hole])
            row = dict(mask_id=number, scores={})
            for name, chunks in errors.items():
                delta = np.concatenate(chunks)
                row["pixels"] = len(delta)
                mse = float((delta**2).mean())
                row["scores"][name] = dict(
                    mae=float(np.abs(delta).mean() * 255),
                    psnr_db=float(-10 * np.log10(mse)) if mse > 0 else None,
                )
            results.append(row)
    finally:
        if model:
            repair.WEIGHTS = baseline
            repair.learned.cache_clear()
    return results


def study(train, test, out=None, *, quick=False, mask_ids=None):
    if not test:
        raise ValueError("Supply at least one separate test image")
    if train and not out:
        raise ValueError("Use --out with a new directory to save a candidate")
    paths = [*train, *test]
    ids = list(range(1, len(paths) + 1)) if mask_ids is None else list(mask_ids)
    if len(ids) != len(paths) or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("Supply one distinct nonnegative mask ID per image, training images first")
    images = inputs(paths, ids)
    training, testing = images[:len(train)], images[len(train):]
    if out:
        out.mkdir(parents=True, exist_ok=False)
    result = dict(
        quick=quick, train_ids=ids[:len(train)], test_ids=ids[len(train):],
        bundled_sha256=hashlib.sha256(repair.WEIGHTS.read_bytes()).hexdigest(),
    )
    if training:
        result["training"] = fit(training, out / "candidate.npz", quick)
    rows = score(testing, quick)
    if training:
        candidates = score(testing, quick, out / "candidate.npz")
        for row, candidate in zip(rows, candidates, strict=True):
            if (row["mask_id"], row["pixels"]) != (candidate["mask_id"], candidate["pixels"]):
                raise ValueError("Mismatched evaluation masks")
            row["scores"].update(candidate["scores"])
    result["images"] = rows
    result["test_pixels"] = sum(row["pixels"] for row in rows)
    result["mean_mae"] = {
        name: float(np.mean([row["scores"][name]["mae"] for row in rows]))
        for name in rows[0]["scores"]
    }
    if out:
        with (out / "scores.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", nargs="+", type=Path, required=True, help="Separate test stills")
    parser.add_argument("--train", nargs="+", type=Path, default=[], help="Optional training stills")
    parser.add_argument("--out", type=Path, help="New results directory. Required for training.")
    parser.add_argument("--quick", action="store_true", help="One mask and one epoch for a smoke test")
    parser.add_argument("--mask-ids", nargs="+", type=int, help="Unique mask seeds, train then test")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        result = study(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
