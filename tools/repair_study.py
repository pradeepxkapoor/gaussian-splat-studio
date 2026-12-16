"""Train an optional donor scorer and compare it with Studio on separate stills."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryFile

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
    # The full corpus can be several GB. Write each feature batch once to a
    # temporary memory map, keeping shuffle order independent of batch size.
    # Anonymous files disappear as soon as the arrays and tensors are released.
    capacity = len(images) * (1 if quick else 16) * 4200
    buffers = []
    count = 0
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
            batch = (*features, rgb[y, x])
            if not buffers:
                for a in batch:
                    with TemporaryFile() as fp:
                        buffers.append(
                            np.memmap(fp, mode="w+", dtype=a.dtype, shape=(capacity, *a.shape[1:]))
                        )
            for dest, data in zip(buffers, batch, strict=True):
                dest[count : count + len(y)] = data
            count += len(y)
    features, colors, valid, targets = (torch.from_numpy(group[:count]) for group in buffers)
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
        images=len(images),
        epochs=epochs,
        pixels=len(targets),
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


def score(images, quick, model=None, *, reference=None):
    """The correct pixels enter the score only after repair has finished."""
    baseline = (
        "reference" if reference or repair.weights() != repair.WEIGHTS.resolve() else "bundled"
    )
    modes = (
        {"candidate": "learned"}
        if model
        else {"nearest": "nearest", "mean": "mean", baseline: "learned"}
    )
    results = []
    with torch.no_grad():
        for item in images:
            number, rgb = item
            errors = {name: [] for name in modes}
            for hole in masks(item, testing=True, quick=quick):
                observed = np.where(hole[..., None], np.nan, rgb)
                for name, mode in modes.items():
                    filled = repair.restore(observed, hole, mode=mode, model=model or reference)
                    if not np.isfinite(filled).all() or not np.array_equal(
                        filled[~hole], rgb[~hole]
                    ):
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
    return results


def study(
    train,
    test,
    out=None,
    *,
    quick=False,
    mask_ids=None,
    textures=0,
    reference=None,
    augment=0,
    compare=None,
):
    if not test:
        raise ValueError("Supply at least one separate test image")
    if compare and (train or textures):
        raise ValueError(
            "Choose --compare for existing weights or --train / --textures to fit new ones"
        )
    if augment and not train:
        raise ValueError("--augment requires source images in --train")
    if not 0 <= augment <= 8:
        raise ValueError("Choose 0 to 8 extra crops per training still")
    if not 0 <= textures <= 64:
        raise ValueError("Choose 0 to 64 procedural textures")
    if (train or textures) and not out:
        raise ValueError("Use --out with a new directory to save a candidate")
    paths = [*train, *test]
    ids = list(range(1, len(paths) + 1)) if mask_ids is None else list(mask_ids)
    if len(ids) != len(paths) or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("Supply one distinct nonnegative mask ID per image, training images first")
    images = inputs(paths, ids)
    training, testing = images[: len(train)], images[len(train) :]
    if augment:
        rng = np.random.default_rng(65536)
        brand = max(ids) + 1
        for kind in range(augment):
            for original, rgb in images[: len(train)]:
                # New holes, a new scale, and a different orientation per crop.
                h, w = rgb.shape[:2]
                scale = rng.uniform(0.62, 0.96)
                crop_h, crop_w = int(h * scale), int(w * scale)
                y, x = rng.integers([h - crop_h + 1, w - crop_w + 1])
                tile = rgb[y : y + crop_h, x : x + crop_w]
                tile = np.rot90(tile if kind % 2 else tile[:, ::-1], kind % 4)
                patch = Image.fromarray(np.rint(tile * 255).astype("uint8"))
                patch = patch.resize((w, h) if kind % 2 == 0 else (h, w), Image.Resampling.LANCZOS)
                training.append((brand, np.asarray(patch, dtype="f") / 255.0))
                brand += 1
    if textures:
        from materials import synthesize

        first = max(ids) + len(train) * augment + 1
        training.extend((first + j, synthesize(41023 + j)) for j in range(textures))
    if out:
        out.mkdir(parents=True, exist_ok=False)
    result = dict(
        quick=quick,
        train_ids=ids[: len(train)],
        test_ids=ids[len(train) :],
        crops_per_image=augment,
        textures=textures,
        texture_seed=41023 if textures else None,
        reference_sha256=hashlib.sha256((reference or repair.weights()).read_bytes()).hexdigest(),
    )
    if training:
        result["training"] = fit(training, out / "candidate.npz", quick)
    rows = score(testing, quick, reference=reference)
    if training or compare:
        model = compare if compare else out / "candidate.npz"
        result["candidate_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        candidates = score(testing, quick, model)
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
    parser.add_argument(
        "--train", nargs="+", type=Path, default=[], help="Optional training stills"
    )
    parser.add_argument("--out", type=Path, help="New results directory. Required for training.")
    parser.add_argument("--augment", type=int, default=0, help="Seeded crops per training image")
    parser.add_argument("--textures", type=int, default=0, help="Extra procedural material samples")
    parser.add_argument(
        "--compare", type=Path, help="Score a second existing .npz model on the identical masks"
    )
    parser.add_argument("--reference", type=Path, help="Use this model for the learned baseline")
    parser.add_argument(
        "--quick", action="store_true", help="One mask and one epoch for a smoke test"
    )
    parser.add_argument(
        "--mask-ids", nargs="+", type=int, help="Unique mask seeds, train then test"
    )
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        result = study(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
