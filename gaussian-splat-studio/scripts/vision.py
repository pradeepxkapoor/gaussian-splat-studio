"""Optional local CPU inference. The base installation also accepts masks and maps."""

import os
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
from scipy import ndimage as nd

from runtime import native
from depth_model import MODEL, REVISION, FILES, download, cache_dir, _valid
from detect import DETECT

ASSETS = {
    "detect": DETECT,
    "depth": (MODEL, REVISION, FILES),
    "mask": (
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        {
            "config.json": (
                5695,
                "860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
            ),
            "preprocessor_config.json": (
                683,
                "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
            ),
            "processor_config.json": (
                95,
                "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
            ),
            "model.safetensors": (
                155908064,
                "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
            ),
        },
    ),
    "label": (
        "google/siglip-base-patch16-224",
        "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
        {
            "config.json": (
                432,
                "cd85b3d28829722820bcb89a2cfbb4160e55fd359249a3044da724166a8d9688",
            ),
            "preprocessor_config.json": (
                368,
                "d11ccb80f15d358a11bdb070e92e2d889005874b7db15823d5f10d9b2533b14a",
            ),
            "tokenizer_config.json": (
                711,
                "d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb",
            ),
            "tokenizer.json": (
                2399357,
                "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920",
            ),
            "model.safetensors": (
                812672320,
                "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
            ),
        },
    ),
}
LOCAL = dict(local_files_only=True, trust_remote_code=False, token=False)


def model_dir(kind, mode="auto"):
    model, rev, files = ASSETS[kind]
    if mode == "off":
        return None
    if mode == "download":
        return download(model, rev, files, kind)
    custom = os.environ.get("GS_" + kind.upper() + "_MODEL")
    if custom:
        root = native(custom)
        if not (root / "model.safetensors").is_file():
            raise ValueError(f"Check GS_{kind.upper()}_MODEL directory")
        return root
    root = cache_dir(kind, rev)
    if all(_valid(root / name, n, h) for name, (n, h) in files.items()):
        return root
    if mode == "required":
        raise ValueError(
            f"Missing local {kind} model. Supply GS_{kind.upper()}_MODEL or run models --download {kind}."
        )
    return None


def normalize(x):
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype("f")


def depth_for(img, depth, model):
    from single import relative_depth

    if depth is not None:
        return relative_depth(img, depth), "supplied"
    if model:
        return relative_depth(img, model), "estimated"
    # A conservative relief prior for previews without model weights.
    rgb = np.asarray(img, dtype="f") / 255.0
    bg = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0)
    dist = np.linalg.norm(rgb - bg, axis=2)
    s = max(img.size) * 0.012
    return (0.39 + 0.22 * normalize(nd.gaussian_filter(dist, max(0.5, s)))).astype(
        "f"
    ), "contrast proxy"


def segments(rgb, depth):
    """Model-free seed regions from colour, relative relief and border contrast."""
    h, w = depth.shape
    blur = nd.gaussian_filter(rgb, (max(1, h / 290), max(1, w / 290), 0))
    bg = np.median(np.vstack([blur[0], blur[-1], blur[:, 0], blur[:, -1]]), axis=0)
    channels = [np.linalg.norm(blur - bg, axis=2), depth, blur.mean(2)]
    channels.extend(blur[..., i] - np.mean(blur, 2) for i in range(3))
    for k, x in enumerate(channels):
        thresholds = np.unique(np.percentile(x, [47, 76, 94]))
        for t in thresholds:
            if t < 0.025 and k >= 3:
                continue
            m = nd.binary_opening(nd.binary_closing(x > t, iterations=2), iterations=1)
            ids, n = nd.label(m)
            sizes = np.bincount(ids.ravel())
            for j in np.argsort(-sizes[1:])[:6] + 1:
                if 0.0015 * w * h <= sizes[j] <= 0.52 * w * h:
                    clean = nd.binary_fill_holes(ids == j)
                    yield clean, 0.52 + 0.12 * min(1, sizes[j] / (0.025 * w * h)), "contrast"


@lru_cache(1)
def mask_model(path):
    from transformers import Sam2Model, Sam2Config
    import json

    # The upstream video checkpoint also contains the full image encoder/decoder.
    schema = json.loads((path / "config.json").read_text(encoding="utf8"))
    schema.pop("model_type", None)
    return Sam2Model.from_pretrained(
        str(path),
        config=Sam2Config(**schema),
        local_files_only=True,
        use_safetensors=True,
        token=False,
    ).eval()


def scaled(a, shape):
    return np.asarray(Image.fromarray(a.astype("f")).resize(shape[::-1], Image.Resampling.BILINEAR))


@torch.inference_mode()
def prompted_masks(img, model, grid=12, boxes=None):
    """Cache the embedding while decoding bounded batches. Convert prompts to the encoder grid."""
    net = mask_model(model)
    import json

    cfg = json.loads((model / "preprocessor_config.json").read_text(encoding="utf8"))
    h, w = cfg["size"]["height"], cfg["size"]["width"]
    src = (
        np.asarray(img.resize((w, h), Image.Resampling.BILINEAR), dtype="f") * cfg["rescale_factor"]
    )
    src = (src - np.array(cfg["image_mean"], "f")) / np.array(cfg["image_std"], "f")
    emb = net.get_image_embeddings(torch.from_numpy(src).permute(2, 0, 1)[None])
    if boxes:
        b = torch.tensor(boxes, dtype=torch.float32)[None] * torch.tensor([w, h, w, h])
        for prompts in b.split(16, dim=1):
            out = net(image_embeddings=emb, input_boxes=prompts, multimask_output=False)
            for logit, quality in zip(
                out.pred_masks[0, :, 0].numpy(), out.iou_scores[0, :, 0].numpy()
            ):
                yield scaled(logit, (img.height, img.width)) > 0, float(quality), "box"
        return
    # Grid plus sparse high-contrast points finds both textured interiors and narrow pieces.
    yy, xx = np.indices((grid, grid))
    points = np.stack([(xx.ravel() + 0.5) / grid, (yy.ravel() + 0.5) / grid], 1)
    small = np.asarray(img.convert("L").resize((256, 256)), float)
    contrast = nd.gaussian_filter((small - nd.gaussian_filter(small, 3)) ** 2, 2)
    y, x = np.where(contrast == nd.maximum_filter(contrast, 17))
    top = np.argsort(-contrast[y, x])[: grid * 3]
    points = np.vstack([points, (np.stack([x[top], y[top]], 1) + 0.5) / 256])
    points = torch.tensor(points, dtype=torch.float32) * torch.tensor([w, h])
    props = []
    for batch in points.split(16):
        out = net(image_embeddings=emb, input_points=batch[None, :, None, :], multimask_output=True)
        for a, q in zip(
            out.pred_masks[0].flatten(0, 1).numpy(), out.iou_scores[0].flatten().numpy()
        ):
            if q < 0.51:
                continue
            m = a > 0
            area = m.mean()
            if area < 0.0006 or area > 0.67:
                continue
            stability = (a > 1).sum() / max(1, (a > -1).sum())
            if stability < 0.49:
                continue
            score = float(np.clip(0.69 * q + 0.31 * stability, 0, 1))
            props.append((score, m[::3, ::3].copy(), a.astype("f2")))
    seen = []
    for q, m, logit in sorted(props, key=lambda p: -p[0]):
        if any(np.count_nonzero(m & b) > 0.78 * np.count_nonzero(m | b) for b in seen):
            continue
        seen.append(m)
        yield scaled(logit, (img.height, img.width)) > 0, q, "segment"
        if len(seen) >= 72:
            break


# Shape and material vocabulary. A user phrase can also be scored directly.
TAGS = {
    "spin": [
        "a wheel with spokes",
        "a rotating propeller or fan blades",
        "a round mechanical gear",
        "a circular rotor or disc",
    ],
    "sway": [
        "a leafy plant",
        "grass and reeds",
        "a flowering tree",
        "bunches of foliage",
        "a hanging banner or cloth",
    ],
    "wave": [
        "rippling water",
        "a pond or pool of water",
        "waves on the ocean",
        "a river with flowing water",
    ],
    "stream": ["a waterfall splashing down", "a thin stream of falling water"],
    "glow": [
        "a glowing light bulb",
        "a luminous lamp or lantern",
        "an illuminated window",
        "a bright display screen",
    ],
    "smoke": ["a plume of smoke or steam", "a soft cloud in the sky"],
    "bob": ["a small floating boat", "a buoy or floating object", "a bird in flight"],
    "swim": ["a fish swimming", "an aquatic animal"],
    "swing": [
        "a hanging pendant",
        "a suspended cable, rope or chain",
        "a hinged mechanical arm",
        "a hanging bell",
    ],
    "slide": ["a wheeled vehicle", "a moving cart or train", "a sliding part on a track"],
    "breathe": ["an animal", "a living creature", "a small robot", "a bird"],
    "still": [
        "a fixed building",
        "a stone tower",
        "wooden architecture",
        "a bridge",
        "a rocky landscape",
        "a mountain",
        "a cliff or stone",
        "a floor or ground plane",
        "a support or pole",
        "a dark plain background",
        "the sky",
        "a platform or pedestal",
        "a fixed metal structure",
        "a mechanical machine",
        "an abstract texture",
        "a wall",
    ],
}


@lru_cache(1)
def label_model(path):
    from transformers import SiglipModel
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    net = SiglipModel.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True, token=False
    ).eval()
    return net, tokenizer


@torch.inference_mode()
def encode_words(path, labels):
    net, tokenizer = label_model(path)
    phrases = ["this is a photo of " + s.lower().strip().rstrip(".") + "." for s in labels]
    ids = torch.tensor([(enc.ids[:63] + [1] * 64)[:64] for enc in tokenizer.encode_batch(phrases)])
    features = net.get_text_features(input_ids=ids)
    return torch.nn.functional.normalize(features).numpy()


@lru_cache(2)
def vocabulary(path):
    labels = [(m, word) for m, words in TAGS.items() for word in words]
    return labels, encode_words(path, [word for m, word in labels])


def crop(rgb, m):
    y, x = np.where(m)
    margin = round(0.13 * max(np.ptp(y), np.ptp(x))) + 2
    slices = (
        slice(max(0, y.min() - margin), y.max() + 1 + margin),
        slice(max(0, x.min() - margin), x.max() + 1 + margin),
    )
    patch = rgb[slices]
    # Preserve context faintly. Pad extreme aspects instead of flattening the shape.
    context = np.where(m[slices][..., None], patch, 0.33 * patch + 0.33)
    p = Image.fromarray(np.clip(context * 255, 0, 255).astype("u1"))
    if max(p.size) > min(p.size) * 1.6:
        side = max(p.size)
        mat = Image.new(
            "RGB", (max(p.width, round(0.69 * side)), max(p.height, round(0.69 * side))), (128,) * 3
        )
        mat.paste(p, ((mat.width - p.width) // 2, (mat.height - p.height) // 2))
        p = mat
    return np.asarray(p.resize((224, 224), Image.Resampling.BICUBIC), dtype="f") / 127.5 - 1


@torch.inference_mode()
def classify(path, rgb, masks):
    net, _ = label_model(path)
    labels, features = vocabulary(path)
    emb = []
    for i in range(0, len(masks), 8):
        x = np.stack([crop(rgb, m) for m in masks[i : i + 8]])
        vectors = net.get_image_features(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2))
        emb.append(torch.nn.functional.normalize(vectors).numpy())
    vec = np.concatenate(emb)
    scores = vec @ features.T * float(net.logit_scale.exp())
    rows = []
    for vals in scores:
        order = np.argsort(-vals)
        rank = []
        for idx in order:
            motion, word = labels[idx]
            if any(t["motion"] == motion for t in rank):
                continue
            rank.append(
                dict(motion=motion, label=word, gap=round(float(vals[order[0]] - vals[idx]), 3))
            )
            if len(rank) >= 4:
                break
        rows.append(rank)
    return rows, vec
