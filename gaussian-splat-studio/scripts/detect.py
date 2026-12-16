"""Open vocabulary part proposals. Box coordinates are fractions of the full input."""

from functools import lru_cache
import numpy as np
import torch
from PIL import Image

DETECT = (
    "IDEA-Research/grounding-dino-tiny",
    "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    {
        "config.json": (1644, "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a"),
        "preprocessor_config.json": (
            457,
            "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
        ),
        "tokenizer_config.json": (
            1237,
            "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
        ),
        "special_tokens_map.json": (
            125,
            "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
        ),
        "added_tokens.json": (
            82,
            "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
        ),
        "tokenizer.json": (
            711396,
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        ),
        "vocab.txt": (231508, "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
        "model.safetensors": (
            689359096,
            "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
        ),
    },
)

DEFAULTS = {
    "wheel": "spin",
    "rotor blades": "spin",
    "gear": "spin",
    "propeller": "spin",
    "ball": "bob",
    "vehicle": "slide",
    "hanging object": "swing",
    "mechanical arm": "swing",
    "lamp": "glow",
    "screen": "glow",
    "flag": "sway",
    "animal": "breathe",
    "bird": "breathe",
    "fish": "swim",
    "boat": "bob",
    "tree": "sway",
    "grass": "sway",
    "water surface": "wave",
    "waterfall": "stream",
    "smoke": "smoke",
    "cloud": "drift",
    "flower": "sway",
}


@lru_cache(1)
def model(path):
    from transformers import AutoTokenizer, GroundingDinoForObjectDetection

    tok = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, token=False
    )
    net = GroundingDinoForObjectDetection.from_pretrained(
        str(path),
        local_files_only=True,
        token=False,
        use_safetensors=True,
        disable_custom_kernels=True,
    ).eval()
    return tok, net


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    inter = max(0, min(w, p) - max(x, u)) * max(0, min(h, q) - max(y, v))
    return inter / max(1e-6, (w - x) * (h - y) + (p - u) * (q - v) - inter)


@torch.inference_mode()
def locate(image, path, phrases, limit=20, threshold=0.2):
    tok, net = model(path)
    phrases = list(
        dict.fromkeys(s.lower().strip().strip(".") for s in phrases if s.strip().strip("."))
    )
    if not phrases:
        return []
    if any(len(x) > 90 for x in phrases):
        raise ValueError("Use short object nouns for queries")
    caption = "".join(w + ". " for w in phrases)
    inp = tok(caption, return_tensors="pt", return_offsets_mapping=True)
    spans = inp.pop("offset_mapping")[0].numpy()
    if len(spans) > 250:
        raise ValueError("Too many labels. Use a shorter list.")
    scale = min(800 / min(image.size), 1320 / max(image.size))
    img = image.resize(
        tuple(max(32, round(i * scale)) for i in image.size), Image.Resampling.BILINEAR
    )
    pixels = (np.asarray(img, "f") / 255.0 - np.array([0.485, 0.456, 0.406], "f")) / np.array(
        [0.229, 0.224, 0.225], "f"
    )
    out = net(pixel_values=torch.from_numpy(pixels).permute(2, 0, 1)[None], **inp)
    values = out.logits[0].sigmoid().numpy()
    scores = []
    start = 0
    for name in phrases:
        keep = np.where(
            (spans[:, 0] >= start) & (spans[:, 0] < start + len(name)) & (spans[:, 1] > 0)
        )[0]
        scores.append(values[:, keep].mean(1) if len(keep) else np.zeros(len(values)))
        start += len(name) + 2
    scores = np.array(scores).T
    values = scores.max(1)
    result = []
    for j in values.argsort()[::-1]:
        if values[j] < threshold or len(result) >= limit:
            break
        x, y, w, h = out.pred_boxes[0, j].tolist()
        if w * h > 0.84 or w * h < 0.00045 or min(w, h) < 0.011:
            continue
        box = [
            round(float(np.clip(a, 0, 1)), 5) for a in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        ]
        if any(iou(row["box"], box) > 0.65 for row in result):
            continue
        name = phrases[scores[j].argmax()]
        if sum(r["label"] == name for r in result) >= 4:
            continue
        result.append(dict(label=name, box=box, score=round(float(values[j]), 4)))
    return result
