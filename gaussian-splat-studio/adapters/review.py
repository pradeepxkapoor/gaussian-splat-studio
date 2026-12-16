"""Build a local, read-only choice page for the current Studio review."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import runtime  # noqa: E402

runtime.configure()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import planning  # noqa: E402
import recover  # noqa: E402
import revisions  # noqa: E402


def local_prefix(root):
    """For simple paths only, offer a command to paste in the same terminal."""
    paths = []
    for path in [Path(sys.executable).absolute(), SCRIPTS / "studio.py", root]:
        # Do not resolve a virtualenv Python symlink to the global interpreter.
        if path.is_relative_to(Path.cwd()):
            value = "./" + path.relative_to(Path.cwd()).as_posix()
        else:
            value = path.as_posix()
        if not re.fullmatch(r"[a-zA-Z0-9 _./:()\-]+", value):
            return None
        paths.append("'" + value + "'")
    python, script, project = paths
    prefix = "& " if os.name == "nt" else ""
    return f"{prefix}{python} -B -X utf8 {script} resolve {project}"


def data_uri(img):
    raw = io.BytesIO()
    img.save(raw, format="PNG")
    return "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode("ascii")


def payload(root, expected=None, *, copy_command=True):
    # Recompute the questions from the validated project. Do not trust the display files.
    state, token, groups, rows = revisions.load(root, expected)
    evidence = recover.active(root)
    for name in ("regions.npz", "source.png"):
        if (evidence / name).resolve() != evidence / name:
            raise ValueError("Use the local inventory files for this review")
    with Image.open(evidence / "source.png") as original:
        image = original.convert("RGB")
        image.info.clear()
    with np.load(evidence / "regions.npz", allow_pickle=False) as data:
        masks = data["masks"]
    if masks.shape != (len(rows), image.height, image.width) or masks.dtype != np.bool_:
        raise ValueError("Inventory masks no longer match the original still")
    parts = []
    for n, (row, mask) in enumerate(zip(rows, masks), start=1):
        if row["id"] != n or not mask.any():
            raise ValueError("Invalid region or missing mask")
        bitmap = Image.fromarray(mask)
        x, y, r, b = bitmap.getbbox()
        parts.append(
            dict(
                id=n,
                name=row["name"],
                motion=row.get("motion"),
                area=int(mask.sum()),
                pixels=data_uri(bitmap.crop((x, y, r, b))),
                x=x,
                y=y,
            )
        )
    pending = revisions.questions(groups)
    if not pending:
        raise ValueError("There are no unresolved choices")
    kept = []
    for slot, group in enumerate(groups, start=1):
        if group.get("skip") or any(q["slot"] == slot for q in pending):
            continue
        choice = group["options"][0]
        kept.append(
            dict(
                slot=slot,
                request=group["request"],
                id=choice["id"],
                motion=choice["motion"],
            )
        )
    return dict(
        token=token,
        task=state["task"],
        parts=parts,
        kept=kept,
        questions=pending,
        kinds=sorted(planning.KINDS),
        original=data_uri(image),
        prefix=local_prefix(root) if copy_command else None,
        shell="PowerShell" if os.name == "nt" else "shell",
    )


def build(project, expected=None):
    root = Path(project).resolve(strict=True)
    data = payload(root, expected)
    token = data["token"]
    if not re.fullmatch("[a-f0-9]{12}", token):
        raise ValueError("Invalid review ID")
    template = (HERE / "review.html").read_text(encoding="utf-8")
    content = render(template, data)
    target = root / f"review-{token}.html"
    if target.resolve() != target:
        raise ValueError("Unexpected link at the review page")
    if target.exists():
        existing = target.read_bytes()
        if existing == content:
            return target
        if not existing.startswith(
            b"<!doctype html>\n<!-- Gaussian Splat Studio review -->"
        ):
            raise ValueError("A different file already occupies this review page")
    with tempfile.TemporaryDirectory(prefix=".rv-", dir=root) as temp:
        draft = Path(temp) / "page.html"
        draft.write_bytes(content)
        os.replace(draft, target)
    return target


def render(template, data):
    if template.count("/*REVIEW*/{}") != 1:
        raise ValueError("Missing review page template")
    encoded = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    encoded = (
        encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    return template.replace("/*REVIEW*/{}", encoded).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project", type=Path)
    parser.add_argument(
        "--review-id", help="Check that this is still the expected review"
    )
    opts = parser.parse_args()
    path = build(opts.project, opts.review_id)
    print(json.dumps(dict(review_page=str(path))))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit("Studio review: " + str(exc))
