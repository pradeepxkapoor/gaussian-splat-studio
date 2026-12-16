"""Bind a trusted local folder to a fixed Studio action, without shell interpolation."""

import json
from pathlib import Path, PureWindowsPath

TASKS = ("create", "analyze", "plan", "preview", "export")
MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ANALYSIS = {"image", "vision", "analysis_size", "grid", "regions", "depth"}
SELECTION = {"intent", "intent_file", "auto", "camera_only", "select", "recipe"}
STAGE = {"size", "arc", "tilt", "relief", "fill", "seed"}
DELIVERY = {"seconds", "fps", "crf"}
NUMERIC = {
    "analysis_size",
    "grid",
    "regions",
    "size",
    "arc",
    "tilt",
    "relief",
    "seed",
    "seconds",
    "fps",
    "crf",
}
FIELDS = {
    "create": ANALYSIS | SELECTION | STAGE | DELIVERY,
    "analyze": ANALYSIS,
    "plan": SELECTION,
    "preview": SELECTION | STAGE,
    "export": DELIVERY | {"take"},
}


def attach(sub):
    p = sub.add_parser(
        "run",
        help="Process a prepared folder containing one image, optional request.txt or studio.json",
    )
    p.add_argument("folder", nargs="?", type=Path, default=Path("."))
    p.add_argument(
        "--task", choices=TASKS, help="Use create unless the caller selects another action"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the bound job without writing any project files",
    )
    p.set_defaults(action=run)


def distinct(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError(f"Duplicate field in studio.json: {k}")
        data[k] = v
    return data


def child(base, name, *, directory=False):
    if not isinstance(name, str) or not name.strip() or "\0" in name:
        raise ValueError("Use a nonempty relative path in the job directory")
    local = Path(name)
    win = PureWindowsPath(name)
    if win.anchor or local.anchor or ".." in local.parts or ".." in win.parts or ":" in name:
        raise ValueError("Paths must stay inside the job folder")
    dst = (base / local).resolve()
    if dst == base or not dst.is_relative_to(base):
        raise ValueError("Paths must stay inside the job folder")
    if directory:
        if dst.exists() and not dst.is_dir():
            raise ValueError("Use a directory for project")
    elif not dst.is_file():
        raise ValueError(f"Missing job file: {name}")
    return dst


def config_for(folder):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError("Choose the prepared job folder")
    d = {}
    if (folder / "studio.json").exists():
        config = child(folder, "studio.json")
        if config.stat().st_size > 65536:
            raise ValueError("Keep studio.json within 64 KiB")
        d = json.loads(config.read_text(encoding="utf-8-sig"), object_pairs_hook=distinct)
        if not isinstance(d, dict):
            raise ValueError("studio.json must contain a JSON object")
    return d


def preview_exists(folder):
    folder = Path(folder).resolve()
    d = config_for(folder)
    root = child(folder, d.get("project", "run"), directory=True)
    if not (root / "current.json").is_file():
        return False
    current = json.loads(child(root, "current.json").read_text(encoding="utf8"))
    token = current.get("take") if isinstance(current, dict) else None
    if (
        not isinstance(token, str)
        or len(token) != 12
        or any(c not in "0123456789abcdef" for c in token)
    ):
        raise ValueError("Invalid current take")
    return all(
        child(root, token, directory=True).joinpath(name).is_file()
        for name in ("preview.json", "motion.json", "scene.ply")
    )


def bind(folder, task=None):
    folder = Path(folder).resolve()
    d = config_for(folder)
    if "task" in d and task and d["task"] != task:
        raise ValueError("Requested action conflicts with studio.json")
    task = d.pop("task", task or "create")
    if task not in TASKS:
        raise ValueError("Use a supported Studio job action")
    project = child(folder, d.pop("project", "run"), directory=True)
    unknown = set(d) - FIELDS[task]
    if unknown:
        raise ValueError(f"Unexpected fields for {task}: " + ", ".join(sorted(unknown)))
    args = [task]
    if task in ("create", "analyze"):
        if "image" not in d:
            images = [p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in MEDIA]
            if len(images) != 1:
                raise ValueError("Give one image or set image in studio.json")
            d["image"] = images[0]
        args.append(str(child(folder, d.pop("image"))))
    args.append(str(project))
    if task in ("create", "plan", "preview"):
        if len(set(d) & SELECTION) > 1:
            raise ValueError("Use one request source per job")
        if not set(d) & SELECTION:
            if (folder / "request.txt").is_file():
                d["intent_file"] = "request.txt"
            elif task == "create":
                d["auto"] = True
    if "vision" in d and d["vision"] not in ("off", "auto", "required"):
        raise ValueError("Use off, auto or required for vision. Install weights separately.")
    for k, v in sorted(d.items()):
        option = "--" + k.replace("_", "-")
        if k in ("auto", "camera_only"):
            if v is not True:
                raise ValueError(f"Use true to request {k}")
            args.append(option)
            continue
        if k in NUMERIC:
            if type(v) not in (int, float) or not float("-inf") < v < float("inf"):
                raise ValueError(f"Use a finite JSON number for {k}")
        elif not isinstance(v, str) or not v.strip():
            raise ValueError(f"Use a nonempty string for {k}")
        if k in ("depth", "intent_file", "recipe"):
            v = child(folder, v)
        args.append(option + "=" + str(v))
    if task == "export":
        args.append("--verify")
    return args


def run(a):
    import workflow

    # Parse the same public CLI options. Never interpret any field as shell commands.
    from argparse import ArgumentParser

    parser = ArgumentParser(prog="studio.py")
    workflow.attach(parser.add_subparsers(dest="command", required=True))
    bound = parser.parse_args(bind(a.folder, a.task))
    if a.dry_run:
        workflow.preflight(bound, bound.project, {})
        job = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(bound).items()
            if k != "action" and v is not None
        }
        return dict(job=job, dry_run=True)
    return workflow.dispatch(bound)
