"""Build resumable animation projects. Each approved selection has its own replayable take."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import planning
import briefing
import revisions
import regions
from regions import put, get, digest


def attach(sub):
    revisions.attach(sub)

    def cmd(key, doc):
        p = sub.add_parser(key, help=doc, description=doc)
        p.set_defaults(action=dispatch)
        return p

    p = cmd("models", "List optional vision weights. Download only on explicit request.")
    p.add_argument(
        "--download", nargs="+", choices=("depth", "mask", "detect", "label", "all"), default=[]
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Compare custom model directories with pinned SHA-256 values",
    )
    for key, doc in [
        ("splat", "Build an editable Gaussian scene and still proof without choosing motion"),
        ("create", "Go from one image to a verified animated Gaussian project"),
        ("analyze", "Find candidate parts and estimate depth for a new project"),
        ("plan", "Resolve a short request or selection against existing numbered parts"),
        (
            "preview",
            "Build an editable take and inspect its movement, coverage and still quality",
        ),
        ("export", "Replay a previewed take, encode it and decode every frame"),
    ]:
        p = cmd(key, doc)
        if key in ("splat", "create", "preview", "export"):
            p.add_argument(
                "--device", default="cpu", help="Compositing device, cpu, gpu or gpu:INDEX"
            )
        if key in ("analyze", "create", "splat"):
            p.add_argument("source", type=Path)
            p.add_argument("project", nargs="?", type=Path)
            p.add_argument("--out", type=Path, help="Alternate way to specify project directory")
            p.add_argument(
                "--vision",
                choices=("off", "auto", "required", "download"),
                default="auto",
                help="auto uses existing weights only. off uses contrast and color segments.",
            )
            p.add_argument(
                "--depth", help="Optional near-bright depth image or local depth model folder"
            )
            p.add_argument(
                "--analysis-size",
                type=int,
                help="Long edge for reusable analysis, 96 to 1080. Defaults to at least 768 or the requested output size.",
            )
            p.add_argument("--grid", type=int, default=14, help="Prompt grid resolution per side")
            p.add_argument("--regions", type=int, default=26, help="Maximum region candidates")
            p.add_argument(
                "--mask",
                action="append",
                default=[],
                help="White foreground PNG, optionally name=path. Repeat for multiple masks.",
            )
            p.add_argument(
                "--box",
                action="append",
                type=float,
                nargs=4,
                default=[],
                metavar=("L", "T", "R", "B"),
                help="Normalized box. Requires SAM.",
            )
            p.add_argument(
                "--query",
                action="append",
                default=[],
                help="One extra detector phrase. Repeat for multiple objects.",
            )
        else:
            p.add_argument("project", type=Path)
        if key not in ("splat", "export"):
            p.add_argument(
                "--no-search",
                action="store_true",
                help="Skip the local second pass for unresolved phrases",
            )
            group = p.add_mutually_exclusive_group()
            group.add_argument(
                "--select", help="Comma-separated id:motion[:strength], e.g. 2:swing,4:glow:0.8"
            )
            group.add_argument("--recipe", type=Path, help="Version 1 JSON or YAML recipe")
            group.add_argument(
                "--intent", help="Short English movement request. Use one clause per target."
            )
            group.add_argument("--intent-file", type=Path, help="Verbatim request in a UTF-8 file")
            group.add_argument(
                "--auto",
                action="store_true",
                help="Choose confident movements. Fall back to camera parallax for open-ended work.",
            )
            group.add_argument(
                "--camera-only",
                action="store_true",
                help="Animate the camera while keeping every object at rest",
            )
        if key in ("preview", "create", "splat"):
            p.add_argument(
                "--size", type=int, default=640, help="Rendered long edge, limited by analysis"
            )
            if key == "splat":
                p.set_defaults(arc=0.0, tilt=0.0, fill="learned", seed=37)
                p.add_argument("--relief", type=float, default=0.69)
                continue
            p.add_argument(
                "--arc",
                type=float,
                help="Horizontal camera amplitude in degrees. 0 locks both axes unless tilt is specified.",
            )
            p.add_argument("--tilt", type=float, help="Vertical camera amplitude in degrees")
            p.add_argument("--relief", type=float, default=0.69)
            p.add_argument("--fill", choices=("learned", "mean", "nearest"), default="learned")
            p.add_argument("--seed", type=int, default=37)
        if key in ("create", "export"):
            p.add_argument("--seconds", type=float)
            p.add_argument("--fps", type=int)
            p.add_argument(
                "--crf",
                type=int,
                help="Initial H.264 CRF (default 10). Retry at higher quality on compression discontinuities.",
            )
            p.add_argument(
                "--verify",
                action="store_true",
                help="Always verified. Use this to recheck a cached export.",
            )
        if key == "export":
            p.add_argument("--take", help="Take ID from an earlier preview")


def model_status(a):
    import vision

    report = {}
    for k, (name, rev, files) in vision.ASSETS.items():
        mode = "download" if k in a.download or "all" in a.download else "auto"
        root = vision.model_dir(k, mode)
        status = dict(
            model=name,
            revision=rev,
            bytes=sum(n for n, h in files.values()),
            installed=root is not None,
            path=str(root) if root else None,
        )
        if a.verify and root:
            status["matches_pins"] = all(
                vision._valid(root / f, n, h) for f, (n, h) in files.items()
            )
        report[k] = status
    return dict(
        models=report, notes="No image uploads. Install scripts/depth.txt for vision inference."
    )


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :12
    ]


def engine_version():
    """A change to code or the learned model invalidates old preview caches, never prior takes."""
    root = Path(__file__).resolve().parent
    from repair import weights

    # Git may check out equivalent sources with LF or CRLF. Match Python's
    # universal newlines so an identical checkout can reuse the same take.
    sources = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in root.glob("*.py")
    }
    return fingerprint({**sources, "repair.npz": digest(weights())})


def mask_signature(spec):
    name, sep, filename = spec.partition("=")
    return [name if sep else "", digest(filename if sep else name)]


def analyze(a, root):
    if a.depth == "download":
        raise ValueError("Use --vision download to opt in to model downloads")
    d = Path(a.depth) if a.depth else None
    signature = dict(
        source=digest(a.source),
        vision=a.vision,
        depth=digest(d) if d and d.is_file() else str(d.resolve()) if d else None,
        masks=[mask_signature(m) for m in a.mask],
        boxes=a.box,
        queries=a.query,
        size=a.analysis_size,
        grid=a.grid,
        maximum=a.regions,
    )
    if (root / "analysis.json").exists():
        info = get(root / "analysis.json")
        if info.get("input") != signature:
            raise ValueError(
                "Source or analysis options differ. Use a new RUN or preview the existing RUN."
            )
        return info, True
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Use a new or empty RUN directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".parts-") as work:
        stage = Path(work) / "a"
        info = regions.analyze(
            a.source,
            stage,
            size=a.analysis_size,
            depth=a.depth,
            vision_mode=a.vision,
            grid=a.grid,
            maximum=a.regions,
            masks=a.mask,
            boxes=a.box,
            queries=a.query,
        )
        info["input"] = signature
        put(stage / "analysis.json", info)
        (stage / "candidates.txt").write_text(
            planning.prompt(info["regions"]) + "\n", encoding="utf8"
        )
        if root.exists():
            # Respect a caller-supplied directory, including its permissions. Publish the
            # inventory last, so interrupted analyses cannot masquerade as complete.
            if any(root.iterdir()):
                raise ValueError("Another writer is using this RUN")
            for file in sorted(stage.iterdir(), key=lambda p: p.name == "analysis.json"):
                file.rename(root / file.name)
        else:
            stage.rename(root)
    return info, False


def request(a):
    if a.intent_file:
        brief = a.intent_file.read_text(encoding="utf-8-sig").strip()
    else:
        brief = a.intent
    if brief is not None:
        if not brief.strip() or len(brief) > 4096:
            raise ValueError("Give a short, nonempty movement request")
        return dict(intent=brief)
    if a.recipe:
        return planning.read_recipe(a.recipe)
    if a.select is not None:
        return dict(motions=a.select)
    if a.auto:
        return dict(auto=True)
    if a.camera_only:
        return dict(camera_only=True)
    return None


def allowed(obj, keys, where):
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a {where} object")
    extra = set(obj) - set(keys.split())
    if extra:
        raise ValueError("Unknown " + where + " keys: " + ", ".join(map(str, extra)))


def options(recipe):
    allowed(recipe, "version motion motions intent auto camera_only camera loop output", "recipe")
    if type(recipe.get("version", 1)) is not int or recipe.get("version", 1) != 1:
        raise ValueError("Expected a version 1 recipe object")
    if sum(k in recipe for k in ("motion", "motions", "intent", "auto", "camera_only")) != 1:
        raise ValueError("Choose exactly one of motions, motion, intent, auto or camera_only")
    if "camera_only" in recipe and recipe["camera_only"] is not True:
        raise ValueError("Set camera_only to true")
    if "intent" in recipe:
        brief = recipe["intent"]
        if not isinstance(brief, str) or not brief.strip() or len(brief) > 4096:
            raise ValueError("Use a short English request")
    if "auto" in recipe and recipe["auto"] is not True:
        raise ValueError("Use auto: true to enable automatic selection")
    camera = recipe.get("camera", {})
    allowed(camera, "arc tilt movement range", "camera")
    if (
        camera.get("movement", "gentle_arc") not in ("gentle_arc", "locked")
        or camera.get("range", "test_coverage") != "test_coverage"
    ):
        raise ValueError("Choose gentle_arc or locked with test_coverage")
    if "arc" in camera:
        planning.number(camera["arc"], 0, 15, "arc")
    if "tilt" in camera:
        planning.number(camera["tilt"], 0, 8, "tilt")
    loop = recipe.get("loop", {})
    allowed(loop, "seconds fps", "loop")
    encode_options(None, None, loop)
    output = recipe.get("output", {})
    allowed(output, "aspect_ratio include_editable_scene verify_loop", "output")
    if output.get("aspect_ratio", "source") != "source" or any(
        output.get(k, True) is not True for k in ("include_editable_scene", "verify_loop")
    ):
        raise ValueError("The output keeps the source aspect, editable scene and loop verification")


def encode_options(seconds, fps, loop):
    duration = planning.number(
        seconds if seconds is not None else loop.get("seconds", 4), 0.02, 600, "seconds"
    )
    speed = planning.number(fps if fps is not None else loop.get("fps", 24), 1, 120, "fps", True)
    if duration * speed < 2 or abs(duration * speed - round(duration * speed)) > 1e-6:
        raise ValueError("Use a duration giving at least two frames and a whole frame count")
    return dict(seconds=duration, fps=speed)


def choices(root, rows, recipe):
    options(recipe)
    if recipe.get("camera_only"):
        return []
    if "intent" in recipe:
        brief = recipe["intent"]
        entries = planning.suggested(rows, brief)
    else:
        with np.load(root / "regions.npz", allow_pickle=False) as data:
            entries = planning.requested(rows, data["masks"], recipe)
    if not entries and recipe.get("auto"):
        return []
    return planning.resolve(rows, entries)


def studio_config(a, recipe):
    camera = recipe.get("camera", {})
    locked = camera.get("movement") == "locked" or planning.lock_request(recipe.get("intent", ""))
    arc = a.arc if a.arc is not None else camera.get("arc", 0.0 if locked else 3.0)
    tilt = a.tilt if a.tilt is not None else camera.get("tilt", 0.0 if locked or arc == 0 else 0.38)
    if locked and (arc or tilt):
        raise ValueError("A locked view conflicts with the requested camera movement")
    if not 0 < a.relief <= 1.5:
        raise ValueError("Use relief greater than 0 and at most 1.5")
    return dict(
        size=planning.number(a.size, 96, 1080, "size", True),
        arc=planning.number(arc, 0, 15, "arc"),
        tilt=planning.number(tilt, 0, 8, "tilt"),
        relief=a.relief,
        fill=a.fill,
        seed=planning.number(a.seed, 0, 2**32 - 17, "seed", True),
    )


def take_path(root, take):
    if (
        not isinstance(take, str)
        or len(take) != 12
        or any(c not in "0123456789abcdef" for c in take)
    ):
        raise ValueError("Invalid take ID. Use the 12 digits from preview.")
    path = root / take
    if path.resolve().parent != root.resolve():
        raise ValueError("Invalid project subfolder")
    return path


def still_take(a, root, evidence, report):
    """Reuse analysis, leave any motion plan intact and fit exactly one rest view."""
    from scene import build
    from kinetics import Player
    from inspection import still_check
    from PIL import Image

    config = studio_config(a, {})
    settings = dict(
        engine=engine_version(),
        source=digest(evidence / "analysis.json"),
        config=config,
        still=True,
        renderer=report["renderer"],
    )
    take = fingerprint(settings)
    dest = take_path(root, take)
    cached = dest.exists()
    if not cached:
        with tempfile.TemporaryDirectory(dir=root, prefix=".take-") as work:
            stage = Path(work) / "s"
            model = build(evidence, stage, [], **config)
            player = Player(stage, device=report["device"])
            front = player.frame(0)
            Image.fromarray(front).save(stage / "still.png")
            with Image.open(stage / "reference.png") as image:
                psnr, ssim = still_check(np.asarray(image.convert("RGB")), front)
            put(stage / "settings.json", settings)
            put(
                stage / "still.json",
                dict(
                    source_psnr=psnr, source_ssim=ssim, points=model["points"], size=model["size"]
                ),
            )
            stage.rename(dest)
    else:
        if get(dest / "settings.json") != settings:
            raise ValueError("Invalid cached take. Use a fresh project folder.")
        Player(dest)  # verify the cached PLY, camera, rig and layers
    score = get(dest / "still.json")
    put(root / "current.json", dict(take=take))
    if score["source_psnr"] < 24:
        report["warnings"].append("Check the rest pose against the source")
    report.update(
        take=take,
        directory=str(dest),
        cached_scene=cached,
        ply=str(dest / "scene.ply"),
        still=str(dest / "still.png"),
        **score,
    )
    return report


def preview(a, root, recipe, entries, report, evidence):
    from scene import build
    from kinetics import Player
    from inspection import preview as inspect

    config = studio_config(a, recipe)
    if not entries and not (config["arc"] or config["tilt"]):
        raise ValueError(
            "A fixed camera needs a moving part. Pick one using --select or supply a mask."
        )
    settings = dict(
        engine=engine_version(),
        renderer=report["renderer"],
        source=digest(evidence / "analysis.json"),
        entries=entries,
        config=config,
        recipe=recipe,
    )
    take = fingerprint(settings)
    dest = take_path(root, take)
    cached = dest.exists()
    if not cached:
        with tempfile.TemporaryDirectory(dir=root, prefix=".take-") as work:
            stage = Path(work) / "s"
            build(evidence, stage, entries, **config)
            player = Player(stage, device=report["device"])
            inspect(player, auto_arc=a.arc is None and "arc" not in recipe.get("camera", {}))
            put(stage / "settings.json", settings)
            selection = dict(motions=entries) if entries else dict(camera_only=True)
            put(
                stage / "recipe.json",
                dict(
                    version=1,
                    **selection,
                    camera=dict(arc=player.cfg["arc"], tilt=player.info["tilt"]),
                    loop=recipe.get("loop", {}),
                ),
            )
            stage.rename(dest)
    elif get(dest / "settings.json") != settings:
        raise ValueError("Invalid cached take. Use a fresh project folder.")
    player = Player(dest, device=report["device"])
    metrics = get(dest / "preview.json")
    put(root / "current.json", dict(take=take))
    report.update(
        take=take,
        directory=str(dest),
        cached_preview=cached,
        points=len(player.c),
        arc=player.cfg["arc"],
        tilt=player.info["tilt"],
        still=str(dest / "still.png"),
        preview=str(dest / "preview.png"),
        parts=str(dest / "parts.png"),
        recipe=str(dest / "recipe.json"),
        quality={
            k: metrics[k]
            for k in (
                "source_psnr",
                "source_ssim",
                "motion_fraction",
                "render_seconds_per_frame",
            )
        },
    )
    report["warnings"] += metrics["warnings"]
    return player


def verified_encode(player, temp, spec):
    """Reuse the exact same RGB frames if compression disturbs a clean analytical seam."""
    import shutil
    from cinema import encode
    from inspection import decode, CompressionError

    leg = spec["seconds"] * spec["fps"]
    span = player.cam.width * player.cam.height * 3
    needed = int(span * leg)
    # Limit spooling to short clips and machines with spare capacity. Stream all others.
    spool = (
        needed < 2_500_000_000 and shutil.disk_usage(temp.parent).free > 3 * needed + 300_000_000
    )
    cache = temp.with_suffix(".rgb")
    attempts = []
    # Preserve a requested lossless export. For ordinary movies try a constant
    # quantizer after CRF fails before resorting to a less portable profile.
    levels = list(dict.fromkeys([spec["crf"], min(4, spec["crf"]), min(1, spec["crf"])]))
    if spec["crf"] > 0:
        levels += [None, 0]
    for crf in levels:
        settings = dict(spec, crf=crf)
        if crf is None:
            del settings["crf"]
            settings["qp"] = 1
        if spool and cache.exists():

            def replay(t):
                data.seek(round((t % 1) * leg) * span)
                return np.frombuffer(data.read(span), dtype="u1").reshape(
                    player.cam.height, player.cam.width, 3
                )

            with cache.open("rb") as data:
                timing = encode(temp, replay, **settings)
        elif spool:

            def capture(t):
                image = player.frame(t)
                if t < 1.0:
                    data.write(image.tobytes())
                return image

            with cache.open("wb") as data:
                timing = encode(temp, capture, **settings)
        else:
            timing = encode(temp, player.frame, **settings)
        if timing["adjacent_peak"] <= 0 or timing["wrap"] > 1.5 * timing["adjacent_peak"]:
            raise ValueError(
                "Sampled motion is static or jumps at the seam. Adjust fps, duration or cycles."
            )
        try:
            check = decode(temp, temp.with_suffix(".png"))
            # Retry only when compression removed motion that the renderer produced.
            if crf != 0 and check["same_adjacent"] > timing["same_adjacent"]:
                raise CompressionError("Compression replaced motion with repeated frames")
            # A predictive codec can create a visible cadence change at the I-frame.
            if (
                crf is not None
                and crf > (0 if spool else 4)
                and "Inspect cadence at the seam" in check["warnings"]
                and check["wrap"] > 1.45 * timing["wrap"]
            ):
                raise CompressionError("Compression changed cadence at the seam")
        except CompressionError as e:
            if crf == 0:
                raise
            level = dict(crf=crf) if crf is not None else dict(qp=1)
            attempts.append(dict(level, error=str(e)))
            label = f"CRF {crf}" if crf is not None else "QP 1"
            print(f"{label}: {e}. Retrying compression.", file=sys.stderr)
            continue
        check.update(
            sha256=digest(temp),
            encoding=settings,
            bytes=timing["bytes"],
            compression_retries=attempts,
            raw_same_adjacent=timing["same_adjacent"],
            reused_samples=bool(attempts and spool),
        )
        if crf == 0:
            check["warnings"].append("Lossless YUV encoding. Verify player compatibility.")
        return check


def export(a, player, report):
    from inspection import decode

    dest = player.folder
    loop = get(dest / "settings.json")["recipe"].get("loop", {})
    last = dest / "latest.json"
    previous = get(last).get("requested", {}) if last.is_file() and a.command == "export" else {}
    spec = encode_options(a.seconds, a.fps, {**loop, **previous})
    spec["crf"] = planning.number(
        a.crf if a.crf is not None else previous.get("crf", 10), 0, 51, "crf", True
    )
    stamp = fingerprint(
        dict(motion=digest(dest / "motion.json"), encode=spec, renderer=report["renderer"])
    )
    video = dest / (stamp + ".mp4")
    receipt = video.with_suffix(".check.json")
    proof = video.with_suffix(".png")
    cached = receipt.is_file() and video.is_file()
    if cached:
        check = get(receipt)
        if check["sha256"] != digest(video):
            raise ValueError("Movie changed outside this project. Verify the file manually.")
    else:
        if video.exists() or receipt.exists():
            raise ValueError("Incomplete earlier export. Choose a different fps or CRF.")
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".film-") as work:
            temp = Path(work) / "v.mp4"
            check = verified_encode(player, temp, spec)
            temp.with_suffix(".video.json").rename(video.with_suffix(".video.json"))
            temp.with_suffix(".png").rename(proof)
            temp.rename(video)
            put(receipt, check)
    if cached and (a.verify or not proof.is_file()):
        check.update(decode(video, proof))
        if check["encoding"].get("crf") == 0:
            check["warnings"].append("Lossless YUV encoding. Verify player compatibility.")
        put(receipt, check)
    report.update(
        movie=str(video),
        encoding=check["encoding"],
        cached_export=cached,
        verification=str(receipt),
        seam_sheet=str(proof),
        verified={
            k: check[k]
            for k in (
                "frames",
                "width",
                "height",
                "fps",
                "wrap",
                "interior_peak",
                "same_adjacent",
            )
        },
    )
    report["warnings"] += check["warnings"]
    put(last, dict(movie=video.name, sha256=check["sha256"], requested=spec))


class NeedsReview(ValueError):
    """The CLI returns this review as JSON and exits unsuccessfully, with the project intact."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = dict(
            report,
            status="review",
            reason=message,
            next=(
                "Check the unresolved slots on the sheet, then run resolve RUN PICKS."
                if report.get("unresolved")
                else "Inspect the sheet and retry preview with an explicit --select or --recipe."
            ),
        )


def verified_inventory(folder):
    info = get(folder / "analysis.json")
    if not isinstance(info, dict) or info.get("version") != 1:
        raise ValueError("Unsupported analysis format")
    for name in ("source.png", "depth.npy", "regions.npz"):
        if digest(folder / name) != info.get("checksums", {}).get(name):
            raise ValueError(f"{name} changed. Use a fresh analysis.")
    features = info.get("checksums", {}).get("features.npy")
    if features and digest(folder / "features.npy") != features:
        raise ValueError("features.npy changed. Use a fresh analysis.")
    if not info.get("assembly_version") and any(
        r.get("motion") == "spin" for r in info.get("regions", [])
    ):
        import subjects

        with np.load(folder / "regions.npz", allow_pickle=False) as data:
            subjects.opposing_parts(info["regions"], data["masks"])
    return info


def action_summary(row, entry):
    """Preserve conflicting labels so the operator can see what supported a selected action."""
    label = row["name"]
    hint = next(iter(row.get("hints", [])), {})
    result = dict(id=entry["id"], part=label, motion=entry["motion"])
    if (
        row["origin"] == "detector"
        and hint.get("motion") == entry["motion"]
        and row.get("separation", 0) >= 1.35
    ):
        other = hint["label"]
        if label != other and not planning.keywords(label) & planning.keywords(other):
            result.update(part=other, detector_label=label)
    return result


def preflight(a, root, report, corrected=None):
    """Check settings before expensive inference. Both runs and dry runs share this path."""
    if a.command == "export":
        if a.crf is not None:
            planning.number(a.crf, 0, 51, "crf", True)
        if a.take is not None:
            take_path(root, a.take)
        if a.seconds is not None:
            planning.number(a.seconds, 0.02, 600, "seconds")
        if a.fps is not None:
            planning.number(a.fps, 1, 120, "fps", True)
        if a.seconds is not None and a.fps is not None:
            encode_options(a.seconds, a.fps, {})
        return None
    recipe = None if a.command == "splat" else request(a) if corrected is None else corrected
    if recipe:
        options(recipe)
        if "intent" in recipe:
            original = recipe
            recipe = briefing.resolve(
                recipe, seconds=getattr(a, "seconds", None), fps=getattr(a, "fps", None)
            )
            if recipe != original:
                report["interpreted"] = recipe
            options(recipe)
    if a.command in ("create", "preview", "splat"):
        settings = studio_config(a, recipe or {})
        if (recipe or {}).get("camera_only") and not (settings["arc"] or settings["tilt"]):
            raise ValueError(
                "A fixed camera needs a moving part. Pick one using --select or supply a mask."
            )
    if a.command == "create":
        if a.crf is not None:
            planning.number(a.crf, 0, 51, "crf", True)
        if recipe or not (root / "plan.json").is_file():
            encode_options(a.seconds, a.fps, (recipe or {}).get("loop", {}))
    if a.command in ("analyze", "create", "splat"):
        if a.analysis_size is None:
            a.analysis_size = max(768, getattr(a, "size", 0))
        planning.number(a.analysis_size, 96, 1080, "analysis size", True)
        planning.number(a.grid, 6, 24, "grid", True)
        planning.number(a.regions, 1, 64, "regions", True)
    return recipe


def dispatch(a, *, corrected=None):
    if a.command == "models":
        return model_status(a)
    root = a.project
    if getattr(a, "out", None):
        if root:
            raise ValueError("Give RUN once, either as a path or with --out")
        root = a.out
    if not root:
        raise ValueError("Choose a project folder RUN")
    report = dict(project=str(root), warnings=[])
    if a.command in ("splat", "create", "preview", "export"):
        from raster import accelerator

        device = getattr(a, "device", "cpu")
        report.update(
            device=device, renderer="CPU" if device == "cpu" else accelerator(device).name
        )
    if a.command == "export":
        from kinetics import Player

        current = a.take or get(root / "current.json")["take"]
        dest = take_path(root, current)
        if (dest / "still.json").exists():
            raise ValueError(
                "A still take has no animation. Use direct with a program or preview a motion first."
            )
        player = Player(dest, device=report["device"])
        report.update(take=current, directory=str(dest), preview=str(dest / "preview.png"))
        report["warnings"] += get(dest / "preview.json")["warnings"]
        export(a, player, report)
        return report
    recipe = preflight(a, root, report, corrected)
    if a.command in ("analyze", "create", "splat"):
        info, cached = analyze(a, root)
        report["cached_analysis"] = cached
    else:
        info = get(root / "analysis.json")
    import recover

    evidence = recover.active(root)
    info = verified_inventory(evidence)
    if recipe is None and a.command not in ("analyze", "splat"):
        recipe = get(root / "plan.json") if (root / "plan.json").is_file() else {"auto": True}
    if recipe:
        options(recipe)
        if a.command == "create" and (a.seconds is not None or a.fps is not None):
            recipe = dict(recipe, loop=encode_options(a.seconds, a.fps, recipe.get("loop", {})))
    if recipe and "intent" in recipe and not a.no_search:
        evidence, searched = recover.extend(root, recipe["intent"])
        if searched:
            report["searched"] = searched
            info = verified_inventory(evidence)
    rows = info["regions"]
    report.update(
        analysis=str(evidence),
        source=info["size"],
        regions=len(rows),
        depth=info["depth"],
        models=info["models"],
        sheet=str(evidence / "regions.png"),
        inventory=str(evidence / "candidates.txt"),
    )
    if info["depth"] == "contrast proxy":
        report["warnings"].append(
            "Depth is a contrast proxy. Provide --depth or install depth weights for relief."
        )
    if not rows and recipe and not (recipe.get("auto") or recipe.get("camera_only")):
        raise ValueError(
            f"No usable parts. Analyze a new RUN with --mask or --box. See {root / 'regions.png'}."
        )
    if a.command in ("preview", "create", "splat") and max(info["size"]) < a.size:
        report["warnings"].append(
            f"Output limited to analysis long edge of {max(info['size'])} px. A larger source or --analysis-size may help."
        )
    if a.command == "splat":
        return still_take(a, root, evidence, report)
    if a.command == "analyze" and recipe is None:
        report.update(
            next="Inspect regions.png, then use preview RUN --select id:motion or --intent."
        )
        return report
    if "intent" in recipe:
        report["matches"] = planning.propose(rows, recipe["intent"])
    try:
        entries = choices(evidence, rows, recipe)
    except ValueError as e:
        if "matches" in report:
            put(root / "review.json", report["matches"])
            report.update(revisions.remember(root, evidence, recipe, report["matches"], a))
        raise NeedsReview(
            f"{e} See {evidence / 'regions.png'} and {evidence / 'candidates.txt'}. Retry preview RUN --select ID:motion.",
            report,
        ) from e
    report.update(
        motions=[action_summary(rows[x["id"] - 1], x) for x in entries],
        camera_only=not bool(entries),
    )
    if not entries and recipe.get("auto"):
        report["warnings"].append(
            "No confident object motion. Using camera parallax only. Specify parts for articulation."
        )
    if a.command in ("analyze", "plan"):
        put(root / "plan.json", recipe)
        revisions.close(root)
        report.update(next="Inspect regions.png and run preview RUN")
        return report
    report.pop("matches", None)
    player = preview(a, root, recipe, entries, report, evidence)
    put(root / "plan.json", recipe)
    revisions.close(root)
    if a.command == "create":
        export(a, player, report)
    else:
        report.update(next="Inspect the preview and run export RUN --verify")
    return report
