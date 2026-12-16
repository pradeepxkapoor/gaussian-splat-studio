"""Turn a still and optional original request into one local Studio job."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "gaussian-splat-studio" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import jobs  # noqa: E402


def prepare(source, request=None, *, request_file=None, output=None):
    """Prepare a new folder without touching existing files, or use a prepared one."""
    source = Path(source).resolve(strict=True)
    if source.is_dir():
        if any(v is not None for v in (request, request_file, output)):
            raise ValueError(
                "A prepared folder already supplies its settings and destination"
            )
        if jobs.bind(source)[0] != "create":
            raise ValueError("Use studio.py run for a job other than create")
        return source
    if not source.is_file() or source.suffix.lower() not in jobs.MEDIA:
        raise ValueError("Choose a supported still or a prepared job folder")
    if request is not None and request_file is not None:
        raise ValueError("Give the original text once, either inline or in a file")
    if request_file is not None:
        path = Path(request_file)
        if not path.is_file():
            raise ValueError("Choose a UTF-8 file with the original request")
        raw = path.read_bytes()
    else:
        raw = request.encode("utf8") if request is not None else None
    if raw is not None and (not raw.decode("utf-8-sig").strip() or b"\x00" in raw):
        raise ValueError(
            "Supply nonempty UTF-8 directions or omit them for automatic motion"
        )

    # Create a fresh job even for two images with the same name. Reuse it by folder path.
    if output is None:
        folder = Path(tempfile.mkdtemp(dir=Path.cwd(), prefix="loop-")).resolve()
    else:
        folder = Path(output).absolute()
        folder.mkdir(parents=True, exist_ok=False)
        folder = folder.resolve()
    # A failed copy must not look like a ready-to-run automatic job.
    if raw is not None:
        with (folder / "request.txt").open("xb") as dst:
            dst.write(raw)
    stage = folder / ".copy"
    with source.open("rb") as src, stage.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    stage.rename(folder / ("input" + source.suffix.lower()))
    return folder


def display_path(path):
    path = path.resolve()
    base = Path.cwd().resolve()
    return (path.relative_to(base) if path.is_relative_to(base) else path).as_posix()


def compact(folder, record):
    """Keep evidence and warnings while avoiding machine-specific path prefixes."""
    result = dict(status=record["status"], job_folder=display_path(folder))
    for key in (
        "movie",
        "project",
        "parts",
        "preview",
        "seam_sheet",
        "recipe",
        "sheet",
        "inventory",
    ):
        if not record.get(key):
            continue
        path = Path(record[key]).resolve()
        if not path.is_relative_to(folder) or not path.exists():
            raise ValueError(f"Missing or invalid {key} in the job result")
        result[key] = display_path(path)
    for key in (
        "camera_only",
        "warnings",
        "next",
        "review_id",
        "unresolved",
        "actions",
        "opencode",
    ):
        if record.get(key):
            result[key] = record[key]
    if record.get("motions"):
        result["actions"] = [f"{m['id']}:{m['motion']}" for m in record["motions"]]
    if record.get("verified"):
        fields = ("frames", "fps", "width", "height", "same_adjacent")
        result["verified"] = {k: record["verified"][k] for k in fields}
    return result


def review_page(result):
    """Only the local caller receives the choice UI, after the model session closes."""
    if not result.get("review_id") or not result.get("project"):
        return
    project = Path(result["project"]).resolve(strict=True)
    page = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(SCRIPTS.parent / "adapters" / "review.py"),
            str(project),
            "--review-id",
            result["review_id"],
        ],
        stdout=subprocess.PIPE,
    )
    if page.returncode:
        # The original questions and numbered evidence still work without the optional UI.
        return
    path = Path(json.loads(page.stdout)["review_page"]).resolve(strict=True)
    if path.parent != project or path.name != f"review-{result['review_id']}.html":
        raise ValueError("Unexpected review page")
    result["review_page"] = display_path(path)
    result["next"] = (
        "Open the private review page. Confirm just the missing choices or pause."
    )


def run(folder, model):
    cmd = [sys.executable, "-B", "-X", "utf8"]
    if model == "direct":
        cmd.extend([str(SCRIPTS / "studio.py"), "run", str(folder)])
    else:
        cmd.extend([str(HERE / "local_job.py"), model, str(folder)])
    result = subprocess.run(cmd, stdout=subprocess.PIPE)
    try:
        record = json.loads(result.stdout)
    except ValueError:
        raise ValueError(
            f"Studio stopped. Check the diagnostics and retry the job at {folder}"
        ) from None
    if not isinstance(record, dict):
        raise ValueError("Expected a Studio result")
    status = record.get("status")
    if result.returncode or status in ("review", "error"):
        if status != "review":
            record["status"] = "error"
        response = compact(folder, record)
        if status == "review":
            review_page(response)
        return response, result.returncode or 2
    if (
        status not in (None, "done")
        or not record.get("movie")
        or not record.get("verified")
    ):
        raise ValueError("Missing verified movie. Check the job folder.")
    record["status"] = "done"
    return compact(folder, record), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "source", type=Path, help="One image path, or an existing Studio job"
    )
    parser.add_argument(
        "request", nargs="?", help="Original movement instructions for an image"
    )
    parser.add_argument(
        "--request-file", type=Path, help="Read the exact UTF-8 directions instead"
    )
    parser.add_argument(
        "--out", type=Path, help="New folder for the image and job, never overwritten"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--model", choices=("direct", "small", "medium"), default="direct"
    )
    mode.add_argument(
        "--prepare-only", action="store_true", help="Prepare the job without rendering"
    )
    a = parser.parse_args()
    folder = prepare(a.source, a.request, request_file=a.request_file, output=a.out)
    if a.prepare_only:
        record, code = dict(status="prepared", job_folder=display_path(folder)), 0
    else:
        record, code = run(folder, a.model)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit("Studio loop: " + str(exc))
