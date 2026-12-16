"""Recount archived results with the Python standard library. No inference or downloads."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "evidence"
HEX = re.compile("[0-9a-f]{64}")
SIZES = ("0.5B", "1.5B")
OUTPUTS = ("scene.ply", "video", "motion.json", "camera.json", "rig.npz", "layers.npz")


def require(ok, description):
    if not ok:
        raise ValueError("Invalid evidence for " + description)


def read(name):
    return json.loads((DATA / name).read_bytes())


def tokens(run):
    numbers = run["tokens"]
    require(set(numbers) == {"input", "cached_read", "output"}, "token fields")
    require(all(type(n) is int and n >= 0 for n in numbers.values()), "token counts")
    return sum(numbers.values())


def plan(records):
    for wording in ("original", "alternate"):
        rows = [r for r in records if r["wording"] == wording]
        require(len(rows) == len({c["case"] for c in rows}) == 7, "case count")
        asked = sum(len(set(c["reference"])) for c in rows)
        require(asked == 17, "reference count")
        print(f"\nPlanning, {wording} wording ({len(rows)} requests)")
        for size in SIZES:
            totals = {}
            for task in ("raw", "delegate", "tool"):
                if task == "tool" and wording != "original":
                    continue
                total = generated = hits = exact = 0
                for c in rows:
                    chosen = [
                        r for r in c["runs"] if r["model"] == size and r["task"] == task
                    ]
                    require(len(chosen) == 1, f"{size} {task} case {c['case']}")
                    run = chosen[0]
                    total += tokens(run)
                    generated += run["tokens"]["output"]
                    if task != "tool":
                        target, predicted = set(c["reference"]), set(run["selected"])
                        hits += len(target & predicted)
                        exact += int(target == predicted)
                totals[task] = total
                detail = (
                    "full tool exchange"
                    if task == "tool"
                    else f"{hits}/{asked} hits, {exact}/7 exact plans"
                )
                print(
                    f"{size} {task:<8} {total:,} tokens ({generated} output), {detail}"
                )
            print(
                f"{size} planning token reduction {1 - totals['delegate'] / totals['raw']:.2%}"
            )


def review(record, check_code):
    rows = record["scenes"]
    require(
        len(rows) == len({r["input_sha256"] for r in rows}) == 12, "distinct inputs"
    )
    require({r["id"] for r in rows} == set(range(1, 13)), "scene IDs")
    if check_code:
        for key, digest in record["code"].items():
            path = (ROOT / key).resolve()
            require(path.is_relative_to(ROOT), "source path")
            data = path.read_bytes()
            if path.suffix in (".py", ".ts"):
                data = data.replace(b"\r\n", b"\n")
            require(hashlib.sha256(data).hexdigest() == digest, key)
        print(
            f"\nMatched {len(record['code'])} implementation files to the experiment."
        )
    print("\nMiniature renders")
    matched = {k: 0 for k in OUTPUTS}
    for c in rows:
        require(HEX.fullmatch(c["input_sha256"]), "input digest")
        runs = c["runs"]
        require([r["model"] for r in runs] == [*SIZES, "direct"], "run labels")
        require(all(r["calls"] == 1 for r in runs[:2]), "prepared tool counts")
        for k in OUTPUTS:
            hashes = {r["hashes"][k] for r in runs}
            require(all(HEX.fullmatch(h) for h in hashes), k)
            matched[k] += int(len(hashes) == 1)
    for k, count in matched.items():
        print(f"{k}   {count}/{len(rows)} three-way SHA-256 matches")
    for i, size in enumerate(SIZES):
        runs = [c["runs"][i] for c in rows]
        generated = [r["tokens"]["output"] for r in runs]
        print(
            f"{size}   {sum(tokens(r) for r in runs):,} tokens, "
            f"{sum(generated)} output ({mean(generated):.1f} per job)"
        )
    for request in dict.fromkeys(c["request"] for c in rows):
        group = [c for c in rows if c["request"] == request]
        print(
            f"{sum(c['visual_pass'] for c in group)}/{len(group)} visual passes   {request}"
        )
    print(f"Visual passes   {sum(c['visual_pass'] for c in rows)}/{len(rows)}")
    require(
        all(n == len(rows) for n in matched.values()), "published three-way matches"
    )


def invocations(records, calls):
    by_id = {row["id"]: row for row in records["scenes"]}
    require([s["id"] for s in calls["scenes"]] == [7, 11], "two repeated calls")
    total = calls["codex_two_job_prep_and_helper_output"]
    print("\nOutput on the invocation step (Qwen 0.5B, Qwen 1.5B, Codex)")
    for example in calls["scenes"]:
        row = by_id[example["id"]]
        step = example["call_output"]
        require(
            example["codex_repeat_hashes"] == row["runs"][2]["hashes"], "repeat hashes"
        )
        for run in row["runs"][:2]:
            size = run["model"]
            after = example["qwen_after_call_output"][size]
            require(step[size] + after == run["tokens"]["output"], "output counts")
        total += step["codex"]
        print(
            f"Image {row['id']:02d}   {step['0.5B']}, {step['1.5B']}, {step['codex']}"
        )
    print(f"Codex including the separate two-job setup step   {total:,} output tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-code",
        action="store_true",
        help="Also check source fingerprints against this release checkout.",
    )
    args = parser.parse_args()
    plan(read("planning.json"))
    records = read("miniatures.json")
    review(records, args.check_code)
    invocations(records, read("invocations.json"))
