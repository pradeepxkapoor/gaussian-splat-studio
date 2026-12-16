"""Resume an uncertain text request from just the missing decisions."""

import argparse
from pathlib import Path
import re

import planning
import recover
from regions import digest, get, put

DISPLAY = ("size", "arc", "tilt", "relief", "fill", "seed")
DEFAULTS = dict(size=640, arc=None, tilt=None, relief=0.69, fill="learned", seed=37)


def attach(sub):
    parser = sub.add_parser("resolve", help="Answer only the uncertain parts in the latest review")
    parser.add_argument("project", type=Path)
    parser.add_argument(
        "picks", help="One ID, ID:motion, or slot=ID:motion pairs separated by commas"
    )
    parser.add_argument("--review-id", help="Check that this is the expected review")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate answers and return the complete recipe"
    )
    parser.add_argument(
        "--finish", action="store_true", help="Also export if the original task was create"
    )
    parser.set_defaults(action=resolve)


def questions(groups):
    items = []
    for k, g in enumerate(groups, 1):
        if not (g.get("review") or g.get("uncertain")):
            continue
        q = dict(slot=k, request=g["request"])
        if g.get("options"):
            q["choices"] = [dict(id=x["id"], motion=x["motion"]) for x in g["options"]]
        else:
            q["needs"] = "ID:motion"
        if g.get("reason"):
            q["reason"] = g["reason"]
        items.append(q)
    return items


def remember(root, evidence, recipe, groups, args):
    import workflow

    pending = questions(groups)
    if not pending:
        return {}
    # The old approved plan and current take are intentionally untouched.
    state = dict(
        version=1,
        device=getattr(args, "device", "cpu"),
        task=args.command,
        recipe=recipe,
        config={k: getattr(args, k, DEFAULTS[k]) for k in DISPLAY},
        crf=getattr(args, "crf", None),
        inventory=digest(evidence / "analysis.json"),
        engine=workflow.engine_version(),
        decisions=workflow.fingerprint(groups),
        previous=prior(root),
    )
    token = workflow.fingerprint(state)
    put(root / "pending.json", dict(id=token, state=state))
    return dict(review_id=token, unresolved=pending)


def prior(root):
    return {
        name: digest(root / name)
        for name in ("current.json", "plan.json")
        if (root / name).is_file()
    }


def close(root):
    path = root / "pending.json"
    if path.is_file():
        put(path, dict(status="closed"))


def complete(groups, text):
    """Keep every confirmed option. An unanswered or duplicate question cannot drop a layer."""
    needed = {q["slot"] for q in questions(groups)}
    if not needed:
        raise ValueError("No unresolved choices in this request")
    if not isinstance(text, str) or len(text) > 1024:
        raise ValueError("Provide a short list of numbered answers")
    given = {}
    for term in text.split(","):
        key, sep, value = term.strip().partition("=")
        if not sep:
            if len(needed) != 1:
                raise ValueError("Give slot=ID:motion for each unresolved request")
            slot = next(iter(needed))
            value = key
        elif key.strip().isdigit() and len(key.strip()) <= 4:
            slot = int(key)
        else:
            raise ValueError("Expected a numbered slot")
        if slot not in needed or slot in given:
            raise ValueError("Choose each unresolved slot once")
        match = re.fullmatch(
            r"\s*#?([0-9]{1,4})(?::([A-Za-z_]+))?(?::([0-9]+(?:\.[0-9]+)?))?\s*", value
        )
        if not match:
            raise ValueError("Use ID or ID:motion with optional strength")
        n, motion, scale = match.groups()
        g = groups[slot - 1]
        if not motion:
            motion = next((x["motion"] for x in g.get("options", []) if x["id"] == int(n)), None)
            if not motion:
                raise ValueError(f"Supply ID:motion for slot {slot} outside the proposed choices")
        motion = planning.canonical(motion)
        if motion not in planning.KINDS:
            raise ValueError(f"Unknown motion for slot {slot}")
        settings = planning.modifiers(planning.words(g["request"]), motion)
        if scale is not None:
            settings["strength"] = planning.strength(scale)
        given[slot] = dict(id=int(n), motion=motion, **settings)
    if set(given) != needed:
        raise ValueError(
            "Missing answers for slots " + ", ".join(map(str, sorted(needed - set(given))))
        )
    result = []
    for k, g in enumerate(groups, 1):
        if k in given:
            result.append(given[k])
        elif not g.get("skip"):
            best = g["options"][0]
            result.append(dict(id=best["id"], motion=best["motion"], **g.get("settings", {})))
    return result


def load(root, expected=None):
    import workflow

    path = root / "pending.json"
    if not path.is_file():
        raise ValueError("No pending review. Start a text plan or preview first.")
    record = get(path)
    if not isinstance(record, dict) or "state" not in record:
        raise ValueError("No open review. Use the current take or make another plan.")
    state = record["state"]
    token = record.get("id")
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or token != workflow.fingerprint(state)
        or (expected is not None and expected != token)
    ):
        raise ValueError("Review ID mismatch. Inspect the latest review.")
    evidence = recover.active(root)
    if (
        state.get("inventory") != digest(evidence / "analysis.json")
        or state.get("previous") != prior(root)
        or state.get("engine") != workflow.engine_version()
    ):
        raise ValueError("Review no longer matches this project or engine. Run the request again.")
    info = workflow.verified_inventory(evidence)
    recipe = state.get("recipe", {})
    workflow.options(recipe)
    groups = planning.propose(info["regions"], recipe["intent"])
    if state.get("decisions") != workflow.fingerprint(groups):
        raise ValueError("Choices changed. Recheck the current inventory.")
    return state, token, groups, info["regions"]


def resolve(args):
    import workflow

    root = args.project
    state, token, groups, rows = load(root, args.review_id)
    if args.finish and state["task"] != "create":
        raise ValueError("Use a separate export after a plan or preview request")
    recipe = dict(state["recipe"])
    original = recipe.pop("intent")
    if planning.lock_request(original):
        recipe["camera"] = dict(recipe.get("camera", {}), movement="locked")
    recipe["motions"] = planning.resolve(rows, complete(groups, args.picks))
    workflow.options(recipe)
    cfg = state["config"]
    if not isinstance(cfg, dict) or set(cfg) != set(DISPLAY):
        raise ValueError("Invalid saved preview options")
    next_task = "plan" if state["task"] in ("analyze", "plan") else "preview"
    new = argparse.Namespace(
        command=next_task, project=root, no_search=True, device=state.get("device", "cpu"), **cfg
    )
    workflow.studio_config(new, recipe)
    if state.get("crf") is not None:
        planning.number(state["crf"], 0, 51, "crf", True)
    if args.dry_run:
        return dict(
            status="checked",
            task=next_task,
            review_id=token,
            recipe=recipe,
            config=cfg,
            dry_run=True,
        )
    result = workflow.dispatch(new, corrected=recipe)
    result["resolved_review"] = token
    result["answered"] = [q["slot"] for q in questions(groups)]
    if args.finish:
        a = argparse.Namespace(
            command="export",
            project=root,
            take=result["take"],
            device=new.device,
            verify=True,
            fps=None,
            seconds=None,
            crf=state.get("crf"),
        )
        final = workflow.dispatch(a)
        result.pop("next", None)
        result["warnings"] = list(dict.fromkeys(result["warnings"] + final.pop("warnings", [])))
        result.update(final)
    return result
