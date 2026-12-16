"""A bounded plan is the entire model / renderer interface. No generated code is evaluated."""

import json
import math
import re
from pathlib import Path
import numpy as np


RIG = {"spin", "swing", "slide", "bob", "drift"}
FLEX = {"wave", "sway", "swim", "breathe", "stream", "smoke", "glow"}
EFFECT = {"spray", "mist", "sparks", "snow"}
KINDS = RIG | FLEX | EFFECT
PERIODS = {
    "spin": 1,
    "swing": 2,
    "slide": 1,
    "bob": 2,
    "drift": 1,
    "swim": 2,
    "sway": 2,
    "glow": 2,
    "breathe": 2,
    "wave": 3,
    "stream": 3,
    "smoke": 2,
    "spray": 4,
    "mist": 2,
    "sparks": 4,
    "snow": 2,
}
ALIASES = {
    "float": "bob",
    "rotate": "spin",
    "oscillate": "swing",
    "pulse": "glow",
    "flutter": "sway",
    "flow": "stream",
    "ripple": "wave",
    "waves": "wave",
    "rock": "swing",
    "bend": "sway",
    "roll": "spin",
}


def canonical(x):
    key = str(x).strip().lower()
    return ALIASES.get(key, key)


def number(x, lo, hi, label, integer=False):
    try:
        y = float(x)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Expected a number for {label}") from None
    if (
        isinstance(x, bool)
        or not np.isfinite(y)
        or y < lo
        or y > hi
        or (integer and not y.is_integer())
    ):
        raise ValueError(f"{label} must be {'an integer ' if integer else ''}in [{lo},{hi}]")
    return int(y) if integer else y


def strength(v):
    return number(
        {"gentle": 0.6, "normal": 1.0, "strong": 1.45}.get(str(v).lower(), v),
        0.05,
        3,
        "strength",
    )


def vector(v, n, key, low, high):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"{key} requires {n} numbers")
    return [number(x, low, high, key) for x in v]


def short(row):
    x, y = row["centroid"]
    loc = (
        ("left" if x < 0.395 else "right" if x > 0.605 else "center")
        + " "
        + ("top" if y < 0.4 else "bottom" if y > 0.6 else "middle")
    )
    return f"{row['id']} | {row['name']} | {loc} | {row['color']} | {100 * row['area']:.2f}% | {row['motion']}"


def ranked(row):
    k = row["motion"]
    m = row["area"]
    d = row.get("detection", {})
    margin = min(1, row.get("separation", 0) / 2.3)
    score = (
        0.22 * row["quality"]
        + 0.12 * row["largest"]
        + 0.11 * min(1, math.sqrt(m / 0.022))
        + 0.1 * margin
    )
    score += (
        0.13 * min(1, d.get("score", 0) / 0.55)
        + 0.13 * bool(row.get("agreement"))
        + 0.2 * bool(d.get("requested"))
    )
    score += 0.1 * (k in ("spin", "wave", "stream", "swim", "slide", "bob", "glow", "swing"))
    score -= 0.04 * row["border"] + 0.16 * (row["fill"] < 0.13) + 0.17 * (m < 0.001)
    if k in RIG or k in ("swim", "breathe"):
        score -= 0.24 * (m > 0.27) + 0.13 * (row["border"] > 0)
    if k in ("spin", "slide", "bob") and d and not row.get("agreement"):
        score -= 0.1
    if k not in KINDS:
        return 0
    return round(score, 4)


def possible_motion(row):
    """Prefer a fine-grained crop match to a broad class, with independent localization support."""
    kind = row["motion"]
    hint = next(iter(row.get("hints", [])), {})
    visual = hint.get("motion")
    agreement = row.get("agreement", False)
    coarse = keywords(row.get("detection", {}).get("label", ""))
    if row.get("separation", 0) >= 1.35 and visual:
        if (coarse & {"animal", "bird"} and visual in ("swim", "breathe")) or (
            coarse & {"arm", "robot", "gear", "rotor"} and visual == "swing"
        ):
            kind = visual
            agreement = True
    return dict(row, motion=kind, agreement=agreement)


def auto_options(rows, ms):
    """Collect evidence for plausible movements. Roundness alone is insufficient for a rotating part."""
    hypotheses = [possible_motion(row) for row in rows]
    candidates = []
    for r in hypotheses:
        k = r["motion"]
        i = r["id"] - 1
        q = ranked(r)
        if k not in KINDS or r["quality"] < 0.55 or r["area"] > 0.35:
            continue
        if r["origin"] == "mask" and k in KINDS:
            q += 0.23
        if k in ("spin", "swing", "bob", "swim", "slide", "breathe", "drift") and (
            r["border"] or r["area"] > 0.14
        ):
            continue
        if k in ("breathe", "bob", "swim", "swing", "slide") and not r.get("agreement"):
            continue
        if k == "wave" and (
            r["centroid"][1] < 0.19 or (not r.get("agreement") and r["separation"] < 2.0)
        ):
            continue
        if k == "breathe" and (r["area"] < 0.004 or r["separation"] < 1.25):
            continue
        if k in ("swing", "swim") and not rows[i].get("agreement") and r["area"] < 0.003:
            continue
        if k == "swing" and r["separation"] < 0.55:
            continue
        if k == "spin":
            from rotors import estimate

            if not r.get("hints") or r["largest"] < 0.55 or r["area"] < 0.0025:
                continue
            try:
                _, _, _, _, shape = estimate(ms[i], np.zeros(ms[i].shape, dtype="f"), {})
            except ValueError:
                continue
            if shape["fit"] == "direct":
                continue
            if shape["fit"] == "opposed arms":
                if shape["symmetry"] < 0.55:
                    continue
                q += 0.31
            elif not r.get("agreement"):
                continue
            if r["hints"][0]["label"] == "a circular rotor or disc":
                if shape["fit"] != "elliptical bearing" or r["fill"] > 0.46:
                    continue
        if k == "swim":
            q += 0.22
        if k == "swing":
            q += 0.09
        if k == "stream" and r.get("agreement"):
            q += 0.055
        if k == "glow" and not r.get("agreement") and r["separation"] < 1.2:
            continue
        if not r.get("agreement") and k not in ("spin", "smoke") and r["origin"] != "mask":
            q -= 0.14
        if q < 0.60:
            continue
        candidates.append((q, r))
    return sorted(candidates, key=lambda x: -x[0])


def automatic(rows, ms, count=3):
    choices = auto_options(rows, ms)
    chosen = []
    while choices and len(chosen) < count:

        def priority(option):
            score, row = option
            duplicate = any(other["motion"] == row["motion"] for other in chosen)
            if duplicate:
                score += 0.12 if row["motion"] == "swim" else -0.085
            return score

        selected = max(range(len(choices)), key=lambda i: priority(choices[i]))
        _, row = choices.pop(selected)
        idx = row["id"] - 1
        if sum(other["motion"] == row["motion"] for other in chosen) >= 2:
            continue
        if any(
            (ms[idx] & ms[c["id"] - 1]).sum() > 0.17 * min(ms[idx].sum(), ms[c["id"] - 1].sum())
            for c in chosen
        ):
            continue
        chosen.append(row)
    return [{"id": r["id"], "motion": r["motion"]} for r in chosen]


def prompt(rows, request=""):
    return (
        "Pick only the requested regions. Return id:motion pairs separated by commas, e.g. 3:sway,5:bob. "
        "Use just the region number if the suggested motion is correct. Use REVIEW when unsure. "
        "No Python. Motion choices: "
        + ", ".join(sorted(KINDS))
        + ".\nID | candidate | position | color | area | suggestion\n"
        + "\n".join(short(r) for r in rows)
        + "\nRequest: "
        + request
    )


def parse_choices(text):
    """Parse only IDs and known names. Unexpected prose gets a brief actionable error."""
    text = text.strip()
    if text.startswith("" + "~~~") or text.startswith(chr(96) * 3):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    if not text or text.lower() in ("review", "none", "unsure", "skip", "stop"):
        return []
    if text.startswith(("[", "{")):
        x = json.loads(text, object_pairs_hook=distinct)
        if isinstance(x, dict):
            if "motions" in x and set(x) != {"motions"}:
                raise ValueError("Use only motions in a selection object")
            x = x.get("motions", [x])
        if not isinstance(x, list):
            raise ValueError("Expected a list of selections")
        result = []
        for a in x:
            if isinstance(a, dict):
                result.append(a)
            elif isinstance(a, (int, str)):
                result.extend(parse_choices(str(a)))
            else:
                raise ValueError("Expected id:motion or a selection object")
        return result
    result = []
    for term in re.split(r"[,\n;]+", text):
        if not term.strip():
            continue
        match = re.fullmatch(
            r"\s*(?:[-*]\s*)?(?:id\s*)?#?(\d+)(?:\s*(?:[:=/|-]|\s)\s*([A-Za-z_]+))?(?:\s*:\s*(\d+(?:\.\d+)?))?\s*",
            term,
            re.IGNORECASE,
        )
        if not match:
            raise ValueError("Use id:motion pairs, e.g. 3:sway,5:bob. Read candidates.txt.")
        i, k, a = match.groups()
        result.append(dict(id=int(i), motion=k or "suggested", strength=float(a or 1)))
    return result


def distinct(pairs):
    obj = {}
    for name, val in pairs:
        if not isinstance(name, str) or name in obj:
            raise ValueError(f"Invalid or repeated key: {name}")
        obj[name] = val
    return obj


def read_recipe(file):
    raw = Path(file).read_text(encoding="utf-8-sig")
    if len(raw) > 65536:
        raise ValueError("Keep the motion recipe under 64 KiB")
    if str(file).endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            raise ValueError("Use JSON or install PyYAML for YAML recipes") from None

        class Loader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                return distinct(self.construct_pairs(node, deep=deep))

        try:
            data = yaml.load(raw, Loader=Loader)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML: {e}") from None
    else:
        data = json.loads(raw, object_pairs_hook=distinct)
    if (
        not isinstance(data, dict)
        or type(data.get("version", 1)) is not int
        or data.get("version", 1) != 1
    ):
        raise ValueError("Expected a version 1 recipe object")
    return data


def requested(rows, ms, recipe):
    if "motions" in recipe:
        val = recipe["motions"]
        if isinstance(val, str):
            return parse_choices(val)
        if not isinstance(val, list) or any(not isinstance(item, dict) for item in val):
            raise ValueError("motions must be a list of objects or id:motion pairs")
        return val
    if "motion" in recipe:
        raw = recipe["motion"]
        if not isinstance(raw, dict):
            raise ValueError("Expected a motion object")
        x = dict(raw)
        if "select" in x:
            spec = x.pop("select")
            if not isinstance(spec, dict) or any(
                k not in ("shape", "attachment", "count", "if_uncertain") for k in spec
            ):
                raise ValueError("Unknown selector. Choose an ID using candidates.txt.")
            if (
                spec.get("shape", "rigid") != "rigid"
                or spec.get("attachment", "single_pivot") != "single_pivot"
                or spec.get("count", 1) != 1
                or spec.get("if_uncertain", "review") != "review"
            ):
                raise ValueError(
                    "The automatic selector currently supports one rigid pivot with review"
                )
            ids = [
                r["id"]
                for r in rows
                if r["motion"] == "swing"
                and r.get("agreement")
                and ranked(r) > 0.66
                and r["largest"] > 0.85
                and not r["border"]
            ]
            if len(ids) != 1:
                return []
            x["id"] = ids[0]
        return [x]
    return automatic(rows, ms)


def resolve(rows, entries):
    if len(entries) > 16:
        raise ValueError("Use at most 16 motion layers")
    if not entries:
        raise ValueError(
            "Review needed. Pick a part on regions.png and pass --select ID:motion, or supply a mask."
        )
    out = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError("Each selection must be an object")
        for key, other in (("id", "part"), ("motion", "behavior"), ("turns", "cycles")):
            if key in entry and other in entry:
                raise ValueError(f"Choose {key} or {other}, not both")
        extras = set(entry) - {
            "id",
            "part",
            "motion",
            "behavior",
            "strength",
            "cycles",
            "turns",
            "pivot",
            "axis",
            "amplitude_degrees",
            "travel",
            "phase",
            "direction",
            "thickness",
            "parent",
            "start_at_rest",
        }
        if entry.get("start_at_rest", True) is not True:
            raise ValueError("Only start_at_rest=true is supported")
        if extras:
            raise ValueError("Unknown motion keys: " + str(sorted(extras)))
        selector = entry.get("id", entry.get("part"))
        if isinstance(selector, str) and not selector.isdigit():
            candidates = [r["id"] for r in rows if r["name"].casefold() == selector.casefold()]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one match for {selector}, found {candidates}. Use a numbered part."
                )
            selector = candidates[0]
        i = number(selector, 1, len(rows), "part ID", True)
        row = rows[i - 1]
        action = canonical(entry.get("motion", entry.get("behavior", "suggested")))
        if action in ("auto", "suggested"):
            action = row["motion"]
        if action not in KINDS:
            raise ValueError(f"Choose a motion for region {i}: " + ", ".join(sorted(KINDS)))
        if action not in RIG and set(entry) & {"pivot", "axis", "thickness", "travel"}:
            raise ValueError(
                f"Pivot, axis, thickness and travel need rigid motion, received {action}"
            )
        if "amplitude_degrees" in entry and action not in {"swing", "bob"}:
            raise ValueError("Use amplitude_degrees with swing or bob")
        if "direction" in entry and action in EFFECT | {"glow"}:
            raise ValueError(f"Direction is not supported for {action}")
        a = strength(entry.get("strength", 1))
        cycles = number(
            entry.get("turns", entry.get("cycles", PERIODS[action])), 1, 16, "cycles", True
        )
        opts = dict(
            id=i,
            motion=action,
            strength=a,
            cycles=cycles,
            phase=number(entry.get("phase", 0), -100, 100, "phase"),
        )
        if "turns" in entry and action != "spin":
            raise ValueError("Use cycles except for spin")
        if entry.get("pivot", "infer") != "infer":
            opts["pivot"] = vector(entry["pivot"], 2, "pivot", 0, 1)
        if entry.get("axis", "infer") != "infer":
            axis = vector(entry["axis"], 3, "axis", -1, 1)
            if np.linalg.norm(axis) < 1e-5:
                raise ValueError("Nonzero axis required")
            opts["axis"] = axis
        if "direction" in entry:
            opts["direction"] = number(entry["direction"], -1, 1, "direction", True)
        if not opts.get("direction", 1):
            raise ValueError("Use direction 1 or -1")
        if "amplitude_degrees" in entry:
            opts["amplitude_degrees"] = number(entry["amplitude_degrees"], 0, 100, "amplitude")
        if "travel" in entry:
            opts["travel"] = vector(entry["travel"], 3, "travel", -0.5, 0.5)
        if "thickness" in entry:
            opts["thickness"] = number(entry["thickness"], 0, 0.2, "thickness")
        if "parent" in entry:
            parent = number(entry["parent"], 0, index, "parent layer", True)
            if parent and out[parent - 1]["motion"] not in RIG:
                raise ValueError("A parent must be an earlier rigid motion layer")
            opts["parent"] = parent
        if action not in EFFECT and any(
            o["id"] == i and o["motion"] not in EFFECT for o in out
        ):
            raise ValueError(
                f"Part {i} already has a motion. Use separate non-overlapping parts."
            )
        out.append(opts)
    return out


# Parse short English requests into independent, auditable choices. Unrecognized targets never
# become made-up IDs. IDs, explicit masks and recipes remain the language-independent interface.
ACTIONS = {
    "spin": "spin turn rotate revolve rotating rotates spins turning revolving rotation",
    "sway": "sway bend flutter rustle blowing swaying sways flutters bends wave",
    "wave": "ripple undulate rippling swell waves ripples",
    "swing": "swing oscillate pendulum swinging oscillating",
    "swim": "swim swimming swims wriggle wriggles",
    "breathe": "breathe breathing inhale pulsebody",
    "glow": "pulse light glow blink flash flicker shine glowing pulses glows blinks flickers pulsing",
    "bob": "bob float rock bobbing floating bobs floats",
    "drift": "drift glide fly flying drifting drifts",
    "slide": "slide travel roll move sliding",
    "stream": "flow pour cascade streaming flowing run flows stream",
    "sparks": "sparks sparkle",
    "mist": "mist",
    "spray": "spray splash",
    "smoke": "smoke puff",
    "snow": "snow",
}
WORDS = {
    "tree": "tree trees foliage greenery leaves leafy canopy branches treetop palms palm",
    "flower": "flower flowers blossom blossoms petals blooms",
    "fish": "fish fishes aquatic",
    "water": "water ocean sea lake pool pond surface waves river waters seas streambed",
    "waterfall": "waterfall falls stream",
    "vehicle": "car train cart tram vehicle bus carriage",
    "rotor": "rotor blade blades propeller fan",
    "wheel": "wheel wheels gear gears disk disc",
    "lamp": "lamp lamps lantern lanterns light bulb bulbs lights lighting",
    "bird": "bird birds gull gulls waterfowl",
    "arm": "arm arms claw gripper wrist forearm limb limbs",
    "robot": "robot robots android automaton mech",
    "flag": "flag flags fabric cloth banner pennant",
    "boat": "boat boats vessel ship ships skiff sailboat canoe kayak",
    "smoke": "steam smoke plume mist",
    "animal": "animal animals creature creatures wildlife pet pets mammal",
    "screen": "display screen monitor television",
    "grass": "grass reeds",
    "window": "window windows",
    "cloud": "cloud clouds sky",
    "building": "building house tower architecture",
    "ball": "ball balls sphere spheres orb orbs globe globes planet planets",
    "cable": "cable chain rope pendant bell chandelier",
    "plant": "plant bush shrub plants bushes",
}


def words(s):
    return set(re.findall("[a-z0-9]+", s.casefold().replace("’", "").replace("'", "")))


def keywords(s):
    tokens = words(s)
    return {key for key, vals in WORDS.items() if tokens.intersection(vals.split())}


def lock_request(brief):
    return bool(
        re.search(
            r"\b(?:(?:keep |leave )?(?:the )?(?:camera|view|rest|background|everything else) (?:completely )?(?:fixed|still|locked|stationary|unchanged|static)|"
            r"(?:locked|fixed|static|stationary) (?:view|camera)|(?:no|without|avoid) (?:any )?(?:camera (?:motion|movement|move|pan|shake)|pan|parallax|orbit)|"
            r"(?:lock|freeze) (?:the )?(?:camera|view)|(?:do not|don't|never) (?:move|pan|animate|rotate|tilt) (?:the )?(?:camera|view))\b",
            brief.replace("’", "'"),
            re.IGNORECASE,
        )
    )


def clauses(brief):
    # Keep decimal numbers intact for validation. List punctuation or a change of
    # sentence must never hide a second action inside a recognized first one.
    tokens = re.split(
        r"[,;!?\n。！？]+|(?<!\d)\.|\.(?!\d)|\b(?:and|then|while|plus|also)\b",
        brief,
        flags=re.IGNORECASE,
    )
    return [s.strip(" .-\t•") for s in tokens if s.strip(" .-\t•")]


COUNT_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
NEGATIVE = {
    "avoid",
    "never",
    "without",
    "unchanged",
    "except",
    "ignore",
    "still",
    "stationary",
    "fixed",
    "no",
    "dont",
    "not",
    "static",
    "locked",
    "freeze",
    "skip",
    "exclude",
}
MODIFIERS = {
    "gently",
    "gentle",
    "softly",
    "subtle",
    "subtly",
    "slightly",
    "strong",
    "strongly",
    "vigorously",
}
COLORS = {"red", "blue", "green", "gold", "teal", "light", "dark", "neutral"}


def modifiers(tokens, action):
    extra = {}
    if action != "spin":
        if tokens & {"gentle", "gently", "softly", "subtle", "subtly", "slightly"}:
            extra["strength"] = 0.6
        if tokens & {"strong", "strongly", "vigorously"}:
            extra["strength"] = 1.45
    if action in {"spin", "swing", "bob"}:
        if tokens & {"clockwise", "cw"}:
            extra["direction"] = -1
        if tokens & {"counterclockwise", "anticlockwise", "ccw"}:
            extra["direction"] = 1
    if tokens & {"twice", "double"}:
        extra["cycles"] = 2
    elif tokens & {"once", "slow", "slowly"}:
        extra["cycles"] = 1
    elif tokens & {"faster", "quickly", "rapidly", "fast"}:
        extra["cycles"] = PERIODS.get(action, 1) * 2
    return extra


def forward(original, response):
    """A trusted application can supply original user text. Never render a silently shortened brief."""
    if not isinstance(original, str) or not original.strip() or len(original) > 4096:
        raise ValueError("Invalid original request")
    if isinstance(response, str):
        response = response.strip()
        border = chr(96) * 3
        if response.startswith(border) and response.endswith(border):
            lines = response.splitlines()
            if lines[0].casefold() in (border, border + "json") and lines[-1].strip() == border:
                response = "\n".join(lines[1:-1])
    data = (
        json.loads(response, object_pairs_hook=distinct)
        if isinstance(response, str)
        else response
    )
    if (
        not isinstance(data, dict)
        or set(data) != {"intent"}
        or not isinstance(data["intent"], str)
    ):
        raise ValueError("Respond with just one intent field")

    # A final period, whitespace, or capitalization sometimes changes in transmission.
    def norm(text):
        return " ".join(text.casefold().strip().rstrip(".").split())

    if norm(data["intent"]) != norm(original):
        raise ValueError(
            "Agent changed or dropped part of the original request. Pass the original text file via --intent-file."
        )
    return original


def propose(rows, brief):
    """Return generic candidates based solely on the current inventory and request."""
    groups = []
    taken = set()
    parts = clauses(brief)
    protected = set()
    for clause in parts:
        tokens = words(clause)
        if tokens & NEGATIVE:
            protected.update(keywords(clause))
    for clause in parts:
        tokens = words(clause)
        if lock_request(clause) and not keywords(clause) and not (tokens & {"but", "except"}):
            groups.append(dict(request=clause, skip=True, camera="locked"))
            continue
        nouns = keywords(clause)
        if tokens & NEGATIVE:
            if re.search(r"\b(?:but|without|except)\b", clause, re.IGNORECASE) and any(
                tokens & set(alias.split()) for alias in ACTIONS.values()
            ):
                groups.append(
                    dict(
                        request=clause, review=True, reason="Separate movements and exclusions"
                    )
                )
            else:
                groups.append(dict(request=clause, skip=True))
            continue
        if nouns & protected:
            groups.append(
                dict(
                    request=clause,
                    review=True,
                    reason="Conflicting selection and exclusion. Choose IDs.",
                )
            )
            continue
        if re.search(
            r"\b(?:\d+\s*(?:degrees?|fps|seconds?|sec|turns?)|half[ -]?turn)\b",
            clause,
            re.IGNORECASE,
        ):
            groups.append(
                dict(
                    request=clause,
                    review=True,
                    reason="Supply explicit timing or geometry in --recipe",
                )
            )
            continue
        text = clause.lower().split()
        possible = [
            (idx, k)
            for idx, word in enumerate(re.findall("[a-z]+", clause.lower()))
            for k, vals in ACTIONS.items()
            if word in vals.split()
        ]
        action = possible[0][1] if possible else None
        verbs = {
            kind
            for j, kind in possible
            if re.findall("[a-z]+", clause.lower())[j]
            not in {"light", "smoke", "wave", "move", "turn", "stream"}
        }
        if len(verbs) > 1:
            groups.append(
                dict(
                    request=clause,
                    review=True,
                    reason="Separate each requested action into its own clause",
                )
            )
            continue
        if "water" in nouns and action == "sway" and "wave" in tokens:
            action = "wave"
        if (
            action == "glow"
            and "light" in tokens
            and "light" not in text[:1]
            and len(possible) > 1
        ):
            action = possible[-1][1]
        if action == "slide" and "move" in tokens and len(possible) > 1:
            action = possible[-1][1]
        if action == "spin" and "turn" in tokens and "on" in tokens and "lamp" in nouns:
            action = "glow"
        # Generic nouns found in the actual names also work for custom masks and queries.
        hits = tokens - {
            "the",
            "a",
            "in",
            "and",
            "on",
            "an",
            "of",
            "left",
            "right",
            "top",
            "bottom",
            "middle",
            "small",
            "large",
            "that",
            "to",
            "big",
            "at",
            "one",
            "two",
            "it",
            "main",
            "let",
            "make",
            "have",
            "move",
            "i",
            "all",
            "are",
        }
        if len(nouns) > 1 and "lamp" in nouns and "light" in tokens and action == "glow":
            nouns.discard("lamp")
        # In a compound noun the head refers to the part rather than its owner.
        # A later prepositional phrase describes location and cannot replace it.
        subject_head = re.split(
            r"\b(?:on|at|inside|of|near|above|below|under|behind|beside|with)\b",
            clause.lower(),
            1,
        )[0]
        subject_words = [w for w in re.findall("[a-z]+", subject_head) if keywords(w) & nouns]
        if len(nouns) > 1 and len(subject_words) > 1:
            nouns = keywords(subject_words[-1]) & nouns
        hits -= MODIFIERS
        quantities = {COUNT_WORDS.index(w) for w in tokens if w in COUNT_WORDS}
        quantities.update(int(w) for w in tokens if w.isdigit() and len(w) <= 3)
        if tokens & {"both", "pair"}:
            quantities.add(2)
        if (
            len(quantities) > 1
            or any(w.isdigit() and len(w) > 3 for w in tokens)
            or any(n < 1 or n > 16 for n in quantities)
        ):
            groups.append(
                dict(
                    request=clause,
                    review=True,
                    reason="Use one unambiguous count of up to 16 parts",
                )
            )
            continue
        count = next(iter(quantities), 1)
        if "all" in tokens and not quantities:
            count = 16
        if not action:
            terms = set(
                "a an any the each both on at in near to over of from my your their and please left right top bottom first last upper lower big small little tall large largest biggest smallest far leftmost rightmost centre center central middle animate animated animation with for should have make let is are i want some only just all".split()
            )
            known = set().union(*(words(r["name"]) for r in rows))
            unknown = tokens - terms - MODIFIERS - COLORS - set(COUNT_WORDS) - known
            if any(not (keywords(word) or word.isdigit()) for word in unknown):
                groups.append(
                    dict(
                        request=clause,
                        review=True,
                        reason="No supported motion. Pick the action explicitly",
                    )
                )
                continue
        import subjects

        phrase = subjects.subject(clause)
        options = []
        for row in rows:
            if row["id"] in taken:
                continue
            label = row["name"]
            det = row.get("detection", {})
            i = row["id"]
            scene_words = keywords(label)
            hint = next(iter(row.get("hints", [])), {})
            visual = hint.get("label", "")
            detector = " ".join([det.get("label", ""), *row.get("matches", [])])
            match = row.get("subjects", {}).get(phrase) if phrase else None
            provided = bool(phrase and subjects.trusted(row, phrase))
            if phrase and not provided:
                if not (match or subjects.related_labels(row, phrase)):
                    continue
                head = keywords(phrase.split()[-1])
                if head and not subjects.supports_category(row, head):
                    continue
            if (
                not phrase
                and not nouns
                and not hits & words(label + " " + detector + " " + visual)
            ):
                continue
            if (scene_words | keywords(detector) | keywords(visual)) & protected:
                continue
            related = bool(nouns & scene_words)
            detected = bool(nouns & keywords(detector))
            recognized = bool(nouns & keywords(visual))
            evidence = words(label + " " + detector + " " + visual)
            exact = bool(hits & evidence)
            # Do not substitute an unrelated part just because it can make the same motion.
            if nouns and not (related or detected or recognized or match or provided):
                continue
            if not (related or detected or recognized or exact or match or provided):
                continue
            x, y = row["centroid"]
            size = math.log10(max(row["area"], 0.0001))
            # Combine independently inferred crop semantics and localization, even when
            # the display label was replaced by a broader class from the other model.
            contrast = 1.0 - math.exp(-max(0, row.get("separation", 0)) / 2.9)
            support = max(
                (
                    v
                    for label, v in row.get("match_scores", {}).items()
                    if keywords(label) & nouns
                ),
                default=0.0,
            )
            localized = min(1.0, max(0.0, (max(det.get("score", 0), support) - 0.2) / 0.35))
            # A display name copied from a recognizer is not an independent third vote.
            supplied = related and not (recognized or detected)
            act_match = bool(
                action and (action == hint.get("motion") or action == row["motion"])
            )
            s = (
                1.38 * supplied
                + (0.94 + 0.64 * localized) * detected
                + 0.37 * exact
                + 0.38 * act_match
                + 0.3 * ranked(row)
                + 0.05 * size
                + 0.10 * row.get("agreement", False)
                + (0.88 + 1.21 * contrast) * recognized
                + 0.16 * (action and action == hint.get("motion") or False)
            )
            if match:
                s += 0.92 + match["rank"]
                s += 0.75 * localized + 0.22 * row.get("agreement", False)
            if provided:
                s += 2.5
            # A tight crop can include its support. A detector match with a second
            # plausible crop label is stronger than an isolated low-margin guess.
            if detected and not recognized:
                for alternate in row.get("hints", [])[1:]:
                    if keywords(alternate["label"]) & nouns and (
                        not action or alternate["motion"] == action
                    ):
                        s += 0.74 * math.exp(-max(0, alternate["gap"]) / 9.0)
                        break
            if (
                action in RIG
                and not recognized
                and hint.get("motion") == "still"
                and row["area"] > 0.10
            ):
                s -= 0.55
            if (det.get("requested") or support) and (detected or exact):
                s += 0.32
            if support:
                # An independent mask from the point grid was also found by the
                # later box prompt. It was not constructed from that prompt.
                s += min(0.59, support)
                if row["origin"] == "segment" and hint.get("motion") in (None, "still", action):
                    s += support
            if action == "stream" and row["area"] > 0.075 and row.get("separation", 0) < 0.7:
                s -= 0.65
            if action == "stream" and tokens & {"waterfall", "falls", "down", "falling"}:
                x0, y0, x1, y1 = row["box"]
                aspect = (y1 - y0) / max(1e-6, (x1 - x0))
                s += 0.76 * max(-1.0, min(1.0, math.log(max(0.1, aspect))))
            if any(hits & words(term) for term in row.get("matches", [])):
                s += 0.37
            if action in ("glow", "swing", "spin", "swim", "slide", "bob", "drift"):
                if row["border"] > 0:
                    s -= 0.13 * min(3, row["border"])
                if row["area"] > 0.14:
                    s -= 0.38
            if len(nouns) > 1:
                subject = [w for w in text if keywords(w) & nouns]
                if subject and keywords(subject[-1]) & keywords(
                    label + " " + detector + " " + visual
                ):
                    s += 0.63
            if action in RIG and row["area"] > 0.23:
                s -= 0.58
            if action in ("spin", "swing", "swim", "bob") and row["border"]:
                s -= 0.28
            if tokens & (COLORS - {"light"}):
                s += 0.8 if row["color"] in tokens else -0.3
            if row["origin"] == "mask" and exact:
                s += 1.6
            if (
                tokens & {"left", "leftmost"}
                and x > 0.59
                or tokens & {"right", "rightmost"}
                and x < 0.41
            ):
                continue
            if (
                tokens & {"top", "highest", "upper"}
                and y > 0.61
                or tokens & {"bottom", "lowest", "lower"}
                and y < 0.39
            ):
                continue
            if tokens & {
                "main",
                "big",
                "biggest",
                "larger",
                "large",
                "largest",
                "biggest",
                "prominent",
                "widest",
            }:
                s += 1.95 * size
            if tokens & {"small", "tiny", "smallest", "little"}:
                s -= 1.05 * size
            if "tall" in tokens:
                s += row["box"][3] - row["box"][1]
            if tokens & {"left", "leftmost"}:
                s += 2 * (1 - x)
            if tokens & {"right", "rightmost"}:
                s += 2 * x
            if tokens & {"upper", "top", "highest"}:
                s += 2 * (1 - y)
            if tokens & {"lower", "bottom", "lowest"}:
                s += 2 * y
            if tokens & {"center", "central", "middle", "centre"}:
                s -= 3 * math.hypot(x - 0.5, y - 0.5)
            kind = action or (
                hint.get("motion") if recognized and not related else row["motion"]
            )
            if kind not in KINDS:
                continue
            options.append((s, i, kind))
        if (
            action == "spin"
            and count == 1
            and len(options) > 1
            and (
                nouns & {"wheel", "rotor"}
                or any(t.endswith("s") and t[:-1] in phrase.split() for t in tokens)
            )
            and not tokens
            & {
                "blade",
                "spoke",
                "tip",
                "tooth",
                "fin",
                "paddle",
                "vane",
                "small",
                "smaller",
                "tiny",
                "smallest",
                "inner",
                "individual",
            }
        ):
            # A spinning assembly and its plural components share an axle. Only
            # remove a fragment when its supported parent is also a candidate.
            components = {
                child
                for _, i, _ in options
                for child in rows[i - 1].get("rotating_components", [])
            }
            options = [option for option in options if option[1] not in components]
        if len(options) > 1 and not tokens & {
            "small",
            "tiny",
            "smallest",
            "little",
            "inner",
            "inside",
            "centerpiece",
        }:
            # Prefer a complete instance over a nested detail of the same detected category.
            updated = []
            for score, i, k in options:
                r = rows[i - 1]
                left_edge, t, x, y = r["box"]
                for other, j, _ in options:
                    q = rows[j - 1]
                    if (
                        other < score - 1.0
                        or i == j
                        or not 1.8 * r["area"] < q["area"] < 5 * r["area"]
                    ):
                        continue
                    if (
                        not r.get("agreement")
                        or not q.get("agreement")
                        or q["name"] != r["name"]
                    ):
                        continue
                    u, v, a, b = q["box"]
                    area = max((x - left_edge) * (y - t), 1.0e-8)
                    if (
                        max(0, min(x, a) - max(left_edge, u)) * max(0, min(y, b) - max(t, v))
                        > 0.87 * area
                    ):
                        score -= 0.59
                        break
                updated.append((score, i, k))
            options = updated
        # Positional superlatives choose an extreme among plausible instances.
        if (
            len(options) > 1
            and count == 1
            and (
                tokens & {"leftmost", "rightmost", "highest", "lowest"}
                or "far" in tokens
                and tokens & {"left", "right"}
            )
        ):
            dim = 1 if tokens & {"highest", "lowest"} else 0
            sign = -1 if tokens & {"leftmost", "left", "highest"} else 1
            reliable = []
            for value, idx, mode in options:
                obj = rows[idx - 1]
                source = obj.get("detection", {})
                if source.get("score", 0) > 0.3 and keywords(source["label"]) & nouns:
                    reliable.append((sign * obj["centroid"][dim], idx))
            if len(reliable) > 1:
                reverse = sorted(reliable, reverse=True)
                if reverse[0][0] - reverse[1][0] > 0.012:
                    priority = max(x[0] for x in options) + 0.3
                    options = [
                        (priority if idx == reverse[0][1] else value, idx, mode)
                        for value, idx, mode in options
                    ]
        options.sort(reverse=True)
        if count > 1 and len(options) > 1:
            # A counted set usually names separate physical instances. Suppress nested masks
            # for one object and prefer similarly sized peers when confidence is close.
            from detect import iou

            distinct = []
            for score, i, kind in options:
                row = rows[i - 1]
                if any(iou(row["box"], rows[j - 1]["box"]) > 0.54 for _, j, _ in distinct):
                    continue
                if distinct:
                    typical = rows[distinct[0][1] - 1]["area"]
                    score -= 0.34 * min(
                        1.0, abs(math.log10(max(1e-6, row["area"]) / max(1.0e-6, typical)))
                    )
                distinct.append((score, i, kind))
            options = sorted(distinct, reverse=True)
        if not options or (
            not action and not nouns and not any(hits & words(r["name"]) for r in rows)
        ):
            missing = count if count != 16 or "all" not in tokens else 1
            groups.extend(dict(request=clause, review=True) for _ in range(missing))
            continue
        for ix in range(min(count, len(options))):
            best = options[ix]
            choices = [
                dict(id=i, motion=kind, rank=round(s, 3)) for s, i, kind in options[ix : ix + 3]
            ]
            group = dict(request=clause, options=choices)
            change = modifiers(tokens, best[2])
            if change:
                group["settings"] = change
            if (
                not nouns
                and not phrase
                and not (hits & words(rows[best[1] - 1]["name"]))
                and not (hits & words(rows[best[1] - 1].get("detection", {}).get("label", "")))
            ):
                group["uncertain"] = True
            if ix + 1 < len(options) and best[0] - options[ix + 1][0] < 0.065 and count == 1:
                group["uncertain"] = True
            if tokens & (COLORS - {"light"}) and rows[best[1] - 1]["color"] not in tokens:
                group["uncertain"] = True
            if phrase:
                group["subject"] = phrase
            groups.append(group)
            taken.add(best[1])
        if count > len(options) and not (count == 16 and "all" in tokens):
            groups.extend(
                dict(request=clause, review=True) for _ in range(count - len(options))
            )
    return groups


def suggested(rows, brief, strict=True):
    result = []
    for g in propose(rows, brief):
        if g.get("skip"):
            continue
        if g.get("review") or (strict and g.get("uncertain")):
            raise ValueError(
                'Review required for "'
                + g["request"]
                + '". Use numbered parts or a tighter selection.'
            )
        elt = g["options"][0]
        result.append(dict(id=elt["id"], motion=elt["motion"], **g.get("settings", {})))
    return result
