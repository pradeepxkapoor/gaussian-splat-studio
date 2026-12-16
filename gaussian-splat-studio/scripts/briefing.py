"""Read simple whole-loop timing locally. Do not ask a language model to rewrite the brief."""

import re

# Only match numbers attached to explicit time units. "Two fans" still means two parts.
COUNT = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
AMOUNT = r"(?:" + "|".join(COUNT) + r"|\d+(?:\.\d+)?|\.\d+)"
TIME = re.compile(
    r"(?<![\w/.,+\-])(?P<value>" + AMOUNT + r")(?:\s*[-‑–]?\s*)"
    r"(?P<unit>frames?\s*(?:per|/)\s*(?:second|sec|s)|fps|seconds?|secs?|s)\b",
    re.I,
)
OUTPUT = r"(?:loop(?:ing)?|seamless|smooth|short|animated|video|animation|clip|mp4|movie|film|gif)"
TIME_NEGATION = re.compile(
    r"(?:never|not|no|don't|avoid|instead of|except|under|over|less than|more than|up to|between|"
    r"after|before|first|last|every|next|per)\s+(?:a\s+)?$",
    re.I,
)
PREAMBLE = re.compile(
    r"(?:(?:please|can you|could you|i want|i need|i'd like|make|give me|create|render|generate|"
    r"export|produce|as|use|a|an|the|this|it|in|into|for|at|to|of|from|my|attached|source|"
    r"photo|photograph|picture|image|still|drawing|painting|animate|duration|length|frame rate|"
    + OUTPUT
    + r")\b\s*)+",
    re.I,
)
AUTO = re.compile(
    r"(?:(?:please|can you|could you|make|create|give me|produce|i want|i need|i'd like|animate|"
    r"a|an|the|this|it|these|into|as|of|for|at|from|my|attached|source|photo|photograph|picture|"
    r"image|still|drawing|painting|automatically|" + OUTPUT + r")\b\s*)+",
    re.I,
)
ONLY_CAMERA = re.compile(
    r"(?:please )?(?:(?:add|use|make|create|give me) )?(?:a )?(?:gentle |subtle )?"
    r"(?:camera[- ]only(?: parallax| motion| arc)?|parallax only|only parallax|"
    r"only (?:move|animate) the camera|(?:move|animate) (?:only the camera|the camera only))",
    re.I,
)


def settings(brief):
    """Return (selection, explicit timing). Leave unrecognized movement text for review."""
    full = brief.strip().replace("’", "'")
    if re.search(r"\b(?:gif|webm|apng|mov|mkv|animated png)\b", full, re.I):
        raise ValueError("Studio delivers MP4. Choose another format separately.")
    # This check rejects per-event instructions. A single duration is shared by all layers.
    if re.search(
        r"\b(?:after|before|every|delay(?:ed)?|until|starting at|ending at|pause for|"
        r"first|last|per)\s+(?:the\s+)?" + AMOUNT + r"\s*[- ]?(?:s|secs?|seconds?|frames?)\b",
        full,
        re.I,
    ):
        raise ValueError("Use one loop duration. Per-part start and stop times need a custom rig.")
    if re.search(
        r"\b(?:\d+(?:\.\d+)?\s*[-–/]\s*\d+|(?:\d+|one|two|three|four|five)\s*to\s*\d+)"
        r"\s*(?:s|secs?|seconds?|fps)\b",
        full,
        re.I,
    ):
        raise ValueError("Choose one duration and frame rate, without a range.")
    if (
        re.search(
            r"\b(?:before|after|delay(?:ed)?|until|every|starting at|ending at|per)\b", full, re.I
        )
        and TIME.search(full)
        and not re.search(r"frames?\s+per\s+second", full, re.I)
    ):
        raise ValueError("Use one overall duration or a custom rig for a sequence.")
    if re.search(r"(?:^|[\s:])[-+]\s*\d+(?:\.\d+)?\s*(?:s|secs?|seconds?|fps)\b", full, re.I):
        raise ValueError("Use positive timing without a sign.")
    found = {}
    for m in TIME.finditer(full):
        raw = m["value"].casefold()
        key = "fps" if m["unit"].lower().startswith("f") else "seconds"
        value = COUNT.index(raw) if raw in COUNT else float(raw)
        if TIME_NEGATION.search(full[: m.start()]):
            raise ValueError("Give one positive loop duration and frame rate.")
        if key in found and (found[key] != value or key == "seconds"):
            raise ValueError("Give the whole loop one duration and one frame rate.")
        if not 0.02 <= value <= 600:
            raise ValueError("Use positive timing values within the supported range.")
        if key == "fps":
            if value != int(value):
                raise ValueError("Use a whole number of frames per second.")
            value = int(value)
        found[key] = value

    text = full
    if found:
        # Strip timed film boilerplate only. Preserve object names, verbs and exclusions.
        clean = []
        for piece in re.split(r"([,;!?\n]+|(?<!\d)\.|\.(?!\d)|\s+\band\b\s+)", full, flags=re.I):
            if not piece.strip():
                continue
            timed = bool(TIME.search(piece))
            core = TIME.sub(" ", piece)
            core = re.sub(r"\s+", " ", core).strip(" :-")
            if timed:
                core = re.sub(r"\s+(?:(?:at|for|in|lasting|of|and)\s*)+$", "", core, flags=re.I)
                if PREAMBLE.fullmatch(core) or not core:
                    continue
            clean.append(core)
        text = " ".join(clean).strip(" .,!?:;")
        text = re.sub(r"^(?:and|at|for)\s+|\s+(?:and|at|for)$", "", text, flags=re.I)
        text = re.sub(
            r"^(?:please )?(?:make|create|render|produce|generate|animate)?\s*"
            r"(?:(?:me|it|this|a|an|the|short|seamless|looping|animated)\s+)*"
            r"(?:loop|video|animation|clip|mp4|movie|film)\s*(?:at\s+)?(?:with|where|of|:)\s+",
            "",
            text,
            flags=re.I,
        )
        text = re.sub(r"\s+([.,!?;])", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip(" .,!?:;")
    else:
        text = brief.strip()
    plain = text.strip(" .,!?:;")
    if ONLY_CAMERA.fullmatch(plain):
        return {"camera_only": True}, found
    if not plain:
        plain = re.sub(r"\s+", " ", TIME.sub(" ", full)).strip(" .,!?:;")
    if AUTO.fullmatch(plain) and re.search(
        r"\b(?:animate|animation|loop|video|clip|mp4|movie|film)\b", plain, re.I
    ):
        return {"auto": True}, found
    if not text:
        raise ValueError("Specify the movement or ask for an automatic animation.")
    return {"intent": text}, found


def resolve(recipe, *, seconds=None, fps=None):
    """Reject contradictions across typed flags, a saved recipe and the user's own words."""
    if "intent" not in recipe:
        return recipe
    selection, parsed = settings(recipe["intent"])
    merged = {k: v for k, v in recipe.items() if k != "intent"}
    loop = recipe.get("loop", {})
    for key, val in parsed.items():
        for explicit in (loop.get(key), seconds if key == "seconds" else fps):
            if explicit is not None and explicit != val:
                raise ValueError(f"Conflicting {key} in the request and job. Choose one value.")
    if parsed:
        merged["loop"] = {**loop, **parsed}
    return {**merged, **selection}
