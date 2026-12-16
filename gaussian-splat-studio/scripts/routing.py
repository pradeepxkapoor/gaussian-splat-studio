"""Guard the optional host adapter. A model never supplies commands, paths or options."""

from pathlib import Path
import re

ACTIONS = {"create", "analyze", "export"}


def prompt(goal, *, has_preview=None):
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 4096:
        raise ValueError("Supply a short description of the output")
    template = Path(__file__).resolve().parents[1] / "references" / "action.txt"
    state = "A preview is available." if has_preview else "No existing preview."
    if has_preview is None:
        state = "Preview status unknown."
    return (
        template.read_text(encoding="utf8")
        .strip()
        .replace("{state}", state)
        .replace("{goal}", goal)
    )


def evidence(goal, has_preview):
    """Classify output intent separately from the movement text. Unclear staging needs review."""
    text = re.sub(r"\s+", " ", goal.casefold().replace("’", "'")).strip()

    def says(terms):
        return bool(re.search(r"\b(?:" + terms + r")\b", text))

    # Questions seeking advice and negative directions must not become a film
    # just because the target format or an old take was mentioned.
    if says(
        r"how (?:can|do|does|could|would|should|many|long|to)|why|what (?:is|was|are|does|do you think|happens|would)|when (?:will|can|should)|"
        r"(?:can|could|should|may|would) (?:i|we delay)|is (?:my|the|this|it)|do (?:i|you) need|"
        r"explain|tutorial|advice|suggest a|instructions|feedback|thoughts|compare|describe how|"
        r"if|unless|maybe|hypothetical|instead of|whether|not sure|no longer|change my mind"
    ) and not says(r"(?:let|can) (?:me|i) see (?:all )?(?:the )?(?:parts|objects|regions|masks)"):
        return None
    if says(
        r"gif|webm|mov|mkv|avi|webp|animated png|apng|reverse|cancel|hold on|postpone|pause|stop rendering|do nothing"
    ):
        return None
    parts = says(
        r"analy[sz]e|inventory|numbered|objects?|parts?|regions?|masks?|detect|segment(?:ation|s|ed)?|identify|see what(?:'s| is)|choices|candidates|can move|could move"
    )
    film = says(
        r"animation|animate|animated|mp4|movie|clip|loop|looping|film|video|gif|bring .{0,40}to life|make .{0,32}move"
    )
    deliver = says(r"export|encode|finish|deliver|approved|final|save|render(?:ing)?|write")
    current = says(r"preview|approved|take|existing scene|current (?:motion|scene|project|rig)")
    limited = says(
        r"do not|don't|never|without|no|not yet|not ready|only|first pass|just|stop|before"
    )
    if says(
        r"cancel|abort|hold off|not now|wait|stop everything|don'?t proceed|leave it alone|never mind"
    ):
        return None
    if says(
        r"(?:preview|plan) only|only (?:a )?(?:preview|plan)|do not (?:analy[sz]e|detect|identify)"
    ):
        return None
    if says(
        r"(?:no|without|don't|do not|never|not ready to) (?:a |the |any )?(?:export|finish|encode|render|movie|animation|animate|video|mp4|film)"
    ):
        return "analyze" if parts else None
    if says(
        r"(?:no|without|don't|do not|never) (?:a |the |any )?(?:create|make|produce|write|build|save)"
    ):
        return None
    if says(r"don'?t|do not|not|no|never|without|avoid|skip|refrain") and (film or deliver):
        return (
            "analyze"
            if parts
            and says(r"analy[sz]e|show|identify|number|inventory|mark|see|detect|segmentation")
            else None
        )
    if parts and (not film or limited) and not (current and deliver):
        if film and not says(r"analysis|identify|analy[sz]e|detect|choices|show|see|stop|which"):
            return "create"
        if says(r"then (?:make|create|render|animate|export)") and film:
            return None
        return "analyze"
    if current and deliver:
        return "export" if has_preview else None
    if film:
        if says(r"export|encode") and not says(r"image|photo|still|picture|from scratch"):
            return "export" if has_preview else None
        return "create"
    if deliver and has_preview and says(r"export|encode|finish|deliver|save|render|write"):
        return "export"
    return None


def decide(goal, reply, *, has_preview):
    """Require independent evidence. An unsupported action can never authorize a render."""
    hint = evidence(goal, has_preview)
    word = reply.strip().casefold() if isinstance(reply, str) else ""
    if word not in ACTIONS:
        word = None
    if not hint:
        raise ValueError("Unclear action or missing preview. Bind task explicitly in studio.json.")
    status = "agreed" if hint == word else "corrected" if word else "unusable reply"
    return dict(task=hint, model_action=word, status=status)
