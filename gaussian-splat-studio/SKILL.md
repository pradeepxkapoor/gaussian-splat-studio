---
name: gaussian-splat-studio
description: Build, animate and verify editable 3D Gaussian splats on CPU. Use for turning still images into seamless loops with moving parts or parallax, Gaussian PLY, procedural animation, calibrated RGB or RGB-D reconstruction and novel-view tests.
---

# Gaussian Splat Studio

Use the Python environment with the skill's dependencies. Resolve `scripts/studio.py` relative to this file and use its absolute path when working elsewhere. Keep inputs and results in the user's project.

## Animate a still

**Prepared tool** — If `studio_run` is available and the user asks to run its prepared job, call `studio_run` exactly once with `{}`. Use the tool receipt for output paths. Stop on `review` or `error`. Never claim a render from a model reply alone. See [the optional tool](references/tool.md).

**Prepared job** — When the caller has prepared a job folder, pass that folder directly. For a job in the current directory run

```sh
python scripts/studio.py run
```

The folder supplies one image, optional `request.txt` with movement directions, or `studio.json` with exact paths, action and settings. No model-generated command or rewritten prompt is needed. A job defaults to making a movie. Use `--task analyze` for analysis only.

**Ordinary input** — Use the actual image and project paths. Keep every movement instruction intact. For example, if `request.txt` contains the original instructions, run

```sh
python scripts/studio.py create "photo.png" "runs/shot" --intent-file "request.txt"
```

For a short movement request use `--intent "Pulse the left lamp and sway the tree."` instead of the file. Use `--auto` only for an open-ended animation. For parallax alone use `--camera-only`. Set `--arc 0` for a fixed camera. A single loop duration and frame rate can stay in the request, or use `--seconds 6 --fps 24`.

1. **First use** — Run `python scripts/studio.py doctor` and `python scripts/studio.py models`. See [setup](references/workflow.md#setup) for local inference and missing packages. Downloads require an explicit option. Keep the image local.
2. **Check** — Read the JSON result. Inspect `parts`, `preview` and `seam_sheet`. Compare each action with the request. Check pivots, occlusion edges and areas revealed by movement. Report camera-only fallback.
3. **Resolve uncertainty** — On `review`, give the person `review_page` if present. Otherwise use `python adapters/review.py RUN --review-id ID` for an open review, or inspect `unresolved`, `regions.png` and `candidates.txt`. Ask only about the missing choices. Keep the image and review page local. For one missing action, use `resolve "runs/shot" "5:glow"`. Keep the other actions and timing. Use `--finish` for an approved movie or `export "runs/shot" --verify` after preview. Never silently omit a movement. See [corrections](references/workflow.md#answer-a-review).
4. **Deliver** — Return the checked MP4 and the editable project, including the selected take folder. State any remaining warnings. From one image the depth and hidden surfaces are estimates. A PLY stores one pose.

For a still render, PLY, calibrated views, training or procedural geometry use [other starting points](references/classic.md). See [camera conventions](references/inputs.md), [rigs](references/motion.md) and [evaluation](references/method.md).
