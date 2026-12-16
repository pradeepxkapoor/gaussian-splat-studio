---
name: gaussian-splat-studio
description: Build, animate and verify editable 3D Gaussian splats on CPU. Use for turning still images into seamless loops with moving parts or parallax, Gaussian PLY, procedural animation, calibrated RGB or RGB-D reconstruction and novel-view tests.
---

# Gaussian Splat Studio

Use the Python environment with the skill's dependencies. Resolve `scripts/studio.py` relative to this file and use its absolute path when working elsewhere. Keep inputs and results in the user's project.

For a creative brief, [direct the animation](#direct-the-animation). If asked only to run a prepared job or export an approved take, keep its settings and motion intact.

## Run a prepared job

**Prepared tool** — If `studio_run` is available and the user asks to run its prepared job, call `studio_run` exactly once with `{}`. Use the tool receipt for output paths. Stop on `review` or `error`. Never claim a render from a model reply alone. See [the optional tool](references/tool.md).

**Prepared folder** — When asked to run an existing job as configured, pass that folder directly. For a job in the current directory run

```sh
python scripts/studio.py run
```

The folder supplies one image, optional `request.txt` with movement directions, or `studio.json` with exact paths, action and settings. No model-generated command or rewritten prompt is needed. A job defaults to making a movie. Use `--task analyze` for analysis only.

## Direct the animation

Use this prompt when creating or improving motion.

> Imagine the strongest shot you could make before looking at presets. What must stay fixed? What should catch the eye? For each requested movement, choose its path, timing and cause. Where does it accelerate, hesitate or settle? What follows with a delay? Add secondary motion only if it serves the brief.
>
> Decide what to delegate for each part. Use your own judgment wherever you can improve the result. Combine methods freely or skip automatic motion entirely. Preserve the user's camera, timing and style.
>
> Judge the result against the brief. Would the subject's action still be clear with the camera held still? Do attachments hold? Does the speed carry smoothly through the loop join? If the motion feels generic or wrong, try a targeted change in a separate take and keep the stronger result.

Studio can handle the whole request, or just supply the splats. [Choose parts](references/workflow.md#review-and-revise) and edit a copy of the [recipe](references/workflow.md#recipes) for precise pivots, relationships and timing. For motion beyond the presets, reuse the scene and camera with [custom rigs or frame functions](references/motion.md#extend-the-motion). Keep custom code with the project and [verify the loop](references/motion.md#close-the-loop). Watch at speed when possible and say what you could not visually check.

## Animate a still

Use the actual image and project paths. Keep every movement instruction intact. For example, if `request.txt` contains the original instructions, run

```sh
python scripts/studio.py create "photo.png" "runs/shot" --intent-file "request.txt"
```

For a short movement request use `--intent "Pulse the left lamp and sway the tree."` instead of the file. Use `--auto` only for an open-ended animation. Set `--arc 0` for a fixed camera. Reserve `--camera-only` for parallax alone. A single loop duration and frame rate can stay in the request, or use `--seconds 6 --fps 24`.

1. **First use** — Run `python scripts/studio.py doctor` and `python scripts/studio.py models`. See [setup](references/workflow.md#setup) for local inference and missing packages. Downloads require an explicit option. Keep the image local.
2. **Check** — Read the JSON result. When available, inspect `parts`, `preview` and `seam_sheet`. Compare each action with the request. Check pivots, occlusion edges and areas revealed by movement. Report camera-only fallback.
3. **Resolve uncertainty** — On `review`, give the person `review_page` if present. Otherwise use `python adapters/review.py RUN --review-id ID` for an open review, or inspect `unresolved`, `regions.png` and `candidates.txt`. Ask only about the missing choices. Keep the image and review page local. For one missing action, use `resolve "runs/shot" "5:glow"`. Keep the other actions and timing. Use `--finish` for an approved movie or `export "runs/shot" --verify` after preview. Never silently omit a movement. See [corrections](references/workflow.md#answer-a-review).
4. **Deliver** — Return the checked MP4 and the editable project, including the selected take folder. State any remaining warnings. From one image the depth and hidden surfaces are estimates. A PLY stores one pose.

For a still render, PLY, calibrated views, training or procedural geometry use [other starting points](references/classic.md). See [camera conventions](references/inputs.md), [rigs](references/motion.md) and [evaluation](references/method.md).
