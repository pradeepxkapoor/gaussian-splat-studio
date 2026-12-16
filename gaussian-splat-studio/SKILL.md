---
name: gaussian-splat-studio
description: Reconstruct, train, inspect and animate editable 3D Gaussian splats from still images, calibrated RGB or RGB-D views and procedural geometry. Use for Gaussian PLY, novel views, moving parts, custom 3D motion, camera choreography and checked video exports.
---

# Gaussian Splat Studio

Resolve `scripts/studio.py` relative to this file. Use the Studio environment and keep projects in the user's workspace. For a first run see [setup](references/workflow.md#setup). Use `doctor` and `models` to check local dependencies. Vision downloads are opt-in.

## Build the scene

- **Start with splats** · Run `python scripts/studio.py splat "still.png" "shot"` for an editable scene, still proof and numbered regions. Add `--vision required` with installed weights, or supply `--depth` and `--mask`. This leaves the timing, action and camera up to you. Reuse the same project for custom programs.

- **Built-in animation** · For named parts, use local vision or supplied masks. Put the original directions in a UTF-8 file and run `python scripts/studio.py create "still.png" "shot" --intent-file "request.txt"`. Use `--auto` for an open brief, `--arc 0` to lock the camera and `--camera-only` for parallax alone. A prepared folder can be passed to `run`. Preserve approved settings on a replay.
- **Uncertain selections** · Read the JSON. On `review`, inspect the choices, use the [review tools](references/workflow.md#answer-a-review) or supply better masks. Keep every requested action. Disclose unresolved parts and camera-only fallback.
- **Training, procedural scenes, stills or PLY** · See [other starting points](references/classic.md), [inputs](references/inputs.md) and [fitting and evaluation](references/method.md). A single image supplies estimated depth and hidden surfaces.

## Direct the animation

> Imagine the strongest shot for this brief. What carries the action, what stays fixed, and how should weight, timing and follow-through feel? Keep the user's style, camera and duration. Choose the best method for each part. You can replace the motion completely, build geometry, combine approaches or write your own simulator.
>
> Watch the result. Check pivots, contact, occlusion and the loop join at speed. If something looks wrong, try a different take and keep the stronger one.

Use `--device gpu` on forward renders when `devices` reports a compatible OpenCL GPU and the user wants acceleration. Use the [custom frame API](references/direct.md) when you want full control over geometry, motion, lighting and cameras. A trusted Python program can use a scene directly or start from the built-in pose. Sample the motion with `python scripts/studio.py direct "shot" "draft" --program "move.py" --preview`. For simpler changes see [recipes](references/workflow.md#recipes) and [rigs](references/motion.md). The renderer is also available independently.

## Deliver

Check the decoded movie, preview, affected parts and seam. A successful encode cannot confirm that the right object moved. State warnings and any visual checks you could not perform. Return the requested results, editable project and custom source. A Gaussian PLY records one pose. Keep the camera, rig and layers alongside it.
