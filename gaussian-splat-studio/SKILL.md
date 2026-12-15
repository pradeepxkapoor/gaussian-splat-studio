---
name: gaussian-splat-studio
description: Build, fit, inspect or animate real 3D Gaussian splats on CPU. Use for a single image with estimated depth, calibrated multi-view RGB or RGB-D reconstruction, procedural dioramas, joint animation, INRIA Gaussian PLY files, rendered stills, turntables and held-out accuracy checks.
---

# Gaussian Splat Studio

Deliver an editable scene and the requested images or film. State which geometry came from pictures, which was authored and which is uncertain. Keep the user's source data intact.

## Start

1. Locate this file. In commands below replace `SKILL` with the path to its parent directory. Run from a writable project directory. Use a fresh output directory for each build. The skill needs no access to an original study project.
2. Use native 64-bit CPython 3.10–3.12 in a virtual environment. Prefer Python 3.11. Keep the environment path short on Windows. On an Apple Silicon Mac, use an arm64 interpreter. On x64 Linux first run `python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu`. Then on every platform run `python -m pip install --only-binary=:all: -r SKILL/scripts/requirements.txt`. Intel Macs use automatic compatibility pins. All rendering and training use the CPU.
3. Run `python SKILL/scripts/studio.py check` once per environment. A failure means the footprint, gradient, alpha or PLY check needs attention. Run `python SKILL/scripts/studio.py COMMAND --help` for flags. Quote paths containing spaces. The first run compiles CPU kernels into `.gs-cache` in the project. Set `GS_WORKDIR` to another writable project directory if needed.

## Choose the input

**Code or an original diorama.** For a complete animated example run

```sh
python SKILL/scripts/studio.py example runs/flower --density 66
python SKILL/scripts/studio.py turntable runs/flower runs/flower/loop.mp4 --full --width 1280 --height 720 --seconds 4 --fps 24
python SKILL/scripts/studio.py verify runs/flower/loop.mp4
```

For a new design, run `python SKILL/scripts/studio.py new my_scene.py`. This copies [the small build](examples/beacon.py) and configures a relative import path, including the Windows long-path fix. Keep its import preamble. Edit the surfaces and joint bindings, then run `python my_scene.py runs/custom`. For a more complex design see [the folding flower](scripts/sunseed.py). Build separate surfaces for hidden sides, machines, vegetation and moving parts. Let the camera reveal real thickness. Use `Studio.surface` for a parametric patch. Check the surface direction and sample spacing. Place hinges at points of contact. Bind rows before export. Read [motion](references/motion.md).

**Several photos or calibrated renders.** Check calibration and units first. Read [input formats](references/inputs.md). Keep training, validation and test cameras separate. Use depths, a seed PLY or a calibrated Z interval. If poses are missing, get a calibrated export or treat a single image as the source. Guessing camera poses and reporting accuracy against them is misleading.

```sh
python SKILL/scripts/studio.py train captures runs/fit --points 12000 --limit 32000 --steps 800
python SKILL/scripts/studio.py evaluate captures runs/fit --split test --out runs/score
```

For model selection, use `--split validation`. Score test cameras only after the model is fixed. For optional `--lpips` scoring on Linux x64, first match the CPU build with `python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.24.1+cpu`. On every platform run `python -m pip install --only-binary=:all: -r SKILL/scripts/metrics.txt` for scoring and get permission for the first model download. For a complete synthetic test see [the repeatable training exercise](references/method.md#repeat-the-rgb-experiment).

**One image.** Ask for a near-bright depth map if available. Otherwise use the optional public depth model with download permission. Examples are alternatives.

```sh
python SKILL/scripts/studio.py image source.png runs/view --depth near.png
python -m pip install --only-binary=:all: -r SKILL/scripts/depth.txt
python SKILL/scripts/studio.py image source.png runs/estimated --depth download
```

The first `--depth download` fetches the three pinned Depth Anything V2 Small files (about 99 MB) and verifies their hashes. Local model folders and supplied maps work offline. Use a small arc of about 3–4°. Inspect the result from both sides. Reprojected frames share the original evidence. Label scores as source fidelity. For a full turn, obtain other views or author the missing sides. [Single-image assumptions](references/inputs.md#one-image)

**Existing Gaussian PLY.** Run `python SKILL/scripts/studio.py inspect cloud.ply`. For an external PLY, pass a matching `--camera view.json`. A point-only PLY needs conversion with estimated widths, orientations, colours and opacities first.

## Finish and verify

- A folder automatically selects `after.ply` or `scene.ply` and `camera.json`. The procedural folder also loads `rig.npz`. An explicit PLY needs `--rig` for motion.
- Use `render runs/flower runs/frame.png --phase 0.22 --yaw 15` after the script name. Use `pose runs/flower runs/posed.ply --phase 0.22` for a static export.
- Render a test at the start, middle and side. Check disocclusion, contacts, transparent edges, tiny highlights and double surfaces. Correct the geometry or the masks. If you refit with population changes, rebind the rig.
- For a small moving view use `turntable runs/view runs/arc.mp4 --arc 3 --seconds 6 --fps 24`. For an animated object with a locked camera set `--arc 0`. Check the whole clip with `verify`. Inspect the seam and the fastest movement visually.
- Report the mode, count, frame size, duration, frame rate, limitations and exact outputs. A Gaussian PLY contains one pose. Deliver the camera and joint sidecar alongside it when needed. Distinguish a learned field from a hand-built cloud.

See [math, quality controls and limitations](references/method.md) for the renderer and optimization details.
