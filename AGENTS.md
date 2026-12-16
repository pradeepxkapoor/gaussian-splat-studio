# Gaussian Splat Studio

Read [the skill](gaussian-splat-studio/SKILL.md) in this checkout. Keep source art and generated jobs in the user's workspace. No global installation or agent integration is needed.

## Start here

- Use native 64-bit CPython 3.10–3.12. Prefer Python 3.11 and a short writable checkout path on Windows. From the repository root run `python start.py` for a first demo. It creates a private environment and installs the pinned wheels. Long Windows paths use the per-checkout location described under [manual setup](README.md#install-and-render-a-first-loop). With existing dependencies use `python start.py --current`. This skips downloads and installs.
- Use `python start.py "picture.png" --splat` when asked for a scene, or to start a custom animation. With the user's permission to download models, add `--vision` for local depth and segmentation. The four pinned models total about 1.76 GB. The base path can use supplied depth and masks via the [full CLI](gaussian-splat-studio/references/workflow.md). Explain the contrast estimate if you use it.
- For a quick camera move, omit `--splat`. For built-in motion use `python start.py "picture.png" --vision --intent "ORIGINAL REQUEST"`. For arbitrary text use a UTF-8 file and the full CLI's `--intent-file`. Preserve the user's original instructions. Each start creates a new project. Use `--out NEW_FOLDER` to choose its location.
- Read stdout as JSON. Progress goes to stderr. A review can exit with a nonzero code. Use the [review workflow](gaussian-splat-studio/references/workflow.md#answer-a-review), keep all requested actions and disclose any fallback. For environment troubleshooting see [manual setup](README.md#install-and-render-a-first-loop).

## Direct the shot

Use the Python path from the JSON result with `gaussian-splat-studio/scripts/studio.py`. Choose your own method for the brief. A subject may need newly authored geometry, lighting or simulation. The [frame API](gaussian-splat-studio/references/direct.md) lets you take full control over time, camera and every Gaussian. Only execute trusted local Python. Review generated or supplied code before running it.

```sh
python gaussian-splat-studio/scripts/studio.py direct RUN draft --program motion.py --preview
python gaussian-splat-studio/scripts/studio.py direct RUN final --program motion.py
```

Inspect the source view, moving parts, background, shadows and loop seam. Decode checks cannot judge the performance. Fix visible errors and preserve earlier takes. Return the requested still or movie, editable project and any custom source. State what was checked, warnings and guessed surfaces. A Gaussian PLY alone records one pose.
