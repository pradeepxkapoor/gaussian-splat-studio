# Run Gaussian Splat Studio

Use this checkout directly. No global skill install or agent provider is needed. Read [the skill](gaussian-splat-studio/SKILL.md) for scene creation, review and edits. Keep user images and output folders local.

## First run

1. Use native 64-bit CPython 3.10–3.12 with venv and pip. Prefer 3.11. Use a short checkout path on Windows. Run from the repo root or use the absolute path to `start.py`. Use a writable working directory.
2. When asked to try the repo with no input, run `python start.py`. This installs CPU wheels in a private `.studio-env` in the checkout and builds the bundled sample. A first run downloads dependencies and compiles CPU kernels. With existing dependencies, `python start.py --current` skips all installations and model downloads.
3. For a supplied still and a camera move, use `python start.py "photo.png"`. This is a contrast-based relief preview. For named parts or automatic object animation, use `python start.py --vision "photo.png" --intent "ORIGINAL REQUEST"`. Omit `--intent` only for automatic motion. The first vision run needs about 1.76 GB of optional model weights in addition to dependencies. Use the user's download preferences. For a prepared folder, supplied depth, masks or precise settings use the [full CLI](gaussian-splat-studio/references/workflow.md).
4. Use the actual path and pass the original request as one literal argument. For arbitrary text use the full CLI's `--intent-file` option with a UTF-8 file. Keep prior takes. Each start creates a new project in `runs/`, or set `--out` to a new folder.

## Return a checked result

- Read stdout as JSON. Progress goes to stderr. A review may also return a nonzero exit code. If a choice is missing, follow the [review process](gaussian-splat-studio/references/workflow.md#answer-a-review). Preserve the other requested actions. Never substitute camera motion for requested object motion without saying so.
- Check the preview, isolated parts where applicable and loop seam. The decoder checks file integrity. Judge the movement visually, including thin structures and any revealed background. Mention warnings and guessed surfaces.
- Give the user the MP4, `scene.ply`, and the entire project directory. The static PLY alone cannot animate. Use the returned Python path to run `gaussian-splat-studio/scripts/studio.py` for further edits. For environment problems, see [manual installation](README.md#install-and-render-a-first-loop).
