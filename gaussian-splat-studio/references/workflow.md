# From one image to a loop

- [Setup](#setup)
- [One command](#one-command)
- [Prepared folders and small agents](#prepared-folders-and-small-agents)
- [Prepared tool for OpenCode and other agents](tool.md)
- [Review and revise](#review-and-revise)
- [Answer a review](#answer-a-review)
- [Recipes](#recipes)
- [What to deliver](#what-to-deliver)
- [Troubleshooting](#troubleshooting)

## Setup

Use a writable project, a short path on Windows and native 64-bit CPython 3.10–3.12. Python 3.11 is the default for development. Examples below start in the installed skill directory for brevity. When working elsewhere use the absolute path to the script. Quote paths with spaces.

```sh
python scripts/doctor.py
python -m pip install --only-binary=:all: -r scripts/requirements.txt
python scripts/studio.py check
python scripts/studio.py models
```

On x64 Linux install the CPU wheel before the requirements file as described in [other starting points](classic.md#start). Use the same environment for all commands. The initial render compiles CPU kernels. `GS_WORKDIR` selects the writable work and cache location. `GS_THREADS` sets the worker count, from 1 to 64. The default is four.

A base install accepts manual masks, a near-bright depth map and numbered choices. It can make a small camera arc without any model. **For object names, automatic articulation and text requests** install the optional inference packages and obtain the model files. This download is about 1.76 GB. It sends no user image. A complete local cache or local model directories allow offline inference.

```sh
python -m pip install --only-binary=:all: -r scripts/depth.txt
python scripts/studio.py models --download all
python scripts/studio.py models --verify
```

| Component | Purpose | Folder override |
| --- | --- | --- |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Estimate relative depth from one view | `GS_DEPTH_MODEL` |
| [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) | Segment points and boxes | `GS_MASK_MODEL` |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Locate object phrases | `GS_DETECT_MODEL` |
| [SigLIP Base](https://huggingface.co/google/siglip-base-patch16-224) | Rank cropped appearance against motion categories | `GS_LABEL_MODEL` |

The skill includes a small learned background repair model. The four optional foundation models are separate downloads under their own terms. Revisions, filenames, sizes and SHA-256 digests are in `scripts/vision.py`, `detect.py` and `depth_model.py`. A custom model path is a trusted local directory. Check `matches_pins` to confirm an exact match. Downloads use the shared cache under `HF_HOME` when set, otherwise `GS_WORKDIR/.gs-cache` or `.gs-cache`. Keep the same working directory or cache location between setup and use.

## One command

```sh
python scripts/studio.py create portrait.png runs/a --intent "Swing the hanging arm gently and pulse the upper lamp." --seconds 6 --fps 24
python scripts/studio.py create garden.png runs/b --intent-file movements.txt --arc 0
python scripts/studio.py create harbor.png runs/c --auto --vision required
python scripts/studio.py create landscape.png runs/d --camera-only --arc 2
```

Choose one source for motion. A plain English request works best as short clauses with a target and one verb each. Preserve exclusions and camera instructions. Use one overall duration and frame rate, for example `Make a 6-second loop at 30 fps. Swing the arm. Lock the camera.` Studio reports the interpreted settings when it separates timing from movement text. Keep explicit flags and text consistent. Per-part time offsets require a custom rig. Use a recipe for exact numerical geometry. Unknown instructions or competing parts can require review. For arbitrary languages, use numbered IDs or explicit masks. The selection logic combines local visual evidence with English rules. It can misidentify objects.

| Setting | Meaning |
| --- | --- |
| `--vision auto` | Use available local weights. This default never downloads. |
| `--vision required` | Require all four components, except depth when supplied separately. |
| `--vision off` | Use contrast regions and supplied assets. Automatic animation can fall back to camera motion. |
| `--vision download` | Explicitly fetch missing pinned assets before analysis. Prefer the separate setup step. |
| `--analysis-size` | Long edge for the reusable analysis, 96–1080. Defaults to 768 or the requested render size if larger. |
| `--size` | Output long edge, default 640, range 96–1080. Limited by the source and analysis, rounded to even dimensions. |
| `--grid` / `--regions` | Mask prompt grid, 6–24 per side, and initial region budget, 1–64. Defaults are 14 and 26. |
| `--arc` / `--tilt` | Horizontal and vertical camera amplitudes in degrees. Defaults are 3 and 0.38. Use `--arc 0` alone to lock both axes. |
| `--relief` / `--fill` | Depth range in world units, default 0.69. Repair uses `learned`, `mean` or `nearest`. |
| `--seconds` / `--fps` | Default 4 seconds at 24 fps. Use 1–120 fps and at least two whole frames. |
| `--crf` | H.264 quality setting, default 10. The encoder may lower CRF after a failed decoded seam check. |

Use `--auto` only when the user leaves the movements open. It favors small, non-overlapping sets of plausible movements. If no reliable objects remain, the result explicitly reports camera-only parallax. A locked camera with no moving part stops. Explicit object requests do not fall back to a camera-only movie.

### How specific names are checked

For a phrase such as “pulse the navigation light,” Studio can compare the whole description against the saved visual features for each part. A known part type needs separate support from the crop label, a generic detector or an explicit user annotation. When a broader object encloses a named component, its position can help identify the component. Opposed fragments that share a plausible axle can form one rotating assembly. Wording such as “one blade” still allows a single component.

The crop scores are heuristic rankings from the pinned SigLIP model. They are sensitive to lighting, resolution, context and the exact words. They are not calibrated probabilities. A detector repeating the search phrase alone is insufficient. If the picture is ambiguous, compare the numbered parts and resolve the pending choices. A request involving an absent object may produce a review with no suggested ID. Do not substitute another object without approval. With `--no-search`, only existing evidence is available.

## Prepared folders and small agents

For the least work, put one still and an optional UTF-8 `request.txt` in a project folder and point the command at it. Use `--dry-run` to inspect bound paths and options without running the analysis. This checks timing, camera conflicts and numeric limits. It does not decode the image, verify model availability or resolve an object name.

```sh
python scripts/studio.py run jobs/a --dry-run
python scripts/studio.py run jobs/a
```

The command accepts an optional `studio.json` file. A host can bind paths, the action and options so even a very small model only needs to pass the prepared folder. With no configuration Studio picks the only image, uses `request.txt` or `auto`, and writes into `run`. Multiple images require an explicit `image`. To avoid accidental reuse, create a new folder for each changed source.

```json
{
  "task": "create",
  "image": "still.png",
  "project": "output",
  "intent_file": "request.txt",
  "vision": "required",
  "seconds": 4,
  "fps": 24,
  "size": 640,
  "arc": 0
}
```

Use relative paths under the prepared directory. Use the relevant CLI option names with underscores for hyphens. One of `intent`, `intent_file`, `recipe`, `select`, `auto` or `camera_only` binds the request. `task` may be `create`, `analyze`, `plan`, `preview` or `export`. A task declared in the job cannot be changed through `--task`. Fields are task-specific. For an approved preview an export job can contain just `{"task":"export","project":"output"}`. Use the ordinary CLI for masks, boxes, new detector queries or downloads.

For application developers, [the one-word prompt](action.txt) and `scripts/routing.py` are optional. Call `routing.prompt(goal, has_preview=jobs.preview_exists(folder))` to distinguish creating a movie, inspecting a still, exporting an existing preview and requesting review. Pass the raw reply and the same state to `routing.decide`. The host checks the original goal and preview state independently. The local decision controls the action. An ambiguous request needs an explicit choice. Use `planning.forward(original, reply)` to validate a proposed JSON handoff. Preserve the original text in a trusted file. Never execute a model-supplied shell string. The CLI and renderer do not require OpenCode, an API key or an external language model.

## Review and revise

```sh
python scripts/studio.py analyze source.png runs/test --query "hanging object"
python scripts/studio.py plan runs/test --intent "Swing the hanging object."
python scripts/studio.py preview runs/test --select "2:swing:0.6,5:glow"
python scripts/studio.py export runs/test --seconds 4 --fps 24 --verify
```

1. Open `regions.png`. Each tile highlights one candidate. Check `candidates.txt` for IDs, positions and proposed movements. Terms such as left and upper describe the source from the viewer's perspective. Normalized image coordinates start in the upper left.
2. Select IDs from this analysis only. `plan` saves a choice. `preview` creates a take without exporting, including a still, inferred background, isolated action proofs and checks. An unresolved text request may trigger a focused search with the local detector and mask model. This adds candidates without renumbering existing ones. Use `--no-search` to keep the current inventory.
3. For harder boundaries, analyze into a new folder with one or more `--mask "name=part.png"` options. White selects the part. Each mask must match the source aspect ratio. A normalized `--box 0.2 0.1 0.7 0.5` needs the mask model. Manual selections come before model proposals. A supplied `--depth near.png` uses bright values for nearby points.
4. Inspect `parts.png` for unwanted motion outside the subject, missing pieces and unstable attachment points. Inspect `preview.png` for uncovered edges and duplicated objects. Use smaller strengths or a smaller camera arc if the inferred fill becomes conspicuous.
5. Export the approved take. The optional `--take` value is the 12-character ID returned by preview. A plain export reuses the last duration and rate for that take. `--verify` decodes an existing export again. A new export always runs the decoder.

## Answer a review

If an object is uncertain, Studio exits with an error code and emits a JSON record with `status` set to `review`. When it includes `unresolved`, each question has a numbered `slot` and either a few choices or a request for `ID:motion`. Open the numbered sheet. A slot is a request number. An ID is a region number.

The [local review page](../adapters/review.py) lets a person click the subject and inspect the full mask. Run this from the skill folder, using your actual project and the ID in the response.

```sh
python adapters/review.py runs/test --review-id REVIEW_ID
```

Open the returned HTML file locally. Click again to cycle through overlapping parts, or choose a numbered outline from the menu. Confirm each motion. The page preserves existing actions and keeps their IDs unavailable. **No match** leaves the job on hold. Revise the request or supply a mask if the subject is missing.

Copy the answers back to the agent, or use **Copy command** from the same terminal directory when available. Review the command first. For a movie job it includes `--finish`. For an unusual path the page only offers the answers. The page contains the source still and request text. Keep it private. It cannot start a render or send choices on its own.

For one unresolved request, answer with a candidate ID or supply the ID and motion explicitly. Use a recent `review_id` with `--review-id` to guard against answering a different review. First check how an answer changes the recipe without touching the project.

```sh
python scripts/studio.py resolve runs/test "5:glow" --dry-run
python scripts/studio.py resolve runs/test "5:glow"
```

For multiple unresolved requests, supply each slot exactly once. For example, if requests 2 and 4 are pending and the original task was `create`, this corrects both and finishes the movie.

```sh
python scripts/studio.py resolve runs/test "2=5:glow,4=8:sway" --finish
```

- Confirmed choices, modifiers, loop timing and camera settings carry forward. A change of source, inventory, engine or earlier take invalidates the pending review. An unanswered slot stops the correction.
- Correcting a plan or analysis saves the plan. Correcting a preview or a movie request creates a preview. Only a prior movie request accepts `--finish`.
- For a completely different selection, use a new `preview --select` or a recipe. For corrections that need a new mask, analyze in a new project. The prior approved take stays available.
- The optional [prepared tool](tool.md) intentionally has no ability to choose an answer. Use the CLI for corrections.

## Recipes

A recipe is a version 1 JSON object. YAML requires PyYAML. Give the file to `create`, `plan` or `preview` with `--recipe`. Replace every example ID with one from the current inventory.

```json
{
  "version": 1,
  "motions": [
    {"id": 2, "motion": "swing", "amplitude_degrees": 7, "cycles": 2},
    {"id": 5, "motion": "glow", "parent": 1, "phase": 0.4}
  ],
  "camera": {"arc": 1.5, "tilt": 0.2},
  "loop": {"seconds": 6, "fps": 24}
}
```

| Family | Choices | Controls |
| --- | --- | --- |
| Rigid | `spin`, `swing`, `bob`, `slide`, `drift` | Normalized `pivot`, world `axis`, `travel`, `thickness`. Swing and bob accept `amplitude_degrees`. Use `turns` or `cycles` for spin. |
| Deformation | `sway`, `wave`, `swim`, `breathe`, `stream`, `smoke` | Motion follows the estimated shape and orientation. The local derivative updates each ellipsoid. |
| Light | `glow` | Change radiance in the selected region. |
| Emitters | `spray`, `mist`, `sparks`, `snow` | Use the selected region as the emission zone. Particles fade as their paths wrap. |

- Use 1–16 whole `cycles` per loop. `phase` is in radians. `strength` is 0.05–3 or `gentle`, `normal` or `strong`. A continuous spin completes whole turns. Speed comes from the number of turns and loop duration.
- A `parent` is the **one-based position of an earlier rigid layer**, independent of its region ID. Zero means the stationary world. Reserve a nested child by declaring the parent. Avoid other overlapping regions.
- Omit `pivot` and `axis` to infer them. A pivot is `[x,y]` in normalized screen coordinates. World axes point right, up and toward the original camera. Travel is a three-vector in units of the image long edge at the part's depth. Thickness is a fraction of the part's larger dimension.
- `direction` takes 1 or −1 for rigid and deforming parts. Glow and particle effects have no direction parameter. Exact shape, pivot and hidden geometry cannot be recovered from one still. Check inferred parts visually.

## What to deliver

Use the paths in the JSON response. Keep the entire project for editing and the MP4 for playback. A run includes its derived source, depth, candidate masks, motion plan and `current.json`. A take includes `recipe.json`, `settings.json`, `scene.ply`, `camera.json`, `rig.npz`, `layers.npz`, `motion.json`, inspection sheets and per-export checks. Keep these together. Editing a PLY separately can invalidate row bindings.

```sh
python scripts/studio.py inspect runs/test
python scripts/studio.py render runs/test frame.png --phase 0.25
python scripts/studio.py pose runs/test pose.ply --phase 0.25
```

The encoder samples phases 0 through `(N−1)/N`. It tests the analytical endpoint, decodes the encoded loop and checks the seam against the fastest internal transition. A smooth seam is compatible with incorrect motion, so visually compare the previews. If compression changes the seam or introduces repeated frames, Studio retries at higher quality and records the attempts. The decoder reports any repeated neighbors that remain. Natural holds can still occur in the underlying motion. If disk space permits, Studio can keep up to 2.5 GB of temporary RGB frames to avoid rerendering for retries. The temporary file stays within the project and is removed at completion. A failed CRF retry can trigger fixed QP 1 at High Profile before a lossless retry. The receipt records the actual encoder setting. Explicit CRF 0 stays lossless and may need a compatible player.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Missing or ambiguous part | Review the numbered sheet, then pass explicit IDs. For a missing mask, make a new analysis with a box, mask or targeted query. |
| Source or analysis options changed | Use a new project. For motion edits use `preview` on the original project. |
| Hidden or static selection | Choose non-overlapping parts. Increase strength, pick a better mask, or adjust cycles and sample count. |
| Output resolution too low | Increase the analysis long edge and output size together in a new project. The input must contain enough pixels. |
| Damaged project or altered export | Keep the original files. Build a fresh take or a new analysis from the trusted source instead of replacing checksums. |
| Model unavailable offline | Set the model directory overrides or use manual masks and depth. Do not report proxy depth as measured geometry. |
