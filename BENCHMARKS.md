# What the small models actually did

A local Qwen2.5 0.5B Instruct model made one tool call per prepared job. On 12 new miniature images, the resulting Gaussian PLYs and MP4s matched both Qwen2.5 1.5B Instruct and a direct Studio run byte for byte. **Eight animations moved the right parts.** All three routes reproduced the same four mistakes.

Studio built the geometry, selected parts, planned movement, rendered and checked the movie. Qwen called a prepared tool through OpenCode. A Codex session labeled `gpt-6.3-astra` launched the direct Studio runs. This shows that different agents can obtain the same result with a shared engine. It does not establish that a small model can independently match a frontier model at animation. We did not test Opus.

## Twelve new images, three ways to run each

We recorded the source and implementation hashes before rendering. The images were 12 previously unused Midjourney outputs in three groups of four. Variations from a single prompt are related. This is a small test of miniature scenes, not a random sample of photographs or artwork.

| Request, with the camera locked | Output files matched | Passed visual review | What we inspected |
| --- | ---: | ---: | --- |
| Puff the train steam | 4/4 | 4/4 | The plume moves while the locomotive stays still |
| Make the waterfall flow | 4/4 | 4/4 | Motion stays within the cascade. Some examples are subtle |
| Spin the Ferris wheel | 4/4 | 0/4 | The rim should turn, supports should stay fixed and cabins should hang upright |

The two Q4_K_M models ran locally through OpenCode. The launcher gave the model an explicit tool cue and only one available tool. Each called `studio_run` once with `{}`. The original image, movement request and settings were already in the folder. The operator wrote **zero custom scene code for these first attempts**. This excludes installation, preparing the jobs, the test harness and editorial work.

We also ran `studio.py run` without a language model on fresh folders with the same PNG, request and settings, with no cached analysis, preview or export. The three routes used the same Windows CPU environment and local vision models. Each job produced a 512 × 512 H.264 loop of 72 frames at 24 fps. We compared SHA-256 hashes of the PLY, camera, rig, layers, motion description and MP4. File identity is specific to these runs. Other systems or encoders can differ.

The 0.5B model generated 204 output tokens over 12 jobs, exactly **17 per job**. Total tokens including input and cached reads were 17,693. The 1.5B model generated 313 with 17,861 total. These numbers exclude the vision models and CPU renderer. The same job can run directly with zero language model tokens.

Visual review was a project judgment against the requests. The automatic checks look for valid files, motion and loop continuity. They cannot tell whether the wrong object spins. A separately rebuilt Ferris wheel with a new rig and hinged cabins was excluded from the score. A single image provides estimated depth, with limited evidence for hidden surfaces.

## How much text did the agents generate?

For two examples we also measured individual calls from the Codex session on the [public implementation](https://github.com/pradeepxkapoor/gaussian-splat-studio/tree/77922a8182c51e53b2f6cb4fee396cde72b55457). Both repeated renders began with fresh input folders. All six output hashes for each matched the three earlier runs.

| Scene | Gaussians | Qwen 0.5B | Qwen 1.5B | Codex |
| --- | ---: | ---: | ---: | ---: |
| Snowy train, image 07 | 271,705 | 16 | 16 | 33 |
| Jungle waterfall, image 11 | 270,705 | 16 | 16 | 63 |

These are **output tokens on the step that called the tool**, from each client's usage records. OpenCode logged another 1 and 10 tokens respectively after the tool returned. Hence the 17 and 26 full-exchange output counts for these examples. The table excludes inputs, cached context, setup, subsequent replies and visual review.

There is real preparation overhead. The Codex step that prepared the two fresh folders and a reusable command helper used 952 output tokens. Including that step gives 1,048 generated tokens for those three steps. The earlier, separate step writing and launching the twelve-job batch script used 780 output tokens. These figures omit other development and analysis work. The Qwen runs also required a preconfigured launcher and prepared inputs.

The Codex session had a long cached context and used a command helper. OpenCode used a different tokenizer and a dedicated tool with empty arguments. These numbers describe the interfaces used here. They cannot establish relative model cost or rank model efficiency. No language model inference runs inside the direct renderer.

## Before and after delegating motion planning

A separate, earlier experiment used seven familiar illustrations with **17 manually selected part and action pairs**. We froze a list of candidate regions for each illustration. Both approaches had the same goal and shared Studio's analysis and renderer.

- **Model plans** — The model saw a numbered inventory with labels, positions, colors and areas, the available motions and the request. It had to return region IDs and motion names.
- **Studio plans** — The model saw the request and an instruction to relay it as JSON. Studio used the saved inventory locally. The model had no IDs or motion names to choose.

| Qwen2.5 | Correct pairs, model plans | Correct pairs, Studio plans | Planning tokens before | Planning tokens after | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 0/17 | 17/17 | 7,003 | 3,590 | 48.74% |
| 1.5B | 5/17 | 17/17 | 7,085 | 3,596 | 49.24% |

A hit requires the right region ID and motion. With the original wording all seven delegated plans per model exactly matched the reference sets. In a second wording pass the delegated results were 15/17 for 0.5B and 17/17 for 1.5B. These were development comparisons with known images and selected requests.

**Where the savings come from.** Smaller inputs account for the reduction. The totals are reported input, cached reads and output for the planning exchange. Generated output alone increased from 76 to 154 tokens for 0.5B and from 158 to 160 for 1.5B. In another run the complete prepared tool exchanges with receipts used 8,384 and 8,445 total tokens respectively. The 49% figure applies only to planning. We have no equivalent measurement of total cost, time or lines of code saved versus implementing the whole pipeline from scratch.

## Inspect the numbers

Run `python tools/check_evidence.py` from the repository root. It uses the standard library to recompute counts and compare recorded digests. Add `--check-code` on the release checkout to compare the stored implementation fingerprints with local files. Source text uses LF for comparison. Later edits to the renderer or adapters can change the result.

- [Miniature job records](docs/evidence/miniatures.json) include per-run hashes, token counts, settings and visual notes.
- [Call records](docs/evidence/invocations.json) include the output counts and independent Codex repeat hashes for the train and waterfall.
- [Planning records](docs/evidence/planning.json) include the prompts, responses, parsed choices, references and token counts. Full tool exchanges have their own token totals.
- [Testing details](TESTING.md) cover the earlier experiments and motion metric.

The records let readers audit arithmetic and equality of reported hashes. They do not contain the original artwork or model weights. To test your own image, put it alongside `request.txt` in a fresh folder. Set `studio.json` to `{"size":512,"fps":24,"seconds":3,"vision":"required"}`. Copy these inputs into three fresh directories. With [vision set up](gaussian-splat-studio/references/workflow.md#setup) and the [optional local model launcher](opencode/README.md), run the following from the checkout.

```sh
python gaussian-splat-studio/scripts/studio.py run jobs/direct
python opencode/local_job.py small jobs/small
python opencode/local_job.py medium jobs/medium
```

Compare the file hashes for each take and inspect the movement. A review request is a separate outcome. Keep personal images and project folders private.
