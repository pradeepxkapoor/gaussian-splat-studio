# Gaussian Splat Studio · v5 public alpha

An Agent Skill for building, training and animating **3D Gaussian splats on CPU**. Start from one image, calibrated views or code. Keep the editable Gaussian PLY, the camera, and a separate rig for animated work.

By **[pradeepxkapoor](https://github.com/pradeepxkapoor)** · Built with **Codex** · [MIT](LICENSE)

**Give this to a coding agent**

> Use https://github.com/pradeepxkapoor/gaussian-splat-studio in a fresh folder. Read AGENTS.md and run the bundled demo. Show me the checked MP4, the editable Gaussian PLY and the project folder. Keep my files local.

**Try it yourself** · Use a short, writable checkout path and 64-bit Python 3.10–3.12. Python 3.11 is the recommended version. From the repository root run `python start.py` (or `python3.11 start.py`). This creates a private `.studio-env`, installs the pinned CPU dependencies and makes a two-second camera loop from the bundled picture. No GPU, OpenCode, API key or extra model weights are needed. The first run needs internet access for packages. The base demo uses a rough depth estimate from image contrast.

**Move a subject** · With your own image, this opt-in step installs the local vision dependencies and downloads about 1.76 GB of model files on first use.

```sh
python start.py --vision "train.png" --intent "Make the steam puff. Keep the camera still."
```

Use `python start.py "photo.png"` for just a camera move. Add `--current` to use an already prepared Python environment with no installs or model downloads. The JSON points to a fresh folder in `runs/`, the video, preview sheets and editable files. Keep the whole project to replay the motion. A PLY contains a single pose. From one view the geometry behind objects is an estimate. Check that the right parts move.

[Agent instructions](AGENTS.md) · [What a 0.5B model did](BENCHMARKS.md) · [Manual setup](#install-and-render-a-first-loop) · [Install as a skill](#install-as-an-agent-skill)

**Help build it** · [Start contributing](CONTRIBUTING.md). We welcome tests on new images, especially where parts overlap or the subject is unclear. Studio can pause for a human choice. Please inspect the motion and newly exposed background before using a result.

**Platform status** · [Local tests](TESTING.md#portability) passed on Windows x64. Dependency checks cover Linux x64 and both Mac architectures. Native runs on macOS and Linux are still needed.

[![Sunseed, an animated copper and jade flower with a small orbiting light](docs/sunseed.png)](docs/sunseed.mp4)

[Watch Sunseed, 4 seconds at 720p](docs/sunseed.mp4) · [Read the skill](gaussian-splat-studio/SKILL.md) · [Reproduce the measured test](gaussian-splat-studio/references/method.md#repeat-the-rgb-experiment) · [Testing record](TESTING.md)

## Turn a picture into a loop

After the [base install](#install-and-render-a-first-loop), try a small camera movement on the included still. This path runs without any model downloads. It keeps objects at rest.

```sh
python gaussian-splat-studio/scripts/studio.py create docs/sunseed.png runs/still --camera-only --vision off --arc 2 --size 320 --analysis-size 384 --seconds 2 --fps 12
```

Look for the movie path in the JSON output. Replace `docs/sunseed.png` with your own image and use a fresh destination for a new project.

### Animate individual parts

After [setup](#install-and-render-a-first-loop) and [local vision](gaussian-splat-studio/references/workflow.md#setup), start from a file with `python -B opencode/loop.py "image.png" "Gently sway the tree. Lock the camera."`. It creates a new project and runs Studio directly. For a local language model or a project command see [OpenCode setup](opencode/README.md).

A person or a small agent can also give Studio one folder. Put one still in `jobs/first`. For a specific movement add a plain UTF-8 file named `request.txt`. For example, “Make a six-second loop at 24 fps. Gently swing the hanging arm. Pulse the light on the right. Lock the camera.” Without a request the skill picks movements from the image.

```sh
python gaussian-splat-studio/scripts/studio.py run jobs/first --dry-run
python gaussian-splat-studio/scripts/studio.py run jobs/first
```

Studio finds objects, ranks possible actions, fits pivots and motion, fills the background revealed by movement and verifies the rendered loop. The JSON result points to the movie, proof sheets and an editable take. Check the isolated part movements and the loop seam. An uncertain selection returns a numbered sheet for review. A small agent can pass the original request through unchanged, without having to choose masks or write scene code.

**OpenCode** · Use the [one-call local integration](opencode/README.md) for small Qwen models, or the [prepared tool](gaussian-splat-studio/references/tool.md) with an existing agent. The direct command above works independently of OpenCode.

**Install the optional local vision models for named parts and automatic motion.** After installing the base environment, run the following once. The four pinned downloads total about 1.76 GB. The image stays local. The base install supports manual selections, supplied masks, a depth map and a camera-only fallback.

```sh
python -m pip install --only-binary=:all: -r requirements-depth.txt
python gaussian-splat-studio/scripts/studio.py models --download all
python gaussian-splat-studio/scripts/studio.py models --verify
```

[Still-image guide](gaussian-splat-studio/references/workflow.md) · [Editable recipes](gaussian-splat-studio/references/workflow.md#recipes) · [Installation for agents](#install-as-an-agent-skill)

## Choose a starting point

| You have | What you can make | What you need to know |
| --- | --- | --- |
| One image | A looping animation with moving parts or a shallow scene for gentle parallax | Single-view depth and hidden surfaces are estimates. Use the local models or supply masks and depth. |
| Several calibrated views | A learned field that can be tested at new camera angles | Supply poses, intrinsics and a Z search interval, sparse depth or a seed PLY. |
| An idea in code | A complete object with moving joints and a turntable | Sample surfaces from every side. Bind marks to hinges or blend their influences. |
| A Gaussian PLY | A still, a camera arc or an animated snapshot | Provide a camera. A static PLY needs a separate rig for articulation. |

The renderer projects an oriented 3D ellipsoid into each camera, sorts by depth and blends its footprint. The training path differentiates image error with respect to position, log scale, quaternion, opacity and spherical harmonics. It splits, clones and removes Gaussians during fitting. Procedural work can use the same renderer without training.

## Install and render a first loop

Run from the repository root, where you see `README.md` and `requirements.txt`. Use **64-bit CPython 3.11** for the recommended setup. The binary dependency pins also cover 3.10 and 3.12. On an Apple Silicon Mac, select native arm64 Python. An Intel interpreter under Rosetta selects the Intel packages.

**Windows** · Start in a short writable directory such as `C:\src\studio`. Deeply nested paths can break virtual environment creation or wheel extraction. If you see a long-path error, unpack a fresh copy into a shorter location and create the environment there.

| Step | macOS or Linux · bash / zsh | Windows · PowerShell |
| --- | --- | --- |
| Create environment | `python3.11 -m venv .venv` | `py -3.11 -m venv .venv` |
| Activate | `source .venv/bin/activate` | `./.venv/Scripts/Activate.ps1` |
| Linux x64 only | `python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu` | Skip |
| Install | `python -m pip install --only-binary=:all: -r requirements.txt` | `python -m pip install --only-binary=:all: -r requirements.txt` |
| Set the CLI path | `gs=gaussian-splat-studio/scripts/studio.py` | `$gs = "gaussian-splat-studio/scripts/studio.py"` |
| Check the renderer | `python "$gs" check` | `python "$gs" check` |
| Build a flower | `python "$gs" example runs/flower --density 32 --width 480 --height 360` | `python "$gs" example runs/flower --density 32 --width 480 --height 360` |
| Make a two-second orbit | `python "$gs" turntable runs/flower runs/flower/loop.mp4 --full --seconds 2 --fps 12` | `python "$gs" turntable runs/flower runs/flower/loop.mp4 --full --seconds 2 --fps 12` |
| Decode and check | `python "$gs" verify runs/flower/loop.mp4` | `python "$gs" verify runs/flower/loop.mp4` |

If you use a different supported minor version, substitute it in the first row. Use `python -m venv .venv` if your Windows interpreter has no `py` launcher. The first render compiles the kernels. Look for `still.png`, `scene.ply`, `camera.json`, `rig.npz` and `loop.mp4` in `runs/flower`. If PowerShell blocks activation, skip it and replace `python` in later commands with `& ./.venv/Scripts/python.exe`. No system settings need changing. The Linux-only step selects [PyTorch's CPU wheel](https://download.pytorch.org/whl/cpu/torch/) before pip resolves its dependencies.

### Platform choices

| Component | Apple Silicon, Windows x64 and Linux x64 | Intel Mac |
| --- | --- | --- |
| PyTorch / NumPy | 2.9.1 / 2.2.6 | 2.2.2 / 1.26.4 |
| Numba / llvmlite | 0.61.2 / 0.44.0 | 0.61.2 / 0.44.0 |
| SciPy / Pillow / imageio-ffmpeg | 1.15.3 / 11.3.0 / 0.6.0 | Same |
| Optional depth | Transformers 4.57.3, SafeTensors 0.7.0, Hugging Face Hub 0.36.2, tokenizers 0.22.2, certifi 2026.11.20 | Same |
| Optional LPIPS / Torchvision | 0.1.4 / 0.24.1 | 0.1.4 / 0.17.2 |

[Base pins](gaussian-splat-studio/scripts/requirements.txt) select the Intel Mac pair automatically. [PyTorch 2.9.1](https://pypi.org/project/torch/2.9.1/#files) ships its Mac wheel for arm64. [2.2.2](https://pypi.org/project/torch/2.2.2/#files) includes Intel Mac wheels and uses the older NumPy interface. Keep that environment isolated. Supply trusted data and use SafeTensors for model weights.

All heavy work runs on **CPU**, including depth, fitting and the tile kernels. MPS stays off. There is no measured Mac speedup or numerical parity result for a GPU path. The kernels use threads within one process and the Mac configuration uses Numba's built-in worker pool. The CLI needs no shell extensions, fonts, browser, GPU drivers or account. Use a writable project directory. The local `.gs-cache` holds compiled kernels. Set `GS_WORKDIR` to change the working cache location or `NUMBA_CACHE_DIR` to set the JIT cache explicitly.

### Run the checks locally

With the base dependencies installed, run `python -B tools/selftest.py` in the checkout. If you used the quickstart, use the Python executable from its JSON result. This checks projection, gradients, PLY, motion, repair and task selection. The included Sunseed picture exercises export and review. The suite also renders and decodes a two-second orbit, fits an image and recounts the [benchmark results](BENCHMARKS.md). No optional models or credentials are required. See [individual checks](TESTING.md#still-image-workflow).

### Install as an agent skill

Start in the checkout and copy the entire `gaussian-splat-studio` directory. For a project elsewhere, replace `.agents/skills` below with its destination. If a copy already exists, update it deliberately to avoid nesting the folders.

| Destination | bash / zsh | PowerShell |
| --- | --- | --- |
| [Codex project](https://developers.openai.com/codex/skills/) | `mkdir -p .agents/skills && cp -R gaussian-splat-studio .agents/skills/` | `New-Item -ItemType Directory -Force -Path .agents/skills` then `Copy-Item -Recurse -LiteralPath gaussian-splat-studio -Destination .agents/skills` |
| All your Codex projects | Use `"$HOME/.agents/skills"` as the destination | Use `"$HOME/.agents/skills"` as the destination |
| [OpenCode project](https://opencode.ai/docs/skills/) | `mkdir -p .opencode/skills && cp -R gaussian-splat-studio .opencode/skills/` | `New-Item -ItemType Directory -Force -Path .opencode/skills` then `Copy-Item -Recurse -LiteralPath gaussian-splat-studio -Destination .opencode/skills` |
| Other agents | Copy into the agent's own skills directory, or point it to `gaussian-splat-studio/SKILL.md` | Use the same folder and entry file |

Open a fresh session in the target project. In Codex select `$gaussian-splat-studio`. In OpenCode ask it to use `gaussian-splat-studio` and specify the job folder. For example, “Use gaussian-splat-studio to run jobs/first. Keep request.txt intact, inspect the motion sheets and give me the verified movie and project.” Tell the agent which interpreter to run and where to save the output. A folder-only installation includes `scripts/requirements.txt`, `scripts/depth.txt` and `scripts/metrics.txt`. The repository wrappers point to those same files.

> Use $gaussian-splat-studio to build a small wind-driven brass observatory. Give the moving parts actual pivots. Export the Gaussian PLY, camera and rig, then render and verify a four-second 1280 × 720 turntable.

## More examples

The commands below work in either activated shell. Choose a new output directory for each build.

```sh
python gaussian-splat-studio/scripts/studio.py example runs/full --density 88 --width 1280 --height 720
python gaussian-splat-studio/scripts/studio.py turntable runs/full runs/full/loop.mp4 --full --seconds 4 --fps 24 --crf 18
python gaussian-splat-studio/scripts/studio.py verify runs/full/loop.mp4
python gaussian-splat-studio/scripts/studio.py pose runs/full runs/fold.ply --phase 0.32
```

For an editable starter, run `python gaussian-splat-studio/scripts/studio.py new my_scene.py`. Change the object and its joints, then run `python my_scene.py runs/beacon`. Keep the import preamble, which handles long Windows paths. In separate helper scripts, reuse that preamble and run `from runtime import configure` followed by `configure()` before importing NumPy or PyTorch. The [input guide](gaussian-splat-studio/references/inputs.md) defines camera matrices, depth conventions and PLY fields. The [animation guide](gaussian-splat-studio/references/motion.md) shows how to rotate an entire Gaussian and preserve the shape of a blended joint.

```sh
python gaussian-splat-studio/scripts/studio.py image picture.png runs/one --depth near.png
python gaussian-splat-studio/scripts/studio.py turntable runs/one runs/one/arc.mp4 --arc 3
python gaussian-splat-studio/scripts/studio.py train captures runs/fit --steps 800 --points 12000 --limit 32000
python gaussian-splat-studio/scripts/studio.py evaluate captures runs/fit --split test --out runs/scores
```

## What transfers to a new image?

Studio includes a [small learned model](gaussian-splat-studio/scripts/repair.npz). Its 721 parameters help choose nearby source colors when an object moves away from a patch of background. It was fitted on artificial holes cut into four separate stills and tested on seven others. Hidden pixels were withheld from the inputs. See [the validation record](TESTING.md#still-image-workflow) for the error measure and limitations. The four optional public vision models provide depth, masks, object locations and labels. No language model is required for the CLI.

[Compare repair methods or train a candidate](CONTRIBUTING.md#experiment-with-background-repair) on your own images. The experiment saves new weights separately, so Studio keeps using the shipped model.

## Does training help?

[![Bellweather, a procedural bell above rough water. The compact fit preserves more engraving and water detail than an untrained cloud with the same number of Gaussians.](docs/bellweather.png)](docs/bellweather.png)

The first two rows compare equally sized **untrained depth fusion → optimized field** at seven unseen 540 × 540 cameras per scene. The reference images came from earlier authored 3D scenes. Thirty-nine training cameras supplied colour and approximate front depth. Three more views guided development. The fitted models started at 36,500 splats. The original scenes contain about a million marks each. The scores measure reproduction of these renderings, including the geometry decisions in their original builds.

| Test | Splats before → after | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Fit time | CPU fps before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bellweather, procedural | 112k → 112k | 25.53 → 33.92 | .833 → .970 | .158 → .047 | 231 s | 20.2 → 18.4 |
| Gantry, image plus code | 144k → 144k | 25.20 → 32.29 | .779 → .946 | .174 → .039 | 346 s | 13.6 → 13.3 |
| [Independent RGB-only test](docs/rgb-only.png) | 8.5k → 28k | 15.98 → 34.88 | .597 → .989 | .482 → .011 | 48 s | 74.8 → 45.1 |

The third experiment uses the included analytical ray tracer. The learner received 32 RGB images and calibration, then faced seven new 240 × 240 cameras. It had no ground-truth depth. [Run it locally](gaussian-splat-studio/references/method.md#repeat-the-rgb-experiment). The first two source projects and their checkpoints are intentionally excluded.

All scores are means over held-out images. PSNR uses unit-range RGB. SSIM uses 11 × 11 valid windows. LPIPS uses SqueezeNet v0.1. Timing measures optimization and refinement, excluding initialization, validation and output. Fps uses the median of 21 warm CPU renders. These measurements are hardware-dependent. [Renderer math and checks](gaussian-splat-studio/references/method.md)

## Where it breaks

- More marks cost render time. The optimizer and 16 × 16 CPU rasterizer target small scenes. Large captures, very broad ellipsoids and long clips can be expensive.
- A painting does not reveal its back side. The single-image path creates a depth prior with masked reprojections and optional guessed edge padding. It cannot provide an independent test view. A full turn needs more observations or authored geometry.
- The compact fits lose fine grain. At extreme turns the full exports achieved 31.60 versus 27.31 dB on Gantry and 31.20 versus 27.13 dB on Bellweather. Blend order can change at depth crossings.
- Camera poses and distortion correction are external inputs. Stereo initialization struggles with glare and blank surfaces. The renderer uses first-order perspective projection and discrete centre sorting.
- [Motion](docs/motion.png) uses supplied joints and locally constant skin weights. The optimizer fits a static scene. It does not infer motion, simulate fluids or rotate directional lighting with a moving object. Refinement changes row order and may require rebinding.
- Export supports binary little-endian float INRIA 3DGS PLY through SH degree 3. GaussianSplats3D 0.4.7 imported only through degree 2 in our check. PlayCanvas Splat Transform preserved all four bands. Rig metadata, shaders and animation live separately. Only the original local repair weights are bundled. Optional third-party models and executables are installed separately.

## Dependencies and credits

[MIT](LICENSE) covers this repository's original work. It includes the small original repair model. Third-party rasterizer source, external model weights and Midjourney source images stay outside this distribution. The original study drew inspiration from Eddie Lee's public splat animation studies. See [the 3DGS paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) for the research method.

* The runtime uses PyTorch, NumPy, SciPy, Pillow, Numba, llvmlite and imageio-ffmpeg. The video command looks for FFmpeg with libx264 in the installed package and on `PATH`. Set `IMAGEIO_FFMPEG_EXE` to select an executable explicitly. The encoder has its own [licensing terms](https://ffmpeg.org/legal.html).
* Optional depth inference uses `python -m pip install --only-binary=:all: -r requirements-depth.txt` and `--depth download`. [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) is Apache-2.0. The 99,173,660-byte SafeTensors file and two configuration files are verified against [pinned SHA-256 digests](gaussian-splat-studio/scripts/depth_model.py). The download uses verified HTTPS without a token. It caches under `HF_HOME` if set, otherwise under the project cache. Use `--depth near.png` with the base install or supply a local model directory for offline work. The [depth add-on](gaussian-splat-studio/scripts/depth.txt) uses Pillow for preprocessing.
* Optional `evaluate --lpips` uses Torchvision. On Linux x64 first select the matching [CPU build](https://download.pytorch.org/whl/cpu/torchvision/) with `python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.24.1+cpu`. On every platform complete the install with `python -m pip install --only-binary=:all: -r requirements-metrics.txt`. [LPIPS](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) v0.1 calibration in package 0.1.4 is BSD-2-Clause. The [SqueezeNet project](https://github.com/forresti/SqueezeNet/blob/master/LICENSE) uses a two-clause BSD licence. Torchvision's [ImageNet-trained feature weights](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth) are 4,958,839 bytes. [Torchvision's model notice](https://docs.pytorch.org/vision/stable/models.html) explains that dataset terms may also apply. The repository grants no rights to the weights.
* The older gantry reference build also used [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) and [Marigold Normals LCM](https://huggingface.co/prs-eth/marigold-normals-lcm-v0-1), both Apache-2.0. The optional still-image workflow uses SAM 2.1 alongside depth, object detection and visual labels. See the [model list](gaussian-splat-studio/references/workflow.md#setup). Interchange was independently checked with [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) 0.4.7, [PlayCanvas Splat Transform](https://github.com/playcanvas/splat-transform) 3.13.1 with PlayCanvas Engine 2.24.4, and [plyfile](https://pypi.org/project/plyfile/) 1.1.3. These checkers are separate from the runtime.
