# Gaussian Splat Studio

An Agent Skill for building, training and animating **3D Gaussian splats on CPU**. Start from one image, calibrated views or code. Keep the editable Gaussian PLY, the camera, and a separate rig for animated work.

By **[pradeepxkapoor](https://github.com/pradeepxkapoor)** · Built with **Codex (GPT-6.3 Astra)** · [MIT](LICENSE)

**Supported platforms** · [Python 3.11 CI matrix](.github/workflows/selftest.yml) · macOS Apple Silicon (arm64), macOS Intel (x64), Windows x64 and Ubuntu Linux x64.

**Verification at handoff** · Windows passed locally. Check the Actions tab for hosted Mac, Linux and Windows results after the first push. [See exactly what was tested](TESTING.md).

[![Sunseed, an animated copper and jade flower with a small orbiting light](docs/sunseed.png)](docs/sunseed.mp4)

[Watch Sunseed, 4 seconds at 720p](docs/sunseed.mp4) · [Read the skill](gaussian-splat-studio/SKILL.md) · [Reproduce the measured test](gaussian-splat-studio/references/method.md#repeat-the-rgb-experiment) · [Testing record](TESTING.md)

## Choose a starting point

| You have | What you can make | What you need to know |
| --- | --- | --- |
| One image | A shallow, fitted scene for gentle parallax | Depth scale and hidden edges are guesses. Supply a depth map or opt in to the public depth model. |
| Several calibrated views | A learned field that can be tested at new camera angles | Supply poses, intrinsics and a Z search interval, sparse depth or a seed PLY. |
| An idea in code | A complete object with moving joints and a turntable | Sample surfaces from every side. Bind marks to hinges or blend their influences. |
| A Gaussian PLY | A still, a camera arc or an animated snapshot | Provide a camera. A static PLY needs a separate rig for articulation. |

The renderer projects an oriented 3D ellipsoid into each camera, sorts by depth and blends its footprint. The training path differentiates image error with respect to position, log scale, quaternion, opacity and spherical harmonics. It splits, clones and removes Gaussians during fitting. Procedural work can use the same renderer without training.

## Install and render a first loop

Run from the repository root. Use **64-bit CPython 3.11** for the CI configuration. The binary dependency pins also cover 3.10 and 3.12. On an Apple Silicon Mac, select native arm64 Python. An Intel interpreter under Rosetta selects the Intel packages. On Windows, keep the checkout and virtual environment paths short.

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

### What CI checks

[The workflow](.github/workflows/selftest.yml) checks the interpreter architecture, projection, gradients and PLY. Each runner renders, encodes and decodes a two-second orbit and trains a tiny image fit. Pushes run the public depth model on both Mac jobs. Pull requests use a local depth map. Under **Actions → Studio self-test → Run workflow**, the depth option controls that download on all four runners. No repository secrets are required.

The Intel job uses `macos-15-intel`, [GitHub's replacement for the retired `macos-13` runner](https://github.blog/changelog/2025-09-19-github-actions-macos-13-runner-image-is-closing-down/). [Runner architectures](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) and [local checks](TESTING.md#portability)

### Install as an agent skill

Start in the checkout and copy the entire `gaussian-splat-studio` directory. For a project elsewhere, replace `.agents/skills` below with its destination. If a copy already exists, update it deliberately to avoid nesting the folders.

| Destination | bash / zsh | PowerShell |
| --- | --- | --- |
| [Codex project](https://developers.openai.com/codex/skills/) | `mkdir -p .agents/skills && cp -R gaussian-splat-studio .agents/skills/` | `New-Item -ItemType Directory -Force -Path .agents/skills` then `Copy-Item -Recurse -LiteralPath gaussian-splat-studio -Destination .agents/skills` |
| All your Codex projects | Use `"$HOME/.agents/skills"` as the destination | Use `"$HOME/.agents/skills"` as the destination |
| Other agents | Copy into the agent's own skills directory, or point it to `gaussian-splat-studio/SKILL.md` | Use the same folder and entry file |

Open a fresh session in the target project. Select `$gaussian-splat-studio` or describe the task. Tell the agent which interpreter to run and where to save the output. A folder-only installation includes `scripts/requirements.txt`, `scripts/depth.txt` and `scripts/metrics.txt`. The repository wrappers point to those same files.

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
- Export supports binary little-endian float INRIA 3DGS PLY through SH degree 3. GaussianSplats3D 0.4.7 imported only through degree 2 in our check. PlayCanvas Splat Transform preserved all four bands. Rig metadata, shaders and animation live separately. No checkpoints or executable binaries are bundled.

## Dependencies and credits

[MIT](LICENSE) covers this repository's original work. It contains no third-party rasterizer source, model weights or Midjourney source images. The original study drew inspiration from Eddie Lee's public splat animation studies. See [the 3DGS paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) for the research method.

* The runtime uses PyTorch, NumPy, SciPy, Pillow, Numba, llvmlite and imageio-ffmpeg. The video command looks for FFmpeg with libx264 in the installed package and on `PATH`. Set `IMAGEIO_FFMPEG_EXE` to select an executable explicitly. The encoder has its own [licensing terms](https://ffmpeg.org/legal.html).
* Optional depth inference uses `python -m pip install --only-binary=:all: -r requirements-depth.txt` and `--depth download`. [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) is Apache-2.0. The 99,173,660-byte SafeTensors file and two configuration files are verified against [pinned SHA-256 digests](gaussian-splat-studio/scripts/depth_model.py). The download uses verified HTTPS without a token. It caches under `HF_HOME` if set, otherwise under the project cache. Use `--depth near.png` with the base install or supply a local model directory for offline work. The [depth add-on](gaussian-splat-studio/scripts/depth.txt) uses Pillow for preprocessing.
* Optional `evaluate --lpips` uses Torchvision. On Linux x64 first select the matching [CPU build](https://download.pytorch.org/whl/cpu/torchvision/) with `python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.24.1+cpu`. On every platform complete the install with `python -m pip install --only-binary=:all: -r requirements-metrics.txt`. [LPIPS](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) v0.1 calibration in package 0.1.4 is BSD-2-Clause. The [SqueezeNet project](https://github.com/forresti/SqueezeNet/blob/master/LICENSE) uses a two-clause BSD licence. Torchvision's [ImageNet-trained feature weights](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth) are 4,958,839 bytes. [Torchvision's model notice](https://docs.pytorch.org/vision/stable/models.html) explains that dataset terms may also apply. The repository grants no rights to the weights.
* The older gantry reference build also used [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) and [Marigold Normals LCM](https://huggingface.co/prs-eth/marigold-normals-lcm-v0-1), both Apache-2.0. This skill does not require either. Interchange was independently checked with [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) 0.4.7, [PlayCanvas Splat Transform](https://github.com/playcanvas/splat-transform) 3.13.1 with PlayCanvas Engine 2.24.4, and [plyfile](https://pypi.org/project/plyfile/) 1.1.3. These checkers are separate from the runtime.
