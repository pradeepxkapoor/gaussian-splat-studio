# Testing Gaussian Splat Studio

## Still-image workflow

Use an activated environment in the repository root. Run `python -B tools/selftest.py` for the full local CPU suite. It needs the [base environment](README.md#install-and-render-a-first-loop) and bundled demo. It uses temporary projects, including paths with spaces, without model downloads or credentials.

| Test | Coverage |
| --- | --- |
| `python gaussian-splat-studio/scripts/studio.py check` | Projection, gradients, PLY round-trip |
| `python start.py --current` | First-run command and checked demo |
| `python tests/studio_workflow.py --source docs/sunseed.png` | Analysis, plan, corrections, project reuse, export, invalid input and stale takes |
| `python tests/subject_matching.py` | Text and selection ambiguity, multiple parts, absent subjects |
| `python tests/review_page.py` | Review form and local answers |
| `python tests/repair_tool.py` | Training and evaluation separation, augmentation, legacy weights, overrides and cache invalidation |
| `python tests/direct_api.py` | Still-only projects, masks, optics, camera lock, repeatability, arbitrary source programs, decoded export and fast rendering |
| `python tests/motion_helpers.py` | Pendulum response, drag, flow, covariance, focus, shadows, reflections, selection and motion diagnostics |
| `python tests/smoke.py` | Build, render, fit and inspect a tiny example |
| `python tools/check_evidence.py` | Check the bundled model hash and recalculate the [reported numbers](BENCHMARKS.md) |

To include OpenCL parity on a compatible machine, install `requirements-gpu.txt`, inspect `python gaussian-splat-studio/scripts/studio.py devices` and set `GS_TEST_GPU=gpu:0` before running `tests/direct_api.py`. On PowerShell the assignment is `$env:GS_TEST_GPU = "gpu:0"`. The optional test fails if the selected GPU is unavailable. It compares perspective and orthographic output against the CPU path, including partly filled edge tiles.

The [release measurements](BENCHMARKS.md) describe the real-image checks separately. For a new shot, test more than one phase count and include protected parts. A periodic motion can alias at one sample rate. On a moving camera, compare contact points in world coordinates. The source-view motion mask and brightness ratios apply only to aligned views.

**What still needs inspection.** Review a motion sheet at full size. Verify that the right object moves, that contact points stay put and that inferred fill and moving edges are convincing. Watch a loop across the seam. Decoding every frame checks the file and timing. It cannot judge artistic intent.

## v6 release checks

The packaged checkout passed all ten stages on Windows x64 with Python 3.10.22, 3.11.18 and 3.12.14. The 3.11 run included OpenCL parity. The six unit suites ran 68 tests per interpreter. Additional stages checked the camera math, the launcher, the recorded measurements and a complete small fit and export. An extra regression test in the unit suites exports to a path longer than 300 characters and reopens the cached movie. Another verifies that changing only Git line endings preserves the engine identifier.

We also extracted only the skill folder and used its `new` command to generate a Python starter. It built 14,317 Gaussians. We directed the resulting rig with the Afterglow example, decoded a 24-frame, 288-pixel movie and previewed a second project from an archive. This used an existing Python environment.

The image and animation comparisons use the [protocol and limitations](BENCHMARKS.md) described separately. Native Linux and macOS runs are still unverified.

To check package availability, install `packaging==25.0` and run [the metadata test](tests/wheels.py) with `python -B tests/wheels.py`. It checks [PyPI](https://pypi.org/) and the [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/). We found matching wheels for 15 direct dependencies across all 12 combinations in the platform table, including the optional PyOpenCL binding. Hardware and driver support need a separate check with `studio.py devices`.

## Earlier renderer and portability checks

The following record covers prior training, renderer and agent tests on Windows x64. Those checks used CPU. Local installation and model downloads need network access unless staged offline.

## Portability

| Runtime | What ran here | What remains |
| --- | --- | --- |
| Windows x64 | CPython 3.10.22, 3.11.18 and 3.12.14. Projection, gradients, PLY, orbit, video decode and a fitted image all passed. | Hosted job on `windows-latest` |
| macOS arm64 | Wheel tags and native FFmpeg bundle inspected | Native execution on `macos-latest` |
| macOS Intel | Wheel tags and native FFmpeg bundle inspected. The older package versions also ran on Windows. | Native execution on `macos-15-intel` |
| Ubuntu x64 | Wheel tags and the official CPU-only PyTorch index checked | Native execution on `ubuntu-latest` |

These are local results. The runner labels describe possible follow-up checks. No hosted CI results are claimed.

### Reproduce the platform checks

From an activated environment at the repository root, run `python -B tools/selftest.py` for all local checks or use the commands below for a smaller set.

```sh
python -m pip check
python -B gaussian-splat-studio/scripts/studio.py check
python -B tests/smoke.py
```

For a model test, install `requirements-depth.txt` and use `python -B tests/smoke.py --download-depth`. The first run fetches about 99 MB. The default test uses an artificial depth ramp solely to exercise fitting and file handling.

- **Video.** The commands above ran locally with Python 3.11, including the model option. The [smoke test](tests/smoke.py) uses a path containing spaces and a non-ASCII character. It generated 13,526 splats, encoded 16 H.264 frames at 160 × 120 and 8 fps, decoded the whole orbit and ran six optimization steps. The raw phase endpoints matched. The decoded seam changed by 16.63 byte levels against an interior peak of 16.97. A separate interrupted encode kept the previous movie and receipt unchanged. Explicit FFmpeg selection, automatic wheel discovery and PATH fallback passed.
- **Earlier dependency checks.** I verified the SHA-256 digests of both Mac imageio-ffmpeg 0.6.0 wheels. Each contained an executable Mach-O FFmpeg 7.1 with the matching arm64 or x86_64 header and a libx264 build marker.
- **Depth and scoring.** PyTorch 2.9.1 with NumPy 2.2.6 ran the public SafeTensors model on all three Windows Python versions. A separate Windows environment used the Intel Mac versions of PyTorch (2.2.2) and NumPy (1.26.4), with Numba's workqueue threading backend. It passed the same renderer, video, fit and model checks. The maximum difference in a normalized 160 × 160 depth prediction was 0.00000158. The base and compatibility pairs both gave 0.01148 LPIPS on the seven held-out planet views. Depth inference passed with and without Torchvision. The initial download hit a certificate-chain error. The revised fetcher combines operating-system trust roots with the certifi bundle, keeps TLS validation enabled and checks pinned hashes before loading. No MPS performance or numerical equivalence measurement is claimed.
- **Isolation.** The Python 3.10 and 3.11 interpreters were [standalone builds](https://github.com/astral-sh/python-build-standalone/releases) verified against official release digests. Each test used a project-local virtual environment. The unusually deep checkout needed an installation harness to normalize long Windows paths while pip wrote wheel records. The render and test commands used the unmodified interpreters and the distributed scripts. Five local environments passed `pip check`. A Windows spawn test also confirmed that importing the starter in a child process does not start another build. There is no process pool or font dependency.

## Earlier procedural agent tests

![Two independent builds from clean project folders](docs/agent.png)

In the first two trials I installed just the skill directory under `.agents/skills` in two new temporary projects. Each task began in a separate empty working folder. Each ran in a **fresh Codex agent session with history inheritance disabled**, with the location of the installed skill, a prepared Python environment and the same creative task. The prompt asked for an original small object made procedurally and a verified four-second, 1280 × 720 turntable. The second test also requested the new starter command. The agents were free to choose what to build.

The test harness set the working directory, launched the project's Python interpreter, monitored resources and captured logs. The interpreter had the base dependencies installed from verified local PyPI wheels. The study source, learner checkpoints and host application's Python paths were absent from the child import path. This tested explicit skill invocation. Automatic discovery by every possible agent and a clean Linux or macOS install remain untested.

| Result | First installation | Revised installation |
| --- | --- | --- |
| Original object | Bathyscaphe No. 3 | Enamel desk fan |
| Motion | Bobbing hull, rotating propeller and swivelling periscope | Two rotor turns during one camera orbit |
| Gaussian count | 169,721 | 148,790 |
| Format | 1280 × 720 H.264 | 1280 × 720 H.264 |
| Frames | 96 at 24 fps | 96 at 24 fps |
| Duration | 4.00 s | 4.00 s |
| Mean absolute change across the join | 7.336 | 6.574 |
| Largest internal change | 7.622 | 7.299 |
| Phase 0 matches phase 1 | Yes | Yes |
| Standard PLY reader | Passed | Passed |

Both agents checked the seam and multiple angles. The first model had at least 28 pixels of clearance. The second had at least 44 pixels above and 45 below, and no identical adjacent frames. Change values are mean absolute differences across decoded RGB channels on a 0–255 scale. These are procedural models with baked shading. The desk fan's vents are painted details. The two test movies and checkpoints stay outside this distribution.

### What tripped us up

The original test environment had a very long Windows directory name. The setup required an extended-path installation retry. The base environment then loaded every required package. Put the virtual environment in a short directory when possible. A long path could also prevent Windows launching the binary bundled by imageio-ffmpeg. On Windows the runtime can copy that installed binary to a short temporary file in the working directory for the lifetime of the process.

The first agent had to repair a custom import path by hand. I added `studio.py new` to generate a starter with a relative library path and Windows long-path handling. I reinstalled the revised skill in a new directory. The second agent ran `check`, `new`, build, still rendering, `turntable` and `verify` successfully on the first attempt. An optional standalone inspection helper that omitted the preamble still failed to import NumPy. Keeping the starter's path setup and calling `runtime.configure()` before importing NumPy fixed that helper. The released skill was unchanged during this retest.

### Fresh session with the portable release

A third independent session started with an empty job folder, a copy of only the 23 skill files and Windows Python 3.11.18. It ran `check` and `new`, created its own yellow survey submarine, then built, inspected, rendered and verified the result without editing the starter's import paths. Three joints animate a rocking hull, propeller and swivelling periscope. The build used 85,450 Gaussians. Its four-second H.264 turntable decoded to 96 frames at 1280 × 720 and 24 fps. The smallest clearance was 50 pixels. The decoded wrap change was 5.332 against a median of 5.397 and peak of 6.190.

The agent found the surface colour callback signature only in the source. I added a [working example](gaussian-splat-studio/references/motion.md#surface-colours) and checked it. I also clarified how to install the optional CPU build of Torchvision on Linux. Only documentation changed in the skill after the session. A repeat installation rebuilt the identical PLY, camera, rig, PNG and MP4 from the agent's script. The test project and film are kept outside this public package.

## Reproduce the checks

With the dependencies installed, run these from the repository root.

```sh
python gaussian-splat-studio/scripts/studio.py check
python gaussian-splat-studio/scripts/studio.py new my_scene.py
python my_scene.py runs/beacon
python gaussian-splat-studio/scripts/studio.py inspect runs/beacon
python gaussian-splat-studio/scripts/studio.py turntable runs/beacon runs/beacon/test.mp4 --full --seconds 4 --width 1280 --height 720 --fps 24
python gaussian-splat-studio/scripts/studio.py verify runs/beacon/test.mp4
```

* **Math.** An independent numerical Jacobian of pinhole projection and an analytic Gaussian gave a maximum pixel discrepancy of 2.74 × 10⁻¹² or less with a tight cutoff in double precision. A two-layer visibility test with reversed input order agreed within 1.94 × 10⁻⁸. The largest error over 69 central differences covering all five parameter groups was below 2.16 × 10⁻⁹. These tests avoid visibility discontinuities.
* **Motion.** The Sunseed example has 198,723 splats at density 88. I baked phase 0.321 into a new PLY. Its reloaded 720p frame differed from the rigged render by at most one byte level, with mean error 0.00000181. Both centres and covariance factors closed exactly. An independent affine shear and SVD snapshot agreed within 2.24 × 10⁻⁸ on covariance.
* **Interchange.** GaussianSplats3D 0.4.7 parsed 19 study files with 7,200,598 finite marks. I also tested the two agent builds. A separate reader/writer shuffled the property order and the imported benchmark rendered identically. Four 960-mark fixtures round-tripped through the skill at SH degrees 0–3, with at most 2.39 × 10⁻⁷ render error. The first external parser drops degree 3 to 2. PlayCanvas Splat Transform 3.13.1 with PlayCanvas 2.24.4 preserved all tested SH coefficients, including degree 3. It changed raw opacity logits slightly in the fitted fields. Differences after converting logits to opacity were below 4 × 10⁻⁸.
* **One image.** Tested the basic installation with an aligned near-bright map and separately ran the optional local depth model. A fitted prior and its side views rendered correctly. A 23° stress angle visibly smeared unseen regions. The single observed image cannot validate geometry behind it.
* **Movie.** The distributed [Sunseed demo](docs/sunseed.mp4) decoded to 96 unique 720p frames. Its wrap change was 6.43 against an interior peak of 8.25. The included encoder also checks the analytical endpoint before writing the first frame.

## Reproduce the independent RGB fit

Follow the [planet experiment](gaussian-splat-studio/references/method.md#repeat-the-rgb-experiment). The generated test images were held back until training finished. The clean package reproduced the two study PLYs byte for byte in a second run on the same machine. The optional LPIPS command reproduced the test mean of 0.01148. The released renderer also reproduced the larger held-out scores of 32.2864 dB and 33.9153 dB. These hashes identify the local reference run. Floating-point libraries, compiler versions and threading may change them on other machines.

| Planet file | SHA-256 |
| --- | --- |
| `before.ply` | `7960830c2f66c11bdf594f646eabc323664d395393921cbc9a94ff57dfc77cad` |
| `after.ply` | `1c7a6b4cacd0ca94ecddb2827f1aca03adaf2cf5f69d8b6b899b71427da770da` |
