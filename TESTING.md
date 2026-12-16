# Installation and validation record

To reproduce the checks below, start with the [base install](README.md#install-and-render-a-first-loop) and run the commands from the repository root. The included [Sunseed image](docs/sunseed.png) exercises the still-image workflow without downloading vision models. For a first contribution, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Still-image workflow

The 54 Studio tests and five repair experiment tests passed on Windows x64 CPU with CPython 3.10, 3.11 and 3.12. The separate render and fit smoke test also passed on 3.11. A base installation can run the checks without model downloads. Supply an image with `--source` as shown to include the full encode, validate, reuse and corruption test.

```sh
python -B gaussian-splat-studio/scripts/studio.py check
python -B tests/studio_workflow.py --source docs/sunseed.png
python -B tests/prepared_tool.py
python -B tests/local_agent.py
python -B tests/loop_job.py
python -B tests/subject_matching.py
python -B tests/review_page.py
python -B tests/repair_tool.py
python -B tests/smoke.py --arch x64 --python 3.11
```

Use `--arch arm64` for native Apple Silicon. Use a writable current directory or set `GS_WORKDIR`. The motion suite covers task binding, English requests and exclusions, explicit timing, count and type limits, masks, projected motion and Jacobians, rotating coordinate systems, hidden-pixel isolation, layered motion and preservation of an earlier take when a revision requires review. The optional still should contain some visible contrast.

**Image selection.** Eleven Midjourney stills served as local test inputs, four for development and seven for comparison. The seven have been used in earlier work and for iterative testing. They are separate from repair training. They do not establish performance on unrelated artwork. Neither the test images nor per-picture answers are installed with the skill.

**Background repair.** A 16-input network with hidden layers of 24 and 12 units scores candidate donor samples. Training used 265,243 hidden RGB pixels from the four development images. For evaluation, six more artificial masks per comparison image covered 231,130 pixel samples. All hidden values were replaced by NaN before repair. Every pixel outside a mask had to stay exactly unchanged. The numbers below average the seven per-image measurements equally.

| Fill method | Mean absolute RGB error on a 0–255 scale ↓ | PSNR in dB ↑ |
| --- | ---: | ---: |
| Nearest visible pixel | 14.71 | 19.44 |
| Local mean | 13.43 | 20.75 |
| Learned donor weights | 12.00 | 21.42 |

The learned choice reduced error on each test image. This controlled test can check reconstruction because the covered pixels were known. A real occlusion can reveal an object that never appeared in the input.

**Reproducing the method.** The [public experiment](CONTRIBUTING.md#experiment-with-background-repair) uses 16 masks per training image, at most 4,200 samples per mask and 12 epochs of AdamW. The full run uses six masks per test image. It weighs images equally in the mean absolute error. Per-image PSNR is given in dB, with a JSON null for exact reconstruction. In a local Windows rerun with the original inputs, order and mask IDs, the tool recreated the bundled weights byte for byte and reproduced all seven sets of scores. Those private images are excluded. The included examples demonstrate the method on different data. Floating-point results can vary across machines.

**OpenCode comparison.** Two local Qwen2.5 Instruct models, 0.5B and 1.5B with Q4_K_M quantization, received the same seven requests. A manual selection from each numbered inventory supplied the reference plan. With the models choosing region IDs and actions directly, they matched 0 and 5 of the 17 reference actions respectively. Passing the original request to Studio matched all 17 for both models. For each model, all seven delegated MP4s matched the corresponding reference MP4 byte for byte at 512 pixels, 24 fps and four seconds. This compares planning against a reference in the same renderer. It does not measure aesthetic quality against independently created films. No hosted language model or OpenCode installation is needed to run Studio.

**OpenCode tool execution.** In a separate test, each model received only a request to run a prepared job, with the tool name and the empty argument object supplied automatically. Studio analyzed each original, with no saved answer. A job counted only if OpenCode made exactly one completed call and the saved movie matched its decoder receipt. Both models completed 7/7 jobs and matched all 17 actions. All 14 MP4s matched direct Studio invocation. Six per model matched the manually selected reference byte for byte. In the remaining scene a second search selected a slightly different boundary. A second set of phrasing produced the same 14 results. Before giving the explicit tool cue, the two models finished only 5 and 4 jobs respectively.

To score motion we subtract each static pose from frames at 12 phases with the camera locked. For each scene we compute twice the dot product of the two change arrays divided by their combined squared magnitudes, bounded between zero and one. The seven scenes have equal weight. Both models reached 98.2% mean motion similarity. A failed job scores zero. For new analyses an action match requires the right motion and at least 0.5 mask intersection over union, assigned one to one. This exercise uses repeated trials on a small, known set of illustrations.

**New timing and viewpoints.** On the seven comparison images we altered the crop, angle, size, file name and tone. Each model completed all seven requests with new timing, all 17 movements and the intended camera behavior. Four cameras were fixed and three moved. Each set contained 718 checked frames and no repeated neighbors. The two sets of MP4s matched exactly. These are additional variations of the known inputs.

**Finding a named subject.** A set of 87 requests was recorded before revising the selector. The development subset had eight present subjects and sixteen missing ones. The comparison subset had seven present and 56 absent. For the latter the previous selector found 6/7 present targets and paused for 19/56 missing ones. The revised selector found 7/7 and paused for 56/56. It also handled all 24 development requests. We inspected intermediate failures and changed the rules, so these are regression results. Prior image analysis was available to both versions. A fresh query began without the answers to other queries.

**Mixed requests and recovery.** Starting from a still, each small model made seven movies with newly worded subject requests. All 14 matched direct execution. With a second, absent subject in each request, all 14 tests kept the confirmed motions and asked about the missing subject. No partial movie was produced. The mixed requests reused the initial analysis without choices. A separate case tested the [interactive handoff](gaussian-splat-studio/references/workflow.md#answer-a-review). Choosing one region preserved the other two movements and the original timing and locked camera, then produced a checked 96-frame clip. The browser page was tested on desktop and phone layouts.

**Robustness.** The final development run matched all 29 requested actions on the 11 original stills. Automatic mode returned object animation for each of the 11 with no movement directions. All 22 movies decoded to 96 frames with zero repeated neighbors. The automatic choices had no aesthetic answer key. A separate planning test used four transformed versions of every input, with transformed reference masks and adjusted wording. It matched all requested actions on 42/44 jobs, including 28/28 on the comparison subset. One compressed input led to a different water mask. One slightly rotated input stopped for review. These tests probe changes to the same underlying artworks.

**What still needs inspection.** Review a motion sheet at full size. Verify that the right object moves, that contact points stay put and that inferred fill and moving edges are convincing. Watch a loop across the seam. Decoding every frame checks the file and timing. It cannot judge artistic intent.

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

For a model test, install `requirements-depth.txt` and use `python -B tests/smoke.py --download-depth`. The first run fetches about 99 MB. The default test uses an artificial depth ramp solely to exercise fitting and file handling. The workflow selects the real model for both Mac runners on a push. Its manual switch enables that path on all four platforms.

- **Workflow and video.** The workflow passed actionlint 1.7.12. Its two Python test commands ran locally with the workflow's thread limits on 3.11, including the model option. The [smoke test](tests/smoke.py) uses a path containing spaces and a non-ASCII character. It generated 13,526 splats, encoded 16 H.264 frames at 160 × 120 and 8 fps, decoded the whole orbit and ran six optimization steps. The raw phase endpoints matched. The decoded seam changed by 16.63 byte levels against an interior peak of 16.97. A separate interrupted encode kept the previous movie and receipt unchanged. Explicit FFmpeg selection, automatic wheel discovery and PATH fallback passed.
- **Dependency coverage.** Run `python -m pip install packaging==25.0` and `python -B tests/wheels.py` to repeat the [metadata check](tests/wheels.py). All 14 direct runtime and add-on pins had compatible, non-yanked wheels on the 12 platform and Python combinations, with matching Linux CPU wheels for PyTorch and Torchvision on all three Python versions. The check uses [PyPI](https://pypi.org/) release metadata and the [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/). It cannot validate dynamic loading on a different OS. I separately verified the SHA-256 digests of both Mac imageio-ffmpeg 0.6.0 wheels. Each contained an executable Mach-O FFmpeg 7.1 with the matching arm64 or x86_64 header and a libx264 build marker.
- **Depth and scoring.** PyTorch 2.9.1 with NumPy 2.2.6 ran the public SafeTensors model on all three Windows Python versions. A separate Windows environment used the Intel Mac versions of PyTorch (2.2.2) and NumPy (1.26.4), with Numba's workqueue threading backend. It passed the same renderer, video, fit and model checks. The maximum difference in a normalized 160 × 160 depth prediction was 0.00000158. The base and compatibility pairs both gave 0.01148 LPIPS on the seven held-out planet views. Depth inference passed with and without Torchvision. The initial download hit a certificate-chain error. The revised fetcher combines operating-system trust roots with the certifi bundle, keeps TLS validation enabled and checks pinned hashes before loading. No MPS performance or numerical equivalence measurement is claimed.
- **Isolation.** The Python 3.10 and 3.11 interpreters were [standalone builds](https://github.com/astral-sh/python-build-standalone/releases) verified against official release digests. Each test used a project-local virtual environment. The unusually deep checkout needed an installation harness to normalize long Windows paths while pip wrote wheel records. The render and test commands used the unmodified interpreters and the distributed scripts. Five local environments passed `pip check`. A Windows spawn test also confirmed that importing the starter in a child process does not start another build. There is no process pool or font dependency.

## Independent agent tests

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
