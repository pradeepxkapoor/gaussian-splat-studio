# Gaussian Splat Studio v6 · release measurements

**24 input images, 24 automatic takes and 48 directed takes.** Every exported movie decoded to 90 frames at 30 fps. We checked the full 6,480 frames for timing and adjacent repeats, then used sampled frames, change maps and detail crops to review the motion. Several choices still needed human judgment.

[Recalculate the numbers](tools/check_evidence.py) · [Shot records](docs/evidence/shots.json) · [Repair scores](docs/evidence/repair.json) · [Frame timings](docs/evidence/speed.json)

## What we tested

The images were 24 distinct Midjourney outputs in six groups of four. They include twelve miniatures and twelve other subjects. We used the original image files, the four pinned local vision models and the bundled repair weights. The long edge was 512 pixels for rendering and 768 for analysis. All movies used a locked camera, a three-second loop and one temporal sample. The test machine ran Windows x64, Python 3.11 and four CPU workers with optional OpenCL compositing.

1. **Reconstruction.** We ran `splat` to build an editable scene for each original. These still-only scenes contained 197,632–262,144 Gaussians and averaged **39.73 dB PSNR and 0.9923 SSIM** against the source at render resolution. Color calibration sees this view. This is a reconstruction check with no evidence about hidden geometry or novel views.
2. **Shared input for motion.** We used `create` with a short subject request, producing a layered action take and the automatic movie for each image. An action take can contain extra material for hidden regions or geometry. Repeating the build from the originals produced the same 24 PLY hashes on this machine. Each action take became the common starting point for both directors.
3. **Creative direction.** Codex and Claude Opus 5.5 each supplied one custom Python program per subject group. Each of the 12 selected programs ran unchanged on its four variations. The same local `direct` API rendered both sets. The code could replace the moving geometry and make new selections. The outputs can have different Gaussian counts.
4. **Verification.** We checked raw phases, full movie decodes and the loop join. All 72 files were distinct. No adjacent decoded frames were identical. The reported hashes identify the input, original PLYs, selected programs and movies. We repeated the pipeline from the 24 input files using a clean copy of the packaged code and the same selected motion programs. All 48 PLY files and all 72 final MP4s matched the first run byte for byte on this machine. This checks replay with fixed code. Asking an agent for new code can produce a different result.

Codex worked in the local workspace and could adapt earlier motion experiments. Claude Code reported `claude-opus-5-5`. It received the skill, frame API, contact sheets, selected masks and measurements and returned code without executing tools. We reviewed that code before running it locally. Selected takes went through visual feedback. There were eight Codex program versions and ten Opus versions, including the revisions. The shot record lists the attempts and the version used. Both directors had seen the artwork when writing motion. Only the **background repair** experiment below used these images as a held-out set.

The setup tests a shared scene format and two different ways of directing it. It cannot establish a model ranking, equal animation quality, a first-try success rate or a token-saving percentage. The source artwork, generated media, external service transcripts and private paths are excluded from the repository.

## What needed attention

| Group | Observation |
| --- | --- |
| Ferris wheels | An automatic take mainly spun the hub. Others carried support geometry with the rim. Both directors rebuilt substantial parts of the ride. The rebuilt cabins, lights and supports differ from the artwork. One Opus version still loses highlights. |
| Locomotives | Both programs produced rising steam. The density, speed and amount of the original plume left visible differ. |
| Waterfalls | The automatic take concentrated on the stream. Both custom takes add impact motion. One revision restored a dark gap between streams. Fine spray can extend beyond the visible pool. |
| Cars | All three approaches isolated the wheels well in these side views. The tests say little about occluded or strongly foreshortened wheels. |
| Jellyfish | Automatic selections sometimes missed the tendrils or part of a second animal. The directed motion reaches farther into translucent edges. Some fine background texture can move too. |
| Ink prints | Three automatic masks picked the disc or cup. Both programs located the ink stroke independently. The wrong mask still triggered a warning on one image even though the ink moved. |

Warnings appeared on nine automatic, one Codex and two Opus movies. Their purpose is to direct visual inspection. A clean diagnostic alone can miss a wrong subject.

## What the trained repair model improves

The repair model scores donor colors around a newly exposed region. It learns how to combine available evidence. It sees no filename, picture identifier or scene-specific lookup. The v6 multilayer perceptron has 32 input features and hidden widths 40 and 20, for **2,161 trainable parameters**. The previous checkpoint had 721.

- Training used four earlier images and four original renders, two seeded crops per image and four procedural materials. That makes 28 training inputs from eight source pictures and four materials. Training sampled 1,847,744 hidden pixel positions over 12 epochs. Repeating the training on the same machine reproduced the bundled checkpoint byte for byte.
- Seven separate development pictures guided selection. We froze the checkpoint before evaluating on the 24 recent images. No repair tuning used those images. Variations within a group are correlated, so the effective diversity is smaller than 24 independent subjects.
- For evaluation we downsampled each input to fit 448 × 448 and hid six synthetic masks per image. The tool replaced hidden values with NaNs before scoring and verified every visible pixel stayed unchanged. The same 816,958 masked pixel samples were used for every method. Mean absolute RGB error uses a 0–255 scale. Each image has equal weight in the reported average.

| Subject | v5 MAE | v6 MAE | Images improved |
| --- | ---: | ---: | ---: |
| Wheels | 8.451 | 8.158 | 4 / 4 |
| Trains | 9.640 | 9.263 | 4 / 4 |
| Waterfalls | 8.229 | 7.991 | 3 / 4 |
| Cars | 9.818 | 7.579 | 4 / 4 |
| Jellyfish | 10.649 | 9.922 | 4 / 4 |
| Prints | 8.691 | 5.782 | 4 / 4 |
| **All images** | **9.246** | **8.116** | **23 / 24** |

Average error fell **12.2%** relative to v5. The nearest visible pixel scored 10.966 and the local mean scored 10.649. Most of the gain came from cars and prints. One waterfall regressed by 0.035. Synthetic holes give us a known answer. The actual background behind an object in a photograph is unknown. This percentage does not measure animation quality or a model’s intelligence.

The earlier weights are in [the v5 snapshot](https://github.com/pradeepxkapoor/gaussian-splat-studio/blob/f503163efd46994e352b10bbf39b9e770b5bb09e/gaussian-splat-studio/scripts/repair.npz). Use `--reference` and `--compare` in [the repair study](CONTRIBUTING.md#experiment-with-background-repair) with your own held-out pictures. You can train a candidate separately without overwriting installed weights.

## Forward rendering

We timed the first image from each group at phase 0.41 using the same prepared pose and diffuse colors. Each backend ran one warm-up and nine timed renders per resolution. The order rotated. The table shows the median of six per-scene medians in milliseconds. The OpenCL device reported `gfx1201 / 3686.0 (PAL,LC)`.

| Long edge | Fitting renderer, gradients off | Fast CPU | Fast CPU with OpenCL compositing |
| --- | ---: | ---: | ---: |
| 512 px | 72.76 ms | 46.55 ms | 22.80 ms |
| 1,440 px | 157.97 ms | 135.35 ms | 29.50 ms |

On this machine, the 1,440-pixel median was **4.6× faster** with GPU compositing than with the fast CPU path. Maximum absolute CPU/GPU difference across these 12 comparisons was below 0.001 on a 0–255 scale. Transfers, sorting, projection and compositing are timed. Model loading, inference, motion code, encoding and verification are excluded. Fitting and spherical harmonics use the original CPU renderer. Other hardware and workloads may behave differently.

## Repeat locally

With the [base environment](README.md#install-and-render-a-first-loop) active, check the arithmetic or generate a CPU timing report on your own project.

```sh
python tools/check_evidence.py
python tools/benchmark.py RUN --sizes 512 1440 --repeats 9
```

Add `--device gpu:0` for a compatible OpenCL device. Supply additional project folders before `--sizes` to include multiple scenes. The checker validates the stored measurements and the installed weight digest. Reproducing the specific images or movies would require the private inputs and programs. See [testing](TESTING.md) for the standalone CPU and optional GPU checks.
