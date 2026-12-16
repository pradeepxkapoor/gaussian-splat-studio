# Contributing to Gaussian Splat Studio

Help improve splat reconstruction, editable animation and measurement across new scenes. A useful first contribution can be a reproducible failure, a test, a documentation fix or a change to the renderer.

## Get a first result

1. Follow the [base installation and flower example](README.md#install-and-render-a-first-loop). Run from the repository root. The example should produce a 24-frame orbit in `runs/flower/loop.mp4`.
2. With the environment active, run these checks. They run on CPU with the base dependencies.

```sh
python -B tests/subject_matching.py
python -B tests/studio_workflow.py --source docs/sunseed.png
```

The first uses made-up object descriptions. The second takes an included still through export, asks for a decision on an uncertain subject and checks that an altered project is detected. See [all checks](TESTING.md#still-image-workflow) for the other suites.

## Pick a first task

| Try this | What would help |
| --- | --- |
| Run the example on macOS or Linux | Report OS, CPU architecture, Python version, the first failing command if any, and the decoded frame count. |
| Describe a scene with two similar objects | Add a small case to [subject matching](tests/subject_matching.py). Check that the right object moves and that a missing one triggers review. |
| Animate thin parts against a patterned background | With a synthetic scene or an image you can share, compare edges at rest and at maximum travel. Check for stretching, holes and changes outside the mask. |
| Write a new motion program | Test the [frame API](gaussian-splat-studio/references/direct.md) on an unrelated scene. Check attachment, visibility and repeatability at arbitrary times. |
| Try an OpenCL GPU | Run [the parity tests](TESTING.md#still-image-workflow) and report the driver, thread count, image size, timings and discrepancies. |

The [existing image comparisons](TESTING.md#still-image-workflow) used a small set of familiar illustrations. New scenes are especially valuable. Write down what should happen **before** looking at the result. Report the failures too. A file that decodes correctly may still move the wrong thing.

## Experiment with background repair

When a part moves, what color should appear behind it? The [repair experiment](tools/repair_study.py) hides known pixels, fills them using only visible colors, then checks its guesses against the withheld pixels. Start with the bundled example.

```sh
python -B tools/repair_study.py --test docs/sunseed.png
```

Look at `mean_mae`. A lower number means smaller color errors on a 0–255 scale. Compare `bundled` with the nearest visible pixel and a local mean. The tool also checks that every visible pixel stays unchanged. This controlled experiment cannot tell us what was truly behind a moving object.

To check that training works, use two different included images. This short run uses one mask per image and a single epoch.

```sh
python -B tools/repair_study.py --quick --train docs/sunseed.png --test docs/rgb-only.png --out runs/repair-demo
```

For a real experiment, use a few unrelated training and test scenes of your own. Replace the example filenames below and choose a fresh output directory.

```sh
python -B tools/repair_study.py --train jobs/a.png jobs/b.png --test jobs/c.png jobs/d.png --out runs/repair-01
```

- The base CPU install is enough. Training uses temporary memory-mapped files that can occupy several gigabytes. Start small. Input images are resized to fit 448 × 448 and need a short side of at least 64 pixels after resizing.
- The tool writes `candidate.npz` and `scores.json` in a new directory. It never installs the candidate. The score file lists mask IDs and measurements without image paths. Keep a private record of the image order.
- Avoid near-duplicates, crops and other versions of the same scene across the two sets. Identical resized RGB pixels are rejected. To keep masks fixed across reordered runs, pass `--mask-ids` followed by one unique nonnegative integer for each training image and then each test image.
- Compare the candidate and the bundled weights on the same held-back images. Include per-image results and failures. A lower mean can hide a regression on one scene. See [the v6 measurements](BENCHMARKS.md) for the training settings and the limits of the comparison.

### Train and use a candidate

For more variety, `--augment 2` makes two deterministic crops per training image. `--textures 4` adds four seeded procedural materials. Keep an independent test set apart until the model choice is final. To compare two existing checkpoints, omit training and run the same masks for both.

```sh
python tools/repair_study.py --test fresh/a.png fresh/b.png --reference gaussian-splat-studio/scripts/repair.npz --compare runs/repair-01/candidate.npz --mask-ids 101 102
```

To try custom weights on a project, point `GS_REPAIR_MODEL` at your trusted `candidate.npz`, then create a new take. Use `export GS_REPAIR_MODEL="$PWD/runs/repair-01/candidate.npz"` on bash or `$env:GS_REPAIR_MODEL = (Resolve-Path runs/repair-01/candidate.npz).Path` on PowerShell. Clear the variable to return to the installed model. A changed weight digest invalidates the take cache. Keep your checkpoint and score file for replay.

## Find the code

The command starts at [studio.py](gaussian-splat-studio/scripts/studio.py). These files live in [the scripts directory](gaussian-splat-studio/scripts).

| Area | Files |
| --- | --- |
| Job folders, timing, requests and review | `jobs.py`, `briefing.py`, `planning.py`, `revisions.py` |
| Finding parts and checking evidence | `regions.py`, `subjects.py`, `recover.py`, `isolation.py` |
| Moving parts and filling exposed pixels | `kinetics.py`, `motion.py`, `repair.py` |
| Rendering and fitting | `splats.py`, `tiles.py`, `fit.py`, `raster.py`, `accelerator.py` |
| Custom motion and inspection | `direction.py`, `shot.py`, `dynamics.py`, `optics.py`, `quality.py` |
| Putting the steps together | `workflow.py`, [review adapter](gaussian-splat-studio/adapters/review.py) |

## Propose a change

- Keep each change focused. Explain how to reproduce the old behavior, what changed and which checks you ran. A small failing test is ideal.
- Generalize from the failure. Avoid rules tied to filenames, image identities, fixed coordinates or answers for a particular scene. Check a second scene or a transformed version and a case where the intended subject is absent.
- For visual changes, compare the same camera and timing. Inspect the seam, moving edges and contact points. Report speed separately from visual quality.
- Keep private work outside the checkout or under `jobs/` and `runs/`. Git ignores common outputs, but custom folders and tracked files still need review. Inspect `git diff --cached` before submitting. Never post credentials, private paths, personal artwork, raw project folders, generated review pages or third-party weights. Prefer a minimal reproduction using Sunseed or generated shapes.
