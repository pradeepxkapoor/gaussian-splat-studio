# What the renderer solves

## One mark

Each mark has a learnable centre μ, three log standard deviations ℓ, a normalized quaternion q, a logit a and real spherical-harmonic coefficients. With R from q and B = R diag(exp ℓ), the world covariance is Σ = B Bᵀ. RGB starts as 0.5 plus the SH sum, clipped below at zero. The direction runs from camera to centre. Parallel projection has one shared direction. Degree 0 gives constant colour.

For camera rotation W and translation t, set (x,y,z) = W μ + t. Pinhole projection gives u = fx x/z + cx, v = fy y/z + cy. Its derivative is

```text
J = [ fx/z    0     −fx x/z² ]
    [  0     fy/z   −fy y/z² ]

L = J W B
C = L Lᵀ + blur I
```

A parallel camera drops the divisions and has zero last column in J. C is exact for an affine projection and a first-order approximation for a pinhole camera. `blur` is a variance in pixels squared. The CLI training default is 0.12. The Python renderer defaults to 0.30. Keep it fixed when scoring. Broad near-camera marks can violate the linear approximation. Split them, check scale or change the framing. Optional `compensate=True` rescales peak alpha by the square root of the unfiltered to filtered determinant ratio.

## Visibility and derivatives

[tiles.py](../scripts/tiles.py) assigns a conservative bound of each ellipse to 16 × 16 tiles. Each tile inherits a stable front-to-back order by centre depth. At pixel offset d from the projected centre, start with colour 0 and transmittance T = 1. For each splat in order compute

```text
opacity = sigmoid(a)
alpha   = min(0.99, opacity exp(−0.5 dᵀ C⁻¹ d))
colour += T alpha RGB
T      *= 1 − alpha
```

Skip alpha below 1/255. Stop when T < 0.0001. Add T times the background. The adjoint recomputes each prefix and subtracts its contribution from the remaining image. With remaining colour S including this mark, the derivative with respect to alpha is (T RGB − S)/(1 − alpha). The optimized kernel reduces tile-local gradients deterministically. PyTorch then differentiates projection, orientation, scale, colour and opacity. Sorting, cutoff decisions, clipping, sample selection and population changes are discrete. A pair of crossing large marks can pop. There is no exact ray integration, second-order gradient or differentiable camera calibration.

## Learning and evaluation

[fit.py](../scripts/fit.py) uses one training view per step and a field-wise Adam update. Optimize 0.8 mean absolute RGB error + 0.2 (1 − SSIM), plus weak directional-colour regularization. For longer runs use a short half-resolution warm-up. Start with low SH degree to favour geometry. The image prior also penalizes departure from the starting positions. This implementation uses mean 1 − SSIM directly, without dividing by two.

Accumulate projected position and colour gradient magnitudes across views. At up to seven events, split high-scoring broad marks along the longest axis, clone compact ones with a small offset, and prune weak or unseen marks. Low point counts and limited views need conservative growth. Set `--fixed` to isolate parameter fitting. Do this before claiming that more marks improved the model. A seed PLY with an existing rig must be rebound after changes to row order.

Compute PSNR, SSIM and optional LPIPS on the same untouched cameras, sizes and backgrounds. Report the average of the frame scores. Higher PSNR and SSIM and lower LPIPS indicate closer agreement. SSIM uses 11 × 11 Gaussian windows with σ = 1.5. LPIPS uses the SqueezeNet network with v0.1 calibration. Its optional first run may download weights. Never substitute a source-view score for held-out performance.

## Repeat the RGB experiment

Run from a clean directory. Replace `SKILL` with the installed skill directory. The planet generator uses analytic ray intersections and supplies no depths. The small test scene is independent of the Gaussian rasterizer.

```sh
python SKILL/scripts/studio.py dataset runs/train
python SKILL/scripts/studio.py train runs/train runs/planet --points 8500 --limit 28000 --steps 1120
python SKILL/scripts/studio.py dataset runs/test --split test
python SKILL/scripts/studio.py evaluate runs/test runs/planet/before.ply --out runs/initial
python SKILL/scripts/studio.py evaluate runs/test runs/planet --out runs/final
python SKILL/scripts/studio.py turntable runs/planet runs/planet.mp4 --arc 43 --seconds 4
python SKILL/scripts/studio.py verify runs/planet.mp4
```

The included study produced about 15.98 → 34.88 dB over seven test views at 240 × 240. Different numerical libraries and thread settings may alter the result. The training cameras cover only a front arc. Watch the hairline rings and inspect the low-angle silhouette. If rendering at another resolution, record it separately from the benchmark.

## When something looks wrong

| Observation | First test |
| --- | --- |
| Ghosts or a hollow shell | Project a known world point into three frames. Check Y direction, focal length, scaling and camera Z. |
| Many floaters | Narrow the stereo interval, remove inconsistent views and inspect the point initialization. |
| Flat source picture | Vary the camera while hiding the source. Check the inferred depth and avoid unsupported angles. |
| Broad streaks or excessive tile references | Inspect outlying radii and near clip. Reduce the seed radius, split large marks or crop the dataset. |
| Large errors despite low training loss | Check for data leakage, isolated views, exposure differences or view-dependent colour overfitting. |

For the underlying method, see [Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). This implementation has its own CPU kernels and optimization schedule.
