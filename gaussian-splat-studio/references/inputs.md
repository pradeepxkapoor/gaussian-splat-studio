# Inputs, coordinates and output files

## Calibrated views

Put `cameras.json` inside the dataset. Keep all paths relative to that file, within the dataset. Here is one row of a multi-view file. Real captures need more than one viewpoint.

```json
{
  "background": [0.04, 0.08, 0.12],
  "depth_range": [2.0, 6.0],
  "frames": [
    {
      "file": "table-01.png",
      "split": "train",
      "width": 640, "height": 480,
      "fx": 530.0, "fy": 530.0, "cx": 320.0, "cy": 240.0,
      "projection": "perspective",
      "world_to_camera": [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 4],
        [0, 0, 0, 1]
      ]
    }
  ]
}
```

* World coordinates are right-handed. Matrices above are **rows**. Multiply a homogeneous world column by the matrix. Camera X points right, Y down, positive Z forward. Pixel (0,0) has centre (0.5,0.5). This camera is at world (0,0,4) looking toward the origin.
* For an OpenGL camera-to-world pose `C`, convert with `diag(1,-1,-1,1) @ inverse(C)`. A flat three.js matrix array is column-major. Reshape it and transpose before this calculation. Verify known 3D points reproject into every image. If integer coordinates in the source calibration denote pixel centres, add 0.5 to both principal coordinates.
* Perspective focal lengths are in pixels. Orthographic `fx` and `fy` are pixels per world unit. Use `"projection": "orthographic"`. Correct lens distortion and provide the camera parameters of the corrected image. Preserve image dimensions, crop offsets, coordinate scale and exposure.
* The optional `depth` key is a file name for an H × W NumPy float array of **forward camera Z** in the same units as translation. Zero means missing. Convert a Euclidean range by dividing by the length of the unnormalized camera ray [x,y,1]. Never mix relative depth maps with calibrated Z.
* The optional `weight` key gives a grayscale image. White means fully trusted. Black masks pixels out of the loss, including any SSIM window that touches them. Keep a meaningful number of unmasked pixels. Foreground silhouettes against a known background should retain the negative evidence just beyond the outline. RGBA is composited onto the dataset background. An alpha channel by itself is not a loss mask.
* Specify `split` as `train`, `validation` or `test`. Default is train. Reserve test views **before** initialization. Keep nearby burst duplicates together. The trainer reads training and optional validation rows. Validation never updates parameters. For a stronger blind test put all test rows in a separate dataset and expose it only after locking weights.
* Supply depths on some training rows, a Gaussian `--seed-ply` in the right world frame, or a positive `depth_range` common to the calibrated views. Without measured depth, the coarse matcher checks patches over 64 hypothesized depths. It uses up to 12 reference cameras at a maximum side length of 192 pixels. The nearest cameras should overlap but have a useful baseline. A narrow, correct search range helps. The package does not estimate camera poses.

## One image

Pass an aligned grayscale near-bright depth image, a finite H × W `.npy` array with larger values closer to camera, a local Depth Anything V2 Small model folder, or explicitly request `--depth download` for the pinned public model. The model requires the optional depth packages. It loads SafeTensors with remote code disabled. The supplied image is converted to RGB. For transparent inputs, composite onto the intended background first.

One pose is assumed. The front camera looks at the origin from (0,0,3). Its guessed focal length is 1.5 times the longer image side. Depth is clipped to the 1st–99th percentiles then mapped to a slab of thickness `--relief` (0.72 by default). Reduce relief if a straight surface stretches. More relief exaggerates parallax and exposes more gaps.

Depth jumps use same-side differences to estimate orientation. Confidence-weighted reprojections at opposite small turns help stabilize the surface. They reveal no new facts. A small set of low-opacity background donors may sit behind edges. `--no-fill` disables these guesses. The cap applies to trainable marks, so the exported total may exceed it by the donor count in `prior.json`. Check `confidence0.png` and `confidence1.png`. The fixed angle and centre assumed by an image prior cannot support a full orbit.

## Camera and file conventions

A standalone `camera.json` stores a single camera row without `file` or `split`, plus RGB `background`, world-space orbit `target` and `up`, pixel variance `blur` and a suggested `arc` in degrees. Null arc means a full rotation. Change width and height together to preserve the intended output. A new aspect ratio retains vertical field of view, which can crop the sides.

| File | Contents |
| --- | --- |
| `before.ply` / `after.ply` | Unfitted and fitted fields. Their point identities may differ after refinement. |
| `fit.json` | Training trace and population changes. A one-image run stores this in `fit/`. |
| `scene.ply` | Procedural rest pose |
| `rig.npz` | Numeric joint indices, optional weights, JSON joint definitions. Row order must match `scene.ply` exactly. |
| `camera.json` | Rest framing for stills or video |
| `*.video.json` | Frame count, duration, uncompressed phase and wrap tests |
| `scores.json` | Per-view and average metrics with `evaluate --out` |

Use uncompressed binary little-endian float32 **INRIA 3DGS PLY**. Supported fields are `x y z`, `nx ny nz` (placeholder normals), `f_dc_0..2`, optional channel-major `f_rest_*` through degree 3, opacity **logit**, `scale_0..2` **natural logs** of standard deviations, and normalized `rot_0..3` in **w,x,y,z** order. The importer accepts reordered fields. Compressed PLY, meshes, SPZ and ASCII need separate conversion. The loader reads all vertex rows into memory. Check file sizes before importing large third-party data.
