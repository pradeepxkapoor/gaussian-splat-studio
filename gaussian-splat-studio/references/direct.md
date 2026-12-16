# Direct a Gaussian scene

Use any part of Studio. A scene can supply a measured camera and a few selected areas, an entire reusable pose, or raw geometry for a new simulation. The program below is one way to package motion. Use ordinary Python for more control, including non-looping shots and custom renderers.

## Preview and export

Start with `python scripts/studio.py splat still.png RUN` for geometry without a motion plan. For procedural work try `python scripts/studio.py example RUN --width 960 --height 540` and [Afterglow](../examples/afterglow.py). You can also direct an existing animated take, or a folder containing `camera.json` and `scene.ply` or `after.ply`.

From this skill folder, replace RUN with the project or a take folder. Use a fresh output path for each command.

```sh
python scripts/studio.py direct RUN draft --program move.py --preview --phases 8
python scripts/studio.py direct RUN final --program move.py --seconds 4 --fps 30 --size 1080 --samples 3 --shutter .45
```

Only pass **trusted local Python**. A program executes with the same access as your interpreter. A job JSON cannot load a program. Omit the program to replay the rig. Keep helper files next to your source. Studio saves a copy of the main file, measurements, a motion sheet, and for an export a checked MP4 and seam sheet. A PLY records one pose. Save the project folder to edit or replay it.

### Animate a scene without a rig

Try [lift.py](../examples/lift.py) on a single-image `splat` project with masks. The example ranks saved regions by geometry, moves one part and repairs the newly visible background. If no region qualifies, only the camera moves.

```sh
python scripts/studio.py direct RUN first-look --program examples/lift.py --preview
```

Inspect `regions.png` and `first-look/proof.png`. For a specific subject, copy the example to a working file and set `REGION` to the matching number. Reuse the same splats for the next preview. For a mask that cuts across the object, refine the selection or supply your own.

## Frame API

Write `def build(s):` returning a callable `frame(t)`. Time is an absolute phase in [0, 1). Preview, export, codec retries and shutter taps can request arbitrary phases in any order. Compute from rest, seed randomness in build, and close the loop at 1. Return any number of 3D Gaussians, including procedural additions or a replacement for part of the original. For an example with camera movement see [orbit.py](../examples/orbit.py).

- A field is a tuple `(xyz, B, rgb, a)` of NumPy arrays. Centers are N×3. The N×3×3 factors give world covariance B Bᵀ. A rotation or local deformation acts on **both** the center and the factor. RGB is N×3 diffuse color, usually 0..1. Opacity is length N in 0..1. Use finite float32 arrays. Keep a consistent row count across the four arrays within a frame.
- `s.xyz, s.B, s.rgb, s.a` and `s.field` are read-only rest data. `s.rest()` returns writable copies. `s.pose(t)` returns writable copies of Studio's animated pose. `s.field.select(indices)` returns a writable subset. `from direction import Field, Frame, join` gives a named tuple, an optional camera wrapper and concatenation by row.
- `s.candidates` lists all regions saved in a new single-image take. Call `s.region(id)` with a number from `regions.png` for a writable boolean mask. Masks use **reference resolution**, even if the analysis ran at a different size. Earlier projects and procedural scenes may have no candidates.
- `s.ref` is the H×W×3 float RGB reference at the original scene resolution. `s.actions` contains the selected motions. `s.masks` holds a boolean H×W source mask for each action and `s.mask` their union. `s.ranges` lists corresponding (start, end) pairs with end exclusive. `s.spans` also includes generated geometry attached to each part. `s.pixel` gives a flattened source pixel index or -1 when a row lacks a visible source sample. These lists can be empty. Check the selections against the reference.
- In a single-image take the first `s.w*s.h` rows form the backing in row-major order. Rigid parts are generally removed there. Flexible effects may leave a static copy. Check the depth **throughout** the motion so the backing cannot obscure a moving part. For fresh geometry use `s.background(remove_mask, z=-.4, grow=1)` to fill holes with learned repair, and `s.layer(mask, z=0., color=None, radius=.55, opacity=.97)` to unproject a selection with scalar or H×W world Z. Both return fields. Use a depth map where relief matters. For rotating foreground geometry, `s.background(mask, behind=[pose(t) for t in phases])` places the plate beyond every sampled pose in the reference view. `s.visibility(moving, others, camera=cam)` measures the fraction of projected opacity still visible. Zero also covers a subject that left the frame.
- `s.w, s.h, s.fx, s.fy` describe the reference camera. `s.uv` contains N×2 rest pixel coordinates with centers at .5. `s.project(xyz)` projects world points. `s.unproject(uv,z)` accepts N×2 positions and scalar or length N **world Z**. `s.cam.unproject(uv,depth)` uses positive optical depth. A single-image camera looks from (0,0,3) along −Z with +X right and +Y up. Pixel coordinates are (u right, v down). There u = w/2 + x·fx/(3−z) and v = h/2 − y·fy/(3−z).
- To direct the camera or background return `Frame(field, camera=cam, background=(r,g,b), blur=.075)`. All overrides are optional. Default motion follows the saved camera. `s.cam` is fixed and `s.camera(t)` evaluates the saved path. `--lock` overrides all camera moves. A saved recipe supplies duration and frame rate unless overridden. A fresh still defaults to 3 seconds at 30 fps. Output size leaves the program's reference coordinates unchanged. For view-dependent SH, training gradients or custom projections use `splats.render` directly.

## Optional helpers

Use these functions independently or bring your own. The source files document parameter units and return shapes.

- [Isolation](../scripts/isolation.py) · `s.isolate(positive_strokes, negative_strokes)` computes a seeded graph cut from two boolean masks. `snap(rgb, mask, depth=None)` nudges an uncertain boundary. `ring(rgb,mask)` estimates a continuous internal rim and returns center, radii and confidence or None.
- [Dynamics](../scripts/dynamics.py) · `transform(field, pivot, matrix, offset, select=...)` and `rotation(axis,radians)` handle rigid motion. `pendulum(acceleration, length, seconds)` returns a periodic small-angle response to horizontal drive. `particles(origin, velocity, lifetime=..., gravity=..., drag=...)` makes a looping ballistic field sampler. `flow(points, velocity, seconds=..., steps=...)` integrates the field velocity(points, seconds) and returns a sampler taking scalar or per-point ages from 0 to 1. `ripple(field,t)` moves an XZ surface and transforms its splat factors.
- [Optics](../scripts/optics.py) · `path(s.cam, eyes, targets, zoom=...)` makes a periodic camera sampler through keyframes. `focus(field, camera, distance, aperture)` models defocus in the splats. `light(field, normals, source=..., visibility=..., environment=...)` shades per splat. `shadow(field, light_direction)` estimates directional visibility with a depth map. Normals, shadowing and environment reflections are approximations.
- For a standalone renderer, add this skill's scripts directory to the Python path, call `runtime.configure()` before importing native libraries, then import `Scene` from `direction`. Use `s = Scene("RUN")` and `s.render(field, camera=s.cam)` to return a float RGB image. `shot.Shot(s, build, lock=True).frame(t)` returns RGB bytes.

## Inspection and acceleration

`--preview` samples a few phases and checks repeatability. Inspect `proof.png`, `regions.png` and the isolated parts where available. With a moving camera, source-space masks and brightness ratios cannot be compared directly, so Studio omits them. The receipt gives the sampled resolution, up to a 1280-pixel long edge. Full exports and the repeat check use the requested resolution. A periodic movement can alias if the sample count divides its cycle count. Try a different count. `--protect still.png` flags changes in white areas of a supplied fixed-camera mask. Watch any flagged changes. Large intentional movement can also trigger warnings.

Use `--samples` for temporal supersampling, with `--shutter` from zero to one frame interval. Every tap re-evaluates geometry and camera. `--size` selects the output long edge. Higher output resolution cannot recover invisible detail.

For optional acceleration install `python -m pip install -r scripts/gpu.txt`, run `python scripts/studio.py devices` and append `--device gpu` or `--device gpu:0` to direct. This requires a compatible OpenCL GPU and driver. CPU remains the default. Projection, sorting, binning, training and video encoding run on CPU. The GPU composites depth-ordered elliptical footprints. Use CPU for differentiable fitting and strict repeatability across test runs on a given machine.
