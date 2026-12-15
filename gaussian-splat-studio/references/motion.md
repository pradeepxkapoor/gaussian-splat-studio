# Moving a Gaussian scene

A splat occupies a small volume. Moving just its centre works for translations. If a long mark belongs to a turning wheel, its direction also has to turn. Moving its centre without turning the volume makes the wheel look furry.

## Joint rules in this skill

[Motion code](../scripts/motion.py) · [Small build](../examples/beacon.py) · [Two hinges per petal](../scripts/sunseed.py)

The world is joint 0. Add parents before their children. A joint uses a pivot and axis in rest-world coordinates. The parent transform carries the child pivot along. With t in [0,1), the rotation angle in radians combines whole turns with a sinusoidal swing. `swing` and `bias` are in degrees, `phase` is in radians. The translation amplitude `travel` follows the same sine. Re-evaluate from the rest pose for every frame. Accumulating rotations over many frames will drift.

```python
from builder import Studio
s = Studio(density=48)
a = s.joint([0, 0, 0], [0, 1, 0], turns=1)
b = s.joint([0, .4, 0], [0, 0, 1], parent=a, swing=20, cycles=2)
s.rod([0, 0, 0], [0, .4, 0], .03, [.9, .6, .2], bind=a)
s.rod([0, .4, 0], [.3, .4, 0], .02, [.9, .6, .2], bind=b)
```

For a flexible surface, use `bind=lambda u,v: (a,b,u)`. The second influence grows from zero to one with surface coordinate u. Use a smoothstep for a softer transition. The low-level `skin` function accepts more influences in N × K arrays. Each row must sum to one.

For transforms (Rᵢ,tᵢ), weights wᵢ and rest covariance B Bᵀ, compute A = Σ wᵢRᵢ and b = Σ wᵢtᵢ. Use the same A for both the position and the covariance factor.

```text
position = A μ + b
factor   = A B
shape    = A Σ Aᵀ
```

The blend can compress, stretch or shear a splat. Renormalizing the axes loses these changes. To bake a pose into a PLY, factor A B = U S Vᵀ by SVD. Use U as the rotation after correcting its handedness, and S as the new radii. Nearly opposing rotations can collapse a blend. Split the bend across more hinges. Skin weights are locally constant within each Gaussian. Directional colour coefficients remain in world axes.

## Surface colours

The same `colour` argument accepts a single RGB value or a function. The [builder](../scripts/builder.py) calls `colour(u, v, points, normals)` **once per sampled patch**. Both coordinates have shape `(N,)`. Positions and outward normals have shape `(N, 3)` in the rest pose. Return an RGB triple or an `(N, 3)` NumPy array, usually in the range 0 to 1.

For a two-tone rotating bead, continue the example above.

```python
import numpy as np

def enamel(u, v, points, normals):
    brass = [0.94, 0.62, 0.25]
    teal = [0.06, 0.48, 0.48]
    return np.where(normals[:, 1:2] > 0.25, brass, teal)

s.sphere([0.3, 0.4, 0], 0.065, enamel, bind=b)
```

The builder bakes shading into the sampled colours. Use `light=0` for an unshaded material. A colour function does not run again as the joint turns.

## Extend the motion

These are recipes for custom frame functions. The shipped joint evaluator handles rigid parts and skinning. It does not include a general rope, fluid or cloth solver.

* **Cables and suspended lights.** Transform sockets first. Pin the ends of a sagging spline to the sockets. Let the middle drift with a delayed sine scaled by sin(πu) so the endpoint displacement is zero. Move a lamp on an arc about its hook. A physical pendulum needs a periodic solution or a warmed-up simulation with a smooth blend across the join.
* **Wind and cloth.** Use wind phase based on world position and an integer temporal frequency shared by neighbouring plants. Multiply by the square of the distance from the root or the pinned hem. A slower travelling envelope creates gusts. For a continuous warp f, use its local Jacobian Df to transform B. For a one-dimensional wind x′ = x + a y² sin(k z + t), the first Jacobian row is [1, 2a y sin(k z + t), a k y² cos(k z + t)]. The other two rows are unchanged.
* **Water and mist.** Advance a phase along a 3D streamline. Align the longest radius to its tangent. Use `(seed + cycles*t) % 1` and fade both ends before resetting. Give droplets separate ballistic paths. Keep spray in front of the impact point.
* **Light.** Vary the luminous marks and nearby reflected colour with the same moving source. A baked PLY captures just that instant. Rotate world-space SH coefficients separately if the colour field must follow a local frame.

For a custom deformation, call `render(cloud, camera, bg, pose=(centres, factors))` with arrays of shape N × 3 and N × 3 × 3 as CPU tensors. Keep rest data immutable. `cinema.encode` accepts a frame function returning unsigned RGB bytes. This also allows motion beyond the saved joint format.

## Close the loop

Sample frame i at i/N with N = seconds × fps. The encoder tests phase 0 against phase 1 without writing the duplicate endpoint. For a full spin, rotate about a plausible target and real up axis. For a single photograph, favour a small arc. Decode the file with `verify`, then inspect first, last, fastest and most extreme poses. Check endpoints, contact, collisions, brightness steps, disocclusions and depth ties. A matching first pose alone cannot guarantee matching velocity.
