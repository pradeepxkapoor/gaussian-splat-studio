"""A small custom build. Run from a new project directory with an output argument."""

# Set up the installed scripts before importing native libraries.
# ruff: noqa: E402
from pathlib import Path
import sys

# Relative to this file. The studio new command sets this when copying.
SCRIPTS = "../scripts"
lib = (Path(__file__).resolve().parent / SCRIPTS).resolve()
sys.path.insert(0, str(lib))
from runtime import configure

configure()
from builder import Studio, xyz, unit, TAU
from splats import Camera
import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit("Pass an output directory after the script name")
    s = Studio(density=48)
    up = [0, 1, 0]
    gold = [0.98, 0.64, 0.29]
    ink = [0.10, 0.37, 0.4]
    c = np.array([0.0, 0.09, 0.0])
    j = s.joint(c, up, turns=1)
    k = s.joint(c, [1, 0, 0], parent=j, swing=28, cycles=2)
    axis = unit(np.array([0.13, 0.55, 1.0]))
    s.sphere(c, 0.28, [1.0, 0.73, 0.45], light=0.3)
    s.sphere([0, -0.7, 0], [0.45, 0.15, 0.45], ink)
    s.rod([0, -0.7, 0], [0, -0.19, 0], 0.07, gold)
    s.ring([0, -0.69, 0], up, 0.445, 0.021, gold)
    s.ring(c, axis, 0.58, 0.024, gold, bind=k)
    point = c + 0.58 * unit(np.cross(axis, up))
    s.sphere(point, 0.096, ink, bind=k)
    s.sphere(point + 0.055 * axis, 0.057, gold, bind=k)

    # A flexible brass ribbon with root and tip bound to different frames.
    def ribbon(u, v):
        angle = (0.15 + 0.37 * u) * TAU
        return c + xyz(0.71 * np.cos(angle), 0.71 * np.sin(angle), 0.11 * (v - 0.5))

    s.surface(ribbon, 84, 7, gold, bind=lambda u, v: (j, k, u), light=0.45)
    cam = Camera.look_at([0.65, 0.67, 3.0], [0, 0, 0], up, 720, 720, span=2.12)
    count = s.save(Path(sys.argv[1]), cam)
    print(count, "Gaussians")


if __name__ == "__main__":
    main()
