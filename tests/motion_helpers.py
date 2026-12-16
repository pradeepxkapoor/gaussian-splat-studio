"""Numeric checks for geometry, force response, optics, selection and diagnosis."""

# ruff: noqa: E402
# Configure thread limits and platform paths before importing numeric libraries.
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splat-studio" / "scripts"))
import runtime

runtime.configure()

import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
import dynamics
import isolation
import optics
import quality
from splats import Camera


def points(centers, radius=0.01):
    x = np.asarray(centers, "f")
    b = np.tile(radius * np.eye(3, dtype="f"), (len(x), 1, 1))
    return x, b, np.ones_like(x) * 0.6, np.ones(len(x), "f")


class Physics(unittest.TestCase):
    def test_composition(self):
        f = points([[1, 0, 0], [0, 2, 0]])
        f[1][0, 0, 0] *= 4
        r = dynamics.rotation((0, 0, 1), np.pi / 2)
        x, b, _, _ = dynamics.transform(f, matrix=r, select=[0])
        np.testing.assert_allclose(x, [[0, 1, 0], [0, 2, 0]], atol=1e-6)
        np.testing.assert_allclose(b[0] @ b[0].T, np.diag([1, 16, 1]) * 1.0e-4, atol=1.0e-9)
        np.testing.assert_array_equal(f[0][0], [1, 0, 0])

    def test_periodic_drive(self):
        angle = dynamics.pendulum(np.ones(91), 0.1, 3.0)
        np.testing.assert_allclose(angle([0, 0.2, 0.8, 1]), -1 / 9.81)
        # At resonance the response to cos is a quarter-period out of phase.
        sine = dynamics.pendulum(
            np.cos(np.arange(64) * 2 * np.pi / 64), 1.0, 2 * np.pi, gravity=1.0, damping=0.5
        )
        np.testing.assert_allclose(sine([0, 0.25, 0.5, 0.75, 1]), [0, -1, 0, 1, 0], atol=1.0e-9)

    def test_ballistics(self):
        v = [[1, 2, 3]]
        launch = dynamics.particles((0, 0, 0), v, lifetime=2.0, gravity=(0, -2, 0), phase=0.0)
        np.testing.assert_allclose(launch(0.5)[0], [[1, 1, 3]])
        self.assertEqual(launch(1.0)[3][0], 0)
        self.assertEqual(launch(0.0)[3][0], 0)
        drag = dynamics.particles(
            (0, 0, 0), v, lifetime=2.0, gravity=(0, 0, 0), drag=1.0, phase=0.0
        )
        np.testing.assert_allclose(drag(0.5)[0], np.asarray(v) * (1.0 - np.exp(-1.0)))
        a, b = [dynamics.particles((0, 0, 0), v, seed=273) for _ in range(2)]
        for u, w in zip(a(0.25), b(1.25)):
            np.testing.assert_array_equal(u, w)

    def test_flow(self):
        sample = dynamics.flow(
            [[0, 0, 0], [0, 1, 0]], lambda x, t: [t, 0, 1], seconds=2.0, steps=20
        )
        np.testing.assert_allclose(sample([0.5, 1]), [[0.5, 0, 1], [2, 1, 2]], atol=2.0e-6)
        with self.assertRaises(ValueError):
            sample(-0.01)

    def test_wave_transports_factor(self):
        f = points([[0.53, 0.2, 0.47]], radius=0.1)
        z, b, *_ = dynamics.ripple(f, 0.187)
        np.testing.assert_allclose(z, dynamics.ripple(f, 1.187)[0])
        for j in [0, 2]:

            def shifted(delta):
                q = f[0].copy()
                q[0, j] += delta
                return dynamics.ripple((q, *f[1:]), 0.187)[0]

            deriv = (shifted(0.001) - shifted(-0.001)) / 0.002
            np.testing.assert_allclose(deriv[0], b[0, :, j] / 0.1, atol=3.0e-5)


class CameraAndLight(unittest.TestCase):
    def test_spline_and_focus(self):
        cam = Camera.look_at([0, 0, 3], [0, 0, 0], [0, 1, 0], 128, 96)
        path = optics.path(
            cam, [[0, 0, 3], [0.5, 0.1, 2.9], [-0.3, -0.1, 3.1]], [0, 0, 0], zoom=[1.0, 1.1, 1.0]
        )
        np.testing.assert_allclose(path(0).world_to_camera, path(1).world_to_camera)
        self.assertAlmostEqual(path(1 / 3).fx, cam.fx * 1.1)
        f = points([[0, 0, 0], [0, 0, -1]])
        x, b, c, a = optics.focus(f, cam, 3.0, 0.1)
        self.assertAlmostEqual(a[0], 1.0)
        self.assertLess(a[1], 1.0)
        self.assertGreater(np.linalg.norm(b[1]), np.linalg.norm(b[0]))
        np.testing.assert_array_equal(x, f[0])
        np.testing.assert_array_equal(c, f[2])

    def test_shadow_and_environment(self):
        f = points([[0, 0, 0], [0, 0, 1], [1, 0, 0]])
        vis = optics.shadow(f, [0, 0, 1], resolution=64, softness=0)
        np.testing.assert_array_equal(vis, [0, 1, 1])
        rgb = optics.light(f, [0, 0, 1], visibility=vis, source=(0, 0, 1))[2]
        self.assertGreater(rgb[1, 0], rgb[0, 0])
        mirror = optics.light(f, [0, 0, 1], environment=lambda d: abs(d), reflection=1.0)[2]
        np.testing.assert_allclose(mirror[0], [0, 0, 1])


class Isolation(unittest.TestCase):
    def test_strokes_on_soft_boundary(self):
        y, x = np.indices((100, 100))
        r = np.hypot(x - 50, y - 50)
        m = r < 31
        for strength in (0.12, 0.25, 1.0):
            rgb = np.repeat(gaussian_filter(m.astype("f"), 1.4)[:, :, None], 3, axis=2) * strength
            out = isolation.select(rgb, r < 1, r > 42)
            self.assertGreater((out & m).sum() / (out | m).sum(), 0.96)
        with self.assertRaises(ValueError):
            isolation.select(rgb, m, m)

    def test_separate_components(self):
        m = np.zeros((40, 100), bool)
        m[10:30, 10:30] = True
        m[10:30, 60:80] = True
        positive = np.zeros_like(m)
        positive[14, 14] = True
        negative = np.zeros_like(m)
        negative[1, 1] = True
        rgb = np.repeat(m[..., None].astype("f"), 3, axis=2)
        self.assertEqual(isolation.select(rgb, positive, negative).sum(), 400)
        np.testing.assert_array_equal(isolation.select(rgb, positive, negative, connected=False), m)
        shifted = binary_dilation(m, iterations=1)
        self.assertLess((isolation.snap(rgb, shifted) ^ m).sum(), (shifted ^ m).sum())

    def test_rim_evidence(self):
        y, x = np.indices((85, 91))
        r = np.hypot(x - 45, y - 42)
        m = r < 35
        rgb = np.repeat((r < 24)[..., None].astype("f"), 3, axis=2)
        fit = isolation.ring(rgb, m)
        np.testing.assert_allclose(fit["center"], [45.5, 42.5], atol=1.0)
        np.testing.assert_allclose(fit["radii"], 24.0, atol=1.5)
        self.assertIsNone(isolation.ring(0 * rgb, m))

    def test_checks(self):
        img = np.zeros((40, 50, 3), "u1")
        white = 255 - img
        report, _ = quality.assess([white] * 4)
        self.assertTrue(report["warnings"])
        report, heat = quality.assess(
            [img, img, img, white, img, img], protect=white[..., 0] > 0, source=white
        )
        self.assertEqual(report["changed_protected"], 2000)
        self.assertEqual(heat.max(), 255)
        for word in ("exposure", "abrupt", "protected", "Bright"):
            self.assertTrue(any(word in w for w in report["warnings"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
