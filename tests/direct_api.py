"""End-to-end offline checks for stills, trusted motion and the fast renderer."""

# ruff: noqa: E402
# Configure thread limits and platform paths before importing numeric libraries.
from pathlib import Path
import json
import shutil
import os
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "gaussian-splat-studio"
sys.path.insert(0, str(SKILL / "scripts"))
import runtime

runtime.configure()

import numpy as np
from PIL import Image
import torch
import quality
import raster
import shot
import studio
import workflow
from direction import Field, Frame, Scene, join
from splats import DC, Camera, Cloud, pixels, render

torch.set_num_threads(2)
GPU = os.environ.get("GS_TEST_GPU")


def run(*args):
    a = studio.cli(list(map(str, args)))
    return a.action(a)


def camera(span=None):
    return Camera.look_at((0.17, 0.4, 3.0), (0, 0, 0), (0, 1, 0), 97, 81, span=span)


class Renderer(unittest.TestCase):
    @torch.no_grad()
    def test_depth_order_and_spherical_harmonic_dc(self):
        rand = np.random.default_rng(166)
        n = 2500
        xyz = rand.normal(0, 0.52, (n, 3)).astype("f")
        xyz[:3] = [[0, 0, 5], [0, 0, 0], [0, 0, 0]]
        factors = rand.normal(0, 0.019, (n, 3, 3)).astype("f")
        rgb = rand.random((n, 3), dtype="f")
        a = rand.uniform(0.04, 0.998, n).astype("f")
        bg = (0.81, 0.33, 0.09)
        cloud = Cloud(
            xyz,
            np.zeros((n, 3), "f"),
            np.tile(np.array([1, 0, 0, 0], "f"), (n, 1)),
            np.log(a / (1 - a)),
            (rgb - 0.5) / DC,
        )
        data = Field(xyz, factors, rgb, a)
        for cam in (camera(), camera(2.2)):
            classic = render(
                cloud, cam, bg, pose=(torch.tensor(xyz), torch.tensor(factors)), blur=0.15
            ).numpy()
            fast = raster.draw(data, cam, bg, blur=0.15)
            self.assertLess(np.abs(fast - classic).mean(), 1.0e-5)
            self.assertLess(np.abs(fast - classic).max(), 0.012)
            if GPU:
                gpu = raster.draw(data, cam, bg, blur=0.15, device=GPU)
                self.assertLess(np.max(abs(gpu - fast)), 0.005)
                self.assertLess(np.mean(abs(gpu - fast)), 2.0e-6)
        values = rand.integers(0, 80, n).astype("f") / 7
        np.testing.assert_array_equal(raster._order(values), np.argsort(values, kind="stable"))

    def test_invalid_fields_and_empty_view(self):
        sample = Field(
            np.array([[0, 0, 6.0]], "f"),
            np.eye(3, dtype="f")[None],
            np.ones((1, 3), "f"),
            np.ones(1, "f"),
        )
        for device in ["cpu", GPU] if GPU else ["cpu"]:
            rgb = raster.draw(sample, camera(), (0.1, 0.2, 0.3), device=device)
            np.testing.assert_allclose(rgb[0, 0], [0.1, 0.2, 0.3])
            self.assertEqual(rgb.shape, (81, 97, 3))
        for bad in (
            sample._replace(a=[np.nan]),
            sample._replace(a=[1.5]),
            sample._replace(B=np.eye(3)),
            sample._replace(rgb=[[0, 1, np.inf]]),
        ):
            with self.assertRaises(ValueError):
                raster.draw(bad, camera())


class Studio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = TemporaryDirectory(prefix="studio-film-")
        cls.addClassCleanup(work.cleanup)
        cls.d = Path(work.name)
        cls.root = cls.d / "still project"
        y, x = np.mgrid[0:100, 0:128]
        m = (x - 65) ** 2 + (y - 55) ** 2 < 28**2
        cls.mask = m
        Image.fromarray(m).save(cls.d / "mask.png")
        Image.fromarray(np.where(m[..., None], [231, 89, 26], [28, 49, 80]).astype("u1")).save(
            cls.d / "image.png"
        )
        cls.args = (
            "splat",
            cls.d / "image.png",
            cls.root,
            "--vision",
            "off",
            "--size",
            128,
            "--analysis-size",
            128,
            "--mask",
            "disk=" + str(cls.d / "mask.png"),
        )
        cls.result = run(*cls.args)
        cls.s = Scene(cls.root)

    def test_static_take(self):
        r, s = self.result, self.s
        self.assertTrue(Path(r["ply"]).is_file())
        self.assertTrue(Path(r["still"]).is_file())
        self.assertGreater(r["source_psnr"], 26)
        self.assertTrue(run(*self.args)["cached_scene"])
        self.assertFalse(s.actions)
        self.assertFalse(s.mask.any())
        self.assertFalse(list(self.root.rglob("*.mp4")))
        with self.assertRaisesRegex(ValueError, "still take"):
            run("export", self.root)
        self.assertEqual(s.candidates[0]["id"], 1)
        m = s.region(1)
        np.testing.assert_array_equal(m, self.mask)
        m[:] = False
        np.testing.assert_array_equal(s.region(1), self.mask)
        with self.assertRaises(ValueError):
            s.region(-1)
        with self.assertRaises(ValueError):
            s.xyz[0, 0] = 0
        restored = s.rest()
        restored.xyz[0, 0] += 1.0
        self.assertNotEqual(restored.xyz[0, 0], s.xyz[0, 0])
        pts = s.xyz[::41]
        np.testing.assert_allclose(s.unproject(s.project(pts), pts[:, 2]), pts, atol=2.0e-6)

    def test_after_ply_and_inherited_timing(self):
        folder = self.d / "fit"
        folder.mkdir()
        shutil.copyfile(self.s.ply, folder / "after.ply")
        shutil.copyfile(self.s.folder / "camera.json", folder / "camera.json")
        (folder / "recipe.json").write_text('{"loop":{"seconds":2,"fps":10}}')
        project = Scene(folder)
        self.assertEqual(project.ply.name, "after.ply")
        self.assertEqual(project.ref.shape, self.s.ref.shape)
        report = run(
            "direct",
            folder,
            self.d / "timed",
            "--program",
            SKILL / "examples/orbit.py",
            "--preview",
        )
        self.assertEqual((report["seconds"], report["fps"]), (2, 10))
        self.assertFalse(report["measurements"]["reference_aligned"])
        self.assertNotIn("source_mae", report["measurements"])
        report = run("direct", folder, self.d / "retimed", "--fps", 15, "--preview")
        self.assertEqual((report["seconds"], report["fps"]), (2, 15))

    def test_custom_program_is_explicit(self):
        from workflow import options

        with self.assertRaises(ValueError):
            options({"program": "x.py", "auto": True})
        script = self.d / "motion.py"
        script.write_text("def build(s):\n    return lambda t: s.field\n")
        a = shot.program(script)(self.s)
        script.write_text("def build(s):\n    return lambda t: s.rest()\n")
        b = shot.program(script)(self.s)
        self.assertIs(a(0), self.s.field)
        self.assertIsNot(b(0), self.s.field)

    def test_visibility_depth_layers(self):
        s = self.s
        m = s.region(1)
        field = s.layer(m, z=-0.7)
        wrong = s.background(m, z=-0.2)
        good = s.background(m, behind=[field])
        self.assertLess(s.visibility(field, wrong), 0.05)
        self.assertGreater(s.visibility(field, good), 0.999)
        self.assertEqual(len(join(field, good).xyz), m.size + m.sum())
        with self.assertRaises(ValueError):
            s.background(m, z=-0.2, behind=[field])

    def test_lift_on_an_unrigged_scene(self):
        builder = shot.program(SKILL / "examples" / "lift.py")
        scene = Scene(self.root)
        fixed = shot.Shot(scene, builder, lock=True)
        at_rest = fixed.frame(0)
        self.assertFalse(np.array_equal(fixed.frame(0.5), at_rest))
        np.testing.assert_array_equal(fixed.frame(1), at_rest)
        scene.candidates = []
        fallback = shot.Shot(scene, builder)
        self.assertFalse(np.array_equal(fallback.frame(0.25), fallback.frame(0)))
        locked = shot.Shot(scene, builder, lock=True)
        np.testing.assert_array_equal(locked.frame(0.25), locked.frame(0))

    def test_source_line_endings_do_not_change_cache_key(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "workflow.py"
            with patch.object(workflow, "__file__", str(path)):
                path.write_bytes(b"a = 1\n")
                key = workflow.engine_version()
                path.write_bytes(b"a = 1\r\n")
                self.assertEqual(key, workflow.engine_version())
                path.write_bytes(b"a = 2\r\n")
                self.assertNotEqual(key, workflow.engine_version())

    def test_deep_project_and_video_paths(self):
        # A nested checkout can already use up most of Windows MAX_PATH.
        # The caller supplies ordinary paths, including a named mask.
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / ("Nested project Café " * 8).rstrip()
            root = first / ("Output folder " * 11).rstrip()
            long_root = runtime.native(root)
            try:
                long_root.mkdir(parents=True)
                shutil.copyfile(self.d / "mask.png", long_root / "target.png")
                args = studio.cli(
                    [
                        "create",
                        str(self.d / "image.png"),
                        str(root / "moving part"),
                        "--mask",
                        "disc=" + str(root / "target.png"),
                        "--select",
                        "1:glow",
                        "--vision",
                        "off",
                        "--analysis-size",
                        "128",
                        "--size",
                        "128",
                        "--arc",
                        "0",
                        "--seconds",
                        "1",
                        "--fps",
                        "12",
                    ]
                )
                runtime.cli_paths(args)
                result = args.action(args)
                self.assertEqual(result["verified"]["frames"], 12)
                self.assertTrue(Path(result["movie"]).is_file())
                self.assertTrue(args.action(args)["cached_export"])
            finally:
                if runtime.native(first).exists():
                    shutil.rmtree(runtime.native(first))

    def test_direct_files_and_replay(self):
        folder = self.d / "my preview"
        program = SKILL / "examples" / "orbit.py"
        result = run(
            "direct",
            self.root,
            folder,
            "--preview",
            "--program",
            program,
            "--size",
            112,
            "--phases",
            5,
        )
        self.assertEqual(result["size"], [112, 88])
        self.assertFalse((folder / "loop.mp4").exists())
        self.assertTrue(Path(result["preview"]).is_file())
        self.assertEqual(program.read_bytes(), (folder / "program.py").read_bytes())
        with self.assertRaises(FileExistsError):
            run("direct", self.root, folder, "--preview")
        request = self.d / "trusted.py"
        request.write_text(
            "import dynamics\n"
            "def build(s):\n"
            "    plate=s.background(s.region(1))\n"
            "    part=s.layer(s.region(1))\n"
            "    def move(t):\n"
            "        import numpy as np\n"
            "        from direction import join\n"
            "        return join(plate,dynamics.transform(part,offset=(.16*np.sin(2*np.pi*t),0,0)))\n"
            "    return move\n",
            encoding="utf8",
        )
        out = self.d / "my loop"
        movie = run(
            "direct",
            self.root,
            out,
            "--program",
            request,
            "--seconds",
            1,
            "--fps",
            12,
            "--samples",
            3,
            "--protect",
            self.d / "mask.png",
            "--lock",
        )
        self.assertTrue(Path(movie["movie"]).is_file())
        self.assertTrue(Path(movie["seam_sheet"]).is_file())
        self.assertEqual(movie["verified"]["frames"], 12)
        self.assertEqual(movie["verified"]["same_adjacent"], 0)
        self.assertGreater(movie["measurements"]["changed_protected"], 100)
        self.assertFalse(list(out.glob("*.rgb")))
        self.assertEqual(
            movie["program_sha256"], json.loads((out / "shot.json").read_bytes())["program_sha256"]
        )
        self.assertEqual(Scene(self.root).folder, self.s.folder)

    def test_shutter_lock_and_random_access(self):
        s = self.s
        builder = shot.program(SKILL / "examples" / "orbit.py")
        fixed = shot.Shot(s, builder, lock=True)
        np.testing.assert_array_equal(fixed.frame(0.5), fixed.frame(0))
        view = shot.Shot(s, builder, samples=2, shutter=0.8, seconds=1, fps=5)
        raw = shot.Shot(s, builder)
        np.testing.assert_array_equal(
            view.frame(0), pixels(0.5 * (raw.render(-0.04) + raw.render(0.04)))
        )
        np.testing.assert_array_equal(view.frame(1), view.frame(0))
        self.assertFalse(np.array_equal(view.frame(0.4), view.frame(0)))
        with self.assertRaises(ValueError):
            shot.Shot(s, builder, seconds=1.2, fps=11)
        with self.assertRaises(ValueError):
            shot.Shot(s, lambda _: None)

        def impure(s):
            colors = s.rest()

            def move(t):
                colors.rgb[:] = 1 - colors.rgb
                return Frame(colors)

            return move

        with self.assertRaisesRegex(ValueError, "same loop phase"):
            quality.proof(shot.Shot(s, impure), self.d / "no.png", 3)

    def test_failed_program_preserves_project(self):
        broken = self.d / "error.py"
        broken.write_text("def build(s):\n    raise ValueError('bad take')\n")
        dest = self.d / "never"
        with self.assertRaisesRegex(ValueError, "bad take"):
            run("direct", self.root, dest, "--program", broken, "--preview")
        self.assertFalse(dest.exists())
        self.assertTrue(run(*self.args)["cached_scene"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
