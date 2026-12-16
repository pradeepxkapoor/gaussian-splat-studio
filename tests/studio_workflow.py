"""Numerical and protocol checks. Pass --source to exercise an operator-provided still."""

# ruff: noqa: E402
import argparse
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gaussian-splat-studio" / "scripts"))
import runtime

runtime.configure()
import numpy as np
from PIL import Image
import torch
import assembly
import briefing
import framing
import jobs
import kinetics
import planning
import radial
import repair
import revisions
import routing
import scene
import spine
import studio
import workflow
from motion import Joint, transforms
from regions import get, put
from splats import Cloud

SOURCE = None


def temporary():
    return tempfile.TemporaryDirectory(dir=os.environ.get("GS_WORKDIR", "."), prefix=".t-")


def parts():
    return [
        dict(
            id=1,
            name="arm",
            motion="swing",
            origin="mask",
            centroid=[0.45, 0.3],
            color="gold",
            area=0.025,
            border=0,
            quality=1.0,
            largest=1.0,
            fill=0.4,
            agreement=True,
            separation=3.0,
            box=[0.4, 0.2, 0.5, 0.5],
        ),
        dict(
            id=2,
            name="lamp",
            motion="glow",
            origin="mask",
            centroid=[0.82, 0.32],
            color="red",
            area=0.016,
            border=0,
            quality=1.0,
            largest=1.0,
            fill=0.7,
            agreement=True,
            separation=3.0,
            box=[0.7, 0.2, 0.9, 0.4],
        ),
    ]


class RadialEdges(unittest.TestCase):
    def test_refine_reflections_and_rotations(self):
        y, x = np.mgrid[-68:69, -75:76]
        true = ((abs(x) <= 61) & (abs(y) <= 3)) | ((abs(y) <= 63) & (abs(x) <= 3))
        colors = np.where(true[..., None], [0.78, 0.31, 0.24], [0.061, 0.083, 0.102]).astype("f")
        moving = true.copy()
        moving[(x > 39) & (y >= 2)] = False
        moving[(y < -41) & (x >= 1)] = False
        moving[(x > 10) & (x < 30) & (y >= 4) & (y <= 6)] = True
        # Two supported repairs and an attached square patch that should stay put.
        parts = [true & (axis > 27) for axis in (x, -y)]
        parts.append((x > 15) & (x < 30) & (y >= 1) & (y <= 16))
        unchanged = moving.copy()
        for k in range(4):
            for flip in [False, True]:

                def transform(a):
                    return np.rot90(a[:, ::-1] if flip else a, k)

                mask = transform(moving)
                result, report = radial.refine(
                    mask,
                    mask,
                    np.asarray(mask.shape[::-1]) / 2,
                    [transform(part) for part in parts],
                    transform(colors),
                )
                self.assertEqual(report["radial_parts"], 2)
                np.testing.assert_array_equal(result, transform(true))
                np.testing.assert_array_equal(moving, unchanged)

    def test_sparse_input_and_unsupported_regions(self):
        y, x = np.mgrid[-60:61, -60:61]
        m = (abs(y) < 3) & (abs(x) <= 48)
        rgb = np.zeros((*m.shape, 3), dtype="f")
        for mask in [m & (abs(x) < 9), m]:
            result, report = radial.refine(
                mask, mask, np.array([60.5, 60.5]), [(abs(x) < 4) & (y > 0) & (y < 31)], rgb
            )
            self.assertFalse(report.get("radial_parts"))
            np.testing.assert_array_equal(mask, result)


class OperationalChecks(unittest.TestCase):
    def test_dry_run_validates_settings_without_inference(self):
        with temporary() as temp:
            folder = Path(temp)
            img = folder / "single.png"
            img.write_bytes(b"not decoded for settings validation")
            (folder / "request.txt").write_text(
                "Gently bob the flower. Keep the camera fixed.", encoding="utf8"
            )
            for fields in [
                dict(grid=2),
                dict(regions=0),
                dict(analysis_size=1081),
                dict(arc=1),
                dict(size=77),
                dict(seed=-10),
                dict(fps=242),
                dict(seconds=2.4, fps=24),
                dict(camera_only=True, arc=0),
                dict(task="export", take="uncertain"),
                dict(crf=62),
            ]:
                put(folder / "studio.json", fields)
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    jobs.run(studio.cli(["run", str(folder), "--dry-run"]))
            put(folder / "studio.json", dict(seconds=2.5, fps=24))
            result = jobs.run(studio.cli(["run", str(folder), "--dry-run"]))
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["job"]["analysis_size"], 768)
            self.assertFalse((folder / "run").exists())

    def test_encode_retries_live_frames_only_once(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import inspection

        calls = []

        def render(t):
            calls.append(t)
            value = round(120 + 75 * np.sin(t * 2 * np.pi))
            return np.full((64, 80, 3), value, "u1")

        player = SimpleNamespace(cam=SimpleNamespace(width=80, height=64), frame=render)
        with temporary() as name:
            dest = Path(name) / "test.mp4"
            # Force the third codec attempt. Decode the final retry normally.
            decode = inspection.decode

            def accept_after_two(*args):
                if checked.call_count == 1:
                    return dict(decode(*args), same_adjacent=1)
                if checked.call_count == 2:
                    raise inspection.CompressionError("simulated")
                return decode(*args)

            with patch("inspection.decode", side_effect=accept_after_two) as checked:
                result = workflow.verified_encode(player, dest, dict(seconds=1, fps=12, crf=4))
            self.assertEqual(result["encoding"]["qp"], 1)
            self.assertEqual(len(calls), 13)
            self.assertTrue(result["reused_samples"])
            self.assertEqual(result["frames"], 12)
            self.assertEqual(result["same_adjacent"], 0)
            self.assertEqual(len(result["compression_retries"]), 2)
            self.assertEqual(result["raw_same_adjacent"], 0)
            self.assertIn("repeated frames", result["compression_retries"][0]["error"])


class Contract(unittest.TestCase):
    def test_numbers_and_times(self):
        for n in [False, None, 0, float("nan"), float("inf"), 1.25, -1, 60, {}]:
            with self.assertRaises(ValueError):
                planning.number(n, 1, 16, "cycles", True)
        self.assertEqual(workflow.encode_options(2.5, 30, {}), dict(seconds=2.5, fps=30))
        for pair in [(1, 1), (0.1, 24), (-1, 24), (2, 121)]:
            with self.assertRaises(ValueError):
                workflow.encode_options(*pair, {})

    def test_motion_schema(self):
        rows = parts()
        self.assertEqual(
            planning.resolve(rows, planning.parse_choices("1,2:pulse"))[1]["motion"], "glow"
        )
        for entry in [
            dict(id=0),
            dict(id=3),
            dict(id=1, axis=[0, 0, 0]),
            dict(id=2, travel=[0, 1, 0]),
            dict(id=2, cycles=3.1),
            dict(id=1, parent=1),
            dict(id=1, other=4),
            dict(id=1, motion="swing", turns=2),
            dict(id=1, axis=[np.nan, 0, 0]),
            dict(id=1, part="lamp"),
            dict(id=2, pivot="infer"),
            dict(id=2, direction=1),
            dict(id=2, amplitude_degrees=12),
            dict(id=1, phase=float("inf")),
            None,
        ]:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                planning.resolve(rows, [entry])
        for text in ["1,1", "1:stop", "5:bob", "1:spin:10", "1; import sys", "[true]", ""]:
            with self.assertRaises(ValueError):
                planning.resolve(rows, planning.parse_choices(text))
        for value in (
            dict(intent=""),
            dict(auto=False),
            dict(auto=True, intent="hello"),
            dict(auto=True, camera=dict(pan=1)),
            dict(motions=[], loop=dict(fps=0)),
            dict(intent=4),
        ):
            with self.assertRaises(ValueError):
                workflow.options(value)

    def test_request_and_rejection(self):
        rows = parts()
        phrase = "Gently swing the arm and pulse the right lamp. Keep the camera still."
        answer = json.dumps({"intent": phrase})
        self.assertEqual(planning.forward(phrase, answer), phrase)
        self.assertEqual(
            planning.forward(phrase, chr(96) * 3 + "json\n" + answer + "\n" + chr(96) * 3), phrase
        )
        for response in (
            "{}",
            '{"intent":"pulse the right lamp"}',
            '{"intent":"abc","action":"x"}',
            "[]",
            "invalid",
        ):
            with self.assertRaises(ValueError):
                planning.forward(phrase, response)
        self.assertTrue(planning.lock_request(phrase))
        entries = planning.suggested(rows, phrase)
        self.assertEqual([(n["id"], n["motion"]) for n in entries], [(1, "swing"), (2, "glow")])
        self.assertEqual(entries[0]["strength"], 0.6)
        for sep in ("?", "!", ".", ";", ",", "\n", " and ", " while "):
            chosen = planning.suggested(
                rows, "Could the right lamp blink" + sep + " Swing the arm!"
            )
            self.assertEqual([x["motion"] for x in chosen], ["glow", "swing"])
        for brief in (
            "Make three lamps glow.",
            "Make four lamps glow.",
            "Make 19 lamps glow.",
            "Make the arm vanish.",
            "Let the dolphins swim.",
            "Spin the wheel and glow the lamp.",
            "Never pulse the lamp and pulse the lamp.",
            "Swing the arm 11 degrees.",
        ):
            with self.assertRaises(ValueError):
                planning.suggested(rows, brief)

    def test_sentence_timing(self):
        for phrase in [
            "Make a six-second loop at 30 fps. Swing the arm and pulse the right lamp.",
            "Give me a 6s video at 30fps, swing the arm and pulse the lamp!",
            "Swing the arm and pulse the lamp for 6 seconds at 30 frames per second.",
            "6 seconds, 30fps. Swing the arm. Pulse the lamp.",
            "Create a 6-second movie at 30 frames per second with the arm swinging and the light glowing.",
        ]:
            with self.subTest(phrase=phrase):
                recipe = briefing.resolve(dict(intent=phrase), fps=30)
                self.assertEqual(recipe["loop"], dict(seconds=6, fps=30))
                a = workflow.choices(None, parts(), recipe)
                self.assertEqual([(x["id"], x["motion"]) for x in a], [(1, "swing"), (2, "glow")])
        self.assertEqual(
            briefing.resolve(dict(intent="Animate this picture for 2.5 seconds at 24fps.")),
            dict(auto=True, loop=dict(seconds=2.5, fps=24)),
        )
        self.assertEqual(
            briefing.resolve(dict(intent="Only animate the camera for four seconds.")),
            dict(camera_only=True, loop=dict(seconds=4)),
        )
        for text in [
            "Lock the camera.",
            "Don’t move the camera.",
            "No camera movement",
            "Keep the view fixed",
            "Without any parallax",
        ]:
            self.assertTrue(planning.lock_request(text))
        for text in [
            "5s and 7s",
            "Start after 2 seconds",
            "Duration 2 to 5 seconds.",
            "24 FPS and 60fps.",
            "-4 seconds",
            "3.2fps",
            "Use the first 4s.",
            "Animate as a GIF.",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                briefing.resolve(dict(intent="Pulse the light. " + text))
        with self.assertRaises(ValueError):
            briefing.resolve(dict(intent="Swing the arm for four seconds."), seconds=6)
        with self.assertRaises(ValueError):
            briefing.resolve(dict(intent="Pulse the lamp at 25 fps.", loop=dict(fps=30)))
        untouched = {"intent": "Make the three lanterns glow and puff the smoke at the top."}
        self.assertEqual(briefing.resolve(untouched), untouched)

    def test_answer_only_uncertain_slots(self):
        proposals = planning.propose(
            parts(), "Gently swing the arm and pulse the lighthouse. Lock the camera."
        )
        self.assertEqual([q["slot"] for q in revisions.questions(proposals)], [2])
        actions = planning.resolve(parts(), revisions.complete(proposals, "2:glow"))
        self.assertEqual(actions[0]["strength"], 0.6)
        self.assertEqual(actions[1]["motion"], "glow")
        for answer in (
            "",
            "1=1:sway",
            "2",
            "0=2:glow",
            "2=2:glow,2=2:glow",
            "2:unknown",
            "2:glow;stop",
        ):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                revisions.complete(proposals, answer)
        groups = planning.propose(parts(), "Pulse the three lamps.")
        self.assertEqual([q["slot"] for q in revisions.questions(groups)], [2, 3])
        with self.assertRaises(ValueError):
            revisions.complete(groups, "2=4:glow")
        self.assertEqual(len(revisions.complete(groups, "2=4:glow,3=5:glow")), 3)
        one = [
            dict(
                request="Gently swing the arm", options=[dict(id=1, motion="swing")], uncertain=True
            )
        ]
        self.assertEqual(revisions.complete(one, "1"), [dict(id=1, motion="swing", strength=0.6)])

    def test_recipes(self):
        recipe = dict(
            version=1,
            motion=dict(
                select=dict(
                    shape="rigid", attachment="single_pivot", count=1, if_uncertain="review"
                ),
                behavior="oscillate",
                axis="infer",
                pivot="infer",
                amplitude_degrees=8,
                start_at_rest=True,
                cycles=2,
            ),
            loop=dict(seconds=6, fps=24),
            output=dict(aspect_ratio="source", include_editable_scene=True, verify_loop=True),
            camera=dict(movement="gentle_arc", range="test_coverage"),
        )
        workflow.options(recipe)
        rows = parts()
        r = planning.resolve(rows, planning.requested(rows, None, recipe))
        self.assertEqual((r[0]["id"], r[0]["motion"], r[0]["cycles"]), (1, "swing", 2))
        self.assertEqual(planning.requested([rows[0], rows[0]], None, recipe), [])
        with temporary() as temp:
            dst = Path(temp) / "r.json"
            put(dst, recipe)
            self.assertEqual(planning.read_recipe(dst), recipe)
            put(dst, dict(recipe, version=2))
            with self.assertRaises(ValueError):
                planning.read_recipe(dst)

    def test_jobs(self):
        with temporary() as temp:
            root = Path(temp)

            def check():
                return jobs.run(studio.cli(["run", str(root), "--dry-run"]))["job"]

            with self.assertRaises(ValueError):
                check()
            (root / "still one.png").touch()
            self.assertTrue(check()["auto"])
            (root / "request.txt").write_text("Pulse the lamp.", encoding="utf8")
            self.assertEqual(Path(check()["intent_file"]).name, "request.txt")
            (root / "b.jpg").touch()
            with self.assertRaises(ValueError):
                check()
            spec = root / "studio.json"
            put(spec, dict(image="still one.png", project="projects/a", fps=25, seconds=3, arc=0))
            self.assertEqual(check()["fps"], 25)
            self.assertFalse((root / "projects").exists())
            for value in ("../escape", "C:\\outside", "/absolute", "\\\\share\\path", ".", "x:y"):
                put(spec, dict(image="b.jpg", project=value))
                with self.assertRaises(ValueError):
                    check()
            for extra in [
                dict(task="other"),
                dict(task="analyze", seconds=1),
                dict(vision="download"),
                dict(unknown=True),
                dict(intent="x", auto=True),
                dict(fps=True),
                dict(size=[1]),
                dict(intent_file="../../file"),
            ]:
                put(spec, dict(image="b.jpg", **extra))
                with self.assertRaises((ValueError, SystemExit)):
                    check()
            put(spec, dict(task="analyze", image="b.jpg"))
            with self.assertRaises(ValueError):
                jobs.bind(root, "create")
            spec.write_text('{"task":"create","task":"analyze"}', encoding="utf8")
            with self.assertRaises(ValueError):
                check()

    def test_stage_guards(self):
        self.assertEqual(
            routing.decide("Analyze the parts only.", "create", has_preview=True)["task"], "analyze"
        )
        self.assertEqual(
            routing.decide("Animate this photo.", "rm -rf", has_preview=False)["model_action"], None
        )
        for request in [
            "Export my approved take.",
            "Cancel the animation.",
            "Plan only.",
            "Don't render it.",
            "How are you?",
        ]:
            with self.assertRaises(ValueError):
                routing.decide(request, "create", has_preview=False)
        for goal in (
            "How can I export the video?",
            "Don't make a movie right now.",
            "Does this look right? What do you think of my animation?",
            "Avoid saving the movie.",
            "Stop rendering the video.",
            "Maybe make a video.",
            "I don't want an animation.",
            "An animated GIF please.",
            "No longer need the video.",
            "Just explain the export.",
        ):
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                routing.decide(goal, "create", has_preview=True)
        self.assertEqual(
            routing.decide("Show the segmentation results.", "create", has_preview=True)["task"],
            "analyze",
        )
        self.assertEqual(
            routing.decide("Encode the approved preview.", "analyze", has_preview=True)["task"],
            "export",
        )
        for token in ("../take", "z" * 12, 4, None):
            with self.assertRaises(ValueError):
                workflow.take_path(HERE, token)


class Geometry(unittest.TestCase):
    def test_repair_is_blind(self):
        rng = np.random.default_rng(741)
        source = rng.uniform(0, 1, (48, 64, 4)).astype("f")
        hole = np.zeros(source.shape[:2], bool)
        hole[:9, :5] = True
        hole[9:26, 15:32] = True
        secret = source.copy()
        secret[hole] = np.nan
        self.assertEqual(sum(x.numel() for x in repair.learned().parameters()), 721)
        for mode in ("learned", "nearest", "mean"):
            result = repair.restore(secret, hole, mode=mode)
            np.testing.assert_array_equal(result[~hole], source[~hole])
            np.testing.assert_array_equal(result, repair.restore(source, hole, mode=mode))
            self.assertTrue(np.isfinite(result).all())
        with self.assertRaises(ValueError):
            repair.restore(source, np.ones_like(hole))

    def test_border_and_projection(self):
        inner = np.full((110, 90, 3), 135, dtype="u1")
        data = np.pad(inner, ((18, 6), (7, 13), (0, 0)), constant_values=10)
        box = framing.content_box(Image.fromarray(data))
        self.assertEqual((7, 18, 97, 128), box)
        self.assertIsNone(framing.content_box(Image.fromarray(inner)))
        np.testing.assert_allclose(
            framing.remap([0, 0, 1, 1], box, (110, 134)),
            [7 / 110, 18 / 134, 97 / 110, 128 / 134],
            atol=1e-6,
        )
        inside = np.ones((110, 90), bool)
        self.assertEqual(framing.reframe(inside, box, (110, 134)).sum(), inside.sum())

    def test_warps_and_jacobians(self):
        pts = torch.tensor(
            [[-0.12, 0.15, 0.11], [0.14, 0.19, -0.05], [0.32, -0.12, 0.04]], dtype=torch.float64
        )
        identity = torch.eye(3, dtype=pts.dtype)
        for mode in sorted(planning.FLEX - {"glow"}) + ["spine"]:
            for sign in (1, -1):
                effect = dict(
                    motion=mode,
                    strength=0.9,
                    cycles=3,
                    phase=0.36,
                    center=[0, 0, 0],
                    world_size=[1, 0.7],
                    direction=sign,
                )
                if mode == "spine":
                    effect.update(
                        motion="swim", spine=dict(length=1.1, axis=[0.6, 0.8, 0], midpoint=0.1)
                    )

                def warp(x, t):
                    return kinetics.continuous(x, effect, t)

                for phase in (0.0, 1.0):
                    moved, matrix = warp(pts, phase)
                    torch.testing.assert_close(moved, pts, atol=1e-12, rtol=0)
                    torch.testing.assert_close(
                        matrix, identity.expand_as(matrix), atol=1e-12, rtol=0
                    )
                moved, J = warp(pts, 0.183)
                self.assertGreater(float((moved - pts).abs().max()), 1e-5)
                step = 1e-6
                approx = torch.stack(
                    [
                        (warp(pts + step * axis, 0.183)[0] - warp(pts - step * axis, 0.183)[0])
                        / (2 * step)
                        for axis in identity
                    ],
                    -1,
                )
                torch.testing.assert_close(J, approx, atol=1e-7, rtol=1e-6)

    def test_swim_axis_rotates_and_reflects(self):
        y, x = np.indices((58, 88))
        mask = (x > 5) & (x < 80) & (np.abs(y - 28) < (85 - x) * 0.14)
        pts = np.column_stack([x[mask], y[mask]])
        for angle in (0.35, 2.28, 4.3):
            for sign in (-1, 1):
                c, s = np.cos(angle), np.sin(angle)
                R = np.array([[sign * c, -s], [sign * s, c]])
                estimated = spine.estimate(pts @ R.T, mask)
                self.assertGreater(np.dot(estimated["axis"][:2], R[:, 0]), 0.99)

    def test_emitters(self):
        for m in sorted(planning.EFFECT):
            effect = dict(
                motion=m,
                count=120,
                cycles=3,
                seed=11,
                phase=0.5,
                strength=0.8,
                extent=[0.45, 0.3, 0.002],
                origin=[0.1, 0.2, 0.3],
            )
            start = kinetics.plume(effect, 0)
            end = kinetics.plume(effect, 1)
            for a, b in zip(start, end):
                np.testing.assert_allclose(a, b, atol=1.0e-6)
                self.assertTrue(np.isfinite(a).all())
            self.assertTrue((np.linalg.det(start[1]) > 0).all())
            self.assertGreater(np.abs(start[0] - kinetics.plume(effect, 0.162)[0]).max(), 0.001)

    def test_rigid_rebase_and_rest(self):
        for k in sorted(planning.RIG):
            a = assembly.Assembly()
            item = dict(motion=k, cycles=2, phase=0.87, strength=1.0)
            scene.joint_for(a, item, [0.2, 0.1, 0.05], [0, 0, 1], 0.3, 0.2, 1.0, 0)
            for phase in (0.0, 1.0):
                np.testing.assert_allclose(a.joints[0].matrix(phase), np.eye(4), atol=1e-7)
            self.assertGreater(np.abs(a.joints[0].matrix(0.167) - np.eye(4)).max(), 1.0e-4)
        c = Cloud.rgb(
            [[0, 0, 0], [0.3, 0.1, 0]], [0.05, 0.05, 0.05], [0.5, 0.4, 0.3], 0.9, degree=0
        )
        joints = [
            Joint((0, 0, 0), (0, 0, 1), turns=1),
            Joint((0.1, 0, 0), (0, 1, 0), parent=1, swing=15),
        ]
        builder = assembly.Assembly()
        for j in range(2):
            builder.add(c, name=str(j), rig=(joints, [0, 2], None))
        cloud, rig, meta = builder.finish()
        self.assertEqual(len(cloud), 4)
        self.assertEqual(rig[0][3].parent, 3)
        self.assertEqual(rig[1][:, 0].tolist(), [0, 2, 0, 4])
        self.assertEqual(meta["part"].tolist(), [0, 0, 1, 1])
        np.testing.assert_allclose(transforms(rig[0], 0.15)[4], transforms(rig[0], 0.15)[2])
        with self.assertRaises(ValueError):
            assembly.check_rig((joints, [0, 3], None), 2)

    def test_repeat_detections(self):
        import recover

        first = np.zeros((40, 40), bool)
        first[3:30, 5:33] = True
        second = first.copy()
        second[:10] = False
        overlap = np.count_nonzero(second) / np.count_nonzero(first)
        row = dict(name="leaf", origin="detector")
        self.assertTrue(recover.same_part(second, row, dict(label="leaf"), first, overlap))
        self.assertFalse(recover.same_part(second, row, dict(label="branch"), first, overlap))
        self.assertFalse(
            recover.same_part(second, dict(row, origin="mask"), dict(label="leaf"), first, overlap)
        )

    def test_reserved_children(self):
        m = np.zeros((96, 96), bool)
        m[20:70, 20:70] = True
        little = np.zeros_like(m)
        little[32:39, 34:41] = True
        z = np.full(m.shape, 0.5, "f")
        rgb = np.repeat(z[..., None], 3, axis=2)
        layers = [dict(id=1, motion="swing", strength=1), dict(id=2, motion="glow", strength=1)]
        with self.assertRaises(ValueError):
            scene.prepare(None, layers, rgb, z, [m, little], 0.69, "nearest")
        layers[1]["parent"] = 1
        _, _, _, bound, hole, _ = scene.prepare(None, layers, rgb, z, [m, little], 0.69, "nearest")
        self.assertFalse((bound[0][1] & bound[1][1]).any())
        self.assertTrue(hole[little].all())


class RoundTrip(unittest.TestCase):
    def test_delivery_and_corruption(self):
        if SOURCE is None:
            self.skipTest("Optional --source for an end-to-end local image test")
        with temporary() as temp:
            root = Path(temp)
            run = root / "p"
            run.mkdir()

            def go(*args):
                a = studio.cli([str(x) for x in args])
                return a.action(a)

            base = [
                "create",
                SOURCE,
                run,
                "--select",
                "1:glow",
                "--vision",
                "off",
                "--size",
                "160",
                "--analysis-size",
                "192",
                "--arc",
                "0",
                "--seconds",
                "1.5",
                "--fps",
                "16",
                "--crf",
                "4",
            ]
            info = go(*base)
            self.assertEqual(info["verified"]["frames"], 24)
            self.assertEqual(info["arc"], 0)
            self.assertFalse(info["cached_analysis"])
            take = Path(info["directory"])
            self.assertEqual(studio.model_path(run), take / "scene.ply")
            self.assertTrue((take / "parts.png").is_file())
            replay = go(*base)
            self.assertTrue(
                replay["cached_analysis"] and replay["cached_preview"] and replay["cached_export"]
            )
            again = go("export", run, "--verify")
            self.assertEqual(again["movie"], info["movie"])
            self.assertEqual(get(take / "recipe.json")["loop"], dict(seconds=1.5, fps=16))
            with self.assertRaises(ValueError):
                go("analyze", SOURCE, run, "--vision", "off", "--analysis-size", "191")
            prior = get(run / "current.json")
            with self.assertRaises(workflow.NeedsReview) as caught:
                go("preview", run, "--intent", "Swing the invisible door.")
            self.assertEqual(caught.exception.report["status"], "review")
            self.assertTrue(Path(caught.exception.report["sheet"]).is_file())
            self.assertEqual(get(run / "current.json"), prior)
            token = caught.exception.report["review_id"]
            self.assertEqual(len(caught.exception.report["unresolved"]), 1)
            with self.assertRaises(ValueError):
                go("resolve", run, "1:glow", "--review-id", "stale")
            with self.assertRaises(ValueError):
                go("resolve", run, "1:glow", "--finish")
            sample = go("resolve", run, "1:glow", "--review-id", token, "--dry-run")
            self.assertEqual(sample["recipe"]["motions"][0]["motion"], "glow")
            self.assertEqual(get(run / "current.json"), prior)
            with self.assertRaises(workflow.NeedsReview) as pending:
                go(
                    "create",
                    SOURCE,
                    run,
                    "--vision",
                    "off",
                    "--analysis-size",
                    "192",
                    "--intent",
                    "Pulse the imaginary beacon. Lock the camera. Make a 1.5 second loop at 16 fps.",
                    "--size",
                    "160",
                    "--crf",
                    "4",
                )
            token = pending.exception.report["review_id"]
            approved = go("resolve", run, "1:glow", "--review-id", token, "--finish")
            self.assertEqual(approved["resolved_review"], token)
            self.assertEqual(approved["arc"], 0)
            self.assertEqual(approved["verified"]["width"], 160)
            self.assertEqual(approved["verified"]["frames"], 24)
            requested = get(Path(approved["directory"]) / "latest.json")["requested"]
            self.assertEqual(requested["crf"], 4)
            proof = get(Path(approved["verification"]))
            attempts = proof["compression_retries"]
            self.assertEqual((attempts[0] if attempts else approved["encoding"])["crf"], 4)
            self.assertEqual(approved["encoding"], proof["encoding"])
            if approved["encoding"].get("crf") != 0:
                self.assertLessEqual(proof["same_adjacent"], proof["raw_same_adjacent"])
            with self.assertRaises(ValueError):
                go("resolve", run, "1:glow", "--review-id", token)
            with self.assertRaises(ValueError):
                go("preview", run, "--auto", "--arc", "0")
            arc = go("preview", run, "--auto", "--size", "160")
            self.assertTrue(arc["camera_only"])
            self.assertEqual(arc["quality"]["motion_fraction"], 0)
            self.assertTrue(get(Path(arc["directory"]) / "recipe.json")["camera_only"])
            from_words = go(
                "create",
                SOURCE,
                run,
                "--intent",
                "Only move the camera for 1.25 seconds at 16 fps.",
                "--vision",
                "off",
                "--size",
                "160",
                "--analysis-size",
                "192",
            )
            self.assertTrue(from_words["camera_only"])
            self.assertEqual(from_words["verified"]["frames"], 20)
            self.assertEqual(from_words["interpreted"]["loop"]["fps"], 16)
            with (take / "rig.npz").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                go("export", run, "--take", info["take"])
            with (run / "depth.npy").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                go("preview", run, "--select", "1:glow")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args, rest = parser.parse_known_args()
    SOURCE = args.source
    torch.set_num_threads(min(4, torch.get_num_threads()))
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
