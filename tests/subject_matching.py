"""Tests of general noun grounding, evidence limits and rigid assemblies."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splat-studio/scripts"))
import runtime  # noqa: E402

runtime.configure()
import numpy as np  # noqa: E402
import planning  # noqa: E402
import subjects  # noqa: E402


def region(name, idx=1, motion="spin", origin="detector"):
    return dict(
        id=idx,
        name=name,
        motion=motion,
        origin=origin,
        quality=0.85,
        centroid=[0.49, 0.41],
        border=0,
        color="dark",
        area=0.1,
        fill=0.3,
        largest=1,
        box=[0.29, 0.21, 0.69, 0.61],
        hints=[dict(label=name, gap=0, motion=motion)],
        agreement=True,
        separation=2.5,
        detection=dict(label=name, score=0.5, requested=True),
    )


class Grounding(unittest.TestCase):
    def test_keeps_content_and_drops_control_words(self):
        self.assertEqual(
            subjects.subject("Could the biggest iron gear on the left rotate slowly?"),
            "iron gear",
        )
        self.assertEqual(subjects.subject("Have both paper birds drift"), "paper bird")
        self.assertEqual(subjects.subject("Let the upper tree sway"), "")
        self.assertEqual(subjects.subject("The ocean surface should ripple"), "")
        self.assertEqual(subjects.subject("Make the lamp blink twice"), "")
        self.assertEqual(subjects.subject("Gently move the toy's bell"), "toy bell")
        self.assertEqual(subjects.subject("Move the bell of the toy"), "toy bell")
        self.assertEqual(subjects.subject("Swing the clock hand"), "clock hand")
        self.assertEqual(subjects.subject("Swing the left-hand bell"), "")
        self.assertEqual(subjects.label_head("a leafy plant"), {"plant"})

    def test_detector_prompt_is_not_verification(self):
        for name in ("gear", "a wheel", "iron gear"):
            with self.assertRaises(ValueError):
                planning.suggested([region(name)], "Spin the iron gear.")
        candidate = region("gear")
        candidate["subjects"] = {"iron gear": dict(rank=0.44)}
        self.assertEqual(planning.suggested([candidate], "Spin the iron gear.")[0]["id"], 1)
        with self.assertRaises(ValueError):
            planning.suggested([candidate], "Spin the plastic gear.")

    def test_queried_categories_need_agreement(self):
        row = region("wheel")
        row["subjects"] = {"ceramic wheel": dict(rank=1.2)}
        row["hints"] = [dict(label="a support", motion="still", gap=0)]
        row["agreement"] = False
        with self.assertRaises(ValueError):
            planning.suggested([row], "Spin the ceramic wheel.")
        row["hints"] = [dict(label="a rotating machine", motion="spin", gap=0)]
        row["agreement"] = True
        self.assertEqual(planning.suggested([row], "Spin the ceramic wheel.")[0]["id"], 1)

    def test_user_annotations_are_local_evidence(self):
        row = region("round clock face", origin="mask")
        self.assertEqual(planning.suggested([row], "Spin the clock face.")[0]["motion"], "spin")
        with self.assertRaises(ValueError):
            planning.suggested([row], "Spin the clock dial.")

    def test_an_unknown_class_needs_crop_evidence(self):
        item = region("a living creature", motion="breathe")
        with self.assertRaises(ValueError):
            planning.suggested([item], "Let the rabbit breathe.")
        item["subjects"] = {"rabbit": dict(rank=0.65)}
        self.assertEqual(planning.suggested([item], "Let the rabbit breathe.")[0]["id"], 1)

    def test_secondary_word_does_not_replace_the_requested_category(self):
        row = region("window", motion="glow")
        row["subjects"] = {"street lamp": dict(rank=1.2)}
        with self.assertRaises(ValueError):
            planning.suggested([row], "Pulse the street lamp.")
        row["hints"][0]["label"] = "a glowing lamp"
        self.assertEqual(planning.suggested([row], "Pulse the street lamp.")[0]["id"], 1)

    def test_part_within_a_larger_owner(self):
        parent = region("vehicle", motion="slide")
        parent.update(area=0.23, box=[0.1, 0.1, 0.8, 0.8])
        child = region("wheel", 2)
        child.update(area=0.02, box=[0.4, 0.32, 0.55, 0.50])
        outside = region("wheel", 3)
        outside.update(area=0.02, centroid=[0.85, 0.6], box=[0.79, 0.55, 0.91, 0.65])
        rows = [parent, child, outside]
        subjects.named_parts(rows, ["vehicle wheel", "toy wheel"])
        self.assertNotIn("subjects", outside)
        self.assertNotIn("toy wheel", child["subjects"])
        self.assertEqual(child["subjects"]["vehicle wheel"]["owner"], 1)
        self.assertEqual(planning.suggested(rows, "Spin the vehicle wheel.")[0]["id"], 2)

    def test_image_retrieval_needs_absolute_and_relative_support(self):
        import torch

        # Controlled feature vectors test both decision boundaries independently.
        from types import SimpleNamespace

        queries = np.array([[1.0, 0.0, 0.0]])
        labels = np.array([[0.0, 1.0, 0.0]])
        net = SimpleNamespace(logit_scale=torch.tensor(np.log(100.0)))
        visual = SimpleNamespace(
            vocabulary=lambda path: (None, labels),
            label_model=lambda path: (net, None),
            encode_words=lambda path, text: queries,
        )
        rows = [region("wheel", i + 1) for i in range(3)]
        features = np.array([[0.06, 0.02, 0.99], [0.10, 0.16, 0.98], [0.12, 0.11, 0.98]])
        with patch.dict(sys.modules, {"vision": visual}):
            subjects.apply(rows, features, None, ["metal wheel"])
            self.assertNotIn("subjects", rows[0])
            self.assertNotIn("subjects", rows[1])
            self.assertIn("metal wheel", rows[2]["subjects"])
            for bad in (features[1:], features * np.nan):
                with self.assertRaises(ValueError):
                    subjects.apply(rows, bad, None, ["metal wheel"])

    def test_coaxial_fragments_and_unrelated_objects(self):
        rows = [region("blades"), region("blades", 2), region("blades", 3)]
        for r in rows:
            r["subjects"] = {"steel blade": dict(rank=0.7)}
        rows[0]["subjects"]["steel blade"]["rank"] = 0.15
        rows[1]["subjects"]["steel blade"]["rank"] = 1.5
        y, x = np.indices((100, 100))
        whole = ((abs(x - 50) < 4) & (abs(y - 50) < 32)) | (
            (abs(y - 50) < 4) & (abs(x - 50) < 32)
        )
        tip = whole & (y < 43)
        outside = (x < 10) & (y < 10)
        subjects.opposing_parts(rows, [whole, tip, outside])
        self.assertEqual(rows[0]["rotating_components"], [2])
        plain = planning.propose(rows, "Spin the blades.")[0]["options"]
        self.assertEqual({p["id"] for p in plain}, {1, 3})
        whole_unit = planning.propose(rows, "Rotate the propeller.")[0]["options"]
        self.assertEqual({p["id"] for p in whole_unit}, {1, 3})
        self.assertIn(
            2, {p["id"] for p in planning.propose(rows, "Spin a blade.")[0]["options"]}
        )
        candidates = planning.propose(rows, "Spin the steel blades.")[0]["options"]
        self.assertEqual({p["id"] for p in candidates}, {1, 3})
        self.assertEqual(planning.suggested(rows, "Spin one steel blade.")[0]["id"], 2)

    def test_no_opposite_support_does_not_claim_a_parent(self):
        rows = [region("wheel"), region("wheel", 2)]
        for r in rows:
            r["subjects"] = {"metal wheel": dict(rank=0.8)}
        mask = np.zeros((50, 50), bool)
        mask[:, 21:24] = True
        piece = mask.copy()
        piece[12:] = False
        subjects.opposing_parts(rows, [mask, piece])
        self.assertNotIn("rotating_components", rows[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
