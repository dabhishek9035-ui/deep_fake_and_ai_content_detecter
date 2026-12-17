"""Offline tests for the editor. No model downloads and no GPU required."""
import json
from pathlib import Path
import random
import unittest

from training.humanizer.data import align_modern, anchors, eligible
from training.humanizer.rewrite import audit, load_model
from training.humanizer import challenge, guard, paired, practice

ROOT = Path(__file__).resolve().parents[1] / "training" / "humanizer"


class HumanizerTests(unittest.TestCase):
    def test_target_edit_requires_meaningful_overlap(self):
        output = dict(removed=True, issues=[], edit_f1=0.4)
        self.assertTrue(paired.passed(output))
        for change in (dict(removed=False),dict(issues=["numbers"]),dict(edit_f1=0.1)):
            self.assertFalse(paired.passed({**output,**change}))
        identical = paired.paired_interval([0]*10)
        self.assertEqual(identical, dict(delta=0, low=0, high=0))

    def test_practice_and_evaluation(self):
        rows = [dict(src=a, tgt=b) for _,a,b in practice.scenarios(random.Random(493))]
        self.assertGreater(len(rows), 600)
        challenge.validate_splits(rows, challenge.DEVELOPMENT, challenge.TEST)
        for row in rows + challenge.DEVELOPMENT + challenge.TEST:
            self.assertEqual(guard.guarded(row["src"],row["tgt"]), (row["tgt"],[]))
        with self.assertRaises(ValueError):
            challenge.validate_splits(challenge.TEST, [], challenge.TEST)

    def test_guard_separates_length_and_semantics(self):
        long = "In order to make a determination as to whether the change was effective, we conducted a comparison of both versions."
        short = "To determine whether the change was effective, we compared both versions."
        self.assertEqual(guard.guarded(long,short), (short,[]))
        self.assertIn("length",guard.inspect_edit(long,"We agreed."))
        src = "At roughly noon on Friday it might rain."
        self.assertIn("hedges",guard.inspect_edit(src,src.replace("roughly ","")))
        self.assertIn("years_months",guard.inspect_edit(src,src.replace("Friday","Tuesday")))
        self.assertIn("qualifiers",guard.inspect_edit(src,src.replace("might","will")))
        src2 = long+"\n\n"+src
        self.assertEqual(guard.guarded(src2,short+"\n\n"+src.replace("might","will")),
                         (short+"\n\n"+src,["qualifiers"]))
        self.assertEqual(guard.guarded(src2,short+" "+src),(src2,["layout"]))

    def test_v2_notebook(self):
        path = ROOT / "continue_humanizer_v2.ipynb"
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        for cell in cells[1:]:
            source = cell["source"]
            if source[0].startswith("%%writefile "):
                name = source[0].split()[1]
                source = source[1:]
                self.assertEqual("".join(source), (ROOT/name).read_text(encoding="utf8").rstrip())
            compile("".join(source),cell["id"],"exec")

    def test_bad_strength_rejected_before_download(self):
        for scale in (-0.1, 1.1, float("nan")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                load_model("missing", strength=scale)

    def test_qualifiers_numbers_and_quote_guards(self):
        src = 'The director said "Wait until Friday." Up to 12 people may join the team.'
        self.assertEqual(audit(src, src), [])
        self.assertIn("numbers", audit(src, src.replace("12", "13")))
        self.assertIn("quotes", audit(src, src.replace("Friday", "Sunday")))
        self.assertIn("qualifiers", audit(src, src.replace("may", "will")))
        self.assertIn("negation", audit(src, src.replace("may", "may not")))
        self.assertIn("links", audit(src, src + " https://example.org"))
        self.assertIn("paragraphs", audit(src, src.replace(" Up", "\n\nUp")))
        self.assertEqual(anchors("isn't")["negation"], anchors("is not")["negation"])

    def test_source_filters(self):
        source = "Due to the fact that it was raining, the team left the field early on Sunday."
        revised = "Because it was raining, the team left the field early on Sunday."
        self.assertTrue(eligible(source, revised))
        self.assertFalse(eligible(source, revised.replace("left", "never left")))
        self.assertFalse(eligible(source, source))
        self.assertFalse(eligible(source, revised + " <|im_end|>"))

    def test_alignment_rejects_inconsistent_fact(self):
        source = ("The field team received the delivery of 30 boxes on Monday. "
                  "As a result of the rain, the team moved the supplies from the loading dock into the main warehouse before noon.")
        target = ("The field team received 20 boxes on Monday. "
                  "Because of the rain, the team moved the supplies from the loading dock into the main warehouse before noon.")
        pairs = list(align_modern({"input": source, "output": target}))
        self.assertEqual(len(pairs), 1)
        self.assertNotIn("30 boxes", pairs[0][0])
        self.assertNotIn("20 boxes", pairs[0][1])

    def test_colab_sources_match(self):
        self.check_notebook("train", "", ("data.py", "train.py", "strength.py"))

    def test_demo_sources_match(self):
        self.check_notebook("try", "verity_local_editor/", ("data.py", "train.py", "strength.py", "guard.py", "rewrite.py"))

    def check_notebook(self, action, directory, modules):
        notebook = json.loads((ROOT / f"{action}_humanizer_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code" and not cell["source"][0].startswith("%%"):
                compile("".join(cell["source"]), cell["id"], "exec")
        for name in modules:
            cells = ["".join(c["source"][1:]) for c in notebook["cells"]
                     if c["source"][0].strip() == f"%%writefile {directory}{name}"]
            self.assertEqual(cells, [(ROOT / name).read_text(encoding="utf-8").rstrip()])
