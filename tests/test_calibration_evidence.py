"""Check the 40 new paths, including time of feedback and diagnostic denominators."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.ablation.audit import identifier
from experiments.calibration.audit import audit
from experiments.calibration.diagnostic import contrasts, diagnostics
from experiments.calibration.policy import ARMS
from experiments.calibration.report import tables, render, first_round_pairs, numeric_mae
from experiments.calibration.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"calibration"
TRIAL = HERE/"evidence"/"trial.json"


class CalibrationEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_frozen_paths(self):
        counts = audit(self.data)
        for key, value in dict(paths=40, online_requests=280, outer_fits=58, updates=80,
                               tested_predictions=26, verifier_cards=14, wrong_predictions=15,
                               detected_errors=6, located_errors=3, same_initial_prompts=60,
                               same_initial_actions=60, matched_first_paths=20).items():
            self.assertEqual(counts[key], value)

    def test_reproduce_public_report(self):
        for name, rows, length in zip(("paired", "attempts", "forecasts"), tables(self.data),
                                      (10, 160, 80), strict=True):
            self.assertEqual(len(rows), length)
            self.assertEqual((HERE/(name+".csv")).read_bytes(), render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(), build(TRIAL).encode())

    def test_effects_and_common_first_errors(self):
        paired, rows, predictions = tables(self.data)
        for k, expected in zip(ARMS, [(5,0,4,2,1), (7,2,6,4,2), (7,1,2,0,0), (7,1,3,0,0)], strict=True):
            result = tuple(sum(r[k+"_"+field] for r in paired)
                           for field in ("retests", "rescued", "errors", "detected", "localized"))
            self.assertEqual(result, expected)
        for tag, n in (("C", 2), ("N", 0)):
            matches = first_round_pairs(rows, tag)
            self.assertEqual(len(matches), 10)
            self.assertEqual(sum(a["retest"] for a, _ in matches), 2)
            self.assertEqual(sum(a["true_judgment"] == "不符" for a, _ in matches), n)
        numbers = numeric_mae([p for p in predictions if p["arm"] == "N1"])
        self.assertAlmostEqual(numbers["region"]["worse"], 3.6)
        self.assertEqual(numbers["gain"]["n"], 11)

    def test_diagnostics_do_not_assign_credit_before_treatment(self):
        groups = contrasts(self.data)
        changed = [(p["seed"], p["first_card"], p["same_prompt_at_first_change"])
                   for p in groups["C"] if p["different_second"]]
        self.assertEqual(changed, [(32, True, False), (35, False, True)])
        self.assertFalse(any(p["different_second"] for p in groups["N"]))
        details = diagnostics(self.data)
        for k in ("N0", "N1"):
            self.assertEqual(details[k]["global_inconsistent"], 10)
            self.assertEqual(details[k]["global_n"], 11)
            self.assertEqual(details[k]["pass_hit"], 1)

    def test_corruption_detected_even_with_recomputed_pin(self):
        for case in ("early", "diff", "estimate", "relabel"):
            data = deepcopy(self.data)
            d = data["seeds"][2]
            if case == "early":
                d["revisions"]["C0"][0]["feedback"] = d["revisions"]["C1"][0]["feedback"]
            elif case == "diff":
                d["revisions"]["N1"][1]["feedback"]["rejection_diff"] = 0
            elif case == "estimate":
                d["forecasts"]["N1"][0]["numbers"]["gain"]["worse"] = 5
            else:
                d["revisions"]["N1"][1]["error_site"] = "两者错"
            data["pins"][str(d["seed"])]["sha256"] = identifier(d)
            with self.subTest(case=case), self.assertRaises(ValueError):
                audit(data)
