"""Independent checks on the frozen public trajectories and held-back diagnoses."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from experiments.forecast.audit import audit, frozen_id
from experiments.forecast.diagnostic import consistency, distribution
from experiments.forecast.policy import ARMS, match
from experiments.forecast.report import tables, render
from experiments.forecast.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"forecast"
TRIAL = HERE/"evidence"/"trial.json"


class ForecastEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_rebuild_outputs(self):
        count = audit(self.data)
        self.assertEqual(count["paths"], 30)
        self.assertGreaterEqual(count["online_requests"], 210)
        self.assertEqual(count["updates"], 20)
        self.assertEqual(count["source_pairs"], 20)
        for name, rows, length in zip(("paired", "attempts", "forecasts"), tables(self.data),
                                      (10, 120, 20), strict=True):
            self.assertEqual(len(rows), length)
            self.assertEqual((HERE/(name+".csv")).read_bytes(), render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(), build(TRIAL).encode())

    def test_observed_outcomes_and_offline_diagnostic(self):
        paired, _, rows = tables(self.data)
        counts = audit(self.data)
        self.assertEqual((counts["tested_predictions"], counts["accurate_self_checks"]), (7, 3))
        for arm, expected in {"D": (9, 2, 1, 59.629), "P": (7, 2, 2, 61.118),
                              "R": (7, 2, 2, 59.339)}.items():
            totals = [sum(r[arm+"_"+field] for r in paired)
                      for field in ("retests", "rescued", "rescued_promoted", "final_mse")]
            self.assertEqual((*totals[:3], round(totals[3]/len(paired), 3)), expected)
        self.assertEqual(consistency(rows), {
            "conflicts": 13, "raw": {"correct": 5, "pass_hits": 2},
            "consistent": {"correct": 14, "pass_hits": 0},
            "reject_all": {"correct": 16, "pass_hits": 0},
        })

    def test_random_conditional_reference(self):
        self.assertEqual(distribution([(0, 2), (1, 3), (1, 2)]),
                         [Fraction(1,3), Fraction(1,2), Fraction(1,6)])
        _, rows, _ = tables(self.data)
        for k in ARMS:
            choices = [(r["passable"], r["n_options"]) for r in rows
                       if r["arm"] == k and r["slot"] == "explorer"]
            self.assertEqual(len(choices), 20)
            self.assertEqual(distribution(choices), [Fraction(n,16) for n in (1,4,6,4,1)])

    def test_gate_and_condition_predictions_are_different(self):
        p = dict(conditions={"gain":"消失"}, expected="通过")
        self.assertEqual(match(p, ["region_1"]), "不符")
        self.assertEqual(match(dict(p, expected="拒绝"), ["region_1"]), "吻合")
        self.assertEqual(match(dict(p, expected="拒绝"), ["gain"]), "不符")
        self.assertEqual(match(None, []), "未复试")

    def test_only_real_retests_enter_the_review_denominator(self):
        counts = audit(self.data)
        _, attempts, rows = tables(self.data)
        trials = [r for r in attempts if r["arm"] == "P" and r["retest"]]
        self.assertEqual(len(trials), counts["tested_predictions"])
        self.assertEqual(sum(r["judgment_correct"] for r in trials), counts["accurate_self_checks"])
        self.assertTrue(all(r["judgment_correct"] == "" for r in rows if not r["P_retest"]))
        self.assertTrue(all(not r["retest"] for r in attempts if r["slot"] == "anchor"))

    def test_diagnostics_cannot_be_recast_as_predictions(self):
        for case in ("basis", "after", "missing", "control"):
            data = deepcopy(self.data)
            d = data["seeds"][0]
            if case == "basis":
                d["forecasts"][0]["basis"] += "changed"
            elif case == "after":
                d["revisions"][1]["revision"] += "changed"
            elif case == "missing":
                d["forecasts"].pop()
            else:
                d["arms"]["R"]["logical_fits"] += 1
            data["pins"][str(d["seed"])]["sha256"] = frozen_id(d)
            with self.subTest(case=case), self.assertRaises(ValueError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
