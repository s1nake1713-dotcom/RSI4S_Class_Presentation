"""Regression tests for the two public MAT_05 trials, using no model or samples."""
from collections import Counter
import statistics
import unittest

from experiments.verified import report


class VerifiedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = report.paired()

    def test_csv_and_generation_counts(self):
        self.assertEqual(report.render(self.rows),
                         (report.HERE / "paired.csv").read_text(encoding="utf-8"))
        for row in self.rows:
            for arm in report.ARMS:
                self.assertEqual(row[arm+"_status"], "ok")
                self.assertEqual(row[arm+"_requests"], 0 if arm == "rule" else 6)
                self.assertEqual(row[arm+"_retries"], 0)

    def test_constraint_failure_and_fallback(self):
        raw = report.HERE / "evidence" / "raw"
        audit = report.read(raw / "parent-audit.json")
        causes = Counter()
        for seed in report.SEEDS:
            parent = audit[str(seed)]
            self.assertTrue(parent["finite"] and not parent["pass"])
            self.assertLess(parent["min_prediction"], 2.)
            example = report.read(raw / f"cell-{seed}.json")
            for check in example["checks"]:
                causes.update(check["failures"])
                if "refit" in check["failures"]:
                    self.assertLess(check["refit"]["min_prediction"], 2.)
        self.assertEqual(causes, {"refit": 14, "gain": 6})
        for row in self.rows[:5]:
            for arm in ("cell", "enhanced", "rule"):
                self.assertEqual(row[arm+"_final"], "base")

    def test_selection_and_cost(self):
        bounded = self.rows[5:]
        for arm, expected, fits in zip(report.ARMS, [72.33, 69.59, 67.40, 67.40],
                                       [45, 450, 562, 584], strict=True):
            mean = statistics.fmean(r[arm+"_final_mse"] for r in bounded)
            self.assertAlmostEqual(mean, expected, places=2)
            self.assertEqual(sum(r[arm+"_logical_fits"] for r in bounded), fits)
        for row in bounded:
            self.assertEqual(row["enhanced_final_mse"], row["anchor_mse"])
            self.assertEqual(row["rule_final_mse"], row["anchor_mse"])
            self.assertEqual(row["enhanced_final"], "loading+overlap")
            path = report.HERE / "evidence" / "bounded" / f"enhanced-{row['seed']}.json"
            evidence = report.read(path)["frozen"]["evidence"]
            self.assertEqual(list(evidence[-1]["eligible"]), ["loading+overlap"])
        self.assertEqual([r["seed"] for r in bounded if r["cell_final"] != r["enhanced_final"]], [10])
        self.assertEqual([r["seed"] for r in bounded
                          if r["original_final_mse"] < r["enhanced_final_mse"]], [14])

    def test_comparison_reference_in_seed_10(self):
        record = report.read(report.HERE / "evidence" / "bounded" / "enhanced-10.json")
        tests = {c["parent"]: c for c in record["checks"] if c["candidate"] == "loading+overlap"}
        self.assertEqual(tests["overlap"]["failures"], ["region_1"])
        self.assertEqual(tests["overlap"]["review"]["groups"]["1"]["worse"], 6)
        self.assertEqual(tests["base"]["failures"], [])
        self.assertEqual(tests["base"]["stage"], "anchor_check")


if __name__ == "__main__":
    unittest.main()
