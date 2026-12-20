"""Reconcile the six-pair replay with the frozen pilot, without fitting models."""
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean
import unittest


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results"
SCORES = ROOT / "experiments" / "feature_controls" / "scores.csv"
ORDER = ("loading", "overlap", "interface", "radial")
PAIRS = ["+".join(pair) for pair in combinations(ORDER, 2)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FeatureControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with SCORES.open(encoding="utf-8-sig", newline="") as stream:
            data = csv.DictReader(stream)
            cls.columns = data.fieldnames
            cls.rows = list(data)
        with SCORES.with_name("search.csv").open(encoding="utf-8-sig", newline="") as stream:
            cls.search = list(csv.DictReader(stream))
        with SCORES.with_name("folds.csv").open(encoding="utf-8-sig", newline="") as stream:
            cls.folds = list(csv.DictReader(stream))

    def test_development_seeds_and_pairs(self):
        self.assertEqual([r["seed"] for r in self.rows], ["0", "1", "2", "mean"])
        self.assertEqual(self.rows[-1]["rule_set"], "")
        self.assertEqual([k for k in self.columns if "+" in k], PAIRS)
        for row in self.rows:
            self.assertNotIn(None, row)
            for key in PAIRS:
                score = float(row[key])
                self.assertTrue(math.isfinite(score) and score >= 0, (row["seed"], key))

    def test_replay_uses_frozen_actions(self):
        pilot = {str(r["seed"]): r for r in read_json(PILOT / "summary.json")["runs"]}
        for row in self.rows[:-1]:
            seed = row["seed"]
            with self.subTest(seed=seed):
                folder = PILOT / "evidence" / f"seed-{seed}"
                frozen = read_json(folder / "frozen.json")
                trace = read_json(folder / "adaptive" / "trace.json")
                actions = [step["action"] for step in trace[:2]]
                self.assertEqual(actions, frozen["adaptive"]["policy"])
                pair = "+".join(k for k in ORDER if k in actions)
                self.assertIn(pair, PAIRS)
                self.assertEqual(row["rule_set"], pair)
                self.assertEqual(row["canonical_rule"], row[pair])
                self.assertCountEqual(frozen["fixed"]["policy"], ["overlap", "loading"])
                self.assertEqual(row["canonical_strong"], row["loading+overlap"])
                self.assertAlmostEqual(float(row["original_fixed"]), pilot[seed]["fixed"])
                self.assertAlmostEqual(float(row["original_rule"]), pilot[seed]["adaptive"])

    def test_uniform_expectation_and_column_means(self):
        for row in self.rows:
            with self.subTest(seed=row["seed"]):
                expected = fmean(float(row[k]) for k in PAIRS)
                self.assertAlmostEqual(float(row["uniform_expectation"]), expected, places=10)
        for key in self.columns:
            if key not in ("seed", "rule_set"):
                with self.subTest(column=key):
                    expected = fmean(float(r[key]) for r in self.rows[:-1])
                    self.assertAlmostEqual(float(self.rows[-1][key]), expected, places=10)

    def test_search_selects_minimum_oof_before_holdout(self):
        self.assertEqual([r["seed"] for r in self.search], ["0", "1", "2", "mean"])
        self.assertEqual(self.search[-1]["selected_pair"], "")
        self.assertEqual([k for k in self.search[0] if k.startswith("oof_")],
                         ["oof_" + pair for pair in PAIRS])
        for row, scores in zip(self.search[:-1], self.rows[:-1]):
            with self.subTest(seed=row["seed"]):
                self.assertEqual(row["seed"], scores["seed"])
                oof = {pair: float(row["oof_" + pair]) for pair in PAIRS}
                self.assertTrue(all(math.isfinite(v) and v >= 0 for v in oof.values()))
                selected = min(PAIRS, key=oof.get)
                self.assertEqual(row["selected_pair"], selected)
                self.assertAlmostEqual(float(row["selected_oof"]), oof[selected], places=10)
                self.assertEqual(int(row["ensemble_fits"]), 6 * 3 + 1)
                self.assertAlmostEqual(float(row["holdout"]), float(scores[selected]), places=10)
        for key in self.search[-1]:
            if key not in ("seed", "selected_pair"):
                with self.subTest(column=key):
                    mean = fmean(float(r[key]) for r in self.search[:-1])
                    self.assertAlmostEqual(float(self.search[-1][key]), mean, places=10)

    def test_weighted_fold_errors_match_oof(self):
        self.assertEqual(len(self.folds), 9)
        for search in self.search[:-1]:
            seed = search["seed"]
            folds = [r for r in self.folds if r["seed"] == seed]
            with self.subTest(seed=seed):
                self.assertCountEqual([r["fold"] for r in folds], ["1", "2", "3"])
                counts = [int(r["n"]) for r in folds]
                self.assertCountEqual(counts, [153, 152, 152])
                for row in folds:
                    delta = float(row["radial"]) - float(row["loading"])
                    self.assertAlmostEqual(float(row["radial_minus_loading"]), delta, places=10)
                for key, pair in (("loading", "loading+overlap"), ("radial", "overlap+radial")):
                    weighted = fmean([float(r[key]) for r in folds], weights=counts)
                    self.assertAlmostEqual(weighted, float(search["oof_" + pair]), places=10)
                if seed == "1":
                    deltas = [float(r["radial_minus_loading"]) for r in folds]
                    self.assertEqual(sum(d > 0 for d in deltas), 2)
                    self.assertEqual(sum(d < 0 for d in deltas), 1)
                    self.assertLess(fmean(deltas, weights=counts), 0)


if __name__ == "__main__":
    unittest.main()
