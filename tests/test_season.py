"""Offline checks for time accounting, public-only selection and numeric contracts."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from research.season_brain import REQUEST, Researcher, prepare
from research.season_lab import ams, evaluate_h, ranked
from research.season_search import configs, fixed

if sys.platform.startswith("linux"):
    from research.season import best_of, eligible, save
    from research.season_seal import health, inspect_arm, write_submission


class Capture:
    def __init__(self):
        self.prompts = []

    def generate(self, role, msg, **options):
        self.prompts.append((role, msg, options["prefix"]))
        return "0.12" if options["prefix"] == "0." else "hypothesis from the data"


class OpenQuestions(unittest.TestCase):
    def test_model_names_absent_at_start(self):
        for task in "VH":
            capture = Capture()
            agent = Researcher(task, capture, "statistics", 123)
            plan = agent.plan()
            row = dict(id=1, repairs=[])
            agent.propose(row, [], plan, 1000)
            prompts = str(capture.prompts) + REQUEST[task]
            self.assertNotRegex(prompts.lower(), r"xgboost|xgbclass|ridge|lasso|linearregression|forest|mlp|boosting")
            self.assertNotIn("3.64", prompts)
            self.assertNotIn("3.49038", prompts)
            self.assertIn("hypothesis", prompts)
            if task == "H":
                self.assertEqual(row["fraction"], .12)

    def test_only_named_api_is_imported(self):
        text = prepare("def contest(X,Y,Q):\n    m=Ridge()\n    return m.fit(X,Y).predict(Q)", "V")
        self.assertIn("import Ridge", text)
        self.assertNotIn("XGB", text)
        with self.assertRaises(ValueError):
            prepare("def contest(X,Y,Q):\n    return f(n_estimators=401)", "V")
        with self.assertRaises(ValueError):
            prepare("def contest(X,Y,Q):\n    return f(n_jobs=-1)", "V")

    def test_independent_search_is_reproducible(self):
        for task in "HV":
            a, b = configs(task), configs(task)
            for _ in range(60):
                item = next(a)
                self.assertEqual(item, next(b))
                self.assertTrue(prepare(item[0], task))
        self.assertEqual(fixed("H")[1], .15)
        self.assertEqual(next(configs("V"))[2]["ridge"], 100)

    def test_ams_and_ranking(self):
        scores = np.array([4., 1., 3., 2.])
        ranks, selected = ranked(scores, .5)
        self.assertEqual(ranks.tolist(), [4, 1, 3, 2])
        self.assertEqual(selected.tolist(), [True, False, True, False])
        table = dict(ix=np.array([0, 2]), w=np.array([3., 2.]), y=np.array([True, False]))
        expected = np.sqrt(2 * (15*np.log(15/12) - 3))
        self.assertAlmostEqual(evaluate_h(scores, .5, table)["score"], expected)
        self.assertEqual(ams(np.array([False, False]), table["y"], table["w"]), 0.)
        with self.assertRaises(ValueError):
            ranked(scores, .8)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux controller")
class SealedRounds(unittest.TestCase):
    def test_prefix_and_tie(self):
        rows = [dict(id=i, score=s) for i, s in enumerate([None, 1., 1., 2.])]
        self.assertEqual(best_of(rows, 2)["id"], 1)
        self.assertEqual(best_of(rows)["id"], 3)
        self.assertIsNone(best_of(rows, 0))
        self.assertFalse(eligible(dict(score=1, submitted=11), 10))
        self.assertTrue(eligible(dict(score=0, submitted=10), 10))

    def test_late_or_changed_score_cannot_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            save(p/"budget.json", dict(seconds=100, arm="fixed"))
            save(p/"frozen.json", dict(rounds=1, valid=1, winner=1, digest="x", public=.1))
            row = dict(id=1, key="a", score=.1, submitted=90., elapsed=96., digest="x")
            save(p/"round-000001.json", row)
            self.assertEqual(inspect_arm(p)[1]["winner"], 1)
            for changed in [dict(submitted=110), dict(score=.2), dict(digest="z")]:
                save(p/"round-000001.json", {**row, **changed})
                with self.assertRaises(ValueError):
                    inspect_arm(p)

    def test_degenerate_predictions_visible(self):
        stats = health(np.zeros((4, 5)))
        self.assertEqual(stats["distinct_groups"], 1)
        self.assertEqual(stats["nonzero"], 0)
        self.assertEqual(health(np.eye(5))["distinct_groups"], 5)

    def test_invalid_predictions_do_not_win_replay(self):
        from research.season_quality import review
        from research.season_export import apply_review

        matrices = [np.zeros((5, 3)), np.eye(3) * 1e-13, np.ones((4, 3)), np.eye(3)]
        checks = [dict(id=i, digest=str(i), **review(m)) for i, m in enumerate(matrices)]
        self.assertEqual([r["reason"] for r in checks], ["zero", "near_zero", "constant", ""])
        checks.append(dict(id=4, digest="4", reason="unverified"))
        rows = [dict(id=i, digest=str(i), score=score) for i, score in
                enumerate([.8, .4, .6, .2, .7])]
        accepted = apply_review(rows, dict(checks=checks, accepted=1))
        self.assertEqual(accepted, 1)
        self.assertEqual(rows[0]["raw_score"], .8)
        self.assertEqual(best_of(rows)["id"], 3)
        self.assertIsNone(rows[4]["score"])

    def test_missing_review_is_rejected(self):
        from research.season_export import apply_review
        with self.assertRaises(ValueError):
            apply_review([dict(id=1, score=.4, digest="a")], dict(checks=[], accepted=0))
        with self.assertRaises(ValueError):
            apply_review([dict(id=1, score=.4, digest="a")],
                         dict(checks=[dict(id=1,digest="wrong",reason="")], accepted=1))

    def test_submission_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"s.csv"
            h = write_submission(dest, np.array([9, 8, 10]), np.array([.5, 1., 0.]), .33)
            self.assertEqual(h, hashlib.sha256(dest.read_bytes()).hexdigest())
            self.assertEqual(dest.read_text().splitlines()[1], "8,3,s")


if __name__ == "__main__":
    unittest.main()
