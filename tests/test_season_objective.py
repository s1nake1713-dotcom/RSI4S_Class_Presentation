"""Pre-launch checks for the second time-budgeted season."""
import sys
import unittest

import numpy as np

from research.season_lab import Lab, run_numeric
from research.season_objective import validate_goal, violation, review
from research.season_claims import audit


class Criteria(unittest.TestCase):
    def test_public_goal(self):
        goal = validate_goal("V", .05, None)
        self.assertEqual(violation(goal, {"MAE": .05}), "")
        self.assertIn("exceeds", violation(goal, {"MAE": .051}))
        self.assertTrue(violation(validate_goal("H", None, .3), {"fraction": .31}))
        for args in [("V", -1., None), ("V", None, .15), ("H", .4, None),
                     ("V", float("nan"), None), ("H", None, float("inf"))]:
            with self.assertRaises(ValueError):
                validate_goal(*args)

    def test_reject_uninformative_arrays(self):
        for a, reason in [(np.zeros((3, 2)), "zero"), (np.eye(3)*1e-7, "near_zero"),
                          (np.ones((3, 2)), "constant"), (np.eye(4), "")]:
            self.assertEqual(review(a)["reason"], reason)

    def test_pilot_cutoff_uses_only_training_targets(self):
        from unittest.mock import patch
        lab = Lab.__new__(Lab)
        lab.task = "H"
        lab.order = np.arange(42000)
        x = np.arange(len(lab.order))[:, None]
        y = (x[:, 0] >= 40200).astype(float)
        lab.arrays = [x, y, np.ones(len(x)), np.zeros((9, 1))]
        with patch("research.season_lab.run_numeric", return_value=x[-12000:, 0]) as run:
            pilot = lab.pilot("test", .30, 18, calibrate=True)
            arrays = run.call_args.args[1]
            self.assertTrue(np.array_equal(arrays[-1], x[30000:]))
            self.assertEqual(pilot["proposed_fraction"], .30)
            self.assertLess(pilot["pilot_fraction"], .30)
            self.assertGreater(pilot["pilot_AMS"], pilot["inner_AMS"])
            self.assertLessEqual(lab.pilot("test", .30, 18, calibrate=True,
                                           fraction_cap=.11)["pilot_fraction"], .11)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Requires Linux sandbox")
    def test_eligible_frontier_and_calls(self):
        from research.season import best_of, measured, verify
        a = dict(id=1, score=None, observed_score=.99)
        b = dict(id=2, score=.2)
        self.assertIs(best_of([a, b]), b)
        self.assertIs(max([a,b], key=measured), a)
        row = dict(hypothesis="I will use a custom loss.", events=[], code="")
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            verify(row, np.r_[np.eye(50), np.zeros((100,50))], "V")
        x = np.arange(100, dtype="f").reshape(50, 2)
        y = np.arange(50, dtype="f") % 2
        row["code"] = """def contest(X,y,w,Q):
    from sklearn.linear_model import LogisticRegression
    model=LogisticRegression()
    if False:
        model.fit(X,y,sample_weight=w)
    model.fit(X,y)
    return model.predict_proba(Q)[:,1]
"""
        pred = run_numeric(row["code"], [x, y, np.ones_like(y), x], 18, row["events"])
        self.assertEqual(pred.shape, (50,))
        self.assertEqual([r["method"] for r in row["events"]], ["fit", "predict_proba"])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(row, pred, "H")
        self.assertEqual(audit("Use sample weights", row["code"], row["events"])["status"], "mismatch")
        row["hypothesis"] = "Fit LogisticRegression."
        verify(row, pred, "H")
        self.assertEqual(row["verification"]["status"], "supported")
