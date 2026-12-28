"""Small synthetic graphs for the public ablation reader."""
import unittest

from experiments.ablation import report


class PairedReport(unittest.TestCase):
    def setUp(self):
        calls = {"propose": {"attempts": [{"input_tokens": 6, "output_tokens": 1}]},
                 "pick": {"attempts": [{"input_tokens": 3, "output_tokens": 2}]}}
        nodes = {
            "n": dict(stage="M01", parent="base", proposals=["loading", "overlap"],
                      eligible=["loading", "overlap"], choices=dict(R="loading", M="overlap", T="loading")),
            "f": dict(stage="F", parent="loading", proposals=["loading+radial", report.ANCHOR],
                      eligible=["loading"], choices={}),
            "g": dict(stage="F", parent="overlap", proposals=["overlap+radial", report.ANCHOR],
                      eligible=[report.ANCHOR], choices={}),
        }
        arms = {}
        for arm in report.ARMS:
            meta = arm[1] == "M"
            hist = ["base", "overlap", report.ANCHOR] if meta else ["base", "loading", "loading"]
            ids = (["propose"] if arm[0] == "L" else []) + (["pick"] if meta else [])
            arms[arm] = dict(steps=["n", "g" if meta else "f"], history=hist, logical_fits=110, calls=ids)
        scores = {"base": 20, "loading": 15, "overlap": 12, "loading+radial": 10,
                  "overlap+radial": 7, report.ANCHOR: 9}
        self.record = dict(seed=20, split="fake", calls=calls, nodes=nodes, arms=arms,
                           scores={k: {"mse": v} for k, v in scores.items()})

    def test_shared_decisions_and_rejected_oracle(self):
        paired, decisions = report.split_rows(self.record)
        self.assertEqual([d["status"] for d in decisions], ["free", "rollback", "single"])
        self.assertEqual(decisions[0]["R_regret"], 3)
        self.assertEqual(paired["LM_final_mse"], 9)
        self.assertEqual(paired["LM_final_oracle_mse"], 7)
        self.assertEqual(paired["physical_tokens"], 12)
        self.assertEqual(paired["LM_tokens"], 12)
        self.assertEqual(paired["RR_requests"], 0)
        self.assertEqual(paired["final_M_same_pair"], 1)

    def test_broken_or_ineligible_decision_has_no_score(self):
        self.record["nodes"]["n"]["choices"]["M"] = "base"
        with self.assertRaisesRegex(ValueError, "ineligible"):
            report.split_rows(self.record)

    def test_incomplete_pairs_are_not_zero_filled(self):
        with self.assertRaisesRegex(ValueError, "missing or repeated split"):
            report.tables({"seeds": [self.record]})
        self.record["arms"]["LM"]["logical_fits"] = 109
        with self.assertRaisesRegex(ValueError, "budget"):
            report.split_rows(self.record)
