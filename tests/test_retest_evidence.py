"""Reproduce both factors without weights, data or private model requests."""
from copy import deepcopy
from pathlib import Path
import json
import unittest

from experiments.ablation.audit import identifier
from experiments.retest.audit import audit
from experiments.retest.facts import ARMS
from experiments.retest.report import effects, render, tables
from experiments.retest.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"retest"
TRIAL = HERE/"evidence"/"trial.json"


class RetestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_replay_and_tables(self):
        result = audit(self.data)
        self.assertEqual(result["paths"], 40)
        self.assertGreaterEqual(result["online_requests"], 280)
        self.assertEqual(result["source_pairs"], 20)
        for name, rows, n in zip(("paired", "attempts", "recall"), tables(self.data),
                                 (10, 160, 20), strict=True):
            self.assertEqual(len(rows), n)
            self.assertEqual((HERE/(name+".csv")).read_bytes(), render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(), build(TRIAL).encode())

    def test_recall_abstention_and_wrong_extra_reason(self):
        copy = deepcopy(self.data)
        d = copy["seeds"][0]
        for arm, answer in zip(ARMS, ("unknown", "gain", "mae", "gain+mae"), strict=True):
            key = d["arms"][arm]["calls"][1]
            d["calls"][key]["action"]["reason_1"] = answer
        row = tables(copy)[2][0]
        self.assertEqual([row[k+"_error"] for k in ARMS], [1, 0, 1, 1])
        self.assertEqual([row[k+"_mae_extra"] for k in ARMS], [0, 0, 1, 1])
        self.assertEqual(row["U0_unknown"], 1)
        self.assertEqual(row["U0_missing_count"], 0)
        self.assertEqual(row["U0_unreported_count"], 1)
        self.assertEqual(row["V0_missing_count"], 1)

    def test_headline_outcomes(self):
        paired, rows, answers = tables(self.data)
        self.assertEqual([r["seed"] for r in answers if r["would_pass"]], [32, 35, 38, 39])
        for k, errors, fp, attempts, passed, kept, rejected, mse in (
                ("U0", 9, 7, 0, 0, 0, 6, 59.350),
                ("U1", 9, 7, 11, 3, 2, 12, 59.991),
                ("V0", 2, 1, 0, 0, 0, 6, 59.844),
                ("V1", 2, 1, 9, 2, 1, 11, 59.629)):
            self.assertEqual(sum(r[k+"_error"] for r in answers), errors)
            self.assertEqual(sum(r[k+"_mae_extra"] for r in answers), fp)
            selected = [r for r in rows if r["arm"] == k]
            self.assertEqual([sum(r[f] for r in selected) for f in
                              ("retest", "rescued", "rescued_promoted", "rejected")],
                             [attempts, passed, kept, rejected])
            self.assertEqual(round(sum(r[k+"_final_mse"] for r in paired)/10, 3), mse)
        self.assertEqual([r["seed"] for r in paired if r["V1_final"] != r["U1_final"]], [39])
        for r in answers:
            for v in ("U", "V"):
                self.assertEqual(r[v+"0_answer"], r[v+"1_answer"])

    def test_interaction(self):
        row = dict(U0_value=5, U1_value=7, V0_value=2, V1_value=3)
        self.assertEqual(effects(row, "value"), dict(verify=-3.5, allow=1.5, interaction=-1))

    def test_mismatches_fail_even_if_terminal_rehashed(self):
        for change in ("permission", "facts", "budget", "control"):
            data = deepcopy(self.data)
            d = data["seeds"][0]
            path = d["arms"]["V1"]
            if change == "permission":
                d["calls"][path["calls"][1]]["attempts"][0]["prompt_sha"] = "0"*64
            elif change == "facts":
                d["archive"]["checked"]["lessons"] = "fabricated"
            elif change == "budget":
                path["logical_fits"] -= 1
            else:
                p = d["proposals"][path["proposal_ids"][0]]
                p["anchor"], p["explorer"] = p["explorer"], p["anchor"]
            data["pins"][str(d["seed"])]["sha256"] = identifier(d)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(data)

    def test_no_retest_in_reserved_slot(self):
        _, attempts, recall = tables(self.data)
        for r in attempts:
            if r["retest"]:
                self.assertEqual(r["slot"], "explorer")
                self.assertTrue(r["arm"].endswith("1"))
                self.assertTrue(r["free_slot"])
        for r in recall:
            for arm in ARMS:
                self.assertEqual(r["would_pass"], sum(r[arm+"_"+k] for k in
                    ("rescued", "unreachable_pass", "blocked_pass", "declined_pass")))


if __name__ == "__main__":
    unittest.main()
