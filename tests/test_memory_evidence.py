"""Checks on the public reconstruction, without database, weights or private text logs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.ablation.audit import identifier
from experiments.memory.audit import audit
from experiments.memory.report import tables, render
from experiments.memory.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"memory"
TRIAL = HERE/"evidence"/"trial.json"


class MemoryEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_reproduce(self):
        counts = audit(self.data)
        self.assertEqual(counts["paths"], 40)
        self.assertEqual(counts["source_pairs"], 20)
        self.assertGreaterEqual(counts["online_requests"], 210)
        self.assertGreaterEqual(counts["offline_requests"], 10)
        paired, attempts = tables(self.data)
        self.assertEqual(len(paired), 10)
        self.assertEqual(len(attempts), 160)
        self.assertEqual((HERE/"paired.csv").read_bytes(), render(paired).encode())
        self.assertEqual((HERE/"attempts.csv").read_bytes(), render(attempts).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(), build(TRIAL).encode())

    def test_reject_modified_source_even_after_repinning(self):
        data = deepcopy(self.data)
        d = data["seeds"][0]
        d["archive"]["failures"][0]["gain"] += 1
        data["memory"]["seeds"][0]["failures"] = d["archive"]["failures"]
        data["plan"]["source_sha256"] = identifier(data["memory"])
        data["pins"][str(d["seed"])]["sha256"] = identifier(d)
        with self.assertRaisesRegex(ValueError, "original source"):
            audit(data)

    def test_reported_contrasts_and_retests(self):
        paired, rows = tables(self.data)
        for arm, rejected, first, second, mse in (
                ("N", 15, 7, 2, 57.318), ("H", 10, 1, 3, 58.351),
                ("M", 9, 0, 3, 58.351), ("R", 9, 1, 2, 58.370)):
            tests = [r for r in rows if r["arm"] == arm]
            self.assertEqual(sum(r["rejected"] for r in tests), rejected)
            for stage, n in (("T01", first), ("T02", second)):
                self.assertEqual(sum(r["rejected"] for r in tests if r["stage"] == stage
                                     and r["slot"] == "explorer"), n)
            self.assertEqual(round(sum(p[arm+"_final_mse"] for p in paired)/10, 3), mse)
        repeated = {(r["seed"],r["parent"],r["model"]):r["rescued"] for r in rows if r["retest"]}
        self.assertEqual((len(repeated), sum(repeated.values())), (16, 4))
        self.assertEqual([p["seed"] for p in paired if p["M_final"] != p["N_final"]], [30,34])
        self.assertTrue(all(p["M_final"] == p["H_final"] for p in paired))

    def test_gate_is_independent_of_holdout(self):
        data = deepcopy(self.data)
        before = tables(data)[1]
        for d in data["seeds"]:
            for score in d["scores"].values():
                score["mse"] += 123.
        after = tables(data)[1]
        self.assertNotEqual(before[0]["mse"], after[0]["mse"])
        for key in ("rejected", "retest", "rejected_again", "rescued", "promoted"):
            self.assertEqual([r[key] for r in before], [r[key] for r in after])

    def test_gate_and_promotion_are_separate(self):
        paired, rows = tables(self.data)
        for d in paired:
            for arm in "NHMR":
                path = [r for r in rows if r["seed"] == d["seed"] and r["arm"] == arm]
                self.assertEqual(len(path), 4)
                self.assertEqual(sum(bool(r["failures"]) for r in path), d[arm+"_rejected"])
                self.assertTrue(all(not (r["rejected"] and r["promoted"]) for r in path))
                self.assertEqual(d[arm+"_retests"], d[arm+"_rejected_again"]+d[arm+"_rescued"])

    def test_unaccounted_use_or_changed_arm_stops_export(self):
        for change in ("budget", "memory", "menu"):
            data = deepcopy(self.data)
            d = data["seeds"][0]
            path = d["arms"]["M"]
            if change == "budget":
                path["logical_fits"] += 1
            elif change == "memory":
                d["archive"]["lesson"]["plan"] = "changed"
            else:
                p = d["proposals"][path["proposal_ids"][0]]
                p["rows"] = list(reversed(p["rows"]))
            data["pins"][str(d["seed"])]["sha256"] = identifier(d)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
