"""Independent checks for frozen four-way branches and the post-freeze counterfactual."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.correction.policy import ARMS, identifier
from experiments.correction.audit import audit
from experiments.correction.diagnostic import chain, paired, position_check, same_input
from experiments.correction.report import tables, render
from experiments.correction.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"correction"
TRIAL = HERE/"evidence"/"trial.json"


class CorrectionEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_public_trajectories(self):
        counts = audit(self.data)
        for field,value in dict(cases=15, errors=9, controls=6, paths=60,
                                online_calls=420, logical_fits=6600).items():
            self.assertEqual(counts[field], value)
        self.assertGreaterEqual(counts["online_requests"],420)

    def test_reproduce(self):
        for filename,rows,n in zip(("paired","paths","forecasts"),tables(self.data),(15,60,120),strict=True):
            self.assertEqual(len(rows),n)
            self.assertEqual((HERE/(filename+".csv")).read_bytes(),render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(),build(TRIAL).encode())

    def test_actual_evidence_vs_enforcement(self):
        _, paths, forecasts = tables(self.data)
        for arm in ARMS:
            rows = [r for r in paths if r["arm"] == arm]
            self.assertEqual(sum(r["calls"] for r in rows),105)
            self.assertEqual(len(chain(paths,arm,True)),9)
            self.assertEqual(len(chain(paths,arm,False)),6)
            if arm.startswith("A1"):
                self.assertEqual(sum(r["final_conflict"] for r in forecasts if r["arm"]==arm),0)
            if arm.endswith("V1"):
                self.assertTrue(all(r["effective_site"] == r["true_site"] for r in rows))
            else:
                self.assertTrue(all(r["effective_site"] == r["raw_site"] for r in rows))
            for row in rows:
                self.assertIn(row["choice"],row["menu"].split("|"))
                self.assertEqual(row["final_correct"]-row["prior_correct"],
                                 row["gate_fixed"]-row["gate_broken"])
        for x in paired(paths,"A1V1","A0V0"):
            if not x["choice"]:
                self.assertEqual((x["choice_mse"],x["passed"],x["better"]),(0.,0,0))

    def test_separate_program_checks_and_model_revisions(self):
        _, paths, _ = tables(self.data)
        self.assertEqual(same_input(self.data), [])
        errors = [c for c in self.data["cases"] if c["truth"] != "全对"]
        pos = position_check(errors)
        self.assertEqual((pos["slot_2"]["passed"],pos["slot_2"]["lower"]), (9,6))
        for arm, n, hits in zip(ARMS,(9,9,8,8),(8,9,7,8),strict=True):
            rows = [r for r in paths if r["was_error"] and r["arm"] == arm]
            self.assertEqual(sum(r["revised_correct"] for r in rows),1)
            self.assertEqual(sum(r["final_correct"] for r in rows),hits)
            self.assertEqual(pos[arm]["chosen_second"],n)
            self.assertEqual(sum(r["passed"] for r in rows),9)
            self.assertFalse(any(v["complete"] for v in chain(paths,arm)))
        self.assertEqual([q["id"] for q in paired(paths,"A1V1","A0V0") if q["choice"]],["E14"])

    def test_cannot_rewrite_earlier_predictions_or_rulings(self):
        for name in ("old", "new", "ruling", "budget"):
            data = deepcopy(self.data)
            c = data["cases"][0]
            p = c["arms"]["A1V1"]
            if name == "old":
                c["pred"]["basis"] += "modified"
            elif name == "new":
                p["prior"][c["menu"][0]]["delta"] += .25
            elif name == "ruling":
                p["ruling"] = "changed"
            else:
                p["logical_fits"] += 22
            data["frozen"][c["id"]]["A1V1"] = identifier(p)
            data["pins"][c["id"]] = identifier(c)
            with self.subTest(name=name), self.assertRaises((ValueError, RuntimeError)):
                audit(data)
