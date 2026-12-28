"""The public ranking result is independently verifiable without inference or credentials."""
from copy import deepcopy
import json
import unittest

from experiments.ranking.policy import ARMS, HERE, identifier
from experiments.ranking.audit import audit
from experiments.ranking.report import tables, render
from experiments.ranking.diagnostic import by_slot, sensitivity, matches_archive, tie_sensitivity
from experiments.ranking.showcase import build

TRIAL = HERE/"evidence"/"trial.json"


class RankingEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_public_trajectories(self):
        counts = audit(self.data)
        for field,value in dict(cases=15, errors=9, controls=6, paths=180, online_calls=540,
                                logical_fits=19800, logical_calls=1260, forecasts=120,
                                shared_prefixes=120, independent_prompt_pairs=30).items():
            self.assertEqual(counts[field],value)
        self.assertGreaterEqual(counts["online_requests"],540)
        _, paths, _ = tables(self.data)
        for k,field in (("tokens","tokens"),("requests","online_requests"),("calls","online_calls")):
            self.assertEqual(sum(p["physical_"+k] for p in paths),counts[field])
        for arm in ARMS:
            rows = [p for p in paths if p["arm"] == arm]
            self.assertEqual(sum(p["calls"] for p in rows),105)
            self.assertEqual(sum(p["logical_fits"] for p in rows),1650)

    def test_reproduce(self):
        for name,rows,n in zip(("paired","paths","forecasts"),tables(self.data),(15,180,120),strict=True):
            self.assertEqual(len(rows),n)
            self.assertEqual((HERE/(name+".csv")).read_bytes(),render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(),build(TRIAL).encode())

    def test_balance_and_interventions(self):
        paired, paths, forecasts = tables(self.data)
        errors = [r for r in forecasts if r["was_error"]]
        for i in (1,2):
            slot = by_slot(errors,i)
            self.assertEqual([slot[k] for k in ["n","passed","unique","lower","best"]],[18,16,2,9,9])
        self.assertEqual([r["case_id"] for r in paired if r["was_error"] and r["passable"]==1],
                         ["E01","E13"])
        for c in self.data["cases"]:
            self.assertEqual(len({p["chosen"] for a,p in c["arms"].items() if a[2]=="S"}),1)
            for mode in "JI":
                for order in "FR":
                    a,b,d = (c["arms"][mode+order+s] for s in "LPS")
                    self.assertEqual(a["final"],b["final"])
                    self.assertEqual(a["calls"][:6],d["calls"][:6])
                    self.assertEqual(b["calls"][:6],d["calls"][:6])
        for change in sensitivity(paths,"IS","JS"):
            self.assertFalse(change["switched"] or change["passed"] or change["choice_mse"])

    def test_paired_findings(self):
        cases = [c for c in self.data["cases"] if c["truth"] != "全对"]
        _, paths, forecasts = tables(self.data)
        expected = {"JL":(16,2,7), "IL":(16,2,8),
                    "JP":(18,4,12), "IP":(18,4,12), "JS":(16,2,8), "IS":(16,2,8)}
        for method,values in expected.items():
            items = [r for r in paths if r["was_error"] and r["mode"]+r["selector"]==method]
            self.assertEqual(tuple(sum(r[k] or 0 for r in items)
                                   for k in ("passed","unique_hit","best_chosen")),values)
        for mode in "JI":
            items = [r for r in forecasts if r["was_error"] and r["mode"]==mode]
            self.assertTrue(all(r["same_gate"] and r["same_numbers"] for r in items))
            self.assertEqual(sum(r["correct"] for r in items),12)
            for c in self.data["cases"]:
                for o in "FR":
                    p = c["arms"][mode+o+"L"]
                    self.assertTrue(all(matches_archive(c,f) for f in p["final"].values()))
                    a,b = p["final"].values()
                    self.assertEqual(a,b)
                    self.assertFalse(matches_archive(c,dict(a,delta=a["delta"]+1)))
            orders = tie_sensitivity(cases,mode)
            self.assertTrue(all(r["tie"]==18 for r in orders))
            self.assertEqual((orders[0]["best"],orders[-1]["best"]),(12,6))
            self.assertEqual({r["best"] for r in orders},{0,4,6,12,14,18})

    def test_tamper_even_after_repinning(self):
        for kind in ("gate","forecast","prefix","position","choice","prompt","score","attempt"):
            data = deepcopy(self.data)
            c = data["cases"][0]
            p = c["arms"]["IRP"]
            if kind == "gate":
                p["final"][p["chosen"]]["failures"].append("fake")
            elif kind == "forecast":
                p["calls"][3]["action"]["delta"] = "-123456789"
            elif kind == "prefix":
                p["calls"][0]["action"]["hypothesis"] += "x"
            elif kind == "position":
                p["menu"].reverse()
            elif kind == "choice":
                p["chosen"] = next(m for m in c["menu"] if m != p["chosen"])
            elif kind == "prompt":
                p["calls"][0]["attempts"][0]["prompt_sha"] = "f"*64
            elif kind == "score":
                c["scores"]["base"]["mse"] += 1
            else:
                p["calls"][6]["attempts"][0]["complete"] = False
            data["frozen"][c["id"]]["IRP"] = identifier(p)
            data["pins"][c["id"]] = identifier(c)
            with self.subTest(kind=kind), self.assertRaises((ValueError, RuntimeError)):
                audit(data)
