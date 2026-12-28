"""The public exposure result is independently verifiable without inference or credentials."""
from copy import deepcopy
import json
import unittest

from experiments.exposure.policy import ARMS, HERE, identifier
from experiments.exposure.audit import audit
from experiments.exposure.report import tables, render
from experiments.exposure.diagnostic import numeric_key, tie_sensitivity
from experiments.exposure.visibility import continuous_values
from experiments.exposure.showcase import build

TRIAL = HERE/"evidence"/"trial.json"


class ExposureEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_public_trajectories(self):
        counts = audit(self.data)
        for field,value in dict(cases=15, errors=9, controls=6, paths=360, online_calls=1080,
                                logical_fits=39600, logical_calls=2520, forecasts=240,
                                shared_prefixes=240, independent_prompt_pairs=120,
                                history_views=120, restricted_views=90, pretreatment_pairs=270).items():
            self.assertEqual(counts[field],value)
        self.assertGreaterEqual(counts["online_requests"],1080)
        _, paths, _ = tables(self.data)
        for k,field in (("tokens","tokens"),("requests","online_requests"),("calls","online_calls")):
            self.assertEqual(sum(p["physical_"+k] for p in paths),counts[field])
        for arm in ARMS:
            rows = [p for p in paths if p["arm"] == arm]
            self.assertEqual(sum(p["calls"] for p in rows),105)
            self.assertEqual(sum(p["logical_fits"] for p in rows),1650)

    def test_reproduce(self):
        for name,rows,n in zip(("paired","paths","forecasts"),tables(self.data),(15,360,240),strict=True):
            self.assertEqual(len(rows),n)
            self.assertEqual((HERE/(name+".csv")).read_bytes(),render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(),build(TRIAL).encode())

    def test_only_one_history_view_reaches_each_prediction(self):
        for c in self.data["cases"]:
            self.assertEqual(len(continuous_values(c)),7)
            self.assertEqual(len({p["chosen"] for a,p in c["arms"].items() if a[2]=="S"}),1)
            for o in "FR":
                for m in "ADHN":
                    l,p,s = (c["arms"][m+o+k] for k in "LPS")
                    self.assertEqual(l["calls"][:6],p["calls"][:6])
                    self.assertEqual(s["calls"][:6],p["calls"][:6])
                    self.assertEqual(l["history"],p["history"])
                    self.assertEqual(p["history"],s["history"])
                    if m == "N":
                        self.assertEqual(l["history"],{})
                    if m != "A":
                        self.assertNotRegex(json.dumps(l["history"]),r"\d+\.\d+")
                    if m == "H":
                        self.assertEqual(l["history"],dict(revision=l["revision"]))
                    if m == "D":
                        self.assertEqual(l["history"]["directions"]["failures"],c["actual"])
                    if m == "A":
                        self.assertEqual(l["history"]["measured"]["failures"],c["actual"])

    def test_predictive_resolution_does_not_count_repeated_rankings(self):
        _, paths, forecasts = tables(self.data)
        errors = [c for c in self.data["cases"] if c["truth"] != "全对"]
        for m in "ADHN":
            group = [r for r in paths if r["mode"]==m]
            self.assertEqual(sum(r["physical_calls"] for r in group),270)
            rows = [r for r in group if r["was_error"] and r["selector"]=="P"]
            self.assertEqual((len(rows),sum(r["unique_hit"]!="" for r in rows)),(18,4))
            tied = tie_sensitivity(errors,m)
            self.assertTrue(all(t["tie"]==sum(not r["rankable"] for r in rows) for t in tied))
            self.assertEqual(tied[0]["best"],sum(r["best_chosen"] for r in rows))
            items = [r for r in forecasts if r["mode"]==m and r["was_error"]]
            self.assertEqual(len(items),36)
            for r in rows:
                a,b = [x for x in items if x["case_id"]==r["case_id"] and x["order"]==r["order"]]
                self.assertEqual(r["distinct_numbers"],numeric_key(a)!=numeric_key(b))
                self.assertEqual(r["rankable"],a["delta"]!=b["delta"] or a["predicted_pass"]!=b["predicted_pass"])

    def test_reported_findings(self):
        _, paths, predictions = tables(self.data)
        for mode in "ADHN":
            rows = [r for r in predictions if r["mode"]==mode]
            self.assertEqual(sum(r["matches_archive"] for r in rows),60 if mode=="A" else 0)
            self.assertFalse(any(r["actual_mae"] > 1.5 for r in rows))
            if mode!="A":
                self.assertEqual({r["delta"] for r in rows},{-1.2})
                self.assertTrue(all(r["mae"]>1.5 and not r["predicted_pass"] for r in rows))
            chosen = [r for r in paths if r["was_error"] and r["mode"]==mode and r["selector"]=="L"]
            self.assertFalse(any(r["rankable"] for r in chosen))
            actual = tuple(sum(r[k] or 0 for r in chosen)
                           for k in ("distinct_numbers","passed","unique_hit","best_chosen"))
            self.assertEqual(actual,{"A":(0,17,3,11),"D":(14,17,3,12),
                                     "H":(12,16,2,16),"N":(10,17,3,12)}[mode])
        self.assertFalse(any(r["rankable"] for r in paths))

    def test_tamper_even_after_repinning(self):
        for kind in ("gate","forecast","prefix","position","choice","prompt","score","attempt","leak","basis"):
            data = deepcopy(self.data)
            c = data["cases"][0]
            p = c["arms"]["HRP"]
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
            elif kind == "leak":
                p["history"]["measured"] = c["arms"]["ARP"]["history"]["measured"]
            elif kind == "basis":
                p["revision"] += p["calls"][2]["action"]["basis"]
            else:
                p["calls"][6]["attempts"][0]["complete"] = False
            data["frozen"][c["id"]]["HRP"] = identifier(p)
            data["pins"][c["id"]] = identifier(c)
            with self.subTest(kind=kind), self.assertRaises((ValueError, RuntimeError)):
                audit(data)
