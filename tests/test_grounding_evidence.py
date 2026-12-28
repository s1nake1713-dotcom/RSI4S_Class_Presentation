"""Independent checks for frozen four-way branches and the post-freeze counterfactual."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from experiments.grounding.policy import ARMS, identifier
from experiments.grounding.audit import audit
from experiments.grounding.diagnostic import comparisons, control_changes, registration_counts, slot_counts
from experiments.grounding.report import tables, render
from experiments.grounding.showcase import build

HERE = Path(__file__).resolve().parents[1]/"experiments"/"grounding"
TRIAL = HERE/"evidence"/"trial.json"


class GroundingEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRIAL.read_text(encoding="utf8"))

    def test_public_trajectories(self):
        counts = audit(self.data)
        for field,value in dict(cases=15, errors=9, controls=6, paths=60,
                                online_calls=420, logical_fits=6600, citation_paths=30,
                                same_prompts=60, matched_source_prompts=45).items():
            self.assertEqual(counts[field], value)
        self.assertGreaterEqual(counts["online_requests"],420)

    def test_reproduce(self):
        for filename,rows,n in zip(("paired","paths","forecasts"),tables(self.data),(15,60,120),strict=True):
            self.assertEqual(len(rows),n)
            self.assertEqual((HERE/(filename+".csv")).read_bytes(),render(rows).encode())
        self.assertEqual((HERE/"demo.html").read_bytes(),build(TRIAL).encode())

    def test_balance_and_scoring(self):
        paired, paths, forecasts = tables(self.data)
        for arm in ARMS:
            group = [r for r in paths if r["arm"] == arm]
            self.assertEqual(sum(r["calls"] for r in group),105)
            self.assertEqual(sum(r["logical_fits"] for r in group),1650)
            for r in group:
                self.assertEqual(r["citations_ok"] == "", arm.endswith("0"))
                self.assertEqual(r["effective_site"], r["true_site"])
                self.assertEqual(r["final_correct"]-r["prior_correct"], r["gate_fixed"]-r["gate_broken"])
                self.assertEqual(r["choice"],r["menu"].split("|")[r["position"]-1])
        self.assertFalse(any(r["final_conflict"] for r in forecasts))
        errors = [r for r in paths if r["was_error"]]
        contrasts = comparisons(errors)
        self.assertEqual(len(contrasts),18)
        for p in contrasts:
            if p["before"] == p["after"]:
                self.assertEqual((p["passed"],p["lower_mse"],p["best_chosen"],p["choice_mse"]),(0,0,0,0))
        for e in (0,1):
            self.assertEqual(sum(slot_counts(errors,e).values()),9)
            for r in paired:
                self.assertEqual(r[f"E{e}_same_choice"], r[f"F{e}_choice"] == r[f"R{e}_choice"])
                self.assertEqual(r[f"E{e}_best_chosen"], (r[f"F{e}_best_chosen"]+r[f"R{e}_best_chosen"])/2)
        slot = [r for r in forecasts if r["was_error"] and r["position"] == 2 and r["arm"][1]=="0"]
        self.assertEqual((len(slot),sum(r["passed"] for r in slot),sum(r["lower_mse"] for r in slot)),(18,16,9))

    def test_published_contrasts(self):
        _, paths, _ = tables(self.data)
        rows = [r for r in paths if r["was_error"]]
        for e in (0,1):
            group = [r for r in rows if r["evidence"] == e]
            self.assertEqual([sum(r[k] for r in group) for k in
                              ("second","passed","revised_correct","final_correct","best_chosen")],
                             [17,16,2,15,10-2*e])
            self.assertEqual(registration_counts(self.data,1,e)["final"],
                             {("拒绝","通过"):13,("拒绝","拒绝"):5})
        pairs = comparisons(rows)
        self.assertEqual([p["id"] for p in pairs if p["before"] != p["after"]], ["E14F","E14R"])
        self.assertEqual(sum(p["cited"] for p in pairs),13)
        self.assertFalse(any(p["cited"] and p["restated"] for p in pairs))
        self.assertFalse(any(p["choice_mse"] or p["final_mse"] for p in pairs
                             if not p["id"].startswith("E14")))
        self.assertEqual([x for x in control_changes(self.data) if x[-2] or x[-1]],
                         [("E14","forecast_pair",True,True,True)])

    def test_change_detected_even_after_repinning(self):
        for name in ("order","menu","citation","decision","prompt","outer","budget"):
            data = deepcopy(self.data)
            c = data["cases"][0]
            p = c["arms"]["R1"]
            if name == "order":
                p["menu"].reverse()
            elif name == "menu":
                c["menu"].reverse()
            elif name == "citation":
                p["citations"]["cite_region_2_value"] = "88888"
            elif name == "decision":
                p["chosen"] = next(m for m in c["menu"] if m != p["chosen"])
            elif name == "prompt":
                p["calls"][0]["attempts"][0]["prompt_sha"] = "f"*64
            elif name == "outer":
                c["scores"]["base"]["mse"] += 1
            else:
                p["logical_fits"] += 22
            data["frozen"][c["id"]]["R1"] = identifier(p)
            data["pins"][c["id"]] = identifier(c)
            with self.subTest(name=name), self.assertRaises((ValueError,RuntimeError)):
                audit(data)
