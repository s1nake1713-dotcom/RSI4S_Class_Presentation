"""The public replay, chronological choices and reports must agree."""
import json
import unittest
from unittest.mock import patch

from experiments.feedback import audit, report, showcase
from experiments.feedback.cache import SEEDS
from experiments.feedback import action_report, action_show
from experiments.feedback import revision, revision_report, revision_show
from itertools import product
from experiments.ablation.design import menu
from experiments.position import design as positions


class FeedbackRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = report.HERE/"evidence"/"trial.json"
        cls.trial = json.loads(cls.path.read_text(encoding="utf8"))

    def test_complete_audit_and_budget(self):
        totals = audit.audit(self.trial)
        self.assertEqual(totals["paths"], 80)
        self.assertEqual(totals["logical_fits"], 8800)
        self.assertEqual(totals["counterfactuals"], 20)
        self.assertEqual(sum(len(p["calls"]) for d in self.trial["seeds"]
                             for p in d["arms"].values()), 360)

    def test_rebuild_tables_and_offline_replay(self):
        for name, rows in zip(("paired", "feedback"), report.tables(self.trial), strict=True):
            self.assertEqual((report.HERE/(name+".csv")).read_bytes(), report.render(rows).encode("utf8"))
        self.assertEqual((report.HERE/"demo.html").read_bytes(), showcase.build(self.path).encode("utf8"))

    def test_schedule_and_branch_isolation(self):
        with patch.object(positions, "SEEDS", SEEDS):
            for d in self.trial["seeds"]:
                for path in d["arms"].values():
                    seen = {"base"}
                    for pid in path["proposal_ids"]:
                        p = d["proposals"][pid]
                        options = menu(p["parent"], seen)
                        self.assertEqual(p["available"], options)
                        self.assertEqual(p["rows"], positions.layout(d["seed"], p["stage"], "S",
                                                                      p["parent"], options))
                        seen.update(p["pair"])
                # With a different forecast, M01 must see a different request.
                probes = [d["reviews"][k][t] for k in ("raw", "ledger") for t in ("actual", "flipped")]
                self.assertEqual(len({d["calls"][pid]["attempts"][0]["prompt_sha"] for pid in probes}), 4)
                for k in report.VARIANTS:
                    path = d["arms"][k]
                    mode = "ledger" if k == "V" else "raw"
                    self.assertEqual(path["calls"][3], d["reviews"][mode]["actual"])
                    self.assertEqual(path["calls"][4], k)
                    self.assertEqual(path["history"][1], d["nodes"][path["steps"][0]]["choices"]["R"])


class SecondReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = revision_report.HERE/"evidence"/"trial.json"
        cls.trial = json.loads(cls.path.read_text(encoding="utf8"))

    def test_all_discrete_publication_cases(self):
        directions = ("下降", "不降")
        for f, o, copied_f, copied_o, v in product(directions, directions, directions,
                                                   directions, ("支持", "反驳")):
            candidate = dict(forecast=copied_f, observed=copied_o, verdict=v)
            expected = (f == copied_f and o == copied_o and ((f == o) == (v == "支持")))
            self.assertEqual(expected, revision.consistent(f, o, candidate))

    def test_replay_and_cost(self):
        totals = audit.audit(self.trial)
        self.assertEqual((totals["paths"], totals["logical_fits"], totals["counterfactuals"]),
                         (30, 3300, 30))
        rows = revision_report.tables(self.trial)
        self.assertEqual((revision_report.HERE/"paired.csv").read_bytes(), report.render(rows).encode("utf8"))
        self.assertEqual((revision_report.HERE/"demo.html").read_bytes(),
                         revision_show.build(self.path).encode("utf8"))

    def test_rerouting_and_no_diagnostic_reuse(self):
        for d in self.trial["seeds"]:
            g, x, n = (d["arms"][k] for k in "GXN")
            self.assertEqual(g["calls"][:5], x["calls"][:5])
            self.assertEqual(n["calls"][:4], x["calls"][:4])
            self.assertNotEqual(n["calls"][4], x["calls"][4])
            self.assertEqual(g == x, d["published_review"])
            for p in (g, x, n):
                self.assertTrue(set(p["calls"]).isdisjoint(
                    probe["flipped"] for probe in d["reviews"].values()))


class NamedSuggestion(unittest.TestCase):
    def test_trial_and_output(self):
        path = action_report.HERE/"evidence"/"trial.json"
        trial = json.loads(path.read_text(encoding="utf8"))
        totals = audit.audit(trial)
        self.assertEqual((totals["paths"], totals["logical_fits"]), (30, 3300))
        rows = action_report.tables(trial)
        self.assertEqual((action_report.HERE/"paired.csv").read_bytes(), report.render(rows).encode("utf8"))
        self.assertEqual((action_report.HERE/"demo.html").read_bytes(), action_show.build(path).encode("utf8"))

    def test_one_controlled_change(self):
        trial = json.loads((action_report.HERE/"evidence"/"trial.json").read_text(encoding="utf8"))
        changes, identical = [], []
        for d in trial["seeds"]:
            paths = [d["arms"][a] for a in "OMW"]
            self.assertEqual(len({tuple(p["calls"][:5]) for p in paths}), 1)
            self.assertEqual(len({d["calls"][p["calls"][5]]["attempts"][0]["prompt_sha"]
                                  for p in paths}), 3)
            proposals = [d["proposals"][p["proposal_ids"][1]] for p in paths]
            self.assertEqual(len({p["anchor"] for p in proposals}), 1)
            changes.append(proposals[0]["explorer"] != proposals[1]["explorer"])
            identical.append(len({p["history"][2] for p in paths}) == 1)
        self.assertEqual(sum(changes), 6)
        self.assertTrue(all(identical))


if __name__ == "__main__":
    unittest.main()
