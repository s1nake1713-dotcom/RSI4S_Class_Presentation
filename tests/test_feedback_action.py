"""Synthetic intervention checks for the optional second-round feature suggestion."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.feedback.action import ActionGraph
from experiments.feedback.cache import SEEDS
from experiments.position import design as position
from experiments.verified import training as tr


class ActionControls(unittest.TestCase):
    def trial(self, fault=None, rollback=False, ignore=False):
        self.requests = {}
        seed = 30

        def panel(name):
            active = tr.policy(name)
            gain = sum(10 - tr.OPTIONS.index(k) for k in active)
            mse = 100 + gain if rollback else 100 - gain
            signals = {k: (i+1)/4 for i, k in enumerate(tr.OPTIONS) if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=10,
                         signals=signals, groups={"1": dict(n=14, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, rows=rows, signals=signals, fit={"pass": True})

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, self.requests)
            self.requests[label] = (stage, deepcopy(data), prompt, deepcopy(api))
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                return dict(hypothesis_a="A", hypothesis_b="B", instruction="plan")
            if stage == "T01":
                return dict(explore=data["menu"][0]["name"], forecast="下降", hypothesis="first")
            if label == "draft":
                return dict(op="review_prediction", verdict="反驳", reason="draft text",
                            next_instruction="draft advice")
            if label == "suggest":
                options = [row["name"] for row in data["options"]]
                self.assertEqual(api["input_schema"]["properties"]["focus"]["enum"], options)
                self.assertNotIn(data["fixed"]["name"], options)
                answer = dict(forecast="下降", observed="不降" if rollback else "下降",
                              verdict="反驳" if rollback else "支持", focus=options[-1],
                              reason="private rationale", next_instruction="private advice")
                answer.update(fault or {})
                return answer
            if stage == "T02":
                first = data["menu"][0]["name"]
                choice = first if ignore else data.get("suggestion", first)
                return dict(explore=choice, hypothesis="test")
            self.assertEqual(stage, "F")
            for key in ("suggestion", "focus", "draft", "previous", "source"):
                self.assertNotIn(key, data)
            return dict(artifact=data["eligible"][0], reason="first legal")

        with patch.object(position, "SEEDS", SEEDS):
            return ActionGraph(seed, panel, ask).run()

    def test_only_suggestion_changes_for_the_three_tasks(self):
        run = self.trial()
        self.assertTrue(run["verified"])
        plan = self.requests["suggest"][1]
        self.assertEqual(plan["draft"], dict(verdict="反驳", reason="draft text",
                                             next_instruction="draft advice"))
        first, last = [r["name"] for r in plan["options"]]
        self.assertEqual(run["hints"], {"O": None, "M": last, "W": first})
        stage, blank, prompt, api = self.requests["O"]
        self.assertEqual(stage, "T02")
        self.assertEqual(set(blank), {"parent", "mse", "anchor", "menu", "previous"})
        self.assertEqual(blank["anchor"], plan["fixed"])
        self.assertEqual(blank["menu"], plan["options"])
        self.assertEqual(blank["parent"], plan["retained"])
        history = dict(self.requests["draft"][1])
        history.pop("retained")
        self.assertEqual(blank["previous"], dict(history, verdict="支持"))
        for arm, hint in (("M", last), ("W", first)):
            self.assertEqual(self.requests[arm], (stage, dict(blank, suggestion=hint), prompt, api))
        self.assertNotEqual(run["proposals"]["M"]["explorer"], run["proposals"]["W"]["explorer"])

    def test_invalid_review_suppresses_verdict_but_keeps_legal_suggestion(self):
        for fault in (dict(forecast="不降"), dict(observed="不降"), dict(verdict="反驳")):
            with self.subTest(fault=fault):
                run = self.trial(fault=fault)
                self.assertFalse(run["verified"])
                gate = run["nodes"][run["arms"]["O"]["steps"][0]]
                claim = dict(model=run["proposals"]["forecast"]["explorer"], forecast="下降")
                for arm in "OMW":
                    data = self.requests[arm][1]
                    self.assertEqual(data["previous"], dict(gate["feedback"], claim=claim))
                    self.assertNotIn("private", repr(data))
                    self.assertEqual(data.get("suggestion"), run["hints"][arm])
                self.assertEqual(run["hints"]["M"], self.requests["O"][1]["menu"][-1]["name"])

    def test_invalid_focus_stops_before_second_round(self):
        with self.assertRaisesRegex(RuntimeError, "Unavailable plan"):
            self.trial(fault=dict(focus="not-an-option"))
        self.assertNotIn("T02", [req[0] for req in self.requests.values()])

    def test_ignoring_a_suggestion_preserves_the_actual_choice_and_reuses_final(self):
        run = self.trial(ignore=True)
        self.assertNotEqual(run["hints"]["M"], self.requests["M"][1]["menu"][0]["name"])
        self.assertEqual(len({run["proposals"][a]["explorer"] for a in "OMW"}), 1)
        self.assertEqual(len({p["calls"][-1] for p in run["arms"].values()}), 1)

    def test_rollback_leaves_one_alternative_and_reuses_no_hint(self):
        run = self.trial(rollback=True)
        self.assertTrue(run["verified"])
        self.assertEqual(self.requests["O"][1]["previous"]["verdict"], "反驳")
        only, = self.requests["O"][1]["menu"]
        self.assertEqual(run["hints"], {"O": None, "M": only["name"], "W": None})
        self.assertEqual(run["arms"]["W"], run["arms"]["O"])
        self.assertNotIn("W", self.requests)
        self.assertEqual(self.requests["M"][1]["suggestion"], only["name"])
        for path in run["arms"].values():
            self.assertEqual(path["history"], ["base"]*3)

    def test_equal_seven_call_budget_with_and_without_reuse(self):
        for rollback in (True, False):
            run = self.trial(rollback=rollback)
            paths = run["arms"]
            self.assertEqual(set(paths), {"O", "M", "W"})
            used = set()
            for path in paths.values():
                ids = path["calls"]
                self.assertEqual(len(set(ids)), 7)
                self.assertEqual([self.requests[k][0] for k in ids],
                                 ["T00", "M00", "T01", "M01", "M01", "T02", "F"])
                self.assertEqual(ids[:5], ["baseline", "plan", "forecast", "draft", "suggest"])
                self.assertEqual(path["logical_fits"], 110)
                a, b = (run["proposals"][pid]["pair"] for pid in path["proposal_ids"])
                self.assertEqual(len({"base", *a, *b}), 5)
                used.update(ids)
            self.assertEqual(used, set(self.requests))


if __name__ == "__main__":
    unittest.main()
