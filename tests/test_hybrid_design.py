"""Synthetic decisions for the matched residual, random and model proposals."""
from copy import deepcopy
import json
import unittest

from experiments.ablation.cache import NAMES, SEEDS
from experiments.ablation.design import menu, ranked
from experiments.hybrid import design
from experiments.hybrid.run import check_menu, validate_action
from experiments.position.design import layout, presented
from experiments.verified import training as tr


class HybridControls(unittest.TestCase):
    def trial(self, seed=20, reject=False):
        self.requests = {}

        def panel(name):
            active = tr.policy(name)
            gain = sum(10 - tr.OPTIONS.index(k) for k in active)
            mse = 100 + gain if reject else 100 - gain
            # Deliberately reverse the ranking after the first promotion.
            signals = {k: (1/(i+1) if active else (i+1)/4)
                       for i, k in enumerate(tr.OPTIONS) if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=10,
                         signals=signals, groups={"1": dict(n=14, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, rows=rows, signals=signals, fit={"pass": True})

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, self.requests)
            self.assertEqual(prompt.count("{inputs}"), 1)
            self.requests[label] = (stage, deepcopy(data))
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                return dict(instruction="plan")
            if stage in ("M01", "F"):
                for field in ("source", "anchor", "explorer", "hypothesis", "scores"):
                    self.assertNotIn(field, data)
                fields = api["input_schema"]["required"]
                self.assertEqual("next_instruction" in fields, stage == "M01")
                # Pick the same parent as R to test feedback isolation even without branching.
                reply = dict(artifact=data["eligible"][0], reason="test")
                if stage == "M01":
                    reply["next_instruction"] = "inspect " + label
                return reply
            for field in ("signals", "groups", "scores"):
                self.assertNotIn(field, data)
                self.assertNotIn(field, data["previous"])
            tokens = [r["name"] for r in data["menu"]]
            if api["name"] == "propose_other":
                self.assertNotIn("enum", api["input_schema"]["properties"]["explore"])
                self.assertNotIn(data["anchor"]["name"], tokens)
                return dict(explore=tokens[-1], hypothesis="last")
            self.assertEqual(api["name"], "propose_two")
            return dict(first=tokens[-1], second=tokens[0], hypothesis="ends")

        return design.Graph(seed, panel, ask).run()

    def test_budget_and_actual_proposal_for_each_slot(self):
        run = self.trial()
        self.assertEqual(set(run["arms"]), {s+c for s in "RAUHS" for c in "RM"})
        for (source, selector), path in run["arms"].items():
            stages = [self.requests[k][0] for k in path["calls"]]
            expected = ["T00", "M00", "T01"] if source in "HS" else []
            if selector == "M":
                expected.append("M01")
            if source in "HS":
                expected.append("T02")
            if selector == "M":
                expected.append("F")
            self.assertEqual(stages, expected)
            self.assertEqual(path["logical_fits"], 110)
            seen = {"base"}
            for i, key in enumerate(path["steps"]):
                node = run["nodes"][key]
                p = run["proposals"][path["proposal_ids"][i]]
                parent = path["history"][i]
                self.assertEqual((p["parent"], node["parent"]), (parent, parent))
                self.assertEqual(path["history"][i+1], node["choices"][selector])
                self.assertEqual(node["proposals"], sorted(p["pair"], key=NAMES.index))
                self.assertTrue(seen.isdisjoint(p["pair"]))
                available = menu(parent, seen)
                signals = run["summary"][parent]["signals"]
                best, next_best = ranked(parent, available, signals)
                if source in "RAH":
                    self.assertEqual(p["anchor"], best)
                    self.assertCountEqual(p["pair"], [best, p["explorer"]])
                    if source == "R":
                        self.assertEqual(p["explorer"], next_best)
                else:
                    self.assertIsNone(p["anchor"])
                    self.assertIsNone(p["explorer"])
                if source in "HS":
                    rows = layout(run["seed"], p["stage"], "S", parent, available)
                    request = self.requests[p["calls"][-1]][1]
                    if source == "H":
                        rows = [r for r in rows if r["model"] != best]
                        self.assertEqual(p["explorer"], rows[-1]["model"])
                    else:
                        self.assertCountEqual(p["pair"], [rows[-1]["model"], rows[0]["model"]])
                    self.assertEqual(request["menu"], presented(rows, signals))
                seen.update(p["pair"])
            self.assertEqual(len(seen), 5)

    def test_feedback_reaches_only_the_meta_branch_with_identical_parent(self):
        run = self.trial()
        for source in "HS":
            rule, meta = (run["arms"][source+k] for k in "RM")
            self.assertEqual(rule["history"][1], meta["history"][1])
            self.assertEqual(rule["steps"][0], meta["steps"][0])
            first = run["nodes"][rule["steps"][0]]
            left, right = (self.requests[run["proposals"][p["proposal_ids"][1]]["calls"][-1]][1]
                           for p in (rule, meta))
            self.assertEqual(left["menu"], right["menu"])
            self.assertEqual(left["previous"], right["previous"])
            self.assertEqual(right["previous"]["candidates"], first["feedback"]["candidates"])
            self.assertEqual("inspect " + first["calls"]["M"], right["instruction"])
            self.assertEqual(design.NEUTRAL, left["instruction"])

    def test_rollback_leaves_only_one_exploration_option(self):
        run = self.trial(reject=True)
        for path in run["arms"].values():
            self.assertEqual(path["history"], ["base"]*3)
            self.assertEqual(path["logical_fits"], 110)
            pairs = [run["nodes"][k]["proposals"] for k in path["steps"]]
            self.assertCountEqual(pairs[0]+pairs[1], tr.OPTIONS)
        proposal = run["proposals"][run["arms"]["HM"]["proposal_ids"][1]]
        request = self.requests[proposal["calls"][-1]][1]
        self.assertEqual([r["name"] for r in request["menu"]], [proposal["explorer"]])
        validate_action({"explore": proposal["explorer"]}, request, {"name": "propose_other"})

    def test_reproducible_shuffles_and_random_controls(self):
        outcomes = {"A": set(), "U": set(), "H": set()}
        for seed in SEEDS:
            run = self.trial(seed)
            self.assertEqual(run["proposals"], self.trial(seed)["proposals"])
            for source, draws in outcomes.items():
                pid = run["arms"][source+"R"]["proposal_ids"][0]
                draws.add(tuple(run["proposals"][pid]["pair"]))
        for source, draws in outcomes.items():
            self.assertGreater(len(draws), 1, source)

    def test_reject_anchor_unknown_token_and_changed_menu(self):
        run = self.trial()
        proposal = run["proposals"][run["arms"]["HM"]["proposal_ids"][0]]
        data = self.requests[proposal["calls"][-1]][1]
        api = {"name": "propose_other"}
        validate_action({"explore": data["menu"][0]["name"]}, data, api)
        for token in (data["anchor"]["name"], "B", "", None, "invented"):
            with self.assertRaises(ValueError):
                validate_action({"explore": token}, data, api)
        messages = [{"role": "user", "content": json.dumps({"task": data})}]
        check_menu(messages, data)
        with self.assertRaises(RuntimeError):
            check_menu(messages, dict(data, menu=data["menu"][::-1]))


if __name__ == "__main__":
    unittest.main()
