"""Synthetic checks of the matched feedback intervention, without data or inference."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.feedback import design
from experiments.feedback.cache import SEEDS
from experiments.position import design as position
from experiments.verified import training as tr


class FeedbackControls(unittest.TestCase):
    def trial(self, reject=False, tie=False, refit_fail=False):
        self.requests = {}
        seed = 30

        def panel(name):
            active = tr.policy(name)
            gain = 0 if tie else sum(10 - tr.OPTIONS.index(k) for k in active)
            mse = 100 + gain if reject else 100 - gain
            # Strongest residual is deliberately not the lowest-error candidate.
            signals = {k: (i+1)/4 for i, k in enumerate(tr.OPTIONS) if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=10,
                         signals=signals, groups={"1": dict(n=14, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, rows=rows, signals=signals, fit={"pass": not (active and refit_fail)})

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, self.requests)
            self.assertEqual(prompt.count("{inputs}"), 1)
            self.requests[label] = (stage, deepcopy(data), prompt, deepcopy(api))
            for field in ("scores", "holdout", "test_mse", "summary", "rows"):
                self.assertNotIn(field, data)
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                return dict(hypothesis_a="A", hypothesis_b="B", instruction="plan")
            if api["name"] == "select_model":
                reply = dict(artifact=data["eligible"][-1], reason="choose last")
                if stage == "M01":
                    reply["next_instruction"] = "inspect " + label
                return reply
            if api["name"] == "propose_two":
                tokens = [r["name"] for r in data["menu"]]
                return dict(first=tokens[0], second=tokens[-1], hypothesis="ends")
            if api["name"] == "review_prediction":
                # Tag each reply to catch both swapped conditions and counterfactual leaks.
                return dict(op="review_prediction", verdict="反驳", reason="test", next_instruction=label)
            self.assertEqual(api["name"], "propose_other")
            tokens = [r["name"] for r in data["menu"]]
            self.assertNotIn(data["anchor"]["name"], tokens)
            reply = dict(explore=tokens[0], hypothesis="private prediction")
            required = api["input_schema"]["required"]
            if "forecast" in required:
                reply["forecast"] = "下降"
            if "anchor_pass" in required:
                reply["anchor_pass"] = "通过"
            return reply

        with patch.object(position, "SEEDS", SEEDS):
            return design.Graph(seed, panel, ask).run()

    def test_shared_candidates_and_equal_training_budget(self):
        run = self.trial()
        arms = run["arms"]
        self.assertEqual(set(arms), {"RR", "AR", "HM", "SM", "B", "D", "L", "V"})
        for key, path in arms.items():
            self.assertEqual(path["logical_fits"], 110)
            stages = [self.requests[k][0] for k in path["calls"]]
            expected = [] if key in ("RR", "AR") else ["T00", "M00", "T01", "M01", "T02", "F"]
            self.assertEqual(stages, expected)
            self.assertFalse(any("flipped" in k for k in path["calls"]))
            self.assertEqual(len(path["steps"]), 2)
            seen = {"base"}
            for i, node_id in enumerate(path["steps"]):
                node = run["nodes"][node_id]
                self.assertEqual(node["parent"], path["history"][i])
                self.assertIn(path["history"][i+1], node["eligible"])
                self.assertTrue(seen.isdisjoint(node["proposals"]))
                seen.update(node["proposals"])
            self.assertEqual(len(seen), 5)
        group = [arms[k] for k in "BDLV"]
        self.assertEqual(len({p["history"][1] for p in group}), 1)
        self.assertEqual(len({p["steps"][0] for p in group}), 1)
        self.assertEqual(len({p["proposal_ids"][0] for p in group}), 1)
        first = run["nodes"][group[0]["steps"][0]]
        best = min(first["eligible"], key=lambda k:run["summary"][k]["mse"])
        self.assertEqual(first["choices"], {"R": best})
        for path in group:
            last = run["nodes"][path["steps"][1]]
            self.assertEqual(path["history"], ["base", best, last["eligible"][-1]])
            self.assertNotEqual(last["choices"]["R"], last["choices"]["M"])

    def test_rollback_preserves_only_two_remaining_proposals(self):
        run = self.trial(reject=True)
        for path in run["arms"].values():
            self.assertEqual(path["history"], ["base"]*3)
            self.assertEqual(path["logical_fits"], 110)
            first, last = (run["nodes"][k] for k in path["steps"])
            self.assertEqual((first["state"], last["state"]), ("rollback", "rollback"))
            self.assertCountEqual(first["proposals"] + last["proposals"], tr.OPTIONS)
        for key in "BDLV":
            self.assertEqual(len(self.requests[key][1]["menu"]), 1)

    def test_only_prediction_flips_and_only_the_measured_card_is_added(self):
        run = self.trial()
        requests = {}
        for mode, labels in run["reviews"].items():
            actual = self.requests[labels["actual"]]
            flipped = self.requests[labels["flipped"]]
            self.assertEqual(actual[0], "M01")
            self.assertEqual(actual[2:], flipped[2:])
            self.assertEqual(actual[1]["claim"],
                             dict(model=run["proposals"]["forecast"]["explorer"], forecast="下降"))
            expected = deepcopy(actual[1])
            expected["claim"]["forecast"] = "不降"
            self.assertEqual(flipped[1], expected)
            requests[mode] = actual
        raw, ledger = requests["raw"], requests["ledger"]
        self.assertEqual(raw[2:], ledger[2:])
        self.assertNotIn("measurement", raw[1])
        self.assertEqual(ledger[1], dict(raw[1], measurement=run["measurement"]))
        self.assertEqual(set(run["measurement"]),
                         {"observed", "validation_mse", "reference_mse", "accepted"})

    def test_mse_direction_is_separate_from_gate_and_ties_are_not_drops(self):
        for options, direction, accepted in (({}, "下降", True), ({"tie": True}, "不降", False),
                                             ({"reject": True}, "不降", False),
                                             ({"refit_fail": True}, "下降", False)):
            with self.subTest(options=options):
                run = self.trial(**options)
                explorer = run["proposals"]["forecast"]["explorer"]
                self.assertEqual(run["measurement"],
                                 dict(observed=direction, accepted=accepted, reference_mse=100,
                                      validation_mse=run["summary"][explorer]["mse"]))

    def test_second_round_changes_only_visible_history(self):
        run = self.trial()
        first = run["nodes"][run["arms"]["B"]["steps"][0]]
        baseline = self.requests["B"]
        self.assertEqual(set(baseline[1]), {"parent", "mse", "anchor", "menu"})
        self.assertEqual(baseline[1]["parent"], first["choices"]["R"])
        self.assertIn("anchor_pass", baseline[3]["input_schema"]["required"])
        data = dict(**first["feedback"], claim=self.requests["raw-actual"][1]["claim"])
        for key in "DLV":
            stage, task, prompt, api = self.requests[key]
            self.assertEqual((stage, prompt, api), ("T02", *baseline[2:]))
            previous = dict(data)
            if key in "LV":
                tag = "raw-actual" if key == "L" else "ledger-actual"
                previous["review"] = dict(verdict="反驳", reason="test", next_instruction=tag)
            self.assertEqual(task, dict(baseline[1], previous=previous))


if __name__ == "__main__":
    unittest.main()
