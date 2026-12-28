"""Matched synthetic reviews. No model, external evaluator or held-out records."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.feedback.cache import SEEDS
from experiments.feedback.revision import Revision
from experiments.position import design as position
from experiments.verified import training as tr


class RevisionControls(unittest.TestCase):
    def trial(self, fault=None, forecast="下降", tie=False, bad_probe=False):
        self.requests, self.replies = {}, {}
        seed = 30

        def panel(name):
            active = tr.policy(name)
            mse = 100 if tie else 100 - sum(10 - tr.OPTIONS.index(k) for k in active)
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
            if stage in ("T01", "T02"):
                extra = dict(forecast=forecast) if stage == "T01" else dict(anchor_pass="通过")
                return dict(explore=data["menu"][0]["name"], hypothesis="test", **extra)
            if stage == "F":
                return dict(artifact=data["eligible"][0], reason="first legal")
            self.assertEqual(stage, "M01")
            self.assertEqual(api["name"], "review_prediction")
            # Distinct draft, normal, structured and flipped markers reveal unintended forwarding.
            reply = dict(op=api["name"], verdict="反驳", reason="reason-"+label,
                         next_instruction="instruction-"+label)
            if "forecast" in api["input_schema"]["required"]:
                predicted = data["claim"]["forecast"]
                observed = data["measurement"]["observed"]
                reply.update(forecast=predicted, observed=observed,
                             verdict="支持" if predicted == observed else "反驳")
                if label == "structured-actual" and fault:
                    reply.update(fault)
                if label == "structured-flipped" and bad_probe:
                    reply["verdict"] = "支持" if reply["verdict"] == "反驳" else "反驳"
            self.replies[label] = deepcopy(reply)
            return reply

        with patch.object(position, "SEEDS", SEEDS):
            return Revision(seed, panel, ask).run()

    def test_two_independent_reviews_share_only_their_own_draft_and_measurement(self):
        run = self.trial()
        reviews = run["reviews"]
        self.assertEqual(set(reviews), {"raw", "normal", "structured"})
        for variant in ("actual", "flipped"):
            raw, normal, structured = (reviews[m][variant] for m in ("raw", "normal", "structured"))
            initial = self.requests[raw][1]
            self.assertNotIn("measurement", initial)
            self.assertNotIn("draft", initial)
            draft = {k:v for k,v in self.replies[raw].items() if k != "op"}
            expected = dict(initial, measurement=run["measurement"], draft=draft)
            self.assertEqual(self.requests[normal][1], expected)
            self.assertEqual(self.requests[structured][1], expected)
            ordinary, explicit = (self.requests[k][3]["input_schema"]["required"]
                                  for k in (normal, structured))
            self.assertEqual(set(ordinary), {"verdict", "reason", "next_instruction"})
            self.assertEqual(set(explicit), set(ordinary) | {"forecast", "observed"})
        opposite = deepcopy(self.requests[reviews["raw"]["actual"]][1])
        self.assertEqual(opposite["claim"]["forecast"], "下降")
        opposite["claim"]["forecast"] = "不降"
        self.assertEqual(self.requests[reviews["raw"]["flipped"]][1], opposite)

    def test_flipped_replies_do_not_change_publication_or_reach_task(self):
        expected = self.trial()
        requests = deepcopy(self.requests)
        actual = self.trial(bad_probe=True)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["published_review"])
        for arm, mode in (("N", "normal"), ("X", "structured")):
            self.assertEqual(self.requests[arm], requests[arm])
            previous = self.requests[arm][1]["previous"]
            review = self.replies[actual["reviews"][mode]["actual"]]
            self.assertEqual(previous["review"],
                             {k:review[k] for k in ("verdict", "reason", "next_instruction")})
            self.assertNotIn("flipped", repr(self.requests[arm]))
        self.assertEqual(self.requests["N"][1]["previous"]["review"]["verdict"], "反驳")
        self.assertEqual(self.requests["X"][1]["previous"]["review"]["verdict"], "支持")

    def test_gate_pass_reuses_the_structured_path_for_both_verdicts(self):
        for forecast in ("下降", "不降"):
            for tie in (True, False):
                with self.subTest(forecast=forecast, tie=tie):
                    run = self.trial(forecast=forecast, tie=tie)
                    self.assertTrue(run["published_review"])
                    self.assertEqual(run["arms"]["G"], run["arms"]["X"])
                    self.assertNotIn("G", self.requests)
                    self.assertEqual(run["measurement"]["observed"], "不降" if tie else "下降")

    def test_gate_rejects_bad_fields_and_sends_only_original_evidence(self):
        # Even an internally consistent answer cannot change the registered or observed direction.
        for fault in (dict(forecast="不降"), dict(observed="不降"), dict(verdict="反驳"),
                      dict(forecast="不降", observed="不降")):
            with self.subTest(fault=fault):
                run = self.trial(fault=fault)
                self.assertFalse(run["published_review"])
                self.assertEqual(run["arms"]["G"]["proposal_ids"], ["forecast", "G"])
                previous = self.requests["G"][1]["previous"]
                gate = run["nodes"][run["arms"]["G"]["steps"][0]]
                claim = dict(model=run["proposals"]["forecast"]["explorer"], forecast="下降")
                self.assertEqual(previous, dict(gate["feedback"], claim=claim))
                task = deepcopy(self.requests["X"])
                forwarded = task[1]["previous"].pop("review")
                self.assertEqual(forwarded["next_instruction"], "instruction-structured-actual")
                self.assertEqual(task, self.requests["G"])
                self.assertNotIn("structured-actual", repr(self.requests["G"]))

    def test_seven_decisions_per_path_and_three_separate_diagnostics(self):
        for fault in (None, dict(verdict="反驳")):
            run = self.trial(fault=fault)
            used = set()
            self.assertEqual(set(run["arms"]), {"N", "X", "G"})
            for arm, path in run["arms"].items():
                ids = path["calls"]
                self.assertEqual(len(set(ids)), 7)
                self.assertEqual([self.requests[k][0] for k in ids],
                                 ["T00", "M00", "T01", "M01", "M01", "T02", "F"])
                mode = "normal" if arm == "N" else "structured"
                self.assertEqual(ids[3:5], [run["reviews"][m]["actual"] for m in ("raw", mode)])
                self.assertEqual(path["logical_fits"], 110)
                used.update(ids)
            probes = {labels["flipped"] for labels in run["reviews"].values()}
            self.assertEqual(len(probes), 3)
            self.assertEqual(set(self.requests)-used, probes)


if __name__ == "__main__":
    unittest.main()
