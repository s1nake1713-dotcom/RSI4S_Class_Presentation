"""Synthetic tests for predictions before selection and revisions after measurement."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.calibration.design import Graph
from experiments.calibration.policy import match, feedback, measure, status, site
from experiments.memory.source import SEEDS
from experiments.position import design as position
from experiments.verified import training as tr


class CalibrationDesign(unittest.TestCase):
    def trial(self, decline=False, change=None, second=True):
        seed = 30
        requests = {}
        failures = [
            dict(parent="base", model="overlap", feature="overlap", gain=-2., sd=1.,
                 mae100_increase=.1, failures=["gain"], regions={}),
            dict(parent="base", model="radial", feature="radial", gain=-1., sd=1.,
                 mae100_increase=.1, failures=["gain", "region_2"],
                 regions={"2": dict(n=90, drift_pct=19., worse=6)})]
        if second:
            failures.append(dict(failures[0], parent="interface", model="overlap+interface"))
        lesson = dict(op="summarize_history", lessons="unchecked-marker",
                      limits="uncertain transfer", plan="check available evidence")
        archive = {seed: dict(seed=seed, split="fake", failures=failures, lesson=lesson)}

        def panel(name):
            active = tr.policy(name)
            gains = dict(loading=4, overlap=7, interface=20, radial=9)
            mse = 100 - sum(gains[k] for k in active)
            mae = 10.
            if name == "radial":
                mse = 92.34567 if change == "T01" else 91.54321
            if name == "overlap+interface":
                # A previous gain rejection acquires two new failure reasons.
                mse = 75.98765 if change == "T02" else 95.65432
                mae = 12.
            weights = dict(loading=.1, overlap=.4, interface=.7, radial=.9)
            signals = {k: weights[k] for k in tr.OPTIONS if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=mae,
                         signals=signals, groups={"2": dict(n=457, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, signals=signals, rows=rows, fit={"pass": True})

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, requests)
            requests[label] = (stage, prompt, deepcopy(data), deepcopy(api))
            self.assertNotIn("unchecked-marker", repr(data))
            props = api["input_schema"]["properties"]
            extra = {}
            for i, old in enumerate(data.get("tests", []), 1):
                prefix = f"test_{i}_"
                for reason in old["failures"]:
                    key = prefix+reason
                    if label.startswith("N"):
                        extra[key+"_delta"] = "-4.5"
                        extra[key+"_worse"] = "2"
                        if reason == "gain":
                            extra[key+"_sd"] = "1.2"
                    else:
                        self.assertEqual(set(props[key]["enum"]), {"消失", "仍在"})
                        extra[key] = "消失"
                self.assertEqual(set(props[prefix+"gate"]["enum"]), {"通过", "拒绝"})
                extra[prefix+"gate"] = "通过"
                extra[prefix+"basis"] = "pre-" + old["model"]
            self.assertEqual({k for k in props if k.startswith("test_")}, set(extra))
            if "judgment" in props:
                self.assertIn("outcome", data)
                first = stage == "M01"
                verdict = "吻合" if first else "不符"
                extra.update(error_site="全对", judgment="未复试" if decline or (not first and not second) else verdict,
                             revision="first-update" if first else "last-update")
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                for i, row in enumerate(failures, 1):
                    if f"reason_{i}" in props:
                        extra[f"reason_{i}"] = "gain" if len(row["failures"]) == 1 else "gain+region"
                return dict(hypothesis_a="A", hypothesis_b="B", instruction="plan", **extra)
            if stage in ("T01", "T02"):
                default = "radial" if stage == "T01" else "overlap"
                choice = data.get("draw", "loading" if decline else default)
                self.assertIn(choice, [r["name"] for r in data["menu"]])
                if stage == "T01":
                    extra["forecast"] = "下降"
                return dict(explore=choice, hypothesis="try", **extra)
            if api["name"] == "review_prediction":
                return dict(op="review_prediction", verdict="支持", reason="draft",
                            next_instruction="check", **extra)
            if api["name"] == "plan_experiment":
                return dict(forecast="下降", observed="下降", verdict="支持", reason="review",
                            focus=data["options"][0]["name"], next_instruction="test", **extra)
            self.assertEqual(stage, "F")
            return dict(artifact=data["eligible"][0], reason="legal", **extra)

        with patch.object(position, "SEEDS", SEEDS):
            run = Graph(seed, panel, ask, archive).run()
        self.assertEqual(set(requests), {k for p in run["arms"].values() for k in p["calls"]})
        calls = {arm: [requests[k] for k in path["calls"]] for arm, path in run["arms"].items()}
        return run, calls

    def test_feedback_only_after_execution(self):
        run, calls = self.trial()
        for prefix in ("C", "N"):
            a, b = calls[prefix+"0"], calls[prefix+"1"]
            self.assertEqual(a[:3], b[:3])
            self.assertNotIn("verifier", a[3][2])
            for i in (3, 6):
                self.assertEqual(a[i][2]["measured"], b[i][2]["measured"])
                self.assertEqual(a[i][2]["outcome"], b[i][2]["outcome"])
                card = b[i][2]["verifier"]
                self.assertIsNotNone(card)
                self.assertEqual(bool(card["measured_minus_forecast"]), prefix == "N")
                self.assertNotIn("judgment", card)
                self.assertNotIn("error_site", card)
            self.assertEqual(b[4][2]["first_revision"], b[5][2]["first_revision"])
            self.assertEqual(b[4][2]["first_revision"]["feedback"], b[3][2]["verifier"])
            self.assertNotIn("last-update", repr(b[:6]))
        self.assertEqual(len(run["arms"]), 4)
        self.assertEqual(sum(len(v) for v in calls.values()), 28)
        self.assertEqual(calls["N1"][3][2]["verifier"]["measured_minus_forecast"]["gain"]["worse"], -2)

    def test_unselected_result_never_used(self):
        _, calls = self.trial(decline=True)
        _, changed = self.trial(decline=True, change="T01")
        self.assertEqual(changed, calls)
        for path in calls.values():
            for i in (3, 6):
                self.assertIsNone(path[i][2]["outcome"]["prediction"])
                self.assertNotIn("verifier", path[i][2])
                self.assertEqual(path[i][2]["measured"], {})

    def test_thresholds_signs_and_joint_check(self):
        self.assertEqual(status("gain", dict(delta=-2., sd=4.)), "仍在")
        self.assertEqual(status("region_2", dict(delta=10., worse=6)), "消失")
        self.assertEqual(status("region_2", dict(delta=11., worse=5)), "消失")
        self.assertEqual(status("region_2", dict(delta=11., worse=6)), "仍在")
        pred = dict(conditions={"gain":"消失"}, numbers={}, expected="通过")
        self.assertEqual(site(pred, ["gain"]), "两者错")
        self.assertEqual(site(pred, ["region_1"]), "仅验收错")
        self.assertEqual(match(pred, ["gain"]), "不符")
        self.assertEqual(site(dict(pred, expected="拒绝"), ["gain"]), "仅条件错")
        self.assertIsNone(feedback(None, [], None))
        obs = measure(["gain"], dict(repeats=7, mean=1, sd=2, gains=[2,2,2,2,0,-1,0]))
        self.assertEqual(obs["gain"], dict(delta=-1, sd=2, worse=1))
