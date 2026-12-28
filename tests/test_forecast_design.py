"""Synthetic tests for predictions before selection and revisions after measurement."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.forecast.design import Graph
from experiments.forecast.policy import match
from experiments.memory.source import SEEDS
from experiments.position import design as position
from experiments.verified import training as tr


class ForecastDesign(unittest.TestCase):
    def trial(self, decline=False, change=None, second=True):
        seed = 30
        requests = {}
        failures = [
            dict(parent="base", model="overlap", feature="overlap", gain=2., sd=1.,
                 mae100_increase=1.6, failures=["mae"], regions={}),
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
                # A previous MAE-only rejection acquires two new failure reasons.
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
                    self.assertEqual(set(props[prefix+reason]["enum"]), {"消失", "仍在"})
                    extra[prefix+reason] = "消失"
                self.assertEqual(set(props[prefix+"gate"]["enum"]), {"通过", "拒绝"})
                extra[prefix+"gate"] = "通过"
                extra[prefix+"basis"] = "pre-" + old["model"]
            self.assertEqual({k for k in props if k.startswith("test_")}, set(extra))
            if "judgment" in props:
                self.assertIn("outcome", data)
                first = stage == "M01"
                verdict = "吻合" if first else "不符"
                extra.update(judgment="未复试" if decline or (not first and not second) else verdict,
                             revision="first-update" if first else "last-update")
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                for i, row in enumerate(failures, 1):
                    if f"reason_{i}" in props:
                        extra[f"reason_{i}"] = "mae" if "mae" in row["failures"] else "gain+region"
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

    def test_forecasts_are_ordered_filtered_and_passed_before_selection(self):
        run, calls = self.trial()
        path = calls["P"]
        for plan_idx, task_idx, parent in ((1, 2, "base"), (4, 5, "interface")):
            tests = [{k: f[k] for k in ("parent", "model", "feature", "failures")}
                     for f in run["archive"]["failures"] if f["parent"] == parent]
            self.assertEqual(path[plan_idx][2]["tests"], tests)
            prior = path[task_idx][2]["prior_predictions"]
            self.assertEqual([p["model"] for p in prior], [t["model"] for t in tests])
            for p, old in zip(prior, tests):
                self.assertEqual(p["conditions"], {k: "消失" for k in old["failures"]})
                self.assertEqual(p["expected"], "通过")
                self.assertEqual(p["basis"], "pre-" + old["model"])
                self.assertNotIn("selected", p)
                self.assertNotIn("actual", p)
        predictions = run["predictions"]
        self.assertEqual([(p["stage"], p["model"], p["selected"]) for p in predictions],
                         [("T01", "overlap", False), ("T01", "radial", True),
                          ("T02", "overlap+interface", True)])

    def test_future_scores_cannot_change_current_prompts(self):
        _, original = self.trial()
        for stage, through in (("T01", 3), ("T02", 6)):
            _, changed = self.trial(change=stage)
            self.assertEqual(original["P"][:through], changed["P"][:through])
            self.assertNotEqual(original["P"][through], changed["P"][through])

    def test_measured_outcomes_include_new_failures_and_the_first_revision_is_forwarded(self):
        run, calls = self.trial()
        first, last = run["revisions"]
        self.assertEqual([r["stage"] for r in (first, last)], ["T01", "T02"])
        self.assertTrue(first["previous"] and last["previous"])
        self.assertEqual(first["actual"], [])
        self.assertEqual(set(last["actual"]), {"gain", "mae", "region_2"})
        self.assertEqual([r["judgment"] for r in (first, last)], ["吻合", "不符"])
        for row in (first, last):
            self.assertEqual(match(row["prediction"], row["actual"]), row["judgment"])
        self.assertEqual([r["revision"] for r in (first, last)], ["first-update", "last-update"])
        path = calls["P"]
        self.assertIn("first-update", repr(path[4][2]))
        self.assertIn("first-update", repr(path[5][2]["first_revision"]))
        self.assertNotIn("last-update", repr(path[5][2]))
        self.assertIn("region_2", repr(path[6][2]["outcome"]))

    def test_declining_a_retest_and_an_empty_old_menu_are_not_measured_retests(self):
        run, _ = self.trial(decline=True)
        self.assertTrue(all(not p["selected"] for p in run["predictions"]))
        for r in run["revisions"]:
            self.assertFalse(r["previous"])
            self.assertIsNone(r["prediction"])
            self.assertEqual(r["judgment"], "未复试")
        run, calls = self.trial(second=False)
        self.assertEqual(calls["P"][4][2]["tests"], [])
        self.assertEqual(calls["P"][5][2]["prior_predictions"], [])
        self.assertFalse(run["revisions"][-1]["previous"])

    def test_matched_budgets_and_random_draw_is_a_single_legal_alternative(self):
        run, calls = self.trial()
        self.assertEqual(set(calls), {"D", "P", "R"})
        used = set()
        for arm, path in run["arms"].items():
            self.assertEqual(path["logical_fits"], 110)
            used.update(path["calls"])
            self.assertEqual([c[0] for c in calls[arm]],
                             ["T00", "M00", "T01", "M01", "M01", "T02", "F"])
            seen = {"base"}
            for i, pid in enumerate(path["proposal_ids"]):
                p = run["proposals"][pid]
                seen.update(p["pair"])
                _, _, data, api = calls[arm][(2, 5)[i]]
                if arm == "R":
                    draw = data["draw"]
                    self.assertIn(draw, [r["name"] for r in data["menu"]])
                    self.assertNotEqual(draw, data["anchor"]["name"])
                    self.assertEqual(api["input_schema"]["properties"]["explore"]["enum"], [draw])
                    self.assertEqual([r["name"] for r in p["rows"] if r["model"] == p["explorer"]],
                                     [draw])
                else:
                    self.assertNotIn("draw", data)
            self.assertEqual(len(seen), 5)
            if arm != "P":
                for _, _, data, _ in calls[arm]:
                    for key in ("tests", "prior_predictions", "first_revision", "outcome"):
                        self.assertNotIn(key, data)
        self.assertEqual(len(used), 21)


if __name__ == "__main__":
    unittest.main()
