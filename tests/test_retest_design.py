"""Synthetic checks for the independent summary and retest interventions."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments.memory.source import SEEDS
from experiments.position import design as position
from experiments.retest.design import Graph
from experiments.retest.facts import fact
from experiments.verified import training as tr


REASONS = {"gain", "mae", "region", "gain+mae", "gain+region", "mae+region",
           "gain+mae+region", "refit", "unknown"}


class RetestDesign(unittest.TestCase):
    def trial(self, too_few=False, decline=False):
        self.requests = {}
        seed = 30
        failures = [
            dict(parent="base", feature="radial", model="radial", gain=-1., sd=1.,
                 mae100_increase=.1, failures=["gain", "region_2", "region_3"],
                 regions={"2": dict(n=90, drift_pct=19., worse=6),
                          "3": dict(n=100, drift_pct=12., worse=7)}),
            dict(parent="interface", feature="overlap", model="overlap+interface",
                 gain=2., sd=1., mae100_increase=1.6, failures=["mae"], regions={})]
        if too_few:
            # A sole non-rejected feature cannot fill two distinct experimental slots.
            failures = [dict(failures[0], feature=k, model=k) for k in ("loading", "overlap", "radial")]
        lesson = dict(op="summarize_history", lessons="raw-marker", limits="unknown transfer",
                      plan="check against current evidence")
        archive = {seed: dict(seed=seed, split="fake", failures=failures, lesson=lesson)}

        def panel(name):
            active = tr.policy(name)
            gains = dict(loading=4, overlap=7, interface=20, radial=9)
            mse = 100 - sum(gains[k] for k in active)
            # The strongest signal was rejected at each parent. At the second
            # parent radial is a fresh experiment despite its old base rejection.
            weights = dict(loading=.1, overlap=.4 if not active else .95, interface=.7, radial=.9)
            signals = {k: weights[k] for k in tr.OPTIONS if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=10,
                         signals=signals, groups={"2": dict(n=457, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, signals=signals, rows=rows, fit={"pass": True})

        def choose(rows, old):
            names = [r["name"] for r in rows]
            if not decline and old in names:
                return old
            self.assertIn("loading", names)
            return "loading"

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, self.requests)
            self.requests[label] = (stage, prompt, deepcopy(data), deepcopy(api))
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                props = api["input_schema"]["properties"]
                self.assertEqual(data["old_tests"], [dict(parent=f["parent"], feature=f["feature"])
                                                    for f in failures])
                codes = {f"reason_{i+1}": "mae" if "mae" in f["failures"] else "gain+region"
                         for i, f in enumerate(failures)}
                self.assertEqual({k for k in props if k.startswith("reason_")}, set(codes))
                for key in codes:
                    self.assertEqual(set(props[key]["enum"]), REASONS)
                return dict(hypothesis_a="A", hypothesis_b="B", instruction="plan", **codes)
            if stage == "T01":
                return dict(explore=choose(data["menu"], "radial"), forecast="下降", hypothesis="try")
            if api["name"] == "review_prediction":
                return dict(op="review_prediction", verdict="支持", reason="review",
                            next_instruction="check")
            if api["name"] == "plan_experiment":
                return dict(forecast="下降", observed="下降", verdict="支持", reason="checked",
                            focus=choose(data["options"], "overlap"), next_instruction="test")
            if stage == "T02":
                return dict(explore=data["suggestion"], hypothesis="second")
            self.assertEqual(stage, "F")
            return dict(artifact=data["eligible"][0], reason="legal")

        with patch.object(position, "SEEDS", SEEDS):
            return Graph(seed, panel, ask, archive).run()

    def test_summary_visible_only_at_planning_and_proposal_steps(self):
        run = self.trial()
        self.assertEqual(set(run["arms"]), {"U0", "U1", "V0", "V1"})
        self.assertNotEqual(run["archive"]["lesson"], run["archive"]["checked"])
        for arm, path in run["arms"].items():
            source = run["archive"]["checked" if arm[0] == "V" else "lesson"]
            summary = {k: source[k] for k in ("lessons", "limits", "plan")}
            for i, label in enumerate(path["calls"]):
                stage, _, data, api = self.requests[label]
                with self.subTest(arm=arm, stage=stage, tool=api["name"]):
                    visible = stage in ("M00", "T01", "T02") or api["name"] == "plan_experiment"
                    self.assertEqual(visible, i in (1, 2, 4, 5))
                    if visible:
                        self.assertEqual(data["archive"]["summary"], summary)
                        self.assertNotIn("records", data["archive"])
                        self.assertNotIn("failures", data["archive"])
                    else:
                        self.assertIsNone(data.get("archive"))
        for version in "UV":
            a, b = (run["arms"][version + switch]["calls"][1] for switch in "01")
            self.assertEqual(self.requests[a], self.requests[b])

    def test_only_facts_are_replaced_and_each_subgroup_needs_evidence(self):
        archive = self.trial()["archive"]
        text = archive["checked"]["lessons"]
        self.assertEqual(archive["checked"], dict(archive["lesson"], lessons=text))
        self.assertNotIn("raw-marker", text)
        for witness in ("-1.0000", "19.00%", "12.00%", "1.6000"):
            self.assertIn(witness, text)
        with self.assertRaisesRegex(ValueError, "without a witness"):
            fact(dict(archive["failures"][0], regions={}))

    def test_filter_after_shuffle_and_reserve_retests_for_the_explorer(self):
        run = self.trial()
        old = {(r["parent"], r["model"]) for r in run["archive"]["failures"]}
        reference = run["arms"]["U1"]["proposal_ids"]
        used = set()
        for arm, path in run["arms"].items():
            ids = path["calls"]
            self.assertEqual([self.requests[k][0] for k in ids],
                             ["T00", "M00", "T01", "M01", "M01", "T02", "F"])
            used.update(ids)
            self.assertEqual(path["logical_fits"], 110)
            self.assertEqual(path["history"][:2], ["base", "interface"])
            self.assertEqual(len(path["proposal_ids"]), 2)
            seen = {"base"}
            for i, pid in enumerate(path["proposal_ids"]):
                with self.subTest(arm=arm, round=i):
                    p = run["proposals"][pid]
                    parent = path["history"][i]
                    self.assertEqual(p["parent"], parent)
                    full = run["proposals"][reference[i]]["full_rows"]
                    self.assertEqual(p["full_rows"], full)
                    fresh = [r for r in full if (parent, r["model"]) not in old]
                    self.assertEqual(len(full), (4, 3)[i])
                    self.assertEqual(p["rows"], full if arm.endswith("1") else fresh)
                    self.assertEqual(p["anchor"], ("interface", "interface+radial")[i])
                    self.assertEqual((parent, p["explorer"]) in old, arm.endswith("1"))
                    task = self.requests[ids[(2, 5)[i]]][2]
                    self.assertEqual([r["name"] for r in task["menu"]],
                                     [r["name"] for r in p["rows"] if r["model"] != p["anchor"]])
                    self.assertEqual(set(p["pair"]), {p["anchor"], p["explorer"]})
                    seen.update(p["pair"])
            self.assertEqual(len(seen), 5)
        self.assertEqual(used, set(self.requests))
        self.assertEqual(len(used), 28)

    def test_retest_permission_does_not_force_a_retest(self):
        run = self.trial(decline=True)
        for path in run["arms"].values():
            first, second = (run["proposals"][k] for k in path["proposal_ids"])
            self.assertEqual((first["explorer"], second["explorer"]),
                             ("loading", "loading+interface"))

    def test_no_backfilling_when_fresh_budget_is_impossible(self):
        with self.assertRaisesRegex(RuntimeError, "Cannot match two fresh candidates"):
            self.trial(too_few=True)


if __name__ == "__main__":
    unittest.main()
