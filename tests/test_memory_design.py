"""Synthetic checks for cross-band targets, memory visibility and proposal budgets."""
from copy import deepcopy
from math import log10
import unittest
from unittest.mock import patch

from experiments.memory.band import target
from experiments.memory.design import Graph
from experiments.memory.source import SEEDS, extract
from experiments.position import design as position
from experiments.verified import training as tr


class MemoryDesign(unittest.TestCase):
    def test_open_band_on_absolute_coordinates(self):
        label = dict(wavelength_spectrum_x=[-601, -600, -599, -450, 449, 450, 451, 600, 601],
                     wavelength_spectrum_y=[1000, 1000, 4, 1000, 1000, 1000, 9, 1000, 1000])
        self.assertAlmostEqual(target(label), log10(100 + 4 + 9))
        for point, value in [(450, 1), (500, -1), (500, float("nan"))]:
            with self.assertRaises(ValueError):
                target(dict(wavelength_spectrum_x=[point], wavelength_spectrum_y=[value]))

    def trial(self, rollback=False, source_split="fake"):
        seed = 30
        self.requests = {}
        self.failures = [dict(parent="base", model="loading", feature="loading", gain=-8.765432,
                              sd=1., mae100_increase=0., regions={}, failures=["gain"])]
        archive = {seed: dict(seed=seed, split=source_split, failures=deepcopy(self.failures),
                              lesson=dict(op="summarize_history", lessons="lesson-marker",
                                          limits="uncertain transfer", plan="check residuals"))}
        archive[31] = dict(seed=31, split="other", failures=[], lesson={"lessons": "wrong-seed"})

        def panel(name):
            active = tr.policy(name)
            gain = sum(10 - tr.OPTIONS.index(k) for k in active)
            mse = 100 + gain if rollback else 100 - gain
            signals = {k: (i+1)/4 for i, k in enumerate(tr.OPTIONS) if k not in active}
            rows = [dict(seed=seed, split="fake", key=name, repeat=r, mse=mse, mae=10,
                         signals=signals, groups={"1": dict(n=457, mse=mse)})
                    for r in tr.repeats(seed)]
            return dict(mse=mse, rows=rows, signals=signals, fit={"pass": True})

        def ask(label, stage, prompt, data, api):
            self.assertNotIn(label, self.requests)
            self.requests[label] = (stage, api["name"], deepcopy(data), prompt)
            self.assertIn("450 < |x| < 600", prompt)
            self.assertNotIn("300 < |x| < 450", prompt)
            self.assertNotIn("wrong-seed", repr(data))
            if stage == "T00":
                return dict(add="baseline", hypothesis="start")
            if stage == "M00":
                return dict(hypothesis_a="A", hypothesis_b="B", instruction="plan")
            if stage == "T01":
                # The old rejection must never blacklist a feature in the new band.
                self.assertIn("loading", [r["name"] for r in data["menu"]])
                return dict(explore="loading", forecast="下降", hypothesis="retest")
            if api["name"] == "review_prediction":
                return dict(op="review_prediction", verdict="支持", reason="draft",
                            next_instruction="verify")
            if api["name"] == "plan_experiment":
                return dict(forecast="下降", observed=data["measurement"]["observed"],
                            verdict="反驳" if rollback else "支持", reason="checked",
                            focus=data["options"][-1]["name"], next_instruction="test")
            if stage == "T02":
                return dict(explore=data["suggestion"], hypothesis="second")
            self.assertEqual(stage, "F")
            return dict(artifact=data["eligible"][0], reason="legal")

        with patch.object(position, "SEEDS", SEEDS):
            return Graph(seed, panel, ask, archive).run()

    def test_wrong_split_stops_before_any_generation(self):
        with self.assertRaisesRegex(RuntimeError, "Wrong source split"):
            self.trial(source_split="different")
        self.assertFalse(self.requests)

    def test_memory_only_reaches_the_four_planning_and_proposal_steps(self):
        run = self.trial()
        reference = run["arms"]["N"]["calls"]
        for arm in ("N", "H", "M"):
            for i, label in enumerate(run["arms"][arm]["calls"]):
                stage, tool, data, prompt = self.requests[label]
                with self.subTest(arm=arm, stage=stage, tool=tool):
                    visible = stage in ("M00", "T01", "T02") or tool == "plan_experiment"
                    self.assertEqual(visible, i in (1, 2, 4, 5))
                    if stage in ("T01", "T02"):
                        self.assertEqual(data["menu"], self.requests[reference[i]][2]["menu"])
                    payload = data.get("archive")
                    if not visible or arm == "N":
                        self.assertIsNone(payload)
                    elif arm == "H":
                        self.assertEqual(payload["records"], self.failures)
                        self.assertNotIn("summary", payload)
                    else:
                        self.assertIn("lesson-marker", repr(payload["summary"]))
                        self.assertNotIn("records", payload)
                    # No raw or summarized marker hidden elsewhere in the request.
                    other = {k: v for k, v in data.items() if k != "archive"}
                    self.assertNotIn("lesson-marker", repr(other) + prompt)
                    self.assertNotIn("-8.765432", repr(other) + prompt)

    def test_archive_deduplicates_enacted_failures_and_ignores_outer_scores(self):
        run = self.trial(rollback=True)
        run["training"] = {"pins": "synthetic"}
        run["nodes"]["unused"] = {}  # An unvisited diagnostic is not a training observation.
        copy = dict(run, scores={"base": {"mse": 123456.}})
        result = extract(30, [run, copy, deepcopy(copy)])
        self.assertEqual(result, extract(30, [run]))
        self.assertEqual(len(result["failures"]), 4)
        self.assertEqual({(r["parent"], r["model"]) for r in result["failures"]},
                         {("base", name) for name in tr.OPTIONS})
        for changed in (dict(seed=31), dict(split="other"), dict(training={})):
            with self.assertRaises(ValueError):
                extract(30, [run, dict(copy, **changed)])

    def test_independent_calls_and_matched_fits_including_rollback(self):
        for rollback in (False, True):
            run = self.trial(rollback)
            self.assertEqual(set(run["arms"]), set("NHMR"))
            used = set()
            for arm, path in run["arms"].items():
                with self.subTest(arm=arm, rollback=rollback):
                    ids = path["calls"]
                    stages = [] if arm == "R" else ["T00", "M00", "T01", "M01", "M01", "T02", "F"]
                    self.assertEqual([self.requests[k][0] for k in ids], stages)
                    self.assertEqual(len(set(ids)), len(ids))
                    self.assertTrue(used.isdisjoint(ids))
                    used.update(ids)
                    self.assertEqual(path["logical_fits"], 110)
                    seen = {"base"}
                    self.assertEqual(len(path["proposal_ids"]), 2)
                    for pid in path["proposal_ids"]:
                        p = run["proposals"][pid]
                        self.assertEqual(p["source"], arm)
                        signals = run["summary"][p["parent"]]["signals"]
                        ranked = sorted(p["rows"], key=lambda r: -signals[r["name"]])
                        self.assertEqual(p["anchor"], ranked[0]["model"])
                        if arm == "R":
                            self.assertEqual(p["explorer"], ranked[1]["model"])
                        seen.update(p["pair"])
                    self.assertEqual(len(seen), 5)
                    if rollback:
                        self.assertEqual(path["history"], ["base"]*3)
            self.assertEqual(used, set(self.requests))
            self.assertEqual(len(used), 21)


if __name__ == "__main__":
    unittest.main()
