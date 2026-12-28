"""Synthetic paired menus, conditional branches and budget checks. No model or data."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from experiments.ablation import cache, design
from experiments.verified import training as tr


def record(name, mse, region=None, valid=True):
    signals = {k: 1 / (i + 1) for i, k in enumerate(tr.OPTIONS) if k not in tr.policy(name)}
    rows = [dict(seed=20, split="s20", key=name, repeat=r, mse=mse, mae=10,
                 signals=signals, groups={"1": dict(n=14, mse=100 if region is None else region[i])})
            for i, r in enumerate(tr.repeats(20))]
    return dict(mse=mse, rows=rows, signals=signals, fit={"pass": valid})


class CrossedDecisions(unittest.TestCase):
    def setUp(self):
        self.requests = {}
        self.records = {}
        for name in cache.NAMES:
            added = tr.policy(name)
            loss = 100 - sum(10 - tr.OPTIONS.index(k) for k in added)
            self.records[name] = record(name, loss)
        self.graph = design.Graph(20, self.records.__getitem__, self.ask)

    def ask(self, key, stage, prompt, data, api):
        self.assertNotIn(key, self.requests)
        self.requests[key] = deepcopy(data)
        if api["name"] == "select_model":
            self.assertEqual(len(data["eligible"]), 2)
            return {"artifact": data["eligible"][int(key.startswith("M-"))]}
        return {"T00": {"hypothesis": "start"}, "M00": {"instruction": "compare"},
                "T01": {"pair": "AB"}, "T02": {"pair": "AB"}}[stage]

    def test_divergent_selection_shares_identical_evidence_then_branches(self):
        run = self.graph.run()
        arms, nodes = run["arms"], run["nodes"]
        self.assertEqual(set(arms), {"RR", "RM", "RT", "LR", "LM", "LT"})
        self.assertEqual(len(nodes), 3)
        self.assertEqual(len({a["steps"][0] for a in arms.values()}), 1)
        self.assertEqual(arms["RM"]["steps"], arms["LM"]["steps"])
        self.assertNotEqual(arms["LM"]["steps"][1], arms["LR"]["steps"][1])
        self.assertEqual(arms["RR"]["calls"], [])
        self.assertEqual(len(arms["LM"]["calls"]), 6)
        for name, arm in arms.items():
            seen = {"base"}
            for i, node_id in enumerate(arm["steps"]):
                node = nodes[node_id]
                self.assertEqual(node["parent"], arm["history"][i])
                self.assertEqual(node["choices"][name[-1]], arm["history"][i+1])
                self.assertEqual(node["state"], "free")
                self.assertEqual(self.requests[node["calls"]["M"]], self.requests[node["calls"]["T"]])
                self.assertEqual(node["feedback"], self.requests[node["calls"]["M"]])
                self.assertTrue(seen.isdisjoint(node["proposals"]))
                seen.update(node["proposals"])
            self.assertEqual(len(seen), 5)
            self.assertEqual(arm["logical_fits"], 110)
        for parent in ("loading", "overlap"):
            request = self.requests["L2-"+parent]
            self.assertEqual(request["parent"], parent)
            self.assertEqual(request["previous"], nodes[arms["RR"]["steps"][0]]["feedback"])

    def test_no_anchor_exemption_for_small_group_and_invalid_alternative(self):
        parent = "overlap"
        alt = "overlap+interface"
        self.records[tr.ANCHOR] = record(tr.ANCHOR, 70, [120]*6+[100])
        self.records[alt] = record(alt, 80, valid=False)
        key = self.graph.evaluate("F", parent, [tr.ANCHOR, alt])
        node = self.graph.nodes[key]
        check = node["checks"][tr.ANCHOR]
        self.assertEqual(check["failures"], ["region_1"])
        self.assertEqual(check["evidence"]["groups"]["1"]["n"], 14)
        self.assertEqual(check["evidence"]["groups"]["1"]["worse"], 6)
        self.assertEqual(node["checks"][alt]["failures"], ["refit"])
        self.assertEqual((node["state"], node["eligible"]), ("rollback", [parent]))
        self.assertEqual(node["choices"], dict.fromkeys("RMT", parent))
        self.assertFalse(self.requests)

    def test_rollback_consumes_budget_then_uses_remaining_two_edits(self):
        self.records["loading"] = record("loading", 101)
        self.records["overlap"] = record("overlap", 102)
        self.records["radial"] = record("radial", 99, valid=False)
        run = self.graph.run()
        for arm in run["arms"].values():
            first, second = (run["nodes"][k] for k in arm["steps"])
            self.assertEqual([first["state"], second["state"]], ["rollback", "single"])
            self.assertEqual(set(second["proposals"]), {"interface", "radial"})
            self.assertEqual(arm["history"], ["base", "base", "interface"])
            self.assertEqual(arm["logical_fits"], 110)
            self.assertFalse(first["calls"] or second["calls"])

    def test_invalid_initial_refit_and_out_of_menu_choice_stop_the_run(self):
        self.records["base"]["fit"]["pass"] = False
        with self.assertRaisesRegex(RuntimeError, "Invalid parent"):
            self.graph.run()
        self.records["base"]["fit"]["pass"] = True
        graph = design.Graph(20, self.records.__getitem__, Mock(return_value={"artifact": "base"}))
        with self.assertRaisesRegex(RuntimeError, "Unverified choice"):
            graph.run()


class TrainingCache(unittest.TestCase):
    def test_paired_rows_cannot_use_another_splits_refit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "train" / "seed-20"
            for row in record("base", 100)["rows"]:
                tr.save(folder / f"base.{row['repeat']}.json", row)
            tr.save(folder / "base.fit.json", dict(seed=20, key="base", split="other", result={"pass": True}))
            with self.assertRaisesRegex(RuntimeError, "Wrong training split"):
                design.panel(root, 20, "base")

    def test_cache_process_uses_bounded_folds_and_refits(self):
        with patch.object(cache.tr, "one") as fold:
            cache.process((Path("cache"), 20, "overlap", 106))
            fold.assert_called_once_with((Path("cache"), 20, 106, ("overlap",), True))
        with patch.object(cache.demo, "d0", return_value=[]), patch.object(
                cache.demo, "split", return_value=(["training"], ["held"], "s20")), patch.object(
                cache.refit, "check", return_value={"pass": True}) as refit, patch.object(cache.tr, "save"):
            cache.process((Path("cache"), 20, "overlap", None))
            refit.assert_called_once_with(["training"], ("overlap",), True)
