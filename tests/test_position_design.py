"""Synthetic checks for independent display, answer-code and name interventions."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from experiments.ablation.cache import NAMES, SEEDS
from experiments.ablation.design import menu
from experiments.position import design
from experiments.position.run import check_menu, validate_action
from experiments.verified import training as tr


SOURCES = "REBPCXNS"


class PositionControls(unittest.TestCase):
    def test_layout_changes_only_the_intended_factors(self):
        cases = (("T01", "base", {"base"}),
                 ("T02", "overlap", {"base", "loading", "overlap"}),
                 ("T02", "base", {"base", "loading", "overlap"}))
        for stage, parent, seen in cases:
            available = menu(parent, seen)
            for seed in SEEDS:
                with self.subTest(stage=stage, parent=parent, seed=seed):
                    layouts = {s: design.layout(seed, stage, s, parent, available[:]) for s in SOURCES}
                    order = {s: [r["model"] for r in rows] for s, rows in layouts.items()}
                    labels = {s: {r["model"]: r["code"] for r in rows} for s, rows in layouts.items()}
                    for s, rows in layouts.items():
                        self.assertCountEqual(order[s], available)
                        for row in rows:
                            added, = set(tr.policy(row["model"])) - set(tr.policy(parent))
                            self.assertEqual(row["name"], added)
                    for s in "EBCN":
                        self.assertEqual(order[s], available)
                    for s in "XS":
                        self.assertEqual(order[s], order["P"])
                    for s in "EBP":
                        self.assertEqual(labels[s], dict(zip(available, "ABCD")))
                    self.assertEqual(labels["X"], labels["C"])
                    self.assertCountEqual(labels["C"].values(), "ABCD"[:len(available)])
                    for s in "NS":
                        self.assertEqual(set(labels[s].values()), {None})
                    self.assertEqual(layouts["X"], design.layout(seed, stage, "X", parent, available[:]))

    def test_balanced_position_and_code_frequencies(self):
        for stage, parent, available in (("T01", "base", list(tr.OPTIONS)),
                                         ("T02", "overlap", menu("overlap", {"overlap"})),
                                         ("T02", "base", ["interface", "radial"])):
            counts = Counter()
            for seed in SEEDS:
                rows = design.layout(seed, stage, "X", parent, available[:])
                for index, row in enumerate(rows):
                    counts[row["model"], index] += 1
                    counts[row["model"], row["code"]] += 1
            size = len(available)
            for name in available:
                for tag in [*range(size), *"ABCD"[:size]]:
                    self.assertIn(counts[name, tag], {len(SEEDS)//size, (len(SEEDS)+size-1)//size})

    def test_rendered_order_and_answer_vocabulary(self):
        api = {"name": "propose_two"}
        for source in ("X", "S"):
            rows = design.layout(20, "T01", source, "base", list(tr.OPTIONS))
            signals = {k: i / 10 for i, k in enumerate(tr.OPTIONS)}
            data = {"menu": design.presented(rows, signals)}
            for item, row in zip(data["menu"], rows, strict=True):
                self.assertEqual(item["signal"], signals[row["name"]])
                self.assertEqual(item.get("code"), row["code"])
                self.assertEqual("code" in item, source == "X")
            messages = [{"role": "user", "content": "prompt " + json.dumps({"task": data})}]
            check_menu(messages, data)
            with self.assertRaises(RuntimeError):
                check_menu(messages, {"menu": data["menu"][::-1]})
            field = "name" if source == "S" else "code"
            a, b = [r[field] for r in rows[:2]]
            validate_action({"first": a, "second": b}, data, api)
            for invalid in (a, "A" if source == "S" else "loading"):
                with self.assertRaises(ValueError):
                    validate_action({"first": a, "second": invalid}, data, api)


class ClosedLoop(unittest.TestCase):
    def setUp(self):
        self.calls = {}
        self.reject = False

    def panel(self, name):
        active = tr.policy(name)
        gain = sum(10 - tr.OPTIONS.index(k) for k in active)
        mse = 100 + gain if self.reject else 100 - gain
        signals = {k: 1 / (1+i) for i, k in enumerate(tr.OPTIONS) if k not in active}
        rows = [dict(seed=20, split="s20", key=name, repeat=r, mse=mse, mae=10,
                     signals=signals, groups={"1": dict(n=14, mse=mse)})
                for r in tr.repeats(20)]
        return dict(mse=mse, rows=rows, signals=signals, fit={"pass": True})

    def ask(self, label, stage, prompt, data, api):
        self.assertNotIn(label, self.calls)
        self.calls[label] = (stage, deepcopy(data))
        if stage == "T00":
            return {"add": "baseline", "hypothesis": "start"}
        if stage == "M00":
            return {"instruction": "compare"}
        if stage in ("M01", "F"):
            return {"artifact": data["eligible"][-1], "reason": "check branch"}
        if api["name"] == "propose_two":
            self.assertNotIn("signals", data)
            self.assertNotIn("groups", data)
            self.assertNotIn("groups", data["previous"])
            for k in ("first", "second"):
                self.assertNotIn("enum", api["input_schema"]["properties"][k])
            tokens = [r.get("code") or r["name"] for r in data["menu"]]
            return {"first": tokens[0], "second": tokens[1], "hypothesis": "first two"}
        return {"pair": "AB", "hypothesis": "legacy"}

    def test_full_matrix_and_shared_evidence(self):
        run = design.Graph(20, self.panel, self.ask).run()
        self.assertEqual(set(run["arms"]), {s+c for s in SOURCES for c in "RM"})
        for source in SOURCES:
            rule = run["arms"][source+"R"]
            meta = run["arms"][source+"M"]
            self.assertEqual(rule["steps"][0], meta["steps"][0])
            self.assertNotEqual(rule["history"][1], meta["history"][1])
        for arm, path in run["arms"].items():
            seen = {"base"}
            for i, key in enumerate(path["steps"]):
                node = run["nodes"][key]
                proposal = run["proposals"][path["proposal_ids"][i]]
                self.assertEqual(node["parent"], path["history"][i])
                self.assertEqual(node["choices"][arm[-1]], path["history"][i+1])
                self.assertCountEqual(node["proposals"], proposal["pair"])
                self.assertEqual(len(node["eligible"]), 2)
                if arm[0] != "R":
                    self.assertCountEqual(proposal["pair"], [r["model"] for r in proposal["rows"][:2]])
                self.assertTrue(seen.isdisjoint(node["proposals"]))
                seen.update(node["proposals"])
            self.assertEqual(len(seen), 5)
            self.assertEqual(path["logical_fits"], 110)
            stages = [self.calls[k][0] for k in path["calls"]]
            expected = [] if arm[0] == "R" else ["T00", "M00", "T01", "T02"]
            if arm[-1] == "M":
                expected += ["M01", "F"]
            self.assertCountEqual(stages, expected)

    def test_all_rejected_exhausts_remaining_edits_without_repeats(self):
        self.reject = True
        run = design.Graph(20, self.panel, self.ask).run()
        for path in run["arms"].values():
            self.assertEqual(path["history"], ["base"]*3)
            self.assertEqual(path["logical_fits"], 110)
            first, last = (run["nodes"][k] for k in path["steps"])
            self.assertEqual(first["eligible"], ["base"])
            self.assertEqual(last["eligible"], ["base"])
            self.assertCountEqual(first["proposals"] + last["proposals"], tr.OPTIONS)


if __name__ == "__main__":
    unittest.main()
