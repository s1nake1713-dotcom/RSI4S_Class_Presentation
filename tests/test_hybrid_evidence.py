"""Cross-check the released paired trajectories and the actual exploration slot."""
import json
import unittest
from experiments.hybrid import report, audit, design, showcase


class PublicTrial(unittest.TestCase):
    folder = report.HERE

    @classmethod
    def setUpClass(cls):
        cls.trial = json.loads((cls.folder/"evidence"/"trial.json").read_text(encoding="utf8"))

    def test_pins_and_tables(self):
        counts = audit.audit(self.trial)
        self.assertEqual(counts["paths"], 100)
        self.assertEqual(counts["logical_fits"], 11000)
        for name, rows in zip(["paired", "exploration"], report.tables(self.trial), strict=True):
            self.assertEqual((self.folder/(name+".csv")).read_text(encoding="utf8"), report.render(rows))

    def test_menu_exactly_matches_the_committed_schedule(self):
        for d in self.trial["seeds"]:
            for p in d["proposals"].values():
                expected = design.layout(d["seed"], p["stage"], "S", p["parent"], p["available"])
                self.assertEqual(expected, p["rows"])
            for arm, trail in d["arms"].items():
                seen = {"base"}
                used = []
                for pid, step in zip(trail["proposal_ids"], trail["steps"], strict=True):
                    proposal = d["proposals"][pid]
                    self.assertEqual(proposal["available"], design.menu(proposal["parent"], seen))
                    used.extend(proposal["calls"])
                    seen.update(proposal["pair"])
                    if arm[1] == "M":
                        used.append(d["nodes"][step]["calls"]["M"])
                self.assertEqual(trail["calls"], used)
                self.assertEqual(len(seen), 5)

    def test_offline_replay_matches_the_released_trial(self):
        rebuilt = showcase.build(self.folder/"evidence"/"trial.json")
        self.assertEqual((self.folder/"demo.html").read_bytes(), rebuilt.encode("utf8"))

    def test_separate_feedback_calls_and_shared_first_round(self):
        for record in self.trial["seeds"]:
            arms = record["arms"]
            for proposer in "HS":
                left, right = [arms[proposer+s] for s in "RM"]
                self.assertEqual(left["proposal_ids"][0], right["proposal_ids"][0])
                self.assertNotEqual(left["proposal_ids"][1], right["proposal_ids"][1])
                self.assertEqual(left["steps"][0], right["steps"][0])
                node = record["nodes"][right["steps"][0]]
                self.assertTrue(node["next_instruction"].strip())
                self.assertEqual(record["calls"][right["calls"][3]]["action"]["next_instruction"],
                                 node["next_instruction"])

    def test_selector_never_receives_order_intervention(self):
        for d in self.trial["seeds"]:
            for node in d["nodes"].values():
                visible = node["feedback"]
                self.assertEqual(set(visible), {"stage", "parent", "parent_mse", "groups",
                                                "candidates", "eligible"})
                self.assertEqual(visible["eligible"], node["eligible"])
                keys = [row["name"] for row in visible["candidates"]]
                self.assertEqual(keys, sorted(node["proposals"], key=audit.NAMES.index))
                for row in visible["candidates"]:
                    self.assertEqual(row["mse"], d["summary"][row["name"]]["mse"])
                    self.assertNotIn("code", row)


class StructuredPlans(PublicTrial):
    folder = report.HERE/"planned"

    def test_plans_are_separate_and_controls_match(self):
        original = json.loads((report.HERE/"evidence"/"trial.json").read_text(encoding="utf8"))
        self.assertEqual(original["backend"], self.trial["backend"])
        self.assertEqual(original["plan"]["inputs"], self.trial["plan"]["inputs"])
        self.assertEqual(set(self.trial["plan"]["code"])-set(original["plan"]["code"]),
                         {"hybrid/plan_check.py", "hybrid/plan_check.md"})
        for left, right in zip(original["seeds"], self.trial["seeds"], strict=True):
            for field in ("seed", "split", "training"):
                self.assertEqual(left[field], right[field])
            before, after = [d["calls"]["plan"]["action"] for d in (left, right)]
            self.assertEqual(before["instruction"], "两个机制和依据")
            self.assertNotEqual(after["instruction"], before["instruction"])
            self.assertNotEqual(after["hypothesis_a"], after["hypothesis_b"])
            for k in ("RR", "RM", "AR", "AM", "UR", "UM"):
                self.assertEqual(left["arms"][k], right["arms"][k])
            for model in left["scores"].keys() & right["scores"].keys():
                self.assertAlmostEqual(left["scores"][model]["mse"], right["scores"][model]["mse"])

    def test_track_changed_proposals_and_final_decisions(self):
        original = json.loads((report.HERE/"evidence"/"trial.json").read_text(encoding="utf8"))
        pairs = list(zip(original["seeds"], self.trial["seeds"], strict=True))

        def changed(getter):
            return {x["seed"] for x, y in pairs if getter(x) != getter(y)}

        def proposals(record, i):
            return record["proposals"][record["arms"]["HM"]["proposal_ids"][i]]["pair"]

        self.assertEqual(changed(lambda d: proposals(d, 0)), {20, 22, 24, 26, 27, 29})
        self.assertEqual(changed(lambda d: proposals(d, 1)), {26, 29})
        self.assertEqual(changed(lambda d: d["arms"]["HM"]["history"][2]), {29})


if __name__ == "__main__":
    unittest.main()
