"""Cross-check the released paired trajectories and all randomized menu assignments."""
import json
import unittest
from experiments.position import report, audit, design


class PublicTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = json.loads((report.HERE/"evidence"/"trial.json").read_text(encoding="utf8"))

    def test_pins_and_tables(self):
        counts = audit.audit(self.trial)
        self.assertEqual(counts["paths"], 160)
        self.assertEqual(counts["logical_fits"], 17600)
        for name, rows in zip(["paired", "proposals"], report.tables(self.trial), strict=True):
            self.assertEqual((report.HERE/(name+".csv")).read_text(encoding="utf8"), report.render(rows))

    def test_menu_exactly_matches_the_committed_schedule(self):
        for d in self.trial["seeds"]:
            for p in d["proposals"].values():
                expected = design.layout(d["seed"], p["stage"], p["source"], p["parent"], p["available"])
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


if __name__ == "__main__":
    unittest.main()
