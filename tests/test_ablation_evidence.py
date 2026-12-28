"""Rebuild the published comparison from terminal records. Standard library only."""
from pathlib import Path
import json
import unittest

from experiments.ablation import audit, history, report


HERE = Path(report.__file__).resolve().parent


class PublicEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE/"evidence"/"trial.json").read_text(encoding="utf8"))

    def test_public_decisions_and_tables(self):
        stats = audit.verify(self.data)
        self.assertEqual(stats["trajectories"], 60)
        self.assertEqual(stats["logical_fits"], 6600)
        self.assertGreater(stats["requests"], 0)
        splits, decisions = report.tables(self.data)
        for filename, rows in (("paired.csv", splits), ("decisions.csv", decisions),
                               ("history.csv", list(history.rows()))):
            self.assertEqual((HERE/filename).read_text(encoding="utf8"), report.render(rows))

    def test_pins_bind_actions_but_exclude_later_scores(self):
        record = self.data["seeds"][0]
        pin = self.data["pins"][str(record["seed"])]["sha256"]
        self.assertEqual(audit.identifier(dict(record, scores={})), pin)
        self.assertNotEqual(audit.identifier(dict(record, calls={})), pin)

    def test_selector_never_sees_holdout_or_proposal_text(self):
        for example in self.data["seeds"]:
            for node in example["nodes"].values():
                evidence = node["feedback"]
                self.assertEqual(set(evidence), {"stage", "parent", "parent_mse", "groups",
                                                  "candidates", "eligible"})
                self.assertEqual(evidence["eligible"], node["eligible"])
                for option in evidence["candidates"]:
                    self.assertEqual(set(option), {"name", "mse", "gain", "sd",
                                                    "mae100_increase", "rejected", "region_pct"})
                    self.assertEqual(option["mse"], example["summary"][option["name"]]["mse"])


if __name__ == "__main__":
    unittest.main()
