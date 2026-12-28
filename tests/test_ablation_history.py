"""Checks for retrospective menu reconstruction, without any new inference."""
import json
import unittest

from experiments.ablation import history


class HistoryReplay(unittest.TestCase):
    def test_restored_choice_is_distinct_from_replaced_singleton(self):
        rows = list(history.rows())
        self.assertEqual(len(rows), 80)
        additions = [(r["arm"], r["seed"]) for r in rows if r["newly_free"]]
        self.assertEqual(additions, [("enhanced", 12), ("rule", 12)])
        bounded = {r["seed"]: r for r in rows if r["round"] == "bounded"
                   and r["arm"] == "enhanced" and r["stage"] == "F"}
        self.assertEqual((bounded[10]["status"], bounded[10]["parent_status"]),
                         ("single", "rollback"))
        self.assertEqual(bounded[10]["parent_only"], "overlap")
        self.assertEqual(bounded[12]["added"], "overlap+interface")

    def test_missing_check_cannot_be_treated_as_a_rejection(self):
        path = history.EVIDENCE / "bounded" / "enhanced-12.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["checks"] = [c for c in record["checks"] if c["stage"] != "T02"]
        with self.assertRaisesRegex(ValueError, "proposal checks"):
            list(history.menus(record, "bounded", 12, "enhanced"))
