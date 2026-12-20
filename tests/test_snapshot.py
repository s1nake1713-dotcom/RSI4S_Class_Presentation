"""Check the published pilot without downloading any data or invoking a model."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PilotSnapshot(unittest.TestCase):
    def test_saved_actions_and_config_hashes(self):
        summary = read_json(RESULTS / "summary.json")
        self.assertEqual([r["seed"] for r in summary["runs"]], summary["planned_seeds"])
        for run in summary["runs"]:
            root = RESULTS / "evidence" / f"seed-{run['seed']}"
            split = read_json(root / "split.json")
            self.assertEqual(split["holdout_sha256"], run["holdout_sha256"])
            self.assertEqual((split["train"], split["holdout"]), (457, 100))
            self.assertEqual((split["shared_groups"], split["acquired"]), (0, 0))
            for strategy, field in (("adaptive", "trace"), ("fixed", "fixed_trace")):
                with self.subTest(seed=run["seed"], strategy=strategy):
                    folder = root / strategy
                    trace = read_json(folder / "trace.json")
                    self.assertEqual(trace, run[field])
                    self.assertEqual(len(trace), 3)
                    expected = []
                    for step, entry in enumerate(trace):
                        config = folder / f"T{step:02d}.json"
                        self.assertEqual(sha256(config.read_bytes()).hexdigest(), entry["config_sha256"])
                        self.assertEqual(read_json(config)["enabled_features"], expected)
                        self.assertEqual(entry["policy"], expected)
                        if step < 2:
                            self.assertIn(entry["action"], entry["signals"])
                            expected.append(entry["action"])
                        else:
                            self.assertIsNone(entry["action"])

    def test_paired_results(self):
        summary = read_json(RESULTS / "summary.json")
        with (RESULTS / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(summary["runs"]) + 1)
        self.assertEqual(rows[-1]["seed"], "mean")
        for row, run in zip(rows[:-1], summary["runs"]):
            self.assertEqual(int(row["seed"]), run["seed"])
            self.assertAlmostEqual(float(row["T00"]), run["baseline"])
            for arm in ("fixed", "adaptive"):
                self.assertAlmostEqual(float(row[arm + "_T01"]), run["first_step"][arm])
                self.assertAlmostEqual(float(row[arm + "_T02"]), run[arm])
        for key, expected in summary["means"].items():
            self.assertAlmostEqual(fmean(float(r[key]) for r in rows[:-1]), expected)
            self.assertAlmostEqual(float(rows[-1][key]), expected)


if __name__ == "__main__":
    unittest.main()
