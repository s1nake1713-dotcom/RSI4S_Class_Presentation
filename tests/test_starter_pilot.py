"""Review the public dual-agent evidence without accessing a model or the raw data."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import unittest

from experiments.starter.audit import KIT
from experiments.starter.bridge import _strict_action
from experiments.starter.export import STAGES, TASKS

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "experiments" / "starter"
CONTROLS = ROOT / "experiments" / "feature_controls"
ORDER = ("loading", "overlap", "interface", "radial")


def read(name):
    return json.loads(name.read_text(encoding="utf8"))


def csv_data(name):
    with name.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class StarterPilot(unittest.TestCase):
    def test_real_pair_boundaries(self):
        pilot = read(ROOT / "results" / "summary.json")
        scores = csv_data(CONTROLS / "scores.csv")
        search = csv_data(CONTROLS / "search.csv")
        version = None
        for seed in range(3):
            first_requests = []
            for mode in ("score", "meta"):
                with self.subTest(seed=seed, mode=mode):
                    d = read(FOLDER / "evidence" / f"{mode}{seed}.json")
                    plan, frozen, result = d["plan"], d["frozen"], d["result"]
                    self.assertEqual((plan["seed"], plan["feedback"]), (seed, mode))
                    self.assertEqual(plan["kit"], KIT)
                    self.assertEqual(plan["holdout_sha256"], pilot["runs"][seed]["holdout_sha256"])
                    self.assertEqual((plan["train"], plan["holdout"], plan["acquired"]), (457, 100, 0))
                    version = version or d["backend"]
                    self.assertEqual(d["backend"], version)
                    self.assertEqual(set(d["diagnostics"]), {"M00", "M01"} if mode == "meta" else set())
                    self.assertEqual([c["stage"] for c in frozen["calls"]], list(STAGES))
                    self.assertEqual((result["calls"], result["ensemble_fits"]), (6, 12))
                    first_requests.append(frozen["calls"][0]["request"])
                    self.assertEqual(frozen["choice"], d["actions"]["F"]["artifact"])
                    self.assertEqual(frozen["choice"], result["choice"])
                    self.assertEqual(result["selected"], result["holdout_mse_x1000"][frozen["choice"]])
                    self.assertAlmostEqual(result["holdout_mse_x1000"]["T00"], pilot["runs"][seed]["baseline"])
                    policy = []
                    self.assertEqual([r["id"] for r in frozen["evidence"]], list(TASKS))
                    for i, record in enumerate(frozen["evidence"]):
                        t = record["id"]
                        if i:
                            if mode == "meta":
                                self.assertEqual(set(d["diagnostics"][f"M0{i-1}"]), set(ORDER) - set(policy))
                            add = d["actions"][t]["add"]
                            self.assertIn(add, set(ORDER) - set(policy))
                            policy.append(add)
                        ordered = [k for k in ORDER if k in policy]
                        self.assertEqual(record["enabled_features"], ordered)
                        self.assertEqual(record["hypothesis"], d["actions"][t]["hypothesis"])
                        buf = json.dumps({"enabled_features": ordered}, indent=2) + "\n"
                        self.assertEqual(sha256(buf.encode()).hexdigest(), frozen["config_sha256"][t])
                    key = "+".join(ordered)
                    self.assertAlmostEqual(result["holdout_mse_x1000"]["T02"], float(scores[seed][key]))
                    self.assertAlmostEqual(record["oof_mse_x1000"], float(search[seed]["oof_" + key]))
            self.assertEqual(first_requests[0], first_requests[1])

    def test_tool_output_requires_one_intact_action(self):
        good = '{"tool_name":"evaluate","tool_input":{"add":"loading"}}'
        self.assertEqual(_strict_action("<json>" + good + "</json>", "evaluate"), json.loads(good))
        for text in (good + good, good[:-1], '{"response":"done"}',
                     good.replace("evaluate", "finish_experiment"),
                     good.replace('"add"', '"add":"b","add"')):
            with self.assertRaises(ValueError):
                _strict_action(text, "evaluate")

    def test_reported_means(self):
        table = csv_data(FOLDER / "paired.csv")
        self.assertEqual(len(table), 6)
        for r in table:
            info = read(FOLDER / "evidence" / (r["feedback"] + r["seed"] + ".json"))
            self.assertEqual(r["selected_round"], info["frozen"]["choice"])
            self.assertEqual(float(r["selected_holdout"]), info["result"]["selected"])
            for item in info["frozen"]["evidence"]:
                t = item["id"]
                self.assertEqual(float(r["oof_" + t]), item["oof_mse_x1000"])
                self.assertEqual(float(r["holdout_" + t]), info["result"]["holdout_mse_x1000"][t])
            for k in ("input_tokens", "output_tokens"):
                self.assertEqual(int(r[k]), sum(c[k] for c in info["frozen"]["calls"]))
        for mode, expected in (("score", 108.64), ("meta", 75.88)):
            values = [read(FOLDER / "evidence" / f"{mode}{s}.json")["result"]["selected"]
                      for s in range(3)]
            self.assertAlmostEqual(round(fmean(values), 2), expected)

    def test_first_turn_sensitivity(self):
        rows = read(FOLDER / "sensitivity.json")
        self.assertEqual([(r["seed"], r["right_shift"]) for r in rows],
                         [(i, k) for i in range(3) for k in (0, 1)])
        for i in range(3):
            run = read(FOLDER / "evidence" / f"meta{i}.json")
            first, shifted = rows[2*i:2*i+2]
            self.assertEqual(first["assigned"], run["diagnostics"]["M00"])
            self.assertEqual(first["suggestion"], run["actions"]["M00"])
            expected = {k: first["assigned"][ORDER[j-1]] for j, k in enumerate(ORDER)}
            self.assertEqual(shifted["assigned"], expected)
            self.assertIn("同层", first["suggestion"]["instruction"])
            self.assertIn("界面", shifted["suggestion"]["instruction"])


if __name__ == "__main__":
    unittest.main()
