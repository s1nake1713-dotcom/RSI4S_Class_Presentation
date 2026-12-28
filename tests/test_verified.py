"""Synthetic checks for the matched verifier. No dataset, weights or training."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.verified import refit, training, verify


def records(mse, group=100, mae=20):
    def value(x, i):
        return x[i] if isinstance(x, list) else x
    return [dict(seed=10, split="split-10", repeat=r, mse=value(mse, i), mae=mae,
                 groups={"2": dict(n=14, mse=value(group, i))})
            for i, r in enumerate(training.repeats(10))]


class PairedEvidence(unittest.TestCase):
    def test_pairing_and_direction(self):
        old, new = records(100)[:5], records([101, 100, 99, 98, 97, 96, 95])[:5]
        ev = verify.evidence(old, new)
        self.assertEqual(ev["gains"], [-1, 0, 1, 2, 3])
        self.assertEqual((ev["mean"], ev["wins"]), (1, 3))
        self.assertAlmostEqual(ev["sd"], 2.5 ** 0.5)
        for invalid in (new[:-1], new[::-1], [dict(new[0], split="other"), *new[1:]]):
            with self.assertRaises(ValueError):
                verify.evidence(old, invalid)

    def test_canonical_input_and_edit_space(self):
        self.assertEqual(training.key(["overlap", "loading"]), training.ANCHOR)
        self.assertEqual(training.policy(training.ANCHOR), ("loading", "overlap"))
        self.assertEqual(training.policy("base"), ())
        for name in ("overlap+loading", "unknown", "radial+radial", "loading+overlap+radial"):
            with self.assertRaises(ValueError):
                training.policy(name)
        self.assertEqual(len(set(map(training.key, training.POLICIES))), 11)
        self.assertEqual(set(verify.options("base").values()), set(training.OPTIONS))
        self.assertEqual(len(verify.options("overlap")), 3)
        self.assertEqual(set(verify.options(training.ANCHOR).values()),
                         {"loading+radial", "loading+interface", "overlap+radial", "overlap+interface"})

    def test_compatible_and_conflicting_edits(self):
        self.assertEqual(verify.combo("base", "overlap", "loading"), training.ANCHOR)
        self.assertEqual(verify.combo(training.ANCHOR, "loading+radial", "overlap+interface"),
                         "interface+radial")
        self.assertIsNone(verify.combo("overlap", "overlap+radial", training.ANCHOR))
        self.assertIsNone(verify.combo(training.ANCHOR, "loading+radial", "overlap+radial"))


class Promotion(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(verify.demo, "d0", return_value=[]))
        self.enterContext(patch.object(verify.demo, "split", return_value=([], [], "split-10")))
        self.refit = self.enterContext(patch.object(refit, "check", return_value={"pass": True}))
        training.save(self.root / "train" / "inputs.json", {"bounded": False})
        self.ver = verify.Verifier(self.root, 10, enhanced=True)
        self.addCleanup(self.ver.pool.shutdown)
        self.panel = {"base": records(100), "loading": records(90), "overlap": records(85),
                      training.ANCHOR: records(80)}

    def use_panel(self):
        self.enterContext(patch.object(self.ver, "rows",
                                       side_effect=lambda name, n=1: self.panel[name][:n]))

    def test_cache_identity_and_no_overwrite(self):
        path = self.root / "train" / "seed-10" / "base.10.json"
        wrong = dict(self.panel["base"][0], key="radial")
        training.save(path, wrong)
        with self.assertRaises(FileExistsError):
            training.save(path, wrong)
        with self.assertRaises(ValueError):
            self.ver.rows("base")
        self.assertFalse(self.ver.reads)

    def test_unstable_gain_or_secondary_regression_prevents_refit(self):
        self.use_panel()
        self.ver.enhanced = False
        self.panel["loading"] = records([100, 100, 100, 100, 99, 99, 99])
        self.panel["overlap"] = records(85, mae=21.51)
        result = self.ver.evaluate("base", ["loading", "overlap"], "T01")
        self.assertEqual(result["eligible"], {"base": 100})
        self.assertEqual([e["failures"] for e in self.ver.events], [["gain"], ["mae"]])
        self.refit.assert_not_called()

    def test_review_after_repeated_group_harm(self):
        self.use_panel()
        self.panel["loading"] = records(90, group=115)
        e = self.ver.inspect("base", "loading", "T01")
        self.assertEqual(e["review"]["groups"]["2"]["worse"], 7)
        self.assertEqual(e["failures"], ["region_2"])
        self.assertFalse(self.ver.passed(e))
        self.refit.assert_not_called()
        self.ver.enhanced = False
        same = self.ver.inspect("base", "loading", "T01")
        self.assertNotIn("review", same)
        self.assertTrue(self.ver.passed(same))

    def test_review_can_clear_flag(self):
        self.use_panel()
        self.panel["loading"] = records(90, group=[130] * 5 + [100, 100], mae=21.5)
        e = self.ver.inspect("base", "loading", "T01")
        self.assertTrue(e["initial"]["groups"]["2"]["flag"])
        self.assertFalse(e["review"]["groups"]["2"]["flag"])
        self.assertEqual(self.ver.brief(e)["repeats"], 7)
        self.assertTrue(self.ver.passed(e))

    def test_close_gain_triggers_review_even_without_group_flag(self):
        self.use_panel()
        self.panel["loading"] = records([99, 99, 99, 99, 101, 104, 104])
        e = self.ver.inspect("base", "loading", "T01")
        self.assertGreater(e["initial"]["mean"], 0)
        self.assertLess(e["review"]["mean"], 0)
        self.assertEqual(e["failures"], ["gain"])

    def test_merged_candidate_must_pass_its_own_refit(self):
        self.use_panel()
        self.refit.side_effect = lambda train, policy: {"pass": training.key(policy) != training.ANCHOR}
        result = self.ver.evaluate("base", ["loading", "overlap"], "T01")
        self.assertEqual(set(result["eligible"]), {"loading", "overlap"})
        self.assertEqual(self.ver.events[-1]["stage"], "T01_merge")
        self.assertEqual(self.ver.events[-1]["failures"], ["refit"])

    def test_anchor_fallback_or_real_challenger(self):
        self.use_panel()
        self.panel["overlap+radial"] = records(83)
        self.panel["overlap+interface"] = records(82)
        proposals = ["overlap+radial", "overlap+interface"]
        result = self.ver.evaluate("overlap", proposals, "T02")
        self.assertEqual(result["eligible"], {training.ANCHOR: 80})
        self.assertTrue(any(e["against_anchor"] for e in self.ver.events))
        self.panel["overlap+interface"] = records(70)
        result = self.ver.evaluate("overlap", proposals, "T02")
        self.assertEqual(result["eligible"], {"overlap+interface": 70})

    def test_invalid_anchor_cannot_replace_parent(self):
        self.use_panel()
        self.panel[training.ANCHOR] = records(101)
        self.panel["overlap+interface"] = records(87)
        result = self.ver.evaluate("overlap", [training.ANCHOR, "overlap+interface"], "T02")
        self.assertEqual(result["eligible"], {"overlap": 85})


class StructuralChecks(unittest.TestCase):
    def setUp(self):
        self.inputs = {"input": {"constraints": [{"radius": 1}, {"radius": 4}],
                                 "dopant_specifications": [[0, 0.2, "Yb"], [1, 0.1, "Er"]]},
                       "dopant_concentration": [{"Yb": 0.2, "Er": 0}, {"Er": 0.1}]}

    def test_equivalent_representation_preserves_geometry(self):
        changed = refit.equivalent_inputs(self.inputs)
        self.assertEqual(changed["input"]["constraints"], self.inputs["input"]["constraints"])
        self.assertEqual(list(changed["dopant_concentration"][0]), ["Er", "Yb"])
        self.assertEqual(list(self.inputs["dopant_concentration"][0]), ["Yb", "Er"])
        specs = self.inputs["input"]["dopant_specifications"]
        self.assertEqual(changed["input"]["dopant_specifications"], specs[::-1])
        specs.append([0, 0.05, "Yb"])
        self.assertEqual(refit.equivalent_inputs(self.inputs)["input"]["dopant_specifications"], specs)

    def test_projection_preserves_valid_values_and_rejects_nonfinite(self):
        v = [1.9, 2.0, 3.0]
        self.assertEqual(training.project(v, False).tolist(), v)
        self.assertEqual(training.project(v, True).tolist(), [2., 2., 3.])
        for value in (float("nan"), float("-inf"), float("inf")):
            with self.assertRaises(ValueError):
                training.project([value], True)

    def test_bounded_refit_still_checks_invariance(self):
        train = [dict(inputs=self.inputs) for _ in range(457)]
        for changed, expected in [(1.99, True), (2.1, False), (float("-inf"), False)]:
            outputs = [[{"target": x}] * 457 for x in (1.99, changed)]
            with self.subTest(changed=changed), patch.object(
                    refit.demo.model, "fit"), patch.object(
                    refit.demo.model, "predict", side_effect=outputs):
                result = refit.check(train, ("overlap",), bounded=True)
                self.assertEqual(result["pass"], expected)

    def test_finite_order_and_physical_bound(self):
        train = [dict(inputs=self.inputs, label="training only") for _ in range(457)]
        for original, changed, expected in [(2, 2, True), (1.99, 1.99, False),
                                            (3, 3.001, False), (3, float("nan"), False)]:
            outputs = [[{"target": x}] * 457 for x in (original, changed)]
            with self.subTest(original=original, changed=changed), patch.object(
                    refit.demo.model, "fit"), patch.object(
                    refit.demo.model, "predict", side_effect=outputs) as predict:
                result = refit.check(train, ("overlap",))
                self.assertEqual(result["pass"], expected)
                for call in predict.call_args_list:
                    self.assertTrue(all(set(row) == {"inputs"} for row in call.args[1]))


if __name__ == "__main__":
    unittest.main()
