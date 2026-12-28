"""Exercise the programmable protocol without any D0 download or worker process."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from product.portable import record
from research import battery, lab_data, materials


def material_lab(**params):
    rows = []
    for i in range(557):
        row = record([dict(radius=10, Yb=i / 1000), dict(radius=20, Nd=.2)])
        row.update(sample_id=str(i), group_id=str(i),
                   label=dict(wavelength_spectrum_x=[370], wavelength_spectrum_y=[i + 1]))
        rows.append(row)
    with patch.object(materials.public_data, "d0", return_value=rows):
        return lab_data.prepare("MAT_05", params)


def battery_lab():
    # Multiple cycles per cell, ordered independently of split membership.
    chem = np.repeat(battery.CHEMISTRIES, 15)
    n = len(chem)
    groups = np.tile(np.repeat(np.arange(5), [1, 2, 3, 4, 5]), 3)
    time = np.arange(13, dtype=float)
    data = dict(
        chemistry=chem, group_id=np.array([f"{c}_{g}" for c, g in zip(chem, groups)]),
        sample_id=np.array([str(i) for i in range(n)]), ordinal=np.arange(n),
        temperature_C=20 + np.arange(n), charge_rate_C=np.full(n, .5),
        nominal_capacity_Ah=np.full(n, 3.), capacity_Ah=2.8 - np.arange(n) * .01,
        time_s=np.tile(time, n), voltage_V=np.tile(4.2 - time * .005, n),
        offsets=np.arange(n + 1) * len(time),
    )
    with patch.object(battery, "load_d0", return_value=data):
        return lab_data.prepare("ENV_05", {}), data, battery._split(data)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class MaterialLabTests(unittest.TestCase):
    def test_features_folds_and_score(self):
        lab = material_lab()
        self.assertEqual(lab.X.shape, (457, 106))
        self.assertEqual(len(set(lab.columns)), lab.X.shape[1])
        index = lab.columns.index
        yb = lab.X[:, index("L1_Yb")]
        np.testing.assert_allclose(lab.y, np.log10(101 + 1000 * yb))
        np.testing.assert_allclose(lab.X[:, index("L2_Nd")], .2)
        np.testing.assert_allclose(lab.X[:, index("loading_sum_Yb")], yb * (4 * np.pi / 3) * 10**3)
        np.testing.assert_allclose(lab.X[:, index("interface_Yb_Nd_sum")], yb * .2 * 10**2)
        np.testing.assert_allclose(lab.X[:, index("overlap_Yb_Nd_sum")], 0)

        expected = np.empty_like(lab.y)
        splits = iter(lab._state.folds)

        def predict(X, y, Q):
            fit, check = next(splits)
            np.testing.assert_array_equal(X, lab.X[fit])
            np.testing.assert_array_equal(y, lab.y[fit])
            np.testing.assert_array_equal(Q, lab.X[check])
            expected[check] = y.mean()
            return np.full(len(Q), y.mean())

        # Keep the internal test labels inaccessible during model selection.
        lab._state.holdout = None
        trial = lab.evaluate(predict)
        self.assertIsNone(next(splits, None))
        self.assertAlmostEqual(trial["score"], 1000 * ((lab.y - expected) ** 2).mean())
        self.assertIn("Spearman", trial["feedback"])
        with patch.object(materials, "execute", return_value={"score": 42.}) as execute:
            self.assertEqual(lab.baseline()["score"], 42.)
            execute.assert_called_once_with(lab._state, "base")

    def test_locked_model_scans_only_allowed_recipes(self):
        lab = material_lab(element="Er", layer="outer", limit=5)
        seen = []

        def predict(X, y, Q):
            seen.append((len(X), len(y), Q.shape))
            # A plateau should retain the smallest change.
            return 2. + np.minimum(Q[:, lab.columns.index("L3_Er")], .03)

        base = dict(artifact=dict(model={}))
        with TemporaryDirectory() as tmp, patch.object(
                materials.bands, "predict", return_value=[dict(target=2.)] * 100):
            out = Path(tmp)
            result = lab.finalize(base, {}, predict, out)
            self.assertEqual(seen, [(457, 457, (106, 106))])
            self.assertEqual(len(read_csv(out / "predictions.csv")), 100)
            lines = (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], [dict(target=2.)] * 100)
            recipe = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(recipe, result["recipe"])
            self.assertEqual(recipe["original"], materials._preset("split"))
            self.assertEqual(recipe["layers"][-1]["Er"], .03)
            self.assertEqual(recipe["params"]["limit"], 5)
            candidates = read_csv(out / "candidates.csv")
            self.assertEqual(len(candidates), recipe["count"])
            self.assertEqual([int(c["after_pct"]) for c in candidates], [1, 2, 3, 4, 5])
            for row, candidate in zip(candidates, result["candidates"], strict=True):
                self.assertEqual((row["layer"], row["element"], row["before_pct"]), ("3", "Er", "0"))
                self.assertAlmostEqual(float(row["delta"]), candidate["prediction"] - recipe["before"])
            self.assertFalse((out / "studio.html").exists())
            self.assertFalse((out / "solution.py").exists())

    def test_baseline_retains_browser_predictor_and_scan(self):
        lab = material_lab(layer="core", preset="mixed", element="Yb", limit=3, direction="min")
        base = dict(score=1., elapsed=.1, tool="base", artifact=dict(model=dict(weights={}), signals=[]))

        def predict(model, rows):
            return [dict(target=row["inputs"]["dopant_concentration"][0].get("Yb", 0)) for row in rows]

        with TemporaryDirectory() as tmp, patch.object(materials.bands, "predict", predict), \
                patch.object(materials, "export_model", return_value={}):
            out = Path(tmp)
            result = lab.finalize(base, base, None, out)
            self.assertEqual(result["baseline"], result["metric"])
            self.assertEqual(result["recipe"]["after"], .32)
            self.assertEqual(len(read_csv(out / "candidates.csv")), 6)
            self.assertTrue((out / "studio.html").is_file())
            self.assertTrue((out / "solution.py").is_file())


class BatteryLabTests(unittest.TestCase):
    def test_cell_split_validation_and_native_delivery(self):
        lab, data, roles = battery_lab()
        train, valid, hold = (roles == role for role in ("train", "validation", "holdout"))
        self.assertEqual(lab.X.shape, (int(train.sum()), 44))
        np.testing.assert_array_equal(lab.y, data["capacity_Ah"][train])
        np.testing.assert_allclose(lab.X[:, lab.columns.index("drop_12_V")], .06)
        np.testing.assert_allclose(lab.X[:, lab.columns.index("slope_12_V_per_s")], -.005)
        truth = data["capacity_Ah"][hold]
        data["capacity_Ah"][hold] = np.nan
        seen = []

        def predict(X, y, Q):
            np.testing.assert_array_equal(X[:, 0], data["temperature_C"][train])
            np.testing.assert_array_equal(y, data["capacity_Ah"][train])
            seen.append(Q[:, 0])
            return np.full(len(Q), 2.5)

        base = lab.baseline()
        trial = lab.evaluate(predict)
        self.assertEqual(len(seen), 1)
        np.testing.assert_array_equal(seen[0], data["temperature_C"][valid])
        expected = battery._evaluate(data, valid, np.full(valid.sum(), 2.5))
        self.assertEqual(trial["validation"], expected)
        self.assertEqual(trial["score"], expected["group_equal_mae"])
        self.assertIn("Spearman", trial["feedback"])

        data["capacity_Ah"][hold] = truth
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = lab.finalize(base, trial, predict, out)
            self.assertEqual(len(seen), 2)
            np.testing.assert_array_equal(seen[1], data["temperature_C"][hold])
            saved = np.load(out / "predictions" / "values.npy", allow_pickle=False)
            np.testing.assert_array_equal(saved, np.full((len(truth), 1), 2.5))
            metrics = json.loads((out / "battery_metrics.json").read_text())
            self.assertEqual(metrics["selected"], "generated")
            self.assertEqual(metrics["validation"]["generated"], expected)
            self.assertEqual(metrics["holdout"]["group_equal_mae"], result["metric"])
            self.assertEqual([r["role"] for r in read_csv(out / "membership.csv")], roles.tolist())
            self.assertEqual(len(read_csv(out / "predictions.csv")), len(truth))
        with TemporaryDirectory() as tmp:
            result = lab.finalize(base, base, None, Path(tmp))
            self.assertEqual(result["baseline"], result["metric"])

    def test_invalid_predictions_and_mutation(self):
        lab, _, roles = battery_lab()
        n = int((roles == "validation").sum())
        for bad in [np.ones((n, 1)), np.ones(n - 1), np.full(n, np.nan),
                    np.full(n, np.inf), np.full(n, 1j)]:
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                lab.evaluate(lambda X, y, Q: bad)

        def mutate(X, y, Q):
            X[:] = y[:] = Q[:] = np.nan
            return np.zeros(len(Q))

        lab.evaluate(mutate)
        self.assertTrue(np.isfinite(lab.X).all())
        self.assertTrue(np.isfinite(lab.y).all())
        with self.assertRaises(ValueError):
            lab_data.prepare("unknown", {})
