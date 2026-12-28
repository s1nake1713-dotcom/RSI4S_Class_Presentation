"""Synthetic inputs exercise both versions without downloading D0 or fitting trees."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from joblib import Parallel
import numpy as np

from research import materials as mat


class Recipes(unittest.TestCase):
    def recommend(self, objective, **options):
        params = dict(preset="split", layer="any", element="any", limit=10, direction="max")
        params.update(options)

        def predict(model, records):
            return [dict(target=objective(r["inputs"]["dopant_concentration"])) for r in records]

        with patch.object(mat.bands, "predict", side_effect=predict) as batch:
            recipe = mat._recommend(None, params)
        batch.assert_called_once()
        items = batch.call_args.args[1]
        self.assertEqual(len(items), recipe["count"] + 1)
        initial = items[0]["inputs"]
        for item in items[1:]:
            inputs = item["inputs"]
            self.assertEqual(inputs["input"]["constraints"], initial["input"]["constraints"])
            changes = []
            for a, b in zip(initial["dopant_concentration"], inputs["dopant_concentration"], strict=True):
                self.assertLessEqual(sum(b.values()), 1)
                for key in mat.ELEMENTS:
                    diff = abs(a.get(key, 0) - b.get(key, 0))
                    if diff:
                        changes.append(diff)
            self.assertEqual(len(changes), 1)
            self.assertLessEqual(changes[0], params["limit"] / 100 + 1e-12)
        return recipe

    def test_original_grid_ties_and_direction(self):
        flat = self.recommend(lambda rows: 3.)
        self.assertEqual(flat["count"], 123)
        self.assertEqual(flat["layers"], mat._preset("split"))
        outer = dict(element="Er", layer="outer")
        peak = lambda rows: min(rows[-1].get("Er", 0.), .03)
        best = self.recommend(peak, **outer)
        self.assertEqual(best["count"], 10)
        self.assertEqual(best["layers"][-1]["Er"], .03)  # shortest change on a plateau
        for objective, direction in [(peak, "min"), (lambda rows: -peak(rows), "max")]:
            keep = self.recommend(objective, **outer, direction=direction)
            self.assertEqual(keep["layers"], flat["layers"])
            self.assertEqual(keep["after"], keep["before"])

    def test_mixed_core_minimize(self):
        recipe = self.recommend(lambda rows: rows[0]["Yb"], preset="mixed", element="Yb",
                                layer="core", limit=30, direction="min")
        self.assertEqual(recipe["count"], 60)
        self.assertEqual((recipe["before"], recipe["after"]), (.35, .05))
        self.assertEqual(recipe["layers"][1], mat._preset("mixed")[1])

    def test_reject_invalid_options_before_loading_data(self):
        with patch.object(mat.public_data, "d0") as reader:
            for params in [dict(band=[300, 302]), dict(limit=True), dict(limit=31),
                           dict(layer="shell"), dict(element="Au"), dict(direction="middle")]:
                with self.subTest(params=params), self.assertRaises(ValueError):
                    mat.prepare(params)
            reader.assert_not_called()


class ConstantTree:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value, dtype=float)


class MaterialExperiment(unittest.TestCase):
    def test_proposals_cover_the_strongest_residual(self):
        for key in mat.POLICIES["all"]:
            signals = [dict(id=k, signal=.4 if key == k else .1) for k in mat.POLICIES["all"]]
            choices = mat.proposals(None, dict(artifact=dict(signals=signals)))
            self.assertEqual(choices, [t for t, blocks in mat.POLICIES.items() if key in blocks])
            self.assertGreaterEqual(len(choices), 2)

    def test_identical_folds_fixed_weights_and_native_delivery(self):
        rows = []
        for i in range(557):
            row = mat.record([dict(radius=10, Yb=i / 1000)])
            row.update(sample_id=str(i), group_id=str(i),
                       label=dict(wavelength_spectrum_x=[360], wavelength_spectrum_y=[i + 1]))
            rows.append(row)
        with patch.object(mat.public_data, "d0", return_value=rows):
            state = mat.prepare({})
        self.assertEqual(state.params["band"], [300, 450])
        self.assertEqual(state.holdout, mat.public_data.split(rows, 0)[1])
        # No labels or inputs from the holdout may be used by execute or proposals.
        holdout, state.holdout = state.holdout, None
        seen = []

        def fit(task, records, policy, band):
            seen.append([r["sample_id"] for r in records])
            trees = {key: ConstantTree(2 * i + bool(policy)) for i, key in enumerate(mat.engine.KEYS)}
            return dict(policy=policy, models=trees, weights=dict(zip(mat.engine.KEYS, [.45, .35, .20])),
                        nfeat=82 + 6 * len(policy))

        runs = []
        with patch.object(mat, "Parallel", return_value=Parallel(n_jobs=1)), \
                patch.object(mat.bands, "fit", side_effect=fit):
            for tool in ("base", "overlap"):
                run = mat.execute(state, tool)
                runs.append(dict(run, tool=tool, elapsed=1.))
                self.assertIn("关联最强", run["feedback"])
                self.assertNotIn("base", mat.proposals(state, run))
        self.assertEqual([len(s) for s in seen], [304, 305, 305, 457] * 2)
        self.assertEqual(seen[:4], seen[4:])
        for run, value in zip(runs, [1.5, 2.5]):
            self.assertAlmostEqual(run["score"], float(1000 * np.mean((state.y - value) ** 2)))

        state.holdout = holdout
        with tempfile.TemporaryDirectory() as folder, patch.object(mat, "export_model", return_value={}):
            out = Path(folder)
            answer = mat.finalize(state, runs, 1, out)
            predictions = (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in predictions], [{"target": 2.5}] * 100)
            self.assertLess(answer["metric"], answer["baseline"])
            self.assertTrue(answer["summary"].startswith(answer["recipe"]["change"]))
            recipe = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(recipe["original"], mat._preset("split"))
            page = (out / "studio.html").read_text(encoding="utf-8")
            self.assertIn(mat.engine.dump(recipe), page)
            self.assertIn("applyAgentRecipe(r.recipe.original,r.recipe.layers)", page)
            compile((out / "solution.py").read_text(encoding="utf-8"), "solution.py", "exec")
