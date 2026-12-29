"""Tool evidence comes from an unscored sandbox run, never source matching."""

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from research import probe, sandbox


X = np.arange(900.0).reshape(300, 3)
Y = X[:, 0] / 10


class PreflightTests(unittest.TestCase):
    def test_training_only_sample_includes_rare_classes(self):
        labels = np.array([2., 7.] * 149 + [20., 45.])
        with patch.object(sandbox, "probe", return_value=(np.full(7, 7.), [])) as run:
            report = probe.check("source", X, labels, "classification")
        self.assertTrue(report["ok"])
        _, train, target, query = run.call_args.args
        self.assertLess(len(train), len(X))
        np.testing.assert_array_equal(np.unique(target), np.unique(labels))
        np.testing.assert_array_equal(target, labels[train[:, 0].astype(int) // 3])
        self.assertTrue(np.isin(query[:, 0], X[:, 0]).all())

    def test_invalid_input_or_unavailable_sandbox(self):
        with patch.object(sandbox, "_invoke", side_effect=FileNotFoundError) as invoke:
            self.assertFalse(probe.check("", X, Y[:-1])["ok"])
            invoke.assert_not_called()
            result = probe.check("def predict(X,y,Q): return Q[:,0]", X, Y)
        self.assertFalse(result["ok"])
        self.assertIn("sandbox", result["message"])

    def test_reject_malformed_telemetry(self):
        row = dict(name="Ridge", line=1, method="fit", params={}, sample_weight=False)
        for change in [dict(params={"a": [1]}), dict(name="<html>"), dict(line=True),
                       dict(params={"a": float("nan")}), dict(sample_weight=1),
                       dict(method="invalid")]:
            raw = json.dumps(dict(value=[0.] * 7, calls=[dict(row, **change)])).encode()
            with self.subTest(change=change), patch.object(sandbox, "_invoke", return_value=raw):
                result = probe.check("", X, Y)
                self.assertFalse(result["ok"])
                self.assertEqual(result["calls"], [])


@unittest.skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64"
                     and Path("/usr/bin/bwrap").is_file(), "requires course Linux sandbox")
class ToolProbeTests(unittest.TestCase):
    def test_pipeline_alias_and_effective_parameters(self):
        result = probe.check("""def predict(X,y,Q):
    from sklearn.neighbors import KNeighborsRegressor as K
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = K(3)
    model.set_params(weights="distance")
    return make_pipeline(StandardScaler(), model).fit(X, y).predict(Q)
""", X, Y)
        self.assertTrue(result["ok"], result)
        calls = {(c["name"], c["method"]): c for c in result["calls"]}
        self.assertIn(("StandardScaler", "transform"), calls)
        self.assertIn(("StandardScaler", "fit"), calls)
        fit = calls["KNeighborsRegressor", "fit"]
        self.assertEqual(fit["line"], 7)
        self.assertEqual(fit["params"]["weights"], "distance")
        self.assertEqual(fit["params"]["n_neighbors"], 3)
        self.assertFalse(fit["sample_weight"])

    def test_unused_imports_and_unreached_branches(self):
        result = probe.check("""def predict(X,y,Q):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    unused = StandardScaler()
    if False:
        KNeighborsRegressor(weights="distance").fit(X, y)
    return np.full(len(Q), y.mean())
""", X, Y)
        self.assertTrue(result["ok"], result)
        self.assertEqual([(c["name"], c["method"]) for c in result["calls"]],
                         [("StandardScaler", "__init__")])

    def test_estimator_with_inherited_constructor(self):
        result = probe.check("""def predict(X,y,Q):
    from sklearn.preprocessing import LabelEncoder
    enc = LabelEncoder().fit(y)
    return enc.inverse_transform(np.arange(len(Q)))
""", X, Y)
        self.assertTrue(result["ok"], result)
        self.assertIn(("LabelEncoder", "fit"), [(r["name"], r["method"]) for r in result["calls"]])

    def test_larger_neighbor_count_is_retested_once(self):
        result = probe.check("""def predict(X,y,Q):
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(150).fit(X,y).predict(Q)
""", X, Y)
        self.assertTrue(result["ok"], result)
        self.assertTrue(any("150" in row for row in result["checks"]))

    def test_real_sample_weight_and_none(self):
        result = probe.check("""def predict(X,y,Q):
    from sklearn.linear_model import Ridge
    a = Ridge(0.2).fit(X, y, np.abs(y) + 1)
    b = Ridge(1.0).fit(X, y, sample_weight=None)
    return .5 * (a.predict(Q) + b.predict(Q))
""", X, Y)
        self.assertTrue(result["ok"], result)
        fits = [c for c in result["calls"] if c["method"] == "fit"]
        self.assertEqual([(c["params"]["alpha"], c["sample_weight"]) for c in fits],
                         [(.2, True), (1., False)])

    def test_real_method_and_constructor_errors(self):
        for call, advice in [("K(n_neighbours=3).fit(X,y)", "n_neighbors"),
                             ("K().fit(X,y,sample_weight=y)", "KNeighborsRegressor.fit(X, y)"),
                             ("K().fit(X,y).transform(Q)", "predict")]:
            with self.subTest(call=call):
                result = probe.check(f"""def predict(X,y,Q):
    from sklearn.neighbors import KNeighborsRegressor as K
    return {call}
""", X, Y)
                self.assertFalse(result["ok"])
                self.assertIn("line 3", result["message"])
                self.assertIn(advice, result["message"])
                if "sample_weight" in call:
                    self.assertEqual([c["method"] for c in result["calls"]], ["__init__"])

    def test_classification_and_non_sklearn_code(self):
        labels = np.where(Y < 20, 1., 4.)
        good = probe.check("""def predict(X,y,Q):
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier().fit(X,y).predict(Q)
""", X, labels, "classification")
        self.assertTrue(good["ok"], good)
        for output in ("np.full(len(Q), .5)", "Q[:, :1]", "np.full(len(Q), np.inf)"):
            with self.subTest(output=output):
                bad = probe.check(f"def predict(X,y,Q): return {output}", X, labels, "classification")
                self.assertFalse(bad["ok"])
                self.assertTrue(bad["message"])
        plain = probe.check("def predict(X,y,Q): return Q[:,0]", X, Y)
        self.assertTrue(plain["ok"], plain)
        self.assertEqual(plain["calls"], [])
