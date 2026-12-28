"""Portable numeric trees for the MAT_05 browser demo. See predict.js."""

from math import isfinite

ELEMENTS = ("Yb", "Nd", "Er")


def record(layers):
    """Convert 1–5 concentric layers, with dopant fractions in [0, 1], to a record."""
    if not 1 <= len(layers) <= 5:
        raise ValueError("Expected 1 to 5 layers")
    constraints, concentrations, specs = [], [], []
    previous = 0.0
    for i, layer in enumerate(layers):
        radius = float(layer["radius"])
        if not isfinite(radius) or radius <= previous:
            raise ValueError("Expected strictly increasing, positive radii")
        constraints.append({"radius": radius})
        previous = radius
        row = {}
        for element in ELEMENTS:
            raw = layer.get(element)
            value = 0.0 if raw is None or raw == "" else float(raw)
            if not 0 <= value <= 1:
                raise ValueError("Expected a dopant fraction in [0, 1]")
            if value:
                row[element] = value
                specs.append([i, value, element])
        concentrations.append(row)
    return {"inputs": {
        "input": {"constraints": constraints, "dopant_specifications": specs,
                  "n_levels": [2, 24, 34]},
        "dopant_concentration": concentrations,
    }}


# A leaf is a number. A split is [feature, threshold, left, right].
def _gbr_tree(tree, i=0):
    if tree.children_left[i] == -1:
        return float(tree.value[i, 0, 0])
    return [int(tree.feature[i]), float(tree.threshold[i]),
            _gbr_tree(tree, tree.children_left[i]), _gbr_tree(tree, tree.children_right[i])]


def _hist_tree(nodes, i=0):
    node = nodes[i]
    if node["is_leaf"]:
        return float(node["value"])
    if node["is_categorical"]:
        raise ValueError("Expected a numeric MAT_05 tree")
    return [int(node["feature_idx"]), float(node["num_threshold"]),
            _hist_tree(nodes, node["left"]), _hist_tree(nodes, node["right"])]


def export_model(fitted):
    """Serialize model.fit's weighted regressors without training data or pickle."""
    policy = list(fitted["policy"])
    width = int(fitted.get("nfeat", 82 + 6 * len(policy)))
    models = []
    for name, estimator in fitted["models"].items():
        weight = float(fitted["weights"].get(name, 0.0))
        if estimator.n_features_in_ != width:
            raise ValueError("Feature width mismatch")
        if hasattr(estimator, "_predictors"):
            # HistGradientBoosting already scales its leaf values by learning_rate.
            part = dict(kind="hgb", base=float(estimator._baseline_prediction[0, 0]),
                        rate=1.0, exp=estimator.loss in ("poisson", "gamma"),
                        trees=[_hist_tree(t.nodes) for t, in estimator._predictors])
        else:
            init = estimator.init_
            if init != "zero" and not hasattr(init, "constant_"):
                raise ValueError("Expected a constant GBR initializer")
            part = dict(kind="gbr", base=0.0 if init == "zero" else float(init.constant_.item()),
                        rate=float(estimator.learning_rate),
                        trees=[_gbr_tree(t.tree_) for t, in estimator.estimators_])
        models.append(dict(weight=weight, **part))
    return {"policy": policy, "nfeat": width, "models": models}
