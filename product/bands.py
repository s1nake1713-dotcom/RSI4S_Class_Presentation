"""Band-aware variant of T00 (MIT, see LICENSE-Starter-Kit.txt).

Keep the archived model module unchanged. The generated solution inlines the
feature and prediction functions, so it needs no project-specific imports.
"""
import json

import numpy as np

from model import candidates, features, predict


def _label_target(label, band=(300, 450)):
    if label is None:
        return None
    if not isinstance(label, dict):
        label = json.loads(label)
    x = np.asarray(label["wavelength_spectrum_x"], dtype=float)
    y = np.asarray(label["wavelength_spectrum_y"], dtype=float)
    m = (np.abs(x) > band[0]) & (np.abs(x) < band[1])
    I = float(y[m].sum())
    return float(np.log10(100.0 + max(I, 0.0)))


def fit(task, records, policy=(), band=(300, 450)):
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
    import numpy as np
    y = np.array([_label_target(r.get("label"), band) for r in records], dtype=float)
    X = features(records, policy)
    ok = ~np.isnan(y)
    X, y = X[ok], y[ok]
    fitted = {}
    fitted["gbr_d5"] = GradientBoostingRegressor(n_estimators=600, learning_rate=0.03, max_depth=5,
                                                subsample=0.8, max_features=0.5, random_state=0).fit(X, y)
    fitted["hgb"] = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
                                                  l2_regularization=1.0, random_state=0).fit(X, y)
    fitted["gbr_d3"] = GradientBoostingRegressor(n_estimators=800, learning_rate=0.02, max_depth=3,
                                                 subsample=0.8, random_state=0).fit(X, y)
    return {"policy": tuple(policy), "models": fitted, "const": float(y.mean()), "nfeat": X.shape[1],
            "weights": {"gbr_d5": 0.45, "hgb": 0.35, "gbr_d3": 0.20}}
