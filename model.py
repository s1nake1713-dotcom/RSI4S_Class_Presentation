"""Adapted from MAT_05 Starter Kit example/T00.py (MIT, LICENSE-Starter-Kit.txt).
Policy selects optional structural feature blocks. The empty policy is T00.
"""
import json
import numpy as np

ELEMENTS = ["Yb", "Nd", "Er"]
MAXREG = 5
OPTIONS = ("loading", "overlap", "interface", "radial")


def candidates(d):
    """Four predeclared blocks of six features. No sample ID, spectrum or target."""
    radii = np.array([c["radius"] for c in d["input"]["constraints"]], float)
    if not 1 <= len(radii) <= MAXREG or not np.all(np.diff(np.r_[0., radii]) > 0):
        raise ValueError("Invalid shell geometry")
    inner = np.r_[0., radii[:-1]]
    volume = (4 * np.pi / 3) * (radii**3 - inner**3)
    c = np.array([[row.get(e, 0.0) for e in ELEMENTS] for row in d["dopant_concentration"]])
    amount = c * volume[:, None]
    loading = [*amount.sum(axis=0), *amount.max(axis=0)]
    overlap, interface = [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        same = c[:, i] * c[:, j] * volume
        overlap.extend([same.sum(), same.max()])
        cross = (c[:-1, i] * c[1:, j] + c[:-1, j] * c[1:, i]) * radii[:-1]**2
        interface.extend([cross.sum(), cross.max(initial=0.)])
    midpoint = (radii + inner) / (2 * radii[-1])
    fraction = amount / np.maximum(amount.sum(axis=0), 1e-12)
    center = midpoint @ fraction
    spread = (np.square(midpoint[:, None] - center) * fraction).sum(axis=0)
    return dict(loading=loading, overlap=overlap, interface=interface, radial=[*center, *spread])


def _label_target(label):
    if label is None:
        return None
    if not isinstance(label, dict):
        label = json.loads(label)
    x = np.asarray(label["wavelength_spectrum_x"], dtype=float)
    y = np.asarray(label["wavelength_spectrum_y"], dtype=float)
    m = (np.abs(x) > 300) & (np.abs(x) < 450)
    I = float(y[m].sum())
    return float(np.log10(100.0 + max(I, 0.0)))


def _parse_inputs(rec):
    d = rec.get("inputs", rec)
    if isinstance(d, str):
        d = json.loads(d)
    return d


def features(records, policy=()):
    F = []
    for rec in records:
        d = _parse_inputs(rec)
        inp = d.get("input", d)
        cons = inp.get("constraints") or []
        radii = [c.get("radius") for c in cons]
        radii = [float(r) if r is not None else np.nan for r in radii]
        n = len(radii)
        # per-region dopant concentrations from dopant_concentration list
        dcl = d.get("dopant_concentration") or []
        reg_conc = []
        for i in range(n):
            dd = dcl[i] if i < len(dcl) and isinstance(dcl[i], dict) else {}
            reg_conc.append({e: float(v) for e, v in dd.items() if v is not None})
        # also from dopant_specifications (layer, conc, element, host)
        spec = inp.get("dopant_specifications") or []
        spec_conc = [dict() for _ in range(n)]
        for s in spec:
            try:
                li, cv, el = int(s[0]), float(s[1]), s[2]
            except Exception:
                continue
            if 0 <= li < n:
                spec_conc[li][el] = spec_conc[li].get(el, 0.0) + cv
        nl = inp.get("n_levels") or [0] * n
        nl = [float(v) for v in nl] + [0.0] * n

        # Constraints give cumulative outer radii, including the core.
        thick, vol = [], []
        prev = 0.0
        for r in radii:
            if not np.isfinite(r) or r <= prev:
                raise ValueError("Expected strictly increasing, positive radii")
            thick.append(r - prev)
            vol.append((4.0 * np.pi / 3.0) * (r**3 - prev**3))
            prev = r
        vtot = sum(vol) if vol else 1.0
        rout = radii[-1] if radii else 0.0

        f = []
        conc_sum = {e: 0.0 for e in ELEMENTS}
        for i in range(MAXREG):
            mask = 1.0 if i < n else 0.0
            r = radii[i] if i < n else 0.0
            th = thick[i] if i < n else 0.0
            v = vol[i] if i < n else 0.0
            f += [mask, r / 100.0 if mask else 0.0, th / 100.0 if mask else 0.0,
                  v / 1e6 if mask else 0.0, (v / vtot) if (mask and vtot > 0) else 0.0]
            cs = reg_conc[i] if i < n else {}
            ss = spec_conc[i] if i < n else {}
            for e in ELEMENTS:
                c1 = cs.get(e, 0.0)
                c2 = ss.get(e, 0.0)
                conc_sum[e] += c1 * (v / vtot) if (vtot > 0) else 0.0
                f += [c1, c2, (v / vtot) * c1 if vtot > 0 else 0.0]
            f += [ (nl[i] / 10.0) if i < n else 0.0 ]
        # global
        f += [n / MAXREG, np.log1p(rout) if rout > 0 else 0.0, vtot / 1e6, np.sqrt(vtot / np.pi) if vtot > 0 else 0.0]
        for e in ELEMENTS:
            f.append(conc_sum[e])
        if policy:
            blocks = candidates(d)
            for key in policy:
                f.extend(blocks[key])
        F.append(f)
    return np.nan_to_num(np.asarray(F, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def fit(task, records, policy=()):
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
    import numpy as np
    y = np.array([_label_target(r.get("label")) for r in records], dtype=float)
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


def predict(model, records):
    X = features(records, model["policy"])
    if X.shape[1] != model["nfeat"]:
        raise ValueError("feature width mismatch")
    w = model["weights"]
    preds = np.zeros(len(X))
    for k, m in model["models"].items():
        preds += w.get(k, 0.0) * m.predict(X)
    return [{"target": float(v)} for v in preds]
