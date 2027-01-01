"""Independent controls for the offline season. Keep this module out of agent prompts.

Replay a run by consuming configs(task) in order, including attempted trials that
failed. Each yielded program is for the same isolated runner as the agent code.
Neither public scores nor held-out data enter the schedule.
"""

from collections.abc import Iterator
from random import Random


Trial = tuple[str, float | None, dict]
SEED = 20270101

# Preserve the order, numeric literals and programs of the original 12 trials.
_V = (
    (100, 1.), (100, .25), (10, .5), (1, .2), (30, .1), (300, .5),
    (1000, 1.), (50, .8), (100, .05), (200, .75), (10, .1), (500, .1),
)
_H = (
    (200, 6, .1, .15), (300, 6, .1, .13), (250, 7, .1, .15),
    (250, 8, .1, .15), (300, 7, .05, .16), (300, 6, .05, .12),
    (350, 5, .1, .15), (350, 8, .05, .12), (300, 5, .1, .17),
    (200, 8, .15, .15), (400, 7, .075, .15), (200, 6, .15, .12),
)


def _v(alpha, scale) -> Trial:
    code = f"""def contest(X,Y,Q):
    from sklearn.linear_model import Ridge
    center=Y.mean(axis=0)
    return center+{scale}*Ridge(alpha={alpha}).fit(X,Y-center).predict(Q)
"""
    return code, None, dict(ridge=alpha, shrinkage=scale)


def _h(trees, depth, rate, fraction) -> Trial:
    code = f"""def contest(X,y,w,Q):
    from xgboost import XGBClassifier
    model=XGBClassifier(n_estimators={trees},learning_rate={rate},max_depth={depth},n_jobs=1,random_state=42,tree_method='hist')
    model.fit(X,y)
    return model.predict_proba(Q)[:,1]
"""
    return code, fraction, dict(n_estimators=trees, max_depth=depth,
                                learning_rate=rate, selection_fraction=fraction)


def fixed(task: str) -> Trial:
    """Return the unchanged single reference program for the requested task."""
    if task == "V":
        code = """def contest(X,Y,Q):
    import numpy as np
    return np.broadcast_to(Y.mean(axis=0),(len(Q),Y.shape[1])).copy()
"""
        return code, None, {"reference": "training_mean"}
    if task == "H":
        return _h(100, 6, .1, .15)
    raise ValueError("Expected V or H")


def configs(task: str) -> Iterator[Trial]:
    """Yield the historical grid, then an independent deterministic random search."""
    rng = Random(SEED)
    if task == "V":
        for values in _V:
            yield _v(*values)
        while True:
            # Log-uniform penalty. Include unshrunk fits in a quarter of draws.
            alpha = float(f"{10 ** rng.uniform(-3, 4):.9g}")
            scale = 1.0 if rng.random() < .25 else round(rng.uniform(.02, 1.), 5)
            yield _v(alpha, scale)
    elif task == "H":
        for values in _H:
            yield _h(*values)
        while True:
            trees = rng.randint(60, 400)
            depth = rng.randint(4, 9)
            rate = round(.025 * 10 ** rng.random(), 7)
            fraction = round(rng.uniform(.08, .25), 4)
            yield _h(trees, depth, rate, fraction)
    else:
        raise ValueError("Expected V or H")
