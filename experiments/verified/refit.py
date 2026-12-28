"""Training-only sanity checks after fitting a MAT_05 candidate on the full inner pool."""
from copy import deepcopy
import math

import demo


ORDER_ATOL = 1e-10
LOWER_BOUND = math.log10(100.0)


def equivalent_inputs(inputs):
    """Reorder descriptions of a particle, preserving the order of physical layers."""
    changed = deepcopy(inputs)
    layers = changed["dopant_concentration"]
    changed["dopant_concentration"] = [dict(reversed(layer.items())) for layer in layers]
    specs = changed["input"].get("dopant_specifications")
    if specs:
        keys = {(int(row[0]), row[2]) for row in specs}
        # Duplicate definitions can change floating-point summation order.
        if len(keys) == len(specs):
            changed["input"]["dopant_specifications"] = specs[::-1]
    return changed


def check(train, policy, bounded=False):
    """Check output range and order invariance. These checks do not measure accuracy."""
    if len(train) != 457:
        raise ValueError("Expected the 457-record training split")
    if tuple(policy) != tuple(k for k in demo.model.OPTIONS if k in policy):
        raise ValueError("Expected canonical, distinct feature groups")
    original = [{"inputs": r["inputs"]} for r in train]
    reordered = [{"inputs": equivalent_inputs(r["inputs"])} for r in train]
    fitted = demo.model.fit("MAT_05", train, policy=policy)
    a = [float(p["target"]) for p in demo.model.predict(fitted, original)]
    b = [float(p["target"]) for p in demo.model.predict(fitted, reordered)]
    if len(a) != len(train) or len(b) != len(train):
        raise ValueError("Incomplete refit predictions")
    finite = all(math.isfinite(v) for v in a + b)
    if finite and bounded:
        a = [max(LOWER_BOUND, v) for v in a]
        b = [max(LOWER_BOUND, v) for v in b]
    minimum = min(a + b) if finite else None
    delta = max(abs(x - y) for x, y in zip(a, b)) if finite else None
    if delta is not None and not math.isfinite(delta):
        delta = None
    return {
        "pass": finite and minimum >= LOWER_BOUND and delta is not None and delta <= ORDER_ATOL,
        "n": len(train),
        "order_max_delta": delta,
        "finite": finite,
        "min_prediction": minimum,
    }
