"""Numerical prediction gates and user-specified public acceptance criteria."""
import math
import numpy as np


def review(array):
    peak = float(np.max(np.abs(array)))
    span = float(np.ptp(array, axis=0).max())
    reason = ""
    if peak == 0:
        reason = "zero"
    elif peak <= 1e-6:
        reason = "near_zero"
    elif span <= 1e-6:
        reason = "constant"
    return dict(peak=peak, span=span, reason=reason)


def validate_goal(task, max_mae, max_fraction):
    if max_mae is not None and (task != "V" or not math.isfinite(max_mae) or max_mae <= 0):
        raise ValueError("--max-mae needs a positive finite limit for V")
    if max_fraction is not None and (task != "H" or not .01 <= max_fraction <= .50):
        raise ValueError("--max-fraction must be in [.01,.50] for H")
    return dict(max_mae=max_mae, max_fraction=max_fraction)


def violation(goal, metrics):
    for measure, option in (("MAE", "max_mae"), ("fraction", "max_fraction")):
        cap = goal.get(option)
        if cap is not None and (not math.isfinite(metrics[measure]) or metrics[measure] > cap):
            return f"Public {measure}={metrics[measure]:.6g} exceeds {cap:.6g}. Not eligible."
    return ""


def instructions(goal):
    if goal.get("max_mae") is not None:
        return (f" Hard requirement: public MAE <= {goal['max_mae']}. A higher error disqualifies "
                "the submission even at high discrimination. Avoid extreme or constant outputs.")
    if goal.get("max_fraction") is not None:
        return f" Hard requirement: retain at most {goal['max_fraction']:.5g} of events."
    return ""
