"""Numerical declarations and the independent, training-only residual calculator."""
from math import isfinite
from pathlib import Path

from experiments.forecast.policy import match

HERE = Path(__file__).resolve().parent
ARMS = ("C0", "C1", "N0", "N1")
SITES = ("全对", "仅条件错", "仅验收错", "两者错", "未复试")


def site(prediction, actual):
    if prediction is None:
        return "未复试"
    wrong = any((status == "仍在") != (code in actual)
                for code, status in prediction["conditions"].items())
    gate = (prediction["expected"] == "通过") != (not actual)
    return SITES[int(wrong) + 2*int(gate)]


def measures(code):
    if code == "gain":
        return ("delta", "sd", "worse")
    if code.startswith("region_") and code[7:].isdigit():
        return ("delta", "worse")
    raise ValueError("No registered numeric definition for " + code)


def number(key, value):
    if key.endswith("_worse"):
        if value not in "0 1 2 3 4 5 6 7".split():
            raise ValueError("Expected a repeat count")
        return int(value)
    result = float(value)
    if not isfinite(result) or (key.endswith("_sd") and result < 0):
        raise ValueError("Invalid magnitude")
    return result


def status(code, values):
    if code == "gain":
        flag = -values["delta"] <= .5*values["sd"]
    else:
        flag = values["delta"] > 10 and values["worse"] >= 6
    return "仍在" if flag else "消失"


def measure(codes, ev):
    if ev["repeats"] != 7 or len(ev["gains"]) != 7:
        raise ValueError("Expected seven paired observations")
    out = {}
    for code in codes:
        measures(code)
        if code == "gain":
            out[code] = dict(delta=-ev["mean"], sd=ev["sd"],
                             worse=sum(g < 0 for g in ev["gains"]))
        else:
            group = ev["groups"][code[7:]]
            out[code] = dict(delta=100*group["drift"], worse=group["worse"])
    return out


def feedback(prediction, actual, ev):
    """No ground-truth judgment or site label. Never receive an unchosen proposal."""
    if prediction is None:
        return None
    facts = measure(prediction["conditions"], ev)
    contrasts = {code: int(code in actual) - int(value == "仍在")
                 for code, value in prediction["conditions"].items()}
    margins = {code:{key:round(facts[code][key]-value, 6) for key,value in fields.items()}
               for code, fields in prediction["numbers"].items()}
    return dict(condition_diff=contrasts,
                rejection_diff=int(bool(actual))-int(prediction["expected"] == "拒绝"),
                measured_minus_forecast=margins)
