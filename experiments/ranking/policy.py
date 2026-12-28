"""Frozen cohort, common signed forecast units, programmatic gates and ranking."""
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path

from experiments.grounding.policy import identifier, models, source_cases as archived_cases

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"grounding"/"evidence"/"trial.json"
ARMS = tuple(map("".join, product("JI", "FR", "LPS")))
ORDER = ("loading", "interface", "radial")
LAYERS = "1234"


def source_cases():
    if sha256(SOURCE.read_bytes()).hexdigest() != "7783cc304ff8451746918369f299b5948b35d29486722c8947c59e179e029bf8":
        raise ValueError("Expected the published order crossover")
    original = json.loads(SOURCE.read_text(encoding="utf8"))["cases"]
    cases = archived_cases()
    for c, old in zip(cases, original, strict=True):
        if c != {k:old[k] for k in c}:
            raise ValueError("Changed source case")
    return cases


def offered(c, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return c["menu"][::1 if arm[1] == "F" else -1]


def extra(name):
    feature, = set(name.split("+")) - {"overlap"}
    if feature not in ORDER:
        raise ValueError("Not a candidate feature")
    return feature


def gate(f):
    rejected = [] if f["refit"] else ["refit"]
    if f["delta"] >= -.5*f["sd"]:
        rejected.append("gain")
    if f["mae"] > 1.5:
        rejected.append("mae")
    for k in LAYERS:
        g = f["groups"][k]
        if g["delta_pct"] > 10 and g["worse"] >= 6:
            rejected.append("region_"+k)
    return rejected


def numeric(action):
    """Only syntax/range validation. Never consult observed data to fix guesses."""
    for field, value in action.items():
        key = field.split("_")[-1]
        if key in ("op","reason"):
            continue
        if key == "refit":
            if value not in ("通过","拒绝"):
                raise ValueError("Bad refit declaration")
        elif key.startswith("w"):
            if value not in tuple(map(str,range(8))):
                raise ValueError("Bad count")
        elif not isfinite(float(value)) or (key == "sd" and float(value) < 0):
            raise ValueError("Invalid real number or negative SD")


def register(menu, mode, x, y):
    result = {}
    for i, m in enumerate(menu):
        if mode == "J":
            prefix = "ab"[i]+"_"
            row = {k[2:]:v for a in (x,y) for k,v in a.items() if k.startswith(prefix)}
        else:
            row = (x,y)[i]
        f = dict(delta=float(row["delta"]), sd=float(row["sd"]), mae=float(row["mae"]),
                 refit=row["refit"] == "通过",
                 groups={k:dict(delta_pct=float(row["d"+k]), worse=int(row["w"+k])) for k in LAYERS})
        f["failures"] = gate(f)
        result[m] = f
    return result


def select(rule, forecasts, signals, proposal):
    def tie(m):
        return ORDER.index(extra(m))
    if rule == "L" and proposal in forecasts:
        return proposal
    if rule == "P":
        return min(forecasts,key=lambda m:(bool(forecasts[m]["failures"]),forecasts[m]["delta"],tie(m)))
    if rule == "S":
        return min(forecasts,key=lambda m:(-signals[extra(m)],tie(m)))
    raise ValueError("Invalid selection")
