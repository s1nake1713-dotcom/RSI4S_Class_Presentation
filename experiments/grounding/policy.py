"""Counterbalanced menus, identical historical cases, post-run numerical citation checks."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from experiments.correction.policy import (COUNTS, GATES, choices, conflicts, identifier, models,
                                           observed, restated, source_cases as archived_cases)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"correction"/"evidence"/"trial.json"
ARMS = ("F0", "F1", "R0", "R1")


def source_cases():
    if sha256(SOURCE.read_bytes()).hexdigest() != "e51ed0163b64a7f9f552d56e0af54e00725a0866d40be2568c33f0942a637e3b":
        raise ValueError("Expected the published correction cohort")
    original = json.loads(SOURCE.read_text(encoding="utf8"))["cases"]
    cases = archived_cases()
    for c, old in zip(cases, original, strict=True):
        if c != {k:old[k] for k in c}:
            raise ValueError("Changed source case")
    return cases


def offered(c, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return c["menu"][::1 if arm.startswith("F") else -1]


def citation_fields(c):
    fields = {}
    for code in c["pred"]["conditions"]:
        key = f"cite_{code}_"
        if code == "gain":
            fields[key+"value"] = "实测改善 actual.improvement，保留正负号"
            fields[key+"threshold"] = "要求超过的界限，计算 actual.sd 的一半"
        elif code.startswith("region_"):
            group = code[7:]+" 层"
            fields[key+"value"] = group+"组实测变化百分数 actual.groups 中的 delta_pct"
            fields[key+"threshold"] = "拒绝时变化须严格超过的百分数"
            fields[key+"worse"] = group+"组实测变差次数"
            fields[key+"min"] = "拒绝所需的最少变差次数"
        else:
            raise ValueError("Unknown historical condition")
    return fields


def citation_targets(c):
    """Read archived measurements only for offline scoring. Units follow the evidence card."""
    ev = c["checks"][c["model"]]["evidence"]
    targets = {}
    for code in c["pred"]["conditions"]:
        key = f"cite_{code}_"
        if code == "gain":
            targets[key+"value"] = ev["mean"]
            targets[key+"threshold"] = ev["sd"]/2
        else:
            group = ev["groups"][code[7:]]
            targets[key+"value"] = group["drift"]*100
            targets[key+"threshold"] = 10
            targets[key+"worse"] = group["worse"]
            targets[key+"min"] = 6
    return targets


def citation_matches(key, value, expected):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return False
    tol = 0 if key.endswith(("_worse", "_min")) else .01
    return isfinite(number) and abs(number-expected) <= tol


def citations_ok(c, p):
    if not p["citations"]:
        return None
    targets = citation_targets(c)
    return (targets.keys() == p["citations"].keys() and
            all(citation_matches(k,p["citations"][k],v) for k,v in targets.items()))
