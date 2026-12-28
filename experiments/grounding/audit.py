"""Audit the order crossover using public records.

The live scorer replays the original private messages. Here we check their digests
against the information permitted at each decision and replay the tool choices,
without needing the Starter Kit, weights, training cache, or raw database.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import fmean, stdev

from experiments.ablation.audit import require
from experiments.correction.audit import audit as prior_audit, check_scores, pin, verify_path
from experiments.hybrid.audit import check_sources
from .policy import ARMS, HERE, SOURCE, citations_ok, source_cases


def verify_panel(case, original):
    """Cache, archive, and both candidate identities are fixed, even on reversed paths."""
    require(set(case) == set(original) and all(case[k] == original[k]
            for k in original if k not in {"arms", "scores"}), "Fixed history or panel changed")
    models = set(case["summary"])
    scores = case["scores"]
    require(set(scores) == models == set(original["scores"]), "Unexpected scoring coverage")
    check_scores(scores, models)
    for name, row in scores.items():
        old = original["scores"][name]
        for metric in ("mse", "mae100"):
            require(isclose(row[metric], old[metric], rel_tol=1e-10, abs_tol=1e-9),
                    "Held-out measurement changed")
        require(set(row) == set(old) and set(row["groups"]) == set(old["groups"]),
                "Different evaluation strata")
        for group, values in row["groups"].items():
            expected = old["groups"][group]
            require(set(values) == set(expected) and values["n"] == expected["n"] and isclose(
                values["mse"], expected["mse"], rel_tol=1e-10, abs_tol=1e-9), "Stratum changed")


def expected_citations(c):
    """Recompute the signed improvement and threshold from the seven paired gains."""
    ev = c["checks"][c["model"]]["evidence"]
    fields = {}
    for code in c["pred"]["conditions"]:
        if code == "gain":
            targets = {"value": fmean(ev["gains"]), "threshold": stdev(ev["gains"])/2}
        else:
            group = ev["groups"][code.removeprefix("region_")]
            targets = {"value": group["drift"]*100, "threshold": 10,
                       "worse": group["worse"], "min": 6}
        fields.update({f"cite_{code}_{key}": value for key, value in targets.items()})
    return fields


def correct_number(key, actual, expected):
    try:
        value = float(actual)
    except (ValueError, OverflowError):
        return False
    if key.endswith(("_worse", "_min")):
        return value == expected
    return isclose(value, expected, rel_tol=0, abs_tol=.01)


def verify_calls(c, arm, path, totals):
    menu = c["menu"][::1 if arm[0] == "F" else -1]
    require(path["menu"] == menu, "Wrong display order")
    # The original independent validator reconstructs both numbered declarations,
    # legal repairs, adjudication and final eligibility from the actual slot order.
    verify_path(dict(c, menu=menu), "A1V1", path, totals)
    cite = arm.endswith("1")
    fields = expected_citations(c) if cite else {}
    forecast = {"d1", "d2", "w1", "w2", "g1", "g2"}
    keys = (
        forecast | {"initial", "hypothesis"},
        {"site", "reason"},
        {"gate", "revision", *c["pred"]["conditions"], *fields},
        forecast | {"reason"},
        {"one", "two", "reason"},
        {"chosen", "reason"},
        {"artifact", "reason", "update"},
    )
    for call, expected in zip(path["calls"], keys, strict=True):
        require(set(call) == {"stage", "attempts", "action"}, "Unexpected public call fields")
        action = call["action"]
        require(set(action) == expected | {"op"} and all(isinstance(v, str) and v.strip()
                for v in action.values()), "Unregistered tool arguments")
        for attempt in call["attempts"]:
            require(set(attempt) == {"stage", "attempt", "role", "prompt_sha", "reply_sha",
                                     "input_tokens", "output_tokens", "complete", "seconds"},
                    "Unexpected public request fields")
            require(all(re.fullmatch(r"[0-9a-f]{64}", attempt[k])
                        for k in ("prompt_sha", "reply_sha")), "Invalid message digest")
            require(isfinite(attempt["seconds"]) and attempt["seconds"] > 0, "Missing inference time")
    revise = path["calls"][2]["action"]
    require(path["citations"] == {key:revise[key] for key in fields},
            "Citations missing, injected, or changed")
    # A bad citation is a result. Only tampering or a scoring mismatch fails the audit.
    accurate = all(correct_number(k, revise[k], v) for k, v in fields.items()) if cite else None
    require(citations_ok(c, path) is accurate, "Citation scoring mismatch")
    if cite:
        totals["citation_paths"] += 1
        totals["citations_correct"] += accurate


def visible(path, arm):
    """Within a case, only these inputs can vary between the four arms.

    The unchosen result and outer scores never enter an input. Registration
    uses numbered slots without model names. At F only the chosen forecast,
    its identity, and its measured comparison to the fixed alternatives matter.
    """
    order = path["menu"]
    revised = (order, path["prior"], path["corrected"], path["corrected_gate"],
               path["revision"], path["citations"])
    registration = (tuple(path["draft"][m] for m in order), path["calls"][3]["action"]["reason"])
    return (order, (), (order, arm[1]), revised, registration,
            (revised, path["initial"], path["final"]), (path["chosen"], path["final"][path["chosen"]]))


def prompt(call):
    return call["attempts"][0]["prompt_sha"]


def check_pairs(c, original, totals):
    paths = c["arms"]
    for a, b in combinations(ARMS, 2):
        left, right = paths[a], paths[b]
        for i, (x, y, u, v) in enumerate(zip(left["calls"], right["calls"],
                                           visible(left, a), visible(right, b), strict=True)):
            equal = prompt(x) == prompt(y)
            require(equal == (pin(u) == pin(v)),
                    f"Unexpected prompt routing at {c['id']} {a}/{b} {x['action']['op']}")
            if equal:
                require(x["attempts"][0]["input_tokens"] == y["attempts"][0]["input_tokens"],
                        "Prompt size changed under the same digest")
            if a[0] == b[0] and i < 2:
                totals["pretreatment_pairs"] += 1
                totals["same_prompts"] += equal
                totals["same_actions"] += x["action"] == y["action"]
        if a[0] == b[0]:
            totals["matched_prefixes"] += all(
                left["calls"][i]["action"] == right["calls"][i]["action"] for i in (0, 1))

    prior = original["arms"]["A1V1"]["calls"]
    for old, new in zip(prior[:3], paths["F0"]["calls"][:3], strict=True):
        require(prompt(old) == prompt(new), "Forward control changed before revised forecast")
        totals["matched_source_prompts"] += 1


def audit(data):
    require(ARMS == ("F0", "F1", "R0", "R1"), "Changed crossover")
    source = json.loads(SOURCE.read_text(encoding="utf8"))
    prior_audit(source)
    expected = source_cases()
    plan, previous = data["plan"], source["plan"]
    new_files = {"grounding/"+f for f in ("policy.py", "design.py", "protocol.md", "trial.py")}
    new_files.add("correction/evidence/trial.json")
    require(set(data) == set(source) and data["backend"] == source["backend"]
            and dict(plan, code=previous["code"]) == previous
            and set(plan["code"]) == set(previous["code"]) | new_files,
            "Changed model, training inputs, sources, or release format")
    check_sources(plan)
    ids = [c["id"] for c in expected]
    require(len(set(ids)) == 15 and [c["id"] for c in data["cases"]] == ids and
            set(data["pins"]) == set(data["frozen"]) == set(ids), "Incomplete cohort")
    totals, scores = Counter(), {}
    for case, spec, original in zip(data["cases"], expected, source["cases"], strict=True):
        cid = case["id"]
        require({k:case[k] for k in spec} == spec and data["pins"][cid] == pin(case),
                "Case changed after export")
        verify_panel(case, original)
        for name, row in case["scores"].items():
            require(scores.setdefault((case["seed"], name), row) == row, "Inconsistent shared scores")
        frozen = data["frozen"][cid]
        require(set(case["arms"]) == set(frozen) == set(ARMS), "Incomplete crossover")
        totals["cases"] += 1
        totals["controls" if case["truth"] == "全对" else "errors"] += 1
        fields = set(original["arms"]["A1V1"]) | {"menu", "citations"}
        for arm in ARMS:
            path = case["arms"][arm]
            require(set(path) == fields and frozen[arm] == pin(path),
                    "Unexpected fields or path changed after freeze")
            verify_calls(case, arm, path, totals)
        check_pairs(case, original, totals)
    totals["outer_fits"] = len(scores)
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
