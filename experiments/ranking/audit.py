"""Rebuild all registered gates and experiment choices from the public tool outputs.

The private live scorer replays the exact prompts, replies and training cache.
Here we independently check menu identity, shared decisions, prompt routing,
forecast arithmetic and selection, including both rules and the terminal fit.
"""
import argparse
from collections import Counter
from itertools import product
import json
from math import isfinite
from pathlib import Path
import re

from experiments.ablation.audit import require
from experiments.calibration.audit import request_count
from experiments.correction.audit import pin
from experiments.grounding.audit import audit as prior_audit, prompt, verify_panel
from experiments.hybrid.audit import check_sources
from .policy import ARMS, HERE, SOURCE, source_cases


PREFIXES = tuple(a+b for a, b in product("JI", "FR"))
FEATURES = ("loading", "interface", "radial")
STAGES = ("T00", "M00", "M01", "T01", "T01", "T02", "F")
GLOBAL = ("delta", "sd", "mae", "refit")
GROUPS = tuple("1234")
LOCAL = tuple(field+k for k in GROUPS for field in ("d", "w"))
PATH_KEYS = {"menu", "final", "chosen", "eligible", "artifact", "logical_fits",
             "calls", "proposal", "revision"}
ATTEMPT_KEYS = {"stage", "attempt", "role", "prompt_sha", "reply_sha", "input_tokens",
                "output_tokens", "complete", "seconds"}


def schema(joint):
    def both(keys):
        return {f"{prefix}_{key}" for prefix in "ab" for key in keys} | {"reason"}

    forecasts = (("forecast_global", both(GLOBAL)), ("forecast_regions", both(LOCAL))) if joint else (
        ("forecast_single", {*GLOBAL, *LOCAL, "reason"}),) * 2
    return (("inspect_prior", {"hypothesis"}), ("check_history", {"site", "reason"}),
            ("revise_claim", {"revision"}), *forecasts, ("choose_experiment", {"chosen", "reason"}),
            ("select_model", {"artifact", "reason", "update"}))


def verify_calls(path, arm, totals):
    calls = path["calls"]
    require(len(calls) == 7 and path["logical_fits"] == 110, "Per-path budget changed")
    totals["paths"] += 1
    totals["logical_fits"] += path["logical_fits"]
    for stage, call, (op, keys) in zip(STAGES, calls, schema(arm[0] == "J"), strict=True):
        require(set(call) == {"stage", "attempts", "action"} and call["stage"] == stage,
                "Incorrect decision sequence")
        action = call["action"]
        require(set(action) == keys | {"op"} and action["op"] == op and all(
            isinstance(v, str) and v.strip() for v in action.values()), "Unexpected tool response")
        for r in call["attempts"]:
            require(set(r) == ATTEMPT_KEYS and all(re.fullmatch(r"[0-9a-f]{64}", r[k])
                    for k in ("prompt_sha", "reply_sha")), "Invalid request metadata")
            require(isfinite(r["seconds"]) and r["seconds"] > 0, "Missing inference time")
        n = request_count(call, stage)
        tokens = sum(r["input_tokens"]+r["output_tokens"] for r in call["attempts"])
        totals["logical_calls"] += 1
        totals["logical_requests"] += n
        totals["logical_tokens"] += tokens
        # Count the common six calls only once per forecast method and direction.
        if arm[2] == "L" or stage == "F":
            totals["online_calls"] += 1
            totals["online_requests"] += n
            totals["tokens"] += tokens
    require(calls[1]["action"]["site"] in ("全对", "仅条件错", "仅验收错", "两者错"),
            "Invalid historical review")
    require(path["revision"] == calls[2]["action"]["revision"], "Changed revision")


def registered(values):
    """Positive error deltas mean worse. Forecasts do not inherit any actual measurements."""
    require(values["refit"] in ("通过", "拒绝"), "Unknown refit prediction")
    numbers = {k:float(v) for k,v in values.items() if k != "refit"}
    require(all(isfinite(v) for v in numbers.values()) and numbers["sd"] >= 0,
            "Expected a finite forecast and nonnegative sample SD")
    out = {k:numbers[k] for k in ("delta", "sd", "mae")}
    out["refit"] = values["refit"] == "通过"
    reasons = [] if out["refit"] else ["refit"]
    if out["delta"] >= -.5*out["sd"]:
        reasons.append("gain")
    if out["mae"] > 1.5:
        reasons.append("mae")
    groups = {}
    for k in GROUPS:
        raw = values["w"+k]
        require(raw in tuple("01234567"), "Wrong number of worsening repeats")
        drift, count = numbers["d"+k], int(raw)
        groups[k] = dict(delta_pct=drift, worse=count)
        if drift > 10 and count >= 6:
            reasons.append("region_"+k)
    return dict(out, groups=groups, failures=reasons)


def declarations(path, joint):
    first, second = [r["action"] for r in path["calls"][3:5]]
    forecasts = {}
    for i, name in enumerate(path["menu"]):
        if joint:
            prefix = "ab"[i]+"_"
            values = {k:first[prefix+k] for k in GLOBAL}
            values.update({k:second[prefix+k] for k in LOCAL})
        else:
            values = {k:(first, second)[i][k] for k in GLOBAL + LOCAL}
        forecasts[name] = registered(values)
    return forecasts


def verify_path(case, arm, path, totals):
    method, direction, selector = arm
    menu = case["menu"][::1 if direction == "F" else -1]
    require(path["menu"] == menu, "Wrong displayed order")
    verify_calls(path, arm, totals)
    forecasts = declarations(path, method == "J")
    require(pin(path["final"]) == pin(forecasts), "Altered registration, order or gate")
    proposal = path["calls"][5]["action"]["chosen"]
    require(proposal in menu and proposal == path["proposal"], "Unexpected model proposal")
    added = {}
    for m in menu:
        features = m.split("+")
        require(len(features) == 2 and "overlap" in features, "Wrong parent configuration")
        added[m], = [f for f in features if f in FEATURES]
    signals = case["summary"]["overlap"]["signals"]
    forecast_pick = min(menu, key=lambda m: (bool(forecasts[m]["failures"]),
                                            forecasts[m]["delta"], FEATURES.index(added[m])))
    residual_pick = min(menu, key=lambda m: (-signals[added[m]], FEATURES.index(added[m])))
    chosen = {"L":proposal, "P":forecast_pick, "S":residual_pick}[selector]
    require(path["chosen"] == chosen, "Wrong selector or unstable tie break")
    companion = case["fixed"] if case["stage"] == "T01" else case["model"]
    legal = [k for k in (companion, chosen) if not case["checks"][k]["failures"]] or ["overlap"]
    require(path["eligible"] == legal and path["calls"][6]["action"]["artifact"] ==
            path["artifact"] in legal, "Invalid final selection")
    totals["chosen_passes"] += not case["checks"][chosen]["failures"]
    if selector == "L":
        totals["forecast_pairs"] += 1
        totals["forecasts"] += len(forecasts)
        totals["forecast_gate_hits"] += sum(bool(forecasts[k]["failures"]) ==
                                            bool(case["checks"][k]["failures"]) for k in menu)


def verify_routing(paths):
    """Within a case, map variable visible inputs one-to-one to prompt digests.

    A single forecast depends on its target and revision, never its slot.
    F sees the forecast of the chosen item only, regardless of ranker.
    """
    inputs, hashes = {}, {}
    for arm, path in paths.items():
        calls, menu = path["calls"], path["menu"]
        prior = calls[0]["action"]["hypothesis"]
        revision, chosen = path["revision"], path["chosen"]
        visible = [None, prior, (prior, calls[1]["action"]), *(
            (revision, menu if arm[0] == "J" else name) for name in menu
        ), (revision, path["final"]), (chosen, path["final"][chosen])]
        for call, fields in zip(calls, visible, strict=True):
            key = pin([call["action"]["op"], fields])
            sha = prompt(call)
            require(inputs.setdefault(key, sha) == sha and hashes.setdefault(sha, key) == key,
                    "Prompt mismatch for visible inputs at "+call["action"]["op"])


def check_pairs(case, totals):
    paths = case["arms"]
    verify_routing(paths)
    for prefix in PREFIXES:
        initial = paths[prefix+"L"]
        for tag in "PS":
            branch = paths[prefix+tag]
            require(branch["calls"][:6] == initial["calls"][:6], "Ranking branches diverged too early")
            require(branch["final"] == initial["final"] and branch["proposal"] == initial["proposal"],
                    "Selection changed the registered forecasts")
            totals["shared_prefixes"] += 1

    reference = paths["JFL"]["calls"]
    for prefix in PREFIXES[1:]:
        same = True
        for left, right in zip(reference[:3], paths[prefix+"L"]["calls"][:3], strict=True):
            equal = prompt(left) == prompt(right)
            require(not same or equal, "Treatment appeared before prediction")
            totals["pretreatment_pairs"] += 1
            totals["same_prompts"] += equal
            totals["same_actions"] += left["action"] == right["action"]
            same = same and left["action"] == right["action"]
        totals["matched_prefixes"] += same

    # The same feature trades positions. Its independent prompt must be invariant
    # if the history and revision are unchanged, even across the two T01 calls.
    forward, reverse = (paths[k] for k in ("IFL", "IRL"))
    for i, name in enumerate(forward["menu"]):
        a, b = forward["calls"][3+i], reverse["calls"][4-i]
        totals["independent_prompt_pairs"] += 1
        totals["independent_same_prompts"] += prompt(a) == prompt(b)
        totals["independent_same_actions"] += a["action"] == b["action"]
        totals["independent_same_forecasts"] += forward["final"][name] == reverse["final"][name]


def audit(data):
    require(len(ARMS) == 12 and set(ARMS) == {prefix+s for prefix in PREFIXES for s in "LPS"},
            "Expected a two by two by three experiment")
    source = json.loads(SOURCE.read_text(encoding="utf8"))
    prior_audit(source)
    expected = source_cases()
    plan, previous = data["plan"], source["plan"]
    additions = {"ranking/"+f for f in ("policy.py", "design.py", "protocol.md", "trial.py")}
    additions.add("grounding/evidence/trial.json")
    require(set(data) == set(source) and data["backend"] == source["backend"]
            and dict(plan, code=previous["code"]) == previous
            and set(plan["code"]) == set(previous["code"]) | additions
            and all(plan["code"][k] == v for k, v in previous["code"].items()),
            "Changed model, training inputs, source pins, or release fields")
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
            require(scores.setdefault((case["seed"], name), row) == row, "Inconsistent held-out scores")
        frozen = data["frozen"][cid]
        require(set(case["arms"]) == set(frozen) == set(ARMS), "Incomplete crossover")
        totals["cases"] += 1
        totals["controls" if case["truth"] == "全对" else "errors"] += 1
        for arm in ARMS:
            path = case["arms"][arm]
            require(set(path) == PATH_KEYS and frozen[arm] == pin(path), "Path changed after freeze")
            verify_path(case, arm, path, totals)
        check_pairs(case, totals)
    totals["outer_fits"] = len(scores)
    require(totals["paths"] == 180 and totals["logical_fits"] == 19800 and
            totals["online_calls"] == 540 and totals["logical_calls"] == 1260, "Wrong run budget")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
