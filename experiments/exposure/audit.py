"""Audit the four history views without needing the model, database or course kit.

Private replay verifies messages byte for byte. Here we reconstruct each permitted
view and check the public digests for consistent routing, including across cases.
The previous independent audit checks the unchanged gates and selection rules.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from experiments.ablation.audit import require
from experiments.correction.audit import pin
from experiments.grounding.audit import prompt, verify_panel
from experiments.hybrid.audit import check_sources
from experiments.ranking.audit import PATH_KEYS, audit as prior_audit, verify_path
from .policy import ARMS, HERE, SOURCE, source_cases


MODES = "ADHN"
PREFIXES = tuple(m+o for m, o in product(MODES, "FR"))


def expected_history(c, mode, revision):
    """Reconstruct the field allowlist from released measurements, not policy code."""
    if mode == "N":
        return {}
    if mode == "H":
        return dict(revision=revision)
    check = c["checks"][c["model"]]
    ev, rejected = check["evidence"], check["failures"]
    delta, mae = round(-ev["mean"],6), round(ev["mae100_increase"],6)
    groups = {k:dict(delta_pct=round(g["drift"]*100,6), worse=g["worse"])
              for k,g in ev["groups"].items()}
    if mode == "A":
        return dict(revision=revision,
                    measured=dict(delta=delta, sd=round(ev["sd"],6), mae=mae,
                                  refit="refit" not in rejected, groups=groups, failures=rejected))

    def direction(value):
        return "上升" if value > 0 else "下降" if value < 0 else "不变"

    require(mode == "D", "Unknown history intervention")
    return dict(archived_parent=c["parent"], archived_model=c["model"],
                directions=dict(delta=direction(delta), mae=direction(mae),
                                groups={k:direction(groups[k]["delta_pct"]) for k in "1234"},
                                failures=rejected))


def audit_view(case, arm, path, totals):
    calls = path["calls"]
    require(len(calls) == 7, "Incomplete path")
    action = calls[2]["action"]
    require(set(action) == {"op","factor","scope","effect","basis"}
            and action["op"] == "revise_claim"
            and action["factor"] in ("元素总量","同层共掺","邻层交互","径向分布")
            and action["scope"] in ("全局","单层组","双层组","三层组","四层组")
            and action["effect"] in ("下降","上升","基本不变")
            and isinstance(action["basis"],str) and action["basis"].strip(),
            "Unexpected structured revision")
    revision = (f'由 {case["parent"]} 加入特征得到 {case["model"]} 的实验启发，'
                f'假设加入{action["factor"]}信息会使{action["scope"]}的预测误差{action["effect"]}。')
    require(path["revision"] == revision, "Revision contains extra text or changed claim")
    expected = expected_history(case, arm[0], revision)
    require(pin(path["history"]) == pin(expected), "Changed history or leaked information")
    if arm[2] == "L":
        totals["history_views"] += 1
        totals["restricted_views"] += arm[0] != "A"

    # M01 is the only tool whose action schema changed from the ranking trial.
    # Adapt it after checking its raw fields above. Keep its request metadata,
    # all other actions and the original registered forecasts for recomputation.
    projected = calls.copy()
    projected[2] = dict(calls[2], action=dict(op="revise_claim",revision=revision))
    verify_path(case, arm, dict(path,calls=projected), totals)


def verify_routing(c, inputs, hashes):
    """History reaches only T01. A ranker may see the estimates, not their origin.

    Use a global map for T01 and T02: even if two archived records differ, the
    same parent, signals, visible history and target must yield the same prompt.
    The digest includes dictionary insertion order, which defines the two slots.
    """
    parent = c["summary"]["overlap"]

    def feature(name):
        extra, = set(name.split("+")) - {"overlap"}
        return name, parent["signals"][extra]

    local_inputs, local_hashes = {}, {}
    for path in c["arms"].values():
        calls, menu = path["calls"], path["menu"]
        prior = calls[0]["action"]["hypothesis"]
        chosen = path["chosen"]
        visible = [None, prior, (prior, calls[1]["action"]), *(
            (parent["mse"], path["history"], feature(name)) for name in menu
        ), (parent["mse"], list(map(feature, menu)), path["final"]),
            (chosen, path["final"][chosen])]
        for i, (call, fields) in enumerate(zip(calls, visible, strict=True)):
            key, sha = pin([call["action"]["op"], fields]), prompt(call)
            forward, inverse = ((inputs, hashes) if 3 <= i <= 5 else (local_inputs, local_hashes))
            require(forward.setdefault(key, sha) == sha and inverse.setdefault(sha, key) == key,
                    "Unexpected prompt routing at "+c["id"]+" "+call["action"]["op"])


def check_pairs(case, totals):
    paths = case["arms"]
    for prefix in PREFIXES:
        initial = paths[prefix+"L"]
        for tag in "PS":
            branch = paths[prefix+tag]
            require(branch["calls"][:6] == initial["calls"][:6] and
                    all(branch[k] == initial[k] for k in ("history","revision","final","proposal")),
                    "Different forecast supplied to a ranking control")
            totals["shared_prefixes"] += 1

    # The two menu orders are separately evaluated. Within each direction,
    # compare all three restricted arms with the full-information arm.
    for order in "FR":
        reference = paths["A"+order+"L"]["calls"]
        for m in "DHN":
            same = True
            changed = paths[m+order+"L"]["calls"]
            for left, right in zip(reference[:3], changed[:3], strict=True):
                equal = prompt(left) == prompt(right)
                require(not same or equal, "History intervention appeared before T01")
                totals["pretreatment_pairs"] += 1
                totals["same_prompts"] += equal
                totals["same_actions"] += left["action"] == right["action"]
                same = same and left["action"] == right["action"]
            totals["matched_prefixes"] += same
    for m in MODES:
        forward, reverse = (paths[m+o+"L"] for o in "FR")
        for i, name in enumerate(forward["menu"]):
            a, b = forward["calls"][3+i], reverse["calls"][4-i]
            totals["independent_prompt_pairs"] += 1
            totals["independent_same_prompts"] += prompt(a) == prompt(b)
            totals["independent_same_actions"] += a["action"] == b["action"]
            totals["independent_same_forecasts"] += forward["final"][name] == reverse["final"][name]


def audit(data):
    require(len(ARMS)==24 and set(ARMS)=={prefix+s for prefix in PREFIXES for s in "LPS"},
            "Expected all four history views, two orders and three selectors")
    source = json.loads(SOURCE.read_text(encoding="utf8"))
    prior_audit(source)
    expected = source_cases()
    plan, previous = data["plan"], source["plan"]
    additions = {"exposure/"+f for f in ("policy.py","design.py","protocol.md","trial.py")}
    additions.add("ranking/evidence/trial.json")
    require(set(data)==set(source) and data["backend"]==source["backend"]
            and dict(plan, code=previous["code"])==previous
            and set(plan["code"])==set(previous["code"])|additions
            and all(plan["code"][k]==v for k,v in previous["code"].items()),
            "Changed model, training inputs, source pins or release fields")
    check_sources(plan)
    ids = [c["id"] for c in expected]
    require(len(set(ids))==15 and [c["id"] for c in data["cases"]]==ids and
            set(data["pins"])==set(data["frozen"])==set(ids), "Incomplete cohort")
    totals, scores, inputs, hashes = Counter(), {}, {}, {}
    for case, spec, original in zip(data["cases"], expected, source["cases"], strict=True):
        cid = case["id"]
        require({k:case[k] for k in spec}==spec and data["pins"][cid]==pin(case),
                "Case changed after export")
        verify_panel(case, original)
        for name,row in case["scores"].items():
            require(scores.setdefault((case["seed"],name),row)==row, "Inconsistent held-out scores")
        frozen = data["frozen"][cid]
        require(set(case["arms"])==set(frozen)==set(ARMS), "Incomplete crossover")
        totals["cases"] += 1
        totals["controls" if case["truth"]=="全对" else "errors"] += 1
        for arm in ARMS:
            path = case["arms"][arm]
            require(set(path)==PATH_KEYS|{"history"} and frozen[arm]==pin(path),
                    "Unexpected path fields or changed frozen path")
            audit_view(case, arm, path, totals)
        check_pairs(case, totals)
        verify_routing(case, inputs, hashes)
    totals["outer_fits"] = len(scores)
    require(totals["paths"]==360 and totals["logical_fits"]==39600 and
            totals["online_calls"]==1080 and totals["logical_calls"]==2520 and
            totals["shared_prefixes"]==240 and totals["forecasts"]==240,
            "Wrong run budget")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
