"""Independently audit public outcomes without the raw data or model weights."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from experiments.ablation.audit import identifier, gate, NAMES
from experiments.hybrid.audit import check_sources, validate_proposal
from . import action_report, revision_report
from .report import HERE, ARMS, VARIANTS, tables, require


def check_node(node, calls, train):
    parent = node["parent"]
    visible = node["feedback"]
    legal = []
    require(train[parent]["fit"]["pass"] and visible["parent"] == parent
            and visible["parent_mse"] == train[parent]["mse"], "wrong reference")
    for key, row in zip(node["proposals"], visible["candidates"], strict=True):
        check = node["checks"][key]
        ev = check["evidence"]
        require(row["name"] == key and row["mse"] == train[key]["mse"]
                and row["gain"] == ev["mean"] and row["sd"] == ev["sd"]
                and row["mae100_increase"] == ev["mae100_increase"]
                and row["rejected"] == check["failures"]
                and row["region_pct"] == {k:round(100*v["drift"], 4) for k,v in ev["groups"].items()}
                and isclose(row["gain"], train[parent]["mse"]-train[key]["mse"], abs_tol=1e-10),
                "incorrect feedback")
        if gate(check, train[key]["fit"]):
            legal.append(key)
    state = "free" if len(legal) > 1 else "single" if legal else "rollback"
    legal = legal or [parent]
    require(node["state"] == state and visible["eligible"] == node["eligible"] == legal,
            "incorrect acceptance or fallback")
    expected = {"R":min(legal, key=lambda k:(train[k]["mse"], NAMES.index(k)))}
    if "M" in node["calls"]:
        action = calls[node["calls"]["M"]]["action"]
        require(action["op"] == "select_model" and action["artifact"] in legal, "bad model selection")
        expected["M"] = action["artifact"]
    require(node["choices"] == expected, "incorrect selector")


def audit(data):
    check_sources(data["plan"])
    revision = "feedback/revision.py" in data["plan"]["code"]
    action = "feedback/action.py" in data["plan"]["code"]
    if action:
        action_report.tables(data)
        modes = ()
        paths = variants = action_report.ARMS
    elif revision:
        revision_report.tables(data)
        modes = revision_report.MODES
        paths = variants = revision_report.ARMS
    else:
        tables(data)
        modes = ("raw", "ledger")
        paths, variants = ARMS, VARIANTS
    require(data["plan"]["inputs"]["seeds"] == list(range(30, 40)), "wrong training panel")
    totals = Counter()
    for d in data["seeds"]:
        calls, train = d["calls"], d["summary"]
        pin = data["pins"][str(d["seed"])]
        require(pin == {"file":"frozen.json", "sha256":identifier(d)}, "terminal hash mismatch")
        require(set(train) | {"loading+overlap"} == set(d["scores"]), "outer scoring set changed")
        for value in d["scores"].values():
            groups = value["groups"].values()
            require(value["finite"] and value["n"] == sum(g["n"] for g in groups) == 100 and
                    isclose(value["mse"], sum(g["n"]*g["mse"] for g in groups)/100), "bad score")
        totals["outer_fits"] += len(d["scores"])
        for n in d["nodes"].values():
            check_node(n, calls, train)
        for label, call in calls.items():
            require(call["attempts"][-1]["complete"] and
                    all(a["stage"] == call["stage"] and a["attempt"] == i
                        for i,a in enumerate(call["attempts"])), "incomplete generation")
            totals[call["stage"]] += len(call["attempts"])
            totals["requests"] += len(call["attempts"])
            totals["retries"] += len(call["attempts"])-1
        probes = [d["reviews"][m][v] for m in modes for v in ("actual", "flipped")]
        require(len(set(probes)) == 2*len(modes) and all(calls[k]["stage"] == "M01" and
                calls[k]["action"]["op"] == "review_prediction" for k in probes), "bad probes")
        if revision and not action:
            expected = "X" if d["published_review"] else "G"
            require(d["arms"]["G"]["proposal_ids"][1] == expected, "wrong evidence routing")
        for key in paths:
            path = d["arms"][key]
            totals["paths"] += 1
            totals["logical_fits"] += path["logical_fits"]
            for i, pid in enumerate(path["proposal_ids"]):
                p = d["proposals"][pid]
                source = ("forecast" if i == 0 else pid) if key in variants else key[0]
                require(p["source"] == source, "wrong proposal condition")
                # Reuse the previous audit for the identical strongest-plus-explorer layout.
                proposal = dict(p, source="H") if key in variants else p
                validate_proposal(d["seed"], proposal, calls, train)
        require(len({d["arms"][k]["steps"][0] for k in variants}) == 1, "different first gates")
        totals["counterfactuals"] += len(modes)
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    print(audit(json.loads(cli.parse_args().trial.read_text(encoding="utf8"))))
