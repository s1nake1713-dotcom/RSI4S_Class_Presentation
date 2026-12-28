"""Check the frozen hash, tool actions, menu treatments, acceptance, splits and cost."""
from collections import Counter
from itertools import product
import json
from math import isclose
from pathlib import Path
import argparse

from experiments.ablation.audit import identifier, gate, FEATURES, NAMES
from .report import HERE, tables, require


def validate_proposal(p, calls, train):
    source, parent = p["source"], p["parent"]
    before = set(parent.split("+")) if parent != "base" else set()
    rows, offered = p["rows"], p["available"]
    require(sorted(r["model"] for r in rows) == sorted(offered), "dealt a different menu")
    for r in rows:
        require(set(r["model"].split("+")) - before == {r["name"]} and
                r["name"] in FEATURES, "unclear added feature")
    if source in "REBCN":
        require([r["model"] for r in rows] == offered, "unexpected display change")
    if source in "EBP":
        require(all(r["code"] == "ABCD"[offered.index(r["model"])] for r in rows),
                "unexpected fixed code")
    if source in "RNS":
        require(all(r["code"] is None for r in rows), "unexpected code")
    else:
        require(sorted(r["code"] for r in rows) == list("ABCD"[:len(rows)]), "invalid permutation")
    if source == "R":
        expected = sorted(rows, key=lambda r:(-train[parent]["signals"][r["name"]],
                                               FEATURES.index(r["name"])))[:2]
        pair = {r["model"] for r in expected}
    else:
        action = calls[p["calls"][-1]]["action"]
        answer = list(action["pair"]) if source == "E" else [action["first"], action["second"]]
        mapping = {r["code"] or r["name"]: r["model"] for r in rows}
        pair = {mapping[k] for k in answer}
    require(len(pair) == 2 and pair == set(p["pair"]), "off-menu choice")


def validate_node(n, calls, train):
    parent = train[n["parent"]]
    legal = []
    require(parent["fit"]["pass"], "invalid starting point")
    for k in n["proposals"]:
        check = n["checks"][k]
        require(isclose(check["evidence"]["mean"], parent["mse"]-train[k]["mse"],
                        abs_tol=1e-10), "wrong parent")
        if gate(check, train[k]["fit"]):
            legal.append(k)
    require((legal or [n["parent"]]) == n["eligible"], "menu did not follow the gate")
    require(n["state"] == ("free" if len(legal) == 2 else "single" if legal else "rollback"),
            "wrong choice count")
    best = min(n["eligible"], key=lambda k:(train[k]["mse"], NAMES.index(k)))
    meta = calls[n["calls"]["M"]]["action"]["artifact"]
    require(meta in n["eligible"] and n["choices"] == dict(R=best, M=meta), "wrong policy")


def audit(data):
    tables(data)
    totals = Counter()
    counts = Counter()
    for d in data["seeds"]:
        seed = d["seed"]
        pin = data["pins"][str(seed)]
        require(pin == {"file":"frozen.json", "sha256":identifier(d)}, "modified terminal")
        train, calls = d["summary"], d["calls"]
        require(set(train) | {"loading+overlap"} == set(d["scores"]), "unregistered score")
        for score in d["scores"].values():
            groups = score["groups"].values()
            require(score["finite"] and score["n"] == sum(g["n"] for g in groups) == 100
                    and isclose(sum(g["n"]*g["mse"] for g in groups)/100, score["mse"]), "bad score")
        public = {}
        for p in d["proposals"].values():
            validate_proposal(p, calls, train)
            sig = (p["stage"],len(p["available"]))
            indices = [p["available"].index(r["model"]) for r in p["rows"]]
            letters = {i:r["code"] for i,r in zip(indices, p["rows"])}
            if p["source"] in "PXS":
                require(public.setdefault((sig,"row"),indices) == indices, "unmatched row assignment")
            if p["source"] in "CX":
                require(public.setdefault((sig,"letter"),letters) == letters, "unmatched codes")
            if p["stage"] == "T01" and p["source"] == "X":
                for i,r in enumerate(p["rows"]):
                    counts[r["name"], i] += 1
                    counts[r["name"], r["code"]] += 1
        for n in d["nodes"].values():
            validate_node(n, calls, train)
            totals[n["stage"]+"_"+n["state"]] += 1
        for k, call in calls.items():
            require(call["attempts"][-1]["complete"] and
                    all(a["stage"] == call["stage"] and a["attempt"] == i
                        for i,a in enumerate(call["attempts"])), "incomplete generation")
            totals["requests"] += len(call["attempts"])
            totals["retries"] += len(call["attempts"])-1
        for key, arm in d["arms"].items():
            stages = [calls[c]["stage"] for c in arm["calls"]]
            expected = ["T00","M00","T01"] if key[0] != "R" else []
            if key[1] == "M":
                expected.append("M01")
            if key[0] != "R":
                expected.append("T02")
            if key[1] == "M":
                expected.append("F")
            require(stages == expected, "broken stage order")
            totals["paths"] += 1
            totals["logical_fits"] += arm["logical_fits"]
        totals["outer_fits"] += len(d["scores"])
    for feature, tag in product(FEATURES, [0,1,2,3,"A","B","C","D"]):
        require(counts[feature,tag] in (2,3), "unbalanced first round")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    print(audit(json.loads(cli.parse_args().trial.read_text(encoding="utf8"))))
