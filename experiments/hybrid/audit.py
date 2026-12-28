"""Verify the mixed-proposer menu, decisions, gates and budgets without raw records."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
import argparse
from random import Random

from experiments.ablation.audit import identifier, FEATURES, NAMES
from experiments.position.audit import validate_node
from .report import HERE, tables, require


def validate_proposal(seed, p, calls, train):
    source, parent = p["source"], p["parent"]
    before = set(parent.split("+")) if parent != "base" else set()
    rows, offered = p["rows"], p["available"]
    require(sorted(r["model"] for r in rows) == sorted(offered), "dealt a different menu")
    for r in rows:
        require(set(r["model"].split("+")) - before == {r["name"]} and
                r["name"] in FEATURES and r["code"] is None, "unclear added feature")
    ranked = sorted(rows, key=lambda r:(-train[parent]["signals"][r["name"]],
                                       FEATURES.index(r["name"])))
    first, second = [r["model"] for r in ranked[:2]]
    mapping = {r["name"]: r["model"] for r in rows}
    if source in "RAU":
        require(not p["calls"], "non-LLM proposer called Task")
        rng = Random(f"mat05-hybrid-v1:{seed}:{p['stage']}:{parent}:{source}")
        if source == "R":
            pair = [first, second]
        elif source == "A":
            pair = [first, rng.choice([k for k in offered if k != first])]
        else:
            pair = rng.sample(offered, 2)
    else:
        call = calls[p["calls"][-1]]
        require(call["stage"] == p["stage"], "wrong proposal stage")
        action = call["action"]
        if source == "H":
            require(action["op"] == "propose_other", "missing LLM exploration")
            pair = [first, mapping[action["explore"]]]
        else:
            require(source == "S" and action["op"] == "propose_two", "unknown proposer")
            pair = [mapping[action[k]] for k in ("first", "second")]
    require(len(set(pair)) == 2 and sorted(pair, key=NAMES.index) == p["pair"], "off-menu choice")
    if source in "RAH":
        require((p["anchor"], p["explorer"]) == tuple(pair), "wrong slot attribution")


def check_sources(plan):
    for root, group in ((HERE.parent, plan["code"]), (HERE.parent.parent, plan["inputs"]["sources"])):
        for name, digest in group.items():
            path = (root/name).resolve()
            require(path.is_relative_to(root) and sha256(path.read_bytes()).hexdigest() == digest,
                    "changed source " + name)


def audit(data):
    check_sources(data["plan"])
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
            validate_proposal(seed, p, calls, train)
            sig = (p["stage"],len(p["available"]))
            indices = [p["available"].index(r["model"]) for r in p["rows"]]
            require(public.setdefault(sig, indices) == indices, "unmatched row assignment")
            if p["stage"] == "T01" and p["source"] == "H":
                for i,r in enumerate(p["rows"]):
                    counts[r["name"], i] += 1
        used = set()
        for n in d["nodes"].values():
            action = calls[n["calls"]["M"]]["action"]
            direction = action.get("next_instruction", "")
            require(bool(direction.strip()) == (n["stage"] == "M01")
                    and n["next_instruction"] == direction, "missing or stale direction")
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
            expected = ["T00","M00","T01"] if key[0] in "HS" else []
            if key[1] == "M":
                expected.append("M01")
            if key[0] in "HS":
                expected.append("T02")
            if key[1] == "M":
                expected.append("F")
            require(stages == expected, "broken stage order")
            ids = []
            for pid, nid in zip(arm["proposal_ids"], arm["steps"], strict=True):
                ids.extend(d["proposals"][pid]["calls"])
                if key[1] == "M":
                    ids.append(d["nodes"][nid]["calls"]["M"])
            require(ids == arm["calls"], "unlinked model call")
            used.update(ids)
            totals["paths"] += 1
            totals["logical_fits"] += arm["logical_fits"]
        require(used == set(calls), "unaccounted model calls")
        totals["outer_fits"] += len(d["scores"])
    for feature, tag in product(FEATURES, range(4)):
        require(counts[feature,tag] in (2,3), "unbalanced first round")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    print(audit(json.loads(cli.parse_args().trial.read_text(encoding="utf8"))))
