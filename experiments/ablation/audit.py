"""Verify public pins, paired comparisons, gate decisions and budget from trial.json."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import fmean, stdev

from .report import tables, require

HERE = Path(__file__).resolve().parent
FEATURES = ("loading", "overlap", "interface", "radial")
NAMES = ["base"] + list(FEATURES) + ["+".join(pair) for pair in combinations(FEATURES, 2)]


def identifier(record):
    original = {k:v for k,v in record.items() if k != "scores"}
    text = json.dumps(original, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return sha256(text.encode("utf8")).hexdigest()


def gate(test, fit):
    e = test["evidence"]
    gains = e["gains"]
    require(e["repeats"] == len(gains) == 7 and e["wins"] == sum(d > 0 for d in gains)
            and isclose(fmean(gains), e["mean"], abs_tol=1e-10)
            and isclose(stdev(gains), e["sd"], abs_tol=1e-10), "invalid paired gain")
    failures = [] if fit["pass"] else ["refit"]
    if fmean(gains) <= stdev(gains)/2:
        failures.append("gain")
    if e["mae100_increase"] > 1.5:
        failures.append("mae")
    require(sum(g["n"] for g in e["groups"].values()) == 457, "invalid training count")
    for k, g in e["groups"].items():
        if g["drift"] > .10 and g["worse"] >= 6:
            failures.append("region_"+k)
    require(failures == test["failures"], "gate mismatch")
    return not failures


def verify(data):
    require(not data["failures"] and len(data["pins"]) == 10, "missing or failed trials")
    totals = Counter()
    for record in data["seeds"]:
        pin = data["pins"][str(record["seed"])]
        require(pin["file"] == "frozen.json" and identifier(record) == pin["sha256"],
                "record changed since freezing")
        calls, training = record["calls"], record["summary"]
        require(set(record["scores"]) == set(training) | {"loading+overlap"}, "outer policy set")
        for name, result in record["scores"].items():
            groups = result["groups"].values()
            require(result["finite"] and result["n"] == sum(v["n"] for v in groups) == 100
                    and isclose(result["mse"], sum(v["n"]*v["mse"] for v in groups)/100),
                    "invalid held-out score")
        for label, call in calls.items():
            for i, attempt in enumerate(call["attempts"]):
                require(attempt["attempt"] == i and attempt["stage"] == call["stage"], "wrong call")
            require(call["attempts"][-1]["complete"], "incomplete reply")
            totals["requests"] += len(call["attempts"])
        for node in record["nodes"].values():
            proposals, parent = node["proposals"], node["parent"]
            require(training[parent]["fit"]["pass"], "invalid parent")
            allowed = []
            for candidate in proposals:
                test = node["checks"][candidate]
                require(isclose(training[parent]["mse"] - training[candidate]["mse"],
                                test["evidence"]["mean"], abs_tol=1e-10), "wrong reference")
                if gate(test, training[candidate]["fit"]):
                    allowed.append(candidate)
            require((allowed or [parent]) == node["eligible"], "wrong eligible choices")
            best = min(node["eligible"], key=lambda k:(training[k]["mse"], NAMES.index(k)))
            require(node["choices"]["R"] == best, "wrong rule choice")
            if len(allowed) == 2:
                for selector in "MT":
                    action = calls[node["calls"][selector]]["action"]
                    require(action["artifact"] == node["choices"][selector], "wrong model action")
            else:
                require(not node["calls"] and set(node["choices"].values()) == {best},
                        "not a forced choice")
        used = set()
        for arm, path in record["arms"].items():
            expected = []
            for i, key in enumerate(path["steps"]):
                node = record["nodes"][key]
                k = arm[0]+("2-"+node["parent"] if i else "1")
                proposal = record["proposals"][k]
                expected.extend(proposal["calls"])
                if arm[1] in node["calls"]:
                    expected.append(node["calls"][arm[1]])
                require(proposal["pair"] == node["proposals"], "wrong proposal")
                options = proposal["available"]
                if arm[0] == "R":
                    signals = training[node["parent"]]["signals"]

                    def rank(name):
                        added, = set(name.split("+")) - set(node["parent"].split("+"))
                        return -signals[added], FEATURES.index(added)
                    selected = sorted(options, key=rank)[:2]
                else:
                    pair = calls[k]["action"]["pair"]
                    selected = [options["ABCD".index(code)] for code in pair]
                require(set(selected) == set(proposal["pair"]), "wrong proposed action")
            require(expected == path["calls"] and len(expected) <= 6, "logical calls")
            used.update(expected)
            totals["trajectories"] += 1
            totals["logical_fits"] += path["logical_fits"]
        totals["extra_selector_checks"] += len(set(calls)-used)
        totals["outer_fits"] += len(record["scores"])
    tables(data)
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(verify(json.loads(args.trial.read_text(encoding="utf8"))))
