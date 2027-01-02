"""Compare saved, anonymized experiments offline with the Python standard library."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from .season_compare import summarize


def counters(case):
    result = summarize(case)
    rows = case["arms"]["agent"]["rounds"]
    counts = result["counts"]
    checks = case.get("quality", {})
    excluded = {x["id"] for x in checks.get("checks", [])+checks.get("over_limit", []) if x["reason"]}
    complete = [r for r in rows if not r.get("interrupted") or r.get("score") is not None
                or r.get("observed_score") is not None]
    def measured(r):
        return (r["score"] is not None or r.get("observed_score") is not None) and r["id"] not in excluded
    def duplicate(r):
        return "Duplicate program" in r["error"] or "Same submitted decisions" in r["error"]
    calls = Counter()
    improvements = []
    high = float("-inf")
    transitions = []
    for r in complete:
        if r["score"] is not None and r["score"] > high:
            high = r["score"]
            improvements.append(r["id"])
        if measured(r):
            for e in r.get("events", []):
                if e["method"] in ("fit","partial_fit"):
                    calls[e["name"]] += 1
        original = r.get("lookups",[])
        if not original:
            continue
        last = original[-1]
        old = r["discovery"]["last"]
        current = last["choice"]
        fit = any(e["name"]==current and e["method"] in ("fit","partial_fit")
                  for e in r.get("events", []))
        if (old and current and old != current and current in last["hits"] and fit and
                measured(r) and r["discovery"]["explore"]):
            transitions.append(r["id"])
    counts.update(unsuccessful=counts["attempts"]-counts["usable"],
                  same_program=sum("Duplicate program" in r["error"] for r in rows),
                  duplicate_result=sum("Same submitted decisions" in r["error"] for r in rows),
                  duplicates=sum(duplicate(r) for r in rows),
                  measured_fitted_classes=len(calls))
    result.update(fit_records=dict(calls), improved_rounds=improvements, changed_and_measured=transitions)
    return result


def compare(previous, retry, current):
    summary = {}
    budgets = set()
    for label, path in (("primary",previous),("feedback",retry),("discovery",current)):
        with gzip.open(path,"rt",encoding="utf-8") as handle:
            data=json.load(handle)
        if not data["sealed"] <= data["started"] <= data["finished"]:
            raise ValueError("test opened before selection")
        summary[label]={}
        for t in ("V",) if label=="feedback" else ("V","H"):
            b=data[t]["arms"]["agent"]["budget"]
            budgets.add((b["seconds"], b["seed"], b["max_repairs"], b["pilot_limit"], b["full_limit"]))
            if label=="discovery" and not b["discover"]:
                raise ValueError("missing discovery mode")
            if t=="V" and b["goal"]["max_mae"] != .05:
                raise ValueError("unequal error limit")
            if t=="H" and not b["calibrate"]:
                raise ValueError("missing calibration")
            summary[label][t]=counters(data[t])
    if len(budgets)!=1:
        raise ValueError("incompatible budgets")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path,nargs=3,help="primary feedback discovery")
    print(json.dumps(compare(*p.parse_args().evidence),ensure_ascii=False,indent=2))
