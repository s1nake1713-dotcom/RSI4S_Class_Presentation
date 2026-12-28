"""Descriptive checks after freeze. Never used as feedback or to select a run."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from experiments.ranking.diagnostic import sensitivity, tie_sensitivity
from .report import MODES, tables
from .policy import HERE


def shortlist(rows, mode, selector):
    return [r for r in rows if r["mode"] == mode and r["selector"] == selector]


def numeric_key(row):
    return (row["delta"],row["sd"],row["mae"],
            *(row[f"region_{g}_{k}"] for g in "1234" for k in ("delta_pct","worse")))


def template_counts(items):
    """A new value may still be a constant, or just a copy of a candidate's signal."""
    count = Counter(numeric_key(r) for r in items)
    values = Counter(r["delta"] for r in items)
    return dict(vectors=len(count), top_vector=max(count.values()), deltas=len(values),
                top_deltas=values.most_common(4), zeros=values[0],
                all_zero=sum(not any(numeric_key(r)) for r in items),
                predicted_pass=sum(r["predicted_pass"] for r in items),
                refit=sum(r["refit"] for r in items),
                mae_reject=sum(r["mae"]>1.5 for r in items),
                mae_actual=sum(r["actual_mae"]>1.5 for r in items),
                signal_match=sum(abs(r["delta"]) == r["signal"] for r in items))


def causal_checks(cases, mode):
    """Compare the same direction with A. A change can precede the choice or appear at choice."""
    counts = Counter()
    for c in cases:
        for order in "FR":
            a, b = (c["arms"][m+order+"L"] for m in ("A",mode))
            same = a["calls"][5]["attempts"][0]["prompt_sha"] == b["calls"][5]["attempts"][0]["prompt_sha"]
            changed = a["chosen"] != b["chosen"]
            counts["shared_hypothesis"] += a["revision"] == b["revision"]
            counts["same_rank_prompt"] += same
            counts["different_choice"] += changed
            counts["changed_at_same_prompt"] += same and changed
    return dict(counts)


def targets(cases):
    """Does the selected factor even occur among the two possible additions?"""
    factors = {"元素总量":"loading","同层共掺":"overlap","邻层交互":"interface","径向分布":"radial"}
    from experiments.ranking.policy import extra
    return [c["id"]+o for c in cases for o in "FR"
            if factors[c["arms"]["H"+o+"L"]["calls"][2]["action"]["factor"]]
            in {extra(m) for m in c["menu"]}]


def diagnose(data):
    _, all_paths, all_items = tables(data)
    for errors in (True,False):
        cases = [c for c in data["cases"] if (c["truth"] != "全对") == errors]
        paths = [r for r in all_paths if r["was_error"] == errors]
        forecasts = [r for r in all_items if r["was_error"] == errors]
        print("Errors" if errors else "Controls")
        print("Hypothesis names an available new feature",targets(cases))
        for mode in MODES:
            items = [r for r in forecasts if r["mode"] == mode]
            stats = template_counts(items)
            print(mode,stats)
            observed = [fmean(r["correct"] for r in items if r["passed"]==p) for p in (1,0)]
            print("  balanced accuracy",round(fmean(observed),4),"hypothesis & rank vs A",causal_checks(cases,mode))
            p = shortlist(paths,mode,"P")
            l = shortlist(paths,mode,"L")
            no_tie = [r for r in p if r["rankable"]]
            ranks = tie_sensitivity(cases,mode)
            print("  P non-ties and best hits",len(no_tie),sum(r["best_chosen"] for r in no_tie),
                  "P tie-priority sensitivity (predefined, then remaining permutations)",
                  [(r["passed"],r["unique"],r["best"]) for r in ranks])
            for selector in "LP":
                rows = l if selector=="L" else p
                print(" ",selector, "unique hits", [r["case_id"]+r["order"] for r in rows if r["unique_hit"]==1],
                      "best among both-pass",sum(r["best_chosen"] for r in rows if r["passable"]==2),
                      "matches residual",sum(r["choice"]==z["choice"] for r,z in
                                             zip(rows,shortlist(paths,mode,"S"),strict=True)))
                if mode != "A":
                    diff = sensitivity(paths,mode+selector,"A"+selector)
                    print("   paired vs A wins/losses",
                          *([r["id"] for r in diff if sign*r["best_chosen"]>0] for sign in (1,-1)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial",type=Path,default=HERE/"evidence"/"trial.json")
    diagnose(json.loads(cli.parse_args().trial.read_text(encoding="utf8")))
