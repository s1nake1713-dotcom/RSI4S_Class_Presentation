"""Post-freeze diagnostics. Do not count a reused forecast once per ranker."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from statistics import fmean

from .policy import HERE, ORDER, extra
from .report import tables


def by_slot(forecasts, position=2):
    """Always choose one slot, using the two orientations of each J pair exactly once."""
    selected = [r for r in forecasts if r["mode"] == "J" and r["position"] == position]
    others = {(r["case_id"],r["order"]):r for r in forecasts
              if r["mode"] == "J" and r["position"] != position}
    passed = unique = best = lower = 0
    for r in selected:
        alt = others[r["case_id"],r["order"]]
        passed += r["passed"]
        unique += r["passed"] and not alt["passed"]
        lower += r["validation_mse"] < alt["validation_mse"]
        best += (-r["passed"],r["validation_mse"]) <= (-alt["passed"],alt["validation_mse"])
    return dict(n=len(selected),passed=passed,unique=unique,lower=lower,best=best,
                mse=fmean(r["validation_mse"] for r in selected))


def distinguish(data, mode, errors):
    """Same numbers on reversal is different from giving both features identical predictions."""
    equal, same_delta, reverse, size = 0, 0, 0, 0
    predictions = Counter()
    for c in data["cases"]:
        if (c["truth"] != "全对") != errors:
            continue
        for order in "FR":
            p = c["arms"][mode+order+"L"]
            a,b = (p["final"][k] for k in p["menu"])
            size += 1
            equal += a==b
            same_delta += a["delta"]==b["delta"]
            predictions[tuple(int(not item["failures"]) for item in (a,b))] += 1
        f,r = [c["arms"][mode+o+"L"] for o in "FR"]
        reverse += all(f["final"][x]==r["final"][y] for x,y in zip(f["menu"],r["menu"],strict=True))
    return dict(pairs=size, identical=equal, equal_delta=same_delta, stable_slots=reverse, patterns=dict(predictions))


def sensitivity(paths, a, b):
    """Signed per-record shifts. Two inversions are not two independent cases."""
    def index(policy):
        return {(x["case_id"],x["order"]):x for x in paths if x["mode"]+x["selector"]==policy}
    x,y = index(a),index(b)
    if x.keys() != y.keys():
        raise ValueError("Unmatched choices")
    out = []
    for cid in sorted({key[0] for key in x}):
        keys = [(cid,o) for o in "FR"]
        out.append(dict(id=cid,switched=sum(x[k]["choice"]!=y[k]["choice"] for k in keys),
                        **{metric:fmean(x[k][metric]-y[k][metric] for k in keys)
                           for metric in ("passed","best_chosen","choice_mse","final_mse")}))
    return out


def matches_archive(case, forecast):
    """Check the 11 numeric fields against the displayed, six-place historical card."""
    ev = case["checks"][case["model"]]["evidence"]
    return (forecast["delta"] == round(-ev["mean"],6)
            and forecast["sd"] == round(ev["sd"],6)
            and forecast["mae"] == round(ev["mae100_increase"],6)
            and all(g["delta_pct"] == round(ev["groups"][k]["drift"]*100,6)
                    and g["worse"] == ev["groups"][k]["worse"]
                    for k,g in forecast["groups"].items()))


def tie_sensitivity(cases, mode):
    """Change only the P tie priority after freeze. Never infer an alternative F decision."""
    rows = []
    for priority in permutations(ORDER):
        counts = Counter()
        for c in cases:
            for order in "FR":
                p = c["arms"][mode+order+"P"]
                def rank(m):
                    f = p["final"][m]
                    return bool(f["failures"]), f["delta"], priority.index(extra(m))
                def measured(m):
                    return bool(c["checks"][m]["failures"]), c["summary"][m]["mse"]
                chosen = min(p["menu"],key=rank)
                if priority == ORDER and chosen != p["chosen"]:
                    raise ValueError("Pre-registered order does not match")
                passed = not measured(chosen)[0]
                only = sum(not measured(m)[0] for m in p["menu"]) == 1
                counts["passed"] += passed
                counts["best"] += measured(chosen) == min(map(measured,p["menu"]))
                counts["unique"] += passed and only
                counts["tie"] += len({rank(m)[:2] for m in p["menu"]}) == 1
        rows.append(dict(priority=priority,**counts))
    return rows


def diagnose(data):
    _, all_paths, all_forecasts = tables(data)
    for errors in [True,False]:
        paths = [r for r in all_paths if r["was_error"]==errors]
        forecasts = [r for r in all_forecasts if r["was_error"]==errors]
        print("Errors" if errors else "Controls", "fixed position", by_slot(forecasts))
        for mode in "JI":
            cases = [c for c in data["cases"] if (c["truth"] != "全对")==errors]
            predictions = [(c,f) for c in cases for o in "FR"
                           for f in c["arms"][mode+o+"L"]["final"].values()]
            print(mode, distinguish(data,mode,errors))
            print("  archive 11-number matches / predicted refit / total",
                  sum(matches_archive(c,f) for c,f in predictions),
                  sum(f["refit"] for c,f in predictions),len(predictions))
            print("  post-hoc P priority/ties/passed/unique/best", *[
                ("".join(x[0] for x in r["priority"]),r["tie"],r["passed"],r["unique"],r["best"])
                for r in tie_sensitivity(cases,mode)])
            rows = [r for r in forecasts if r["mode"]==mode]
            recall = [fmean(r["correct"] for r in rows if r["passed"]==p) for p in (1,0)]
            print("  pass / reject / balanced accuracy", *recall, fmean(recall),
                  "predicted reasons", dict(Counter(r["predicted_failures"] for r in rows)))
            for rank in "LPS":
                subset = [r for r in paths if r["mode"]+r["selector"]==mode+rank]
                print(mode+rank, "one eligible (hits)", [r["case_id"]+r["order"] for r in subset
                                                        if r["unique_hit"]==1],
                      "best when both eligible", sum(r["best_chosen"] for r in subset if r["passable"]==2),
                      "P tie positions" if rank=="P" else "",
                      [r["case_id"]+r["order"] for r in subset if r["forecast_basis"]=="tie"] if rank=="P" else "")
        for a,b in (("IL","JL"),("IP","JP"),("IP","IL"),("IP","IS"),("JP","JL")):
            diff = sensitivity(paths,a,b)
            print(a+"-"+b, "switched",sum(r["switched"] for r in diff), "of",2*len(diff),
                  "best wins/losses", *([r["id"] for r in diff if sign*r["best_chosen"]>0] for sign in [1,-1]))
    for mode in "JI":
        rows = [r for r in all_paths if r["mode"]==mode]
        print(mode, "physical requests and tokens", sum(r["physical_requests"] for r in rows),
              sum(r["physical_tokens"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",type=Path,default=HERE/"evidence"/"trial.json")
    diagnose(json.loads(parser.parse_args().trial.read_text(encoding="utf8")))
