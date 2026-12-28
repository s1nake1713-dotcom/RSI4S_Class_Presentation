"""Match forecasts by feature identity, factor selection out, and account for shared calls."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

from experiments.correction.report import mean, pack, score
from experiments.forecast.report import add_fields, cost, render, require
from .policy import ARMS, HERE

MODES = "JI"
ORDERS = "FR"
SELECTORS = "LPS"
METRICS = ("second", "passed", "lower_mse", "best_chosen", "choice_mse", "final_mse")
COSTS = ("calls", "requests", "retries", "tokens")


def check_prefix(case, prefix):
    """The three selectors branch from the same registered pair and recommendation."""
    shared = case["arms"][prefix+"L"]
    expected = case["menu"][::1 if prefix[1] == "F" else -1]
    require(shared["menu"] == expected and len(set(expected)) == 2 and
            set(shared["final"]) == set(expected), "different candidate panel")
    require(shared["proposal"] == shared["chosen"] in expected, "changed LLM choice")
    for selector in "PS":
        branch = case["arms"][prefix+selector]
        require(shared["calls"][:6] == branch["calls"][:6] and all(
            shared[k] == branch[k] for k in ("menu", "final", "proposal", "revision")),
            "unpaired ranking intervention")
    return shared


def forecast_row(case, keys, prefix, model):
    """One row per registration, including unchosen candidates after scoring."""
    mode, order = prefix
    p = case["arms"][prefix+"L"]
    reverse = case["arms"][mode+("R" if order == "F" else "F")+"L"]
    pred, swap = p["final"][model], reverse["final"][model]
    stats = case["checks"][model]
    ev = stats["evidence"]
    feature, = set(model.split("+")) - {"overlap"}
    passed, predicted = int(not stats["failures"]), int(not pred["failures"])
    row = dict(**keys, arm=prefix, mode=mode, order=order, model=model,
               position=p["menu"].index(model)+1, feature=feature,
               signal=case["summary"]["overlap"]["signals"][feature],
               validation_mse=case["summary"][model]["mse"],
               predicted_pass=predicted, passed=passed, correct=int(passed == predicted),
               predicted_failures="|".join(pred["failures"]), failures="|".join(stats["failures"]),
               same_gate=int(predicted == int(not swap["failures"])),
               same_failures=int(set(pred["failures"]) == set(swap["failures"])),
               same_numbers=int(all(pred[k] == swap[k] for k in ("delta", "sd", "mae", "groups"))),
               refit=int(pred["refit"]), actual_refit=int(case["summary"][model]["fit"]["pass"]))
    for k, value in (("delta", -ev["mean"]), ("sd", ev["sd"]), ("mae", ev["mae100_increase"])):
        require(isfinite(pred[k]) and isfinite(value), "non-finite measurement")
        row[k] = pred[k]
        row["actual_"+k] = value
        row["abs_"+k] = abs(pred[k]-value)
        row["reversal_"+k] = abs(pred[k]-swap[k])
    for group in "1234":
        g, actual = pred["groups"][group], ev["groups"][group]
        add_fields(row, "region_"+group, dict(
            delta_pct=g["delta_pct"], actual_pct=100*actual["drift"],
            worse=g["worse"], actual_worse=actual["worse"],
            reversal_pct=abs(g["delta_pct"]-swap["groups"][group]["delta_pct"])))
    for selector in SELECTORS:
        row["chosen_"+selector] = int(case["arms"][prefix+selector]["chosen"] == model)
    return row


def path_row(case, keys, arm, items):
    mode, order, selector = arm
    path = case["arms"][arm]
    menu, calls = path["menu"], path["calls"]
    chosen, final = path["chosen"], path["artifact"]
    require(len(calls) == 7 and path["logical_fits"] == 110, "wrong budget")
    require(chosen in menu, "out-of-menu choice")
    i = menu.index(chosen)
    x, y = items[i], items[1-i]
    passable = x["passed"]+y["passed"]
    anchor = case["fixed"] if case["stage"] == "T01" else case["model"]
    allowed = {m for m in (anchor, chosen) if not case["checks"][m]["failures"]} or {"overlap"}
    require(allowed == set(path["eligible"]) and final in allowed, "illegal artifact")
    # A fixed feature tie-break can look stable even when neither number distinguishes the pair.
    basis = ("gate" if x["predicted_pass"] != y["predicted_pass"] else
             "delta" if x["delta"] != y["delta"] else "tie")
    row = dict(**keys, arm=arm, mode=mode, order=order, selector=selector,
               menu="|".join(menu), anchor=anchor, passable=passable,
               revision=path["revision"], proposal=path["proposal"], choice=chosen,
               agrees_llm=int(chosen == path["proposal"]), position=i+1, second=i,
               predicted_pass=x["predicted_pass"], predicted_delta=x["delta"],
               predicted_passable=x["predicted_pass"]+y["predicted_pass"],
               forecast_basis=basis, residual_tie=int(x["signal"] == y["signal"]),
               forecast_correct=x["correct"]+y["correct"],
               passed=x["passed"], unique_hit=x["passed"] if passable == 1 else "",
               lower_mse=int(x["validation_mse"] < y["validation_mse"]),
               best_chosen=int((-x["passed"], x["validation_mse"]) <=
                               (-y["passed"], y["validation_mse"])),
               choice_mse=x["validation_mse"], eligible="|".join(path["eligible"]),
               final=final, promoted=int(chosen == final),
               final_validation_mse=case["summary"][final]["mse"],
               final_mse=case["scores"][final]["mse"], logical_fits=path["logical_fits"],
               **cost(calls))
    # L carries the shared calls only for summing actual cost across the whole run.
    add_fields(row, "physical", cost(calls if selector == "L" else calls[6:]))
    return row


def paired_row(case, keys, paths, forecasts):
    rows = {r["arm"]:r for r in paths}
    row = dict(**keys, split=case["split"], sources="|".join(case["sources"]),
               original=pack(case["pred"]), failures="|".join(case["actual"]),
               menu="|".join(case["menu"]), passable=paths[0]["passable"])
    for arm, r in rows.items():
        add_fields(row, arm, {k:r[k] for k in ("choice","position","final")})
    for mode in MODES:
        items = [r for r in forecasts if r["mode"] == mode]
        # Each feature's reversal comparison occurs once, in the forward rows.
        forward = [r for r in items if r["order"] == "F"]
        add_fields(row, mode, dict(
            same_gate=sum(r["same_gate"] for r in forward),
            same_numbers=sum(r["same_numbers"] for r in forward),
            reversal_delta=fmean(r["reversal_delta"] for r in forward),
            abs_delta=fmean(r["abs_delta"] for r in items),
            gate_hits=sum(r["correct"] for r in items)))
        for selector in SELECTORS:
            f, r = (rows[mode+o+selector] for o in ORDERS)
            add_fields(row, mode+selector, dict(
                same_choice=int(f["choice"] == r["choice"]),
                same_final=int(f["final"] == r["final"]),
                both_best=f["best_chosen"]*r["best_chosen"],
                both_passed=f["passed"]*r["passed"],
                **{k:(f[k]+r[k])/2 for k in METRICS}))
    return row


def tables(data):
    cases = sorted(data["cases"], key=lambda c:c["id"])
    require([c["id"] for c in cases] == [f"E{i:02}" for i in range(1,16)] and
            not data.get("failures"), "incomplete records")
    paired, paths, forecasts = [], [], []
    for c in cases:
        require(set(c["arms"]) == set(ARMS), "missing path")
        keys = dict(case_id=c["id"], seed=c["seed"], stage=c["stage"], source_model=c["model"],
                    true_site=c["truth"], was_error=int(c["truth"] != "全对"))
        rows, registrations = [], []
        for mode in MODES:
            for order in ORDERS:
                prefix = mode+order
                common = check_prefix(c, prefix)
                items = [forecast_row(c, keys, prefix, m) for m in common["menu"]]
                registrations.extend(items)
                rows.extend(path_row(c, keys, prefix+s, items) for s in SELECTORS)
        paired.append(paired_row(c, keys, rows, registrations))
        paths.extend(rows)
        forecasts.extend(registrations)
    require(sum(c["was_error"] for c in paired) == 9, "different source cohort")
    return paired, paths, forecasts


def contrast(cases, a, b, metric):
    values = [r[a+"_"+metric]-r[b+"_"+metric] for r in cases]
    direction = (sum(v > 0 for v in values), values.count(0), sum(v < 0 for v in values))
    return f"{fmean(values):+.4f} ({'/'.join(map(str, direction))})"


def summarize_group(paired, paths, forecasts, errors):
    cases, paths, forecasts = ([r for r in group if r["was_error"] == errors]
                               for group in (paired, paths, forecasts))
    print("Errors" if errors else "Controls", len(cases), "unique-pass records",
          [r["case_id"] for r in cases if r["passable"] == 1])
    for mode in MODES:
        items = [r for r in forecasts if r["mode"] == mode]
        forward = [r for r in items if r["order"] == "F"]
        print(mode, "stable gate/numbers, mean |delta F-R|, mean |delta error|, gate hits, predicted pass by slot",
              score(forward,"same_gate"), score(forward,"same_numbers"), mean(forward,"reversal_delta"),
              mean(items,"abs_delta"), score(items,"correct"),
              *(score([r for r in items if r["position"] == i],"predicted_pass") for i in (1,2)))
        print("  actual pass, correct among pass, correct among reject", score(items,"passed"),
              *(score([r for r in items if r["passed"] == p],"correct") for p in (1,0)))
        ranking = [r for r in paths if r["mode"] == mode and r["selector"] == "P"]
        print("  P best by decisive field (gate, delta, feature tie-break)",
              *(score([r for r in ranking if r["forecast_basis"] == k],"best_chosen")
                for k in ("gate","delta","tie")))
    print("same choice / both best / second / passed / unique hit / lower / best / validation / holdout")
    for mode in MODES:
        for s in SELECTORS:
            rows = [r for r in paths if r["mode"] == mode and r["selector"] == s]
            label = mode+s
            print(label, score(cases,label+"_same_choice"), score(cases,label+"_both_best"),
                  *(score(rows,k) for k in ("second","passed","unique_hit","lower_mse","best_chosen")),
                  mean(rows,"choice_mse"), mean(rows,"final_mse"),
                  "F,R best", *(score([r for r in rows if r["order"] == o],"best_chosen") for o in ORDERS))
    print("Mean paired difference (+/=/− records): stable choice, pass, best, validation, holdout")
    for a, b in (("IL","JL"),("IP","JP"),("IS","JS"),("JP","JL"),("IP","IL"),
                 ("JL","JS"),("IL","IS"),("JP","JS"),("IP","IS")):
        print(a+"-"+b, *(contrast(cases,a,b,k) for k in
                         ("same_choice","passed","best_chosen","choice_mse","final_mse")))


def summary(paired, paths, forecasts):
    print("MSE x 1000. Each record has equal weight with two paired orders.")
    for errors in (1,0):
        summarize_group(paired, paths, forecasts, errors)
    print("Equivalent fits", sum(r["logical_fits"] for r in paths))
    print("Online cost", *COSTS)
    for arm in ARMS:
        print(arm, *(sum(r[k] for r in paths if r["arm"] == arm) for k in COSTS))
    print("Path equivalent", *(sum(r[k] for r in paths) for k in COSTS))
    print("Physical", *(sum(r["physical_"+k] for r in paths) for k in COSTS))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in zip(("paired","paths","forecasts"), output, strict=True):
        target = args.out/(name+".csv")
        raw = render(rows).encode("utf8")
        if args.check:
            require(target.read_bytes() == raw, f"stale table {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    summary(*output)


if __name__ == "__main__":
    main()
