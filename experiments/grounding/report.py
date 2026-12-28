"""Compare evidence requirements within order, then average both orders per case."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from experiments.correction.report import STAGES, forecast_rows, mean, pack, score, subset
from experiments.forecast.report import add_fields, cost, render, require
from .policy import ARMS, HERE, citation_matches, citation_targets, citations_ok, restated

ORDERS = ("F", "R")
METRICS = ("revised_correct", "final_correct", "passed", "lower_mse", "best_chosen",
           "choice_mse", "final_mse")
BUDGET = ("logical_fits", "calls", "requests", "retries", "tokens")
LOADING = "loading+overlap"


def citation_scores(case, p):
    """Score explicit fields against measurements. No semantic judgement of free text."""
    actual = p["citations"]
    targets = citation_targets(case)
    missed = [k for k, v in targets.items() if not citation_matches(k, actual.get(k), v)] if actual else []
    scores = dict(citations=pack(actual), citations_ok=int(citations_ok(case, p)) if actual else "",
                  citation_targets=pack(targets), citation_errors="|".join(missed))
    for name, suffixes in (("measurements", ("_value", "_worse")), ("thresholds", ("_threshold", "_min"))):
        scores[name+"_ok"] = int(not any(k.endswith(suffixes) for k in missed)) if actual else ""
    return scores


def path_row(case, arm, keys, forecasts):
    p = case["arms"][arm]
    menu, calls = p["menu"], p["calls"]
    initial, chosen, final = p["initial"], p["chosen"], p["artifact"]
    require(len(calls) == 7 and p["logical_fits"] == 110, "wrong budget")
    require(len(menu) == len(set(menu)) == 2 and initial in menu and chosen in menu, "invalid choice")
    require(p["ruling"] == case["truth"], "missing adjudication")
    require(bool(p["citations"]) == arm.endswith("1"), "wrong citation condition")
    val = {m: v["mse"] for m, v in case["summary"].items()}
    outer = {m: v["mse"] for m, v in case["scores"].items()}
    require(set(val) == set(outer) and all(math.isfinite(v) and v >= 0 for v in (*val.values(), *outer.values())),
            "invalid scores")

    def passes(model):
        return int(not case["checks"][model]["failures"])

    def rank(model):
        return (-passes(model), val[model])

    anchor = case["fixed"] if case["stage"] == "T01" else case["model"]
    allowed = {m for m in [anchor, chosen] if passes(m)} or {"overlap"}
    require(set(p["eligible"]) == allowed and final in allowed, "invalid final model")
    best = min(map(rank, menu))
    after = int(restated(case, p))
    row = dict(**keys, arm=arm, order=arm[0], evidence=int(arm[1]), menu="|".join(menu),
               passable=sum(map(passes, menu)), anchor=anchor,
               raw_site=p["raw_site"], raw_site_correct=int(p["raw_site"] == case["truth"]),
               effective_site=p["ruling"], override=int(p["raw_site"] != p["ruling"]),
               **citation_scores(case, p),
               corrected=pack(p["corrected"]), corrected_gate=p["corrected_gate"],
               conditions_ok=int(p["corrected"] == {
                   k: "仍在" if k in case["actual"] else "消失" for k in case["pred"]["conditions"]}),
               corrected_gate_ok=int(p["corrected_gate"] == ("拒绝" if case["actual"] else "通过")),
               revised_correct=after, recovered=after if keys["was_error"] else "",
               harmed=1-after if not keys["was_error"] else "", revision=p["revision"])
    for stage in STAGES:
        row[stage+"_correct"] = sum(r[stage+"_correct"] for r in forecasts)
        row[stage+"_conflicts"] = sum(r[stage+"_conflict"] for r in forecasts)
    for key in ("repaired", "gate_fixed", "gate_broken"):
        row[key] = sum(r[key] for r in forecasts)
    require(not row["final_conflicts"], "inconsistent registered forecast")
    for prefix, name in (("initial_", initial), ("", chosen)):
        i = menu.index(name)
        row.update({prefix+"choice": name, prefix+"position": i+1,
                    prefix+"second": i, prefix+"loading": int(name == LOADING) if LOADING in menu else "",
                    prefix+"passed": passes(name), prefix+"lower_mse": int(val[name] < val[menu[1-i]])})
    row.update(changed=int(initial != chosen), initial_mse=val[initial], choice_mse=val[chosen],
               initial_best=int(rank(initial) == best), best_chosen=int(rank(chosen) == best),
               choice_pass_delta=passes(chosen)-passes(initial), choice_mse_delta=val[chosen]-val[initial],
               eligible="|".join(p["eligible"]), final=final, promoted=int(final == chosen),
               final_validation_mse=val[final], final_mse=outer[final], base_mse=outer["base"],
               fixed_mse=outer[LOADING], logical_fits=p["logical_fits"], **cost(calls))
    # This exploratory conjunction does not credit a program-supplied ruling or mere copying.
    row["chain"] = int(after and row["final_correct"] > row["prior_correct"]
                       and row["best_chosen"] > row["initial_best"])
    return row


def paired_row(case, keys, paths):
    rows = {r["arm"]: r for r in paths}
    row = dict(**keys, split=case["split"], sources="|".join(case["sources"]),
               original=pack(case["pred"]), failures="|".join(case["actual"]),
               menu="|".join(case["menu"]), passable=paths[0]["passable"])
    for arm, r in rows.items():
        add_fields(row, arm, {k: r[k] for k in ("initial_choice", "choice", "position",
                                               "final", "citations_ok", *METRICS)})
    for order in ORDERS:
        a, b = order+"1", order+"0"
        x, y = rows[a], rows[b]
        calls = [case["arms"][k]["calls"][:2] for k in (a, b)]
        prefix = order+"_vs"
        add_fields(row, prefix, dict(
            same_prompts=int(all(i["attempts"][0]["prompt_sha"] == j["attempts"][0]["prompt_sha"]
                                 for i, j in zip(*calls, strict=True))),
            same_actions=int(all(i["action"] == j["action"] for i, j in zip(*calls, strict=True))),
            changed=int(x["choice"] != y["choice"]), final_changed=int(x["final"] != y["final"])))
        add_fields(row, prefix, {"delta_"+k: x[k]-y[k] for k in METRICS})
    for condition in ("0", "1"):
        f, r = (rows[order+condition] for order in ORDERS)
        prefix = "E"+condition
        add_fields(row, prefix, dict(
            same_initial=int(f["initial_choice"] == r["initial_choice"]),
            same_choice=int(f["choice"] == r["choice"]),
            same_final=int(f["final"] == r["final"]),
            both_best=f["best_chosen"]*r["best_chosen"],
            both_lower=f["lower_mse"]*r["lower_mse"]))
        add_fields(row, prefix, {k: (f[k]+r[k])/2 for k in METRICS})
    # Two orientations of one case get a single weight, including cancellations.
    for k in METRICS:
        row["delta_"+k] = (row["F_vs_delta_"+k]+row["R_vs_delta_"+k])/2
    return row


def tables(data):
    cases = sorted(data["cases"], key=lambda c: c["id"])
    require([c["id"] for c in cases] == [f"E{i:02}" for i in range(1, 16)]
            and not data.get("failures"), "incomplete panel")
    paired, paths, forecasts = [], [], []
    for case in cases:
        require(set(case["arms"]) == set(ARMS), "missing path")
        keys = dict(case_id=case["id"], seed=case["seed"], stage=case["stage"],
                    source_model=case["model"], true_site=case["truth"],
                    was_error=int(case["truth"] != "全对"))
        rows = []
        for arm in ARMS:
            menu = case["arms"][arm]["menu"]
            expected = case["menu"] if arm[0] == "F" else case["menu"][::-1]
            require(menu == expected, "wrong display order")
            # Use the same forecast scoring as the source experiment, in actual display order.
            items = list(forecast_rows(dict(case, menu=menu), arm, keys))
            for item, other in zip(items, reversed(items), strict=True):
                item.update(passed=int(not item["failures"]),
                            lower_mse=int(item["validation_mse"] < other["validation_mse"]),
                            best=int((bool(item["failures"]), item["validation_mse"])
                                     <= (bool(other["failures"]), other["validation_mse"])))
            rows.append(path_row(case, arm, keys, items))
            forecasts.extend(items)
        paired.append(paired_row(case, keys, rows))
        paths.extend(rows)
    require(sum(r["was_error"] for r in paired) == 9, "source error panel changed")
    return paired, paths, forecasts


def direction(values):
    return "/".join(map(str, (sum(v > 0 for v in values), values.count(0), sum(v < 0 for v in values))))


def outcomes(label, rows, items):
    print(label, "measurements/thresholds/both", *(score(rows, k+"_ok") for k in
          ("measurements", "thresholds", "citations")),
          "restated conditions/gate/both", *(score(rows, k) for k in
          ("conditions_ok", "corrected_gate_ok", "revised_correct")),
          "gate hits prior/draft/final", *(score(items, s+"_correct") for s in STAGES),
          "chain", score(rows, "chain"))
    for prefix, mse, best in (("initial_", "initial_mse", "initial_best"), ("", "choice_mse", "best_chosen")):
        print(" ", "initial" if prefix else "chosen", "second/loading if offered/pass/lower/best/mean validation",
              *(score(rows, prefix+k) for k in ("second", "loading", "passed", "lower_mse")),
              score(rows, best), mean(rows, mse))
    print("  final holdout", mean(rows, "final_mse"))


def summarize_group(paired, paths, forecasts, was_error):
    cases, paths, forecasts = ([r for r in group if r["was_error"] == was_error]
                               for group in (paired, paths, forecasts))
    print("Historical errors" if was_error else "Correct controls", len(cases),
          "cases with 0/1/2 passing options", *(sum(r["passable"] == n for r in cases) for n in (0, 1, 2)))
    for arm in ARMS:
        outcomes(arm, subset(paths, arm), subset(forecasts, arm))
    for e in (0, 1):
        rows = [r for r in paths if r["evidence"] == e]
        items = [r for r in forecasts if int(r["arm"][1]) == e]
        prefix = f"E{e}_"
        outcomes("E"+str(e)+" both orders", rows, items)
        print("  same initial/choice/final, both best/lower",
              *(score(cases, prefix+k) for k in ("same_initial", "same_choice", "same_final", "both_best", "both_lower")))
    # A constant displayed slot selects each feature exactly once per case.
    slot = [r for r in forecasts if r["position"] == 2 and r["arm"][1] == "0"]
    print("Either fixed slot, both orders. Pass/lower/best/validation",
          *(score(slot, k) for k in ("passed", "lower_mse", "best")), mean(slot, "validation_mse"))
    for order in ORDERS:
        prefix = order+"_vs_"
        print(order, "paired prompts/actions", score(cases, prefix+"same_prompts"), score(cases, prefix+"same_actions"),
              "changed choice", [r["case_id"] for r in cases if r[prefix+"changed"]],
              "changed final", [r["case_id"] for r in cases if r[prefix+"final_changed"]])
    print("Evidence minus ordinary, positive/equal/negative by order, then by case with mean effect.")
    for k in METRICS:
        print(" ", k, *(direction([r[p+"delta_"+k] for r in cases]) for p in ("F_vs_", "R_vs_", "")),
              mean(cases, "delta_"+k))


def summary(paired, paths, forecasts):
    print("Validation and holdout in MSE x 1000, lower is better.")
    for was_error in (1, 0):
        summarize_group(paired, paths, forecasts, was_error)
    print("Online budget", *BUDGET)
    for arm in ARMS:
        print(arm, *(sum(r[k] for r in subset(paths, arm)) for k in BUDGET))
    print("total", *(sum(r[k] for r in paths) for k in BUDGET))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    paired, paths, forecasts = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("paths", paths), ("forecasts", forecasts)):
        target = args.out/(name+".csv")
        content = render(rows).encode("utf8")
        if args.check:
            require(target.read_bytes() == content, f"stale table {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    summary(paired, paths, forecasts)


if __name__ == "__main__":
    main()
