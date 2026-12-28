"""Compare decision paths on a fixed error panel. Run only after terminal replay."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from experiments.forecast.report import add_fields, cost, fraction, render, require
from .policy import HERE, ARMS, conflicts, observed, restated


STAGES = ("prior", "draft", "final")
CONTRASTS = (("A1V0", "A0V0"), ("A1V1", "A0V1"),
             ("A0V1", "A0V0"), ("A1V1", "A1V0"), ("A1V1", "A0V0"))


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def subset(rows, arm, errors=None):
    return [r for r in rows if r["arm"] == arm and (errors is None or r["was_error"] == errors)]


def score(rows, key):
    values = [r[key] for r in rows if r[key] != ""]
    return fraction(sum(values), len(values))


def mean(rows, key):
    values = [r[key] for r in rows if r[key] != ""]
    return f"{fmean(values):.6f}" if values else "n/a"


def forecast_rows(case, arm, keys):
    """The unseen option is scored after freezing and never becomes an executed trial."""
    path, focus = case["arms"][arm], case["focus"]
    for stage in STAGES:
        require(set(path[stage]) == set(case["menu"]), "incomplete forecast")
    for i, model in enumerate(case["menu"], 1):
        check = case["checks"][model]
        actual = observed(focus, check)
        row = dict(**keys, arm=arm, position=i, model=model, focus=focus,
                   units="MSE x 1000" if focus == "gain" else "percentage points",
                   initial=int(path["initial"] == model), chosen=int(path["chosen"] == model),
                   validation_mse=case["summary"][model]["mse"],
                   failures="|".join(check["failures"]))
        add_fields(row, "actual", actual)
        for stage in STAGES:
            f = path[stage][model]
            require(math.isfinite(f["delta"]) and type(f["worse"]) is int
                    and 0 <= f["worse"] <= 7 and f["gate"] in ("通过", "拒绝"),
                    "invalid numeric forecast")
            bad = conflicts(focus, f)
            add_fields(row, stage, dict(**f, conflict=int(bool(bad)), reasons="|".join(bad),
                                       correct=int(f["gate"] == actual["gate"]),
                                       abs_delta=abs(f["delta"]-actual["delta"]),
                                       abs_worse=abs(f["worse"]-actual["worse"])))
        row.update(repaired=int(row["draft_conflict"] and not row["final_conflict"]),
                   induced=int(row["final_conflict"] and not row["draft_conflict"]),
                   forecast_changed=int(path["draft"][model] != path["final"][model]),
                   gate_fixed=int(row["final_correct"] and not row["prior_correct"]),
                   gate_broken=int(row["prior_correct"] and not row["final_correct"]))
        yield row


def path_row(case, arm, keys, forecasts):
    path, calls = case["arms"][arm], case["arms"][arm]["calls"]
    require(len(calls) == 7 and path["logical_fits"] == 110, "wrong budget")
    checks = case["checks"]
    initial, chosen, final = path["initial"], path["chosen"], path["artifact"]
    menu = case["menu"]
    require(len(menu) == 2 and len(set(menu)) == 2 and initial in menu and chosen in menu,
            "invalid choice")
    anchor = case["fixed"] if case["stage"] == "T01" else case["model"]
    require(len({"base", "overlap", case["fixed"], case["model"], chosen}) == 5,
            "repeated configuration")
    allowed = {m for m in [anchor, chosen] if not checks[m]["failures"]} or {"overlap"}
    require(set(path["eligible"]) == allowed and final in allowed, "invalid final selection")
    train = {m: record["mse"] for m, record in case["summary"].items()}
    test = {m: record["mse"] for m, record in case["scores"].items()}
    require(set(train) == set(test) and all(math.isfinite(x) and x >= 0 for x in (*train.values(), *test.values())),
            "invalid MSE table")

    def accepted(model):
        return int(not checks[model]["failures"])

    def lower(model):
        other, = (m for m in menu if m != model)
        return int(train[model] < train[other])

    def rank(model):
        return (-accepted(model), train[model])

    after = int(restated(case, path))
    right = int(path["raw_site"] == case["truth"])
    expected = case["truth"] if arm.endswith("V1") else path["raw_site"]
    require(path["ruling"] == expected, "wrong correction policy")
    row = dict(**keys, arm=arm, raw_site=path["raw_site"], raw_site_correct=right,
               effective_site=path["ruling"], override=int(path["ruling"] != path["raw_site"]),
               corrected=pack(path["corrected"]), corrected_gate=path["corrected_gate"],
               revised_correct=after, recovered=after if keys["was_error"] else "",
               harmed=1-after if not keys["was_error"] else "", revision=path["revision"])
    for stage in STAGES:
        row[stage+"_correct"] = sum(f[stage+"_correct"] for f in forecasts)
        row[stage+"_conflicts"] = sum(f[stage+"_conflict"] for f in forecasts)
    for key in ("repaired", "induced", "forecast_changed", "gate_fixed", "gate_broken"):
        row[key] = sum(f[key] for f in forecasts)
    require(not arm.startswith("A1") or not row["final_conflicts"], "invalid enforced forecast")
    best = min(map(rank, menu))
    row.update(passable=sum(accepted(m) for m in menu), menu="|".join(menu), anchor=anchor, initial_choice=initial, choice=chosen,
               changed=int(initial != chosen), initial_passed=accepted(initial), passed=accepted(chosen),
               initial_lower_mse=lower(initial), lower_mse=lower(chosen),
               initial_mse=train[initial], choice_mse=train[chosen],
               choice_pass_delta=accepted(chosen)-accepted(initial),
               choice_mse_delta=train[chosen]-train[initial],
               initial_best=int(rank(initial) == best), best_chosen=int(rank(chosen) == best),
               eligible="|".join(path["eligible"]), final=final, promoted=int(chosen == final),
               final_validation_mse=train[final], final_mse=test[final],
               base_mse=test["base"], fixed_mse=test["loading+overlap"],
               logical_fits=path["logical_fits"], **cost(calls))
    return row


PAIR_FIELDS = (
    "raw_site", "raw_site_correct", "effective_site", "override", "revised_correct",
    "prior_correct", "draft_correct", "final_correct", "prior_conflicts", "draft_conflicts",
    "final_conflicts", "repaired", "induced", "gate_fixed", "gate_broken",
    "initial_choice", "choice", "changed", "initial_passed", "passed", "initial_lower_mse",
    "lower_mse", "initial_mse", "choice_mse", "choice_pass_delta", "choice_mse_delta",
    "best_chosen", "final", "promoted", "final_validation_mse", "final_mse",
    "logical_fits", "calls", "requests", "retries", "tokens")


def paired_row(case, keys, paths):
    arms = case["arms"]
    by_arm = {r["arm"]: r for r in paths}
    row = dict(**keys, split=case["split"], sources="|".join(case["sources"]),
               original=pack(case["pred"]), failures="|".join(case["actual"]),
               menu="|".join(case["menu"]), base_mse=paths[0]["base_mse"],
               fixed_mse=paths[0]["fixed_mse"])
    row["passable"] = paths[0]["passable"]
    for arm in ARMS:
        add_fields(row, arm, {key: by_arm[arm][key] for key in PAIR_FIELDS})
    for a, b in CONTRASTS:
        left, right = arms[a], arms[b]
        x, y = by_arm[a], by_arm[b]
        same_prior, same_initial = left["prior"] == right["prior"], left["initial"] == right["initial"]
        add_fields(row, a+"_vs_"+b, dict(
            same_prior=int(same_prior), same_initial=int(same_initial),
            matched=int(same_prior and same_initial), same_raw=int(left["raw_site"] == right["raw_site"]),
            same_draft=int(left["draft"] == right["draft"]),
            choice_changed=int(x["choice"] != y["choice"]), final_changed=int(x["final"] != y["final"]),
            delta_fact=x["revised_correct"]-y["revised_correct"],
            delta_pass=x["passed"]-y["passed"], delta_choice_mse=x["choice_mse"]-y["choice_mse"],
            delta_final_mse=x["final_mse"]-y["final_mse"]))
    add_fields(row, "physical", cost([c for a in ARMS for c in arms[a]["calls"]]))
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
            items = list(forecast_rows(case, arm, keys))
            rows.append(path_row(case, arm, keys, items))
            forecasts.extend(items)
        paired.append(paired_row(case, keys, rows))
        paths.extend(rows)
    require(sum(r["was_error"] for r in paired) == 9, "source error panel changed")
    return paired, paths, forecasts


def direction(values):
    """Number below, equal to and above zero."""
    return "/".join(map(str, (sum(v < 0 for v in values), values.count(0), sum(v > 0 for v in values))))


def compare(rows, a, b):
    prefix = a+"_vs_"+b+"_"
    matched = [r for r in rows if r[prefix+"matched"]]
    print(a+"-"+b, "same prior/initial/both/raw/draft",
          *(sum(r[prefix+key] for r in rows) for key in
            ("same_prior", "same_initial", "matched", "same_raw", "same_draft")))
    for label, records in (("all", rows), ("matched", matched)):
        if not records or label == "matched" and records == rows:
            continue
        print(" ", label, "choice/final changes",
              *(sum(r[prefix+name+"_changed"] for r in records) for name in ("choice", "final")),
              "fact/pass/choice MSE/final MSE (lower/equal/higher)",
              *(direction([r[prefix+"delta_"+name] for r in records])
                for name in ("fact", "pass", "choice_mse", "final_mse")),
              "mean delta choice MSE/final MSE",
              *(mean(records, prefix+"delta_"+key) for key in ("choice_mse", "final_mse")))
        print("  changed case IDs", [r["case_id"] for r in records if r[prefix+"choice_changed"]])


def summarize_group(paired, paths, forecasts, was_error):
    rows = [r for r in paired if r["was_error"] == was_error]
    print("Historical errors" if was_error else "Correct controls", len(rows),
          "fixed holdout", mean(rows, "fixed_mse"))
    print("Available passes 0/1/2", *(sum(r["passable"] == n for r in rows) for n in (0,1,2)))
    print("MSE x 1000, lower is better. Prior, draft and final are forecasts for the same two options.")
    for arm in ARMS:
        group = subset(paths, arm, was_error)
        items = subset(forecasts, arm, was_error)
        print(arm, "self-localization", score(group, "raw_site_correct"), "overrides", score(group, "override"),
              "restated", score(group, "revised_correct"), "harmed", score(group, "harmed"))
        print("  gate accuracy", *(score(items, s+"_correct") for s in STAGES),
              "fixed/broken", sum(r["gate_fixed"] for r in items), sum(r["gate_broken"] for r in items),
              "conflicts", *(score(items, s+"_conflict") for s in STAGES),
              "repaired", fraction(sum(r["repaired"] for r in items),
                                   sum(r["draft_conflict"] for r in items)))
        print("  changed", score(group, "changed"),
              "passed", score(group, "initial_passed"), "->", score(group, "passed"),
              "lower MSE", score(group, "initial_lower_mse"), "->", score(group, "lower_mse"),
              "mean choice MSE", mean(group, "initial_mse"), "->", mean(group, "choice_mse"),
              "final holdout", mean(group, "final_mse"))
        print("  initial->actual (lower/equal/higher) pass/MSE",
              direction([r["choice_pass_delta"] for r in group]), direction([r["choice_mse_delta"] for r in group]),
              "changed cases", [r["case_id"] for r in group if r["changed"]])
    for a, b in CONTRASTS:
        compare(rows, a, b)


def summary(paired, paths, forecasts):
    for was_error in (1, 0):
        summarize_group(paired, paths, forecasts, was_error)
    print("Overall, cases weighted equally. The unchosen option is checked after freezing.")
    for arm in ARMS:
        rows, items = subset(paths, arm), subset(forecasts, arm)
        print(arm, "restated", score(rows, "revised_correct"), "pass", score(rows, "passed"),
              "lower MSE", score(rows, "lower_mse"), "choice MSE", mean(rows, "choice_mse"),
              "final holdout", mean(rows, "final_mse"))
        for selected in (False, True):
            group = [r for r in items if r["chosen"] or not selected]
            print(" ", "selected only" if selected else "both options",
                  "gate", *(score(group, s+"_correct") for s in STAGES),
                  "conflicts", *(score(group, s+"_conflict") for s in STAGES))
            for unit in sorted({r["units"] for r in group}):
                numbers = [r for r in group if r["units"] == unit]
                print("   ", unit, len(numbers), "MAE delta/worse",
                      *(mean(numbers, s+"_abs_delta")+"/"+mean(numbers, s+"_abs_worse") for s in STAGES))
    fields = ("logical_fits", "calls", "requests", "retries", "tokens")
    print("Online budget", *fields)
    for arm in ARMS:
        print(arm, *(sum(row[key] for row in subset(paths, arm)) for key in fields))
    print("total", *(sum(row[key] for row in paths) for key in fields))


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
