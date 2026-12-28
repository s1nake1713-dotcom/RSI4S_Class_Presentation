"""Estimate archive matches, candidate discrimination and experiment selection separately."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from experiments.correction.report import mean, pack, score
from experiments.forecast.report import add_fields, fraction, render, require
from experiments.ranking import report as ranking
from experiments.ranking.diagnostic import matches_archive
from .policy import ARMS, HERE

MODES = "ADHN"
ORDERS = ranking.ORDERS
SELECTORS = ranking.SELECTORS
DISTINCT = ("distinct_numbers", "distinct_delta", "distinct_gate", "rankable")
MATCHES = ("matches_archive", "delta_reused", "archive_matches")


def forecast_row(case, keys, prefix, model):
    """Equality at historical display precision, even when this arm never saw those fields."""
    row = ranking.forecast_row(case, keys, prefix, model)
    pred = case["arms"][prefix+"L"]["final"][model]
    ev = case["checks"][case["model"]]["evidence"]
    archive = dict(delta=round(-ev["mean"], 6), sd=round(ev["sd"], 6),
                   mae=round(ev["mae100_increase"], 6))
    for k in "1234":
        g = ev["groups"][k]
        archive[f"region_{k}_delta_pct"] = round(100*g["drift"], 6)
        archive[f"region_{k}_worse"] = g["worse"]
    flags = {k:int(row[k] == v) for k, v in archive.items()}
    require(len(flags) == 11 and all(flags.values()) == matches_archive(case, pred),
            "Archive comparison disagrees with the previous study")
    add_fields(row, "archive", archive)
    add_fields(row, "match", flags)
    row.update(archive_matches=sum(flags.values()), matches_archive=int(all(flags.values())),
               delta_reused=flags["delta"])
    return row


def path_row(case, keys, arm, items):
    row = ranking.path_row(case, keys, arm, items)
    p = case["arms"][arm]
    a, b = (p["final"][m] for m in p["menu"])
    # Neither refit nor predicted acceptance counts as one of the eleven numerical fields.
    numeric = any(a[k] != b[k] for k in ("delta", "sd", "mae", "groups"))
    row.update(history=pack(p["history"]), distinct_numbers=int(numeric),
               distinct_delta=int(a["delta"] != b["delta"]),
               distinct_gate=int(bool(a["failures"]) != bool(b["failures"])),
               rankable=int(row["forecast_basis"] != "tie"))
    require(row["rankable"] == (row["distinct_delta"] or row["distinct_gate"]),
            "Inconsistent tie policy")
    return row


def paired_row(case, keys, paths, forecasts):
    """Keep both orders together, with four candidate registrations per exposure mode."""
    rows = {r["arm"]:r for r in paths}
    row = dict(**keys, split=case["split"], sources="|".join(case["sources"]),
               original=pack(case["pred"]), failures="|".join(case["actual"]),
               menu="|".join(case["menu"]), passable=paths[0]["passable"])
    for arm, r in rows.items():
        add_fields(row, arm, {k:r[k] for k in ("choice", "position", "final")})
    for mode in MODES:
        items = [r for r in forecasts if r["mode"] == mode]
        forward = [r for r in items if r["order"] == "F"]
        # These are properties of the pair before selection, so count each pair once.
        pairs = [rows[mode+o+"P"] for o in ORDERS]
        add_fields(row, mode, dict(
            same_gate=sum(r["same_gate"] for r in forward),
            same_numbers=sum(r["same_numbers"] for r in forward),
            reversal_delta=fmean(r["reversal_delta"] for r in forward),
            abs_delta=fmean(r["abs_delta"] for r in items),
            gate_hits=sum(r["correct"] for r in items),
            **{k:sum(r[k] for r in items) for k in MATCHES},
            **{k:sum(r[k] for r in pairs) for k in DISTINCT}))
        for selector in SELECTORS:
            f, r = (rows[mode+o+selector] for o in ORDERS)
            add_fields(row, mode+selector, dict(
                same_choice=int(f["choice"] == r["choice"]),
                same_final=int(f["final"] == r["final"]),
                both_best=f["best_chosen"]*r["best_chosen"],
                both_passed=f["passed"]*r["passed"],
                unique_hit=(f["passed"]+r["passed"])/2 if row["passable"] == 1 else "",
                **{k:(f[k]+r[k])/2 for k in ranking.METRICS}))
    return row


def tables(data):
    cases = sorted(data["cases"], key=lambda c:c["id"])
    require([c["id"] for c in cases] == [f"E{i:02}" for i in range(1,16)]
            and not data.get("failures"), "incomplete records")
    paired, paths, forecasts = [], [], []
    for c in cases:
        require(set(c["arms"]) == set(ARMS), "missing path")
        keys = dict(case_id=c["id"], seed=c["seed"], stage=c["stage"], source_model=c["model"],
                    true_site=c["truth"], was_error=int(c["truth"] != "全对"))
        rows, registrations = [], []
        for mode in MODES:
            for order in ORDERS:
                prefix = mode+order
                p = ranking.check_prefix(c, prefix)
                require(all(p["history"] == c["arms"][prefix+s]["history"] for s in SELECTORS),
                        "selector received different histories")
                items = [forecast_row(c, keys, prefix, m) for m in p["menu"]]
                registrations.extend(items)
                rows.extend(path_row(c, keys, prefix+s, items) for s in SELECTORS)
        paired.append(paired_row(c, keys, rows, registrations))
        paths.extend(rows)
        forecasts.extend(registrations)
    require(sum(c["was_error"] for c in paired) == 9 and len(paths) == 360 and len(forecasts) == 240,
            "different panel or incomplete crossover")
    return paired, paths, forecasts


def summarize_group(paired, paths, forecasts, errors):
    cases, paths, forecasts = ([r for r in group if r["was_error"] == errors]
                               for group in (paired, paths, forecasts))
    print("Errors" if errors else "Controls", len(cases), "unique-pass records",
          [r["case_id"] for r in cases if r["passable"] == 1])
    for mode in MODES:
        items = [r for r in forecasts if r["mode"] == mode]
        forward = [r for r in items if r["order"] == "F"]
        pairs = [r for r in paths if r["mode"] == mode and r["selector"] == "P"]
        print(mode, "archive match full / delta / all fields, mean matches per candidate",
              score(items, "matches_archive"), score(items, "delta_reused"),
              fraction(sum(r["archive_matches"] for r in items), 11*len(items)),
              mean(items, "archive_matches"))
        print("  distinct numeric / delta / gate / no tie-break", *(score(pairs,k) for k in DISTINCT),
              "stable gate / numbers", score(forward,"same_gate"), score(forward,"same_numbers"))
        print("  gate hits / among pass / among reject, mean |delta error|",
              score(items,"correct"), *(score([r for r in items if r["passed"] == p],"correct")
                                        for p in (1,0)), mean(items,"abs_delta"))
        print("  P best by decisive field (gate, delta, feature tie-break)",
              *(score([r for r in pairs if r["forecast_basis"] == k],"best_chosen")
                for k in ("gate","delta","tie")))
    print("same choice / both best / second / passed / unique hit / lower / best / validation / holdout")
    for mode in MODES:
        for s in SELECTORS:
            rows = [r for r in paths if r["mode"] == mode and r["selector"] == s]
            label = mode+s
            print(label, score(cases,label+"_same_choice"), score(cases,label+"_both_best"),
                  *(score(rows,k) for k in ("second","passed","unique_hit","lower_mse","best_chosen")),
                  mean(rows,"choice_mse"), mean(rows,"final_mse"))
    print("Mean difference vs full history (+/=/− records), stable choice / passed / best / validation / holdout")
    for mode in "DHN":
        for s in "LP":
            print(mode+s+"-A"+s, *(ranking.contrast(cases, mode+s, "A"+s, k) for k in
                                   ("same_choice","passed","best_chosen","choice_mse","final_mse")))


def summary(paired, paths, forecasts):
    print("MSE x 1000. Two orders per case. Forecasts counted once per candidate, before ranking.")
    for errors in (1,0):
        summarize_group(paired, paths, forecasts, errors)
    print("Equivalent fits", sum(r["logical_fits"] for r in paths))
    print("Online cost", *ranking.COSTS)
    for mode in MODES:
        print(mode, *(sum(r["physical_"+k] for r in paths if r["mode"] == mode) for k in ranking.COSTS))
    print("Path equivalent", *(sum(r[k] for r in paths) for k in ranking.COSTS))
    print("Physical", *(sum(r["physical_"+k] for r in paths) for k in ranking.COSTS))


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
