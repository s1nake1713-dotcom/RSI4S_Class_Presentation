"""Describe the two recorded trials using public files, without training or inference."""
from collections import Counter
from statistics import fmean

from .report import ARMS, HERE, paired, read


def analyze():
    table = paired()
    for mode in ("raw", "bounded"):
        rows = [r for r in table if r["round"] == mode]
        folder = HERE / "evidence" / mode
        outer = read(folder / "outer.json")
        print(f"\n{mode} (MSE x 1000, lower is better, n={len(rows)})")
        print("base", fmean(r["base_mse"] for r in rows),
              "fixed loading+overlap", fmean(r["anchor_mse"] for r in rows))
        print("arm  n  T01  T02  final  requests  tokens  logical_fits  refits  reviews  rejected  single_final_option")
        for arm in ARMS:
            logs = [read(folder / f"{arm}-{r['seed']}.json") for r in rows]
            runs = [log["frozen"] for log in logs if "frozen" in log]
            if len(runs) != len(rows):
                print(arm, "incomplete", len(runs), "/", len(rows))
                continue
            t1 = fmean(o["scores"][f["history"][1]]["mse"] for o, f in zip(outer, runs, strict=True))
            means = [fmean(r[f"{arm}_{k}_mse"] for r in rows) for k in ("t02", "final")]
            generated = [sum(r[f"{arm}_{k}"] for r in rows) for k in ("requests", "tokens")]
            costs = [sum(f["cost"][k] for f in runs)
                     for k in ("logical_fits", "refits", "reviews", "rejected")]
            single = sum(len(f["evidence"][-1]["eligible"]) == 1 for f in runs) if arm != "original" else "-"
            print(arm, len(runs), *(f"{x:.4f}" for x in (t1, *means)), *generated, *costs, single)
            failures = Counter(failure for log in logs for c in log["checks"] for failure in c["failures"])
            if failures:
                print("  failure reasons (can overlap)", dict(failures))
        for other in ("original_final_mse", "cell_final_mse", "rule_final_mse", "anchor_mse"):
            pairs = [(r["enhanced_final_mse"], r[other]) for r in rows
                     if r["enhanced_final_mse"] is not None and r[other] is not None]
            if not pairs:
                continue
            win = sum(a < b for a, b in pairs)
            tie = sum(a == b for a, b in pairs)
            print("enhanced vs", other, "W/T/L", win, tie, len(pairs)-win-tie,
                  "mean delta", round(fmean(a-b for a, b in pairs), 6))
    for seed, name in ((10, "loading+overlap"), (12, "overlap+interface")):
        log = read(HERE / "evidence" / "bounded" / f"enhanced-{seed}.json")
        print("\nseed", seed, "final model statement (unverified)", log["actions"]["F"]["reason"])
        for check in log["checks"]:
            if check["candidate"] == name:
                d = check.get("review", check["initial"])
                print(check["parent"], "->", name, "repeats", d["repeats"], "gain", round(d["mean"], 6),
                      "region 1 change", f"{d['groups']['1']['drift']:.2%}", "failures", check["failures"])


if __name__ == "__main__":
    analyze()
