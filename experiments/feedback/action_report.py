"""Audit a named recommendation, a no-hint control and a changed-hint probe."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .report import COSTS, add_cost, contrast, ratio, render, require
    from .revision_report import STAGES, check_node
else:
    from report import COSTS, add_cost, contrast, ratio, render, require
    from revision_report import STAGES, check_node


HERE = Path(__file__).resolve().parent / "action"
ARMS = ("O", "M", "W")
FEATURES = ("loading", "overlap", "interface", "radial")


def check_proposal(d, p, stage):
    """Reconstruct the residual anchor and the remaining ordered feature menu."""
    rows = p["rows"]
    signals = d["summary"][p["parent"]]["signals"]
    best = min(rows, key=lambda r: (-signals[r["name"]], FEATURES.index(r["name"])))
    menu = {r["name"]: r["model"] for r in rows if r["model"] != p["anchor"]}
    action = d["calls"][p["calls"][-1]]["action"]
    require(p["stage"] == stage and p["anchor"] == best["model"]
            and len(menu) == len(set(menu.values())) == len(rows)-1
            and menu.get(action["explore"]) == p["explorer"], "invalid anchor, menu or explorer")
    return menu


def review(d, ids, first, valid, menu):
    require(ids[3:5] == ["draft", "suggest"], "incorrect review calls")
    prediction, draft, plan = [d["calls"][k]["action"] for k in ids[2:5]]
    forecast = prediction["forecast"]
    observed = "下降" if valid[first["explorer"]] < valid["base"] else "不降"
    truth = "支持" if forecast == observed else "反驳"
    require(all(v in ("下降", "不降") for v in (forecast, plan["forecast"], plan["observed"]))
            and all(a["verdict"] in ("支持", "反驳") for a in (draft, plan)), "invalid review")
    verified = (plan["forecast"], plan["observed"], plan["verdict"]) == (forecast, observed, truth)
    require(d["verified"] is verified, "review verification mismatch")
    hints = d["hints"]
    require(set(hints) == set(ARMS) and hints["O"] is None
            and hints["M"] == plan["focus"] and hints["M"] in menu
            and hints["W"] == next((k for k in menu if k != hints["M"]), None),
            "invalid hint assignment")
    return dict(t01_explorer=first["explorer"], forecast=forecast, observed=observed, truth=truth,
                draft=draft["verdict"], draft_correct=int(draft["verdict"] == truth),
                plan_forecast=plan["forecast"], plan_observed=plan["observed"],
                verdict=plan["verdict"], verdict_correct=int(plan["verdict"] == truth),
                verified=int(verified), menu="|".join(menu), n_options=len(menu),
                free_slot=int(len(menu) > 1), focus=hints["M"], alternate=hints["W"] or "")


def split_row(d):
    paths, calls, nodes, proposals = d["arms"], d["calls"], d["nodes"], d["proposals"]
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(paths) == set(ARMS) and len({tuple(p["calls"][:5]) for p in paths.values()}) == 1
            and len({p["proposal_ids"][0] for p in paths.values()}) == 1
            and len({p["steps"][0] for p in paths.values()}) == 1, "unmatched first round")
    control = paths["O"]
    ids = control["calls"]
    first = proposals[control["proposal_ids"][0]]
    check_proposal(d, first, "T01")
    gate = nodes[control["steps"][0]]
    parent = check_node(gate, first, "base", "M01", valid, "R")
    second = proposals[control["proposal_ids"][1]]
    menu = check_proposal(d, second, "T02")
    row = dict(seed=d["seed"], split=d["split"], base_mse=test["base"],
               t01_parent=parent, t01_mse=test[parent], anchor=second["anchor"])
    row.update(review(d, ids, first, valid, menu))
    used = set()
    for arm in ARMS:
        path = paths[arm]
        ids = path["calls"]
        require(tuple(calls[k]["stage"] for k in ids) == STAGES and len(set(ids)) == 7
                and path["logical_fits"] == 110 and len(path["steps"]) == len(path["proposal_ids"]) == 2,
                "wrong call or fitting budget")
        p = proposals[path["proposal_ids"][1]]
        node = nodes[path["steps"][1]]
        final = check_node(node, p, parent, "F", valid, "M")
        source = "O" if d["hints"][arm] is None else arm
        require(first["calls"] == ids[:3] and p["calls"] == [ids[5]]
                and p["source"] == path["proposal_ids"][1] == ids[5] == source
                and ids[-1] == node["calls"]["M"] and calls[ids[-1]]["action"]["artifact"] == final
                and path["history"] == ["base", parent, final]
                and len({"base", *first["pair"], *p["pair"]}) == 5
                and p["anchor"] == row["anchor"]
                and list(check_proposal(d, p, "T02").items()) == list(menu.items()), "broken trajectory")
        feature = calls[ids[5]]["action"]["explore"]
        row[arm+"_explore"] = feature
        row[arm+"_explorer"] = p["explorer"]
        row[arm+"_promoted"] = int(final == p["explorer"])
        if arm != "O":
            row[arm+"_adopted"] = int(feature == d["hints"][arm]) if row["free_slot"] else ""
        row[arm+"_final"] = final
        row[arm+"_final_status"] = node["state"]
        row[arm+"_final_validation_mse"] = valid[final]
        row[arm+"_final_mse"] = test[final]
        row[arm+"_rule_final"] = node["choices"]["R"]
        row[arm+"_rule_final_mse"] = test[node["choices"]["R"]]
        row[arm+"_logical_fits"] = path["logical_fits"]
        add_cost(row, arm, [calls[k] for k in ids])
        used.update(ids)
    require(used == set(calls), "unaccounted model calls")
    require(row["free_slot"] or paths["W"] == paths["O"], "missing no-hint reuse")
    add_cost(row, "physical", list(calls.values()))
    for a, b in (("M", "O"), ("W", "M")):
        prefix = a+"_vs_"+b+"_"
        row[prefix+"proposal_changed"] = int(row[a+"_explore"] != row[b+"_explore"])
        row[prefix+"final_changed"] = int(row[a+"_final"] != row[b+"_final"])
        row[prefix+"delta_mse"] = row[a+"_final_mse"]-row[b+"_final_mse"]
    return row


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(30, 40)) and not data.get("failures"),
            "incomplete run")
    return [split_row(d) for d in records]


def compare(rows, a, b):
    if not rows:
        print(a+"-"+b, "n=0")
        return
    print(a+"-"+b, "proposal_changed", ratio([r[a+"_explore"] != r[b+"_explore"] for r in rows]),
          contrast(rows, a, b, "_final"), "fixed final selector", contrast(rows, a, b, "_rule_final"))


def summary(rows):
    free = [r for r in rows if r["free_slot"]]
    print("T01 forecast correct", ratio([r["forecast"] == r["observed"] for r in rows]),
          *(k+"="+ratio([r[k] for r in rows]) for k in ("draft_correct", "verdict_correct", "verified")))
    print("MSE x 1000. Holdout differences use left minus right. Lower is better.")
    print("base", fmean(r["base_mse"] for r in rows), "T01", fmean(r["t01_mse"] for r in rows))
    print("arm validation holdout rule_final_holdout fits", *COSTS, "F_free F_single F_rollback")
    for arm in ARMS:
        metrics = ("final_validation_mse", "final_mse", "rule_final_mse")
        print(arm, *(f"{fmean(r[arm+'_'+k] for r in rows):.6f}" for k in metrics),
              *(sum(r[arm+"_"+k] for r in rows) for k in ("logical_fits", *COSTS)),
              *(sum(r[arm+"_final_status"] == s for r in rows) for s in ("free", "single", "rollback")))
    for k in COSTS:
        print(k, "physical", sum(r["physical_"+k] for r in rows),
              "logical", sum(r[a+"_"+k] for a in ARMS for r in rows))
    print("Primary M-O, all matched paths", contrast(rows, "M", "O", "_final"),
          "fixed final selector", contrast(rows, "M", "O", "_rule_final"))
    print("Menus with a choice", len(free), "/", len(rows), "W is a changed-hint diagnostic.")
    for arm, key in (("M", "focus"), ("W", "alternate")):
        print(arm, "adopted", ratio([r[arm+"_adopted"] for r in free]),
              "O already chose it", ratio([r["O_explore"] == r[key] for r in free]),
              "new uptake", ratio([r[arm+"_adopted"] for r in free if r["O_explore"] != r[key]]))
    print("Both suggestions followed", ratio([r["M_adopted"] and r["W_adopted"] for r in free]))
    for a, b in (("M", "O"), ("W", "M"), ("W", "O")):
        compare(free, a, b)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    rows = tables(json.loads(args.trial.read_text(encoding="utf8")))
    path = args.out/"paired.csv"
    content = render(rows)
    if args.check:
        require(path.read_text(encoding="utf8") == content, f"stale table {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf8"))
    summary(rows)


if __name__ == "__main__":
    main()
