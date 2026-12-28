"""Reconstruct paired outcomes from the MAT_05 second-review trial."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .report import COSTS, add_cost, contrast, ratio, render, require
else:
    from report import COSTS, add_cost, contrast, ratio, render, require


HERE = Path(__file__).resolve().parent / "revision"
REFERENCE = HERE.parent / "evidence" / "trial.json"
ARMS = ("N", "X", "G")
MODES = ("raw", "normal", "structured")
PROBES = ("actual", "flipped")
STAGES = ("T00", "M00", "T01", "M01", "M01", "T02", "F")


def reviews(row, d, first, gate, valid):
    calls = d["calls"]
    ids = [d["reviews"][mode][q] for mode in MODES for q in PROBES]
    require(len(set(ids)) == 6 and all(calls[k]["stage"] == "M01" for k in ids),
            "missing or reused review")
    explorer = first["explorer"]
    forecast = calls[first["calls"][-1]]["action"]["forecast"]
    require(forecast in ("下降", "不降"), "invalid forecast")
    observed = "下降" if valid[explorer] < valid["base"] else "不降"
    accepted = not gate["checks"][explorer]["failures"]
    require(d["measurement"] == dict(observed=observed, validation_mse=valid[explorer],
                                     reference_mse=valid["base"], accepted=accepted),
            "measurement differs from first-round results")
    row.update(t01_explorer=explorer, forecast=forecast, observed=observed, accepted=int(accepted))
    opposite = "不降" if forecast == "下降" else "下降"
    for q, claim in zip(PROBES, (forecast, opposite)):
        truth = "支持" if claim == observed else "反驳"
        row[q+"_truth"] = truth
        for mode in MODES:
            action = calls[d["reviews"][mode][q]]["action"]
            key = mode+"_"+q
            verdict = action["verdict"]
            require(verdict in ("支持", "反驳"), "invalid verdict")
            row[key] = verdict
            row[key+"_correct"] = int(verdict == truth)
            if mode != "raw":
                before = row["raw_"+q+"_correct"]
                row[key+"_edit"] = ("corrected" if verdict == truth else "spoiled") if (
                    before != row[key+"_correct"]) else "unchanged"
            if mode == "structured":
                for field in ("forecast", "observed"):
                    value = action[field]
                    require(value in ("下降", "不降"), "invalid direction")
                    row[key+"_"+field] = value
                row[key+"_exact"] = int((action["forecast"], action["observed"], verdict)
                                        == (claim, observed, truth))
    for mode in MODES:
        row[mode+"_both_correct"] = int(all(row[mode+"_"+q+"_correct"] for q in PROBES))
        row[mode+"_changed"] = int(row[mode+"_actual"] != row[mode+"_flipped"])
    require(d["published_review"] is bool(row["structured_actual_exact"]), "incorrect guard")
    row["published_review"] = int(d["published_review"])


def check_node(node, proposal, parent, stage, valid, selector):
    pair = proposal["pair"]
    require(proposal["parent"] == node["parent"] == parent and node["stage"] == stage
            and len(pair) == len(set(pair)) == 2 and sorted(node["proposals"]) == sorted(pair)
            and {proposal["anchor"], proposal["explorer"]} == set(pair), "invalid candidate pair")
    legal = [k for k in pair if not node["checks"][k]["failures"]] or [parent]
    state = "rollback" if legal == [parent] else "single" if len(legal) == 1 else "free"
    require(node["state"] == state and set(legal) == set(node["eligible"] or [parent])
            and node["choices"][selector] in legal and node["choices"]["R"] in legal
            and valid[node["choices"]["R"]] == min(valid[k] for k in legal), "invalid choice")
    return node["choices"][selector]


def split_row(d):
    paths, calls, nodes, proposals = d["arms"], d["calls"], d["nodes"], d["proposals"]
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(paths) == set(ARMS), "incomplete arms")
    require(len({p["proposal_ids"][0] for p in paths.values()}) == 1
            and len({p["steps"][0] for p in paths.values()}) == 1, "unmatched first round")
    require((paths["G"]["proposal_ids"][1] == paths["X"]["proposal_ids"][1]) == d["published_review"]
            and (not d["published_review"] or paths["G"] == paths["X"]), "inconsistent review sharing")
    first = proposals[paths["N"]["proposal_ids"][0]]
    gate = nodes[paths["N"]["steps"][0]]
    parent = check_node(gate, first, "base", "M01", valid, "R")
    row = dict(seed=d["seed"], split=d["split"], base_mse=test["base"],
               t01_parent=parent, t01_mse=test[parent])
    reviews(row, d, first, gate, valid)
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
        mode = "normal" if arm == "N" else "structured"
        require(ids == [*first["calls"], d["reviews"]["raw"]["actual"],
                        d["reviews"][mode]["actual"], *p["calls"], node["calls"]["M"]]
                and first["stage"] == "T01" and p["stage"] == "T02"
                and path["history"] == ["base", parent, final]
                and len({"base", *first["pair"], *p["pair"]}) == 5
                and calls[ids[-1]]["action"]["artifact"] == final, "broken trajectory")
        anchor, explorer = p["anchor"], p["explorer"]
        action = calls[ids[5]]["action"]
        prediction = action["anchor_pass"]
        truth = "拒绝" if node["checks"][anchor]["failures"] else "通过"
        menu = [r["model"] for r in p["rows"] if r["model"] != anchor]
        require(prediction in ("通过", "拒绝")
                and any(r["model"] == explorer and r["name"] == action["explore"] for r in p["rows"])
                and row.setdefault("anchor", anchor) == anchor
                and row.setdefault("anchor_truth", truth) == truth
                and row.setdefault("menu", "|".join(menu)) == "|".join(menu), "unmatched second round")
        row["free_slot"] = int(len(menu) > 1)
        row[arm+"_prediction"] = prediction
        row[arm+"_correct"] = int(prediction == truth)
        row[arm+"_explorer"] = explorer
        row[arm+"_final"] = final
        row[arm+"_final_status"] = node["state"]
        row[arm+"_final_validation_mse"] = valid[final]
        row[arm+"_final_mse"] = test[final]
        row[arm+"_rule_final"] = node["choices"]["R"]
        row[arm+"_rule_final_mse"] = test[node["choices"]["R"]]
        row[arm+"_logical_fits"] = path["logical_fits"]
        add_cost(row, arm, [calls[k] for k in ids])
        used.update(ids)
    flipped = {d["reviews"][m]["flipped"] for m in MODES}
    require(flipped.isdisjoint(used) and used | flipped == set(calls), "incorrect diagnostic calls")
    add_cost(row, "physical", list(calls.values()))
    add_cost(row, "flipped", [calls[k] for k in flipped])
    add_cost(row, "shared_paths", [calls[k] for k in used])
    return row


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(30, 40)) and not data.get("failures"),
            "incomplete run")
    return [split_row(d) for d in records]


def diagnostics(rows):
    print("M01. Changed compares actual and reversed claims. Edits compare each revision to its draft.")
    for mode in MODES:
        total = [r[mode+"_"+q+"_correct"] for r in rows for q in PROBES]
        print(mode, "total="+ratio(total), *(k+"="+ratio([r[mode+"_"+k] for r in rows])
              for k in ("actual_correct", "flipped_correct", "both_correct", "changed")))
        if mode != "raw":
            for q in PROBES:
                edits = [r[mode+"_"+q+"_edit"] for r in rows]
                print(" ", q, "wrong->right", edits.count("corrected"), "right->wrong",
                      edits.count("spoiled"), "edits", ratio([e != "unchanged" for e in edits]))
    print("All three fields correct", *(q+"="+ratio([r["structured_"+q+"_exact"] for r in rows])
          for q in PROBES), "both", ratio([all(r["structured_"+q+"_exact"] for q in PROBES) for r in rows]))
    for q in PROBES:
        print("Transcription", q, "forecast", ratio([(r["structured_"+q+"_forecast"] == r["forecast"])
              == (q == "actual") for r in rows]), "observed",
              ratio([r["structured_"+q+"_observed"] == r["observed"] for r in rows]))
    print("G review forwarded", ratio([r["published_review"] for r in rows]))
    print("T02 anchor forecast. Class recall uses the actual gate decision.")
    for a in (*ARMS, "通过", "拒绝"):
        hits = [(r[a+"_prediction"] if a in ARMS else a) == r["anchor_truth"] for r in rows]
        print(a, "accuracy", ratio(hits), *(label+"="+ratio([h for h, r in zip(hits, rows)
              if r["anchor_truth"] == label]) for label in ("通过", "拒绝")))


def summary(rows):
    diagnostics(rows)
    print("MSE x 1000. Paired holdout differences use left minus right. Lower is better.")
    print("base", fmean(r["base_mse"] for r in rows), "T01", fmean(r["t01_mse"] for r in rows))
    print("arm validation holdout delta_base delta_T01 fits", *COSTS)
    for arm in ARMS:
        final = fmean(r[arm+"_final_mse"] for r in rows)
        valid = fmean(r[arm+"_final_validation_mse"] for r in rows)
        print(arm, f"{valid:.6f}", f"{final:.6f}",
              *(f"{final-fmean(r[k] for r in rows):+.6f}" for k in ("base_mse", "t01_mse")),
              *(sum(r[arm+"_"+k] for r in rows) for k in ("logical_fits", *COSTS)))
    for k in COSTS:
        print(k, "physical", sum(r["physical_"+k] for r in rows),
              "shared_paths", sum(r["shared_paths_"+k] for r in rows),
              "flipped", sum(r["flipped_"+k] for r in rows),
              "logical", sum(r[a+"_"+k] for a in ARMS for r in rows))
    for a, b in (("X", "N"), ("G", "X"), ("G", "N")):
        print(a+"-"+b, "proposal_changed", ratio([r[a+"_explorer"] != r[b+"_explorer"] for r in rows]),
              contrast(rows, a, b, "_final"), "fixed final selector", contrast(rows, a, b, "_rule_final"))


def compare_previous(rows, data, previous):
    """Previous L used one review. Compare runs without assuming identical generations."""
    current = {d["seed"]: d for d in data["seeds"]}
    past = {d["seed"]: d for d in previous["seeds"]}
    matched = []
    for row in rows:
        new = current[row["seed"]]
        old = past.get(row["seed"])
        if not old or old["split"] != row["split"]:
            continue
        path = old["arms"]["L"]
        p = old["proposals"][path["proposal_ids"][1]]
        gate, final = path["history"][1:]
        menu = "|".join(r["model"] for r in p["rows"] if r["model"] != p["anchor"])
        def action(record, label):
            return record["calls"][label]["action"]
        def raw(record, q):
            return action(record, record["reviews"]["raw"][q])
        before, after = path["calls"], new["arms"]["N"]["calls"]
        matched.append(dict(row, L_final=final, L_final_mse=old["scores"][final]["mse"],
                            L_explorer=p["explorer"], L_calls=len(before),
                            t01_same=action(old, before[2]) == action(new, after[2]),
                            parent_same=gate == row["t01_parent"],
                            menu_same=gate == row["t01_parent"] and p["anchor"] == row["anchor"]
                            and menu == row["menu"],
                            verdict_same=raw(old, "actual")["verdict"] == raw(new, "actual")["verdict"],
                            draft_same=raw(old, "actual") == raw(new, "actual"),
                            flipped_same=raw(old, "flipped") == raw(new, "flipped")))
    print("Cross-run reference only. Matched previous L splits", len(matched), "/", len(rows))
    if not matched:
        return
    print("L logical calls", sum(r["L_calls"] for r in matched),
          "holdout", fmean(r["L_final_mse"] for r in matched))
    for key in ("t01_same", "parent_same", "menu_same", "verdict_same", "draft_same", "flipped_same"):
        print(key, ratio([r[key] for r in matched]))
    for arm in ARMS:
        print(arm+"-L", "proposal_changed_on_same_menu",
              ratio([r[arm+"_explorer"] != r["L_explorer"] for r in matched if r["menu_same"]]),
              contrast(matched, arm, "L", "_final"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--previous", type=Path, help="previous feedback trial for contextual L comparisons")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = json.loads(args.trial.read_text(encoding="utf8"))
    rows = tables(data)
    path = args.out/"paired.csv"
    content = render(rows)
    if args.check:
        require(path.read_text(encoding="utf8") == content, f"stale table {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf8"))
    summary(rows)
    previous = args.previous or REFERENCE
    if args.previous or previous.is_file():
        compare_previous(rows, data, json.loads(previous.read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
