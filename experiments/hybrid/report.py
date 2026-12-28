"""Rebuild the paired comparison and slot-by-slot audit from the frozen public trial."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
FEATURES = ("loading", "overlap", "interface", "radial")
ARMS = tuple(p + s for p in "RASHU" for s in "RM")
STAGES = ("T01", "T02")
COSTS = ("calls", "requests", "retries", "tokens")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cost(calls):
    attempts = [a for c in calls for a in c["attempts"]]
    require(all(1 <= len(c["attempts"]) <= 2 for c in calls), "invalid attempt count")
    require(all(0 < a["input_tokens"] <= 8192 and 0 < a["output_tokens"] <= 512
                for a in attempts), "invalid generation cost")
    return dict(calls=len(calls), requests=len(attempts), retries=len(attempts)-len(calls),
                tokens=sum(a["input_tokens"] + a["output_tokens"] for a in attempts))


def decision(record, arm, i, valid, test):
    path = record["arms"][arm]
    pid, nid = path["proposal_ids"][i], path["steps"][i]
    p, node = record["proposals"][pid], record["nodes"][nid]
    parent, choice = path["history"][i:i+2]
    pair = p["pair"]
    models = [r["model"] for r in p["rows"]]
    seed = record["seed"]
    tag = f"{seed}/{arm}/{pid}"
    require(len(set(models)) == len(models) >= 2 and len(pair) == len(set(pair)) == 2
            and set(pair) <= set(models), "bad menu " + tag)
    eligible = [k for k in pair if not node["checks"][k]["failures"]] or [parent]
    state = "rollback" if eligible == [parent] else "single" if len(eligible) == 1 else "free"
    require(node["stage"] == ("M01", "F")[i] and p["stage"] == STAGES[i]
            and parent == node["parent"] == p["parent"] and p["source"] == arm[0]
            and sorted(pair) == sorted(node["proposals"])
            and set(eligible) == set(node["eligible"] or [parent]) and node["state"] == state
            and choice == node["choices"][arm[1]] and choice in eligible, "bad path " + tag)
    if arm[1] == "R":
        require(valid[choice] == min(valid[k] for k in eligible), "bad rule pick " + tag)

    signals = record["summary"][parent]["signals"]
    ordered = sorted(p["rows"], key=lambda r: (-signals[r["name"]], FEATURES.index(r["name"])))
    first, second = [r["model"] for r in ordered[:2]]
    anchor, explorer = p.get("anchor"), p.get("explorer")
    anchored = arm[0] in "HRA"
    if anchored:
        require(anchor == first and {anchor, explorer} == set(pair)
                and (arm[0] != "R" or explorer == second), "bad anchor or explorer " + tag)
    else:
        require(anchor is None and explorer is None, "unexpected anchored slot " + tag)
    remaining = [k for k in models if k != anchor]
    promoted = anchored and choice == explorer
    # Both offered models were evaluated. An ineligible anchor is only a diagnostic reference.
    return dict(
        seed=seed, arm=arm, stage=p["stage"], proposal_id=pid, node_id=nid, parent=parent,
        menu="|".join(models), pair="|".join(pair), residual_first=first, residual_second=second,
        pair_differs=int(set(pair) != {first, second}), anchor=anchor or "", explorer=explorer or "",
        n_remaining=len(remaining) if anchored else "", free_slot=int(len(remaining)>1) if anchored else "",
        explorer_position=remaining.index(explorer)+1 if anchored else "",
        new=int(explorer != second) if anchored else "",
        anchor_pass=int(anchor in eligible) if anchored else "",
        explorer_pass=int(explorer in eligible) if anchored else "",
        promoted=int(promoted) if anchored else "", state=state, choice=choice,
        choice_validation_mse=valid[choice], choice_mse=test[choice],
        parent_mse=test[parent], gain_vs_parent=test[parent]-test[choice],
        anchor_mse=test[anchor] if anchored else "", explorer_mse=test[explorer] if anchored else "",
        promoted_gain_vs_parent=test[parent]-test[choice] if promoted else "",
        promoted_gain_vs_anchor=test[anchor]-test[choice] if promoted else "")


def compare_controls(rows):
    """Compare realized decisions only. Identical parents can still have different menus."""
    lookup = {(r["arm"], r["stage"]): r for r in rows}
    for r in rows:
        for source in "RA":
            arm = source + r["arm"][1]
            other = lookup[arm, r["stage"]]
            hybrid = r["arm"][0] == "H"
            matched = hybrid and r["parent"] == other["parent"]
            same_menu = matched and set(r["menu"].split("|")) == set(other["menu"].split("|"))
            prefix = "vs_" + source + "_"
            r[prefix+"same_parent"] = int(matched) if hybrid else ""
            r[prefix+"same_menu"] = int(same_menu) if matched else ""
            r[prefix+"other_explorer"] = other["explorer"] if matched else ""
            r[prefix+"other_choice"] = other["choice"] if matched else ""
            r[prefix+"delta_mse"] = r["choice_mse"]-other["choice_mse"] if matched else ""


def split_rows(record):
    seed, arms = record["seed"], record["arms"]
    calls = record["calls"]
    valid = {k: v["mse"] for k, v in record["summary"].items()}
    test = {k: v["mse"] for k, v in record["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(arms) == set(ARMS), f"incomplete arms at {seed}")
    paired = dict(seed=seed, split=record["split"], base_mse=test["base"],
                  fixed_mse=test["loading+overlap"])
    paired.update({"physical_"+k: v for k, v in cost(list(calls.values())).items()})
    rows = []
    for arm in ARMS:
        path = arms[arm]
        expected = 4*(arm[0] in "HS") + 2*(arm[1] == "M")
        require(len(path["history"]) == 3 and path["history"][0] == "base"
                and len(path["steps"]) == len(path["proposal_ids"]) == 2
                and len(path["calls"]) == len(set(path["calls"])) == expected
                and path["logical_fits"] == 110, f"bad budget at {seed}/{arm}")
        seen = {"base"}
        for i, stage in enumerate(("t01", "final")):
            row = decision(record, arm, i, valid, test)
            rows.append(row)
            seen.update(row["pair"].split("|"))
            col = arm + "_" + stage
            paired[col] = row["choice"]
            paired[col+"_validation_mse"] = row["choice_validation_mse"]
            paired[col+"_mse"] = row["choice_mse"]
            paired[col+"_proposal"] = row["proposal_id"]
            paired[col+"_node"] = row["node_id"]
            paired[col+"_status"] = row["state"]
        require(len(seen) == 5, f"repeated candidate at {seed}/{arm}")
        paired[arm+"_logical_fits"] = path["logical_fits"]
        paired.update({arm+"_"+k: v for k, v in cost([calls[c] for c in path["calls"]]).items()})
    compare_controls(rows)
    return paired, rows


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(20, 30)) and not data.get("failures"),
            "incomplete run")
    paired, exploration = [], []
    for record in records:
        row, steps = split_rows(record)
        paired.append(row)
        exploration.extend(steps)
    return paired, exploration


def contrast(deltas):
    if not deltas:
        return "n=0"
    win, tie = sum(d < 0 for d in deltas), deltas.count(0.)
    return (f"n={len(deltas)} delta={fmean(deltas):+.6f} "
            f"W/T/L={win}/{tie}/{len(deltas)-win-tie}")


def slots(rows):
    print("Anchored proposals. Gains are reference minus promoted holdout MSE, positive is better.")
    for arm in ("HR", "HM", "AR", "AM", "RR", "RM"):
        for stage in STAGES:
            group = [r for r in rows if r["arm"] == arm and r["stage"] == stage]
            free = [r for r in group if r["free_slot"]]
            novel = [r for r in group if r["new"]]
            print(arm, stage, f"free={len(free)}/{len(group)}",
                  f"front={sum(r['explorer_position']==1 for r in free)}/{len(free)}")
            for label, subset in (("all", group), ("new", novel)):
                promoted = [r for r in subset if r["promoted"]]
                print(" ", label, f"n={len(subset)} pass={sum(r['explorer_pass'] for r in subset)}",
                      f"promoted={len(promoted)} both_legal={sum(r['anchor_pass'] for r in promoted)}",
                      end="")
                for ref in ("parent", "anchor"):
                    gains = [r["promoted_gain_vs_"+ref] for r in promoted]
                    print(f" vs_{ref}_positive={sum(g>0 for g in gains)} sum={sum(gains):+.6f}", end="")
                print()
    print("Realized step deltas on matched parents, then restricted to identical menu sets.")
    for arm in ("HR", "HM"):
        for stage in STAGES:
            for source in "RA":
                prefix = "vs_" + source + "_"
                matched = [r for r in rows if r["arm"] == arm and r["stage"] == stage
                           and r[prefix+"same_parent"]]
                same = [r for r in matched if r[prefix+"same_menu"]]
                different = [r for r in same if r["explorer"] != r[prefix+"other_explorer"]]
                print(arm+"-"+source+arm[1], stage, "parent", contrast([r[prefix+"delta_mse"] for r in matched]),
                      "menu", contrast([r[prefix+"delta_mse"] for r in same]),
                      "changed slot", contrast([r[prefix+"delta_mse"] for r in different]))


def summary(paired, rows):
    print("MSE x 1000, lower is better. Deltas use left minus right on holdout.")
    print("base", fmean(r["base_mse"] for r in paired), "fixed", fmean(r["fixed_mse"] for r in paired))
    print("arm T01_validation T01_holdout final_validation final_holdout fits", *COSTS)
    for arm in ARMS:
        means = [fmean(r[arm+"_"+stage+"_"+metric] for r in paired)
                 for stage in ("t01", "final") for metric in ("validation_mse", "mse")]
        print(arm, *(f"{v:.6f}" for v in means),
              *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits", *COSTS)))
    for k in COSTS:
        print(k, "physical", sum(r["physical_"+k] for r in paired),
              "logical", sum(r[a+"_"+k] for a in ARMS for r in paired))
    comparisons = [(a, "RR") for a in ARMS if a != "RR"]
    comparisons += [("H"+s, p+s) for p in "SAR" for s in "MR" if p+s != "RR"]
    comparisons += [(p+"M", p+"R") for p in "HSAU"]
    for a, b in comparisons:
        delta = [r[a+"_final_mse"]-r[b+"_final_mse"] for r in paired]
        same = sum(r[a+"_final"] == r[b+"_final"] for r in paired)
        print(a+"-"+b, contrast(delta), f"same={same}/{len(delta)}")
    slots(rows)


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    paired, exploration = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("exploration", exploration)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, exploration)


if __name__ == "__main__":
    main()
