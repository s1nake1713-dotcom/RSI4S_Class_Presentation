"""Summarize frozen MAT_05 decisions. Uses only public evidence and the standard library.

In paired.csv a row is an outer split. In decisions.csv a row is one distinct
choice problem within a split, even when several arms followed that prefix.
Oracle columns are post-hoc minima over both proposals, including rejections.
They never replace the measured error of the policy that was actually chosen.
"""
import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
ARMS = ("RR", "LR", "RM", "LM", "RT", "LT")
STAGES = ("M01", "F")
ANCHOR = "loading+overlap"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cost(calls):
    attempts = [a for c in calls for a in c["attempts"]]
    require(all(1 <= len(c["attempts"]) <= 2 for c in calls), "bad request count")
    require(all(0 < a["input_tokens"] <= 8192 and 0 < a["output_tokens"] <= 512
                for a in attempts), "invalid token count")
    return dict(requests=len(attempts), retries=len(attempts) - len(calls),
                tokens=sum(a["input_tokens"] + a["output_tokens"] for a in attempts))


def menu(seed, node_id, node, arms, mse):
    parent = node["parent"]
    proposals = sorted(node["proposals"])
    eligible = sorted(node["eligible"]) or [parent]
    require(len(set(proposals)) == len(proposals) == 2 and parent not in proposals,
            "expected two distinct edits")
    require(eligible == [parent] or
            (len(eligible) == len(set(eligible)) and set(eligible) <= set(proposals)),
            "invalid menu")
    status = "free" if len(eligible) == 2 else ("rollback" if parent in eligible else "single")
    row = dict(seed=seed, node=node_id, stage=node["stage"], parent=parent,
               arms="|".join(arms), proposers="".join(sorted({a[0] for a in arms})),
               proposals="|".join(proposals), eligible="|".join(eligible),
               n_passed=0 if status == "rollback" else len(eligible), status=status,
               oracle_mse=min(mse[k] for k in proposals))
    for selector in "RMT":
        choice = node["choices"].get(selector, eligible[0] if len(eligible) == 1 else None)
        require(choice in eligible, f"missing or ineligible {selector} choice at {seed}/{node_id}")
        row[selector] = choice
        row[selector+"_mse"] = mse[choice]
        row[selector+"_regret"] = mse[choice] - min(mse[k] for k in eligible)
    return row


def split_rows(record):
    seed, arms, nodes = record["seed"], record["arms"], record["nodes"]
    require(set(arms) == set(ARMS), f"missing arms for {seed}")
    mse = {k: v["mse"] for k, v in record["scores"].items()}
    require(all(math.isfinite(v) and v >= 0 for v in mse.values()), "invalid holdout error")
    uses = defaultdict(list)
    for arm in ARMS:
        trajectory = arms[arm]
        require(len(trajectory["history"]) == 3 and trajectory["history"][0] == "base"
                and len(trajectory["steps"]) == 2 and trajectory["logical_fits"] == 110,
                f"wrong history or budget at {seed}/{arm}")
        for node_id in trajectory["steps"]:
            uses[node_id].append(arm)
    require(set(uses) == set(nodes), f"unreferenced or missing nodes at {seed}")
    decisions, keys = {}, set()
    for node_id, used_by in uses.items():
        d = menu(seed, node_id, nodes[node_id], used_by, mse)
        key = (d["stage"], d["parent"], d["proposals"])
        require(key not in keys, f"duplicate choice problem at {seed}/{node_id}")
        keys.add(key)
        decisions[node_id] = d
    calls = record["calls"]
    row = dict(seed=seed, split=record["split"], base_mse=mse["base"], fixed_mse=mse[ANCHOR])
    row.update({"physical_"+k: v for k, v in cost(list(calls.values())).items()})
    for arm in ARMS:
        trajectory = arms[arm]
        history = trajectory["history"]
        seen = {"base"}
        for i, node_id in enumerate(trajectory["steps"]):
            d = decisions[node_id]
            require((d["stage"], d["parent"], d[arm[1]]) == (STAGES[i], history[i], history[i+1]),
                    f"broken path at {seed}/{arm}/{node_id}")
            seen.update(d["proposals"].split("|"))
            prefix = arm + ("_t01" if i == 0 else "_final")
            row[prefix] = history[i+1]
            row[prefix+"_mse"] = mse[history[i+1]]
            row[prefix+"_node"] = node_id
            row[prefix+"_status"] = d["status"]
            row[prefix+"_oracle_mse"] = d["oracle_mse"]
        require(len(seen) == 5, f"repeated proposal at {seed}/{arm}")
        row[arm+"_logical_fits"] = trajectory["logical_fits"]
        arm_cost = cost([calls[k] for k in trajectory["calls"]])
        row.update({arm+"_"+k: v for k, v in arm_cost.items()})
    for stage, prefix in enumerate(("t01", "final")):
        for selector in "RMT":
            a, b = (decisions[arms[src+selector]["steps"][stage]] for src in "LR")
            row[prefix+"_"+selector+"_same_parent"] = int(a["parent"] == b["parent"])
            row[prefix+"_"+selector+"_same_pair"] = int(a["proposals"] == b["proposals"])
    return row, list(decisions.values())


def tables(data):
    records = sorted(data["seeds"], key=lambda r: r["seed"])
    require([r["seed"] for r in records] == list(range(20, 30)), "missing or repeated split")
    paired, decisions = [], []
    for record in records:
        row, menus = split_rows(record)
        paired.append(row)
        decisions.extend(menus)
    return paired, decisions


def contrast(name, records, a, b):
    if not records:
        print(name, "n=0")
        return
    deltas = [r[a+"_mse"] - r[b+"_mse"] for r in records]
    wins, ties = sum(d < 0 for d in deltas), deltas.count(0.)
    same = sum(r[a] == r[b] for r in records)
    print(name, f"n={len(records)} delta={fmean(deltas):+.6f}",
          f"W/T/L={wins}/{ties}/{len(records)-wins-ties} same={same}/{len(records)}")


def summary(paired, decisions):
    print("MSE x 1000 (lower is better). Paired deltas are left minus right.")
    print("base", fmean(r["base_mse"] for r in paired),
          "fixed", fmean(r["fixed_mse"] for r in paired))
    print("arm n t01 final posthoc_min_pair_T01 posthoc_min_pair_F fits requests retries tokens")
    for arm in ARMS:
        means = [fmean(r[arm+"_"+k] for r in paired) for k in
                 ("t01_mse", "final_mse", "t01_oracle_mse", "final_oracle_mse")]
        print(arm, len(paired), *(f"{x:.6f}" for x in means),
              *(sum(r[arm+"_"+k] for r in paired)
                for k in ("logical_fits", "requests", "retries", "tokens")))
    for k in ("requests", "retries", "tokens"):
        print(k, "physical", sum(r["physical_"+k] for r in paired),
              "logical", sum(r[arm+"_"+k] for arm in ARMS for r in paired))
    for a, b in (("LR", "RR"), ("RM", "RR"), ("LM", "RM"), ("LM", "LR"),
                 ("LM", "RR"), ("RT", "RR"), ("LT", "LR"), ("LM", "LT"), ("RM", "RT")):
        contrast(a+"-"+b, paired, a+"_final", b+"_final")
    interaction = fmean((r["LM_final_mse"] - r["LR_final_mse"])
                        - (r["RM_final_mse"] - r["RR_final_mse"]) for r in paired)
    print(f"interaction (LM-LR)-(RM-RR) {interaction:+.6f}")
    print("Post-hoc pair minimum L minus R on matching parents only, including rejected edits.")
    for step in ("t01", "final"):
        for selector in "RMT":
            matched = [r for r in paired if r[step+"_"+selector+"_same_parent"]]
            delta = [r["L"+selector+"_"+step+"_oracle_mse"] - r["R"+selector+"_"+step+"_oracle_mse"]
                     for r in matched]
            same = sum(r[step+"_"+selector+"_same_pair"] for r in matched)
            print(step, selector, f"n={len(matched)} same_pair={same}",
                  f"delta={fmean(delta):+.6f}" if delta else "not available")
    print("Direct choices, unique nodes. Source strata overlap when proposals coincide.")
    for stage in STAGES:
        for source in ("", "R", "L"):
            nodes = [d for d in decisions if d["stage"] == stage and source in d["proposers"]]
            free = [d for d in nodes if d["status"] == "free"]
            print(stage, source or "all", dict(Counter(d["status"] for d in nodes)))
            for selector in "MT":
                contrast(selector+"-R", free, selector, "R")


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE / "evidence" / "trial.json")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    paired, decisions = tables(json.loads(args.trial.read_text(encoding="utf-8")))
    for name, rows in (("paired", paired), ("decisions", decisions)):
        path = args.out / (name+".csv")
        data = render(rows)
        if args.check:
            require(path.read_text(encoding="utf-8") == data, f"stale report {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.encode("utf-8"))
    summary(paired, decisions)


if __name__ == "__main__":
    main()
