"""Reconstruct paired outcomes and proposal choices solely from the public trial."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
SOURCES = "REBPCXNS"
ARMS = tuple(p + s for p in SOURCES for s in "RM")
CONTRASTS = ("BP", "BC", "PX", "CX", "NS", "XS")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def cost(calls):
    attempts = [a for c in calls for a in c["attempts"]]
    require(all(1 <= len(c["attempts"]) <= 2 for c in calls), "invalid attempt count")
    require(all(0 < a["input_tokens"] <= 8192 and 0 < a["output_tokens"] <= 512
                for a in attempts), "invalid generation cost")
    return dict(requests=len(attempts), retries=len(attempts)-len(calls),
                tokens=sum(a["input_tokens"]+a["output_tokens"] for a in attempts))


def proposal_row(seed, key, p, users):
    rows = p["rows"]
    models = [r["model"] for r in rows]
    codes = [r.get("code") or "" for r in rows]
    pair = sorted(p["pair"])
    require(len(models) == len(set(models)) >= 2 and len(pair) == len(set(pair)) == 2
            and set(pair) <= set(models), f"invalid offer at {seed}/{key}")
    positions = [i for i, model in enumerate(models) if model in pair]
    letters = "".join(sorted(codes[i] for i in positions))
    return dict(seed=seed, proposal_id=key, source=p["source"], stage=p["stage"],
                parent=p["parent"], arms="|".join(users), n_options=len(rows),
                features="|".join(r["name"] for r in rows), models="|".join(models),
                codes="|".join(codes) if letters else "", pair="|".join(pair),
                positions="|".join(str(i+1) for i in positions), selected_codes=letters,
                first_two=int(positions == [0, 1]), ab=int(letters == "AB") if letters else "")


def split_rows(record):
    seed, arms = record["seed"], record["arms"]
    calls, nodes, proposals = record["calls"], record["nodes"], record["proposals"]
    scores = {name: x["mse"] for name, x in record["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in scores.values()), "invalid score")
    require(set(arms) == set(ARMS), f"incomplete arms at {seed}")
    result = dict(seed=seed, split=record["split"], base_mse=scores["base"],
                  fixed_mse=scores["loading+overlap"])
    result.update({"physical_"+k:v for k,v in cost(list(calls.values())).items()})
    users = {k: [] for k in proposals}
    used_nodes = set()
    for arm in ARMS:
        path = arms[arm]
        history = path["history"]
        require(len(history) == 3 and history[0] == "base" and path["logical_fits"] == 110
                and len(path["steps"]) == len(path["proposal_ids"]) == 2, "budget mismatch")
        seen = {"base"}
        for i, prefix in enumerate(("t01", "final")):
            pid, nid = path["proposal_ids"][i], path["steps"][i]
            p, node = proposals[pid], nodes[nid]
            users[pid].append(arm)
            used_nodes.add(nid)
            eligible = node["eligible"] or [node["parent"]]
            choice = node["choices"].get(arm[1], eligible[0] if len(eligible) == 1 else None)
            require(p["stage"] == ("T01", "T02")[i] and p["source"] == arm[0]
                    and node["stage"] == ("M01", "F")[i]
                    and history[i] == node["parent"] == p["parent"]
                    and sorted(p["pair"]) == sorted(node["proposals"])
                    and (eligible == [history[i]] or set(eligible) <= set(p["pair"]))
                    and choice == history[i+1] and choice in eligible,
                    f"broken trajectory at {seed}/{arm}/{pid}")
            seen.update(p["pair"])
            col = arm+"_"+prefix
            result[col] = choice
            result[col+"_mse"] = scores[choice]
            result[col+"_proposal"] = pid
            result[col+"_node"] = nid
            result[col+"_status"] = ("free" if len(eligible) > 1 else
                                     "rollback" if choice == history[i] else "single")
        require(len(seen) == 5, "repeated proposal")
        result[arm+"_logical_fits"] = path["logical_fits"]
        result.update({arm+"_"+k:v for k,v in cost([calls[k] for k in path["calls"]]).items()})
    require(all(users.values()) and used_nodes == set(nodes), "unused decision or proposal")
    for stage in ("M01", "F"):
        free = [n for n in nodes.values() if n["stage"] == stage and len(n["eligible"]) > 1]
        result[stage+"_free"] = len(free)
        result[stage+"_different"] = sum(n["choices"]["R"] != n["choices"]["M"] for n in free)
    return result, [proposal_row(seed, k, proposals[k], users[k]) for k in sorted(proposals)]


def tables(data):
    records = sorted(data["seeds"], key=lambda x:x["seed"])
    require([d["seed"] for d in records] == list(range(20, 30)) and not data.get("failures"),
            "incomplete run")
    paired, proposals = [], []
    for d in records:
        row, prop = split_rows(d)
        paired.append(row)
        proposals.extend(prop)
    return paired, proposals


def conflicting_cues(proposals):
    """Under rule selection, distinguish following A+B from following rows 1+2."""
    print("Rule selector only. First two displayed rows and codes A+B identify different pairs.")
    for source in "EBPCX":
        for stage in ("T01", "T02"):
            conflicts = [p for p in proposals if p["source"] == source and p["stage"] == stage
                         and source+"R" in p["arms"].split("|") and p["n_options"] > 2
                         and set(p["codes"].split("|")[:2]) != {"A", "B"}]
            front = sum(p["first_two"] for p in conflicts)
            ab = sum(p["ab"] for p in conflicts)
            print(source, stage, f"conflicts={len(conflicts)} first_two={front} AB={ab}",
                  f"neither={len(conflicts)-front-ab}")


def contrasts(paired, proposals):
    def agreement(pairs):
        return f"{sum(x['pair'] == y['pair'] for x,y in pairs)}/{len(pairs)}"

    lookup = {(p["seed"], p["proposal_id"]): p for p in proposals}
    for selector in "RM":
        for a, b in CONTRASTS:
            for stage in ("t01", "final"):
                parents, menus, changed, clean = [], [], [], []
                for row in paired:
                    x, y = [lookup[row["seed"], row[k+selector+"_"+stage+"_proposal"]] for k in (a,b)]
                    if x["parent"] != y["parent"]:
                        continue
                    parents.append((x,y))
                    if set(x["models"].split("|")) != set(y["models"].split("|")):
                        continue
                    menus.append((x,y))
                    if (x["models"],x["codes"]) == (y["models"],y["codes"]):
                        continue
                    changed.append((x,y))
                    # Unordered first-round proposals fully determine canonical feedback.
                    previous = [lookup[row["seed"], row[k+selector+"_t01_proposal"]]["pair"]
                                for k in (a,b)]
                    if stage == "t01" or previous[0] == previous[1]:
                        clean.append((x,y))
                free = [(x,y) for x,y in clean if x["n_options"] > 2]
                print(selector, a+"/"+b, stage, f"same_parent={agreement(parents)}",
                      f"same_options={agreement(menus)} changed_layout={agreement(changed)}",
                      f"changed_same_history={agreement(clean)} also_unforced={agreement(free)}")


def summary(paired, proposals):
    print("MSE x 1000, lower is better. Differences use left minus right.")
    print("base", fmean(r["base_mse"] for r in paired), "fixed", fmean(r["fixed_mse"] for r in paired))
    print("arm T01 final fits requests retries tokens")
    for arm in ARMS:
        means = [fmean(r[arm+"_"+k+"_mse"] for r in paired) for k in ("t01", "final")]
        print(arm, *(f"{v:.6f}" for v in means),
              *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits","requests","retries","tokens")))
    for k in ("requests","retries","tokens"):
        print(k, "physical", sum(r["physical_"+k] for r in paired),
              "logical", sum(r[a+"_"+k] for a in ARMS for r in paired))
    for stage in ("M01", "F"):
        diff, n = (sum(r[stage+"_"+k] for r in paired) for k in ("different", "free"))
        print(stage, "Meta disagreements on unique free nodes", f"{diff}/{n}")
    comparisons = [(a,"RR") for a in ARMS if a != "RR"]
    comparisons += [(p+"M",p+"R") for p in SOURCES if p != "R"]
    comparisons += [(b+s,a+s) for a,b in CONTRASTS for s in "RM"]
    for a,b in comparisons:
        delta = [r[a+"_final_mse"]-r[b+"_final_mse"] for r in paired]
        win, tie = sum(d < 0 for d in delta), delta.count(0.)
        same = sum(r[a+"_final"] == r[b+"_final"] for r in paired)
        print(a+"-"+b, f"delta={fmean(delta):+.6f} W/T/L={win}/{tie}/{len(delta)-win-tie}",
              f"same={same}/{len(delta)}")
    print("Proposal flags on distinct menus with >2 rows (two-row offers force a pair).")
    for source in SOURCES:
        for stage in ("T01","T02"):
            offered = [p for p in proposals if p["source"] == source and p["stage"] == stage]
            free = [p for p in offered if p["n_options"] > 2]
            ab = [p["ab"] for p in free if p["ab"] != ""]
            print(source, stage, f"n={len(offered)} first_two={sum(p['first_two'] for p in free)}/{len(free)}",
                  f"AB={sum(ab)}/{len(ab)}" if ab else "AB=n/a")
    conflicting_cues(proposals)
    print("Same selected pair / matched splits. Each successive column adds a restriction.")
    contrasts(paired, proposals)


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
    paired, proposals = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("proposals", proposals)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, proposals)


if __name__ == "__main__":
    main()
