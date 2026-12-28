"""Reconstruct the 2 x 2 memory verification and retesting experiment from its public trial."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
ARMS = ("U0", "U1", "V0", "V1")
STAGES = ("T00", "M00", "T01", "M01", "M01", "T02", "F")
COSTS = ("calls", "requests", "retries", "tokens")
LABELS = ("gain", "mae", "region", "refit")
ANSWERS = {"gain", "mae", "region", "gain+mae", "gain+region", "mae+region",
           "gain+mae+region", "refit", "unknown"}
SIMPLE = (("V0", "U0"), ("V1", "U1"), ("U1", "U0"), ("V1", "V0"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cost(calls):
    attempts = [a for c in calls for a in c["attempts"]]
    require(all(1 <= len(c["attempts"]) <= 2 for c in calls), "invalid attempt count")
    require(all(0 < a["input_tokens"] <= 8192 and 0 < a["output_tokens"] <= 512
                for a in attempts), "invalid token count")
    return dict(calls=len(calls), requests=len(attempts), retries=len(attempts)-len(calls),
                tokens=sum(a["input_tokens"] + a["output_tokens"] for a in attempts))


def add_fields(row, arm, values):
    row.update({arm+"_"+k: v for k, v in values.items()})


def transition(item):
    return item["parent"], item["model"]


def encode(labels):
    return "+".join(k for k in LABELS if k in labels)


def recall_rows(d, opportunities):
    """One row per archived transition. All four answers concern that same observation."""
    old = d["archive"]["failures"]
    require(len(old) == len(opportunities) > 0 and set(map(transition, old)) == set(opportunities),
            "missing, duplicated or unexpected opportunity")
    result = {}
    for i, source in enumerate(old, 1):
        key = transition(source)
        labels = {"region" if k.startswith("region_") else k for k in source["failures"]}
        require(labels and labels <= set(LABELS), "unknown archived reason")
        failures = opportunities[key]["failures"]
        row = dict(seed=d["seed"], index=i, parent=key[0], model=key[1], truth=encode(labels),
                   old_failures="|".join(source["failures"]), new_failures="|".join(failures),
                   would_pass=int(not failures))
        for arm in ARMS:
            call = d["arms"][arm]["calls"][1]
            answer = d["calls"][call]["action"][f"reason_{i}"]
            require(answer in ANSWERS, "invalid M00 answer")
            unknown = answer == "unknown"
            stated = set() if unknown else set(answer.split("+"))
            extra = stated - labels
            missing = labels - stated
            # Abstaining is a row error. Separate explicit omissions from all unreported labels.
            add_fields(row, arm, dict(answer=answer, error=int(stated != labels), unknown=int(unknown),
                                      extra=encode(extra), extra_count=len(extra),
                                      missing="" if unknown else encode(missing),
                                      missing_count=0 if unknown else len(missing),
                                      unreported_count=len(missing), mae_extra=int("mae" in extra)))
        result[key] = row
    return result


def round_rows(d, arm, i, old, opportunities, valid, test):
    path = d["arms"][arm]
    parent, choice = path["history"][i:i+2]
    pid, nid = path["proposal_ids"][i], path["steps"][i]
    p, n = d["proposals"][pid], d["nodes"][nid]
    pair = p["pair"]
    tag = f"{d['seed']}/{arm}/{p['stage']}"
    full = [r["model"] for r in p["full_rows"]]
    shown = [r["model"] for r in p["rows"]]
    anchor = p["anchor"]
    allowed = full if arm.endswith("1") else [k for k in full if (parent, k) not in old]
    require(p["stage"] == ("T01", "T02")[i] and n["stage"] == ("M01", "F")[i]
            and n["parent"] == p["parent"] == parent and (parent, anchor) not in old
            and len(set(full)) == len(full) and shown == allowed and sorted(pair) == sorted(n["proposals"])
            and len(pair) == len(set(pair)) == 2 and set(pair) == {anchor, p["explorer"]}
            and set(pair) <= set(shown), "inconsistent offers " + tag)
    eligible = [k for k in pair if not n["checks"][k]["failures"]]
    legal = eligible or [parent]
    selector = "M" if i else "R"
    rule = n["choices"]["R"]
    require(choice == n["choices"][selector] and choice in legal and rule in legal
            and valid[rule] == min(valid[k] for k in legal), "invalid decision " + tag)
    names = {r["model"]: r["name"] for r in p["rows"]}
    full_menu = [k for k in full if k != anchor]
    menu = [k for k in shown if k != anchor]
    for slot in ("anchor", "explorer"):
        model = p[slot]
        key = (parent, model)
        failures = n["checks"][model]["failures"]
        retest = key in old
        if retest:
            post = opportunities[key]
            require(slot == "explorer" and arm.endswith("1") and len(menu) > 1
                    and sorted(failures) == sorted(post["failures"])
                    and n["checks"][model]["evidence"] == post["evidence"]
                    and d["summary"][model]["fit"] == post["fit"],
                    "offline and online gates disagree " + tag)
        yield dict(seed=d["seed"], arm=arm, stage=p["stage"], parent=parent,
                   proposal_id=pid, node_id=nid, slot=slot, model=model, feature=names[model],
                   full_menu="|".join(full_menu), menu="|".join(menu),
                   old_in_full=sum((parent, k) in old for k in full_menu),
                   old_in_menu=sum((parent, k) in old for k in menu),
                   free_slot=int(slot == "explorer" and len(menu) > 1),
                   retest=int(retest), rejected=int(bool(failures)), failures="|".join(failures),
                   rescued=int(retest and not failures), promoted=int(model == choice),
                   passed_unselected=int(not failures and model != choice),
                   rescued_promoted=int(retest and model == choice),
                   eligible_count=len(eligible), state=n["state"], choice=choice, rule_choice=rule,
                   validation_mse=valid[model], mse=test[model], delta_parent_mse=test[model]-test[parent])


def trace_opportunities(arm, recall, explorers):
    """An opportunity can recur after rollback. Count each historical transition only once."""
    for (parent, model), row in recall.items():
        matching = [r for r in explorers if r["parent"] == parent]
        reachable = any(model in r["full_menu"].split("|") for r in matching)
        offered = any(model in r["menu"].split("|") for r in matching)
        tried = [r for r in matching if r["model"] == model]
        require(len(tried) <= 1 and (not tried or offered), "inconsistent retest path")
        passed = bool(row["would_pass"])
        add_fields(row, arm, dict(
            reachable=int(reachable), offered=int(offered), retest=int(bool(tried)),
            reachable_pass=int(reachable and passed), offered_pass=int(offered and passed),
            retest_stage=tried[0]["stage"] if tried else "",
            rescued=int(passed and bool(tried)), rescued_promoted=tried[0]["promoted"] if tried else 0,
            missed_pass=int(passed and not tried),
            unreachable_pass=int(passed and not reachable),
            blocked_pass=int(passed and reachable and not offered),
            declined_pass=int(passed and offered and not tried)))


def add_arm(row, arm, path, candidates, recall, valid, test):
    explorers = [r for r in candidates if r["slot"] == "explorer"]
    trace_opportunities(arm, recall, explorers)
    parent, final = path["history"][1:]
    rule = candidates[-1]["rule_choice"]
    rejected = sum(r["rejected"] for r in candidates)
    retests = sum(r["retest"] for r in candidates)
    rescued = sum(r["rescued"] for r in candidates)
    metrics = dict(
        rejected=rejected, rejection_rate=rejected/4,
        passed_unselected=sum(r["passed_unselected"] for r in candidates),
        anchor_rejected=sum(r["rejected"] for r in candidates if r["slot"] == "anchor"),
        explorer_rejected=sum(r["rejected"] for r in explorers),
        free_slots=sum(r["free_slot"] for r in explorers),
        retests=retests, rejected_again=retests-rescued, rescued=rescued,
        rescued_promoted=sum(r["rescued_promoted"] for r in candidates),
        t01_explorer=explorers[0]["model"], t01=parent, t01_mse=test[parent],
        t01_eligible=explorers[0]["eligible_count"],
        t02_explorer=explorers[1]["model"], final=final, final_status=candidates[-1]["state"],
        final_eligible=candidates[-1]["eligible_count"], final_validation_mse=valid[final],
        final_mse=test[final], delta_parent_mse=test[final]-test[parent],
        delta_base_mse=test[final]-test["base"], delta_fixed_mse=test[final]-test["loading+overlap"],
        rule_final=rule, rule_final_mse=test[rule], logical_fits=path["logical_fits"])
    for k in ("error", "unknown", "extra_count", "missing_count", "unreported_count", "mae_extra",
              "reachable", "offered", "reachable_pass", "offered_pass", "missed_pass",
              "unreachable_pass", "blocked_pass", "declined_pass"):
        metrics[k] = sum(r[arm+"_"+k] for r in recall.values())
    metrics["error_rate"] = metrics["error"]/len(recall)
    require(row["passable"] == rescued + metrics["missed_pass"]
            and metrics["missed_pass"] == sum(metrics[k] for k in (
                "unreachable_pass", "blocked_pass", "declined_pass")), "opportunity accounting mismatch")
    add_fields(row, arm, metrics)


def split_rows(d, opportunities):
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(d["arms"]) == set(ARMS), "incomplete arms")
    recall = recall_rows(d, opportunities)
    row = dict(seed=d["seed"], split=d["split"], archived_pairs=len(recall),
               passable=sum(r["would_pass"] for r in recall.values()),
               base_mse=test["base"], fixed_mse=test["loading+overlap"])
    attempts, used = [], set()
    calls = d["calls"]
    for arm in ARMS:
        path = d["arms"][arm]
        ids = path["calls"]
        require(tuple(calls[k]["stage"] for k in ids) == STAGES and len(set(ids)) == 7
                and used.isdisjoint(ids) and path["logical_fits"] == 110
                and len(path["steps"]) == len(path["proposal_ids"]) == 2
                and len(path["history"]) == 3 and path["history"][0] == "base", "invalid budget")
        candidates = [r for i in (0, 1) for r in round_rows(d, arm, i, recall, opportunities, valid, test)]
        require(len({"base", *(r["model"] for r in candidates)}) == 5, "repeated candidate")
        add_arm(row, arm, path, candidates, recall, valid, test)
        add_fields(row, arm, cost([calls[k] for k in ids]))
        attempts.extend(candidates)
        used.update(ids)
    require(used == set(calls), "unaccounted model calls")
    add_fields(row, "physical", cost(list(calls.values())))
    for metric in ("error_rate", "rescued", "rescued_promoted", "rejected", "final_eligible", "final_mse"):
        for name, value in effects(row, metric).items():
            row[name+"_"+metric] = value
    return row, attempts, list(recall.values())


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(30, 40)) and not data.get("failures"),
            "incomplete run")
    by_seed = {d["seed"]: {} for d in records}
    for item in data["opportunities"]:
        seed, key = item["seed"], transition(item)
        require(seed in by_seed and key not in by_seed[seed], "unexpected or duplicated opportunity")
        by_seed[seed][key] = item
    paired, attempts, recall = [], [], []
    for d in records:
        row, candidates, responses = split_rows(d, by_seed[d["seed"]])
        paired.append(row)
        attempts.extend(candidates)
        recall.extend(responses)
    return paired, attempts, recall


def ratio(values):
    return f"{sum(values)}/{len(values)}" if values else "n/a"


def effects(row, metric):
    """Factor contrasts at the unit of pairing, never pooling the four repeated arms."""
    u0, u1, v0, v1 = (row[a+"_"+metric] for a in ARMS)
    return dict(verify=((v0-u0)+(v1-u1))/2, allow=((u1-u0)+(v1-v0))/2,
                interaction=(v1-v0)-(u1-u0))


def factorial(rows, metrics):
    print("metric V0-U0 V1-U1 U1-U0 V1-V0 verify allow interaction")
    for metric in metrics:
        means = {a: fmean(r[a+"_"+metric] for r in rows) for a in ARMS}
        by_unit = [effects(r, metric) for r in rows]
        print(metric, *(f"{means[a]-means[b]:+.6f}" for a, b in SIMPLE),
              *(f"{fmean(x[k] for x in by_unit):+.6f}" for k in ("verify", "allow", "interaction")))


def recall_summary(rows):
    print("M00. Same", len(rows), "archived transitions in each arm. Unknown counts as a row error.")
    print("Explicit missing labels exclude unknown. Unreported labels include unknown.")
    for arm in ARMS:
        def values(key):
            return [r[arm+"_"+key] for r in rows]
        print(arm, "wrong", ratio(values("error")), "unknown", ratio(values("unknown")),
              "rows_with_extra", ratio([bool(x) for x in values("extra")]),
              "rows_with_missing", ratio([bool(x) for x in values("missing")]),
              "extra_labels", sum(values("extra_count")), "missing_labels", sum(values("missing_count")),
              "unreported_labels", sum(values("unreported_count")),
              "MAE_false_positive", ratio([r[arm+"_mae_extra"] for r in rows
                                           if "mae" not in r["truth"].split("+")]))
    print("M00 precedes the retest menu. Within-memory differences here are repeat diagnostics.")
    for a, b in SIMPLE:
        changed = [r[a+"_answer"] != r[b+"_answer"] for r in rows]
        fixed = sum(r[a+"_error"] < r[b+"_error"] for r in rows)
        spoiled = sum(r[a+"_error"] > r[b+"_error"] for r in rows)
        print(a+"-"+b, "answer_changed", ratio(changed), "corrected", fixed, "new_errors", spoiled)
    factorial(rows, ("error", "unknown", "extra_count", "missing_count", "unreported_count", "mae_extra"))


def outcome_summary(paired, attempts, recall):
    print("New-band gate, evaluated independently on each archived transition. Pass",
          ratio([r["would_pass"] for r in recall]))
    print("Reachable uses the full menu on visited parents. Offered uses the policy menu.")
    for arm in ARMS:
        rows = [r for r in attempts if r["arm"] == arm]
        explorers = [r for r in rows if r["slot"] == "explorer"]
        old = [r for r in explorers if r["old_in_menu"]]
        print(arm, *(k+"="+str(sum(r[arm+"_"+k] for r in paired)) for k in (
            "reachable", "offered", "reachable_pass", "offered_pass",
            "retests", "rejected_again", "rescued", "rescued_promoted",
            "missed_pass", "unreachable_pass", "blocked_pass", "declined_pass")))
        print("  rounds with a retest offered", len(old),
              "retest chosen", ratio([r["retest"] for r in old]),
              "free explorer slots", ratio([r["free_slot"] for r in explorers]))
        print("  rejected", ratio([r["rejected"] for r in rows]),
              "passed_unselected", sum(r["passed_unselected"] for r in rows),
              "anchor", ratio([r["rejected"] for r in rows if r["slot"] == "anchor"]),
              "explorer", ratio([r["rejected"] for r in explorers]),
              "final eligible", sum(r[arm+"_final_eligible"] for r in paired), "/", 2*len(paired),
              "final 0/1/2", *(sum(r[arm+"_final_eligible"] == n for r in paired) for n in range(3)))
        for stage in ("T01", "T02"):
            stage_rows = [r for r in rows if r["stage"] == stage]
            print(" ", stage, *(k+"="+str(sum(r[k] for r in stage_rows)) for k in
                               ("retest", "rescued", "rescued_promoted", "rejected", "passed_unselected")))
    print("MSE x 1000, lower is better. Base", fmean(r["base_mse"] for r in paired),
          "fixed", fmean(r["fixed_mse"] for r in paired))
    metrics = ("t01_mse", "final_validation_mse", "final_mse", "rule_final_mse",
               "delta_parent_mse", "delta_base_mse", "delta_fixed_mse")
    print("arm", *metrics)
    for arm in ARMS:
        print(arm, *(f"{fmean(r[arm+'_'+k] for r in paired):.6f}" for k in metrics))
    for a, b in SIMPLE:
        print(a+"-"+b, *(k+"_changed="+ratio([r[a+"_"+k] != r[b+"_"+k] for r in paired])
                         for k in ("t01_explorer", "t01", "t02_explorer", "final")))
        for k in ("rejected", "final_eligible", "final_mse"):
            delta = [r[a+"_"+k]-r[b+"_"+k] for r in paired]
            lower, tie = sum(x < 0 for x in delta), delta.count(0)
            print(" ", k, f"delta={fmean(delta):+.6f}",
                  f"lower/equal/higher={lower}/{tie}/{len(delta)-lower-tie}")
    print("Seed-paired differences. Verification is V minus U, permission is 1 minus 0.")
    print("Interaction = (V1-V0) - (U1-U0). Rejection is a count out of four per seed.")
    factorial(paired, ("error_rate", "retests", "rescued", "rescued_promoted", "missed_pass",
                       "rejected", "rejection_rate", "final_eligible", "final_mse", "rule_final_mse"))


def summary(paired, attempts, recall):
    recall_summary(recall)
    outcome_summary(paired, attempts, recall)
    print("Online costs. The post-hoc opportunity checks are outside the arm budgets.")
    print("arm equivalent_fits", *COSTS)
    for arm in ARMS:
        print(arm, *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits", *COSTS)))
    print("physical", "all arms", *(sum(r["physical_"+k] for r in paired) for k in COSTS))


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
    paired, attempts, recall = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("attempts", attempts), ("recall", recall)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, attempts, recall)


if __name__ == "__main__":
    main()
