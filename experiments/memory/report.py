"""Reconstruct cross-band rejection counts, retests and outcomes from the public trial."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
ARMS = ("N", "H", "M", "R")
STAGES = ("T00", "M00", "T01", "M01", "M01", "T02", "F")
FEATURES = ("loading", "overlap", "interface", "radial")
CONTRASTS = (("M", "N"), ("M", "H"), ("H", "N"), ("M", "R"), ("H", "R"), ("N", "R"))
COSTS = ("calls", "requests", "retries", "tokens")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cost(calls):
    attempts = [a for c in calls for a in c["attempts"]]
    require(all(1 <= len(c["attempts"]) <= 2 for c in calls), "invalid attempt count")
    require(all(0 < a["input_tokens"] <= 8192 and 0 < a["output_tokens"] <= 512 for a in attempts),
            "invalid token count")
    return dict(calls=len(calls), requests=len(attempts), retries=len(attempts)-len(calls),
                tokens=sum(a["input_tokens"] + a["output_tokens"] for a in attempts))


def add_cost(row, prefix, calls):
    row.update({prefix+"_"+k: v for k, v in cost(calls).items()})


def available(parent, seen):
    prior = set() if parent == "base" else set(parent.split("+"))
    models = {}
    for feature in FEATURES:
        if feature not in prior:
            model = "+".join(k for k in FEATURES if k in prior or k == feature)
            if model not in seen:
                models[feature] = model
    return models


def check_decision(d, arm, i, seen, valid):
    """Check training-only decisions before reading candidate holdout scores."""
    path = d["arms"][arm]
    parent, chosen = path["history"][i:i+2]
    p = d["proposals"][path["proposal_ids"][i]]
    n = d["nodes"][path["steps"][i]]
    tag = f"{d['seed']}/{arm}/{p['stage']}"
    options = available(parent, seen)
    signals = d["summary"][parent]["signals"]
    ordered = sorted(options, key=lambda f: (-signals[f], FEATURES.index(f)))
    ranked = [options[f] for f in ordered]
    pair = p["pair"]
    require(p["stage"] == ("T01", "T02")[i] and n["stage"] == ("M01", "F")[i]
            and parent == n["parent"] == p["parent"]
            and len(options) == len(p["rows"]) >= 2
            and {r["name"]: r["model"] for r in p["rows"]} == options
            and sorted(pair) == sorted(n["proposals"]) and set(pair) <= set(ranked)
            and len(pair) == len(set(pair)) == 2 and set(pair) == {p["anchor"], p["explorer"]}
            and ranked[0] == p["anchor"], "invalid proposal " + tag)
    if arm == "R":
        require(p["explorer"] == ranked[1], "invalid residual control " + tag)
    else:
        call = path["calls"][2 if i == 0 else 5]
        action = d["calls"][call]["action"]
        require(options[action["explore"]] == p["explorer"], "unmatched proposal call " + tag)
    legal = [k for k in pair if not n["checks"][k]["failures"]] or [parent]
    state = "rollback" if legal == [parent] else "single" if len(legal) == 1 else "free"
    selector = "R" if i == 0 or arm == "R" else "M"
    rule = n["choices"]["R"]
    require(set(n["eligible"] or [parent]) == set(legal) and n["state"] == state
            and chosen == n["choices"][selector] and chosen in legal
            and rule in legal and valid[rule] == min(valid[k] for k in legal), "bad choice " + tag)
    if selector == "M":
        final = path["calls"][-1]
        require(n["calls"]["M"] == final and d["calls"][final]["action"]["artifact"] == chosen,
                "unmatched final choice " + tag)
    return p, n, ranked


def candidate_rows(d, arm, i, proposal, node, ranked, old, valid, test):
    path = d["arms"][arm]
    parent, chosen = path["history"][i:i+2]
    names = {r["model"]: r["name"] for r in proposal["rows"]}
    rest = [k for k in names if k != proposal["anchor"]]
    for slot in ("anchor", "explorer"):
        model = proposal[slot]
        menu = [model] if slot == "anchor" else rest
        n_old = sum((parent, k) in old for k in menu)
        previous = old.get((parent, model))
        retest = previous is not None
        failures = node["checks"][model]["failures"]
        rejected = bool(failures)
        promoted = chosen == model
        yield dict(seed=d["seed"], arm=arm, stage=proposal["stage"], parent=parent,
                   proposal_id=path["proposal_ids"][i], node_id=path["steps"][i],
                   slot=slot, model=model, feature=names[model], residual_rank=ranked.index(model)+1,
                   menu="|".join(menu), n_options=len(menu), free_slot=int(len(menu) > 1),
                   old_options=n_old, mixed_menu=int(0 < n_old < len(menu)),
                   rejected=int(rejected), failures="|".join(failures), retest=int(retest),
                   old_failures="|".join(previous["failures"]) if retest else "",
                   rejected_again=int(retest and rejected), rescued=int(retest and not rejected),
                   promoted=int(promoted), rescued_promoted=int(retest and promoted),
                   state=node["state"], choice=chosen, rule_choice=node["choices"]["R"],
                   validation_mse=valid[model], validation_delta=valid[model]-valid[parent],
                   parent_mse=test[parent], mse=test[model], delta_parent_mse=test[model]-test[parent])


def add_outcomes(row, arm, path, candidates, valid, test):
    """Each path spends four candidate slots, including both mandatory anchors."""
    parent, final = path["history"][1:]
    rule = candidates[-1]["rule_choice"]
    anchors = [r for r in candidates if r["slot"] == "anchor"]
    explorers = [r for r in candidates if r["slot"] == "explorer"]
    require(len(anchors) == len(explorers) == 2, "missing candidate slots")
    rejected = sum(r["rejected"] for r in candidates)
    metrics = dict(
        rejected=rejected, rejection_rate=rejected/4,
        anchor_rejected=sum(r["rejected"] for r in anchors),
        explorer_rejected=sum(r["rejected"] for r in explorers),
        free_slots=sum(r["free_slot"] for r in explorers),
        retests=sum(r["retest"] for r in candidates),
        rejected_again=sum(r["rejected_again"] for r in candidates),
        rescued=sum(r["rescued"] for r in candidates),
        rescued_promoted=sum(r["rescued_promoted"] for r in candidates),
        t01_explorer=explorers[0]["model"], t01=parent, t01_mse=test[parent],
        t02_explorer=explorers[1]["model"], final=final, final_status=candidates[-1]["state"],
        final_validation_mse=valid[final], final_mse=test[final],
        delta_parent_mse=test[final]-test[parent], delta_base_mse=test[final]-test["base"],
        delta_fixed_mse=test[final]-test["loading+overlap"],
        rule_final=rule, rule_final_mse=test[rule], logical_fits=path["logical_fits"])
    row.update({arm+"_"+k: v for k, v in metrics.items()})


def split_rows(d, memory):
    paths, calls = d["arms"], d["calls"]
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(paths) == set(ARMS), "incomplete arms")
    old = {(r["parent"], r["model"]): r for r in d["archive"]["failures"]}
    require(memory["split"] == d["split"] and d["archive"]["failures"] == memory["failures"]
            and d["archive"]["lesson"] == memory["lesson"]
            and len(old) == len(memory["failures"]) > 0, "mismatched source archive")
    row = dict(seed=d["seed"], split=d["split"], archived_pairs=len(old),
               base_mse=test["base"], fixed_mse=test["loading+overlap"])
    attempts = []
    usage = Counter()
    for arm in ARMS:
        path = paths[arm]
        ids = path["calls"]
        require(tuple(calls[k]["stage"] for k in ids) == (() if arm == "R" else STAGES)
                and len(ids) == len(set(ids)) and path["logical_fits"] == 110
                and len(path["steps"]) == len(path["proposal_ids"]) == 2
                and len(path["history"]) == 3 and path["history"][0] == "base",
                f"invalid budget at {d['seed']}/{arm}")
        seen = {"base"}
        candidates = []
        for i in range(2):
            p, n, ranks = check_decision(d, arm, i, seen, valid)
            candidates.extend(candidate_rows(d, arm, i, p, n, ranks, old, valid, test))
            seen.update(p["pair"])
        require(len(seen) == 5, "repeated candidate")
        attempts.extend(candidates)
        add_outcomes(row, arm, path, candidates, valid, test)
        add_cost(row, arm, [calls[k] for k in ids])
        usage.update(ids)
    require(set(usage) == set(calls), "unaccounted model call")
    add_cost(row, "physical", list(calls.values()))
    add_cost(row, "shared", [calls[k] for k, n in usage.items() if n > 1])
    add_cost(row, "memory", [memory])
    for left, right in CONTRASTS:
        prefix = left+"_vs_"+right+"_"
        row[prefix+"delta_rejected"] = row[left+"_rejected"] - row[right+"_rejected"]
        row[prefix+"delta_rate"] = row[prefix+"delta_rejected"]/4
        row[prefix+"delta_mse"] = row[left+"_final_mse"] - row[right+"_final_mse"]
    return row, attempts


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    lessons = sorted(data["memory"]["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == [d["seed"] for d in lessons] == list(range(30, 40))
            and not data.get("failures") and not data["memory"].get("failures"), "incomplete run")
    paired, attempts = [], []
    for record, lesson in zip(records, lessons):
        row, candidates = split_rows(record, lesson)
        paired.append(row)
        attempts.extend(candidates)
    return paired, attempts


def ratio(values):
    return f"{sum(values)}/{len(values)}" if values else "n/a"


def contrast(deltas):
    wins = sum(x < 0 for x in deltas)
    ties = deltas.count(0)
    return f"delta={fmean(deltas):+.6f} W/T/L={wins}/{ties}/{len(deltas)-wins-ties}"


def rejection_summary(paired, attempts):
    print("Primary: rejected trials per 4 submitted. Deltas are left minus right, lower is better.")
    print("Retests match both old parent and model. R always follows residual rank.")
    for arm in ARMS:
        rows = [r for r in attempts if r["arm"] == arm]
        print(arm, "rejected", ratio([r["rejected"] for r in rows]),
              f"mean/4={fmean(r[arm+'_rejected'] for r in paired):.3f}",
              f"rate={fmean(r[arm+'_rejection_rate'] for r in paired):.1%}")
        for slot in ("anchor", "explorer"):
            selected = [r for r in rows if r["slot"] == slot]
            repeats = [r for r in selected if r["retest"]]
            print(" ", slot, "rejected", ratio([r["rejected"] for r in selected]),
                  "retested", ratio([r["retest"] for r in selected]),
                  "rejected_again", sum(r["rejected_again"] for r in repeats),
                  "now_passed", sum(r["rescued"] for r in repeats),
                  "now_selected", sum(r["rescued_promoted"] for r in repeats))
        free = [r for r in rows if r["free_slot"]]
        mixed = [r for r in rows if r["mixed_menu"]]
        print("  >1 possible explorer", len(free), "rejected", ratio([r["rejected"] for r in free]),
              "retested when a fresh AND a failed option existed", ratio([r["retest"] for r in mixed]))
    for a, b in CONTRASTS:
        delta = [r[a+"_rejected"] - r[b+"_rejected"] for r in paired]
        print(a+"-"+b, contrast(delta), f"rate_delta={100*fmean(delta)/4:+.2f}pp",
              *(slot+"="+format(fmean(r[a+"_"+slot+"_rejected"]-r[b+"_"+slot+"_rejected"]
                                       for r in paired), "+.3f") for slot in ("anchor", "explorer")))


def proposal_summary(paired, attempts):
    """Separate whole-trajectory differences from decisions on common menus."""
    lookup = {(r["seed"], r["arm"], r["stage"], r["slot"]): r for r in attempts}
    print("Proposals changed across all paths, then on equal parents, anchors and ordered menus.")
    for a, b in CONTRASTS:
        for stage in ("T01", "T02"):
            changed, matched, delta = [], [], []
            for row in paired:
                seed = row["seed"]
                left, right = [lookup[seed, k, stage, "explorer"] for k in (a, b)]
                anchors = [lookup[seed, k, stage, "anchor"]["model"] for k in (a, b)]
                changed.append(anchors[0] != anchors[1] or left["model"] != right["model"])
                if (left["parent"] == right["parent"] and anchors[0] == anchors[1]
                        and left["menu"] == right["menu"] and left["free_slot"]):
                    matched.append(left["model"] != right["model"])
                    delta.append(left["rejected"] - right["rejected"])
            print(a+"-"+b, stage, "pair_changed", ratio(changed), "matched_free_changed", ratio(matched),
                  "matched_explorer_rejections", contrast(delta) if delta else "n/a")


def outcome_summary(paired):
    print("Secondary: holdout MSE x 1000. Lower is better.")
    print("base", fmean(r["base_mse"] for r in paired), "fixed", fmean(r["fixed_mse"] for r in paired))
    print("arm T01 final_validation final_holdout rule_final_holdout F_free F_single F_rollback")
    for arm in ARMS:
        metrics = ("t01_mse", "final_validation_mse", "final_mse", "rule_final_mse")
        print(arm, *(f"{fmean(r[arm+'_'+k] for r in paired):.6f}" for k in metrics),
              *(sum(r[arm+"_final_status"] == s for r in paired) for s in ("free", "single", "rollback")))
        if arm != "R":
            print("  Meta differed from rule on free F nodes",
                  ratio([r[arm+"_final"] != r[arm+"_rule_final"] for r in paired
                         if r[arm+"_final_status"] == "free"]))
        for label in ("base", "parent", "fixed"):
            print("  vs", label, contrast([r[arm+"_delta_"+label+"_mse"] for r in paired]))
    for a, b in CONTRASTS:
        changed = [r[a+"_final"] != r[b+"_final"] for r in paired]
        print(a+"-"+b, "final_changed", ratio(changed),
              contrast([r[a+"_final_mse"] - r[b+"_final_mse"] for r in paired]),
              "fixed final selector", contrast([r[a+"_rule_final_mse"] - r[b+"_rule_final_mse"]
                                                for r in paired]))


def cost_summary(paired):
    print("Logical path costs. Shared counts are a subset of online physical calls.")
    print("arm equivalent_fits", *COSTS)
    for arm in ARMS:
        print(arm, *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits", *COSTS)))
    for k in COSTS:
        logical = sum(r[a+"_"+k] for r in paired for a in ARMS)
        actual, shared, offline = [sum(r[prefix+"_"+k] for r in paired)
                                   for prefix in ("physical", "shared", "memory")]
        print(k, "logical", logical, "physical_online", actual, "shared", shared,
              "saved", logical-actual, "offline_memory", offline, "total_physical", actual+offline)


def summary(paired, attempts):
    rejection_summary(paired, attempts)
    proposal_summary(paired, attempts)
    outcome_summary(paired)
    cost_summary(paired)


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
    paired, attempts = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("attempts", attempts)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, attempts)


if __name__ == "__main__":
    main()
