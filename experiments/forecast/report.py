"""Audit prospective retest forecasts separately from realized MAT_05 decisions."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
ARMS = ("D", "P", "R")
STAGES = ("T00", "M00", "T01", "M01", "M01", "T02", "F")
ROUNDS = ("T01", "T02")
COSTS = ("calls", "requests", "retries", "tokens")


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


def add_fields(row, prefix, values):
    row.update({prefix+"_"+k: v for k, v in values.items()})


def transition(item):
    return item["parent"], item["model"]


def initial_rows(d, opportunities):
    """Record post-freeze training outcomes once per unique historical transition."""
    archive = d["archive"]["failures"]
    require(len(archive) == len(opportunities) > 0 and set(map(transition, archive)) == set(opportunities),
            "missing, duplicated or unexpected opportunity")
    rows = {}
    for previous in archive:
        key = transition(previous)
        old, new = previous["failures"], opportunities[key]["failures"]
        require(old and len(set(old)) == len(old), "invalid old failure")
        current = {k: "仍在" if k in new else "消失" for k in old}
        rows[key] = dict(seed=d["seed"], parent=key[0], model=key[1], feature=previous["feature"],
                         old_failures="|".join(old), new_failures="|".join(new),
                         added_failures="|".join(k for k in new if k not in old),
                         observed_conditions="|".join(k+"="+v for k, v in current.items()),
                         n_cleared=sum(v == "消失" for v in current.values()),
                         all_cleared=int(not set(old).intersection(new)),
                         actual="拒绝" if new else "通过", would_pass=int(not new))
    return rows


def round_rows(d, arm, i, opportunities, valid, test):
    """Score submitted trials only. The uniform reference uses the actual menu before selection."""
    path = d["arms"][arm]
    parent, choice = path["history"][i:i+2]
    pid, nid = path["proposal_ids"][i], path["steps"][i]
    p, n = d["proposals"][pid], d["nodes"][nid]
    anchor, pair = p["anchor"], p["pair"]
    names = {r["model"]: r["name"] for r in p["rows"]}
    menu = [k for k in names if k != anchor]
    old = [k for k in menu if (parent, k) in opportunities]
    passable = [k for k in old if not opportunities[parent, k]["failures"]]
    tag = f"{d['seed']}/{arm}/{p['stage']}"
    require(p["stage"] == ROUNDS[i] and n["stage"] == ("M01", "F")[i]
            and n["parent"] == p["parent"] == parent and (parent, anchor) not in opportunities
            and len(names) == len(p["rows"]) >= 2 and sorted(pair) == sorted(n["proposals"])
            and len(pair) == len(set(pair)) == 2 and set(pair) == {anchor, p["explorer"]}
            and set(pair) <= set(names), "inconsistent offers " + tag)
    eligible = [k for k in pair if not n["checks"][k]["failures"]]
    legal = eligible or [parent]
    selector = "M" if i else "R"
    rule = n["choices"]["R"]
    require(choice == n["choices"][selector] and choice in legal and rule in legal
            and valid[rule] == min(valid[k] for k in legal), "invalid decision " + tag)
    for slot in ("anchor", "explorer"):
        model = p[slot]
        failures = n["checks"][model]["failures"]
        retest = model in old
        if retest:
            post = opportunities[parent, model]
            require(slot == "explorer" and sorted(failures) == sorted(post["failures"]),
                    "post-freeze and online gates disagree " + tag)
        yield dict(seed=d["seed"], arm=arm, stage=p["stage"], parent=parent, proposal_id=pid,
                   node_id=nid, slot=slot, model=model, feature=names[model],
                   menu="|".join(menu), n_options=len(menu), offered=len(old), passable=len(passable),
                   uniform_retests=len(old)/len(menu) if slot == "explorer" else 0.,
                   uniform_rescues=len(passable)/len(menu) if slot == "explorer" else 0.,
                   retest=int(retest), rejected=int(bool(failures)), failures="|".join(failures),
                   rescued=int(retest and not failures), promoted=int(model == choice),
                   rescued_promoted=int(retest and model == choice),
                   passed_unselected=int(not failures and model != choice), eligible_count=len(eligible),
                   state=n["state"], choice=choice, rule_choice=rule,
                   validation_mse=valid[model], mse=test[model], delta_parent_mse=test[model]-test[parent],
                   expected="", follows_forecast="", judgment="", judgment_correct="", revision="")


def track_actions(arm, forecasts, explorers):
    """Count a repeated offer after rollback only once for coverage."""
    for (parent, model), row in forecasts.items():
        offered = [r for r in explorers if r["parent"] == parent and model in r["menu"].split("|")]
        tried = [r for r in offered if r["model"] == model]
        require(len(tried) <= 1, "repeated retest")
        add_fields(row, arm, dict(
            offered=int(bool(offered)), stages="|".join(r["stage"] for r in offered),
            retest=int(bool(tried)), retest_stage=tried[0]["stage"] if tried else "",
            rescued=tried[0]["rescued"] if tried else 0, promoted=tried[0]["promoted"] if tried else 0,
            missed_pass=int(row["would_pass"] and not tried)))


def score_prediction(prediction, row, chosen):
    conditions = prediction["conditions"]
    old = row["old_failures"].split("|")
    new = set(row["new_failures"].split("|"))
    expected = prediction["expected"]
    require(set(old) == set(conditions) and set(conditions.values()) <= {"消失", "仍在"}
            and expected in ("通过", "拒绝") and prediction["selected"] is chosen
            and prediction["feature"] == row["feature"], "invalid forecast")
    correct = sum(conditions[k] == ("仍在" if k in new else "消失") for k in old)
    gate_correct = expected == row["actual"]
    return dict(conditions="|".join(k+"="+conditions[k] for k in old),
                predicted_cleared=int(all(v == "消失" for v in conditions.values())),
                n_conditions=len(old), conditions_correct=correct,
                cleared_hits=sum(conditions[k] == "消失" and k not in new for k in old),
                all_conditions_correct=int(correct == len(old)), expected=expected,
                gate_correct=int(gate_correct), exact=int(gate_correct and correct == len(old)),
                selected=int(chosen), follows_forecast=int((expected == "通过") == chosen),
                basis=prediction["basis"])


def score_reviews(d, forecasts, explorers):
    predictions = {(p["stage"], *transition(p)): p for p in d["forecasts"]}
    revisions = {r["stage"]: r for r in d["revisions"]}
    require(len(predictions) == len(d["forecasts"]) and set(revisions) == set(ROUNDS)
            and len(d["revisions"]) == 2, "missing or repeated review")
    for row in forecasts.values():
        row.update(forecast_stage="", conditions="", predicted_cleared="", n_conditions="",
                   conditions_correct="", cleared_hits="", all_conditions_correct="", expected="", gate_correct="",
                   exact="", selected="", follows_forecast="", basis="", judgment="",
                   judgment_correct="", revision="", repeated_forecast="")
    for explorer in explorers:
        stage = explorer["stage"]
        offered = [(k, r) for k, r in forecasts.items() if stage in r["P_stages"].split("|")]
        positive = set()
        selected = None
        for key, row in offered:
            prediction = predictions.pop((stage, *key), None)
            require(prediction is not None, "missing forecast on offered old failure")
            chosen = key == transition(explorer)
            scores = score_prediction(prediction, row, chosen)
            if scores["expected"] == "通过":
                positive.add(key)
            if chosen:
                selected = scores
            # Keep the first forecast for unique-transition accuracy, with any second offer explicit.
            if row["forecast_stage"]:
                row["repeated_forecast"] = json.dumps(dict(stage=stage, **scores), ensure_ascii=False)
            else:
                row.update(forecast_stage=stage, **scores)
        if offered:
            explorer["follows_forecast"] = int(transition(explorer) in positive if positive else not selected)
        review = revisions[stage]
        require(review["model"] == explorer["model"] and review["previous"] is bool(explorer["retest"])
                and bool(selected) == bool(explorer["retest"])
                and review["judgment"] in ("吻合", "不符", "未复试")
                and "|".join(review["actual"]) == explorer["failures"], "inconsistent review")
        explorer.update(judgment=review["judgment"], revision=review["revision"])
        if selected:
            match = "吻合" if selected["exact"] else "不符"
            correct = int(match == review["judgment"])
            explorer.update(expected=selected["expected"], judgment_correct=correct)
            forecasts[transition(explorer)].update(judgment=review["judgment"],
                                                   judgment_correct=correct, revision=review["revision"])
    require(not predictions, "forecast on an unavailable candidate")


def add_arm(row, arm, d, candidates, forecasts, valid, test):
    path = d["arms"][arm]
    explorers = [r for r in candidates if r["slot"] == "explorer"]
    track_actions(arm, forecasts, explorers)
    if arm == "P":
        score_reviews(d, forecasts, explorers)
    parent, final = path["history"][1:]
    rule = explorers[1]["rule_choice"]
    retests = sum(r["retest"] for r in explorers)
    rescued = sum(r["rescued"] for r in explorers)
    offered = [r for r in forecasts.values() if r[arm+"_offered"]]
    metrics = dict(
        offered=len(offered), offered_pass=sum(r["would_pass"] for r in offered),
        retests=retests, rescued=rescued, rejected_again=retests-rescued,
        rescued_promoted=sum(r["rescued_promoted"] for r in explorers),
        missed_pass=row["passable"]-rescued,
        uniform_retests=sum(r["uniform_retests"] for r in explorers),
        uniform_rescues=sum(r["uniform_rescues"] for r in explorers),
        rejected=sum(r["rejected"] for r in candidates),
        passed_unselected=sum(r["passed_unselected"] for r in candidates),
        t01_explorer=explorers[0]["model"], t01=parent, t01_mse=test[parent],
        t02_explorer=explorers[1]["model"], final=final, final_status=explorers[1]["state"],
        final_eligible=explorers[1]["eligible_count"], final_validation_mse=valid[final],
        final_mse=test[final], delta_parent_mse=test[final]-test[parent],
        delta_base_mse=test[final]-test["base"], delta_fixed_mse=test[final]-test["loading+overlap"],
        rule_final=rule, rule_final_mse=test[rule], logical_fits=path["logical_fits"])
    require(retests == sum(r[arm+"_retest"] for r in forecasts.values())
            and rescued == sum(r[arm+"_rescued"] for r in forecasts.values()),
            "inconsistent opportunity count")
    add_fields(row, arm, metrics)


def split_rows(d, opportunities):
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(d["arms"]) == set(ARMS), "incomplete arms")
    forecasts = initial_rows(d, opportunities)
    row = dict(seed=d["seed"], split=d["split"], archived_pairs=len(forecasts),
               passable=sum(r["would_pass"] for r in forecasts.values()),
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
        candidates = [r for i in range(2) for r in round_rows(d, arm, i, opportunities, valid, test)]
        require(len({"base", *(r["model"] for r in candidates)}) == 5, "repeated candidate")
        add_arm(row, arm, d, candidates, forecasts, valid, test)
        add_fields(row, arm, cost([calls[k] for k in ids]))
        attempts.extend(candidates)
        used.update(ids)
    require(used == set(calls), "unaccounted model calls")
    add_fields(row, "physical", cost(list(calls.values())))
    return row, attempts, list(forecasts.values())


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(30, 40)) and not data.get("failures"),
            "incomplete run")
    by_seed = {d["seed"]: {} for d in records}
    for item in data["opportunities"]:
        seed, key = item["seed"], transition(item)
        require(seed in by_seed and key not in by_seed[seed], "unexpected or duplicated opportunity")
        by_seed[seed][key] = item
    paired, attempts, forecasts = [], [], []
    for d in records:
        row, candidates, predictions = split_rows(d, by_seed[d["seed"]])
        paired.append(row)
        attempts.extend(candidates)
        forecasts.extend(predictions)
    return paired, attempts, forecasts


def ratio(values):
    return f"{sum(values)}/{len(values)}" if values else "n/a"


def fraction(count, total):
    return f"{count}/{total}" if total else "n/a"


def forecast_summary(forecasts, attempts):
    predicted = [r for r in forecasts if r["forecast_stage"]]
    cleared = [r for r in forecasts if r["all_cleared"]]
    print("Unique historical failures", len(forecasts), "all old reasons cleared", len(cleared),
          "but newly rejected", sum(not r["would_pass"] for r in cleared))
    print("P first forecasts per transition", len(predicted), "additional offers",
          sum(bool(r["repeated_forecast"]) for r in forecasts))
    for label, rows in (("all forecasted", predicted),
                        ("selected", [r for r in predicted if r["selected"]]),
                        ("unselected", [r for r in predicted if not r["selected"]])):
        correct = sum(r["conditions_correct"] for r in rows)
        count = sum(r["n_conditions"] for r in rows)
        cleared_total = sum(r["n_cleared"] for r in rows)
        hits = sum(r["cleared_hits"] for r in rows)
        print(label, "old conditions", fraction(correct, count),
              "cleared recall", fraction(hits, cleared_total),
              "persisted recall", fraction(correct-hits, count-cleared_total),
              "whole set", ratio([r["all_conditions_correct"] for r in rows]),
              "gate", ratio([r["gate_correct"] for r in rows]),
              "always reject", ratio([not r["would_pass"] for r in rows]),
              "joint", ratio([r["exact"] for r in rows]))
    for truth in ("通过", "拒绝"):
        print("gate recall", truth, ratio([r["gate_correct"] for r in predicted if r["actual"] == truth]))
    for expected in ("通过", "拒绝"):
        group = [r for r in predicted if r["expected"] == expected]
        print("predicted", expected, "selected", ratio([r["selected"] for r in group]),
              "actually passed", ratio([r["would_pass"] for r in group]))
    print("Decision agrees with gate forecast by candidate",
          ratio([r["follows_forecast"] for r in predicted]))
    explorers = [r for r in attempts if r["arm"] == "P" and r["slot"] == "explorer"]
    print("Rounds selecting any predicted pass, or avoiding all if none predicted pass",
          ratio([r["follows_forecast"] for r in explorers if r["offered"]]))
    tried = [r for r in explorers if r["retest"]]
    print("Online reviews of actual retests only: judgment correct", ratio([r["judgment_correct"] for r in tried]),
          "judged match", sum(r["judgment"] == "吻合" for r in tried),
          "judged mismatch", sum(r["judgment"] == "不符" for r in tried),
          "marked untried", sum(r["judgment"] == "未复试" for r in tried))
    print("Non-retests marked as such", ratio([r["judgment"] == "未复试" for r in explorers if not r["retest"]]))


def outcome_summary(paired, forecasts):
    passable = [r for r in forecasts if r["would_pass"]]
    print("Post-freeze gate: passable historical transitions", len(passable), "/", len(forecasts))
    print("Uniform expectations condition on each visited menu. They do not simulate later parents.")
    for arm in ARMS:
        tried = [r for r in forecasts if r[arm+"_retest"]]
        print(arm, "offered passable", ratio([r[arm+"_offered"] for r in passable]),
              "rescued/passable", ratio([r[arm+"_rescued"] for r in passable]),
              "rescued/tried", ratio([r[arm+"_rescued"] for r in tried]),
              *(k+"="+str(sum(r[arm+"_"+k] for r in paired)) for k in
                ("rejected_again", "rescued_promoted", "missed_pass", "rejected", "passed_unselected")))
        print("  expected if uniform, retests", f"{sum(r[arm+'_uniform_retests'] for r in paired):.4f}",
              "passing retests", f"{sum(r[arm+'_uniform_rescues'] for r in paired):.4f}")
    print("Holdout MSE x 1000, lower is better. Base", fmean(r["base_mse"] for r in paired),
          "fixed", fmean(r["fixed_mse"] for r in paired))
    metrics = ("t01_mse", "final_validation_mse", "final_mse", "rule_final_mse",
               "delta_parent_mse", "delta_base_mse", "delta_fixed_mse")
    print("arm", *metrics)
    for arm in ARMS:
        print(arm, *(f"{fmean(r[arm+'_'+k] for r in paired):.6f}" for k in metrics))
    for a, b in (("P", "D"), ("P", "R"), ("D", "R")):
        print(a+"-"+b, *(k+"_changed="+ratio([r[a+"_"+k] != r[b+"_"+k] for r in paired])
                         for k in ("t01_explorer", "t01", "t02_explorer", "final")))
        for k in ("rescued", "rescued_promoted", "rejected_again", "rejected", "final_mse"):
            delta = [r[a+"_"+k]-r[b+"_"+k] for r in paired]
            lower, tie = sum(x < 0 for x in delta), delta.count(0)
            print(" ", k, f"delta={fmean(delta):+.6f}",
                  f"lower/equal/higher={lower}/{tie}/{len(delta)-lower-tie}")


def summary(paired, attempts, forecasts):
    outcome_summary(paired, forecasts)
    forecast_summary(forecasts, attempts)
    print("Online costs only. Post-freeze diagnostics are excluded.")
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
    paired, attempts, forecasts = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("attempts", attempts), ("forecasts", forecasts)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, attempts, forecasts)


if __name__ == "__main__":
    main()
