"""Rebuild the four live arms, including missed opportunities and actual reviews."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from experiments.forecast.report import (
    STAGES, ROUNDS, COSTS, add_fields, cost, fraction, initial_rows, ratio, render, require,
    round_rows, score_prediction, transition,
)

from .policy import ARMS, HERE, SITES, match, measure, site, status

CONTRASTS = (("C1", "C0"), ("N1", "N0"), ("N0", "C0"), ("N1", "C1"))


def track_actions(forecasts, explorers):
    """Retain every archived transition even if the chosen parent never made it available."""
    for (parent, model), row in forecasts.items():
        offered = [r for r in explorers if r["parent"] == parent and model in r["menu"].split("|")]
        tried = [r for r in offered if r["model"] == model]
        require(len(tried) <= 1, "repeated retest")
        row.update(offered=int(bool(offered)), stages="|".join(r["stage"] for r in offered),
                   retest=int(bool(tried)), retest_stage=tried[0]["stage"] if tried else "",
                   rescued=tried[0]["rescued"] if tried else 0, promoted=tried[0]["promoted"] if tried else 0,
                   missed_pass=int(row["would_pass"] and not tried))


REVIEW_FIELDS = ("judgment", "true_judgment", "judgment_correct", "error_site", "true_site",
                 "site_correct", "detected", "localized", "feedback_given", "revision")
PREDICTION_FIELDS = ("conditions", "predicted_cleared", "n_conditions", "conditions_correct",
                     "cleared_hits", "all_conditions_correct", "expected", "gate_correct",
                     "exact", "selected", "follows_forecast", "basis", "numbers", "measured",
                     "measured_minus_forecast")


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def numeric_scores(arm, prediction, opportunity):
    """Keep the two units separate. Reconstruct errors even when no feedback was sent."""
    numbers = prediction["numbers"]
    codes = prediction["conditions"]
    require(set(numbers) == (set(codes) if arm.startswith("N") else set()), "wrong numeric forecast")
    measured = measure(codes, opportunity["evidence"])
    residuals = {}
    for code, values in numbers.items():
        actual = measured[code]
        require(set(values) == set(actual) and status(code, values) == codes[code], "incomplete error components")
        residuals[code] = {k: actual[k]-values[k] for k in values}
    return dict(numbers=pack(numbers) if numbers else "", measured=pack(measured),
                measured_minus_forecast=pack(residuals) if residuals else "")


def check_review(arm, review, explorer, selected):
    """Only an executed old experiment can confirm, contradict or localize a prior forecast."""
    prediction = review["prediction"]
    failures = review["actual"]
    tested = selected is not None
    require(review["model"] == explorer["model"] and review["previous"] is tested
            and bool(explorer["retest"]) == tested and (prediction is not None) == tested
            and "|".join(failures) == explorer["failures"]
            and review["judgment"] in ("吻合", "不符", "未复试")
            and review["error_site"] in SITES
            and review["revision"].strip(), "inconsistent review")
    assisted = tested and arm.endswith("1")
    require(isinstance(review["feedback"], dict) if assisted else review["feedback"] is None,
            "unexpected feedback")
    judgment, location = match(prediction, failures), site(prediction, failures)
    accurate = int(review["judgment"] == judgment)
    correct_site = int(review["error_site"] == location)
    mistake = judgment == "不符"
    if tested:
        require(selected["exact"] == int(not mistake), "review used a different forecast")
    return dict(judgment=review["judgment"], true_judgment=judgment,
                judgment_correct=accurate if tested else "", error_site=review["error_site"],
                true_site=location, site_correct=correct_site if tested else "",
                detected=accurate if mistake else "", localized=accurate*correct_site if mistake else "",
                feedback_given=int(assisted), revision=review["revision"])


def score_reviews(d, arm, forecasts, opportunities, candidates):
    plans, updates = d["forecasts"][arm], d["revisions"][arm]
    predictions = {(p["stage"], *transition(p)): p for p in plans}
    revisions = {r["stage"]: r for r in updates}
    require(len(predictions) == len(plans) and set(revisions) == set(ROUNDS) and len(updates) == 2,
            "missing or repeated review")
    for row in forecasts.values():
        row.update(forecast_stage="", repeated_forecast="")
        row.update(dict.fromkeys((*PREDICTION_FIELDS, *REVIEW_FIELDS), ""))
    for candidate in candidates:
        candidate.update(dict.fromkeys((*PREDICTION_FIELDS, *REVIEW_FIELDS), ""))
        if candidate["slot"] == "anchor":
            continue
        stage = candidate["stage"]
        review = revisions[stage]
        selected = None
        positive = set()
        for key, row in forecasts.items():
            if stage not in row["stages"].split("|"):
                continue
            pred = predictions.pop((stage, *key), None)
            require(pred is not None, "missing forecast on offered failure")
            chosen = transition(candidate) == key
            scores = score_prediction(pred, row, chosen)
            scores.update(numeric_scores(arm, pred, opportunities[key]))
            if scores["expected"] == "通过":
                positive.add(key)
            if chosen:
                require({k:v for k,v in pred.items() if k != "selected"} == review["prediction"],
                        "retrospective alteration")
                selected = scores
                candidate.update(scores)
            if row["forecast_stage"]:
                # Coverage counts a unique transition once. Attempt rows retain the exact forecast used.
                row["repeated_forecast"] = pack(dict(stage=stage, **scores))
            else:
                row.update(forecast_stage=stage, **scores)
        if candidate["offered"]:
            candidate["follows_forecast"] = int(transition(candidate) in positive if positive else not selected)
        outcome = check_review(arm, review, candidate, selected)
        candidate.update(outcome)
        if selected is not None:
            forecasts[transition(candidate)].update(outcome)
    require(not predictions, "forecast on an unavailable option")


def review_counts(explorers):
    tried = [r for r in explorers if r["retest"]]
    errors = [r for r in tried if not r["exact"]]
    return dict(errors=len(errors), detected=sum(r["detected"] for r in errors),
                localized=sum(r["localized"] for r in errors),
                false_alarms=sum(r["exact"] and r["judgment"] == "不符" for r in tried),
                untried_claims=sum(not r["retest"] and r["judgment"] != "未复试" for r in explorers),
                judgments_correct=sum(r["judgment_correct"] for r in tried),
                feedback_given=sum(r["feedback_given"] for r in explorers),
                revisions=sum(bool(r["revision"].strip()) for r in explorers))


def add_arm(row, arm, d, candidates, forecasts, opportunities, valid, test):
    path = d["arms"][arm]
    explorers = [r for r in candidates if r["slot"] == "explorer"]
    track_actions(forecasts, explorers)
    score_reviews(d, arm, forecasts, opportunities, candidates)
    parent, final = path["history"][1:]
    rule = explorers[1]["rule_choice"]
    retests = sum(r["retest"] for r in explorers)
    rescued = sum(r["rescued"] for r in explorers)
    offered = [r for r in forecasts.values() if r["offered"]]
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
    require(retests == sum(r["retest"] for r in forecasts.values())
            and rescued == sum(r["rescued"] for r in forecasts.values()),
            "inconsistent opportunity count")
    metrics.update(review_counts(explorers))
    add_fields(row, arm, metrics)


def split_rows(d, opportunities):
    valid = {k: v["mse"] for k, v in d["summary"].items()}
    test = {k: v["mse"] for k, v in d["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(d["arms"]) == set(ARMS), "incomplete arms")
    archive = initial_rows(d, opportunities)
    row = dict(seed=d["seed"], split=d["split"], archived_pairs=len(archive),
               passable=sum(r["would_pass"] for r in archive.values()),
               base_mse=test["base"], fixed_mse=test["loading+overlap"])
    attempts, results, used = [], [], set()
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
        forecasts = {k: dict(arm=arm, **v) for k, v in archive.items()}
        add_arm(row, arm, d, candidates, forecasts, opportunities, valid, test)
        results.extend(forecasts.values())
        add_fields(row, arm, cost([calls[k] for k in ids]))
        attempts.extend(candidates)
        used.update(ids)
    require(used == set(calls), "unaccounted model calls")
    add_fields(row, "physical", cost(list(calls.values())))
    return row, attempts, results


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


def numeric_mae(rows):
    """Separate whole-panel MSE x 1000 from subgroup percentage points."""
    groups = {"gain": [], "region": []}
    for row in rows:
        if not row["measured_minus_forecast"]:
            continue
        for code, residuals in json.loads(row["measured_minus_forecast"]).items():
            groups["gain" if code == "gain" else "region"].append(residuals)
    result = {}
    for group, values in groups.items():
        result[group] = {"n": len(values)}
        fields = ("delta", "worse", "sd") if group == "gain" else ("delta", "worse")
        for key in fields:
            result[group][key] = fmean(abs(v[key]) for v in values) if values else None
    return result


def first_round_pairs(attempts, family):
    """Same pre-feedback explorer and complete selected forecast. Exclude divergent histories."""
    require(family in ("C", "N"), "unknown family")
    fields = ("seed", "parent", "model", "menu", "retest", "conditions", "expected", "basis", "numbers")
    group = [r for r in attempts if r["stage"] == "T01" and r["slot"] == "explorer"]
    def index(arm):
        return {tuple(r[k] for k in fields): r for r in group if r["arm"] == arm}
    left, right = index(family+"0"), index(family+"1")
    result = [(r, right[k]) for k, r in left.items() if k in right]
    require(all(a["true_site"] == b["true_site"] for a, b in result), "different paired outcomes")
    return result


def review_summary(arm, explorers):
    tried = [r for r in explorers if r["retest"]]
    outcomes = review_counts(explorers)
    errors = outcomes["errors"]
    print(arm, "review judgments", fraction(outcomes["judgments_correct"], len(tried)),
          "mistakes detected", fraction(outcomes["detected"], errors),
          "also localized", fraction(outcomes["localized"], errors),
          "correct mislabeled wrong", fraction(outcomes["false_alarms"], len(tried)-errors),
          "non-retest mislabeled", fraction(outcomes["untried_claims"], len(explorers)-len(tried)),
          "feedback", outcomes["feedback_given"], "revision texts", outcomes["revisions"])
    print("  true errors", [(r["seed"], r["stage"], r["true_site"], r["judgment"], r["error_site"])
                            for r in tried if not r["exact"]])


def forecast_summary(arm, forecasts, explorers):
    predicted = [r for r in forecasts if r["forecast_stage"]]
    selected = [r for r in explorers if r["retest"]]
    print(arm, "unique archived outcomes", len(forecasts), "forecasted", len(predicted),
          "additional offers", sum(bool(r["repeated_forecast"]) for r in forecasts))
    for label, rows in (("first forecast per offered transition", predicted), ("actual retests", selected)):
        print(" ", label, "old conditions",
              fraction(sum(r["conditions_correct"] for r in rows), sum(r["n_conditions"] for r in rows)),
              "gate", ratio([r["gate_correct"] for r in rows]), "joint", ratio([r["exact"] for r in rows]),
              "contradictions", sum(r["expected"] == "通过" and not r["predicted_cleared"] for r in rows))
        if arm.startswith("N"):
            print("    MAE", numeric_mae(rows))
    print("  cleared conditions recognized",
          fraction(sum(r["cleared_hits"] for r in predicted), sum(r["n_cleared"] for r in predicted)))
    print("  passing old experiments (seed, candidate, forecast, tried, retained)",
          [(r["seed"], r["model"], r["expected"], r["retest"], r["promoted"])
           for r in forecasts if r["would_pass"]])


def outcome_summary(paired):
    print("Holdout MSE x 1000, lower is better. Base", fmean(r["base_mse"] for r in paired),
          "fixed", fmean(r["fixed_mse"] for r in paired))
    for arm in ARMS:
        def total(key):
            return sum(r[arm+"_"+key] for r in paired)
        print(arm, "rescued/passable", fraction(total("rescued"), sum(r["passable"] for r in paired)),
              "rescued/tried", fraction(total("rescued"), total("retests")),
              *(k+"="+str(total(k)) for k in ("offered_pass", "rejected_again", "rescued_promoted",
                                             "missed_pass", "rejected", "passed_unselected")),
              "conditional uniform hits", total("uniform_rescues"))
        print("  ", *(k+f"={total(k)/len(paired):.6f}" for k in
                     ("t01_mse", "final_validation_mse", "final_mse", "rule_final_mse")))
    for a, b in CONTRASTS:
        print(a+"-"+b, *(k+"_changed="+ratio([r[a+"_"+k] != r[b+"_"+k] for r in paired])
                         for k in ("t01_explorer", "t01", "t02_explorer", "final")))
        for key in ("rescued", "rescued_promoted", "rejected_again", "final_mse"):
            delta = [r[a+"_"+key]-r[b+"_"+key] for r in paired]
            lower, tie = sum(x < 0 for x in delta), delta.count(0)
            print(" ", key, f"delta={fmean(delta):+.6f}",
                  f"lower/equal/higher={lower}/{tie}/{len(delta)-lower-tie}")


def summary(paired, attempts, forecasts):
    outcome_summary(paired)
    for arm in ARMS:
        explorers = [r for r in attempts if r["arm"] == arm and r["slot"] == "explorer"]
        review_summary(arm, explorers)
        forecast_summary(arm, [r for r in forecasts if r["arm"] == arm], explorers)
    for family in ("C", "N"):
        matched = first_round_pairs(attempts, family)
        errors = [(a, b) for a, b in matched if a["true_judgment"] == "不符"]
        print(family, "T01 matched", len(matched), "tested", sum(a["retest"] for a, _ in matched),
              "wrong", len(errors))
        # Follow matched errors into the next round, including unselected forecasts.
        # A second round can have no historical failure on the menu.
        seeds = {a["seed"] for a, _ in errors}
        later = [r for r in attempts if r["seed"] in seeds and r["stage"] == "T02"
                 and r["arm"].startswith(family) and r["slot"] == "explorer"]
        pairs = {r["seed"]: r for r in later if r["arm"].endswith("0")}
        print("  T02 exploration changed after paired first error",
              [r["seed"] for r in later if r["arm"].endswith("1") and r["model"] != pairs[r["seed"]]["model"]])
        for arm in (family+"0", family+"1"):
            later_plans = [r for r in forecasts if r["arm"] == arm and r["seed"] in seeds
                           and r["forecast_stage"] == "T02"]
            print(" ", arm, "T02 joint accuracy after paired first error", ratio([r["exact"] for r in later_plans]))
        for key in ("detected", "localized"):
            print(" ", key, "feedback off/on", sum(a[key] for a, _ in errors),
                  sum(b[key] for _, b in errors), "gained", [a["seed"] for a, b in errors if a[key] < b[key]],
                  "lost", [a["seed"] for a, b in errors if a[key] > b[key]])
    print("Online costs only. Post-freeze diagnostics are excluded.")
    print("arm equivalent_fits", *COSTS)
    for arm in ARMS:
        print(arm, *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits", *COSTS)))
    print("physical", "all arms", *(sum(r["physical_"+k] for r in paired) for k in COSTS))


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
