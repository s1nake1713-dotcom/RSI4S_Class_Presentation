"""Rebuild paired outcomes and feedback diagnostics from the public MAT_05 trial."""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
VARIANTS = ("B", "D", "L", "V")
ARMS = ("RR", "AR", "HM", "SM", *VARIANTS)
STAGES = ("T00", "M00", "T01", "M01", "T02", "F")
COSTS = ("calls", "requests", "retries", "tokens")
REVIEWS = ("raw", "ledger")
CONTRASTS = (("D", "B"), ("L", "D"), ("V", "L"), ("V", "D"), ("V", "B"), ("L", "B"))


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


def add_cost(row, prefix, calls):
    row.update({prefix+"_"+k: v for k, v in cost(calls).items()})


def check_path(record, arm, valid):
    path = record["arms"][arm]
    tag = f"{record['seed']}/{arm}"
    ids = path["calls"]
    stages = tuple(record["calls"][k]["stage"] for k in ids)
    expected = () if arm in ("RR", "AR") else STAGES
    require(stages == expected and len(ids) == len(set(ids)) and path["logical_fits"] == 110
            and len(path["history"]) == 3 and path["history"][0] == "base"
            and len(path["steps"]) == len(path["proposal_ids"]) == 2, "invalid budget " + tag)
    seen = {"base"}
    for i, (pid, nid) in enumerate(zip(path["proposal_ids"], path["steps"])):
        p, n = record["proposals"][pid], record["nodes"][nid]
        parent, choice = path["history"][i:i+2]
        legal = [k for k in p["pair"] if not n["checks"][k]["failures"]] or [parent]
        selector = "R" if arm in ("RR", "AR") or (i == 0 and arm in VARIANTS) else "M"
        require(p["stage"] == ("T01", "T02")[i] and n["stage"] == ("M01", "F")[i]
                and p["parent"] == n["parent"] == parent
                and sorted(p["pair"]) == sorted(n["proposals"])
                and len(p["pair"]) == len(set(p["pair"])) == 2 and seen.isdisjoint(p["pair"])
                and set(legal) == set(n["eligible"] or [parent])
                and choice == n["choices"][selector] and choice in legal
                and n["choices"]["R"] in legal
                and valid[n["choices"]["R"]] == min(valid[k] for k in legal), "broken path " + tag)
        seen.update(p["pair"])
    return record["nodes"][path["steps"][-1]]


def review_row(record, first, valid):
    """A forecast concerns validation error alone. Acceptance also uses other checks."""
    calls = record["calls"]
    forecast = calls[first["calls"][-1]]["action"]["forecast"]
    require(forecast in ("下降", "不降"), "invalid forecast")
    parent, explorer = first["parent"], first["explorer"]
    observed = "下降" if valid[explorer] < valid[parent] else "不降"
    actual = "支持" if forecast == observed else "反驳"
    flipped = "反驳" if actual == "支持" else "支持"
    gate = record["nodes"][record["arms"]["B"]["steps"][0]]
    accepted = not gate["checks"][explorer]["failures"]
    require(record["measurement"] == dict(observed=observed, validation_mse=valid[explorer],
                                          reference_mse=valid[parent], accepted=accepted),
            "measurement disagrees with validation record")
    row = dict(seed=record["seed"], t01_explorer=explorer, parent_validation_mse=valid[parent],
               explorer_validation_mse=valid[explorer], forecast=forecast, observed=observed,
               accepted=int(accepted), actual_truth=actual, flipped_truth=flipped)
    for mode in REVIEWS:
        ids = record["reviews"][mode]
        verdicts = []
        for key, truth in (("actual", actual), ("flipped", flipped)):
            action = calls[ids[key]]["action"]
            verdict = action["verdict"]
            require(verdict in ("支持", "反驳") and action["next_instruction"].strip(),
                    "invalid review")
            verdicts.append(verdict)
            row[mode+"_"+key] = verdict
            row[mode+"_"+key+"_correct"] = int(verdict == truth)
        row[mode+"_both_correct"] = int(verdicts == [actual, flipped])
        row[mode+"_changed"] = int(verdicts[0] != verdicts[1])
    return row


def feedback_row(record, valid):
    paths, proposals = record["arms"], record["proposals"]
    first_ids = {paths[a]["proposal_ids"][0] for a in VARIANTS}
    parents = {paths[a]["history"][1] for a in VARIANTS}
    require(len(first_ids) == len(parents) == 1, "unmatched first round")
    first = proposals[first_ids.pop()]
    row = review_row(record, first, valid)
    row["t02_parent"] = parents.pop()
    for arm in VARIANTS:
        path = paths[arm]
        p = proposals[path["proposal_ids"][1]]
        node = record["nodes"][path["steps"][1]]
        review = record["reviews"]["ledger" if arm == "V" else "raw"]["actual"]
        require(path["calls"] == [*first["calls"], review, *p["calls"], node["calls"]["M"]],
                "incorrect review or proposal call")
        anchor, explorer = p["anchor"], p["explorer"]
        action = record["calls"][p["calls"][-1]]["action"]
        prediction = action["anchor_pass"]
        truth = "拒绝" if node["checks"][anchor]["failures"] else "通过"
        menu = [r["model"] for r in p["rows"] if r["model"] != anchor]
        require({anchor, explorer} == set(p["pair"])
                and prediction in ("通过", "拒绝") and p["calls"][-1] == path["calls"][4]
                and any(r["model"] == explorer and r["name"] == action["explore"] for r in p["rows"])
                and row.setdefault("anchor", anchor) == anchor
                and row.setdefault("anchor_truth", truth) == truth
                and row.setdefault("menu", "|".join(menu)) == "|".join(menu),
                "mismatched second round")
        row["free_slot"] = int(len(menu) > 1)
        row[arm+"_prediction"] = prediction
        row[arm+"_correct"] = int(prediction == truth)
        row[arm+"_explorer"] = explorer
        row[arm+"_promoted"] = int(path["history"][-1] == explorer)
    return row


def split_rows(record):
    calls, paths = record["calls"], record["arms"]
    valid = {k: v["mse"] for k, v in record["summary"].items()}
    test = {k: v["mse"] for k, v in record["scores"].items()}
    require(all(math.isfinite(x) and x >= 0 for x in (*valid.values(), *test.values())), "bad MSE")
    require(set(paths) == set(ARMS), "incomplete arms")
    paired = dict(seed=record["seed"], split=record["split"], base_mse=test["base"],
                  fixed_mse=test["loading+overlap"])
    add_cost(paired, "physical", list(calls.values()))
    used = set()
    for arm in ARMS:
        path = paths[arm]
        node = check_path(record, arm, valid)
        _, parent, final = path["history"]
        rule = node["choices"]["R"]
        paired[arm+"_t01"] = parent
        paired[arm+"_final"] = final
        paired[arm+"_final_validation_mse"] = valid[final]
        paired[arm+"_final_mse"] = test[final]
        paired[arm+"_final_status"] = node["state"]
        paired[arm+"_rule_final"] = rule
        paired[arm+"_rule_final_mse"] = test[rule]
        paired[arm+"_logical_fits"] = path["logical_fits"]
        add_cost(paired, arm, [calls[k] for k in path["calls"]])
        used.update(path["calls"])
    flipped = {record["reviews"][m]["flipped"] for m in REVIEWS}
    require(len(flipped) == 2 and flipped.isdisjoint(used), "diagnostic leaked into policy")
    require(used | flipped == set(calls), "unaccounted model call")
    add_cost(paired, "flipped", [calls[k] for k in flipped])
    add_cost(paired, "shared_paths", [calls[k] for k in used])
    return paired, feedback_row(record, valid)


def tables(data):
    records = sorted(data["seeds"], key=lambda d: d["seed"])
    require([d["seed"] for d in records] == list(range(30, 40)) and not data.get("failures"),
            "incomplete run")
    paired, feedback = [], []
    for record in records:
        p, f = split_rows(record)
        paired.append(p)
        feedback.append(f)
    return paired, feedback


def ratio(values):
    return f"{sum(values)}/{len(values)}" if values else "n/a"


def diagnostics(rows):
    print("First-round verdicts. Actual and flipped questions use opposite correct answers.")
    print("Task forecast correct", ratio([r["forecast"] == r["observed"] for r in rows]),
          "MSE down but rejected", sum(r["observed"] == "下降" and not r["accepted"] for r in rows))
    for mode in REVIEWS:
        total = [r[mode+"_"+k+"_correct"] for r in rows for k in ("actual", "flipped")]
        print(mode, "total="+ratio(total), *(key+"="+ratio([r[mode+"_"+key] for r in rows])
                      for key in ("actual_correct", "flipped_correct", "both_correct", "changed")))
    for answer in ("支持", "反驳"):
        print("always", answer, f"total={len(rows)}/{2*len(rows)}",
              "actual", ratio([r["actual_truth"] == answer for r in rows]),
              "flipped", ratio([r["flipped_truth"] == answer for r in rows]),
              f"both=0/{len(rows)} changed=0/{len(rows)}")
    print("Common T02 anchor forecast. Recall denominators use the actual class.")
    print("T02 menus with >1 possible explorer", ratio([r["free_slot"] for r in rows]))
    for predictor in (*VARIANTS, "通过", "拒绝"):
        hits = [(r[predictor+"_prediction"] if predictor in VARIANTS else predictor)
                == r["anchor_truth"] for r in rows]
        recalls = {label: ratio([h for h, r in zip(hits, rows) if r["anchor_truth"] == label])
                   for label in ("通过", "拒绝")}
        print(predictor, "accuracy", ratio(hits), "pass", recalls["通过"], "reject", recalls["拒绝"])


def contrast(paired, a, b, outcome):
    delta = [r[a+outcome+"_mse"] - r[b+outcome+"_mse"] for r in paired]
    change = sum(r[a+outcome] != r[b+outcome] for r in paired)
    w, t = sum(d < 0 for d in delta), delta.count(0.)
    return (f"delta={fmean(delta):+.6f} W/T/L={w}/{t}/{len(delta)-w-t} "
            f"changed={change}/{len(delta)}")


def summary(paired, feedback):
    diagnostics(feedback)
    print("MSE x 1000. Lower is better. Paired holdout differences use left minus right.")
    print("base", fmean(r["base_mse"] for r in paired), "fixed", fmean(r["fixed_mse"] for r in paired))
    print("arm validation holdout rule_final_holdout fits", *COSTS, "F_free F_single F_rollback")
    for arm in ARMS:
        metrics = ("final_validation_mse", "final_mse", "rule_final_mse")
        print(arm, *(f"{fmean(r[arm+'_'+k] for r in paired):.6f}" for k in metrics),
              *(sum(r[arm+"_"+k] for r in paired) for k in ("logical_fits", *COSTS)),
              *(sum(r[arm+"_final_status"] == s for r in paired) for s in ("free", "single", "rollback")))
    for k in COSTS:
        print(k, "physical", sum(r["physical_"+k] for r in paired),
              "shared_paths", sum(r["shared_paths_"+k] for r in paired),
              "flipped", sum(r["flipped_"+k] for r in paired),
              "logical", sum(r[a+"_"+k] for a in ARMS for r in paired))
    for a, b in CONTRASTS:
        diff = ratio([r[a+"_explorer"] != r[b+"_explorer"] for r in feedback])
        print(a+"-"+b, "proposal_changed="+diff, contrast(paired, a, b, "_final"),
              "fixed final selector", contrast(paired, a, b, "_rule_final"))
    for a, b in [(a, "RR") for a in ARMS if a != "RR"] + [("V", b) for b in ("AR", "HM", "SM")]:
        print(a+"-"+b, contrast(paired, a, b, "_final"))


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
    paired, feedback = tables(json.loads(args.trial.read_text(encoding="utf8")))
    for name, rows in (("paired", paired), ("feedback", feedback)):
        path = args.out/(name+".csv")
        content = render(rows)
        if args.check:
            require(path.read_text(encoding="utf8") == content, f"stale table {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf8"))
    summary(paired, feedback)


if __name__ == "__main__":
    main()
