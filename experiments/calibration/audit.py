"""Independent audit of the frozen 2 × 2 experiment, using only published evidence."""
import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path

from experiments.ablation.audit import identifier, gate
from experiments.feedback.audit import check_node
from experiments.hybrid.audit import check_sources
from experiments.memory.audit import generation
from experiments.memory.source import SEEDS, archives, require
from experiments.retest.audit import check_offer
from experiments.retest.facts import checked
from .policy import HERE, ARMS

STAGES = ("T00", "M00", "T01", "M01", "M01", "T02", "F")
OPS = ("evaluate", "revise_task", "propose_other", "review_prediction", "plan_experiment",
       "propose_other", "select_model")


def request_count(call, stage):
    attempts = call["attempts"]
    require(1 <= len(attempts) <= 2 and all(
        0 < r["input_tokens"] <= 8192 and 0 < r["output_tokens"] <= 512
        for r in attempts), "Exceeded model budget")
    return generation(call, stage)


def initial_prompts(d, totals):
    """Verification is a post-experiment treatment. Pre-feedback prompts must match
    within each pair conditional on the same prior model outputs.
    """
    for prefix in ("C", "N"):
        a, b = [[d["calls"][k] for k in d["arms"][prefix+v]["calls"][:3]] for v in "01"]
        same = True
        for x, y in zip(a, b, strict=True):
            prompt = x["attempts"][0]["prompt_sha"] == y["attempts"][0]["prompt_sha"]
            action = x["action"] == y["action"]
            require(not same or prompt, "Verifier intervention before the first observation")
            totals["initial_prompt_pairs"] += 1
            totals["same_initial_prompts"] += prompt
            totals["same_initial_actions"] += action
            same = same and action
        totals["matched_first_paths"] += same
        if same:
            reviews = [d["calls"][d["arms"][prefix+v]["calls"][3]] for v in "01"]
            left, right = (r["attempts"][0]["prompt_sha"] for r in reviews)
            require((left != right) == d["revisions"][prefix+"1"][0]["previous"],
                    "First verification prompt was routed incorrectly")


def check_path(d, arm, opportunities, totals, menus, models, used):
    path, calls, train = d["arms"][arm], d["calls"], d["summary"]
    labels = path["calls"]
    require(len(set(labels)) == len(labels) == 7 and not used.intersection(labels)
            and all(k.startswith(arm+"-") for k in labels), "Incorrect or shared call budget")
    used.update(labels)
    actions = [calls[k]["action"] for k in labels]
    require(tuple(calls[k]["stage"] for k in labels) == STAGES
            and tuple(a["op"] for a in actions) == OPS, "Wrong call order")
    require(len(path["proposal_ids"]) == len(path["steps"]) == 2 and path["logical_fits"] == 110,
            "Wrong experiment budget")
    totals["paths"] += 1
    history = ["base"]
    tried = {"base"}
    for i, (pid, nid) in enumerate(zip(path["proposal_ids"], path["steps"], strict=True)):
        p, n = d["proposals"][pid], d["nodes"][nid]
        require(arm == p["source"] and pid.startswith(arm+"-") and nid.startswith(arm+"-")
                and p["parent"] == n["parent"] == history[-1], "Cross-arm or parent dependency")
        require(p["stage"] == ("T01", "T02")[i] and n["stage"] == ("M01", "F")[i]
                and p["calls"] == (labels[:3] if i == 0 else labels[5:6])
                and n["calls"] == ({} if i == 0 else {"M":labels[-1]}), "Incorrect event binding")
        action = calls[p["calls"][-1]]["action"]
        check_offer(p, set(opportunities), tried, "V1", train, action)
        require(n["proposals"] == p["pair"] and set(n["checks"]) == set(p["pair"]),
                "Missing gate evidence")
        check_node(n, calls, train)
        for name, check in n["checks"].items():
            old = opportunities.get((p["parent"], name))
            if old:
                require(old["evidence"] == check["evidence"] and old["failures"] == check["failures"]
                        and old["fit"] == train[name]["fit"], "Inconsistent retest evidence")
            totals["rejections"] += bool(check["failures"])
        history.append(n["choices"]["R" if i == 0 else "M"])
        models.update(p["pair"])
        tried.update(p["pair"])
        key = p["stage"], p["parent"], tuple(sorted(p["available"]))
        require(menus.setdefault(key, p["full_rows"]) == p["full_rows"], "Different menu")
    require(len(tried) == 5 and path["history"] == history, "Repeated candidate or wrong final model")
    first, second = (d["proposals"][pid] for pid in path["proposal_ids"])
    observed = "下降" if train[first["explorer"]]["mse"] < train["base"]["mse"] else "不降"
    forecast, review = actions[2]["forecast"], actions[4]
    verdict = "支持" if forecast == observed else "反驳"
    ok = (review["forecast"], review["observed"], review["verdict"]) == (forecast, observed, verdict)
    require(path["verified"] == ok and path["suggestion"] == review["focus"]
            and review["focus"] in {r["name"] for r in second["rows"] if r["model"] != second["anchor"]},
            "Bad direction review or suggestion")
    verify_predictions(d, arm, actions, totals)


def registration(plan, prefix, code):
    """Reconstruct the condition directly from the planned numerical fields."""
    fields = ("delta", "sd", "worse") if code == "gain" else ("delta", "worse")
    keys = {name:prefix+code+"_"+name for name in fields}
    require(all(isinstance(plan[k], str) for k in keys.values()), "Expected numeric strings")
    values = {name:float(plan[key]) for name,key in keys.items()}
    require(all(isfinite(n) for n in values.values()) and values.get("sd", 0) >= 0
            and plan[keys["worse"]] in tuple("01234567"), "Invalid numerical forecast")
    values["worse"] = int(values["worse"])
    if code == "gain":
        triggered = values["delta"] >= -values["sd"]/2
    else:
        require(code.startswith("region_"), "Unexpected old condition")
        triggered = values["delta"] > 10 and values["worse"] >= 6
    return keys.values(), values, "仍在" if triggered else "消失"


def feedback_card(pred, failures, ev):
    """Recalculate signed deviations from the selected node, without calling the verifier."""
    signs, residuals = {}, {}
    for code, status in pred["conditions"].items():
        signs[code] = int(code in failures) - int(status == "仍在")
        if not pred["numbers"]:
            continue
        if code == "gain":
            numbers = dict(delta=-ev["mean"], sd=ev["sd"], worse=sum(g < 0 for g in ev["gains"]))
        else:
            group = ev["groups"][code.removeprefix("region_")]
            numbers = dict(delta=group["drift"]*100, worse=group["worse"])
        residuals[code] = {k:round(v-pred["numbers"][code][k], 6) for k,v in numbers.items()}
    return dict(condition_diff=signs, rejection_diff=int(bool(failures))-int(pred["expected"] == "拒绝"),
                measured_minus_forecast=residuals)


def verify_predictions(d, arm, actions, totals):
    path = d["arms"][arm]
    forecasts, revisions = [], []
    for i,stage in enumerate(("T01", "T02")):
        p = d["proposals"][path["proposal_ids"][i]]
        model = p["explorer"]
        plan, answer = actions[1+3*i], actions[3+3*i]
        selected = None
        available = [f for f in d["archive"]["failures"] if f["parent"] == p["parent"]
                     and f["model"] in p["available"] and f["model"] != p["anchor"]]
        fields = set()
        for j,f in enumerate(available, 1):
            prefix = f"test_{j}_"
            conditions, numbers = {}, {}
            for code in f["failures"]:
                if arm.startswith("N"):
                    keys, numbers[code], conditions[code] = registration(plan, prefix, code)
                    fields.update(keys)
                else:
                    fields.add(prefix+code)
                    conditions[code] = plan[prefix+code]
            fields.update((prefix+"gate", prefix+"basis"))
            pred = dict(stage=stage, parent=f["parent"], model=f["model"], feature=f["feature"],
                        conditions=conditions, numbers=numbers, expected=plan[prefix+"gate"],
                        basis=plan[prefix+"basis"])
            require(set(conditions.values()) <= {"消失", "仍在"} and pred["expected"] in {"通过", "拒绝"}
                    and pred["basis"].strip(), "Invalid preregistration")
            if model == f["model"]:
                selected = pred
            forecasts.append(dict(**pred, selected=model == f["model"]))
        require({k for k in plan if k.startswith("test_")} == fields, "Invalid prediction set")
        check = d["nodes"][path["steps"][i]]["checks"][model]
        actual = check["failures"]
        feedback = None
        judgment, where = answer["judgment"], answer["error_site"]
        require(judgment in ("吻合", "不符", "未复试") and answer["revision"].strip()
                and where in ("全对", "仅条件错", "仅验收错", "两者错", "未复试"), "Missing review")
        totals["updates"] += 1
        if selected:
            card = feedback_card(selected, actual, check["evidence"])
            if arm.endswith("1"):
                feedback = card
                totals["verifier_cards"] += 1
            old_error = any(card["condition_diff"].values())
            new_error = bool(card["rejection_diff"])
            truth = {(False,False):"全对", (True,False):"仅条件错",
                     (False,True):"仅验收错", (True,True):"两者错"}[old_error,new_error]
            totals["tested_predictions"] += 1
            if old_error or new_error:
                totals["wrong_predictions"] += 1
                totals["detected_errors"] += judgment == "不符"
                totals["located_errors"] += judgment == "不符" and where == truth
                totals["accurate_self_checks"] += judgment == "不符"
            else:
                totals["false_alarms"] += judgment == "不符"
                totals["accurate_self_checks"] += judgment == "吻合"
        else:
            totals["untried"] += 1
            totals["untried_mislabeled"] += judgment != "未复试"
        revisions.append(dict(stage=stage, model=model, previous=selected is not None, prediction=selected,
                              actual=actual, judgment=judgment, revision=answer["revision"], error_site=where,
                              feedback=feedback))
    require(forecasts == d["forecasts"][arm] and revisions == d["revisions"][arm],
            "Registration, feedback or revision changed after generation")


def audit(data):
    plan, memory, backend = data["plan"], data["memory"], data["backend"]
    check_sources(plan)
    required = {"calibration/"+f for f in ("design.py", "policy.py", "protocol.md", "trial.py")}
    require(required.issubset(plan["code"]), "Missing calibration source pins")
    require(plan["inputs"]["band"] == "450 < |x| < 600" and plan["inputs"]["bounded"]
            and plan["inputs"]["seeds"] == list(SEEDS), "Wrong training task")
    require(backend == memory["backend"] and backend["model"] == "Qwen/Qwen3-8B"
            and backend["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
            and not backend["do_sample"] and not backend["thinking"]
            and backend["max_new_tokens"] == 512, "Model changed")
    require(identifier(memory) == plan["source_sha256"] and len(data["pins"]) == 10,
            "Unpinned source or run")
    previous = json.loads((HERE.parent/"memory/evidence/trial.json").read_text(encoding="utf8"))
    require(memory == previous["memory"] and plan["inputs"] == previous["plan"]["inputs"],
            "Unexpected source lock or training definition")
    pins = {d["seed"]:d["training"] for d in previous["seeds"]}
    require(not data["failures"] and len(data["opportunities"]) == 20, "Incomplete run or opportunities")
    legacy = json.loads((HERE.parent/"retest/evidence/trial.json").read_text(encoding="utf8"))
    require(legacy["opportunities"] == data["opportunities"], "Changed scoring reference")
    for entry in data["opportunities"]:
        gate(entry, entry["fit"])
    totals = Counter({k:0 for k in ("false_alarms", "wrong_predictions", "detected_errors",
                                    "located_errors", "accurate_self_checks", "verifier_cards")})
    for expected, item, d in zip(archives(), memory["seeds"], data["seeds"], strict=True):
        seed = d["seed"]
        require(seed == item["seed"] and {k:item[k] for k in expected} == expected,
                "Mismatch with original source failures")
        require(set(item) == {"seed", "split", "failures", "lesson", "attempts"}
                and item["lesson"]["op"] == "summarize_history"
                and set(item["lesson"]) == {"op", "lessons", "limits", "plan"}, "Invalid memory")
        totals["source_pairs"] += len(expected["failures"])
        totals["reused_source_requests"] += request_count(item, "M00")
        require(data["pins"][str(seed)] == dict(file="frozen.json", sha256=identifier(d)),
                "Modified decision record")
        calls, train = d["calls"], d["summary"]
        require(d["training"] == pins[seed] and d["split"] == item["split"]
                and d["archive"] == dict(failures=item["failures"], lesson=item["lesson"],
                                         checked=checked(item)), "Different inputs or memory")
        old = {(f["parent"], f["model"]) for f in item["failures"]}
        available = {(r["parent"], r["model"]):r for r in data["opportunities"] if r["seed"] == seed}
        require(set(available) == old and all(set(d[k]) == set(ARMS) for k in
                ("arms", "forecasts", "revisions")), "Incorrect opportunities or interventions")
        require(len(calls) == 28 and len(d["nodes"]) == len(d["proposals"]) == 8,
                "Wrong trajectory count")
        used, menus, models = set(), {}, {"base"}
        for arm in ARMS:
            check_path(d, arm, available, totals, menus, models, used)
        initial_prompts(d, totals)
        require(models == set(train) and set(d["scores"]) ==
                models | {"loading+overlap"} and used == set(calls), "Missing model, score or call")
        for call in calls.values():
            totals["online_requests"] += request_count(call, call["stage"])
        totals["outer_fits"] += len(d["scores"])
        for score in d["scores"].values():
            groups = score["groups"].values()
            require(score["finite"] and score["n"] == sum(g["n"] for g in groups) == 100
                    and isclose(score["mse"], sum(g["n"]*g["mse"] for g in groups)/100), "Bad score")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
