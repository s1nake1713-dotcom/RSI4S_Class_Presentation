"""Audit the three frozen paths, source isolation and training gates without raw data."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from experiments.ablation.audit import identifier, gate
from experiments.feedback.audit import check_node
from experiments.hybrid.audit import check_sources
from experiments.memory.audit import generation
from .report import tables
from experiments.retest.facts import checked
from experiments.retest.audit import check_offer
from .policy import HERE, ARMS, draw, match
from experiments.memory.source import SEEDS, archives, require


def frozen_id(d):
    # Recreate the field name and key order used for the private terminal pin.
    require("predictions" not in d and "forecasts" in d, "Wrong public schema")
    return identifier({("predictions" if k == "forecasts" else k):v for k,v in d.items()})


def verify_predictions(d, totals):
    path = d["arms"]["P"]
    actions = [d["calls"][key]["action"] for key in path["calls"]]
    predictions, revisions = [], []
    for i,stage in enumerate(("T01", "T02")):
        p = d["proposals"][path["proposal_ids"][i]]
        model = p["explorer"]
        plan = actions[1+3*i]
        answer = actions[3+3*i]
        selected = None
        available = [f for f in d["archive"]["failures"] if f["parent"] == p["parent"]
                     and f["model"] in p["available"] and f["model"] != p["anchor"]]
        fields = set()
        for j,f in enumerate(available, 1):
            prefix = f"test_{j}_"
            fields.update(prefix+key for key in [*f["failures"], "gate", "basis"])
            conditions = {code:plan[prefix+code] for code in f["failures"]}
            prediction = dict(stage=stage, parent=f["parent"], model=f["model"], feature=f["feature"],
                              conditions=conditions, expected=plan[prefix+"gate"], basis=plan[prefix+"basis"])
            require(set(conditions.values()) <= {"消失", "仍在"} and prediction["expected"] in {"通过", "拒绝"}
                    and prediction["basis"].strip(), "Invalid preregistration")
            if model == f["model"]:
                selected = prediction
            predictions.append(dict(**prediction, selected=model == f["model"]))
        require({k for k in plan if k.startswith("test_")} == fields, "Invalid prediction set")
        actual = d["nodes"][path["steps"][i]]["checks"][model]["failures"]
        revisions.append(dict(stage=stage, model=model, previous=selected is not None, prediction=selected,
                              actual=actual, judgment=answer["judgment"], revision=answer["revision"]))
        require(answer["judgment"] in ("吻合", "不符", "未复试") and answer["revision"].strip(),
                "Missing review")
        totals["updates"] += 1
        if selected:
            totals["tested_predictions"] += 1
            totals["accurate_self_checks"] += answer["judgment"] == match(selected, actual)
    require(predictions == d["forecasts"] and revisions == d["revisions"],
            "Prediction or revision changed after generation")


def audit(data):
    plan, memory, backend = data["plan"], data["memory"], data["backend"]
    check_sources(plan)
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
    paired, rows, forecasts = tables(data)
    require(len(forecasts) == len(data["opportunities"]) == 20, "Incomplete opportunities")
    legacy = json.loads((HERE.parent/"retest/evidence/trial.json").read_text(encoding="utf8"))
    require(legacy["opportunities"] == data["opportunities"], "Changed scoring reference")
    for entry in data["opportunities"]:
        gate(entry, entry["fit"])
    require(len(paired) == 10 and len(rows) == 120, "Missing candidate")
    totals = Counter()
    for expected, item, d in zip(archives(), memory["seeds"], data["seeds"], strict=True):
        seed = d["seed"]
        require(seed == item["seed"] and {k:item[k] for k in expected} == expected,
                "Mismatch with original source failures")
        require(set(item) == {"seed", "split", "failures", "lesson", "attempts"}
                and item["lesson"]["op"] == "summarize_history"
                and set(item["lesson"]) == {"op", "lessons", "limits", "plan"}, "Invalid memory")
        totals["source_pairs"] += len(expected["failures"])
        totals["reused_source_requests"] += generation(item, "M00")
        require(data["pins"][str(seed)] == dict(file="frozen.json", sha256=frozen_id(d)),
                "Modified decision record")
        calls, train = d["calls"], d["summary"]
        require(d["training"] == pins[seed] and d["split"] == item["split"]
                and d["archive"] == dict(failures=item["failures"], lesson=item["lesson"],
                                         checked=checked(item)), "Different inputs or memory")
        old = {(f["parent"], f["model"]) for f in item["failures"]}
        require(len(calls) == 21 and len(d["nodes"]) == len(d["proposals"]) == 6,
                "Wrong trajectory count")
        verify_predictions(d, totals)
        seen, menus, models = set(), {}, {"base"}
        for arm in ARMS:
            path = d["arms"][arm]
            require(not seen.intersection(path["calls"]), "Overlapping request identifiers")
            seen.update(path["calls"])
            totals["paths"] += 1
            tried = {"base"}
            for i,(pid,nid) in enumerate(zip(path["proposal_ids"], path["steps"], strict=True)):
                p, n = d["proposals"][pid], d["nodes"][nid]
                require(arm == p["source"] and pid.startswith(arm+"-") and nid.startswith(arm+"-"),
                        "Cross-arm dependency")
                action = calls[p["calls"][-1]]["action"]
                check_offer(p, old, tried, "V1", train, action)
                if arm == "R":
                    menu = [r["name"] for r in p["rows"] if r["model"] != p["anchor"]]
                    require(draw(seed, p["stage"], p["parent"], menu) == action["explore"], "Random draw changed")
                tried.update(p["pair"])
                check_node(n, calls, train)
                require(set(n["checks"]) == set(p["pair"]), "Missing gate evidence")
                models.update(p["pair"])
                key = p["stage"], p["parent"], tuple(sorted(r["model"] for r in p["full_rows"]))
                require(menus.setdefault(key, p["full_rows"]) == p["full_rows"], "Different menu")
                ids = path["calls"][:3] if i == 0 else path["calls"][5:6]
                require(p["calls"] == ids, "Wrong planning transcript")
                totals["rejections"] += sum(bool(c["failures"]) for c in n["checks"].values())
            require(len(tried) == 5, "Repeated candidate")
            actions = [calls[label]["action"] for label in path["calls"]]
            require([a["op"] for a in actions] == ["evaluate", "revise_task", "propose_other",
                    "review_prediction", "plan_experiment", "propose_other", "select_model"],
                    "Wrong operation")
            p = d["proposals"][path["proposal_ids"][0]]
            observed = "下降" if train[p["explorer"]]["mse"] < train["base"]["mse"] else "不降"
            forecast, review = actions[2]["forecast"], actions[4]
            verdict = "支持" if forecast == observed else "反驳"
            ok = (review["forecast"], review["observed"], review["verdict"]) == (forecast, observed, verdict)
            require(path["verified"] == ok and path["suggestion"] == review["focus"], "Wrong review")
        require(models == set(train) and set(d["scores"]) ==
                models | {"loading+overlap"} and seen == set(calls), "Missing model, score or call")
        for call in calls.values():
            totals["online_requests"] += generation(call, call["stage"])
        totals["outer_fits"] += len(d["scores"])
        for score in d["scores"].values():
            groups = score["groups"].values()
            require(score["finite"] and score["n"] == sum(g["n"] for g in groups) == 100
                    and isclose(score["mse"], sum(g["n"]*g["mse"] for g in groups)/100), "Bad score")
    require(totals["rejections"] == sum(r["rejected"] for r in rows), "Wrong primary outcome")
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
