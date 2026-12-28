"""Audit the four frozen paths, source isolation and training gates without raw data."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from experiments.ablation.audit import identifier
from experiments.feedback.audit import check_node
from experiments.hybrid.audit import check_sources, validate_proposal
from .report import ARMS, tables
from .source import HERE, SEEDS, archives, require


def generation(call, stage):
    attempts = call["attempts"]
    role = "task" if stage.startswith("T") else "meta"
    require(attempts[-1]["complete"] and all(
        (a["role"], a["stage"], a["attempt"]) == (role, stage, i)
        and len(a["prompt_sha"]) == len(a["reply_sha"]) == 64 for i,a in enumerate(attempts)
    ), "Bad generation metadata")
    return len(attempts)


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
    paired, rows = tables(data)
    require(len(paired) == 10 and len(rows) == 160, "Missing candidate")
    totals = Counter()
    for expected, item, d in zip(archives(), memory["seeds"], data["seeds"], strict=True):
        seed = d["seed"]
        require(seed == item["seed"] and {k:item[k] for k in expected} == expected,
                "Mismatch with original source failures")
        require(set(item) == {"seed", "split", "failures", "lesson", "attempts"}
                and item["lesson"]["op"] == "summarize_history"
                and set(item["lesson"]) == {"op", "lessons", "limits", "plan"}, "Invalid memory")
        totals["source_pairs"] += len(expected["failures"])
        totals["offline_requests"] += generation(item, "M00")
        require(data["pins"][str(seed)] == dict(file="frozen.json", sha256=identifier(d)),
                "Modified decision record")
        calls, train = d["calls"], d["summary"]
        require(len(calls) == 21 and len(d["nodes"]) == len(d["proposals"]) == 8,
                "Wrong trajectory count")
        seen, menus, models = set(), {}, {"base"}
        for arm in ARMS:
            path = d["arms"][arm]
            require(not seen.intersection(path["calls"]), "Overlapping request identifiers")
            seen.update(path["calls"])
            totals["paths"] += 1
            for i,(pid,nid) in enumerate(zip(path["proposal_ids"], path["steps"], strict=True)):
                p, n = d["proposals"][pid], d["nodes"][nid]
                require(arm == p["source"] and pid.startswith(arm+"-") and nid.startswith(arm+"-"),
                        "Cross-arm dependency")
                validate_proposal(seed, dict(p, source="R" if arm == "R" else "H"), calls, train)
                check_node(n, calls, train)
                require(set(n["checks"]) == set(p["pair"]), "Missing gate evidence")
                models.update(p["pair"])
                key = p["stage"], p["parent"], tuple(sorted(p["available"]))
                require(menus.setdefault(key, p["rows"]) == p["rows"], "Different menu")
                ids = path["calls"][:3] if i == 0 else path["calls"][5:6]
                require(p["calls"] == ids, "Wrong planning transcript")
                totals["rejections"] += sum(bool(c["failures"]) for c in n["checks"].values())
            if arm == "R":
                continue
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
