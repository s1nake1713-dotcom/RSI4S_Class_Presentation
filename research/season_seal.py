"""Seal public selections before evaluating any private labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from .season import best_of, eligible, read, save, sha, measured
from .season_objective import violation, review
from .season_claims import audit
from .season_lab import VScore, digest, evaluate_h, ranked


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_arm(folder):
    budget = read(folder / "budget.json")
    frozen = read(folder / "frozen.json")
    rows = [read(f) for f in sorted(folder.glob("round-*.json"))]
    require([r["id"] for r in rows] == list(range(1, len(rows)+1)), "missing checkpoint")
    require(len(rows) == frozen["rounds"], "round count mismatch")
    valid = [r for r in rows if r["score"] is not None]
    require(all(eligible(r, budget["seconds"]) and np.isfinite(r["score"]) for r in valid),
            "late or nonfinite submission")
    require(len({r["key"] for r in valid}) == frozen["valid"] == len(valid), "duplicate")
    if "goal" in budget:
        observed = [r for r in rows if measured(r) is not None]
        require(len({r["key"] for r in observed}) == frozen["measured"] == len(observed),
                "scored predictions must be unique")
        for r in observed:
            require(r["submitted"] <= budget["seconds"] and np.isfinite(measured(r)), "invalid score")
            require((r["score"] is None) == bool(violation(budget["goal"], r["metrics"])), "wrong eligibility")
            if budget["arm"] == "agent":
                require(r["verification"] == audit(r["hypothesis"], r["code"], r["events"]) and
                        r["verification"]["status"] != "mismatch", "execution claim mismatch")
                if budget["task"] == "V":
                    require(len(r["quality"]) == 2 and not any(p["reason"] for p in r["quality"]),
                            "uninformative output")
                if budget.get("calibrate"):
                    require(r["fraction"] == r["pilot"]["pilot_fraction"], "wrong training cutoff")
    require(all(a["elapsed"] <= b["elapsed"] for a,b in zip(rows, rows[1:])), "clock reversal")
    best = best_of(rows)
    require((best and best["id"]) == frozen["winner"], "wrong selection")
    if best:
        require(best["digest"] == frozen["digest"] and best["score"] == frozen["public"],
                "leader mismatch")
    if budget["arm"] == "agent":
        calls = len(read(folder/"plan.json")["trace"]) if (folder/"plan.json").exists() else 0
        for r in rows:
            trace = read(folder / ("trace-%06d.json" % r["id"]))
            require(r["calls"] == len(trace), "trace count mismatch")
            calls += len(trace)
        require(frozen["calls"] == calls, "missing model calls")
    return budget, frozen, rows


def load_prediction(root, task, desc):
    folder = root / (task+"_"+desc["arm"])
    name = "%06d" % desc["id"]
    require(file_hash(folder/f"round-{name}.json") == desc["row_hash"], "row changed")
    z = np.load(folder/f"leader-{name}.npy", allow_pickle=False)
    require(z.shape == ((150, 18080) if task == "V" else (550000,)), "bad shape")
    require(np.isfinite(z).all() and digest(z) == desc["digest"], "wrong predictions")
    return z


def health(z):
    """Diagnostic only. Never rerank using held-out measurements."""
    return dict(nonzero=int(np.count_nonzero(z)), size=int(z.size),
                distinct_groups=int(len(np.unique(z, axis=0))),
                mean_spread=float(z.astype(float).std(axis=0).mean()))


def write_submission(dest, ids, scores, fraction):
    require(len(ids) == len(scores) == len(set(ids)), "invalid event ids")
    ranks, active = ranked(scores, fraction)
    with dest.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["EventId", "RankOrder", "Class"])
        for j in np.argsort(ids):
            rows.writerow((int(ids[j]), int(ranks[j]), "s" if active[j] else "b"))
    return file_hash(dest)


def select(root, task, judge=None):
    tables, budgets, checkpoints = {}, {}, {}
    for arm in ("fixed", "agent", "search"):
        folder = root / f"{task}_{arm}"
        budgets[arm], checkpoints[arm], tables[arm] = inspect_arm(folder)
        require(budgets[arm]["task"] == task and budgets[arm]["arm"] == arm, "wrong folder")
    if task == "V":
        policy = root / "policy.json"
        if policy.exists():
            require(file_hash(Path(__file__).with_name("season_retry.py")) == read(policy)["sha256"],
                    "feedback program changed")
            rejected = 0
            for r in tables["agent"]:
                if not r.get("interrupted"):
                    require(r["retry_feedback"] == (rejected >= 2), "wrong feedback trigger")
                rejected += int(r["error"].startswith("Per-column fitting exceeds this budget."))
        else:
            require(all("retry_feedback" not in r for r in tables["agent"]), "missing feedback policy")
    for field in ("seconds", "sources", "pilot_limit", "full_limit", "goal", "seed", "max_repairs"):
        require(budgets["search"][field] == budgets["agent"][field], "unequal runtime contract")
    for filename, reference in budgets["agent"]["sources"].items():
        require(file_hash(Path(__file__).with_name(filename)) == reference, "engine changed")
    count = min(checkpoints["agent"]["valid"], checkpoints["search"]["valid"])
    leaders = {}
    plans = [("fixed", None, "fixed"), ("agent", None, "agent"),
             ("search", None, "search"), ("agent", count, "agent_matched"),
             ("search", count, "search_matched")]
    if any(v is not None for v in budgets["agent"]["goal"].values()):
        plans += [(arm, None, arm+"_unrestricted") for arm in ("agent", "search")]
    for arm, n, name in plans:
        if name.endswith("_unrestricted"):
            r = max((row for row in tables[arm] if measured(row) is not None),
                    key=measured, default=None)
        else:
            r = best_of(tables[arm], n)
        if not r:
            continue
        row = root / f"{task}_{arm}" / ("round-%06d.json" % r["id"])
        slot = dict(arm=arm, id=r["id"], digest=r["digest"], fraction=r["fraction"],
                    public=measured(r), metrics=r["metrics"], code_sha256=sha(r["code"]),
                    row_hash=file_hash(row))
        output = load_prediction(root, task, slot)
        if task == "V":
            require(digest(output[:50]) == r["key"], "public matrix mismatch")
            if arm == "agent":
                require(r["quality"] == [review(output[:50]), review(output[50:])], "quality mismatch")
            slot["public_health"] = health(output[:50])
            np.save(root / "review.npy", output[:50])
            check = judge.score(root / "review.npy")
        else:
            require(digest(ranked(output, slot["fraction"])[1]) == r["key"], "selection mismatch")
            with np.load("judge_H_b.npz") as table:
                check = evaluate_h(output, slot["fraction"], table)
            if name == "agent":
                with np.load("events.npz") as data:
                    slot["submission_sha256"] = write_submission(
                        root / "higgsml.csv", data["ID"], output, slot["fraction"])
        require(abs(check["score"]-measured(r)) < 1e-7, "public score mismatch")
        for k, value in check["metrics"].items():
            require(abs(value-r["metrics"][k]) < 1e-7, "public metric mismatch")
        leaders[name] = slot
    require("fixed" in leaders and "search" in leaders, "missing control")
    return dict(leaders=leaders, matched_count=count, checkpoints=checkpoints,
                seconds=budgets["agent"]["seconds"])


def seal(root):
    path = root / "choices.json"
    require(not path.exists(), "already sealed")
    judge = VScore("validation")
    try:
        record = {"H": select(root, "H"), "V": select(root, "V", judge)}
    finally:
        judge.close()
    if (root/"policy.json").exists():
        record["V"]["feedback_policy"] = read(root/"policy.json")
    record["sealed"] = time.time()
    save(path, record)
    print("sealed", file_hash(path))


def evaluate(root):
    path = root / "choices.json"
    choices = read(path)
    require(not (root / "final.json").exists(), "evaluation already complete")
    summary = dict(choices_sha256=file_hash(path), started=time.time())
    require(summary["started"] >= choices["sealed"], "clock reversal")
    for t in ("H", "V"):
        results, seen = {}, {}
        judge = VScore("test") if t == "V" else None
        if t == "H":
            with np.load("judge_H_v.npz") as table:
                truth = dict(table)
        try:
            for name, item in choices[t]["leaders"].items():
                key = (item["digest"], item["fraction"])
                if key not in seen:
                    z = load_prediction(root, t, item)
                    if t == "V":
                        file = root / "masked-test.npy"
                        np.save(file, z[50:])
                        seen[key] = dict(**judge.score(file), health=health(z[50:]))
                    else:
                        seen[key] = evaluate_h(z, item["fraction"], truth)
                results[name] = seen[key]
            summary[t] = results
        finally:
            if judge:
                judge.close()
    summary["finished"] = time.time()
    save(root / "final.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("seal", "evaluate"))
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    (seal if args.action == "seal" else evaluate)(args.root)


if __name__ == "__main__":
    main()
