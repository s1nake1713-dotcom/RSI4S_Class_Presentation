"""Independently replay locked programs. No new proposals, selection or training feedback."""
import argparse
from pathlib import Path
import numpy as np

from .season import read, save, sha
from .season_lab import Lab, VScore, run_numeric, digest, evaluate_h
from .season_seal import file_hash, load_prediction, require
from .season_objective import violation


def replay(root):
    seal, final = read(root/"choices.json"), read(root/"final.json")
    require(file_hash(root/"choices.json") == final["choices_sha256"], "changed seal")
    require(seal["sealed"] <= final["started"], "test opened before lock")
    report = {}
    for task in ("H", "V"):
        lab = Lab(task, root)
        scores, cache = {}, {}
        judge = None
        try:
            if task == "H":
                with np.load("judge_H_v.npz") as data:
                    truth = dict(data)
            public = {}
            if task == "V":
                # Keep just one judge in GPU memory at a time.
                for s in seal[task]["leaders"].values():
                    if s["digest"] not in public:
                        locked = load_prediction(root, task, s)
                        np.save(root/"recheck.npy", locked[:50])
                        public[s["digest"]] = lab.judge.score(root/"recheck.npy")
                lab.close()
                judge = VScore("test")
            for label, s in seal[task]["leaders"].items():
                key = (s["arm"], s["id"])
                if key not in cache:
                    folder = root / (task+"_"+s["arm"])
                    row = read(folder / ("round-%06d.json" % s["id"]))
                    require(sha(row["code"]) == s["code_sha256"], "changed code")
                    output = load_prediction(root, task, s)
                    events = [] if s["arm"] == "agent" and "events" in row else None
                    fresh = run_numeric(row["code"], lab.arrays, 120, events)
                    if task == "V":
                        fresh = fresh.clip(0, 12)
                        pub = public[s["digest"]]
                        np.save(root/"recheck.npy", output[50:])
                        priv = judge.score(root/"recheck.npy")
                    else:
                        pub = evaluate_h(output, s["fraction"], lab.truth)
                        priv = evaluate_h(output, s["fraction"], truth)
                    require(abs(pub["score"] - s["public"]) <= 1e-7, "different validation score")
                    require(abs(priv["score"] - final[task][label]["score"]) <= 1e-7, "different test score")
                    for metric, value in priv["metrics"].items():
                        require(abs(value-final[task][label]["metrics"][metric]) <= 1e-7, "different metric")
                    goal = read(folder/"budget.json").get("goal", {})
                    cache[key] = dict(id=s["id"], predictions_match=digest(fresh)==s["digest"],
                                      events_match=events == row.get("events") if events is not None else None,
                                      public=pub["score"], private=priv["score"],
                                      public_goal_met=not violation(goal, pub["metrics"]),
                                      private_goal_met=not violation(goal, priv["metrics"]))
                scores[label] = cache[key]
                require(scores[label]["id"] == s["id"] and
                        abs(scores[label]["private"]-final[task][label]["score"]) <= 1e-7,
                        "different locked alias")
                print(task, label, scores[label], flush=True)
        finally:
            if judge:
                judge.close()
            else:
                lab.close()
        report[task] = scores
    save(root/"recheck.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    replay(parser.parse_args().root)
