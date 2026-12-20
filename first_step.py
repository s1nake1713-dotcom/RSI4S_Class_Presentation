"""Supplementary ablation. Rescore the saved first actions without further selection."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

from demo import d0, split, task, truth, save, load_task, np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(folder, seed):
    root = folder / f"seed-{seed}"
    start = time.perf_counter()
    train, valid, digest = split(d0(), seed)
    if read(root / "split.json")["holdout_sha256"] != digest:
        raise ValueError("Changed cohort")
    pred = {}
    result = dict(seed=seed)
    for name in ("fixed", "adaptive"):
        config = root / name / "T01.json"
        trace = read(config.with_name("trace.json"))
        if (len(trace) < 2 or load_task(config) != [trace[0]["action"]] or
                sha256(config.read_bytes()).hexdigest() != trace[1]["config_sha256"]):
            raise ValueError("First action does not match saved evidence")
        result[name + "_action"] = trace[0]["action"]
        pred[name] = task(train, [dict(inputs=r["inputs"]) for r in valid], config)
    for name, vals in pred.items():
        result[name] = float(1000*np.mean((truth(valid) - vals)**2))
    result["seconds"] = round(time.perf_counter()-start, 3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    expected = read(args.folder / "plan.json")["planned_seeds"]
    for seed in args.seeds or expected:
        if seed not in expected:
            parser.error("Use a seed from this run")
        row = measure(args.folder, seed)
        save(args.folder / f"seed-{seed}" / "first_step.json", row)
        print(row, flush=True)
    paths = [args.folder / f"seed-{s}" / "first_step.json" for s in expected]
    if all(p.is_file() for p in paths):
        records = [read(p) for p in paths]
        with (args.folder / "first_step.csv").open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(records[0]))
            out.writeheader()
            out.writerows(records)
