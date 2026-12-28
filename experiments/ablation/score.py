"""Verify all policy transitions from saved private messages before any held-out scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json
import re
from tempfile import TemporaryDirectory

from experiments.starter.audit import sources
from experiments.verified import run as live, training as tr
from experiments.verified.score import score_one
from .cache import SEEDS
from .design import Graph, panel, require
from .run import definition, training_pin


def replay(args, seed, terminal):
    folder = args.root/"seeds"/str(seed)
    called = {}
    with TemporaryDirectory() as temp:
        def ask(label, stage, prompt, data, api):
            original = folder/label
            check = Path(temp)/label
            check.mkdir()
            attempts = []

            def recorded(messages):
                name = stage + ("-format-retry" if attempts else "")
                require(messages == tr.read(original/(name+".request.json")), "Incorrect model input")
                value = tr.read(original/(name+".reply.json"))
                require(set(value) == {"text", "input_tokens", "output_tokens", "seconds", "complete"},
                        "Unexpected reply fields")
                require(0 < value["input_tokens"] <= 8192 and 0 < value["output_tokens"] <= 512,
                        "Generation budget exceeded")
                return value

            action = live.call_model(check, stage, prompt, data, api, args, recorded, attempts)
            require({p.name:tr.digest(p) for p in original.iterdir()} ==
                    {p.name:tr.digest(p) for p in check.iterdir()}, "Request, answer or tool mismatch")
            called[label] = dict(stage=stage, attempts=attempts, action=action)
            return action

        result = Graph(seed, partial(panel, args.root, seed), ask).run()
        require({p.name for p in folder.iterdir() if p.is_dir()} == set(called), "Unexpected requests")
        require(dict(**result, calls=called, training=training_pin(args.root, seed)) == terminal,
                "Frozen record differs from replay")


def snapshot(root):
    pins = {}
    for s in SEEDS:
        d = root/"seeds"/str(s)
        name = "failure.json" if (d/"failure.json").exists() else "frozen.json"
        require((d/name).is_file() and not (name == "failure.json" and (d/"frozen.json").exists()),
                f"Missing or duplicate terminal state {s}")
        pins[str(s)] = {"file":name, "sha256":tr.digest(d/name)}
    return pins


def verify(args):
    root = args.root
    sources(args.kit)
    pins = snapshot(root)
    definition_now = definition(root)
    backend = tr.read(root/"batch-0"/"backend.json")
    for i in range(2):
        require(tr.read(root/f"batch-{i}"/"plan.json") == definition_now, "Code changed")
        require(tr.read(root/f"batch-{i}"/"backend.json") == backend, "Backend changed")
    ready = tr.read(root/"train"/"ready.json")
    records, failures, jobs = [], [], []
    for s in SEEDS:
        pin = pins[str(s)]
        f = root/"seeds"/str(s)/pin["file"]
        record = tr.read(f)
        require(record["seed"] == s and tr.digest(f) == pin["sha256"], "Terminal mismatch")
        if pin["file"] == "failure.json":
            failures.append(record)
            continue
        replay(args, s, record)
        require(all(ready[f"seed-{s}/{k}"] == v for k,v in record["training"].items()),
                "Changed training data")
        names = set(record["summary"]) | {tr.ANCHOR}
        jobs.extend((s, record["split"], name, True) for name in sorted(names))
        records.append(record)
    require(snapshot(root) == pins, "Terminals changed during replay")
    return dict(plan=definition_now, backend=backend, pins=pins, failures=failures, seeds=records), jobs


def score(args):
    public, jobs = verify(args)
    pins = args.root/"scoring-plan.json"
    plan = dict(pins=public["pins"], jobs=[list(job) for job in jobs])
    if pins.exists():
        require(tr.read(pins) == plan, "Original scoring plan changed")
    else:
        tr.save(pins, plan)
    print("Audited", len(public["seeds"]), "completed splits and",
          len(public["failures"]), "failed splits before scoring", flush=True)
    result = args.root/"scores.json"
    if not result.exists():
        with ProcessPoolExecutor(args.workers) as pool:
            scores = list(pool.map(score_one, jobs))
        tr.save(result, scores)
    scores = tr.read(result)
    completed = {r["seed"]:r for r in public["seeds"]}
    for (s, name, row), job in zip(scores, jobs, strict=True):
        require((s, name) == (job[0], job[2]) and row["finite"] and row["n"] == 100, "Bad score")
        completed[s].setdefault("scores", {})[name] = row
    require(snapshot(args.root) == public["pins"] and tr.read(pins) == plan, "Decisions changed")
    raw = json.dumps(public, ensure_ascii=False, allow_nan=False)
    require(not re.search(r'(?i)(?:https?://|[a-z]:[\\/]|/(?:home|data\d*|users|root|opt)/|'
                          r'Bearer\s|(?:sk-|hf_|ghp_)[\w-]{12,}|<json>|\bapi_key\b|'
                          r'"(?:messages|sample_id|label|holdout|predictions|inputs_path)"\s*:)', raw),
            "Private payload in public artifact")
    tr.save(args.out, public)
    print("Exported", len(scores), "distinct outer fits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    score(parser.parse_args())
