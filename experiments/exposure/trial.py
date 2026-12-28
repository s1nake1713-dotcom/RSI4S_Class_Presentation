"""Live evidence exposure ablation, full message replay, then sealed scoring."""
import argparse
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from queue import Queue
import re
import subprocess
from tempfile import TemporaryDirectory

from experiments.ablation.design import panel, require
from experiments.ablation.run import training_pin
from experiments.ranking.trial import definition as previous_definition
from experiments.hybrid import run
from experiments.memory import band
from experiments.verified import training as tr
from .design import measurements, path
from .policy import ARMS, HERE, SOURCE, identifier, models, source_cases, numeric


base_validate = run.validate_action


def validate_action(out, data, api):
    base_validate(out, data, api)
    if api["name"].startswith("forecast_"):
        numeric(out)


def definition(args):
    plan = previous_definition(args)
    for name in ("design.py", "policy.py", "protocol.md", "trial.py"):
        plan["code"]["exposure/"+name] = tr.digest(HERE/name)
    plan["code"]["ranking/evidence/trial.json"] = tr.digest(SOURCE)
    return plan


def check_inputs(root, cases):
    original = {d["seed"]:d for d in tr.read(HERE.parent/"calibration"/"evidence"/"trial.json")["seeds"]}
    for seed in sorted({c["seed"] for c in cases}):
        require(training_pin(root, seed) == original[seed]["training"], "Training cache changed")


def execute(args, case, arm, target, request):
    calls = []
    def ask(stage, prompt, data, api):
        folder = target/str(len(calls))
        folder.mkdir()
        attempts = []
        def submit(messages):
            return request(folder.name, stage, len(attempts), messages)
        action = run.call_model(folder, stage, prompt, data, api, args, submit, attempts)
        calls.append(dict(stage=stage, attempts=attempts, action=action))
        return action
    row = path(case, arm, partial(panel, args.root, case["seed"]), ask)
    require(len(calls) == 7, "Incomplete path")
    tr.save(target/"path.json", dict(**row, calls=calls))


def branch(args, case, worker, selector, order):
    root = args.root/case["id"]
    arms = [a for a in ARMS if a[2] == selector and a[1] == order]
    waiting = Queue()
    def job(arm):
        target = root/arm
        def submit(idx, stage, attempt, messages):
            # Replay the exact signed-off forecast and recommendation before applying
            # a different ranker. Only F sees the measurements for this branch.
            if selector != "L" and int(idx) < 6:
                prefix = root/(arm[:2]+"L")/idx/(stage+("-format-retry" if attempt else ""))
                require(tr.read(prefix.with_suffix(".request.json")) == messages, "Prefix mismatch")
                return tr.read(prefix.with_suffix(".reply.json"))
            reply = Future()
            waiting.put((arm, messages, reply))
            return reply.result(timeout=600)
        try:
            target.mkdir()
            execute(args, case, arm, target, submit)
        finally:
            waiting.put((arm, None, None))
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(job, arm) for arm in arms]
        active = set(arms)
        pending = {}
        while active:
            arm, messages, reply = waiting.get(timeout=640)
            if messages is None:
                active.remove(arm)
            else:
                pending[arm] = (messages, reply)
            if active and pending.keys() == active:
                batch = [pending[k] for k in ARMS if k in active]
                try:
                    worker.stdin.write(run.starter.compact([m for m,_ in batch])+"\n")
                    worker.stdin.flush()
                    replies = json.loads(worker.stdout.readline())
                    require(len(replies) == len(batch), "Incomplete batch")
                    for (_, result), ans in zip(batch, replies, strict=True):
                        result.set_result(ans)
                    print(case["id"], [r["output_tokens"] for r in replies], flush=True)
                except Exception as exc:
                    for _, result in batch:
                        if not result.done():
                            result.set_exception(exc)
                pending.clear()
        for future in jobs:
            future.result()


def live(args, case, worker):
    root = args.root/case["id"]
    root.mkdir()
    for order in "FR":
        for selector in "LPS":
            branch(args,case,worker,selector,order)
    tr.save(root/"pins.json", {a:tr.digest(root/a/"path.json") for a in ARMS})
    print("FROZEN", case["id"], flush=True)


def run_batch(args, cases):
    folder = args.root/f"batch-{args.batch}"
    folder.mkdir()
    tr.save(folder/"plan.json", definition(args))
    check_inputs(args.root, cases)
    cmd = [args.infer_python, "-B", "-u", "-m", "experiments.verified.batch_qwen", str(args.weights)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf8", env={**os.environ, "HF_HUB_OFFLINE":"1"}) as worker:
        try:
            backend = json.loads(worker.stdout.readline())
            require(backend == tr.read(SOURCE)["backend"], "Changed backend")
            tr.save(folder/"backend.json", backend)
            print("Backend", backend["model"], backend["revision"], flush=True)
            for c in cases[args.batch::2]:
                live(args, c, worker)
        finally:
            worker.stdin.close()
    check_inputs(args.root, cases)
    print("DONE", args.batch, flush=True)


def replay(args, case, arm, pin):
    original = args.root/case["id"]/arm
    def recorded(idx, stage, attempt, messages):
        prefix = original/idx/(stage+("-format-retry" if attempt else ""))
        require(tr.read(prefix.with_suffix(".request.json")) == messages, "Prompt or routing mismatch")
        reply = tr.read(prefix.with_suffix(".reply.json"))
        require(set(reply) == {"text","input_tokens","output_tokens","complete","seconds"}
                and 0 < reply["input_tokens"] <= 8192 and 0 < reply["output_tokens"] <= 512, "Reply changed")
        return reply
    def files(root):
        return {p.relative_to(root):tr.digest(p) for p in root.rglob("*") if p.is_file()}
    with TemporaryDirectory() as tmp:
        execute(args, case, arm, Path(tmp), recorded)
        require(files(Path(tmp)) == files(original), "Replay mismatch")
    require(tr.digest(original/"path.json") == pin, "Decision changed")
    return tr.read(original/"path.json")


def score(args, cases):
    plan = definition(args)
    backend = tr.read(SOURCE)["backend"]
    check_inputs(args.root, cases)
    for batch in (0,1):
        folder = args.root/f"batch-{batch}"
        require(tr.read(folder/"plan.json") == plan and tr.read(folder/"backend.json") == backend,
                "Policy or backend changed")
    frozen = {c["id"]:tr.read(args.root/c["id"]/"pins.json") for c in cases}
    for c in cases:
        c["arms"] = {a:replay(args,c,a,frozen[c["id"]][a]) for a in ARMS}
        for arm in ARMS:
            require(c["arms"][arm]["calls"][:6] == c["arms"][arm[:2]+"L"]["calls"][:6],
                    "Ranking comparator did not use the same prefix")
    print("All paths replayed", len(cases)*len(ARMS), flush=True)
    jobs = set()
    for c in cases:
        # Only now read both possible experiments and schedule outer evaluations.
        seed = c["seed"]
        items = {m:panel(args.root,seed,m) for m in models(c)}
        require(len(items) == 6, "Expected two follow-ups")
        c["summary"] = {m:{k:r[k] for k in ("mse","signals","fit")} for m,r in items.items()}
        c["checks"] = {m:measurements(items["overlap" if "+" in m else "base"],r)
                       for m,r in items.items() if m != "base"}
        jobs.update((seed,c["split"],m,True) for m in items)
    jobs = sorted(jobs)
    lock = dict(frozen=frozen, jobs=list(map(list,jobs)))
    fp, scores = args.root/"scoring-plan.json", args.root/"scores.json"
    if fp.exists():
        require(tr.read(fp) == lock, "Different score plan")
    else:
        require(not scores.exists(), "Stray scores")
        tr.save(fp, lock)
    if not scores.exists():
        with ProcessPoolExecutor(args.workers) as pool:
            tr.save(scores, list(pool.map(band.score_one,jobs)))
    lookup = {}
    for job, (seed, name, result) in zip(jobs, tr.read(scores), strict=True):
        require((seed,name) == (job[0],job[2]) and result["n"] == 100 and result["finite"], "Bad score")
        lookup[seed,name] = result
    for c in cases:
        c["scores"] = {m:lookup[c["seed"],m] for m in models(c)}
        require(frozen[c["id"]] == {k:identifier(v) for k,v in c["arms"].items()}, "Broken pin")
    check_inputs(args.root, cases)
    public = dict(plan=plan,backend=backend,cases=cases,frozen=frozen,
                  pins={c["id"]:identifier(c) for c in cases})
    raw = json.dumps(public, ensure_ascii=False, allow_nan=False)
    require(not re.search(r'(?i)(?:https?://|[a-z]:[\\/]|/(?:home|data\d*|users|root|opt)/|'
                          r'Bearer\s|(?:sk-|hf_|ghp_)[\w-]{12,}|<json>|\bapi_key\b|'
                          r'"(?:messages|sample_id|label|holdout|predictions|inputs_path)"\s*:)', raw),
            "Private payload in public artifact")
    tr.save(args.out, public)
    print("Exported", len(jobs), "distinct outer fits", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("run","score"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--infer-python")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--batch", type=int, choices=(0,1))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    run.validate_action = validate_action
    (run_batch if args.command == "run" else score)(args, source_cases())
