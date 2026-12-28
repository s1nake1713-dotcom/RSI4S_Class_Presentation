"""Run one independent group of up to five seeds, with a single offline LLM worker."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import traceback

from experiments.starter import run as starter
from experiments.starter.audit import KIT, sources
from experiments.verified import run as live, training as tr
from .cache import HERE, SEEDS, NAMES, manifest
from .design import Graph, panel, require


def definition(root):
    inputs = tr.read(root/"train"/"inputs.json")
    require(inputs == manifest(), "Training code changed")
    files = [p for p in (HERE.parent/"starter").glob("*.py")]
    files += [HERE.parent/"verified"/f"{k}.py" for k in ("run", "batch_qwen")]
    files += [HERE/f"{n}.py" for n in ("run", "design", "score")]
    return dict(inputs=inputs, kit=KIT,
                code={p.relative_to(HERE.parent).as_posix(): tr.digest(p) for p in files})


def training_pin(root, seed):
    folder = root/"train"/f"seed-{seed}"
    names = [f"{k}.{r}.json" for k in NAMES for r in (*tr.repeats(seed), "fit")]
    require(sorted(p.name for p in folder.glob("*.json")) == sorted(names), "Missing training jobs")
    return {name:tr.digest(folder/name) for name in names}


def run_one(args, seed, queue):
    folder = args.root/"seeds"/str(seed)
    calls = {}

    def request(messages):
        reply = Future()
        queue.put((seed, messages, reply))
        return reply.result(timeout=700)

    def ask(label, stage, prompt, data, api):
        target = folder/label
        target.mkdir()
        attempts = []
        calls[label] = dict(stage=stage, attempts=attempts)
        answer = live.call_model(target, stage, prompt, data, api, args, request, attempts)
        calls[label]["action"] = answer
        return answer

    try:
        folder.mkdir(parents=True)
        pins = training_pin(args.root, seed)
        graph = Graph(seed, partial(panel, args.root, seed), ask)
        decision = graph.run()
        require(training_pin(args.root, seed) == pins, "Training cache changed")
        tr.save(folder/"frozen.json", dict(**decision, calls=calls, training=pins))
        print("Frozen", seed, "generations", sum(len(c["attempts"]) for c in calls.values()),
              "unique nodes", len(graph.nodes), flush=True)
    except Exception as exc:
        traceback.print_exc()
        if not (folder/"frozen.json").exists():
            tr.save(folder/"failure.json", dict(seed=seed, error=type(exc).__name__, calls=calls))
    finally:
        queue.put((seed, None, None))


def serve(args, proc, seeds):
    queue, pending, active = Queue(), {}, set(seeds)
    with ThreadPoolExecutor(len(seeds)) as pool:
        jobs = [pool.submit(run_one, args, s, queue) for s in seeds]
        while active:
            seed, msgs, reply = queue.get(timeout=900)
            if msgs is None:
                active.remove(seed)
            else:
                pending[seed] = (msgs, reply)
            if active and pending.keys() == active:
                items = [pending[s] for s in sorted(active)]
                try:
                    proc.stdin.write(starter.compact([x[0] for x in items])+"\n")
                    proc.stdin.flush()
                    replies = json.loads(proc.stdout.readline())
                    require(len(replies) == len(items), "Partial batch")
                    for (_, slot), result in zip(items, replies, strict=True):
                        slot.set_result(result)
                    print("batch", sorted(active), [r["output_tokens"] for r in replies], flush=True)
                except Exception as exc:
                    for _, slot in items:
                        if not slot.done():
                            slot.set_exception(exc)
                pending.clear()
        for job in jobs:
            job.result()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--batch", type=int, choices=[0, 1], required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--infer-python", required=True)
    cli.add_argument("--weights", type=Path, required=True)
    args = cli.parse_args()
    sources(args.kit)
    seeds = SEEDS[5*args.batch:5*args.batch+5]
    for seed in seeds:
        training_pin(args.root, seed)
        require(not (args.root/"seeds"/str(seed)).exists(), "Reusing a terminal state")
    folder = args.root/f"batch-{args.batch}"
    folder.mkdir()
    tr.save(folder/"plan.json", definition(args.root))
    cmd = [args.infer_python, "-B", "-u", "-m", "experiments.verified.batch_qwen", str(args.weights)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8", env={**os.environ, "HF_HUB_OFFLINE":"1"}) as proc:
        try:
            backend = json.loads(proc.stdout.readline())
            require(backend["model"] == "Qwen/Qwen3-8B" and not backend["do_sample"]
                    and backend["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
                    and backend["max_new_tokens"] == 512 and not backend["thinking"], "Unexpected model")
            tr.save(folder/"backend.json", backend)
            print("Backend", backend["model"], backend["revision"], flush=True)
            serve(args, proc, seeds)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.terminate()
    print("DONE", args.batch, flush=True)


if __name__ == "__main__":
    main()
