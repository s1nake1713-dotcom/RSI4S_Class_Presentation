"""Execute one frozen batch of hybrid proposal experiments on an offline Qwen worker."""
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
from experiments.starter.bridge import call
from experiments.verified import training as tr
from experiments.ablation.cache import SEEDS, manifest
from experiments.ablation.run import training_pin
from experiments.ablation.design import panel, require
from .design import Graph

HERE = Path(__file__).resolve().parent


def definition(root):
    inputs = tr.read(root/"train"/"inputs.json")
    require(inputs == manifest(), "Training code changed")
    files = sorted((HERE.parent/"starter").glob("*.py"))
    files += [HERE.parent/"verified"/f"{k}.py" for k in ("run", "batch_qwen")]
    files += [HERE.parent/"ablation"/f"{k}.py" for k in ("cache", "design", "run", "score")]
    files += [HERE/f"{n}.py" for n in ("run", "design", "score")]
    files.extend([HERE/"protocol.md", HERE.parent/"position"/"design.py"])
    return dict(inputs=inputs, kit=KIT,
                code={p.relative_to(HERE.parent).as_posix(): tr.digest(p) for p in files})


def check_menu(messages, data):
    """Check the list seen by the model, including row order and label assignment."""
    users = [m["content"] for m in messages if m["role"] == "user"]
    require(len(users) == 1, "Unexpected task messages")
    text = users[0]
    offset = text.find('{"task":')
    require(offset >= 0, "Missing serialized task")
    task = json.JSONDecoder().raw_decode(text, offset)[0]["task"]
    require(task == data, "Displayed task or menu changed")


def validate_action(out, data, api):
    if any(not isinstance(v, str) or not v.strip() for v in out.values()):
        raise ValueError("Invalid argument")
    if api["name"] == "propose_other":
        options = [r["name"] for r in data["menu"]]
        require(len(set(options)) == len(options) >= 1 and data["anchor"]["name"] not in options,
                "Ambiguous exploration menu")
        if out["explore"] not in options:
            raise ValueError("Expected one exact explorer token")
    if api["name"] == "propose_two":
        options = [r["code"] if r.get("code") is not None else r["name"] for r in data["menu"]]
        require(len(set(options)) == len(options) >= 2, "Ambiguous menu")
        if (out["first"] not in options or out["second"] not in options or
                out["first"] == out["second"]):
            raise ValueError("Expected two distinct exact menu tokens")


def call_model(folder, stage, prompt, data, api, args, request, attempts):
    """Common live/replay path. Validate both tokens inside the one-retry boundary."""
    role = "task" if stage.startswith("T") else "meta"
    for attempt in range(2):
        prefix = stage + ("-format-retry" if attempt else "")

        def logged(messages):
            if api["name"] in ("propose_two", "propose_other"):
                check_menu(messages, data)
            msg = folder / (prefix + ".request.json")
            ans = folder / (prefix + ".reply.json")
            tr.save(msg, messages)
            reply = request(messages)
            tr.save(ans, reply)
            attempts.append(dict(stage=stage, attempt=attempt, role=role, prompt_sha=tr.digest(msg),
                                 reply_sha=tr.digest(ans), **{k:v for k,v in reply.items() if k != "text"}))
            if not reply["complete"]:
                raise ValueError("Token limit")
            return reply["text"]

        try:
            adjusted = prompt
            if attempt:
                adjusted = "上一次调用未通过格式检查。检查工具字段，按要求原样复制允许值，重发一条完整调用。\n" + prompt
                if api["name"] == "propose_other":
                    adjusted = "explore 必须完整复制 menu 中一个 name 的英文值，不能选 anchor。\n" + adjusted
                if api["name"] == "propose_two":
                    field = "code 的单个大写字母" if data["menu"][0].get("code") else "name 的完整英文特征名"
                    adjusted = f"first 和 second 必须各填一个不同的 {field}，仅从 menu 复制，不能拼接。\n" + adjusted
            action = call(args.kit, role, stage, adjusted, data, api, logged)
            validate_action(action, data, api)
            tr.save(folder / (stage + ".action.json"), action)
            return action
        except (TypeError, KeyError, ValueError) as exc:
            tr.save(folder / (prefix + ".invalid.json"), dict(error=type(exc).__name__))
            if attempt:
                raise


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
        answer = call_model(target, stage, prompt, data, api, args, request, attempts)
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
    ready = tr.read(args.root/"train"/"ready.json")
    for seed in seeds:
        pins = training_pin(args.root, seed)
        require(all(ready[f"seed-{seed}/{k}"] == v for k, v in pins.items()), "Training cache changed")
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
