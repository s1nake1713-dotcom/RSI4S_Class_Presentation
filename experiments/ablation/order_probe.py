"""Exploratory order probe on frozen prompts. No fitting, scoring or downstream updates."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from functools import partial

from experiments.starter import run as starter
from experiments.starter.bridge import call
from experiments.verified import training as tr
from .cache import SEEDS, NAMES
from .design import Graph, panel, require
from .run import definition


def questions(args, seed):
    folder = args.root/"seeds"/str(seed)
    frozen = tr.read(folder/"frozen.json")
    pending = []

    def ask(label, stage, prompt, data, api):
        observed = frozen["calls"][label]
        action = observed["action"]
        if not label.startswith(("L1", "L2-")):
            return action
        old = data["edits"]
        require(len(observed["attempts"]) == 1 and len(old) >= 3, "Unsupported original task")
        log = folder/label/(stage+".request.json")
        require(tr.digest(log) == observed["attempts"][0]["prompt_sha"], "Wrong prompt pin")
        new = dict(zip(old, reversed(list(old.values()))))
        changed = dict(deepcopy(data), edits=new)
        captures = []
        reply = tr.read(folder/label/(stage+".reply.json"))["text"]

        def collect(messages):
            captures.append(deepcopy(messages))
            return reply

        # Use original reply only to inspect pre-generation messages; ignore its decoded action.
        for inputs in (data, changed):
            call(args.kit, "task", stage, prompt, inputs, api, collect)
        require(captures[0] == tr.read(log), "Original messages differ")
        require(captures[0] != captures[1], "No permutation in model input")
        target = args.private/str(seed)/label
        tr.save(target/"request.json", captures[1])
        pending.append((dict(seed=seed, stage=stage, parent=data["parent"], old=old, new=new,
                             original=action["pair"], before_sha=tr.digest(log),
                             after_sha=tr.digest(target/"request.json")),
                        prompt, changed, api, target, captures[1]))
        return action

    rebuilt = Graph(seed, partial(panel, args.root, seed), ask).run()
    require(all(frozen[k] == v for k,v in rebuilt.items()) and len(pending) == 2, "Replay mismatch")
    return pending


def generate(proc, batch, kit):
    proc.stdin.write(starter.compact([item[-1] for item in batch])+"\n")
    proc.stdin.flush()
    replies = json.loads(proc.stdout.readline())
    for (row, prompt, data, api, folder, messages), reply in zip(batch, replies, strict=True):
        tr.save(folder/"reply.json", reply)
        row.update({k:v for k,v in reply.items() if k != "text"})
        row["reply_sha"] = tr.digest(folder/"reply.json")

        def decode(expected):
            require(messages == expected, "Changed order probe input")
            if not reply["complete"]:
                raise ValueError("Truncated")
            return reply["text"]

        try:
            output = call(kit, "task", row["stage"], prompt, data, api, decode)
            selected = output["pair"]
            require(selected in ("AB", "AC", "AD", "BC", "BD", "CD"), "Bad pair")
            before = sorted([row["old"][k] for k in row["original"]], key=NAMES.index)
            after = sorted([row["new"][k] for k in selected], key=NAMES.index)
            row.update(reversed_pair=selected, before=before, after=after,
                       same_codes=row["original"] == selected, same_models=before == after)
        except (TypeError, KeyError, ValueError) as exc:
            row["error"] = type(exc).__name__
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--infer-python", required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(definition(args.root) == tr.read(args.root/"batch-0"/"plan.json"), "Changed implementation")
    args.private.mkdir(parents=True)
    tasks = [item for seed in SEEDS for item in questions(args, seed)]
    tasks.sort(key=lambda t:(t[0]["stage"], t[0]["seed"]))
    cmd = [args.infer_python, "-B", "-u", "-m", "experiments.verified.batch_qwen", str(args.weights)]
    rows = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf8", env={**os.environ, "HF_HUB_OFFLINE":"1"}) as proc:
        backend = json.loads(proc.stdout.readline())
        require(backend == tr.read(args.root/"batch-0"/"backend.json"), "Backend changed")
        for i in range(0, len(tasks), 5):
            rows.extend(generate(proc, tasks[i:i+5], args.kit))
            print("Probe replies", len(rows), flush=True)
        proc.stdin.close()
    for stage in ("T01", "T02"):
        values = [r for r in rows if r["stage"] == stage]
        print(stage, len(values), "errors", sum("error" in r for r in values),
              "same codes", sum(r.get("same_codes", False) for r in values),
              "same models", sum(r.get("same_models", False) for r in values))
    tr.save(args.out, dict(backend=backend, source=tr.digest(Path(__file__)), rows=rows))


if __name__ == "__main__":
    main()
