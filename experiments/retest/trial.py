"""Wrap both CLI phases in the same source replay, band and decision graph."""
import argparse
from functools import partial
from pathlib import Path
import sys

from experiments.feedback import trial as previous
from experiments.verified import training as tr
from experiments.memory import band, learn, trial as original
from experiments.ablation.design import panel, failures
from experiments.verified.verify import evidence
from experiments.memory.cache import manifest
from .design import Graph
from experiments.memory.source import require, SEEDS
from .facts import HERE




def definition(root):
    plan = original.definition(root)
    for name in ("facts.py", "design.py", "protocol.md", "trial.py"):
        plan["code"]["retest/"+name] = tr.digest(HERE/name)
    return plan


def opportunities(root, data):
    """Only after freezing: check all old failures against the new training gate."""
    tests = []
    for record in data["seeds"]:
        seed = record["seed"]
        require(previous.run.training_pin(root, seed) == record["training"], "Cache changed")
        for old in record["archive"]["failures"]:
            parent, model = old["parent"], old["model"]
            base = panel(root, seed, parent)
            child = panel(root, seed, model)
            ev = evidence(base["rows"], child["rows"])
            tests.append(dict(seed=seed, parent=parent, model=model, evidence=ev,
                              fit=child["fit"], failures=failures(ev, child["fit"])))
    return tests


def main():
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("command", choices=["run", "score"])
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    args, _ = cli.parse_known_args()
    lock = learn.verify(args)
    archive = {row["seed"]:row for row in lock["seeds"]}
    previous.SEEDS = SEEDS
    previous.Graph = partial(Graph, archive=archive)
    previous.run.manifest = manifest
    previous.score.score_one = band.score_one
    previous.definition = definition
    if args.command == "run":
        previous.main()
        return
    require(args.out is not None and not args.out.exists(), "Choose a new export path")
    for i in range(2):
        require(tr.read(args.root/f"batch-{i}"/"backend.json") == lock["backend"], "Backend changed")
    # Export the same audited record and append a post-freeze training diagnostic.
    temporary = args.root/"replay-export.json"
    sys.argv[sys.argv.index("--out")+1] = str(temporary)
    previous.main()
    data = tr.read(temporary)
    require(data["plan"]["source_sha256"] == tr.digest(args.root/"memory"/"locked.json"), "Lock changed")
    tr.save(args.out, dict(**data, memory=lock, opportunities=opportunities(args.root, data)))


if __name__ == "__main__":
    main()
