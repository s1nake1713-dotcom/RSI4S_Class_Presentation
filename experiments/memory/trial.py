"""Wrap both CLI phases in the same source replay, band and decision graph."""
import argparse
from functools import partial
from pathlib import Path
import sys

from experiments.feedback import trial as previous
from experiments.verified import training as tr
from . import band, learn
from .cache import manifest
from .design import Graph
from .source import require, HERE, SEEDS

base_definition = previous.definition


def definition(root):
    plan = base_definition(root)
    for rel in ("feedback/revision.py", "feedback/action.py", "memory/design.py", "memory/trial.py",
                "ablation/audit.py", "ablation/report.py"):
        plan["code"][rel] = tr.digest(HERE.parent/rel)
    sha = tr.digest(root/"memory"/"locked.json")
    require(tr.read(root/"train"/"source.json") == dict(sha256=sha), "Source changed after training")
    return dict(**plan, source_sha256=sha)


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
    # Export the same audited record with one additional, pre-locked source table.
    temporary = args.root/"replay-export.json"
    sys.argv[sys.argv.index("--out")+1] = str(temporary)
    previous.main()
    data = tr.read(temporary)
    require(data["plan"]["source_sha256"] == tr.digest(args.root/"memory"/"locked.json"), "Lock changed")
    tr.save(args.out, dict(**data, memory=lock))


if __name__ == "__main__":
    main()
