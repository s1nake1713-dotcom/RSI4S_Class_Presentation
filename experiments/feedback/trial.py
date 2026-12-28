"""Bind a fresh development panel to the existing hashed live and replay paths."""
import argparse
from pathlib import Path
import sys

from experiments.ablation import cache, score as terminals
from experiments.position import design as positions
from experiments.hybrid import run, score, plan_check
from .cache import SEEDS
from .design import Graph

HERE = Path(__file__).resolve().parent


def definition(root):
    plan = plan_check.definition(root)
    for name in ("cache.py", "design.py", "trial.py", "protocol.md"):
        plan["code"]["feedback/" + name] = run.tr.digest(HERE/name)
    return plan


def main():
    if sys.argv[1:2] not in (["run"], ["score"]):
        raise SystemExit("usage: python -m experiments.feedback.trial {run,score} ...")
    command = sys.argv.pop(1)
    # These module-level bindings are confined to this CLI process. Both the
    # worker and the pre-score replay use exactly the same graph and split list.
    cache.SEEDS = terminals.SEEDS = positions.SEEDS = run.SEEDS = score.SEEDS = SEEDS
    run.Graph = score.Graph = Graph
    run.definition = score.definition = definition
    if command == "run":
        run.main()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    score.score(cli.parse_args())


if __name__ == "__main__":
    main()
