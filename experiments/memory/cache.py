"""Build a new training cache only after the source summaries are locked."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import demo
import numpy as np
from experiments.ablation import cache
from experiments.verified import training as tr
from . import band
from .source import SEEDS, HERE, require


def manifest():
    cache.SEEDS = SEEDS
    result = cache.manifest()
    for name in ("band.py", "source.py", "learn.py", "cache.py", "protocol.md"):
        result["sources"]["experiments/memory/"+name] = tr.digest(HERE/name)
    return dict(**result, band=band.BAND)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    memory = args.root/"memory"/"locked.json"
    entries = tr.read(memory)["seeds"]
    root = args.root/"train"
    root.mkdir()
    tr.save(root/"source.json", dict(sha256=tr.digest(memory)))
    tr.save(root/"inputs.json", manifest())
    band.install_target()
    for seed, entry in zip(SEEDS, entries, strict=True):
        train, _, split = demo.split(demo.d0(), seed)
        require((entry["seed"], entry["split"]) == (seed, split) and len(train) == 457,
                "Source training split mismatch")
        y = demo.truth(train)
        require(np.isfinite(y).all() and np.var(y) > 0 and np.min(y) >= 2., "Degenerate target")
    print("Training coverage and variance checked", flush=True)
    jobs = [(root, s, k, r) for s,k in product(SEEDS, cache.NAMES) for r in (*tr.repeats(s), None)]
    with ProcessPoolExecutor(args.workers, initializer=band.install_target) as pool:
        for i, _ in enumerate(pool.map(cache.process, jobs), 1):
            if i % 40 == 0:
                print("trained", i, "/", len(jobs), flush=True)
    tr.save(root/"ready.json", {str(p.relative_to(root)):tr.digest(p)
                                for p in sorted(root.glob("seed-*/*.json"))})
    print("Training ready", flush=True)


if __name__ == "__main__":
    main()
