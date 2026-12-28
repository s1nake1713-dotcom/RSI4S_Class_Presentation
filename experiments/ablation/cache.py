"""Run only the training folds and training refits, with a shared immutable budget."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import demo
from experiments.verified import training as tr, refit

SEEDS = tuple(range(20, 30))
ARMS = ("RR", "LR", "RM", "LM", "RT", "LT")
HERE = Path(__file__).resolve().parent
NAMES = [tr.key(p) for p in tr.POLICIES]


def manifest():
    files = [HERE / "protocol.md", HERE / "cache.py",
             *(HERE.parent / "verified" / (k+".py") for k in ("training", "refit", "verify", "score")),
             *(demo.ROOT / (k+".py") for k in ("public_data", "model", "demo"))]
    return dict(seeds=list(SEEDS), bounded=True, sklearn=demo.sklearn.__version__, db=demo.DATABASE_HASH,
                sources={p.relative_to(demo.ROOT).as_posix(): tr.digest(p) for p in files})


def process(job):
    root, seed, name, repeat = job
    if repeat is not None:
        return tr.one((root, seed, repeat, tr.policy(name), True))
    train, _, split = demo.split(demo.d0(), seed)
    result = refit.check(train, tr.policy(name), True)
    tr.save(root / f"seed-{seed}" / f"{name}.fit.json",
            dict(seed=seed, key=name, split=split, result=result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    root = args.root / "train"
    root.mkdir(parents=True)
    tr.save(root / "inputs.json", manifest())
    jobs = [(root, s, k, r) for s, k in product(SEEDS, NAMES) for r in (*tr.repeats(s), None)]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(process, jobs), 1):
            if i % 40 == 0:
                print("trained", i, "/", len(jobs), flush=True)
    tr.save(root / "ready.json", {str(p.relative_to(root)): tr.digest(p)
                                 for p in sorted(root.glob("seed-*/*.json"))})
    print("Training ready", flush=True)


if __name__ == "__main__":
    main()
