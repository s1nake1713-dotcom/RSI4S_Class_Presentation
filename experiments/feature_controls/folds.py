"""Post-hoc training-fold diagnostics. Both models include overlap. Errors are MSE x 1000."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from math import fsum, isclose
from pathlib import Path

from demo import model, np, truth
from sklearn.model_selection import StratifiedKFold
import public_data
from .search import predict, score


SEEDS = (0, 1, 2)
PAIRS = {name: tuple(k for k in model.OPTIONS if k in ("overlap", name))
         for name in ("loading", "radial")}


def evaluate(train, seed):
    if len(train) != 457 or seed not in SEEDS:
        raise ValueError("Expected 457 pilot training records")
    y = truth(train)
    split = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = split.split(np.zeros(len(train)), [public_data.regions(r) for r in train])
    result = []
    for index, (fit, check) in enumerate(folds, 1):
        records = [train[i] for i in fit]
        inputs = [dict(inputs=train[i]["inputs"]) for i in check]
        errors = {k: score(y[check], predict(records, inputs, pair)) for k, pair in PAIRS.items()}
        result.append(dict(seed=seed, fold=index, n=len(check), **errors,
                           radial_minus_loading=errors["radial"] - errors["loading"]))
    return result


def verify(results):
    # The reference table is used only after fitting, for its two OOF columns.
    with Path(__file__).with_name("search.csv").open(encoding="utf-8", newline="") as f:
        reference = {row["seed"]: row for row in csv.DictReader(f)}
    for seed in SEEDS:
        rows = [r for r in results if r["seed"] == seed]
        n = sum(r["n"] for r in rows)
        if n != 457 or len(rows) != 3:
            raise ValueError("Incomplete fold coverage")
        means = {}
        for k, pair in PAIRS.items():
            means[k] = fsum(r[k] * r["n"] for r in rows) / n
            expected = float(reference[str(seed)]["oof_" + "+".join(pair)])
            if not isclose(means[k], expected, rel_tol=1e-12):
                raise ValueError(f"OOF mismatch for seed {seed}, {k}")
        print(seed, means, means["radial"] - means["loading"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused CSV path")
    if not (public_data.ROOT / ".local" / "samples.sqlite").is_file():
        parser.error("Requires the verified local public database")
    rows = public_data.d0()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(evaluate, public_data.split(rows, seed)[0], seed) for seed in SEEDS]
        result = [row for job in jobs for row in job.result()]
    verify(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
