"""Post-hoc development control: choose one of six pairs by training OOF alone."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import combinations
from pathlib import Path
from statistics import fmean
import time

from demo import model, np, truth
from sklearn.model_selection import StratifiedKFold
import public_data


SEEDS = (0, 1, 2)
PAIRS = tuple(combinations(model.OPTIONS, 2))


def predict(train, inputs, pair):
    fitted = model.fit("MAT_05", train, policy=pair)
    pred = np.asarray([v["target"] for v in model.predict(fitted, inputs)])
    if pred.shape != (len(inputs),) or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    return pred


def score(y, pred):
    result = float(np.mean((y - pred)**2) * 1000)
    if not np.isfinite(result):
        raise ValueError("Invalid MSE")
    return result


def select_pair(train, seed):
    """Only the 457 training examples enter selection. Ties keep PAIRS order."""
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(train)), [public_data.regions(r) for r in train]))
    y = truth(train)
    scores = {}
    for pair in PAIRS:
        oof = np.full(len(train), np.nan)
        for fit, check in folds:
            oof[check] = predict([train[i] for i in fit],
                                 [dict(inputs=train[i]["inputs"]) for i in check], pair)
        scores[pair] = score(y, oof)
        print(f"seed {seed} {'+'.join(pair)} OOF {scores[pair]:.6f}", flush=True)
    return min(PAIRS, key=scores.__getitem__), scores


def evaluate(rows, seed):
    start = time.perf_counter()
    train, valid, _ = public_data.split(rows, seed)
    pair, scores = select_pair(train, seed)
    print(f"seed {seed} frozen {'+'.join(pair)}", flush=True)
    pred = predict(train, [dict(inputs=r["inputs"]) for r in valid], pair)
    outer = score(truth(valid), pred)
    result = dict(seed=seed, selected_pair="+".join(pair), selected_oof=scores[pair],
                  holdout=outer, ensemble_fits=len(PAIRS)*3 + 1,
                  seconds=round(time.perf_counter() - start, 3),
                  **{"oof_" + "+".join(k): v for k, v in scores.items()})
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused CSV path")
    if not (public_data.ROOT / ".local" / "samples.sqlite").is_file():
        parser.error("Requires the verified local public database")
    if len(PAIRS) != 6:
        raise ValueError("Expected exactly six candidate pairs")
    rows = public_data.d0()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(evaluate, rows, seed) for seed in SEEDS]
        results = [job.result() for job in jobs]
    means = {k: fmean(r[k] for r in results) for k in results[0] if k not in ("seed", "selected_pair")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
        writer.writerow(dict(seed="mean", **means))
    print(means)


if __name__ == "__main__":
    main()
