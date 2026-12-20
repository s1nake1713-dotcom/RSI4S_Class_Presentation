"""Offline, post-hoc replay of the six possible two-block feature sets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

from demo import model, np, truth
import public_data


SEEDS = (0, 1, 2)
PAIRS = tuple(combinations(model.OPTIONS, 2))
STRONG = ("overlap", "loading")
RESULTS = public_data.ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(keys):
    ordered = tuple(k for k in model.OPTIONS if k in keys)
    if len(keys) != 2 or ordered not in PAIRS:
        raise ValueError("Expected two distinct feature groups from the pilot")
    return ordered


def verify_path(root, arm, frozen):
    config = root / arm / "T02.json"
    saved = read(config)["enabled_features"]
    trace = read(root / arm / "trace.json")
    if (saved != frozen[arm]["policy"] or saved != [r["action"] for r in trace[:2]]
            or sha256(config.read_bytes()).hexdigest() != frozen[arm]["sha256"]):
        raise ValueError(f"Changed pilot configuration for {arm}")
    return canonical(saved)


def replay(rows, run):
    seed = run["seed"]
    if seed not in SEEDS or run["calls"] != 0:
        raise ValueError("Expected a rule-based development run")
    root = RESULTS / "evidence" / f"seed-{seed}"
    frozen = read(root / "frozen.json")
    rule = verify_path(root, "adaptive", frozen)
    if verify_path(root, "fixed", frozen) != canonical(STRONG):
        raise ValueError("Original fixed endpoint differs from the strong endpoint")
    train, valid, digest = public_data.split(rows, seed)
    if not digest == read(root / "split.json")["holdout_sha256"] == run["holdout_sha256"]:
        raise ValueError("Holdout does not match the pilot")
    features_only = [dict(inputs=r["inputs"]) for r in valid]
    y = truth(valid)
    scores = {}
    for pair in PAIRS:
        fitted = model.fit("MAT_05", train, policy=pair)
        pred = np.array([r["target"] for r in model.predict(fitted, features_only)])
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError("Bad predictions")
        scores[pair] = float(1000 * np.mean((y - pred)**2))
        print(f"seed {seed} {'+'.join(pair)} {scores[pair]:.6f}", flush=True)
    return dict(seed=seed, rule_set="+".join(rule),
                original_fixed=run["fixed"], original_rule=run["adaptive"],
                canonical_strong=scores[canonical(STRONG)], canonical_rule=scores[rule],
                uniform_expectation=fmean(scores.values()),
                **{"+".join(k): v for k, v in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New aggregate CSV path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    if not (public_data.ROOT / ".local" / "samples.sqlite").is_file():
        parser.error("The verified public database .local/samples.sqlite must already exist")
    summary = read(RESULTS / "summary.json")
    if summary["mode"] != "rule" or len(PAIRS) != 6 or len(model.OPTIONS) != 4:
        raise ValueError("Expected the four original feature groups")
    runs = {r["seed"]: r for r in summary["runs"]}
    rows = public_data.d0()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(replay, rows, runs[s]) for s in SEEDS]
        results = [job.result() for job in futures]
    means = {k: fmean(r[k] for r in results) for k in results[0] if k not in ("seed", "rule_set")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
        writer.writerow(dict(seed="mean", **means))
    print(means)


if __name__ == "__main__":
    main()
