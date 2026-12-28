"""Prepare an identical training-only, matched-fold evaluation service for all arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import demo
import numpy as np

SEEDS = tuple(range(10, 15))
OPTIONS = tuple(demo.model.OPTIONS)
POLICIES = [p for size in (0, 1, 2) for p in combinations(OPTIONS, size)]
ANCHOR = "loading+overlap"


def key(policy):
    if len(policy) != len(set(policy)) or not set(policy) <= set(OPTIONS) or len(policy) > 2:
        raise ValueError("Invalid policy")
    return "+".join(k for k in OPTIONS if k in policy) or "base"


def policy(name):
    parts = () if name == "base" else tuple(name.split("+"))
    if key(parts) != name:
        raise ValueError("Non-canonical feature set")
    return parts


def repeats(seed):
    return [seed, 101, 102, 103, 104, 105, 106]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def project(values, bounded):
    """Apply the same output constraint during validation, refit and final scoring."""
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite raw predictions")
    return np.maximum(array, 2.) if bounded else array


def one(job):
    root, seed, repeat, group, bounded = job
    loc = root / f"seed-{seed}" / f"{key(group)}.{repeat}.json"
    train, _, split_hash = demo.split(demo.d0(), seed)
    if loc.exists():
        d = read(loc)
        if (d["split"], d["key"], d["repeat"]) != (split_hash, key(group), repeat):
            raise ValueError("Incompatible cache")
        return
    strata = np.asarray([demo.regions(r) for r in train])
    kf = demo.StratifiedKFold(n_splits=3, shuffle=True, random_state=repeat)
    oof = np.full(len(train), np.nan)
    for fit, check in kf.split(np.zeros(len(train)), strata):
        fitted = demo.model.fit("MAT_05", [train[i] for i in fit], policy=group)
        rows = [dict(inputs=train[j]["inputs"]) for j in check]
        oof[check] = [p["target"] for p in demo.model.predict(fitted, rows)]
    if len(train) != 457 or not np.all(np.isfinite(oof)):
        raise ValueError("Bad training predictions")
    residual = demo.truth(train) - project(oof, bounded)
    loss = residual**2 * 1000
    by_region = {str(k): dict(n=int((strata == k).sum()), mse=float(loss[strata == k].mean()))
                 for k in sorted(set(strata))}
    signals = {}
    if repeat == seed:
        blocks = [demo.model.candidates(r["inputs"]) for r in train]
        for k in OPTIONS:
            if k in group:
                continue
            cols = np.array([b[k] for b in blocks]).T
            signals[k] = max((abs(float(demo.spearmanr(v, residual).statistic))
                              for v in cols if np.ptp(v) > 0 and np.ptp(residual) > 0), default=0.)
    save(loc, dict(seed=seed, split=split_hash, key=key(group), repeat=repeat,
                   mse=float(1000*np.mean(residual**2)), mae=float(100*np.mean(abs(residual))),
                   groups=by_region, signals=signals))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--bounded", action="store_true")
    args = cli.parse_args()
    manifest = dict(seeds=SEEDS, bounded=args.bounded, sklearn=demo.sklearn.__version__, db=demo.DATABASE_HASH,
                    sources={p.name: digest(p) for p in [Path(__file__), demo.ROOT/"model.py",
                                                         demo.ROOT/"demo.py", demo.ROOT/"public_data.py"]})
    pin = args.out/"inputs.json"
    if pin.exists():
        if read(pin) != json.loads(json.dumps(manifest)):
            raise ValueError("Use a fresh cache for a changed evaluator")
    else:
        save(pin, manifest)
    jobs = [(args.out, s, repeats(s)[i], p, args.bounded) for s in SEEDS for i in range(7) for p in POLICIES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(one, jobs), 1):
            if i % 11 == 0:
                print(f"ready {i}/{len(jobs)}", flush=True)
    print("training-only cache complete", flush=True)


if __name__ == "__main__":
    main()
