"""Score only frozen MAT_05 choices, histories and controls after all arms finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import demo
import numpy as np

from .training import ANCHOR, SEEDS, policy, read, save, project


ARMS = ("original", "cell", "enhanced", "rule")


def snapshot(root):
    """Read and hash the same bytes. No dataset access until all 20 states exist."""
    rows = []
    for seed in SEEDS:
        names = {"base", ANCHOR}
        decisions = {}
        split = None
        for arm in ARMS:
            folder = root / "arms" / arm / str(seed)
            frozen, failed = folder / "frozen.json", folder / "failure.json"
            if frozen.exists() == failed.exists():
                raise ValueError(f"Expected exactly one terminal state for {arm}/{seed}")
            path = frozen if frozen.exists() else failed
            raw = path.read_bytes()
            record = json.loads(raw)
            if not isinstance(record, dict) or not record:
                raise ValueError(f"Empty terminal state for {arm}/{seed}")
            if record.get("arm", arm) != arm or record.get("seed", seed) != seed:
                raise ValueError(f"Wrong terminal state for {arm}/{seed}")
            info = dict(sha256=sha256(raw).hexdigest())
            decisions[arm] = info
            if path == failed:
                info["failure"] = True
                continue
            if record["seed"] != seed or record["arm"] != arm:
                raise ValueError("Incorrect arm or seed")
            digest = record["split"]
            if not isinstance(digest, str) or not digest or (split is not None and digest != split):
                raise ValueError(f"Inconsistent holdout for seed {seed}")
            split = digest
            history = record["history"]
            if not isinstance(history, list) or len(history) != 3 or history[0] != "base":
                raise ValueError("Expected T00, T01 and T02 configurations")
            for name in [*history, record["choice"]]:
                policy(name)  # Require canonical feature order before any scoring.
                names.add(name)
            info["choice"] = record["choice"]
        rows.append(dict(seed=seed, split=split, decisions=decisions, names=sorted(names)))
    return rows


def score_one(job):
    seed, digest, name, bounded = job
    train, held, split = demo.split(demo.d0(), seed)
    if split != digest or (len(train), len(held)) != (457, 100):
        raise ValueError("Holdout changed")
    model = demo.model.fit("MAT_05", train, policy=policy(name))
    inputs = [dict(inputs=r["inputs"]) for r in held]
    pred = np.asarray([r["target"] for r in demo.model.predict(model, inputs)], dtype=float)
    if pred.shape != (len(held),) or not np.all(np.isfinite(pred)):
        raise ValueError(f"Invalid predictions for {seed}/{name}")
    residual = demo.truth(held) - project(pred, bounded)
    loss = 1000 * residual**2
    if not np.all(np.isfinite(loss)):
        raise ValueError(f"Non-finite loss for {seed}/{name}")
    regions = np.asarray([demo.regions(r) for r in held])
    groups = {str(k): dict(n=int((regions == k).sum()), mse=float(loss[regions == k].mean()))
              for k in sorted(set(regions))}
    return seed, name, dict(mse=float(loss.mean()), mae100=float(100 * np.mean(abs(residual))),
                            groups=groups, finite=True, n=len(held))


def score(root, workers=8):
    root = Path(root)
    target, pins = root / "outer.json", root / "outer-pins.json"
    if target.exists():
        raise FileExistsError("Scores already exist")
    if workers < 1:
        raise ValueError("Expected at least one worker")
    plan = snapshot(root)
    manifest = read(root/"train"/"inputs.json")
    for arm in ARMS:
        if read(root/"arms"/arm/"plan.json")["inputs"] != manifest:
            raise ValueError("Training manifest changed after inference")
    if pins.exists():
        if read(pins) != plan:
            raise ValueError("Terminal states differ from the original scoring plan")
    else:
        save(pins, plan)
    if snapshot(root) != plan:
        raise ValueError("Terminal state changed while pinning")

    rows, jobs = {}, []
    data = demo.d0()
    for entry in plan:
        seed = entry["seed"]
        _, _, split = demo.split(data, seed)
        if entry["split"] is not None and entry["split"] != split:
            raise ValueError(f"Frozen split mismatch for seed {seed}")
        rows[seed] = dict(seed=seed, split=split, scores={}, decisions=entry["decisions"])
        jobs.extend((seed, split, name, manifest.get("bounded", False)) for name in entry["names"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed, name, result in pool.map(score_one, jobs):
            rows[seed]["scores"][name] = result
    if snapshot(root) != plan or read(pins) != plan:
        raise ValueError("Terminal states changed during scoring")
    save(target, list(rows.values()))
    print(f"Verified {len(SEEDS)*len(ARMS)} terminal states, scored {len(jobs)} unique fits.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    score(args.root, args.workers)
