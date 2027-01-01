"""Post-run numerical quality review. Never opens withheld targets or changes the seal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .season import measured, read, save
from .season_lab import digest, run_numeric
from .season_seal import file_hash, inspect_arm, load_prediction, require
from .season_objective import review

TOLERANCE = 1e-6


def check(root, jobs):
    choice = read(root / "choices.json")
    final = read(root / "final.json")
    require(file_hash(root / "choices.json") == final["choices_sha256"], "invalid seal")
    records = inspect_arm(root / "V_agent")[2]
    valid = [r for r in records if r["score"] is not None]
    scored = [r for r in records if measured(r) is not None]
    with np.load("design.npz") as data:
        z = data["X"][:, [0, 1, 3, 4] + list(range(5, 305))].copy()
        z[:, :2] = np.log1p(z[:, :2])
        z = (z - z[:150].mean(0)) / (1e-5 + z[:150].std(0))
        arrays = [z[:150], data["Y"], z[150:]]
    folder = root / "quality"
    folder.mkdir(exist_ok=True)

    def evaluate(r):
        i = r["id"]
        output = folder / f"check-{i:06d}.json"
        saved = root / "V_agent" / f"leader-{i:06d}.npy"
        if output.is_file() and read(output).get("digest") == r["digest"]:
            return read(output)
        replay = None
        try:
            events = [] if "events" in r else None
            sample = run_numeric(r["code"], arrays, 115, events).clip(0, 12)
            replay = digest(sample) == r["digest"]
        except Exception:
            replay = False
        if saved.exists():
            sample = np.load(saved, allow_pickle=False)
        elif not replay:
            return dict(id=i, digest=r["digest"], replay=False, reason="unverified")
        require(digest(sample) == r["digest"] and digest(sample[:50]) == r["key"], "hash mismatch")
        result = dict(id=i, digest=r["digest"], replay=replay, **review(sample[:50]))
        save(output, result)
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        comparisons = list(pool.map(evaluate, scored))
    ids = {r["id"] for r in valid}
    checks = [r for r in comparisons if r["id"] in ids]
    accepted = {r["id"] for r in checks if not r["reason"]}
    eligible = [r for r in valid if r["id"] in accepted]
    best = max(eligible, key=lambda r: r["score"], default=None)
    report = dict(tolerance=TOLERANCE, checks=checks, accepted=len(eligible),
                  winner=best["id"] if best else None, sealed_review={})
    for method, item in choice["V"]["leaders"].items():
        matrix = load_prediction(root, "V", item)
        report["sealed_review"][method] = dict(public=review(matrix[:50]), private=review(matrix[50:]))
    report["over_limit"] = [r for r in comparisons if r["id"] not in ids]
    report["winner_unchanged"] = report["winner"] == choice["V"]["leaders"].get("agent", {}).get("id")
    report["seal_hash"] = final["choices_sha256"]
    save(root / "quality.json", report)
    print("V accepted", len(eligible), "of", len(valid), "unchanged", report["winner_unchanged"])
    print("excluded", [(r["id"], r["reason"]) for r in checks if r["reason"]])
    print("not reproduced", [r["id"] for r in checks if not r["replay"]])


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--jobs", type=int, default=1, choices=range(1, 5))
    opts = args.parse_args()
    check(opts.root, opts.jobs)
