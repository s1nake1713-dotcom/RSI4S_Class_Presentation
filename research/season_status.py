"""Public-only status check. Reads completed round files without starting a model."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import time
from pathlib import Path

from .season import best_of, read


def failure_type(row):
    if row.get("score") is not None:
        return "accepted"
    msg = row.get("error", "").lower()
    if "duplicate" in msg or "same submitted decisions" in msg:
        return "repeat"
    if "budget exhausted" in msg:
        return "deadline"
    if any(w in msg for w in ("timed out", "resource limit", "specify n_")):
        return "limit"
    if any(w in msg for w in ("syntax", "indent", "literal", "expected ':'", "was never closed")):
        return "syntax"
    return "other"


def describe(folder, now):
    config = read(folder / "budget.json")
    seconds = config["seconds"]
    frozen = folder / "frozen.json"
    end = read(frozen)["finished"] if frozen.exists() else now
    spent = max(0., end-config["start"])
    rows = [read(f) for f in sorted(folder.glob("round-*.json"))]
    stats = Counter(map(failure_type, rows))
    best = best_of(rows)
    age = spent - rows[-1]["elapsed"] if rows else spent
    status = ("sealed" if frozen.exists() else "expired" if spent >= seconds
              else "check worker" if age > 300 else "open")
    reply = dict(status=status, seconds=int(spent), budget=seconds,
                 remaining=0 if status == "sealed" else max(0, int(seconds-spent)),
                 attempts=len(rows), valid=stats["accepted"],
                 calls=sum(r["calls"] for r in rows) + int((folder/"plan.json").exists()),
                 counts=dict(stats), winner=best["id"] if best else None,
                 score=best["score"] if best else None)
    if best and config["task"] == "V":
        reply["pilot_spread"] = best.get("pilot", {}).get("inner_spread")
    return reply


def snapshot(root):
    now = time.time()
    return {p.name: describe(p, now) for p in sorted(root.iterdir())
            if p.is_dir() and (p/"budget.json").exists()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = snapshot(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("arm        state           elapsed   left    valid/attempts  calls   best round   public")
        for arm, v in report.items():
            print(f"{arm:<10} {v['status']:<15} {v['seconds']:>6}s {v['remaining']:>6}s "
                  f"{v['valid']:>6}/{v['attempts']:<7} {v['calls']:>5}   "
                  f"{str(v['winner']):>10}   {v['score']}")
            if v.get("pilot_spread") == 0:
                print("  Warning: leading program produced constant predictions in its pilot.")
