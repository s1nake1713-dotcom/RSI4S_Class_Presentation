"""Rebuild paired.csv from public aggregates without weights, data or model calls.

All MSE columns are already scaled by 1,000. T02 is history[2], the policy
retained after the second round. For the controlled arms this already includes
the final selection. A failed run contributes request costs but no scores.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARMS = ("original", "cell", "enhanced", "rule")
SEEDS = list(range(10, 15))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mse(scores, key):
    score = scores[key]
    if (score["n"] != 100 or score["finite"] is not True or
            not math.isfinite(score["mse"]) or score["mse"] < 0):
        raise ValueError(f"Invalid holdout score for {key}")
    return score["mse"]


def arm_columns(folder, row, arm):
    seed = row["seed"]
    pin = row["decisions"][arm]
    path = folder / f"{arm}-{seed}.json"
    exported = read(path)
    failed = pin.get("failure", False)
    terminal = exported["failure" if failed else "frozen"]
    # Recreate the original terminal file bytes using training.save's format.
    payload = json.dumps(terminal, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if (sha256(payload.encode("utf-8")).hexdigest() != pin["sha256"] or
            terminal["arm"] != arm or terminal["seed"] != seed):
        raise ValueError(f"Terminal record does not match the scoring pin in {path}")
    calls = terminal["calls"]
    fields = dict(status=terminal["error"] if failed else "ok",
                  t02=None, t02_mse=None, final=None, final_mse=None,
                  requests=len(calls), retries=sum(c["attempt"] > 0 for c in calls),
                  tokens=sum(c["input_tokens"] + c["output_tokens"] for c in calls),
                  logical_fits=None, reviews=None, rejected=None)
    if not failed:
        if terminal["split"] != row["split"] or terminal["choice"] != pin["choice"]:
            raise ValueError(f"Incorrect split or choice in {path}")
        t02, final = terminal["history"][2], terminal["choice"]
        cost = terminal["cost"]
        fields.update(t02=t02, t02_mse=mse(row["scores"], t02),
                      final=final, final_mse=mse(row["scores"], final),
                      logical_fits=cost["logical_fits"], reviews=cost["reviews"],
                      rejected=cost["rejected"])
    return {f"{arm}_{k}": v for k, v in fields.items()}


def paired(evidence=HERE / "evidence"):
    rows = []
    splits = {}
    for name in ("raw", "bounded"):
        folder = Path(evidence) / name
        plan = read(folder / "plan.json")
        outer = read(folder / "outer.json")
        if (plan["inputs"].get("bounded", False) != (name == "bounded") or
                plan["seeds"] != SEEDS or [r["seed"] for r in outer] != SEEDS):
            raise ValueError(f"Wrong protocol or seeds in {folder}")
        for row in outer:
            seed, split = row["seed"], row["split"]
            if set(row["decisions"]) != set(ARMS) or splits.setdefault(seed, split) != split:
                raise ValueError(f"Unpaired arms or splits in {folder} for seed {seed}")
            result = dict(round=name, seed=seed, base_mse=mse(row["scores"], "base"),
                          anchor_mse=mse(row["scores"], "loading+overlap"))
            for arm in ARMS:
                result.update(arm_columns(folder, row, arm))
            rows.append(result)
    return rows


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=HERE / "evidence")
    cli.add_argument("--out", type=Path, default=HERE / "paired.csv")
    cli.add_argument("--check", action="store_true", help="verify the existing CSV without writing")
    args = cli.parse_args()
    data = render(paired(args.evidence))
    if args.check:
        if args.out.read_text(encoding="utf-8") != data:
            cli.error(f"Stale results in {args.out}")
    else:
        args.out.write_bytes(data.encode("utf-8"))


if __name__ == "__main__":
    main()
