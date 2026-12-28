"""Recover only enacted, rejected training transitions from each own split."""
import json
from pathlib import Path

from experiments.ablation.audit import identifier, gate, require

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(30, 40))
INPUTS = tuple(HERE.parent / "feedback" / name / "evidence/trial.json"
               for name in ("", "revision", "action"))


def extract(seed, records):
    rows = {}
    split, training = records[0]["split"], records[0]["training"]
    for d in records:
        require((d["seed"], d["split"], d["training"]) == (seed, split, training),
                "Incompatible source training data")
        for arm in d["arms"].values():
            for step in arm["steps"]:
                node = d["nodes"][step]
                parent = node["parent"]
                for model, check in node["checks"].items():
                    if gate(check, d["summary"][model]["fit"]):
                        continue
                    feature, = set(model.split("+")) - set(parent.split("+"))
                    e = check["evidence"]
                    regions = {k:dict(n=g["n"], drift_pct=round(100*g["drift"], 4), worse=g["worse"])
                               for k,g in e["groups"].items() if "region_"+k in check["failures"]}
                    row = dict(parent=parent, model=model, feature=feature, failures=check["failures"],
                               gain=round(e["mean"], 6), sd=round(e["sd"], 6),
                               mae100_increase=round(e["mae100_increase"], 6), regions=regions)
                    require(rows.setdefault((parent, model), row) == row, "Conflicting observations")
    require(rows, "No failure evidence")
    return dict(seed=seed, split=split, failures=[rows[k] for k in sorted(rows)])


def archives():
    batches = []
    for path in INPUTS:
        batch = json.loads(path.read_text(encoding="utf8"))
        records = {d["seed"]:d for d in batch["seeds"]}
        require(sorted(records) == list(SEEDS) and not batch["failures"], "Incomplete archive")
        for seed,d in records.items():
            require(identifier(d) == batch["pins"][str(seed)]["sha256"], "Source pin mismatch")
        batches.append(records)
    return [extract(s, [b[s] for b in batches]) for s in SEEDS]
