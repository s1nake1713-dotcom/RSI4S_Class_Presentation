"""Descriptive, post-hoc accounting of the final error, not a deployable selector."""
from statistics import fmean
from .report import HERE, require, tables
import json
import math


def decompose(rows, arm):
    out = []
    for d in rows:
        path = d["arms"][arm]
        node = d["nodes"][path["steps"][-1]]
        mse = lambda name: d["scores"][name]["mse"]
        pair = min(map(mse, node["proposals"]))
        legal = min(map(mse, node["eligible"]))
        actual = mse(path["history"][-1])
        out.append((pair, legal-pair, actual-legal, actual))
    return out


def main():
    data = json.loads((HERE/"evidence"/"trial.json").read_text(encoding="utf8"))
    tables(data)
    print("seed, proposer, best submitted, eligibility difference, selection difference, final")
    for arm in ("RR", "LR"):
        rows = decompose(data["seeds"], arm)
        for d, row in zip(data["seeds"], rows, strict=True):
            require(math.isclose(sum(row[:3]), row[-1]), "accounting mismatch")
            print(d["seed"], arm, *(round(v, 5) for v in row))
        print("mean", arm, *(round(fmean(col), 6) for col in zip(*rows)))
    probe = json.loads((HERE/"evidence"/"order.json").read_text(encoding="utf8"))
    require(probe["backend"] == data["backend"], "changed inference settings")
    originals = {(d["seed"],v["stage"]):v for d in data["seeds"]
                 for k,v in d["calls"].items() if k.startswith(("L1", "L2-"))}
    require(len(probe["rows"]) == len(originals) == 20, "incomplete order check")
    for row in probe["rows"]:
        old = originals.pop((row["seed"], row["stage"]))
        require(old["attempts"][0]["prompt_sha"] == row["before_sha"]
                and old["action"]["pair"] == row["original"], "wrong original")
        require(list(row["new"].values()) == list(row["old"].values())[::-1], "wrong permutation")
        if "error" in row:
            continue
        before = {row["old"][c] for c in row["original"]}
        after = {row["new"][c] for c in row["reversed_pair"]}
        require(row["same_models"] == (before == after) and
                row["same_codes"] == (row["original"] == row["reversed_pair"]), "wrong comparison")
    for stage in ("T01", "T02"):
        sample = [r for r in probe["rows"] if r["stage"] == stage]
        print(stage, "n", len(sample), "errors", sum("error" in r for r in sample),
              "same codes", sum(r.get("same_codes", False) for r in sample),
              "same models", sum(r.get("same_models", False) for r in sample),
              "tokens", sum(r["input_tokens"] + r["output_tokens"] for r in sample))


if __name__ == "__main__":
    main()
