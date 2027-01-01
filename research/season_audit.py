"""Cross-check the sealed event submission by id against the original CERN table."""
import argparse
import csv
import gzip
import math
from pathlib import Path

from .season import read, save
from .season_seal import require, file_hash


def verify(root, source):
    final = read(root / "final.json")
    choices = read(root / "choices.json")
    require(file_hash(root / "choices.json") == final["choices_sha256"], "seal changed")
    slot = choices["H"]["leaders"]["agent"]
    submission = root / "higgsml.csv"
    require(file_hash(submission) == slot["submission_sha256"], "submission changed")
    n = 550000
    count = round(n * slot["fraction"])
    ids, ranks = {}, set()
    with submission.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ["EventId", "RankOrder", "Class"], "headers")
        for row in reader:
            i, r = int(row["EventId"]), int(row["RankOrder"])
            require(1 <= r <= n and i not in ids and r not in ranks, "event or rank mismatch")
            require(row["Class"] == ("s" if r > n-count else "b"), "threshold mismatch")
            ids[i] = row["Class"]
            ranks.add(r)
    require(len(ids) == n, "incomplete submission")
    sums = {f: {"s": [], "b": []} for f in ("b", "v")}
    totals = {"b": 0, "v": 0}
    with gzip.open(source, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            f = row["KaggleSet"]
            if f not in totals:
                continue
            totals[f] += 1
            if ids.pop(int(row["EventId"])) == "s":
                sums[f][row["Label"]].append(float(row["KaggleWeight"]))
    require(not ids and totals == {"b": 100000, "v": 450000}, "wrong benchmark rows")
    result = dict(total=n, selected=count, sha256=file_hash(submission))
    for label, flag, expected in (("public", "b", slot["public"]),
                                  ("private", "v", final["H"]["agent"]["score"])):
        s = math.fsum(sums[flag]["s"])
        b = math.fsum(sums[flag]["b"]) + 10
        ams = math.sqrt(max(0., 2*((s+b)*math.log(1+s/b)-s)))
        require(abs(ams - expected) < 1e-8, "score mismatch")
        result[label] = dict(score=ams, error=abs(ams-expected), rows=totals[flag])
    save(root / "audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.source)
