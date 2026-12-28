"""Download the public ENV_05 release and cache only its initially labeled D0 rows."""
import csv
import hashlib
from pathlib import Path
import urllib.request

from public_data import ROOT
from .battery_data import ARCHIVE, D0_COUNT, load_d0

REVISION = "8f188e47649a964e48041545dc395f7d20f5622e"
SOURCES = f"https://raw.githubusercontent.com/PKU-YuanGroup/RSI4S/{REVISION}/benchmarks/medrsee/"
BENCH = "https://modelscope.cn/api/v1/datasets/purshow/RSI4S-Bench/repo?Revision=master&FilePath=archives%2F"


def acquire(root, name, url, digest):
    path = root / name
    candidate = path if path.exists() else path.with_name(name + ".partial")
    if not path.exists():
        print("Fetching", name, flush=True)
        with urllib.request.urlopen(url, timeout=180) as response, candidate.open("wb") as stream:
            for block in iter(lambda: response.read(2**20), b""):
                stream.write(block)
    with candidate.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Release checksum mismatch for " + name)
    if path != candidate:
        candidate.replace(path)
    return path


def membership(source, out):
    with source.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        task = (r for r in reader if r["task_id"] == "EE-05")
        rows = [dict(row, ordinal=i) for i, row in enumerate(task) if row["split"] == "D0"]
    if len(rows) != D0_COUNT:
        raise ValueError("D0 membership mismatch")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    splits = acquire(root, "pinned_splits.csv", SOURCES + "splits.csv",
                     "2d0aa6f87966f6ef73924ff5f61b277b4d93794895ec6f0732cb4bf8731bec31")
    acquire(root, "pinned_templates.json", SOURCES + "source_templates.json",
            "4cdca3c550740afbbbf99f1423ae53891889a8b8a09c7f2345f69438b08d9400")
    membership(splits, root / "ENV_05_D0.csv")
    acquire(root, ARCHIVE, BENCH + ARCHIVE,
            "b8f8441bd1a02ce93c1c3dc1ee0bb5b707c073ec0f4d5e6f973cad1b0f5aedd2")
    data = load_d0(root)
    print("ENV_05 D0", len(data["ordinal"]), "segments in", len(set(data["group_id"])), "cells")


if __name__ == "__main__":
    prepare(ROOT / ".local")
