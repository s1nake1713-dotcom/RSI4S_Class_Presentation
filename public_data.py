"""Prepare only the official public D0 rows. The private split is never extracted."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tarfile
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
DB_NAME = "rsi4s_task48/packages/MAT_05/problem/data/samples.sqlite"
ARCHIVE = "MAT_05.tar.gz.part0000"
URL = "https://modelscope.cn/api/v1/datasets/purshow/RSI4S-Bench/repo?Revision=master&FilePath=archives%2F" + ARCHIVE
ARCHIVE_HASH = "a9ca24579b2dbeb5974d81a2158d529d1b8285b6da9e939e689d973be16b9f35"
DATABASE_HASH = "b30e3d32bf7f5562f26e9e7c29e8803797032c94b1d88604127164d696a71611"


def check_hash(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("Data version mismatch. Check the official manifest and use the pinned release.")


def prepare():
    target = ROOT / ".local" / "samples.sqlite"
    target.parent.mkdir(exist_ok=True)
    if target.is_file():
        check_hash(target.read_bytes(), DATABASE_HASH)
        return target
    archive = target.with_name(ARCHIVE)
    if not archive.exists():
        print("Downloading the official MAT_05 part from ModelScope (17.2 MB)...")
        with urllib.request.urlopen(URL, timeout=90) as r:
            content = r.read(17165802)
        check_hash(content, ARCHIVE_HASH)
        archive.write_bytes(content)
    check_hash(archive.read_bytes(), ARCHIVE_HASH)
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name == DB_NAME and member.isfile() and member.size == 13139968:
                content = stream.extractfile(member).read()
                check_hash(content, DATABASE_HASH)
                target.write_bytes(content)
                return target
    raise ValueError("Missing public database")


def d0():
    path = prepare()
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        data = db.execute("SELECT sample_id,group_id,inputs,label FROM samples "
                          "WHERE split='D0' AND acquired=1 ORDER BY instance,ordinal")
        rows = [dict(sample_id=s, group_id=g, inputs=json.loads(x), label=json.loads(y))
                for s, g, x, y in data]
    finally:
        db.close()
    if len(rows) != 557 or any(len({r[k] for r in rows if r[k]}) != 557
                              for k in ("sample_id", "group_id")):
        raise ValueError("Unexpected D0 membership")
    return rows


def regions(row):
    return len(row["inputs"]["input"]["constraints"])


def split(rows, seed):
    # Starter Kit runtime/main.py: seed 0 reproduces its stratified smoke-test split.
    buckets = defaultdict(list)
    for row in rows:
        buckets[regions(row)].append(row["sample_id"])
    rng = np.random.RandomState(seed)
    held = set()
    for _, ids in sorted(buckets.items()):
        ids.sort()
        rng.shuffle(ids)
        held.update(ids[:max(1, round(.18 * len(ids)))])
    train = [r for r in rows if r["sample_id"] not in held]
    valid = [r for r in rows if r["sample_id"] in held]
    if (len(train), len(valid)) != (457, 100) or (
            {r["group_id"] for r in train} & {r["group_id"] for r in valid}):
        raise ValueError("Invalid group separation")
    return train, valid, sha256("\n".join(sorted(held)).encode()).hexdigest()


if __name__ == "__main__":
    print("Verified public D0 records:", len(d0()))
