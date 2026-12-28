"""Stream the ENV_05 D0 selectors once. Keep only approved fields and labels.

The released MedRSEE selectors use half-open row intervals, relative time
and max(Q discharge/mA.h)*0.001. The CSV files have unquoted numeric fields.
Only the rows of D0 intervals are parsed. No source CSV is unpacked to disk.
"""
import csv
from itertools import islice
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import numpy as np

ARCHIVE = "ENV_05.tar.gz.part0000"
PREFIX = "rsi4s_task48/medrsee-v4/"
CHEMISTRIES = ("NCA", "NCM", "NCM_NCA")
D0_COUNT = 5382


def _read_intervals(stream, selectors, curves, labels):
    columns = stream.readline().decode("utf-8-sig").strip().split(",")
    t, v, q = [columns.index(name) for name in ("time/s", "Ecell/V", "Q discharge/mA.h")]
    cursor = 0
    for (start, stop), (left, right), index in sorted(selectors):
        if not cursor <= start <= left < right <= stop:
            raise ValueError("Invalid or overlapping D0 intervals")
        # Skip non-D0 rows as bytes. Parse capacity only inside the authorized interval.
        rows = islice(stream, start - cursor, stop - cursor)
        points = []
        peak = -np.inf
        line_no = start - 1
        for line_no, line in enumerate(rows, start):
            fields = line.split(b",", max(t, v, q) + 1)
            if left <= line_no < right:
                points.append((float(fields[t]), float(fields[v])))
            if fields[q]:
                peak = max(peak, float(fields[q]))
        if len(points) != right - left or line_no + 1 != stop or not np.isfinite(peak):
            raise ValueError("Missing values in D0 segment")
        curve = np.asarray(points, dtype=float)
        curve[:, 0] -= curve[0, 0]
        if (len(points) < 10 or not np.isfinite(curve).all()
                or (np.diff(curve[:, 0]) <= 0).any() or (curve[:, 1] <= 4).any()):
            raise ValueError("Invalid relaxation curve")
        curves[index], labels[index] = curve, peak * .001
        cursor = stop


def _extract(archive, records, templates):
    records = sorted(records, key=lambda row: int(row["ordinal"]))
    columns = {key: np.array([row[key] for row in records])
               for key in ("sample_id", "group_id", "ordinal")}
    columns["ordinal"] = columns["ordinal"].astype(int)
    if any(len(np.unique(columns[k])) != len(records) for k in ["sample_id", "ordinal"]):
        raise ValueError("Duplicate ENV_05 ID or ordinal")
    intervals = {}
    conditions = []
    for i, row in enumerate(records):
        if row["split"] != "D0" or row.get("task_id", "EE-05") not in ("EE-05", "ENV_05"):
            raise ValueError("Only ENV_05 D0 members are allowed")
        spec = templates[int(row["source_id"])]
        path = spec["input_path"][0]
        if not path.startswith("datasets/external/EE-05/native/") or spec["label_path"] != [path]:
            raise ValueError("Unexpected ENV_05 source")
        condition = spec["input_selector"][0]["constant_columns"]
        if condition["chemistry"] != row["sample_id"].split(":")[0]:
            raise ValueError("Unexpected battery chemistry")
        conditions.append(condition)
        x, y = json.loads(row["locator"])
        intervals.setdefault(PREFIX + path, []).append((y, x, i))
    for key in ("chemistry", "temperature_C", "nominal_capacity_Ah", "charge_rate_C"):
        columns[key] = np.array([c[key] for c in conditions])

    curves = [None] * len(records)
    labels = np.empty(len(records))
    # r:gz incrementally skips unselected members without buffering each CSV.
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            if member.name in intervals and member.isfile():
                with tar.extractfile(member) as stream:
                    _read_intervals(stream, intervals.pop(member.name), curves, labels)
    if intervals:
        raise ValueError("Missing ENV_05 D0 source files")
    time_s, voltage_V = np.concatenate(curves).T
    offsets = np.cumsum([0] + [len(c) for c in curves])
    return dict(columns, time_s=time_s, voltage_V=voltage_V, offsets=offsets,
                capacity_Ah=labels)


def load_d0(root):
    root = Path(root)
    cache = root / "ENV_05_D0.npz"
    if not cache.exists():
        with (root / "ENV_05_D0.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != D0_COUNT:
            raise ValueError("Expected all 5382 D0 memberships")
        templates = json.loads((root / "pinned_templates.json").read_text(encoding="utf-8"))
        data = _extract(root / ARCHIVE, rows, templates)
        # Publish atomically, so another training job never reads a partial cache.
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            np.savez(tmp, **data)
        Path(tmp.name).replace(cache)
        return data
    with np.load(cache, allow_pickle=False) as npz:
        data = dict(npz)
    if len(data["sample_id"]) != D0_COUNT or np.any(np.diff(data["ordinal"]) <= 0):
        raise ValueError("Invalid ENV_05 cache")
    return data
