import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research import battery
from research import battery_data as source


def _fixture():
    # Unequal cycle counts per cell and irregular sampling. No real samples.
    chem = np.repeat(source.CHEMISTRIES, 12)
    n = len(chem)
    cells = np.tile(np.repeat(np.arange(5), [1, 2, 3, 2, 4]), 3)
    nominal = np.where(chem == "NCM_NCA", 2.5, 3.5)
    lengths = np.arange(n) % 3 + 10
    time_s = [np.arange(m, dtype=float) ** 2 for m in lengths]
    voltage = [4.2 - (.005 + i / 3000) * np.log1p(t) for i, t in enumerate(time_s)]
    return dict(chemistry=chem, group_id=np.array([f"{c}:{i}" for c, i in zip(chem, cells)]),
                ordinal=10 + 3 * np.arange(n), sample_id=np.array([f"case{i}" for i in range(n)]),
                nominal_capacity_Ah=nominal, charge_rate_C=np.full(n, .5), temperature_C=np.full(n, 25),
                capacity_Ah=nominal * (.95 - np.arange(n) * .005),
                time_s=np.concatenate(time_s), voltage_V=np.concatenate(voltage),
                offsets=np.cumsum([0, *lengths]))


class Battery(unittest.TestCase):
    def test_d0_selector_and_units(self):
        path = "datasets/external/EE-05/native/cell.csv"
        spec = dict(input_path=[path], label_path=[path], input_selector=[
            dict(constant_columns=dict(chemistry="NCA", temperature_C=25,
                                       nominal_capacity_Ah=3.5, charge_rate_C=.5))])
        row = dict(sample_id="NCA:cell:cycle2", group_id="NCA:cell", ordinal=72, split="D0",
                   source_id=0, locator="[[1,11],[1,13]]")
        # Non-D0 rows before and after this interval must not be parsed.
        payload = ("time/s,Ecell/V,Q discharge/mA.h\r\nwrong,wrong,wrong\r\n"
                   + "".join(f"{i + 20},4.1,0\r\n" for i in range(10))
                   + "30,3,2750\r\n31,2,2600\r\nwrong,wrong,wrong\r\n").encode()
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / source.ARCHIVE
            with tarfile.open(archive, "w:gz") as stream:
                member = tarfile.TarInfo(source.PREFIX + path)
                member.size = len(payload)
                stream.addfile(member, io.BytesIO(payload))
            data = source._extract(archive, [row], [spec])
            np.testing.assert_array_equal(data["time_s"], np.arange(10))
            np.testing.assert_array_equal(data["offsets"], [0, 10])
            self.assertAlmostEqual(data["capacity_Ah"][0], 2.75)
            for role in ("Q", "T"):
                with self.assertRaises(ValueError):
                    source._extract(archive, [dict(row, split=role)], [spec])

    def test_native_weighting(self):
        data = dict(capacity_Ah=np.ones(4), group_id=np.array(["x", "x", "x", "y"]),
                    chemistry=np.array(["NCA", "NCA", "NCA", "NCM"]))
        pred = np.array([1., 1., 1., 3.])
        report = battery._evaluate(data, slice(None), pred)
        self.assertEqual(report["group_equal_mae"], 1.)
        self.assertEqual(report["mae"], .5)
        self.assertEqual(report["chemistry_rmse_Ah"], {"NCA": 0., "NCM": 2.})
        with self.assertRaises(ValueError):
            battery._evaluate(data, slice(None), pred[:, None])

    def test_cells_selection_and_export(self):
        data = _fixture()
        with patch.object(battery, "load_d0", return_value=data):
            state = battery.prepare({})
        roles = state["roles"]
        np.testing.assert_array_equal(roles, battery._split(data))
        for group in np.unique(data["group_id"]):
            self.assertEqual(len(set(roles[data["group_id"] == group])), 1)
        for role in ("train", "validation", "holdout"):
            self.assertEqual(set(data["chemistry"][roles == role]), set(source.CHEMISTRIES))
        # No internal holdout labels should participate in fitting or selection.
        holdout = roles == "holdout"
        truth = data["capacity_Ah"][holdout]
        data["capacity_Ah"][holdout] = np.nan
        runs = [dict(battery.execute(state, key), tool=key) for key in battery.SPEC["tools"]]
        self.assertTrue(all(np.isfinite(run["score"]) for run in runs))
        winner = int(np.argmin([run["score"] for run in runs]))
        data["capacity_Ah"][holdout] = truth
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = battery.finalize(state, runs, winner, out)
            self.assertEqual(set(result), {"summary", "details", "metric", "baseline"})
            pred = np.load(out / "predictions" / "values.npy", allow_pickle=False)
            meta = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual(meta, dict(task="ENV_05", split="validation", count=len(truth)))
            self.assertEqual(pred.shape, (len(truth), 1))
            self.assertEqual(result["metric"], battery._evaluate(data, holdout, pred[:, 0])["group_equal_mae"])
            lines = (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            rows = [json.loads(line) for line in lines]
            np.testing.assert_array_equal([r["ordinal"] for r in rows], data["ordinal"][holdout])
            np.testing.assert_array_equal([r["prediction_Ah"] for r in rows], pred[:, 0])
            with (out / "predictions.csv").open(encoding="utf-8", newline="") as f:
                np.testing.assert_array_equal([r["sample_id"] for r in csv.DictReader(f)],
                                              data["sample_id"][holdout])


if __name__ == "__main__":
    unittest.main()
