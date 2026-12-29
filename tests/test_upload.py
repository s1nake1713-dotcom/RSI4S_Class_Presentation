"""Synthetic private uploads only. No model service or external dataset needed."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
from openpyxl import Workbook

from research import upload


def table(rows, header="id,probe,material,site,target"):
    lines = [header] + [",".join(map(str, row)) for row in rows]
    return upload.read_table("private.CSV", "\n".join(lines).encode("utf-8-sig"))


def records():
    return [(i, i % 13, "secret-" + str(i % 3), f"private-{i//4}", 2.5*(i % 13) + i/10)
            for i in range(80)]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ParserTests(unittest.TestCase):
    def test_preview_without_samples(self):
        text = '测量;标签;组\r\n1e-3;甲;A\r\n;乙;B\r\n2;丙;C\r\n'
        for encoding in ("utf-8-sig", "gb18030"):
            data = upload.read_table("test.csv", text.encode(encoding))
            self.assertEqual(data.columns, ("测量", "标签", "组"))
            self.assertEqual(data.describe(), dict(rows=3, columns=[
                dict(name="测量", kind="numeric", missing=1),
                dict(name="标签", kind="categorical", missing=0),
                dict(name="组", kind="categorical", missing=0),
            ]))
        quoted = upload.read_table("in.csv", b'x,y\n"lab, 1",2\n\n"lab, 3",4\n')
        self.assertEqual(quoted.rows[0], ("lab, 1", "2"))
        self.assertEqual(quoted.describe()["rows"], 2)

    def test_xlsx_first_sheet_sparse_rows_and_formula_cache(self):
        wb = Workbook()
        ws = wb.active
        ws.append(["x", "response", "optional"])
        ws.append([2, 3.25, "A"])
        ws.append([3, 5.25])
        ws.append([4, "=A1+1"])
        wb.create_sheet("unrelated").append(["unrelated"])
        stream = io.BytesIO()
        wb.save(stream)
        data = upload.read_table("book.xlsx", stream.getvalue())
        self.assertEqual(data.columns, ("x", "response", "optional"))
        self.assertEqual(data.describe()["rows"], 3)
        self.assertEqual(data.describe()["columns"][1]["missing"], 1)
        self.assertEqual(data.describe()["columns"][2]["missing"], 2)

    def test_bad_inputs(self):
        for raw in (b"", b"a,b\n", b"a\nb", b"x,x\n1,2", b"x,\n1,2",
                    b"x,y\n1,2,3", b"x,y\n\x001,2", b'x,y\n"1,2',
                    b"x,y\n" + b"1" * 513 + b",0", b"!" * (upload.MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                upload.read_table("bad.csv", raw)
        with self.assertRaises(ValueError):
            upload.read_table("bad.xls", b"x,y\n1,2")
        with self.assertRaises(ValueError):
            upload.read_table("bad.xlsx", b"invalid")
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("bomb.txt", b"x" * (2 << 20))
        with self.assertRaisesRegex(ValueError, "压缩异常"):
            upload.read_table("bad.xlsx", stream.getvalue())


class TableLabTests(unittest.TestCase):
    def test_simple_regression_with_groups_and_private_exports(self):
        rows = records() + [(200, 1, "X", "private-0", "")]
        data = table(rows)
        lab = upload.prepare(data, "target", group="site")
        self.assertEqual(lab.spec["id"], "TABLE")
        self.assertTrue(lab.spec["lower"])
        self.assertEqual(lab.kind, "regression")
        self.assertEqual(lab.output_columns, ("target", "prediction"))
        self.assertEqual(lab.X.shape[1], 4)
        self.assertNotIn("secret-", str(lab.columns))
        self.assertNotIn("private-", lab.description)
        base = lab.baseline()
        seen = []

        def predict(X, y, Q):
            seen.append(len(Q))
            np.testing.assert_array_equal(X, lab.X)
            np.testing.assert_array_equal(y, lab.y)
            values = 2.5 * Q[:, 0]
            X[:] = y[:] = Q[:] = np.nan
            return values

        trial = lab.evaluate(predict)
        self.assertEqual(trial["score"], trial["validation"]["mae"])
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.isfinite(lab.X).all() and np.isfinite(lab.y).all())

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = lab.finalize(base, trial, predict, out)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metrics, result["metrics"])
            self.assertEqual(result["metric"], metrics["mae"])
            members = read(out / "membership.csv")
            self.assertEqual(len(members), 80)
            roles = {}
            for member in members:
                group = rows[int(member["ordinal"]) - 1][3]
                self.assertEqual(roles.setdefault(group, member["role"]), member["role"])
            self.assertEqual(set(roles.values()), {"train", "validation", "holdout"})
            predictions = read(out / "predictions.csv")
            self.assertEqual(seen, [16, len(predictions)])
            self.assertEqual(len(predictions), 16)
            delta = []
            for row in predictions:
                i = int(row["ordinal"]) - 1
                self.assertEqual(members[i]["role"], "holdout")
                self.assertEqual(float(row["target"]), rows[i][-1])
                delta.append(float(row["target"]) - float(row["prediction"]))
            self.assertAlmostEqual(np.mean(np.abs(delta)), metrics["mae"])
            self.assertAlmostEqual(np.sqrt(np.mean(np.square(delta))), metrics["rmse"])
            self.assertIn("r2", metrics)
            for file in out.iterdir():
                text = file.read_text()
                self.assertNotIn("private-", text)
                self.assertNotIn("secret-", text)

    def test_train_only_encoding(self):
        data = table(records())
        lab = upload.prepare(data, "target", group="site")
        rows = records()
        # A number, level and missingness only seen outside train cannot change X.
        for i in np.flatnonzero(lab._role != "train"):
            idx, x, category, group, y = rows[i]
            rows[i] = idx, 100000 + i if i % 2 else "", "unseen", group, y
        new = upload.prepare(table(rows), "target", group="site")
        self.assertEqual(lab.columns, new.columns)
        np.testing.assert_array_equal(lab.X, new.X)
        calls = []
        new.evaluate(lambda X, y, Q: calls.append(Q) or np.full(len(Q), np.mean(y)))
        query = calls[0]
        self.assertTrue((query[:, 1:] == 0).all())
        self.assertTrue((query[::2, 0] == np.median(new.X[:, 0])).all())

    def test_classification_metrics_and_no_formulas(self):
        raw_labels = ["=SECRET()", "@ALERT", "+4-2"]
        rows = [(i, i % 7, 2*(i % 2), i//6, raw_labels[i % 3]) for i in range(90)]
        data = table(rows)
        lab = upload.prepare(data, "target", group="site")
        self.assertEqual(lab.kind, "classification")
        self.assertEqual(set(lab.y), {0, 1, 2})
        self.assertNotIn("SECRET", lab.description + lab.guidance)
        base = lab.baseline()
        for value in (.2, -1, np.nan, 3):
            with self.assertRaises(ValueError):
                lab.evaluate(lambda X, y, Q: np.full(len(Q), value))
        trial = lab.evaluate(lambda X, y, Q: np.zeros(len(Q)))
        self.assertAlmostEqual(trial["score"], 2/3)
        self.assertAlmostEqual(trial["validation"]["accuracy"], 1/3)
        self.assertAlmostEqual(trial["validation"]["macro_f1"], 1/6)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = lab.finalize(base, base, None, out)
            self.assertEqual(result["metric"], result["baseline"])
            self.assertEqual(result["metric"], result["metrics"]["error_rate"])
            self.assertAlmostEqual(1-result["metric"], result["metrics"]["accuracy"])
            self.assertEqual(set(json.loads((out/"labels.json").read_text()).values()), set(raw_labels))
            counts = np.loadtxt(out/"confusion.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3))
            self.assertEqual(counts.sum(), len(read(out / "predictions.csv")))
            self.assertAlmostEqual(counts.trace() / counts.sum(), result["metrics"]["accuracy"])
            for f in out.glob("*.csv"):
                self.assertFalse(any(label in f.read_text() for label in raw_labels))

    def test_removed_fields_and_numeric_classification(self):
        rows = [(i, i % 5, "same", str(i), (i % 3) + 1, float((i % 3)+1)) for i in range(30)]
        data = table(rows, "id,x,const,subject_id,copy,target")
        lab = upload.prepare(data, "target")
        self.assertEqual(lab.kind, "classification")
        self.assertEqual(lab.X.shape[1], 1)
        self.assertEqual(upload.prepare(data, "target", "regression").kind, "regression")
        np.testing.assert_array_equal(lab.X, upload.prepare(data, "target").X)

    def test_numeric_constant_after_conversion_and_missing_training_rows(self):
        data = table([(f"{i % 6}" if i % 4 else "", "1" if i % 2 else "1.0",
                       "A" if i % 2 else "B", i + .2) for i in range(48)], "acid,constant,grade,y")
        lab = upload.prepare(data, "y")
        self.assertTrue(np.isfinite(lab.X).all())
        self.assertEqual(lab.columns, ["c1_acid", "c1_acid_missing", "c3_grade_cat0", "c3_grade_cat1"])
        observed = lab.X[:, 1] == 0
        self.assertTrue((lab.X[~observed, 0] == np.median(lab.X[observed, 0])).all())

    def test_numeric_class_codes_keep_original_spelling(self):
        data = table([(i, ["001", "002"][i % 2]) for i in range(16)], "reading,y")
        lab = upload.prepare(data, "y")
        self.assertEqual(lab._labels, ["001", "002"])
        for role in ("train", "validation", "holdout"):
            self.assertEqual(set(lab._y[lab._role == role]), {0, 1})

    def test_unusable_grouping(self):
        for groups in (["a", "b"], ["a", "", "c"]):
            data = table([(i, groups[i % len(groups)], i * 2) for i in range(24)], "x,group,y")
            with self.assertRaisesRegex(ValueError, "分组"):
                upload.prepare(data, "y", group="group")

    def test_invalid_tasks(self):
        data = table(records())
        for target, kind, group in [("", "auto", ""), ("target", "unknown", ""),
                                    ("target", "auto", "target"), ("target", "auto", "unknown"),
                                    ("material", "regression", "")]:
            with self.assertRaises(ValueError):
                upload.prepare(data, target, kind, group)
        for rows in [records()[:10], [(i, 1, 2, 3, i) for i in range(20)],
                     [(i, i, 2, i % 5, "") for i in range(20)]]:
            with self.assertRaises(ValueError):
                upload.prepare(table(rows), "target", group="site")
        with self.assertRaisesRegex(ValueError, "没有可用特征"):
            upload.prepare(table([(1, i) for i in range(20)], "x,y"), "y")


if __name__ == "__main__":
    unittest.main()
