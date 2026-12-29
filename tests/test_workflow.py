"""Evidence and workflow checks. No model, private data or network required."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from research import acceptance, workflow
from research.web import decode_upload


class WorkflowTests(unittest.TestCase):

    def test_payload_and_target(self):
        raw = "grade,n,metric\n" + "".join(
            f"v{i%3},{i%7},{i%11}\n" for i in range(90))
        payload = {"name": "test.csv", "data": base64.b64encode(raw.encode()).decode()}
        parsed = decode_upload(payload)
        model = Mock()
        model.generate.return_value = "grade"
        lab, params, _ = workflow.bind_table(parsed, model, "根据 n 和 metric 预测 grade 类别")
        self.assertEqual(params["target"], "grade")
        self.assertEqual(lab.kind, "classification")
        self.assertEqual(lab.source["rows"], 90)
        model.generate.return_value = "phantom"
        with self.assertRaises(ValueError):
            workflow.bind_table(parsed, model, "预测一些值")
        with self.assertRaises(ValueError):
            decode_upload(dict(payload, data="invalid==="))
        with self.assertRaises(ValueError):
            decode_upload(dict(payload, kind="code"))

    def test_dynamic_plans(self):
        raw = "MODEL|compare methods\nQUALITY|count missing\nRUN|not a tool\nMODEL|duplicate"
        one = workflow.schedule(raw, "比较两种分类器", "分类", {"id":"TABLE", "kind":"classification"})
        other = workflow.schedule("MODEL|predict", "回归", "ok", {"id":"TABLE"})
        self.assertEqual([n['tool'] for n in one],
                         ["QUALITY", "ANALYZE", "MODEL", "COMPARE", "CLASS", "EXPORT"])
        self.assertEqual([n['tool'] for n in other], ["ANALYZE", "MODEL", "EXPORT"])

    def test_semantic_statistic_check(self):
        lab = Mock(X=np.arange(8).reshape(4, 2), y=np.array([0., 0., 1., 1.]), columns=["a", "b"])
        workflow.verify_analysis(lab, 0, {"0": 1., "1": 5.}, "classification")
        with self.assertRaises(ValueError):
            workflow.verify_analysis(lab, 0, {"0": 1., "1": 4.}, "classification")
        with self.assertRaises(ValueError):
            workflow.verify_analysis(lab, 1, {"r": -1.}, "regression")

    def test_probe_checks_use_executed_calls(self):
        req = "先做标准化，使用 KNeighborsRegressor 按距离加权"
        calls = [dict(name="StandardScaler", method="__init__"),
                 dict(name="KNeighborsRegressor", method="predict", params={"weights":"uniform"}),
                 dict(name="Pipeline", method="predict")]
        self.assertEqual(acceptance.missing_first(req, calls), ["特征标准化", "按距离加权"])
        self.assertEqual(acceptance.estimators(calls), ["KNeighborsRegressor"])
        calls[0]["method"] = "transform"
        calls[1]["params"]["weights"] = "distance"
        self.assertFalse(acceptance.missing_first(req, calls))

    def test_do_not_sign_off_on_missing_work(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"predictions.csv").write_text("target,prediction\n1,1\n0,1\n", encoding="utf-8")
            r = dict(request="预测类别，比较三种分类器，准确率不低于90%，混淆矩阵，画特征重要性图",
                     task=dict(id="TABLE", name="上传分类", metric="错误率"),
                     params=dict(target="label"), conclusion=dict(metric=.5, metrics={"accuracy":.5}),
                     versions=[{"version":"v0"}], winner=0,
                     experiments=[dict(file="candidate.py", version="v1", calls=[
                         dict(name="DecisionTreeClassifier", method="predict")])],
                     workflow=[workflow.step("EXPORT", "报告", "runtime")])
            acceptance.verify(r, out)
            status = {c["text"]:c["status"] for c in r["requirements"]}
            self.assertEqual(status["比较至少 3 种不同的模型"], "partial")
            self.assertEqual(status["准确率不低于90%"], "failed")
            self.assertEqual(status["生成混淆矩阵"], "unverified")
            self.assertEqual(status["画特征重要性图"], "unverified")
            self.assertEqual(json.loads((out/"acceptance.json").read_text(encoding="utf-8"))["checks"],
                             r["requirements"])

    def test_group_request_and_logistic_regression(self):
        raw = "grade,site,n\n" + "".join(f"{i%3},{i%10},{i%11}\n" for i in range(90))
        parsed = decode_upload({"name": "test.csv", "data": base64.b64encode(raw.encode()).decode()})
        model = Mock()
        model.generate.return_value = "grade"
        for method in ("LogisticRegression", "逻辑回归"):
            lab, params, _ = workflow.bind_table(parsed, model, f"用{method}预测 grade，按 site 进行分组")
            self.assertEqual(params["group"], "site")
            self.assertEqual(lab.kind, "classification")
        with self.assertRaisesRegex(ValueError, "分组列"):
            workflow.bind_table(parsed, model, "预测 grade，按未知列进行分组")

    def test_group_evidence_and_chinese_threshold(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"predictions.csv").write_text("target,prediction\n1,1.5\n", encoding="utf-8")
            r = dict(request="按 site 分组预测 y，MAE低于0.1",
                     task=dict(id="TABLE", name="表格", metric="MAE"),
                     params=dict(target="y", group="site"), conclusion=dict(metric=.5, metrics={"mae":.5}),
                     versions=[{"version":"v0"}], winner=0, experiments=[])
            for unit, expected in (("1", "failed"), ("3", "done")):
                (out/"membership.csv").write_text(
                    f"ordinal,role,unit\n1,train,1\n2,validation,2\n3,holdout,{unit}\n", encoding="utf-8")
                r.update(workflow=[workflow.step("EXPORT", "报告", "runtime")])
                acceptance.verify(r, out)
                status = {c["text"]:c["status"] for c in r["requirements"]}
                self.assertEqual(status["按指定列隔离样本"], expected)
                self.assertEqual(status["MAE低于0.1"], "failed")
