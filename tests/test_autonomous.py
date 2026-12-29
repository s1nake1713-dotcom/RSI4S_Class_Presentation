"""Exercise generation, feedback, failure handling and selection without a GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research import design
from research.autonomous import saved_program
from research.registry import Entry
from research.runner import run
from research.sandbox import SandboxError


class SmallData:
    SPEC = dict(id="TOY", name="小样本测试", description="测试", metric="MAE",
                example="TOY", lower=True, tools={"base": "起点"})
    X = np.arange(12).reshape(6, 2).astype(float)
    y = np.arange(6.)
    columns = ["a", "b"]
    description = guidance = "两列特征"

    def __init__(self):
        self.held = 0

    def baseline(self):
        return dict(score=3., feedback="基线反馈")

    def evaluate(self, fn):
        result = fn(self.X, self.y, self.X)
        return dict(score=result[0], feedback="验证诊断 0.188")

    def finalize(self, base, selected, fn, out):
        self.held += 1
        assert (out/"selection.json").is_file()
        score = 3. if fn is None else fn(self.X, self.y, self.X[:1])[0]
        assert score == selected["score"]
        (out/"predictions.csv").write_text("actual,predicted\n0,1\n", encoding="utf-8")
        return dict(summary="最终结果", metric=score, baseline=3., details=["保留到最终复核"])


class Writer:
    model = "test"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.trace = []

    @property
    def calls(self):
        return len(self.trace)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def generate(self, actor, prompt, limit, prefix=""):
        self.trace.append(dict(actor=actor, input=prompt))
        return next(self.responses)


def snippet(value):
    return "一个想法\n" + chr(96)*3 + "python\ndef predict(X, y, Q):\n    return Q[:, 0] * 0 + " + str(value) + "\n" + chr(96)*3


def predict(source, X, y, Q):
    if "bad" in source:
        raise SandboxError("line 2: 未定义")
    return np.full(len(Q), float(source.split()[-1]))


ANALYSIS = "def analyze(X, y):\n    return {'stats': 2}"


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"job"
        self.data = SmallData()
        self.registry = {"TOY": Entry(self.data, lambda *a: ({}, "输出结果"), "TOY",
                                      ("actual", "predicted"))}

    def simulate(self, responses):
        self.model = Writer(["ANALYZE|分析 a\nMODEL|拟合\nERRORS|错误", "根据 a 的分布进行分析"] + responses)
        with (patch("research.lab_data.prepare", return_value=self.data),
              patch("research.sandbox.analyze", return_value={"stats": 2, "r": 1.}),
              patch("research.probe.check", return_value=dict(ok=True, checks=[], calls=[], message="通过")),
              patch("research.sandbox.predict", side_effect=predict)):
            return run("TOY </script>", self.out, "autonomous", registry=self.registry,
                       decision_factory=lambda *args: self.model)

    def test_feedback_and_frozen_winner(self):
        res = self.simulate([ANALYSIS, "NEXT 调整特征", snippet(1),
                             "NEXT 改变算法", snippet(2), "STOP 已有较好的模型"])
        prompts = [s["input"] for s in self.model.trace[2:]]
        self.assertIn('"stats": 2', prompts[1])
        self.assertIn("调整特征", prompts[2])
        self.assertIn("验证诊断 0.188", prompts[3])
        self.assertIn("改变算法", prompts[4])
        self.assertFalse(any("保留到最终复核" in p for p in prompts))
        self.assertEqual(res["winner"], 1)
        self.assertEqual(self.data.held, 1)
        self.assertIn("已有较好的模型", res["report"])
        self.assertIn("predict(X, y, Q)", res["report"])
        self.assertNotIn("TOY </script>", (self.out/"index.html").read_text(encoding="utf-8"))
        item = res["experiments"][3]
        self.assertEqual(saved_program(self.out, item), (self.out/"winner.py").read_text())
        (self.out/item["file"]).write_text("changed")
        with self.assertRaises(ValueError):
            saved_program(self.out, item)

    def test_repair_and_repeat_are_logged(self):
        res = self.simulate([ANALYSIS, "CHECK 重新计算", ANALYSIS + " + 1",
                             "NEXT 回归", snippet("bad"), snippet(4),
                             "NEXT 再试", snippet(4), snippet(3), "STOP 完成"])
        errors = [e["feedback"] for e in res["experiments"] if e["status"] == "error"]
        self.assertIn("未定义", errors[0])
        self.assertIn("重复", errors[1])
        self.assertTrue(any("line 2" in item["input"] for item in self.model.trace))
        self.assertEqual(sum(s["kind"] == "repair" for s in res["experiments"]), 2)
        self.assertEqual(len(res["versions"]), 3)
        self.assertEqual(res["winner"], 0)
        self.assertFalse((self.out/"winner.py").exists())

    def test_failed_session_does_not_publish_baseline(self):
        with self.assertRaisesRegex(ValueError, "程序均未通过"):
            self.simulate([ANALYSIS] + ["NEXT 改变", "缺少代码", "仍缺少代码"] * 6)
        self.assertEqual(self.data.held, 0)
        self.assertFalse(self.out.with_suffix(".zip").exists())
        self.assertEqual(json.loads((self.out/"experiments.json").read_text(encoding="utf-8"))[-1]["status"],
                         "error")

    def test_budget_and_protocol(self):
        self.assertEqual(design.action("**CHECK** 统计", False, False)[0], "NEXT")
        self.assertEqual(design.action("STOP 停止", False, True)[0], "NEXT")
        res = self.simulate([ANALYSIS, "NEXT A", snippet(5), "NEXT B", snippet(2), "NEXT C", snippet(1)])
        self.assertEqual(res["winner"], 3)
        self.assertIn("预算", res["stop_reason"])
        self.assertEqual(len(res["versions"]), 4)


    def test_distinct_source_identical_predictions(self):
        equivalent = snippet(2).replace("Q[:, 0]", "Q[:, 1]")
        res = self.simulate([ANALYSIS, "NEXT A", snippet(2), "NEXT B", equivalent,
                             snippet(1), "STOP 完成"])
        self.assertEqual(len(res["versions"]), 3)
        self.assertTrue(any("预测与 v1 完全相同" in e["feedback"] for e in res["experiments"]))

    def test_lookup_and_column_selection(self):
        self.assertIn("n_neighbors", design.lookup("测试 KNeighborsRegressor"))
        self.assertIn("不在", design.lookup("ExternalRegressor"))
        self.assertEqual(design.focus(["x_1", "x_11"], "计算 x_11 均值"), 1)
        self.assertIsNone(design.focus(["a", "b"], "a 与 b"))
