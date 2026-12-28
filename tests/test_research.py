import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from research import intent
from research.decisions import Decisions
from research.registry import Entry, TASKS, route
from research.runner import console, load_task, run


class Toy:
    """Higher is better. A worse successor must not displace a good baseline."""
    SPEC = dict(id="DEMO", name="合成案例", metric="准确率", lower=False,
                tools={"base": "初始", "edit": "变更"}, description="合成案例", example="DEMO")

    def prepare(self, p):
        return []

    def describe(self, state):
        return "一组样本"

    def execute(self, state, tool):
        state.append(tool)
        return dict(feedback="观察到偏差", score={"base": .9, "edit": .8}[tool])

    def finalize(self, state, runs, winner, out):
        assert state == ["base", "edit"]
        (out / "predictions.csv").write_text("ref,pred\n1,1\n", encoding="utf-8")
        return dict(summary="完成", metric=.9, baseline=.9, details=[])


class ResearchTests(unittest.TestCase):
    def test_custom_registration_and_rollback(self):
        demo = Entry(Toy(), lambda text, choose: ({}, "合成检验"), r"DEMO", ("ref", "pred"))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"case"
            res = run("DEMO </script>", folder, mode="rule", registry={"DEMO": demo})
            self.assertEqual(res["winner"], 0)
            self.assertEqual(res["versions"][1]["tool"], "edit")
            self.assertEqual(res["calls"], 0)
            self.assertIn('+"', res["diff"].replace(' ', ''))
            self.assertNotIn('DEMO </script>', console(res))
            with zipfile.ZipFile(folder.with_suffix(".zip")) as files:
                self.assertTrue({"task.v0.json", "task.v1.json", "report.md", "index.html",
                                 "decisions.json", "events.jsonl", "task.diff"} <= set(files.namelist()))
                self.assertIsNone(files.testzip())

    def test_material_constraints(self):
        phrase = "降低 450 到 600 波段的发光强度，只改核心层钕，最多 5 个百分点"
        with Decisions(phrase, "rule") as choose:
            p = intent.material_params(phrase, choose)
            self.assertEqual(p, dict(band=[450, 600], limit=5, element="Nd", layer="core",
                                     direction="min", preset="split"))
            for text in ("450–300", "调整 50 个百分点", "只改 Er 和 Nd", "只调整 0.5 个百分点"):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    intent.material_params(text, choose)

    def test_routes(self):
        for key, entry in TASKS.items():
            with Decisions(entry.spec["example"], "rule") as choose:
                self.assertEqual(route(entry.spec["example"], choose, TASKS).spec["id"], key)
                entry.understand(choose.request, choose)
        for phrase in ["足球赛", "对比电池和上转换发光"]:
            with Decisions(phrase, "rule") as choose, self.assertRaises(ValueError):
                route(phrase, choose, TASKS)

    def test_invalid_edit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"config.json"
            cfg = dict(task="DEMO", params={}, budget={"evaluations":1}, tool="edit")
            for change in (dict(tool="invalid"), dict(params={"a":1}), dict(budget={"evaluations":2})):
                path.write_text(json.dumps(dict(cfg, **change)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_task(path, Toy.SPEC, {})
