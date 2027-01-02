"""Test query provenance, cooldown and separation of model suggestions from real calls."""
import sys
import unittest

from research.season_api import inventory, lookup, resolve, trends, used
from research.season_claims import audit


class DiscoveryTests(unittest.TestCase):
    def test_live_compatibility(self):
        v, h = inventory("V"), inventory("H")
        self.assertNotIn("MultiOutputRegressor", v)
        self.assertNotIn("RegressorChain", v)
        self.assertIn("Ridge", v)
        self.assertNotIn("Ridge", h)
        for row in h.values():
            self.assertIn(row[1], ("predict_proba", "decision_function"))

    def test_exact_and_skip(self):
        book = inventory("V")
        self.assertEqual(lookup("SKIP", book, {"avoid":[]}, 71), [])
        self.assertEqual(lookup("Ridge", book, {"avoid":[]}, 71)[0], "Ridge")
        self.assertNotIn("Ridge", lookup("Ridge", book, {"avoid":["Ridge"]}, 71))
        self.assertEqual(resolve("I propose Ridge(alpha=2)",book),"Ridge")
        self.assertEqual(resolve("unavailable custom method",book),"")

    def test_cooldown_uses_execution_and_expires(self):
        r = dict(id=1, code="Ridge()", events=[dict(method="fit",name="KernelRidge")],
                 error="Timed out", score=None)
        book = inventory("V")
        self.assertEqual(used(r, book),"KernelRidge")
        recent = [r,dict(r,id=2)]
        state=trends(recent,book)
        self.assertEqual(state["repeated"], ["runtime"])
        self.assertEqual(state["avoid"], ["KernelRidge"])
        self.assertTrue(state["explore"])
        recent += [dict(id=i,code="Ridge()",score=i,error="") for i in range(3,16)]
        self.assertFalse(trends(recent, book)["explore"])

    def test_alias_preserves_other_checks(self):
        e=dict(name="XGBClassifier",method="fit",params={"max_depth":5})
        self.assertEqual(audit("Fit XGBoostClassifier.", "",[e])["status"],"supported")
        self.assertEqual(audit("Fit XGBoostClassifier with max_depth=8.", "",[e])["status"],"mismatch")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux competition process")
    def test_model_writes_query_and_gets_its_answer_before_coding(self):
        from research.season_discovery import ToolResearcher
        from research.season import blank
        class Recorder:
            def __init__(self):
                self.trace = []
            def generate(self, role, msg, **kw):
                self.trace.append((role,msg,kw["prefix"]))
                if role == "Planner": return "test a numerical relationship"
                if role == "Task": return kw["prefix"] + "model=Ridge(alpha=1.)\n    return model.fit(X,Y).predict(Q)"
                if "search query" in msg: return "Ridge"
                return "I propose Ridge with alpha=1."
        llm=Recorder()
        agent=ToolResearcher("V",llm,"shape summary",1091)
        r=blank(1)
        code=agent.propose(r,[],agent.plan(),300)
        self.assertNotRegex(str(llm.trace[:2]).lower(),"ridge|forest|xgb|lasso|linearregression|svc")
        self.assertEqual(r["lookups"][0]["query"],"Ridge")
        self.assertIn("Ridge",llm.trace[2][1])
        self.assertIn("import Ridge",code)
        r["error"]="Duplicate program"
        r["repairs"]=[dict(code=code,error=r["error"])]
        r["code"]=code
        agent.repair(r)
        self.assertTrue(r["lookups"][-1]["retry"])
        self.assertEqual(len(r["lookups"]),2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux exporter")
    def test_export_does_not_publish_or_rewrite_private_query(self):
        from research.season_export import export_round
        row = dict(title="demo",lookups=[dict(query="example 192.0.2.1"),dict(query="fast ranking")])
        exported = export_round(row)
        self.assertTrue(exported["lookups"][0]["redacted"])
        self.assertNotIn("192.0.2.1", str(exported))
        self.assertEqual(exported["lookups"][1]["query"], "fast ranking")
        self.assertIn("192.0.2.1", row["lookups"][0]["query"])
