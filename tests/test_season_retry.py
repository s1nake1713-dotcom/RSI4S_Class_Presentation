"""Separate-arm behavior must stay independent of leaderboard scores."""
import sys
import unittest


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux competition process")
class Retry(unittest.TestCase):
    def test_only_parallelism_changes(self):
        from research.season_retry import single_thread
        text = "def contest(X,Y,Q):\n    return A(n_jobs=-1,alpha=3).fit(X,Y).predict(Q)"
        src, edits = single_thread(text)
        self.assertIn("n_jobs=1, alpha=3", src)
        self.assertEqual(edits, [dict(option="n_jobs", requested=-1, effective=1)])
        for bad in ("1", "k", "score[0]", "True"):
            self.assertEqual(single_thread(text.replace("-1",bad))[1], [])

    def test_trigger(self):
        from research.season_retry import RetryResearcher, BLOCKED, REMINDER
        class Fake:
            def generate(self, role, msg, **kw):
                self.messages.append(msg)
                return "generated text"
        llm = Fake()
        b = RetryResearcher("V", llm, "info", 10)
        rows = []
        for i in range(1, 4):
            llm.messages = []
            r = dict(id=i, repairs=[], code="", title="", error=BLOCKED, score=None)
            b.propose(r,rows,"plan",100)
            self.assertEqual(r["retry_feedback"], i==3)
            self.assertEqual(REMINDER in llm.messages[-1], i==3)
            rows.append(r)
