"""Exercise the real trajectory and Meta adapter with offline fault injection."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo


def reply(content):
    return json.dumps({"choices": [{"message": {"content": content},
                                    "finish_reason": "stop"}]}).encode()


def diagnostics(train, folds, config, cache):
    # The rule would choose loading. A valid mock LLM call chooses radial instead.
    enabled = demo.load_task(config)
    scores = {"loading": .8, "overlap": .4, "interface": .3, "radial": .1}
    return (1.0, {k: v for k, v in scores.items() if k not in enabled}), False


class MidtermFailures(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.seed = self.output / "seed-0"
        self.arm = self.seed / "adaptive"
        self.enterContext(patch.dict(os.environ, {"RSI_BASE_URL": "http://127.0.0.1:8000/v1"},
                                     clear=True))
        self.conn = self.enterContext(patch("llm_meta.http.client.HTTPConnection")).return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        # Keep the real split, configuration edits, HTTP payload validation and trace writes.
        rows = [dict(sample_id=str(i), group_id=str(i),
                     inputs={"input": {"constraints": [{}]}}) for i in range(557)]
        self.enterContext(patch.object(demo, "d0", return_value=rows))
        self.enterContext(patch.object(demo, "diagnose", side_effect=diagnostics))
        self.enterContext(patch.object(demo, "task", side_effect=AssertionError("Holdout reached")))

    def check_failure(self, error, calls=1):
        with self.assertRaises(error):
            demo.experiment(seed=0, output=self.output, llm="offline-test")
        self.assertEqual(self.conn.request.call_count, calls)
        self.assertEqual(self.conn.close.call_count, calls)
        for call in self.conn.request.call_args_list:
            self.assertNotIn("Authorization", call.kwargs["headers"])
        for name in ("frozen.json", "predictions.jsonl", "result.json"):
            self.assertFalse((self.seed / name).exists(), name)
        self.assertEqual(demo.load_task(self.arm / "T00.json"), [])
        if calls == 1:
            self.assertEqual({p.name for p in self.arm.iterdir()}, {"T00.json"})

    def test_timeout_does_not_fall_back_to_rule(self):
        self.conn.getresponse.side_effect = TimeoutError("Simulated timeout")
        self.check_failure(TimeoutError)

    def test_malformed_model_json_stops_before_publication(self):
        self.response.read.return_value = reply('{"action":"loading",')
        self.check_failure(json.JSONDecodeError)

    def test_unknown_action_is_rejected(self):
        self.response.read.return_value = reply('{"action":"other","reason":"unknown"}')
        self.check_failure(ValueError)

    def test_repeated_action_preserves_only_completed_first_decision(self):
        self.response.read.return_value = reply('{"action":"radial","reason":"probe radius"}')
        self.check_failure(ValueError, calls=2)
        self.assertEqual({p.name for p in self.arm.iterdir()},
                         {"T00.json", "T01.json", "M00.diff", "trace.json"})
        self.assertEqual(demo.load_task(self.arm / "T01.json"), ["radial"])
        trace = json.loads((self.arm / "trace.json").read_text(encoding="utf-8"))
        self.assertEqual([(r["round"], r["action"]) for r in trace], [(0, "radial")])
        body = json.loads(self.conn.request.call_args.kwargs["body"])
        history = json.loads(body["messages"][-1]["content"])["history"]
        self.assertEqual(history[-1]["policy"], ["radial"])
        self.assertNotIn("radial", history[-1]["signals"])


if __name__ == "__main__":
    unittest.main()
