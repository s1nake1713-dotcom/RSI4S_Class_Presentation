"""Local checks. LLM responses are mocked and no model or data is downloaded."""
import json
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import truth
import llm_meta
import model
from public_data import split
import numpy as np


def example(n, i):
    return {"sample_id": str(i), "group_id": str(i),
            "inputs": {"input": {"constraints": [{"radius": 10 + 5*j} for j in range(n)]},
                       "dopant_concentration": [{"Yb": .2, "Er": .02} for _ in range(n)]}}


class Demo(unittest.TestCase):
    def test_target(self):
        lab = {"wavelength_spectrum_x": [-450, -310, 300, 320, 450],
               "wavelength_spectrum_y": [100, 100, 100, 800, 100]}
        self.assertEqual(truth([{"label": lab}])[0], 3.)
        self.assertEqual(model._label_target(lab), 3.)

    def test_regions_and_contract(self):
        records = [example(n, n) for n in range(1, 6)]
        for keys in ([], list(model.OPTIONS)):
            x = model.features(records, keys)
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(x.shape, (5, 82 + 6*len(keys)))
            fitted = dict(nfeat=x.shape[1], models={}, weights={}, policy=keys)
            self.assertEqual(model.predict(fitted, records), [{"target": 0.}] * 5)
        self.assertEqual(max(model.candidates(records[0]["inputs"])["interface"]), 0.)
        self.assertGreater(max(model.candidates(records[-1]["inputs"])["interface"]), 0.)
        base = model.features(records, model.OPTIONS)
        records[0]["inputs"]["_id"] = "changed"
        np.testing.assert_array_equal(base, model.features(records, model.OPTIONS))

    def test_duplicate_groups(self):
        rows = []
        for n, count in enumerate((17, 17, 85, 438), 1):
            for _ in range(count):
                rows.append(example(n, len(rows)))
        train, valid, digest = split(rows, 0)
        self.assertEqual(digest, split(rows, 0)[2])
        self.assertNotEqual(digest, split(rows, 1)[2])
        train[0]["group_id"] = valid[0]["group_id"]
        with self.assertRaises(ValueError):
            split(rows, 0)

    @patch.dict(os.environ, {"RSI_BASE_URL":"http://127.0.0.1:8000/v1", "RSI_API_KEY":""})
    @patch("llm_meta.http.client.HTTPConnection")
    def test_llm_contract(self, conn):
        response = MagicMock(status=200)
        conn.return_value.getresponse.return_value.__enter__.return_value = response
        history = [dict(round=0, policy=[], signals={"radial": .1}, oof=99., held_out="withheld")]
        for candidate in ("radial", "overlap", "unknown"):
            content = json.dumps(dict(action=candidate, reason="选择径向分布"))
            response.read.return_value = json.dumps(
                dict(choices=[dict(message=dict(content=content), finish_reason="stop")],
                     usage=dict(total_tokens=123))).encode()
            if candidate == "radial":
                self.assertEqual(llm_meta.choose("mock", history),
                                 ("radial", "选择径向分布", {"total_tokens":123}))
                self.assertNotIn(b"withheld", conn.return_value.request.call_args.kwargs["body"])
            else:
                with self.assertRaises(ValueError):
                    llm_meta.choose("mock", history)
        response.status = 302
        with self.assertRaises(RuntimeError):
            llm_meta.choose("mock", history)


if __name__ == "__main__":
    unittest.main()
