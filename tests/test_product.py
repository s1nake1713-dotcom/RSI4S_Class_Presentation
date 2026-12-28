import unittest
from unittest.mock import patch

from product import bands as model
from product import engine
from product.portable import record


class Workbench(unittest.TestCase):
    def test_band_open_boundaries(self):
        lab = dict(wavelength_spectrum_x=[-300, -375, 450, 510],
                   wavelength_spectrum_y=[30, 900, 50, 9900])
        self.assertEqual(model._label_target(lab), 3.)
        self.assertEqual(model._label_target(lab, (450, 600)), 4.)

    def test_plan(self):
        engine.validate([300, 450], 2, "qwen")
        with self.assertRaises(ValueError):
            engine.validate([400, 401], 2, "signal")
        with engine.chooser("signal") as pick:
            self.assertEqual(pick({"options": [{"id": "x", "signal": .1},
                                                {"id": "y", "signal": .5}]}), "y")

    def test_exported_recipe(self):
        config = {"weights": {"a": 1}, "policy": ["interface"]}
        ns = {}
        exec(engine.solution(config, [450, 600]), ns)
        with patch.dict(ns, _train=lambda *args: {"band": args[-1], "policy": args[-2]}):
            result = ns["fit"]("MAT_05", [])
        self.assertEqual(result, dict(config, band=(450, 600)))
        self.assertEqual(model.features([record([{"radius": 20, "Yb": .1}])]).shape, (1, 82))

    def test_standalone(self):
        html = engine.html({"text": "</script>injection"})
        self.assertNotIn("</script>injection", html)
        self.assertIn("ucd-search", html)
        self.assertIn("root.makePredictor", html)
