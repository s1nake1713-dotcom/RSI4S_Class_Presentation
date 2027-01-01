"""No estimator imports or model execution are required for formatting tests."""
import ast
import unittest

from research.season_format import normalize


V = "def contest(X,Y,Q):\n"
H = "def contest(X,y,w,Q):\n"
PRED = "    model = Estimator(setting=7)\n    model.fit(X, Y)\n    return model.predict(Q)"
STUB = "    model =  # Your model here\n    return model.predict(Q)\n"


class FormatTests(unittest.TestCase):
    def same(self, raw, expected, task="V"):
        normalized = normalize(raw, task)
        self.assertEqual(normalized.splitlines()[0], (V if task == "V" else H).strip())
        self.assertEqual(ast.dump(ast.parse(normalized)), ast.dump(ast.parse(expected)))
        self.assertEqual(normalize(normalized, task), normalized)

    def test_header_fences_and_prose(self):
        answer = "def contest (X, y, w, Q):\n    return Q[:, 0]"
        self.same("Here is my solution:\n```python\n" + answer + "\n```\nDone.", answer, "H")
        self.same(answer + "\nExplanation: This ranks observations.", answer, "H")
        self.same(H + "    from \n```py\n" + answer + "\n```", answer, "H")

    def test_valid_implementation_after_empty_prefix(self):
        for prefix in (V, V + STUB, V + "    model = "):
            self.same(prefix + "\n" + V + PRED, V + PRED)
        self.same(V + STUB + "\n# Implementation\n" + PRED.replace("    ", ""), V + PRED)
        self.same(V + PRED + "\n" + V + PRED, V + PRED)

    def test_flat_indentation_and_nested_flow(self):
        self.same(V + PRED.replace("    model.fit", "      model.fit"), V + PRED)
        self.same(V + PRED.replace("    ", ""), V + PRED)
        body = V + "    if len(Q):\n        return Q[..., 0]\n    return Q"
        self.same(body, body)
        with self.assertRaises(IndentationError):
            normalize(V + "    if len(Q):\n    return Q\n    return X", "V")

    def test_do_not_guess_missing_code(self):
        for bad in (STUB, "    model = 2D KDE with adaptive bandwidths\n    return Q",
                    "    model = ...\n    return Q", "    model = Estimator()",
                    "    return ...", "    return Q\n    return X"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(V + bad, "V")
        with self.assertRaises(ValueError):
            normalize(H + "    return Q", "V")

    def test_do_not_drop_executable_lines(self):
        for bad in (V + PRED + "\n" + V + "    return Q",
                    "setting = 2\n" + V + PRED,
                    V + PRED + "\nsetting = 2",
                    "```python\n" + V + PRED + "\n```\nmodel.fit(X,Y)"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(bad, "V")
        code = V + PRED.replace("setting=7", "n_jobs=-1")
        self.same(code, code)


if __name__ == "__main__":
    unittest.main()
