"""Unit checks everywhere and integration checks on the course Linux host."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from research import sandbox


X = np.arange(48.0).reshape(24, 2)
Y = 2 * X[:, 0] - 1
Q = X[:3]


class ResponseTests(unittest.TestCase):
    def test_missing_isolation_never_runs_locally(self):
        with patch.object(sandbox, "_command", side_effect=FileNotFoundError), \
                self.assertRaises(sandbox.SandboxError):
            sandbox.predict("def predict(X,y,Q): return np.zeros(len(Q))", X, Y, Q)

    def test_invalid_inputs_never_launch(self):
        with patch.object(sandbox, "_invoke") as launch:
            for args in [(X, Y[:-1], Q), (X, Y, Q[:, :1]), (X[0], Y, Q)]:
                with self.assertRaises(sandbox.SandboxError):
                    sandbox.predict("", *args)
            launch.assert_not_called()

    def test_host_rechecks_untrusted_response(self):
        for raw in (b"bad", b"[]", b'{"value":[true,0,0]}', b'{"value":[1]}',
                    b'{"value":[1,2,1e999]}', b'{"value":[1,"2",3]}', b'{"value":[[1],2,3]}'):
            with self.subTest(raw=raw), patch.object(sandbox, "_invoke", return_value=raw), \
                    self.assertRaises(sandbox.SandboxError):
                sandbox.predict("", X, Y, Q)
        with patch.object(sandbox, "_invoke", return_value=b'{"value":{"mean":NaN}}'), \
                self.assertRaises(sandbox.SandboxError):
            sandbox.analyze("", X, Y)


@unittest.skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64"
                     and Path("/usr/bin/bwrap").is_file(), "requires course Linux sandbox")
class SandboxTests(unittest.TestCase):
    def test_regression(self):
        code = """import numpy as np
from scipy.linalg import norm
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def predict(X, y, Q):
    print(norm(X))
    return make_pipeline(StandardScaler(), LinearRegression()).fit(X, y).predict(Q)
"""
        np.testing.assert_allclose(sandbox.predict(code, X, Y, Q), Y[:3])

    def test_analysis(self):
        code = """def analyze(X,y):
    return {"mean": X.mean(axis=0), "n": np.int64(y.size)}
"""
        self.assertEqual(sandbox.analyze(code, X, Y), {"mean": [23.0, 24.0], "n": 24})
        self.assertEqual(sandbox.analyze('def analyze(X,y): return "样本"', X, Y), "样本")

    def test_read_only_isolation(self):
        code = """def analyze(X,y):
    import os, socket, subprocess, sys
    denied = []
    for op in [lambda: open("/probe", "w"), socket.socket,
               lambda: subprocess.run([sys.executable, "-c", "pass"])]:
        try:
            op()
        except OSError:
            denied.append(True)
    return [len(denied), X.flags.writeable, y.flags.writeable,
            os.getenv("PARENT_MARKER"), sorted(os.listdir("/"))]
"""
        with patch.dict(os.environ, PARENT_MARKER="absent"):
            result = sandbox.analyze(code, X, Y)
        self.assertEqual(result, [3, False, False, None, ["lib64", "packages", "runtime"]])

    def test_line_numbers_and_path_redaction(self):
        with self.assertRaisesRegex(sandbox.SandboxError, "line 2: ValueError") as error:
            sandbox.analyze("def analyze(X,y):\n    raise ValueError('/example/file')", X, Y)
        self.assertNotIn("/example", str(error.exception))

    def test_limits(self):
        with self.assertRaisesRegex(sandbox.SandboxError, "timeout"):
            sandbox.analyze("def analyze(X,y):\n    import time\n    time.sleep(3)", X, Y, timeout=.5)
        with self.assertRaisesRegex(sandbox.SandboxError, "too large"):
            sandbox.analyze("def analyze(X,y): return 'a'*9000", X, Y)
        with self.assertRaisesRegex(sandbox.SandboxError, "MemoryError"):
            sandbox.analyze("def analyze(X,y): return np.empty(3 << 30, dtype='u1').size", X, Y)
        with self.assertRaises(sandbox.SandboxError):
            sandbox.predict("def predict(X,y,Q): return [np.nan]*len(Q)", X, Y, Q)


if __name__ == "__main__":
    unittest.main()
