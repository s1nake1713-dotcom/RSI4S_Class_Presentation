"""Verify a privately generated delivery on the original D0 split (server only)."""
import json
import runpy
import sys
from pathlib import Path

from .engine import d0, split, dump, model, np
from .portable import record


def check(folder):
    source = runpy.run_path(str(folder / "solution.py"))
    train, check, _ = split(d0(), 0)
    fitted = source["fit"]("MAT_05", train)
    items = [{"inputs": r["inputs"]} for r in check]
    expected = np.loadtxt(folder / "predictions.csv", delimiter=",", skiprows=1)[:, 4]
    actual = np.array([p["target"] for p in source["predict"](fitted, items)])
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    # Synthetic recipes sample different radii, empty dopants and all five layer counts.
    rng = np.random.default_rng(125)
    recipes = []
    for n in range(1, 6):
        for i in range(21):
            layers = []
            radius = 0.
            for _ in range(n):
                radius += float(rng.uniform(4, 25))
                c = rng.dirichlet([1., 1., 1., 3.])[:3]
                c[rng.random(3) < .3] = 0
                if not i:
                    c[:] = 0
                layers.append(dict(radius=radius, Yb=float(c[0]), Nd=float(c[1]), Er=float(c[2])))
            recipes.append(layers)
    rows = [record(r) for r in recipes]
    pred = [p["target"] for p in model.predict(fitted, rows)]
    (folder / "qa.json").write_text(dump(dict(recipes=recipes, predictions=pred)), encoding="utf-8")
    print("solution.py reproduced", len(actual), "predictions, max difference", max(abs(actual-expected)))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
