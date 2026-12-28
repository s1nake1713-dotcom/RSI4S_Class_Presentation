"""Deterministic controls and scoring definitions, independent of the training service."""
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ARMS = ("D", "P", "R")


def draw(seed, stage, parent, choices):
    # One predeclared draw on the actual ordered second-slot menu.
    return Random(f"mat05-forecast-uniform-v1:{seed}:{stage}:{parent}").choice(list(choices))


def match(prediction, actual):
    if prediction is None:
        return "未复试"
    same = all((status == "仍在") == (code in actual)
               for code, status in prediction["conditions"].items())
    same = same and (prediction["expected"] == ("拒绝" if actual else "通过"))
    return "吻合" if same else "不符"
