"""Keep the published cases and rankers. Restrict what can enter each prediction."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiments.ranking.policy import (identifier, models, source_cases as fixed_cases,
                                        numeric, select, extra, register, LAYERS)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"ranking"/"evidence"/"trial.json"
ARMS = tuple(map("".join,product("ADHN","FR","LPS")))
FACTORS = ("元素总量","同层共掺","邻层交互","径向分布")
SCOPES = ("全局","单层组","双层组","三层组","四层组")
EFFECTS = ("下降","上升","基本不变")


def source_cases():
    if sha256(SOURCE.read_bytes()).hexdigest() != "9e69905c6c04271025e02d15a5d4e9d0144915fba690377e20f17edb63a9a392":
        raise ValueError("Expected the published ranking cohort")
    cases = fixed_cases()
    original = json.loads(SOURCE.read_text(encoding="utf8"))["cases"]
    for c, old in zip(cases, original, strict=True):
        if c != {k:old[k] for k in c}:
            raise ValueError("Changed source case")
    return cases


def offered(c,arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return c["menu"][::1 if arm[1] == "F" else -1]


def hypothesis(c,action):
    factor, scope, effect = (action[k] for k in ("factor","scope","effect"))
    if factor not in FACTORS or scope not in SCOPES or effect not in EFFECTS:
        raise ValueError("Unregistered hypothesis component")
    return (f'由 {c["parent"]} 加入特征得到 {c["model"]} 的实验启发，'
            f'假设加入{factor}信息会使{scope}的预测误差{effect}。')


def direction(number):
    return "上升" if number > 0 else "下降" if number < 0 else "不变"


def history_card(mode, c, measured, action):
    """Never redact a raw reason in place. Build a typed card from an allow-list."""
    if mode == "N":
        return {}
    if mode == "D":
        return dict(archived_parent=c["parent"],archived_model=c["model"],
                    directions=dict(delta=direction(measured["delta"]),mae=direction(measured["mae"]),
                                    groups={k:direction(measured["groups"][k]["delta_pct"]) for k in LAYERS},
                                    failures=measured["failures"]))
    revision = hypothesis(c,action)
    if mode == "H":
        return dict(revision=revision)
    if mode == "A":
        return dict(revision=revision,measured=measured)
    raise ValueError("Unknown history condition")
