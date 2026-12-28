"""MAT_05 adapter for the two-version research workflow."""
from dataclasses import dataclass

from product import engine, bands
from product.portable import ELEMENTS, export_model, record
import public_data

from joblib import Parallel, delayed
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


POLICIES = {
    "base": (),
    "overlap": ("loading", "overlap"),
    "radial": ("loading", "radial"),
    "overlap_radial": ("loading", "overlap", "radial"),
    "interface": ("loading", "interface"),
    "all": ("loading", "overlap", "interface", "radial"),
}
SPEC = {
    "id": "MAT_05",
    "name": "上转换纳米颗粒发光预测",
    "example": "提高三层分掺颗粒在 300–450 波段的发光强度，只调整最外层的 Er，最多变化 10 个百分点。",
    "description": "从颗粒结构和掺杂比例预测波段内的发光强度，再筛选只需改变一项浓度的配方。",
    "metric": "MSE × 1000",
    "lower": True,
    "tools": {key: engine.name(policy) for key, policy in POLICIES.items()},
}

# Same synthetic presets as product/designer.html, in integer percentage points.
PRESETS = {
    "split": ((20, 25, 0, 3), (30, 18, 35, 0), (36, 0, 0, 0)),
    "mixed": ((16, 35, 12, 5), (24, 10, 0, 0)),
}


@dataclass
class State:
    params: dict
    train: list
    holdout: list
    y: np.ndarray
    folds: list


def prepare(params):
    p = dict(band=[300, 450], limit=10, element="any", layer="any", direction="max", preset="split")
    p.update(params)
    if not isinstance(p["band"], (list, tuple)):
        raise ValueError("请给出波段的上下界。")
    engine.validate(p["band"], 1, "signal")
    if type(p["limit"]) is not int or not 1 <= p["limit"] <= 30:
        raise ValueError("单项变化幅度应为 1 到 30 个百分点的整数。")
    if (p["element"] not in ("any", *ELEMENTS) or p["layer"] not in ("any", "outer", "core")
            or p["direction"] not in ("max", "min") or p["preset"] not in tuple(PRESETS)):
        raise ValueError("请检查配方、元素、层位和优化方向。")

    train, holdout, _ = public_data.split(public_data.d0(), 0)
    y = engine.targets(train, p["band"])
    if not np.ptp(y):
        raise ValueError("所选波段的训练目标没有变化，请扩大范围。")
    splitter = StratifiedKFold(3, shuffle=True, random_state=0)
    folds = list(splitter.split(np.zeros(len(train)), [public_data.regions(row) for row in train]))
    return State(p, train, holdout, y, folds)


def describe(state):
    low, high = state.params["band"]
    return (f"目标是 {low}–{high} 开区间内的 log₁₀(100 + I)。公开 D0 共 557 条，"
            "按颗粒层数分层，随机种子为 0。两版各在相同的 457 条上做一次三折验证和一次全量复训。"
            "只改变结构特征，保留验证误差较低的一版，最后检查 100 条内部留出样本。")


def execute(state, tool):
    if tool not in POLICIES:
        raise ValueError("未知的 MAT_05 特征组合。")
    policy = POLICIES[tool]
    band = state.params["band"]
    folds = Parallel(n_jobs=3)(
        delayed(engine.train_fold)(state.train, pair, policy, band) for pair in state.folds
    )
    prediction = np.empty_like(state.y)
    for indices, matrix in folds:
        prediction[indices] = matrix @ engine.DEFAULT
    score = engine.scores(state.y, prediction)["mse"]
    signals = engine.options(state.train, state.y - prediction, POLICIES["all"])
    diagnostics = "、".join(f"{s['name']} {s['signal']:.4f}" for s in signals)
    strongest = max(s["signal"] for s in signals)
    names = "、".join(s["name"] for s in signals if s["signal"] == strongest)
    conclusion = f"其中与残差关联最强的是{names}。" if strongest else "各组都未显示秩相关。"
    with threadpool_limits(limits=1):
        fitted = bands.fit("MAT_05", state.train, policy, band)
    return {
        "score": score,
        "feedback": f"三折验证残差与各组特征的最大绝对 Spearman 相关系数为{diagnostics}。{conclusion}",
        "artifact": {"model": fitted, "signals": signals},
    }


def proposals(state, run):
    """Offer all non-baseline policies addressing a strongest out-of-fold signal."""
    signals = run["artifact"]["signals"]
    peak = max(s["signal"] for s in signals)
    strongest = {s["id"] for s in signals if s["signal"] == peak}
    return [tool for tool, policy in POLICIES.items() if strongest.intersection(policy)]


def _preset(name):
    return [dict(radius=r, Yb=yb / 100, Nd=nd / 100, Er=er / 100)
            for r, yb, nd, er in PRESETS[name]]


@dataclass
class Candidate:
    layers: list
    layer: int = 0  # 1-based, 0 is the unchanged reference
    element: str = ""
    before_pct: int = 0
    after_pct: int = 0


def recipe_grid(params):
    # Include the unchanged recipe so a tie or an adverse change keeps the original.
    original = _preset(params["preset"])
    candidates = [Candidate(original)]
    limit = params["limit"]
    for i, row in enumerate(PRESETS[params["preset"]]):
        if params["layer"] == "outer" and i != len(original) - 1:
            continue
        if params["layer"] == "core" and i != 0:
            continue
        for col, element in enumerate(ELEMENTS, 1):
            if params["element"] not in ("any", element):
                continue
            start = row[col]
            for step in range(-limit, limit + 1):
                end = start + step
                if step == 0 or end < 0 or sum(row[1:]) + step > 100:
                    continue
                layers = original.copy()
                layers[i] = {**original[i], element: end / 100}
                candidates.append(Candidate(layers, i + 1, element, start, end))
    return candidates


def select_recipe(candidates, values, params):
    sign = 1 if params["direction"] == "max" else -1

    def rank(i):
        row = candidates[i]
        return sign * values[i], -abs(row.after_pct - row.before_pct)

    best = max(range(len(candidates)), key=rank)
    chosen = candidates[best]
    change = "可行调整均未改善预测值，保留原配方"
    if chosen.layer:
        location = "核心层" if chosen.layer == 1 else f"第 {chosen.layer} 层"
        change = f"{location}的 {chosen.element} 从 {chosen.before_pct}% 调至 {chosen.after_pct}%"
    return dict(before=values[0], after=values[best], change=change, layers=chosen.layers,
                count=len(candidates) - 1)


def _recommend(fitted, params):
    candidates = recipe_grid(params)
    inputs = [record(row.layers) for row in candidates]
    values = [p["target"] for p in bands.predict(fitted, inputs)]
    return select_recipe(candidates, values, params)


def _trial(run, kept):
    tool = run["tool"]
    return dict(name=SPEC["tools"][tool], policy=list(POLICIES[tool]),
                weights=run["artifact"]["model"]["weights"], score=run["score"],
                kept=kept, origin="T00" if tool == "base" else "Meta",
                reason=("用分层半径和掺杂浓度建立基准。" if tool == "base" else
                        "根据上一版的三折验证残差选择特征，沿用 T00 的树模型和集成权重。"),
                signals=run["artifact"]["signals"])


def export_predictions(state, reference, outputs, recipe, out):
    """Score already locked predictions and export the shared native formats."""
    params, check = state.params, state.holdout
    band = params["band"]
    y = engine.targets(check, band)
    base = np.array([p["target"] for p in reference])
    pred = np.array([p["target"] for p in outputs])
    before, after = engine.scores(y, base), engine.scores(y, pred)
    cases = [dict(i=i + 1, layers=public_data.regions(row), y=float(y[i]),
                  base=float(base[i]), pred=float(pred[i])) for i, row in enumerate(check)]
    exported = dict(**recipe, target="log10(100 + I)", band=band, concentration_unit="fraction",
                    params=params, original=_preset(params["preset"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("".join(engine.dump(p) + "\n" for p in outputs), encoding="utf-8")
    (out / "predictions.csv").write_bytes(engine.csv_text(cases).encode("utf-8-sig"))
    (out / "recipe.json").write_text(engine.dump(exported), encoding="utf-8")
    return before, after, cases, exported


def recipe_notes(params):
    return ["I 是波长绝对值落在目标波段内的光谱强度之和。留出样本不参与选模。",
            f"固定层数和半径，以 1 个百分点为步长，最多增减 {params['limit']} 个百分点。"
            "每层三种元素的占比之和不超过 100%。",
            "试算用输入占比近似实际掺杂浓度。模型预测用于筛选，配方效果仍需实测。"]


def export_studio(out, band, runs, winner, before, after, cases, exported):
    fitted = runs[winner]["artifact"]["model"]
    trials = [_trial(run, i in (0, winner)) for i, run in enumerate(runs)]
    best = trials[winner]
    source = engine.solution(best, band)
    delivery = dict(band=band, best=best, trials=trials, recipe=exported,
                    elapsed=sum(r["elapsed"] for r in runs),
                    before=before, after=after, cases=cases, model=export_model(fitted), source=source)
    (out / "solution.py").write_text(source, encoding="utf-8")
    (out / "studio.html").write_text(engine.html(delivery), encoding="utf-8")
    return best


def finalize(state, runs, winner, out):
    params, check = state.params, state.holdout
    band = params["band"]
    baseline = runs[0]["artifact"]["model"]
    fitted = runs[winner]["artifact"]["model"]
    items = [{"inputs": row["inputs"]} for row in check]
    with threadpool_limits(limits=1):
        reference = bands.predict(baseline, items)
        outputs = reference if winner == 0 else bands.predict(fitted, items)
        recipe = _recommend(fitted, params)

    before, after, cases, exported = export_predictions(state, reference, outputs, recipe, out)
    best = export_studio(out, band, runs, winner, before, after, cases, exported)
    return dict(
        summary=f"{recipe['change']}，目标值预测从 {recipe['before']:.4f} 变为 {recipe['after']:.4f}。"
                f"三折验证选定「{best['name']}」。在 100 条内部留出样本上，"
                f"MSE × 1000 为 {after['mse']:.2f}，T00 为 {before['mse']:.2f}。",
        details=[describe(state), *recipe_notes(params)],
        metric=after["mse"], baseline=before["mse"], recipe=recipe,
    )
