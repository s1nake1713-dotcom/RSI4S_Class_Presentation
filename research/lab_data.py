"""Trusted D0 splits, scoring and delivery for programmable prediction experiments.

Each callback receives numeric arrays only. The caller runs predict in an isolated
worker for each fold. Only finalize constructs an unlabeled holdout query.
"""
import csv
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from model import MAXREG
from product import bands, engine
from product.portable import ELEMENTS, record
from public_data import regions
from . import battery, materials


def _predict(fn, X, y, Q):
    # Protect the scorer and the next trial even when running a local test callback.
    values = np.asarray(fn(X.copy(), y.copy(), Q.copy()))
    if values.shape != (len(Q),) or values.dtype.kind not in "iuf":
        raise ValueError(f"predict 须返回包含 {len(Q)} 个实数的一维数组。")
    values = values.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("预测含 NaN 或无穷值。")
    return values


def _diagnose(columns, X, residual):
    """Signed out-of-sample associations, never computed on the internal holdout."""
    if not np.ptp(residual):
        return "验证残差无变化。"
    signals = [(name, spearmanr(feature, residual).statistic)
               for name, feature in zip(columns, X.T, strict=True) if np.ptp(feature)]
    if not signals:
        return "验证特征无变化。"
    strongest = sorted(signals, key=lambda x: -abs(x[1]))[:3]
    ranking = "、".join(f"{name} {r:+.4f}" for name, r in strongest)
    return f"与验证残差（实测减预测）绝对 Spearman 相关最强的列为 {ranking}。"


def _material_columns():
    """Mirror model.features with the loading, overlap, interface and radial blocks."""
    fields = ["present", "radius_div100", "thickness_div100", "volume_div1e6", "volume_fraction"]
    for e in ELEMENTS:
        fields.extend([e, f"{e}_input", f"{e}_weighted"])
    fields.append("levels_div10")
    names = [f"L{i}_{key}" for i in range(1, MAXREG + 1) for key in fields]
    names.extend(["layers_div5", "log1p_outer_radius", "volume_div1e6", "sqrt_volume_over_pi"])
    names.extend(f"weighted_mean_{e}" for e in ELEMENTS)
    names.extend(f"loading_{agg}_{e}" for agg in ("sum", "max") for e in ELEMENTS)
    for block in ("overlap", "interface"):
        names.extend(f"{block}_{a}_{b}_{agg}" for a, b in combinations(ELEMENTS, 2)
                     for agg in ("sum", "max"))
    names.extend(f"radial_{stat}_{e}" for stat in ("center", "variance") for e in ELEMENTS)
    return names


def _battery_columns():
    return [
        "temperature_C", "charge_rate_C", "nominal_capacity_Ah",
        *(f"chemistry_{c}" for c in battery.CHEMISTRIES),
        "start_V", "end_V", "duration_s",
        *(f"level_{i}_V" for i in range(1, 12)),
        *(f"drop_{i}_V" for i in range(1, 13)),
        *(f"slope_{i}_V_per_s" for i in range(1, 13)),
    ]


class MaterialLab:
    def __init__(self, params):
        state = self._state = materials.prepare(params)
        self.X = bands.features(state.train, materials.POLICIES["all"])
        self.y = state.y.copy()
        self.columns = _material_columns()
        low, high = state.params["band"]
        self.description = (
            f"MAT_05 用 D0 的 {len(state.train)} 条样本，按层数分层做固定三折验证，种子为 0。"
            f"每个候选每折独立训练一次，按合并的折外 MSE × 1000 选模。"
            f"选定模型在全部训练样本上拟合，最后检查 {len(state.holdout)} 条内部留出。额外标签用量为 0。"
        )
        self.guidance = (
            f"y = log10(100 + I)，I 为波长绝对值在 ({low}, {high}) 内的非负光谱强度总和。"
            "前 82 列沿用 T00。L1–L5 从核心向外，缺层补零。半径和厚度除以 100，体积除以 1e6。"
            "各层 Yb、Nd、Er 是实际浓度分数，input 为配方占比，weighted 为浓度乘该层体积分数。"
            "后 24 列含浓度乘体积的 loading、同层共掺 overlap、邻层界面 interface、"
            "相对径向中心与方差 radial。输出与 y 同尺度，每个查询独立预测。"
        )

    def baseline(self):
        start = perf_counter()
        run = materials.execute(self._state, "base")
        return dict(run, tool="base", elapsed=perf_counter() - start)

    def evaluate(self, fn):
        pred = np.empty_like(self.y)
        for fit, check in self._state.folds:
            pred[check] = _predict(fn, self.X[fit], self.y[fit], self.X[check])
        with np.errstate(over="raise", invalid="raise"):
            score = engine.scores(self.y, pred)["mse"]
        residual = self.y - pred
        layers = np.array([regions(row) for row in self._state.train])
        errors = "、".join(f"{n} 层 {np.abs(residual[layers == n]).mean():.4f}" for n in np.unique(layers))
        feedback = f"三折验证按层数统计的 MAE 为 {errors}。" + _diagnose(self.columns, self.X, residual)
        return dict(score=score, feedback=feedback)

    def finalize(self, base, selected, fn, out):
        state = self._state
        check = [{"inputs": row["inputs"]} for row in state.holdout]
        grid = materials.recipe_grid(state.params)
        recipes = [record(c.layers) for c in grid]
        fitted = base["artifact"]["model"]
        with threadpool_limits(limits=1):
            ref = bands.predict(fitted, check)
        if fn is None:
            outputs = ref
            with threadpool_limits(limits=1):
                values = [r["target"] for r in bands.predict(fitted, recipes)]
        else:
            # A single refit on all 457 development rows serves both batches.
            query = bands.features(check + recipes, materials.POLICIES["all"])
            predictions = _predict(fn, self.X, self.y, query).tolist()
            outputs = [{"target": v} for v in predictions[:len(check)]]
            values = predictions[len(check):]
        recipe = materials.select_recipe(grid, values, state.params)
        with np.errstate(over="raise", invalid="raise"):
            before, after, cases, exported = materials.export_predictions(state, ref, outputs, recipe, out)
        if fn is None:
            materials.export_studio(out, state.params["band"], [base], 0, before, after, cases, exported)
        candidates = [dict(layer=c.layer, element=c.element, before_pct=c.before_pct,
                           after_pct=c.after_pct, prediction=v, delta=v - values[0])
                      for c, v in zip(grid[1:], values[1:], strict=True)]
        with (out / "candidates.csv").open("w", encoding="utf-8", newline="") as table:
            writer = csv.DictWriter(table, fieldnames=["layer", "element", "before_pct", "after_pct",
                                                      "prediction", "delta"])
            writer.writeheader()
            writer.writerows(candidates)
        return dict(
            summary=f"{recipe['change']}，目标值预测从 {recipe['before']:.4f} 变为 {recipe['after']:.4f}。"
                    f"内部留出 MSE × 1000 为 {after['mse']:.2f}，T00 为 {before['mse']:.2f}。",
            details=[self.description, *materials.recipe_notes(state.params)],
            metric=after["mse"], baseline=before["mse"], recipe=exported, candidates=candidates,
        )


class BatteryLab:
    def __init__(self, params):
        state = self._state = battery.prepare(params)
        train = state["roles"] == "train"
        self.X = state["shape"][train]
        self.y = state["data"]["capacity_Ah"][train]
        self.columns = _battery_columns()
        self.description = battery.describe(state) + "每个候选仅在训练集上拟合，按选模集的电芯等权 MAE 选优。"
        self.guidance = (
            "y 为放电容量（Ah）。前 9 列是温度（°C）、倍率、标称容量（Ah）、三种化学体系的独热编码、"
            "起止电压（V）和时长（s）。弛豫曲线在 log1p(秒) 上等分为 12 段。level 是中间电压，"
            "drop 是从起点到各段末的压降，slope 是分段斜率（V/s）。电芯间相互隔离。"
            "预测须使用 Ah，评价时先按电芯算 MAE，再对电芯等权平均。"
        )

    def baseline(self):
        return dict(battery.execute(self._state, "base"), tool="base")

    def _predict_split(self, fn, role):
        query = self._state["shape"][self._state["roles"] == role]
        return _predict(fn, self.X, self.y, query)

    def evaluate(self, fn):
        pred = self._predict_split(fn, "validation")
        with np.errstate(over="raise", invalid="raise"):
            result = battery.validation_result(self._state, pred)
        validation = self._state["roles"] == "validation"
        residual = self._state["data"]["capacity_Ah"][validation] - pred
        result["feedback"] += _diagnose(self.columns, self._state["shape"][validation], residual)
        return result

    def finalize(self, base, selected, fn, out):
        state = self._state
        if fn is None:
            return battery.finalize(state, [base], 0, out)
        with threadpool_limits(limits=1):
            ref = battery._predict(state, base["artifact"], "base", state["roles"] == "holdout")
        pred = self._predict_split(fn, "holdout")
        run = dict(selected, tool=selected.get("tool", "generated"))
        with np.errstate(over="raise", invalid="raise"):
            return battery.export_predictions(state, [base, run], 1, out, ref, pred)


def prepare(task_id, params):
    labs = {"MAT_05": MaterialLab, "ENV_05": BatteryLab}
    if task_id not in labs:
        raise ValueError(f"未接入的可编程任务 {task_id}")
    lab = labs[task_id](params)
    if lab.X.shape != (len(lab.y), len(lab.columns)) or len(set(lab.columns)) != len(lab.columns):
        raise ValueError("训练矩阵与特征名称不一致。")
    return lab
