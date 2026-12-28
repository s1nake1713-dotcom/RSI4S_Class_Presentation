"""ENV_05: estimate discharge capacity on previously unseen D0 cells.

Protocol: tasks/medrsee/ENV_05/problem and benchmarks/medrsee/{registry,scoring}.py
in PKU-YuanGroup/RSI4S. There is no official V. The course splits only D0,
keeping entire cells together, and never uses Q or T.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from public_data import ROOT
from .battery_data import CHEMISTRIES, load_d0


SPEC = {
    "id": "ENV_05",
    "name": "电池弛豫曲线容量估计",
    "example": "根据充电后的电压弛豫曲线估计放电容量，比较不同化学体系在新电芯上的误差。",
    "description": "用充电后的电压变化、温度与充电倍率，估计同一诊断周期的放电容量（Ah）。",
    "metric": "电芯等权 MAE（Ah）",
    "lower": True,
    "tools": {
        "base": "岭回归，用工况、起止电压及弛豫时长估计相对标称容量。",
        "shape": "极端随机树，加入分时段的电压、压降与曲线斜率，拟合工况与曲线的非线性关系。",
        "robust": "绝对误差梯度提升树，用完整曲线特征并让各电芯等权，降低长序列和异常值的影响。",
    },
}


def _split(data):
    groups, chem = data["group_id"], data["chemistry"]
    rng = np.random.RandomState(2026)
    roles = np.full(len(groups), "train", dtype="<U10")
    if set(chem) != set(CHEMISTRIES):
        raise ValueError("Missing or unknown chemistry")
    for cls in CHEMISTRIES:
        cells = np.unique(groups[chem == cls])
        if len(cells) < 3 or np.any(chem[np.isin(groups, cells)] != cls):
            raise ValueError("Invalid cell membership")
        rng.shuffle(cells)
        n = max(1, round(.2 * len(cells)))
        roles[np.isin(groups, cells[:n])] = "validation"
        roles[np.isin(groups, cells[n:2*n])] = "holdout"
    return roles


def _features(data):
    """Use only published inputs. Interpolate in elapsed seconds, not row indices."""
    start, end = data["offsets"][:-1], data["offsets"][1:]
    t, v = data["time_s"], data["voltage_V"]
    basic = np.column_stack([
        data["temperature_C"], data["charge_rate_C"], data["nominal_capacity_Ah"],
        *(data["chemistry"] == c for c in CHEMISTRIES),
        v[start], v[end - 1], t[end - 1],
    ])
    shape = []
    for lo, hi in zip(start, end):
        time, voltage = t[lo:hi], v[lo:hi]
        # Finer sampling near the start, when the voltage changes most rapidly.
        grid = np.expm1(np.linspace(0, np.log1p(time[-1]), 13))
        level = np.interp(grid, time, voltage)
        drop = level[0] - level[1:]
        slope = np.diff(level) / np.diff(grid)
        shape.append(np.concatenate([level[1:-1], drop, slope]))
    return basic, np.column_stack([basic, shape])


def prepare(params):
    data = load_d0(ROOT / ".local")
    basic, shape = _features(data)
    return dict(data=data, roles=_split(data), basic=basic, shape=shape)


def describe(state):
    roles = state["roles"]
    cells = state["data"]["group_id"]
    parts = []
    for key, title in [("train", "训练"), ("validation", "选模"), ("holdout", "内部留出")]:
        mask = roles == key
        parts.append(f"{title} {mask.sum()} 段（{len(np.unique(cells[mask]))} 颗电芯）")
    return (f"ENV_05 仅用 D0 的 {len(roles)} 段弛豫曲线，按化学体系分层、整颗电芯隔离。"
            + "，".join(parts) + "。额外标签预算使用 0 / 26,911，未使用官方 T。")


def _evaluate(data, rows, prediction):
    """Average absolute errors within cells, then give each cell equal weight."""
    y = data["capacity_Ah"][rows]
    if y.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Expected one finite Ah prediction per member")
    err = prediction - y
    cells = data["group_id"][rows]
    chem = data["chemistry"][rows]
    by_cell = {str(c): float(np.abs(err[cells == c]).mean()) for c in np.unique(cells)}
    rmse = {str(c): float(np.sqrt(np.mean(err[chem == c] ** 2))) for c in np.unique(chem)}
    return dict(group_equal_mae=float(np.mean(list(by_cell.values()))), group_scores=by_cell,
                chemistry_rmse_Ah=rmse, mae=float(np.abs(err).mean()))


def _rmse_text(report):
    return "、".join(f"{c} {value:.4f}" for c, value in report["chemistry_rmse_Ah"].items())


def _predict(state, model, tool, rows):
    x = state["basic" if tool == "base" else "shape"]
    return model.predict(x[rows]) * state["data"]["nominal_capacity_Ah"][rows]


def execute(state, tool):
    data, roles = state["data"], state["roles"]
    train, validation = roles == "train", roles == "validation"
    weights = {}
    if tool == "base":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    elif tool == "shape":
        model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=3,
                                    max_features=.8, random_state=2026, n_jobs=1)
    elif tool == "robust":
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100,
                                              max_leaf_nodes=18, early_stopping=False,
                                              random_state=2026)
        _, inverse, counts = np.unique(data["group_id"][train], return_inverse=True, return_counts=True)
        # Account for the change from normalized capacity back to Ah in the loss.
        weights["sample_weight"] = data["nominal_capacity_Ah"][train] / counts[inverse]
    else:
        raise ValueError(f"Unknown ENV_05 tool {tool}")
    x = state["basic" if tool == "base" else "shape"]
    target = data["capacity_Ah"][train] / data["nominal_capacity_Ah"][train]
    with threadpool_limits(limits=1):
        model.fit(x[train], target, **weights)
        prediction = _predict(state, model, tool, validation)
    return dict(validation_result(state, prediction), artifact=model)


def validation_result(state, prediction):
    report = _evaluate(state["data"], state["roles"] == "validation", prediction)
    worst = max(report["group_scores"].values())
    return dict(score=report["group_equal_mae"],
                feedback=f"选模集各体系 RMSE（Ah）为 {_rmse_text(report)}，"
                         f"单颗电芯最高 MAE 为 {worst:.4f} Ah。",
                validation=report)


def finalize(state, runs, winner, out: Path):
    rows = state["roles"] == "holdout"
    base = next(run for run in runs if run["tool"] == "base")
    selected = runs[winner]
    with threadpool_limits(limits=1):
        ref = _predict(state, base["artifact"], base["tool"], rows)
        pred = ref if selected is base else _predict(state, selected["artifact"], selected["tool"], rows)
    return export_predictions(state, runs, winner, out, ref, pred)


def export_predictions(state, runs, winner, out, ref, pred):
    """Score locked predictions in Ah and retain the original D0 ordering."""
    data, roles = state["data"], state["roles"]
    rows = roles == "holdout"
    selected = runs[winner]
    baseline, report = _evaluate(data, rows, ref), _evaluate(data, rows, pred)
    # MedRSEE uses split="validation" for any internally selected D0 set.
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    np.save(out / "predictions" / "values.npy", pred[:, None], allow_pickle=False)
    meta = dict(task=SPEC["id"], split="validation", count=len(pred))
    (out / "predictions.json").write_text(json.dumps(meta), encoding="utf-8")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as lines, \
            (out / "predictions.csv").open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["ordinal", "sample_id", "chemistry", "prediction_Ah", "baseline_Ah", "target_Ah"])
        for j, i in enumerate(np.flatnonzero(rows)):
            row = dict(ordinal=int(data["ordinal"][i]), sample_id=str(data["sample_id"][i]),
                       prediction_Ah=float(pred[j]))
            lines.write(json.dumps(row, allow_nan=False) + "\n")
            writer.writerow([row["ordinal"], row["sample_id"], data["chemistry"][i],
                             pred[j], ref[j], data["capacity_Ah"][i]])
    with (out / "membership.csv").open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["ordinal", "sample_id", "group_id", "role"])
        writer.writerows(zip(data["ordinal"], data["sample_id"], data["group_id"], roles))
    records = dict(split="D0_internal_holdout", selected=selected["tool"], baseline=baseline,
                   holdout=report, validation={run["tool"]: run["validation"] for run in runs})
    (out / "battery_metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    examples = []
    for c in CHEMISTRIES:
        j = np.flatnonzero(data["chemistry"][rows] == c)[0]
        examples.append(f"{c} 估计 {pred[j]:.3f} Ah，实测 {data['capacity_Ah'][rows][j]:.3f} Ah")
    return dict(summary="内部留出中，每种体系取首个样本。" + "。".join(examples) + "。",
                details=[describe(state), f"内部留出各体系 RMSE（Ah）为 {_rmse_text(report)}。",
                         "主指标先算每颗电芯的平均绝对误差，再对电芯等权平均。"],
                metric=report["group_equal_mae"], baseline=baseline["group_equal_mae"])
