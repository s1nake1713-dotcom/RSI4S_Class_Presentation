"""Render only the factual part from source observations. Never consult the target."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("U0", "U1", "V0", "V1")
REASONS = ("gain", "mae", "region", "gain+mae", "gain+region", "mae+region",
           "gain+mae+region", "refit", "unknown")


def fact(row):
    # Source extraction has already re-evaluated the gate using unrounded observations.
    bad = row["failures"]
    notes = []
    if "gain" in bad:
        notes.append(f"平均改善 {row['gain']:.4f} 未超过半个标准差 {row['sd']/2:.4f}")
    if "mae" in bad:
        notes.append(f"MAE×100 增量 {row['mae100_increase']:.4f} 超过 1.5")
    for key, group in row["regions"].items():
        if "region_"+key in bad:
            notes.append(f"{key} 层组误差上升 {group['drift_pct']:.2f}%，七次中 {group['worse']} 次变差")
    if "refit" in bad:
        notes.append("重拟合检查失败")
    if not notes or len(notes) != len(bad):
        raise ValueError("Source reason without a witness")
    return f"父模型 {row['parent']} 加 {row['feature']}，拒绝依据为" + "，".join(notes) + "。"


def checked(row):
    return dict(row["lesson"], lessons="".join(fact(f) for f in row["failures"]))
