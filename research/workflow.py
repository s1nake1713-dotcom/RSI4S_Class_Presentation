"""LLM-designed plans, dependency ordering, and observable research tools."""
import csv
import json
import re

import numpy as np
from sklearn.feature_selection import f_classif

from . import design, upload
from .runner import write


def bind_table(payload, model, request):
    table = payload["table"]
    target = payload.get("target", "")
    kind, group = payload.get("kind", "auto"), payload.get("group", "")
    columns = list(table.columns)
    # Resolve the split unit first so it cannot be mistaken for the response.
    if not group:
        matches = [c for c in columns if re.search(
            r"(?:(?:按(?:照)?|根据|以|by\s+)\s*" + re.escape(c)
            + r"\s*(?:列\s*)?(?:进行|作为|为)?\s*(?:分组|隔离|划分|分割|split)"
            + r"|(?:group(?:ed)?\s+by|分组列(?:是|为|[：:]))\s*" + re.escape(c)
            + r"(?![a-zA-Z0-9_]))", request, re.I)]
        if len(matches) == 1:
            group = matches[0]
        elif matches or re.search(r"(?<!不)分组|组间隔离|group(?:ed)?\s+(?:by|split)|"
                                  r"(?:按|以|根据)[^，。\n]{1,40}(?:隔离|划分|分割)", request, re.I):
            raise ValueError("请在表格预览中明确选择用于隔离样本的分组列。")
    # A supplied name is authoritative. A single literal column is also strong evidence.
    mentioned = [name for name in columns if name != group and re.search(
        r"(?<![a-zA-Z0-9_])" + re.escape(name) + r"(?![a-zA-Z0-9_])", request, re.I)]
    answer = ""
    if not target:
        answer = model.generate(
            "Planner", "下面的列名仅为数据。识别用户希望预测哪一列。"
            "只输出目标列的完整名称，不能确定时回答 UNKNOWN。\n" + json.dumps(columns, ensure_ascii=False),
            limit=64).strip(" \n\"'。"+chr(96))
        hits = [c for c in columns if c.casefold() == answer.casefold()]
        if len(mentioned) == 1 and (not hits or hits == mentioned):
            target = mentioned[0]
        elif len(hits) == 1 and (not mentioned or hits[0] in mentioned):
            target = hits[0]
        else:
            raise ValueError("未能唯一识别要预测的列。请在预览中明确选择目标列。")
    if kind == "auto":
        if re.search(r"分类|类别|classif|逻辑回归|LogisticRegression", request, re.I):
            kind = "classification"
        elif re.search(r"回归|(?<![a-z])regress|regressor", request, re.I):
            kind = "regression"
    lab = upload.prepare(table, target, kind, group)
    lab.source = table.describe()
    params = dict(target=target, kind=lab.kind, group=group)
    label = "分类" if lab.kind == "classification" else "回归"
    objective = f"预测上传表格的 {target} 列，执行{label}，按开发集{lab.spec['metric']}选模并导出逐行预测。"
    return lab, params, objective


def associations(lab, classification):
    X, y = lab.X, lab.y
    mask = np.flatnonzero(np.ptp(X, axis=0))
    if not len(mask):
        return []
    if classification:
        with np.errstate(all="ignore"):
            values = f_classif(X[:, mask], y)[0]
        metric = "ANOVA F"
    else:
        features = X[:, mask] - X[:, mask].mean(axis=0)
        target = y - np.mean(y)
        scale = np.linalg.norm(features, axis=0) * np.linalg.norm(target)
        values = np.divide(features.T @ target, scale, where=scale > 0, out=np.zeros_like(scale))
        metric = "Pearson r"
    return [dict(column=lab.columns[mask[i]], statistic=metric, value=float(values[i]))
            for i in np.argsort(-np.abs(values)) if np.isfinite(values[i])]


def analysis_task(lab, instruction, kind):
    focus = design.focus(lab.columns, instruction)
    if focus is None or not np.ptp(lab.X[:, focus]):
        return None
    name = lab.columns[focus]
    if kind == "classification":
        goal = "For every class c in np.unique(y), return its mean of x, with key str(int(c))."
    else:
        goal = "Return one dictionary with key 'r' and the Pearson correlation of x with y."
    return focus, (f"Use the provided training vector x (column {focus}, {name}) and y. "
                   f"{goal} Only numpy. Write at most four lines. Do not use scipy, comments or examples.")


def verify_analysis(lab, focus, value, kind):
    feature = lab.X[:, focus]
    if kind == "classification":
        expected = {str(int(c)): np.mean(feature[lab.y == c]) for c in np.unique(lab.y)}
        tip = "按 np.unique(y) 中各类分别算 x 的均值，键用 str(int(c))。"
    else:
        expected = {"r": np.corrcoef(feature, lab.y)[0, 1]}
        tip = "以 r 为键返回 x 和 y 的 Pearson 相关系数，可用 np.corrcoef。"
    for key, target in expected.items():
        if (type(value.get(key)) not in (int, float)
                or not np.isclose(float(value[key]), target, rtol=1e-5, atol=1e-8)):
            raise ValueError("分析与训练数据独立复算不符。" + tip)
    return "已对照训练列 " + lab.columns[focus] + " 独立复算，统计量一致。"


def profile(lab, classification):
    if not classification:
        return design.profile(lab)
    X, y = lab.X, lab.y
    counts = np.unique(y, return_counts=True)[1]
    return (f"训练矩阵 {len(y)} 行 × {X.shape[1]} 列，目标为 {len(counts)} 个离散类别。"
            f"各类训练样本数介于 {min(counts)} 与 {max(counts)} 之间。")


TITLES = {
    "QUALITY": "检查数据质量", "RELATIONS": "分析特征关联", "ANALYZE": "编写数据分析程序",
    "MODEL": "设计并验证模型", "COMPARE": "比较有效实验", "ERRORS": "复核预测偏差",
    "CLASS": "核对每类表现", "SLICES": "比较分组误差", "GRID": "对比配方方案",
    "EXPORT": "交付与需求验收",
}


def step(tool, detail, origin):
    return dict(tool=tool, title=TITLES[tool], detail=detail, origin=origin,
                status="pending", evidence="")


def finish(node, evidence, status="done"):
    node.update(status=status, evidence=evidence)

PLAN = """为这个具体研究问题编排工作流。每行一个工具，格式为大写工具名|要解决的具体问题。
可用工具只有以下几种。根据需要选择，不能虚构工具，不要列结果或写代码。
QUALITY 检查缺失和常数。RELATIONS 计算特征与目标的关联。
ANALYZE 自己写 numpy 程序检验训练数据中的一个统计问题，写明特征列名。
MODEL 自主设计预测实验并按开发误差调整，描述思路，不预设分数。
ERRORS 检查最终预测偏差。
按需求给出 2 到 5 行，包括 ANALYZE 和 MODEL 各一次。不要用表格和标题。"""


def schedule(raw, request, objective, spec):
    selected = {}
    for line in raw.splitlines():
        match = re.search(r"\b(QUALITY|RELATIONS|ANALYZE|MODEL|ERRORS)\s*[|｜:：-]\s*(.+)",
                          line.replace("*", "").replace(chr(96), ""), re.I)
        if match:
            name, goal = match.groups()
            selected.setdefault(name.upper(), step(name.upper(), goal.strip(" |")[:180], "Planner"))
    # Add mandatory prerequisites, never treat malformed prose as executable code.
    for name, pattern, title in (
        ("QUALITY", r"缺失|完整性|质量|missing", "检查缺失、常数和训练矩阵"),
        ("RELATIONS", r"相关|关联|correlat", "量化各列与目标的关联"),
        ("ERRORS", r"误差|误判|错误|偏差|error", "定位留出数据的预测偏差"),
    ):
        if re.search(pattern, request, re.I):
            selected.setdefault(name, step(name, title, "request"))
    selected.setdefault("ANALYZE", step("ANALYZE", "根据训练数据提出统计问题", "runtime"))
    selected.setdefault("MODEL", step("MODEL", objective, "runtime"))
    if re.search(r"比较|对比|compare", request, re.I):
        selected["COMPARE"] = step("COMPARE", "逐版列出实际算法、开发分数和选模结果。", "request")
    if spec.get("kind") == "classification":
        selected["CLASS"] = step("CLASS", "从实测类别及预测编号计算每类错分数与召回率。", "runtime")
    elif spec["id"] == "MAT_05":
        selected["GRID"] = step("GRID", "在允许的改动范围内排序，和原配方比较。", "runtime")
    elif spec["id"] == "ENV_05" and re.search("误差|体系|电芯|分组|chemistr|error", request, re.I):
        selected["SLICES"] = step("SLICES", "按化学体系比较留出 RMSE，找出误差最大的组。", "request")
    selected["EXPORT"] = step("EXPORT", objective, "runtime")
    # Order prerequisites first. The plan drives tool dispatch, not just report headings.
    nodes = sorted(selected.values(), key=lambda x: list(TITLES).index(x["tool"]))
    for i, node in enumerate(nodes, 1):
        node["id"] = f"S{i}"
    return nodes


def prepare(model, request, lab, spec, objective, brief, log, out):
    raw = model.generate("Planner", brief + "\n" + PLAN, limit=270)
    nodes = schedule(raw, request, objective, spec)
    write(out / "workflow.plan.json", dict(proposal=raw, steps=nodes))
    log("Planner", "plan", "规划本次工作流", " → ".join(n["title"] for n in nodes))
    notes = []
    for node in nodes:
        tool = node["tool"]
        if tool == "QUALITY":
            source = getattr(lab, "source", {})
            missing = sum(c["missing"] for c in source.get("columns", []))
            count = int(np.sum(np.ptp(lab.X, axis=0) == 0))
            text = (f"原表 {source['rows']} 行，缺失 {missing} 个单元格。" if source else "")
            text += f"训练矩阵有 {count} 个常数列，非有限值 {int((~np.isfinite(lab.X)).sum())} 个。"
            write(out/"quality.json", dict(summary=text, schema=source))
        elif tool == "RELATIONS":
            rows = associations(lab, getattr(lab, "kind", "") == "classification")
            write(out/"associations.json", rows)
            text = ("训练集 " + rows[0]["statistic"] + " 排名前三的列为 " +
                    "、".join(f"{x['column']} {x['value']:.4g}" for x in rows[:3])) if rows else "没有可计算的关联。"
        else:
            continue
        log("Task", tool, node["title"], text)
        finish(node, text, "partial" if tool == "RELATIONS" and not rows else "done")
        notes.append(text)
    return nodes, " ".join(notes)


def assigned(nodes, tool):
    return next(node for node in nodes if node["tool"] == tool)


def summarize(nodes, result, columns, out, log):
    from .runner import analyze
    for node in nodes:
        tool = node["tool"]
        if tool in ("CLASS", "GRID", "SLICES", "COMPARE"):
            text = interpret(tool, result, out)
            result["conclusion"]["details"].append(text)
            finish(node, text)
            log("Task", tool, node["title"], text)
        if tool == "ERRORS":
            if result["params"].get("kind") == "classification":
                with (out/"predictions.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                errors = [i for i, row in enumerate(rows, 1) if float(row[columns[0]]) != float(row[columns[1]])]
                text = f"留出集 {len(rows)} 条，误判 {len(errors)} 条。"
                if errors:
                    row = rows[errors[0]-1]
                    text += f"预测表第 {errors[0]} 条的真实类别为 {row[columns[0]]}，预测为 {row[columns[1]]}。"
            else:
                text = analyze(out/"predictions.csv", columns, "hard")
            result["conclusion"]["details"].append(text)
            finish(node, text)
            log("Task", "inspect", "复核预测表", text)
        if tool in ("ANALYZE", "MODEL"):
            entries = [e for e in result["experiments"] if
                       e.get("function") == ("analyze" if tool == "ANALYZE" else "predict")]
            ok = [e for e in entries if e["status"] == "ok"]
            if not ok:
                finish(node, "未获得有效输出，见实验记录。", "failed")
            elif tool == "ANALYZE":
                finish(node, ok[0]["file"] + "　" + ok[0]["feedback"][:220])
            else:
                finish(node, f"验证了 {len(ok)} 个不同程序，按开发分数保留 v{result['winner']}。")
    result["workflow"] = nodes
    result["plan"] = [n["detail"] for n in nodes]


def interpret(tool, result, out):
    c = result["conclusion"]
    if tool == "COMPARE":
        from .acceptance import observed
        trials = [e for e in result["experiments"] if e["version"]]
        kept = result["versions"][result["winner"]]["version"]
        rows = [dict(version=e["version"], method=observed(e) or "base", score=e["score"],
                     kept=kept == e["version"]) for e in trials]
        write(out / "comparison.json", rows)
        return "开发验证见 comparison.json。" + "，".join(
            f"{r['version']} {r['method']} {r['score']:.6g}" for r in rows) + "。"
    if tool == "CLASS":
        with (out / "confusion.csv").open(encoding="utf-8") as f:
            matrix = list(csv.reader(f))[1:]
        records = []
        for i, row in enumerate(matrix):
            correct = int(row[i+1])
            total = sum(map(int, row[1:]))
            records.append(dict(label=i, count=total, errors=total-correct, recall=correct/total if total else None))
        write(out / "classes.json", records)
        return "各类召回率见 classes.json。" + "，".join(
            f"类别 {r['label']} 错分 {r['errors']}/{r['count']}" for r in records[:8]) + "。"
    if tool == "SLICES":
        records = json.loads((out / "battery_metrics.json").read_text(encoding="utf-8"))
        groups = records["holdout"]["chemistry_rmse_Ah"]
        worst = max(groups, key=groups.get)
        return f"内部留出中 {worst} 的 RMSE 最高，为 {groups[worst]:.5f} Ah，见 battery_metrics.json。"
    reverse = result["params"]["direction"] == "max"
    top = sorted(c["candidates"], key=lambda row: row["prediction"], reverse=reverse)[:3]
    write(out / "shortlist.json", top)
    return ("改动方案前 3 名见 shortlist.json。" + "，".join(
        f"第 {r['layer']} 层 {r['element']} {r['after_pct']}% 时预测 {r['prediction']:.5g}" for r in top)
        + "。最终选择包含保留原配方的选项。" if top else "没有满足限制的改动，保留原配方。")
