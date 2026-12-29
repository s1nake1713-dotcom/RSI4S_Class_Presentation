"""Check requested outputs against run artifacts and observed calls, not just prose."""
import csv
import json
import re

from . import design
from .runner import write
from .workflow import assigned, finish


def estimators(calls):
    return list(dict.fromkeys(c["name"] for c in calls
                              if c["name"] != "Pipeline" and c["method"] in ("predict", "predict_proba", "decision_function")))


def requested_count(request):
    match = re.search(r"(\d+|[一两二三四五六七八九十])\s*(?:个|种|套)?(?:不同的?)?(?:预测|回归|分类|机器学习)?"
                      r"(?:模型|分类器|回归器|算法|方法)", request)
    if match:
        number = match[1].replace("两", "二")
        return int(number) if number.isdigit() else "零一二三四五六七八九十".index(number)
    return 2 if re.search(r"(?:比较|对比|比较不同|对比不同)(?:算法|模型|分类器|回归器)", request) else 0


def methods(text):
    index = design.api_index()
    return list(dict.fromkeys(w for w in re.findall(r"\b[A-Z]\w+\b", text, re.ASCII)
                              if w in index or w.endswith(("Classifier", "Regressor"))))


def requirements_for_method(request):
    names = methods(request)
    for name in names:
        if name == "StandardScaler":
            yield name, lambda c: c["name"] == "StandardScaler" and "transform" in c["method"]
            continue
        yield name, lambda c, name=name: c["name"] == name and c["method"] in (
            "fit", "predict", "transform", "fit_transform", "predict_proba", "partial_fit")
    if re.search("标准化|standardiz", request, re.I) and "StandardScaler" not in names:
        yield "特征标准化", lambda c: c["name"] == "StandardScaler" and "transform" in c["method"]
    if re.search("距离加权|按距离|distance.weight|weights\\s*=\\s*['\"]?distance", request, re.I):
        yield "按距离加权", lambda c: (c["method"] in ("fit", "predict") and
                                     c.get("params", {}).get("weights") == "distance")
    if re.search("样本权重|样本加权|sample_weight", request, re.I):
        yield "拟合时传入样本权重", lambda c: c.get("sample_weight") and "fit" in c["method"]


def missing_first(request, calls):
    if re.search(r"不用|不使用|禁止|不要|比较|对比|分别|之后再用", request):
        return []
    return [title for title, test in requirements_for_method(request) if not any(test(c) for c in calls)]


def observed(e):
    return "、".join(estimators(e.get("calls", []))) or e["file"]


def verify(result, out):
    req, spec, params, conclusion = (result[k] for k in ("request", "task", "params", "conclusion"))
    items, nodes = [], result["workflow"]
    active = [e for e in result["experiments"] if e.get("version") and e["version"] != "v0"]
    selected = result["versions"][result["winner"]]

    def add(text, success, evidence, missing="unverified"):
        items.append(dict(text=text, status="done" if success else missing, evidence=evidence))

    def exists(name):
        path = out / name
        return path.is_file() and path.stat().st_size > 0

    with (out/"predictions.csv").open(encoding="utf-8-sig") as f:
        count = sum(1 for row in csv.DictReader(f))
    label = params.get("target", spec["name"])
    add("预测 " + label, count > 0, f"{selected['version']} 输出 {count} 条内部留出预测，见 predictions.csv。"
        f"{spec['metric']} 为 {conclusion['metric']:.6g}。", "failed")
    metrics = conclusion.get("metrics", {})
    if spec["id"] == "MAT_05":
        recipe, changes = conclusion["recipe"], conclusion["candidates"]
        outer = len(recipe["layers"])
        layer = {"outer": outer, "core": 1}.get(params["layer"])
        feasible = all((not layer or row["layer"] == layer) and
                       (params["element"] == "any" or row["element"] == params["element"]) and
                       abs(row["before_pct"] - row["after_pct"]) <= params["limit"] for row in changes)
        improve = (recipe["after"] - recipe["before"]) * (1 if params["direction"] == "max" else -1)
        add("按指定波段、层位、元素和幅度筛选配方",
            feasible and exists("candidates.csv") and exists("recipe.json") and bool(changes),
            f"波段 {params['band'][0]}–{params['band'][1]}。检验了 {len(changes)} 个改动，"
            f"幅度上限 {params['limit']} 个百分点。见 candidates.csv 和 recipe.json。", "failed")
        add("改善目标波段的模型预测值", improve > 0,
            f"{recipe['before']:.5g} → {recipe['after']:.5g}。建议配方仍需实测。", "failed")
    if spec["id"] == "ENV_05" and re.search(r"体系|分组|化学|电芯|chemistr", req, re.I):
        records = json.loads((out/"battery_metrics.json").read_text(encoding="utf-8"))
        by_chem = records["holdout"]["chemistry_rmse_Ah"]
        add("比较新电芯各化学体系的误差", len(by_chem) >= 2 and exists("membership.csv"),
            "留出 RMSE（Ah）为 " + "、".join(f"{k} {v:.5f}" for k, v in by_chem.items()) +
            "。见 battery_metrics.json。", "failed")
    if params.get("group"):
        units = {}
        if exists("membership.csv"):
            with (out/"membership.csv").open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    units.setdefault(row.get("unit", ""), set()).add(row["role"])
        valid = ("" not in units and all(len(v) == 1 for v in units.values())
                 and set().union(*units.values()) == {"train", "validation", "holdout"})
        add("按指定列隔离样本", valid,
            f"按 {params['group']} 划分 {len(units)} 组，见 membership.csv 中的 unit 与 role。"
            + ("每组仅属于一个集合。" if valid else "未通过分组隔离检查。"), "failed")
    if requested_count(req):
        models = set(m for e in active for m in estimators(e.get("calls", [])))
        add(f"比较至少 {requested_count(req)} 种不同的模型", min(len(models), len(active)) >= requested_count(req),
            "有效版本在预检中使用 " + "，".join(e["version"] + " " + observed(e) for e in active)
            + "。仅改变同一模型参数不增加种类。", "partial")
    for title, test in requirements_for_method(req):
        scope = active[:1] if re.search("首轮|首先|先做|先用", req) else active
        found = [(e, c) for e in scope for c in e.get("calls", []) if test(c)]
        negative = re.search(r"(?:不要|不使用|禁止|不用)\s*" + re.escape(title), req)
        evidence = "没有在有效程序的小样本试跑中观察到对应调用。"
        if found:
            e, call = found[0]
            evidence = (f"{e['file']} 的隔离试跑观察到 {call['name']}.{call['method']}，"
                        f"同一程序已完成 {e['version']} 验证。")
        add(("排除 " if negative else "使用 ") + title, bool(found) and not negative, evidence,
            "failed" if negative and found else "unverified")
    for pattern, metric, name in ((r"准确率|accuracy", "accuracy", "准确率"),
                                  (r"F[ -]?1", "macro_f1", "宏平均 F1"),
                                  (r"RMSE|均方根", "rmse", "RMSE"),
                                  (r"(?<![a-z0-9_])MAE(?![a-z0-9_])|绝对误差", "mae", "MAE"),
                                  (r"R²|R\^?2|决定系数", "r2", "R²")):
        if re.search(pattern, req, re.I):
            value = metrics.get(metric)
            if value is None and re.search(pattern, spec["metric"], re.I):
                value = conclusion["metric"]
            add("报告 " + name, value is not None,
                "没有相应的可复算指标。" if value is None else f"内部留出 {name} 为 {value:.6g}。")
            target = re.search(r"(?:" + pattern + r")\s*(?:达到|不低于|至少|>=|≥|高于|超过|>|不超过|低于|小于|<=|≤|<)"
                               r"\s*(\d+(?:\.\d+)?)\s*(%)?", req, re.I)
            if target and value is not None:
                cutoff = float(target[1]) / (100 if target[2] else 1)
                lower = bool(re.search("不超过|低于|小于|<|≤", target[0])) and "不低于" not in target[0]
                strict = bool(re.search(r"高于|(?<!不)超过|(?<!不)低于|小于|[<>](?!=)", target[0]))
                margin = (cutoff-value) if lower else (value-cutoff)
                add(target[0], margin > 0 if strict else margin >= 0, f"实测 {value:.6g}。", "failed")
    for pattern, name, filename in (
        ("混淆矩阵|confusion", "生成混淆矩阵", "confusion.csv"),
        ("相关|关联|correlat", "计算与目标的关联", "associations.json"),
        ("缺失|数据质量|missing", "检查数据质量", "quality.json"),
        ("逐条|逐行|预测表", "导出逐条结果", "predictions.csv"),
    ):
        if re.search(pattern, req, re.I):
            add(name, exists(filename), f"见 {filename}。" if exists(filename) else "没有生成该文件。")
    if re.search("误判|错分|最大偏差|最大误差", req):
        node = next((n for n in nodes if n["tool"] == "ERRORS"), None)
        add("分析预测偏差", bool(node and node["status"] == "done"),
            node["evidence"] if node else "没有记录对应分析。")
    known = (r"预测|提高|降低|波段|层|百分点|掺|发光|容量|电芯|分类|回归|判断|估计|标准化|距离加权|"
             r"样本权重|准确率|分组|体系|误差|误判|比较|对比|调整|配方|混淆矩阵|[Ff]1|[Aa]ccuracy|"
             r"MAE|RMSE|R²|R\^?2|相关|关联|缺失|质量|报告|代码|逐条|导出|\.csv")
    for clause in filter(None, re.split(r"[。？！；，、,\n]+", req)):
        if (re.search("绘图|画图|可视化|热力图|曲线图|图表|柱状|散点|因果|重要性|置信|显著|原因|"
                      "显微|寿命|聚类|外部数据|特征选择|解释|显卡|部署|论文|PDF|SHAP|ROC|AUC|"
                      r"\d+\s*折|交叉验证|召回|精确率|[Pp]recision|[Rr]ecall|[Pp]lot", clause)
                or not (re.search(known, clause, re.I) or methods(clause))):
            add(clause.strip()[:240], False, "未找到足以单独证实该要求的证据，请复核。")
    for node in nodes:
        if node["status"] in ("failed", "partial"):
            add(node["title"], False, node["evidence"], node["status"])
    passed = sum(i["status"] == "done" for i in items)
    result.update(requirements=items, completion=f"已核实 {passed}/{len(items)} 项" +
                  ("。请查看证据和预测结果。" if passed == len(items) else "。其余要求未完全验证，详见下表。"))
    finish(assigned(nodes, "EXPORT"), result["completion"], "done" if passed == len(items) else "partial")
    write(out/"workflow.json", nodes)
    write(out/"acceptance.json", dict(request=req, checks=items, completion=result["completion"]))
