"""Scientific report derived from executed steps, not guessed measurements."""
import html
import re


def quote(text):
    value = html.escape(" ".join(text.split()))
    return re.sub(r"([\\`*_{}\[\]()#+!|])", r"\\\1", value)


def _text(value):
    """Keep prompts and model output on one Markdown line, escaped as plain text."""
    value = " ".join(str(value).split())
    value = re.sub(r"([\\`*_{}\[\]()#+!|~$=:\-])", r"\\\1", value)
    return html.escape(value, quote=False)


def _python(source):
    # A code sample, including a multiline string, may itself contain fences.
    longest = max((len(run) for run in re.findall(r"`+", source)), default=0)
    fence = "`" * max(3, longest + 1)
    if not source.endswith("\n"):
        source += "\n"
    return fence + "python\n" + source + fence


def _autonomous(r):
    task, conclusion = r["task"], r["conclusion"]
    versions, steps = r["versions"], r["experiments"]
    base, selected = versions[0], versions[r["winner"]]
    metric, chosen = _text(task["metric"]), _text(selected["version"])
    outcome = f"采用生成的模型 {chosen}" if r["winner"] else f"保留基线 {chosen}"
    lines = [f"# {_text(task['name'])} · 自主编程研究报告", "",
             "## 研究问题与结论", "", f"用户问题　{_text(r['request'])}", "",
             _text(conclusion["summary"]), "",
             f"最终{outcome}。内部留出集上，基线的 {metric} 为 {conclusion['baseline']:.7g}，"
             f"交付版为 {conclusion['metric']:.7g}。留出结果不参与模型选择。", ""]
    if r.get("requirements"):
        statuses = {"done": "已核实", "partial": "部分完成", "unverified": "待核实", "failed": "未达成"}
        lines += ["## 需求验收", "", _text(r["completion"]), ""]
        for check in r["requirements"]:
            lines += [f"- **{statuses[check['status']]}**　{_text(check['text'])}",
                      f"  {_text(check['evidence'])}", ""]
        lines += ["## 工作流与实际产物", ""]
        for node in r["workflow"]:
            lines += [f"- **{_text(node['title'])}**　{_text(node['detail'])}",
                      f"  {_text(node['evidence'])}", ""]
    recipe = conclusion.get("recipe")
    if recipe:
        lines += ["### 建议验证的分层配方", "",
                  f"共评估 {recipe['count']} 个调整方案，另保留原配方供比较。"
                  "表中比例为输入掺杂量，预测效果还需实验确认。", "",
                  "| 层位 | 外半径 | Yb | Nd | Er |", "|---|---:|---:|---:|---:|"]
        for i, layer in enumerate(recipe["layers"], 1):
            rates = " | ".join(f"{100*layer[e]:g}%" for e in ("Yb", "Nd", "Er"))
            lines.append(f"| {i} | {layer['radius']:g} | {rates} |")
        lines += ["", "各方案的预测值和相对原配方的变化见 `candidates.csv`。", ""]
    for detail in conclusion["details"]:
        if detail and detail not in r["dataset"]:
            lines += [_text(detail), ""]

    lines += ["## 数据与方案", "", _text(r["dataset"]), ""]
    if r.get("profile"):
        lines += ["### 训练数据摘要", "", _text(r["profile"]), ""]
    if r["plan"]:
        lines += ["### 研究计划", ""]
        lines.extend(f"{i}. {_text(step)}" for i, step in enumerate(r["plan"], 1))
        lines.append("")

    lines += ["## 开发集版本比较", "",
              "所有版本使用相同的数据划分。按开发集指标选模，数值越低越好。"
              "差值为本版减去基线，负值代表改善。", "",
              f"| 版本 | 开发集 {metric} | 相对基线的差值 | 耗时 | 选择结果 |",
              "|---|---:|---:|---:|---|"]
    for i, version in enumerate(versions):
        score = version["score"]
        delta = f"{score - base['score']:+.6g}" if i else "—"
        kept = "采用" if i == r["winner"] else "未采用"
        lines.append(f"| {_text(version['version'])} | {score:.7g} | {delta} | "
                     f"{version['elapsed']:.3f} 秒 | {kept} |")
    lines.append("")
    if len(versions) == 1:
        lines += ["本次只有基线完成有效验证，无法给出候选模型相对基线的改进幅度。", ""]

    labels = {"repair": "局部修复", "baseline": "基线验证", "analysis": "数据诊断", "experiment": "建模验证", "decision": "下一步决定"}
    actions = {"STOP": "结束探索", "CHECK": "追加数据分析", "NEXT": "调整下轮实验"}
    lines += ["## 实验记录", ""]
    appendix = []
    for step in steps:
        index = _text(step["index"])
        kind = actions.get(step.get("action"), labels.get(step["kind"], "实验步骤"))
        actor = _text(step["actor"])
        failed = step["status"] == "error"
        status = "未通过" if failed else "完成"
        lines += [f"### 第 {index} 步 · {kind} · {actor} Agent", "",
                  f"{status}，耗时 {step['elapsed']:.3f} 秒。", ""]
        for field, caption in (("instruction", "输入指令"),
                               ("hypothesis", "决策" if step["kind"] == "decision" else "假设与目的"),
                               ("feedback", "未通过原因" if failed else "决策依据" if step["kind"] == "decision" else "反馈")):
            if field == "instruction" and step.get(field) == step.get("feedback"):
                continue
            if step.get(field):
                lines += [f"**{caption}**　{_text(step[field])}", ""]
        if not failed and step.get("score") is not None:
            lines += [f"{_text(step['version'])} 的开发集 {metric} 为 {step['score']:.7g}。", ""]
        for check in step.get("checks", []):
            lines += [f"- {_text(check)}", ""]
        if step.get("code"):
            filename = _text(step.get("file") or "Python")
            appendix += [f"### 第 {index} 步 · {filename}", ""]
            if step.get("sha256"):
                appendix += [f"SHA-256　{_text(step['sha256'])}", ""]
            appendix += [_python(step["code"]), ""]
    provenance = ("数据来自本次上传。训练、开发验证、内部留出彼此分离。"
                  if task["id"] == "TABLE" else "数据来自公开 D0，未使用官方隐藏测试。")
    lines += [f"**结束原因**　{_text(r['stop_reason'])}", "",
              "## 运行与复核", "",
              f"模型为 {_text(r['model'])}，共调用语言模型 {r['calls']} 次，总耗时 {r['elapsed']:.2f} 秒。"
              "本次预算允许最多 2 次数据诊断，最多 5 次建模提案，另有 2 次局部修复，"
              "其中最多 3 个不同的有效候选模型。", "",
              provenance + "逐条预测见 `predictions.csv`，"
              "执行步骤及版本结果可在 `index.html` 中离线复核。", ""]
    if appendix:
        lines += ["## 附录 · 模型生成的 Python", "",
                  "代码按实验顺序保留。实验设想由模型提出，具体实现请对照源码，效果以实际评分为准。", "", *appendix]
    return "\n".join(lines)


def markdown(r):
    if r.get("autonomous"):
        return _autonomous(r)
    task, c = r["task"], r["conclusion"]
    v0, v1 = r["versions"]
    before, after = v0["score"], v1["score"]
    score = task["metric"]
    trend = "降低" if after < before else "升高" if after > before else "不变"
    recipe = c.get("recipe")
    lines = [f"# {task['name']}研究报告", "", "## 问题与结论", "",
             quote(r["request"]), "", c["summary"], ""]
    if recipe:
        lines += [f"共筛选 {recipe['count']} 个候选。"
                  "表中为建议继续验证的分层配方，比例按百分数显示。", "",
                  "| 层位 | 外半径 | Yb | Nd | Er |", "|---|---:|---:|---:|---:|"]
        for i, layer in enumerate(recipe["layers"], 1):
            rates = " | ".join(f"{100*layer[e]:g}%" for e in ("Yb", "Nd", "Er"))
            lines.append(f"| {i} | {layer['radius']:g} | {rates} |")
        lines.append("")
    lines += ["## 数据与研究步骤", "", r["dataset"], ""]
    lines.extend(f"{i}. {step}" for i, step in enumerate(r["plan"], 1))
    lines += ["", "## 反馈与实际修改", "", r["reason"], "",
              "```diff", r["diff"].rstrip(), "```", "",
              f"| 加载版本 | 工具 | 开发 {score} | 训练与验证耗时 | 版本阶段模型调用 |",
              "|---|---|---:|---:|---:|"]
    for v in r["versions"]:
        lines.append(f"| {v['version']} | {v['tool']} | {v['score']:.6f} | "
                     f"{v['training_seconds']:.3f} 秒 | {v['calls']} |")
    direction = "低" if task["lower"] else "高"
    lines += ["", f"开发指标越{direction}越好。改动后指标{trend}，绝对变化 {abs(after-before):.6f}。"
              f"按开发反馈保留 v{r['winner']}，再检查内部留出表现。", "",
              f"第二轮诊断显示，{v1['feedback']}", "",
              "## 内部留出结果", "",
              f"{score} 的基准值为 {c['baseline']:.6f}，交付版为 {c['metric']:.6f}。", ""]
    lines.extend(t + "\n" for t in c["details"] if t != r["dataset"])
    intro = r["calls"] - sum(v["calls"] for v in r["versions"])
    lines += ["## 运行与复核", "",
              f"使用 {r['model']}。研究阶段共 {r['elapsed']:.2f} 秒，语言模型调用 {r['calls']} 次，"
              f"其中任务理解与规划 {intro} 次。每版允许执行一次已登记的训练工具，v1 包含 Meta 的配置选择。"
              "用同一开发划分选模。分析基于公开 D0 内部数据，未使用官方隐藏测试。", "",
              "配置版本、决策输入与输出、执行事件和逐条预测随报告导出，可在同一目录核对。"]
    return "\n".join(lines) + "\n"
