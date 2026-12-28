"""Scientific report derived from executed steps, not guessed measurements."""
import html
import re


def quote(text):
    value = html.escape(" ".join(text.split()))
    return re.sub(r"([\\`*_{}\[\]()#+!|])", r"\\\1", value)


def markdown(r):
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
