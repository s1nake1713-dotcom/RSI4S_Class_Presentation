"""Render MAT_05 results to a standalone Chinese report without network access."""
from html import escape
from math import isfinite
from pathlib import Path
from statistics import fmean


_FEATURES = {
    "loading": "元素总量",
    "overlap": "同层共掺",
    "interface": "邻层界面",
    "radial": "径向分布",
}
_ARMS = (("baseline", "T00 基线"), ("fixed", "预设顺序"), ("adaptive", "残差反馈"))


def _label(key):
    return escape(_FEATURES.get(key, str(key)))


def _policy(keys):
    return " → ".join(_label(k) for k in keys) or "基础特征"


def _score(value):
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError("MSE 应为非负有限数值")
    return number


def _change(value, reference):
    """Use the unrounded reference for relative changes, including in the mean row."""
    if value == reference:
        return '<span class="same">持平</span>'
    tone, verb = ("up", "升高") if value > reference else ("down", "降低")
    if reference == 0:
        delta = f"{value:.3g} 点"
    else:
        percent = abs(value - reference) / reference * 100
        delta = f"{percent:.2f}%" if percent >= 0.005 else "&lt;0.01%"
    return f'<span class="{tone}">{verb} {delta}</span>'


def _first_chart(run):
    limit = max(_score(run[key]) for key, _ in _ARMS) or 1
    parts = []
    for key, title in _ARMS:
        value = _score(run[key])
        width = value / limit * 100
        parts.append(f"""<div class="bar {key}">
          <span>{title}</span><div class="track" aria-hidden="true">
          <i style="width:{width:.4f}%"></i></div><b>{value:.2f}</b></div>""")
    return "".join(parts)


def _signals(step):
    signals = sorted(step["signals"].items(), key=lambda item: float(item[1]), reverse=True)
    rows = []
    for key, raw in signals:
        value = float(raw)
        if not 0 <= value <= 1:
            raise ValueError("相关系数的绝对值应在 0 到 1 之间")
        picked = key == step["action"]
        rows.append(f"""<div class="signal{' picked' if picked else ''}">
          <span>{_label(key)}</span><span class="track" aria-hidden="true">
          <i style="width:{100*value:.4f}%"></i></span><b>{value:.3f}</b></div>""")
    return "".join(rows)


def _trajectory(trace, final):
    cells = []
    previous = None
    for step in trace:
        value = _score(step["oof"])
        change = _change(value, previous) if previous is not None else "起点"
        action = step["action"]
        decision = f"下一轮加入{_label(action)}" if action else "冻结当前策略"
        evidence = _signals(step)
        if not evidence and not action:
            evidence = f'<div class="frozen">外层留出误差 <b>{final:.2f}</b></div>'
        cells.append(f"""<article>
          <div class="step"><b>T{int(step["round"]):02d}</b>
            <span>{_policy(step["policy"])}</span></div>
          <div class="metric">折外误差 <strong>{value:.2f}</strong>
            <small>{change}</small></div>
          <div class="evidence">{evidence}</div>
          <div class="decision"><b>{decision}</b><p>{escape(str(step["reason"]))}</p></div>
        </article>""")
        previous = value
    return "".join(cells)


def _row(label, scores):
    baseline, fixed, adaptive = scores
    return f"""<tr><th scope="row">{label}</th><td>{baseline:.2f}</td>
      <td>{fixed:.2f}</td><td class="focus">{adaptive:.2f}</td>
      <td>{_change(adaptive, fixed)}</td><td>{_change(adaptive, baseline)}</td></tr>"""


_CSS = """
:root{--ink:#142e42;--muted:#506779;--line:#d6e1e5;--paper:#fff;
 --accent:#006e63;--mint:#edf8f5;--warm:#ab402b;--navy:#193e59}
*{box-sizing:border-box}
body{margin:0;background:#eff3f5;color:var(--ink);font:16px/1.55 system-ui,
 "PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:24px auto;background:var(--paper);padding:0 4% 26px;
 box-shadow:0 4px 18px #2239490d;border-top:5px solid var(--accent)}
header{padding:26px 0 20px;border-bottom:1px solid var(--ink)}
.brand,.headline,.step,.metric,.meta{display:flex;align-items:center;gap:12px}
.brand,.headline,.meta{justify-content:space-between;flex-wrap:wrap}
.brand{font-size:13px;letter-spacing:.07em;font-weight:700;color:var(--accent)}
.mode{letter-spacing:0;color:var(--muted);font-weight:500}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3.5vw,39px);letter-spacing:.01em;line-height:1.28;
 margin:12px 0 9px}h2{font-size:21px;line-height:1.4}
p,small,.meta{font-size:14px;color:var(--muted)}.meta{gap:6px 18px}
.headline{margin-bottom:13px;gap:5px 12px}.headline span{font-size:14px;color:var(--muted)}
section{margin-top:25px}.overview{display:grid;grid-template-columns:1.75fr 1fr;
 gap:4%;align-items:stretch}
.chart{display:grid;gap:14px}.bar,.signal{display:grid;align-items:center;
 grid-template-columns:6em minmax(0,1fr) 5em;gap:13px}
.bar b,.signal b{text-align:right}.bar b{font-size:21px}
.track{display:block;background:#edf1f4;overflow:hidden;border-radius:2px;height:14px}
i{display:block;height:100%;background:#8a9fab}.fixed i{background:var(--navy)}
.adaptive,.picked,.down,.focus{color:var(--accent);font-weight:700}.up{color:var(--warm);
 font-weight:700}.adaptive i,.picked i{background:var(--accent)}
aside{background:#f4f8f9;border-left:3px solid var(--navy);padding:17px 20px;
 display:flex;flex-direction:column;justify-content:center}
aside strong{font-size:clamp(24px,2.7vw,33px);display:block;line-height:1.4;margin:3px 0 7px}
aside p+p{margin-top:3px}.same{color:var(--ink)}
.rounds{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
article{padding:15px 17px;border:1px solid var(--line);border-top:3px solid var(--navy);
 display:flex;flex-direction:column;min-width:0}
.step{font-size:14px;font-weight:600;gap:10px}.step b{font-weight:700;font-size:15px;
 color:var(--navy);letter-spacing:.04em}.metric{gap:8px;color:var(--muted);font-size:14px;
 margin:6px 0 8px;flex-wrap:wrap}.metric strong{font-size:23px;color:var(--ink)}
.metric small{margin-left:auto;font-size:13px}.signal{grid-template-columns:4.5em 1fr 3.2em;
 gap:8px;font-size:13px;line-height:1.65}.signal .track{height:6px}
.signal b{font-weight:500}.picked b{font-weight:700}.frozen{background:var(--mint);
 color:var(--accent);padding:12px;text-align:center;font-size:14px}.frozen b{font-size:21px;
 margin-left:6px}.evidence{margin:0 0 13px}.decision{margin-top:auto;border-top:1px solid
 var(--line);padding-top:10px;overflow-wrap:anywhere}.decision b{font-size:15px}
.decision p{margin-top:4px}.note{font-size:13px;margin-top:9px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:15px;
 white-space:nowrap;text-align:right}td,th{padding:9px 11px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}thead{background:#eef3f5;color:var(--muted)}
thead th{font-size:14px;font-weight:600}tfoot{background:#f4f8f9;font-weight:700}
tfoot th,tfoot td{border-top:1.5px solid var(--ink)}.focus{background:var(--mint)}
footer{border-top:1px solid var(--ink);margin-top:20px;padding-top:12px}
footer p{font-size:13px}footer p+p{margin-top:5px}
@media screen and (max-width:920px){
 main{margin:0}.rounds{grid-template-columns:1fr}.signal{max-width:430px}
 .overview{grid-template-columns:1fr;gap:18px}aside{padding:13px 18px}}
@media screen and (max-width:580px){
 body{font-size:15px}.brand{font-size:12px;gap:5px}header{padding:19px 0 14px}
 .bar{grid-template-columns:5em 1fr 4.4em;gap:7px}.bar b{font-size:18px}h2{font-size:19px}
 .track{height:10px}.chart{gap:9px}.headline{margin-bottom:10px}td,th{padding:8px}
 .scroll th:first-child{position:sticky;left:0;background:#f5f8f9}.rounds{gap:10px}}
@page{size:A4 portrait;margin:10mm}
@media print{
 body{background:#fff;font-size:12px;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 main{margin:0;padding:0;box-shadow:none}header{padding:12px 0}h1{font-size:25px;margin:6px 0}
 h2{font-size:16px}.brand,.meta,p,small,.headline span,footer p,.note,.step,.step b,
 .decision b,.metric,.metric small,.signal,.frozen,thead th,td,th{font-size:11px}
 section{margin-top:15px}.headline{margin-bottom:8px}.bar b,.metric strong,.frozen b{font-size:16px}
 .overview{gap:14px}.chart{gap:8px}aside{padding:10px}aside strong{font-size:20px}
 .rounds{gap:8px}article{padding:10px}.metric,.step{gap:5px}.scroll{overflow:visible}
 td,th{padding:5px 7px}footer{margin-top:13px;padding-top:9px}article,tr,aside{break-inside:avoid}}
"""


def write_report(summary: dict, path: Path):
    """Write a single self-contained HTML file using full-precision run scores."""
    runs = summary["runs"]
    if not runs:
        raise ValueError("至少需要一次完整的对照实验")
    mode = {"rule": "规则 Meta · 无大模型调用", "llm": "仅 Meta 调用大模型"}[summary["mode"]]
    first = runs[0]
    seed = escape(str(first["seed"]))
    scores = [tuple(_score(run[k]) for k, _ in _ARMS) for run in runs]
    means = tuple(fmean(column) for column in zip(*scores))
    improved = sum(a < f for _, f, a in scores)
    elapsed = sum(float(r["seconds"]) for r in runs)
    calls = sum(int(r["calls"]) for r in runs)
    rows = "".join(_row(escape(str(run["seed"])), values) for run, values in zip(runs, scores))
    fixed = _policy(summary["fixed_policy"])
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MAT_05 · 纳米颗粒发光强度预测</title><style>{_CSS}</style></head>
<body><main>
<header>
  <div class="brand">RSI4S &nbsp; / &nbsp; MAT_05<span class="mode">{mode}</span></div>
  <h1>残差反馈能改善纳米颗粒发光强度预测吗？</h1>
  <div class="meta"><span>每次划分使用 457 条训练样本和 100 条内部留出样本</span>
  <b>误差为 MSE × 1000，越低越好</b></div>
</header>
<section class="overview">
  <div>
    <div class="headline"><h2>同一留出集上的三组结果</h2><span>划分种子 {seed}</span></div>
    <div class="chart">{_first_chart(first)}</div>
    <p class="note">本次残差反馈相对预设顺序{_change(scores[0][2], scores[0][1])}，
    相对 T00 基线{_change(scores[0][2], scores[0][0])}。</p>
  </div>
  <aside>
    <p>全部划分的平均误差相对预设顺序</p>
    <strong>{_change(means[2], means[1])}</strong>
    <p>残差反馈 {means[2]:.2f}　预设顺序 {means[1]:.2f}</p>
    <p>{len(runs)} 次划分中有 {improved} 次反馈策略误差更低。</p>
  </aside>
</section>
<section>
  <div class="headline"><h2>Meta 如何选择下一组特征</h2>
  <span>划分种子 {seed} · 训练集三折交叉验证</span></div>
  <div class="rounds">{_trajectory(first["trace"], scores[0][2])}</div>
  <p class="note">折外误差与上一轮比较。每组的条形长度表示组内单个特征与折外残差的最大绝对
  Spearman 相关系数，范围为 0 至 1。绿色标出下一轮选用的特征组。相关性不能保证留出误差降低。</p>
</section>
<section>
  <div class="headline"><h2>逐次配对比较</h2><span>预设顺序为{fixed}</span></div>
  <div class="scroll" role="region" aria-label="各划分的内部留出误差" tabindex="0">
  <table><thead><tr><th scope="col">种子</th><th scope="col">T00 基线</th>
    <th scope="col">预设顺序</th><th scope="col">残差反馈</th>
    <th scope="col">反馈相对预设</th><th scope="col">反馈相对基线</th></tr></thead>
    <tbody>{rows}</tbody><tfoot>{_row("均值", means)}</tfoot></table>
  </div>
  <p class="note">各组在同一次划分中使用相同的训练集和留出集。均值行用各组未舍入的平均误差计算相对变化。</p>
</section>
<footer>
  <p>结果仅反映 D0 内部留出表现。不同划分可能共享样本，不能据此判断统计显著性或独立 IID / OOD 测试表现。</p>
  <p>记录的实验耗时合计 {elapsed:,.1f} 秒，大模型调用 {calls} 次。</p>
</footer>
</main></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
