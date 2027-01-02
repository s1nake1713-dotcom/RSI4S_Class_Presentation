"""Compact numerical evidence and a standalone viewer. No inputs, weights, raw prompts or predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from .season import read
from .season_seal import file_hash, inspect_arm, require


def export_round(r):
    keep = ("id", "mode", "title", "code", "hypothesis", "feedback", "reflection",
            "seconds", "elapsed", "score", "metrics", "error", "calls", "fraction",
            "pilot", "digest", "submitted", "repairs", "interrupted", "observed_score", "quality",
            "events", "verification", "reflection_check", "reflection_ok", "proposed_fraction",
            "retry_feedback", "thread_changes", "discovery", "lookups")
    row = {k: r[k] for k in keep if k in r}
    if row.get("lookups"):
        # The private trace has already been checked by season_queries. Redact
        # identifiers in model-authored queries before sharing the offline replay.
        items = []
        for request in row["lookups"]:
            item = dict(request)
            try:
                check_text(item["query"])
            except ValueError:
                item.update(query="[查询文字含疑似标识符，已隐藏]", redacted=True)
            items.append(item)
        row["lookups"] = items
    if not row["title"]:
        row["title"] = "未生成可执行方案"
    if row.get("mode") == "independent":
        row["feedback"] = "独立提案轮。提出新假设时没有载入历史得分。"
    return row


def check_text(text):
    forbidden = (r"/home/|/data[0-9]*/|/tmp/|/opt/|/usr/|/mnt/|(?<![A-Za-z0-9_])[A-Z]:[\\/]|/runtime/|"
                 r"BEGIN .*PRIVATE KEY|gh[pousr]_[A-Za-z0-9_]{20}|github_pat_|"
                 r"https?://[^ ]+@|ssh-rsa|\.ssh/|target_gene|/packages/|\b(?:\d{1,3}\.){3}\d{1,3}\b")
    if re.search(forbidden, text):
        raise ValueError("export requires manual review of paths or identifiers")


EXCLUSIONS = {
    "zero": "全零输出",
    "near_zero": "所有预测都接近零",
    "constant": "组间预测没有可分辨差异",
    "unverified": "重放结果无法核对原始预测摘要",
}


def apply_review(rows, audit):
    checks = {row["id"]: row for row in audit["checks"]}
    scored = [r for r in rows if r["score"] is not None]
    require(len(scored) == len(checks), "incomplete quality review")
    for r in scored:
        check = checks[r["id"]]
        require(r["digest"] == check["digest"], "wrong audited prediction")
        reason = check["reason"]
        if reason:
            r["raw_score"] = r["score"]
            r["score"] = None
            r["excluded"] = reason
            r["error"] = "事后排除 · " + EXCLUSIONS[reason] + "。原公榜分仅留作核验。"
    accepted = [r for r in scored if r["score"] is not None]
    require(audit["accepted"] == len(accepted), "quality total mismatch")
    return len(accepted)


def aggregate(root, task, choice, private):
    arms = {}
    for arm in ("agent", "search", "fixed"):
        budget, frozen, rows = inspect_arm(root / f"{task}_{arm}")
        info = {"budget": budget, "frozen": frozen}
        if arm == "agent":
            info["rounds"] = [export_round(r) for r in rows]
            info["repairs"] = sum(len(r["repairs"]) for r in rows)
            info["recoveries"] = sum(bool(r["repairs"]) and r["score"] is not None for r in rows)
            info["roles"] = dict(Counter(r.get("mode", "unknown") for r in rows))
            info["plan"] = read(root/f"{task}_agent"/"plan.json")["plan"]
        else:
            info["trials"] = [[r["id"], r["elapsed"], r["score"]] for r in rows]
            info["over_limit"] = [[r["id"], r["observed_score"]] for r in rows if "observed_score" in r]
        arms[arm] = info
    info = dict(arms=arms, choice=choice, private=private)
    if task == "V":
        audit = read(root/"quality.json")
        require(audit["seal_hash"] == file_hash(root/"choices.json"), "quality review for different seal")
        count = apply_review(arms["agent"]["rounds"], audit)
        if not audit["winner_unchanged"] or audit["sealed_review"].get("agent", {}).get("private", {}).get("reason"):
            raise ValueError("Sealed prediction did not pass review. Do not claim a replacement private score.")
        info["quality"] = audit
        prefix = [r for r in arms["search"]["trials"] if r[2] is not None][:count]
        # Never open a new test score for a post-hoc comparison.
        if (count and "search_matched" in choice["leaders"] and len(prefix) == count
                and max(prefix, key=lambda r:r[2])[0] ==
                choice["leaders"]["search_matched"]["id"] and
                choice["leaders"]["agent_matched"]["id"] == audit["winner"]):
            info["reviewed_prefix"] = count
    return info


def export(root):
    choices = read(root/"choices.json")
    final = read(root/"final.json")
    require(file_hash(root/"choices.json") == final["choices_sha256"], "seal changed")
    require(choices["sealed"] <= final["started"], "test labels used prematurely")
    result = dict(sealed=choices["sealed"], started=final["started"], finished=final["finished"],
                  seal_hash=final["choices_sha256"], audit=read(root/"audit.json"))
    for task in ("H", "V"):
        result[task] = aggregate(root, task, choices[task], final[task])
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    check_text(encoded)
    (root/"evidence.json.gz").write_bytes(gzip.compress(encoded.encode(), mtime=0))


def viewer(case):
    t = case["task"]
    v = t == "V"
    arms, priv = case["arms"], case["private"]
    winners = case["choice"]["leaders"]
    agent = arms["agent"]
    goal = agent["budget"].get("goal", {})
    def item(name):
        f = arms[name]["frozen"]
        return dict(public=winners[name]["public"], private=priv[name]["score"],
                    elapsed=f["wall_seconds"], count=f["valid"])
    if "agent" not in winners:
        return dict(id=t, goal=goal, name="虚拟细胞" if v else "HiggsML",
                    question="预算用尽，没有符合要求的提交",
                    description="保留失败记录。没有选出 Agent 方案，不使用基线代替。",
                    metric="本地综合分" if v else "AMS", elapsed=agent["frozen"]["wall_seconds"],
                    calls=agent["frozen"]["calls"], baseline=item("fixed"), grid=item("search"),
                    rounds=agent["rounds"], winner=None, test=None)
    selected = winners["agent"]
    ev = priv["agent"]
    ah, gh = priv["agent_matched"]["score"], priv["search_matched"]["score"]
    n = case["choice"]["matched_count"]
    base = priv["fixed"]["score"]
    search = priv["search"]["score"]
    def outcome(a, b):
        return "高于" if a > b else "低于" if a < b else "等于"
    prefix = f"各取前 {n} 份符合条件的提交。"
    if "reviewed_prefix" in case:
        n = case["reviewed_prefix"]
        prefix = f"按前 {n} 份复核通过的 Agent 提交和前 {n} 份常规调参提交比较。"
    reference = (prefix + f"测试集上 Agent 为 {ah:.6f}，"
                 f"常规调参为 {gh:.6f}。两组选优都只使用公榜分数。")
    finding = (f"按相同时间上限选出的 Agent 测试分数{outcome(ev['score'], base)}固定基线，"
               f"{outcome(ev['score'], search)}常规调参。")
    flag = ""
    if v:
        question = "预测未见的细胞组，综合分能反映真实差异吗？"
        desc = "从 150 个训练组推断 18,080 维匿名均值。50 组用于公榜反馈，100 组在封榜后查验。采用本地数值复赛协议。"
        if "feedback_policy" in case["choice"]:
            desc = "追加组 · 重复失败反馈与单线程修正。" + desc
        caution = ("本地综合分对每项负增益截零，需要同时看绝对误差和预测是否区分不同组。"
                   "解码和并列处理有简化，无官方名次。")
        metrics = {**ev["metrics"], "不同预测组数": ev["health"]["distinct_groups"]}
        excluded = agent["frozen"]["valid"] - case["quality"]["accepted"]
        if goal.get("max_mae") is not None:
            desc += (f"公榜 MAE 上限 {goal['max_mae']:.5g}。"
                     f"计分 {agent['frozen']['measured']} 份，达标 {agent['frozen']['valid']} 份，事后排除 {excluded} 份。")
            caution += " 零输出及缺少组间变化的方案在计分前拦截。超过公榜误差上限的方案保留记录，不能入选。"
            finding += " 测试 MAE " + ("符合" if ev["metrics"]["MAE"] <= goal["max_mae"] else "超出") + "所设上限。"
        else:
            desc += f"原计分 {agent['frozen']['valid']} 份，事后排除 {excluded} 份。"
            caution += " 回放按复核结果绘制。模型当时仍可看到被排除轮次的原分。"
        sources = [dict(name="Arc 数据", url="https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md"),
                   dict(name="官方指标", url="https://arcinstitute.org/news/behind-the-data-virtual-cell-challenge")]
        if selected["public_health"]["nonzero"] == 0 or ev["health"]["nonzero"] == 0:
            flag = "全零预测 · 仅供诊断"
            finding += (" 入选程序产生全零预测，不能区分组别。该结果不能作为科学预测能力提高的证据。")
        elif ev["health"]["distinct_groups"] == 1:
            flag = "单一预测 · 仅供诊断"
            finding += " 所有组的预测完全相同。"
        finding += f" 测试 MAE 为 {metrics['MAE']:.5f}，常规调参为 {priv['search']['metrics']['MAE']:.5f}，固定基线为 {priv['fixed']['metrics']['MAE']:.5f}。"
    else:
        question = "在 55 万个未知事件中，怎样筛出稀有信号？"
        desc = "用 25 万条记录训练，每轮仅反馈 10 万条公榜事件的加权显著性。封榜后检查其余 45 万条记录。"
        metrics = {"入选比例": f"{selected['fraction']:.2%}", "提交行数": 550000}
        finding += f" Agent 选取前 {selected['fraction']:.2%} 的事件，调参对照选取前 {winners['search']['fraction']:.2%}。"
        if agent["budget"].get("calibrate"):
            desc += " 入选比例由训练集小试校准，每轮最多提交一次。"
        caution = ("采用原始划分和权重离线复算，未参加线上比赛。"
                   "时间上限一致，Agent 另用语言模型推理，实际计算量与提交次数不同。")
        sources = [dict(name="CERN 数据",url="https://opendata.cern.ch/record/atlas-328"),
                   dict(name="主办方赛后论文",url="https://proceedings.mlr.press/v42/cowa14.pdf#page=20")]
    if agent["budget"].get("discover"):
        desc = "自主检索 · " + desc
    rows = []
    for r in agent["rounds"]:
        entry = dict(r)
        if (not v and "custom loss" in r["hypothesis"].lower() and
                "XGBClassifier(random_state=42)" in r["code"] and
                "model.fit(X, y)" in r["code"] and "objective" not in r["code"]):
            entry["annotation"] = "核验提示　实际调用只传入了随机种子，代码没有实现假设中的自定义损失。"
        if v and r["id"] == selected["id"]:
            entry["annotation"] = "核验结果　公榜中有 %d 组不同的预测。请同时检查平均误差和区分表现。" % selected["public_health"]["distinct_groups"]
        entry["metrics"] = {**r["metrics"], **{"pilot_"+k:v for k,v in r["pilot"].items()}}
        if r.get("thread_changes"):
            note = "单线程限制已执行，模型提交的并行参数已调整为 1。"
            entry["annotation"] = (entry.get("annotation", "") + " " + note).strip()
        rows.append(entry)
    return dict(id=t, goal=goal, name="虚拟细胞 · VCC 2025" if v else "粒子物理 · HiggsML 2014",
                question=question, description=desc, metric="本地综合分" if v else "AMS",
                elapsed=agent["frozen"]["wall_seconds"], calls=agent["frozen"]["calls"],
                baseline=item("fixed"), grid=item("search"), rounds=rows,
                winner=selected["id"], test=ev["score"], privateMetrics=metrics, flag=flag,
                finding=finding, limitations=caution, reference=reference, sources=sources)


def render(evidence, destination):
    record = json.loads(gzip.decompress(evidence.read_bytes()))
    payload = dict(cases=[viewer(dict(record[t], task=t)) for t in ("V","H")])
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("season_view.html").read_text(encoding="utf-8")
    require(template.count("__PAYLOAD__") == 1, "bad template")
    destination.write_text(template.replace("__PAYLOAD__", data.replace("<", "\\u003c")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--render-only", action="store_true")
    opt = cli.parse_args()
    if not opt.render_only:
        export(opt.root)
    render(opt.root/"evidence.json.gz", opt.root/"index.html")
