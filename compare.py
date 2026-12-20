"""Verify paired records, combine successful runs and render the supplementary analysis."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import json
from statistics import fmean

from report import write_report, _change, _policy


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.folders[0] / "plan.json")
    runs, rows = {}, []
    for folder in args.folders:
        summary = read(folder / "summary.json")
        for k in ("mode", "model", "database_sha256", "environment", "fixed_policy"):
            if summary[k] != plan[k]:
                raise ValueError(f"Cannot pool different protocols: {k}")
        for k in ("demo.py", "llm_meta.py", "model.py", "public_data.py", "report.py"):
            if summary["code"][k] != plan["code"][k]:
                raise ValueError(f"Different main program: {k}")
        for r in summary["runs"]:
            seed = r["seed"]
            if seed in runs:
                raise ValueError("Duplicate seed")
            base = folder / f"seed-{seed}"
            step = read(base / "first_step.json")
            split = read(base / "split.json")
            if (step["seed"] != seed or r["holdout_sha256"] != split["holdout_sha256"]
                    or split["shared_groups"] or split["acquired"]):
                raise ValueError("Membership or budget mismatch")
            for arm, trace in (("fixed", r["fixed_trace"]), ("adaptive", r["trace"])):
                if (trace[0]["action"] != step[arm + "_action"] or len(trace) != 3 or
                        trace[2]["policy"] != [trace[0]["action"], trace[1]["action"]]):
                    raise ValueError("Unexpected action log")
                for t, entry in enumerate(trace):
                    config = (base / arm / f"T0{t}.json").read_bytes()
                    if sha256(config).hexdigest() != entry["config_sha256"]:
                        raise ValueError("Changed Task configuration")
            if r["fixed_trace"][0]["oof"] != r["trace"][0]["oof"]:
                raise ValueError("Different initial predictions")
            r["first_step"] = step
            runs[seed] = r
    if set(runs) != set(plan["planned_seeds"]):
        raise ValueError("Missing or unexpected seed")
    plan["runs"] = [runs[i] for i in plan["planned_seeds"]]
    for r in plan["runs"]:
        s = r["first_step"]
        rows.append(dict(seed=r["seed"], T00=r["baseline"], fixed_T01=s["fixed"],
                         adaptive_T01=s["adaptive"], fixed_T02=r["fixed"], adaptive_T02=r["adaptive"],
                         fixed_policy="+".join(r["fixed_trace"][-1]["policy"]),
                         adaptive_policy="+".join(r["trace"][-1]["policy"]),
                         calls=r["calls"], main_seconds=r["seconds"], extra_seconds=s["seconds"]))
    means = {k: fmean(r[k] for r in rows) for k in ("T00", "fixed_T01", "adaptive_T01", "fixed_T02", "adaptive_T02")}
    plan["means"] = means
    dest = args.out
    dest.mkdir(exist_ok=False, parents=True)
    write(dest / "summary.json", plan)
    with (dest / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
        table.writerow(dict(seed="mean", **means))
    write_report(plan, dest / "report.html")
    page = (dest / "report.html").read_text(encoding="utf-8")
    body = "".join(
        f'<tr><th>{r["seed"]}</th><td>{r["fixed_T01"]:.2f}</td><td>{r["adaptive_T01"]:.2f}</td>'
        f'<td>{_change(r["adaptive_T01"], r["fixed_T01"])}</td>'
        f'<td>{_policy(r["adaptive_policy"].split("+"))}</td></tr>' for r in rows)
    a, b = means["fixed_T01"], means["adaptive_T01"]
    extra = sum(r["extra_seconds"] for r in rows)
    supplementary = f"""
    <section>
      <div class="headline"><h2>只允许一次修改，反馈策略表现如何？</h2><span>补充分析 · T01</span></div>
      <div class="scroll"><table><thead><tr><th>种子</th><th>预设 T01</th><th>反馈 T01</th>
      <th>反馈相对预设</th><th>反馈路径（第一步 → 第二步）</th></tr></thead>
      <tbody>{body}</tbody><tfoot><tr><th>均值</th><td>{a:.2f}</td><td>{b:.2f}</td>
      <td>{_change(b,a)}</td><td></td></tr></tfoot></table></div>
      <p class="note">观察首个划分的特征顺序后，补测已保存的第一步配置。上方主实验仍以修改两次后的结果为准。
      如果两组最终只差列顺序，树模型的随机特征抽样也可能造成小幅误差差异。</p>
    </section>
    <footer><p>主实验与补测均未新增标签。首轮相同的折外预测只计算一次。补测另用 {extra:.1f} 秒。</p>"""
    page = page.replace("<footer>", supplementary).replace("记录的实验耗时合计", "成功完成的主实验累计用时")
    page = page.replace("同一留出集上的三组结果", "修改两次后的留出误差").replace("逐次配对比较", "主实验的配对比较 · T02")
    (dest / "report.html").write_text(page, encoding="utf-8")
    print(means)


if __name__ == "__main__":
    main()
