"""Run a registered task, apply a validated Meta edit, and export one private job."""
import argparse
import csv
import difflib
import json
from pathlib import Path
import time
import shutil
import sys
import zipfile

from product.engine import dump
from .registry import TASKS, route
from .decisions import Decisions, available

REVIEWS = {
    "hard": "按绝对误差找到偏差最大的样本，定位值得复核的案例",
    "typical": "找一个误差接近中位数的样本，展示有代表性的实际预测",
}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def lab_available():
    return bool(sys.platform == "linux" and shutil.which("bwrap") and available())


def console(result=None):
    data = dump(dict(autonomous=lab_available() if result is None else False,
                     registry=[t.spec for t in TASKS.values()],
                     qwen=available() if result is None else False, result=result))
    page = Path(__file__).with_name("console.html").read_text(encoding="utf-8")
    return page.replace("__BOOT__", data.replace("<", "\\u003c"))


def analyze(path, columns, method):
    # Read only exported results, after model selection. Never pass these to Meta.
    true, predicted = columns
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [(i, float(r[true]), float(r[predicted])) for i, r in enumerate(csv.DictReader(f), 1)]
    rows.sort(key=lambda row: abs(row[1]-row[2]))
    ix, y, pred = rows[-1 if method == "hard" else len(rows)//2]
    label = "偏差最大" if method == "hard" else "绝对误差接近中位数"
    return (f"预测表中第 {ix} 条记录{label}。标签为 {y:.4f}，预测为 {pred:.4f}，"
            f"绝对误差为 {abs(y-pred):.4f}。")


def review(task, state, result, choose):
    spec = task.spec
    propose = getattr(task.adapter, "proposals", None)
    keys = propose(state, result) if propose else spec["tools"]
    menu = {k: spec["tools"][k] for k in keys if k != "base"}
    if not menu:
        raise ValueError("没有可测试的修改方案。")
    evidence = (f"以「{spec['tools']['base'].rstrip('。')}」作为起点，开发集 "
                f"{spec['metric']} 为 {result['score']:.6f}，越{'低' if spec['lower'] else '高'}越好。"
                + result["feedback"])
    action = choose("Meta", evidence + "根据这份开发反馈，选择下一版 Task 要加载的工具配置。"
                    "优先针对诊断中出现的误差来源，保持数据划分和训练预算不变。", menu, next(iter(menu)))
    return action, evidence + "下一轮改用「" + menu[action].rstrip("。") + "」。"


def load_task(path, spec, params):
    config = json.loads(path.read_text(encoding="utf-8"))
    if (set(config) != {"task", "tool", "params", "budget"} or config["task"] != spec["id"]
            or config["params"] != params or config["budget"] != {"evaluations": 1}
            or config["tool"] not in spec["tools"]):
        raise ValueError("Task 版本未通过工具与预算校验。")
    return config["tool"]


def run(request, out, mode="autonomous", emit=lambda event: None, registry=TASKS, decision_factory=Decisions, upload=None):
    if not isinstance(request, str) or not 1 <= len(request.strip()) <= 600:
        raise ValueError("请用 1 到 600 个字符说明研究目标。")
    request = request.strip()
    if upload and mode != "autonomous":
        raise ValueError("仅自主编程模式支持上传。")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    events = []

    def elapsed():
        return round(time.monotonic() - start, 3)

    def log(actor, tool, title, detail):
        event = dict(actor=actor, tool=tool, title=title, detail=detail, elapsed=elapsed())
        events.append(event)
        with (out / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(dump(event) + "\n")
        emit(event)

    log("System", "registry", "匹配研究任务", request)
    if mode == "autonomous":
        from .autonomous import run_lab
        result = run_lab(request, out, registry, decision_factory, log, upload)
        result.update(elapsed=elapsed(), events=events)
        return deliver(out, result)
    if mode not in ("qwen", "rule"):
        raise ValueError("未知执行模式。")
    with decision_factory(request, mode) as choose:
        task = route(request, choose, registry)
        adapter, spec = task.adapter, task.spec
        params, objective = task.understand(request, choose)
        method = choose("Task", "根据用户要求选择交付前要执行的一项样本分析。"
                        "若关注误差或风险，优先检查最大偏差。", REVIEWS, "typical")
        plan = [f"载入 {spec['id']} 的公开开发数据，固定训练、验证与内部留出划分。",
                "运行基准工具，检查 " + spec["metric"] + " 及误差来源。",
                "由 Meta 选择工具配置，保存修改并交给下一版 Task 实际运行。",
                objective, REVIEWS[method] + "，导出预测文件与科研报告。"]
        write(out / "plan.json", dict(request=request, task=spec["id"], params=params, plan=plan))
        log("Task", "plan", "已拆解为 " + spec["name"], " ".join(plan))
        state = adapter.prepare(params)
        dataset = adapter.describe(state)
        log("Task", "prepare", "已载入公开开发数据", dataset)
        config = dict(task=spec["id"], tool="base", params=params, budget={"evaluations": 1})
        write(out / "task.v0.json", config)
        runs, versions = [], []
        for i in range(2):
            mark, calls_before = time.monotonic(), choose.calls
            path = out / f"task.v{i}.json"
            if i:
                log("Meta", "review", "分析第一轮开发反馈", runs[0]["feedback"])
                action, reason = review(task, state, runs[0], choose)
                previous = out / "task.v0.json"
                write(path, {**config, "tool": action})
                load_task(path, spec, params)
                diff = "".join(difflib.unified_diff(
                    previous.read_text(encoding="utf-8").splitlines(True),
                    path.read_text(encoding="utf-8").splitlines(True),
                    fromfile=previous.name, tofile=path.name))
                (out / "task.diff").write_text(diff, encoding="utf-8")
                log("Meta", "edit_tool", "已检查并保存 Task 修改", reason)
            # The runner receives only the version file, not the planner's choice.
            key = load_task(path, spec, params)
            log("Task", key, f"加载 {path.name} 并执行", spec["tools"][key])
            fitting = time.monotonic()
            trial = adapter.execute(state, key)
            seconds = round(time.monotonic()-fitting, 4)
            trial.update(tool=key, elapsed=seconds)
            runs.append(trial)
            version = dict(version=f"v{i}", tool=key, config=path.name,
                           score=float(trial["score"]), feedback=trial["feedback"],
                           elapsed=round(time.monotonic()-mark, 4), training_seconds=seconds,
                           calls=choose.calls-calls_before)
            versions.append(version)
            write(out / f"validation.v{i}.json", version)
            log("Task", "validate", f"v{i} 开发验证完成",
                f"{spec['metric']} 为 {trial['score']:.6f}。{trial['feedback']}")
        write(out / "decisions.json", choose.trace)
        calls, model = choose.calls, choose.model

    winner = int((runs[1]["score"] < runs[0]["score"]) if spec["lower"]
                 else (runs[1]["score"] > runs[0]["score"]))
    log("Task", "select", f"按开发验证保留 v{winner}", "现在用内部留出样本检查选定版本。")
    conclusion = adapter.finalize(state, runs, winner, out)
    log("Task", "export", "已生成任务产物", conclusion["summary"])
    diagnosis = analyze(out / "predictions.csv", task.columns, method)
    conclusion["details"].append(diagnosis)
    log("Task", method, "检查预测表", diagnosis)
    log("System", "report", "研究任务完成", "可下载研究报告、预测结果、两版配置与执行记录。")
    result = dict(request=request, task=spec, params=params, plan=plan, dataset=dataset, model=model,
                  versions=versions, reason=reason, diff=diff, winner=winner, elapsed=elapsed(),
                  calls=calls, conclusion=conclusion, events=events)
    return deliver(out, result)


def deliver(out, result):
    from .report import markdown
    result["report"] = markdown(result)
    (out / "report.md").write_text(result["report"], encoding="utf-8")
    result["files"] = sorted([p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()]
                             + ["result.json"])
    write(out / "result.json", result)
    (out / "index.html").write_text(console(result), encoding="utf-8")
    with zipfile.ZipFile(out.parent / (out.name + ".zip"), "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in result["files"] + ["index.html"]:
            bundle.write(out / file, file)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("--mode", choices=["autonomous", "qwen", "rule"], default="autonomous")
    parser.add_argument("--output", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--data", type=Path, help="CSV/XLSX")
    parser.add_argument("--target", default="")
    parser.add_argument("--group", default="")
    parser.add_argument("--kind", choices=["auto", "regression", "classification"], default="auto")
    args = parser.parse_args()
    uploaded = None
    if args.data:
        from .upload import read_table, MAX_BYTES
        with args.data.open("rb") as source:
            table = read_table(args.data.name, source.read(MAX_BYTES + 1))
        uploaded = dict(table=table, target=args.target, group=args.group, kind=args.kind)
    elif args.target or args.group or args.kind != "auto":
        parser.error("请用 --data 指定表格。")
    result = run(args.request, args.output, args.mode, lambda e: print(dump(e), flush=True), upload=uploaded)
    print(args.output / "index.html", result["elapsed"], "s")


if __name__ == "__main__":
    main()
