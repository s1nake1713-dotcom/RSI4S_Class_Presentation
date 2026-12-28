"""A model-written research notebook with trusted evaluation and isolated tools."""
import difflib
import hashlib
import json
import math
import time

from . import design, lab_data, sandbox
from .registry import route
from .runner import analyze, write

MAX_EXPERIMENTS = 3
MAX_ATTEMPTS = 5
MAX_ANALYSES = 2


def fingerprint(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def saved_program(out, entry):
    code = (out / entry["file"]).read_text(encoding="utf-8")
    if fingerprint(code) != entry["sha256"]:
        raise ValueError("程序与实验记录不一致。")
    return code


def key(code):
    return "\n".join(s.strip() for s in code.splitlines() if s.strip() and not s.lstrip().startswith("#"))


class Notebook:
    def __init__(self, lab, spec, params, out, log, model):
        self.lab, self.spec, self.params = lab, spec, params
        self.out, self.log, self.model = out, log, model
        self.entries = []
        self.versions = []
        self.sources = set()
        self.predictions = {}
        self.last_call = model.calls
        self.tools = {"base": spec["tools"]["base"]}

    def entry(self, kind, instruction):
        return dict(index=len(self.entries)+1, actor="Meta" if kind == "decision" else "Task",
                    instruction=instruction, kind=kind, status="ok", version="", score=None,
                    hypothesis="", feedback="", file="", sha256="", code="", elapsed=0)

    def record(self, item, start):
        item["elapsed"] = round(time.monotonic() - start, 3)
        self.entries.append(item)
        write(self.out / "experiments.json", self.entries)
        write(self.out / "decisions.json", self.model.trace)

    def version(self, trial, item, start, seconds):
        name = f"v{len(self.versions)}"
        config = f"task.{name}.json"
        tool = item["file"] or "base"
        self.tools[tool] = item["hypothesis"]
        write(self.out / config, dict(task=self.spec["id"], tool=tool, params=self.params,
                                      instruction=item["instruction"], sha256=item["sha256"]))
        item.update(version=name, score=float(trial["score"]), feedback=trial["feedback"])
        version = dict(version=name, config=config, score=item["score"], feedback=item["feedback"],
                       elapsed=round(time.monotonic()-start, 4), training_seconds=round(seconds, 4),
                       calls=self.model.calls-self.last_call, tool=tool, sha256=item["sha256"])
        self.last_call = self.model.calls
        if "validation" in trial:
            version["validation"] = trial["validation"]
        self.versions.append(version)
        write(self.out / f"validation.{name}.json", version)
        self.log("Task", "validate", f"{name} 开发验证完成", self.evidence(item))

    def evidence(self, item):
        score = item["score"]
        value = f"{item['version']} {self.spec['metric']} = {score:.6f}。" if score is not None else ""
        return value + item["feedback"]

    def history(self):
        rows = []
        for item in self.entries:
            if item["kind"] != "decision":
                label = item["hypothesis"]
                if item["kind"] == "experiment":
                    label = " + ".join(design.methods(item["code"])) or item["file"]
                rows.append(f"#{item['index']} {label} " + self.evidence(item)[:520])
        best = self.versions[self.best()]
        rows.append(f"目前最优为 {best['version']}，开发分数 {best['score']:.6f}。")
        return "\n".join(rows)

    def best(self):
        select = min if self.spec["lower"] else max
        return select(range(len(self.versions)), key=lambda i: self.versions[i]["score"])

    def reference(self):
        start = time.monotonic()
        item = self.entry("baseline", "计算可复核的开发基准。")
        item["hypothesis"] = self.tools["base"]
        self.log("Task", "base", "建立比较基准", self.tools["base"])
        base = self.lab.baseline()
        self.version(base, item, start, time.monotonic()-start)
        self.record(item, start)
        return base

    def execute(self, info, instruction, analysis):
        start = time.monotonic()
        fn = "analyze" if analysis else "predict"
        item = self.entry("analysis" if analysis else "experiment", instruction)
        previous = next((e for e in reversed(self.entries) if e["code"] and e["kind"] == item["kind"]), None)
        history = self.history()
        if (previous and previous["status"] == "error" and "重复" not in previous["feedback"]
                and len(previous["code"]) < 850 and "完全相同" not in previous["feedback"]):
            history += "\n上一次的代码（请修改，不得原样重复）：\n" + previous["code"]
        used = [m for e in self.entries if e["kind"] == "experiment" for m in design.methods(e["code"])]
        if used and not analysis:
            instruction += " 已用过 " + "、".join(dict.fromkeys(used)) + "。请变更算法或实质修改参数，避免重复。"
        prompt = design.program_prompt(info, history, instruction, analysis)
        item["instruction"] = instruction
        if not analysis:
            requested = getattr(self.model, "request", "")
            specified = design.lookup(requested) if not used else ""
            reference = specified or design.lookup(instruction.split(" 已用过 ")[0])
            if reference:
                self.log("Task", "inspect_api", "核对当前环境的算法接口", reference)
                item["api"] = reference
                if specified:
                    prompt += "\n环境查询结果如下，调用时只传入签名中支持的参数。\n" + reference
                else:
                    # Listing every keyword leads small models to fill in unnecessary arguments.
                    available = [row for row in reference.splitlines() if not row.startswith("可用参数")]
                    prompt += ("\n环境查询结果如下。\n" + "\n".join(available) +
                               "\n尽量使用默认参数。只设置必要的 1 到 3 个参数。")
            if specified:
                prompt += "\n用户指定了首轮方法，优先满足以下原始要求。\n" + requested
        self.log("Task", "write", "正在编写分析程序" if analysis else "正在设计回归实验并写代码", instruction)
        signature = "analyze(X, y)" if analysis else "predict(X, y, Q)"
        prefix = chr(96)*3 + f"python\ndef {signature}:\n    import numpy as np\n"
        if analysis:
            focus = design.focus(self.lab.columns, instruction)
            if focus is not None:
                field = self.lab.columns[focus]
                prefix += f"    x = X[:, {focus}]  # {field}\n"
                prompt += f"\n已为你提取 x = X[:, {focus}]，即 {field}。请仅研究 x 和 y 的关系，用简短的 numpy 计算。"
        answer = self.model.generate("Task", prompt, limit=360 if analysis else 480, prefix=prefix)
        idea, code = design.unpack(answer, fn)
        if idea.startswith("运行生成的"):
            idea = instruction.split(" 已用过 ")[0]
        names = design.methods(code)
        if names and not analysis:
            idea = " + ".join(names) + " · " + idea
        item.update(hypothesis=idea, code=code)
        if code:
            path = self.out / f"{fn}_{item['index']:02}.py"
            path.write_text(code, encoding="utf-8")
            item.update(file=path.name, sha256=fingerprint(code))
            code = saved_program(self.out, item)
        try:
            if not code:
                raise ValueError(f"未输出完整 Python 代码块，请定义 {fn} 函数。")
            if key(code) in self.sources:
                raise ValueError("程序重复，未再次计分。请实现不同的特征、算法或参数。")
            self.sources.add(key(code))
            self.log("Task", fn, "在隔离环境运行 " + path.name, idea)
            mark = time.monotonic()
            if analysis:
                stats = sandbox.analyze(code, self.lab.X, self.lab.y)
                if not isinstance(stats, dict) or not stats:
                    raise ValueError("分析须返回非空统计字典。")
                item["feedback"] = json.dumps(stats, ensure_ascii=False, allow_nan=False)
                self.log("Task", fn, "训练数据分析完成", item["feedback"][:520])
            else:
                digest = hashlib.sha256()

                def predict(X, y, Q):
                    values = sandbox.predict(code, X, y, Q)
                    digest.update(values.tobytes())
                    return values

                trial = self.lab.evaluate(predict)
                prior = self.predictions.get(digest.hexdigest())
                if prior:
                    raise ValueError(f"逐条开发预测与 {prior} 完全相同。请更换算法或改动关键参数。")
                self.predictions[digest.hexdigest()] = f"v{len(self.versions)}"
                if not math.isfinite(trial["score"]):
                    raise ValueError("无效的验证分数。")
                self.version(trial, item, start, time.monotonic()-mark)
        except (sandbox.SandboxError, ValueError, ArithmeticError) as exc:
            item.update(status="error", feedback=str(exc)[:400])
            self.log("Task", fn, "本次程序未通过，记录原因", item["feedback"])
        self.record(item, start)
        return item

    def review(self, info, last, can_stop, can_check):
        start = time.monotonic()
        evidence = self.evidence(last)[:520]
        self.log("Meta", "review", "根据本次结果决定下一步", evidence)
        context = self.history()
        if last["score"] is not None:
            prev = self.versions[-2]
            delta = last["score"] - prev["score"]
            context += (f"\n最近的 {last['version']} 比 {prev['version']} 开发分数变化 {delta:+.6f}。"
                        f"最近运行的结果是 {last['score']:.6f}。")
        prompt = design.review_prompt(info, context, last["code"], can_stop, can_check)
        answer = self.model.generate("Meta", prompt, limit=165)
        action, instruction = design.action(answer, can_stop, can_check)
        request = getattr(self.model, "request", "")
        if (action == "NEXT" and not any(e["kind"] == "experiment" for e in self.entries)
                and design.lookup(request)):
            instruction = "首轮遵循用户指定的方法。" + request
        item = self.entry("decision", evidence)
        item.update(hypothesis=instruction, feedback=evidence, action=action)
        self.record(item, start)
        self.log("Meta", action, {"STOP": "结束探索", "NEXT": "调整下轮实验", "CHECK": "追加数据分析"}[action],
                 instruction)
        return action, instruction

    def explore(self, info, briefing, instruction):
        action = "CHECK"
        checks = attempts = 0
        while True:
            if action == "CHECK":
                checks += 1
            else:
                attempts += 1
            last = self.execute(info, instruction, action == "CHECK")
            valid = len(self.versions)-1
            if valid >= MAX_EXPERIMENTS:
                return f"已验证 {valid} 个生成的程序，达到本次实验预算。"
            if attempts >= MAX_ATTEMPTS:
                if not valid:
                    raise ValueError("生成的程序均未通过开发验证。请查看执行记录，未使用基线冒充生成结果。")
                return f"已尝试 {attempts} 次建模，其中 {valid} 次有效，停止重试。"
            action, instruction = self.review(briefing, last, valid >= 2, checks < MAX_ANALYSES)
            if action == "STOP":
                return instruction

    def finish(self, base, stop):
        winner = self.best()
        chosen = self.versions[winner]
        write(self.out / "selection.json", dict(selected=chosen, reason=stop))
        self.log("Task", "select", f"锁定 v{winner}，开始内部留出验证", stop)
        valid = [e for e in self.entries if e["version"]]
        fn = None
        if winner:
            code = saved_program(self.out, valid[winner])
            (self.out / "winner.py").write_text(code, encoding="utf-8")
            def fn(X, y, Q):
                return sandbox.predict(code, X, y, Q)
        conclusion = self.lab.finalize(base, chosen, fn, self.out)
        last = winner or len(valid)-1
        a, b = valid[last-1:last+1]
        diff = "".join(difflib.unified_diff(
            (a["code"] or "# " + a["hypothesis"] + "\n").splitlines(True),
            b["code"].splitlines(True), fromfile=a["file"] or "v0", tofile=b["file"]))
        (self.out/"task.diff").write_text(diff, encoding="utf-8")
        self.log("Task", "export", "已生成任务产物", conclusion["summary"])
        return dict(autonomous=True, task=dict(self.spec, tools=self.tools), versions=self.versions,
                    experiments=self.entries, winner=winner, conclusion=conclusion, diff=diff,
                    reason=b["instruction"], stop_reason=stop)


def run_lab(request, out, registry, decision_factory, log):
    with decision_factory(request, "qwen") as model:
        task = route(request, model, registry)
        params, objective = task.understand(request, model)
        spec = task.spec
        log("Task", "prepare", "载入 " + spec["name"], objective)
        lab = lab_data.prepare(spec["id"], params)
        summary = design.profile(lab)
        write(out / "features.json", dict(columns=lab.columns, description=lab.guidance, profile=summary))
        log("Task", "profile", "已检查训练数据", summary)
        book = Notebook(lab, spec, params, out, log, model)
        base = book.reference()
        info = design.context(lab, spec, objective, summary)
        first = model.generate("Task", design.diagnostic(info, book.history()), limit=110)
        instruction = " ".join(first.split())[:260]
        log("Task", "plan", "确定首个研究问题", instruction)
        plan = ["建立开发基准。", instruction, "编写程序，验证后根据反馈调整实验。",
                "按开发分数锁定版本，再检查内部留出表现。", objective]
        write(out / "plan.json", dict(request=request, task=spec["id"], params=params, plan=plan))
        brief = design.context(lab, spec, objective, summary, include_columns=False)
        stop = book.explore(info, brief, instruction)
        calls = model.calls
    result = book.finish(base, stop)
    diagnosis = analyze(out/"predictions.csv", task.columns, "hard")
    result["conclusion"]["details"].append(diagnosis)
    log("Task", "inspect", "复核最大偏差", diagnosis)
    log("System", "report", "研究任务完成", "可下载每次编写的代码、执行记录、预测结果和科研报告。")
    return dict(result, request=request, params=params, plan=plan, dataset=lab.description,
                model=model.model, calls=calls, profile=summary)
