"""Four isolated, fresh online paths with the same mandatory untried control."""
from experiments.feedback.action import ASK_PLAN, ASK_TASK
from experiments.feedback.revision import consistent, without_op, STRUCTURE, AGAIN
from experiments.feedback.design import (Graph as Base, FIRST, REVIEW, VERDICTS, DIRECTIONS, assess,
                                         layout, presented, starter, menu, ranked, require, NAMES)
from experiments.memory.band import BAND, OLD
from .facts import ARMS, REASONS, checked

NOTE = """archive 是同一训练集上旧波段的失败经验，不能当作新波段的结论。
候选名单已经过程序筛选，只能从本次给出的名单中提案。请依据当前证据判断，名单中的选项即使曾经失败也可以选择。
"""
RECALL = """制订新计划时，请同时核对旧实验的拒绝原因。old_tests 按序列出旧波段被拒的实验。
按序填写 reason_1 等字段，只写有证据的原因。gain 表示改善未超过半个标准差，mae 表示 MAE×100 增量超过 1.5，
region 表示子组显著退化，refit 表示重拟合检查失败。单纯 MAE 上升不代表超限。
有多项原因按 gain、mae、region 的顺序用 + 连接。证据不足填 unknown。不要用当前波段数字推断旧结论。
"""


class PathGraph(Base):
    def __init__(self, seed, panel, ask, failures, permit):
        super().__init__(seed, panel, ask)
        self.old = {(r["parent"], r["model"]) for r in failures}
        self.permit = permit

    def options(self, stage, parent, seen):
        available = menu(parent, seen)
        full = layout(self.seed, stage, "S", parent, available)
        novel = [k for k in available if (parent, k) not in self.old]
        require(len(novel) >= 2, "Cannot match two fresh candidates")
        signals = self.get(parent)["signals"]
        anchor = ranked(parent, novel, signals)[0]
        legal = available if self.permit else novel
        rows = [r for r in full if r["model"] in legal]
        fixed, = presented([r for r in rows if r["model"] == anchor], signals)
        rest = [r for r in rows if r["model"] != anchor]
        choices = {r["name"]:r["model"] for r in rest}
        proposal = dict(stage=stage, parent=parent, available=legal, full_rows=full, rows=rows, anchor=anchor)
        return proposal, fixed, presented(rest, signals), choices

    def submit(self, pid, proposal, explorer, calls):
        pair = sorted([proposal["anchor"], explorer], key=NAMES.index)
        self.proposals[pid] = dict(**proposal, explorer=explorer, pair=pair, calls=calls)
        return self.proposals[pid]

    def experiment(self):
        require(self.get("base")["fit"]["pass"], "Bad initial fit")
        plan = self.initial()
        setup, fixed, options, choices = self.options("T01", "base", {"base"})
        data = dict(parent="base", mse=self.get("base")["mse"], anchor=fixed,
                    menu=options, instruction=plan)
        result = self.ask("forecast", "T01", FIRST, data, starter.tool(
            "propose_other", "预先登记预测并选择探索实验", explore="从 menu 原样复制英文 name",
            forecast=list(DIRECTIONS), hypothesis="预测的依据"))
        p = self.submit("forecast", setup, choices[result["explore"]], ["baseline", "plan", "forecast"])
        first = assess(self, "M01", "base", p["pair"])
        node = self.nodes[first]
        parent = node["choices"]["R"]
        claim = dict(model=p["explorer"], forecast=result["forecast"])
        history = dict(**node["feedback"], claim=claim)
        raw = dict(**history, retained=parent)
        draft = self.ask("draft", "M01", REVIEW, raw, starter.tool(
            "review_prediction", "核对预测，修订下一轮指令", verdict=list(VERDICTS),
            reason="用数值解释预测和验收", next_instruction="下一轮的具体检验方向"))
        model = self.get(p["explorer"])
        base = self.get("base")["mse"]
        observed = "下降" if model["mse"] < base else "不降"
        card = dict(observed=observed, validation_mse=model["mse"], reference_mse=base,
                    accepted=not node["checks"][p["explorer"]]["failures"])
        current = self.get(parent)
        setup, fixed, options, choices = self.options("T02", parent, {"base", *p["pair"]})
        data = dict(**raw, draft=without_op(draft), measurement=card, fixed=fixed, options=options)
        prompt = AGAIN + REVIEW.replace("{inputs}", STRUCTURE + ASK_PLAN + "{inputs}")
        review = self.ask("suggest", "M01", prompt, data, starter.tool(
            "plan_experiment", "复核并提出一个可执行的备选方向", forecast=list(DIRECTIONS),
            observed=list(DIRECTIONS), verdict=list(VERDICTS), reason="用数值解释预测和验收",
            focus=list(choices), next_instruction="简述实验依据"))
        require(review["focus"] in choices, "Unavailable plan")
        verified = consistent(claim["forecast"], observed, review)
        if verified:
            history["verdict"] = review["verdict"]
        task = dict(parent=parent, mse=current["mse"], anchor=fixed, menu=options,
                    previous=history, suggestion=review["focus"])
        answer = self.ask("second", "T02", ASK_TASK, task, starter.tool(
            "propose_other", "提交探索实验", explore="从 menu 中原样复制一个英文 name",
            hypothesis="依据和预期"))
        explorer = choices[answer["explore"]]
        pair = self.submit("second", setup, explorer, ["second"])["pair"]
        require(len({"base", *p["pair"], *pair}) == 5, "Repeated candidate")
        final = self.evaluate("F", parent, pair)
        end = self.nodes[final]
        return dict(history=["base", parent, end["choices"]["M"]], steps=[first, final],
                    proposal_ids=["forecast", "second"], logical_fits=110,
                    calls=[*p["calls"], "draft", "suggest", "second", end["calls"]["M"]],
                    verified=verified, suggestion=review["focus"])


class Graph:
    def __init__(self, seed, panel, ask, archive):
        self.seed, self.panel, self.ask = seed, panel, ask
        self.archive = archive[seed]
        self.nodes = {}

    def path(self, arm, memory):
        tests = [dict(parent=f["parent"], feature=f["feature"]) for f in self.archive["failures"]]

        def ask(label, stage, prompt, data, api):
            prompt = prompt.replace(OLD, BAND).replace("用相同三折", "用相同七次分层三折")
            require(BAND in prompt and OLD not in prompt, "Wrong task")
            if stage == "M00":
                prompt = prompt.replace("{inputs}", RECALL+"{inputs}")
                data = dict(data, old_tests=tests)
                causes = {f"reason_{i+1}":list(REASONS) for i in range(len(tests))}
                original = {k:v["description"] for k,v in api["input_schema"]["properties"].items()}
                api = starter.tool(api["name"], api["description"], **causes, **original)
            if stage in ("M00", "T01", "T02") or api["name"] == "plan_experiment":
                prompt = prompt.replace("{inputs}", NOTE+"{inputs}")
                data = dict(data, archive=dict(source_band=OLD, summary=without_op(memory)))
            return self.ask(arm+"-"+label, stage, prompt, data, api)

        worker = PathGraph(self.seed, self.panel, ask, self.archive["failures"], arm.endswith("1"))
        path = worker.experiment()
        require(len(path["calls"]) == 7, "Unmatched call budget")
        return path, worker

    def run(self):
        row = self.archive
        require((row["seed"], row["split"]) == (self.seed, self.panel("base")["rows"][0]["split"]),
                "Wrong source split")
        resolved = checked(row)
        memories = {arm:resolved if arm.startswith("V") else row["lesson"] for arm in ARMS}
        arms, proposals, summary = {}, {}, {}
        for arm, memory in memories.items():
            path, worker = self.path(arm, memory)

            def key(label):
                return arm+"-"+label

            for field in ("calls", "steps", "proposal_ids"):
                path[field] = list(map(key, path[field]))
            arms[arm] = path
            for pid, p in worker.proposals.items():
                proposals[key(pid)] = dict(p, source=arm, calls=list(map(key, p["calls"])))
            for nid, node in worker.nodes.items():
                self.nodes[key(nid)] = dict(node, calls={k:key(v) for k,v in node["calls"].items()})
            for name, rec in worker.records.items():
                item = {k:rec[k] for k in ("mse", "fit", "signals")}
                require(summary.setdefault(name, item) == item, "Changed evaluation")
        return dict(seed=self.seed, split=row["split"], arms=arms, nodes=self.nodes, proposals=proposals,
                    summary=summary, archive=dict(failures=row["failures"], lesson=row["lesson"],
                                                 checked=resolved))
