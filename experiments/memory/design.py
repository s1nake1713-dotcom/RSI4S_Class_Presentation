"""Four separate trajectories. The archive is a planning input, never a veto."""
from experiments.feedback.action import ASK_PLAN, ASK_TASK
from experiments.feedback.revision import consistent, without_op, STRUCTURE, AGAIN
from experiments.feedback.design import (Graph as Base, REVIEW, VERDICTS, DIRECTIONS, assess,
                                         layout, presented, starter, menu, ranked, require, NAMES)
from .band import BAND, OLD

NOTE = """archive 若非空，仅是另一个波段同一训练集上被拒的实验或其归纳，不能当成本波段的结果。
旧记录中 gain 是七次平均 MSE×1000 下降量，sd 是改善的标准差。failures 中 gain 表示改善不超过半个标准差，
region_k 表示 k 层组误差恶化超过 10% 且至少六次变差，mae 表示 MAE×100 增加超过 1.5，refit 表示重拟合失败。
请结合当前证据独立判断，同一特征在不同父模型或波段下都可以复试。
"""


class PathGraph(Base):
    """Same first measurement, review and actionable suggestion as feedback/action."""
    def experiment(self):
        require(self.get("base")["fit"]["pass"], "Bad initial fit")
        result = self.forecast("forecast", "base", {"base"})
        p = self.proposals["forecast"]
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
        available = menu(parent, {"base", *p["pair"]})
        rows = layout(self.seed, "T02", "S", parent, available)
        anchor = ranked(parent, available, current["signals"])[0]
        fixed, = presented([r for r in rows if r["model"] == anchor], current["signals"])
        rest = [r for r in rows if r["model"] != anchor]
        options = presented(rest, current["signals"])
        choices = {r["name"]:r["model"] for r in rest}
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
        pair = sorted([anchor, explorer], key=NAMES.index)
        self.proposals["second"] = dict(stage="T02", parent=parent, available=available,
                                        rows=rows, anchor=anchor, explorer=explorer, pair=pair,
                                        calls=["second"])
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
        def ask(label, stage, prompt, data, api):
            prompt = prompt.replace(OLD, BAND).replace("用相同三折", "用相同七次分层三折")
            require(BAND in prompt and OLD not in prompt, "Wrong task")
            if stage in ("M00", "T01", "T02") or api["name"] == "plan_experiment":
                prompt = prompt.replace("{inputs}", NOTE + "{inputs}")
                data = dict(data, archive=memory)
            return self.ask(arm+"-"+label, stage, prompt, data, api)

        worker = PathGraph(self.seed, self.panel, ask)
        path = worker.control("RR") if arm == "R" else worker.experiment()
        require(len(path["calls"]) == (0 if arm == "R" else 7), "Unmatched call budget")
        return path, worker

    def run(self):
        row = self.archive
        require((row["seed"], row["split"]) == (self.seed, self.panel("base")["rows"][0]["split"]),
                "Wrong source split")
        memories = dict(N=None, H=dict(source_band=OLD, records=row["failures"]),
                        M=dict(source_band=OLD, summary=without_op(row["lesson"])), R=None)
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
                    summary=summary, archive=dict(failures=row["failures"], lesson=row["lesson"]))
