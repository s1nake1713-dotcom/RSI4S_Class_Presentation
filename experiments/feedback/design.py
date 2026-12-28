"""Separate factual adjudication from acceptance and from the next experiment."""
from experiments.starter import run as starter
from experiments.verified.verify import evidence
from experiments.ablation.cache import NAMES
from experiments.ablation.design import HEADER, failures, menu, ranked, require
from experiments.position.design import layout, presented
from experiments.hybrid.plan_check import PlannedGraph

CONTROLS = ("HM", "SM", "RR", "AR")
CONDITIONS = ("B", "D", "L", "V")
DIRECTIONS = ("下降", "不降")
VERDICTS = ("支持", "反驳")
DECISIONS = ("通过", "拒绝")

FIRST = HEADER + """你是 Task Agent。anchor 是已占用第一项名额的特征。
从乱序 menu 中另选一行，explore 原样填其 name 英文特征名。两项分别加到父模型，各自单独评估。
提前预测只加 explore 后的七次平均验证 MSE 相对当前父模型是否严格下降。
forecast 填下降或不降。比较对象是当前父模型，不是 anchor。hypothesis 说明材料依据和预期。{inputs}"""

REVIEW = HEADER + """你是 Meta Agent。核对一条事先登记的预测。
claim.model 是单独加入探索项得到的候选，claim.forecast 预测其验证 MSE 相对 parent_mse 是否严格下降。
若实际方向与预测一致，verdict 填支持，否则填反驳。误差相等归为不降。
验收还考虑波动、MAE 和分组退化。rejected 非空只代表未获准保留，不等于误差没有下降。
reason 引用真实数字，区分预测与验收。基于成败在 next_instruction 给下一轮一条具体的研究建议，不指定必选特征。
下轮父模型 retained 已由统一规则确定。{inputs}"""

SECOND = HEADER + """你是 Task Agent。anchor 已按残差信号选定。提前预测在当前父模型上单独加入 anchor 能否通过全部验收。
七次配对验证平均改善须大于半个改善标准差，MAE×100 的增量至多 1.5。
任一区域数子组误差上升超过 10% 且七次中至少六次变差，或重拟合检查失败，均拒绝。
anchor_pass 只填通过或拒绝。从乱序 menu 中自主选一个不同的备选实验，explore 原样填该行 name。
两项都单独加到当前父模型。结合可见证据，在 hypothesis 写出选择备选的机理和可检验的预测。
若有 previous，仅作为上轮实验记录。不同父模型下同一特征可以有不同结果。{inputs}"""


def assess(graph, stage, parent, names):
    """Training-only gate for paths that do not delegate this selection to Meta."""
    base = graph.get(parent)
    require(base["fit"]["pass"], "Parent failed prediction checks")
    checks, candidates, legal = {}, [], []
    for name in names:
        child = graph.get(name)
        ev = evidence(base["rows"], child["rows"])
        bad = failures(ev, child["fit"])
        checks[name] = dict(evidence=ev, failures=bad)
        if not bad:
            legal.append(name)
        candidates.append(dict(name=name, mse=child["mse"], gain=ev["mean"], sd=ev["sd"],
                               mae100_increase=ev["mae100_increase"], rejected=bad,
                               region_pct={k:round(100*v["drift"], 4) for k,v in ev["groups"].items()}))
    state = "free" if len(legal) > 1 else "single" if legal else "rollback"
    legal = legal or [parent]
    best = min(legal, key=lambda k:(graph.get(k)["mse"], NAMES.index(k)))
    feedback = dict(stage=stage, parent=parent, parent_mse=base["mse"],
                    candidates=candidates, eligible=legal)
    key = "-".join(["gate", stage, parent, *names])
    graph.nodes[key] = dict(stage=stage, parent=parent, proposals=names, checks=checks,
                            state=state, eligible=legal, choices={"R":best}, calls={}, feedback=feedback)
    return key


def trial_path(history, steps, pids, calls, first, second):
    require(len({"base", *first, *second}) == 5, "Repeated fit")
    require(len(calls) == len(set(calls)) and len(calls) in (0, 6), "Invalid call budget")
    return dict(history=history, steps=steps, proposal_ids=pids, calls=calls, logical_fits=110)


class Graph(PlannedGraph):
    def control(self, key):
        source, selector = key
        history, steps, pids, used, seen = ["base"], [], [], [], {"base"}
        for stage in ("M01", "F"):
            parent = history[-1]
            pid = self.propose(source, parent, seen, steps[-1] if steps else None, selector)
            pids.append(pid)
            p = self.proposals[pid]
            used.extend(p["calls"])
            seen.update(p["pair"])
            if selector == "M":
                node = self.evaluate(stage, parent, p["pair"])
                used.append(self.nodes[node]["calls"]["M"])
            else:
                node = assess(self, stage, parent, p["pair"])
            steps.append(node)
            history.append(self.nodes[node]["choices"][selector])
        return trial_path(history, steps, pids, used, *(self.proposals[i]["pair"] for i in pids))

    def forecast(self, pid, parent, seen, previous=None):
        first = previous is None and pid == "forecast"
        stage = "T01" if first else "T02"
        available = menu(parent, seen)
        rows = layout(self.seed, stage, "S", parent, available)
        current = self.get(parent)
        signals = current["signals"]
        anchor = ranked(parent, available, signals)[0]
        fixed, = presented([r for r in rows if r["model"] == anchor], signals)
        rest = [r for r in rows if r["model"] != anchor]
        data = dict(parent=parent, mse=current["mse"], anchor=fixed, menu=presented(rest, signals))
        if first:
            data["instruction"] = self.initial()
        if previous is not None:
            data["previous"] = previous
        args = dict(forecast=list(DIRECTIONS)) if first else dict(anchor_pass=list(DECISIONS))
        result = self.ask(pid, stage, FIRST if first else SECOND, data,
                          starter.tool("propose_other", "预先登记预测并选择探索实验",
                                       explore="从 menu 原样复制英文 name", **args, hypothesis="预测的依据"))
        explorer = {r["name"]:r["model"] for r in rest}[result["explore"]]
        pair = sorted([anchor, explorer], key=NAMES.index)
        self.proposals[pid] = dict(source="forecast" if first else pid, stage=stage, parent=parent,
                                    available=available, rows=rows, anchor=anchor, explorer=explorer,
                                    pair=pair, calls=["baseline", "plan", pid] if first else [pid])
        return result

    def reviews_for(self, node, explorer, forecast):
        """Change only the registered prediction for the opposite-direction probe."""
        measured = self.get(explorer)["mse"]
        reference = node["feedback"]["parent_mse"]
        card = dict(observed="下降" if measured < reference else "不降",
                    validation_mse=measured, reference_mse=reference,
                    accepted=not node["checks"][explorer]["failures"])
        reviews, answers = {}, {}
        for mode in ("raw", "ledger"):
            reviews[mode] = {}
            for variant in ("actual", "flipped"):
                expected = forecast if variant == "actual" else DIRECTIONS[1-DIRECTIONS.index(forecast)]
                data = dict(**node["feedback"], retained=node["choices"]["R"],
                            claim=dict(model=explorer, forecast=expected))
                if mode == "ledger":
                    data["measurement"] = card
                label = mode + "-" + variant
                answer = self.ask(label, "M01", REVIEW, data, starter.tool(
                    "review_prediction", "核对预测，修订下一轮指令", verdict=list(VERDICTS),
                    reason="用数值解释预测和验收", next_instruction="下一轮的具体检验方向"))
                reviews[mode][variant] = label
                if variant == "actual":
                    answers[mode] = answer
        return reviews, answers, card

    def run(self):
        require(self.get("base")["fit"]["pass"], "Invalid start")
        arms = {key:self.control(key) for key in CONTROLS}
        result = self.forecast("forecast", "base", {"base"})
        p = self.proposals["forecast"]
        first = assess(self, "M01", "base", p["pair"])
        node = self.nodes[first]
        parent = node["choices"]["R"]
        reviews, answers, card = self.reviews_for(node, p["explorer"], result["forecast"])
        raw = dict(**node["feedback"], claim=dict(model=p["explorer"], forecast=result["forecast"]))
        for arm in CONDITIONS:
            mode = "ledger" if arm == "V" else "raw"
            previous = None if arm == "B" else dict(raw)
            if arm in ("L", "V"):
                # Only pass the actual review, never the counterfactual or the card itself.
                previous["review"] = {k:v for k,v in answers[mode].items() if k != "op"}
            self.forecast(arm, parent, {"base", *p["pair"]}, previous)
            pair = self.proposals[arm]["pair"]
            final = self.evaluate("F", parent, pair)
            end = self.nodes[final]
            calls = [*p["calls"], reviews[mode]["actual"], arm, end["calls"]["M"]]
            arms[arm] = trial_path(["base", parent, end["choices"]["M"]], [first, final],
                                   ["forecast", arm], calls, p["pair"], pair)
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"],
                    arms=arms, nodes=self.nodes, proposals=self.proposals,
                    reviews=reviews, measurement=card,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})
