"""Test the effect of forwarding an executable, non-binding proposal."""
from . import trial
from .revision import Revision, consistent, without_op, STRUCTURE, AGAIN
from .design import (HEADER, REVIEW, VERDICTS, DIRECTIONS, assess, layout, presented,
                     starter, menu, ranked, require, NAMES)

ASK_PLAN = """接下来只能在 retained 上追加一组特征。fixed 是已锁定的实验，options 是可用的备选实验。
结合首轮成败和残差，在 options 中挑一个有互补价值的备选，focus 填其英文 name。
next_instruction 解释为什么这个实验值得做。"""
ASK_TASK = HEADER + """你是 Task Agent。anchor 已按残差信号占用一个实验名额。在 menu 中自主决定另一个实验。
每个实验在当前父模型上单独加一种特征。previous 是上轮记录。若有 suggestion，它只是供参考的备选特征，
可以采纳，也可以忽略。结合实验依据独立判断。explore 原样填一行的英文 name，hypothesis 说明机理及可检验的预期。{inputs}"""


class ActionGraph(Revision):
    def run(self):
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
        # No reasoning text is transmitted. Change only the optional feature name.
        focus = review["focus"]
        other = next((key for key in choices if key != focus), None)
        hints = dict(O=None, M=focus, W=other)
        arms = {}
        for arm, hint in hints.items():
            pid = "O" if hint is None else arm
            if pid not in self.proposals:
                task = dict(parent=parent, mse=current["mse"], anchor=fixed, menu=options, previous=history)
                if hint is not None:
                    task["suggestion"] = hint
                answer = self.ask(pid, "T02", ASK_TASK, task, starter.tool(
                    "propose_other", "提交探索实验", explore="从 menu 中原样复制一个英文 name",
                    hypothesis="依据和预期"))
                explorer = choices[answer["explore"]]
                pair = sorted([anchor, explorer], key=NAMES.index)
                self.proposals[pid] = dict(source=pid, stage="T02", parent=parent, available=available,
                                           rows=rows, anchor=anchor, explorer=explorer, pair=pair, calls=[pid])
            pair = self.proposals[pid]["pair"]
            require(len({"base", *p["pair"], *pair}) == 5, "Bad training budget")
            final = self.evaluate("F", parent, pair)
            end = self.nodes[final]
            calls = [*p["calls"], "draft", "suggest", pid, end["calls"]["M"]]
            require(len(set(calls)) == 7, "Unexpected call alias")
            arms[arm] = dict(history=["base", parent, end["choices"]["M"]], steps=[first, final],
                             proposal_ids=["forecast", pid], calls=calls, logical_fits=110)
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"], arms=arms,
                    nodes=self.nodes, proposals=self.proposals, hints=hints, verified=verified,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})


original_definition = trial.definition


def definition(root):
    plan = original_definition(root)
    for name in ("revision.py", "action.py", "action.md"):
        plan["code"]["feedback/"+name] = trial.run.tr.digest(trial.HERE/name)
    return plan


if __name__ == "__main__":
    trial.Graph = ActionGraph
    trial.definition = definition
    trial.main()
