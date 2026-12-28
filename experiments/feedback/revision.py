"""Matched second reviews after an initial judgment, with a separate publication check."""
from . import trial
from .design import Graph, assess, starter, REVIEW, VERDICTS, DIRECTIONS, require

AGAIN = """这是一次独立复核。draft 是你上一轮的回答，可能对也可能错。measurement 是程序整理的实测事实。
重新检查证据、登记预测和初稿。即使初稿无误，也要重新给出完整判断、理由和建议。
"""
STRUCTURE = """按下面的顺序填写工具参数。
第一，forecast 原样复制 claim.forecast，不要采用初稿中的说法。
第二，observed 原样复制 measurement.observed，不要用是否过验收替代。
第三，verdict 由刚写的两个词是否相同决定，两词相同填支持，不同填反驳。
预测下降且实测下降，或预测不降且实测不降，均为支持。其余两种组合均为反驳。
最后填写 reason 和 next_instruction。
"""
MODES = ("raw", "normal", "structured")


def consistent(forecast, observed, answer):
    """Verify only machine-checkable fields. Do not imply that the prose is verified."""
    verdict = "支持" if forecast == observed else "反驳"
    return (answer["forecast"], answer["observed"], answer["verdict"]) == (forecast, observed, verdict)


def without_op(action):
    return {k:v for k,v in action.items() if k != "op"}


class Revision(Graph):
    def check(self, node, p, predicted):
        model = p["explorer"]
        mse = self.get(model)["mse"]
        base = node["feedback"]["parent_mse"]
        card = dict(observed="下降" if mse < base else "不降", validation_mse=mse,
                    reference_mse=base, accepted=not node["checks"][model]["failures"])
        reviews, answers = {k:{} for k in MODES}, {}
        for variant in ("actual", "flipped"):
            forecast = predicted if variant == "actual" else DIRECTIONS[1-DIRECTIONS.index(predicted)]
            data = dict(**node["feedback"], retained=node["choices"]["R"],
                        claim=dict(model=model, forecast=forecast))
            draft = None
            for mode in MODES:
                prompt, fields = REVIEW, {}
                if mode != "raw":
                    data = dict(data, measurement=card, draft=without_op(draft))
                    prompt = AGAIN + prompt
                if mode == "structured":
                    fields = dict(forecast=list(DIRECTIONS), observed=list(DIRECTIONS))
                    prompt = prompt.replace("{inputs}", STRUCTURE + "{inputs}")
                label = mode + "-" + variant
                answer = self.ask(label, "M01", prompt, data, starter.tool(
                    "review_prediction", "核对预测，修订下一轮指令", **fields, verdict=list(VERDICTS),
                    reason="用数值解释预测和验收", next_instruction="下一轮的具体检验方向"))
                if mode == "raw":
                    draft = answer
                reviews[mode][variant] = label
                if variant == "actual":
                    answers[mode] = answer
        return card, reviews, answers

    def run(self):
        require(self.get("base")["fit"]["pass"], "Invalid start")
        result = self.forecast("forecast", "base", {"base"})
        p = self.proposals["forecast"]
        first = assess(self, "M01", "base", p["pair"])
        node = self.nodes[first]
        parent = node["choices"]["R"]
        card, reviews, answers = self.check(node, p, result["forecast"])
        publish = consistent(result["forecast"], card["observed"], answers["structured"])
        arms = {}
        for arm in ("N", "X", "G"):
            mode = "normal" if arm == "N" else "structured"
            previous = dict(**node["feedback"],
                            claim=dict(model=p["explorer"], forecast=result["forecast"]))
            if arm != "G" or publish:
                # Both modes transmit the same fields. Copied directions are only for checking.
                previous["review"] = {k:answers[mode][k] for k in ("verdict","reason","next_instruction")}
            # If the review passes, G and X have identical inputs. Share their generation.
            pid = "X" if arm == "G" and publish else arm
            if pid not in self.proposals:
                self.forecast(pid, parent, {"base", *p["pair"]}, previous)
            pair = self.proposals[pid]["pair"]
            require(len({"base", *p["pair"], *pair}) == 5, "Repeated fit")
            final = self.evaluate("F", parent, pair)
            end = self.nodes[final]
            calls = [*p["calls"], reviews["raw"]["actual"], reviews[mode]["actual"],
                     pid, end["calls"]["M"]]
            require(len(set(calls)) == 7, "Invalid decision budget")
            arms[arm] = dict(history=["base", parent, end["choices"]["M"]], steps=[first, final],
                             proposal_ids=["forecast", pid], calls=calls, logical_fits=110)
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"],
                    arms=arms, nodes=self.nodes, proposals=self.proposals, published_review=publish,
                    reviews=reviews, measurement=card,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})


original_definition = trial.definition


def definition(root):
    plan = original_definition(root)
    for name in ("revision.py", "revision.md"):
        plan["code"]["feedback/"+name] = trial.run.tr.digest(trial.HERE/name)
    return plan


if __name__ == "__main__":
    trial.Graph = Revision
    trial.definition = definition
    trial.main()
