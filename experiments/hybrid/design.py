"""Spend exactly one of two candidate slots on a new, testable LLM hypothesis."""
from random import Random

from experiments.starter import run as starter
from experiments.verified.verify import evidence
from experiments.ablation.cache import NAMES
from experiments.ablation.design import HEADER, PICK, failures, menu, ranked, require
from experiments.position.design import FORCED, TASK, layout, presented, Graph as PreviousGraph


SOURCES = "RUAHS"
ARMS = tuple(s+k for s in SOURCES for k in "RM")
OTHER = HEADER + """你是 Task Agent。每项实验在 parent 上单独新增一种特征。
anchor 已按残差信号选定，占用第一个实验名额。第二个名额由你独立提案。
只从 menu 中选一行，用 explore 填该行 name 的完整英文特征名，不能填 anchor 或拼接特征。
description 是含义，signal 是残差信号。相关性不能保证准确率。
hypothesis 简述机理并预测这一项相对 anchor 的验证表现，可用本轮结果检验。{inputs}"""
DIRECTION = " 在 next_instruction 给 Task 一条基于本轮结果的下一轮研究指令，解释要检验什么，不指定必选项。"
NEUTRAL = "根据首轮真实检查和保留的父模型，更新假设，继续尝试两个新方案。"


def draw(seed, stage, parent, source, available, anchor):
    rng = Random(f"mat05-hybrid-v1:{seed}:{stage}:{parent}:{source}")
    if source == "U":
        return rng.sample(available, 2)
    require(source == "A" and anchor in available, "Invalid random control")
    return [anchor, rng.choice([k for k in available if k != anchor])]


class Graph(PreviousGraph):
    def propose(self, source, parent, seen, previous, selector):
        stage = "T02" if previous else "T01"
        label = source + ("2-" + parent if previous else "1")
        if previous and source in "HS":
            # Even with the same parent, M sends a new instruction and R does not.
            label += "-" + selector
        if label in self.proposals:
            return label
        available = menu(parent, seen)
        require(len(available) >= 2, "No pair available")
        rows = layout(self.seed, stage, "S", parent, available)
        current = self.get(parent)
        signals = current["signals"]
        top = ranked(parent, available, signals)
        anchor = top[0] if source in "RAH" else None
        ids = []
        if source == "R":
            pair = top
        elif source in "AU":
            pair = draw(self.seed, stage, parent, source, available, anchor)
        else:
            require(source in "HS", "Unknown proposer")
            if previous:
                node = self.nodes[previous]
                instruction = node["next_instruction"] if selector == "M" else NEUTRAL
                history = {k:v for k,v in node["feedback"].items() if k != "groups"}
            else:
                ids.extend(["baseline", "plan"])
                instruction = self.initial()
                history = {}
            ids.append(label)
            remaining = [r for r in rows if r["model"] != anchor]
            offers = {r["name"]:r["model"] for r in remaining}
            data = dict(parent=parent, mse=current["mse"], menu=presented(remaining, signals),
                        instruction=instruction, previous=history)
            if source == "H":
                data["anchor"], = presented([r for r in rows if r["model"] == anchor], signals)
                result = self.ask(label, stage, OTHER, data, starter.tool(
                    "propose_other", "提交第二个实验", explore="menu 中的英文特征名",
                    hypothesis="可检验的预期与依据"))
                pair = [anchor, offers[result["explore"]]]
            else:
                field = "name 特征名"
                result = self.ask(label, stage, TASK.format(field=field)+"{inputs}", data,
                    starter.tool("propose_two", "提交两项不同实验", first=field, second=field,
                                 hypothesis="预期与依据"))
                pair = [offers[result[k]] for k in ("first", "second")]
        require(len(set(pair)) == 2 and set(pair) <= set(available), "Invalid proposal")
        self.proposals[label] = dict(source=source, stage=stage, parent=parent, available=available,
                                     rows=rows, anchor=anchor, explorer=pair[1] if anchor else None,
                                     calls=ids, pair=sorted(pair, key=NAMES.index))
        return label

    def evaluate(self, stage, parent, names):
        node_id = "-".join([stage, parent, *names])
        if node_id in self.nodes:
            return node_id
        base = self.get(parent)
        require(base["fit"]["pass"], "Invalid parent")
        checks, feedback, eligible = {}, [], []
        for name in names:
            candidate = self.get(name)
            diff = evidence(base["rows"], candidate["rows"])
            bad = failures(diff, candidate["fit"])
            checks[name] = dict(evidence=diff, failures=bad)
            if not bad:
                eligible.append(name)
            feedback.append(dict(name=name, mse=candidate["mse"], gain=diff["mean"], sd=diff["sd"],
                                 mae100_increase=diff["mae100_increase"], rejected=bad,
                                 region_pct={k:round(100*v["drift"], 4) for k,v in diff["groups"].items()}))
        legal = eligible or [parent]
        state = "free" if len(legal) > 1 else "single" if eligible else "rollback"
        data = dict(stage=stage, parent=parent, parent_mse=base["mse"], groups=starter.OPTIONS,
                    candidates=feedback, eligible=legal)
        best = min(legal, key=lambda k:(self.get(k)["mse"], NAMES.index(k)))
        label = "M-"+node_id
        prompt = HEADER+"你是独立评议实验的 Meta Agent。"+PICK if state == "free" else FORCED
        fields = {}
        if stage == "M01":
            prompt = prompt.replace("{inputs}", DIRECTION + "{inputs}")
            fields["next_instruction"] = "结合结果给出具体的下一轮检验方向"
        reply = self.ask(label, stage, prompt, data, starter.tool(
            "select_model", "选择当前模型", artifact=legal, reason="选择依据", **fields))
        require(reply["artifact"] in legal, "Invalid selection")
        self.nodes[node_id] = dict(stage=stage, parent=parent, proposals=names, eligible=legal,
                                   state=state, checks=checks, choices={"R":best, "M":reply["artifact"]},
                                   calls={"M":label}, feedback=data,
                                   next_instruction=reply.get("next_instruction", ""))
        return node_id

    def run(self):
        require(self.get("base")["fit"]["pass"], "Invalid parent")
        arms = {}
        for arm in ARMS:
            source, selector = arm
            history, steps, seen, used, proposals = ["base"], [], {"base"}, [], []
            for stage in ("M01", "F"):
                parent = history[-1]
                pid = self.propose(source, parent, seen, steps[-1] if steps else None, selector)
                proposals.append(pid)
                proposal = self.proposals[pid]
                used.extend(proposal["calls"])
                pair = proposal["pair"]
                require(not seen.intersection(pair), "Repeated fit")
                seen.update(pair)
                require(len(seen) <= 5, "Training budget exceeded")
                key = self.evaluate(stage, parent, pair)
                node = self.nodes[key]
                if selector == "M":
                    used.append(node["calls"]["M"])
                history.append(node["choices"][selector])
                steps.append(key)
            require(len(seen) == 5 and len(used) == len(set(used)) ==
                    4*(source in "HS") + 2*(selector == "M"), "Invalid budget")
            arms[arm] = dict(history=history, steps=steps, proposal_ids=proposals, calls=used,
                             logical_fits=len(seen)*(7*3+1))
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"],
                    arms=arms, nodes=self.nodes, proposals=self.proposals,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})
