"""Matched order and coding interventions, reusing the bounded MAT_05 decision tests."""
from itertools import combinations
from random import Random

from experiments.starter import run as starter
from experiments.verified import training as tr
from experiments.verified.verify import evidence
from experiments.ablation.cache import NAMES, SEEDS
from experiments.ablation.design import (
    HEADER, PLAN, PROPOSE, PICK, failures, menu, ranked, require, Graph as BaseGraph,
)


SOURCES = "REBPCXNS"
ARMS = tuple(s+k for s in SOURCES for k in "RM")
TASK = HEADER + """你是 Task Agent。根据研究指令与训练证据，在 menu 中提两个不同的新实验。
每行只在 parent 上新增一种特征。description 给出含义，signal 给出这一项的残差信号。
first 和 second 各填一行的{field}，不附加解释或前缀，不得重复。hypothesis 简述预测与依据。
相关性不能保证准确率。"""
FORCED = HEADER + """你是 Meta Agent。根据当前检查，eligible 只剩一个合法配置。
若两个提案都被拒，必须保留已通过检查的父模型。只登记该配置到 artifact，并在 reason 说明是强制选择或回退。
引用实际检查，不要声称有其他可选方案。{inputs}"""


def balanced(seed, stage, size, factor):
    """Independent randomized cyclic blocks. Equal counts to within one across ten splits."""
    require(seed in SEEDS and 2 <= size <= 4 and stage in ("T01", "T02"), "Bad layout index")
    rng = Random(f"mat05-order-v1:{stage}:{size}:{factor}")
    design = []
    while len(design) < len(SEEDS):
        perm = rng.sample(range(size), size)
        for shift in rng.sample(range(size), size):
            design.append(perm[shift:] + perm[:shift])
    schedule = design[:len(SEEDS)]
    rng.shuffle(schedule)
    return schedule[SEEDS.index(seed)]


def layout(seed, stage, source, parent, available):
    require(source in SOURCES and len(source) == 1, "Unknown source")
    n = len(available)
    indices = balanced(seed, stage, n, "row") if source in "PXS" else range(n)
    letters = balanced(seed, stage, n, "letter") if source in "CX" else range(n)
    rows = []
    for i in indices:
        name, = set(tr.policy(available[i])) - set(tr.policy(parent))
        code = "ABCD"[letters[i]] if source in "EBPCX" else None
        rows.append(dict(name=name, model=available[i], code=code))
    return rows


def presented(rows, signals):
    # One ordered list. Feature names, descriptions and feedback move together.
    items = []
    for row in rows:
        item = dict(name=row["name"], description=starter.OPTIONS[row["name"]],
                    signal=signals[row["name"]])
        if row["code"] is not None:
            item["code"] = row["code"]
        items.append(item)
    return items


class Graph(BaseGraph):
    def initial(self):
        if not hasattr(self, "instruction"):
            hypothesis = self.ask("baseline", "T00", starter.TASK,
                                  dict(stage="T00", history=[], candidates={},
                                       instruction="评估初始模型，记录可检验的预期。"),
                                  starter.tool("evaluate", "登记初始实验", add=["baseline"],
                                               hypothesis="可检验的预测"))
            current = self.get("base")
            self.instruction = self.ask("plan", "M00", PLAN,
                dict(groups=starter.OPTIONS, hypothesis=hypothesis["hypothesis"],
                     signals=current["signals"], mse=current["mse"]),
                starter.tool("revise_task", "设计本轮方向", instruction="两个机制和依据"))["instruction"]
        return self.instruction

    def propose(self, source, parent, seen, previous):
        stage = "T02" if previous else "T01"
        label = source + ("2-" + parent if previous else "1")
        if label in self.proposals:
            return label
        available = menu(parent, seen)
        rows = layout(self.seed, stage, source, parent, available)
        current = self.get(parent)
        signals = current["signals"]
        ids = []
        if source == "R":
            pair = ranked(parent, available, signals)
        else:
            if previous:
                instruction = "根据首轮真实检查和保留的父模型，更新假设，继续尝试两个新方案。"
                history = self.nodes[previous]["feedback"]
            else:
                ids.extend(["baseline", "plan"])
                instruction = self.initial()
                history = {}
            ids.append(label)
            if source == "E":
                edits = {r["code"]:r["model"] for r in rows}
                result = self.ask(label, stage, PROPOSE,
                    dict(parent=parent, mse=current["mse"], signals=signals,
                         groups=starter.OPTIONS, edits=edits, instruction=instruction, previous=history),
                    starter.tool("evaluate_pair", "提交两个实验",
                                 pair=["".join(c) for c in combinations(edits, 2)], hypothesis="预期与依据"))
                pair = [edits[k] for k in result["pair"]]
            else:
                field = "name 特征名" if source in "NS" else "code 字母代号"
                offers = {r["code"] or r["name"]:r["model"] for r in rows}
                # Previous choices are canonicalized before feedback. No second copy of menu order.
                previous_evidence = {k:v for k,v in history.items() if k != "groups"}
                result = self.ask(label, stage, TASK.format(field=field)+"{inputs}",
                    dict(parent=parent, mse=current["mse"], menu=presented(rows, signals),
                         instruction=instruction, previous=previous_evidence),
                    starter.tool("propose_two", "提交两项不同实验", first=field, second=field,
                                 hypothesis="预期与依据"))
                pair = [offers[result[k]] for k in ("first", "second")]
        require(len(set(pair)) == 2 and set(pair) <= set(available), "Invalid proposal")
        self.proposals[label] = dict(source=source, stage=stage, parent=parent, available=available,
                                     rows=rows, calls=ids, pair=sorted(pair, key=NAMES.index))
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
        reply = self.ask(label, stage, prompt, data, starter.tool(
            "select_model", "选择当前模型", artifact=legal, reason="选择依据"))
        require(reply["artifact"] in legal, "Invalid selection")
        self.nodes[node_id] = dict(stage=stage, parent=parent, proposals=names, eligible=legal,
                                   state=state, checks=checks, choices={"R":best, "M":reply["artifact"]},
                                   calls={"M":label}, feedback=data)
        return node_id

    def run(self):
        require(self.get("base")["fit"]["pass"], "Invalid parent")
        arms = {}
        for arm in ARMS:
            source, selector = arm
            history, steps, seen, used, proposals = ["base"], [], {"base"}, [], []
            for stage in ("M01", "F"):
                parent = history[-1]
                pid = self.propose(source, parent, seen, steps[-1] if steps else None)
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
                    4*(source != "R") + 2*(selector == "M"), "Invalid budget")
            arms[arm] = dict(history=history, steps=steps, proposal_ids=proposals, calls=used,
                             logical_fits=len(seen)*(7*3+1))
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"],
                    arms=arms, nodes=self.nodes, proposals=self.proposals,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})
