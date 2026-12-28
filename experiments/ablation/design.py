"""Common decision graph. No access to examples, held-out scores or the fixed benchmark."""
from itertools import combinations
from statistics import fmean
from experiments.starter import run as starter
from experiments.verified import training as tr
from experiments.verified.verify import evidence
from .cache import ARMS, NAMES

HEADER = """MAT_05。根据上转换纳米颗粒结构预测 300 < |x| < 450 波段的 log10(100+发光强度)。
每次只允许一次工具调用，给出用 <json> 包裹的 JSON，恰含 tool_name 与 tool_input，枚举值须原样复制。
mse 是 457 条训练记录上七次分层三折的平均 MSE × 1000，越低越好。signals 是特征与首次三折残差的最大绝对 Spearman 相关。
不要声称知道留出表现。解释用简短中文，不得编造数据。
"""
PLAN = HEADER + """你是 Meta Agent。结合初始误差、候选材料特征与残差信号，向 Task 提出两个可比较的机理假设和实验指令。{inputs}"""
PROPOSE = HEADER + """你是 Task Agent。结合已有证据，每轮只从 edits 中挑选两个不同的实验。每项在 parent 基础上新增一组特征。
pair 填两个选项组成的合法双字母代码。写出可由后续实验检验的预测。相关性不能保证准确率。{inputs}"""
PICK = """两项都已通过对当前父模型的验收。选择下一步保留的完整特征集。
考虑误差、增益的波动和不同区域数的退化。gain 是父模型减候选的平均误差，region_pct 为各子组误差相对变化百分比。
artifact 必须是 eligible 中的名称，reason 仅使用记录中的事实。{inputs}"""


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def failures(d, fit):
    result = []
    if not fit["pass"]:
        result.append("refit")
    if d["mean"] <= .5*d["sd"]:
        result.append("gain")
    if d["mae100_increase"] > 1.5:
        result.append("mae")
    result.extend("region_"+k for k, g in d["groups"].items() if g["flag"])
    return result


def menu(parent, seen):
    before = tr.policy(parent)
    return [tr.key((*before, k)) for k in tr.OPTIONS
            if k not in before and tr.key((*before, k)) not in seen]


def ranked(parent, available, signals):
    def rank(name):
        added, = set(tr.policy(name)) - set(tr.policy(parent))
        return -signals[added], tr.OPTIONS.index(added)
    return sorted(available, key=rank)[:2]


class Graph:
    def __init__(self, seed, panel, ask):
        self.seed, self.panel, self.ask = seed, panel, ask
        self.nodes, self.proposals, self.calls = {}, {}, {}
        self.records = {}

    def get(self, name):
        if name not in self.records:
            self.records[name] = self.panel(name)
        return self.records[name]

    def propose(self, source, parent, seen, previous):
        label = source + ("2-" + parent if previous else "1")
        if label in self.proposals:
            return self.proposals[label]
        available = menu(parent, seen)
        require(len(available) >= 2, "Exhausted edits")
        current = self.get(parent)
        signals = current["signals"]
        ids = []
        if source == "R":
            pair = ranked(parent, available, signals)
        else:
            if not previous:
                ids.extend(["baseline", "plan"])
                initial = self.ask("baseline", "T00", starter.TASK,
                                   dict(stage="T00", history=[], candidates={},
                                        instruction="评估初始模型，记录可检验的预期。"),
                                   starter.tool("evaluate", "登记初始实验", add=["baseline"],
                                                hypothesis="可检验的预测"))
                instruction = self.ask("plan", "M00", PLAN,
                    dict(groups=starter.OPTIONS, hypothesis=initial["hypothesis"],
                         signals=signals, mse=current["mse"]),
                    starter.tool("revise_task", "设计本轮方向", instruction="两个机制和依据"))["instruction"]
                history = {}
            else:
                instruction = "根据首轮真实检查和保留的父模型，更新假设，继续尝试两个新方案。"
                history = self.nodes[previous]["feedback"]
            edits = dict(zip("ABCD", available))
            ids.append(label)
            result = self.ask(label, "T02" if previous else "T01", PROPOSE,
                dict(parent=parent, mse=current["mse"], signals=signals,
                     groups=starter.OPTIONS, edits=edits, instruction=instruction, previous=history),
                starter.tool("evaluate_pair", "提交两个实验",
                             pair=["".join(c) for c in combinations(edits, 2)], hypothesis="预期与依据"))
            pair = [edits[k] for k in result["pair"]]
        require(len(set(pair)) == 2 and set(pair) <= set(available), "Invalid proposal")
        self.proposals[label] = dict(parent=parent, available=available, calls=ids,
                                    pair=sorted(pair, key=NAMES.index))
        return self.proposals[label]

    def evaluate(self, stage, parent, names):
        # The selector sees no proposer identity, free-form proposal text or later decisions.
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
        decisions, ids = {"R":best}, {}
        for selector, role in (("M", "独立评议实验的 Meta Agent"), ("T", "复核本轮实验的 Task Agent")):
            if state != "free":
                decisions[selector] = best
                continue
            key = selector+"-"+node_id
            ids[selector] = key
            step = stage if selector == "M" else ("T01" if stage == "M01" else "T02")
            submission = self.ask(key, step, HEADER+"你是"+role+"。"+PICK, data,
                starter.tool("select_model", "选择当前模型", artifact=legal, reason="选择依据"))
            decisions[selector] = submission["artifact"]
            require(decisions[selector] in legal, "Unverified choice")
        self.nodes[node_id] = dict(stage=stage, parent=parent, proposals=names, eligible=legal,
                                   checks=checks, state=state, choices=decisions, calls=ids, feedback=data)
        return node_id

    def run(self):
        arms = {}
        for arm in ARMS:
            source, selector = arm
            history, steps, seen, used = ["base"], [], {"base"}, []
            for stage in ("M01", "F"):
                parent = history[-1]
                proposal = self.propose(source, parent, seen, steps[-1] if steps else None)
                used.extend(proposal["calls"])
                pair = proposal["pair"]
                require(not seen.intersection(pair), "Repeated configuration")
                seen.update(pair)
                require(len(seen) <= 5, "Training budget exceeded")
                key = self.evaluate(stage, parent, pair)
                node = self.nodes[key]
                if selector in node["calls"]:
                    used.append(node["calls"][selector])
                history.append(node["choices"][selector])
                steps.append(key)
            require(len(seen) == 5 and len(set(used)) == len(used) <= 6, "Invalid accounting")
            arms[arm] = dict(history=history, steps=steps, calls=used, logical_fits=len(seen)*(7*3+1))
        require(self.get("base")["fit"]["pass"], "Initial model fails refit")
        return dict(seed=self.seed, split=self.get("base")["rows"][0]["split"],
                    arms=arms, nodes=self.nodes, proposals=self.proposals,
                    summary={k:dict(mse=v["mse"], fit=v["fit"], signals=v["signals"])
                             for k,v in self.records.items()})


def panel(root, seed, name):
    folder = root/"train"/f"seed-{seed}"
    rows = [tr.read(folder/f"{name}.{r}.json") for r in tr.repeats(seed)]
    fit = tr.read(folder/f"{name}.fit.json")
    for r, row in zip(tr.repeats(seed), rows, strict=True):
        require(row["repeat"] == r, "Wrong replicate")
    for row in rows + [fit]:
        require((row["key"],row["seed"],row["split"]) == (name,seed,fit["split"]), "Wrong training split")
    return dict(mse=fmean(r["mse"] for r in rows), rows=rows, signals=rows[0]["signals"], fit=fit["result"])
