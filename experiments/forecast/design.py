"""Use two existing planning calls to predict and two existing reviews to revise."""
from experiments.retest.design import Graph as Prior, require, starter
from experiments.retest.facts import checked
from .policy import ARMS, draw

PLAN = """还需在 Task 选实验之前，对 tests 中每个旧失败预先登记一个可证伪判断。
各条按 tests 的顺序从 1 编号，注意与 old_tests 的编号可能不同。test_i_原原因 填该触发条件在新波段是否仍在。
gain 为改善均值不超过半个标准差，mae 为 MAE×100 上升超过 1.5，region_k 为 k 层组误差上升超过 10% 且七次至少六次变差，
refit 为重拟合失败。原来的原因可以消失，也可能出现别的新原因。test_i_gate 单独预测全部验收能否通过。
test_i_basis 用一句话说明为什么条件可能改变或保持，结合目前的结构、残差或首轮观测，指出应验证的量，不得编造新测量。
"""
PICK = """prior_predictions 是选实验前 Meta 对本轮旧失败的预测，可据此调整提案。
结合现有证据与备选价值决定是否复试，不要求一定复试。hypothesis 写明你的选择理由和可测预期。
"""
REVISE = """outcome 是本轮实际执行的第二项和训练验收记录。为已测项更新假设。
若 previous 为真，逐项对照预测的旧失败条件和实际触发列表 actual。旧原因全部预测正确且整体通过判断也正确时，
judgment 填吻合，否则填不符。若 previous 为假，填未复试，不推测任何未测旧失败的结果。
revision 根据实测数字写出要保留或修正的条件性假设和下次如何检查。不要把预测当观测。
"""
DRAW = """本轮第二项已从完整菜单均匀抽取。explore 必须逐字复制 draw 的英文名。只给该实验提出可检验假设。
"""


def extend(api, **fields):
    added = starter.tool(api["name"], api["description"], **fields)["input_schema"]["properties"]
    properties = {**api["input_schema"]["properties"], **added}
    return dict(api, input_schema=dict(type="object", properties=properties, required=list(properties)))


def annotate(prompt, text):
    return prompt.replace("{inputs}", text+"{inputs}")


class Episode:
    """Keep predictions immutable. Selected flags are added only to the exported copy."""
    def __init__(self, failures):
        self.failures = failures
        self.plans = {}
        self.picks = {}
        self.revisions = []

    def plan(self, stage, data, api):
        parent = "base" if stage == "T01" else data["retained"]
        allowed = set(data["signals"]) if stage == "T01" else {r["name"] for r in data["options"]}
        tests = [{k:r[k] for k in ("parent", "model", "feature", "failures")}
                 for r in self.failures if r["parent"] == parent and r["feature"] in allowed]
        fields = {}
        for i, test in enumerate(tests, 1):
            prefix = f"test_{i}_"
            for code in test["failures"]:
                fields[prefix+code] = ["消失", "仍在"]
            fields[prefix+"gate"] = ["通过", "拒绝"]
            fields[prefix+"basis"] = "可实测的条件和依据"
        info = dict(data, tests=tests)
        if stage == "T02":
            info["first_revision"] = self.revisions[0]
        return info, extend(api, **fields)

    def register(self, stage, tests, answer):
        require(stage not in self.plans, "Repeated registration")
        self.plans[stage] = []
        for i, row in enumerate(tests, 1):
            prefix = f"test_{i}_"
            conditions = {code:answer[prefix+code] for code in row["failures"]}
            self.plans[stage].append(dict(stage=stage, parent=row["parent"], model=row["model"],
                                          feature=row["feature"], conditions=conditions,
                                          expected=answer[prefix+"gate"], basis=answer[prefix+"basis"]))

    def outcome(self, stage, data):
        # Only executed candidates are in this feedback. No unchosen cache lookup.
        feature = self.picks[stage]
        added = lambda name: set(name.split("+")) - set(data["parent"].split("+"))
        item, = [r for r in data["candidates"] if added(r["name"]) == {feature}]
        pred = next((p for p in self.plans[stage] if p["model"] == item["name"]), None)
        return dict(stage=stage, model=item["name"], previous=pred is not None, prediction=pred,
                    actual=item["rejected"])

    def respond(self, stage, prompt, data, api, send):
        if stage == "M00" or api["name"] == "plan_experiment":
            target = "T01" if stage == "M00" else "T02"
            values, schema = self.plan(target, data, api)
            answer = send(annotate(prompt, PLAN) if values["tests"] else prompt, values, schema)
            self.register(target, values["tests"], answer)
            return answer
        if stage in ("T01", "T02"):
            values = dict(data, prior_predictions=self.plans[stage])
            if stage == "T02":
                values["first_revision"] = self.revisions[0]
            answer = send(annotate(prompt, PICK), values, api)
            self.picks[stage] = answer["explore"]
            return answer
        if api["name"] == "review_prediction" or stage == "F":
            target = "T01" if stage == "M01" else "T02"
            outcome = self.outcome(target, data)
            schema = extend(api, judgment=["吻合", "不符", "未复试"], revision="基于实际结果修正假设")
            answer = send(annotate(prompt, REVISE), dict(data, outcome=outcome), schema)
            self.revisions.append(dict(**outcome, judgment=answer["judgment"], revision=answer["revision"]))
            return answer
        return send(prompt, data, api)

    def export(self):
        require(len(self.revisions) == len(self.picks) == len(self.plans) == 2, "Missing decision")
        return [dict(p, selected=p["feature"] == self.picks[stage])
                for stage in ("T01", "T02") for p in self.plans[stage]]


class Graph(Prior):
    def path(self, arm, memory):
        def ask(label, stage, prompt, data, api):
            require(label.startswith("V1-"), "Expected verified permission")
            def send(text, values, schema):
                return self.ask(arm+label[2:], stage, text, values, schema)

            if arm == "P":
                return self.episode.respond(stage, prompt, data, api, send)
            if arm == "R" and stage in ("T01", "T02"):
                name = draw(self.seed, stage, data["parent"], [r["name"] for r in data["menu"]])
                prompt = prompt.replace("从乱序 menu 中另选一行", "按 draw 使用抽中的一行")
                prompt = prompt.replace("在 menu 中自主决定另一个实验", "按 draw 使用抽中的另一个实验")
                answer = send(annotate(prompt, DRAW), dict(data, draw=name), extend(api, explore=[name]))
                require(answer["explore"] == name, "Ignored random assignment")
                return answer
            return send(prompt, data, api)

        worker = Prior(self.seed, self.panel, ask, {self.seed:self.archive})
        return worker.path("V1", memory)

    def run(self):
        row = self.archive
        require((row["seed"], row["split"]) == (self.seed, self.panel("base")["rows"][0]["split"]),
                "Wrong source split")
        self.episode = Episode(row["failures"])
        resolved = checked(row)
        memories = {arm:resolved for arm in ARMS}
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
                    summary=summary, predictions=self.episode.export(), revisions=self.episode.revisions,
                    archive=dict(failures=row["failures"], lesson=row["lesson"],
                                 checked=resolved))
