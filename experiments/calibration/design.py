"""Factor numeric forecasts and verifier feedback at fixed Task/Meta call sites."""
from experiments.forecast.design import (Episode as PriorEpisode, Prior, PLAN, REVISE,
                                         annotate, checked, extend, require)
from experiments.verified.verify import evidence
from .policy import ARMS, SITES, feedback, measure, measures, number, status


NUMERIC = """在 Task 选实验前，预测 tests 中每条旧失败在新波段的具体数值。按 tests 顺序编号，从 1 开始。
针对每个原拒绝原因，预测 delta（候选减父模型，正值更差）和 worse（七次中误差严格上升的次数）。
gain_delta 是全局 MSE×1000 的变化量，gain_sd 是七次配对变化量的标准差。若 -delta 不大于 sd/2，gain 仍触发。
region_k_delta 是 k 层组平均 MSE 相对父模型变化的百分数，正值为上升。仅当超过 10 且 worse 至少 6 次时该条件仍触发。
输入具体数值，不填区间，全部使用双引号中的纯数字字符串，不要写单位、百分号或文字。
test_i_gate 单独预测整体通过或拒绝，需考虑所有新旧条件。test_i_basis 简述证据，不把预测当成实测。
"""
CHECK = """error_site 只核对旧条件是否仍在和整体验收预报，用全对、仅条件错、仅验收错、两者错或未复试。
条件指 outcome.prediction.conditions，整体指 expected，actual 列出实测拒绝原因。数值有偏差不一定使条件翻转。
measured 中 delta 为候选减父，全局用 MSE×1000，子组用变化百分数，worse 是七次中变差次数。sd 为配对变化标准差。
revision 点明实测和预期的差异及下次可验证的假设。没有复试时两项都报未复试。回答简短。
"""
EXPLAIN = """verifier 给出实测减预测的差。condition_diff 为每条旧拒绝条件的指示值之差，
rejection_diff 为整体拒绝指示值之差（触发或拒绝记 1，否则 0）。measured_minus_forecast 为数值的有符号偏差。
"""


class Episode(PriorEpisode):
    def __init__(self, failures, arm, panel):
        super().__init__(failures)
        self.numeric = arm.startswith("N")
        self.verify = arm.endswith("1")
        self.panel = panel

    def plan(self, stage, data, api):
        info, schema = super().plan(stage, data, api)
        if not self.numeric:
            return info, schema
        fields = {}
        for i, row in enumerate(info["tests"], 1):
            prefix = f"test_{i}_"
            for code in row["failures"]:
                key = prefix+code+"_"
                fields[key+"delta"] = "候选减父的变化量，纯数字字符串" if code == "gain" else "变化百分数，纯数字字符串"
                if code == "gain":
                    fields[key+"sd"] = "配对变化标准差，非负数字字符串"
                fields[key+"worse"] = [str(j) for j in range(8)]
            fields[prefix+"gate"] = ["通过", "拒绝"]
            fields[prefix+"basis"] = "预测依据"
        return info, extend(api, **fields)

    def register(self, stage, tests, answer):
        require(stage not in self.plans, "Repeated registration")
        self.plans[stage] = []
        for i, row in enumerate(tests, 1):
            prefix = f"test_{i}_"
            numbers, conditions = {}, {}
            for code in row["failures"]:
                if self.numeric:
                    fields = [prefix+code+"_"+m for m in measures(code)]
                    values = {key.rsplit("_", 1)[-1]:number(key, answer[key]) for key in fields}
                    numbers[code] = values
                    conditions[code] = status(code, values)
                else:
                    conditions[code] = answer[prefix+code]
            self.plans[stage].append(dict(stage=stage, parent=row["parent"], model=row["model"],
                                          feature=row["feature"], conditions=conditions, numbers=numbers,
                                          expected=answer[prefix+"gate"], basis=answer[prefix+"basis"]))

    def respond(self, stage, prompt, data, api, send):
        if stage == "M00" or api["name"] == "plan_experiment":
            target = "T01" if stage == "M00" else "T02"
            values, schema = self.plan(target, data, api)
            if values["tests"]:
                prompt = annotate(prompt, NUMERIC if self.numeric else PLAN)
            answer = send(prompt, values, schema)
            self.register(target, values["tests"], answer)
            return answer
        if api["name"] == "review_prediction" or stage == "F":
            target = "T01" if stage == "M01" else "T02"
            outcome = self.outcome(target, data)
            pred = outcome["prediction"]
            # Both arms receive the same raw observations, only for the executed explorer.
            facts, diff = {}, None
            if pred is not None:
                ev = evidence(self.panel(data["parent"])["rows"], self.panel(outcome["model"])["rows"])
                facts = measure(pred["conditions"], ev)
                if self.verify:
                    diff = feedback(pred, outcome["actual"], ev)
            schema = extend(api, judgment=["吻合", "不符", "未复试"], error_site=list(SITES),
                            revision="修正后的条件性假设和检验方法")
            values = dict(data, outcome=outcome, measured=facts)
            if diff is not None:
                values["verifier"] = diff
            answer = send(annotate(prompt, REVISE+CHECK+(EXPLAIN if diff is not None else "")), values, schema)
            self.revisions.append(dict(**outcome, feedback=diff, judgment=answer["judgment"],
                                       error_site=answer["error_site"], revision=answer["revision"]))
            return answer
        return super().respond(stage, prompt, data, api, send)


class Graph(Prior):
    def path(self, arm, memory):
        def ask(label, stage, prompt, data, api):
            require(label.startswith("V1-"), "Expected verified permission")

            def send(text, values, schema):
                return self.ask(arm+label[2:], stage, text, values, schema)

            return self.episode.respond(stage, prompt, data, api, send)

        worker = Prior(self.seed, self.panel, ask, {self.seed:self.archive})
        return worker.path("V1", memory)

    def run(self):
        row = self.archive
        require((row["seed"], row["split"]) == (self.seed, self.panel("base")["rows"][0]["split"]),
                "Wrong source split")
        forecasts, revisions = {}, {}
        resolved = checked(row)
        memories = {arm:resolved for arm in ARMS}
        arms, proposals, summary = {}, {}, {}
        for arm, memory in memories.items():
            self.episode = Episode(row["failures"], arm, self.panel)
            path, worker = self.path(arm, memory)
            forecasts[arm] = self.episode.export()
            revisions[arm] = self.episode.revisions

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
                    summary=summary, forecasts=forecasts, revisions=revisions,
                    archive=dict(failures=row["failures"], lesson=row["lesson"],
                                 checked=resolved))
