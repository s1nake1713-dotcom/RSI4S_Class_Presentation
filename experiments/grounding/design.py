"""Seven fresh decisions following the same recorded experiment in each arm."""
from experiments.ablation.design import HEADER, failures, require
from experiments.calibration.policy import SITES, feedback, measure, site
from experiments.memory.band import BAND, OLD
from experiments.starter.run import tool, OPTIONS
from experiments.verified.verify import evidence
from .policy import COUNTS, GATES, choices, conflicts, models, observed, offered, citation_fields

HEADER = HEADER.replace(OLD, BAND) + """每项单独与其父模型对比。七次配对改善均值须大于半个样本标准差，MAE×100 增量至多 1.5，
任一层数组 MSE 增幅超过 10% 且至少六次变差即拒绝，重拟合也必须通过。gain 表示改善不足，region_k 表示 k 层子组退化。
所有字段只用字符串，不输出额外字段。数字也要用双引号，文字各限一句。"""
RULES = """对于 menu 的两项按顺序填 d1,w1,g1 和 d2,w2,g2。d 是纯数字字符串的误差变化值，不写单位、百分号或说明，候选减父，正值表示变差。
w 是七次中严格变差次数，g 是整体验收能否通过，还需考虑其他原因。对比父模型是同层共掺 overlap。"""


def measurements(parent, child):
    ev = evidence(parent["rows"], child["rows"])
    return dict(evidence=ev, failures=failures(ev, child["fit"]))


def readings(check):
    ev = check["evidence"]
    return dict(improvement=round(ev["mean"],5), sd=round(ev["sd"],5),
                mae100_increase=round(ev["mae100_increase"],5), rejected=check["failures"],
                groups={k:dict(delta_pct=round(v["drift"]*100,5), worse=v["worse"])
                        for k,v in ev["groups"].items()})


def fields():
    return {f"{key}{i}":options for i in (1,2)
            for key,options in (("d","带引号的有限十进制数字，候选减父，不带单位"),("w",list(COUNTS)),("g",list(GATES)))}


def pair(menu, action):
    return {k:dict(delta=float(action[f"d{i}"]), worse=int(action[f"w{i}"]), gate=action[f"g{i}"])
            for i,k in enumerate(menu,1)}


def path(c, arm, panel, ask):
    """The callback returns a live or replayed Starter Kit action. No unchosen row is read."""
    records = {}
    def get(m):
        if m not in records:
            records[m] = panel(m)
        return records[m]

    def call(stage, name, instruction, inputs, **kwargs):
        role = "Task" if stage.startswith("T") else "Meta"
        rules = []
        for k, values in kwargs.items():
            if isinstance(values,list):
                rules.append(f'{k} 必须填 "{values[0]}"' if len(values)==1 else
                             f'{k} 从以下字符串中原样选一个：'+"、".join(values))
        message = HEADER+f"你是 {role} Agent。"+instruction+"\n{inputs}\n"+"\n".join(rules)
        return ask(stage, message,
                   inputs, tool(name, instruction.split("。")[0], **kwargs))

    menu, focus = offered(c,arm), c["focus"]
    unit = ("全体验证 MSE×1000 的差" if focus == "gain" else
            focus[7:]+" 层组平均 MSE 的相对变化百分数，15 表示上升 15%")
    base, parent = get("base"), get("overlap")
    setup = dict(groups=OPTIONS, base_mse=base["mse"], overlap_mse=parent["mse"],
                 signals=parent["signals"], menu=menu, focus=focus, unit=unit)
    archived = dict(candidate=c["model"], reference=c["parent"], forecast=c["pred"])
    start = call("T00", "initial_plan", "请在得知归档实验结果之前，预报两个新实验并初选一项。"+RULES,
                 dict(setup, archived=archived), **fields(), initial=menu, hypothesis="依据和可测预期")
    prior = pair(menu, start)

    # For a past T02 decision the two single features were already measured.
    # A T01 decision instead has a fixed, initially unseen T02 companion.
    if c["stage"] == "T02":
        get(c["fixed"])
    check = measurements(get(c["parent"]), get(c["model"]))
    require(check["failures"] == c["actual"], "The archived experiment changed")
    evidence_card = dict(archived=archived, actual=readings(check),
                         measured=measure(c["pred"]["conditions"], check["evidence"]),
                         differences=feedback(c["pred"], check["failures"], check["evidence"]))
    inspect = call("M00", "check_history",
                   """核对归档预测。conditions 中原原因是否仍在，要与 actual.rejected 中是否出现同名代码比较。
expected 整体验收仅在 rejected 为空时通过。只要有一项旧条件误判即算条件错。
differences 是实测减预测，触发拒绝记 1。数值不准不一定使判定翻转。判断错误位置。""",
                   evidence_card, site=list(SITES[:4]), reason="引用实测说明")
    ruling = site(c["pred"], check["failures"])
    ruling_card = dict(evidence_card, decision=ruling)
    citations = citation_fields(c) if arm.endswith("1") else {}
    instruction = """依据已确定的 decision 修正或保留原假设。请用实测结果重述每个旧条件是否仍在，以及整体验收结果。
revision 必须说明这次实测推翻或支持了什么，给出对下一候选可检验的推论。不能把一次变化推广为普遍规律。"""
    if citations:
        instruction += """对每个旧条件都要给出实测值及验收阈值。cite_ 字段填带引号的纯数字，不带单位，非整数至少保留两位小数。
请在 revision 中引用这些数值和阈值，解释比较结果如何支持或推翻旧判断，并据此提出下一步假设。"""
    corrected = call("M01", "revise_claim", instruction,
                     dict(ruling_card, next_task=setup),
                     **{code:["仍在","消失"] for code in c["pred"]["conditions"]},
                     gate=list(GATES), **citations, revision="原假设、证据及下一步假设")
    restatement = {k:corrected[k] for k in c["pred"]["conditions"]}
    revised = dict(setup, initial=prior, actual=readings(check), archived_model=c["model"],
                   decision=ruling, correction=restatement, correction_gate=corrected["gate"],
                   revision=corrected["revision"])
    cited = {k:corrected[k] for k in citations}
    if cited:
        revised["citations"] = cited
    rethink = call("T01", "forecast_pair", "根据新的实测和修正后的假设，更新两项实验的数值预报。"+RULES,
                   revised, **fields(), reason="保留或修改的证据")
    draft = pair(menu, rethink)
    enforce = True
    options = {m:choices(focus,draft[m],enforce) for m in menu}
    invalid = {m:conflicts(focus,draft[m]) for m in menu if conflicts(focus,draft[m])}
    packet = dict(focus=focus, unit=unit,
                  one=dict(draft=draft[menu[0]], options=options[menu[0]]),
                  two=dict(draft=draft[menu[1]], options=options[menu[1]]),
                  rationale=rethink["reason"])
    if enforce and invalid:
        packet["violations"] = {k:invalid[m] for k,m in zip(("one","two"),menu) if m in invalid}
    signoff = call("M01", "register_pair",
                   """正式登记两项数值预报。one 和 two 各从自己对应的 options 复制一个键名。请勿填写实验名或数字。
若 violations 非空，原预报违反算术或验收约束，必须在列出的修正中选。此时尚未测量两项实验。""",
                   packet, one=list(options[menu[0]]), two=list(options[menu[1]]), reason="说明登记依据")
    final = {m:options[m][signoff[key]] for m,key in zip(menu, ("one","two"), strict=True)}
    require(not enforce or all(not conflicts(focus,f) for f in final.values()), "Rejected declaration")
    pick = call("T02", "choose_experiment",
                "根据登记预报和实测经验，选择一项更可能合格且平均验证 MSE 更低的实验。允许改变初选。",
                dict(revised, initial_choice=start["initial"], registered=final),
                chosen=menu, reason="说明选择或改变的理由")
    chosen = pick["chosen"]
    companion = c["fixed"] if c["stage"] == "T01" else c["model"]
    tested = {m:measurements(parent,get(m)) for m in (companion,chosen)}
    legal = [m for m, stats in tested.items() if not stats["failures"]] or ["overlap"]
    outcome = observed(focus, tested[chosen])
    result = call("F", "select_model",
                  "根据实测，在 eligible 中选择并提交最终方案。复核所选实验与预报的差距，更新假设。",
                  dict(candidate=chosen, forecast=final[chosen], measured=outcome, unit=unit, eligible=legal,
                       validation={m:get(m)["mse"] for m in ["overlap",companion,chosen]},
                       checks={m:readings(t) for m,t in tested.items()}),
                  artifact=legal, reason="选模理由", update="实测后的修正")
    require(len(records) == 5 and set(records) == set(models(c))-(set(menu)-{chosen}), "Wrong fit budget")
    return dict(menu=menu, citations=cited, logical_fits=110, prior=prior, initial=start["initial"], raw_site=inspect["site"],
                ruling=ruling, corrected=restatement, corrected_gate=corrected["gate"],
                revision=corrected["revision"], draft=draft, options=options, final=final, chosen=chosen,
                eligible=legal, artifact=result["artifact"])
