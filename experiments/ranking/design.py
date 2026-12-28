"""Two forecast calls per path, with and without the competing feature in context."""
from experiments.ablation.design import HEADER, require
from experiments.calibration.policy import SITES, site
from experiments.grounding.design import measurements
from experiments.memory.band import BAND, OLD
from experiments.starter.run import tool, OPTIONS
from .policy import LAYERS, extra, models, offered, register, select

HEADER = HEADER.replace(OLD, BAND) + """变化一律是候选减父，负值表示改善。delta 是 MSE×1000 的七次配对平均变化，sd 是其样本标准差。
要求 delta 严格小于 -sd/2，否则记 gain。mae 是 MAE×100 的变化，超过 1.5 记 mae。
任一层数组相对 MSE 增幅超过 10% 且七次中至少六次变差，记 region_k。重拟合失败记 refit。
存在任一失败原因即拒绝。程序依据数字判定。所有字段都填双引号字符串，理由限一句。"""
GLOBAL = dict(delta="配对平均变化，负值表示改善",sd="配对变化样本标准差，非负",
              mae="MAE×100 的变化，负值表示改善",refit=["通过","拒绝"])
LOCAL = {k+g:v for g in LAYERS for k,v in
         (("d",g+" 层组相对变化百分数"),("w",list("01234567")))}
PREDICT = """预报尚未执行的实验，分别以同层共掺 overlap 为父模型。数值必须是纯数字字符串，保留正负方向，不加单位或百分号。
d1 到 d4 按层数给出对应组的 MSE 变化百分数，正数表示变差，w1 到 w4 是七次中严格变差次数。
refit 单指重拟合能否正常完成，不能替代整体验收。不得把归档实验的数字当作新测量。"""


def signed(check):
    ev = check["evidence"]
    result = dict(delta=round(-ev["mean"],6), sd=round(ev["sd"],6),
                  mae=round(ev["mae100_increase"],6), refit="refit" not in check["failures"],
                  groups={k:dict(delta_pct=round(v["drift"]*100,6),worse=v["worse"])
                          for k,v in ev["groups"].items()}, failures=check["failures"])
    return result


def twin(fields):
    return {prefix+k:v for prefix in ("a_","b_") for k,v in fields.items()}


def path(c, arm, panel, ask):
    records = {}
    def get(m):
        if m not in records:
            records[m] = panel(m)
        return records[m]

    def call(stage, name, instruction, inputs, **schema):
        role = "Task" if stage.startswith("T") else "Meta"
        rules = [k+" 只能填 "+"、".join(v) for k,v in schema.items() if isinstance(v,list)]
        message = HEADER+f"你是 {role} Agent。"+instruction+"\n{inputs}\n"+"\n".join(rules)
        return ask(stage,message,inputs,tool(name,instruction.split("。")[0],**schema))

    menu = offered(c,arm)
    base, parent = get("base"), get("overlap")
    old = dict(model=c["model"], parent=c["parent"], forecast={k:c["pred"][k]
               for k in ("conditions","numbers","expected")})
    start = call("T00","inspect_prior","检查旧预报并给出待验证假设。旧条件仍在表示同名拒绝原因存在。实测尚未揭示。",
                 dict(base_mse=base["mse"],overlap_mse=parent["mse"],archived=old),hypothesis="可核验的判断")
    if c["stage"] == "T02":
        get(c["fixed"])
    check = measurements(get(c["parent"]),get(c["model"]))
    require(check["failures"] == c["actual"],"Archived experiment changed")
    facts = signed(check)
    card = dict(archived=old,hypothesis=start["hypothesis"],measured=facts)
    review = call("M00","check_history","核对旧预报。旧条件比较同名代码是否在 failures 中，整体验收比较 expected。",
                  card,site=list(SITES[:4]),reason="实测依据")
    revised = call("M01","revise_claim","根据程序裁决与实测数字修订假设。指出需要留意的误差来源和可证伪推论，不指定下一项。",
                   dict(card,review=review,decision=site(c["pred"],check["failures"])),
                   revision="引用实测和规则，在一句话中说明对后续实验的启示")
    shared = dict(parent="overlap",parent_mse=parent["mse"],archived_model=c["model"],
                  archived_parent=c["parent"],measured=facts,revision=revised["revision"])

    def info(m):
        k = extra(m)
        return dict(model=m,feature=OPTIONS[k],signal=parent["signals"][k])

    if arm[0] == "J":
        pair = dict(shared,a=info(menu[0]),b=info(menu[1]))
        x = call("T01","forecast_global","同时预测 a 和 b 的全局指标与重拟合状态。字段前缀严格对应 a 或 b。"+PREDICT,
                 pair,**twin(GLOBAL),reason="预报依据")
        y = call("T01","forecast_regions","同时预测 a 和 b 的各层变化与次数。字段前缀严格对应 a 或 b。"+PREDICT,
                 pair,**twin(LOCAL),reason="预报依据")
    else:
        def single(m):
            return call("T01","forecast_single","只预测当前单个候选的全局指标、重拟合和各层变化。"+PREDICT,
                        dict(shared,target=info(m)),**GLOBAL,**LOCAL,reason="预报依据")
        x, y = map(single,menu)
    final = register(menu,arm[0],x,y)
    pick = call("T02","choose_experiment","从两项登记预报中选择一个要做的实验。优先选预计合格的，再选预计验证误差更低的。",
                dict(shared,candidates=[dict(info(m),forecast=final[m]) for m in menu]),
                chosen=menu,reason="说明依据")
    chosen = select(arm[2],final,parent["signals"],pick["chosen"])
    companion = c["fixed"] if c["stage"] == "T01" else c["model"]
    tested = {m:measurements(parent,get(m)) for m in (companion,chosen)}
    legal = [m for m,t in tested.items() if not t["failures"]] or ["overlap"]
    result = call("F","select_model","依照实际测量提交 eligible 中的一个模型。比较登记预报与实测并修正假设。",
                  dict(candidate=chosen,forecast=final[chosen],eligible=legal,
                       validation={m:get(m)["mse"] for m in ["overlap",companion,chosen]},
                       checks={m:signed(t) for m,t in tested.items()}),
                  artifact=legal,reason="选模理由",update="修订假设")
    require(len(records) == 5 and set(records) == set(models(c))-(set(menu)-{chosen}),"Fit budget")
    return dict(menu=menu,revision=revised["revision"],final=final,proposal=pick["chosen"],chosen=chosen,
                logical_fits=110,eligible=legal,artifact=result["artifact"])
