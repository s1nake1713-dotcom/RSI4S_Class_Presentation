"""Four memory channels. All target predictions and ranking decisions are fresh contexts."""
from experiments.ablation.design import require
from experiments.calibration.policy import SITES, site
from experiments.grounding.design import measurements
from experiments.ranking.design import GLOBAL, HEADER, LOCAL, PREDICT, signed
from experiments.starter.run import tool, OPTIONS
from .policy import (FACTORS, SCOPES, EFFECTS, extra, models, offered, register, select,
                     history_card, hypothesis)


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
    revised = call("M01","revise_claim","根据裁决和实测提出一条可以由下一次实验检验的假设。选择新增的特征、影响范围和误差变化方向。依据另填。",
                   dict(card,review=review,decision=site(c["pred"],check["failures"])),
                   factor=list(FACTORS),scope=list(SCOPES),effect=list(EFFECTS),basis="说明依据")
    revision = hypothesis(c,revised)
    history = history_card(arm[0],c,facts,revised)
    current = dict(parent="overlap",parent_mse=parent["mse"])

    def info(m):
        k = extra(m)
        return dict(model=m,feature=OPTIONS[k],signal=parent["signals"][k])

    def single(m):
        return call("T01","forecast_single","只预测当前单个候选的全局指标、重拟合和各层变化。"+PREDICT,
                    dict(current,history=history,target=info(m)),**GLOBAL,**LOCAL,reason="预报依据")
    x, y = map(single,menu)
    final = register(menu,"I",x,y)
    pick = call("T02","choose_experiment","从两项登记预报中选择一个要做的实验。优先选预计合格的，再选预计验证误差更低的。",
                dict(current,candidates=[dict(info(m),forecast=final[m]) for m in menu]),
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
    return dict(menu=menu,revision=revision,history=history,final=final,proposal=pick["chosen"],chosen=chosen,
                logical_fits=110,eligible=legal,artifact=result["artifact"])
