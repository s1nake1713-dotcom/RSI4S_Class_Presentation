"""Offline replay of the crossed memory verification and retesting experiment."""

import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory

HERE = Path(__file__).resolve().parent

STYLE = r'''
#reasons td:first-child,#opportunities td:first-child{font-weight:600}
#reasons td{font-size:14px}
#lesson .program{background:#eef4f6;color:var(--ink);white-space:pre-line;padding:10px 12px;overflow-wrap:anywhere;border-radius:8px}
#lesson .program strong{display:block;color:var(--sub);font-size:13px;margin-bottom:4px}
.cut{background:#f9ede7;color:#913d26;border-radius:6px;padding:4px 9px;font-size:14px;text-decoration:line-through}
#factors td,#factors th{text-align:center}
#factors td:first-child,#factors th:first-child{text-align:left}
#armDetail .item{overflow-wrap:anywhere}
'''

CONFIG = r'''
const data=JSON.parse(get('records').textContent), seeds=data.seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const titles={U0:'原文 · 禁止',U1:'原文 · 允许',V0:'核验 · 禁止',V1:'核验 · 允许'};
const keys=Object.keys(titles);
const stages=['两个因素','核对原因','首轮实验','第二轮实验','留出与复试','十组汇总'];
const tags={gain:'改善不足',mae:'MAE 超限',region:'子组退化',refit:'重拟合失败',unknown:'不确定'};
const count=(arr,test)=>arr.filter(test).length;
const ratio=(n,d)=>d?n+' / '+d:'—';
const mean=f=>seeds.reduce((a,s)=>a+f(s),0)/seeds.length;
let step=0, active='V1';
'''

SCENES = r'''
function truth(f){
  const codes=f.failures.map(c=>c.startsWith('region_')?'region':c);
  return ['gain','mae','region','refit'].filter(c=>codes.includes(c)).join('+');
}
const answer=(s,k,i)=>action(s,k,1)['reason_'+(i+1)];
const reasonText=code=>code.split('+').map(c=>tags[c]||c).join('、');
function reasonHits(s,k){
  return s.archive.failures.reduce((n,f,i)=>n+Number(truth(f)===answer(s,k,i)),0);
}
function factors(root,s){
  const top=panel(root,'同一批颗粒，两个独立开关','factors');
  add(top,'p','旧波段的失败未必会在新波段重演。我们把“如何记录失败”和“能否再次尝试”分开测试。新波段沿用已查看的开发划分。');
  const matrix=table(top,['给 Agent 的经验','不许复试旧失败','允许自选复试']);
  for(const [code,name] of [['U','U · 使用原始总结'],['V','V · 用验收数据重建事实']]){
    const tr=add(matrix,'tr');
    add(tr,'td',name);
    for(const digit of ['0','1']){
      const b=add(add(tr,'td'),'button',code+digit);
      b.setAttribute('aria-label','查看 '+code+digit+' 的第一轮提案');
      b.onclick=()=>{active=code+digit;go(2);};
    }
  }
  add(top,'p','四组都从旧任务未拒绝的候选中固定残差信号最强的一项。只有第二个实验名额可以用于复试。禁复试组从乱序菜单删去旧失败，保留其余项的相对顺序。','notice');
  const grid=div(root,'grid');
  grid.id='lesson';
  const raw=panel(grid,'U · 保留 Agent 总结');
  quote(raw,'旧波段经验',s.archive.lesson.lessons);
  const check=panel(grid,'V · 只替换事实段');
  const p=div(check,'program');
  add(p,'strong','程序根据旧验收记录生成');
  add(p,'span',s.archive.checked.lessons);
  const common=panel(root,'原样保留的限制和计划');
  quote(common,'适用范围',s.archive.lesson.limits);
  quote(common,'研究计划',s.archive.lesson.plan);
  add(common,'p','下一步查看模型实际填写的拒绝原因。即使输入已核验，模型仍可能读错。','small');
}
function reasons(root,s){
  const card=panel(root,'模型能说对上次为什么失败吗？','reasons');
  add(card,'p','左侧参照来自旧波段的验收记录。后四列来自各组 M00 的实际回答。多条原因必须全部匹配，同类子组错误只计一次。','small');
  const t=table(card,['原序 · 父模型 → 候选','验收参照',...keys]);
  s.archive.failures.forEach((f,i)=>{
    const tr=add(t,'tr'), code=truth(f);
    add(tr,'td',(i+1)+' · '+label(f.parent)+' → '+label(f.model));
    add(tr,'td',reasonText(code));
    for(const k of keys){
      const value=answer(s,k,i), hit=value===code;
      const cell=add(tr,'td',reasonText(value)+(hit?' ✓':' ×'),hit?'pass':'fail');
      cell.title='reason_'+(i+1)+' = '+value;
    }
  });
  const total=add(t,'tr','','chosen');
  add(total,'td','准确条数');
  add(total,'td','');
  for(const k of keys) add(total,'td',ratio(reasonHits(s,k),s.archive.failures.length));
  add(card,'p','✓ 表示填写的全部原因与记录一致。× 表示遗漏、多报或误判。这里只核对旧失败的原因，不给新实验打分。','small');
  const quotes=div(card,'dual');
  quote(quotes,'原始事实段',s.archive.lesson.lessons);
  quote(quotes,'核验后事实段',s.archive.checked.lessons);
  const history=panel(root,'逐条核对旧波段验收数据','archive');
  s.archive.failures.forEach((f,i)=>{
    const row=div(history,'item');
    add(row,'strong',(i+1)+' · '+label(f.parent)+' → '+label(f.model));
    add(row,'p',explanation(f.failures,f),'fail');
    add(row,'p','改善 '+sign(f.gain)+'　·　半个改善标准差 '+fmt(f.sd/2)+'　·　MAE × 100 增量 '+sign(f.mae100_increase),'small');
    const trace=details(row,'核对 M00 的原始字段 reason_'+(i+1));
    for(const k of keys) add(trace,'p',k+'　'+s.arms[k].calls[1]+'　'+answer(s,k,i));
  });
  criteria(history);
}
function showArm(target,s,k,i){
  target.replaceChildren();
  const p=proposal(s,k,i), n=node(s,k,i), parent=s.summary[p.parent], chosen=picked(s,k,i);
  const left=panel(target,k+' · '+titles[k]+'复试');
  add(left,'p','父模型　'+label(p.parent)+'　·　验证误差 '+fmt(parent.mse,3),'small');
  const fixed=p.full_rows.find(r=>r.model===p.anchor);
  add(left,'strong','固定　'+names[fixed.name]+'　'+fmt(parent.signals[fixed.name],3),'token');
  add(left,'p','第二项的乱序菜单。划线项在送入模型前被过滤，星号标出旧波段曾被拒的配置。','small');
  const menu=div(left,'menu');
  for(const r of p.full_rows.filter(r=>r.model!==p.anchor)){
    const old=prior(s,p,r.model), visible=p.rows.some(v=>v.model===r.model);
    const text=names[r.name]+(old?' *':'')+' '+fmt(parent.signals[r.name],3);
    add(menu,'span',text,!visible?'cut':r.model===p.explorer?'token':'tag');
  }
  const retried=Boolean(prior(s,p,p.explorer));
  const choice=p.rows.length===2?'仅剩一项，无选择余地。':'Task 从 '+(p.rows.length-1)+' 个备选项中选择。';
  add(left,'p',choice+(retried?'复试旧失败　':'选中其他配置　')+feature(p,p.explorer),'notice');
  add(left,'p','数值为各组特征与父模型折外残差的最大绝对相关。','small');
  if(i){
    const m=action(s,k,4);
    quote(left,'M01 · Meta 建议的备选项',m.focus);
    add(left,'p',s.arms[k].verified?'复核通过，Task 还收到判断“'+m.verdict+'”。':'复核未通过，Task 只收到备选建议和原始历史。','small');
  }else{
    const pred=action(s,k,2).forecast;
    const actual=s.summary[p.explorer].mse<parent.mse?'下降':'不降';
    add(left,'p','探索项相对父模型的误差方向　·　Task 预测'+pred+'，实测'+actual+'。');
  }
  quote(left,(i?'T02':'T01')+' · Task 提案依据',action(s,k,i?5:2).hypothesis);
  const right=panel(target,i?'验收并冻结配置':'验收并确定下一轮父模型');
  for(const m of [p.anchor,p.explorer]){
    const check=n.checks[m], e=check.evidence;
    const item=div(right,'item'), line=div(item,'line');
    add(line,'strong',label(m));
    add(line,'span',experimentStatus(s,k,i,m),check.failures.length?'fail':'pass');
    add(item,'p','验证误差 '+fmt(s.summary[m].mse,3)+'　·　改善 '+sign(e.mean)+'　·　门槛 '+fmt(e.sd/2),'small');
    if(check.failures.length) add(item,'p',explanation(check.failures,e),'fail');
    if(prior(s,p,m)) add(item,'p','旧波段曾拒绝该配置。新波段'+(check.failures.length?'再次拒绝。':'通过验收。'),'small');
  }
  const decision=n.state==='rollback'?'全部被拒，沿用父模型':n.state==='single'?'仅一项合格':
    (i?'Meta 在两项合格配置中选择':'取合格项中验证误差最低的配置');
  add(right,'p',decision+'　·　'+label(chosen),'notice');
  if(i) quote(right,'F · Meta 最终选择依据',action(s,k,6).reason);
  else{
    const m=action(s,k,4);
    quote(right,'M01 · Meta 建议的备选项',m.focus);
    quote(right,'M01 · 评议记录，仅供回看',m.next_instruction);
  }
  const trail=details(right,'核对截至本轮的决策与模型原话');
  for(const id of s.arms[k].calls.slice(0,i?7:5)){
    const c=s.calls[id];
    quote(trail,c.stage+' · '+id,Object.entries(c.action).map(([field,v])=>field+'　'+v).join('\n'));
  }
  criteria(right);
}
'''
RESULTS = r'''
function outcome(s,k){
  let rejectedCount=0, fixed=0, retried=0, passed=0, kept=0;
  for(const i of [0,1]){
    const p=proposal(s,k,i);
    fixed+=Number(rejected(s,k,i,p.anchor));
    rejectedCount+=count(p.pair,m=>rejected(s,k,i,m));
    if(prior(s,p,p.explorer)){
      retried++;
      passed+=Number(!rejected(s,k,i,p.explorer));
      kept+=Number(picked(s,k,i)===p.explorer);
    }
  }
  return {rejectedCount,fixed,second:rejectedCount-fixed,retried,passed,kept};
}
const opps=s=>data.opportunities.filter(r=>Number(r.seed)===s.seed);
const routeText={kept:'复试并保留',passed:'通过未选',failed:'复试被拒',filter:'被过滤',
  missed:'可选未选',absent:'未进菜单',unreached:'未到该父模型'};
function route(s,k,r){
  let state='unreached';
  for(const i of [0,1]){
    const p=proposal(s,k,i);
    if(p.parent!==r.parent) continue;
    if(p.explorer===r.model) return rejected(s,k,i,r.model)?'failed':picked(s,k,i)===r.model?'kept':'passed';
    if(p.rows.some(x=>x.model===r.model)) state='missed';
    else if(p.full_rows.some(x=>x.model===r.model)&&state!=='missed') state='filter';
    else if(state==='unreached') state='absent';
  }
  return state;
}
function scores(root,s){
  const a=panel(root,'冻结后揭晓　·　划分 '+s.seed+' 的新波段成绩','scores');
  add(a,'p','每组七个在线决策，等效拟合 '+s.arms.V1.logical_fits+' 次。初始留出误差 '+fmt(s.scores.base.mse)+'。','small');
  const t=table(a,['路径','原因答对','四项被拒','复试','复试通过','复试保留','冻结配置','留出误差']);
  for(const k of keys){
    const tr=add(t,'tr'), o=outcome(s,k);
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',ratio(reasonHits(s,k),s.archive.failures.length));
    add(tr,'td',ratio(o.rejectedCount,4));
    for(const name of ['retried','passed','kept']) add(tr,'td',o[name]);
    add(tr,'td',label(picked(s,k,1)));
    add(tr,'td',fmt(result(s,k),3));
  }
  add(a,'p','一轮中通过验收却未被保留，仍算合格。复试保留指当轮采用，下一轮可能再加特征。','small');
  const audit=panel(root,'哪些旧失败换波段后能通过？','opportunities');
  add(audit,'p','以下是独立诊断。对同一划分、同一父模型和同一候选，核对新波段的验收结果，不更改已冻结的选择。','small');
  const tableBody=table(audit,['父模型 → 候选','新波段验收',...keys]);
  for(const r of opps(s)){
    const tr=add(tableBody,'tr');
    add(tr,'td',label(r.parent)+' → '+label(r.model));
    add(tr,'td',r.failures.length?reasonText(truth(r)):'通过',r.failures.length?'fail':'pass');
    for(const k of keys){
      const observed=route(s,k,r);
      const color=['passed','kept'].includes(observed)?'pass':
        (observed==='failed'||(!r.failures.length&&['missed','filter'].includes(observed)))?'fail':'';
      add(tr,'td',routeText[observed],color);
    }
  }
  add(audit,'p','被过滤是菜单规则的结果。可选未选表示模型看到了候选却选了别项。若路径没有进入相应父模型，本轮就没有这次选择机会。','notice');
  add(audit,'p','通过训练验收的候选不一定能改善留出成绩，不能把错过的合格项直接换算成损失。','small');
}
const total=f=>seeds.reduce((a,s)=>a+f(s),0);
const avg=k=>mean(s=>result(s,k));
function paired(f){
  const ds=seeds.map(f), wins=count(ds,v=>v<0), ties=count(ds,v=>v===0);
  return [wins,ties,ds.length-wins-ties].join(' / ');
}
function totals(root){
  const summary=panel(root,'十个划分　·　经验核验与复试权限','totals');
  const n=total(s=>s.archive.failures.length);
  add(summary,'p','每组在十个划分共测试 40 个候选，Task 负责其中 20 个。原因答对按旧失败逐条核对，包含多项原因时须全部吻合。','small');
  const tableBody=table(summary,['路径','M00 原因答对','四项平均被拒','固定项被拒','第二项被拒','复试','复试通过','复试保留','留出均值 ↓']);
  for(const k of keys){
    const tr=add(tableBody,'tr');
    const sum=field=>total(s=>outcome(s,k)[field]);
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',ratio(total(s=>reasonHits(s,k)),n));
    add(tr,'td',fmt(sum('rejectedCount')/seeds.length,1));
    add(tr,'td',ratio(sum('fixed'),seeds.length*2));
    add(tr,'td',ratio(sum('second'),seeds.length*2));
    for(const field of ['retried','passed','kept']) add(tr,'td',sum(field));
    add(tr,'td',fmt(avg(k),3));
  }
  const recall=details(summary,'展开原因错误的构成');
  const causes=table(recall,['路径','回答不确定','明确多报的原因数','明确漏报的原因数','其中误报 MAE 超限']);
  for(const k of keys){
    const tr=add(causes,'tr');
    let extra=0, absent=0, mae=0, abstain=0;
    for(const s of seeds) s.archive.failures.forEach((f,i)=>{
      const val=answer(s,k,i), exact=truth(f).split('+');
      if(val==='unknown'){abstain++;return;}
      const stated=val.split('+');
      extra+=count(stated,x=>!exact.includes(x));
      absent+=count(exact,x=>!stated.includes(x));
      if(stated.includes('mae')&&!exact.includes('mae')) mae++;
    });
    for(const value of [k,abstain,extra,absent,mae]) add(tr,'td',value);
  }
  add(recall,'p','不确定计为整题错误，单列处理。多报与漏报按原因逐项计数，同一题可以同时发生两种错误。','small');
  add(summary,'p','不搜索的参照　·　初始模型 '+fmt(mean(s=>s.scores.base.mse),3)+'　·　固定总量加同层共掺 '+fmt(mean(s=>s.scores['loading+overlap'].mse),3)+'　·　内部留出 MSE × 1000，越低越好。','small');
  const changes=panel(root,'每次只改变一个因素');
  const diffs=table(changes,['因素','路径差','原因答对数差','平均拒绝数差','平均留出差','留出胜 / 平 / 负']);
  for(const [a,b,factor] of [['V0','U0','核验 · 禁止复试'],['V1','U1','核验 · 允许复试'],
                             ['U1','U0','允许复试 · 原文'],['V1','V0','允许复试 · 核验']]){
    const tr=add(diffs,'tr');
    add(tr,'td',factor);
    add(tr,'td',a+' 减 '+b);
    add(tr,'td',total(s=>reasonHits(s,a)-reasonHits(s,b)));
    add(tr,'td',sign(mean(s=>outcome(s,a).rejectedCount-outcome(s,b).rejectedCount)));
    add(tr,'td',sign(avg(a)-avg(b)));
    add(tr,'td',paired(s=>result(s,a)-result(s,b)));
  }
  add(changes,'p','原因答对数越多越好。拒绝数与留出误差的负差值表示前一组更低。两轮路径可能分叉，最终差异包含后续决策的影响。','small');
  const diagnostics=panel(root,'复试规则会错过多少可通过的候选？','opportunityTotals');
  const all=seeds.flatMap(s=>opps(s).map(r=>({s,r})));
  const pass=all.filter(x=>!x.r.failures.length);
  add(diagnostics,'p','按划分、父模型和候选核对的 '+all.length+' 项旧失败中，'+pass.length+' 项在新波段可通过验收。下面仅统计这 '+pass.length+' 项的去向。','notice');
  const groups=table(diagnostics,['路径','复试保留','通过未选','被过滤','可选未选','未到父模型或未进菜单']);
  for(const k of keys){
    const tr=add(groups,'tr');
    add(tr,'td',k+' · '+titles[k]);
    for(const statuses of [['kept'],['passed'],['filter'],['missed'],['unreached','absent']]){
      add(tr,'td',count(pass,({s,r})=>statuses.includes(route(s,k,r))));
    }
  }
  const cases=table(diagnostics,['划分','旧失败的新增特征','原文 · 允许','核验 · 允许','核验 · 允许减禁止的留出差']);
  for(const {s,r} of pass){
    const tr=add(cases,'tr');
    const btn=add(add(tr,'td'),'button',String(s.seed));
    btn.dataset.target=String(s.seed);
    btn.onclick=()=>{get('seed').value=String(s.seed);active='V1';go(3);};
    add(tr,'td',names[r.model.split('+').find(f=>!r.parent.split('+').includes(f))]);
    for(const k of ['U1','V1']) add(tr,'td',routeText[route(s,k,r)]);
    add(tr,'td',sign(result(s,'V1')-result(s,'V0')));
  }
  add(diagnostics,'p','点上表的划分号可回看第二轮。最后一列比较两条路径实际提交的模型，未被选中的复试项没有额外留出评分。','small');
  const jump=div(diagnostics,'row');
  add(jump,'span','查看逐项记录','small');
  for(const s of seeds){
    const b=add(jump,'button',String(s.seed));
    b.setAttribute('data-seed',String(s.seed));
    b.onclick=()=>{get('seed').value=String(s.seed);go(4);};
  }
}
'''

def _page() -> str:
    """Keep the memory study's layout, shared replay primitives, and controls."""
    template = memory.PAGE

    def fragment(start, end):
        left = template.index(start)
        return template[left:template.index(end, left)]

    header = template[:template.index("const seeds=")]
    header = header.replace("</style>", STYLE + "</style>")
    header = header.replace("跨波段实验记忆", "失败经验与复试")
    header = header.replace("换一个波段，记住过去的失败能减少无效尝试吗？", "记准失败原因后，哪些实验值得重试？")
    base = fragment("const fmt=", "let step=") + fragment("function add(", "function archive(")
    rounds = fragment("function round(", "function slots(")
    rounds = rounds.replace("固定最强项，比较第二个实验名额", "固定未被拒的最强项，比较第二项")
    rounds = rounds.replace("R 的第二项由规则确定。", "固定项只在未被旧波段拒绝的候选中选择。")
    navigation = template[template.index("const nav=stages.map"):]
    navigation = navigation.replace("['查看经验','进入新波段'", "['核对回答','进入新波段'")
    navigation = navigation.replace("[archive,lesson,round,round,scores,totals]", "[factors,reasons,round,round,scores,totals]")
    return "".join((header, CONFIG, base, SCENES, rounds, RESULTS, navigation))


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf-8"))
    if sorted(s["seed"] for s in records["seeds"]) != list(range(30, 40)) or records.get("failures"):
        raise ValueError("Expected ten complete splits (30–39)")
    archived = [(s["seed"], r["parent"], r["model"]) for s in records["seeds"]
                for r in s["archive"]["failures"]]
    tested = [(r["seed"], r["parent"], r["model"]) for r in records["opportunities"]]
    if sorted(archived) != sorted(tested):
        raise ValueError("Cross-band opportunity records do not match archived failures")
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _page().replace("__PAYLOAD__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE / "evidence" / "trial.json")
    parser.add_argument("--out", type=Path, default=HERE / "demo.html")
    parser.add_argument("--check", action="store_true", help="Compare against the current replay without writing.")
    args = parser.parse_args()
    output = build(args.trial).encode("utf-8")
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != output:
            parser.error(f"Missing or stale replay: {args.out}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(output)


if __name__ == "__main__":
    main()
