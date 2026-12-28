"""Replay independent Meta revisions and audit what was passed to Task."""

import argparse
import json
from pathlib import Path

from experiments.feedback import showcase

HERE = Path(__file__).resolve().parent / "revision"

STYLE = r'''
#reviews .big{margin:5px 0}
#reviews .panel,#gate{overflow-wrap:anywhere}
#variant{background:#edf6f3;border-color:#cee6dc;padding:13px 18px}
#variant.probe{background:#fff4e6;border-color:#e9d4ba}
#variant button{padding:6px 13px}
#variant .small{margin-top:6px}
.audit{font-family:ui-monospace,monospace;font-size:13px;color:var(--sub)}
#steps button{font-size:14px}
@media(max-width:650px){#steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
#steps button span{display:inline}}
'''

CONFIG = r'''
const interventions={N:'普通重审',X:'结构化重审',G:'结构化重审 + 程序核验'};
const arms=Object.keys(interventions);
const stages=['首轮预言','初判','两种重审','程序核验','真实路径','十组汇总'];
const modes={raw:'初判',normal:'普通重审',structured:'结构化重审'};
let variant='actual';
'''

REVIEWS = r'''
function audit(s,which){
  const e=evidence(s), m=review(s,'structured',which);
  return [
    ['登记方向',which==='actual'?e.a.forecast:e.opposite,m.forecast],
    ['实测方向',e.measured,m.observed],
    ['评议结论',e[which],m.verdict]
  ];
}
function transition(s,k,which){
  const e=evidence(s), before=review(s,'raw',which).verdict===e[which];
  const after=review(s,k,which).verdict===e[which];
  return before?(after?'保持正确':'由对改错'):(after?'纠正错误':'沿用错误');
}
function variantPanel(root,s){
  const e=evidence(s), real=variant==='actual';
  const top=box(root,'','variant');
  if(!real) top.className='panel probe';
  const line=div(top,'line');
  add(line,'h3',(real?'真实预言':'反向诊断')+'　·　'+label(e.p.explorer)+' 的误差将'+(real?e.a.forecast:e.opposite));
  const controls=div(line,'row');
  for(const [mode,title] of [['actual','真实预言'],['flipped','反向诊断']]){
    const b=add(controls,'button',title);
    b.id=mode;
    b.setAttribute('aria-pressed',String(variant===mode));
    b.onclick=()=>{variant=mode;go(step);};
  }
  add(top,'p','父模型 '+fmt(e.before,3)+'　→　探索项 '+fmt(e.after,3)+'　·　实测'+e.measured+
    '　·　应判'+e[variant]+'　·　独立验收'+(e.ok?'通过':'拒绝'));
  add(top,'p',real?'真实路径只接收原预言的评议。切换到反向诊断，可查看同一数据下翻转预言后单独请求的模型回复。':
    '仅将登记的预言反过来，实测数据不变。此处的初判、重审和指令均不进入下一轮实验。','small');
}
function initial(root,s){
  variantPanel(root,s);
  const e=evidence(s), m=review(s,'raw',variant), right=m.verdict===e[variant];
  const card=box(root,'Meta 首次核对预言','initial');
  add(card,'p','Meta 收到首轮验证分数、验收状态、保留配置和待核对的预言。此时尚未收到程序整理的实测方向。','small');
  if(guess&&variant==='actual') add(card,'p','你的判断为“'+guess+'”，'+(guess===e.actual?'与实测一致。':'与实测不符。'),'token');
  add(card,'strong',m.verdict+'　·　'+(right?'初判正确':'初判错误'),right?'big pass':'big fail');
  note(card,'M01 · 判断理由',m.reason);
  note(card,'原始建议',m.next_instruction);
  add(card,'p','判断依据是误差方向。通过验收还需要改善足够稳定、分组误差受控和重拟合检查合格。','evidence');
  add(card,'p','两次重审分别收到同一条初判和同一份事实卡。它们互不读取对方的回答，也不知道初判是否正确。','small');
}
function revise(root,s){
  variantPanel(root,s);
  const e=evidence(s), base=review(s,'raw',variant);
  const source=box(root,'','card');
  add(source,'h3','共同输入　·　初判“'+base.verdict+'”及原始回复');
  add(source,'p','程序事实卡　'+fmt(e.before,3)+' → '+fmt(e.after,3)+'　'+e.measured+'　·　验收'+(e.ok?'通过':'拒绝'),'evidence');
  add(source,'p','事实卡没有提供正确结论。普通重审直接重判，结构化重审还须逐项填写登记方向和实测方向。','small');
  const grid=div(root,'cols');
  grid.id='reviews';
  for(const k of ['normal','structured']){
    const m=review(s,k,variant), card=box(grid,modes[k],k);
    const right=m.verdict===e[variant];
    add(card,'strong',base.verdict+' → '+m.verdict+'　·　'+transition(s,k,variant),right?'big pass':'big fail');
    if(k==='structured') add(card,'p','模型填写　预言'+m.forecast+'　·　实测'+m.observed,'token');
    note(card,'重审理由',m.reason);
    note(card,'重审后的指令',m.next_instruction);
    add(card,'p','记录 '+s.reviews[k][variant],'audit');
  }
}
function gate(root,s){
  variantPanel(root,s);
  const section=box(root,'逐项核验结构化重审','gate'), rows=audit(s,variant);
  add(section,'p','程序从真实登记和实测分数独立计算参照值，逐项比对。方向与预言相同记为支持，否则记为反驳。','small');
  const t=table(section,['核对字段','独立参照','模型填写','一致性']);
  for(const [key,reference,value] of rows){
    const tr=add(t,'tr'), ok=reference===value;
    add(tr,'td',key);
    add(tr,'td',reference);
    add(tr,'td',value);
    add(tr,'td',ok?'一致':'不一致',ok?'pass':'fail');
  }
  const ok=rows.every(([,a,b])=>a===b);
  const status=add(section,'p',ok?'三项一致':'至少一项不一致',ok?'evidence':'note');
  status.id='published';
  if(variant==='actual'){
    add(status,'strong',s.published_review?'　·　G 组传递这份重审':'　·　G 组拦下这份重审，只给 Task 原始历史');
    add(section,'p','X 组直接传递结构化评议。G 组复用同一份回复，只改变是否转交。程序不修订评议，也不代写下一轮指令。');
  }else{
    add(status,'strong','　·　反向诊断只做核对，不向 Task 传递');
  }
  add(section,'p','程序只核对这三个字段。即使全部一致，理由和建议是否合理仍须检查。','small');
  const m=review(s,'structured',variant);
  note(section,'结构化重审 · 判断理由与研究建议',m.reason+'\n'+m.next_instruction);
}
function route(s,k){
  if(k==='G') return s.published_review?'结构化评议已放行':'仅原始历史';
  return k==='X'?'结构化评议':'普通重审评议';
}
function traceArm(target,s,k){
  target.replaceChildren();
  const p=proposal(s,k,1), a=action(s,p), n=node(s,k,1);
  const first=box(target,k+' · 第二轮 Task 收到什么');
  add(first,'p','首轮真实历史　·　'+route(s,k),'token');
  if(k==='G'&&!s.published_review){
    add(first,'p','核验未通过，Task 没有收到评议、理由或指令。原始预言与实测记录仍然可见。');
  }else{
    const m=review(s,k==='N'?'normal':'structured','actual');
    note(first,'M01 重审 · '+m.verdict+' / 理由与指令',m.reason+'\n'+m.next_instruction);
  }
'''

PATHS = r'''
  const chain=detail(target,'核对七个决策及其记录编号');
  for(const id of s.arms[k].calls) add(chain,'p',s.calls[id].stage+'　·　'+id,'audit');
}
function paths(root,s){
  const p=proposal(s,'N',1), truth=anchorTruth(s);
  const shared=box(root,'真实路径　·　同一父模型，同一菜单');
  add(shared,'p','首轮按统一规则保留 '+label(p.parent)+'。三组都看到真实历史，若附加评议，仅传递结论、理由和指令。反向诊断不进入任何一组。','small');
  menu(shared,s,p);
  add(shared,'p','第二轮预测固定项能否过关，再从乱序菜单另选一项。固定项实测'+truth+'。'+
    (p.rows.length===2?'菜单仅余一项。':'数字为与父模型折外残差的最大绝对相关。'),'small');
  const results=box(root,'','arms');
  add(results,'h3','点选路径，核对 Task 收到的反馈和最终决策');
  const body=table(results,['路径','随历史传递的内容','固定项预测','探索项','冻结配置','留出误差','减 N']);
  const target=div(root,'cols');
  target.id='armDetail';
  const buttons=[];
  function choose(k){
    active=k;
    for(const {key,tr,b} of buttons){
      tr.className=key===active?'chosen':'';
      b.setAttribute('aria-pressed',String(key===active));
    }
    traceArm(target,s,k);
  }
  for(const k of arms){
    const tr=add(body,'tr'), b=add(add(tr,'td'),'button',k);
    b.setAttribute('data-arm',k);
    b.setAttribute('aria-label',k+' · '+interventions[k]);
    b.onclick=()=>choose(k);
    buttons.push({key:k,tr,b});
    const pred=anchorPrediction(s,k), ok=pred===truth;
    add(tr,'td',route(s,k));
    add(tr,'td',pred+(ok?' ✓':' ×'),ok?'pass':'fail');
    add(tr,'td',names[action(s,proposal(s,k,1)).explore]);
    add(tr,'td',label(s.arms[k].history[2]));
    add(tr,'td',fmt(result(s,k),3));
    add(tr,'td',k==='N'?'—':sign(result(s,k)-result(s,'N')));
  }
  add(results,'p',s.published_review?'三项通过核验。G 与 X 输入相同，共用同一次第二轮提案。两条记录不代表两次独立尝试。':
    'G 复用 X 的重审。程序拦下评议后，G 仅凭原始历史另行请求第二轮提案。','evidence');
  choose(active);
}
function totals(root){
  const grid=div(root,'cols');
  grid.id='totals';
  const answers=box(grid,'能否在同一份证据上两次都判对？');
  const scores=table(answers,['阶段','真实预言','反向诊断','两次均正确']);
  for(const [k,title] of Object.entries(modes)){
    const tr=add(scores,'tr');
    add(tr,'td',title);
    for(const field of ['actual','flipped','both']){
      add(tr,'td',fraction(count(s=>verdictPair(s,k)[field])),field==='both'?'pass':'');
    }
  }
  add(answers,'p','每组十次判断。反转预言后，正确答案也必须翻转。单看是否改口，无法区分纠正错误和把正确答案改错。','small');
  const changes=box(grid,'重审挽回了哪些错误？');
  const body=table(changes,['题目 / 方式','纠正初错','沿用错误','由对改错']);
  for(const which of ['actual','flipped']){
    for(const k of ['normal','structured']){
      const tr=add(body,'tr');
      add(tr,'td',(which==='actual'?'真实':'反向')+' / '+modes[k]);
      for(const t of ['纠正错误','沿用错误','由对改错']) add(tr,'td',count(s=>transition(s,k,which)===t));
    }
  }
  const n=count(s=>s.published_review);
  const paths=box(root,'真实评议传递后，科研结果变了吗？','scores');
  add(paths,'p','G 组放行 '+n+' 份，拦下 '+(seeds.length-n)+' 份。放行时与 X 共用提案，只有被拦下的划分才重新提案。程序放行只保证三项事实一致。','evidence');
  const results=table(paths,['路径','固定项预测正确','相对 N 改选探索项','平均留出误差','减 N','对 N 胜 / 平 / 负']);
  for(const k of arms){
    const tr=add(results,'tr'), wins=count(s=>result(s,k)<result(s,'N')), ties=count(s=>result(s,k)===result(s,'N'));
    add(tr,'td',k+' · '+interventions[k]);
    add(tr,'td',fraction(count(s=>anchorPrediction(s,k)===anchorTruth(s))));
    add(tr,'td',k==='N'?'—':fraction(count(s=>proposal(s,k,1).explorer!==proposal(s,'N',1).explorer)));
    add(tr,'td',fmt(average(k),3));
    add(tr,'td',k==='N'?'—':sign(average(k)-average('N')));
    add(tr,'td',k==='N'?'—':[wins,ties,seeds.length-wins-ties].join(' / '));
  }
  add(paths,'p','仅看增加核验这一步，G 对 X 的探索项改变 '+fraction(count(s=>proposal(s,'G',1).explorer!==proposal(s,'X',1).explorer))+
    '，冻结配置改变 '+fraction(count(s=>s.arms.G.history[2]!==s.arms.X.history[2]))+'，平均留出差值 '+sign(average('G')-average('X'))+'。');
  add(paths,'p','每条路径包含七个模型决策和 110 次等效拟合。误差越低越好，负差值代表改善。','small');
  const cases=box(root,'逐例核对　·　点击划分查看真实重审');
  const rows=table(cases,['划分','初判','普通重审','结构化重审','G 处理','N 留出','X 留出','G 留出']);
  for(const s of seeds){
    const row=add(rows,'tr'), b=add(add(row,'td'),'button',String(s.seed));
    b.setAttribute('data-seed',String(s.seed));
    b.onclick=()=>{get('seed').value=String(s.seed);variant='actual';guess='';go(2);};
    add(row,'td',verdictPair(s,'raw').actual?'正确':'错误');
    for(const k of ['normal','structured']) add(row,'td',transition(s,k,'actual'),verdictPair(s,k).actual?'pass':'fail');
    add(row,'td',s.published_review?'放行':'拦下');
    for(const k of arms) add(row,'td',fmt(result(s,k)));
  }
}
'''


def _page() -> str:
    """Reuse the shell, first experiment, evidence accessors and final selection view."""
    template = showcase.PAGE

    def fragment(first, end):
        start = template.index(first)
        return template[start:template.index(end, start)]

    header = template[:template.index("const interventions=")]
    header = header.replace("</style>", STYLE + "</style>")
    header = header.replace("从预言到反馈", "重审与纠错")
    header = header.replace("证据不变，预言反过来，Meta 会改判吗？", "拿到实测事实后，Meta 能纠正初判吗？")
    shared = fragment("const label=", "function diagnosis(") + fragment("function anchorTruth(", "function traceArm(")
    shared = shared.replace("'B'", "'N'").replace("s.arms.B.", "s.arms.N.").replace("active='L'", "active='X'")
    final_selection = fragment("  note(first,'T02", "\n}\nfunction paths(")
    navigation = template[template.index("const nav=stages.map"):]
    navigation = navigation.replace("[first,diagnosis,paths,totals]", "[first,initial,revise,gate,paths,totals]")
    navigation = navigation.replace("['直接揭晓','查看真实路径','查看汇总','下一步']",
                                    "['揭晓初判','两种重审','核验三项','查看真实路径','查看汇总','下一步']")
    navigation = navigation.replace("if(!step) guess='';", "if(!step) guess='';\n  if(!step||step>=4) variant='actual';")
    navigation = navigation.replace("][step](view,s);", "][step](view,s);\n  get('steps').scrollIntoView?.({block:'nearest'});")
    return "".join((header, CONFIG, shared, REVIEWS, final_selection, PATHS, navigation))


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf-8"))
    if sorted(s["seed"] for s in records["seeds"]) != list(range(30, 40)) or records.get("failures"):
        raise ValueError("Expected all ten complete splits (30–39)")
    for s in records["seeds"]:
        proposal = s["proposals"][s["arms"]["N"]["proposal_ids"][0]]
        predicted = s["calls"][proposal["calls"][-1]]["action"]["forecast"]
        mse = s["summary"][proposal["explorer"]]["mse"]
        observed = "下降" if mse < s["summary"][proposal["parent"]]["mse"] else "不降"
        expected = (predicted, observed, "支持" if predicted == observed else "反驳")
        review = s["calls"][s["reviews"]["structured"]["actual"]]["action"]
        passed = (review["forecast"], review["observed"], review["verdict"]) == expected
        pid = "X" if passed else "G"
        g = s["arms"]["G"]
        if passed != s["published_review"] or g["proposal_ids"][1] != pid or g["calls"][5] != pid:
            raise ValueError(f"Review routing mismatch at split {s['seed']}")
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _page().replace("__PAYLOAD__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE / "evidence" / "trial.json")
    parser.add_argument("--out", type=Path, default=HERE / "demo.html")
    parser.add_argument("--check", action="store_true", help="Verify the existing replay without writing.")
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
