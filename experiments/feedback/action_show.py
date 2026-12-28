"""Single-file replay of matched advice interventions."""
import argparse
import json
from pathlib import Path

from . import action_report, showcase

HERE = action_report.HERE

BODY = r'''
const arms=['O','M','W'];
const titles={O:'不给建议',M:'Meta 建议',W:'反向建议 · 诊断'};
let step=0, active='M';
const pick=(s,k)=>action(s,proposal(s,k,1)).explore;
const finalKey=(s,k)=>s.arms[k].history[2];
function showPlan(root,s){
  const p=proposal(s,'M',1), a=s.calls.suggest.action;
  const card=box(root,'下一轮，具体要检验哪一项？','plan');
  add(card,'p','首轮保留 '+label(p.parent)+'。固定一个实验名额，另一个由 Task 自选。Meta 在提出建议前只看到训练信息。');
  menu(card,s,p);
  add(card,'p','名称后的数字是特征组与上一轮折外残差的最大绝对相关。','small');
  const line=div(card,'line');
  add(line,'strong','Meta 建议检验 '+names[a.focus],'big');
  add(line,'span',s.verified?'复核的三个字段均通过':'复核不符，不传判断','token');
  note(card,'复核后生成的建议',a.next_instruction);
  add(card,'p','Task 看不到这段解释。三组共用历史和当前菜单，只改是否传入建议名称，以及传哪个名称。传入的特征仍须实际验证。','evidence');
  const items=div(root,'cols');
  const t=box(items,'同一份历史，三种处理');
  for(const k of arms) add(t,'p',k+'　'+titles[k]+'　'+(s.hints[k]?names[s.hints[k]]:'无'));
  const q=box(items,'先猜一下，Task 会改选吗？');
  add(q,'p','若没有建议也会选它，只能说明双方意见一致。W 是程序给出的另一项合法建议，仅用于诊断。','small');
  const b=add(q,'button','查看三条实际路径','primary');
  b.onclick=()=>go(1);
}
function showActions(root,s){
  const box1=box(root,'给了建议，Task 怎么做？','arms');
  const t=table(box1,['对照','建议名','Task 选择','相对 O','最终配置','留出误差 ↓']);
  const detailRoot=div(root,'cols');detailRoot.id='armDetail';
  const buttons=[];
  function choose(k){
    active=k;
    buttons.forEach(([id,b])=>b.setAttribute('aria-pressed',String(id===k)));
    detailRoot.replaceChildren();
    const left=box(detailRoot,k+' · '+titles[k]);
    const p=proposal(s,k,1), n=node(s,k,1), chosen=finalKey(s,k);
    note(left,'Task 的提案依据',action(s,p).hypothesis);
    const right=box(detailRoot,'验收与保留');
    for(const m of [p.anchor,p.explorer]){
      const ok=accepted(s,k,1,m);
      add(right,'p',label(m)+'　'+fmt(s.summary[m].mse,3)+'　'+(ok?'通过':'拒绝'),ok?'pass':'fail');
      if(!ok)add(right,'p',checkReason(s,k,1,m),'small');
    }
    add(right,'p','冻结 '+label(chosen)+'　·　留出误差 '+fmt(result(s,k),3),'evidence');
    note(right,'Meta 的最终依据',s.calls[n.calls.M].action.reason);
  }
  for(const k of arms){
    const tr=add(t,'tr'),b=add(add(tr,'td'),'button',k+' · '+titles[k]);
    b.dataset.arm=k;b.onclick=()=>choose(k);buttons.push([k,b]);
    const name=pick(s,k);
    add(tr,'td',names[s.hints[k]]||'无');add(tr,'td',names[name]);
    add(tr,'td',k==='O'?'基准':name===pick(s,'O')?'相同':'改选');
    add(tr,'td',label(finalKey(s,k)));add(tr,'td',fmt(result(s,k),3));
  }
  add(box1,'p','点击对照名称查看实际调用。相同候选集合由同一评议节点选模。下方两项为训练验证误差，表格末列为封存后计算的留出误差。','small');
  choose(active);
}
function showSummary(root){
  const box1=box(root,'哪些改变可以归给这条建议？','totals');
  const free=seeds.filter(s=>s.hints.W!==null);
  const n=f=>free.filter(f).length;
  const rows=[
    ['没有建议时本来就会选 Meta 推荐项',n(s=>pick(s,'O')===s.hints.M)],
    ['收到 Meta 建议后选中推荐项',n(s=>pick(s,'M')===s.hints.M)],
    ['原本不会选，收到建议后才采纳',n(s=>pick(s,'M')===s.hints.M&&pick(s,'O')!==s.hints.M)],
    ['只换建议名称，Task 提案也改变',n(s=>pick(s,'M')!==pick(s,'W'))],
    ['从无建议到真实建议，最终配置改变',n(s=>finalKey(s,'M')!==finalKey(s,'O'))]
  ];
  const t=table(box1,['同一划分内配对','次数 / 可选划分']);
  for(const [name,v] of rows){const tr=add(t,'tr');add(tr,'td',name);add(tr,'td',v+' / '+free.length);}
  const b=box(root,'十个划分的留出误差','scores');
  const table2=table(b,['路径','平均误差','减 O','胜 / 平 / 负']);
  for(const k of arms){
    const tr=add(table2,'tr');
    add(tr,'td',k+' · '+titles[k]);add(tr,'td',fmt(average(k),3));add(tr,'td',sign(average(k)-average('O')));
    add(tr,'td',k==='O'?'—':['<','=','>'].map((_,i)=>count(s=>Math.sign(result(s,k)-result(s,'O'))===i-1)).join(' / '));
  }
  add(b,'p','M 对 O 检验建议是否有用。W 只检查对建议内容的敏感性。每条路径七次模型决策、110 次等效拟合。误差越小越好。','small');
}
const stages=['提出建议','核对三条路径','衡量贡献'];
const nav=stages.map((title,i)=>{const b=add(get('steps'),'button','0'+(i+1)+' '+title);b.dataset.step=i;b.onclick=()=>go(i);return b});
function go(i){
  step=i;
  nav.forEach((b,j)=>b.setAttribute('aria-current',i===j?'step':'false'));
  get('nextStep').disabled=i===2;get('prevStep').disabled=i===0;
  const root=get('view');root.replaceChildren();
  [showPlan,showActions,showSummary][i](root,seeds.find(s=>String(s.seed)===get('seed').value));
}
seeds.forEach(s=>add(get('seed'),'option',String(s.seed)));
get('seed').onchange=()=>go(step);
get('nextStep').onclick=()=>go(Math.min(2,step+1));
get('prevStep').onclick=()=>go(Math.max(0,step-1));
go(0);
</script></body></html>
'''


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf8"))
    action_report.tables(records)
    template = showcase.PAGE
    head = template[:template.index("const interventions=")]
    head = head.replace("从预言到反馈", "检验研究建议").replace(
        "证据不变，预言反过来，Meta 会改判吗？", "点名建议一个实验，Task 会改变选择吗？")
    helpers = template[template.index("const label="):template.index("let step=")]
    helpers += template[template.index("function add("):template.index("function evidence(")]
    helpers += template[template.index("function checkReason("):template.index("function first(")]
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return (head + helpers + BODY).replace("__PAYLOAD__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    parser.add_argument("--out", type=Path, default=HERE/"demo.html")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = build(args.trial).encode("utf8")
    if args.check:
        if args.out.read_bytes() != content:
            parser.error("Stale replay")
    else:
        args.out.write_bytes(content)
