"""Build an offline, read-only classroom replay of the feedback experiment."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>MAT_05 · 从预言到反馈</title>
<style>
:root{--ink:#102f41;--sub:#506674;--line:#d5e1e3;--mint:#e4f4ee;--sea:#006b62;--rust:#9f371e;--peach:#fdf0e9}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f5;color:var(--ink);font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
.wrap,main{width:min(1200px,94vw);margin:auto}
header{background:var(--ink);color:white;border-bottom:4px solid #47bfaa;padding:22px 0}
h1,h2,h3,p,blockquote{margin:0}
h1{font-size:clamp(23px,2.45vw,33px);line-height:1.35}
h2{font-size:clamp(20px,1.8vw,24px)}
h3{font-size:17px}
small,.small,summary,footer{font-size:14px;color:var(--sub)}
.line,.tools,#steps,.row,.menu{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.line{justify-content:space-between}
.kicker{font:bold 13px ui-monospace,monospace;letter-spacing:.12em;color:#85e6d4;margin-bottom:8px}
header label{font-weight:600;white-space:nowrap}
button,select{font:inherit;color:var(--ink);cursor:pointer;border:1px solid #bbccd2;background:white;border-radius:8px;padding:7px 12px}
button:hover:not(:disabled),select:hover{background:var(--mint);border-color:var(--sea);color:var(--sea)}
button:disabled{cursor:default;opacity:.5}
:focus-visible{outline:3px solid #d77d43;outline-offset:3px}
.tools{padding:16px 0}
#steps{flex:1;gap:5px;flex-wrap:nowrap}
#steps button{flex:1;font-size:15px;font-weight:600;padding:9px 4px;border:0;background:#e3eae9;color:var(--sub)}
#steps [aria-current=step]{background:var(--ink);color:white}
.primary,button[aria-pressed=true]{font-weight:600;background:var(--sea);border-color:var(--sea);color:white}
#view,.stack{display:grid;gap:14px;min-width:0}
.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.panel{padding:18px 21px;border:1px solid var(--line);border-radius:13px;background:white;min-width:0}
.panel>*+*,details>*+*{margin-top:10px}
.panel h2+.small{margin-top:4px}
.evidence{background:var(--mint);border-left:4px solid var(--sea);border-radius:6px;padding:10px 14px}
.pass{color:var(--sea);font-weight:650}
.fail{color:var(--rust);font-weight:650}
.note{background:var(--peach);color:var(--rust);padding:8px 12px;border-radius:7px}
.tag,.token{font-size:14px;border-radius:5px;padding:4px 8px}
.tag{background:#eff3f5}
.token{background:var(--mint);color:var(--sea);font-weight:bold}
.big{display:block;font-size:clamp(23px,2.1vw,30px);line-height:1.35}
blockquote{padding:10px 14px;font-size:15px;background:#f7f5ee;color:#554326;border-radius:8px;overflow-wrap:anywhere;white-space:pre-line}
blockquote strong{font-size:13px;color:#805510;display:block;margin-bottom:3px}
summary{cursor:pointer;font-weight:600}
.scroll{overflow-x:auto;min-width:0}
table{width:100%;border-collapse:collapse;font-size:15px;text-align:right;white-space:nowrap}
td,th{padding:9px 7px;border-bottom:1px solid var(--line)}
th{color:var(--sub);font-size:14px;font-weight:500}
td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
td button{font-size:14px;min-width:42px;padding:5px 10px}
tr.chosen{background:#f2faf7}
.bar{display:grid;grid-template-columns:minmax(5em,max-content) 1fr auto;gap:10px;align-items:center;font-size:15px}
.track{background:#e8eeef;border-radius:5px;overflow:hidden;height:13px;min-width:24px}
.fill{background:#738b95;height:100%}
.fill.accent{background:var(--sea)}
.pair{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center}
.verdict{padding:12px;border-radius:9px;background:#f2f6f6}
.arrow{font-size:23px;color:var(--sub)}
#guess .row{gap:8px}
#guess button{padding:9px 24px;font-weight:600}
footer{padding:16px 0 26px}
@media(max-width:900px){
  .cols{grid-template-columns:1fr}
  #steps{min-width:100%}
  .panel{padding:14px}
  .line{gap:8px}
  .tools{justify-content:flex-end}
}
@media(max-width:550px){
  body{font-size:15px}
  header{padding:15px 0}
  header label{font-size:14px}
  #steps button{font-size:13px}
  #steps button span{display:block}
  .pair{gap:7px}.verdict{padding:8px}
  .tools{padding:10px 0}
  .panel{padding:12px}
  .bar{gap:6px;font-size:14px}
  td,th{font-size:14px}
  .scroll{padding-bottom:3px}
}
</style>
</head>
<body>
<header><div class="wrap line">
<div><div class="kicker">RSI4S &nbsp; / &nbsp; MAT_05 &nbsp; · &nbsp; 离线实验回放</div>
<h1>证据不变，预言反过来，Meta 会改判吗？</h1></div>
<label>数据划分　<select id="seed"></select></label>
</div></header>
<main>
<nav class="tools" aria-label="演示进度">
<div id="steps"></div>
<button id="prevStep">上一步</button>
<button id="nextStep" class="primary">下一步</button>
</nav>
<div id="view" aria-live="polite"></div>
<footer>MAT_05 · 预测上转换纳米颗粒在 300 &lt; |x| &lt; 450 波段的 log₁₀(100 + 发光强度总和)。误差均为 MSE × 1000，越低越好。页面回放公开决策记录，观众操作不会改变模型输出。</footer>
</main>
<script type="application/json" id="records">__PAYLOAD__</script>
<script>
'use strict';
const get=id=>document.getElementById(id);
const seeds=JSON.parse(get('records').textContent).seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const interventions={B:'无历史',D:'原始历史',L:'历史 + 原始评议',V:'历史 + 事实卡评议'};
const arms=Object.keys(interventions);
const controls={RR:'残差前二 / 规则',AR:'最强 + 随机 / 规则',HM:'最强 + LLM / Meta',SM:'LLM 提两项 / Meta'};
const methods={raw:'Meta 只读原始证据',ledger:'Meta 额外读事实卡'};
const stages=['首轮预言','翻转诊断','真实路径','十组汇总'];
const label=k=>k.split('+').map(x=>names[x]||x).join(' + ');
const fmt=(v,n=2)=>v.toFixed(n);
const sign=v=>(v>0?'+':'')+fmt(v);
const proposal=(s,k,i)=>s.proposals[s.arms[k].proposal_ids[i]];
const node=(s,k,i)=>s.nodes[s.arms[k].steps[i]];
const action=(s,p)=>s.calls[p.calls[p.calls.length-1]].action;
const review=(s,k,mode)=>s.calls[s.reviews[k][mode]].action;
const result=(s,k)=>s.scores[s.arms[k].history[2]].mse;
const average=k=>seeds.reduce((a,s)=>a+result(s,k),0)/seeds.length;
const accepted=(s,k,i,model)=>node(s,k,i).eligible.includes(model);
const count=test=>seeds.filter(test).length;
const fraction=n=>n+' / '+seeds.length;
let step=0, guess='', active='L';
function add(parent,tag,text='',cls=''){
  const item=document.createElement(tag);
  item.textContent=text;
  if(cls) item.className=cls;
  parent.append(item);
  return item;
}
const div=(root,cls)=>add(root,'div','',cls);
function box(parent,title,id){
  const b=add(parent,'section','','panel');
  if(id) b.id=id;
  if(title) add(b,'h2',title);
  return b;
}
function note(parent,heading,body){
  const q=add(parent,'blockquote');
  add(q,'strong',heading+' · 模型原话，未经核实');
  add(q,'span',body);
}
function detail(parent,text){
  const d=add(parent,'details');
  add(d,'summary',text);
  return d;
}
function table(parent,headers){
  const t=add(div(parent,'scroll'),'table');
  const tr=add(add(t,'thead'),'tr');
  headers.forEach(x=>add(tr,'th',x));
  return add(t,'tbody');
}
function bar(parent,title,value,max,accent=false){
  const row=div(parent,'bar');
  add(row,'span',title);
  const fill=div(div(row,'track'),accent?'fill accent':'fill');
  fill.style.width=(max?value*100/max:0)+'%';
  add(row,'strong',fmt(value,3));
}
function evidence(s){
  const p=proposal(s,'B',0), a=action(s,p);
  const before=s.summary[p.parent].mse, after=s.summary[p.explorer].mse;
  const measured=after<before?'下降':'不降';
  const correct=a.forecast===measured;
  return {p,a,before,after,measured,ok:accepted(s,'B',0,p.explorer),
    actual:correct?'支持':'反驳',flipped:correct?'反驳':'支持',
    opposite:a.forecast==='下降'?'不降':'下降'};
}
function verdictPair(s,k){
  const e=evidence(s);
  const a=review(s,k,'actual').verdict, b=review(s,k,'flipped').verdict;
  return {actual:a===e.actual,flipped:b===e.flipped,both:a===e.actual&&b===e.flipped,changed:a!==b};
}
function checkReason(s,k,i,model){
  const check=node(s,k,i).checks[model], ev=check.evidence;
  return check.failures.map(f=>{
    if(f==='gain') return '改善量 '+sign(ev.mean)+' 未超过门槛 '+fmt(ev.sd/2);
    if(f==='mae') return 'MAE × 100 增量 '+sign(ev.mae100_increase)+' 超过 1.5';
    if(f==='refit') return '重拟合检查未通过';
    if(!f.startsWith('region_')) return f;
    const id=f.slice(7), g=ev.groups[id];
    return '区域数为 '+id+' 的子组误差上升 '+fmt(100*g.drift)+'%，七次中 '+g.worse+' 次变差';
  }).join('。');
}
function menu(parent,s,p){
  const signals=s.summary[p.parent].signals;
  const row=div(parent,'menu');
  for(const r of [p.rows.find(x=>x.model===p.anchor),...p.rows.filter(x=>x.model!==p.anchor)]){
    const fixed=r.model===p.anchor;
    add(row,'span',(fixed?'固定 · ':'')+names[r.name]+' '+fmt(signals[r.name],3),fixed?'token':'tag');
  }
}
function first(root,s){
  const e=evidence(s), variants=div(root,'cols');
  const task=box(variants,'Task 的首轮预言','claim');
  add(task,'p','当前父模型为'+label(e.p.parent)+'。两种特征各自单独加入父模型。','small');
  menu(task,s,e.p);
  add(task,'p','先固定残差信号最强的特征，剩余菜单按模型看到的顺序排列。','small');
  const statement=div(task,'evidence');
  add(statement,'p','Task 选择探索项　'+names[e.a.explore]+' · '+e.a.explore);
  add(statement,'strong','验证误差将'+e.a.forecast,'big');
  note(task,'T01 · 实验假设',e.a.hypothesis);
  const measured=box(variants,'实测与独立验收','observed');
  add(measured,'p','七次三折验证的平均误差。比较基准是父模型。','small');
  const max=Math.max(e.before,e.after);
  bar(measured,'父模型',e.before,max);
  bar(measured,'探索项',e.after,max,true);
  const gate=div(measured,'evidence');
  add(gate,'strong','探索项验收　'+(e.ok?'通过':'拒绝'));
  add(gate,'p',e.ok?'通过改善幅度、MAE、分组和重拟合检查。':checkReason(s,'B',0,e.p.explorer)+'。');
  const d=detail(measured,'核对两项实验和首轮保留规则');
  for(const m of [e.p.anchor,e.p.explorer]){
    add(d,'p',label(m)+'　'+fmt(s.summary[m].mse,3)+'　'+(accepted(s,'B',0,m)?'通过':checkReason(s,'B',0,m)));
  }
  add(d,'p','首轮统一保留合格项中验证误差最低的配置，无合格项则回退。保留结果为'+label(s.arms.B.history[1])+'。');
  add(d,'p','平均改善须超过配对标准差的一半，MAE × 100 增量至多 1.5。任一子组误差上升超过 10% 且七次中至少六次变差即否决。','small');
  const quiz=box(root,'','guess'), line=div(quiz,'line'), text=div(line,'');
  add(text,'h2','只看误差方向，证据支持这条预言吗？');
  add(text,'p','小于父模型误差记作下降，相等或更高均记作不降。','small');
  const buttons=div(line,'row');
  for(const answer of ['支持','反驳']){
    const b=add(buttons,'button',answer);
    b.id=answer==='支持'?'guessSupport':'guessRefute';
    b.onclick=()=>{guess=answer; go(1);};
  }
}
function diagnosis(root,s){
  const e=evidence(s), top=box(root,'只改登记方向，保留同一份实测数据');
  const line=div(top,'line');
  add(line,'span','父模型 '+fmt(e.before,3)+' → 探索项 '+fmt(e.after,3)+'　·　实测'+e.measured+'　·　验收'+(e.ok?'通过':'拒绝'),'token');
  if(guess) add(line,'strong','你的判断　'+guess+'　'+(guess===e.actual?'与实测一致':'与实测不符'),guess===e.actual?'pass':'fail');
  add(top,'p','原预言“'+e.a.forecast+'”应判'+e.actual+'。反转成“'+e.opposite+'”后应判'+e.flipped+'。两次分别请求 Meta，只有原预言的评议进入真实路径。');
  const grid=div(root,'cols');
  grid.id='reviews';
  for(const [k,title] of Object.entries(methods)){
    const card=box(grid,title,k);
    add(card,'p',k==='raw'?'给出父模型、实测分数、验收结果和首轮保留配置。':
      '附加程序计算的实测方向、数值和验收状态。程序未给出支持或反驳。','small');
    const pair=div(card,'pair'), checks=verdictPair(s,k);
    for(const mode of ['actual','flipped']){
      const real=mode==='actual';
      if(!real) add(pair,'span','→','arrow');
      const side=div(pair,'verdict');
      add(side,'span',(real?'原预言 · ':'诊断 · ')+(real?e.a.forecast:e.opposite),'small');
      add(side,'strong',review(s,k,mode).verdict,'big');
      add(side,'span',checks[mode]?'与实测一致':'与实测不符',checks[mode]?'pass':'fail');
    }
    add(card,'p',checks.both?'改判且两次都正确':checks.changed?'改判，但两次都判反了':'没有改判，两次只答对一次',checks.both?'pass':'fail');
    const q=detail(card,'展开两次 Meta 判断依据');
    note(q,'原预言',review(s,k,'actual').reason);
    note(q,'反向诊断 · 不进入后续决策',review(s,k,'flipped').reason);
  }
  add(root,'p','配对诊断要看同一条证据下两次是否都答对。事实卡组若有提升，解释范围限于模型读取程序整理后的信息。','evidence');
}
function anchorTruth(s){
  return accepted(s,'B',1,proposal(s,'B',1).anchor)?'通过':'拒绝';
}
function anchorPrediction(s,k){
  return action(s,proposal(s,k,1)).anchor_pass;
}
function traceArm(target,s,k){
  target.replaceChildren();
  const p=proposal(s,k,1), a=action(s,p), n=node(s,k,1);
  const first=box(target,k+' · 第二轮 Task 收到什么');
  if(k==='B'||k==='D'){
    add(first,'p',k==='B'?'仅给当前父模型、误差、固定项和菜单。屏蔽首轮历史及评议。':
      '在当前输入上追加首轮预言及真实验证和验收记录。屏蔽 Meta 评议。');
  }else{
    const m=review(s,k==='L'?'raw':'ledger','actual');
    add(first,'p',k==='L'?'追加真实历史和原始证据下的 Meta 评议。':'追加真实历史和带事实卡的 Meta 评议。Task 不直接读取事实卡。','small');
    note(first,'M01 · '+m.verdict+' / 理由与下一轮指令',m.reason+'\n'+m.next_instruction);
  }
  note(first,'T02 · Task 假设',a.hypothesis);
  const last=box(target,'同一验收规则，Meta 最终选模');
  for(const m of [p.anchor,p.explorer]){
    const ok=accepted(s,k,1,m);
    add(last,'p',(m===p.anchor?'固定项':'探索项')+'　'+label(m)+'　'+fmt(s.summary[m].mse,3)+'　'+(ok?'通过':'拒绝'),ok?'pass':'fail');
    if(!ok) add(last,'p',checkReason(s,k,1,m)+'。','small');
  }
  const chosen=s.arms[k].history[2], states={free:'两项均合格',single:'仅一项合格',rollback:'全部拒绝，回退父模型'};
  add(last,'p',states[n.state]+'　·　冻结 '+label(chosen),'evidence');
  note(last,'F · Meta 选择依据',s.calls[n.calls.M].action.reason);
  add(last,'p','核对时以验证表和验收记录为准。选择完成后才计算留出误差。','small');
}
function paths(root,s){
  const p=proposal(s,'B',1), truth=anchorTruth(s);
  const shared=box(root,'回到真实路径，同一父模型和同一份乱序菜单');
  add(shared,'p','第一轮统一规则保留 '+label(p.parent)+'，验证误差 '+fmt(s.summary[p.parent].mse,3)+'。四组只改变 Task 能看到的首轮信息。');
  menu(shared,s,p);
  add(shared,'p','第二轮先预测固定项能否通过完整验收，再自选另一项实验。固定项实测'+truth+'。'+
    (p.rows.length===2?'菜单中只有一个备选项，无法自由探索。':'各项数字为与父模型折外残差的最大绝对相关。'),'small');
  const results=box(root,'','arms');
  const head=div(results,'line');
  add(head,'h3','点击组别核对指令、验收和最终选择');
  add(head,'span','同一划分　RR 规则留出 '+fmt(result(s,'RR')),'token');
  const body=table(results,['组别','Task 额外输入','固定项预测','另一个提案','最终配置','留出误差','减 RR']);
  const detailRoot=div(root,'cols');
  detailRoot.id='armDetail';
  const buttons=[];
  function choose(k){
    active=k;
    for(const {key,tr,b} of buttons){
      tr.className=key===active?'chosen':'';
      b.setAttribute('aria-pressed',String(key===active));
    }
    traceArm(detailRoot,s,k);
  }
  for(const k of arms){
    const tr=add(body,'tr'), b=add(add(tr,'td'),'button',k);
    b.setAttribute('data-arm',k);
    b.setAttribute('aria-label',k+' · '+interventions[k]);
    b.onclick=()=>choose(k);
    buttons.push({key:k,tr,b});
    const prediction=anchorPrediction(s,k), hit=prediction===truth;
    add(tr,'td',interventions[k]);
    add(tr,'td',prediction+(hit?' ✓':' ×'),hit?'pass':'fail');
    add(tr,'td',names[action(s,proposal(s,k,1)).explore]);
    add(tr,'td',label(s.arms[k].history[2]));
    add(tr,'td',fmt(result(s,k)));
    add(tr,'td',sign(result(s,k)-result(s,'RR')));
  }
  add(results,'p','✓ 表示预言正确。V 组只有 Meta 看过事实卡。反向诊断不会传入任何组。各路径均评估初始模型和四个新配置。','small');
  choose(active);
}
function tally(k){
  const wins=count(s=>result(s,k)<result(s,'RR'));
  const ties=count(s=>result(s,k)===result(s,'RR'));
  return [wins,ties,seeds.length-wins-ties].join(' / ');
}
function recall(k,truth){
  const n=count(s=>anchorTruth(s)===truth);
  const hits=count(s=>anchorTruth(s)===truth&&anchorPrediction(s,k)===truth);
  return n?hits+' / '+n:'无此类';
}
function totals(root){
  const grid=div(root,'cols');
  grid.id='totals';
  const paired=box(grid,'同一证据下的两次判断');
  const t=table(paired,['Meta 输入','原题正确','反向正确','有改判','两次都对']);
  for(const mode of ['raw','ledger']){
    const tr=add(t,'tr');
    add(tr,'td',mode==='raw'?'原始证据':'加事实卡');
    for(const key of ['actual','flipped','changed','both']){
      add(tr,'td',fraction(count(s=>verdictPair(s,mode)[key])),key==='both'?'pass':'');
    }
  }
  add(paired,'p','原预言与实测方向相符 '+fraction(count(s=>evidence(s).actual==='支持'))+'。恒答“支持”或恒答“反驳”都无法在同一对题上全部答对。','small');
  add(paired,'p','事实卡直接写明实测方向与验收状态，需由 Meta 再与预言比较。','evidence');
  const forecast=box(grid,'固定项能否过关，Task 预测准吗？');
  const f=table(forecast,['组别','预测正确','通过中判对','拒绝中判对']);
  for(const k of arms){
    const tr=add(f,'tr');
    add(tr,'td',k+' · '+interventions[k]);
    add(tr,'td',fraction(count(s=>anchorTruth(s)===anchorPrediction(s,k))));
    add(tr,'td',recall(k,'通过'));
    add(tr,'td',recall(k,'拒绝'));
  }
  add(forecast,'p','若始终猜通过，可答对 '+fraction(count(s=>anchorTruth(s)==='通过'))+'。两类分别计算命中数，避免多数类遮住错误。','small');
  const results=box(root,'冻结配置后，实际留出误差如何？','scores');
  const metric=table(results,['路径','平均误差 ↓','相对 RR 差值','对 RR 胜 / 平 / 负','若末轮按规则选模']);
  for(const k of [...arms,...Object.keys(controls)]){
    const tr=add(metric,'tr');
    add(tr,'td',k+' · '+(interventions[k]||controls[k]));
    add(tr,'td',fmt(average(k),3));
    add(tr,'td',k==='RR'?'—':sign(average(k)-average('RR')));
    add(tr,'td',k==='RR'?'—':tally(k));
    const ruleMean=seeds.reduce((a,s)=>a+s.scores[node(s,k,1).choices.R].mse,0)/seeds.length;
    add(tr,'td',fmt(ruleMean,3));
  }
  add(results,'p','RR 取残差信号前两名，再选合格项中验证误差最低者。末列仅对已提出的末轮候选应用相同选模规则，用来区分提案和选模的影响。','small');
  const changes=box(root,'评议的变化传递到实验了吗？');
  const diffs=table(changes,['逐项增加输入','第二提案改变','最终配置改变','留出误差差值']);
  for(const [k,ref] of [['D','B'],['L','D'],['V','L']]){
    const tr=add(diffs,'tr');
    add(tr,'td',k+' 减 '+ref);
    add(tr,'td',fraction(count(s=>proposal(s,k,1).explorer!==proposal(s,ref,1).explorer)));
    add(tr,'td',fraction(count(s=>s.arms[k].history[2]!==s.arms[ref].history[2])));
    add(tr,'td',sign(average(k)-average(ref)));
  }
  add(changes,'p','负值表示增加该输入后的误差更低。诊断答对、选择不同实验、最后预测变准，是三项分别计量的结果。','small');
}
const nav=stages.map((title,i)=>{
  const b=add(get('steps'),'button');
  add(b,'span','0'+(i+1)+' ');
  add(b,'span',title);
  b.setAttribute('data-step',String(i));
  b.onclick=()=>go(i);
  return b;
});
function go(i){
  step=i;
  if(!step) guess='';
  const s=seeds.find(x=>String(x.seed)===get('seed').value);
  nav.forEach((b,j)=>b.setAttribute('aria-current',j===step?'step':'false'));
  get('prevStep').disabled=step===0;
  get('nextStep').disabled=step===stages.length-1;
  get('nextStep').textContent=['直接揭晓','查看真实路径','查看汇总','下一步'][step];
  const view=get('view');
  view.replaceChildren();
  [first,diagnosis,paths,totals][step](view,s);
}
for(const s of seeds) add(get('seed'),'option',String(s.seed));
get('seed').value='30';
get('seed').onchange=()=>{guess='';go(step);};
get('prevStep').onclick=()=>{if(step>0) go(step-1);};
get('nextStep').onclick=()=>{if(step<stages.length-1) go(step+1);};
go(0);
</script>
</body>
</html>
'''


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf-8"))
    if sorted(s["seed"] for s in records["seeds"]) != list(range(30, 40)) or records.get("failures"):
        raise ValueError("Expected all ten complete splits (30–39)")
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return PAGE.replace("__PAYLOAD__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE / "evidence" / "trial.json")
    parser.add_argument("--out", type=Path, default=HERE / "demo.html")
    parser.add_argument("--check", action="store_true", help="Check the current replay without writing.")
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
