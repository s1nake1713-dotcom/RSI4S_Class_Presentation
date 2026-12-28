"""Build a self-contained replay from the audited public decision log."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>MAT_05 · 两轮自主实验回放</title>
<style>
:root{--ink:#152e3d;--sub:#506674;--paper:#fff;--line:#d9e3e5;--sea:#006b62;--mint:#e6f5ef;--rust:#a34022}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:#f3f6f5;color:var(--ink);font:15px/1.58 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#102f41;color:white;border-bottom:4px solid #47bfaa}
.wrap,main{margin:auto;width:min(1280px,94vw)}
.wrap{padding:24px 0}
.top,.tools,.line,.flow,.menu{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.top,.line{justify-content:space-between}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,2.3vw,34px);margin:5px 0}
h2{font-size:19px}
h3{font-size:16px}
.small,small,summary{font-size:13px;color:var(--sub)}
header p{color:#d2e2ea}
.kicker{font:bold 13px/1.6 ui-monospace,monospace;letter-spacing:.12em;color:#85e6d4}
.tools{padding:17px 0;gap:12px}
button,select{font:inherit;color:inherit;cursor:pointer;border:1px solid #b6c8cf;background:white;border-radius:7px;padding:6px 10px}
button:hover,select:hover{border-color:var(--sea);background:var(--mint)}
:focus-visible{outline:3px solid #e3814c;outline-offset:2px}
label{display:flex;align-items:center;gap:8px;font-weight:600}
.tools span{margin-left:auto}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 354px;gap:18px;align-items:start}
.panel{background:white;border:1px solid var(--line);border-radius:13px;padding:18px 20px;margin-bottom:14px}
.flow{gap:8px;margin-top:10px}
.flow strong{background:var(--mint);border-radius:6px;padding:4px 9px;color:var(--sea)}
.number{font:bold 14px ui-monospace,monospace;background:var(--ink);color:white;padding:5px 8px;border-radius:5px;margin-right:9px}
.menu{gap:6px;margin:12px 0}
.tag{background:#f0f4f6;padding:4px 9px;border-radius:6px;font-size:14px}
.anchor,.pass{color:var(--sea);font-weight:650}
.anchor{background:var(--mint)}
.fail{color:var(--rust)}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}
td,th{padding:8px 6px;border-bottom:1px solid var(--line)}
th{font-size:13px;color:var(--sub);font-weight:500}
td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
.decision{margin-top:12px;border-left:3px solid var(--sea);padding-left:11px}
summary{cursor:pointer;font-weight:600;padding:6px 0}
details{margin-top:5px}
details p,blockquote{font-size:14px;margin:5px 0;overflow-wrap:anywhere}
blockquote{background:#f6f5ef;padding:8px 12px;color:#564626;border-radius:7px;white-space:pre-line}
blockquote strong{display:block;font-size:12px;color:#805510}
aside .panel{padding:15px}
aside h2{margin-bottom:4px}
aside td{padding:6px 3px}
aside button{font-size:14px;min-width:70px;padding:5px 7px;border-color:var(--line)}
button[aria-pressed=true]{background:var(--sea);border-color:var(--sea);color:white;font-weight:bold}
.result{background:#103547;color:white}
.result .small,.result small{color:#c8dce3}
.result b{font-size:34px;color:#92ead8;letter-spacing:-.025em}
.result p{margin:4px 0}
footer{padding:6px 0 24px}
.primary{background:var(--sea);color:white;border-color:var(--sea)}
.primary:hover{background:#07554d}
button:disabled{cursor:default;opacity:.45}
#cases{display:flex;align-items:center;gap:5px}
#cases button{font-size:14px;padding:5px 8px}
#cases .picked{color:var(--sea);border-color:var(--sea);background:var(--mint)}
#guide{font-size:17px}
#guide h2{font-size:22px}
#guide blockquote,#guide td{font-size:16px}
#guide blockquote strong,#guide th,#guide .small{font-size:14px}
#guide .panel{margin-top:10px}
#guide .panel>*+*{margin-top:10px}
#guide .panel .decision{background:#edf7f4;padding:9px 12px}
#guide .fail{font-weight:600}
.rail{display:flex;gap:5px;margin:0;padding:0;list-style:none;flex:1}
.rail li{text-align:center;font-size:14px;background:#e3eae9;padding:5px 0;border-radius:5px;color:var(--sub);flex:1}
.rail li.done{background:#cdece5;color:#00534b}
.rail [aria-current]{background:var(--ink);color:white;font-weight:bold}
#guideBody{overflow-wrap:anywhere}
#guideBody b.large{display:block;color:var(--sea);font-size:38px;line-height:1.2}
#wins{font-size:14px;font-weight:600;color:var(--sea);margin-top:10px}
@media(max-width:990px){.grid{display:flex;flex-direction:column;gap:0}.grid>*{width:100%}.panel{padding:14px}.tools span{margin-left:0}.tools label{font-size:14px}aside button{min-width:90px}}
@media(max-width:750px){.rail{min-width:100%}#guide,#guide blockquote,#guide td{font-size:15px}#guide h2{font-size:18px}.rail li{font-size:12px}}
@media print{.grid{display:block}.panel{break-inside:avoid}*{print-color-adjust:exact}}
</style>
<header><div class="wrap">
<div class="top"><span class="kicker">RSI4S &nbsp; / &nbsp; MAT_05</span><span>__VERSION__ · 离线回放</span></div>
<h1>固定最强残差信号后，LLM 能用好第二个实验名额吗？</h1>
<p>用上转换纳米颗粒的层结构与元素浓度，预测 300 &lt; |x| &lt; 450 波段的 log₁₀(100 + 发光强度总和)。每轮只验证两种特征扩展。</p>
</div></header>
<main>
<div class="tools">
<label>划分<select id="seed"></select></label>
<label>策略<select id="arm"></select></label>
<button class="primary" id="toggleGuide" aria-controls="guide" aria-expanded="false">逐步演示</button>
<div id="cases" aria-label="切换案例"><small>案例</small></div>
<span class="small" id="budget"></span>
</div>
<section id="guide" hidden aria-label="逐步演示">
<nav class="line" aria-label="演示进度">
<ol class="rail" id="rail"></ol>
<button id="prevStep">上一步</button>
<button id="nextStep" class="primary">下一步</button>
</nav>
<div class="panel" id="guideBody" aria-live="polite"></div>
</section>
<div class="grid" id="overview">
<div id="trace"></div>
<aside>
<section class="panel result" id="score" aria-live="polite"></section>
<section class="panel">
<h2>所有划分的平均留出误差</h2>
<p class="small">MSE × 1000，越低越好。点数字切换策略。</p>
<div id="matrix"></div>
<p id="wins"></p>
<p id="contrast" class="small" style="margin-top:10px"></p>
</section>
<section class="panel">
<h3>如何判断探索有用</h3>
<p class="small">固定选模方式，比较 H 与 A，检验 LLM 能否比随机补位选得更好。再比较 H 与 R，看它能否超过直接取残差信号前两名。H 和 S 的 Meta 列还会把评议指令传给下一轮，列间差异包含这一步。</p>
<details><summary>验收标准与特征定义</summary>
<p>每项独立加入父模型。每条路径使用经哈希核对的训练缓存，评估初始模型和四个候选，每个配置做七次三折验证并重拟合一次。验证改善量为父模型误差减候选误差，需超过配对改善标准差的一半。MAE × 100 增量最多 1.5。按区域数量分组后，若某组误差相对上升超过 10%，且七次中至少六次变差，也拒绝该项。</p>
<p>重拟合预测须有限、下界为 2，且通过等价输入重排检查。没有候选通过时沿用父模型。</p>
<div id="definitions"></div></details>
</section>
</aside>
</div>
<footer class="small">数据来自公开决策记录 trial.json。模型原话可能有误，判断以验证记录为准。实验只检验给定候选空间内的预测表现，无法确认材料机理。留出分数仅在方案冻结后用于回看。</footer>
</main>
<script type="application/json" id="records">__PAYLOAD__</script>
<script>
'use strict';
const get=id=>document.getElementById(id);
const seeds=JSON.parse(get('records').textContent).seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const proposers={H:'最强 + LLM',S:'LLM 提两项',R:'残差前二',A:'最强 + 随机',U:'随机两项'};
const selectors={M:'Meta 选模',R:'规则选模'};
const keys=Object.keys(proposers).flatMap(p=>['M','R'].map(m=>p+m));
const fmt=(x,n=2)=>x.toFixed(n);
const signed=x=>(x>0?'+':'')+fmt(x);
const label=k=>k.split('+').map(x=>names[x]||x).join(' + ');
const outcome=(s,k)=>s.scores[s.arms[k].history[2]].mse;
const avg=k=>seeds.reduce((a,s)=>a+outcome(s,k),0)/seeds.length;
function tally(key,control){
  const diffs=seeds.map(s=>outcome(s,key)-outcome(s,control));
  const win=diffs.filter(d=>d<0).length, tie=diffs.filter(d=>d===0).length;
  return key+' 对 '+control+'　'+win+' 胜 '+tie+' 平 '+(diffs.length-win-tie)+' 负';
}
function add(parent,tag,text='',cls=''){
  const el=document.createElement(tag);
  el.textContent=text;
  if(cls) el.className=cls;
  parent.append(el);
  return el;
}
function section(parent,title){
  const box=add(parent,'section','','panel');
  if(title) add(box,'h2',title);
  return box;
}
function detail(parent,title){
  const d=add(parent,'details');
  add(d,'summary',title);
  return d;
}
function quote(parent,title,value){
  if(!value) return;
  const b=add(parent,'blockquote');
  add(b,'strong',title+' · 模型原话，未经核实');
  add(b,'span',value);
}
function planQuote(parent,plan){
  if(!plan) return;
  const lines=[plan.hypothesis_a,plan.hypothesis_b,plan.instruction].filter(Boolean);
  quote(parent,'M00 · Meta 初始指令',lines.join('\n'));
  if(lines.length===1&&plan.instruction==='两个机制和依据'){
    add(parent,'p','仅重复字段说明，未形成具体计划。','fail');
  }
}
function verifyReason(parent,s,node,chosen){
  const other=node.proposals.find(k=>s.summary[k].mse<s.summary[chosen].mse);
  if(!other||node.state!=='single') return;
  add(parent,'p','核对验证记录　'+label(chosen)+' 是唯一合格项。其误差 '+fmt(s.summary[chosen].mse,3)+
    ' 高于被拒的'+label(other)+'（'+fmt(s.summary[other].mse,3)+'）。','fail');
}
function failureText(check){
  const e=check.evidence;
  return check.failures.map(code=>{
    if(code==='gain') return '改善 '+signed(e.mean)+' 未超过半个配对标准差 '+fmt(e.sd/2);
    if(code==='mae') return 'MAE × 100 增量 '+signed(e.mae100_increase)+' 超过 1.5';
    if(code==='refit') return '重拟合预测检查未通过';
    if(!code.startsWith('region_')) return code;
    const id=code.slice(7), group=e.groups[id];
    return '区域数为 '+id+' 的子组（'+group.n+' 条）误差上升 '+fmt(100*group.drift)+
      '%，'+e.repeats+' 次中 '+group.worse+' 次变差，触发分组否决';
  }).join('。');
}
function drawTable(parent,headers){
  const t=add(add(parent,'div','','scroll'),'table');
  const tr=add(add(t,'thead'),'tr');
  headers.forEach(x=>add(tr,'th',x));
  return add(t,'tbody');
}
function compare(active){
  const root=get('matrix');
  root.replaceChildren();
  const body=drawTable(root,['提案方式','Meta 选模','规则选模']);
  for(const [p,title] of Object.entries(proposers)){
    const row=add(body,'tr');
    add(row,'td',p+' · '+title);
    for(const m of ['M','R']){
      const key=p+m;
      const btn=add(add(row,'td'),'button',fmt(avg(key)));
      btn.setAttribute('aria-pressed',String(key===active));
      btn.setAttribute('aria-label',key+' '+title+' '+selectors[m]+' '+btn.textContent);
      btn.onclick=()=>{get('arm').value=key; render(); root.querySelector('[aria-pressed=true]').focus({preventScroll:true});};
    }
  }
  const h='H'+active[1], a='A'+active[1], r='R'+active[1];
  get('wins').textContent=tally(active==='RR'?'HR':active,'RR');
  get('contrast').textContent=seeds.length+' 个划分 · '+selectors[active[1]]+'下，'+h+' 减 '+a+' 为 '+signed(avg(h)-avg(a))+'，减 '+r+' 为 '+signed(avg(h)-avg(r))+'。负值表示混合提案误差更低。';
}
function showRound(root,s,key,arm,i,actions){
  const p=s.proposals[arm.proposal_ids[i]], node=s.nodes[arm.steps[i]];
  const parent=s.summary[p.parent], chosen=arm.history[i+1], selector=key[1];
  const box=section(root);
  const lead=add(box,'div','','line');
  const h=add(lead,'h2');
  add(h,'span','0'+(i+1),'number');
  add(h,'span',i?'根据反馈再提案':'从初始残差提出假设');
  add(lead,'span','父模型 · '+label(p.parent)+'　验证误差 '+fmt(parent.mse),'small');
  const menu=add(box,'div','','menu');
  const fixed=p.anchor;
  function chip(row,cls=''){
    const v=parent.signals[row.name];
    add(menu,'span',names[row.name]+' '+fmt(v,3),'tag '+cls).title=row.name;
  }
  if(fixed){
    add(menu,'span','固定','small');
    chip(p.rows.find(r=>r.model===fixed),'anchor');
  }
  add(menu,'span',key[0]==='H'||key[0]==='S'?'乱序菜单':'候选池','small');
  p.rows.filter(r=>r.model!==fixed).forEach(row=>chip(row));
  const table=drawTable(box,['本轮新增特征','来源','验证误差','改善量','预测检查','验收']);
  const sources={H:['残差第一','LLM 探索'],S:['LLM','LLM'],R:['残差第一','残差第二'],A:['残差第一','随机'],U:['随机','随机']};
  const details=detail(box,'展开配对验证与预测检查');
  add(details,'p','菜单数值为各特征组与训练折外残差的最大绝对 Spearman 相关。误差为 MSE × 1000。');
  for(const model of fixed?[fixed,p.explorer]:p.pair){
    const row=p.rows.find(r=>r.model===model), tr=add(table,'tr');
    const c=node.checks[model], e=c.evidence, fit=s.summary[model].fit;
    const eligible=node.eligible.includes(model);
    add(tr,'td',names[row.name]).title=model;
    add(tr,'td',sources[key[0]][fixed&&fixed!==model?1:0]);
    add(tr,'td',fmt(s.summary[model].mse));
    add(tr,'td',signed(e.mean));
    add(tr,'td',fit.pass?'通过':'未过',fit.pass?'pass':'fail');
    add(tr,'td',eligible?'可选':'拒绝',eligible?'pass':'fail');
    add(details,'h3',label(model)+'　'+(failureText(c)||'通过'));
    add(details,'p',e.repeats+' 次三折验证胜出 '+e.wins+' 次，改善标准差 '+fmt(e.sd)+'，MAE × 100 变化 '+signed(e.mae100_increase)+'。');
    add(details,'p','预测'+(fit.finite?'均有限':'存在非有限值')+'，最小值 '+fmt(fit.min_prediction,4)+'，重排最大偏差 '+fit.order_max_delta+'。');
  }
  const decision=add(box,'div','','decision');
  const count=p.pair.filter(m=>node.eligible.includes(m)).length;
  add(decision,'strong',(count===0?'全部拒绝，回退':count===1?'仅一项通过，保留':selectors[selector]+'，保留')+'　'+label(chosen));
  if(key[0]==='H'){
    const alternatives=p.rows.filter(r=>r.model!==fixed);
    const signals=parent.signals, order=Object.keys(names);
    alternatives.sort((a,b)=>signals[b.name]-signals[a.name]||order.indexOf(a.name)-order.indexOf(b.name));
    const second=alternatives[0];
    const status=alternatives.length===1?'仅剩一项可选，无法检验探索能力':
      second.model===p.explorer?'LLM 与残差第二名一致':'LLM 选了不同于残差第二名（'+names[second.name]+'）的特征';
    add(decision,'div',status+'。第二个提案'+(chosen===p.explorer?'被保留。':'未被保留。'),'small');
  }
  const usesTask=['H','S'].includes(key[0]);
  const feedback=usesTask?'第二轮 Task 接收本轮验证反馈和'+(selector==='M'?'Meta 指令。':'固定指令。'):'第二轮按预设策略提案，不读取模型指令。';
  add(decision,'div',i?'冻结该配置，进入留出评估。':feedback,'small');
  const task=actions[p.stage], meta=selector==='M'?s.calls[node.calls.M].action:null;
  if(meta?.next_instruction&&usesTask) quote(box,'Meta → Task 下一轮指令',meta.next_instruction);
  if(task||meta){
    const raw=detail(box,'查看本轮模型原话');
    quote(raw,p.stage+' · Task 假设',task?.hypothesis||task?.reason);
    quote(raw,(i?'F':'M01')+' · Meta 选择依据',meta?.reason);
    if(meta) verifyReason(raw,s,node,chosen);
  }
}
// The guide renders only the current stage. The last frame alone reads held-out scores.
const stages=['T00','M00','T01','M01','T02','F','解封'];
const titles=['Task 登记初始实验','Meta 制定首轮计划','Task 提出两项实验','验收首轮结果，Meta 确认并反馈',
  'Task 根据反馈再提案','验收第二轮结果，Meta 冻结配置','解封内部留出成绩'];
let step=-1;
function signalTable(box,s,parent,rows,anchor){
  const signals=s.summary[parent].signals;
  const body=drawTable(box,['特征','模型输入顺序','最大绝对相关']);
  for(const [i,row] of rows.entries()){
    const tr=add(body,'tr');
    const fixed=anchor&&row.model===anchor;
    add(tr,'td',names[row.name]+' · '+row.name,fixed?'pass':'');
    add(tr,'td',fixed?'固定项':(anchor?i:i+1));
    add(tr,'td',fmt(signals[row.name],4));
  }
  add(box,'p','用首套三折验证的折外残差计算各组特征的最大绝对 Spearman 相关。该信号只用于提案。','small');
}
function presentTask(box,s,arm,i,action,previous){
  const p=s.proposals[arm.proposal_ids[i]], anchor=p.anchor;
  if(i){
    const prior=s.nodes[arm.steps[0]];
    add(box,'p','首轮反馈　'+prior.proposals.map(k=>label(k)+' '+fmt(s.summary[k].mse)+
      (prior.eligible.includes(k)?' 合格':' 拒绝')).join('　'));
    quote(box,'M01 → T02 · 收到的指令',previous.next_instruction);
  }else{
    planQuote(box,previous);
  }
  add(box,'p','父模型　'+label(p.parent)+'　·　验证误差 '+fmt(s.summary[p.parent].mse)+
    (anchor?'　·　固定最强项，其余保持乱序':'　·　从乱序菜单自选两项'));
  const menu=anchor?[p.rows.find(r=>r.model===anchor),...p.rows.filter(r=>r.model!==anchor)]:p.rows;
  signalTable(box,s,p.parent,menu,anchor);
  const picked=anchor?'固定 '+names[menu[0].name]+'　＋　Task 提出 '+names[action.explore]:
    'Task 提出 '+names[action.first]+' 和 '+names[action.second];
  add(box,'h3',picked+'　·　分别加入父模型，独立验证','decision');
  if(p.rows.length===2) add(box,'p','只剩两项可评估，本轮无法自由选择实验组合。','small');
  quote(box,p.stage+' · Task 研究假设',action.hypothesis);
}
function presentReview(box,s,arm,i,action){
  const node=s.nodes[arm.steps[i]], chosen=action.artifact;
  add(box,'p','父模型　'+label(node.parent)+'　·　验证误差 '+fmt(s.summary[node.parent].mse)+
    '　·　评议时隐藏提案来源和先后顺序');
  const tbody=drawTable(box,['候选配置','验证误差 ↓','改善量','需超过','MAE × 100 增量','预测检查','验收']);
  for(const k of node.proposals){
    const check=node.checks[k], e=check.evidence, fit=s.summary[k].fit;
    const tr=add(tbody,'tr'), ok=node.eligible.includes(k);
    add(tr,'td',label(k));
    add(tr,'td',fmt(s.summary[k].mse,3));
    add(tr,'td',signed(e.mean));
    add(tr,'td',fmt(e.sd/2));
    add(tr,'td',signed(e.mae100_increase));
    add(tr,'td',fit.pass?'通过':'未过',fit.pass?'pass':'fail');
    add(tr,'td',ok?'合格':'拒绝',ok?'pass':'fail');
    if(!ok) add(box,'p',label(k)+'　'+failureText(check)+'。','fail');
  }
  add(box,'p','改善量需超过配对标准差的一半，MAE × 100 增量至多 1.5。任一子组误差上升超过 10% 且七次中至少六次变差即否决。','small');
  const options={free:'两项均可选',single:'只有一项合格',rollback:'两项均拒绝，回退父模型'};
  add(box,'h3',options[node.state]+'　·　'+(i?'冻结':'保留')+' '+label(chosen),'decision');
  quote(box,node.stage+' · Meta 选择依据',action.reason);
  verifyReason(box,s,node,chosen);
  if(!i) quote(box,'M01 → T02 · 发出的指令',action.next_instruction);
  else add(box,'p','模型配置已冻结。后续评分不会传回 Task 或 Meta。','small');
}
function presentScore(box,s,key,arm){
  const final=arm.history[2], held=s.scores[final];
  add(box,'p','当前路径　'+key+'　·　'+arm.history.map(label).join('　→　'));
  add(box,'b',fmt(held.mse),'large');
  add(box,'p','内部留出 MSE × 1000，越低越好。'+held.n+' 条样本，'+(held.finite?'预测均有限。':'存在非有限值。'));
  const tbody=drawTable(box,['同一划分','冻结配置','留出误差','相对 RR 差值']);
  for(const k of ['HM','SM','RR','AM','UR']){
    const tr=add(tbody,'tr','',k===key?'anchor':'');
    add(tr,'td',k+' · '+proposers[k[0]]+' / '+selectors[k[1]]);
    add(tr,'td',label(s.arms[k].history[2]));
    add(tr,'td',fmt(outcome(s,k)));
    add(tr,'td',signed(outcome(s,k)-outcome(s,'RR')));
  }
  add(box,'p','全部 '+seeds.length+' 个划分　·　'+tally(key,'RR')+'　·　平均误差差值 '+signed(avg(key)-avg('RR')),'decision');
  add(box,'p','同一划分的成败只说明这次实际路径。检验第二个名额的边际收益，需在规则选模下比较 HR、RR 和 AR。','small');
}
function present(s,key,arm){
  const box=get('guideBody'), rail=get('rail'), stage=stages[step];
  box.replaceChildren();
  rail.replaceChildren();
  for(const [idx,text] of stages.entries()){
    const item=add(rail,'li',text,idx<step?'done':'');
    if(idx===step) item.setAttribute('aria-current','step');
  }
  get('prevStep').disabled=step===0;
  get('nextStep').disabled=step===stages.length-1;
  get('nextStep').textContent=step===5?'解封成绩':'下一步';
  const head=add(box,'div','','line');
  add(head,'h2',stage+'　'+(key==='HM'&&step===2?'锁定最强项，Task 自提另一项':titles[step]));
  add(head,'span','划分 '+s.seed+' / '+key+'　·　'+(step<6?'训练验证 · 留出封存':'冻结后评估'),'small');
  if(step===6) return presentScore(box,s,key,arm);
  const action=s.calls[arm.calls[step]].action;
  if(step===0){
    add(box,'p','Task 从初始配置开始，登记对目标波段预测误差的预期。');
    quote(box,'T00 · Task 初始假设',action.hypothesis);
    add(box,'h3',action.op+'('+action.add+')　·　初始模型验证误差','decision');
    add(box,'b',fmt(s.summary.base.mse),'large');
    add(box,'p','训练集 '+s.summary.base.fit.n+' 条，七次三折验证。误差统一为 MSE × 1000，越低越好。');
    add(box,'p','每条路径评估初始模型与四个新配置，每个配置包含 21 次验证拟合和一次重拟合。','small');
  }else if(step===1){
    add(box,'p','Meta 收到初始假设、验证误差 '+fmt(s.summary.base.mse)+' 和训练残差信号。');
    signalTable(box,s,'base',Object.keys(s.summary.base.signals).map(name=>({name})),null);
    planQuote(box,action);
  }else if(step===2||step===4){
    presentTask(box,s,arm,step===2?0:1,action,s.calls[arm.calls[step-1]].action);
  }else{
    presentReview(box,s,arm,step===3?0:1,action);
  }
}
function render(){
  const s=seeds.find(x=>String(x.seed)===get('seed').value);
  const key=get('arm').value, arm=s.arms[key], root=get('trace');
  const guideable=key==='HM'||key==='SM';
  if(!guideable) step=-1;
  const showing=step>=0;
  get('toggleGuide').disabled=!guideable;
  get('toggleGuide').textContent=showing?'退出演示':guideable?'逐步演示':'HM / SM 可演示';
  get('toggleGuide').setAttribute('aria-expanded',String(showing));
  get('overview').hidden=showing;
  get('guide').hidden=!showing;
  for(const [id,btn] of caseButtons) btn.className=id===s.seed?'picked':'';
  get('budget').textContent='每条路径 '+arm.logical_fits+' 次等效拟合　·　当前路径 '+arm.calls.length+' 个模型决策';
  if(showing){
    for(const id of ['trace','score','matrix','wins','contrast','definitions']) get(id).replaceChildren();
    return present(s,key,arm);
  }
  get('guideBody').replaceChildren();
  get('rail').replaceChildren();
  const calls=arm.calls.map(id=>s.calls[id]);
  const actions=Object.fromEntries(calls.map(c=>[c.stage,c.action]));
  root.replaceChildren();
  const intro=section(root,'从实验起点到冻结配置');
  const f=add(intro,'div','','flow');
  arm.history.forEach((k,i)=>{if(i) add(f,'span','→'); add(f,'strong',label(k));});
  if(calls.length){
    const raw=detail(intro,'决策链　'+calls.map(c=>c.stage).join(' → '));
    quote(raw,'T00 · Task 初始假设',actions.T00?.hypothesis);
    planQuote(raw,actions.M00);
    add(raw,'p','本路径引用的模型请求共 '+calls.reduce((a,c)=>a+c.attempts.length,0)+' 次，含重试。共享决策可被多条路径复用。');
  } else add(intro,'p','该路径按规则执行，无模型调用。','small');
  [0,1].forEach(i=>showRound(root,s,key,arm,i,actions));
  const result=get('score'), final=outcome(s,key), score=s.scores[arm.history[2]];
  result.replaceChildren();
  add(result,'h2','冻结后评估 · 划分 '+s.seed+' / '+key);
  add(result,'b',fmt(final));
  add(result,'span','　留出 MSE × 1000','small');
  add(result,'p',label(arm.history[2])+'　·　初始 '+fmt(s.scores.base.mse));
  add(result,'p','训练 '+s.summary.base.fit.n+' 条　留出 '+score.n+' 条　'+(score.finite?'预测均有限':'存在非有限值'),'small');
  add(result,'p','同一划分　RR '+fmt(outcome(s,'RR'))+'　SM '+fmt(outcome(s,'SM'))+'　HM '+fmt(outcome(s,'HM')),'small');
  const defs=get('definitions');
  defs.replaceChildren();
  const groups=s.nodes[arm.steps[0]].feedback.groups;
  for(const [k,v] of Object.entries(groups)) add(defs,'p',names[k]+' · '+k+'　'+v);
  compare(key);
}
seeds.forEach(s=>add(get('seed'),'option',String(s.seed)));
keys.forEach(k=>{add(get('arm'),'option',k+' · '+proposers[k[0]]+' / '+selectors[k[1]]).value=k;});
get('seed').value='25';
function changePath(){
  if(step>=0) step=0;
  render();
}
const caseButtons=new Map();
for(const seed of [25,21,27,28]){
  const btn=add(get('cases'),'button',String(seed));
  caseButtons.set(seed,btn);
  btn.setAttribute('data-seed',String(seed));
  btn.setAttribute('aria-label','切换到划分 '+seed);
  btn.onclick=()=>{get('seed').value=String(seed); changePath();};
}
get('seed').onchange=changePath;
get('arm').onchange=changePath;
get('toggleGuide').onclick=()=>{step=step<0?0:-1;render();};
get('prevStep').onclick=()=>{if(step>0){step--;render();}};
get('nextStep').onclick=()=>{if(step>=0&&step<stages.length-1){step++;render();}};
render();
</script>
</html>
'''


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf-8"))
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # No JSON string, even a literal closing script tag, may change the markup.
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    version = ("追加诊断 · 结构化计划" if "hybrid/plan_check.py" in records["plan"]["code"]
               else "主实验 · 原始计划")
    return PAGE.replace("__VERSION__", version).replace("__PAYLOAD__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=HERE / "evidence" / "trial.json")
    parser.add_argument("--out", type=Path, default=HERE / "demo.html")
    parser.add_argument("--check", action="store_true", help="Verify the existing page without writing it.")
    args = parser.parse_args()
    page = build(args.trial).encode("utf-8")
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != page:
            parser.error(f"Missing or stale replay: {args.out}")
    else:
        args.out.write_bytes(page)


if __name__ == "__main__":
    main()
