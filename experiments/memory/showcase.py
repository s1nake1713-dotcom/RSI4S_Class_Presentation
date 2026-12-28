"""Generate the offline classroom replay for the MAT_05 cross-band memory study."""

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
<title>MAT_05 · 跨波段实验记忆</title>
<style>
:root{--ink:#113244;--sub:#4d6472;--sea:#00675f;--pale:#e3f3ed;--line:#d6e1e4;--rust:#9c3c1d}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f5;color:var(--ink);font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{padding:19px 0;background:var(--ink);color:#fff;border-bottom:4px solid #46bdab}
.wrap,main{margin:auto;width:min(1240px,94vw)}
.line,.row,nav,#steps,.menu{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.line{justify-content:space-between}
h1,h2,h3,p,blockquote{margin:0}
h1{font-size:clamp(23px,2.3vw,32px);margin:4px 0;line-height:1.4}
h2{font-size:clamp(19px,1.75vw,23px)}
h3{font-size:17px}
header p{font-size:15px;color:#cbe1e8}
.kicker{font:bold 13px ui-monospace,monospace;color:#88e5d7;letter-spacing:.1em}
header label{white-space:nowrap}
button,select{font:inherit;color:var(--ink);background:white;border:1px solid #b8cbd0;border-radius:7px;padding:7px 12px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}
button:hover:not(:disabled),select:hover{background:var(--pale);color:var(--sea);border-color:var(--sea)}
:focus-visible{outline:3px solid #e18548;outline-offset:3px}
nav{padding:15px 0}
#steps{gap:5px;flex:1;flex-wrap:nowrap}
#steps button{flex:1;padding:10px 2px;background:#e3ebea;color:var(--sub);font-size:14px;font-weight:600;border:0}
#steps [aria-current=step]{background:var(--ink);color:white}
#nextStep,button[aria-pressed=true]{background:var(--sea);border-color:var(--sea);font-weight:600;color:white}
#view,.grid,.dual{display:grid;gap:14px;min-width:0;grid-template-columns:minmax(0,1fr)}
.grid{grid-template-columns:1fr 1fr}
.dual{grid-template-columns:1.25fr 1fr}
.panel{background:white;padding:17px 20px;border:1px solid var(--line);border-radius:12px;min-width:0}
.panel>*+*,details>*+*{margin-top:10px}
.small,summary,footer{color:var(--sub);font-size:14px}
summary{cursor:pointer;font-weight:600}
.notice{padding:10px 12px;background:var(--pale);border-left:4px solid var(--sea);border-radius:6px}
.pass{color:var(--sea);font-weight:650}
.fail{color:var(--rust);font-weight:650}
.tag,.token{font-size:14px;padding:4px 9px;border-radius:6px;background:#eff3f5}
.token{background:var(--pale);color:var(--sea);font-weight:650}
blockquote{background:#f7f5ee;color:#554326;border-radius:7px;padding:10px 13px;overflow-wrap:anywhere;white-space:pre-line}
blockquote strong{display:block;color:#805510;font-size:13px;margin-bottom:3px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap;text-align:right}
td,th{padding:8px 7px;border-bottom:1px solid var(--line)}
th{font-size:14px;color:var(--sub);font-weight:500}
td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
td button{font-size:14px;min-width:44px;padding:5px 8px}
.chosen{background:#eff8f5}
.item{border-left:3px solid #b8cbd0;padding-left:13px}
.band{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.band div{background:#e8e6f5;color:#403d6e;padding:11px 14px;border-top:4px solid #7467a5;border-radius:6px}
.band div+div{background:var(--pale);color:var(--sea);border-color:#3e9f8e}
.band strong{display:block;font-size:20px}
.track{display:flex;height:13px;width:145px;background:#e8eef0;border-radius:4px;overflow:hidden}
.track span:first-child{background:#718c9b}
.track span+span{background:#bd5d32}
footer{padding:16px 0 28px}
@media(max-width:940px){
  #steps{min-width:100%}
  nav{justify-content:flex-end}
  .grid,.dual{grid-template-columns:minmax(0,1fr)}
}
@media(max-width:680px){
  #steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
  .panel{padding:12px}
  body{font-size:15px}
  footer,.small,summary,#steps button{font-size:13px}
  header{padding:13px 0}
  .band strong{font-size:15px}
  .band div{padding:8px;font-size:14px}
  .scroll{padding-bottom:4px}
}
</style>
</head>
<body>
<header><div class="wrap line">
<div><div class="kicker">RSI4S &nbsp; / &nbsp; MAT_05 &nbsp; · &nbsp; 跨波段实验记忆</div>
<h1>换一个波段，记住过去的失败能减少无效尝试吗？</h1>
<p>上转换纳米颗粒发光预测　·　旧波段 300 &lt; |x| &lt; 450　→　新波段 450 &lt; |x| &lt; 600</p>
</div>
<label>数据划分　<select id="seed"></select></label>
</div></header>
<main>
<nav aria-label="实验进度">
<div id="steps"></div>
<button id="prevStep">上一步</button>
<button id="nextStep">下一步</button>
</nav>
<div id="view" aria-live="polite"></div>
<footer>MAT_05 · 预测目标为对应波段的 log₁₀(100 + 发光强度总和)。误差均为 MSE × 1000，越低越好。页面离线回放真实记录，切换视图不会触发新实验。</footer>
</main>
<script type="application/json" id="records">__PAYLOAD__</script>
<script>
'use strict';
const get=id=>document.getElementById(id);
const seeds=JSON.parse(get('records').textContent).seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const titles={N:'无记忆',H:'旧失败记录',M:'Agent 总结',R:'纯规则'};
const keys=Object.keys(titles);
const stages=['旧波段失败','总结经验','首轮实验','第二轮实验','留出成绩','十组汇总'];
const fmt=(v,n=2)=>v.toFixed(n);
const sign=x=>(x>0?'+':'')+fmt(x);
const label=model=>model.split('+').map(f=>names[f]||f).join(' + ');
const proposal=(s,k,i)=>s.proposals[s.arms[k].proposal_ids[i]];
const node=(s,k,i)=>s.nodes[s.arms[k].steps[i]];
const picked=(s,k,i)=>s.arms[k].history[i+1];
const result=(s,k)=>s.scores[picked(s,k,1)].mse;
const action=(s,k,i)=>s.calls[s.arms[k].calls[i]].action;
const rejected=(s,k,i,model)=>node(s,k,i).checks[model].failures.length>0;
const feature=(p,m)=>names[p.rows.find(r=>r.model===m).name];
const prior=(s,p,m)=>s.archive.failures.find(f=>f.parent===p.parent&&f.model===m);
let step=0, active='M';
function add(root,tag,text='',cls=''){
  const e=document.createElement(tag);
  e.textContent=text;
  if(cls) e.className=cls;
  root.append(e);
  return e;
}
const div=(root,cls)=>add(root,'div','',cls);
function panel(root,title,id){
  const box=add(root,'section','','panel');
  if(id) box.id=id;
  if(title) add(box,'h2',title);
  return box;
}
function details(root,text){
  const d=add(root,'details');
  add(d,'summary',text);
  return d;
}
function quote(root,title,text){
  if(!text) return;
  const row=add(root,'blockquote');
  add(row,'strong',title+' · 模型原话，未经核实');
  add(row,'span',Array.isArray(text)?text.join('\n'):text);
}
function table(root,cols){
  const t=add(div(root,'scroll'),'table');
  const tr=add(add(t,'thead'),'tr');
  for(const col of cols) add(tr,'th',col);
  return add(t,'tbody');
}
function experimentStatus(s,k,i,m){
  if(rejected(s,k,i,m)) return '拒绝';
  return m===picked(s,k,i)?'保留':'通过未选';
}
function explanation(bad,e){
  return bad.map(code=>{
    if(code==='gain') return '改善量 '+sign(e.mean??e.gain)+' 未超过半个配对标准差 '+fmt(e.sd/2);
    if(code==='mae') return 'MAE × 100 增量 '+sign(e.mae100_increase)+' 超过 1.5';
    if(code==='refit') return '重拟合检查未通过';
    if(!code.startsWith('region_')) return code;
    const id=code.slice(7), g=(e.groups||e.regions||{})[id];
    return '区域数为 '+id+' 的子组（'+g.n+' 条）误差上升 '+fmt(g.drift_pct??100*g.drift)+'%，七次中 '+g.worse+' 次变差';
  }).join('。');
}
function criteria(root){
  const d=details(root,'验收标准与特征名称');
  add(d,'p','每个候选都在父模型上单独增加一组特征。用七次三折验证计算改善量，即父模型误差减候选误差。改善量须超过配对标准差的一半，MAE × 100 增量至多 1.5。');
  add(d,'p','若某个区域数量子组误差上升超过 10% 且七次中至少六次变差，或重拟合预测检查失败，则拒绝。所有候选被拒时沿用父模型。');
  add(d,'p',Object.keys(names).filter(k=>k!=='base').map(k=>k+' · '+names[k]).join('　'),'small');
}
function archive(root,s){
  const head=panel(root,'同一批颗粒，换一个预测目标','archive');
  const bands=div(head,'band');
  const old=div(bands,''), fresh=div(bands,'');
  add(old,'strong','300 < |x| < 450');
  add(old,'span','旧波段　·　回看被拒的配置');
  add(fresh,'strong','450 < |x| < 600');
  add(fresh,'span','新波段　·　重新提案和验收');
  add(head,'p','从颗粒的层结构和元素浓度预测指定波段的发光强度。先看划分 '+s.seed+' 里，在旧目标下哪些特征组合没通过训练验证。');
  const oldRuns=panel(root,'旧波段记录　·　'+s.archive.failures.length+' 项被拒');
  if(!s.archive.failures.length) add(oldRuns,'p','该划分没有存档的拒绝记录。');
  for(const f of s.archive.failures){
    const item=div(oldRuns,'item'), line=div(item,'line');
    add(line,'strong',label(f.parent)+'　→　'+label(f.model));
    add(line,'span','验证改善 '+sign(f.gain)+'　·　改善标准差 '+fmt(f.sd),'small');
    add(item,'p',explanation(f.failures,f),'fail');
    add(item,'p','MAE × 100 增量 '+sign(f.mae100_increase)+'，拒绝阈值为 1.5。','small');
  }
  criteria(oldRuns);
  add(root,'p','换波段后，同一特征可能重新变得有用。我们记录每条路径四个候选中有几个未通过验收，同时检查最终预测是否更准。','notice');
}
function lesson(root,s){
  const grid=div(root,'dual'), a=s.archive.lesson;
  const text=panel(grid,'Agent 如何概括旧波段的失败','lesson');
  add(text,'p','划分 '+s.seed+'　·　仅使用该划分的旧波段失败记录，单独离线总结一次。','small');
  quote(text,'经验',a.lessons);
  quote(text,'适用范围和限制',a.limits);
  quote(text,'下一步计划',a.plan);
  const f=s.archive.failures.find(x=>x.parent==='base'&&x.feature==='interface');
  if(f&&/mae\s*增加超过\s*1\.5/i.test(a.lessons)&&f.mae100_increase<=1.5){
    add(text,'p','复核发现一处错误。基础模型加入相邻层交互后，MAE × 100 只增加了 '+fmt(f.mae100_increase,4)+'，没有超过 1.5。实际拒绝原因是改善未过门槛。M 收到的是上面未经修订的原文。','fail');
  }
  const b=panel(grid,'新波段的四条路径');
  const descriptions={
    N:'只读当前任务的信息，不读取旧波段记录。',
    H:'直接读取该划分的旧失败记录。',
    M:'读取总结的经验、限制和计划。',
    R:'每轮取残差信号前两名，选合格项中验证误差最低的配置。'
  };
  for(const k of keys){
    const item=div(b,'item');
    add(item,'strong',k+'　'+titles[k]);
    add(item,'p',descriptions[k]);
  }
  add(b,'p','前三组每轮都固定残差信号最强的一项。Task 从剩余乱序菜单另提一项，两项分别加入父模型。','notice');
  const history=details(b,'回看原始记录');
  history.open=true;
  for(const f of s.archive.failures) add(history,'p',label(f.parent)+' → '+label(f.model)+'　'+explanation(f.failures,f)+'。MAE × 100 增量 '+sign(f.mae100_increase)+'。');
}
function showArm(target,s,k,i){
  target.replaceChildren();
  const p=proposal(s,k,i), n=node(s,k,i), base=s.summary[p.parent], chosen=picked(s,k,i);
  const left=panel(target,k+' · '+titles[k]+'　'+(i?'第二轮':'首轮')+'提案');
  add(left,'p','父模型　'+label(p.parent)+'　·　验证误差 '+fmt(base.mse,3),'small');
  const chips=div(left,'menu');
  const first=p.rows.find(x=>x.model===p.anchor);
  for(const row of [first,...p.rows.filter(x=>x.model!==p.anchor)]){
    const fixed=row.model===p.anchor;
    add(chips,'span',(fixed?'固定 · ':'')+names[row.name]+' '+fmt(base.signals[row.name],3),fixed?'token':'tag');
  }
  add(left,'p','数字为各组特征与训练折外残差的最大绝对相关。'+(p.rows.length===2?'只剩一个备选项，无法自由选择。':''),'small');
  if(k==='R'){
    add(left,'p','纯规则按训练残差排序，在固定项之外再试第二强的特征，无模型调用。','notice');
  }else{
    if(i){
      const revision=action(s,k,4);
      quote(left,'M01 · Meta 给出的备选建议',revision.focus);
      add(left,'p','Task 只收到建议的特征名。可自由采纳或改选。','small');
    }
    const task=action(s,k,i?5:2);
    quote(left,(i?'T02':'T01')+' · Task 探索 '+names[task.explore],task.hypothesis);
  }
  const right=panel(target,i?'验收并冻结配置':'验收并确定下一轮的父模型');
  for(const model of [p.anchor,p.explorer]){
    const check=n.checks[model], e=check.evidence;
    const item=div(right,'item'), line=div(item,'line');
    add(line,'strong',label(model));
    add(line,'span',experimentStatus(s,k,i,model),check.failures.length?'fail':'pass');
    add(item,'p','验证误差 '+fmt(s.summary[model].mse,3)+'　·　改善 '+sign(e.mean)+'　·　门槛 '+fmt(e.sd/2),'small');
    if(check.failures.length) add(item,'p',explanation(check.failures,e),'fail');
    if(prior(s,p,model)) add(item,'p','旧波段同一父模型和候选曾被拒，本次'+(check.failures.length?'仍被拒。':'通过。'),'small');
  }
  const decision=n.state==='rollback'?'全部被拒，沿用父模型':n.state==='single'?'仅一项合格':
    (i&&k!=='R'?'Meta 在两项合格配置中选择':'按最低验证误差选择');
  add(right,'p',decision+'　·　'+label(chosen),'notice');
  if(k!=='R'){
    if(i){
      quote(right,'F · Meta 最终选择依据',action(s,k,6).reason);
    }else{
      const second=action(s,k,4);
      quote(right,'M01 · 复核关注点',second.focus);
      quote(right,'M01 · 生成的理由与建议（仅回看）',second.next_instruction);
    }
    const d=details(right,'核对截至本轮的决策和模型原话');
    for(const id of s.arms[k].calls.slice(0,i?7:5)){
      const call=s.calls[id], a=call.action;
      add(d,'p',call.stage+'　·　'+id,'small');
      const body=Object.entries(a).filter(([f])=>f!=='op').map(([f,v])=>f+'　'+v).join('\n');
      quote(d,a.op||call.stage,body);
    }
  }
  criteria(right);
}
function round(root,s,i){
  const top=panel(root,i?'第二轮　·　根据反馈再次提案':'第一轮　·　固定最强项，比较第二个实验名额','arms');
  add(top,'p',(i?'最终配置冻结后再揭晓留出成绩。':'第一轮统一按最低验证误差保留合格配置。')+'点击路径，查看提案、拒绝原因及保留依据。','small');
  const body=table(top,['路径','父模型','固定项','验收','第二项','验收','本轮保留']);
  const target=div(root,'grid');
  target.id='armDetail';
  const buttons=[];
  function choose(k){
    active=k;
    for(const item of buttons){
      item.tr.className=item.k===k?'chosen':'';
      item.btn.setAttribute('aria-pressed',String(item.k===k));
    }
    showArm(target,s,k,i);
  }
  for(const k of keys){
    const p=proposal(s,k,i), tr=add(body,'tr');
    const btn=add(add(tr,'td'),'button',k+' · '+titles[k]);
    btn.setAttribute('data-arm',k);
    btn.onclick=()=>choose(k);
    buttons.push({btn,tr,k});
    add(tr,'td',label(p.parent));
    for(const m of [p.anchor,p.explorer]){
      add(tr,'td',feature(p,m)+(prior(s,p,m)?' *':''));
      const status=experimentStatus(s,k,i,m);
      add(tr,'td',status,status==='拒绝'?'fail':status==='保留'?'pass':'');
    }
    add(tr,'td',label(picked(s,k,i)));
  }
  add(top,'p','* 表示同一父模型、同一新增特征在旧波段曾被拒。通过未选仍计为合格。R 的第二项由规则确定。','small');
  choose(active);
}
function slots(s,k){
  const records=[];
  for(const i of [0,1]){
    const p=proposal(s,k,i);
    for(const m of [p.anchor,p.explorer]){
      records.push({seed:s.seed,k,i,parent:p.parent,model:m,anchor:m===p.anchor,free:p.rows.length>2,
        bad:rejected(s,k,i,m),selected:picked(s,k,i)===m,old:Boolean(prior(s,p,m))});
    }
  }
  return records;
}
const count=(arr,test)=>arr.filter(test).length;
const rejects=rows=>count(rows,x=>x.bad);
const ratio=(a,b)=>b?a+' / '+b:'—';
const mean=f=>seeds.reduce((sum,s)=>sum+f(s),0)/seeds.length;
const paired=f=>{
  const diff=seeds.map(f), wins=count(diff,x=>x<0), ties=count(diff,x=>x===0);
  return [wins,ties,diff.length-wins-ties].join(' / ');
};
function scores(root,s){
  const scores=panel(root,'配置已冻结　·　划分 '+s.seed+' 的新波段留出成绩','scores');
  add(scores,'p','初始模型 '+fmt(s.scores.base.mse)+'　·　固定总量与同层共掺 '+fmt(s.scores['loading+overlap'].mse,3)+'　·　留出 '+s.scores.base.n+' 条。仅在最终选择完成后评分。','small');
  const t=table(scores,['路径','固定项拒绝','第二项拒绝','总拒绝','首轮保留 → 冻结配置','留出误差','减纯规则']);
  for(const k of keys){
    const tr=add(t,'tr'), rows=slots(s,k);
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',ratio(rejects(rows.filter(x=>x.anchor)),2));
    add(tr,'td',ratio(rejects(rows.filter(x=>!x.anchor)),2));
    add(tr,'td',ratio(rejects(rows),4));
    add(tr,'td',label(picked(s,k,0))+' → '+label(picked(s,k,1)));
    add(tr,'td',fmt(result(s,k),3));
    add(tr,'td',k==='R'?'—':sign(result(s,k)-result(s,'R')));
  }
  add(scores,'p','每条路径评估初始模型和四个候选，等效拟合 '+s.arms.M.logical_fits+' 次。每条 Agent 路径有七个在线决策，M 另有一次旧记录总结。纯规则没有模型调用。','notice');
  const b=panel(root,'旧波段被拒的实验，换波段后还能通过吗？','retests');
  const attempts=keys.flatMap(k=>slots(s,k));
  const retests=table(b,['旧波段父模型','候选配置','新波段复测路径','新波段验收','当轮保留路径']);
  for(const f of s.archive.failures){
    const tr=add(retests,'tr'), rows=attempts.filter(r=>r.parent===f.parent&&r.model===f.model);
    add(tr,'td',label(f.parent));
    add(tr,'td',label(f.model));
    add(tr,'td',rows.map(r=>r.k).join('、')||'—');
    add(tr,'td',!rows.length?'未复测':rows[0].bad?'再次拒绝':'通过',!rows.length?'':rows[0].bad?'fail':'pass');
    add(tr,'td',rows.filter(r=>r.selected).map(r=>r.k).join('、')||'—');
  }
  add(b,'p','只比较同划分、同父模型、同候选配置的实验。未复测的旧记录不能判断在新波段是否合格。','small');
}
function totals(root){
  const head=panel(root,'十个划分　·　每条路径提交 40 个候选','totals');
  add(head,'p','主指标是每次四个候选中有几个被拒。灰蓝表示固定项被拒，橙色表示第二项被拒，余下为合格。','small');
  const t=table(head,['路径','拒绝分布','总拒绝','固定项拒绝','首轮第二项被拒','次轮第二项被拒','平均留出 ↓','对 R 胜 / 平 / 负']);
  for(const k of keys){
    const all=seeds.flatMap(s=>slots(s,k)), total=rejects(all), fixed=rejects(all.filter(r=>r.anchor));
    const tr=add(t,'tr', '',k==='M'?'chosen':'');
    add(tr,'td',k+' · '+titles[k]);
    const bar=div(add(tr,'td'),'track');
    for(const n of [fixed,total-fixed]) add(bar,'span').style.width=100*n/all.length+'%';
    add(tr,'td',ratio(total,all.length));
    add(tr,'td',ratio(fixed,all.length/2));
    for(const i of [0,1]) add(tr,'td',ratio(rejects(all.filter(r=>!r.anchor&&r.i===i)),seeds.length));
    add(tr,'td',fmt(mean(s=>result(s,k)),3));
    add(tr,'td',k==='R'?'—':paired(s=>result(s,k)-result(s,'R')));
  }
  add(head,'p','不搜索的对照　·　基础模型 '+fmt(mean(s=>s.scores.base.mse),3)+'　·　固定总量与同层共掺 '+fmt(mean(s=>s.scores['loading+overlap'].mse),3)+'。误差均为内部留出 MSE × 1000。','notice');
  add(head,'p','最后一列按留出误差比较。前三组的第二项由 Task 提出，R 直接取残差第二名。第二轮的固定项取决于首轮保留了哪个模型。','small');
  const delta=seeds.filter(s=>picked(s,'M',1)!==picked(s,'N',1));
  const links=div(head,'row');
  add(links,'span','总结与无记忆有 '+delta.length+' 个划分的最终配置不同。点击查看第二轮，括号内为留出误差差值。','small');
  for(const s of delta){
    const btn=add(links,'button',s.seed+'（'+sign(result(s,'M')-result(s,'N'))+'）');
    btn.dataset.compare=String(s.seed);
    btn.onclick=()=>{get('seed').value=String(s.seed);active='M';go(3);};
  }
  const contrasts=panel(root,'加入记忆后，哪一步发生了变化？');
  const diffs=table(contrasts,['比较','每四项平均拒绝数差','拒绝更少 / 相同 / 更多','同菜单换提案','平均留出差','留出胜 / 平 / 负']);
  for(const [k,b] of [['M','N'],['M','H'],['H','N'],['M','R']]){
    const d=s=>rejects(slots(s,k))-rejects(slots(s,b));
    let changed=0, matched=0;
    for(const s of seeds) for(const i of [0,1]){
      const p=proposal(s,k,i), q=proposal(s,b,i);
      const list=x=>x.rows.map(r=>r.model).filter(m=>m!==x.anchor).join('|');
      if(p.rows.length>2&&p.parent===q.parent&&p.anchor===q.anchor&&list(p)===list(q)){
        matched++;
        if(p.explorer!==q.explorer) changed++;
      }
    }
    const tr=add(diffs,'tr');
    add(tr,'td',k+' 减 '+b);
    add(tr,'td',sign(mean(d)));
    add(tr,'td',paired(d));
    add(tr,'td',ratio(changed,matched));
    add(tr,'td',sign(mean(s=>result(s,k)-result(s,b))));
    add(tr,'td',paired(s=>result(s,k)-result(s,b)));
  }
  add(contrasts,'p','负差值代表前一组更低。换提案只比较父模型、固定项、候选顺序相同且至少有两个备选项的轮次。','small');
  const b=panel(root,'旧失败到了新波段，有多少次通过验收？','retests');
  const hist=table(b,['路径','复测旧失败','再次被拒','本次通过','通过且当轮保留','可自由选时第二项被拒']);
  for(const k of keys){
    const rows=seeds.flatMap(s=>slots(s,k)), old=rows.filter(x=>x.old);
    const free=rows.filter(x=>x.free&&!x.anchor);
    const tr=add(hist,'tr');
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',old.length);
    add(tr,'td',rejects(old));
    add(tr,'td',old.length-rejects(old));
    add(tr,'td',count(old,x=>x.selected));
    add(tr,'td',k==='R'?'—':ratio(rejects(free),free.length));
  }
  const unique=seeds.flatMap(s=>{
    const all=keys.flatMap(k=>slots(s,k));
    const old=new Map(s.archive.failures.map(f=>[f.parent+'|'+f.model,f]));
    return [...old.values()].map(f=>all.find(r=>r.parent===f.parent&&r.model===f.model));
  });
  const tested=unique.filter(Boolean);
  add(b,'p','以上按路径计次。按划分、父模型和候选去重，旧波段共 '+unique.length+' 项拒绝记录，复测 '+tested.length+' 项，其中 '+(tested.length-rejects(tested))+' 项在新波段通过，'+(unique.length-tested.length)+' 项未复测。','notice');
  const jump=div(b,'row');
  add(jump,'span','查看对应划分的复测记录','small');
  for(const s of seeds){
    const button=add(jump,'button',String(s.seed));
    button.setAttribute('data-seed',String(s.seed));
    button.onclick=()=>{get('seed').value=String(s.seed);go(4);};
  }
}
const nav=stages.map((text,i)=>{
  const b=add(get('steps'),'button','0'+(i+1)+' '+text);
  b.setAttribute('data-step',String(i));
  b.onclick=()=>go(i);
  return b;
});
function go(i){
  step=i;
  const s=seeds.find(x=>String(x.seed)===get('seed').value), root=get('view');
  nav.forEach((b,j)=>b.setAttribute('aria-current',j===step?'step':'false'));
  get('prevStep').disabled=step===0;
  get('nextStep').disabled=step===stages.length-1;
  get('nextStep').textContent=['查看经验','进入新波段','第二轮','揭晓留出','查看汇总','下一步'][step];
  root.replaceChildren();
  [archive,lesson,round,round,scores,totals][step](root,s,step-2);
  get('steps').scrollIntoView?.({block:'nearest'});
}
for(const s of seeds) add(get('seed'),'option',String(s.seed));
get('seed').value='30';
get('seed').onchange=()=>go(step);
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
    parser.add_argument("--check", action="store_true", help="Verify the current replay without writing it.")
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
