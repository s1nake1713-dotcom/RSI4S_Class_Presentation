"""Offline replay of the four history conditions and their paired experiment choices."""
import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory
from experiments.ranking.diagnostic import matches_archive

HERE = Path(__file__).resolve().parent

STYLE = r'''
.panel,.item,header p{overflow-wrap:anywhere}
header label{max-width:100%}
header select{max-width:min(70vw,310px)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f5;font-size:13px;padding:10px;border-radius:6px}
.records,.route,.pair,.ribbon,.dots,.bands{display:grid;min-width:0;gap:12px}
.records{grid-template-columns:minmax(0,1fr)}
.route{grid-template-columns:4fr 1.6fr 3fr;gap:18px}
.route .small{font-weight:600}
.segment{display:flex;gap:4px;margin-top:5px}
.segment button{font-size:15px;flex:1;padding:7px 3px}
.segment button[aria-pressed=true]:hover{background:#005952;color:white}
.cue{display:flex;align-items:center;gap:6px 14px;flex-wrap:wrap}
.cue strong{color:var(--sea)}
.cue span{font-size:15px}
.pair,.bands{grid-template-columns:repeat(2,minmax(0,1fr))}
.ribbon{grid-template-columns:repeat(3,minmax(0,1fr))}
.item>*+*{margin-top:8px}
.metric{padding:11px 13px;border-radius:8px;background:#f1f5f6}
.metric strong{display:block;font-size:21px;line-height:1.4}
.metric.on{background:var(--pale);color:var(--sea)}
.metric span,.metric small{display:block;font-size:14px}
.metric small{margin-top:3px;color:var(--sub)}
.tab{display:inline-flex;align-items:center;gap:6px}
.tab:before{content:"";display:block;width:9px;height:9px;border-radius:10px;background:currentColor}
#positionCheck .bands{gap:10px}
.dots{grid-template-columns:repeat(9,minmax(0,1fr));gap:4px;margin-top:7px}
.dots button{min-width:0;padding:6px 0;border:0;background:#c5e8de;color:#01483f;font:600 14px/1.6 system-ui}
.dots button.swap{background:#f9dece;color:#732805}
.dots button:hover{outline:2px solid currentColor}
.dots button:focus-visible{outline-offset:0}
.segment button{min-width:0;overflow-wrap:anywhere}
#history .line{justify-content:flex-start;gap:10px}
#history .tag{font-size:14px}
#history .tag.on{background:var(--pale);color:var(--sea);font-weight:650}
#history .tag.off{background:#eff3f5;color:var(--sub)}
#history dl{display:grid;grid-template-columns:minmax(7em,auto) 1fr;margin-bottom:0;gap:6px 12px}
#history dt{color:var(--sub)}
#history dd{margin:0}
#matrix .bandrow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
#matrix .metric{display:grid;gap:6px;align-content:start}
#matrix .meter{height:6px;background:#dce5e6;border-radius:4px;overflow:hidden}
#matrix .meter span{height:100%;background:var(--sea)}
#matrix .meter.warn span{background:#b6653b}
#matrix .meter.neutral span{background:#6985a2}
#matrix .metric b{font-size:17px}
#matrix .metric .line{gap:3px}
#matrix .metric span{font-size:14px}
#cases td button{font-size:13px}
td button{padding:4px 9px}
#cases td:first-child,#cases th:first-child{position:sticky;left:0;background:white}
#cases tr.chosen td:first-child{background:#eff8f5}
#view button:hover{border-color:var(--sea)}
.scroll{max-width:100%}
@media(max-width:940px){
  .route{grid-template-columns:2fr 3fr;gap:8px 14px}
  .route>*:first-child{grid-column:1/-1}
  .bands{grid-template-columns:minmax(0,1fr)}
}
@media(max-width:740px){
  .ribbon{grid-template-columns:minmax(0,1fr);gap:7px}
  #matrix .bandrow{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
  #matrix .metric span{font-size:13px}
  #matrix .metric .line{gap:2px}
  #history dl{display:block}
  #history dt{margin-top:7px;font-size:13px}
  .route{grid-template-columns:minmax(0,1fr)}
  .route>*:first-child .segment{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
  .metric{padding:8px 10px}
  .metric strong{font-size:17px}
  .metric span,.metric small{font-size:13px}
  .route{gap:6px 10px}
  .segment button{font-size:14px;padding:6px 0}
  .cue{gap:4px 9px}
  .cue span{font-size:14px}
  .pair{gap:7px}
  .dots{gap:2px}
  .dots button{font-size:12px}
  td,th{padding:7px 5px}
}
'''

REPLAY = r'''
const cases=JSON.parse(get('records').textContent);
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const label=m=>m.split('+').map(x=>names[x]||x).join(' + ');
const feature=m=>m.split('+').find(x=>x!=='overlap');
const extra=m=>label(feature(m));
const signal=(s,m)=>s.signals[feature(m)];
const full=(p,m)=>'第 '+(p.menu.indexOf(m)+1)+' 项 · '+extra(m);
const fixed=s=>s.stage==='T01'?s.fixed:s.model;
const fmt=(v,n=3)=>v.toFixed(n);
const sign=(v,n=3)=>(v>0?'+':'')+fmt(v,n);
const result=f=>f.length?'拒绝':'通过';
const reason=c=>c.startsWith('region_')?c.slice(7)+' 层组退化':({gain:'改善不足',mae:'绝对误差超限',refit:'重拟合失败'}[c]||c);
const causes=f=>f.length?f.map(reason).join('、'):'无拒绝原因';
const yes=b=>b?'是':'否';
const ratio=(num,n)=>n?num+' / '+n:'—';
const count=(xs,f)=>xs.filter(f).length;
const rate=(xs,f)=>ratio(count(xs,f),xs.length);
const mean=(xs,f)=>xs.reduce((sum,x)=>sum+f(x),0)/xs.length;
const steps=['回看预测','修订假设','检查预报','下一次实验','冻结评分','配对汇总'];
const modes={A:'完整历史',D:'方向反馈',H:'假设记忆',N:'无历史'};
const orders={F:'原序',R:'反序'};
const ranks={L:'模型排序',P:'预报规则',S:'残差规则'};
const short=k=>modes[k[0]]+' · '+ranks[k.at(-1)];
const histories=Object.keys(modes);
const strategies=Object.keys(ranks).flatMap(r=>histories.map(m=>m+r));
let step=0,active='AFL';
function row(body,values,chosen=false){
  const tr=add(body,'tr','',chosen?'chosen':'');
  for(const v of values) add(tr,'td',v);
  return tr;
}
function metric(box,name,value,focus=false,hint=''){
  const tile=div(box,'metric'+(focus?' on':''));
  add(tile,'span',name,'small');
  add(tile,'strong',value);
  if(hint) add(tile,'small',hint);
}
function raw(box,title,data){
  add(details(box,title),'pre',JSON.stringify(data,null,2));
}
function jump(s,k,i){
  active=k;
  get('seed').value=s.id;
  go(i);
}
function rules(box){
  const d=details(box,'各项验收条件与计量单位');
  add(d,'p','误差变化统一按候选减父模型计算，负数表示误差下降。七次配对的平均 MSE 变化必须小于负的半个样本标准差，MSE 及其标准差均乘 1000。MAE × 100 增量不得超过 1.5。');
  add(d,'p','若任一层数组的 MSE 比父模型上升超过 10%，且七次里至少六次变差，则拒绝。重拟合也必须通过。表中数值四舍五入，判定时使用未舍入值。');
  add(d,'p',Object.keys(names).filter(k=>k!=='base').map(k=>k+' · '+names[k]).join('　'),'small');
}
function context(box,s){
  add(box,'p',s.id+'　·　划分 '+s.seed+'　·　来源 '+s.sources.join('、')+'　·　原'+(s.stage==='T01'?'第一轮':'第二轮'),'small');
}
function detail(box,x){
  const t=table(box,['检查项','变化量或状态','条件','结果']);
  for(const [code,name,v,bound] of [
    ['gain','MSE × 1000',sign(x.delta),'< '+fmt(-x.sd/2)],
    ['mae','MAE × 100',sign(x.mae),'≤ 1.5'],
    ['refit','重拟合',result(x.refit?[]:['refit']),'须通过']
  ]) row(t,[name,v,bound,x.failures.includes(code)?'拒绝':'通过']);
  for(const [g,v] of Object.entries(x.groups)){
    row(t,[g+' 层组',sign(v.delta_pct,2)+'%','变差 '+v.worse+' / 7',x.failures.includes('region_'+g)?'拒绝':'通过']);
  }
  add(box,'p','层数组误差上升超过 10% 且至少六次变差时拒绝。','small');
}
function origin(root,s,k,p){
  const box=panel(root,'先看归档实验当时的预测','prior');
  context(box,s);
  add(box,'p',label(s.parent)+' → '+label(s.model)+'。在旧波段曾出现'+Object.keys(s.pred.conditions).map(reason).join('、')+'。四组从同一条记录出发，在下一轮预报时才改变可见信息。','notice');
  const t=table(box,['归档项目','当时判断','预报误差变化','七次中变差']);
  for(const [code,v] of Object.entries(s.pred.conditions)){
    const f=s.pred.numbers[code];
    row(t,[reason(code),v,f?sign(f.delta)+(code==='gain'?'':'%'):'未预报数值',f?f.worse+' 次':'—']);
  }
  row(t,['整体验收',s.pred.expected,'—','—'],true);
  quote(box,'归档预报依据（供回看，本轮提示未附此原文）',s.pred.basis);
  add(box,'p','按“候选减父模型”记误差变化，正值代表变差。全局误差用 MSE × 1000，分层误差用相对变化百分数。','small');
  const a=p.actions[0];
  const review=panel(root,'这次重跑从哪里开始？','initial');
  add(review,'p','看到历史实测之前，Task 先审视旧预测。后续只有一个名额，要从两个在同层共掺上扩展的方案中选一个。');
  quote(review,'Task 事前分析',a.hypothesis);
  raw(review,'查看 Task 第一次调用',a);
  rules(review);
}
function revision(root,s,k,p){
  const box=panel(root,'哪一个判断与实测不符？','diagnosis');
  context(box,s);
  const t=table(box,['归档项目','当时判断','实测判定']);
  for(const [code,v] of Object.entries(s.pred.conditions)){
    row(t,[reason(code),v,s.actual.includes(code)?'仍在':'消失']);
  }
  row(t,['整体验收',s.pred.expected,result(s.actual)],true);
  add(box,'p','归档实验为 '+label(s.model)+'。程序核对结果为“'+s.truth+'”，'+causes(s.actual)+'。','notice');
  detail(box,s.actuals[s.model]);
  const review=panel(root,'从旧证据到下一条假设','revision');
  quote(review,'Meta 自评为“'+p.actions[1].site+'”',p.actions[1].reason);
  add(review,'p',p.revision,'notice');
  quote(review,'Meta 提出的依据，仅供回看',p.actions[2].basis);
  add(review,'p','所有组的 Meta 都先看到归档实验的测量结果。后续独立预报采用单独的请求，只有下方列出的历史信息被传入。','small');
  raw(review,'查看两次 Meta 调用',p.actions.slice(1,3));
  rules(review);
  historyCard(root,s,k,p);
}
function historyCard(root,s,k,p){
  const box=panel(root,'下一步预报者能看到哪些历史？','history');
  const h=p.history;
  const tags=div(box,'line');
  add(tags,'b',modes[k[0]]);
  for(const [key,name] of [['measured','实测数值'],['directions','方向卡'],['revision','假设']]){
    const visible=key in h;
    add(tags,'span',name+' · '+(visible?'可见':'不传入'),'tag '+(visible?'on':'off'));
  }
  const intro={
    A:'提供旧实验的测量卡和按 Meta 所选字段生成的假设。',
    D:'只给出旧实验的对照模型、误差变化方向和拒绝原因，隐藏误差幅度及变差次数。',
    H:'只给出结构化假设，包含旧实验的名称。预测者看不到 Meta 的理由或旧测量卡。',
    N:'历史字段为空。旧实验、Meta 的判断和假设均不传入预报请求。'
  };
  add(box,'p',intro[k[0]],'notice');
  if(h.revision) add(box,'p',h.revision);
  if(h.measured){
    const x=h.measured;
    const t=table(box,['旧实验','全局变化','标准差','MAE 变化','实测验收']);
    row(t,[label(s.model),sign(x.delta,6),fmt(x.sd,6),sign(x.mae,6),result(x.failures)]);
    detail(details(box,'展开旧实验的分层测量与验收条件'),x);
  }
  if(h.directions){
    const x=h.directions, list=add(box,'dl');
    for(const [name,value] of [
      ['归档实验',label(h.archived_parent)+' → '+label(h.archived_model)],
      ['平均误差','MSE '+x.delta+'　·　MAE '+x.mae],
      ['各层组 MSE',Object.entries(x.groups).map(([g,v])=>g+' 层组 '+v).join('　·　')],
      ['拒绝原因',causes(x.failures)]
    ]){
      add(list,'dt',name);add(list,'dd',value);
    }
  }
  add(box,'p','四组都能看到当前父模型的验证误差、单个候选的说明及残差信号。Meta 的自由文本依据仅留在回放日志里。','small');
  raw(box,'查看预报请求里的完整历史字段',h);
}
const fields=x=>[x.delta,x.sd,x.mae,...['1','2','3','4'].flatMap(g=>[x.groups[g].delta_pct,x.groups[g].worse])];
function compare(p){
  const [a,b]=p.menu.map(m=>p.final[m]);
  const left=fields(a),right=fields(b);
  const by=!!a.failures.length!==!!b.failures.length?'gate':a.delta!==b.delta?'delta':'tie';
  return {different:left.some((x,i)=>x!==right[i]),delta:a.delta!==b.delta,by};
}
const basis={gate:'两项预报的验收不同，规则优先选预计通过的一项。',delta:'两项预报的验收相同，规则按较低的全局误差变化选择。',tie:'验收与全局误差预报都相同，规则只能按固定特征顺序选择。'};
function compareHistory(root,s,k){
  const box=panel(root,'同一对候选在四组中有何不同？','localContrast');
  const t=table(box,['历史条件','首项 ΔMSE','次项 ΔMSE','整套数值与旧记录相同','两项数值有别','规则如何选']);
  const source={gate:'预计验收',delta:'误差变化',tie:'固定次序'};
  for(const m of histories){
    const a=s.paths[m+k.slice(1)], x=compare(a);
    row(t,[modes[m],...a.menu.map(c=>sign(a.final[c].delta,6)),ratio(count(a.menu,c=>a.echo[c]),2),yes(x.different),source[x.by]],m===k[0]);
  }
  add(box,'p','此处固定'+orders[k[1]]+'，只比较已登记的预报。两套数值不同，仍有可能给出相同的验收和全局误差预报。','small');
}
function registered(root,s,k,p){
  historyCard(root,s,k,p);
  const box=panel(root,'先登记数字，再由程序判断能否通过','predictions');
  add(box,'p','两个候选分开预报，每次只看到当前这一个候选的说明与残差信号。数值变化均按候选减父模型计算，尚未揭晓新候选的实测。','notice');
  const g=div(box,'grid');
  for(const m of p.menu){
    const b=div(g,'item'), head=div(b,'line'), f=p.final[m];
    add(head,'h3',full(p,m));
    add(head,'span','预计'+result(f.failures),'tab '+(f.failures.length?'fail':'pass'));
    add(b,'p','残差相关 '+fmt(signal(s,m),4)+'　·　预报标准差 '+fmt(f.sd),'small');
    detail(b,f);
    add(b,'p',causes(f.failures),f.failures.length?'fail':'pass');
  }
  const copy=panel(root,'逐项核对 · 新预测与旧实测','archiveCheck');
  const archived=s.actuals[s.model];
  const copyTable=table(copy,['来源','全局变化','标准差','MAE 变化','11 个数字与归档相同']);
  row(copyTable,['旧实验 · '+label(s.model),...['delta','sd','mae'].map(v=>fmt(archived[v],6)),'—']);
  for(const m of p.menu){
    row(copyTable,['新预报 · '+extra(m),...['delta','sd','mae'].map(v=>fmt(p.final[m][v],6)),yes(p.echo[m])]);
  }
  add(copy,'p','加上四个层数组的变化百分数和变差次数，合计 11 个数字。用完整历史提供的六位小数核查各组。重拟合状态另计。只有完整历史组的预报请求附有旧实测数值。','small');
  const extraRows=table(details(copy,'核对分层预报与旧实测的其余八个数字'),['指标','旧实验',...p.menu.map(extra)]);
  for(const g1 of ['1','2','3','4']){
    const vals=[archived,...p.menu.map(m=>p.final[m])].map(x=>x.groups[g1]);
    row(extraRows,[g1+' 层组 · 变化',...vals.map(v=>sign(v.delta_pct,6)+'%')]);
    row(extraRows,[g1+' 层组 · 变差次数',...vals.map(v=>v.worse)]);
  }
  add(copy,'p',basis[compare(p).by],'notice');
  compareHistory(root,s,k);
  rules(box);
  raw(box,'查看两次预报的原始输出',p.actions.slice(3,5));
  const order=panel(root,'调换位置，同一特征的预报会变吗？','swap');
  const t=table(order,['同一新增特征','原序 ΔMSE','反序 ΔMSE','原序判定','反序判定','同判']);
  for(const m of s.menu){
    const [a,b]=['F','R'].map(o=>s.paths[k[0]+o+k[2]].final[m]);
    const same=!!a.failures.length===!!b.failures.length;
    row(t,[extra(m),sign(a.delta),sign(b.delta),result(a.failures),result(b.failures),yes(same)],same);
  }
  add(order,'p','按特征名对齐两个方向。同判只表示预计都通过或都拒绝，判定是否正确需等实测。','small');
}
function experiment(root,s,k,p){
  const next=panel(root,'把同一份登记交给三种排序方法','experiment');
  add(next,'p','模型排序时可见当前父模型、两个候选的说明、残差信号和登记结果。排序请求不另附归档实验或 Meta 修订。','small');
  const picks=table(next,['方法','选择','预报判定','预报 ΔMSE','残差相关']);
  for(const [r,title] of Object.entries(ranks)){
    const m=s.paths[k.slice(0,2)+r].chosen, f=p.final[m];
    row(picks,[title,full(p,m),result(f.failures),sign(f.delta),fmt(signal(s,m),4)],r===k[2]);
  }
  add(next,'p','本路径按'+ranks[k[2]]+'执行 '+full(p,p.chosen)+'。'+{
    L:'采用 Task 的建议。',P:'预计合格者优先，再选预报误差变化更小的方案。',S:'只看与父模型残差的最大绝对相关，取较大者。'
  }[k[2]],'notice');
  add(next,'p','规则并列时按元素总量、邻层界面、径向分布的固定次序处理。三种排序共享前六次调用，模型建议只决定模型排序路径的选择。','small');
  quote(next,'Task 推荐'+extra(p.proposal)+'的理由',p.actions[5].reason);
  raw(next,'查看 Task 建议',p.actions[5]);
  const b=panel(root,'所选特征通过实际验收了吗？','selection');
  const f=p.final[p.chosen], obs=s.actuals[p.chosen];
  const t=table(b,['所选实验','ΔMSE','配对标准差','ΔMAE','验收','原因']);
  for(const [name,v] of [['登记',f],['实测',obs]]){
    row(t,[name,sign(v.delta),fmt(v.sd),sign(v.mae),result(v.failures),causes(v.failures)],v===obs);
  }
  detail(details(b,'核对所选实验的各层实测'),obs);
  const models=table(b,['名额','模型','验证误差','验收','提交']);
  for(const m of [fixed(s),p.chosen]){
    row(models,[m===p.chosen?'本轮选择':'共同项',label(m),fmt(s.validation[m]),result(s.actuals[m].failures),yes(m===p.artifact)],m===p.artifact);
  }
  add(b,'p','最终提交 '+label(p.artifact)+'。'+(p.artifact==='overlap'?'两项都被拒，回退到同层共掺。':'可提交的模型仅限通过实测验收的方案。'),'notice');
  quote(b,'Meta 选模',p.actions[6].reason);
  quote(b,'Meta 对假设的更新',p.actions[6].update);
  raw(b,'查看最后一次调用',p.actions[6]);
  add(b,'p','未选项的实测和内部留出成绩在下一步揭晓。','small');
}
const valid=(s,m)=>!s.actuals[m].failures.length;
const unique=s=>count(s.menu,m=>valid(s,m))===1;
const best=(s,m)=>s.menu.every(other=>valid(s,m)===valid(s,other)?
  s.validation[m]<=s.validation[other]:valid(s,m));
function scoreBoard(root,s,k,p){
  const box=panel(root,'封存后揭晓两个候选的实测成绩','scores');
  context(box,s);
  add(box,'p','只有所选候选和共同项进入本路径的验收与选模。现在核对另一项的结果，按合格优先、再按验证误差低者判断是否选优。','notice');
  const t=table(box,['新增特征','预计验收','实际验收','实测 ΔMSE','验证误差','是否执行']);
  for(const m of p.menu){
    const v=s.actuals[m];
    row(t,[full(p,m),result(p.final[m].failures),result(v.failures),sign(v.delta),fmt(s.validation[m]),yes(m===p.chosen)],m===p.chosen);
  }
  const g=div(box,'ribbon');
  metric(g,'本次选中的实验',result(s.actuals[p.chosen].failures),valid(s,p.chosen),unique(s)?'仅一项能通过':'两项验收结论相同');
  metric(g,'是否选中更优项',yes(best(s,p.chosen)),best(s,p.chosen),extra(p.chosen));
  metric(g,'提交模型的内部留出误差',fmt(s.outer[p.artifact]),false,label(p.artifact));
  const other=panel(root,'同一记录的二十四条路径','paired');
  const table1=table(other,['路径','历史与排序','顺序','所选特征','实测验收','验证误差','提交模型','留出误差']);
  for(const r of strategies){
    for(const o of ['F','R']){
      const id=r[0]+o+r[1], x=s.paths[id];
      row(table1,[id,short(id),orders[o],full(x,x.chosen),result(s.actuals[x.chosen].failures),
        fmt(s.validation[x.chosen]),label(x.artifact),fmt(s.outer[x.artifact])],k===id);
    }
  }
  add(other,'p','验证误差取所选实验，内部留出误差取最终提交模型。共同项可能胜出，两个成绩不一定来自同一模型。','small');
  add(other,'p','每条路径 7 次有效调用、'+p.logical_fits+' 次等效拟合。固定历史条件和顺序后，三种排序使用同一份预报，各自完成最后一次模型调用。','small');
}
function registeredSummary(root,xs,heading,id,contrastId){
  const box=panel(root,heading,id);
  const t=table(box,['历史条件','全部 11 个数相同','全局变化相同','预报验收正确','合格项判对','拒绝项判对','换序同判']);
  const contrast=panel(root,'两个候选能否被区分？ · '+xs.length+' 条记录',contrastId);
  const pairsTable=table(contrast,['历史条件','数值有别','全局变化有别','预计验收有别','靠误差选择','靠固定次序']);
  for(const mode of histories){
    const a=joined(xs,mode+'P');
    const preds=a.flatMap(({s,p})=>p.menu.map(m=>({echo:p.echo[m],delta:p.final[m].delta===s.old_delta,
      pass:valid(s,m),predict:!p.final[m].failures.length})));
    const recall=pass=>rate(preds.filter(x=>x.pass===pass),x=>x.predict===pass);
    const reversed=xs.flatMap(s=>s.menu.map(m=>{
      const [f,r]=['F','R'].map(o=>s.paths[mode+o+'L'].final[m]);
      return !!f.failures.length===!!r.failures.length;
    }));
    row(t,[modes[mode],rate(preds,v=>v.echo),rate(preds,v=>v.delta),rate(preds,v=>v.pass===v.predict),
      recall(true),recall(false),rate(reversed,Boolean)],mode===active[0]);
    const results=a.map(({p})=>compare(p));
    row(pairsTable,[modes[mode],rate(results,v=>v.different),rate(results,v=>v.delta),
      ...['gate','delta','tie'].map(by=>rate(results,v=>v.by===by))],mode===active[0]);
  }
  add(box,'p','前两列与归档实验实测比对。每份预报只计一次，四组各有 '+xs.length*4+' 项预报。末列按同一记录的同一特征，比较正反序下的预计验收是否相同。','small');
  add(contrast,'p','每对预报只计一次。数值有别指 11 个数字中至少一个不同。后三列给出预报规则选择的依据，依次看预计验收、全局误差变化、固定的特征次序。','small');
}
function joined(xs,r){
  return xs.flatMap(s=>['F','R'].map(o=>{
    const p=s.paths[r[0]+o+r[1]];
    return {s,p,m:p.chosen};
  }));
}
function same(s,r){
  return s.paths[r[0]+'F'+r[1]].chosen===s.paths[r[0]+'R'+r[1]].chosen;
}
function choices(root,xs,id,title){
  const b=panel(root,title,id);
  const one=xs.filter(unique);
  add(b,'p',xs.length+' 条原记录中有 '+one.length+' 条仅一项能通过。每条记录正反序各跑一次，各占一半权重。','small');
  const t=table(b,['历史 · 排序','换序选同一项','选第二项','实选合格','唯一合格时命中','选优','两次都选优','所选验证均值','最终留出均值']);
  for(const r of strategies){
    const a=joined(xs,r), only=a.filter(v=>unique(v.s));
    row(t,[short(r),rate(xs,s=>same(s,r)),rate(a,v=>v.p.menu[1]===v.m),
        rate(a,v=>valid(v.s,v.m)),rate(only,v=>valid(v.s,v.m)),rate(a,v=>best(v.s,v.m)),
        rate(xs,s=>['F','R'].every(o=>best(s,s.paths[r[0]+o+r[1]].chosen))),
        fmt(mean(a,v=>v.s.validation[v.m])),fmt(mean(a,v=>v.s.outer[v.p.artifact]))],
        active[0]+active[2]===r);
  }
  add(b,'p','选优先看实际验收，同样合格或同样被拒时看验证误差。残差规则忽略预报，对同一案例的选择应始终一致。','small');
}
function pairedChanges(root,xs){
  const b=panel(root,'固定排序，与完整历史逐项对照','effects');
  const t=table(b,['对比','排序','改选','验收好 / 平 / 差','选优好 / 平 / 差','验证误差变化','留出误差变化']);
  for(const r of Object.keys(ranks)){
    const x=joined(xs,'A'+r);
    for(const h of histories.slice(1)){
      const y=joined(xs,h+r), pairs=x.map((v,i)=>[v,y[i]]);
      const diffs=f=>pairs.map(([v,w])=>f(w)-f(v));
      const moves=f=>{
        const d=diffs(f);
        return [count(d,x=>x>0),count(d,x=>x===0),count(d,x=>x<0)].join(' / ');
      };
      row(t,[modes.A+' → '+modes[h],ranks[r],rate(pairs,([v,w])=>v.m!==w.m),
        moves(v=>valid(v.s,v.m)),moves(v=>best(v.s,v.m)),
        sign(mean(diffs(v=>v.s.validation[v.m]),x=>x)),sign(mean(diffs(v=>v.s.outer[v.p.artifact]),x=>x))],
        h===active[0]&&r===active[2]);
    }
  }
  add(b,'p','在同一记录、同一顺序、同一选法内配对。变化为右侧减左侧，误差下降记为负值。所选实验和最终提交模型可能不同。','small');
}
function positions(root,xs){
  const b=panel(root,'换序后，是跟着特征走，还是跟着位置走？','positionCheck');
  add(b,'p','同一条记录使用两种展示顺序。绿色表示所选特征没变，橙色表示仍选同一位置、换了特征。点击编号核对成绩。','small');
  const g=div(b,'bands');
  for(const r of strategies){
    const tile=div(g,'metric');
    const line=div(tile,'line');
    add(line,'b',short(r));
    add(line,'span','同一特征 '+rate(xs,s=>same(s,r)));
    const a=div(tile,'dots');
    for(const s of xs){
      const btn=add(a,'button',s.id,same(s,r)?'':'swap');
      const id=r[0]+'F'+r[1], switched=r[0]+'R'+r[1];
      btn.title=s.id+' · '+extra(s.paths[id].chosen)+' → '+extra(s.paths[switched].chosen);
      btn.setAttribute('aria-label',short(r)+' '+btn.title);
      btn.onclick=()=>jump(s,id,4);
    }
  }
}
function resolved(root,xs){
  const box=panel(root,'少重复旧值以后，模型改报了什么？','constants');
  const t=table(box,['历史条件','全局变化的不同取值数','最常见预报 × 次数','预计 MAE 超限','实际 MAE 超限','两项都合格时选优','仅一项合格时命中']);
  for(const k of histories){
    const paths=joined(xs,k+'L');
    const v=paths.flatMap(({s,p})=>p.menu.map(m=>({value:p.final[m].delta,mae:p.final[m].mae,observed:s.actuals[m].mae})));
    const freqs=new Map();
    for(const item of v) freqs.set(item.value,(freqs.get(item.value)||0)+1);
    const peak=[...freqs].sort((a,b)=>b[1]-a[1])[0];
    row(t,[modes[k],String(freqs.size),sign(peak[0])+' × '+peak[1],rate(v,x=>x.mae>1.5),rate(v,x=>x.observed>1.5),
      rate(paths.filter(x=>x.s.menu.every(m=>valid(x.s,m))),x=>best(x.s,x.m)),
      rate(paths.filter(x=>unique(x.s)),x=>valid(x.s,x.m))],k===active[0]);
  }
  add(box,'p','事后核对。前四个指标看预报层，最后两列固定用模型排序。每条记录正反各计一次。MAE × 100 增量超过 1.5 就会触发拒绝，即使模型预期全局 MSE 下降。','small');
  for(const s of xs.filter(unique)){
    const b=add(box,'button','检查 '+s.id+' 的预报和唯一合格方案');
    b.onclick=()=>jump(s,'HRL',4);
  }
}
function summary(root){
  const wrong=cases.filter(s=>s.truth!=='全对'), good=cases.filter(s=>s.truth==='全对');
  const top=panel(root,'隐藏旧数值后，Agent 能否区分候选、选中合格项？','matrix');
  add(top,'p','先看原先判错的 '+wrong.length+' 条记录。下方每组的预报独立生成，四张卡片的排序方式固定为'+ranks[active[2]]+'。');
  const switches=div(top,'row');
  for(const [k,title] of Object.entries(ranks)){
    const btn=add(switches,'button',title);
    btn.setAttribute('aria-pressed',String(k===active[2]));
    btn.setAttribute('data-summary-rank',k);
    btn.onclick=()=>{active=active.slice(0,2)+k;go(5)};
  }
  const cards=div(top,'bandrow');
  for(const mode of histories){
    const ps=joined(wrong,mode+active[2]);
    const echo=ps.flatMap(({p})=>p.menu.map(m=>p.echo[m]));
    const one=ps.filter(({s})=>unique(s));
    const card=div(cards,'metric'+(mode===active[0]?' on':''));
    add(card,'b',modes[mode]);
    function bar(title,xs,hit,kind=''){
      const n=count(xs,hit);
      const line=div(card,'line');
      add(line,'span',title);
      add(line,'span',ratio(n,xs.length));
      const track=div(card,'meter '+kind);
      const mark=add(track,'span');
      mark.style.width=(xs.length?n/xs.length*100:0)+'%';
    }
    bar('旧值全同',echo,Boolean,'warn');
    bar('数值有别',ps,({p})=>compare(p).different,'neutral');
    bar('实选合格',ps,({s,m})=>valid(s,m));
    bar('唯一命中',one,({s,m})=>valid(s,m));
    bar('选优',ps,({s,m})=>best(s,m));
  }
  add(top,'p','橙色统计新预报与旧实测的 11 个数完全一致。蓝色统计两个新候选的预报至少有一个数不同。绿色看实际执行的结果。唯一命中只看两项中恰好一项能通过的记录。','notice');
  resolved(root,wrong);
  registeredSummary(root,wrong,'预报与旧实测 · 原先判错的记录','forecastTotal','contrast');
  choices(root,wrong,'totals','选中了哪些实验？ · 原先判错的记录');
  pairedChanges(root,wrong);
  positions(root,wrong);
  registeredSummary(root,good,'预报与旧实测 · 原先判对的记录','controlForecast','controlContrast');
  choices(root,good,'controlsTotal','选中了哪些实验？ · 原先判对的记录');
  const b=panel(root,'逐例核对实验选择','cases');
  add(b,'p','点击记录编号查看修订。表中依次为原序与反序所选的特征。点击特征可回看这一组选法的冻结评分。当前展示'+ranks[active[2]]+'，可在汇总页顶部切换。','small');
  const subset=strategies.filter(r=>r[1]===active[2]);
  const t=table(b,['记录','原判断','合格项数',...subset.map(r=>modes[r[0]])]);
  for(const s of cases){
    const tr=add(t,'tr','',s.id===get('seed').value?'chosen':'');
    const btn=add(add(tr,'td'),'button',s.id);
    btn.setAttribute('data-seed',s.id);
    btn.onclick=()=>jump(s,active,1);
    add(tr,'td',s.truth);
    add(tr,'td',String(count(s.menu,m=>valid(s,m))));
    for(const r of subset){
      const pair=['F','R'].map(o=>extra(s.paths[r[0]+o+r[1]].chosen));
      const button=add(add(tr,'td'),'button',pair.join(' → '));
      button.onclick=()=>jump(s,r[0]+'F'+r[1],4);
    }
  }
}
const pages=[origin,revision,registered,experiment,scoreBoard,summary];
const nav=steps.map((text,i)=>{
  const b=add(get('steps'),'button','0'+(i+1)+' '+text);
  b.setAttribute('data-step',String(i));
  b.onclick=()=>go(i);
  return b;
});
function go(i){
  step=i;
  const s=cases.find(c=>c.id===get('seed').value), root=get('view');
  nav.forEach((b,j)=>b.setAttribute('aria-current',j===step?'step':'false'));
  get('prevStep').disabled=i===0;
  get('nextStep').disabled=i===steps.length-1;
  get('nextStep').textContent=['查看修订','核对预报','查看执行','查看留出','查看汇总','下一步'][i];
  root.replaceChildren();
  if(i===steps.length-1){
    summary(root);
  }else{
    const controls=panel(root,'','controls');
    const line=div(controls,'route'), cue=div(controls,'cue'), content=div(root,'records'), buttons=[];
    function show(k){
      active=k;
      controls.setAttribute('data-active',k);
      for(const [b,slot,value] of buttons) b.setAttribute('aria-pressed',String(k[slot]===value));
      cue.replaceChildren();
      add(cue,'strong','路径 '+k);
      const p=s.paths[k];
      if(i>=2){
        for(const m of p.menu) add(cue,'span',full(p,m));
      }else add(cue,'span','先审视历史记录，下一轮候选尚未展示。');
      content.replaceChildren();
      pages[i](content,s,k,p);
    }
    for(const [slot,key,name,labels] of [[0,'mode','下轮预报可见的历史',modes],[1,'order','展示顺序',orders],[2,'rank','选择下一次实验',ranks]]){
      const item=div(line,'switch');
      add(item,'div',name,'small');
      const segment=div(item,'segment');
      segment.setAttribute('role','group');
      segment.setAttribute('aria-label',name);
      for(const [value,title] of Object.entries(labels)){
        const b=add(segment,'button',title);
        b.setAttribute('data-'+key,value);
        b.onclick=()=>show(active.slice(0,slot)+value+active.slice(slot+1));
        buttons.push([b,slot,value]);
      }
    }
    show(active);
  }
  get('steps').scrollIntoView?.({block:'nearest'});
}
for(const s of cases){
  const opt=add(get('seed'),'option',s.id+' · 划分 '+s.seed);
  opt.value=s.id;
}
get('seed').onchange=()=>go(step===5?0:step);
get('prevStep').onclick=()=>{if(step>0) go(step-1);};
get('nextStep').onclick=()=>{if(step<steps.length-1) go(step+1);};
go(0);
</script>
</body>
</html>
'''


def _page():
    template = memory.PAGE
    head = template[:template.index('const seeds=')]
    head = head.replace('</style>', STYLE + '</style>')
    head = head.replace('跨波段实验记忆', '历史信息消融')
    head = head.replace('换一个波段，记住过去的失败能减少无效尝试吗？',
                        '隐藏旧实验数值，Agent 能分辨新候选吗？')
    head = head.replace('数据划分　<select', '案例　<select')
    head = head.replace('误差均为 MSE × 1000', '验证与留出误差为 MSE × 1000')
    common = template[template.index('function add('):template.index('function experimentStatus(')]
    return head + common + REPLAY


def _observed(check):
    ev = check['evidence']
    failures = check['failures']
    return dict(delta=-ev['mean'], sd=ev['sd'], mae=ev['mae100_increase'],
                refit='refit' not in failures, failures=failures,
                groups={key: dict(delta_pct=100*g['drift'], worse=g['worse'])
                        for key, g in ev['groups'].items()})


def _record(case):
    record = {k: case[k] for k in ('id', 'seed', 'sources', 'stage', 'parent', 'model', 'pred',
                                   'actual', 'truth', 'fixed', 'menu')}
    record["old_delta"] = round(-case["checks"][case["model"]]["evidence"]["mean"], 6)
    record['signals'] = case['summary']['overlap']['signals']
    record['validation'] = {m: x['mse'] for m, x in case['summary'].items()}
    record['outer'] = {m: x['mse'] for m, x in case['scores'].items()}
    record['actuals'] = {m: _observed(x) for m, x in case['checks'].items()}
    if record['actuals'][case['model']]['failures'] != case['actual']:
        raise ValueError('Archived measurement differs from source')
    paths = record['paths'] = {}
    for mode in 'ADHN':
        for order in 'FR':
            original = case['arms'][mode+order+'L']
            for selector in 'LPS':
                k = mode+order+selector
                p = case['arms'][k]
                if (len(p['calls']) != 7 or p['menu'] != case['menu'][::1 if order == 'F' else -1]
                        or p['chosen'] not in p['menu'] or p['artifact'] not in p['eligible']
                        or p['final'] != original['final'] or p['proposal'] != original['proposal']
                        or p['history'] != original['history'] or p['revision'] != original['revision']):
                    raise ValueError('Inconsistent replay path '+case['id']+' '+k)
                paths[k] = {key: p[key] for key in ('menu', 'final', 'revision', 'history', 'proposal', 'chosen',
                                                    'eligible', 'artifact', 'logical_fits')}
                paths[k]['echo'] = {m:matches_archive(case, v) for m,v in p['final'].items()}
                paths[k]['actions'] = [call['action'] for call in p['calls']]
    return record


def build(trial: Path) -> str:
    data = json.loads(trial.read_text(encoding='utf-8'))
    records = [_record(c) for c in data['cases']]
    if len(records) != 15 or sum(s['truth'] != '全对' for s in records) != 9:
        raise ValueError('Expected all 15 cases, 9 prior errors and 6 correct controls')
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    payload = payload.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')
    return _page().replace('__PAYLOAD__', payload)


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
