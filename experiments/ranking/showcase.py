"""An offline, time-ordered replay of MAT_05 prediction and ranking decisions."""
import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory
from .diagnostic import matches_archive, tie_sensitivity

HERE = Path(__file__).resolve().parent

STYLE = r'''
.panel,.item,header p{overflow-wrap:anywhere}
header label{max-width:100%}
header select{max-width:min(70vw,310px)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f5;font-size:13px;padding:10px;border-radius:6px}
.records,.route,.pair,.ribbon,.dots,.bands{display:grid;min-width:0;gap:12px}
.records{grid-template-columns:minmax(0,1fr)}
.route{grid-template-columns:2fr 2fr 3fr;gap:20px}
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
td button{padding:4px 9px}
#cases td:first-child,#cases th:first-child{position:sticky;left:0;background:white}
#cases tr.chosen td:first-child{background:#eff8f5}
#view button:hover{border-color:var(--sea)}
.scroll{max-width:100%}
@media(max-width:940px){
  .route{grid-template-columns:1fr 1fr;gap:8px 14px}
  .route>*:last-child{grid-column:1/-1}
  .bands{grid-template-columns:minmax(0,1fr)}
}
@media(max-width:740px){
  .ribbon{grid-template-columns:minmax(0,1fr);gap:7px}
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
const modes={J:'联合预测',I:'独立预测'};
const orders={F:'原序',R:'反序'};
const ranks={L:'模型排序',P:'预报规则',S:'残差规则'};
const short=k=>modes[k[0]].slice(0,2)+' · '+ranks[k.at(-1)];
const strategies=['JL','IL','JP','IP','JS','IS'];
let step=0,active='JFL';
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
  add(box,'p',label(s.parent)+' → '+label(s.model)+'。在旧波段曾出现'+Object.keys(s.pred.conditions).map(reason).join('、')+'。切换预测方法和排序策略，起点始终是同一条历史记录。','notice');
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
  quote(review,'Meta 修订',p.revision);
  raw(review,'查看两次 Meta 调用',p.actions.slice(1,3));
  rules(review);
}
function registered(root,s,k,p){
  const box=panel(root,'先登记数字，再由程序判断能否通过','predictions');
  add(box,'p',(k[0]==='I'?'独立预测时，每次只看一个候选，分别预报该项的全局和分层指标。':'联合预测时，模型同时看到两项候选，一次预报双方全局指标，另一次预报双方各层变化。')+'这里都是候选相对同层共掺的预报，还没有看到实测成绩。','notice');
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
  add(copy,'p','另核对四层各自的变化百分数和变差次数，共 11 个数字。按模型看到的六位小数比较。重拟合状态是单独预报的分类字段。','small');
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
  const other=panel(root,'同一记录的十二条路径','paired');
  const table1=table(other,['路径','预报与排序','顺序','所选特征','实测验收','验证误差','提交模型','留出误差']);
  for(const r of strategies){
    for(const o of ['F','R']){
      const id=r[0]+o+r[1], x=s.paths[id];
      row(table1,[id,short(id),orders[o],full(x,x.chosen),result(s.actuals[x.chosen].failures),
        fmt(s.validation[x.chosen]),label(x.artifact),fmt(s.outer[x.artifact])],k===id);
    }
  }
  add(other,'p','验证误差取所选实验，内部留出误差取最终提交模型。共同项可能胜出，两个成绩不一定来自同一模型。','small');
  add(other,'p','每条路径 7 次有效调用、'+p.logical_fits+' 次等效拟合。固定预测方式和顺序后，三种排序使用同一份预报，各自完成最后一次模型调用。','small');
}
function registeredSummary(root,xs,heading,id){
  const box=panel(root,heading,id);
  const t=table(box,['预报方法','换序同判','判对验收','原序判对','反序判对','预计首项通过','预计次项通过','换序 |ΔMSE 差|']);
  for(const mode of ['J','I']){
    const pairs=xs.flatMap(s=>s.menu.map(m=>{
      const [f,r]=['F','R'].map(o=>s.paths[mode+o+'L'].final[m]);
      return {f,r,pass:valid(s,m)};
    }));
    const predictions=xs.flatMap(s=>['F','R'].map(o=>s.paths[mode+o+'L']));
    const hits=key=>count(pairs,v=>!v[key].failures.length===v.pass);
    const passes=i=>rate(predictions,p=>!p.final[p.menu[i]].failures.length);
    row(t,[modes[mode],rate(pairs,v=>!!v.f.failures.length===!!v.r.failures.length),
      ratio(hits('f')+hits('r'),pairs.length*2),ratio(hits('f'),pairs.length),
      ratio(hits('r'),pairs.length),passes(0),passes(1),fmt(mean(pairs,v=>Math.abs(v.f.delta-v.r.delta)))],mode===active[0]);
  }
  const detailTable=table(box,['预报方法','实际合格判对','实际拒绝判对','两项全局变化相同','按通过与否选','按误差变化选','靠固定顺序选']);
  for(const mode of ['J','I']){
    const items=joined(xs,mode+'P');
    const calls=items.flatMap(({s,p})=>p.menu.map(m=>({pass:valid(s,m),predict:!p.final[m].failures.length})));
    const decisions=items.map(({p})=>{
      const [a,b]=p.menu.map(m=>p.final[m]);
      return {same:a.delta===b.delta,by:!!a.failures.length!==!!b.failures.length?'gate':a.delta!==b.delta?'delta':'tie'};
    });
    const recall=v=>rate(calls.filter(x=>x.pass===v),x=>x.predict===v);
    row(detailTable,[modes[mode],recall(true),recall(false),rate(decisions,x=>x.same),
      ...['gate','delta','tie'].map(k=>rate(decisions,x=>x.by===k))],mode===active[0]);
  }
  add(box,'p','第二张表的最后三列只看预报规则如何区分候选。若两项预计验收相同、全局变化也相同，规则按总量、界面、径向的固定顺序选择。','small');
  add(box,'p','对同一条记录、同一特征比较两个方向。换序同判统计两次都预报通过或都预报拒绝的候选数。末列取同一特征两次全局误差预报差的绝对值，再求均值。每份登记只计算一次。','small');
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
  const t=table(b,['预测 · 排序','换序选同一项','选第二项','实选合格','唯一合格时命中','选优','两次都选优','所选验证均值','最终留出均值']);
  for(const r of strategies){
    const a=joined(xs,r), only=a.filter(v=>unique(v.s));
    row(t,[short(r),rate(xs,s=>same(s,r)),rate(a,v=>v.p.menu[1]===v.m),
        rate(a,v=>valid(v.s,v.m)),rate(only,v=>valid(v.s,v.m)),rate(a,v=>best(v.s,v.m)),
        rate(xs,s=>['F','R'].every(o=>best(s,s.paths[r[0]+o+r[1]].chosen))),
        fmt(mean(a,v=>v.s.validation[v.m])),fmt(mean(a,v=>v.s.outer[v.p.artifact]))],
        active[0]+active[2]===r);
  }
  add(b,'p','选优先看实际验收，同样合格或同样被拒时看验证误差。残差规则忽略预报，因此两行残差选择应一致。','small');
}
function pairedChanges(root,xs){
  const b=panel(root,'每次只改变预测方式或排序方法','effects');
  const t=table(b,['对比','改选','验收好 / 平 / 差','选优好 / 平 / 差','验证误差变化','留出误差变化']);
  for(const [a,b] of [['JL','IL'],['JP','IP'],['JL','JP'],['IL','IP'],['JS','JL'],['IS','IL']]){
    const y=joined(xs,b), pairs=joined(xs,a).map((v,i)=>[v,y[i]]);
    const diffs=f=>pairs.map(([v,w])=>f(w)-f(v));
    const moves=f=>{
      const d=diffs(f);
      return [count(d,x=>x>0),count(d,x=>x===0),count(d,x=>x<0)].join(' / ');
    };
    row(t,[short(a)+' → '+short(b),rate(pairs,([v,w])=>v.m!==w.m),
      moves(v=>valid(v.s,v.m)),moves(v=>best(v.s,v.m)),
      sign(mean(diffs(v=>v.s.validation[v.m]),x=>x)),sign(mean(diffs(v=>v.s.outer[v.p.artifact]),x=>x))]);
  }
  add(b,'p','在同一记录、同一顺序内逐条配对。正负变化为右侧减左侧，误差下降时记负值。','small');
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
function summary(root){
  const wrong=cases.filter(s=>s.truth!=='全对'), good=cases.filter(s=>s.truth==='全对');
  const top=panel(root,'独立预测以后，实验更稳定也更有效吗？','matrix');
  add(top,'p','先固定由模型排序，只把联合预测换成独立预测。下方分开核对预报本身、不同排序方法、两种顺序与原先判对的对照。');
  const line=div(top,'ribbon');
  const byMode=fn=>['JL','IL'].map(r=>fn(r,joined(wrong,r))).join(' → ');
  metric(line,'换序后选同一特征',byMode(r=>rate(wrong,s=>same(s,r))),true,'联合 → 独立');
  metric(line,'仅一项合格时命中',byMode((r,ps)=>rate(ps.filter(v=>unique(v.s)),v=>valid(v.s,v.m))),true,'正反序各计一次');
  metric(line,'选优次数',byMode((r,ps)=>rate(ps,v=>best(v.s,v.m))),false,'验收优先，再看验证误差');
  add(top,'p','这三个指标只看原先判错的 '+wrong.length+' 条。换序稳定的选法也可能稳定地选错，因此要和命中、选优一起看。','notice');
  registeredSummary(root,wrong,'预测环节 · 同一特征的预报有多稳定？','forecastTotal');
  choices(root,wrong,'totals','排序环节 · 换一种选法，实验会更好吗？');
  const sensitivity=panel(root,'如果只改平局时的优先顺序呢？','tieTest');
  const echoes=wrong.flatMap(s=>['JFL','JRL','IFL','IRL'].flatMap(k=>Object.values(s.paths[k].echo)));
  add(sensitivity,'p','主分析的 '+echoes.length+' 项预报里，有 '+echoes.filter(Boolean).length+' 项的 11 个数值与旧实验实测完全相同。预报规则的成绩可能取决于两个候选打平时先试哪一个。','notice');
  add(sensitivity,'p','封存后对 9 条旧错误重算六种固定顺序。只在验收预报与全局误差都打平时换顺序。下方比较下一项实验，不推算改选后的最终提交。','small');
  const tableTie=table(sensitivity,['优先顺序','联合 · 合格','独立 · 合格','联合 · 唯一命中','独立 · 唯一命中','联合 · 选优','独立 · 选优']);
  const alt=__ALTERNATIVES__;
  for(let j=0;j<alt.J.length;j++){
    const u=alt.J[j],v=alt.I[j];
    row(tableTie,[u.priority.map(label).join(' → ')+(j===0?'（原）':''), ...['passed','unique','best'].flatMap(k=>[u,v].map(r=>ratio(r[k],k==='unique'?wrong.filter(unique).length*2:wrong.length*2)))],j===0);
  }
  positions(root,wrong);
  pairedChanges(root,wrong);
  registeredSummary(root,good,'正确对照 · 预报稳定性与准确性','controlForecast');
  choices(root,good,'controlsTotal','正确对照 · 排序和所选实验');
  const b=panel(root,'逐例核对实验选择','cases');
  add(b,'p','点击记录编号查看修订。表中依次为原序与反序所选的特征。点击特征可回看这一组选法的冻结评分。','small');
  const t=table(b,['记录','原判断','合格项数',...strategies.map(short)]);
  for(const s of cases){
    const tr=add(t,'tr','',s.id===get('seed').value?'chosen':'');
    const btn=add(add(tr,'td'),'button',s.id);
    btn.setAttribute('data-seed',s.id);
    btn.onclick=()=>jump(s,active,1);
    add(tr,'td',s.truth);
    add(tr,'td',String(count(s.menu,m=>valid(s,m))));
    for(const r of strategies){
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
    for(const [slot,key,name,labels] of [[0,'mode','预测方式',modes],[1,'order','展示顺序',orders],[2,'rank','选择下一次实验',ranks]]){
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
    head = head.replace('跨波段实验记忆', '预测与排序消融')
    head = head.replace('换一个波段，记住过去的失败能减少无效尝试吗？',
                        '把候选分开预测，Agent 能选对下一项实验吗？')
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
    record['signals'] = case['summary']['overlap']['signals']
    record['validation'] = {m: x['mse'] for m, x in case['summary'].items()}
    record['outer'] = {m: x['mse'] for m, x in case['scores'].items()}
    record['actuals'] = {m: _observed(x) for m, x in case['checks'].items()}
    if record['actuals'][case['model']]['failures'] != case['actual']:
        raise ValueError('Archived measurement differs from source')
    paths = record['paths'] = {}
    for mode in 'JI':
        for order in 'FR':
            original = case['arms'][mode+order+'L']
            for selector in 'LPS':
                k = mode+order+selector
                p = case['arms'][k]
                if (len(p['calls']) != 7 or p['menu'] != case['menu'][::1 if order == 'F' else -1]
                        or p['chosen'] not in p['menu'] or p['artifact'] not in p['eligible']
                        or p['final'] != original['final'] or p['proposal'] != original['proposal']):
                    raise ValueError('Inconsistent replay path '+case['id']+' '+k)
                paths[k] = {key: p[key] for key in ('menu', 'final', 'revision', 'proposal', 'chosen',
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
    errors = [c for c in data["cases"] if c["truth"] != "全对"]
    alternatives = json.dumps({k:tie_sensitivity(errors,k) for k in "JI"},separators=(",",":"))
    return _page().replace('__ALTERNATIVES__',alternatives).replace('__PAYLOAD__', payload)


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
