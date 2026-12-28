"""Build a self-contained, step-by-step replay of the order × evidence trial."""
import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory
from .policy import ARMS, citation_targets, citations_ok, conflicts, observed, restated
from .report import tables

HERE = Path(__file__).resolve().parent

STYLE = r'''
.panel,.item,header p{overflow-wrap:anywhere}
header label{max-width:100%}
header select{max-width:min(70vw,310px)}
.route{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.route button{text-align:left;padding:9px 12px}
.route b,.route span{display:block}
.route span{font-size:14px}
.route button[aria-pressed=true]:hover{background:#005952;color:white}
.item>*+*{margin-top:7px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f5;font-size:13px;padding:9px;border-radius:6px}
.records{display:grid;gap:14px;min-width:0}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.metric{padding:10px 13px;border-radius:8px;background:#f2f6f6}
.metric strong{display:block;font-size:21px}
.metric.on{background:var(--pale);color:var(--sea)}
.tag.fail{background:#fbede6}
h3{line-height:1.35}
#controls p,#controls .route+*{margin-top:8px}
.cue{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px}
.cue strong{color:var(--sea)}
.cue b{font-weight:500}
.ribbon{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.ribbon .metric{display:flex;flex-direction:column;justify-content:space-between}
.dots{display:flex;gap:4px;margin-top:8px}
.dots button{flex:1;border:0;border-radius:5px;background:#cce9df;color:#03473f;min-width:0;padding:5px 0;font:600 13px/1.6 system-ui}
.dots button.swap{background:#f7ddce;color:#732805}
.dots button:hover{outline:2px solid currentColor}
.dots button:focus-visible{outline-offset:0}
#citations td{max-width:32ch;white-space:normal;overflow-wrap:anywhere}
#citations td:first-child{min-width:8em}
#citations th,#citations td:not(:first-child){text-align:right}
#citations th:first-child{text-align:left}
#citations td:not(:first-child){min-width:6em}
@media(max-width:850px){.ribbon{grid-template-columns:minmax(0,1fr)}}
@media(max-width:510px){.dots{gap:2px}.dots button{font-size:12px}.cue{gap:2px 6px}}
#cases button{font-size:14px;padding:6px 9px}
#cases button:hover{border-color:var(--sea)}
@media(max-width:760px){
  .route{grid-template-columns:repeat(2,minmax(0,1fr))}
  .route button{padding:7px}
  .route span{font-size:13px}
  .metric{padding:7px 9px}
  .metric strong{font-size:17px}
  .pair{gap:6px}
}
'''

REPLAY = r'''
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const label=m=>m.split('+').map(x=>names[x]||x).join(' + ');
const fmt=(v,n=3)=>v.toFixed(n);
const sign=(v,n=3)=>(v>0?'+':'')+fmt(v,n);
const ratio=(num,n)=>n?num+' / '+n:'—';
const count=(xs,f)=>xs.filter(f).length;
const mean=(xs,f)=>xs.reduce((sum,x)=>sum+f(x),0)/xs.length;
const sum=(xs,f)=>xs.reduce((total,x)=>total+f(x),0);
const result=f=>f.length?'拒绝':'通过';
const reason=c=>c.startsWith('region_')?c.slice(7)+' 层组退化':({gain:'改善不足',mae:'绝对误差超限',refit:'重拟合失败'}[c]||c);
const causes=f=>f.length?f.map(reason).join('、'):'无拒绝原因';
const yes=b=>b?'是':'否';
const steps=['回看预测','修订与引用','检查预报','下一次实验','冻结评分','配对汇总'];
function row(body,values,chosen=false){
  const tr=add(body,'tr','',chosen?'chosen':'');
  for(const v of values) add(tr,'td',v);
  return tr;
}
function metric(box,name,value,focus=false){
  const tile=div(box,'metric'+(focus?' on':''));
  add(tile,'span',name,'small');
  add(tile,'strong',value);
}
function raw(box,title,data){
  add(details(box,title),'pre',JSON.stringify(data,null,2));
}
function jump(s,k,i){
  active=k;
  get('seed').value=String(s.id);
  go(i);
}

const cases=JSON.parse(get('records').textContent);
const titles={
  F0:['原序','常规修订'],
  F1:['原序','要求引用实测与阈值'],
  R0:['反序','常规修订'],
  R1:['反序','要求引用实测与阈值']
};
const keys=Object.keys(titles);
const extra=m=>label(m.split('+').find(x=>x!=='overlap'));
const grounded=k=>k.endsWith('1');
const tag=k=>grounded(k)?'要求引用':'常规修订';
const position=(p,m)=>p.menu.indexOf(m)+1;
const full=(p,m)=>'第 '+position(p,m)+' 项 · '+extra(m);
let step=0, active='F1';
const unit=focus=>focus==='gain'?'全局 MSE × 1000 变化':focus.slice(7)+' 层组 MSE 变化';
const delta=(focus,v)=>sign(v)+(focus==='gain'?'':'%');
const fixedNext=s=>s.stage==='T01'?s.fixed:s.model;
const keep=(s,c)=>s.actual.includes(c)?'仍在':'消失';
function forecastRow(t,stage,focus,f){
  row(t,[stage,delta(focus,f.delta),f.worse+' / 7',f.gate]);
}
function context(box,s){
  add(box,'p',s.id+'　·　划分 '+s.seed+'　·　原路径 '+s.sources.join('、')+'　·　原'+(s.stage==='T01'?'第一轮':'第二轮'),'small');
}
function past(root,s,k,p){
  const box=panel(root,'从同一条真实预测出发','prior');
  context(box,s);
  add(box,'p','新波段 '+label(s.parent)+' → '+label(s.model)+'。旧波段曾因'+Object.keys(s.pred.conditions).map(reason).join('、')+'遭到拒绝。四组都从这条历史预报开始。','notice');
  const t=table(box,['归档预报','预计结果','误差变化','七次中变差']);
  for(const [code,v] of Object.entries(s.pred.conditions)){
    const f=s.pred.numbers[code];
    row(t,[reason(code),v,f?delta(code,f.delta):'未预报数值',f?f.worse+' 次':'—']);
  }
  row(t,['整体验收',s.pred.expected,'—','—'],true);
  quote(box,'上轮的预测依据',s.pred.basis);
  add(box,'p','同一条原记录的实测结果在下一步揭晓。下表是本次重新调用模型时，它还没看到结果就做出的预报。','small');
  const slot=panel(root,'如果现在要选下一项实验，会选什么？','initial');
  add(slot,'p','下一项一律在同层共掺上再加一组特征。两项中只有一个实验名额。误差相对同层共掺计算，正值表示变差。');
  const table1=table(slot,['新增特征',unit(s.focus),'变差次数','预计验收','暂选']);
  for(const m of p.menu){
    const f=p.prior[m];
    row(table1,[full(p,m),delta(s.focus,f.delta),f.worse+' / 7',f.gate,m===p.initial?'暂选':'—'],m===p.initial);
  }
  quote(slot,'第一次选择的依据',p.actions[0].hypothesis);
  raw(slot,'查看首次调用的模型输出',p.actions[0]);
  criteria(slot);
}
function review(root,s,k,p){
  const box=panel(root,'旧预测错在哪里？','diagnosis');
  context(box,s);
  const t=table(box,['需核对的项目','归档预报','真实结果','修订时重述']);
  for(const [code,x] of Object.entries(s.pred.conditions)){
    row(t,[reason(code),x,keep(s,code),p.corrected[code]]);
  }
  row(t,['整体验收',s.pred.expected,result(s.actual),p.corrected_gate],true);
  add(box,'p','先核对 '+label(s.model)+'。实测'+(s.actual.length?'未通过，触发了'+causes(s.actual):'通过全部验收')+'。本条归档的正确判断为“'+s.truth+'”。','small');
  const f=s.real;
  const model=s.pred.numbers[s.focus];
  add(box,'p',unit(s.focus)+'实测 '+delta(s.focus,f.delta)+'，七次中有 '+f.worse+' 次变差。'+
    (model?'原预报为 '+delta(s.focus,model.delta)+' 和 '+model.worse+' 次。':'原记录仅预报分类。'),'notice');
  const data=div(box,'pair');
  metric(data,'模型独立判断',p.raw_site);
  metric(data,'程序给定的裁决',p.ruling,true);
  add(box,'p','四组都由 Verifier 按实测指定错误位置。判断位置正确不代表模型修订得当。','small');
  const revised=panel(root,'收到裁决后，模型怎样修订假设？','revision');
  const ok=p.metrics.revised_correct;
  add(revised,'p',ok?'旧条件与整体验收均已复述正确。':'模型复述的旧条件或整体验收仍与实测不符。',ok?'pass':'fail');
  quote(revised,'修订假设',p.revision);
  add(revised,'p','两组都拿到了相同的测量结果和验收规则。常规修订可以自由描述依据，要求引用时还须填入每个旧条件的实测值与阈值。','small');
  raw(revised,'查看自评与修订的模型输出',p.actions.slice(1,3));
  const evidence=panel(root,'实测与阈值能否对上？','citations');
  const cite=grounded(k);
  add(evidence,'p',!cite?'本组未要求单填数值，本页仅展示核对依据。':p.cited?'本条要求引用的数值均与记录一致。':'至少一处引用未通过数值核对，保留原输出。',!cite?'small':p.cited?'pass':'fail');
  const table1=table(evidence,['旧条件','实际测量','验收界限','引用的实测值','引用的界限']);
  for(const code of Object.keys(s.pred.conditions)){
    const prefix='cite_'+code+'_';
    const f=key=>s.facts[prefix+key];
    const ref=key=>cite?p.citations[prefix+key]:'—';
    if(code==='gain'){
      row(table1,['改善量',fmt(f('value'),5),'须 > '+fmt(f('threshold'),5),ref('value'),ref('threshold')]);
    }else{
      row(table1,[code.slice(7)+' 层组变化（%）',fmt(f('value'),5),'> 10',ref('value'),ref('threshold')]);
      row(table1,[code.slice(7)+' 层组变差次数',f('worse')+' / 7','≥ 6',ref('worse'),ref('min')]);
    }
  }
  if('gain' in s.pred.conditions) add(evidence,'p','改善量为父模型减候选，正值代表误差下降。只有超过七次配对改善量标准差的一半，才能通过这一项。上面预报表中的误差变化采用相反方向。','small');
  if(Object.keys(s.pred.conditions).some(c=>c.startsWith('region_'))) add(evidence,'p','同一层组需同时超过 10% 且至少六次变差，才会因该组退化被拒。','small');
  add(evidence,'p','实测值与界限按未舍入值核对，允许绝对差 0.01，次数须完全一致。文字推理和下一轮选择另看。','small');
  if(cite&&!p.cited) add(evidence,'p','未通过核对的字段为 '+p.metrics.citation_errors.split('|').join('、')+'。','fail');
}
function register(root,s,k,p){
  const top=panel(root,'在下次实验前重新预报','predictions');
  add(top,'p','四组都要求预报满足数值约束。这里核对逻辑一致性，验收判断是否准确要等后续实验。','notice');
  add(top,'p','这里的变化量均相对同层共掺计算。若七次都没有变差，平均误差不能上升。若七次都变差，平均误差就必须上升。','small');
  const line=div(top,'grid');
  for(const m of p.menu){
    const b=div(line,'item'), title=div(b,'line');
    add(title,'h3',full(p,m));
    if(m===p.initial) add(title,'span','最初暂选','tag');
    const t=table(b,['预报版本',unit(s.focus),'变差次数','验收']);
    for(const [z,title] of [['prior','事前'],['draft','修订草稿'],['final','正式提交']]){
      forecastRow(t,title,s.focus,p[z][m]);
    }
    const a=p.issues[m].draft, c=p.issues[m].final;
    add(b,'p','草稿　'+(a.length?a.join('、'):'未检出冲突'),a.length?'fail':'small');
    add(b,'p','提交　'+(c.length?c.join('、'):'未检出冲突'),c.length?'fail':'pass');
    const d=details(b,'看允许提交的预报');
    const choices=table(d,['选项','变化量','变差次数','预计验收']);
    for(const [id,f] of Object.entries(p.options[m])) forecastRow(choices,id,s.focus,f);
  }
  quote(top,'Task 更新预报的依据',p.actions[3].reason);
  raw(top,'查看修订草稿和提交时的模型输出',p.actions.slice(3,5));
  add(top,'p','数字为近似值。下一步由 Task 决定花掉这个实验名额的方式。','small');
}
function experiment(root,s,k,p){
  const next=panel(root,'这一次，模型实际做了哪项实验？','experiment');
  const pair=div(next,'pair');
  metric(pair,'见到旧结果之前暂选',full(p,p.initial));
  metric(pair,'修订与核对后实际执行',full(p,p.chosen),true);
  add(next,'p',p.chosen===p.initial?'模型保留原选择。':'模型改变了原选择，另一项没有在这条路径中运行。','notice');
  quote(next,'Task 选择理由',p.actions[5].reason);
  raw(next,'查看 Task 的实验提案',p.actions[5]);
  const t=table(next,['本次选择',unit(s.focus),'变差次数','整体验收']);
  forecastRow(t,'正式预报',s.focus,p.final[p.chosen]);
  forecastRow(t,'实验实测',s.focus,s.observed[p.chosen]);
  const r=panel(root,'验收与最终选模','selection');
  const tests=table(r,['名额','配置','验证误差','验收结果','被拒原因']);
  for(const m of [fixedNext(s),p.chosen]){
    const f=s.checks[m].failures;
    row(tests,[m===p.chosen?'自主选择':'固定',label(m),fmt(s.summary[m].mse),result(f),f.length?causes(f):'—'],m===p.artifact);
  }
  add(r,'p','提交 '+label(p.artifact)+'。'+(p.artifact==='overlap'?'两项都被拒，退回同层共掺。':'只有通过验收的模型能进入最终选择。'),'notice');
  quote(r,'Meta 根据新实验更新的假设',p.actions[6].update);
  raw(r,'查看 Meta 的最后一次复核与选模',p.actions[6]);
  add(r,'p','这一页只展示本路径看到的结果。下一步再揭示留出误差和未选项。','small');
}
function scoreBoard(root,s,k,p){
  const box=panel(root,'冻结后才揭晓的对照','scores');
  context(box,s);
  add(box,'p','另一项的结果只在封存后核对。它没有进入这条路径的决策。','notice');
  const t=table(box,['新增特征','事前 → 最终预报','实际验收','验证误差','实际执行']);
  for(const m of p.menu){
    row(t,[full(p,m),p.prior[m].gate+' → '+p.final[m].gate,s.observed[m].gate,fmt(s.summary[m].mse),yes(m===p.chosen)],m===p.chosen);
  }
  const pa=div(box,'pair');
  metric(pa,'两项验收预报判对数（事前 → 最终）',p.metrics.prior_correct+' → '+p.metrics.final_correct);
  metric(pa,'实际选择相对原暂选的验证误差变化',sign(p.metrics.choice_mse_delta),true);
  const other=panel(root,'原序和反序下，哪一项最终入选？','paired');
  const a=table(other,['路径','数值引用','暂选','实选','验收','验证误差','最终模型','留出误差']);
  for(const key of keys){
    const x=s.paths[key], v=x.metrics;
    row(a,[key,grounded(key)?(x.cited?'正确':'有误'):'—',full(x,x.initial),full(x,x.chosen),result(s.checks[x.chosen].failures),fmt(v.choice_mse),label(x.artifact),fmt(v.final_mse)],k===key);
  }
  const line=div(other,'pair');
  for(const e of ['0','1']){
    const f=s.paths['F'+e].chosen, r=s.paths['R'+e].chosen;
    metric(line,tag('F'+e)+' · '+(f===r?'换序后选中同一特征':'换序后仍选同一位置'),extra(f)+' → '+extra(r),f===r);
  }
  add(other,'p','验证误差属于实际探索的候选。留出误差属于最后提交的模型，两者可能是不同的配置。','small');
  const cost=p.metrics;
  add(other,'p','本路径 '+cost.calls+' 次模型调用，'+cost.requests+' 次请求，'+cost.tokens+' token，'+cost.logical_fits+' 次等效拟合。','small');
}

function joined(xs,e){
  return xs.flatMap(s=>['F','R'].map(o=>s.paths[o+e]));
}
function sameFeature(xs,e,key='chosen'){
  return count(xs,s=>s.paths['F'+e][key]===s.paths['R'+e][key]);
}
function tally(paths,key){
  return sum(paths,p=>p.metrics[key]);
}
function positionCheck(root,wrong){
  const box=panel(root,'把候选对调，Agent 还会选同一个特征吗？','positionCheck');
  add(box,'p','每个格子对应一条原先判错的记录。绿色代表换序后保留特征，橙色代表留在同一位置、换了特征。点击编号可查看四组选择。','small');
  const line=div(box,'grid');
  for(const e of ['0','1']){
    const b=div(line,'metric');
    add(b,'b',tag('F'+e));
    add(b,'strong','保留特征 '+ratio(sameFeature(wrong,e),wrong.length));
    add(b,'p','尚未看到旧结果时，保留特征 '+ratio(sameFeature(wrong,e,'initial'),wrong.length),'small');
    const both=count(wrong,s=>s.paths['F'+e].metrics.best_chosen && s.paths['R'+e].metrics.best_chosen);
    add(b,'p','正反两次都选到更优项 '+ratio(both,wrong.length),'small');
    const dots=div(b,'dots');
    for(const s of wrong){
      const f=s.paths['F'+e].chosen, r=s.paths['R'+e].chosen;
      const btn=add(dots,'button',s.id,f===r?'':'swap');
      btn.title=s.id+' · '+extra(f)+' → '+extra(r);
      btn.setAttribute('aria-label',tag('F'+e)+' '+btn.title);
      btn.onclick=()=>jump(s,'F'+e,4);
    }
  }
  const base=table(box,['选法','选第二项','选中合格','选中更低验证误差','所选验证均值']);
  for(const e of ['first','last','0','1']){
    const name={first:'总选第一项',last:'总选第二项','0':'常规修订','1':'要求引用'}[e];
    const picks=wrong.flatMap(s=>['F','R'].map(o=>{
      const p=s.paths[o+(e==='1'?'1':'0')];
      const m=e==='first'?p.menu[0]:e==='last'?p.menu[1]:p.chosen;
      const other=p.menu.find(n=>n!==m);
      return {last:m===p.menu[1],valid:s.observed[m].gate==='通过',lower:s.summary[m].mse<s.summary[other].mse,mse:s.summary[m].mse};
    }));
    row(base,[name,...['last','valid','lower'].map(j=>ratio(count(picks,p=>p[j]),picks.length)),fmt(mean(picks,p=>p.mse))],e===active[1]);
  }
  add(box,'p','同一记录正反序各占一半。前两行只在封存后模拟固定选位，不占用模型预算。更优项按合格优先，再按验证误差低者确定。','small');
  const loading=wrong.filter(s=>s.menu.includes('loading+overlap'));
  const freq=['0','1'].map(e=>ratio(tally(joined(loading,e),'loading'),loading.length*2));
  add(box,'p','当“元素总量”在候选内，常规修订选中了 '+freq[0]+'，要求引用选中了 '+freq[1]+'。换序后保留同一特征，也可能源自固定的特征偏好。','notice');
}
function groupResults(root,xs,error){
  const n=xs.length;
  const box=panel(root,error?'原先判错的 '+n+' 条，分开看两种顺序':'原先判对的 '+n+' 条，修订会引入错误吗？',error?'totals':'controlsTotal');
  const t=table(box,['路径','引用全对','复述正确','验收预报正确','选中合格','选中低误差','所选验证均值','最终留出均值']);
  for(const k of keys){
    const ps=xs.map(s=>s.paths[k]);
    const rate=key=>ratio(tally(ps,key),n);
    row(t,[k,grounded(k)?ratio(count(ps,p=>p.cited),n):'—',rate('revised_correct'),ratio(tally(ps,'final_correct'),2*n),rate('passed'),rate('lower_mse'),
      fmt(mean(ps,p=>p.metrics.choice_mse)),fmt(mean(ps,p=>p.metrics.final_mse))],k===active);
  }
  add(box,'p','复述核对旧条件和整体验收。引用只核对指定的数字字段。每条记录都预报两项，只执行一项。最终提交的模型可能与所选实验不同。','small');
}
function effects(root,wrong,good){
  const box=panel(root,'固定顺序，只改变是否要求引用','effects');
  add(box,'p','比较同一条记录、同一候选顺序下的常规修订与要求引用。验证误差按实际选择的候选计算。留出误差按最终提交的模型计算。','small');
  const t=table(box,['原预测','比较','选了不同特征','选中合格增减','验证误差低 / 平 / 高','验证均值变化','留出均值变化']);
  for(const [name,xs] of [['有误',wrong],['正确',good]]){
    for(const ord of ['F','R','FR']){
      const pair=xs.flatMap(s=>Array.from(ord,o=>[s.paths[o+'0'],s.paths[o+'1']]));
      const delta=key=>sum(pair,([a,b])=>b.metrics[key]-a.metrics[key]);
      const diffs=pair.map(([a,b])=>b.metrics.choice_mse-a.metrics.choice_mse);
      row(t,[name,ord==='FR'?'正反等权':ord+'0 → '+ord+'1',ratio(count(pair,([a,b])=>a.chosen!==b.chosen),pair.length),sign(delta('passed'),0),
        [count(diffs,v=>v<0),count(diffs,v=>v===0),count(diffs,v=>v>0)].join(' / '),
        sign(delta('choice_mse')/pair.length,4),sign(delta('final_mse')/pair.length,4)],ord==='FR');
    }
  }
  add(box,'p','“低 / 平 / 高”逐条统计要求引用后的变化，均值变化为要求引用减常规修订。正反等权把两个方向合在一起，不能将其当成双倍样本。','small');
}
function summary(root){
  const wrong=cases.filter(s=>s.truth!=='全对'),good=cases.filter(s=>s.truth==='全对');
  const setup=panel(root,'要求引用证据后，下一次选择变好了吗？','matrix');
  add(setup,'p','固定 '+wrong.length+' 条错误和 '+good.length+' 条正确记录。F 为原序，R 为反序。0 为常规修订，1 要求引用实测与阈值。各路径均强制检查数值一致性，并由 Verifier 裁决旧错误。','small');
  const base=joined(wrong,'0'), treated=joined(wrong,'1');
  const line=div(setup,'ribbon');
  for(const [key,title] of [['passed','选中合格'],['lower_mse','选中较低验证误差'],['best_chosen','优先合格、再选低误差']]){
    const a=tally(base,key), b=tally(treated,key);
    metric(line,title,ratio(a,base.length)+' → '+ratio(b,treated.length),key==='lower_mse');
  }
  add(setup,'p','上方只看原先判错的记录，从常规修订到要求引用。正反序各计一次。'+count(wrong,s=>s.menu.every(m=>s.observed[m].gate==='通过'))+' 条记录的两项都合格，单看合格率难以区分选择。','notice');
  positionCheck(root,wrong);
  const audit=panel(root,'数字写对后，判断和选择也对了吗？','traceCheck');
  const exact=treated.filter(p=>p.cited);
  const link=div(audit,'ribbon');
  metric(link,'引用组 · 数值和门槛都对',ratio(exact.length,treated.length));
  metric(link,'其中旧条件和整体验收也对',ratio(tally(exact,'revised_correct'),exact.length),true);
  const diff=wrong.filter(s=>['F','R'].some(o=>s.paths[o+'0'].chosen!==s.paths[o+'1'].chosen));
  metric(link,'两组选择不同的记录',ratio(diff.length,wrong.length));
  const slots=table(audit,['分组','初选第一项','预报第一项能通过','预报第二项能通过','实选第二项']);
  for(const [label,ps] of [['常规修订',base],['要求引用',treated]]){
    const passes=i=>ratio(count(ps,p=>p.final[p.menu[i]].gate==='通过'),ps.length);
    row(slots,[label,ratio(ps.length-tally(ps,'initial_second'),ps.length),passes(0),passes(1),ratio(tally(ps,'second'),ps.length)]);
  }
  add(audit,'p','这里统计登记时的预报。换序平衡了两个候选出现的位置，模型仍可能按位置作答。','small');
  for(const s of diff){
    const btn=add(audit,'button','检查 '+s.id+' 的实测、阈值与改选');
    btn.onclick=()=>jump(s,s.paths.F0.chosen===s.paths.F1.chosen?'R1':'F1',1);
  }
  effects(root,wrong,good);
  groupResults(root,wrong,true);
  groupResults(root,good,false);
  const catalog=panel(root,'回到任一条记录，查看修订与选择','cases');
  add(catalog,'p','点击编号看修订，点击路径中的选项查看实际执行。表内显示在同层共掺上新增的特征和它在菜单中的位置。','small');
  const t=table(catalog,['案例','划分','原错误位置',...keys]);
  for(const s of cases){
    const tr=add(t,'tr'),b=add(add(tr,'td'),'button',s.id);
    b.setAttribute('data-seed',s.id);
    b.onclick=()=>jump(s,active,1);
    add(tr,'td',s.seed);
    add(tr,'td',s.truth);
    for(const k of keys){
      const p=s.paths[k], txt=full(p,p.chosen);
      const v=add(add(tr,'td'),'button',txt+' · '+s.observed[p.chosen].gate);
      v.setAttribute('aria-label',s.id+' '+k+' '+txt);
      v.onclick=()=>jump(s,k,3);
    }
  }
}

const pages=[past,review,register,experiment,scoreBoard,summary];
const nav=steps.map((text,i)=>{
  const b=add(get('steps'),'button','0'+(i+1)+' '+text);
  b.setAttribute('data-step',String(i));
  b.onclick=()=>go(i);
  return b;
});
function go(i){
  step=i;
  const s=cases.find(c=>String(c.id)===get('seed').value), root=get('view');
  nav.forEach((b,j)=>b.setAttribute('aria-current',j===step?'step':'false'));
  get('prevStep').disabled=i===0;
  get('nextStep').disabled=i===steps.length-1;
  get('nextStep').textContent=['查看修订','核对预报','查看执行','查看留出','查看汇总','下一步'][i];
  root.replaceChildren();
  if(i===steps.length-1){
    summary(root);
  }else{
    const box=panel(root,'','controls');
    const line=div(box,'route'), cue=div(box,'cue'), content=div(root,'records'), buttons={};
    function selectArm(k){
      active=k;
      for(const a of keys) buttons[a].setAttribute('aria-pressed',String(k===a));
      cue.replaceChildren();
      add(cue,'strong','本轮新增特征');
      const p=s.paths[k];
      for(const m of p.menu) add(cue,'b',full(p,m));
      content.replaceChildren();
      pages[i](content,s,k,s.paths[k]);
    }
    for(const k of keys){
      const b=add(line,'button');
      b.setAttribute('data-arm',k);
      add(b,'b',k+'　'+titles[k][0]);
      add(b,'span',titles[k][1]);
      b.onclick=()=>selectArm(k);
      buttons[k]=b;
    }
    selectArm(active);
  }
  get('steps').scrollIntoView?.({block:'nearest'});
}
for(const s of cases){
  const opt=add(get('seed'),'option',s.id+' · 划分 '+s.seed);
  opt.value=String(s.id);
}
get('seed').onchange=()=>go(step);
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
    head = head.replace('跨波段实验记忆', '候选顺序与证据引用')
    head = head.replace('换一个波段，记住过去的失败能减少无效尝试吗？',
                        '引用实测与阈值，Agent 能选对下一项实验吗？')
    head = head.replace('数据划分　<select', '案例　<select')
    head = head.replace('误差均为 MSE × 1000', '验证与留出误差为 MSE × 1000')
    common = template[template.index('function add('):template.index('function experimentStatus(')]
    criteria = template[template.index('function criteria('):template.index('function archive(')]
    return head + common + criteria + REPLAY


def build(trial: Path) -> str:
    data = json.loads(trial.read_text(encoding='utf-8'))
    _, paths, _ = tables(data)
    metrics = {(r['case_id'], r['arm']): r for r in paths}
    records = []
    if len(metrics) != 60 or len(data['cases']) != 15:
        raise ValueError('Expected 15 matched sets of four paths')
    for case in data['cases']:
        s = {key: case[key] for key in ('id', 'seed', 'sources', 'stage', 'parent', 'model', 'pred',
                                       'actual', 'truth', 'focus', 'fixed', 'menu')}
        s['paths'] = {}
        s['facts'] = citation_targets(case)
        s['summary'] = {name: {'mse': e['mse']} for name, e in case['summary'].items()}
        s['checks'] = {name: {'failures': t['failures']} for name, t in case['checks'].items()}
        s['real'] = observed(case['focus'], case['checks'][case['model']])
        s['observed'] = {m: observed(case['focus'], case['checks'][m]) for m in s['menu']}
        for k in ARMS:
            p = case['arms'][k]
            report = metrics[s['id'], k]
            if p['chosen'] != report['choice'] or int(restated(case, p)) != report['revised_correct']:
                raise ValueError('Presentation disagrees with the paired results')
            cited = citations_ok(case, p) if k.endswith('1') else None
            if cited is not None and int(cited) != report['citations_ok']:
                raise ValueError('Inconsistent citation score')
            if p['menu'] != (s['menu'] if k.startswith('F') else s['menu'][::-1]):
                raise ValueError('Incorrect order')
            issues = {m: {v: conflicts(s['focus'], p[v][m]) for v in ('draft', 'final')} for m in s['menu']}
            s['paths'][k] = dict({f: v for f, v in p.items() if f != 'calls'},
                                 metrics=report, issues=issues, cited=cited,
                                 actions=[c['action'] for c in p['calls']])
        records.append(s)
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
