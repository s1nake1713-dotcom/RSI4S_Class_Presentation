"""Build the self-contained prediction, retest and revision replay."""

import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory

HERE = Path(__file__).resolve().parent

STYLE = r'''
.dist{display:flex;align-items:end;gap:clamp(4px,1vw,14px);padding-block:7px}
.dist>div{flex:1;text-align:center;min-width:0;font-size:clamp(11px,2.4vw,15px)}
.dist i{display:block;background:#95abb6;border-radius:5px 5px 0 0;margin:5px 0}
.dist .hitbar i{background:var(--sea)}
.dist .hitbar{color:var(--sea);font-weight:700}

.flow{display:flex;gap:8px;align-items:stretch;flex-wrap:wrap}
.flow>div{padding:10px 13px;border-radius:8px;background:#eef3f5;flex:1;min-width:145px}
.flow span,.flow strong{display:block}
.flow span{font-size:14px;color:var(--sub)}
.flow .current{background:var(--pale);color:var(--sea)}
.flow .current span{color:var(--sea)}
#predictions h3{font-size:18px}
#predictions .item{padding:4px 12px;border-color:#97bbb9}
#revision,#armDetail{overflow-wrap:anywhere}
#revision strong.status{font-size:21px}
#opportunities .scroll{padding-bottom:4px}
@media(max-width:620px){.flow>div{min-width:125px;font-size:14px}.flow span{font-size:13px}}
'''

CONFIG = r'''
const data=JSON.parse(get('records').textContent), seeds=data.seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const titles={D:'直接选择',P:'预测后选择',R:'随机指定'};
const keys=Object.keys(titles);
const stages=['首轮预测','首轮修正','次轮预测','次轮修正','冻结评分','十组汇总'];
const stage=i=>i===0?'T01':'T02';
const count=(xs,test)=>xs.filter(test).length;
const mean=f=>seeds.reduce((a,s)=>a+f(s),0)/seeds.length;
const ratio=(n,d)=>d?n+' / '+d:'—';
const reason=c=>c.startsWith('region_')?'区域数 '+c.slice(7)+' 的子组退化':
  ({gain:'改善不足',mae:'MAE 超限',refit:'重拟合失败'}[c]||c);
const status=failures=>failures.length?'拒绝':'通过';
const causes=failures=>failures.length?failures.map(reason).join('、'):'无拒绝原因';
const expectedText=r=>Object.entries(r.conditions).map(([c,v])=>reason(c)+' · '+v).join('　');
const predictions=(s,i)=>s.forecasts.filter(x=>x.stage===stage(i));
let step=0, active='P';
'''

SCENES = r'''
function match(pred,failures){
  const conditions=Object.entries(pred.conditions).map(([c,v])=>{
    const real=failures.includes(c)?'仍在':'消失';
    return {cause:c,expected:v,actual:real,ok:v===real};
  });
  const outcome=pred.expected===status(failures);
  const all=outcome&&conditions.every(c=>c.ok);
  return {conditions,outcome,all};
}
function menu(box,s,p){
  const line=div(box,'menu');
  const fixed=p.rows.find(r=>r.model===p.anchor);
  for(const r of [fixed,...p.rows.filter(r=>r.model!==p.anchor)]){
    const old=prior(s,p,r.model), signal=s.summary[p.parent].signals[r.name];
    add(line,'span',(r===fixed?'固定 · ':'')+names[r.name]+(old?' *':'')+' '+fmt(signal,3),r===fixed?'token':'tag');
  }
  add(box,'p','* 表示该父模型与候选在旧波段曾被拒。数字为特征组与训练折外残差的最大绝对相关。','small');
}
function forecast(root,s,i){
  const p=proposal(s,'P',i), items=predictions(s,i);
  const context=panel(root,i?'第二轮　·　根据首轮结果再次预测':'第一轮　·　把旧失败变成能检验的预测','protocol');
  if(!i){
    const flow=div(context,'flow');
    for(const [key,desc] of [['D','直接从菜单选择'],['P','预判旧条件，再选择并修正'],['R','程序均匀抽取第二项']]){
      const b=div(flow,key==='P'?'current':'');
      add(b,'strong',key+'　'+titles[key]);
      add(b,'span',desc);
    }
    add(context,'p','三组都允许复试，读取同一份经核验的旧经验。第一项固定为未在旧波段被拒的最强残差信号。第二项决定是否复试。','small');
  }else{
    const previous=s.revisions.find(r=>r.stage==='T01');
    add(context,'p','首轮 P 组保留 '+label(p.parent)+'。首轮第二项为 '+label(previous.model)+'，验收'+status(previous.actual)+'。');
    quote(context,'M01 · 首轮修正记录',previous.revision);
  }
  add(context,'strong','P 组　·　父模型 '+label(p.parent)+'　·　验证误差 '+fmt(s.summary[p.parent].mse,3));
  menu(context,s,p);
  const b=panel(root,(i?'M01':'M00')+' · 先登记对旧失败的判断','predictions');
  add(b,'p','分别预测每条旧拒绝条件是否仍在，再预测这次能否通过全部验收。即使旧条件消失，新条件也可能导致拒绝。','small');
  if(!items.length) add(b,'p','本轮菜单没有旧失败可复试，不登记旧条件预测。','notice');
  for(const r of items){
    const item=div(b,'item'), line=div(item,'line');
    add(line,'h3',label(r.parent)+' → '+label(r.model));
    add(line,'strong','预计 '+r.expected,'token');
    const old=prior(s,p,r.model);
    if(old) add(item,'p','旧波段　'+explanation(old.failures,old),'small');
    add(item,'p','新波段预测　'+expectedText(r));
    quote(item,'预测依据',r.basis);
    if(r.expected==='通过'&&Object.values(r.conditions).includes('仍在'))
      add(item,'p','事后核对 · 这里的两项判断互相矛盾。只要旧拒绝条件仍在，就不能通过全部验收。实验时没有改写预测。','fail');
  }
  if(items.length) add(b,'p','接下来查看实际选择。只有真的复试，Agent 才能依据这项实验的结果修正预测。','notice');
  const d=details(b,'回看本划分的旧经验和验收标准');
  add(d,'p',s.archive.checked.lessons);
  quote(d,'适用限制',s.archive.checked.limits);
  quote(d,'原研究计划',s.archive.checked.plan);
  criteria(d);
}
function showCorrection(root,s,i){
  const r=s.revisions.find(x=>x.stage===stage(i));
  const panelTitle='P 组 · '+(i?'F 最终复核':'M01 首轮复核');
  const card=panel(root,panelTitle,'revision');
  const selected=predictions(s,i).find(a=>a.selected);
  if(r.previous){
    const hit=match(selected,r.actual);
    const line=div(card,'line');
    add(line,'strong','复试 '+label(r.model)+'　·　'+(hit.all?'预测吻合':'预测不符'),'status '+(hit.all?'pass':'fail'));
    add(line,'span','实际验收 '+status(r.actual),'tag');
    const tableBody=table(card,['待核对项','登记预测','实测','核验']);
    for(const c of [...hit.conditions,{cause:'整体通过',expected:selected.expected,actual:status(r.actual),ok:hit.outcome}]){
      const tr=add(tableBody,'tr');
      add(tr,'td',reason(c.cause));
      add(tr,'td',c.expected);
      add(tr,'td',c.actual);
      add(tr,'td',c.ok?'吻合':'不符',c.ok?'pass':'fail');
    }
    add(card,'p','实际拒绝原因　'+causes(r.actual)+'。旧条件和整体结果全部正确才算吻合。','small');
    const should=hit.all?'吻合':'不符';
    if(should!==r.judgment) add(card,'p','模型自判为“'+r.judgment+'”，逐项核对的结果为“'+should+'”。','fail');
  }else{
    add(card,'p','本轮第二项为 '+label(r.model)+'，没有复试旧失败。未执行的预测留到冻结后单独核对。','notice');
  }
  if(!r.previous&&r.judgment!=='未复试')add(card,'p','模型给出了吻合或不符的判断，但旧实验没有执行。这里只能记作未复试。','fail');
  quote(card,'模型自判“'+r.judgment+'” · 修正记录',r.revision);
}
function showArm(target,s,k,i){
  target.replaceChildren();
  const p=proposal(s,k,i), n=node(s,k,i), chosen=picked(s,k,i);
  const left=panel(target,k+' · '+titles[k]+'　'+(i?'第二轮':'第一轮'));
  add(left,'p','父模型 '+label(p.parent)+'　·　验证误差 '+fmt(s.summary[p.parent].mse,3),'small');
  menu(left,s,p);
  const again=prior(s,p,p.explorer);
  add(left,'p',(k==='R'?'程序抽取':'Task 选择')+' '+feature(p,p.explorer)+'　·　'+
    (again?'复试旧失败':'未复试旧失败')+(p.rows.length===2?'　·　仅剩一个备选项':''),'notice');
  const task=action(s,k,i?5:2);
  quote(left,(i?'T02':'T01')+(k==='R'?' · Task 对指定实验的说明':' · Task 实验依据'),task.hypothesis);
  const right=panel(target,i?'验收与冻结配置':'验收与保留父模型');
  for(const m of [p.anchor,p.explorer]){
    const check=n.checks[m], e=check.evidence;
    const item=div(right,'item'), line=div(item,'line');
    add(line,'strong',label(m));
    add(line,'span',experimentStatus(s,k,i,m),check.failures.length?'fail':'pass');
    add(item,'p','验证误差 '+fmt(s.summary[m].mse,3)+'　·　改善 '+sign(e.mean)+'　·　门槛 '+fmt(e.sd/2),'small');
    if(check.failures.length) add(item,'p',explanation(check.failures,e),'fail');
  }
  const decision=n.state==='rollback'?'全部被拒，沿用父模型':n.state==='single'?'仅一项合格':
    (i?'Meta 从两项合格配置中选择':'取合格项中验证误差最低的配置');
  add(right,'p',decision+'　·　'+label(chosen),'notice');
  if(i) quote(right,'F · 选择依据',action(s,k,6).reason);
  const d=details(right,'核对截至本轮的决策编号');
  for(const id of s.arms[k].calls.slice(0,i?7:4)) add(d,'p',s.calls[id].stage+'　·　'+id,'small');
  criteria(right);
}
function round(root,s,i){
  const top=panel(root,(i?'第二轮':'首轮')+'　·　哪一组真的复试了？','arms');
  add(top,'p','点选路径，查看候选、实测误差和独立验收。下方修正记录始终来自 P 组。','small');
  const body=table(top,['路径','父模型','固定项','验收','第二项','复试','验收','本轮保留']);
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
      add(tr,'td',feature(p,m));
      if(m===p.explorer) add(tr,'td',prior(s,p,m)?(k==='R'?'随机复试':'主动复试'):'—');
      const status=experimentStatus(s,k,i,m);
      add(tr,'td',status,status==='拒绝'?'fail':status==='保留'?'pass':'');
    }
    add(tr,'td',label(picked(s,k,i)));
  }
  choose(active);
  showCorrection(root,s,i);
}
'''
METRICS = r'''
// These comparisons are rendered only after freezing. Unchosen tests are diagnostic.
function assessments(s){
  const used=new Set();
  return s.forecasts.map(p=>{
    const unique=p.parent+'|'+p.model, repeated=used.has(unique);
    used.add(unique);
    const observed=p.selected?s.revisions.find(r=>r.stage===p.stage).actual:
      data.opportunities.find(r=>r.seed===s.seed&&r.parent===p.parent&&r.model===p.model).failures;
    return {p,observed,repeated,hit:match(p,observed)};
  });
}
function reviews(s){
  return s.revisions.filter(r=>r.previous).map(r=>{
    const p=s.forecasts.find(a=>a.stage===r.stage&&a.selected);
    const hit=match(p,r.actual), truth=hit.all?'吻合':'不符';
    return {stage:r.stage,truth,correct:truth===r.judgment,judgment:r.judgment};
  });
}
function outcome(s,k){
  const counts={attempts:0,passed:0,kept:0,rejections:0,offered:0};
  for(const i of [0,1]){
    const p=proposal(s,k,i);
    counts.rejections+=count(p.pair,m=>rejected(s,k,i,m));
    if(p.rows.some(r=>r.model!==p.anchor&&prior(s,p,r.model))) counts.offered++;
    if(!prior(s,p,p.explorer)) continue;
    counts.attempts++;
    if(!rejected(s,k,i,p.explorer)) counts.passed++;
    if(picked(s,k,i)===p.explorer) counts.kept++;
  }
  return counts;
}
function resultsTable(root,records){
  const body=table(root,['路径','可复试轮次','复试次数','复试通过数','通过 / 复试','当轮保留','总拒绝','留出均值 ↓']);
  for(const k of keys){
    const values=records.map(s=>outcome(s,k));
    const sum=key=>values.reduce((n,v)=>n+v[key],0);
    const tr=add(body,'tr','',k==='P'?'chosen':'');
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',ratio(sum('offered'),2*records.length));
    add(tr,'td',sum('attempts'));
    add(tr,'td',sum('passed'),'pass');
    add(tr,'td',ratio(sum('passed'),sum('attempts')));
    add(tr,'td',sum('kept'));
    add(tr,'td',ratio(sum('rejections'),4*records.length));
    add(tr,'td',fmt(records.reduce((v,s)=>v+result(s,k),0)/records.length,3));
  }
  add(root,'p','D 和 P 由 Task 主动选择，R 的第二项由程序均匀抽取。复试通过后还要参与选模。通过未选仍是合格实验，破折号表示没有复试。','small');
}
function scores(root,s){
  const r=panel(root,'划分 '+s.seed+'　·　配置已冻结，揭晓留出结果','scores');
  add(r,'p','每条路径七个模型决策，'+s.arms.P.logical_fits+' 次等效拟合。初始模型留出误差 '+fmt(s.scores.base.mse,3)+'。','small');
  resultsTable(r,[s]);
  for(const k of keys) add(r,'p',k+'　'+s.arms[k].history.map(label).join('　→　')+'　·　'+fmt(result(s,k),3),'small');
  const diag=panel(root,'P 组所有登记预测　·　补看当时没选的候选','opportunities');
  add(diag,'p','已复试项取实际执行记录。其余项在决策冻结后，用同一父模型和候选的新波段训练验证结果单独核对。未选项不会进入 Agent 的修正记录。','notice');
  const rows=assessments(s);
  if(!rows.length) add(diag,'p','该路径没有可预测的旧失败。');
  else{
    const body=table(diag,['轮次 / 配置','数据来源','旧条件正确','预计验收','实际验收','全部吻合']);
    for(const {p,hit,observed,repeated} of rows){
      const tr=add(body,'tr');
      add(tr,'td',p.stage+' · '+label(p.model)+(repeated?'（再次登记）':''));
      add(tr,'td',p.selected?'实际复试':'事后诊断');
      add(tr,'td',ratio(count(hit.conditions,c=>c.ok),hit.conditions.length));
      add(tr,'td',p.expected);
      add(tr,'td',status(observed));
      add(tr,'td',hit.all?'是':'否',hit.all?'pass':'fail');
    }
    const d=details(diag,'逐项复核预测和实际拒绝原因');
    for(const {p,observed,hit} of rows){
      const item=div(d,'item');
      add(item,'strong',p.stage+' · '+label(p.parent)+' → '+label(p.model));
      for(const c of hit.conditions) add(item,'p',reason(c.cause)+'　预计'+c.expected+'，实际'+c.actual,c.ok?'pass':'fail');
      add(item,'p','新波段实测　'+causes(observed));
      quote(item,'事前依据',p.basis);
    }
  }
}
function evaluateRow(t,title,rows){
  const tr=add(t,'tr'), conditions=rows.flatMap(x=>x.hit.conditions);
  add(tr,'td',title);
  add(tr,'td',rows.length);
  add(tr,'td',ratio(count(conditions,c=>c.ok),conditions.length));
  add(tr,'td',ratio(count(rows,r=>r.hit.outcome),rows.length));
  add(tr,'td',ratio(count(rows,r=>r.hit.all),rows.length));
}
function totals(root){
  const top=panel(root,'十个划分　·　复试找回了多少合格实验？','totals');
  resultsTable(top,seeds);
  add(top,'p','每组有 20 个第二项名额。通过数衡量找回的实验数量，通过比例衡量选择的准确性，两者都要结合复试次数看。','notice');
  const uniform=panel(root,'只看这一次随机选择，够公平吗？','uniform');
  let mass=[1], expectation=0;
  const pass=data.opportunities.filter(r=>!r.failures.length);
  for(const s of seeds)for(const i of [0,1]){
    const p=proposal(s,'R',i), menu=p.rows.filter(r=>r.model!==p.anchor);
    const q=count(menu,r=>pass.some(x=>x.seed===s.seed&&x.parent===p.parent&&x.model===r.model))/menu.length;
    if(!q)continue;
    expectation+=q;
    mass=Array.from({length:mass.length+1},(_,j)=>(mass[j]||0)*(1-q)+(mass[j-1]||0)*q);
  }
  const obtained=seeds.reduce((a,s)=>a+outcome(s,'P').passed,0);
  add(uniform,'p','固定 R 组实际看到的菜单，每个名额独立均匀抽取。'+pass.length+' 个旧失败可以通过新验收，平均能找回 '+fmt(expectation,1)+' 个。下图是命中各个数量的概率。','small');
  const bars=div(uniform,'dist');
  for(const [n,prob] of mass.entries()){
    const cell=div(bars,n===obtained?'hitbar':'');
    add(cell,'strong',fmt(prob*100,2)+'%');
    add(cell,'i').style.height=(prob/Math.max(...mass)*58)+'px';
    add(cell,'span',n+' 个'+(n===obtained?' · P':''));
  }
  add(uniform,'p','P 实际找回 '+obtained+' 个。按上述抽法，达到或超过这一数量的概率为 '+fmt(100*mass.slice(obtained).reduce((a,b)=>a+b,0),2)+'%。此计算固定了菜单，未模拟换掉首轮提案后可能改变的父模型。','notice');
  const pair=panel(root,'P 组与两条对照路径');
  const deltas=table(pair,['对照','复试次数差','复试通过数差','当轮保留数差','平均留出差','留出胜 / 平 / 负']);
  for(const k of ['D','R']){
    const tr=add(deltas,'tr'), diff=seeds.map(s=>result(s,'P')-result(s,k));
    const wins=count(diff,d=>d<0), ties=count(diff,d=>d===0);
    add(tr,'td','P 减 '+k);
    for(const key of ['attempts','passed','kept']){
      add(tr,'td',seeds.reduce((v,s)=>v+outcome(s,'P')[key]-outcome(s,k)[key],0));
    }
    add(tr,'td',sign(mean(s=>result(s,'P')-result(s,k))));
    add(tr,'td',[wins,ties,diff.length-wins-ties].join(' / '));
  }
  add(pair,'p','留出误差差值为负表示 P 组误差更低。P 组同时增加事前预测和事后修正，不能从这组比较单独归因给其中一步。','small');
  const b=panel(root,'P 组　·　预测准吗，实测后能识别错误吗？','predictionTotals');
  const all=seeds.flatMap(assessments), unique=all.filter(x=>!x.repeated), checked=seeds.flatMap(reviews);
  const t=table(b,['预测范围','条数','旧条件判对','整体验收判对','两者都对']);
  evaluateRow(t,'每个候选的首次登记',unique);
  evaluateRow(t,'实际复试时的预测',all.filter(x=>x.p.selected));
  evaluateRow(t,'未选项的事后诊断',all.filter(x=>!x.p.selected));
  add(b,'p','首行按划分、父模型和候选去重，后两行按每轮登记计数。另有 '+(all.length-unique.length)+' 条重复登记。每条预测可能包含多项旧条件。','small');
  add(b,'p','对照　·　如果对已登记的旧失败一律预测拒绝，将答对 '+ratio(count(unique,x=>x.observed.length>0),unique.length)+' 条，但找不出任何能通过的旧失败。','small');
  const errors=checked.filter(r=>r.truth==='不符');
  add(b,'p','实际复试 '+checked.length+' 次，模型自判与独立核验一致 '+count(checked,r=>r.correct)+' 次。'+
    '其中预测有误 '+errors.length+' 次，模型识别出 '+count(errors,r=>r.correct)+' 次。这里只核对自判，修正建议的价值仍需后续实验验证。','notice');
  const conflict=panel(root,'条件没变，为什么又预测能通过？','conflicts');
  const contradictory=x=>x.p.expected==='通过'&&Object.values(x.p.conditions).includes('仍在');
  const adjusted=x=>x.p.expected==='通过'&&!contradictory(x);
  const positives=unique.filter(x=>x.observed.length===0);
  add(conflict,'p','在 '+unique.length+' 条旧失败中，'+count(unique,contradictory)+' 条同时预测“旧拒绝条件仍在”和“整体通过”。两项预测按验收规则不可能同时成立。','fail');
  const comparison=table(conflict,['判定方式','验收预测正确','找出可通过项']);
  for(const [name,test] of [['原始预判',x=>x.p.expected==='通过'],['冲突时改判拒绝',adjusted],['一律判拒绝',()=>false]]){
    const tr=add(comparison,'tr');
    add(tr,'td',name);
    add(tr,'td',ratio(count(unique,x=>test(x)===(x.observed.length===0)),unique.length));
    add(tr,'td',ratio(count(positives,test),positives.length));
  }
  add(conflict,'p','后两行仅在冻结后重算标签，不会改变候选或训练结果。这里衡量是否判为通过，实际选择由 Task 决定。','small');
  const cases=panel(root,'点击划分，回看 P 组每次复试的修正记录');
  const tableBody=table(cases,['划分','主动复试','复试通过','第一轮','第二轮','最终留出误差']);
  for(const s of seeds){
    const tr=add(tableBody,'tr'), counts=outcome(s,'P'), actual=reviews(s);
    const b=add(add(tr,'td'),'button',String(s.seed));
    b.setAttribute('data-seed',String(s.seed));
    b.onclick=()=>{get('seed').value=String(s.seed);active='P';go(1);};
    add(tr,'td',counts.attempts);
    add(tr,'td',counts.passed);
    for(const i of [0,1]){
      const review=actual.find(r=>r.stage===stage(i));
      const cell=add(tr,'td');
      if(!review) cell.textContent='未复试';
      else{
        const button=add(cell,'button',review.truth+(review.correct?' · 自判正确':' · 自判错误'));
        button.onclick=()=>{get('seed').value=String(s.seed);active='P';go(i?3:1);};
      }
    }
    add(tr,'td',fmt(result(s,'P'),3));
  }
}
'''

def _page() -> str:
    """Share the memory replay's visual system and evidence helpers."""
    template = memory.PAGE

    def fragment(start, end):
        left = template.index(start)
        return template[left:template.index(end, left)]

    header = template[:template.index("const seeds=")]
    header = header.replace("</style>", STYLE + "</style>")
    header = header.replace("跨波段实验记忆", "复试预测与修正")
    header = header.replace("换一个波段，记住过去的失败能减少无效尝试吗？", "先预测失败条件，再决定哪些实验值得重试")
    base = fragment("const fmt=", "let step=") + fragment("function add(", "function archive(")
    navigation = template[template.index("const nav=stages.map"):]
    navigation = navigation.replace("['查看经验','进入新波段','第二轮','揭晓留出','查看汇总','下一步']",
                                    "['揭晓首轮','次轮预测','揭晓次轮','揭晓留出','查看汇总','下一步']")
    navigation = navigation.replace("[archive,lesson,round,round,scores,totals][step](root,s,step-2)",
                                    "[forecast,round,forecast,round,scores,totals][step](root,s,Math.floor(step/2))")
    return "".join((header, CONFIG, base, SCENES, METRICS, navigation))


def build(trial: Path) -> str:
    records = json.loads(trial.read_text(encoding="utf-8"))
    if sorted(s["seed"] for s in records["seeds"]) != list(range(30, 40)) or records.get("failures"):
        raise ValueError("Expected ten complete splits (30–39)")
    post = {(r["seed"], r["parent"], r["model"]): r["failures"] for r in records["opportunities"]}
    for s in records["seeds"]:
        for stage in ("T01", "T02"):
            rev, = [r for r in s["revisions"] if r["stage"] == stage]
            selected = []
            for p in s["forecasts"]:
                if p["stage"] != stage:
                    continue
                failures = post[s["seed"], p["parent"], p["model"]]
                if p["selected"]:
                    selected.append(p["model"])
                    if sorted(rev["actual"]) != sorted(failures):
                        raise ValueError("Executed and post-freeze checks disagree")
            if selected != ([rev["model"]] if rev["previous"] else []):
                raise ValueError(f"Mismatch between prediction and review at {s['seed']}/{stage}")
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
