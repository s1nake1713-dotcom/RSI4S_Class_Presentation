"""Build the self-contained factorial prediction and verification replay."""

import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory
from .policy import ARMS, feedback, match, measure, site

HERE = Path(__file__).resolve().parent

STYLE = r'''
.detailColumn{min-width:0}
.detailColumn>.panel{box-sizing:border-box;height:100%}
.rawFeedback{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#eef3f5;padding:8px}
.route{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.route button{text-align:left;padding:.65em .85em}
.route b,.route span{display:block}
.route span{font-size:14px}
.route button[aria-pressed=true]:hover{background:#005952;color:white}
#arms,#predictions,#revision,#armDetail,.panel{overflow-wrap:anywhere}
#revision .item>*+*,#predictions .item>*+*{margin-top:8px}
#predictions .item{border-color:#83aea6;margin-top:20px}
#revision .item{border-color:#97a2c4}
#revision .item.bad{border-color:#bc6140}
#revision .item.good{border-color:var(--sea)}
#revision .item h3{font-size:20px}
#cases td button{font-size:13px}
#cases .again{font-weight:600;color:var(--sea)}
#cases button.missed{color:var(--rust)}
#cases td,.scroll td{white-space:nowrap}
@media(max-width:760px){
 .route{grid-template-columns:repeat(2,minmax(0,1fr))}
 .route button{padding:.5em .7em}
 .route span{font-size:13px}
}
'''

CONFIG = r'''
const data=JSON.parse(get('records').textContent), seeds=data.seeds;
const names={base:'初始模型',loading:'元素总量',overlap:'同层共掺',interface:'邻层界面',radial:'径向分布'};
const titles={C0:'分类 · 自评',C1:'分类 · 外部核验',N0:'数值 · 自评',N1:'数值 · 外部核验'};
const keys=Object.keys(titles);
const stages=['首轮预测','首轮修正','次轮预测','次轮修正','冻结评分','十组汇总'];
const stage=i=>i===0?'T01':'T02';
const count=(xs,test)=>xs.filter(test).length;
const mean=(xs,f)=>xs.reduce((a,s)=>a+f(s),0)/xs.length;
const ratio=(n,d)=>d?n+' / '+d:'—';
const reason=c=>c.startsWith('region_')?c.slice(7)+' 层颗粒组退化':
  ({gain:'改善不足',mae:'MAE 超限',refit:'重拟合失败'}[c]||c);
const status=failures=>failures.length?'拒绝':'通过';
const causes=failures=>failures.length?failures.map(reason).join('、'):'无拒绝原因';
const numeric=k=>k.startsWith('N');
let step=0, active='N1';
'''

SCENES = r'''
const predictions=(s,k,i)=>s.forecasts[k].filter(p=>p.stage===stage(i));
const revision=(s,k,i)=>s.revisions[k].find(r=>r.stage===stage(i));
const rows=(s,k)=>s.display[k];
const detailsAt=(s,k,i)=>rows(s,k).filter(x=>x.p.stage===stage(i));
const keyTitle=k=>k+' · '+titles[k];
function controls(box,draw){
  const line=div(box,'route'), buttons={};
  function choose(k){
    active=k;
    for(const a of keys) buttons[a].setAttribute('aria-pressed',String(k===a));
    draw(k);
  }
  for(const k of keys){
    const b=add(line,'button');
    b.setAttribute('data-arm',k);
    add(b,'b',k+'　'+(numeric(k)?'预测数值':'预测类别'));
    add(b,'span',k.endsWith('1')?'实测后给出偏差，再自评':'实测后自行核对');
    b.onclick=()=>choose(k);
    buttons[k]=b;
  }
  choose(active);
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

function numericTable(box,p,actual){
  const t=table(box,actual?['原拒绝条件','指标','预测','实测','实测 − 预测']:['原拒绝条件','指标','预测']);
  for(const [code,values] of Object.entries(p.numbers)){
    const group=code.startsWith('region_');
    const labels={delta:group?'子组 MSE 变化':'验证 MSE 变化 × 1000',worse:'七次中变差次数',sd:'配对标准差 × 1000'};
    for(const field of ['delta','worse','sd']){
      if(!(field in values)) continue;
      const tr=add(t,'tr'), estimate=values[field];
      const show=(v,diff=false)=>{
        const unit=field==='worse'?' 次':field==='delta'&&group?(diff?' 个百分点':'%'):'';
        return ((field==='delta'||diff)&&v>0?'+':'')+(field==='worse'?String(v):fmt(v,3))+unit;
      };
      add(tr,'td',reason(code));
      add(tr,'td',labels[field]);
      add(tr,'td',show(estimate));
      if(actual){
        const measured=actual[code][field];
        add(tr,'td',show(measured));
        add(tr,'td',show(measured-estimate,true));
      }
    }
  }
  if(Object.values(p.numbers).some(n=>n.delta>0&&n.worse===0||n.delta<=0&&n.worse===7)){
    add(box,'p','事后核对发现数值冲突。平均误差上升至少需要一次变差，七次全部变差时均值也必须上升。','fail');
  }
  add(box,'p','变化按候选减父模型计算，正值表示变差。全局变差次数只供核对，子组变差次数参与判定。数值取近似值。','small');
}
function forecast(root,s,i){
  const choose=panel(root,i?'第二轮　·　带着上轮的修正重新预测':'四条路径　·　哪些旧失败值得再试？','protocol');
  add(choose,'p','每轮固定加入旧波段未被拒的最强残差信号。Task 另选一项，可以复试。下方切换路径查看当时的事前登记。','small');
  const context=panel(root,'','context');
  const b=panel(root,'','predictions');
  controls(choose,k=>{
    const p=proposal(s,k,i), items=predictions(s,k,i);
    context.replaceChildren();
    b.replaceChildren();
    add(context,'h2',keyTitle(k)+'　·　'+label(p.parent)+'　·　验证误差 '+fmt(s.summary[p.parent].mse,3));
    if(i){
      const r=revision(s,k,0);
      add(context,'p','首轮第二项 '+label(r.model)+'，验收'+status(r.actual)+'。'+
        (r.previous?'模型自评“'+r.judgment+'”，判断为“'+r.error_site+'”。':'这次没有复试旧失败。'));
      quote(context,'上一轮修正',r.revision);
    }
    menu(context,s,p);
    add(b,'h2',(i?'M01':'M00')+'　·　Meta 对旧失败的事前预测');
    add(b,'p',(numeric(k)?'按预测的数值和验收阈值推算旧条件是否仍在。':'模型直接判断旧条件是否仍在。')+
      '另由模型预测整体能否通过。即使旧条件消失，新原因仍可能触发拒绝。','small');
    if(!items.length) add(b,'p','本轮可选项中没有旧失败，不登记预测。','notice');
    for(const r of items){
      const item=div(b,'item'), line=div(item,'line');
      add(line,'h3',label(r.parent)+' → '+label(r.model));
      add(line,'strong','预计 '+r.expected,'token');
      const old=prior(s,p,r.model);
      add(item,'p','旧波段　'+explanation(old.failures,old),'small');
      if(numeric(k)) numericTable(item,r);
      add(item,'p','新波段　'+Object.entries(r.conditions).map(([c,v])=>reason(c)+' · '+v).join('　'));
      quote(item,'预测依据',r.basis);
      if(r.expected==='通过'&&Object.values(r.conditions).includes('仍在'))
        add(item,'p','回放提示　这里同时预测了旧拒绝条件仍在和整体通过，两者冲突。运行时保留了原始预测。','fail');
    }
    const d=details(b,'回看旧波段经验');
    add(d,'p',s.archive.checked.lessons);
    quote(d,'适用范围',s.archive.checked.limits);
    quote(d,'原研究计划',s.archive.checked.plan);
    criteria(b);
  });
}
function comparison(box,x){
  const {p,actual,measured}=x;
  if(Object.keys(p.numbers).length) numericTable(box,p,measured);
  else{
    for(const [code,v] of Object.entries(measured)){
      const value=code==='gain'?'全局 MSE × 1000 变化 '+sign(v.delta)+'，配对标准差 '+fmt(v.sd):
        code.slice(7)+' 层颗粒组 MSE 变化 '+sign(v.delta)+'%';
      add(box,'p','实测　'+value+'，七次中 '+v.worse+' 次变差。','small');
    }
  }
  const t=table(box,['比较项','预测','实际','核对']);
  const items=Object.entries(p.conditions).map(([code,v])=>[reason(code),v,actual.includes(code)?'仍在':'消失']);
  for(const [label,expected,got] of [...items,['整体验收',p.expected,status(actual)]]){
    const tr=add(t,'tr');
    for(const v of [label,expected,got]) add(tr,'td',v);
    add(tr,'td',expected===got?'相同':'不同',expected===got?'pass':'fail');
  }
  add(box,'p','本次验收　'+causes(actual)+'。','small');
}
function showCorrection(card,s,k,i){
  card.replaceChildren();
  const r=revision(s,k,i), x=detailsAt(s,k,i).find(a=>a.p.selected);
  add(card,'h2',keyTitle(k)+'　·　'+(i?'末轮复核':'首轮复核'));
  if(x){
    add(card,'p','复试 '+label(x.p.model)+'。'+(r.feedback?
      '独立核验器只计算偏差，由 Meta 自行判断错误在哪里。':
      'Meta 根据实验结果自行核对。下方对照表在回放时生成，运行时未提供独立核验反馈。'),'notice');
    comparison(card,x);
    if(r.feedback){
      const f=r.feedback;
      const diff=v=>v===1?'+1':String(v).replace('-','−');
      const fields=Object.entries(f.condition_diff).map(([code,v])=>reason(code)+' '+diff(v));
      fields.push('整体拒绝 '+diff(f.rejection_diff));
      add(card,'p','Verifier　'+fields.join('　·　'),'pass');
      add(card,'p','按拒绝记 1、通过记 0。实测减去预测，+1 为漏报，−1 为误报，0 为一致。','small');
      const d=details(card,'展开 Verifier 实际反馈');
      add(d,'pre',JSON.stringify(r.feedback,null,2),'rawFeedback');
    }
  }else{
    add(card,'p','本轮探索了 '+label(r.model)+'，没有复试。未选的旧失败无法在本轮核对。','notice');
  }
  const correct=x?x.judgment:'未复试', where=x?x.site:'未复试';
  const good=correct===r.judgment&&where===r.error_site;
  const item=div(card,'item '+(good?'good':'bad'));
  add(item,'h3',good?'自评与核对一致':'自评与核对存在差异',good?'pass':'fail');
  add(item,'p','模型自评　'+r.judgment+'　·　'+r.error_site);
  add(item,'p','逐项核对　'+correct+'　·　'+where);
  quote(card,'模型修正',r.revision);
  add(card,'p',(i?'末轮修正存档，没有第三轮实验。':'首轮修正会传给下一轮。')+
    '只核对旧条件和整体验收判断。定位正确并不能证明修正建议已经奏效。','small');
}
function showArm(target,s,k,i){
  target.replaceChildren();
  const p=proposal(s,k,i), n=node(s,k,i), chosen=picked(s,k,i);
  const left=panel(target,k+' · '+titles[k]+'　'+(i?'第二轮':'第一轮'));
  add(left,'p','父模型 '+label(p.parent)+'　·　验证误差 '+fmt(s.summary[p.parent].mse,3),'small');
  menu(left,s,p);
  const again=prior(s,p,p.explorer);
  add(left,'p','Task 选择 '+feature(p,p.explorer)+'　·　'+
    (again?'复试旧失败':'未复试旧失败')+(p.rows.length===2?'　·　仅剩一个备选项':''),'notice');
  const task=action(s,k,i?5:2);
  quote(left,(i?'T02':'T01')+' · Task 实验依据',task.hypothesis);
  add(left,'h3',i?'验收与冻结配置':'验收与保留父模型');
  for(const m of [p.anchor,p.explorer]){
    const check=n.checks[m], e=check.evidence;
    const item=div(left,'item'), line=div(item,'line');
    add(line,'strong',label(m));
    add(line,'span',experimentStatus(s,k,i,m),check.failures.length?'fail':'pass');
    add(item,'p','验证误差 '+fmt(s.summary[m].mse,3)+'　·　改善 '+sign(e.mean)+'　·　门槛 '+fmt(e.sd/2),'small');
    if(check.failures.length) add(item,'p',explanation(check.failures,e),'fail');
  }
  const decision=n.state==='rollback'?'全部被拒，沿用父模型':n.state==='single'?'仅一项合格':
    (i?'Meta 从两项合格配置中选择':'取合格项中验证误差最低的配置');
  add(left,'p',decision+'　·　'+label(chosen),'notice');
  if(i) quote(left,'F · 选择依据',action(s,k,6).reason);
  const d=details(left,'核对截至本轮的决策编号');
  for(const id of s.arms[k].calls.slice(0,i?7:4)) add(d,'p',s.calls[id].stage+'　·　'+id,'small');
  criteria(left);
}
function round(root,s,i){
  const top=panel(root,(i?'第二轮':'首轮')+'　·　哪一组真的复试了？','arms');
  add(top,'p','点选路径，查看候选、实测误差和独立验收。右侧或下方显示同一组的修正记录。','small');
  const body=table(top,['路径','父模型','固定项','验收','第二项','复试','验收','本轮保留']);
  const scene=div(root,'grid');
  const target=div(scene,'detailColumn'), card=panel(scene,'','revision');
  target.id='armDetail';
  const buttons=[];
  function choose(k){
    active=k;
    for(const item of buttons){
      item.tr.className=item.k===k?'chosen':'';
      item.btn.setAttribute('aria-pressed',String(item.k===k));
    }
    showArm(target,s,k,i);
    showCorrection(card,s,k,i);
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
      if(m===p.explorer) add(tr,'td',prior(s,p,m)?'主动复试':'—');
      const status=experimentStatus(s,k,i,m);
      add(tr,'td',status,status==='拒绝'?'fail':status==='保留'?'pass':'');
    }
    add(tr,'td',label(picked(s,k,i)));
  }
  choose(active);
}
'''

METRICS = r'''
// All unchosen outcomes are read only for the two post-freeze panels.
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
  const body=table(root,['路径','可复试轮次','复试次数','找回 / 可通过','通过 / 复试','再次被拒','当轮保留','总拒绝','留出均值 ↓']);
  for(const k of keys){
    const values=records.map(s=>outcome(s,k));
    const sum=key=>values.reduce((n,v)=>n+v[key],0);
    const tr=add(body,'tr','',k===active?'chosen':'');
    add(tr,'td',k+' · '+titles[k]);
    add(tr,'td',ratio(sum('offered'),2*records.length));
    add(tr,'td',sum('attempts'));
    const possible=count(data.opportunities,r=>!r.failures.length&&records.some(s=>s.seed===r.seed));
    add(tr,'td',ratio(sum('passed'),possible),'pass');
    add(tr,'td',ratio(sum('passed'),sum('attempts')));
    add(tr,'td',sum('attempts')-sum('passed'));
    add(tr,'td',sum('kept'));
    add(tr,'td',ratio(sum('rejections'),4*records.length));
    add(tr,'td',fmt(records.reduce((v,s)=>v+result(s,k),0)/records.length,3));
  }

  add(root,'p','通过表示满足训练验收规则。保留还要经过选模。留出均值按最终提交的配置计算。“找回 / 可通过”按本划分范围内所有可通过的旧实验计算，横线表示分母为零。','small');
}
function scores(root,s){
  const r=panel(root,'划分 '+s.seed+'　·　配置冻结后的留出结果','scores');
  add(r,'p','每组七次模型决策、'+s.arms.N1.logical_fits+' 次等效拟合。初始模型留出误差 '+fmt(s.scores.base.mse,3)+'。','small');
  resultsTable(r,[s]);
  for(const k of keys) add(r,'p',k+'　'+s.arms[k].history.map(label).join('　→　')+'　·　'+fmt(result(s,k),3),'small');
  const diag=panel(root,'补看当时没选的候选','opportunities');
  add(diag,'p','选中项来自真实实验。未选项只在全部决策冻结后用训练缓存核对，结果没有回传给 Agent。','notice');
  const controlsBox=div(diag,''), tgt=div(diag,'');
  controls(controlsBox,k=>{
    tgt.replaceChildren();
    const items=rows(s,k);
    for(const tr of r.querySelectorAll('tbody tr')) tr.className=tr.firstChild.textContent.startsWith(k)?'chosen':'';
    if(!items.length){add(tgt,'p','本划分没有登记旧失败预测。');return;}
    const t=table(tgt,['轮次 / 配置','数据来源','判对旧条件','预报验收','实测验收','错误位置']);
    for(const {p,actual,site} of items){
      const tr=add(t,'tr');
      add(tr,'td',p.stage+' · '+label(p.model));
      add(tr,'td',p.selected?'实际复试':'事后诊断');
      const tests=Object.entries(p.conditions);
      add(tr,'td',ratio(count(tests,([c,a])=>actual.includes(c)===(a==='仍在')),tests.length));
      add(tr,'td',p.expected);
      add(tr,'td',status(actual));
      add(tr,'td',site,site==='全对'?'pass':'fail');
    }
    for(const x of items){
      const d=details(tgt,x.p.stage+' · '+label(x.p.model)+'　逐项核对');
      comparison(d,x);
      quote(d,'事前依据',x.p.basis);
    }
  });
}
function reviews(s,k){
  return [0,1].map(i=>{
    const x=detailsAt(s,k,i).find(a=>a.p.selected), r=revision(s,k,i);
    const error=x?.judgment==='不符', detected=r.judgment==='不符';
    return {r,x,error,detected,located:error&&detected&&x.site===r.error_site};
  });
}
function measureCorrections(root){
  const box=panel(root,'在真实复试里，模型认出了多少错误？','predictionTotals');
  const t=table(box,['路径','复试自评判对','发现错误 / 有错','定位正确 / 有错','误报 / 原本全对','误报 / 未复试']);
  for(const k of keys){
    const reviewsForArm=seeds.flatMap(s=>reviews(s,k));
    const tested=reviewsForArm.filter(v=>v.x), skipped=reviewsForArm.filter(v=>!v.x);
    const errors=tested.filter(v=>v.error), good=tested.filter(v=>!v.error);
    const tr=add(t,'tr','',k===active?'chosen':'');
    add(tr,'td',keyTitle(k));
    add(tr,'td',ratio(count(tested,v=>v.x.judgment===v.r.judgment),tested.length));
    add(tr,'td',ratio(count(errors,v=>v.detected),errors.length));
    add(tr,'td',ratio(count(errors,v=>v.located),errors.length),'pass');
    add(tr,'td',ratio(count(good,v=>v.detected),good.length));
    add(tr,'td',ratio(count(skipped,v=>v.r.judgment!=='未复试'),skipped.length));
  }
  add(box,'p','自评判对只看真实复试。预测有误时，发现错误要求回答“不符”，定位还要求说对错在旧条件、整体验收或两者。未复试时只允许回答“未复试”。','small');
  add(box,'p','不同路径会复试不同实验。错误数和难度可能不同，先看相同首轮预测的配对结果，再看后续实验的选择。','notice');
}
function paired(root){
  const box=panel(root,'锁定相同的首轮预测，再看外部核验','paired');
  const t=table(box,['路径','相同复试','其中预测错','发现错误　自评 → 核验','定位正确　自评 → 核验','新增定位','丢失定位']);
  for(const tag of ['C','N']){
    const before=tag+'0', after=tag+'1', tr=add(t,'tr');
    const same=seeds.filter(s=>s.first_pair[tag]).map(s=>[reviews(s,before)[0],reviews(s,after)[0]]);
    const errors=same.filter(([a])=>a.error);
    const compare=field=>count(errors,([a])=>a[field])+' → '+count(errors,([,b])=>b[field]);
    add(tr,'td',tag==='C'?'分类　C0 → C1':'数值　N0 → N1');
    add(tr,'td',same.length);
    add(tr,'td',errors.length);
    add(tr,'td',compare('detected'));
    add(tr,'td',compare('located'));
    add(tr,'td',count(errors,([a,b])=>!a.located&&b.located));
    add(tr,'td',count(errors,([a,b])=>a.located&&!b.located));
  }
  add(box,'p','只纳入同一划分、同一父模型、同一首轮复试项且该项事前登记完全相同的配对。首轮之后修正可能改变次轮提案。','small');
}
function jointSummary(root){
  const box=panel(root,'分开比较数值预测和外部核验','effects');
  const t=table(box,['改变的机制','比较方向','复试数变化','找回数变化','留出均值变化','留出更低 / 相同 / 更高']);
  for(const [title,a,b] of [['数值预测','C0','N0'],['数值预测','C1','N1'],['外部核验','C0','C1'],['外部核验','N0','N1']]){
    const tr=add(t,'tr'), diff=seeds.map(s=>result(s,b)-result(s,a));
    add(tr,'td',title);
    add(tr,'td',a+' → '+b);
    for(const key of ['attempts','passed']){
      const v=seeds.reduce((n,s)=>n+outcome(s,b)[key]-outcome(s,a)[key],0);
      add(tr,'td',(v>0?'+':'')+v);
    }
    add(tr,'td',sign(mean(diff,v=>v)));
    add(tr,'td',[count(diff,v=>v<0),count(diff,v=>v===0),count(diff,v=>v>0)].join(' / '));
  }
  add(box,'p','每一行只切换一个机制。差值按右侧减左侧计算，留出误差下降更好。显式核验只提供偏差，定位和修正由模型填写。','small');
}
function predictionSummary(root){
  const panel1=panel(root,'事前判断准吗？','allPredictions');
  add(panel1,'p','同一划分、父模型和候选只取第一次登记。全量核对包含未复试项，只在冻结后统计。旧条件可有多条。','small');
  const a=table(panel1,['路径','判对旧条件','认出已消失的条件','判对整体验收','两者全对','预测矛盾']);
  add(panel1,'p','每组预报同一批旧失败。全部预报拒绝也能答对 16/20，但会漏掉四个机会。','notice');
  const panel2=panel(root,'数值离实测有多远？','numericErrors');
  add(panel2,'p','按旧条件分别计算平均绝对偏差，越低越好。全局按 MSE × 1000 计算，子组按百分点计算。变差次数按次计算。','small');
  const b=table(panel2,['路径','核对范围','旧条件','条数','误差变化偏差','变差次数偏差','标准差偏差']);
  for(const k of keys){
    const raw=seeds.flatMap(s=>rows(s,k)), unique=raw.filter(x=>!x.repeat), executed=raw.filter(x=>x.p.selected);
    const conditions=unique.flatMap(x=>Object.entries(x.p.conditions).map(([code,value])=>{
      const persistent=x.actual.includes(code);
      return {persistent,ok:persistent===(value==='仍在')};
    }));
    const cleared=conditions.filter(c=>!c.persistent), tr=add(a,'tr','',active===k?'chosen':'');
    add(tr,'td',keyTitle(k));
    add(tr,'td',ratio(count(conditions,c=>c.ok),conditions.length));
    add(tr,'td',ratio(count(cleared,c=>c.ok),cleared.length));
    add(tr,'td',ratio(count(unique,x=>x.p.expected===status(x.actual)),unique.length));
    add(tr,'td',ratio(count(unique,x=>x.judgment==='吻合'),unique.length));
    add(tr,'td',count(unique,x=>x.p.expected==='通过'&&Object.values(x.p.conditions).includes('仍在')));
    if(!numeric(k)) continue;
    for(const [label,items] of [['全量',unique],['实际复试',executed]]) for(const group of [false,true]){
      const tests=items.flatMap(x=>Object.entries(x.p.numbers).filter(([c])=>c.startsWith('region_')===group)
        .map(([c,v])=>({pred:v,actual:x.measured[c]})));
      const tr=add(b,'tr','',active===k?'chosen':'');
      for(const v of [k,label,group?'子组退化':'全局改善',tests.length]) add(tr,'td',v);
      for(const f of ['delta','worse','sd']){
        add(tr,'td',!tests.length||group&&f==='sd'?'—':fmt(mean(tests,m=>Math.abs(m.pred[f]-m.actual[f])),3));
      }
    }
  }
  add(panel1,'p','同时预报至少一条旧拒绝条件仍在和整体通过，记一次预测矛盾。没有出现矛盾仍可能判断错误。','small');
  for(const k of ['N0','N1']){
    const gains=seeds.flatMap(s=>s.forecasts[k].map(p=>p.numbers.gain).filter(Boolean));
    add(panel2,'p',k+' 预报的 '+gains.length+' 项全局误差变化中，有 '+count(gains,n=>n.delta>0&&n.worse===0)+' 项同时预测平均误差上升、七次中零次变差。两者无法同时成立。','fail');
  }
}
function cases(root){
  const box=panel(root,'逐次复核　·　点击复试记录返回当时的决策','cases');
  add(box,'p','每个划分两行。只标记实际复试的纠错情况。未复试也可以打开，核对模型有无对未测项作出判断。','small');
  const t=table(box,['划分','轮次',...keys.map(keyTitle)]);
  for(const s of seeds){
    function jump(k,i){get('seed').value=String(s.seed);active=k;go(i?3:1);}
    for(const i of [0,1]){
      const tr=add(t,'tr'), cell=add(tr,'td');
      if(!i){
        const b=add(cell,'button',String(s.seed));
        b.setAttribute('data-seed',String(s.seed));
        b.onclick=()=>jump(active,0);
      }else cell.textContent=String(s.seed);
      add(tr,'td',i?'第二轮':'第一轮');
      for(const k of keys){
        const {r,x,error,detected,located}=reviews(s,k)[i];
        const txt=!x?(r.judgment==='未复试'?'未复试':'未复试却自评'):
          !error?(detected?'正确却报错':r.judgment==='吻合'?'原预测正确':'误报未复试'):
          located?'定位正确':detected?'发现但未定位':'漏报错误';
        const cls=located?'again':(!x?r.judgment!=='未复试':error||r.judgment!=='吻合')?'missed':'';
        const b=add(add(tr,'td'),'button',txt,cls);
        b.setAttribute('aria-label','划分 '+s.seed+' '+stage(i)+' '+k+' '+txt);
        b.onclick=()=>jump(k,i);
      }
    }
  }
}
function totals(root){
  measureCorrections(root);
  paired(root);
  const box=panel(root,'四组各找回了多少值得复试的实验？','totals');
  resultsTable(box,seeds);
  const pass=count(data.opportunities,r=>r.failures.length===0);
  add(box,'p','旧实验共有 '+data.opportunities.length+' 项，其中 '+pass+' 项在新波段能通过。找回数是复试通过数，命中率还需结合复试次数。固定掺杂总量和同层共掺的留出均值为 '+fmt(mean(seeds,s=>s.scores['loading+overlap'].mse),3)+'。','notice');
  const trace=panel(root,'复试决定改变前，模型收到偏差了吗？','trace');
  const changes=table(trace,['对照','划分','首轮收到偏差','次轮探索项变化','留出误差变化']);
  for(const tag of ['C','N']){
    const a=tag+'0', b=tag+'1';
    for(const s of seeds){
      const old=revision(s,a,1), current=revision(s,b,1);
      if(old.model===current.model) continue;
      const tr=add(changes,'tr');
      add(tr,'td',a+' → '+b);
      add(tr,'td',s.seed);
      add(tr,'td',revision(s,b,0).feedback?'是':'否');
      add(tr,'td',label(old.model)+' → '+label(current.model));
      add(tr,'td',sign(result(s,b)-result(s,a)));
    }
  }
  add(trace,'p','本表只列出切换核验开关后探索项发生改变的划分。若首轮没有复试，决策前就没有收到核验反馈，不能将这个差异归功于核验。','notice');
  jointSummary(root);
  predictionSummary(root);
  cases(root);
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
    header = header.replace("跨波段实验记忆", "数值预测与外部核验")
    header = header.replace("换一个波段，记住过去的失败能减少无效尝试吗？", "看见预测偏差后，Agent 能纠错并继续探索吗？")
    header = header.replace("误差均为 MSE × 1000", "验证和留出分数为 MSE × 1000")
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
    post = {(r["seed"], r["parent"], r["model"]): r for r in records["opportunities"]}
    for s in records["seeds"]:
        # Display-only comparisons are derived after freeze, never added to a prompt.
        s["display"] = {}
        first = {}
        for arm in ARMS:
            seen = set()
            checks = s["display"][arm] = []
            for i, stage in enumerate(("T01", "T02")):
                rev, = [r for r in s["revisions"][arm] if r["stage"] == stage]
                path = s["arms"][arm]
                proposal = s["proposals"][path["proposal_ids"][i]]
                node = s["nodes"][path["steps"][i]]
                selected = []
                for p in s["forecasts"][arm]:
                    if p["stage"] != stage:
                        continue
                    key = s["seed"], p["parent"], p["model"]
                    record = post[key]
                    if p["selected"]:
                        selected.append(p["model"])
                        record = node["checks"][p["model"]]
                        if sorted(rev["actual"]) != sorted(post[key]["failures"]) or record["failures"] != rev["actual"]:
                            raise ValueError("Executed and post-freeze diagnoses disagree")
                        if i == 0:
                            first[arm] = (proposal["rows"], p)
                    actual = record["failures"]
                    checks.append(dict(p=p, repeat=key in seen, actual=actual, site=site(p, actual),
                                       measured=measure(p["conditions"], record["evidence"]),
                                       judgment=match(p, actual)))
                    seen.add(key)
                if selected != ([rev["model"]] if rev["previous"] else []) or rev["model"] != proposal["explorer"]:
                    raise ValueError(f"Wrong review at {s['seed']}/{arm}/{stage}")
                expected = None
                if arm.endswith("1") and rev["previous"]:
                    ev = node["checks"][rev["model"]]["evidence"]
                    expected = feedback(rev["prediction"], rev["actual"], ev)
                if rev["feedback"] != expected:
                    raise ValueError("Cannot reproduce verifier card")
        s["first_pair"] = {tag: tag+"0" in first and first[tag+"0"] == first.get(tag+"1")
                           for tag in ("C", "N")}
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
