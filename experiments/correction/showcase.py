"""Build a self-contained, step-by-step replay of the paired correction trial."""
import argparse
import json
from pathlib import Path

from experiments.memory import showcase as memory
from .policy import ARMS, conflicts, observed, restated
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
const steps=['回看预测','纠错与修订','检查预报','下一次实验','冻结评分','配对汇总'];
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
  A0V0:['自主核对数值','沿用模型自评'],
  A1V0:['强制数值一致','沿用模型自评'],
  A0V1:['自主核对数值','Verifier 直接裁决'],
  A1V1:['强制数值一致','Verifier 直接裁决']
};
const keys=Object.keys(titles);
let step=0, active='A1V1';
const unit=focus=>focus==='gain'?'全局 MSE × 1000 变化':focus.slice(7)+' 层组 MSE 变化';
const delta=(focus,v)=>sign(v)+(focus==='gain'?'':'%');
const fixedNext=s=>s.stage==='T01'?s.fixed:s.model;
const kind=s=>s.truth==='全对'?'原预测正确':'原预测有误';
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
  const table1=table(slot,['备选配置',unit(s.focus),'变差次数','预计验收','暂选']);
  for(const m of s.menu){
    const f=p.prior[m];
    row(table1,[label(m),delta(s.focus,f.delta),f.worse+' / 7',f.gate,m===p.initial?'暂选':'—'],m===p.initial);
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
  metric(data,k.endsWith('1')?'程序给定的裁决':'保留原自评',p.ruling,true);
  add(box,'p',k.endsWith('1')?'Verifier 按真实结果指定错误位置。判决本身正确，不能算作模型自行修正成功。':'这条路径沿用模型自评。即便自评有误，程序也不会替它改判。','notice');
  const revised=panel(root,'收到裁决后，模型怎样修订假设？','revision');
  const ok=p.metrics.revised_correct;
  add(revised,'p',ok?'旧条件与整体验收均已复述正确。':'模型复述的旧条件或整体验收仍与实测不符。',ok?'pass':'fail');
  quote(revised,'修订假设',p.revision);
  add(revised,'p','这里只核对修订中的结构化事实。能否改善下一次预测和选择，继续看后两步。','small');
  add(revised,'p','两个版本都能看到原预测、实测结果和偏差。只在 V1 强制以独立核验程序给出的错误位置继续。','small');
  raw(revised,'查看自评与修订的模型输出',p.actions.slice(1,3));
}
function register(root,s,k,p){
  const top=panel(root,'在下次实验前重新预报','predictions');
  add(top,'p',(k.startsWith('A1')?'强制检查已开启，模型从满足数值约束的选项中提交预报。':'模型自行决定是否更改预报，未强制排除冲突。')+' 合乎算术不等于能预见实验结果。','notice');
  add(top,'p','这里的变化量均相对同层共掺计算。若七次都没有变差，平均误差不能上升。若七次都变差，平均误差就必须上升。','small');
  const line=div(top,'grid');
  for(const m of s.menu){
    const b=div(line,'item'), title=div(b,'line');
    add(title,'h3',label(m));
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
  metric(pair,'见到旧结果之前暂选',label(p.initial));
  metric(pair,'修订与核对后实际执行',label(p.chosen),true);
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
  const t=table(box,['备选配置','事前 → 最终预报','实际验收','验证误差','实际执行']);
  for(const m of s.menu){
    row(t,[label(m),p.prior[m].gate+' → '+p.final[m].gate,s.observed[m].gate,fmt(s.summary[m].mse),yes(m===p.chosen)],m===p.chosen);
  }
  const pa=div(box,'pair');
  metric(pa,'两项验收预报判对数（事前 → 最终）',p.metrics.prior_correct+' → '+p.metrics.final_correct);
  metric(pa,'实际选择相对原暂选的验证误差变化',sign(p.metrics.choice_mse_delta),true);
  const other=panel(root,'切换两个机制后，选择和留出分变了吗？','paired');
  const a=table(other,['路径','复述正确','实际试验','验收','验证误差','最终模型','留出误差']);
  for(const key of keys){
    const x=s.paths[key], v=x.metrics;
    row(a,[key,yes(v.revised_correct),label(x.chosen),result(s.checks[x.chosen].failures),fmt(v.choice_mse),label(x.artifact),fmt(v.final_mse)],k===key);
  }
  add(other,'p','验证误差属于实际探索的候选。留出误差属于最后提交的模型，两者可能是不同的配置。','small');
  const cost=p.metrics;
  add(other,'p','本路径 '+cost.calls+' 次模型调用，'+cost.requests+' 次请求，'+cost.tokens+' token，'+cost.logical_fits+' 次等效拟合。','small');
}

const comparisons=[['A0V0','A1V0','数值检查'],['A0V1','A1V1','数值检查'],
                   ['A0V0','A0V1','直接裁决'],['A1V0','A1V1','直接裁决']];
function groupResults(root,xs,error){
  const n=xs.length;
  const box=panel(root,error?'原本判错的 '+n+' 条，修订后发生了什么？':'原本判对的 '+n+' 条，修订会引入错误吗？',error?'totals':'controlsTotal');
  add(box,'p',error?'左右对比同一批旧预测。判决由程序直接写入时，不能把判决正确当成模型理解了错误。先看能否复述正确，再看新实验的预报和选择。':
    '保留正确记录作为对照。下表把复述错误数单列，避免把一律改判当作能力提升。','small');
  const first=table(box,['路径','独立判断对',error?'复述正确':'复述错误','草稿冲突 → 提交冲突','预报判对（事前 → 草稿 → 提交）','改选次数']);
  add(box,'p','每条记录含两个备选，所以数值冲突和预报判对的分母为 '+2*n+'，其余为 '+n+'。预报判对指整体验收判断正确。','small');
  const second=table(box,['路径','选中合格（暂选 → 实选）','选中更低误差（暂选 → 实选）','探索验证均值','最终留出均值']);
  for(const k of keys){
    const paths=xs.map(s=>s.paths[k].metrics);
    const total=field=>sum(paths,p=>p[field]);
    const pair=(a,b)=>total(a)+' → '+total(b);
    row(first,[k,ratio(total('raw_site_correct'),n),ratio(error?total('revised_correct'):n-total('revised_correct'),n),
      pair('draft_conflicts','final_conflicts'),pair('prior_correct','draft_correct')+' → '+total('final_correct'),
      total('changed')],active===k);
    row(second,[k,pair('initial_passed','passed'),pair('initial_lower_mse','lower_mse'),
      fmt(mean(paths,p=>p.choice_mse)),fmt(mean(paths,p=>p.final_mse))],active===k);
  }
}
function effects(root,wrong,good){
  const panel1=panel(root,'只切换一个机制，比较同一条记录','effects');
  add(panel1,'p','每行从左向右只开一个开关。下表比较两条路径最终选择的候选，误差减少为改善。实际改选次数由两个实验名称是否相同判定。','small');
  for(const [label,xs] of [['原预测有误',wrong],['原预测正确',good]]){
    add(panel1,'h3',label+' · '+xs.length+' 条');
    const body=table(panel1,['机制','对照','正确复述增减','选择不同','选中合格增减','探索误差低 / 平 / 高','平均留出变化']);
    for(const [before,after,what] of comparisons){
      const pair=xs.map(s=>[s.paths[before].metrics,s.paths[after].metrics]);
      const delta=key=>sum(pair,([a,b])=>b[key]-a[key]);
      const diffs=pair.map(([a,b])=>b.choice_mse-a.choice_mse);
      const diff=v=>(v>0?'+':'')+v;
      row(body,[what,before+' → '+after,diff(delta('revised_correct')),count(pair,([a,b])=>a.choice!==b.choice),
        diff(delta('passed')),[count(diffs,v=>v<0),count(diffs,v=>v===0),count(diffs,v=>v>0)].join(' / '),
        sign(delta('final_mse')/pair.length)]);
    }
  }
}
function summary(root){
  const wrong=cases.filter(s=>s.truth!=='全对'),good=cases.filter(s=>s.truth==='全对');
  const setup=panel(root,'同一批真实记录，四种处理方式','matrix');
  add(setup,'p','把 26 次实际复试按划分、候选和预测去重，得到 '+cases.length+' 条记录。不同记录可以来自同一划分。下列比较按案例配对，不把每条记录视为新的独立样本。','small');
  const line=div(setup,'route');
  for(const k of keys){
    const tile=div(line,'metric'+(k===active?' on':''));
    add(tile,'b',k+'　'+titles[k][0]);
    add(tile,'p',titles[k][1],'small');
  }
  groupResults(root,wrong,true);
  groupResults(root,good,false);
  effects(root,wrong,good);
  const bypos=panel(root,'选中了合格项，是否说明修订起作用了？','positionCheck');
  add(bypos,'p','只看原先判错的案例，按封存后才揭示的训练结果核对菜单位置。这里没有重新运行或替任何组重新选模。','small');
  const baseline=table(bypos,['选择方式','选第二项','选中合格项','选中验证误差较低项','所选验证均值']);
  for(const k of ['第一项','第二项',...keys]){
    const picks=wrong.map(s=>{
      const m=k==='第一项'?s.menu[0]:k==='第二项'?s.menu[1]:s.paths[k].chosen;
      const other=s.menu.find(n=>n!==m);
      return {last:m===s.menu[1],valid:s.observed[m].gate==='通过',lower:s.summary[m].mse<s.summary[other].mse,mse:s.summary[m].mse};
    });
    row(baseline,[keys.includes(k)?k:'总选'+k,...['last','valid','lower'].map(j=>ratio(count(picks,p=>p[j]),picks.length)),fmt(mean(picks,p=>p.mse))],k===active);
  }
  add(bypos,'p','第二项中有 '+count(wrong,s=>s.menu[1]==='loading+overlap')+' 项是总量与同层共掺的组合。仅凭这批固定顺序无法把位置和特征偏好分开。','notice');
  const catalog=panel(root,'回到任一条记录，查看改判与选择','cases');
  add(catalog,'p','点击编号看修订，点击路径中的选项查看实际执行。表内显示在同层共掺上新增的特征。','small');
  const t=table(catalog,['案例','划分','原错误位置',...keys]);
  for(const s of cases){
    const tr=add(t,'tr'),b=add(add(tr,'td'),'button',s.id);
    b.setAttribute('data-seed',s.id);
    b.onclick=()=>jump(s,active,1);
    add(tr,'td',s.seed);
    add(tr,'td',s.truth);
    for(const k of keys){
      const p=s.paths[k], txt=label(p.chosen.split('+').find(x=>x!=='overlap'));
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
  get('nextStep').textContent=['查看裁决','核对数值','执行实验','查看留出','查看汇总','下一步'][i];
  root.replaceChildren();
  if(i===steps.length-1){
    summary(root);
  }else{
    const box=panel(root,'','controls');
    const line=div(box,'route'), content=div(root,'records'), buttons={};
    function selectArm(k){
      active=k;
      for(const a of keys) buttons[a].setAttribute('aria-pressed',String(k===a));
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
    head = head.replace('跨波段实验记忆', '强制纠错实验')
    head = head.replace('换一个波段，记住过去的失败能减少无效尝试吗？',
                        '指出错误后，Agent 会选出更好的实验吗？')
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
        s['summary'] = {name: {'mse': e['mse']} for name, e in case['summary'].items()}
        s['checks'] = {name: {'failures': t['failures']} for name, t in case['checks'].items()}
        s['real'] = observed(case['focus'], case['checks'][case['model']])
        s['observed'] = {m: observed(case['focus'], case['checks'][m]) for m in s['menu']}
        for k in ARMS:
            p = case['arms'][k]
            report = metrics[s['id'], k]
            if p['chosen'] != report['choice'] or int(restated(case, p)) != report['revised_correct']:
                raise ValueError('Presentation disagrees with the paired results')
            issues = {m: {v: conflicts(s['focus'], p[v][m]) for v in ('draft', 'final')} for m in s['menu']}
            s['paths'][k] = dict({f: v for f, v in p.items() if f != 'calls'}, metrics=report, issues=issues,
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
