import {Game,top,inPlay} from '../dist/engine.js';
import {attackEnergyCosts} from './ai-energy-costs.mjs';

const basicTypes={G:'grass',R:'fire',W:'water',L:'lightning',P:'psychic',F:'fighting',D:'dark',M:'metal'};
const unknown=n=>Array.from({length:n},()=>({hidden:true}));

// Build an isolated view explicitly from PUBLIC zones/counts. In particular,
// never clone the original state, enumerate either hidden zone, or read a deck
// list to guess which Energy an opponent actually holds.
function publicNextTurn(g,seat){
 const turn=g.s.turn+1,opponent=1-seat;
 const players=g.s.players.map((p,i)=>({name:i===seat?'自己':'对手',active:p.active?structuredClone(p.active):null,bench:structuredClone(p.bench),discard:structuredClone(p.discard),
  hand:unknown(p.hand.length+(i===opponent&&p.deck.length?1:0)),deck:unknown(p.deck.length),prizes:unknown(p.prizes.length),
  turns:p.turns+(i===opponent?1:0),flags:{},lastKO:p.koTurn===turn-1,lastDamageKO:p.damageKoTurn===turn-1}));
 return new Game({phase:'play',turn,current:opponent,first:g.s.first,players,stadium:g.s.stadium?structuredClone(g.s.stadium):null,logs:[]},()=>{throw Error('Public threat analysis must not use RNG');});
}
function viewFor(g,seat,sourceId,energyType=null){
 const v=publicNextTurn(g,seat),p=v.p();if(p.active.id!==sourceId)v.switchTo(p,sourceId);
 if(energyType){p.active.energies.push({key:basicTypes[energyType],id:'hypothetical-public-energy'});p.hand.pop();}
 v.clearConditions();
 return v;
}
function variants(g,index){
 const original=index===99?g.toolAttack(g.p().active):top(g.p().active).attacks[index];
 if(original.effect==='copy')return g.copyOptions().flatMap(a=>a.effect==='nightJoker'?g.nightOptions().map(n=>({copyIndex:a.index,nightId:n.id})): [{copyIndex:a.index}]);
 return original.effect==='nightJoker'?g.nightOptions().map(a=>({nightId:a.id})):[{}];
}
const counterCount=effect=>effect==='phantom'?60:effect==='hexHurl'?20:0;

function targetResults(g,action,attack,count,repeat){
 const energyIds=['makeRain','bellowingThunder'].includes(attack.effect)?Array(count??g.fieldBasicEnergies().length).fill('count-only'):null;
 // Triple Stab is a coin-dependent 0..30. Supply its bound directly without
 // rolling coins; other printed/dynamic effects use the engine's own preview.
 const preview=g.previewAttack(action.index,energyIds,action.copyIndex??null,action.nightId??null);
 const values=preview.targets.map(t=>{
  const target=g.mon(t.targetId,1-g.s.current),bench=g.opp().bench.includes(target);
  let base=attack.effect==='tripleStab'?count:t.base;
  if(attack.effect==='fireCannon'&&bench)base=90;
  const before=target.damage;let damage=0,hpLoss=0,hpAfter=Math.max(0,g.maxHP(target)-before),endured=false;
  try{for(let hit=0;hit<repeat&&hpAfter>0;hit++){
   const r=g.calculateDamage(g.p().active,target,base,bench);damage+=r.damage;hpLoss+=r.hpLoss;hpAfter=r.hpAfter;endured ||= r.endured;target.damage+=r.hpLoss;
  }}finally{target.damage=before;}
  return {targetId:target.id,damage,hpLoss,hpAfter,endured,knockOut:hpAfter===0,kind:'attack_damage'};
 });
 const counters=counterCount(attack.effect);
 if(counters)for(const m of g.opp().bench){const loss=g.protectedEffect(m)?0:Math.min(counters,Math.max(0,g.maxHP(m)-m.damage)),hpAfter=Math.max(0,g.maxHP(m)-m.damage-loss);values.push({targetId:m.id,damage:0,hpLoss:loss,hpAfter,knockOut:hpAfter===0,kind:'allocated_counters',endured:false});}
 return values;
}

function damageRange(g,action,attack){
 const unknownHand=attack.effect==='makeRain',fieldEnergy=attack.effect==='bellowingThunder',coin=attack.effect==='tripleStab',confused=g.p().active.status==='confused';
 const upperCount=unknownHand?g.p().hand.length:fieldEnergy?g.fieldBasicEnergies().length:coin?30:null,repeat=g.abilityEffect(g.p().active)==='festival'&&g.s.stadium?.card.key==='grounds'&&action.index!==99?2:1;
 const high=targetResults(g,action,attack,upperCount,repeat),low=unknownHand||fieldEnergy||coin?targetResults(g,action,attack,0,repeat):high;
 return {hitsMax:repeat,...(unknownHand?{unknownResource:'hand_basic_energy',discardCountRange:[0,upperCount]}:{}),...(fieldEnergy?{publicResource:'field_basic_energy',discardCountRange:[0,upperCount]}:{}),...(coin||confused?{randomOutcome:true}:{}),
  targets:high.map((r,i)=>{const conditionalCounters=r.kind==='allocated_counters',lo=confused||conditionalCounters?{damage:0,hpLoss:0,hpAfter:g.maxHP(g.mon(r.targetId,1-g.s.current))-g.mon(r.targetId,1-g.s.current).damage,knockOut:false}:low[i];return {
   targetId:r.targetId,kind:r.kind,damageMin:lo.damage,damageMax:r.damage,hpLossMin:lo.hpLoss,hpLossMax:r.hpLoss,hpAfterBest:lo.hpAfter,hpAfterWorst:r.hpAfter,koPossible:r.knockOut,koIfConditionsMet:lo.knockOut,
   ...(r.endured?{endureApplied:true}:{})};})};
}

export function opponentNextTurnFacts(g,seat){
 if(g.s.phase!=='play'||g.s.current!==seat||!g.p(seat).active||!g.p(1-seat).active||g.s.players.some(p=>inPlay(p).some(m=>m.damage>=g.maxHP(m))))return null;
 const opponent=1-seat,publicView=publicNextTurn(g,seat),p=publicView.p(),attacks=[],unavailable=[];
 const base={scope:'仅用公开场面和数量，除所列假设附能/换入外，不假定其他出牌或特性操作；重置对手回合次数并计入开始抽1张的数量，不读取抽到什么。不是概率或战术评分。',
  turn:publicView.s.turn,limits:['不预测手牌身份、牌库顺序、进化、支援者、额外抽牌或附能特性。','未模拟宝可梦检查、状态解除、当前回合剩余操作和换位费用；这些会改变结果。','备战攻击必须先换入；单次基本附能仅是假设有该属性基本能量，非已知持有，不覆盖未知特殊能量。','伤害按当前目标位置；不假设强制换位。可选狙击和指示物的各目标上限不能相加当作同时命中。','祭典乐舞至多重复同一招式两次，第二击仍以同一存活目标计算；未枚举不同招式组合。'],
  attackStartHandCount:p.hand.length,attacks,unavailable};
 if(!g.p(opponent).deck.length)return {...base,noStartDraw:true,risks:[],note:'若牌库保持为空，对手下一回合会因无法抽牌结束对局，未预测其是否能在此前补回牌库。'};
 for(const source of inPlay(g.p(opponent))){
  const initial=viewFor(g,seat,source.id),fromBench=source!==g.p(opponent).active,indexes=[...top(initial.p().active).attacks.map((_,i)=>i),...(initial.toolAttack(initial.p().active)?[99]:[])],views=[{type:null,v:initial},...(p.hand.length?Object.keys(basicTypes).map(type=>({type,v:viewFor(g,seat,source.id,type)})):[])];
  for(const index of indexes){
   const options=variants(initial,index);
   if(!options.length){unavailable.push({attackerId:source.id,index,reason:'没有公开可复制或借用的招式'});continue;}
   for(const variant of options){
    const action={type:'attack',id:source.id,index,...variant},attack=initial.attackFor(index,variant.copyIndex??null,variant.nightId??null),groups=new Map();let baselineError;
    for(const {type,v}of views){
     try{v.check(action);}catch(e){if(!type)baselineError=e.message;continue;}
     const facts=damageRange(v,action,attack),key=JSON.stringify(facts);
     if(type&&groups.has('no_energy')&&key===JSON.stringify(groups.get('no_energy').facts))continue;
     const group=type?groups.get(key):null;
     if(group)group.energyTypes+=type;
     else groups.set(type?key:'no_energy',{facts,energyTypes:type||''});
    }
    if(!groups.size){unavailable.push({attackerId:source.id,index,...variant,energyCosts:attackEnergyCosts(initial,initial.p().active,index===99?initial.toolAttack(initial.p().active):top(initial.p().active).attacks[index]),reason:baselineError});continue;}
    for(const {facts,energyTypes}of groups.values())attacks.push({attackerId:source.id,index,...variant,name:attack.name,from:fromBench?'bench':'active',
     conditions:[...(fromBench?['switch_to_active_without_losing_counted_resources']:[]),...(energyTypes?['one_basic_energy_from_unknown_hand']:[])],...(energyTypes?{addedBasicTypes:energyTypes}:{}),...facts});
   }
  }
 }
 const risks=inPlay(g.p(seat)).map(m=>{
  const threats=attacks.flatMap(a=>a.targets.filter(t=>t.targetId===m.id).map(t=>({a,t}))),ready=threats.filter(({a})=>!a.conditions.length),remainingHP=Math.max(0,g.maxHP(m)-m.damage);
  return {targetId:m.id,remainingHP,maxReadyHpLoss:Math.max(0,...ready.map(({t})=>t.hpLossMax)),koPossibleReady:ready.some(({t})=>t.koPossible),koPossibleConditional:threats.some(({a,t})=>a.conditions.length&&t.koPossible),
   ...(m===g.p(seat).active?{noReplacementAfterKO:!g.p(seat).bench.length}:{}),coverage:'listed_public_scenarios_only'};
 });
 return {...base,risks};
}

// Retain every scenario/target while sharing the target columns on the wire.
export function compactOpponentThreats(facts){
 return {...facts,targetColumns:['targetId','kind','damageMin','damageMax','hpAfterBest','hpAfterWorst','koPossible','koIfConditionsMet'],
  attacks:facts.attacks.map(a=>({...a,targets:a.targets.map(t=>[t.targetId,t.kind,t.damageMin,t.damageMax,t.hpAfterBest,t.hpAfterWorst,t.koPossible,t.koIfConditionsMet])}))};
}
