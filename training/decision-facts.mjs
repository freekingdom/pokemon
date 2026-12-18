import {Game,def,top,inPlay} from '../dist/engine.js';
import {attackEnergyCosts} from '../server/ai-energy-costs.mjs';

// Counterfactual rule facts only. Never execute draws/searches, inspect hidden
// identities, consume RNG, assign a score, select a target, or alter the game.
const allowed=(g,a)=>{try{g.check(a);return true;}catch{return false;}};
function ownView(g,seat){
 const p=g.p(seat),own={...p,hand:[...p.hand],flags:{...p.flags},active:p.active?structuredClone(p.active):null,bench:structuredClone(p.bench)};
 return new Game({...g.s,current:seat,logs:[],players:g.s.players.map((p,i)=>i===seat?own:p)},()=>{throw Error('Training facts cannot use randomness');});
}

const UTILITY_ATTACK_EFFECTS=new Set([
 'tm','turbo','devo','family','friend','flare','stadium','draw1',
 'messenger','charmVoice','joltCharge','reviveDuskull','millOne','discardDraw6',
]);
const RESOURCE_COST_EFFECTS=new Set(['makeRain','bellowingThunder','discard3','fireCannon','torrentialPump']);
const MULTI_TARGET_EFFECTS=new Set(['phantom','hexHurl','fireCannon','shadowbullet','torrentialPump']);

function attackVariantIllegal(projected,seat,resolved){
 if(!resolved)return true;
 const p=projected.p(seat);
 if(resolved.effect==='unifiedBeatdown'&&p.turns===1&&projected.s.current!==projected.s.first)return true;
 if(resolved.effect==='turbo'&&!p.bench.length)return true;
 if(resolved.effect==='devo'&&!inPlay(projected.p(1-seat)).some(m=>m.stack.length>1))return true;
 return false;
}

function resolveAttackVariants(projected,seat,index,filter=null){
 const raw=projected.attackFor(index);
 if(!raw)return [];
 const out=[];
 const pushResolved=(copyIndex,nightId,resolved)=>{
  if(!resolved||attackVariantIllegal(projected,seat,resolved))return;
  out.push({copyIndex,nightId,resolved});
 };
 const hasCopy=filter&&filter.copyIndex!==undefined&&filter.copyIndex!==null;
 const hasNight=filter&&filter.nightId!==undefined&&filter.nightId!==null;
 if(raw.effect==='copy'){
  if(!projected.opp().active)return [];
  const copyOpts=hasCopy?projected.copyOptions().filter(opt=>opt.index===Number(filter.copyIndex)):projected.copyOptions();
  for(const opt of copyOpts){
   if(opt.effect==='nightJoker'){
    const nOpts=hasNight?projected.nightOptions().filter(nOpt=>nOpt.id===filter.nightId):projected.nightOptions();
    for(const nOpt of nOpts){
     pushResolved(opt.index,nOpt.id,projected.attackFor(index,opt.index,nOpt.id));
    }
   }else{
    pushResolved(opt.index,null,projected.attackFor(index,opt.index,null));
   }
  }
  return out;
 }
 if(raw.effect==='nightJoker'){
  const nOpts=hasNight?projected.nightOptions().filter(nOpt=>nOpt.id===filter.nightId):projected.nightOptions();
  for(const nOpt of nOpts){
   pushResolved(null,nOpt.id,projected.attackFor(index,null,nOpt.id));
  }
  return out;
 }
 pushResolved(null,null,raw);
 return out;
}

function summarizeAttackPreview(projected,seat,index,copyIndex,nightId,resolved){
 const opp=projected.p(1-seat),oppActive=opp?.active||null;
 const preview=oppActive?projected.previewAttack(index,null,copyIndex,nightId):null;
 const targets=preview?.targets||[];
 const activeTarget=targets.find(t=>!t.bench)||null;
 const benchTargets=targets.filter(t=>t.bench);
 const damage=targets.length?Math.max(...targets.map(t=>t.damage)):0;
 const hpLoss=targets.length?Math.max(...targets.map(t=>t.hpLoss)):0;
 const activeDamage=activeTarget?.damage??0;
 const activeHpLoss=activeTarget?.hpLoss??0;
 const activeKnockOut=Boolean(activeTarget?.knockOut);
 const benchDamage=benchTargets.length?Math.max(...benchTargets.map(t=>t.damage)):0;
 const benchHpLoss=benchTargets.length?Math.max(...benchTargets.map(t=>t.hpLoss)):0;
 const benchKnockOut=benchTargets.some(t=>t.knockOut);
 const counterBudget=oppActive?(resolved?.effect==='phantom'?60:resolved?.effect==='hexHurl'?20:0):0;
 const unprotectedBench=counterBudget>0&&opp
  ?(opp.bench||[]).filter(b=>!projected.protectedEffect(b))
  :[];
 const totalUnprotectedRem=unprotectedBench.reduce((acc,b)=>acc+Math.max(0,projected.maxHP(b)-b.damage),0);
 const counterHpLoss=counterBudget>0?Math.min(counterBudget,totalUnprotectedRem):0;
 const counterKnockOut=counterBudget>0&&unprotectedBench.some(b=>{
  const rem=Math.max(0,projected.maxHP(b)-b.damage);
  return rem>0&&rem<=counterBudget;
 });
 const knockOut=Boolean(targets.some(t=>t.knockOut)||counterKnockOut);
 const prevented=Boolean(targets.length&&targets.every(t=>t.prevented)&&counterHpLoss===0);
 const noDamage=Boolean(preview?.noDamage||UTILITY_ATTACK_EFFECTS.has(resolved?.effect));
 const utility=UTILITY_ATTACK_EFFECTS.has(resolved?.effect);
 const resourceCost=RESOURCE_COST_EFFECTS.has(resolved?.effect);
 const multiTarget=MULTI_TARGET_EFFECTS.has(resolved?.effect);
 const spikesDmg=oppActive&&projected.abilityEffect(oppActive)==='spikes'&&activeTarget&&activeTarget.hpLoss>0&&activeTarget.knockOut?60:0;
 const selfDamage=(resolved?.effect==='burnSelf'?90:resolved?.effect==='tackleSelf'?10:0)+spikesDmg;
 return {
  damageKnown:Boolean(targets.length||counterBudget>0),
  damage,hpLoss,knockOut,
  activeDamage,activeHpLoss,activeKnockOut,
  benchDamage,benchHpLoss,benchKnockOut,
  counterHpLoss,counterKnockOut,
  prevented,noDamage,utility,resourceCost,multiTarget,selfDamage,
 };
}

export function trainingMonProfile(g,seat,m,attackFilter=null){
 const hp=g.maxHP(m),ability=g.abilityEffect(m),active=g.p(seat).active===m,abilityUsable=!!ability&&allowed(g,{type:'ability',id:m.id});
 const projected=active?g:ownView(g,seat);
 if(!active)projected.switchTo(projected.p(seat),m.id);
 const next=projected.mon(m.id,seat);
 return {cardKey:m.stack.at(-1).key,maxHP:hp,remainingHP:Math.max(0,hp-m.damage),damage:m.damage,
  retreatCost:g.retreatCost(m),energyCount:m.energies.length,active,
  ability:{effect:ability||null,usable:abilityUsable,
   knownDrawCount:abilityUsable&&ability==='coinBonus'?Math.min(g.p(seat).deck.length,active?2:1):0},
  attacks:[...top(m).attacks.map((a,index)=>({a,index})),...(g.toolAttack(m)?[{a:g.toolAttack(m),index:99}]:[])].map(({a,index})=>{
   // Bench damage is conditional on switching this exact Pokemon in. The
   // projection neither pays for a switch nor claims it is available now.
   const filter=attackFilter&&attackFilter.index===index?attackFilter:null;
   const variantFields=filter?{...(filter.copyIndex!==undefined&&filter.copyIndex!==null?{copyIndex:filter.copyIndex}:{}),...(filter.nightId!==undefined&&filter.nightId!==null?{nightId:filter.nightId}:{})}:{};
   const variants=resolveAttackVariants(projected,seat,index,filter);
   let damageKnown=false,damageUpperBound=0,hpLossUpperBound=0,knockOutPossible=false,resourceUpperBound=false,handEnergyForDamage=0;
   for(const v of variants){
    const sum=summarizeAttackPreview(projected,seat,index,v.copyIndex,v.nightId,v.resolved);
    damageKnown=damageKnown||sum.damageKnown;
    if(sum.damage>damageUpperBound)damageUpperBound=sum.damage;
    if(sum.hpLoss>hpLossUpperBound)hpLossUpperBound=sum.hpLoss;
    knockOutPossible=knockOutPossible||sum.knockOut;
    if(['makeRain','bellowingThunder','tripleStab'].includes(v.resolved?.effect))resourceUpperBound=true;
    if(v.resolved?.effect==='makeRain')handEnergyForDamage=g.p(seat).hand.filter(c=>def(c).kind==='energy'&&def(c).basic).length;
   }
   return {index,costs:attackEnergyCosts(g,m,a).map(({cost,missing})=>({cost,missing:missing.join('')})),
    usable:active&&allowed(g,{type:'attack',id:m.id,index,...variantFields}),requiresSwitch:!active,
    usableIfActive:allowed(projected,{type:'attack',id:next.id,index,...variantFields}),damageKnown,
    damageUpperBound,hpLossUpperBound,knockOutPossible,
    resourceUpperBound,handEnergyForDamage};
  })};
}

function cardFacts(g,seat,card){
 const c=def(card),kind=card.key==='candy'||c.kind==='pokemon'&&c.stage>0?'evolution':['energy','tool'].includes(c.kind)?c.kind:null;
 if(!kind)return null;
 const evolutions=card.key==='candy'?g.p(seat).hand.filter(c=>def(c).kind==='pokemon'&&def(c).stage===2):[card];
 const choices=kind==='evolution'?evolutions.flatMap(evo=>inPlay(g.p(seat)).filter(m=>card.key==='candy'?g.canCandy(m,evo):g.canEvolve(m,evo)).map(m=>({m,evo}))):inPlay(g.p(seat)).filter(m=>kind!=='tool'||!m.tool).map(m=>({m,evo:card}));
 return {kind,options:choices.map(({m,evo})=>{
  const before=trainingMonProfile(g,seat,m),after=ownView(g,seat),next=after.mon(m.id,seat);
  after.p(seat).hand=after.p(seat).hand.filter(c=>c.id!==card.id&&(kind!=='evolution'||c.id!==evo.id));
  if(kind==='evolution')after.evolve(next,evo);
  else if(kind==='tool')next.tool=card;
  else{next.energies.push(card);after.p(seat).flags.energy=true;if(card.key==='jet'&&after.p(seat).active!==next)after.switchTo(after.p(seat),next.id);}
  return {targetId:m.id,...(kind==='evolution'?{evolutionCardKey:evo.key}:{}),before,after:trainingMonProfile(after,seat,next)};
 })};
}

// A switch preview only changes public field slots. Opponent private zones
// stay opaque. The move costs and damage below belong to our attacker.
function switchFacts(g,seat,key,cardId){
 const gust=key==='boss'||key==='catcher',owner=gust?1-seat:seat;
 const options=[];
 function add(id,mode){
  const projected=ownView(g,seat),p=projected.p(seat);
  p.hand=p.hand.filter(c=>c.id!==cardId);
  if(gust){
   const o=g.p(owner);
   projected.s.players[owner]={...o,active:structuredClone(o.active),bench:structuredClone(o.bench)};
  }
  if(mode==='damage')p.flags.bonus=30;
  else projected.switchTo(projected.p(owner),id);
  const target=projected.p(owner).active;
  options.push({targetId:id,mode,targetHP:projected.maxHP(target)-target.damage,
   targetEnergy:target.energies.length,targetEx:!!top(target).ex,opponent:gust,
   after:trainingMonProfile(projected,seat,p.active)});
 }
 for(const m of g.p(owner).bench)add(m.id,'switch');
 if(key==='kieran')add(null,'damage');
 return {kind:'switch',options};
}

function returnFacts(g,seat){
 const p=g.p(seat);
 return {kind:'return',options:inPlay(p).map(m=>({
  targetId:m.id,active:p.active===m,returnedCards:m.stack.length,discardedEnergy:m.energies.length,
  discardedTool:!!m.tool,removedDamage:m.damage,lastPokemon:p.active===m&&!p.bench.length
 }))};
}

const switches=new Set(['boss','catcher','switch','kieran']);
function recoveryFacts(g,seat,key){
 const options=g.p(seat).discard.filter(c=>g.recoverable(c,key==='lana')).map(card=>({
  recoveryId:card.id,energy:!!def(card).basic,canEvolve:inPlay(g.p(seat)).some(m=>def(card).stage>0&&g.canEvolve(m,card)),
  toHand:key!=='rod'
 }));
 return {kind:'recovery',options};
}
const recovery=new Set(['stretcher','lana','rod']);

function damagePlans(g,action){
 const {index,copyIndex=null,nightId=null}=action;
 const effect=g.attackFor(index,copyIndex,nightId)?.effect;
 if(!['makeRain','bellowingThunder'].includes(effect))return null;
 const field=effect==='bellowingThunder';
 const ids=field?g.fieldBasicEnergies().map(x=>x.card.id):g.p().hand.filter(c=>def(c).basic).map(c=>c.id);
 // These moves depend only on count. Do not enumerate subsets or choose which
 // cards to spend. previewAttack includes prevention, weakness and resistance.
 const plans=Array.from({length:ids.length+1},(_,count)=>{
  const hit=g.previewAttack(index,ids.slice(0,count),copyIndex,nightId).targets[0];
  return {count,remaining:ids.length-count,damage:hit.damage,hpLoss:hit.hpLoss,hpAfter:hit.hpAfter,knockOut:hit.knockOut};
 });
 return {kind:'damage',zone:field?'field':'hand',plans};
}

export function trainingResourceFacts(g,seat,spec,context){
 if(!context||context.seat!==seat||spec.hidden||g.s.current!==seat)return null;
 if(context.action.type==='attack'){
  const onlyCopyPrefix=context.selections.every(s=>s.title==='基因侵入：选择对方战斗宝可梦的1个招式'||s.title==='暗夜王牌：选择自己备战N的宝可梦的招式');
  if(!onlyCopyPrefix||spec.min!==0||spec.max!==spec.options.length||
     !spec.options.every(o=>o.card&&def(o.card).basic))return null;
  const copyIndex=resolvePendingCopyIndex(g,context);
  const nightSel=(context.selections||[]).findLast(s=>s.title==='暗夜王牌：选择自己备战N的宝可梦的招式');
  const nightId=context.action.nightId??(nightSel?.optionIds?.[0]??null);
  const resource=damagePlans(g,{...context.action,...(copyIndex!==null?{copyIndex}:{}),...(nightId!==null?{nightId}:{})});
  return resource?.plans.length===spec.max+1?resource:null;
 }
 const key=context.cardKey;
 let direction=0,prior=0;
 if(context.action.type==='play'){
  if(['ultra','secretbox','technoRadar'].includes(key)&&!context.selections.length)direction=-1;
  if(['vessel','superretrieval'].includes(key))direction=context.selections.length?1:-1;
  if(['energyRetrieval','lana','stretcher','energypro','bug'].includes(key))direction=1;
  if(key==='energypro')prior=context.selections.reduce((n,s)=>n+s.cards.length,0);
 }else if(context.action.type==='stadium'&&g.s.stadium?.card.key==='levincia')direction=1;
 if(!direction)return null;
 const p=g.p(),basicInHand=p.hand.filter(c=>def(c).basic).length+prior;
 const resource={kind:'hand',direction,basicInHand};
 // Bound for this visible prefix, without assuming later search results.
 const index=p.active?top(p.active).attacks.findIndex(a=>a.effect==='makeRain'):-1;
 if(index>=0&&g.opp().active&&allowed(g,{type:'attack',index})){
  const move=top(p.active).attacks[index];
  const max=Math.min(spec.max,spec.options.filter(o=>o.card&&def(o.card).basic).length);
  resource.attackByDelta=Array.from({length:max+1},(_,n)=>{
   const base=g.attackBase(p.active,move,basicInHand+direction*n);
   const hit=g.calculateDamage(p.active,g.opp().active,base.damage,false);
   return {damage:hit.damage,hpLoss:hit.hpLoss,knockOut:hit.knockOut};
  });
 }
 return resource;
}

export function trainingActionFacts(g,seat,action){
 if(g.s.phase!=='play'||g.s.current!==seat)return null;
 if(action.type==='attack'){
  const resource=damagePlans(g,action);
  const resolved=g.attackFor(action.index,action.copyIndex??null,action.nightId??null);
  return {kind:'attack',options:[{targetId:g.p(seat).active.id,before:trainingMonProfile(g,seat,g.p(seat).active,action),after:null}],
   ...(resource?{resource}:{}),conditional:g.p().active.status==='confused'||resolved?.effect==='tripleStab'};
 }
 if(action.type==='retreat')return switchFacts(g,seat,'retreat');
 if(action.type!=='play')return null;
 const card=g.p(seat).hand.find(c=>c.id===action.id);if(!card)return null;
 if(card.key==='turo')return returnFacts(g,seat);
 if(switches.has(card.key))return switchFacts(g,seat,card.key,card.id);
 if(recovery.has(card.key))return recoveryFacts(g,seat,card.key);
 return cardFacts(g,seat,card);
}

function resolvePendingCopyIndex(g,context){
 if(context?.action?.copyIndex!==undefined&&context.action.copyIndex!==null)return Number(context.action.copyIndex);
 const raw=g.attackFor(context?.action?.index);
 if(raw?.effect!=='copy')return null;
 const copySel=(context?.selections||[]).findLast(s=>s.title==='基因侵入：选择对方战斗宝可梦的1个招式');
 if(copySel?.optionIds?.length){
  const idx=Number(copySel.optionIds[0]);
  if(Number.isInteger(idx))return idx;
 }
 const nj=g.opp().active?g.copyOptions().find(opt=>opt.effect==='nightJoker'):null;
 return nj?nj.index:null;
}

function attackChoiceFacts(g,seat,spec,context){
 const index=context?.action?.index;
 if(index===undefined||index===null||!g.p(seat)?.active)return null;
 const isCopy=spec.title==='基因侵入：选择对方战斗宝可梦的1个招式';
 const isNight=spec.title==='暗夜王牌：选择自己备战N的宝可梦的招式';
 if(!isCopy&&!isNight)return null;
 if(isCopy){
  return {
   kind:'attack_choice',
   options:spec.options.map(o=>{
    const copyIndex=Number(o.id);
    const resolved=g.attackFor(index,copyIndex,null);
    if(resolved?.effect==='nightJoker'){
     const subs=g.nightOptions().map(nOpt=>summarizeAttackPreview(g,seat,index,copyIndex,nOpt.id,g.attackFor(index,copyIndex,nOpt.id)));
     const nonEmpty=subs.length>0;
     return {
      optionId:o.id,attackIndex:copyIndex,
      damageKnown:subs.some(s=>s.damageKnown),
      damage:nonEmpty?Math.max(...subs.map(s=>s.damage)):0,
      hpLoss:nonEmpty?Math.max(...subs.map(s=>s.hpLoss)):0,
      knockOut:subs.some(s=>s.knockOut),
      activeDamage:nonEmpty?Math.max(...subs.map(s=>s.activeDamage)):0,
      activeHpLoss:nonEmpty?Math.max(...subs.map(s=>s.activeHpLoss)):0,
      activeKnockOut:subs.some(s=>s.activeKnockOut),
      benchDamage:nonEmpty?Math.max(...subs.map(s=>s.benchDamage)):0,
      benchHpLoss:nonEmpty?Math.max(...subs.map(s=>s.benchHpLoss)):0,
      benchKnockOut:subs.some(s=>s.benchKnockOut),
      counterHpLoss:nonEmpty?Math.max(...subs.map(s=>s.counterHpLoss)):0,
      counterKnockOut:subs.some(s=>s.counterKnockOut),
      prevented:nonEmpty&&subs.every(s=>s.prevented),
      noDamage:!nonEmpty||subs.every(s=>s.noDamage),
      utility:nonEmpty&&subs.every(s=>s.utility),
      resourceCost:subs.some(s=>s.resourceCost),
      multiTarget:subs.some(s=>s.multiTarget),
      selfDamage:nonEmpty?Math.min(...subs.map(s=>s.selfDamage)):0,
     };
    }
    const illegal=attackVariantIllegal(g,seat,resolved);
    const sum=illegal
     ?{damageKnown:false,damage:0,hpLoss:0,knockOut:false,activeDamage:0,activeHpLoss:0,activeKnockOut:false,benchDamage:0,benchHpLoss:0,benchKnockOut:false,counterHpLoss:0,counterKnockOut:false,prevented:false,noDamage:true,utility:false,resourceCost:false,multiTarget:false,selfDamage:0}
     :summarizeAttackPreview(g,seat,index,copyIndex,null,resolved);
    return {optionId:o.id,attackIndex:copyIndex,...sum};
   }),
  };
 }
 const copyIndex=resolvePendingCopyIndex(g,context);
 return {
  kind:'attack_choice',
  options:spec.options.map(o=>{
   const parts=String(o.id).split('/');
   const attackIndex=Number(parts[1]??0);
   const resolved=g.attackFor(index,copyIndex,o.id);
   const illegal=attackVariantIllegal(g,seat,resolved);
   const sum=illegal
    ?{damageKnown:false,damage:0,hpLoss:0,knockOut:false,activeDamage:0,activeHpLoss:0,activeKnockOut:false,benchDamage:0,benchHpLoss:0,benchKnockOut:false,counterHpLoss:0,counterKnockOut:false,prevented:false,noDamage:true,utility:false,resourceCost:false,multiTarget:false,selfDamage:0}
    :summarizeAttackPreview(g,seat,index,copyIndex,o.id,resolved);
   return {optionId:o.id,attackIndex:Number.isInteger(attackIndex)?attackIndex:0,...sum};
  }),
 };
}

export function trainingChoiceFacts(g,seat,spec,context){
 if(context?.seat!==seat||spec.hidden)return null;
 if(context.action?.type==='attack')return attackChoiceFacts(g,seat,spec,context);
 if(context.action?.type==='retreat'&&spec.options.some(o=>o.mon))return switchFacts(g,seat,'retreat');
 if(context.action?.type!=='play')return null;
 if(context.cardKey==='turo')return context.selections.length===0?returnFacts(g,seat):null;
 if(switches.has(context.cardKey))return switchFacts(g,seat,context.cardKey,context.cardId);
 if(recovery.has(context.cardKey))return recoveryFacts(g,seat,context.cardKey);
 const source=g.p(seat).hand.find(c=>c.id===context.cardId)||(context.cardKey==='candy'?{key:'candy',id:context.cardId}:null);
 if(!source)return null;
 let facts=cardFacts(g,seat,source);if(!facts)return null;
 if(source.key==='candy'&&spec.title==='神奇糖果：选择对应的基础宝可梦'){
  const selected=context.selections?.findLast(s=>s.title==='神奇糖果：选择手中的2阶宝可梦')?.cards[0];
  if(!selected)return null;facts={...facts,options:facts.options.filter(o=>o.evolutionCardKey===selected)};
 }
 const targetIds=new Set(spec.options.filter(o=>o.mon).map(o=>o.mon.id));
 if(targetIds.size)return {kind:facts.kind,options:facts.options.filter(o=>targetIds.has(o.targetId))};
 return source.key==='candy'&&spec.title==='神奇糖果：选择手中的2阶宝可梦'?facts:null;
}
