import {Game,def,top,inPlay} from '../dist/engine.js';
import {attackEnergyCosts} from '../server/ai-energy-costs.mjs';

// Counterfactual rule facts only. Never execute draws/searches, inspect hidden
// identities, consume RNG, assign a score, select a target, or alter the game.
const allowed=(g,a)=>{try{g.check(a);return true;}catch{return false;}};
function ownView(g,seat){
 const p=g.p(seat),own={...p,hand:[...p.hand],flags:{...p.flags},active:p.active?structuredClone(p.active):null,bench:structuredClone(p.bench)};
 return new Game({...g.s,current:seat,logs:[],players:g.s.players.map((p,i)=>i===seat?own:p)},()=>{throw Error('Training facts cannot use randomness');});
}

export function trainingMonProfile(g,seat,m){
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
   const attack=projected.attackFor(index),unknownCopy=['copy','nightJoker'].includes(a.effect);
   const preview=projected.opp().active&&!unknownCopy?projected.previewAttack(index):null;
   const target=preview?.targets.find(t=>t.targetId===projected.opp().active?.id);
   return {index,costs:attackEnergyCosts(g,m,a).map(({cost,missing})=>({cost,missing:missing.join('')})),
    usable:active&&allowed(g,{type:'attack',id:m.id,index}),requiresSwitch:!active,
    usableIfActive:allowed(projected,{type:'attack',id:next.id,index}),damageKnown:!!target,
    damageUpperBound:target?.damage??0,hpLossUpperBound:target?.hpLoss??0,knockOutPossible:target?.knockOut??false,
    resourceUpperBound:['makeRain','bellowingThunder','tripleStab'].includes(attack?.effect),
    handEnergyForDamage:a.effect==='makeRain'?g.p(seat).hand.filter(c=>def(c).kind==='energy'&&def(c).basic).length:0};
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

export function trainingActionFacts(g,seat,action){
 if(g.s.phase!=='play'||g.s.current!==seat)return null;
 if(action.type==='attack')return {kind:'attack',options:[{targetId:g.p(seat).active.id,before:trainingMonProfile(g,seat,g.p(seat).active),after:null}]};
 if(action.type!=='play')return null;
 const card=g.p(seat).hand.find(c=>c.id===action.id);if(!card)return null;
 return cardFacts(g,seat,card);
}

export function trainingChoiceFacts(g,seat,spec,context){
 if(context?.seat!==seat||context.action?.type!=='play')return null;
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
