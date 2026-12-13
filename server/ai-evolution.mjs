import {Game,def,top,inPlay} from '../dist/engine.js';
import {attackEnergyCosts} from './ai-energy-costs.mjs';

const check=(g,a)=>{try{g.check(a);return {canUseNow:true};}catch(e){return {canUseNow:false,unavailableReason:e.message};}};

// Copy known zones only. Hidden hands, decks and prizes are never enumerated.
function projectedEvolution(g,seat,mon,card,spentIds){
 const p=g.p(seat),player={...p,hand:p.hand.filter(c=>!spentIds.includes(c.id)),active:p.active?structuredClone(p.active):null,bench:structuredClone(p.bench)};
 const view=new Game({...g.s,current:seat,logs:[],players:g.s.players.map((p,i)=>i===seat?player:p)},()=>{throw Error('进化预览不允许随机调用');});
 const evolved=view.mon(mon.id,seat);view.evolve(evolved,card);return {view,evolved};
}

function damagePreview(g,action,energyIds=null){
 const preview=g.previewAttack(action.index,energyIds,action.copyIndex??null,action.nightId??null);
 return {baseLabel:preview.baseLabel,noDirectDamage:preview.noDamage,targets:preview.targets.map(t=>({id:t.targetId,name:t.targetName,position:t.position,damage:t.damage,hpBefore:t.hpBefore,hpAfter:t.hpAfter,knockOut:t.knockOut})),notes:preview.notes};
}
function moveVariant(g,m,action){
 const legal=check(g,action);if(!legal.canUseNow)return legal;
 const attack=g.attackFor(action.index,action.copyIndex??null,action.nightId??null),preview=damagePreview(g,action);
 if(attack.effect==='makeRain'){
  const cards=g.p().hand.filter(c=>def(c).kind==='energy'&&def(c).basic);
  return {...legal,preview,maxDiscardableBasicEnergy:cards.length,damageTargetId:preview.targets[0]?.id,damageByDiscardCount:Array.from({length:cards.length+1},(_,n)=>{const t=damagePreview(g,action,cards.slice(0,n).map(c=>c.id)).targets[0];return {discardCount:n,damage:t.damage,hpAfter:t.hpAfter,knockOut:t.knockOut};}),resourceChoice:'这里只列数量与伤害，不选择弃哪张；附着的能量不计入手牌弹药。'};
 }
 return {...legal,preview};
}
function attackFacts(g,m,index,attack){
 const base={index,name:attack.name,printedCost:attack.cost,energyCosts:attackEnergyCosts(g,m,attack)};
 if(g.p().active?.id!==m.id)return {...base,canUseNow:false,unavailableReason:'当前在备战区，须先换入战斗场并重新检查攻击条件。'};
 if(!g.opp().active)return {...base,canUseNow:false,unavailableReason:'对手尚未完成补位，需要先结算当前效果。'};
 if(m.damage>=g.maxHP(m))return {...base,canUseNow:false,unavailableReason:'当前HP为0，需要先结算昏厥。'};
 const action={type:'attack',id:m.id,index},legal=check(g,action);if(!legal.canUseNow)return {...base,...legal};
 const choices=attack.effect==='copy'?g.copyOptions().map(a=>({copyIndex:a.index,name:a.name})):attack.effect==='nightJoker'?g.nightOptions().map(a=>({nightId:a.id,name:a.name})):null;
 if(choices)return {...base,...legal,variants:choices.map(({name,...choice})=>({name,...choice,...moveVariant(g,m,{...action,...choice})}))};
 return {...base,...moveVariant(g,m,action)};
}
function monFacts(g,m){
 const c=top(m),hp=g.maxHP(m),effect=g.abilityEffect(m),ability=c.ability?{name:c.ability.name,effect:c.ability.effect,effective:!!effect,...(m.damage>=hp?{canUseNow:false,unavailableReason:'当前HP为0，需要先结算昏厥。'}:check(g,{type:'ability',id:m.id}))}:null;
 if(ability?.canUseNow&&effect==='coinBonus')ability.cardsDrawnNow=Math.min(g.p().deck.length,g.p().active.id===m.id?2:1);
 return {cardKey:m.stack.at(-1).key,name:c.name,maxHP:hp,damageCountersHP:m.damage,remainingHP:Math.max(0,hp-m.damage),ability,
  attacks:[...c.attacks.map((a,index)=>attackFacts(g,m,index,a)),...(g.toolAttack(m)?[attackFacts(g,m,99,g.toolAttack(m))]:[])]};
}
function comparison(g,seat,m,card,spentIds){
 const {view,evolved}=projectedEvolution(g,seat,m,card,spentIds),after=monFacts(view,evolved),effect=view.abilityEffect(evolved);
 return {targetId:m.id,zone:g.p(seat).active===m?'active':'bench',before:monFacts(g,m),after,
  remainingHPChange:after.remainingHP-Math.max(0,g.maxHP(m)-m.damage),damageRetained:m.damage,
  ...(effect&&['infernal','punk','jewelSearch'].includes(effect)?{onEvolutionEffect:{name:top(evolved).ability.name,text:top(evolved).ability.text,note:'登场效果仍需按引擎结算；未假定检索或附能结果，未计入上述伤害。'}}:{})};
}

export function evolutionFacts(g,seat,card){
 if(g.s.phase!=='play'||g.s.current!==seat||!g.p(seat).hand.some(c=>c.id===card.id)||!check(g,{type:'play',id:card.id}).canUseNow)return null;
 const c=def(card),p=g.p(seat),candy=card.key==='candy';if(!candy&&(c.kind!=='pokemon'||!c.stage))return null;
 const evolutions=candy?[...new Map(p.hand.filter(c=>def(c).kind==='pokemon'&&def(c).stage===2).map(c=>[c.key,c])).values()]:[card];
 const options=evolutions.flatMap(evo=>inPlay(p).filter(m=>candy?g.canCandy(m,evo):g.canEvolve(m,evo)).map(m=>({evolutionCardKey:evo.key,...(candy?{evolutionCardIds:p.hand.filter(c=>c.key===evo.key).map(c=>c.id)}:{}),...comparison(g,seat,m,evo,candy?[card.id,evo.id]:[evo.id])})));
 return {scope:'只比较合法进化直接完成后的当前已知状态；保留附着牌和伤害，解除状态及攻击限制按引擎处理。不假定抽到新牌、登场检索、额外附能或换位，不是进化建议或战术评分。',options};
}

export function evolutionTargetFacts(g,seat,spec,action=null){
 if(!spec.title.startsWith('选择进化为'))return null;
 const cards=g.p(seat).hand.filter(c=>def(c).kind==='pokemon'&&def(c).stage>0&&spec.title===`选择进化为${def(c).name}的宝可梦`),selected=action?.type==='play'?cards.find(c=>c.id===action.id):null;
 const card=selected||new Set(cards.map(c=>c.key)).size===1&&cards[0];
 return card?evolutionFacts(g,seat,card):null;
}
