import {Game,def,top,inPlay} from '../dist/engine.js';
import {CARDS} from '../dist/data.js';
import {attackEnergyCosts} from './ai-energy-costs.mjs';

const allowed=(g,a)=>{try{g.check(a);return true;}catch{return false;}};
function view(g,seat){
 const p=g.p(seat),player={...p,hand:[...p.hand],flags:{...p.flags},active:p.active?structuredClone(p.active):null,bench:structuredClone(p.bench)};
 return new Game({...g.s,current:seat,logs:[],players:g.s.players.map((p,i)=>i===seat?player:p)},()=>{throw Error('附着预览不允许随机调用');});
}
function moves(g,m){return [...top(m).attacks.map((a,index)=>({index,a})),...(g.toolAttack(m)?[{index:99,a:g.toolAttack(m)}]:[])];}
function moveState(g,m,index,a){
 const noDamage=['tm','turbo','devo','family','friend','flare','stadium','draw1','messenger','charmVoice','joltCharge','copy','nightJoker','reviveDuskull','millOne','discardDraw6'].includes(a.effect);
 return {costs:attackEnergyCosts(g,m,a),usable:g.p().active===m&&m.damage<g.maxHP(m)&&allowed(g,{type:'attack',id:m.id,index}),base:!g.opp().active||['copy','nightJoker'].includes(a.effect)?null:noDamage?0:g.attackBase(m,a).damage};
}
function evolutionCosts(g,after,seat,m,next){
 // Only an evolution named by the player's initial list or current hand. This
 // is a cost comparison, not a claim that the card can be drawn/evolved now.
 const beforeView=view(g,seat),afterView=view(after,seat),beforeMon=beforeView.mon(m.id),afterMon=afterView.mon(m.id);
 beforeMon.stack.push({key:next,id:'hypothetical-next-stage'});afterMon.stack.push({key:next,id:'hypothetical-next-stage'});
 return {cardKey:next,inHand:g.p(seat).hand.some(c=>c.key===next),costs:CARDS[next].attacks.flatMap((a,index)=>{
  const b=attackEnergyCosts(beforeView,beforeMon,a),n=attackEnergyCosts(afterView,afterMon,a);return Array.from({length:Math.max(b.length,n.length)},(_,i)=>[index,b[i]?.cost??null,b[i]?.missing.join('')??null,n[i]?.cost??null,n[i]?.missing.join('')??null]);
 })};
}

export function attachmentFacts(g,seat,card,{targetIds=null}={}){
 if(g.s.phase!=='play'||g.s.current!==seat||!['energy','tool'].includes(def(card).kind)||!g.p(seat).hand.some(c=>c.id===card.id)||!allowed(g,{type:'play',id:card.id}))return null;
 const p=g.p(seat),kind=def(card).kind,targets=inPlay(p).filter(m=>(kind!=='tool'||!m.tool)&&(!targetIds||targetIds.includes(m.id))),known=new Set([...Object.keys(p.deckList||{}),...p.hand.map(c=>c.key)]);
 const options=targets.map(m=>{
  const after=view(g,seat),next=after.mon(m.id);after.p().hand=after.p().hand.filter(c=>c.id!==card.id);
  if(kind==='energy'){next.energies.push(card);after.p().flags.energy=true;if(card.key==='jet'&&after.p().active!==next)after.switchTo(after.p(),next.id);}else next.tool=card;
  const beforeView=view(g,seat),beforeMon=beforeView.mon(m.id),indexes=new Map(moves(beforeView,beforeMon).map(x=>[x.index,x.a]));for(const {index,a}of moves(after,next))if(!indexes.has(index))indexes.set(index,a);
  const attacks=[...indexes].flatMap(([index,a])=>{
   const b=index===99&&!beforeView.toolAttack(beforeMon)?null:moveState(beforeView,beforeMon,index,a),n=moveState(after,next,index,a);
   return Array.from({length:Math.max(b?.costs.length||0,n.costs.length)},(_,i)=>[index,b?.costs[i]?.cost??null,b?.costs[i]?.missing.join('')??null,n.costs[i]?.cost??null,n.costs[i]?.missing.join('')??null,b?.usable??false,n.usable,b?.base??null,n.base]);
  });
  const retreatCost=[beforeView.retreatCost(beforeMon),after.retreatCost(next)],requiredEnergy=top(m).ability?.effect==='adrena'?'D':null;
  const evolutions=[...known].filter(key=>{const c=CARDS[key];return c?.kind==='pokemon'&&c.stage>0&&(c.from===top(m).name||g.abilityEffect(m)==='rainbowDNA'&&c.ex&&c.from==='伊布');});
  return {targetId:m.id,position:[p.active===m?'active':'bench',after.p().active===next?'active':'bench'],energyPool:[beforeView.energyPool(beforeMon),after.energyPool(next)],remainingHP:[Math.max(0,beforeView.maxHP(beforeMon)-m.damage),Math.max(0,after.maxHP(next)-next.damage)],
   attacks,retreat:{cost:retreatCost,energySatisfied:[beforeView.energyOK(beforeMon,'C'.repeat(retreatCost[0])),after.energyOK(next,'C'.repeat(retreatCost[1]))],canUseNow:[p.active===m&&allowed(beforeView,{type:'retreat'}),after.p().active===next&&allowed(after,{type:'retreat'})]},
   ...(requiredEnergy?{ability:{name:top(m).ability.name,requiredEnergy,energyConditionSatisfied:[beforeView.provides(beforeMon,requiredEnergy),after.provides(next,requiredEnergy)],canUseNow:[allowed(beforeView,{type:'ability',id:m.id}),allowed(after,{type:'ability',id:m.id})]}}:{}),
   ...(evolutions.length?{nextStageEnergyCosts:evolutions.map(key=>evolutionCosts(g,after,seat,m,key))}:{})};
 });
 return {scope:'二元数组均为[附着前,附着后]；仅比较本次附着，不假定抽牌、进化或额外换位。备战不能直接攻击，撤退还受次数和状态限制。基础伤害为当前资源上限，未计算弱点等修正，不替你选择资源数量。下一阶只比较已知牌表中的费用，不保证取得或能进化。',
  cardKey:card.key,manualEnergyUses:kind==='energy'?1:0,handBasicEnergy:[p.hand.filter(c=>def(c).basic).length,p.hand.filter(c=>def(c).basic&&c.id!==card.id).length],
  attackColumns:['index','costBefore','missingBefore','costAfter','missingAfter','canAttackBefore','canAttackAfter','baseDamageBefore','baseDamageAfter'],nextStageColumns:['index','costBefore','missingBefore','costAfter','missingAfter'],options};
}

export function attachmentTargetFacts(g,seat,spec,context){
 const card=context?.cardId&&g.p(seat).hand.find(c=>c.id===context.cardId),ids=spec.options.filter(o=>o.mon).map(o=>o.mon.id);
 return card&&ids.length&&context.action?.type==='play'?attachmentFacts(g,seat,card,{targetIds:ids}):null;
}
