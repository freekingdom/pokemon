import {def,top,inPlay,energyPaymentValid} from '../dist/engine.js';
import {actionKey} from './rooms.mjs';
import {legalBattleActions} from '../dist/battle-records.js';
import {attackPlan,attackThreat,attachmentValue,bestAttachment,choiceEnergy,costText,returnTargetValue,recoveryValue,discardValue,activeEnergyUnlock} from './ai-tactics.mjs';

export {observation} from './ai-observation.mjs';

export function legalActions(r,seat,blocked=new Set()){
 const g=r.game;if(!g||r.busy||r.phase!=='battle'||g.s.phase==='finished')return [];
 if(g.s.phase!=='setup'&&g.s.current!==seat)return [];
 return legalBattleActions(g,seat).filter(a=>!blocked.has(actionKey(a)));
}

export function actionDescription(g,a,seat){
 const p=g.p(seat),m=inPlay(p).find(m=>m.id===a.id),c=p.hand.find(c=>c.id===a.id);
 if(a.type==='play')return `${g.s.phase==='setup'?'摆放':def(c).kind==='energy'?'附着':def(c).kind==='pokemon'&&def(c).stage?'进化':'使用'} ${def(c).name}`;
 if(a.type==='ability')return `${top(m).name}：使用特性${top(m).ability.name}`;
 if(a.type==='setupReturn')return `收回准备阶段的${top(m).name}`;
 if(a.type==='attack'){const attack=g.attackFor(a.index,a.copyIndex??null,a.nightId??null),preview=g.previewAttack(a.index,null,a.copyIndex??null,a.nightId??null);return `${top(m).name}：使用招式${attack?.name}（${preview.baseLabel}；费用${costText(g.attackCost(m,attack))}；实际资源和目标在后续步骤中选择）`;}
 return {ready:'准备完成',end:'结束回合',concede:'认输并结束对局',retreat:'撤退并交换战斗宝可梦',stadium:'使用场上竞技场的效果'}[a.type]||a.type;
}

function actionScore(g,a,seat){
 const p=g.p(seat),o=g.p(1-seat);
 if(g.s.phase==='setup'){if(a.type==='ready')return 0;const c=def(p.hand.find(c=>c.id===a.id));return 50+(c.hp||0)/20-(c.retreat||0);}
 if(a.type==='end')return 0;
 if(a.type==='attack'){
  const plan=attackPlan(g,seat,a);return plan.useful?(plan.ko?600:100)+Math.min(60,plan.damage/4)+(plan.score<0?plan.score:0):-10;
 }
 if(a.type==='retreat')return Math.max(0,...p.bench.map(m=>attackThreat(g,seat,m)))>attackThreat(g,seat,p.active)+40?175:-5;
 if(a.type==='ability'){const m=g.mon(a.id,seat),effect=g.abilityEffect(m);return ['cursedBlast','hyperBlower','subjugatingChains','transformStart'].includes(effect)?-5:effect==='adrena'?190:180;}
 if(a.type==='stadium')return 45;
 const c=def(p.hand.find(c=>c.id===a.id));
 if(c.kind==='energy'){const card=p.hand.find(c=>c.id===a.id),value=bestAttachment(g,seat,card);return activeEnergyUnlock(g,seat,card)?300+Math.min(50,value):value>0?70+value:-20;}
 if(c.kind==='pokemon')return c.stage?200:p.bench.length<3?85:20;
 if(c.kind==='tool')return 40;
 if(c.key==='turo')return Math.max(-80,...inPlay(p).map(m=>returnTargetValue(g,seat,m)));
 if(c.kind==='supporter')return c.key==='boss'?25:c.key==='research'&&p.hand.length>5?15:165;
 if(['superretrieval','energyRetrieval'].includes(c.key))return recoveryValue(g,seat,p.hand.find(c=>c.id===a.id));
 if(['superretrieval','energyRetrieval','vessel','energysearch'].includes(c.key)&&inPlay(p).some(m=>top(m).attacks.some(a=>a.effect==='makeRain')))return 170;
 if(c.kind==='stadium')return g.s.stadium?.card.key===c.key?-10:35;
 return ['pokemonCatcher','enhancedHammer','hammer','catcher','prime'].includes(c.key)?15:50;
}
export function rankActions(r,seat,actions){return actions.filter(a=>!['concede','setupReturn'].includes(a.type)).map((action,i)=>({id:`a${i}`,action,description:actionDescription(r.game,action,seat),score:actionScore(r.game,action,seat)})).sort((a,b)=>b.score-a.score);}

export function validAnswer(spec,ids){return Array.isArray(ids)&&ids.length>=spec.min&&ids.length<=spec.max&&new Set(ids).size===ids.length&&ids.every(id=>spec.options.some(o=>o.id===id))&&(spec.energyCost===undefined||energyPaymentValid(spec.options,ids,spec.energyCost));}

function optionScore(g,seat,spec,o,context){
 const c=o.card?.key?def(o.card):null,m=o.mon;
 if(/弃掉|弃置/.test(spec.title)&&c)return discardValue(g,seat,o.card);
 if(m){
  if(/弗图博士.*收回/.test(spec.title))return returnTargetValue(g,seat,m);
  if(/亢奋脑力.*从哪只/.test(spec.title))return Math.min(30,m.damage)+(g.maxHP(m)-m.damage<=30?20:0);
  const energy=choiceEnergy(g,seat,spec,context);if(energy&&g.owner(m)===seat)return attachmentValue(g,seat,m,energy);
  const owner=g.owner(m),hp=g.maxHP(m)-m.damage;
  if(owner!==seat)return 1000-Math.max(0,hp)+(top(m).ex?60:0);
  if(/新的战斗|换入|交换/.test(spec.title))return attackThreat(g,seat,m)+hp/20;
  const attacks=top(m).attacks,ready=attacks.some(a=>g.energyOK(m,g.attackCost(m,a)));
  return (ready?120:0)+hp/10+(top(m).ex?5:0);
 }
 if(/分配几个|伤害指示物/.test(spec.title)){const n=numericChoiceValue(o);if(n!==null)return n;}
 if(c){if(c.kind==='energy')return bestAttachment(g,seat,o.card)+20;return c.kind==='pokemon'&&c.stage?65:c.kind==='pokemon'?45:35;}
 return 0;
}

export function numericChoiceValue(option){
 if(option.card||option.mon)return null;
 if(Number.isFinite(option.value))return option.value;
 if(/^\d+$/.test(option.id))return Number(option.id);
 const match=option.label?.match(/^(\d+)\s*(?:个|张|$)/);return match?Number(match[1]):null;
}

export function fallbackAnswer(g,seat,spec,context){
 if(context?.action?.type==='attack'&&/淘金潮|极雷轰/.test(spec.title)){
  const plan=attackPlan(g,seat,context.action),ids=spec.options.filter(o=>plan.energyIds?.includes(o.card?.id)).map(o=>o.id);if(validAnswer(spec,ids))return ids;
 }
 if(spec.energyCost!==undefined){
  // Dynamic programming keeps payment valid for multi-unit special Energy as well.
  let states=new Map([['0:0',{total:0,ids:[]}]]);
  for(const o of spec.options){for(const state of [...states.values()]){if(state.ids.length>=spec.max)continue;const total=state.total+(o.energyUnits||0),ids=[...state.ids,o.id],key=`${total}:${ids.length}`;if(!states.has(key))states.set(key,{total,ids});}}
  const found=[...states.values()].filter(s=>validAnswer(spec,s.ids)).sort((a,b)=>a.total-b.total||a.ids.length-b.ids.length)[0];if(found)return found.ids;
  throw Error('没有合法的能量支付组合。');
 }
 const ranked=choiceScores(g,seat,spec,context);
 const energySearch=spec.options.length&&spec.options.every(o=>o.card?.key&&def(o.card).kind==='energy');
 const recovery=/^(?:超级能量回收|能量回收)：回收|^能量回收：选择/.test(spec.title);
 const n=Math.min(spec.max,Math.max(spec.min,spec.options.length?(recovery?spec.max:energySearch?Math.min(2,spec.max):1):0));const ids=ranked.slice(0,n).map(x=>x.o.id);if(!validAnswer(spec,ids))throw Error('没有合法的选择组合。');return ids;
}
export function choiceScores(g,seat,spec,context){return spec.options.map(o=>({o,score:optionScore(g,seat,spec,o,context)})).sort((a,b)=>b.score-a.score);}
