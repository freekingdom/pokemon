import {CARDS} from '../dist/data.js';
import {def,top,inPlay,energyPaymentValid} from '../dist/engine.js';
import {actionKey,actionCandidates} from './rooms.mjs';

const cardInfo=c=>c?.hidden?{hidden:true}:c?.key?{key:c.key,name:def(c).name,kind:def(c).kind}:null;
const monInfo=(g,m)=>m?{id:m.id,card:cardInfo(m.stack.at(-1)),hp:Math.max(0,g.maxHP(m)-m.damage),maxHP:g.maxHP(m),damage:m.damage,energies:m.energies.map(cardInfo),tool:cardInfo(m.tool),status:m.status,poisoned:!!m.poisoned,burned:!!m.burned}:null;
const counts=cards=>Object.entries(cards.reduce((a,c)=>(a[c.key]=(a[c.key]||0)+1,a),{})).map(([key,count])=>({name:CARDS[key].name,count}));

// Build the model's observation explicitly: never serialize the authoritative Game state.
export function observation(r,seat,choice=null){
 const g=r.game,s=g.s,keys=new Set();const remember=c=>{if(c?.key&&!c.hidden)keys.add(c.key);};
 const players=s.players.map((p,i)=>{
  if(i===seat||s.phase!=='setup')inPlay(p).forEach(m=>{m.stack.forEach(remember);m.energies.forEach(remember);remember(m.tool);});if(i===seat)p.hand.forEach(remember);
  return {seat:i,name:i===seat?'自己':'对手',active:monInfo(g,p.active),bench:s.phase==='setup'&&i!==seat?[]:p.bench.map(m=>monInfo(g,m)),hand:i===seat?p.hand.map(c=>({id:c.id,...cardInfo(c)})):undefined,handCount:p.hand.length,deckCount:p.deck.length,prizeCount:p.prizes.length,discard:counts(p.discard),turns:p.turns,flags:i===seat?p.flags:undefined};
 });
 if(s.phase==='setup')players[1-seat].active=null;
 remember(s.stadium?.card);choice?.options?.forEach(o=>{remember(o.card);o.mon?.stack?.forEach(remember);});choice?.view?.forEach(remember);
 const rules=Object.fromEntries([...keys].map(key=>{const c=CARDS[key];return [key,{name:c.name,kind:c.kind,type:c.type,hp:c.hp,stage:c.stage,from:c.from,retreat:c.retreat,text:c.text,ability:c.ability,attacks:c.attacks?.map(a=>({name:a.name,cost:a.cost,damage:a.damage,text:a.text,effect:a.effect}))}];}));
 return {seat,phase:s.phase,turn:s.turn,current:s.current,first:s.first,setupDone:s.setupDone,players,stadium:cardInfo(s.stadium?.card),recentLogs:s.logs.slice(-6).map(l=>l.text),cardRules:rules,...(choice?{choice:{title:choice.title,min:choice.min,max:choice.max,energyCost:choice.energyCost,options:choice.options.map(o=>({id:o.id,label:o.label,hint:o.hint,card:cardInfo(o.card),mon:o.mon?monInfo(g,o.mon):undefined,energyUnits:o.energyUnits})),view:choice.view?.map(cardInfo)}}:{})};
}

export function legalActions(r,seat,blocked=new Set()){
 const g=r.game;if(!g||r.busy||r.phase!=='battle'||g.s.phase==='finished')return [];
 if(g.s.phase!=='setup'&&g.s.current!==seat)return [];
 return actionCandidates(g,seat).filter(a=>!['setupReturn','concede'].includes(a.type)&&!blocked.has(actionKey(a))).filter(a=>{try{g.s.phase==='setup'?g.checkSetup(a,seat):g.check(a);return true;}catch{return false;}});
}

export function actionDescription(g,a,seat){
 const p=g.p(seat),m=inPlay(p).find(m=>m.id===a.id),c=p.hand.find(c=>c.id===a.id);
 if(a.type==='play')return `${g.s.phase==='setup'?'摆放':def(c).kind==='energy'?'附着':def(c).kind==='pokemon'&&def(c).stage?'进化':'使用'} ${def(c).name}`;
 if(a.type==='ability')return `${top(m).name}：使用特性${top(m).ability.name}`;
 if(a.type==='attack'){const attack=a.index===99?g.toolAttack(m):top(m).attacks[a.index];return `${top(m).name}：使用招式${attack?.name}（基础伤害${attack?.damage||0}，费用${attack?.cost||'无'}）`;}
 return {ready:'准备完成',end:'结束回合',retreat:'撤退并交换战斗宝可梦',stadium:'使用场上竞技场的效果'}[a.type]||a.type;
}

function actionScore(g,a,seat){
 const p=g.p(seat),o=g.p(1-seat);
 if(g.s.phase==='setup'){if(a.type==='ready')return 0;const c=def(p.hand.find(c=>c.id===a.id));return 50+(c.hp||0)/20-(c.retreat||0);}
 if(a.type==='end')return 0;
 if(a.type==='attack'){
  const attack=a.index===99?g.toolAttack(p.active):top(p.active).attacks[a.index];let damage=attack?.damage||0;
  try{damage=g.calculateDamage(p.active,o.active,damage).damage;}catch{}
  return damage>=g.maxHP(o.active)-o.active.damage?200:55+Math.min(15,damage/20);
 }
 if(a.type==='retreat')return p.bench.some(m=>top(m).attacks.some(at=>g.energyOK(m,g.attackCost(m,at))))&&!top(p.active).attacks.some(at=>g.energyOK(p.active,g.attackCost(p.active,at)))?75:-5;
 if(a.type==='ability'){const m=g.mon(a.id,seat),effect=g.abilityEffect(m);return ['cursedBlast','hyperBlower','subjugatingChains','transformStart'].includes(effect)?-5:effect==='adrena'?90:72;}
 if(a.type==='stadium')return 45;
 const c=def(p.hand.find(c=>c.id===a.id));
 if(c.kind==='energy')return 86;
 if(c.kind==='pokemon')return c.stage?88:p.bench.length<3?70:20;
 if(c.kind==='tool')return 40;
 if(c.kind==='supporter')return c.key==='boss'?25:c.key==='research'&&p.hand.length>5?15:62;
 if(c.kind==='stadium')return g.s.stadium?.card.key===c.key?-10:35;
 return ['pokemonCatcher','enhancedHammer','hammer','catcher','prime'].includes(c.key)?15:50;
}
export function rankActions(r,seat,actions){return actions.map((action,i)=>({id:`a${i}`,action,description:actionDescription(r.game,action,seat),score:actionScore(r.game,action,seat)})).sort((a,b)=>b.score-a.score);}

export function validAnswer(spec,ids){return Array.isArray(ids)&&ids.length>=spec.min&&ids.length<=spec.max&&new Set(ids).size===ids.length&&ids.every(id=>spec.options.some(o=>o.id===id))&&(spec.energyCost===undefined||energyPaymentValid(spec.options,ids,spec.energyCost));}

function optionScore(g,seat,spec,o){
 const c=o.card?.key?def(o.card):null,m=o.mon;
 if(/弃掉|弃置/.test(spec.title)&&c)return c.kind==='energy'?30:c.kind==='pokemon'&&c.stage===0?20:5;
 if(m){
  const owner=g.owner(m),hp=g.maxHP(m)-m.damage;
  if(owner!==seat)return 1000-Math.max(0,hp)+(top(m).ex?60:0);
  const attacks=top(m).attacks,ready=attacks.some(a=>g.energyOK(m,g.attackCost(m,a)));
  return (ready?120:0)+hp/10+(top(m).ex?5:0);
 }
 if(/分配几个|伤害指示物/.test(spec.title)&&/^\d+$/.test(o.id))return Number(o.id);
 if(c){const p=g.p(seat);if(c.kind==='energy')return inPlay(p).some(m=>top(m).attacks.some(a=>a.cost.includes(c.type)))?60:20;return c.kind==='pokemon'&&c.stage?65:c.kind==='pokemon'?45:35;}
 return 0;
}

export function fallbackAnswer(g,seat,spec){
 if(spec.energyCost!==undefined){
  // Dynamic programming keeps payment valid for multi-unit special Energy as well.
  let states=new Map([['0:0',{total:0,ids:[]}]]);
  for(const o of spec.options){for(const state of [...states.values()]){if(state.ids.length>=spec.max)continue;const total=state.total+(o.energyUnits||0),ids=[...state.ids,o.id],key=`${total}:${ids.length}`;if(!states.has(key))states.set(key,{total,ids});}}
  const found=[...states.values()].filter(s=>validAnswer(spec,s.ids)).sort((a,b)=>a.total-b.total||a.ids.length-b.ids.length)[0];if(found)return found.ids;
  throw Error('没有合法的能量支付组合。');
 }
 const ranked=spec.options.map(o=>({o,score:optionScore(g,seat,spec,o)})).sort((a,b)=>b.score-a.score);
 const n=Math.min(spec.max,Math.max(spec.min,spec.options.length?1:0));const ids=ranked.slice(0,n).map(x=>x.o.id);if(!validAnswer(spec,ids))throw Error('没有合法的选择组合。');return ids;
}
