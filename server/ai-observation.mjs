import {CARDS} from '../dist/data.js';
import {def,top,inPlay} from '../dist/engine.js';
import {costText} from './ai-tactics.mjs';

const cardInfo=c=>c?.hidden?{hidden:true}:c?.key?{key:c.key,name:def(c).name,kind:def(c).kind,...(def(c).kind==='energy'?{energyType:def(c).energy,basic:!!def(c).basic}:{})}:null;
const tally=cards=>cards.reduce((counts,c)=>(counts[c.key]=(counts[c.key]||0)+1,counts),{});
const counts=cards=>Object.entries(tally(cards)).sort(([a],[b])=>a.localeCompare(b)).map(([key,count])=>({key,name:CARDS[key].name,count}));
const cardSummary=key=>{const c=CARDS[key];return {name:c.name,kind:c.kind,stage:c.stage,from:c.from,...(c.kind==='energy'?{energyType:c.energy,basic:!!c.basic}:{})};};
export const ownDeckInfo=deck=>({name:deck.name,cards:Object.entries(deck.list||{}).sort(([a],[b])=>a.localeCompare(b)).map(([key,count])=>({key,count,...cardSummary(key)}))});

// Every possible printed/modified cost is reported; no attachment or attack is ranked.
function energyCosts(g,m,attack){return (g.s.phase==='setup'?[attack.cost]:g.attackCosts(m,attack)).map(cost=>{
 const pool=[...g.energyPool(m)],missing=[];
 for(const type of [...cost].filter(t=>t!=='C')){let i=pool.indexOf(type);if(i<0)i=pool.indexOf('*');if(i<0)missing.push(type);else pool.splice(i,1);}
 missing.push(...Array(Math.max(0,[...cost].filter(t=>t==='C').length-pool.length)).fill('C'));
 return {cost,costText:costText(cost),missing,energySatisfied:missing.length===0};
});}
function monInfo(g,m){if(!m)return null;const setup=g.s.phase==='setup',maxHP=setup?top(m).hp:g.maxHP(m),retreat=setup?top(m).retreat:g.retreatCost(m),attacks=[...top(m).attacks.map((a,index)=>({index,attack:a})),...(g.toolAttack(m)?[{index:99,attack:g.toolAttack(m)}]:[])];return {
 id:m.id,card:cardInfo(m.stack.at(-1)),hp:Math.max(0,maxHP-m.damage),maxHP,damage:m.damage,
 energies:m.energies.map(c=>({...cardInfo(c),provides:g.energyProfile(m,c)})),energyPool:g.energyPool(m),tool:cardInfo(m.tool),status:m.status,poisoned:!!m.poisoned,burned:!!m.burned,
 retreat:{cost:retreat,energySatisfied:g.energyOK(m,'C'.repeat(retreat))},
 attacks:attacks.map(({index,attack})=>({index,name:attack.name,energyCosts:energyCosts(g,m,attack)})),
 abilityEffect:setup?top(m).ability?.effect:g.abilityEffect(m),abilityUsed:m.used===g.s.turn,
};}
function knownResources(g,seat){
 const p=g.p(seat),field=inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])]),stadium=g.s.stadium?.owner===seat?[g.s.stadium.card]:[],hand=tally(p.hand),discard=tally(p.discard),onField=tally(field),atStadium=tally(stadium);
 const keys=new Set([...Object.keys(p.deckList||{}),...Object.keys(hand),...Object.keys(discard),...Object.keys(onField),...Object.keys(atStadium)]);
 const basic=cards=>counts(cards.filter(c=>def(c).kind==='energy'&&def(c).basic));
 return {cards:[...keys].sort().map(key=>{const initial=p.deckList?.[key]||0,known=(hand[key]||0)+(discard[key]||0)+(onField[key]||0)+(atStadium[key]||0);return {key,initial,hand:hand[key]||0,discard:discard[key]||0,inPlay:onField[key]||0,stadium:atStadium[key]||0,unlocated:Math.max(0,initial-known)};}),
 unlocatedMeaning:'由初始牌表减去当前已定位卡牌推算的数量；包含牌库、未公开奖赏及尚在结算中的未定位卡牌，不能据此断定具体区域或顺序。',
 basicEnergy:{hand:basic(p.hand),discard:basic(p.discard),attached:basic(inPlay(p).flatMap(m=>m.energies))}};
}

// Never inspect hidden card identities to build facts or resource estimates.
export function observation(r,seat,choice=null){
 const g=r.game,s=g.s,p=g.p(seat),keys=new Set(),remember=c=>{if(c?.key&&!c.hidden)keys.add(c.key);};
 const players=s.players.map((p,i)=>{
  if(i===seat||s.phase!=='setup')inPlay(p).forEach(m=>{m.stack.forEach(remember);m.energies.forEach(remember);remember(m.tool);});if(i===seat)p.hand.forEach(remember);p.discard.forEach(remember);
  return {seat:i,name:i===seat?'自己':'对手',active:s.phase==='setup'&&i!==seat?null:monInfo(g,p.active),bench:s.phase==='setup'&&i!==seat?[]:p.bench.map(m=>monInfo(g,m)),hand:i===seat?p.hand.map(c=>({id:c.id,...cardInfo(c)})):undefined,handCount:p.hand.length,deckCount:p.deck.length,prizeCount:p.prizes.length,discard:counts(p.discard),turns:p.turns,flags:i===seat?p.flags:undefined};
 });
 remember(s.stadium?.card);choice?.options?.forEach(o=>{remember(o.card);o.mon?.stack?.forEach(remember);});choice?.view?.forEach(remember);
 const cardRules=Object.fromEntries([...keys].sort().map(key=>{const c=CARDS[key];return [key,{...cardSummary(key),type:c.type,hp:c.hp,retreat:c.retreat,ex:c.ex,tera:c.tera,text:c.text,ability:c.ability,attacks:c.attacks?.map(a=>({name:a.name,cost:a.cost,costText:costText(a.cost),printedDamage:a.damage,text:a.text,effect:a.effect}))}];}));
 return {seat,phase:s.phase,turn:s.turn,current:s.current,first:s.first,setupDone:s.setupDone,ownDeck:ownDeckInfo({name:p.name,list:p.deckList}),knownResources:knownResources(g,seat),players,stadium:cardInfo(s.stadium?.card),
 recentLogs:s.logs.filter(l=>!/^\[AI(?:决策|调用)/.test(l.text)).slice(-12).map(l=>l.text),cardRules,
 ...(choice?{choice:{title:choice.title,min:choice.min,max:choice.max,energyCost:choice.energyCost,backHelp:choice.backHelp,options:choice.options.map(o=>({id:o.id,label:o.label,hint:o.hint,card:cardInfo(o.card),mon:o.mon?monInfo(g,o.mon):undefined,energyUnits:o.energyUnits})),view:choice.view?.map(cardInfo)}}:{})};
}

// Equivalent card instances stay individually selectable, but their text is sent once.
export function compactObservation(observation){
 const obs=structuredClone(observation),catalog=obs.cardRules||{};
 const ref=c=>{if(!c||c.hidden)return c;if(!catalog[c.key])catalog[c.key]={name:c.name,kind:c.kind,energyType:c.energyType,basic:c.basic};return Object.fromEntries(Object.entries(c).filter(([key])=>!['name','kind','energyType','basic'].includes(key)));};
 for(const p of obs.players||[]){p.hand=p.hand?.map(ref);p.discard=p.discard.map(({key,count})=>({key,count}));for(const m of [p.active,...p.bench].filter(Boolean)){m.card=ref(m.card);m.energies=m.energies.map(ref);m.tool=ref(m.tool);}}
 if(obs.ownDeck)obs.ownDeck.cards=obs.ownDeck.cards.map(({key,count,...info})=>{catalog[key]??=info;return {key,count};});
 if(obs.knownResources){
  // Initial counts already exist in ownDeck; absent resource fields mean zero.
  obs.knownResources.cards=obs.knownResources.cards.map(({initial,...row})=>Object.fromEntries(Object.entries(row).filter(([key,value])=>key==='key'||value!==0)));
  for(const zone of Object.keys(obs.knownResources.basicEnergy))obs.knownResources.basicEnergy[zone]=obs.knownResources.basicEnergy[zone].map(({key,count})=>({key,count}));
 }
 obs.stadium=ref(obs.stadium);
 if(obs.choice){const groups=new Map();obs.choice.options=obs.choice.options.map(option=>{
  const {mon,...rest}=option;if(mon)return {...rest,card:undefined,monId:mon.id,...(rest.label===option.card?.name?{label:undefined}:{})};
  return {...rest,card:ref(rest.card),...(rest.label===option.card?.name?{label:undefined}:{})};
 });
 for(const o of obs.choice.options){const {id,...facts}=o,key=JSON.stringify(facts);if(!groups.has(key))groups.set(key,{...facts,ids:[]});groups.get(key).ids.push(id);}
 obs.choice.options=[...groups.values()].map(({ids,...facts})=>ids.length===1?{id:ids[0],...facts}:{ids,...facts});obs.choice.view=obs.choice.view?.map(ref);
 }
 obs.cardRules=catalog;return obs;
}
