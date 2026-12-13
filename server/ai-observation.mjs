import {CARDS} from '../dist/data.js';
import {def,top,inPlay} from '../dist/engine.js';
import {costText} from './ai-tactics.mjs';
import {survivalFacts,acquiredCardUseFacts} from './ai-facts.mjs';
import {attackEnergyCosts} from './ai-energy-costs.mjs';
import {evolutionTargetFacts} from './ai-evolution.mjs';
import {attachmentTargetFacts} from './ai-attachments.mjs';
import {opponentNextTurnFacts,compactOpponentThreats} from './ai-opponent-threats.mjs';

const cardInfo=c=>c?.hidden?{hidden:true}:c?.key?{key:c.key,name:def(c).name,kind:def(c).kind,...(def(c).kind==='energy'?{energyType:def(c).energy,basic:!!def(c).basic}:{})}:null;
const tally=cards=>cards.reduce((counts,c)=>(counts[c.key]=(counts[c.key]||0)+1,counts),{});
const counts=cards=>Object.entries(tally(cards)).sort(([a],[b])=>a.localeCompare(b)).map(([key,count])=>({key,name:CARDS[key].name,count}));
const cardSummary=key=>{const c=CARDS[key];return {name:c.name,kind:c.kind,stage:c.stage,from:c.from,...(c.kind==='energy'?{energyType:c.energy,basic:!!c.basic}:{})};};
export const ownDeckInfo=deck=>({name:deck.name,cards:Object.entries(deck.list||{}).sort(([a],[b])=>a.localeCompare(b)).map(([key,count])=>({key,count,...cardSummary(key)}))});

export function phaseRules(phase,g,seat,choice=false){
 const turnRules=['双方轮流进行回合，回合开始自动抽1张牌；先攻玩家的第一个回合不能攻击或使用支援者。','通常每回合手动附能1次、使用支援者1张、撤退1次；卡面效果可能提供额外操作，以合法候选为准。','通常自己的首回合、宝可梦刚登场的回合及本回合已进化后不能再进化；卡面例外由引擎校验。','攻击通常结束本回合；连续攻击等卡面效果按后续合法步骤结算。拿完奖赏、对手没有可继续战斗的宝可梦或对手回合开始无法抽牌等情况可获胜。'];
 if(phase==='initiative')return ['现在只选择先攻或后攻，尚未抽取起手牌，不能假定自己会抽到哪些卡。',turnRules[0]];
 if(phase==='setup')return ['当前是开局准备阶段，尚未进入第一个回合，不能附能、进化、使用训练家、主动特性或招式。',`第一只摆放的基础宝可梦进入战斗场，之后摆放的进入备战区；当前备战上限为${g.benchLimit(g.p(seat))}只。`,'战斗场需要1只基础宝可梦，备战区可以为空，不要求摆完手上所有基础宝可梦。','setupReturn仅把已摆放的宝可梦放回手牌，用于重新安排开局；摆放和收回不会抽牌、触发登场特性或推进回合。','ready表示确认自己的开局摆放，确认后不能再调整；双方独立准备，不必等待对方先操作，双方确认后才继续开局流程。',...(choice?['当前还有开局效果需要选择，先按当前choice的数量和可选操作作答。']:[])];
 return [...turnRules,...(choice?['当前正在结算一个效果，只能回答choice指定的目标、数量及允许的取消/返回；提交选择不等于整个出牌动作已完成。']:[])];
}

function monInfo(g,m){if(!m)return null;const setup=g.s.phase==='setup',maxHP=setup?top(m).hp:g.maxHP(m),retreat=setup?top(m).retreat:g.retreatCost(m),attacks=[...top(m).attacks.map((a,index)=>({index,attack:a})),...(g.toolAttack(m)?[{index:99,attack:g.toolAttack(m)}]:[])];return {
 id:m.id,card:cardInfo(m.stack.at(-1)),hp:Math.max(0,maxHP-m.damage),maxHP,damage:m.damage,
 energies:m.energies.map(c=>({...cardInfo(c),provides:g.energyProfile(m,c)})),energyPool:g.energyPool(m),tool:cardInfo(m.tool),status:m.status,poisoned:!!m.poisoned,burned:!!m.burned,
 retreat:{cost:retreat,energySatisfied:g.energyOK(m,'C'.repeat(retreat))},
 attacks:attacks.map(({index,attack})=>({index,name:attack.name,energyCosts:attackEnergyCosts(g,m,attack)})),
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
export function observation(r,seat,choice=null,actionContext=null){
 const g=r.game,s=g.s,p=g.p(seat),keys=new Set(),remember=c=>{if(c?.key&&!c.hidden)keys.add(c.key);},knownDeckTop=g.deckKnowledge.facts(seat);
 const players=s.players.map((p,i)=>{
  if(i===seat||s.phase!=='setup')inPlay(p).forEach(m=>{m.stack.forEach(remember);m.energies.forEach(remember);remember(m.tool);});if(i===seat)p.hand.forEach(remember);p.discard.forEach(remember);
  return {seat:i,name:i===seat?'自己':'对手',active:s.phase==='setup'&&i!==seat?null:monInfo(g,p.active),bench:s.phase==='setup'&&i!==seat?[]:p.bench.map(m=>monInfo(g,m)),hand:i===seat?p.hand.map(c=>({id:c.id,...cardInfo(c)})):undefined,handCount:p.hand.length,deckCount:p.deck.length,prizeCount:p.prizes.length,discard:counts(p.discard),turns:p.turns,flags:i===seat?p.flags:undefined};
 });
 remember(s.stadium?.card);knownDeckTop.cards.forEach(remember);choice?.options?.forEach(o=>{remember(o.card);o.mon?.stack?.forEach(remember);});choice?.view?.forEach(remember);
 const cardRules=Object.fromEntries([...keys].sort().map(key=>{const c=CARDS[key];return [key,{...cardSummary(key),type:c.type,hp:c.hp,retreat:c.retreat,ex:c.ex,tera:c.tera,text:c.text,ability:c.ability,attacks:c.attacks?.map(a=>({name:a.name,cost:a.cost,costText:costText(a.cost),printedDamage:a.damage,text:a.text,effect:a.effect}))}];}));
 const acquired=choice?.title.startsWith('派帕：选择最多1张'),evolution=choice?evolutionTargetFacts(g,seat,choice,actionContext?.action):null,attachment=choice?attachmentTargetFacts(g,seat,choice,actionContext):null,opponentNextTurn=opponentNextTurnFacts(g,seat);
 return {seat,phase:s.phase,turn:s.turn,current:s.current,first:s.first,setupDone:s.setupDone,phaseRules:phaseRules(s.phase,g,seat,!!choice),survival:survivalFacts(g,seat),ownDeck:ownDeckInfo({name:p.name,list:p.deckList}),knownResources:knownResources(g,seat),knownDeckTop,players,stadium:cardInfo(s.stadium?.card),
 recentLogs:s.logs.filter(l=>!/^\[AI(?:决策|调用)/.test(l.text)).slice(-12).map(l=>l.text),cardRules,...(opponentNextTurn?{opponentNextTurn}:{}),
 ...(choice?{choice:{title:choice.title,min:choice.min,max:choice.max,energyCost:choice.energyCost,backHelp:choice.backHelp,...(evolution?{evolutionComparison:evolution}:{}),...(attachment?{attachmentComparison:attachment}:{}),...(acquired?{useFactsScope:'选项的useFacts仅说明取得后从手牌使用的效果及按当前资源能否使用；本次选卡不会自动执行它，后续结算可能改变条件。'}:{}),options:choice.options.map(o=>({id:o.id,label:o.label,hint:o.hint,card:cardInfo(o.card),mon:o.mon?monInfo(g,o.mon):undefined,energyUnits:o.energyUnits,...(acquired&&o.card&&!o.card.hidden?{useFacts:acquiredCardUseFacts(g,seat,o.card)}:{})})),view:choice.view?.map(cardInfo)}}:{})};
}

// Setup has no attachments, damage or playable Trainer effects. Keep opening choices,
// the full deck counts and the printed roles of available basics, without turn data.
function compactSetupObservation(original){
 const input=structuredClone(original);
 const own=input.players.find(p=>p.seat===input.seat),available=new Set([...own.hand.map(c=>c.key),...[own.active,...own.bench].filter(Boolean).map(m=>m.card.key)]);
 const keys=new Set([...(input.ownDeck?.cards||[]).map(c=>c.key),...available]),cardRules={};
 for(const key of [...keys].sort()){
  const c=CARDS[key];cardRules[key]={...cardSummary(key),...(c.kind==='pokemon'&&c.stage===0&&available.has(key)?{type:c.type,hp:c.hp,retreat:c.retreat,ex:c.ex,tera:c.tera,ability:c.ability,attacks:c.attacks?.map(a=>({name:a.name,cost:a.cost,printedDamage:a.damage,text:a.text}))}:{})};
 }
 const mon=m=>m?{id:m.id,card:{key:m.card.key}}:null;
 // Stable deck/card facts precede changing zones to preserve the model's prefix cache.
 return {phase:input.phase,phaseRules:input.phaseRules,ownDeck:input.ownDeck?{name:input.ownDeck.name,cards:input.ownDeck.cards.map(({key,count})=>({key,count}))}:undefined,cardRules,
  seat:input.seat,turn:input.turn,first:input.first,setupDone:input.setupDone,decisionTask:input.decisionTask,
  players:input.players.map(p=>p.seat===input.seat?{seat:p.seat,name:p.name,active:mon(p.active),bench:p.bench.map(mon),hand:p.hand.map(c=>({id:c.id,key:c.key}))}:{seat:p.seat,name:'对手',active:null,bench:[]}),
  survival:input.survival,candidates:input.candidates,recentActions:input.recentActions?.map(e=>({step:e.step,action:e.action,description:e.description,source:e.source,outcome:e.outcome})),repetition:input.repetition,setupReview:input.setupReview,memory:input.memory};
}

// Equivalent card instances stay individually selectable, but their text is sent once.
export function compactObservation(observation){
 if(observation.phase==='setup'&&!observation.choice&&observation.players&&observation.candidates)return compactSetupObservation(observation);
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
 // Candidate effects already exist in the central card catalog; keep only references.
 for(const candidate of obs.candidates||[]){const rule=catalog[candidate.cardKey];if(rule&&(candidate.effect===rule.text||candidate.effect===rule.ability?.text))delete candidate.effect;if(rule&&candidate.directEffect){rule.directEffect=candidate.directEffect;delete candidate.directEffect;candidate.directEffectRef=candidate.cardKey;}}
 if(obs.choice){const groups=new Map();obs.choice.options=obs.choice.options.map(option=>{
  const {mon,...rest}=option;if(rest.useFacts&&option.card?.key){(catalog[option.card.key]??=cardSummary(option.card.key)).useFacts=rest.useFacts;delete rest.useFacts;rest.useFactsRef=option.card.key;}if(mon)return {...rest,card:undefined,monId:mon.id,...(rest.label===option.card?.name?{label:undefined}:{})};
  return {...rest,card:ref(rest.card),...(rest.label===option.card?.name?{label:undefined}:{})};
 });
 for(const o of obs.choice.options){const {id,...facts}=o,key=JSON.stringify(facts);if(!groups.has(key))groups.set(key,{...facts,ids:[]});groups.get(key).ids.push(id);}
 obs.choice.options=[...groups.values()].map(({ids,...facts})=>ids.length===1?{id:ids[0],...facts}:{ids,...facts});obs.choice.view=obs.choice.view?.map(ref);
 }
 obs.cardRules=catalog;return obs.phase==='play'&&obs.players?compactPlayObservation(obs):obs;
}

// Only the wire request is compressed. Engine observations and training archives
// retain their complete facts. No candidate, selectable ID or tactical option is cut.
function compactPlayObservation(obs){
 if(obs.opponentNextTurn)obs.opponentNextTurn=compactOpponentThreats(obs.opponentNextTurn);
 const detailed=new Set(),remember=c=>{if(c?.key)detailed.add(c.key);};
 for(const p of obs.players){p.hand?.forEach(remember);for(const m of [p.active,...p.bench].filter(Boolean)){remember(m.card);m.energies.forEach(remember);remember(m.tool);}}
 remember(obs.stadium);obs.knownDeckTop?.cards.forEach(remember);for(const o of obs.choice?.options||[])remember(o.card);obs.choice?.view?.forEach(remember);
 for(const c of obs.candidates||[])if(c.cardKey)detailed.add(c.cardKey);
 for(const [key,rule]of Object.entries(obs.cardRules)){
  // A discarded card or a previous evolution layer has no active effect. Its
  // identity and evolution role remain known; any later search choice includes
  // the full card face again before the model selects a retrieval target.
  if(!detailed.has(key)&&!rule.directEffect&&!rule.useFacts)obs.cardRules[key]=cardSummary(key);
 }
 for(const p of obs.players)for(const m of [p.active,...p.bench].filter(Boolean)){
  m.attacks=m.attacks.map(({index,energyCosts})=>({index,energyCosts}));
  for(const c of m.energies){const rule=obs.cardRules[c.key];if(rule?.basic&&c.provides?.count===1&&c.provides.type===rule.energyType)delete c.provides;}
  for(const key of ['tool','status','poisoned','burned','abilityUsed'])if(!m[key])delete m[key];
 }
 for(const rule of Object.values(obs.cardRules))for(const a of rule.attacks||[])delete a.costText;
 // Equal direct effects (e.g. different basic Energy types) are stated once.
 const effects=new Map();for(const [key,rule]of Object.entries(obs.cardRules))if(rule.directEffect){const text=JSON.stringify(rule.directEffect),first=effects.get(text);if(first){delete rule.directEffect;for(const c of obs.candidates||[])if(c.directEffectRef===key)c.directEffectRef=first;}else effects.set(text,key);}
 function compactFacts(value){
  if(!value||typeof value!=='object')return;
  for(const [key,child]of Object.entries(value)){
   if(key==='attachmentComparison'&&child){
    obs.attachmentFormat??={scope:child.scope,attackColumns:child.attackColumns,nextStageColumns:child.nextStageColumns};delete child.scope;delete child.attackColumns;delete child.nextStageColumns;
    if(!obs.choice){
     // The action step chooses an Energy/tool, not a target yet. Its current
     // state is already in players; send each possible target's resulting
     // capabilities once. The following target step retains the full pairs.
     obs.attachmentFormat={scope:'附着前场面查players，当前招式及已知下一阶费用查attachmentBefore（按targetId），各候选只列附着后的结果，不指定目标。下一步选目标时提供完整前后对比。',beforeAttackColumns:['index','canAttackBefore','baseDamageBefore'],beforeNextStageColumns:['index','costBefore','missingBefore'],attackColumns:['index','costAfter','missingAfter','canAttackAfter','baseDamageAfter'],nextStageColumns:['index','costAfter','missingAfter'],retreatColumns:['costAfter','energySatisfiedAfter','canUseAfter']};
     obs.attachmentBefore??={};
     for(const o of child.options){const before=obs.attachmentBefore[o.targetId]??={attacks:[]},seen=new Set(before.attacks.map(r=>r[0]));for(const r of o.attacks)if(!seen.has(r[0])){before.attacks.push([r[0],r[5],r[7]]);seen.add(r[0]);}if(o.nextStageEnergyCosts)before.nextStageEnergyCosts=o.nextStageEnergyCosts.map(e=>({...e,costs:e.costs.map(r=>[r[0],r[1],r[2]])}));}
     child.options=child.options.map(o=>({targetId:o.targetId,position:o.position[1],energyPool:o.energyPool[1].join(''),remainingHP:o.remainingHP[1],attacks:o.attacks.map(r=>[r[0],r[3],r[4],r[6],r[8]]),retreat:[o.retreat.cost[1],o.retreat.energySatisfied[1],o.retreat.canUseNow[1]],...(o.ability?{ability:{name:o.ability.name,requiredEnergy:o.ability.requiredEnergy,energyConditionSatisfied:o.ability.energyConditionSatisfied[1],canUseNow:o.ability.canUseNow[1]}}:{}),...(o.nextStageEnergyCosts?{nextStageEnergyCosts:o.nextStageEnergyCosts.map(e=>({...e,costs:e.costs.map(r=>[r[0],r[3],r[4]])}))}:{})}));
    }
    const groups=new Map();for(const option of child.options){const {targetId,...facts}=option,text=JSON.stringify(facts);if(!groups.has(text))groups.set(text,{...facts,targetIds:[]});groups.get(text).targetIds.push(targetId);}child.options=[...groups.values()].map(({targetIds,...facts})=>targetIds.length===1?{targetId:targetIds[0],...facts}:{targetIds,...facts});
   }
   if(key==='energyCosts')value[key]=child.map(({cost,missing})=>({cost,missing:Array.isArray(missing)?missing.join(''):missing}));
   else if(key==='damageByDiscardCount'&&Array.isArray(child))value[key]={columns:['discardCount','damage','hpAfter','knockOut'],rows:child.map(r=>[r.discardCount,r.damage,r.hpAfter,r.knockOut])};
   else compactFacts(child);
  }
 }
 compactFacts(obs);
 // These totals can be read exactly from hand/discard counts and field Energy.
 // Keep per-card located/unlocated counts and the full initial deck list.
 if(obs.knownResources){delete obs.knownResources.basicEnergy;delete obs.knownResources.unlocatedMeaning;}
 for(const e of obs.recentActions||[]){if(e.phase===obs.phase)delete e.phase;}
 // Put stable deck facts first, before changing zones, for prefix-cache reuse.
 const {phaseRules,ownDeck,cardRules,...state}=obs;
 return {phaseRules,ownDeck,cardRules,...state};
}
