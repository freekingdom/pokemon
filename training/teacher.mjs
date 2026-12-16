// Universal rule-based PTCG teacher for offline BC demonstrations and training benchmarks.
// Sees only the exact same masked decision packet a learned policy receives, and lives
// strictly under training/ so server/ai-policy.mjs and rulesFingerprint stay untouched.
import {CARDS} from '../dist/data.js';
import {Game,def,top,inPlay} from '../dist/engine.js';
import {validAnswer,numericChoiceValue} from '../server/ai-policy.mjs';
import {
 attackPlan,attackThreat,attachmentValue,bestAttachment,choiceEnergy,
 energyGap,returnTargetValue,recoveryValue,activeEnergyUnlock,
} from '../server/ai-tactics.mjs';

const ACTIVE_ENGINE_ABILITIES=new Set([
 'quick','groove','coinBonus','flip','recon','trade','restart',
 'psychicEmbrace','tealDance','adrena','wonderkiss','freezing',
 'metalSignal','tandem','fanCall','attract',
]);
const ENGINE_ABILITIES=new Set([...ACTIVE_ENGINE_ABILITIES,'festival','fairyZone','skyline']);
const FREE_DRAW_NO_SHUFFLE_ABILITIES=new Set(['coinBonus','flip','recon','restart']);
const FREE_SEARCH_SHUFFLE_ABILITIES=new Set(['quick','groove','metalSignal','tandem','fanCall','attract']);
const DISCARD_OR_ACCEL_ABILITIES=new Set(['trade','tealDance','psychicEmbrace','adrena']);
const GUARDED_ABILITIES=new Set(['cursedBlast','hyperBlower','subjugatingChains','transformStart']);

const HAND_WIPE_SUPPORTERS=new Set(['research','lillie','iono','judge']);
const GUST_CARDS=new Set(['boss','catcher','prime','pokemonCatcher']);
const ENERGY_SEARCH_CARDS=new Set(['energypro','vessel','energysearch','crispin']);
const ENERGY_RECOVERY_CARDS=new Set(['superretrieval','energyRetrieval','rod','lana']);
const BENCH_BALL_CARDS=new Set(['poffin','nest']);
const SEARCH_ITEM_CARDS=new Set(['poffin','nest','pad','bug','ultra','technoRadar','secretbox','pokegear','stretcher','energypro','vessel','energysearch']);

function allowed(g,action){try{g.check(action);return true;}catch{return false;}}

function cardShufflesDeck(cardDef){
 return Boolean(cardDef?.text?.includes('重洗牌库')||cardDef?.ability?.text?.includes('重洗牌库'));
}

function isDamageBoostTool(cardDef){
 return cardDef?.kind==='tool'&&/造成的伤害「\+\d+」/.test(cardDef.text||'');
}

function isRetreatTool(cardDef){
 return cardDef?.kind==='tool'&&/【撤退】所需能量/.test(cardDef.text||'');
}

function isHpTool(cardDef){
 return cardDef?.kind==='tool'&&/最大HP「\+\d+」/.test(cardDef.text||'');
}

function damageBoostAmount(g,seat,cardDef,attacker){
 if(!cardDef?.text)return 0;
 const opp=g.p(1-seat).active;if(!opp)return 0;
 const match=cardDef.text.match(/造成的伤害「\+(\d+)」/);if(!match)return 0;
 const bonus=Number(match[1]);
 if(cardDef.text.includes('宝可梦【ex】')&&!top(opp).ex)return 0;
 if(cardDef.text.includes('除「拥有规则的宝可梦」外')&&attacker&&top(attacker).ex)return 0;
 if(cardDef.text.includes('比对手的剩余奖赏卡张数多')&&g.p(seat).prizes.length<=g.p(1-seat).prizes.length)return 0;
 if(cardDef.text.includes('「未来」宝可梦')&&attacker&&!top(attacker).future)return 0;
 return bonus;
}

function deckCardKeys(g,seat){
 const p=g.p(seat),keys=new Set(Object.keys(p.deckList||{}));
 for(const c of p.hand)keys.add(c.key);
 for(const c of p.discard)keys.add(c.key);
 for(const m of inPlay(p))for(const s of m.stack)keys.add(s.key);
 return keys;
}

function buildEvolutionIndex(keys){
 const byFrom=new Map(),stage2ByBasic=new Map();
 for(const key of keys){
  const c=CARDS[key];if(!c||c.kind!=='pokemon'||!c.from)continue;
  if(!byFrom.has(c.from))byFrom.set(c.from,[]);
  byFrom.get(c.from).push(key);
 }
 for(const key of keys){
  const c=CARDS[key];if(!c||c.kind!=='pokemon'||c.stage!==0)continue;
  const s1s=byFrom.get(c.name)||[],s2s=[];
  for(const s1 of s1s)for(const s2 of byFrom.get(CARDS[s1].name)||[])s2s.push(s2);
  if(s2s.length)stage2ByBasic.set(c.name,s2s);
 }
 return {byFrom,stage2ByBasic};
}

function lineDescendants(cardDef,evoIndex){
 const out=[];if(!cardDef||cardDef.kind!=='pokemon')return out;
 const q=[cardDef.name],seen=new Set([cardDef.name]);
 while(q.length){
  const name=q.shift();
  for(const k of evoIndex.byFrom.get(name)||[]){
   const d=CARDS[k];if(!d||seen.has(d.name))continue;
   seen.add(d.name);out.push(d);q.push(d.name);
  }
 }
 return out;
}

function deckPrimaryEnergyTypes(g,seat){
 const types=new Set();
 for(const key of deckCardKeys(g,seat)){
  const c=CARDS[key];
  if(!c||c.kind!=='pokemon')continue;
  const isMain=c.stage>0||(c.attacks||[]).some(a=>(a.damage||0)>=100||['makeRain','bellowingThunder','wave','friend','phantom','myriadLeaf'].includes(a.effect));
  if(!isMain)continue;
  for(const a of c.attacks||[]){
   for(const sym of [...(a.cost||'')]){
    if(sym&&sym!=='C')types.add(sym);
   }
  }
 }
 return types;
}

function activeUnlocksBenchEngine(g,seat,benchMon){
 const p=g.p(seat);
 if(!benchMon||!p.active||p.active.id===benchMon.id)return false;
 if(top(p.active).ability?.effect==='festival')return false;
 if(top(benchMon).ability?.effect!=='festival')return false;
 return p.bench.some(x=>x.id!==benchMon.id&&top(x).ability?.effect==='groove'&&x.used!==g.s.turn);
}

function drawSpecForAction(g,seat,a){
 const p=g.p(seat);
 if(a.type==='ability'){
  const m=g.mon(a.id,seat),eff=g.abilityEffect(m);
  if(eff==='coinBonus')return {draw:m.id===p.active?.id?2:1,returnsHand:false};
  if(eff==='flip')return {draw:3,returnsHand:false};
  if(eff==='trade')return {draw:2,returnsHand:false};
  if(eff==='tealDance'||eff==='recon')return {draw:1,returnsHand:false};
  if(eff==='restart')return {draw:Math.max(0,3-p.hand.length),returnsHand:false};
  if(eff==='squawk')return {draw:6,returnsHand:false};
  return {draw:0,returnsHand:false};
 }
 if(a.type==='play'){
  const card=p.hand.find(c=>c.id===a.id);
  if(!card)return {draw:0,returnsHand:false};
  if(card.key==='research')return {draw:7,returnsHand:false};
  if(card.key==='sada')return {draw:3,returnsHand:false};
  if(card.key==='lillie')return {draw:p.prizes.length===6?8:6,returnsHand:true};
  if(card.key==='iono')return {draw:p.prizes.length,returnsHand:true};
  if(card.key==='judge')return {draw:4,returnsHand:true};
  if(card.key==='stamp')return {draw:5,returnsHand:true};
 }
 return {draw:0,returnsHand:false};
}

function deckAfterDraw(g,seat,drawSpec){
 const p=g.p(seat);
 const poolLen=drawSpec.returnsHand?p.deck.length+Math.max(0,p.hand.length-1):p.deck.length;
 return Math.max(0,poolLen-drawSpec.draw);
}

function knownTopCards(knownDeckTop){
 if(Array.isArray(knownDeckTop))return knownDeckTop.filter(c=>c?.key);
 if(knownDeckTop&&Array.isArray(knownDeckTop.cards))return knownDeckTop.cards.filter(c=>c?.key);
 return [];
}

function knownDrawKeys(g,seat,drawCount,knownDeckTop){
 const p=g.p(seat),take=Math.min(drawCount,p.deck.length);
 if(take<=0)return [];
 const top=knownTopCards(knownDeckTop);
 if(top.length){
  // Use known top-of-deck entries ordered by position (1-based) when available.
  const ordered=[...top].sort((a,b)=>(a.position??0)-(b.position??0));
  const picked=ordered.slice(0,take).map(c=>c.key);
  if(picked.length)return picked;
 }
 // Pure public/own-deckList deduction (no hidden peeking): if all unaccounted cards in deck+prizes
 // belong to one single key, the drawn cards are mathematically guaranteed to be that key.
 if(p.deckList&&Object.keys(p.deckList).length){
  const seen={};
  const countCard=k=>{if(k)seen[k]=(seen[k]||0)+1;};
  for(const c of p.hand)countCard(c.key);
  for(const c of p.discard)countCard(c.key);
  for(const m of inPlay(p)){
   for(const s of m.stack)countCard(s.key);
   for(const e of m.energies)countCard(e.key);
   if(m.tool)countCard(m.tool.key);
  }
  const remKeys=[];
  for(const [k,total] of Object.entries(p.deckList)){
   if(total-(seen[k]||0)>0)remKeys.push(k);
  }
  if(remKeys.length===1)return Array(take).fill(remKeys[0]);
 }
 return [];
}

function energyKeepCost(card){
 if(!card?.key)return 1;
 const c=def(card);
 if(!c)return 1;
 // Prefer keeping Basic Energy (needed for colored attacks, Bellowing Thunder, and recovery) over spent Colorless Special Energy like Jet.
 if(c.basic)return 2;
 if(card.key==='mist')return 1;
 return 0;
}

// Shared, input-order-invariant minimal energy payment planner used by BOTH retreat preview
// (simulateRetreat) and actual choice submission (teacherAnswer) so preview and execution always match.
export function planEnergyPayment(items,cost,{min=0,max=Infinity}={}){
 if(cost<=0)return min===0?[]:null;
 const sorted=items
  .filter(it=>(it.units||0)>0)
  .map(it=>({
   id:it.id,
   units:it.units||0,
   keep:energyKeepCost(it.card),
   ckey:String(it.card?.key||''),
   cid:String(it.card?.id||it.id||''),
  }))
  .sort((a,b)=>a.keep-b.keep||a.ckey.localeCompare(b.ckey)||a.cid.localeCompare(b.cid));

 // DP keyed by (total, count, smallest) storing the best (lowest keepSum, canonical tie-break) subset.
 let states=new Map([['0:0:Infinity',{total:0,count:0,smallest:Infinity,keepSum:0,ids:[],sig:''}]]);
 for(const item of sorted){
  const nextStates=new Map(states);
  for(const st of states.values()){
   if(st.total>=cost||st.count>=max)continue;
   const total=st.total+item.units;
   const count=st.count+1;
   const smallest=Math.min(st.smallest,item.units);
   const keepSum=st.keepSum+item.keep;
   const sig=st.sig?`${st.sig}|${item.ckey}:${item.cid}`:`${item.ckey}:${item.cid}`;
   const key=`${total}:${count}:${smallest}`;
   const prev=nextStates.get(key);
   if(!prev||keepSum<prev.keepSum||(keepSum===prev.keepSum&&sig<prev.sig)){
    nextStates.set(key,{total,count,smallest,keepSum,ids:[...st.ids,item.id],sig});
   }
  }
  states=nextStates;
 }
 const valid=[...states.values()]
  .filter(st=>st.count>=min&&st.count<=max&&st.total>=cost&&(st.count===0||st.total-st.smallest<cost))
  .sort((a,b)=>a.total-b.total||a.count-b.count||a.keepSum-b.keepSum||a.sig.localeCompare(b.sig))[0];
 return valid?valid.ids:null;
}

function simulateRetreat(g,seat,benchId){
 const p=g.p(seat);if(!p.active||!allowed(g,{type:'retreat'}))return null;
 const cloned=structuredClone(g.s);cloned.logs=[];
 const sim=new Game(cloned),sp=sim.p(seat);
 const cost=sim.retreatCost(sp.active);
 if(cost>0){
  const items=sp.active.energies.map(card=>({id:card.id,card,units:sim.energyProfile(sp.active,card).count}));
  const dropIds=planEnergyPayment(items,cost);
  if(!dropIds)return null;
  const drop=new Set(dropIds);
  const kept=[];
  for(const card of sp.active.energies){
   if(drop.has(card.id))sp.discard.push(card);
   else kept.push(card);
  }
  sp.active.energies=kept;
 }
 sp.flags.retreated=true;
 sim.switchTo(sp,benchId);
 return sim;
}

function simulateFreeSwitch(g,seat,benchId){
 const cloned=structuredClone(g.s);cloned.logs=[];
 const sim=new Game(cloned);
 sim.switchTo(sim.p(seat),benchId);
 return sim;
}

function simulateWithBonusCards(g,seat,baseSim,cards){
 const cloned=structuredClone(baseSim.s);cloned.logs=[];
 const sim=new Game(cloned),sp=sim.p(seat);
 if(!sp.active)return activeAttackInfo(sim,seat);
 let tmpIdx=0;
 for(const card of cards){
  if(!card)continue;
  const c=def(card);
  // Ensure the card is present in sp.hand and passes real engine legality (e.g. Jellicent seaCurse tool lock, supporter limit)!
  let handCard=sp.hand.find(x=>x.id===card.id);
  let addedTemp=false;
  if(!handCard){
   handCard={...structuredClone(card),id:`hyp-bonus-${tmpIdx++}`};
   sp.hand.push(handCard);
   addedTemp=true;
  }
  if(!allowed(sim,{type:'play',id:handCard.id})){
   if(addedTemp)sp.hand=sp.hand.filter(x=>x.id!==handCard.id);
   continue;
  }
  sp.hand=sp.hand.filter(x=>x.id!==handCard.id);
  if(c.kind==='tool'){
   if(!sp.active.tool)sp.active.tool=handCard;
  }else if(card.key==='kieran'){
   sp.flags.bonus=30;sp.flags.supporter=true;sp.discard.push(handCard);
  }else if(card.key==='blackbelt'){
   sp.flags.bonus=40;sp.flags.supporter=true;sp.discard.push(handCard);
  }
 }
 return activeAttackInfo(sim,seat);
}

function projectedAttackInfo(g,seat){
 const p=g.p(seat);
 let best=activeAttackInfo(g,seat),attacker=p.active,projView=g;
 if(best.useful)return {...best,attacker,view:projView};
 // Preview attaching an energy card already in hand to active (supports search-before-attach lethal math!).
 if(p.active&&!p.flags.energy){
  const seenKeys=new Set();
  for(const card of p.hand){
   if(def(card).kind!=='energy'||seenKeys.has(card.key))continue;
   seenKeys.add(card.key);
   const hyp=hypotheticalWithEnergy(g,seat,p.active,card);
   const hAtk=activeAttackInfo(hyp,seat);
   if(hAtk.useful&&(hAtk.gameWinning&&!best.gameWinning||hAtk.ko&&!best.ko&&!best.gameWinning||hAtk.bestDamage>best.bestDamage)){
    best=hAtk;attacker=hyp.p(seat).active;projView=hyp;
   }
  }
 }
 // Preview legal retreat WITH actual retreat-energy payment deducted!
 if(!best.useful&&allowed(g,{type:'retreat'})){
  for(const b of p.bench){
   const sim=simulateRetreat(g,seat,b.id);
   if(!sim)continue;
   const bAtk=activeAttackInfo(sim,seat);
   if(bAtk.useful&&bAtk.bestDamage>best.bestDamage){best=bAtk;attacker=sim.p(seat).active;projView=sim;}
  }
 }
 return {...best,attacker,view:projView};
}

function hasHandEnergyScaler(g,seat,evoIndex){
 const p=g.p(seat);
 for(const m of inPlay(p)){
  if(top(m).attacks?.some(a=>a.effect==='makeRain'))return true;
  if(lineDescendants(top(m),evoIndex).some(d=>d.attacks?.some(a=>a.effect==='makeRain')))return true;
 }
 return false;
}

function hasFestivalInPlay(g,seat){
 return inPlay(g.p(seat)).some(m=>top(m).ability?.effect==='festival');
}

function monCanEvolveNow(g,seat,m){
 const turn=g.s.turn,p=g.p(seat);
 if(p.turns<=1&&top(m).ability?.effect!=='boostEvolution'&&top(m).ability?.effect!=='rainbowDNA')return false;
 if(m.born===turn&&top(m).ability?.effect!=='boostEvolution'&&top(m).ability?.effect!=='rainbowDNA')return false;
 if(m.evolved===turn)return false;
 return true;
}

function canEvolveCardIntoField(g,seat,cardDef){
 if(!cardDef||cardDef.kind!=='pokemon'||!cardDef.stage)return false;
 return inPlay(g.p(seat)).some(m=>{
  if(!monCanEvolveNow(g,seat,m))return false;
  if(top(m).name===cardDef.from)return true;
  if(g.abilityEffect(m)==='rainbowDNA'&&cardDef.ex&&cardDef.from==='伊布')return true;
  return false;
 });
}

function activeAttackInfo(g,seat){
 const p=g.p(seat),m=p.active;
 if(!m||!g.p(1-seat).active)return {bestDamage:0,ko:false,useful:false,gameWinning:false,action:null};
 const opp=g.p(1-seat).active,oppPrizes=top(opp).ex?2:1,festDouble=g.s.stadium?.card?.key==='grounds'&&top(m).ability?.effect==='festival';
 const oppRem=Math.max(0,g.maxHP(opp)-opp.damage);
 let best={bestDamage:0,ko:false,useful:false,gameWinning:false,action:null};
 for(const index of [...top(m).attacks.map((_,i)=>i),99]){
  const a={type:'attack',id:m.id,index};
  if(!allowed(g,a))continue;
  const plan=attackPlan(g,seat,a);
  if(!plan.useful)continue;
  const effectiveDamage=festDouble?plan.damage*2:plan.damage;
  const effectiveKo=plan.ko||(festDouble&&effectiveDamage>=oppRem&&oppRem>0);
  const gameWinning=effectiveKo&&p.prizes.length<=oppPrizes;
  if(gameWinning&&!best.gameWinning||effectiveKo&&!best.ko&&!best.gameWinning||effectiveDamage>best.bestDamage&&best.ko===effectiveKo&&best.gameWinning===gameWinning){
   best={bestDamage:effectiveDamage,ko:effectiveKo,useful:true,gameWinning,action:a,singleDamage:plan.damage,festDouble};
  }
 }
 return best;
}

function hypotheticalWithEnergy(g,seat,m,energy){
 const p=g.p(seat);
 const changed={...m,energies:[...m.energies,energy]};
 const active=p.active?.id===m.id?changed:p.active;
 const bench=p.bench.map(x=>x.id===m.id?changed:x);
 const hand=p.hand.filter(c=>c.id!==energy.id);
 const player={...p,active,bench,hand,flags:{...p.flags,energy:true}};
 return new Game({...g.s,current:seat,logs:[],players:g.s.players.map((x,i)=>i===seat?player:x)});
}

function bestEnergyGap(g,m){
 const attacks=top(m).attacks||[];
 if(!attacks.length)return 99;
 return Math.min(...attacks.map(a=>energyGap(g,m,a)));
}

export function canSwitchToBenchNow(g,seat,benchMon){
 const p=g.p(seat);if(!p.active||p.active.id===benchMon.id)return false;
 if(allowed(g,{type:'retreat'}))return true;
 if(!p.flags.retreated&&!p.active.tool){
  for(const card of p.hand){
   if(!isRetreatTool(def(card))||!allowed(g,{type:'play',id:card.id}))continue;
   const simState=structuredClone(g.s);
   simState.logs=[];
   const sim=new Game(simState);
   const sp=sim.p(seat);
   sp.hand=sp.hand.filter(c=>c.id!==card.id);
   sp.active.tool=card;
   if(allowed(sim,{type:'retreat'}))return true;
  }
 }
 if(p.hand.some(c=>c.key==='switch'&&allowed(g,{type:'play',id:c.id})))return true;
 if(!p.flags.supporter&&p.hand.some(c=>c.key==='kieran'&&allowed(g,{type:'play',id:c.id})))return true;
 return false;
}

// Principle 3: Accurate, universal energy attachment value (current + next-turn attack readiness).
function teacherAttachmentValue(g,seat,m,energy,evoIndex){
 const p=g.p(seat),base=attachmentValue(g,seat,m,energy);
 const after=hypotheticalWithEnergy(g,seat,m,energy),afterMon=after.mon(m.id,seat);
 const gapBefore=bestEnergyGap(g,m),gapAfter=bestEnergyGap(after,afterMon);
 const isActive=p.active?.id===m.id;
 const threatBefore=attackThreat(g,seat,m),threatAfter=attackThreat(after,seat,afterMon);
 const unlocksAttack=threatAfter>threatBefore+30&&gapAfter===0;
 const handScaler=hasHandEnergyScaler(g,seat,evoIndex);

 // Check if attaching unlocks an immediate attack on a bench mon we can switch into this turn.
 if(unlocksAttack&&isActive){
  // If active is a low-ceiling 1-prize basic and a switchable evolved/ex main attacker on bench
  // also unlocks an equally strong or stronger attack with this energy, prefer investing in the main attacker!
  const isBasicPivot=!top(m).ex&&top(m).stage===0;
  if(isBasicPivot){
   const betterBench=p.bench.some(b=>{
    if(!(top(b).stage>0||top(b).ex)||!canSwitchToBenchNow(g,seat,b))return false;
    const bAfter=hypotheticalWithEnergy(g,seat,b,energy),bMon=bAfter.mon(b.id,seat);
    return bestEnergyGap(bAfter,bMon)===0&&attackThreat(bAfter,seat,bMon)>=threatAfter;
   });
   if(betterBench)return 220+Math.min(40,threatAfter/8);
  }
  return 260+Math.min(80,threatAfter/6);
 }
 if(unlocksAttack&&!isActive){
  const canSwitch=canSwitchToBenchNow(g,seat,m);
  return (canSwitch?230:185)+Math.min(60,threatAfter/8);
 }

 // Check if m can evolve from hand right now and this energy unlocks that evolution's attack!
 const handEvo=p.hand.find(c=>def(c).kind==='pokemon'&&def(c).from===top(m).name&&monCanEvolveNow(g,seat,m));
 if(handEvo&&base>0){
  const evoBase=attachmentValue(g,seat,m,energy);
  if(evoBase>=90)return 180+Math.min(50,evoBase/3);
 }

 // Retreat unlock when active cannot attack well and a bench mon is ready to attack!
 if(isActive&&!p.flags.retreated&&!allowed(g,{type:'retreat'})&&allowed(after,{type:'retreat'})){
  const bestBench=Math.max(0,...p.bench.map(x=>attackThreat(g,seat,x)));
  if(bestBench>threatBefore+40)return 175;
 }

 // Ability unlock (e.g. Munkidori Adrena-Brain with Dark energy).
 if(g.abilityEffect(m)==='adrena'&&def(energy).energy==='D'&&!g.provides(m,'D')){
  return inPlay(p).some(x=>x.damage>0)?165:125;
 }

 // Jet Energy switches bench attacker directly into active!
 if(energy.key==='jet'&&!isActive){
  const jetState=structuredClone(after.s);
  jetState.logs=[];
  const jetView=new Game(jetState);
  jetView.switchTo(jetView.p(seat),m.id);
  const jetThreat=attackThreat(jetView,seat,jetView.p(seat).active);
  if(jetThreat>threatBefore+30||activeUnlocksBenchEngine(g,seat,m))return 240+Math.min(60,jetThreat/8);
 }

 // Do NOT pile pointless extra energy onto a 1-prize basic pivot that already satisfies its retreat cost
 // and gains zero attack-gap progress from this energy!
 if(!top(m).ex&&top(m).stage===0&&gapAfter>=gapBefore&&g.energyOK(m,'C'.repeat(g.retreatCost(m)))){
  return -45;
 }

 // If this energy does NOT reduce the energy gap on m's real attacks (or still leaves gap >= 2),
 // strongly discourage wasting the once-per-turn attachment (especially in hand-energy-scaler decks!).
 if(gapAfter>=gapBefore&&base<25)return -30;
 if(gapAfter>=2){
  // Still 2+ energies away from attacking: avoid wasting hand-scaler ammo or early attach.
  return handScaler?-15:Math.max(15,Math.min(55,base*0.45));
 }
 // gapAfter === 1 (one energy away from attacking next turn): decent bench setup.
 // In hand-energy-scaler decks, do NOT burn basic energy ammo on a non-matching bench attack!
 if(gapAfter===1&&gapBefore>1){
  return handScaler&&!top(m).attacks.some(a=>a.effect==='makeRain')?-15:95+Math.min(40,base/4);
 }
 // In hand-energy-scaler decks, basic energy in hand is damage ammo; don't burn it on zero-threat bench moves.
 if(handScaler&&threatAfter===0)return -15;
 return Math.min(80,base*0.6);
}

// Principle 4a: Universal opponent target value (Boss / Catcher / Prime).
function opponentTargetValue(g,seat,m){
 if(!m)return -1000;
 const p=g.p(seat),opp=g.p(1-seat),c=top(m),hp=Math.max(0,g.maxHP(m)-m.damage);
 const prizeVal=c.ex?2:1;
 // Preview our attack with m actually switched into opponent's active so weakness, ex-bonuses,
 // and scalable attacks (e.g. Make It Rain) evaluate accurately against m instead of old active's HP cap!
 let targetView=g;
 if(opp.active?.id!==m.id){
  const cloned=structuredClone(g.s);
  cloned.logs=[];
  targetView=new Game(cloned);
  targetView.switchTo(targetView.p(1-seat),m.id);
 }
 const atk=activeAttackInfo(targetView,seat);
 const canKO=atk.useful&&atk.ko;
 const winsGame=canKO&&p.prizes.length<=prizeVal;
 if(winsGame)return 5000+prizeVal*100;

 let score=0;
 if(canKO)score+=600*prizeVal;
 else if(prizeVal>=2)score+=140;

 // Engine / utility ability value (universal across all decks).
 const ab=c.ability?.effect;
 if(ab&&ACTIVE_ENGINE_ABILITIES.has(ab)){
  score+=canKO?400:250;
 }else if(ab&&ENGINE_ABILITIES.has(ab)){
  score+=canKO?260:160;
 }
 // Energy investment & opponent threat.
 const oppThreat=attackThreat(g,1-seat,m);
 if(oppThreat>0)score+=140+Math.min(120,oppThreat/5);
 score+=Math.min(3,m.energies.length)*75;

 // Mild tie-break toward lower remaining HP so equal threats pick the easier KO.
 score+=Math.max(0,300-hp)/4;
 return score;
}

// Principle 4b: Universal own promotion / switch target value.
function promoteTargetValue(g,seat,m,evoIndex){
 const p=g.p(seat),opp=g.p(1-seat),c=top(m),hp=Math.max(0,g.maxHP(m)-m.damage);
 const isMyTurn=g.s.current===seat;
 const threat=attackThreat(g,seat,m);
 const oppPrizes=opp.prizes.length;
 const retreat=g.retreatCost(m);
 const isEx=Boolean(c.ex);

 // Check if m can unlock an attack via an energy already in hand.
 const unlockFromHand=!p.flags.energy&&p.hand.some(card=>def(card).kind==='energy'&&teacherAttachmentValue(g,seat,m,card,evoIndex)>=220);
 const effectiveThreat=threat>0?threat:unlockFromHand?260:0;

 // Immediate game-winning attacker on our turn always wins.
 const oppActive=opp.active,oppActivePrizes=oppActive&&top(oppActive).ex?2:1;
 if(isMyTurn&&effectiveThreat>=500&&p.prizes.length<=oppActivePrizes)return 4000+effectiveThreat;

 let score=effectiveThreat;
 // Endgame 2-prize protection: when opponent has <= 2 prizes left, strongly avoid pushing a 2-prize ex
 // that cannot immediately pressure/win!
 if(oppPrizes<=2&&isEx){
  if(!isMyTurn||effectiveThreat<200)score-=480;
  else score-=160;
 }
 // Prefer low-retreat pivots when promoting after opponent KO or when no mon can attack.
 if(!isMyTurn){
  score-=retreat*55;
  if(effectiveThreat===0&&!isEx)score+=140;
  // Don't sacrifice a key passive draw/search engine if a non-engine 1-prize wall exists.
  if(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect)&&effectiveThreat===0)score-=85;
 }else{
  score-=retreat*25;
  if(activeUnlocksBenchEngine(g,seat,m))score+=220;
 }
 score+=Math.min(140,hp/3);
 return score;
}

// Principle 5: Universal card valuation for ANY deck/discard search.
function searchCardValue(g,seat,card,evoIndex,pickedKeys=new Set()){
 const p=g.p(seat),opp=g.p(1-seat),c=def(card),key=card.key;
 if(!c)return 0;
 const handKeys=new Set(p.hand.map(x=>x.key));
 const boardNames=new Set(inPlay(p).map(m=>top(m).name));
 const atk=activeAttackInfo(g,seat);
 const oppActive=opp.active,oppRem=oppActive?Math.max(0,g.maxHP(oppActive)-oppActive.damage):0;

 // 1) Pokemon search valuation
 if(c.kind==='pokemon'){
  // Direct evolution for an in-play Pokemon right now!
  if(c.stage>0){
   const canEvoNow=canEvolveCardIntoField(g,seat,c);
   const hasPreInPlay=inPlay(p).some(m=>top(m).name===c.from);
   const alreadyInHand=handKeys.has(key)||pickedKeys.has(key);
   const isEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect));
   const isStrongAttacker=(c.attacks||[]).some(a=>(a.damage||0)>=100||['makeRain','festival','phantom','bellowingThunder','friend'].includes(a.effect));
   if(canEvoNow&&!alreadyInHand)return 240+(isEngine?60:0)+(isStrongAttacker?50:0);
   if(hasPreInPlay&&!alreadyInHand)return 170+(isEngine?40:0)+(isStrongAttacker?35:0);
   if(canEvoNow)return 110;
   return 40+(isEngine?20:0);
  }
  // Basic Pokemon valuation: evolution line importance + missing-line diversity!
  const desc=lineDescendants(c,evoIndex);
  const deckCount=(p.deckList?.[key]||0);
  const onBoardCount=inPlay(p).filter(m=>m.stack.some(s=>s.key===key)||top(m).key===key).length+(pickedKeys.has(key)?1:0);
  const lineHasEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect))||desc.some(d=>d.ability?.effect&&ENGINE_ABILITIES.has(d.ability.effect));
  const lineHasAttacker=desc.some(d=>(d.attacks||[]).some(a=>(a.damage||0)>=100||['makeRain','friend','phantom','bellowingThunder'].includes(a.effect)))||(c.attacks||[]).some(a=>(a.damage||0)>=120||['bellowingThunder'].includes(a.effect));

  let score=55;
  if(desc.length>0)score+=75; // Real evolution line in deck!
  if(lineHasEngine)score+=60;
  if(lineHasAttacker)score+=60;
  score+=Math.min(4,deckCount)*12;
  // Missing-line diversity bonus: if we have 0 of this core line on board yet, strongly prioritize it!
  if(onBoardCount===0&&(desc.length>0||lineHasAttacker))score+=65;
  else if(onBoardCount===1&&desc.length>0&&deckCount>=3)score+=30;
  else if(onBoardCount>=2)score-=45;
  // Don't bench fragile 2-prize support ex when bench is tight or opponent is near winning.
  if(c.ex&&desc.length===0&&!lineHasAttacker&&opp.prizes.length<=2)score-=110;
  return score;
 }

 // 2) Energy card valuation (prioritize main-attacker colored energy & avoid redundant picks!)
 if(c.kind==='energy'){
  const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
  const primaryTypes=deckPrimaryEnergyTypes(g,seat);
  const alreadyHasSameColor=p.hand.some(x=>def(x).kind==='energy'&&def(x).energy===c.energy)||[...pickedKeys].some(k=>CARDS[k]?.energy===c.energy);
  const primaryBonus=primaryTypes.has(c.energy)&&!alreadyHasSameColor?110:0;
  const attachVal=!p.flags.energy?Math.max(-20,...inPlay(p).map(m=>teacherAttachmentValue(g,seat,m,card,evoIndex))):0;
  if(!p.flags.energy&&attachVal>=180){
   // If we already hold this exact energy in hand (and aren't a hand-energy scaler), don't waste a deck search on a duplicate!
   if(alreadyHasSameColor&&!handScaler)return 75;
   return 210+Math.min(40,attachVal/6)+primaryBonus*0.3;
  }
  if(handScaler&&c.basic)return 140+primaryBonus;
  if(!p.flags.energy&&attachVal>=90)return 115+primaryBonus*0.5;
  if(primaryBonus>0)return 65+primaryBonus*0.6;
  // Already attached energy this turn and no hand-energy scaler -> low priority!
  return p.flags.energy?18:55;
 }

 // 3) Damage-boost cards (Supporters or Tools) evaluated via REAL engine preview (respects Jamming Tower,
 //    weakness, resistance, non-rulebox limits, and festival double-attack!).
 const proj=projectedAttackInfo(g,seat);
 const projView=proj.view||g;
 const projAttacker=proj.attacker||p.active;
 const isBoostCandidate=isDamageBoostTool(c)||card.key==='kieran'||card.key==='blackbelt';
 if(isBoostCandidate&&oppActive&&proj.useful&&!proj.ko&&projAttacker){
  const canPlayNow=c.kind==='tool'?!projAttacker.tool:!p.flags.supporter;
  if(!canPlayNow)return 35;
  // Find best complementary damage-boost card already in hand (e.g. Kieran in hand + Brave Bangle in deck).
  let handComp=null;
  if(c.kind==='tool'&&!p.flags.supporter){
   handComp=p.hand.find(x=>x.key==='blackbelt')||p.hand.find(x=>x.key==='kieran')||null;
  }else if(c.kind==='supporter'&&!projAttacker.tool){
   handComp=p.hand.find(x=>isDamageBoostTool(def(x)))||null;
  }
  const baseEval=handComp?simulateWithBonusCards(g,seat,projView,[handComp]):proj;
  const withEval=simulateWithBonusCards(g,seat,projView,handComp?[handComp,card]:[card]);
  const realGain=withEval.bestDamage-baseEval.bestDamage;
  if(realGain<=0&&!withEval.ko)return 25; // E.g. Jamming Tower disables tools or opponent is non-ex!
  if(!baseEval.ko&&withEval.ko){
   const oppPrizes=top(oppActive).ex?2:1;
   return p.prizes.length<=oppPrizes?520:290;
  }
  return (c.kind==='tool'?185:145)+Math.min(60,realGain);
 }

 // 4) Stadium valuation
 if(c.kind==='stadium'){
  const sameInPlay=g.s.stadium?.card?.key===key;
  if(sameInPlay)return 5;
  if(key==='grounds'&&hasFestivalInPlay(g,seat))return 255;
  if(g.s.stadium&&g.s.stadium.owner!==seat)return 135;
  return 75;
 }

 // 5) Rare Candy: ONLY valuable if we have (or can evolve) a real Stage-2 line!
 if(key==='candy'){
  const hasStage2InHand=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2&&inPlay(p).some(m=>monCanEvolveNow(g,seat,m)&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).includes(x.key)));
  if(hasStage2InHand)return 225;
  const hasAnyStage2LineInPlay=inPlay(p).some(m=>(evoIndex.stage2ByBasic.get(top(m).name)||[]).length>0);
  return hasAnyStage2LineInPlay?45:-30;
 }

 // 6) Multi-energy search / recovery items
 if(ENERGY_SEARCH_CARDS.has(key)){
  const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
  const handBasic=p.hand.filter(x=>def(x).basic).length;
  const activeGap=p.active?bestEnergyGap(g,p.active):0;
  if(key==='energypro')return 240;
  if(handScaler&&handBasic<=4)return 200;
  if(activeGap>0&&!p.flags.energy)return 190;
  return 110;
 }
 if(ENERGY_RECOVERY_CARDS.has(key)){
  const recVal=recoveryValue(g,seat,card);
  if(recVal>=200)return 205;
  if(recVal>0)return 135;
  return 10;
 }

 // 7) Bench setup / Pokemon search items
 if(BENCH_BALL_CARDS.has(key)){
  if(p.bench.length<3)return 185;
  if(p.bench.length<g.benchLimit(p))return 105;
  return 10;
 }
 if(SEARCH_ITEM_CARDS.has(key))return 145;

 // 8) Retreat Tools (Balloon, Rescue Board, Future Booster)
 if(isRetreatTool(c)){
  const activeStuck=p.active&&!p.active.tool&&g.retreatCost(p.active)>=1&&attackThreat(g,seat,p.active)===0;
  if(activeStuck)return 195;
  if(inPlay(p).some(m=>!m.tool&&g.retreatCost(m)>=2))return 125;
  return 75;
 }
 if(isHpTool(c))return 85;

 // 9) Gust Supporters / Items when winning or high value
 if(GUST_CARDS.has(key)){
  const canUse=c.kind!=='supporter'||!p.flags.supporter;
  const bestBench=Math.max(-1000,...opp.bench.map(m=>opponentTargetValue(g,seat,m)));
  const actVal=opponentTargetValue(g,seat,oppActive);
  if(canUse&&bestBench>=4000)return 480;
  if(canUse&&bestBench>actVal+220)return 195;
  return 70;
 }

 // 10) Draw Supporters
 if(c.kind==='supporter'){
  if(!p.flags.supporter&&p.hand.length<=4)return 185;
  if(!p.flags.supporter)return 125;
  return 55;
 }

 return 45;
}

// Principle 5b: Universal discard scoring (higher = MORE willing to discard).
function teacherDiscardValue(g,seat,card,evoIndex){
 const p=g.p(seat),c=def(card),key=card.key;
 const handCount=p.hand.filter(x=>x.key===key).length;
 const handScaler=hasHandEnergyScaler(g,seat,evoIndex);

 if(c.kind==='energy'){
  if(!p.flags.energy&&activeEnergyUnlock(g,seat,card))return -160;
  if(handScaler&&c.basic)return -115;
  const attachVal=!p.flags.energy?Math.max(0,...inPlay(p).map(m=>teacherAttachmentValue(g,seat,m,card,evoIndex))):0;
  if(attachVal>=160)return -90;
  return 10;
 }
 if(c.kind==='pokemon'){
  if(c.stage>0){
   const matchingPre=inPlay(p).filter(m=>top(m).name===c.from).length;
   if(matchingPre===0)return 65; // Unusable evolution right now
   if(handCount>matchingPre)return 75; // Extra duplicate copy beyond what's on board!
   return -55;
  }
  if(p.bench.length>=g.benchLimit(p))return 70;
  if(handCount>1)return 50;
  return 15;
 }
 if(key==='candy'){
  const hasStage2=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2);
  return hasStage2?-50:75;
 }
 if(c.kind==='supporter'){
  if(p.flags.supporter&&handCount>1)return 70;
  if(p.flags.supporter)return 40;
  if(handCount>1)return 55;
  return -20;
 }
 if(BENCH_BALL_CARDS.has(key)){
  if(p.bench.length>=g.benchLimit(p))return 80;
  if(p.bench.length<3&&handCount===1)return -65;
  return handCount>1?50:20;
 }
 if(isRetreatTool(c)){
  const activeStuck=p.active&&!p.active.tool&&g.retreatCost(p.active)>=1;
  return activeStuck&&handCount===1?-55:handCount>1?45:5;
 }
 if(ENERGY_SEARCH_CARDS.has(key))return -80;
 if(ENERGY_RECOVERY_CARDS.has(key))return p.discard.some(x=>def(x).basic)?-30:65;
 if(c.kind==='stadium'){
  if(g.s.stadium?.card?.key===key)return 75;
  return key==='grounds'&&hasFestivalInPlay(g,seat)?-70:25;
 }
 if(key==='picnic')return inPlay(p).some(m=>m.damage>=30)?10:65;
 return handCount>1?45:20;
}

// Universal Tool attachment target scoring.
function toolTargetValue(g,seat,m,toolCard){
 const p=g.p(seat),c=def(toolCard),mc=top(m),isActive=p.active?.id===m.id;
 if(isDamageBoostTool(c)){
  if(c.text?.includes('除「拥有规则的宝可梦」外')&&mc.ex)return -100;
  if(c.text?.includes('「未来」宝可梦')&&!mc.future)return -100;
  return attackThreat(g,seat,m)+(isActive?120:0)+(mc.attacks?.length?30:0);
 }
 if(isRetreatTool(c)){
  const cost=g.retreatCost(m);
  if(cost<=0)return -50;
  const activeWantsRetreat=isActive&&attackThreat(g,seat,m)===0;
  return (activeWantsRetreat?250:0)+cost*60+(isActive?40:0);
 }
 if(isHpTool(c)){
  if(c.text?.includes('【基础】宝可梦')&&mc.stage>0)return -100;
  return (isActive?120:40)+attackThreat(g,seat,m)/3;
 }
 // TM or other tools: prefer active mon that can use it.
 return (isActive?100:20)+attackThreat(g,seat,m)/4;
}

// =========================================================================
// Root action ranking (Principles 2, 3, 4, 6)
// =========================================================================
export function rankTeacherActions(g,seat,actions,{knownDeckTop=[]}={}){
 const p=g.p(seat),opp=g.p(1-seat);
 const keys=deckCardKeys(g,seat),evoIndex=buildEvolutionIndex(keys);
 const pool=actions.filter(a=>!['concede','setupReturn'].includes(a.type));

 if(g.s.phase==='setup'){
  return pool.map((action,i)=>{
   if(action.type==='ready')return {action,score:0,i};
   const card=p.hand.find(c=>c.id===action.id),c=def(card);
   if(!p.active){
    // Active choice in setup: prefer non-ex pivot / attacker with low retreat over fragile 2-prize support ex!
    const desc=lineDescendants(c,evoIndex);
    let score=120-(c.retreat||0)*25+(c.hp||0)/25;
    if(c.ex&&desc.length===0&&!(c.attacks||[]).some(a=>(a.damage||0)>=120))score-=40;
    return {action,score,i};
   }
   // Bench setup: play all useful basics!
   return {action,score:80+searchCardValue(g,seat,card,evoIndex)/4,i};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
 }

 const hasTopDeck=knownTopCards(knownDeckTop).length>0;
 const hasFreeNoShuffleDraw=pool.some(a=>a.type==='ability'&&FREE_DRAW_NO_SHUFFLE_ABILITIES.has(g.abilityEffect(g.mon(a.id,seat))));
 const hasFreeInfoAction=pool.some(a=>{
  if(a.type==='ability'){
   const eff=g.abilityEffect(g.mon(a.id,seat));
   return FREE_DRAW_NO_SHUFFLE_ABILITIES.has(eff)||FREE_SEARCH_SHUFFLE_ABILITIES.has(eff);
  }
  if(a.type==='play'){
   const card=p.hand.find(c=>c.id===a.id),c=def(card);
   if(c.kind==='pokemon'&&c.stage>0)return true;
   if(['poffin','nest','pad','bug','energypro','arven','stretcher','pokegear'].includes(card.key))return true;
  }
  return false;
 });
 const hasShuffleSearch=pool.some(a=>{
  if(a.type==='ability')return FREE_SEARCH_SHUFFLE_ABILITIES.has(g.abilityEffect(g.mon(a.id,seat)));
  if(a.type==='play'){
   const card=p.hand.find(c=>c.id===a.id),c=def(card);
   return c.kind==='item'&&cardShufflesDeck(c);
  }
  return false;
 });
 const atkInfo=activeAttackInfo(g,seat);
 const projInfo=projectedAttackInfo(g,seat);
 const canWinNow=atkInfo.gameWinning||(opp.bench.length>0&&!p.flags.supporter&&p.hand.some(x=>GUST_CARDS.has(x.key))&&Math.max(-1000,...opp.bench.map(m=>opponentTargetValue(g,seat,m)))>=4000);

 function drawUnlocksImmediateWin(a,ds){
  if(ds.returnsHand||ds.draw<=0)return false;
  const drawnKeys=knownDrawKeys(g,seat,ds.draw,knownDeckTop);
  if(!drawnKeys.length)return false;
  const cloned=structuredClone(g.s);cloned.logs=[];
  const sim=new Game(cloned),sp=sim.p(seat);
  // Apply actual discard / supporter / attach costs of the draw action BEFORE adding drawn cards!
  if(a.type==='play'){
   const card=sp.hand.find(c=>c.id===a.id);
   if(!card)return false;
   if(card.key==='research'){
    sp.discard.push(...sp.hand);
    sp.hand=[];
    sp.flags.supporter=true;
   }else if(card.key==='sada'){
    sp.hand=sp.hand.filter(c=>c.id!==card.id);
    sp.discard.push(card);
    sp.flags.supporter=true;
   }
  }else if(a.type==='ability'){
   const m=sim.mon(a.id,seat),eff=sim.abilityEffect(m);
   if(eff==='squawk'){
    sp.discard.push(...sp.hand);
    sp.hand=[];
    sp.flags.squawk=true;
   }else if(eff==='trade'){
    if(!sp.hand.length)return false;
    const drop=[...sp.hand].sort((x,y)=>teacherDiscardValue(sim,seat,y,evoIndex)-teacherDiscardValue(sim,seat,x,evoIndex))[0];
    sp.hand=sp.hand.filter(c=>c.id!==drop.id);
    sp.discard.push(drop);
   }else if(eff==='tealDance'){
    const grass=sp.hand.find(c=>def(c).basic&&def(c).energy==='G');
    if(!grass)return false;
    sp.hand=sp.hand.filter(c=>c.id!==grass.id);
    m.energies.push(grass);
   }
  }
  for(let i=0;i<drawnKeys.length;i++){
   sp.hand.push({key:drawnKeys[i],id:`hyp-draw-${i}`});
  }
  sp.deck=sp.deck.slice(Math.min(ds.draw,sp.deck.length));
  const simProj=projectedAttackInfo(sim,seat);
  if(simProj.gameWinning)return true;
  if(sim.p(1-seat).bench.length&&!sp.flags.supporter&&sp.hand.some(x=>GUST_CARDS.has(x.key))){
   if(Math.max(-1000,...sim.p(1-seat).bench.map(m=>opponentTargetValue(sim,seat,m)))>=4000)return true;
  }
  return false;
 }

 function applyDeckGuard(a,rawScore){
  const ds=drawSpecForAction(g,seat,a);
  if(ds.draw<=0)return rawScore;
  const afterLen=deckAfterDraw(g,seat,ds);
  // Universal Deck-out Protection: never draw ourselves to 0 deck unless we can win THIS turn
  // (either already winning or drawing known top-deck cards after paying discard costs unlocks a winning KO!).
  if(p.deck.length>0&&afterLen===0&&!canWinNow){
   if(drawUnlocksImmediateWin(a,ds))return rawScore;
   return -120;
  }
  // When deck is very thin (<= 5) and we already have a KO attack ready, conserve remaining cards!
  if(p.deck.length<=5&&afterLen<=2&&atkInfo.ko)return Math.min(rawScore,-20);
  return rawScore;
 }

 // Precompute paid-retreat vs zero-energy-loss free-switch threats (crucial for energy-discard decks like Raging Bolt!).
 const curActiveThreat=attackThreat(g,seat,p.active);
 const canLegalRetreat=allowed(g,{type:'retreat'});
 const freeRetreat=Boolean(p.active&&g.retreatCost(p.active)===0);
 let bestPaidRetreatThreat=0;
 if(canLegalRetreat){
  for(const b of p.bench){
   const sim=simulateRetreat(g,seat,b.id);
   if(sim)bestPaidRetreatThreat=Math.max(bestPaidRetreatThreat,attackThreat(sim,seat,sim.p(seat).active));
  }
 }
 let bestFreeSwitchThreat=0;
 for(const b of p.bench){
  const sim=simulateFreeSwitch(g,seat,b.id);
  bestFreeSwitchThreat=Math.max(bestFreeSwitchThreat,attackThreat(sim,seat,sim.p(seat).active));
 }
 const paidRetreatLosesValue=!freeRetreat&&bestFreeSwitchThreat>bestPaidRetreatThreat+40;
 const kieranAvailable=!p.flags.supporter&&p.hand.some(x=>x.key==='kieran'&&allowed(g,{type:'play',id:x.id}));
 const switchItemAvailable=p.hand.some(x=>x.key==='switch'&&allowed(g,{type:'play',id:x.id}));

 function scoreAction(a){
  if(a.type==='end')return 0;

  // 1) Attacks: Game-winning KO is #1 priority (950); normal attacks wait until setup/draw/attach finish (85..115).
  if(a.type==='attack'){
   const plan=attackPlan(g,seat,a);
   if(!plan.useful)return -10;
   const oppActive=opp.active,oppPrizes=oppActive&&top(oppActive).ex?2:1;
   const festDouble=g.s.stadium?.card?.key==='grounds'&&p.active&&top(p.active).ability?.effect==='festival';
   const oppRem=oppActive?Math.max(0,g.maxHP(oppActive)-oppActive.damage):0;
   const effectiveKo=plan.ko||(festDouble&&plan.damage*2>=oppRem&&oppRem>0);
   if(effectiveKo&&p.prizes.length<=oppPrizes)return 950+Math.min(40,plan.damage/10);
   return (effectiveKo?115:85)+Math.min(20,plan.damage/20)+(plan.score<0?plan.score:0);
  }

  // 2) Abilities (Principle 2 & 6 + Deck-out guard): Free draw/search strictly BEFORE manual energy attach!
  if(a.type==='ability'){
   const m=g.mon(a.id,seat),eff=g.abilityEffect(m);
   if(GUARDED_ABILITIES.has(eff))return -15;
   if(FREE_DRAW_NO_SHUFFLE_ABILITIES.has(eff)){
    // If deck top is stacked (e.g. after Cipher), draw IMMEDIATELY before anything shuffles!
    return applyDeckGuard(a,(hasTopDeck?420:255)+(eff==='flip'?5:eff==='coinBonus'?4:0));
   }
   if(FREE_SEARCH_SHUFFLE_ABILITIES.has(eff)){
    if(hasTopDeck&&hasFreeNoShuffleDraw)return 20; // Don't shuffle away stacked top cards!
    return 240;
   }
   if(DISCARD_OR_ACCEL_ABILITIES.has(eff)){
    if(eff==='adrena')return 245;
    if(eff==='psychicEmbrace'||eff==='tealDance')return applyDeckGuard(a,235);
    return applyDeckGuard(a,hasTopDeck?380:190);
   }
   return applyDeckGuard(a,200);
  }

  // 3) Retreat: prefer free/zero-loss retreat over Kieran, but let Switch/Kieran win when paid retreat sacrifices energy damage!
  if(a.type==='retreat'){
   const unlocksEngine=p.bench.some(m=>activeUnlocksBenchEngine(g,seat,m));
   if(freeRetreat&&unlocksEngine)return 250;
   if(bestPaidRetreatThreat>curActiveThreat+40){
    if(freeRetreat)return 195;
    if(paidRetreatLosesValue&&(switchItemAvailable||kieranAvailable))return 120;
    return 168;
   }
   if(unlocksEngine)return 175;
   // Also allow free (0-cost) retreat out of an endangered 2-prize ex that cannot attack when opp <= 2 prizes!
   if(freeRetreat&&curActiveThreat===0&&opp.prizes.length<=2&&top(p.active).ex&&p.bench.some(m=>!top(m).ex))return 140;
   return -15;
  }

  // 4) Stadium effect
  if(a.type==='stadium'){
   if(hasTopDeck&&hasFreeNoShuffleDraw&&cardShufflesDeck(g.s.stadium?.card))return 15;
   return 215;
  }

  // 5) Play card from hand
  const card=p.hand.find(c=>c.id===a.id),c=def(card);
  if(!c)return 10;

  // Avoid shuffling away known stacked top-deck cards while free non-shuffle draw is available!
  const shufflePenalty=hasTopDeck&&hasFreeNoShuffleDraw&&cardShufflesDeck(c)?-260:0;

  // Evolutions: high priority (unlocks abilities & attackers BEFORE energy attach!).
  if(c.kind==='pokemon'&&c.stage>0){
   const isEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect));
   return 265+(isEngine?15:0);
  }
  // Basic Pokemon to bench
  if(c.kind==='pokemon'){
   if(p.bench.length<3)return 225;
   const val=searchCardValue(g,seat,card,evoIndex);
   return val>60?150:val>0?40:-15;
  }

  // Energy attachment (Principles 2 & 3)
  if(c.kind==='energy'){
   const bestVal=Math.max(-50,...inPlay(p).map(m=>teacherAttachmentValue(g,seat,m,card,evoIndex)));
   if(bestVal<=0)return bestVal;
   // If free info/evolve actions are still available, wait for them first!
   if(bestVal>=220)return hasFreeInfoAction?195:210;
   if(bestVal>=160)return hasFreeInfoAction?170:190;
   if(hasFreeInfoAction)return 25;
   return Math.min(145,bestVal);
  }

  // Tools
  if(c.kind==='tool'){
   const bestTarget=Math.max(-100,...inPlay(p).filter(m=>!m.tool).map(m=>toolTargetValue(g,seat,m,card)));
   if(bestTarget<=0)return -20;
   // Retreat tool for stuck active should happen BEFORE retreat (155)!
   if(isRetreatTool(c)&&bestTarget>=200)return 190;
   // Damage boost tool that secures KO should happen BEFORE attack!
   const bonus=damageBoostAmount(g,seat,c,p.active);
   if(bonus>0&&opp.active&&atkInfo.useful&&!atkInfo.ko)return 185;
   return 135;
  }

  // Stadium card
  if(c.kind==='stadium'){
   if(g.s.stadium?.card?.key===card.key)return -20;
   if(card.key==='grounds'&&hasFestivalInPlay(g,seat))return 230;
   if(g.s.stadium&&g.s.stadium.owner!==seat)return 140;
   return 125;
  }

  // Rare Candy: only play when it actually evolves an in-play Basic into a Stage-2 in hand!
  if(card.key==='candy'){
   const validPair=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2&&inPlay(p).some(m=>monCanEvolveNow(g,seat,m)&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).includes(x.key)));
   return validPair?260:-40;
  }

  // Turo: only recover damaged/trapped Pokemon, NEVER burn energized healthy Pokemon!
  if(card.key==='turo'){
   const bestRet=Math.max(-120,...inPlay(p).map(m=>returnTargetValue(g,seat,m)));
   return bestRet>25?145:-40;
  }

  // Gust Supporters / Items (Principle 4a): only play when bench target is meaningfully better than active!
  if(GUST_CARDS.has(card.key)){
   if(!opp.bench.length)return -50;
   const curActiveVal=opponentTargetValue(g,seat,opp.active);
   const bestBenchVal=Math.max(-1000,...opp.bench.map(m=>opponentTargetValue(g,seat,m)));
   if(bestBenchVal>=4000)return 320; // Sets up immediate game-winning KO!
   if(bestBenchVal>curActiveVal+140)return 165;
   return -30;
  }

  // Cipher (Principle 6): run AFTER shuffling searches, BEFORE non-shuffle draws!
  if(card.key==='cipher'){
   if(hasTopDeck)return -20;
   return hasShuffleSearch?175:245;
  }

  // Switch item: zero-energy-loss switch that also preserves our Supporter slot!
  if(card.key==='switch'){
   if(bestFreeSwitchThreat>curActiveThreat+40||p.bench.some(m=>activeUnlocksBenchEngine(g,seat,m))){
    return paidRetreatLosesValue?270:195;
   }
   return -20;
  }

  // Damage-boosting Supporters (Kieran / Black Belt)
  if(card.key==='kieran'||card.key==='blackbelt'){
   const activeSimEval=atkInfo.useful?simulateWithBonusCards(g,seat,g,[card]):(projInfo.useful&&projInfo.attacker===p.active?simulateWithBonusCards(g,seat,projInfo.view||g,[card]):null);
   const activeBase=atkInfo.useful?atkInfo:projInfo;
   const realGain=activeSimEval?activeSimEval.bestDamage-activeBase.bestDamage:0;
   if(activeSimEval&&!activeBase.ko&&activeSimEval.ko&&realGain>0)return 185;
   // Only treat retreat as a Kieran-switch replacement when it is zero-loss (0-cost retreat, or paid retreat loses no threat)!
   const hasZeroLossSwitch=(canLegalRetreat&&(freeRetreat||!paidRetreatLosesValue))
    ||switchItemAvailable
    ||(!p.flags.energy&&p.hand.some(x=>x.key==='jet'&&p.bench.some(b=>teacherAttachmentValue(g,seat,b,x,evoIndex)>=240)));
   if(card.key==='kieran'&&!hasZeroLossSwitch&&(bestFreeSwitchThreat>curActiveThreat+40||p.bench.some(m=>activeUnlocksBenchEngine(g,seat,m)))){
    if(paidRetreatLosesValue&&bestFreeSwitchThreat>=500&&bestPaidRetreatThreat<500)return 260;
    return paidRetreatLosesValue?185:155;
   }
   if(realGain>0)return 130;
   return -25;
  }

  // Hand-wiping Supporters (Research / Lillie / Iono / Judge): play after free board setup & good attach!
  if(HAND_WIPE_SUPPORTERS.has(card.key)){
   if(hasTopDeck&&hasFreeNoShuffleDraw&&cardShufflesDeck(c))return 15;
   if(card.key==='research'&&p.hand.length>=6&&hasFreeInfoAction)return applyDeckGuard(a,90);
   return applyDeckGuard(a,160+(p.hand.length<=3?35:0));
  }

  // Search Supporters (Arven / Colress / Hilda / Cilan / Sada / Crispin)
  if(c.kind==='supporter'){
   return applyDeckGuard(a,220+shufflePenalty);
  }

  // Energy recovery items
  if(ENERGY_RECOVERY_CARDS.has(card.key)){
   const rv=recoveryValue(g,seat,card);
   if(rv>=200)return 225+shufflePenalty;
   return (rv>0?175:-30)+shufflePenalty;
  }

  // Energy search items (Energy Search Pro, Earthen Vessel, Energy Search)
  if(ENERGY_SEARCH_CARDS.has(card.key)){
   return (card.key==='energypro'?235:210)+shufflePenalty;
  }

  // Bench / Pokemon search items
  if(BENCH_BALL_CARDS.has(card.key)){
   return (p.bench.length<g.benchLimit(p)?230:-30)+shufflePenalty;
  }
  if(SEARCH_ITEM_CARDS.has(card.key)){
   return 215+shufflePenalty;
  }

  // Healing item (Picnic Basket): only if own Pokemon actually have damage worth healing.
  if(card.key==='picnic'){
   return inPlay(p).some(m=>m.damage>=30)?125:-20;
  }

  return applyDeckGuard(a,130+shufflePenalty);
 }

 return pool.map((action,i)=>({action,score:scoreAction(action),i}))
  .sort((a,b)=>b.score-a.score||a.i-b.i);
}

// =========================================================================
// Effect / choice resolution (Principles 1, 3, 4, 5)
// =========================================================================
export function teacherAnswer(g,seat,spec,context,{knownDeckTop=[]}={}){
 const p=g.p(seat),opp=g.p(1-seat);
 const keys=deckCardKeys(g,seat),evoIndex=buildEvolutionIndex(keys);

 // Exact energy-discard attack planner (Make It Rain / Bellowing Thunder).
 if(context?.action?.type==='attack'&&/淘金潮|极雷轰/.test(spec.title)){
  const plan=attackPlan(g,seat,context.action);
  const ids=spec.options.filter(o=>plan.energyIds?.includes(o.card?.id)).map(o=>o.id);
  if(validAnswer(spec,ids))return ids;
 }

 // Energy payment cost (retreat, etc.): shared order-invariant planner matching simulateRetreat!
 if(spec.energyCost!==undefined){
  const items=spec.options.map(o=>({id:o.id,card:o.card,units:o.energyUnits||0}));
  const ids=planEnergyPayment(items,spec.energyCost,{min:spec.min,max:spec.max});
  if(ids&&validAnswer(spec,ids))return ids;
  throw Error('没有合法的能量支付组合。');
 }

 // Principle 1: Mulligan bonus draw — ALWAYS take maximum extra cards!
 if(/重抽|额外抽牌数/.test(spec.title)){
  const best=[...spec.options].sort((a,b)=>(numericChoiceValue(b)??-1)-(numericChoiceValue(a)??-1))[0];
  if(best&&validAnswer(spec,[best.id]))return [best.id];
 }

 // Modal choice for Kieran (乌栗): switch vs +30 damage.
 // TrainingEnv remaps option ids to o0/o1 and stores the original mode in ruleFacts.options[].mode.
 if(/乌栗：选择效果/.test(spec.title)){
  const atk=activeAttackInfo(g,seat);
  const activeReadyOrUnlockable=atk.useful||(p.active&&!p.flags.energy&&p.hand.some(c=>def(c).kind==='energy'&&teacherAttachmentValue(g,seat,p.active,c,evoIndex)>=220));
  const wantDamage=Boolean(opp.active&&top(opp.active).ex&&activeReadyOrUnlockable);
  const targetMode=wantDamage?'damage':'switch';
  const match=spec.options.find(o=>o.ruleFacts?.options?.some(f=>f.mode===targetMode))
   ||spec.options.find(o=>o.id===targetMode)
   ||spec.options.find(o=>wantDamage?/伤害|＋30|\+30/.test(o.label||''):/交换|互换/.test(o.label||''))
   ||spec.options[0];
  if(match&&validAnswer(spec,[match.id]))return [match.id];
 }

 // Numeric choice (e.g., damage counters to move).
 if(/分配几个|伤害指示物/.test(spec.title)){
  const best=[...spec.options].sort((a,b)=>(numericChoiceValue(b)??0)-(numericChoiceValue(a)??0))[0];
  if(best&&validAnswer(spec,[best.id]))return [best.id];
 }

 // Discard prompt: choose the exact required count with highest discard willingness.
 const isDiscard=/弃掉|弃置/.test(spec.title);
 if(isDiscard){
  const ranked=spec.options.map((o,i)=>({o,i,score:o.card?.key?teacherDiscardValue(g,seat,o.card,evoIndex):0}))
   .sort((a,b)=>b.score-a.score||a.i-b.i);
  const n=Math.max(spec.min,Math.min(spec.max,spec.min||1));
  const ids=ranked.slice(0,n).map(x=>x.o.id);
  if(validAnswer(spec,ids))return ids;
 }

 // Pokemon target choices (energy attach, tool attach, evolve, gust, promote, Turo, Adrena).
 const hasMons=spec.options.length>0&&spec.options.every(o=>o.mon);
 if(hasMons){
  const energy=choiceEnergy(g,seat,spec,context);
  const toolCard=context?.cardId&&p.hand.find(c=>c.id===context.cardId&&def(c).kind==='tool');
  const ranked=spec.options.map((o,i)=>{
   const m=o.mon;let score=0;
   if(/弗图博士.*收回/.test(spec.title))score=returnTargetValue(g,seat,m);
   else if(/亢奋脑力.*从哪只/.test(spec.title))score=Math.min(30,m.damage)+(g.maxHP(m)-m.damage<=30?20:0);
   else if(energy&&g.owner(m)===seat)score=teacherAttachmentValue(g,seat,m,energy,evoIndex);
   else if(toolCard&&g.owner(m)===seat)score=toolTargetValue(g,seat,m,toolCard);
   else if(g.owner(m)!==seat)score=opponentTargetValue(g,seat,m);
   else if(/新的战斗|换入|交换/.test(spec.title))score=promoteTargetValue(g,seat,m,evoIndex);
   else{
    const ready=top(m).attacks.some(a=>g.energyOK(m,g.attackCost(m,a)));
    score=(ready?120:0)+(g.maxHP(m)-m.damage)/10+(top(m).ex?5:0);
   }
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
  const n=Math.min(spec.max,Math.max(spec.min,1));
  const ids=ranked.slice(0,n).map(x=>x.o.id);
  if(validAnswer(spec,ids))return ids;
 }

 // Card search / recovery / prize selection (Principle 5: greedy iterative diversity for multi-pick!).
 const isCardChoice=spec.options.length>0&&spec.options.some(o=>o.card?.key);
 if(isCardChoice){
  const remaining=[...spec.options];
  const picked=[],pickedKeys=new Set();
  const maxTake=Math.min(spec.max,remaining.length);
  const isRecovery=/回收|弃牌区/.test(spec.title);
  while(picked.length<maxTake&&remaining.length>0){
   let bestIdx=0,bestScore=-Infinity;
   for(let i=0;i<remaining.length;i++){
    const o=remaining[i];
    const score=o.card?.key?searchCardValue(g,seat,o.card,evoIndex,pickedKeys):0;
    if(score>bestScore){bestScore=score;bestIdx=i;}
   }
   // Stop optional multi-pick only when we already met spec.min AND remaining cards have negative value
   // (except recovery/energy search where taking positive cards up to max is always good).
   if(picked.length>=spec.min&&bestScore<=0&&!isRecovery)break;
   const chosen=remaining.splice(bestIdx,1)[0];
   picked.push(chosen.id);
   if(chosen.card?.key)pickedKeys.add(chosen.card.key);
  }
  if(validAnswer(spec,picked))return picked;
 }

 // Fallback for opaque options (e.g. face-down prize cards): deterministic valid slice.
 const n=Math.min(spec.max,Math.max(spec.min,spec.options.length?1:0));
 const ids=spec.options.slice(0,n).map(o=>o.id);
 if(!validAnswer(spec,ids))throw Error('Teacher produced an invalid choice');
 return ids;
}

export function teacherAgent(){
 return packet=>{
  const d=packet.decision;if(!d)throw Error('Episode has ended');
  const g=new Game(packet.observation.state),seat=packet.player;
  const knownDeckTop=packet.observation.knownDeckTop||[];
  if(d.kind==='action'){
   const pool=d.candidates.filter(c=>c.action.type!=='concede');
   const ranked=rankTeacherActions(g,seat,pool.map(c=>c.action),{knownDeckTop});
   const chosen=pool.find(c=>c.action===ranked[0]?.action)??d.candidates[0];
   return {decisionId:d.id,actionId:chosen.id};
  }
  const spec=d.choice,context=packet.info?.actionContext;
  const ids=teacherAnswer(g,seat,spec,context,{knownDeckTop});
  if(!validAnswer(spec,ids))throw Error('Teacher produced an invalid choice');
  return {decisionId:d.id,operation:'select',ids};
 };
}
