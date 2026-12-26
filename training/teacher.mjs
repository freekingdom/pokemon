// Universal rule-based PTCG teacher for offline BC demonstrations and training benchmarks.
// Sees only the exact same masked decision packet a learned policy receives, and lives
// strictly under training/ so server/ai-policy.mjs and rulesFingerprint stay untouched.
import {CARDS,TYPES} from '../dist/data.js';
import {Game,def,top,inPlay} from '../dist/engine.js';
import {validAnswer,numericChoiceValue} from '../server/ai-policy.mjs';
import {attackPlan,energyGap} from '../server/ai-tactics.mjs';

const ACTIVE_ENGINE_ABILITIES=new Set([
 'quick','groove','coinBonus','flip','recon','trade','restart',
 'psychicEmbrace','tealDance','adrena','wonderkiss','freezing',
 'metalSignal','tandem','fanCall','attract',
 'jewelSearch','runDraw','toxicPowder','happySwitch','infernal','punk',
]);
const ENGINE_ABILITIES=new Set([
 ...ACTIVE_ENGINE_ABILITIES,
 'festival','fairyZone','skyline','initialization','cornerstone','safeguard','boostEvolution','rainbowDNA',
]);
const FREE_DRAW_NO_SHUFFLE_ABILITIES=new Set(['coinBonus','flip','recon','restart']);
const FREE_SEARCH_SHUFFLE_ABILITIES=new Set(['quick','groove','metalSignal','tandem','fanCall','attract']);
const DISCARD_OR_ACCEL_ABILITIES=new Set(['trade','tealDance','psychicEmbrace','adrena']);
const GUARDED_ABILITIES=new Set([
 'cursedBlast','hyperBlower','subjugatingChains','transformStart',
 'overvolt','happySwitch','runDraw','toxicPowder','teleportBack',
]);

const HAND_WIPE_SUPPORTERS=new Set(['research','lillie','iono','judge','carmine','lacey']);
const DRAW_SUPPORTER_CARDS=new Set(['research','lillie','iono','judge','sada','carmine','lacey','morty','explorer']);
const GUST_CARDS=new Set(['boss','catcher','prime','pokemonCatcher']);
const ENERGY_SEARCH_CARDS=new Set(['energypro','vessel','energysearch','crispin','electricGenerator']);
const ENERGY_RECOVERY_CARDS=new Set(['superretrieval','energyRetrieval','rod','lana']);
const BENCH_BALL_CARDS=new Set(['poffin','nest','preciousTrolley']);
const SEARCH_ITEM_CARDS=new Set([
 'poffin','nest','pad','bug','ultra','technoRadar','secretbox','pokegear','stretcher',
 'energypro','vessel','energysearch','electricGenerator','preciousTrolley','masterBall','heavyBall','sacredAsh',
]);
const HAND_TUTOR_ITEMS=new Set(['pad','ultra','stretcher','energyRetrieval','superretrieval','masterBall']);
const TM_TOOL_KEYS=new Set(['tm','tmTurbo','tmDevo']);
const SELF_DAMAGE_ATTACK_EFFECTS=new Set(['scream','balloonBlast']);
const STRONG_ATTACK_EFFECTS=new Set([
 'makeRain','festival','phantom','bellowingThunder','friend',
 'greenStorm','unifiedBeatdown','balloonBlast','scream','torrentialPump',
 'gutsSwing','psychicPlus50','amp','exRain','ghostEye','burningCharge','moonMirage',
]);

function allowed(g,action){try{g.check(action);return true;}catch{return false;}}

function cloneGame(g,seat=g.s.current){
 const cloned=structuredClone(g.s);
 cloned.logs=[];
 cloned.current=seat;
 return new Game(cloned);
}

function nextTurnView(g,seat){
 const view=cloneGame(g,seat),s=view.s,p=view.p(seat);
 s.turn+=1;
 p.turns+=1;
 p.flags={};
 p.lastKO=p.koTurn===s.turn-1;
 p.lastDamageKO=p.damageKoTurn===s.turn-1;
 p.hand=p.hand.filter(c=>c?.key&&CARDS[c.key]);
 return view;
}

function planningView(g,seat,m,energy=null,evoKey=null){
 const view=cloneGame(g,seat),p=view.p(seat);
 // Mask-safe: opponent's hand in observations contains {hidden:true} cards without a card key.
 p.hand=p.hand.filter(c=>c?.key&&CARDS[c.key]);
 const mon=view.mon(m.id,seat);
 if(!mon)return view;
 if(evoKey)mon.stack.push({key:evoKey,id:'hypothetical-evolution'});
 if(energy){
  mon.energies.push(structuredClone(energy));
  p.hand=p.hand.filter(c=>c.id!==energy.id);
 }
 if(p.active?.id!==mon.id){
  p.bench=inPlay(p).filter(x=>x.id!==mon.id);
  p.active=mon;
 }
 return view;
}

function expandAttackActions(view,baseAction){
 if(!view.p().active)return [];
 if(baseAction.copyIndex!==undefined&&!view.opp().active)return [];
 const raw=view.attackFor(baseAction.index,baseAction.copyIndex??null,baseAction.nightId??null);
 if(!raw)return [];
 if(raw.effect==='copy'&&baseAction.copyIndex===undefined){
  if(!view.opp().active)return [];
  const out=[];
  for(const opt of view.copyOptions()){
   out.push(...expandAttackActions(view,{...baseAction,copyIndex:opt.index}));
  }
  return out;
 }
 if(raw.effect==='nightJoker'&&baseAction.nightId===undefined){
  return view.nightOptions().map(opt=>({...baseAction,nightId:opt.id}));
 }
 return [baseAction];
}

function evaluateAttackCandidate(view,seat,action){
 if(!allowed(view,action))return null;
 const plan=attackPlan(view,seat,action);
 const p=view.p(seat),opp=view.p(1-seat),m=p.active;
 const resolved=view.attackFor(action.index,action.copyIndex??null,action.nightId??null);
 if(!resolved||!m)return null;
 const preview=view.previewAttack(action.index,plan.energyIds??null,action.copyIndex??null,action.nightId??null);
 const targets=preview?.targets||[];
 const isChooseAny=['snipe','scream','landThunder'].includes(resolved.effect);
 const isDualHit=['fireCannon','shadowbullet'].includes(resolved.effect);
 const isOptionalDual=resolved.effect==='torrentialPump'&&m.energies.length>0;
 const activeTarget=targets.find(t=>!t.bench);
 const benchTargets=targets.filter(t=>t.bench);
 const baseSelfDmg=resolved.effect==='burnSelf'?90:resolved.effect==='tackleSelf'?10:0;
 const ownPrizes=top(m).ex?2:1;
 const targetPrizes=t=>{
  if(!t.knockOut)return 0;
  const mon=view.mon(t.targetId,1-seat);
  if(!mon)return 0;
  let prizes=top(mon).ex?2:1;
  if(resolved.effect==='amp')prizes+=1;
  if(!t.bench&&p.flags.briar&&top(m).tera)prizes+=1;
  return prizes;
 };
 const festDouble=view.s.stadium?.card?.key==='grounds'&&top(m).ability?.effect==='festival'&&!preview?.noDamage&&!isChooseAny;
 let effectiveDamage=plan.damage;
 let effectiveKo=plan.ko;
 let activeDamageKO=Boolean(activeTarget&&activeTarget.hpLoss>0&&(activeTarget.knockOut||(festDouble&&plan.damage*2>=(opp.active?Math.max(0,view.maxHP(opp.active)-opp.active.damage):Infinity))));
 let guaranteedPrizes=0;
 let selfKO=false;
 let winSafe=true;
 let gameWinning=false;
 if(isChooseAny){
  const eligibleTargets=targets.some(t=>t.hpLoss>0)?targets.filter(t=>t.hpLoss>0):targets;
  let bestChoice=null;
  for(const t of eligibleTargets){
   const tSpikes=(!t.bench&&opp.active&&view.abilityEffect(opp.active)==='spikes'&&t.hpLoss>0&&t.knockOut)?60:0;
   const tSelfDmg=baseSelfDmg+tSpikes;
   const tSelfKO=tSelfDmg>0&&m.damage+tSelfDmg>=view.maxHP(m);
   const tOppWinConds=tSelfKO?(Number(opp.prizes.length<=ownPrizes)+Number(p.bench.length===0)):0;
   const tPrizes=targetPrizes(t);
   const tOppWiped=t.knockOut&&!t.bench&&opp.bench.length===0;
   const tMyWinConds=t.knockOut?(Number(tPrizes>=p.prizes.length)+Number(tOppWiped)):0;
   const tGameWinning=tMyWinConds>tOppWinConds&&tMyWinConds>0;
   const tWinSafe=tOppWinConds===0||tMyWinConds>tOppWinConds;
   const cand={tPrizes,tSelfKO,tWinSafe,tGameWinning,ko:t.knockOut,hpLoss:t.hpLoss};
   const isBetter=!bestChoice
    ||(cand.tGameWinning!==bestChoice.tGameWinning&&cand.tGameWinning)
    ||(cand.tGameWinning===bestChoice.tGameWinning&&cand.tWinSafe!==bestChoice.tWinSafe&&cand.tWinSafe)
    ||(cand.tGameWinning===bestChoice.tGameWinning&&cand.tWinSafe===bestChoice.tWinSafe&&(
     cand.tPrizes>bestChoice.tPrizes
     ||(cand.tPrizes===bestChoice.tPrizes&&(cand.ko!==bestChoice.ko?cand.ko:cand.hpLoss>bestChoice.hpLoss))
    ));
   if(isBetter)bestChoice=cand;
  }
  if(bestChoice){
   guaranteedPrizes=bestChoice.tPrizes;
   effectiveKo=bestChoice.ko;
   effectiveDamage=bestChoice.hpLoss;
   selfKO=bestChoice.tSelfKO;
   winSafe=bestChoice.tWinSafe;
   gameWinning=bestChoice.tGameWinning;
  }
 }else{
  const spikesDmg=(opp.active&&view.abilityEffect(opp.active)==='spikes'&&activeTarget&&activeTarget.hpLoss>0&&activeTarget.knockOut)?60:0;
  const selfDmg=baseSelfDmg+spikesDmg;
  selfKO=selfDmg>0&&m.damage+selfDmg>=view.maxHP(m);
  const oppWinConds=selfKO?(Number(opp.prizes.length<=ownPrizes)+Number(p.bench.length===0)):0;
  let oppBoardWiped=false;
  if(isDualHit||isOptionalDual){
   const actP=activeTarget?targetPrizes(activeTarget):0;
   const benchP=Math.max(0,...benchTargets.map(targetPrizes));
   guaranteedPrizes=actP+benchP;
   oppBoardWiped=Boolean(activeTarget?.knockOut)&&(opp.bench.length===0||(opp.bench.length===1&&benchTargets.some(t=>t.knockOut)));
  }else{
   const oppRem=opp.active?Math.max(0,view.maxHP(opp.active)-opp.active.damage):0;
   if(festDouble){
    effectiveDamage=plan.damage*2;
    effectiveKo=plan.ko||(effectiveDamage>=oppRem&&oppRem>0);
   }
   if(effectiveKo&&opp.active){
    let prizes=top(opp.active).ex?2:1;
    if(resolved.effect==='amp')prizes+=1;
    if(p.flags.briar&&top(m).tera)prizes+=1;
    guaranteedPrizes=prizes;
    oppBoardWiped=opp.bench.length===0;
   }
  }
  const myWinConds=Number(effectiveKo&&guaranteedPrizes>=p.prizes.length)+Number(oppBoardWiped);
  winSafe=oppWinConds===0||myWinConds>oppWinConds;
  gameWinning=myWinConds>oppWinConds&&myWinConds>0;
 }
 // Handle special noDamage/direct-effect attacks that previewAttack marks with damage=0.
 let specialUseful=false;
 if(resolved.effect==='moonMirage'){
  guaranteedPrizes=Math.min(1,p.prizes.length);
  gameWinning=p.prizes.length<=1;
  effectiveDamage=Math.max(effectiveDamage,120);
  specialUseful=p.prizes.length>0;
 }else if(resolved.effect==='ghostEye'&&opp.active&&!view.protectedEffect(opp.active)){
  const oppRem=Math.max(0,view.maxHP(opp.active)-opp.active.damage);
  effectiveDamage=Math.min(70,oppRem);
  effectiveKo=oppRem>0&&oppRem<=70;
  guaranteedPrizes=effectiveKo?(top(opp.active).ex?2:1):0;
  const oppWiped=effectiveKo&&opp.bench.length===0;
  const myWinConds=Number(effectiveKo&&guaranteedPrizes>=p.prizes.length)+Number(oppWiped);
  gameWinning=myWinConds>0;
  specialUseful=oppRem>0;
 }else if(resolved.effect==='exRain'){
  const oppExs=inPlay(opp).filter(t=>top(t).ex);
  let totalDmg=0,prizes=0,koCount=0,activeKo=false,activeSpikes=0;
  for(const t of oppExs){
   const isBench=t!==opp.active;
   const calc=view.calculateDamage(m,t,60,isBench,{...resolved,ignoreWeakness:true});
   totalDmg+=calc.hpLoss;
   if(calc.knockOut&&calc.hpLoss>0){
    koCount++;
    prizes+=2;
    if(!isBench){
     activeKo=true;
     if(p.flags.briar&&top(m).tera)prizes+=1;
     if(view.abilityEffect(t)==='spikes')activeSpikes=60;
    }
   }
  }
  effectiveDamage=totalDmg;
  effectiveKo=koCount>0;
  activeDamageKO=activeKo;
  guaranteedPrizes=prizes;
  selfKO=activeSpikes>0&&m.damage+activeSpikes>=view.maxHP(m);
  const oppWinConds=selfKO?(Number(opp.prizes.length<=ownPrizes)+Number(p.bench.length===0)):0;
  const oppWiped=koCount>=inPlay(opp).length&&inPlay(opp).length>0;
  const myWinConds=Number(prizes>=p.prizes.length&&prizes>0)+Number(oppWiped);
  winSafe=oppWinConds===0||myWinConds>oppWinConds;
  gameWinning=myWinConds>oppWinConds&&myWinConds>0;
  specialUseful=totalDmg>0;
 }else if(resolved.effect==='angelite'){
  specialUseful=opp.bench.some(b=>!view.protectedEffect(b));
 }else if(resolved.effect==='strangeHacking'){
  const eligible=inPlay(opp).filter(t=>!view.protectedEffect(t));
  const totalOppDmg=eligible.reduce((acc,t)=>acc+t.damage,0);
  const canMoveKO=eligible.length>=2&&eligible.some(t=>{
   const rem=Math.max(0,view.maxHP(t)-t.damage);
   return rem>0&&(totalOppDmg-t.damage)>=rem;
  });
  if(canMoveKO){
   effectiveKo=true;
   const koMon=eligible.filter(t=>{
    const rem=Math.max(0,view.maxHP(t)-t.damage);
    return rem>0&&(totalOppDmg-t.damage)>=rem;
   }).sort((a,b)=>(top(b).ex?2:1)-(top(a).ex?2:1)||view.maxHP(a)-view.maxHP(b))[0];
   guaranteedPrizes=koMon?(top(koMon).ex?2:1):1;
   gameWinning=guaranteedPrizes>=p.prizes.length;
   effectiveDamage=Math.max(effectiveDamage,120);
  }
  const canConfuse=Boolean(opp.active&&!view.protectedEffect(opp.active)&&!view.stadiumProtect(opp.active)&&opp.active.status!=='confused');
  specialUseful=canMoveKO||canConfuse;
 }else if(resolved.effect==='luckyAttach'){
  specialUseful=p.hand.some(c=>def(c).basic)||p.discard.some(c=>def(c).basic);
 }
 const counterBenefit=['phantom','hexHurl'].includes(resolved.effect)&&opp.bench.some(b=>!view.protectedEffect(b));
 const benchFullNoEffect=resolved.effect==='family'&&(p.bench.length>=view.benchLimit(p)||p.deck.length===0);
 const useful=!benchFullNoEffect&&(plan.useful||counterBenefit||specialUseful);
 return {
  ...plan,
  useful,
  action,
  resolved,
  preview,
  effectiveDamage,
  effectiveKo,
  activeDamageKO,
  guaranteedPrizes,
  selfKO,
  winSafe,
  gameWinning,
  festDouble,
 };
}

function betterAttackEval(a,b){
 if(!a)return false;
 if(!b)return true;
 if(a.useful!==b.useful)return a.useful;
 if(a.gameWinning!==b.gameWinning)return a.gameWinning;
 if(a.guaranteedPrizes!==b.guaranteedPrizes)return a.guaranteedPrizes>b.guaranteedPrizes;
 if(a.effectiveKo!==b.effectiveKo)return a.effectiveKo;
 if(a.score!==b.score)return a.score>b.score;
 return a.effectiveDamage>b.effectiveDamage;
}

function teacherAttackPlan(g,seat,a){
 const view=cloneGame(g,seat);
 let best=null;
 for(const sub of expandAttackActions(view,a)){
  const ev=evaluateAttackCandidate(view,seat,sub);
  if(betterAttackEval(ev,best))best=ev;
 }
 return best||{damage:0,effectiveDamage:0,ko:false,effectiveKo:false,useful:false,guaranteedPrizes:0,selfKO:false,winSafe:true,gameWinning:false,score:-1,action:a};
}

function utilityAttackValue(view,seat,resolved,evoIndex=null){
 if(!resolved)return 0;
 const p=view.p(seat),opp=view.p(1-seat);
 if(resolved.effect==='joltCharge'){
  if(p.deck.length<2)return 0;
  const hasReadyBenchAttacker=p.bench.some(b=>(top(b).attacks||[]).some(a=>energyGap(view,b,a)===0&&((a.damage||0)>=120||['amp','greenStorm','unifiedBeatdown'].includes(a.effect))));
  const needsCharge=p.bench.some(b=>bestEnergyGap(view,b)>0);
  if(hasReadyBenchAttacker)return needsCharge?85:20;
  return needsCharge?155:25;
 }
 if(resolved.effect==='tm'){
  if(!p.bench.length||!p.deck.length)return 0;
  const idx=evoIndex||buildEvolutionIndex(deckCardKeys(view,seat));
  const hasBenchTarget=p.bench.some(b=>(idx.byFrom.get(top(b).name)||[]).length>0);
  return hasBenchTarget?130:0;
 }
 if(resolved.effect==='turbo'){
  if(!p.bench.length||p.deck.length<2)return 0;
  const needsCharge=p.bench.some(b=>bestEnergyGap(view,b)>0);
  return needsCharge?125:15;
 }
 if(resolved.effect==='devo'){
  const targets=inPlay(opp).filter(m=>m.stack.length>1&&!view.protectedEffect(m));
  if(!targets.length)return 0;
  const koAny=targets.some(m=>{
   const prev=m.stack[m.stack.length-2];
   return prev&&m.damage>=(def(prev).hp||0);
  });
  return koAny?210:55;
 }
 if(resolved.effect==='burningCharge'){
  if(p.deck.length<2)return 0;
  const needsCharge=inPlay(p).some(b=>bestEnergyGap(view,b)>0||(top(b).attacks||[]).some(a=>(a.damage||0)>=200&&energyGap(view,b,a)>0));
  return needsCharge?175:130;
 }
 if(resolved.effect==='angelite'){
  const shuffleTargets=opp.bench.filter(b=>!view.protectedEffect(b));
  if(!shuffleTargets.length)return 0;
  const evolvedOrCharged=shuffleTargets.filter(b=>top(b).stage>0||b.energies.length>0).length;
  return evolvedOrCharged>=2?185:evolvedOrCharged>=1?135:75;
 }
 if(resolved.effect==='moonMirage'){
  return p.prizes.length<=1?600:155;
 }
 if(resolved.effect==='luckyAttach'){
  return 85;
 }
 return 0;
}

function teacherAttackThreat(g,seat,m){
 if(!m||!g.p(1-seat).active)return 0;
 const view=planningView(g,seat,m);
 const active=view.p(seat).active;
 if(!active)return 0;
 const evoIndex=buildEvolutionIndex(deckCardKeys(view,seat));
 let best=0;
 for(const index of [...top(active).attacks.map((_,i)=>i),99]){
  for(const sub of expandAttackActions(view,{type:'attack',id:active.id,index})){
   const ev=evaluateAttackCandidate(view,seat,sub);
   if(!ev||!ev.useful)continue;
   const utilVal=utilityAttackValue(view,seat,ev.resolved,evoIndex);
   const extraPrizeBonus=ev.effectiveKo&&ev.guaranteedPrizes>1?(ev.guaranteedPrizes-1)*120:0;
   const val=(ev.effectiveKo?500+extraPrizeBonus:0)+Math.max(ev.effectiveDamage,utilVal)-(ev.selfKO&&!ev.winSafe?300:0);
   if(val>best)best=val;
  }
 }
 return best;
}

function resolvedAttackBaseDamage(view,attacker,index){
 const raw=index===99?view.toolAttack(attacker):top(attacker).attacks[index];
 if(!raw)return 0;
 const oppActive=view.p(1-view.s.current)?.active||null;
 const safeBase=move=>(move.effect==='iceshard'&&!oppActive)?(move.damage||10):view.attackBase(attacker,move).damage;
 if(raw.effect==='copy'||raw.effect==='nightJoker'){
  let best=0;
  for(const sub of expandAttackActions(view,{type:'attack',id:attacker.id,index})){
   const resolved=view.attackFor(sub.index,sub.copyIndex??null,sub.nightId??null);
   if(!resolved)continue;
   best=Math.max(best,safeBase(resolved));
  }
  return best;
 }
 return safeBase(raw);
}

function monEvolutionGoals(g,seat,m){
 const result=[null],known=new Set(Object.keys(g.p(seat).deckList||{}));
 g.p(seat).hand.forEach(c=>known.add(c.key));
 let names=[top(m).name];
 for(let depth=0;depth<2;depth++){
  const next=[];
  for(const key of known){
   const c=CARDS[key];
   if(c?.kind==='pokemon'&&names.includes(c.from)&&!result.includes(key)){
    result.push(key);
    next.push(c.name);
   }
  }
  names=next;
 }
 return result;
}

function isSelfDamageScaler(cardDef){
 return Boolean(cardDef?.attacks?.some(a=>SELF_DAMAGE_ATTACK_EFFECTS.has(a.effect)));
}

function hasPoisonEngine(g,seat){
 const p=g.p(seat);
 const hasBonnet=inPlay(p).some(m=>top(m).ability?.effect==='toxicPowder')||p.hand.some(c=>def(c)?.ability?.effect==='toxicPowder');
 const hasBooster=inPlay(p).some(m=>m.tool?.key==='ancientBooster')||p.hand.some(c=>c.key==='ancientBooster');
 return hasBonnet&&hasBooster;
}

// Universal matchup bonus for an attacker (or its direct evolution) against opponent's public board.
function matchupAttackerBonus(g,seat,cardDef,mon=null){
 if(!cardDef||cardDef.kind!=='pokemon')return 0;
 const opp=g.p(1-seat),oppMons=inPlay(opp);
 if(!oppMons.length)return 0;
 const attacks=cardDef.attacks||[];
 let bonus=0;

 // 1) Weakness x2 matchup advantage (e.g. Grass Iron Leaves/Leafeon vs Charizard/Grimmsnarl/Zoroark, Fire Flareon vs Gholdengo/Festival).
 const hasRealAttack=attacks.some(a=>(a.damage||0)>=50||['greenStorm','scream','balloonBlast','amp','fullMoon'].includes(a.effect));
 if(hasRealAttack&&cardDef.type){
  const activeWeak=opp.active&&top(opp.active).weak===cardDef.type;
  const benchWeakEx=opp.bench.some(b=>top(b).weak===cardDef.type&&top(b).ex);
  const dragonOpp=cardDef.type==='P'&&inPlay(g.p(seat)).some(x=>g.abilityEffect(x)==='fairyZone')&&oppMons.some(o=>top(o).type==='N');
  if(activeWeak||dragonOpp)bonus+=65;
  else if(benchWeakEx)bonus+=40;
 }

 // 2) Amp You Very Much (+1 extra prize on KO, 120 dmg / 140 with Future Booster) vs <=120/140 HP targets!
 if(attacks.some(a=>a.effect==='amp')){
  const hasFutBoost=mon?.tool?.key==='futureBooster'||g.p(seat).hand.some(c=>c.key==='futureBooster');
  const threshold=hasFutBoost?140:120;
  const activeAmpTarget=opp.active&&Math.max(0,g.maxHP(opp.active)-opp.active.damage)<=threshold;
  const ampTargets=oppMons.filter(o=>Math.max(0,g.maxHP(o)-o.damage)<=threshold).length;
  const allBigBench=opp.bench.length>0&&opp.bench.every(b=>g.maxHP(b)>=180);
  if(ampTargets>=2)bonus+=activeAmpTarget?105:95;
  else if(activeAmpTarget)bonus+=allBigBench?45:85;
  else if(ampTargets>=1)bonus+=60;
  // Focus bonus when Iron Hands already has partial energy so Jolt Charge completes LCCC cleanly!
  if(mon&&mon.energies.length>0&&mon.energies.length<4&&ampTargets>=1)bonus+=35;
 }

 // 3) High-ceiling OHKO attackers: Pikachu ex (GLM 300) vs 230+ exs, Miraidon ex (LLC 220) vs 180-220 HP exs.
 if(attacks.some(a=>(a.damage||0)>=280)){
  const hasBigEx=oppMons.some(o=>top(o).ex&&g.maxHP(o)>=230);
  if(hasBigEx)bonus+=65;
 }else if(attacks.some(a=>(a.damage||0)>=200&&(a.damage||0)<280)){
  const hasMidEx=oppMons.some(o=>top(o).ex&&g.maxHP(o)<=220);
  if(hasMidEx)bonus+=45;
 }

 // 4) Leafeon ex (Green Storm: 60 x total opponent energies).
 if(attacks.some(a=>a.effect==='greenStorm')){
  const oppEnergies=oppMons.reduce((acc,o)=>acc+g.energyCount(o),0);
  if(oppEnergies>=4)bonus+=80;
  else if(oppEnergies>=2)bonus+=45;
 }

 // 5) Flareon ex (Burning Charge: 130 + accelerates 2 Basic energies from deck).
 if(attacks.some(a=>a.effect==='burningCharge')&&g.p(seat).deck.length>=4){
  bonus+=40;
 }

 // 6) Wellspring Mask Ogerpon ex (Torrential Pump: 100 + 120 bench snipe vs <=120 HP non-Tera bench).
 if(attacks.some(a=>a.effect==='torrentialPump')){
  const snipeTargets=opp.bench.filter(b=>!top(b).tera&&!g.protectedEffect(b)&&Math.max(0,g.maxHP(b)-b.damage)<=120).length;
  if(snipeTargets>=2)bonus+=65;
  else if(snipeTargets>=1)bonus+=40;
 }

 // 7) Terapagos ex (Unified Beatdown: 30 x bench, shines with Area Zero / wide bench).
 if(attacks.some(a=>a.effect==='unifiedBeatdown')&&g.p(seat).bench.length>=4){
  bonus+=45;
 }

 // 8) Lillie's Clefairy ex (Fairy Zone vs Dragons).
 if(cardDef.ability?.effect==='fairyZone'&&oppMons.some(o=>top(o).type==='N')){
  bonus+=95;
 }

 // 9) Conkeldurr (Guts Swing: 250 for 0 energy when poisoned!).
 if(attacks.some(a=>a.effect==='gutsSwing')&&hasPoisonEngine(g,seat)){
  bonus+=90;
 }

 return bonus;
}

function teacherAttachmentBase(g,seat,m,energy,{selfDamage=0}={}){
 let best=0;
 for(const key of monEvolutionGoals(g,seat,m)){
  const before=planningView(g,seat,m,null,key),after=planningView(g,seat,m,energy,key);
  const attacker=before.p(seat).active,afterAttacker=after.p(seat).active;
  if(selfDamage>0&&afterAttacker)afterAttacker.damage+=selfDamage;
  const future=key!==null;
  for(const [index,a] of top(attacker).attacks.entries()){
   const gap=energyGap(before,attacker,a),next=energyGap(after,afterAttacker,a);
   let value=0;
   if(next<gap)value=35*(gap-next)+(next===0?65:0);
   const oldDamage=resolvedAttackBaseDamage(before,attacker,index);
   const newDamage=resolvedAttackBaseDamage(after,afterAttacker,index);
   if(gap===0&&next===0&&newDamage>oldDamage)value+=Math.min(70,newDamage-oldDamage);
   if(a.effect==='powerPress'&&after.energyCount(afterAttacker)<after.attackCost(afterAttacker,a).length+2)value=Math.max(value,15);
   if(value>0){
    value+=Math.min(80,newDamage/4);
    if(!future&&m.id===g.p(seat).active?.id)value+=20;
    value*=future?0.7:1;
    best=Math.max(best,value);
   }
  }
 }
 if(g.abilityEffect(m)==='adrena'&&def(energy).energy==='D'&&!g.provides(m,'D'))best=Math.max(best,inPlay(g.p(seat)).some(x=>x.damage>0)?155:115);
 if(energy.key==='mist'&&!m.energies.some(c=>c.key==='mist'))best=Math.max(best,15);
 if(energy.key==='jet'&&m.id!==g.p(seat).active?.id){
  const v=planningView(g,seat,m,energy);
  if(top(m).attacks.some(a=>v.energyOK(v.p(seat).active,v.attackCost(v.p(seat).active,a))))best=Math.max(best,100);
 }
 return best;
}

function teacherActiveEnergyUnlock(g,seat,energy){
 const p=g.p(seat);if(p.flags.energy||!p.active)return false;
 const after=planningView(g,seat,p.active,energy);
 return teacherAttackThreat(after,seat,after.p(seat).active)>teacherAttackThreat(g,seat,p.active)+40;
}

function teacherRecoveryValue(g,seat,card){
 const p=g.p(seat),limit=card.key==='superretrieval'?4:2,eligible=p.discard.filter(c=>def(c).basic);
 const nonEnergy=p.hand.filter(c=>c.id!==card.id&&!def(c).basic).length;
 const cost=card.key==='superretrieval'?Math.max(0,2-nonEnergy):0;
 const gain=Math.min(limit,eligible.length)-cost;
 if(eligible.some(c=>teacherActiveEnergyUnlock(g,seat,c)))return 260;
 return gain>0?160+Math.min(40,gain*10):-30;
}

function teacherReturnTargetValue(g,seat,m,{keepsAttachments=false}={}){
 const p=g.p(seat);
 // Hard board-wipe safety: picking up our ONLY Pokemon in play immediately loses the game!
 if(p.bench.length===0)return -1000;
 const isActive=m.id===p.active?.id;
 const ownThreat=teacherAttackThreat(g,seat,m);
 const benchThreat=Math.max(0,...p.bench.filter(b=>b.id!==m.id).map(b=>teacherAttackThreat(g,seat,b)));
 // Trapped zero-threat Active when we have a ready bench attacker!
 if(isActive&&ownThreat===0&&benchThreat>=80&&g.retreatCost(m)>=1&&!allowed(g,{type:'retreat'})){
  return 90+m.damage/2+(keepsAttachments?25:-m.energies.length*20);
 }
 if(!m.damage)return -80-(keepsAttachments?25:m.energies.length*40);
 const opponent=g.p(1-seat).active;
 const oppThreat=opponent?teacherAttackThreat(g,1-seat,opponent):0;
 const danger=oppThreat>0&&(oppThreat>=500||g.maxHP(m)-m.damage<=oppThreat);
 const energyPen=keepsAttachments?m.energies.length*12:m.energies.length*40;
 return m.damage/2+(top(m).ex?30:0)+(danger?100:0)-energyPen-(isActive?Math.min(100,ownThreat/3):0);
}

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
 if(cardDef.text.includes('处于【中毒】状态')&&attacker&&!attacker.poisoned)return 0;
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
 if(top(benchMon).ability?.effect==='attract'&&benchMon.used!==g.s.turn&&!p.flags.supporter&&p.deck.length>0&&teacherAttackThreat(g,seat,p.active)===0){
  return true;
 }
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
  if(eff==='runDraw')return {draw:3,returnsHand:false,returnsStack:m?.stack?.length||2};
  return {draw:0,returnsHand:false};
 }
 if(a.type==='play'){
  const card=p.hand.find(c=>c.id===a.id);
  if(!card)return {draw:0,returnsHand:false};
  if(card.key==='research')return {draw:7,returnsHand:false};
  if(card.key==='carmine')return {draw:5,returnsHand:false};
  if(card.key==='sada')return {draw:3,returnsHand:false};
  if(card.key==='explorer')return {draw:6,returnsHand:false};
  if(card.key==='morty')return {draw:g.p(1-seat).bench.length,returnsHand:false};
  if(card.key==='lillie')return {draw:p.prizes.length===6?8:6,returnsHand:true};
  if(card.key==='iono')return {draw:p.prizes.length,returnsHand:true};
  if(card.key==='judge')return {draw:4,returnsHand:true};
  if(card.key==='lacey')return {draw:g.p(1-seat).prizes.length<=3?8:4,returnsHand:true};
  if(card.key==='stamp')return {draw:5,returnsHand:true};
 }
 return {draw:0,returnsHand:false};
}

function deckAfterDraw(g,seat,drawSpec){
 const p=g.p(seat);
 const poolLen=drawSpec.returnsHand?p.deck.length+Math.max(0,p.hand.length-1):p.deck.length;
 return Math.max(0,poolLen-drawSpec.draw)+(drawSpec.returnsStack||0);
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
   if(!allowed(g,{type:'play',id:card.id}))continue;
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
 if(!m||!g.p(1-seat).active)return {bestDamage:0,ko:false,useful:false,gameWinning:false,guaranteedPrizes:0,action:null};
 const view=cloneGame(g,seat);
 let bestEval=null;
 for(const index of [...top(m).attacks.map((_,i)=>i),99]){
  for(const sub of expandAttackActions(view,{type:'attack',id:m.id,index})){
   const ev=evaluateAttackCandidate(view,seat,sub);
   if(betterAttackEval(ev,bestEval))bestEval=ev;
  }
 }
 if(!bestEval||!bestEval.useful)return {bestDamage:0,ko:false,useful:false,gameWinning:false,guaranteedPrizes:0,action:null};
 return {
  bestDamage:bestEval.effectiveDamage,
  ko:bestEval.effectiveKo,
  useful:true,
  gameWinning:bestEval.gameWinning,
  guaranteedPrizes:bestEval.guaranteedPrizes,
  action:bestEval.action,
  singleDamage:bestEval.damage,
  festDouble:bestEval.festDouble,
 };
}

function hasUnseenMatchingCard(g,seat,pred){
 const p=g.p(seat);
 if(!p.deckList||!Object.keys(p.deckList).length)return p.deck.length>0;
 const seen={};
 const countCard=k=>{if(k)seen[k]=(seen[k]||0)+1;};
 for(const c of p.hand)countCard(c.key);
 for(const c of p.discard)countCard(c.key);
 for(const m of inPlay(p)){
  for(const s of m.stack)countCard(s.key);
  for(const e of m.energies)countCard(e.key);
  if(m.tool)countCard(m.tool.key);
 }
 for(const [k,total] of Object.entries(p.deckList)){
  if(total-(seen[k]||0)>0&&CARDS[k]&&pred(CARDS[k],k))return true;
 }
 return false;
}

function hypotheticalWithEnergy(g,seat,m,energy,{fromHand=true,selfDamage=0}={}){
 const view=cloneGame(g,seat),p=view.p(seat);
 const mon=view.mon(m.id,seat);
 if(!mon)return view;
 mon.energies.push(structuredClone(energy));
 if(selfDamage>0)mon.damage+=selfDamage;
 if(fromHand){
  p.hand=p.hand.filter(c=>c.id!==energy.id);
  p.flags.energy=true;
 }
 return view;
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
function teacherAttachmentValue(g,seat,m,energy,evoIndex,{fromHand=true,selfDamage=0,multiCharge=false}={}){
 if(selfDamage>0&&m.damage+selfDamage>=g.maxHP(m))return -200;
 const p=g.p(seat),base=teacherAttachmentBase(g,seat,m,energy,{selfDamage});
 const after=hypotheticalWithEnergy(g,seat,m,energy,{fromHand,selfDamage}),afterMon=after.mon(m.id,seat);
 const gapBefore=bestEnergyGap(g,m),gapAfter=bestEnergyGap(after,afterMon);
 const isActive=p.active?.id===m.id;
 const threatBefore=teacherAttackThreat(g,seat,m),threatAfter=teacherAttackThreat(after,seat,afterMon);
 const unlocksAttack=threatAfter>threatBefore+30&&gapAfter===0;
 const handScaler=fromHand&&hasHandEnergyScaler(g,seat,evoIndex);
 const matchupBonus=matchupAttackerBonus(g,seat,top(m),m);
 // Compute retreat-unlock BEFORE early-return attacker guards so trapped 0-energy active
 // Scream Tail / Drifloon / Conkeldurr can pay retreat into a ready/winning bench attacker!
 const bestBenchForRetreat=isActive&&!p.flags.retreated&&!allowed(g,{type:'retreat'})&&allowed(after,{type:'retreat'})
  ?Math.max(0,...p.bench.map(x=>teacherAttackThreat(g,seat,x)))
  :0;
 const unlocksRetreat=bestBenchForRetreat>threatBefore+40;
 // Conkeldurr's Guts Swing costs ZERO energy when poisoned; don't dump energy onto it when poison engine is live!
 if(!unlocksRetreat&&top(m).attacks?.some(a=>a.effect==='gutsSwing')&&hasPoisonEngine(g,seat)&&!m.poisoned&&gapAfter>0){
  return -25;
 }
 // Self-damage scalers (Scream Tail / Drifloon) with 0 damage deal 0 with their scaling move from manual hand attach;
 // in Psychic Embrace decks, save manual hand energy for other Pokemon and let Psychic Embrace fuel them with +20 dmg!
 if(!unlocksRetreat&&fromHand&&selfDamage===0&&isSelfDamageScaler(top(m))&&m.damage===0&&threatAfter<500){
  const hasEmbraceInDeck=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
  if(hasEmbraceInDeck)return -35;
 }

 // Self-damage scaling attackers (Scream Tail / Drifloon) with Psychic Embrace (selfDamage > 0):
 // Each Embrace adds +20 self-damage -> +40 (Scream Tail) or +60 (Drifloon) attack damage!
 // Also accounts for: (1) Embrace-funded retreat out of a trapped Psychic starter,
 // (2) Munkidori Adrena-Brain (+30 heal & +30 opponent dmg reach), and (3) safe backup bench attacker prep!
 if(selfDamage>0){
  const opp=g.p(1-seat);
  const availPsychic=p.discard.filter(c=>def(c).basic&&def(c).energy==='P').length;
  const activeRetreatCost=p.active?g.retreatCost(p.active):0;
  const activeRetreatNeed=p.active?Math.max(0,activeRetreatCost-g.energyCount(p.active)):0;
  const canEmbraceRetreat=Boolean(
   p.active&&!p.flags.retreated&&activeRetreatNeed>0&&top(p.active).type==='P'
   &&p.active.damage+selfDamage*activeRetreatNeed<g.maxHP(p.active)
   &&availPsychic>=activeRetreatNeed
  );
  // 1) Embrace onto a trapped Psychic Active to pay retreat into a ready or Embrace-powered bench attacker!
  if(isActive&&canEmbraceRetreat&&threatBefore<100){
   const remPsychic=availPsychic-activeRetreatNeed;
   const benchHasAttacker=p.bench.some(b=>{
    if(teacherAttackThreat(g,seat,b)>threatBefore+40)return true;
    if(remPsychic>=1&&top(b).type==='P'){
     const bGap=bestEnergyGap(g,b);
     if(bGap>0&&bGap<=remPsychic&&b.damage+selfDamage*bGap<g.maxHP(b))return true;
     if(isSelfDamageScaler(top(b))&&remPsychic>=2&&b.damage+selfDamage*2<g.maxHP(b))return true;
    }
    return false;
   });
   if(benchHasAttacker)return 215;
  }

  if(isSelfDamageScaler(top(m))){
   const availForMon=isActive?availPsychic:(canSwitchToBenchNow(g,seat,m)?availPsychic:Math.max(0,availPsychic-activeRetreatNeed));
   const hasUnusedAdrena=inPlay(p).some(x=>g.abilityEffect(x)==='adrena'&&x.used!==g.s.turn&&g.provides(x,'D'));
   const adrenaHealBonus=hasUnusedAdrena?30:0;
   const maxSafeEmbraces=Math.min(availForMon,Math.floor((g.maxHP(m)-m.damage+adrenaHealBonus-10)/selfDamage));
   const canSwitch=isActive||canSwitchToBenchNow(g,seat,m)||canEmbraceRetreat;
   if(maxSafeEmbraces>0&&canSwitch&&opp.active){
    const fullSim=cloneGame(g,seat),fullMon=fullSim.mon(m.id,seat);
    if(fullMon){
     const safeNow=Math.min(availForMon,Math.floor((g.maxHP(m)-m.damage-10)/selfDamage));
     for(let k=0;k<safeNow;k++){
      fullMon.energies.push(structuredClone(energy));
      fullMon.damage+=selfDamage;
     }
     const fullThreat=teacherAttackThreat(fullSim,seat,fullMon)+(hasUnusedAdrena?30:0);
     const activeThreat=p.active?teacherAttackThreat(g,seat,p.active):0;
     const isScream=top(m).attacks?.some(a=>a.effect==='scream');
     const curPlanView=planningView(g,seat,m);
     const curAtk=activeAttackInfo(curPlanView,seat);
     const fullPlanView=planningView(fullSim,seat,fullMon);
     const fullAtk=activeAttackInfo(fullPlanView,seat);
     const adrenaReachesKO=hasUnusedAdrena&&!curAtk.ko&&fullAtk.bestDamage+30>=Math.max(0,g.maxHP(opp.active)-opp.active.damage);
     const alreadyMaxKO=gapBefore===0&&curAtk.useful&&curAtk.ko&&!adrenaReachesKO
      &&(curAtk.gameWinning||curAtk.guaranteedPrizes>=fullAtk.guaranteedPrizes)
      &&(!isScream||!inPlay(opp).some(t=>{
       const rem=Math.max(0,g.maxHP(t)-t.damage);
       return rem>curAtk.bestDamage&&rem<=fullAtk.bestDamage+adrenaHealBonus&&(top(t).ex||ACTIVE_ENGINE_ABILITIES.has(top(t).ability?.effect));
      }));
     if(alreadyMaxKO)return -30;
     if((fullThreat>threatBefore+20||adrenaReachesKO)&&(isActive||fullThreat>activeThreat+25||fullAtk.ko||adrenaReachesKO)){
      return (isActive?265:235)+Math.min(80,fullThreat/6)+(adrenaReachesKO?40:0);
     }
    }
   }
  }

  // 2) Safe backup bench Psychic attacker prep (e.g. Gardevoir ex, Jellicent ex, Lillie's Clefairy, Munkidori)
  // when we have surplus discard Psychics (>= 2), safe HP headroom, and it brings the attacker within <= 1 energy of attacking!
  if(!isActive&&!isSelfDamageScaler(top(m))&&gapBefore>0&&gapAfter<gapBefore&&gapAfter<=1&&availPsychic>=2&&m.damage+selfDamage<=g.maxHP(m)-60){
   const isRealPsychicAttacker=(top(m).attacks||[]).some(a=>(a.damage||0)>=100||STRONG_ATTACK_EFFECTS.has(a.effect));
   if(isRealPsychicAttacker){
    return 145+Math.min(45,matchupBonus*0.4)+(gapAfter===0?35:0);
   }
  }
 }

 // Multi-charge accelerators (Jolt Charge, Overvolt, Electric Generator, Burning Charge):
 // 1) Never dump Jolt Charge energies onto 30-HP active Joltik itself when bench attackers exist!
 // 2) Avoid dumping G/L energy onto support exs whose attacks require an unprovided color (e.g. Lillie's Clefairy PC)!
 if(multiCharge&&!fromHand){
  if(isActive&&top(m).attacks?.some(a=>a.effect==='joltCharge')&&p.bench.some(b=>top(b).ex||top(b).hp>=100)){
   return -120;
  }
  const eCol=def(energy).energy;
  if(eCol==='G'||eCol==='L'){
   const usesThisOrColorlessOnly=(top(m).attacks||[]).some(a=>{
    const cost=[...g.attackCost(m,a)];
    const pool=g.energyPool(m);
    for(const t of cost.filter(x=>x!=='C')){
     const i=pool.indexOf(t);
     if(i>=0)pool.splice(i,1);
     else if(t!==eCol&&t!=='G'&&t!=='L'&&!(top(m).key==='pikachu'&&t==='M'))return false;
    }
    return true;
   });
   if(!usesThisOrColorlessOnly&&gapAfter>0)return -95;
  }
 }

 // Check if attaching unlocks an immediate attack on a bench mon we can switch into this turn.
 if(unlocksAttack&&isActive){
  // If active is a low-ceiling 1-prize basic/support (non-KO, threatAfter < 100 like Fan Rotom 70 / Noctowl 60)
  // and a real main attacker (ex / Eevee / matchup attacker) on bench can make progress with this energy,
  // avoid starving the main attacker just to hit for 60-70!
  const isWeakPivot=!top(m).ex&&threatAfter<100;
  if(isWeakPivot&&!multiCharge){
   const betterBench=p.bench.some(b=>{
    if(!(top(b).stage>0||top(b).ex)&&!['eevee','eeveeEx'].includes(top(b).key))return false;
    const bAfter=hypotheticalWithEnergy(g,seat,b,energy,{fromHand}),bMon=bAfter.mon(b.id,seat);
    if(canSwitchToBenchNow(g,seat,b)&&bestEnergyGap(bAfter,bMon)===0&&teacherAttackThreat(bAfter,seat,bMon)>=threatAfter)return true;
    // Also defer if bench main attacker (ex / Eevee) needs this energy and reduces its gap!
    return (top(b).ex||['eevee','eeveeEx'].includes(top(b).key))&&teacherAttachmentBase(g,seat,b,energy)>=55&&bestEnergyGap(bAfter,bMon)<bestEnergyGap(g,b);
   });
   if(betterBench)return 115+Math.min(25,threatAfter/6);
  }
  const isBasicPivot=!top(m).ex&&top(m).stage===0;
  if(isBasicPivot){
   const betterBench=p.bench.some(b=>{
    if(!(top(b).stage>0||top(b).ex)||!canSwitchToBenchNow(g,seat,b))return false;
    const bAfter=hypotheticalWithEnergy(g,seat,b,energy,{fromHand}),bMon=bAfter.mon(b.id,seat);
    return bestEnergyGap(bAfter,bMon)===0&&teacherAttackThreat(bAfter,seat,bMon)>=threatAfter;
   });
   if(betterBench)return 220+Math.min(40,threatAfter/8);
  }
  return 260+Math.min(80,threatAfter/6)+Math.min(40,matchupBonus*0.35);
 }
 if(unlocksAttack&&!isActive){
  const canSwitch=canSwitchToBenchNow(g,seat,m);
  return (canSwitch?230:185)+Math.min(60,threatAfter/8)+Math.min(45,matchupBonus*0.4);
 }

 // Check if m can evolve from hand right now and this energy unlocks that evolution's attack!
 const handEvo=p.hand.find(c=>def(c).kind==='pokemon'&&(def(c).from===top(m).name||(g.abilityEffect(m)==='rainbowDNA'&&def(c).ex&&def(c).from==='伊布'))&&monCanEvolveNow(g,seat,m));
 if(handEvo&&base>0){
  const evoBase=teacherAttachmentBase(g,seat,m,energy);
  const evoMatchup=matchupAttackerBonus(g,seat,def(handEvo),m);
  if(evoBase>=90)return 180+Math.min(50,evoBase/3)+Math.min(45,evoMatchup*0.4);
 }

 // Retreat unlock when active cannot attack well and a bench mon is ready to attack!
 if(unlocksRetreat){
  return bestBenchForRetreat>=500?225:175;
 }

 // Ability unlock (e.g. Munkidori Adrena-Brain with Dark energy).
 if(g.abilityEffect(m)==='adrena'&&def(energy).energy==='D'&&!g.provides(m,'D')){
  return inPlay(p).some(x=>x.damage>0)?165:125;
 }

 // Jet Energy switches bench attacker directly into active!
 if(energy.key==='jet'&&!isActive){
  const jetView=cloneGame(after,seat);
  jetView.switchTo(jetView.p(seat),m.id);
  const jetThreat=teacherAttackThreat(jetView,seat,jetView.p(seat).active);
  if(jetThreat>threatBefore+30||activeUnlocksBenchEngine(g,seat,m))return 240+Math.min(60,jetThreat/8);
 }

 // Self-damage energy acceleration (Psychic Embrace is unlimited per turn and costs 20 HP):
 // avoid pre-damaging bench Pokemon that cannot actually become a stronger attacker this turn.
 if(selfDamage>0){
  const hasReadyAdrena=inPlay(p).some(x=>g.abilityEffect(x)==='adrena'&&x.used!==g.s.turn&&g.provides(x,'D'));
  const totalOwnDmg=inPlay(p).reduce((acc,x)=>acc+x.damage,0);
  const feedsAdrena=hasReadyAdrena&&totalOwnDmg<30&&g.maxHP(m)-(m.damage+selfDamage)>=60;
  if(!isActive){
   const discardPsychicCount=p.discard.filter(c=>def(c).basic&&def(c).energy==='P').length;
   const canSwitch=canSwitchToBenchNow(g,seat,m);
   const activeThreat=p.active?teacherAttackThreat(g,seat,p.active):0;
   const canReachBetterBenchAttack=canSwitch&&gapBefore>0&&discardPsychicCount>=gapBefore&&base>0&&(threatAfter>activeThreat+30||base>activeThreat);
   if(!canReachBetterBenchAttack)return feedsAdrena?45:-30;
  }else if(gapAfter>=gapBefore&&base<25){
   return feedsAdrena?45:-30;
  }
 }

 // Per-attack high-ceiling charging (#5: e.g. Flareon ex Carnelian RWL 280, Iron Hands Amp LCCC, Pikachu GLM 300)
 // and future-evolution colored energy setup (#4: e.g. Fire/Grass/Water onto Eevee or Fire onto Dreepy).
 if(selfDamage===0&&!handScaler){
  const curBestReadyDmg=Math.max(0,...(top(m).attacks||[]).filter(a=>energyGap(g,m,a)===0).map(a=>a.damage||0));
  let strongerAtkScore=0;
  for(const a of top(m).attacks||[]){
   const oldG=energyGap(g,m,a),newG=energyGap(after,afterMon,a);
   const isHighValueAtk=(a.damage||0)>=Math.max(160,curBestReadyDmg+60)||['phantom','bellowingThunder','makeRain','amp','torrentialPump','greenStorm','burningCharge','unifiedBeatdown'].includes(a.effect);
   if(newG<oldG&&isHighValueAtk){
    const stepBase=newG===0?210:newG===1?155:multiCharge?140:115;
    strongerAtkScore=Math.max(strongerAtkScore,stepBase+Math.min(25,(a.damage||0)/15)+matchupBonus*0.6);
   }
  }
  let evoColoredScore=0;
  const eColor=def(energy).energy;
  if(eColor&&eColor!=='C'){
   for(const key of monEvolutionGoals(g,seat,m)){
    if(key===null)continue;
    const evoDef=CARDS[key];
    if(!evoDef)continue;
    const evoMatchup=matchupAttackerBonus(g,seat,evoDef,m);
    for(const a of evoDef.attacks||[]){
     const isMainAtk=(a.damage||0)>=120||STRONG_ATTACK_EFFECTS.has(a.effect);
     if(!isMainAtk)continue;
     const costStr=a.cost||'';
     if(eColor!=='*'&&!costStr.includes(eColor))continue;
     const beforeEvo=planningView(g,seat,m,null,key),afterEvo=planningView(g,seat,m,energy,key);
     const oldG=energyGap(beforeEvo,beforeEvo.p(seat).active,a);
     const newG=energyGap(afterEvo,afterEvo.p(seat).active,a);
     if(newG<oldG){
      evoColoredScore=Math.max(evoColoredScore,(newG===0?165:newG===1?145:120)+Math.min(20,(a.damage||0)/15)+evoMatchup*0.45);
     }
    }
   }
  }
  const progressiveSetup=Math.max(strongerAtkScore,evoColoredScore);
  if(progressiveSetup>0)return progressiveSetup;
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
  return handScaler?-15:Math.max(15,Math.min(75,base*0.45+matchupBonus*0.4));
 }
 // gapAfter === 1 (one energy away from attacking next turn): decent bench setup.
 // In hand-energy-scaler decks, do NOT burn basic energy ammo on a non-matching bench attack!
 if(gapAfter===1&&gapBefore>1){
  return handScaler&&!top(m).attacks.some(a=>a.effect==='makeRain')?-15:95+Math.min(40,base/4)+matchupBonus*0.35;
 }
 // In hand-energy-scaler decks, basic energy in hand is damage ammo; don't burn it on zero-threat bench moves.
 if(handScaler&&threatAfter===0)return -15;
 return Math.min(80,base*0.6)+matchupBonus*0.25;
}

// Conservative valuation for an energy attachment whose color is genuinely unknown:
// only credits Colorless ('C') gap reduction, retreat unlock, or total-energy scaling,
// without fabricating a specific energy color.
function unknownEnergyAttachmentValue(g,seat,m){
 const p=g.p(seat),c=top(m),isActive=p.active?.id===m.id;
 let bestColorlessHelp=0;
 let scalesWithTotalEnergy=false;
 for(const a of c.attacks||[]){
  const cost=[...g.attackCost(m,a)];
  const pool=g.energyPool(m);
  let missingColored=0;
  for(const t of cost.filter(x=>x!=='C')){
   let i=pool.indexOf(t);if(i<0)i=pool.indexOf('*');
   if(i<0)missingColored++;else pool.splice(i,1);
  }
  const missingColorless=Math.max(0,cost.filter(x=>x==='C').length-pool.length);
  if(missingColorless>0){
   const totalGapAfter=missingColored+missingColorless-1;
   const val=totalGapAfter===0?160+(isActive?30:0):totalGapAfter===1?90:40;
   bestColorlessHelp=Math.max(bestColorlessHelp,val+Math.min(40,(a.damage||0)/5));
  }
  if(['landThunder','powerPress'].includes(a.effect))scalesWithTotalEnergy=true;
 }
 if(bestColorlessHelp>0)return bestColorlessHelp;
 if(isActive&&!p.flags.retreated&&g.energyCount(m)<g.retreatCost(m)&&g.energyCount(m)+1>=g.retreatCost(m)){
  const bestBench=Math.max(0,...p.bench.map(x=>teacherAttackThreat(g,seat,x)));
  if(bestBench>teacherAttackThreat(g,seat,m)+40)return 120;
 }
 if(scalesWithTotalEnergy)return 35;
 if(!c.ex&&c.stage===0&&g.energyOK(m,'C'.repeat(g.retreatCost(m))))return -45;
 return 5;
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
 const effPrizes=canKO?Math.max(prizeVal,atk.guaranteedPrizes||prizeVal):prizeVal;
 const winsGame=canKO&&(atk.gameWinning||p.prizes.length<=effPrizes);
 if(winsGame)return 5000+effPrizes*100;

 let score=0;
 if(canKO)score+=600*effPrizes;
 else if(prizeVal>=2)score+=140;

 // Engine / utility ability value (universal across all decks).
 const ab=c.ability?.effect;
 if(ab&&ACTIVE_ENGINE_ABILITIES.has(ab)){
  score+=canKO?400:250;
 }else if(ab&&ENGINE_ABILITIES.has(ab)){
  score+=canKO?260:160;
 }
 // Item-locking / stall threats (Budew, Jellicent ex) are high-priority KO targets.
 if((c.attacks||[]).some(a=>a.effect==='itemlock')||ab==='seaCurse'){
  score+=canKO?220:90;
 }
 // Energy investment & opponent threat.
 const oppThreat=teacherAttackThreat(g,1-seat,m);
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
 // When promoting after an opponent KO (!isMyTurn), construct a no-draw next-turn state
 // (advancing turn counters and resetting per-turn flags) so Turn-1 attack/evolution locks
 // and previous-turn flags do not distort next-turn evaluation of known hand resources.
 const evalGame=isMyTurn?g:nextTurnView(g,seat);
 const evalP=evalGame.p(seat);
 const evalM=evalGame.mon(m.id,seat)||m;
 const promotedEval=planningView(evalGame,seat,evalM);
 const threat=teacherAttackThreat(evalGame,seat,evalM);
 const oppPrizes=opp.prizes.length;
 const retreat=g.retreatCost(m);
 const isEx=Boolean(c.ex);

 // Check if m can unlock an attack via an energy already in hand (respecting real play legality, e.g. aceCancel).
 const oppActive=opp.active,oppActivePrizes=oppActive&&top(oppActive).ex?2:1;
 const promotedAtk=oppActive?activeAttackInfo(promotedEval,seat):{useful:false,ko:false,gameWinning:false,guaranteedPrizes:0};
 const unlockFromHand=Boolean(oppActive)&&!evalP.flags.energy&&evalP.hand.some(card=>def(card).kind==='energy'&&allowed(promotedEval,{type:'play',id:card.id})&&teacherAttachmentValue(promotedEval,seat,promotedEval.p(seat).active,card,evoIndex)>=220);
 const effectiveThreat=threat>0?threat:unlockFromHand?260:0;

 // Immediate game-winning or extra-prize KO attacker (e.g. Iron Hands Amp +1 prize) on our turn wins!
 if(isMyTurn&&promotedAtk.useful&&promotedAtk.gameWinning)return 4200+promotedAtk.guaranteedPrizes*200+effectiveThreat;
 if(isMyTurn&&effectiveThreat>=500&&p.prizes.length<=oppActivePrizes)return 4000+effectiveThreat;
 if(isMyTurn&&promotedAtk.useful&&promotedAtk.ko&&promotedAtk.guaranteedPrizes>oppActivePrizes){
  return 2600+promotedAtk.guaranteedPrizes*300+effectiveThreat;
 }

 // Next-turn evolution lookahead when promoting after opponent KO (!isMyTurn):
 // strictly separate KNOWN in-hand resources (evolution + energy already in hand) from possible deck evolutions.
 let knownEvoThreat=0,potentialStage1Bonus=0;
 if(!isMyTurn&&oppActive){
  const handEnergies=evalP.hand.filter(card=>def(card).kind==='energy'&&allowed(promotedEval,{type:'play',id:card.id}));
  const uniqueHandEnergies=[...new Map(handEnergies.map(e=>[e.key,e])).values()];
  const hasCandy=evalP.hand.some(card=>card.key==='candy');
  const nextActive=promotedEval.p(seat).active;
  const knownEvoKeys=new Set();
  for(const card of evalP.hand){
   const dc=def(card);
   if(dc.kind!=='pokemon'||dc.stage<=0)continue;
   if(promotedEval.canEvolve(nextActive,card))knownEvoKeys.add(card.key);
   if(hasCandy&&promotedEval.canCandy(nextActive,card))knownEvoKeys.add(card.key);
  }
  for(const evoKey of knownEvoKeys){
   const v0=planningView(evalGame,seat,evalM,null,evoKey);
   knownEvoThreat=Math.max(knownEvoThreat,teacherAttackThreat(v0,seat,v0.p(seat).active));
   for(const e of uniqueHandEnergies){
    const ve=planningView(evalGame,seat,evalM,e,evoKey);
    knownEvoThreat=Math.max(knownEvoThreat,teacherAttackThreat(ve,seat,ve.p(seat).active));
   }
  }
  if(knownEvoThreat===0&&c.stage===1&&(evoIndex.byFrom.get(c.name)||[]).length>0){
   let bestDeckEvoThreat=0;
   for(const evoKey of evoIndex.byFrom.get(c.name)||[]){
    const v0=planningView(evalGame,seat,evalM,null,evoKey);
    bestDeckEvoThreat=Math.max(bestDeckEvoThreat,teacherAttackThreat(v0,seat,v0.p(seat).active));
    for(const e of uniqueHandEnergies){
     const ve=planningView(evalGame,seat,evalM,e,evoKey);
     bestDeckEvoThreat=Math.max(bestDeckEvoThreat,teacherAttackThreat(ve,seat,ve.p(seat).active));
    }
   }
   if(bestDeckEvoThreat>=500)potentialStage1Bonus=75;
   else if(bestDeckEvoThreat>=70)potentialStage1Bonus=30;
  }
 }

 let score=effectiveThreat;
 if(!isMyTurn&&knownEvoThreat>0){
  score+=Math.min(320,knownEvoThreat*0.5)+(knownEvoThreat>=500?180:0);
 }else if(!isMyTurn&&potentialStage1Bonus>0){
  score+=potentialStage1Bonus;
 }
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
  const sameNameCount=inPlay(p).filter(x=>top(x).name===c.name).length;
  // Don't sacrifice a sole passive draw/search engine if a non-engine 1-prize wall exists.
  if(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect)&&effectiveThreat===0&&knownEvoThreat===0){
   score-=sameNameCount<=1?85:20;
  }
  // Protect scarce Stage-2 evolution starters (e.g. sole Ralts/Dreepy/Charmander) when a disposable 1-prize wall exists.
  if(effectiveThreat===0&&knownEvoThreat===0&&!isEx&&c.stage===0&&(evoIndex.stage2ByBasic.get(c.name)||[]).length>0){
   const lineCount=inPlay(p).filter(x=>x.stack.some(s=>def(s).name===c.name)).length;
   const hasDisposableWall=p.bench.some(b=>{
    if(b.id===m.id)return false;
    const bc=top(b);
    return !bc.ex&&!(bc.stage===0&&(evoIndex.stage2ByBasic.get(bc.name)||[]).length>0)&&!(bc.ability?.effect&&ENGINE_ABILITIES.has(bc.ability.effect));
   });
   if(hasDisposableWall)score-=lineCount<=1?110:25;
  }
 }else{
  score-=retreat*25;
  if(activeUnlocksBenchEngine(g,seat,m))score+=220;
 }
 score+=Math.min(140,hp/3);
 return score;
}

// Principle 5: Universal card valuation for ANY deck/discard search.
function searchCardValue(g,seat,card,evoIndex,pickedKeys=new Set(),opts={}){
 const p=g.p(seat),opp=g.p(1-seat),c=def(card),key=card.key;
 if(!c)return 0;
 const {directToBench=false,isRecovery=false}=opts||{};
 const handKeys=new Set(p.hand.map(x=>x.key));
 const boardNames=new Set(inPlay(p).map(m=>top(m).name));
 const atk=activeAttackInfo(g,seat);
 const oppActive=opp.active,oppRem=oppActive?Math.max(0,g.maxHP(oppActive)-oppActive.damage):0;

 // 1) Pokemon search valuation
 if(c.kind==='pokemon'){
  const mBonus=matchupAttackerBonus(g,seat,c);
  // Direct evolution for an in-play Pokemon right now!
  if(c.stage>0){
   const canEvoNow=canEvolveCardIntoField(g,seat,c);
   const hasPreInPlay=inPlay(p).some(m=>top(m).name===c.from||(g.abilityEffect(m)==='rainbowDNA'&&c.ex&&c.from==='伊布'));
   const alreadyInHand=handKeys.has(key)||pickedKeys.has(key);
   const isEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect));
   const isStrongAttacker=(c.attacks||[]).some(a=>(a.damage||0)>=100||STRONG_ATTACK_EFFECTS.has(a.effect));
   const hasTeraOnBoard=inPlay(p).some(m=>top(m).tera);
   const isJewel=c.ability?.effect==='jewelSearch';
   // Jewel Search (Noctowl): huge priority when Tera is already on board OR Turn-1 Fan Call prep;
   // on Turn 2+ WITHOUT a Tera Pokemon on board, do NOT fetch Noctowl over an actual Tera/attacker!
   const jewelAdj=isJewel?(hasTeraOnBoard?65:p.turns<=1?55:-110):0;
   // Prioritize missing core Stage-2 engine (e.g. Gardevoir ex when Kirlia/Ralts is in play without Gardevoir ex yet).
   const missingCoreEngine=isEngine&&!boardNames.has(c.name)?45:0;
   if(canEvoNow&&!alreadyInHand)return 240+(isEngine?60:0)+(isStrongAttacker?50:0)+jewelAdj+missingCoreEngine+mBonus*0.5;
   if(hasPreInPlay&&!alreadyInHand)return 170+(isEngine?40:0)+(isStrongAttacker?35:0)+jewelAdj+missingCoreEngine+mBonus*0.4;
   if(canEvoNow)return 110+jewelAdj*0.5+mBonus*0.25;
   return 40+(isEngine?20:0)+mBonus*0.2;
  }
  // Basic Pokemon valuation: evolution line importance + missing-line diversity!
  const desc=lineDescendants(c,evoIndex);
  const deckCount=(p.deckList?.[key]||0);
  const onBoardCount=inPlay(p).filter(m=>m.stack.some(s=>s.key===key)||top(m).key===key||top(m).name===c.name).length+(pickedKeys.has(key)?1:0);
  const lineHasEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect))||desc.some(d=>d.ability?.effect&&ENGINE_ABILITIES.has(d.ability.effect));
  const lineHasAttacker=desc.some(d=>(d.attacks||[]).some(a=>(a.damage||0)>=100||STRONG_ATTACK_EFFECTS.has(a.effect)))||(c.attacks||[]).some(a=>(a.damage||0)>=120||STRONG_ATTACK_EFFECTS.has(a.effect));

  // Never search a duplicate Fan Rotom once one is already on board (Fan Call is Turn-1 once per game!).
  if(c.ability?.effect==='fanCall'&&onBoardCount>=1)return -25;

  let score=55+mBonus*0.55;
  if(desc.length>0)score+=75; // Real evolution line in deck!
  if(lineHasEngine)score+=60;
  if(lineHasAttacker)score+=60;
  score+=Math.min(4,deckCount)*12;
  // Turn-1 Fan Rotom (Fan Call) and early Joltik (Jolt Charge) starter bonuses!
  if(c.ability?.effect==='fanCall'&&p.turns<=1&&!p.flags.fanCall&&onBoardCount===0)score+=110;
  if((c.attacks||[]).some(a=>a.effect==='joltCharge')&&onBoardCount===0&&p.turns<=2)score+=95;
  // Missing-line diversity bonus: allow 2nd Hoothoot for Double Noctowl engine (only penalize 3rd+!),
  // while keeping 0-on-board core lines highest priority.
  const isJewelLine=desc.some(d=>d.ability?.effect==='jewelSearch');
  const hasTeraDeck=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.tera);
  if(onBoardCount===0&&(desc.length>0||lineHasAttacker))score+=65;
  else if(onBoardCount===1&&desc.length>0&&deckCount>=3&&!isJewelLine)score+=30;
  else if(onBoardCount===1&&isJewelLine)score+=(hasTeraDeck?15:-35);
  else if(onBoardCount>=2)score-=45;
  // Don't bench fragile 2-prize support ex when bench is tight or opponent is near winning.
  if(c.ex&&desc.length===0&&!lineHasAttacker&&opp.prizes.length<=2)score-=110;
  // Separate hand-played ETB ability value (e.g. Hawlucha Flying Entry): direct-to-bench skips the trigger!
  if(c.ability?.effect==='entry'){
   if(directToBench)score-=35;
   else if(opp.bench.some(b=>!g.protectedEffect(b))){
    const koAny=opp.bench.some(b=>!g.protectedEffect(b)&&Math.max(0,g.maxHP(b)-b.damage)<=10);
    score+=koAny?120:30;
   }
  }
  return score;
 }

 // 2) Energy card valuation (prioritize main-attacker colored energy & avoid redundant picks!)
 if(c.kind==='energy'){
  const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
  const hasEmbraceInDeck=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
  const hasUnusedTealDance=inPlay(p).some(m=>g.abilityEffect(m)==='tealDance'&&m.used!==g.s.turn);
  if(isRecovery&&p.flags.energy){
   if(hasEmbraceInDeck&&c.basic&&c.energy==='P'&&!handScaler)return -45;
   if(handScaler&&c.basic)return 140;
   if(hasUnusedTealDance&&c.basic&&c.energy==='G')return 140;
   return -10;
  }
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

 // 4) Stadium valuation (never pick duplicate stadium in multi-pick like Jewel Search!)
 if(c.kind==='stadium'){
  if(pickedKeys.has(key))return -120;
  const sameInPlay=g.s.stadium?.card?.key===key;
  if(sameInPlay)return 5;
  const alreadyInHand=handKeys.has(key);
  const dupPen=alreadyInHand?-80:0;
  if(key==='grounds'&&hasFestivalInPlay(g,seat))return 255+dupPen;
  if(key==='grandTree'&&inPlay(p).some(m=>top(m).stage===0&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).length>0))return 240+dupPen;
  if(key==='areaZero'&&inPlay(p).some(m=>top(m).tera)&&(p.bench.length>=4||inPlay(p).some(m=>top(m).key==='terapagos')))return 205+dupPen;
  if(key==='perilousJungle'&&hasPoisonEngine(g,seat)&&opp.active&&top(opp.active).type!=='D')return 160+dupPen;
  if(g.s.stadium&&g.s.stadium.owner!==seat)return 135+dupPen;
  return 75+dupPen;
 }

 // 5) Rare Candy: ONLY valuable if we have (or can evolve) a real Stage-2 line!
 if(key==='candy'){
  const hasStage2InHand=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2&&inPlay(p).some(m=>monCanEvolveNow(g,seat,m)&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).includes(x.key)));
  if(hasStage2InHand)return 225;
  const hasAnyStage2LineInPlay=inPlay(p).some(m=>(evoIndex.stage2ByBasic.get(top(m).name)||[]).length>0);
  return hasAnyStage2LineInPlay?45:-30;
 }

 // 6) Multi-energy search / recovery items (and Crispin/Lana when supporter is still available)
 const alreadyPickedSupporter=[...pickedKeys].some(k=>CARDS[k]?.kind==='supporter');
 const hasStrongSupporterInHand=!p.flags.supporter&&p.hand.some(x=>['crispin','boss','briar','research','iono','lillie','kieran','sada'].includes(x.key));
 if(ENERGY_SEARCH_CARDS.has(key)&&(c.kind!=='supporter'||!p.flags.supporter)){
  const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
  const handBasic=p.hand.filter(x=>def(x).basic).length;
  const activeGap=p.active?bestEnergyGap(g,p.active):0;
  if(key==='crispin'){
   if(alreadyPickedSupporter||handKeys.has('crispin'))return 45;
   // Crispin accelerates 1 free Basic energy to board + 1 to hand (2 energies if manual attach open!):
   // Huge priority in Eevee Box / multi-color Tera decks when an attacker needs 1-2 energies for same-turn attack!
   const needsAccel=inPlay(p).some(m=>{
    const gap=bestEnergyGap(g,m);
    return gap>=1&&gap<=(p.flags.energy?1:2)&&(top(m).ex||top(m).tera||(top(m).attacks||[]).some(a=>(a.damage||0)>=120));
   });
   if(needsAccel)return 255+(hasStrongSupporterInHand?-60:0);
   if(activeGap>0)return 215+(hasStrongSupporterInHand?-60:0);
   return 135+(hasStrongSupporterInHand?-50:0);
  }
  if(key==='energypro')return 240;
  if(handScaler&&handBasic<=4)return 200;
  if(activeGap>0&&!p.flags.energy)return 190;
  return 110;
 }
 if(ENERGY_RECOVERY_CARDS.has(key)&&(c.kind!=='supporter'||!p.flags.supporter)){
  const recVal=teacherRecoveryValue(g,seat,card);
  if(recVal>=200)return 205;
  if(recVal>0)return 135;
  return 10;
 }

 // 6b) Same-turn Switch / Prime Catcher boost for Jewel Search when a bench attacker is charged (or Crispin will charge it)
 // and Active cannot attack!
 if((key==='switch'||key==='prime')&&!handKeys.has(key)&&!pickedKeys.has(key)){
  const activeCantHit=!p.active||teacherAttackThreat(g,seat,p.active)===0;
  const benchReadyOrNear=p.bench.some(b=>{
   const gap=bestEnergyGap(g,b);
   return gap===0||(gap<=2&&(pickedKeys.has('crispin')||handKeys.has('crispin')||!p.flags.energy));
  });
  if(activeCantHit&&benchReadyOrNear)return key==='prime'?250:225;
 }

 // 7) Bench setup / Pokemon search items
 if(BENCH_BALL_CARDS.has(key)){
  if(p.bench.length<3)return 185;
  if(p.bench.length<g.benchLimit(p))return 105;
  return 10;
 }
 if(SEARCH_ITEM_CARDS.has(key))return 145;

 // 8) Retreat Tools (Balloon, Rescue Board, Future Booster) & High-Synergy Tools
 if(isRetreatTool(c)){
  const activeStuck=p.active&&!p.active.tool&&g.retreatCost(p.active)>=1&&teacherAttackThreat(g,seat,p.active)===0;
  if(activeStuck)return 195;
  if(inPlay(p).some(m=>!m.tool&&g.retreatCost(m)>=2))return 125;
  return 75;
 }
 if(key==='ancientBooster'){
  if(inPlay(p).some(m=>!m.tool&&top(m).ability?.effect==='toxicPowder'))return 235;
  if(inPlay(p).some(m=>!m.tool&&top(m).ancient))return 145;
  return 40;
 }
 if(key==='bindingMochi'){
  if(hasPoisonEngine(g,seat)&&inPlay(p).some(m=>!m.tool&&top(m).attacks?.some(a=>a.effect==='gutsSwing')))return 205;
  return hasPoisonEngine(g,seat)?135:25;
 }
 if(key==='braveryCharm'||key==='luxuriousCape'){
  const hasEmbrace=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
  if(hasEmbrace&&inPlay(p).some(m=>!m.tool&&isSelfDamageScaler(top(m))))return 215;
  if(key==='braveryCharm'&&inPlay(p).some(m=>!m.tool&&top(m).attacks?.some(a=>a.effect==='amp')))return 160;
 }
 if(isHpTool(c))return inPlay(p).some(m=>!m.tool&&toolTargetValue(g,seat,m,card,evoIndex)>=120)?135:85;
 if(c.kind==='tool'&&(key==='sparklingCrystal'||c.text?.includes('「太晶」宝可梦'))){
  if(!inPlay(p).some(m=>!m.tool&&top(m).tera))return 40;
  // Huge boost in Jewel Search when Sparkling Crystal unlocks a same-turn Tera attack (Flareon/Leafeon/Wellspring/Terapagos)!
  const unlocksTera=inPlay(p).some(m=>!m.tool&&top(m).tera&&bestEnergyGap(g,m)>=1&&bestEnergyGap(g,m)<=(p.flags.energy?1:2)+(pickedKeys.has('crispin')||handKeys.has('crispin')?1:0));
  return unlocksTera?235:180;
 }
 if(key==='counterGain'){
  return p.prizes.length>opp.prizes.length&&inPlay(p).some(m=>!m.tool&&bestEnergyGap(g,m)>0)?165:50;
 }
 if(TM_TOOL_KEYS.has(key)){
  return inPlay(p).some(m=>!m.tool&&tmUsableOnTargetThisTurn(g,seat,m,card,evoIndex))?140:20;
 }

 // 9) Gust Supporters / Items when winning or high value
 if(GUST_CARDS.has(key)){
  const catcherBlocked=key==='catcher'&&p.prizes.length<=opp.prizes.length;
  const canUse=!catcherBlocked&&(c.kind!=='supporter'||!p.flags.supporter);
  const bestBench=Math.max(-1000,...opp.bench.map(m=>opponentTargetValue(g,seat,m)));
  const actVal=opponentTargetValue(g,seat,oppActive);
  if(canUse&&bestBench>=4000)return 480;
  if(canUse&&bestBench>actVal+220)return 195;
  if(catcherBlocked)return 25;
  if(c.kind==='supporter'&&p.flags.supporter){
   if(bestBench>=4000)return 120;
   if(opp.prizes.length<=2)return 95;
  }
  return 70;
 }

 // 10) Supporters: distinguish direct draw supporters from tutor/utility supporters.
 // Avoid picking 2 Supporters in a single multi-pick (e.g. Jewel Search picking Crispin + Boss when only 1 Supporter
 // can be played this turn — pick 1 Supporter + 1 playable Item/Tool/Stadium for same-turn attack instead!).
 if(c.kind==='supporter'){
  if(pickedKeys.has(key))return -120;
  if(key==='briar'){
   if(opp.prizes.length!==2)return -40;
   return (!p.flags.supporter&&!alreadyPickedSupporter&&inPlay(p).some(m=>top(m).tera))?225:70;
  }
  const isDrawSupporter=DRAW_SUPPORTER_CARDS.has(key);
  const dupSupPen=(!p.flags.supporter&&(alreadyPickedSupporter||hasStrongSupporterInHand))?-105:0;
  if(!p.flags.supporter&&p.hand.length<=4)return (isDrawSupporter?185:155)+dupSupPen;
  if(!p.flags.supporter)return (isDrawSupporter?125:115)+dupSupPen;
  const hasNextTurnDrawSupporter=p.hand.some(x=>DRAW_SUPPORTER_CARDS.has(x.key))
   ||[...pickedKeys].some(k=>DRAW_SUPPORTER_CARDS.has(k));
  if(isDrawSupporter&&!hasNextTurnDrawSupporter&&opp.prizes.length>2)return 105;
  return isDrawSupporter?55:50;
 }

 return 45;
}

// Principle 5b: Universal discard scoring (higher = MORE willing to discard).
function teacherDiscardValue(g,seat,card,evoIndex){
 const p=g.p(seat),c=def(card),key=card.key;
 const handCount=p.hand.filter(x=>x.key===key).length;
 const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
 const hasEmbraceInDeck=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');

 if(c.kind==='energy'){
  if(!p.flags.energy&&teacherActiveEnergyUnlock(g,seat,card))return -160;
  if(handScaler&&c.basic)return -115;
  const attachVal=!p.flags.energy?Math.max(0,...inPlay(p).map(m=>teacherAttachmentValue(g,seat,m,card,evoIndex))):0;
  if(attachVal>=160)return -90;
  if(c.ace||(!c.basic&&(c.energy==='*'||key==='neoUpper'||key==='luminous'||key==='legacy'))){
   return handCount>1?5:-45;
  }
  if(hasEmbraceInDeck&&c.basic&&c.energy==='P'){
   return handCount>1||p.flags.energy||attachVal<60?55:25;
  }
  const totalHandEnergies=p.hand.filter(x=>def(x).kind==='energy').length;
  if(!p.flags.energy&&totalHandEnergies===1&&(attachVal>=90||p.hand.some(x=>x.key==='secretbox'||TM_TOOL_KEYS.has(x.key)))){
   return -60;
  }
  return 10;
 }
 if(c.kind==='pokemon'){
  if(c.stage>0){
   const matchingPre=inPlay(p).filter(m=>top(m).name===c.from).length;
   if(matchingPre===0){
    const preInHand=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).name===c.from);
    if(preInHand)return -15;
    const matchingBasic=c.stage===2&&inPlay(p).some(m=>(evoIndex.stage2ByBasic.get(top(m).name)||[]).includes(key));
    if(matchingBasic)return handCount>1?45:-25;
    return 65;
   }
   if(handCount>matchingPre)return 75; // Extra duplicate copy beyond what's on board!
   return -55;
  }
  if(p.bench.length>=g.benchLimit(p))return 70;
  if(handCount>1)return 50;
  const isEvoStarter=(evoIndex.byFrom.get(c.name)||[]).length>0||(evoIndex.stage2ByBasic.get(c.name)||[]).length>0;
  const keyBasic=Boolean(c.n||isEvoStarter||ENGINE_ABILITIES.has(c.ability?.effect)||(c.attacks||[]).some(a=>(a.damage||0)>=120));
  return keyBasic?-35:15;
 }
 if(key==='candy'){
  const hasStage2=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2);
  const hasMatchingBasic=inPlay(p).some(m=>(evoIndex.stage2ByBasic.get(top(m).name)||[]).length>0)
   ||p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===0&&(evoIndex.stage2ByBasic.get(def(x).name)||[]).length>0);
  const hasStage1=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===1);
  if(hasStage2&&hasMatchingBasic)return -85;
  if(hasStage2)return -50;
  if(hasMatchingBasic)return handCount>1?15:(hasStage1?0:-45);
  return 45;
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
 if(isHpTool(c)){
  const usableHpTool=inPlay(p).some(m=>!m.tool&&toolTargetValue(g,seat,m,card,evoIndex)>0);
  return usableHpTool&&handCount===1?-20:handCount>1?45:20;
 }
 if(ENERGY_SEARCH_CARDS.has(key))return -80;
 if(ENERGY_RECOVERY_CARDS.has(key))return p.discard.some(x=>def(x).basic)?-30:65;
 if(c.kind==='stadium'){
  if(g.s.stadium?.card?.key===key)return 75;
  return key==='grounds'&&hasFestivalInPlay(g,seat)?-70:25;
 }
 if(key==='picnic')return inPlay(p).some(m=>m.damage>=30)?10:65;
 if(c.ace&&key!=='secretbox')return handCount>1?10:-45;
 return handCount>1?45:20;
}

function stretcherValue(g,seat,evoIndex){
 const p=g.p(seat);
 const handScaler=hasHandEnergyScaler(g,seat,evoIndex);
 const hasEmbraceInDeck=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
 const hasUnusedTealDance=inPlay(p).some(m=>g.abilityEffect(m)==='tealDance'&&m.used!==g.s.turn);
 const needsDiscardFodder=p.hand.some(x=>['ultra','vessel','secretbox'].includes(x.key))&&p.hand.length<=3;
 let best=-50;
 for(const c of p.discard){
  const dc=def(c);
  if(dc.kind==='pokemon'){
   best=Math.max(best,searchCardValue(g,seat,c,evoIndex,new Set(),{isRecovery:true}));
  }else if(dc.kind==='energy'&&dc.basic){
   if(!p.flags.energy){
    const av=Math.max(0,...inPlay(p).map(m=>teacherAttachmentValue(g,seat,m,c,evoIndex)));
    best=Math.max(best,av>=160?210:av>=90?130:25);
   }else if(hasEmbraceInDeck&&dc.energy==='P'&&!handScaler){
    best=Math.max(best,-45);
   }else if(handScaler){
    best=Math.max(best,155);
   }else if(hasUnusedTealDance&&dc.energy==='G'){
    best=Math.max(best,155);
   }else if(needsDiscardFodder){
    best=Math.max(best,60);
   }else{
    best=Math.max(best,-15);
   }
  }
 }
 return best;
}

function tmUsableOnTargetThisTurn(g,seat,m,toolCard,evoIndex=null){
 const p=g.p(seat);
 if(!m||m.tool||g.s.stadium?.card?.key==='jamming')return false;
 const isActive=p.active?.id===m.id;
 let sim;
 if(isActive){
  sim=cloneGame(g,seat);
 }else{
  if(!canSwitchToBenchNow(g,seat,m))return false;
  sim=allowed(g,{type:'retreat'})?simulateRetreat(g,seat,m.id):simulateFreeSwitch(g,seat,m.id);
  if(!sim)return false;
 }
 const sp=sim.p(seat);
 if(!sp.active||sp.active.id!==m.id||sp.active.tool)return false;
 const ownThreat=teacherAttackThreat(sim,seat,sp.active);
 sp.active.tool=structuredClone(toolCard);
 const toolAtk=sim.toolAttack(sp.active);
 const utilVal=toolAtk?utilityAttackValue(sim,seat,toolAtk,evoIndex):0;
 if(utilVal<=0||ownThreat>=utilVal)return false;
 if(allowed(sim,{type:'attack',id:sp.active.id,index:99}))return true;
 if(!sp.flags.energy){
  for(const e of sp.hand){
   if(def(e).kind!=='energy')continue;
   const simE=cloneGame(sim,seat),spE=simE.p(seat);
   spE.active.energies.push(structuredClone(e));
   spE.flags.energy=true;
   if(allowed(simE,{type:'attack',id:spE.active.id,index:99}))return true;
  }
 }
 return false;
}

// Universal Tool attachment target scoring.
function toolTargetValue(g,seat,m,toolCard,evoIndex=null){
 const p=g.p(seat),opp=g.p(1-seat),c=def(toolCard),mc=top(m),isActive=p.active?.id===m.id;
 const jamming=g.s.stadium?.card?.key==='jamming';
 if(TM_TOOL_KEYS.has(toolCard.key)){
  if(!tmUsableOnTargetThisTurn(g,seat,m,toolCard,evoIndex))return -100;
  return isActive?145:130;
 }
 const jamPenalty=jamming?-120:0;
 // Ancient Booster Energy Capsule: ONLY works on Ancient Pokemon! Top priority on Brute Bonnet (unlocks Toxic Powder!).
 if(toolCard.key==='ancientBooster'){
  if(!mc.ancient)return -120;
  if(mc.ability?.effect==='toxicPowder')return 320+jamPenalty;
  return (isActive?150:90)+teacherAttackThreat(g,seat,m)/3+jamPenalty;
 }
 // Binding Mochi: +40 dmg when Poisoned! Prioritize Conkeldurr (Guts Swing) / Active attacker with poison engine.
 if(toolCard.key==='bindingMochi'){
  const isGuts=Boolean(mc.attacks?.some(a=>a.effect==='gutsSwing'));
  if(isGuts)return (isActive?240:185)+jamPenalty;
  if(mc.poisoned||hasPoisonEngine(g,seat))return (isActive?150:60)+teacherAttackThreat(g,seat,m)/3+jamPenalty;
  return -60;
 }
 // Rock Chestplate (-30 dmg taken on Fighting Pokemon) & Rigid Band (-30 dmg taken on Stage-1 Pokemon).
 if(toolCard.key==='rockChestplate'){
  if(mc.type!=='F')return -120;
  return (isActive?150:70)+(mc.ex?35:0)+jamPenalty;
 }
 if(toolCard.key==='rigidBand'){
  if(mc.stage!==1)return -120;
  return (isActive?165:85)+(mc.ex?45:0)+jamPenalty;
 }
 // Luxurious Cape (+100 HP on non-rulebox, +1 prize on KO): amazing on Drifloon/Scream Tail with Embrace, cautious otherwise when opp <= 2 prizes!
 if(toolCard.key==='luxuriousCape'){
  if(mc.ex)return -120;
  const hasEmbrace=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
  if(hasEmbrace&&isSelfDamageScaler(mc))return 260+(isActive?30:0)+jamPenalty;
  if(opp.prizes.length<=2)return -80;
  return (isActive?110:40)+teacherAttackThreat(g,seat,m)/4+jamPenalty;
 }
 // Counter Gain (-1 Colorless when behind in prizes): simulate real attack unlock just like Sparkling Crystal!
 if(toolCard.key==='counterGain'){
  const behind=p.prizes.length>opp.prizes.length;
  const beforeGap=bestEnergyGap(g,m),beforeThreat=teacherAttackThreat(g,seat,m);
  const sim=cloneGame(g,seat),sm=sim.mon(m.id,seat);
  if(sm)sm.tool=structuredClone(toolCard);
  const afterGap=sm?bestEnergyGap(sim,sm):beforeGap;
  const afterThreat=sm?teacherAttackThreat(sim,seat,sm):beforeThreat;
  if(behind&&afterThreat>beforeThreat+30)return 240+(isActive?30:0)+jamPenalty;
  if(behind&&afterGap<beforeGap)return 160+(isActive?25:0)+jamPenalty;
  if(!behind)return -40;
  return 30+jamPenalty;
 }
 // Gravity Gemstone / Rocky Helmet: prefer Active tank/wall.
 if(toolCard.key==='rockyHelmet'||toolCard.key==='gravityGem'){
  return (isActive?145:30)+(mc.hp>=220?35:0)+jamPenalty;
 }
 if(isDamageBoostTool(c)){
  if(c.text?.includes('除「拥有规则的宝可梦」外')&&mc.ex)return -100;
  if(c.text?.includes('「未来」宝可梦')&&!mc.future)return -100;
  return teacherAttackThreat(g,seat,m)+(isActive?120:0)+(mc.attacks?.length?30:0)+jamPenalty;
 }
 if(isRetreatTool(c)){
  const cost=g.retreatCost(m);
  if(cost<=0)return -50;
  const activeWantsRetreat=isActive&&teacherAttackThreat(g,seat,m)===0;
  return (activeWantsRetreat?250:0)+cost*60+(isActive?40:0)+jamPenalty;
 }
 if(isHpTool(c)){
  if(c.text?.includes('【基础】宝可梦')&&mc.stage>0)return -100;
  const hasEmbrace=[...deckCardKeys(g,seat)].some(k=>CARDS[k]?.ability?.effect==='psychicEmbrace');
  const selfDmgBonus=hasEmbrace&&isSelfDamageScaler(mc)?185:0;
  const ampTankBonus=mc.attacks?.some(a=>a.effect==='amp')?75:0;
  const bigTankBonus=toolCard.key==='heroCape'&&mc.hp>=240?65:0;
  return (isActive?120:40)+selfDmgBonus+ampTankBonus+bigTankBonus+teacherAttackThreat(g,seat,m)/3+jamPenalty;
 }
 if(toolCard.key==='sparklingCrystal'||c.text?.includes('「太晶」宝可梦')){
  if(!mc.tera)return -80;
  const beforeGap=bestEnergyGap(g,m),beforeThreat=teacherAttackThreat(g,seat,m);
  const sim=cloneGame(g,seat),sm=sim.mon(m.id,seat);
  if(sm)sm.tool=structuredClone(toolCard);
  const afterGap=sm?bestEnergyGap(sim,sm):beforeGap;
  const afterThreat=sm?teacherAttackThreat(sim,seat,sm):beforeThreat;
  const unlocksNow=afterThreat>beforeThreat+30;
  const reducesGap=afterGap<beforeGap||(mc.attacks||[]).some(a=>sm&&energyGap(sim,sm,a)<energyGap(g,m,a));
  return (unlocksNow?240:reducesGap?165:125)+(isActive?30:0)+jamPenalty;
 }
 // Other persistent tools (e.g. Exp. Share, Powerglass): prefer active/bench attackers.
 return (isActive?100:20)+teacherAttackThreat(g,seat,m)/4+jamPenalty;
}

function maxCounterBenchPrizes(view,seat,budget){
 if(budget<=0)return 0;
 const opp=view.p(1-seat);
 const targets=(opp.bench||[])
  .filter(b=>!view.protectedEffect(b))
  .map(b=>({rem:Math.max(0,view.maxHP(b)-b.damage),prizes:top(b).ex?2:1}))
  .filter(x=>x.rem>0&&x.rem<=budget);
 let best=0;
 const dfs=(idx,remBudget,acc)=>{
  if(acc>best)best=acc;
  if(idx>=targets.length)return;
  dfs(idx+1,remBudget,acc);
  if(targets[idx].rem<=remBudget)dfs(idx+1,remBudget-targets[idx].rem,acc+targets[idx].prizes);
 };
 dfs(0,budget,0);
 return best;
}

// Engine-aligned lethal / winning-combo evaluator for Cursed Blast (Dusclops 50 / Dusknoir 130).
// Mirrors dist/engine.js resolveKOs(): accounts for simultaneous KOs, board-wipe win conditions,
// remaining prizes, and worst-case opponent Wonder Kiss (+1 prize if our Active self-KOs).
function cursedBlastPlan(g,seat,m){
 const p=g.p(seat),opp=g.p(1-seat),n=top(m)?.blastCounters||0;
 if(!m||n<=0||!opp.active)return {useful:false,targetId:null,score:-15};
 if(activeAttackInfo(g,seat).gameWinning)return {useful:false,targetId:null,score:-15};
 const ownActiveKO=p.active?.id===m.id;
 const ownBasePrizes=top(m).ex?2:1;
 const ownInPlayCount=inPlay(p).length;
 const oppInPlayCount=inPlay(opp).length;
 let best=null;

 for(const t of inPlay(opp)){
  const remHp=Math.max(0,g.maxHP(t)-t.damage);
  if(remHp<=0)continue;
  const targetKO=n*10>=remHp;
  const oppActiveKO=targetKO&&opp.active?.id===t.id;
  // Worst-case opponent Wonder Kiss: triggers if our Active KOs and opponent still has a surviving Wonder Kiss in play.
  const oppSurvivingWK=ownActiveKO&&inPlay(opp).some(x=>g.abilityEffect(x)==='wonderkiss'&&!(targetKO&&x.id===t.id));
  const oppWorstTaken=ownBasePrizes+(oppSurvivingWK?1:0);
  const myTaken=targetKO?(top(t).ex?2:1):0;
  const myRemInPlay=ownInPlayCount-1;
  const oppRemInPlay=oppInPlayCount-(targetKO?1:0);
  const myWinConds=Number(myTaken>0&&myTaken>=p.prizes.length)+Number(targetKO&&oppRemInPlay===0);
  const oppWinConds=Number(oppWorstTaken>0&&oppWorstTaken>=opp.prizes.length)+Number(myRemInPlay===0);

  // 1) Direct strict win via Cursed Blast alone (even under worst-case opponent Wonder Kiss).
  if(myWinConds>oppWinConds&&myWinConds>0){
   const cand={useful:true,targetId:t.id,score:960+myWinConds*10+myTaken*5};
   if(!best||cand.score>best.score)best=cand;
   continue;
  }

  // 2) Safe bench Cursed Blast + follow-up attack strict win this turn.
  if(oppWinConds>0||myRemInPlay<=0||oppRemInPlay<=0||ownActiveKO||oppActiveKO)continue;
  const sim=cloneGame(g,seat),sp=sim.p(seat),so=sim.p(1-seat);
  sp.bench=sp.bench.filter(x=>x.id!==m.id);
  const st=sim.mon(t.id,1-seat);
  if(!st)continue;
  st.damage+=n*10;
  if(targetKO){
   so.bench=so.bench.filter(x=>x.id!==t.id);
   sp.prizes.splice(0,Math.min(myTaken,sp.prizes.length));
  }
  so.prizes.splice(0,Math.min(oppWorstTaken,so.prizes.length));
  if(so.prizes.length===0)continue;

  const evalFollowUp=(view,baseScore)=>{
   const atk=activeAttackInfo(view,seat);
   if(!atk.useful||!atk.action)return null;
   const plan=teacherAttackPlan(view,seat,atk.action);
   if(!plan.useful||!plan.winSafe)return null;
   const counterBudget=plan.resolved?.effect==='phantom'?60:plan.resolved?.effect==='hexHurl'?20:0;
   const extraBenchPrizes=counterBudget>0?maxCounterBenchPrizes(view,seat,counterBudget):0;
   const totalPrizes=plan.guaranteedPrizes+extraBenchPrizes;
   const oppActiveAfterKO=plan.effectiveKo&&view.p(1-seat).bench.length===0;
   if(plan.gameWinning||(totalPrizes>=view.p(seat).prizes.length&&!plan.selfKO)||(oppActiveAfterKO&&!plan.selfKO)){
    return {useful:true,targetId:t.id,score:baseScore+Math.min(20,totalPrizes*4)};
   }
   return null;
  };

  let cand=evalFollowUp(sim,940);
  if(!cand&&!sp.flags.energy){
   const seenE=new Set();
   for(const e of sp.hand){
    if(def(e).kind!=='energy'||seenE.has(e.key))continue;
    if(!allowed(sim,{type:'play',id:e.id}))continue;
    seenE.add(e.key);
    const simE=hypotheticalWithEnergy(sim,seat,sp.active,e,{fromHand:true});
    cand=evalFollowUp(simE,920);
    if(cand)break;
   }
  }
  if(cand&&(!best||cand.score>best.score))best=cand;
 }
 return best||{useful:false,targetId:null,score:-15};
}

// Engine-aligned safe payoff evaluator for Magneton's Overvolt Discharge (self-KO for up to 3 discard basic energies to Lightning Pokemon).
function overvoltPlan(g,seat,m){
 const p=g.p(seat),opp=g.p(1-seat);
 if(!m||!opp.active||inPlay(p).length<=1)return {useful:false,score:-20};
 if(activeAttackInfo(g,seat).gameWinning||activeAttackInfo(g,seat).ko)return {useful:false,score:-20};
 const ownActiveKO=p.active?.id===m.id;
 const oppSurvivingWK=ownActiveKO&&inPlay(opp).some(x=>g.abilityEffect(x)==='wonderkiss');
 const oppTaken=1+(oppSurvivingWK?1:0);
 if(opp.prizes.length<=oppTaken)return {useful:false,score:-20};
 const discardBasics=p.discard.filter(c=>def(c).basic);
 if(!discardBasics.length)return {useful:false,score:-20};
 const targets=inPlay(p).filter(x=>x.id!==m.id&&top(x).type==='L');
 if(!targets.length)return {useful:false,score:-20};
 const take=discardBasics.slice(0,3);

 let bestGain=0,unlocksWin=false,unlocksKO=false;
 for(const t of targets){
  const canAttackNow=t.id===p.active?.id||ownActiveKO||canSwitchToBenchNow(g,seat,t);
  const gapBefore=bestEnergyGap(g,t);
  if(gapBefore<=0)continue;
  const threatBefore=teacherAttackThreat(g,seat,t);
  const sim=cloneGame(g,seat),st=sim.mon(t.id,seat);
  if(!st)continue;
  for(const e of take)st.energies.push(structuredClone(e));
  const gapAfter=bestEnergyGap(sim,st);
  const threatAfter=teacherAttackThreat(sim,seat,st);
  const atk=activeAttackInfo(planningView(sim,seat,st),seat);
  if(canAttackNow&&atk.gameWinning){unlocksWin=true;bestGain=Math.max(bestGain,900);}
  else if(canAttackNow&&atk.ko&&(atk.guaranteedPrizes>=2||discardBasics.length>=2)){unlocksKO=true;bestGain=Math.max(bestGain,500+atk.guaranteedPrizes*100);}
  else if(discardBasics.length>=2&&gapBefore>=2&&gapAfter===0&&threatAfter>threatBefore+120){
   bestGain=Math.max(bestGain,threatAfter-threatBefore+(canAttackNow?80:0));
  }
 }
 if(unlocksWin)return {useful:true,score:930};
 if(unlocksKO)return {useful:true,score:235};
 if(bestGain>=220&&discardBasics.length>=2&&opp.prizes.length>=3)return {useful:true,score:215};
 return {useful:false,score:-20};
}

// Smart transfer planner for Blissey ex's Happy Switch and Energy Switch.
function happySwitchPlan(g,seat,evoIndex){
 const p=g.p(seat),mons=inPlay(p);
 if(mons.length<2)return {useful:false,energyId:null,targetId:null,score:-20};
 const curActiveThreat=p.active?teacherAttackThreat(g,seat,p.active):0;
 const curActiveAtk=activeAttackInfo(g,seat);
 let best=null;

 for(const src of mons){
  const srcThreatBefore=teacherAttackThreat(g,seat,src);
  const srcGapBefore=bestEnergyGap(g,src);
  const seenKey=new Set();
  for(const e of src.energies){
   if(!def(e).basic||seenKey.has(e.key))continue;
   seenKey.add(e.key);
   for(const dst of mons){
    if(dst.id===src.id)continue;
    const sim=cloneGame(g,seat);
    const sSrc=sim.mon(src.id,seat),sDst=sim.mon(dst.id,seat);
    if(!sSrc||!sDst)continue;
    const eIdx=sSrc.energies.findIndex(x=>x.id===e.id);
    if(eIdx<0)continue;
    const [moved]=sSrc.energies.splice(eIdx,1);
    sDst.energies.push(moved);

    const srcThreatAfter=teacherAttackThreat(sim,seat,sSrc);
    const dstThreatBefore=teacherAttackThreat(g,seat,dst);
    const dstThreatAfter=teacherAttackThreat(sim,seat,sDst);
    const dstGapBefore=bestEnergyGap(g,dst);
    const dstGapAfter=bestEnergyGap(sim,sDst);
    const isDstActive=p.active?.id===dst.id;
    const isSrcActive=p.active?.id===src.id;

    // Never strip energy off Active if it breaks Active's attack unless dst is switchable and strictly stronger!
    const dstCanAttackNow=isDstActive||canSwitchToBenchNow(sim,seat,sDst);
    if(isSrcActive&&srcThreatAfter<srcThreatBefore-20&&!(dstCanAttackNow&&dstThreatAfter>srcThreatBefore+40))continue;
    // Never move energy from one ready attacker to break it without getting a strictly better attack!
    if(srcThreatBefore>=80&&srcThreatAfter<srcThreatBefore-20&&!(dstCanAttackNow&&dstThreatAfter>srcThreatBefore+40))continue;

    let score=-20;
    // 1) Unlocks immediate attack / KO on Active or switchable Bench!
    if(dstCanAttackNow&&dstThreatAfter>Math.max(dstThreatBefore,curActiveThreat)+30&&dstGapAfter===0){
     const dstAtk=activeAttackInfo(planningView(sim,seat,sDst),seat);
     if(dstAtk.gameWinning)score=935;
     else if(dstAtk.ko&&!curActiveAtk.ko)score=245;
     else score=225+Math.min(20,dstThreatAfter/20);
    }
    // 2) Unlocks Munkidori Adrena-Brain with Dark energy when src still keeps its attack (or is non-attacker)!
    else if(g.abilityEffect(dst)==='adrena'&&def(e).energy==='D'&&!g.provides(dst,'D')&&srcThreatAfter>=srcThreatBefore){
     score=inPlay(p).some(x=>x.damage>0)?220:155;
    }
    // 3) Consolidates spare/trapped energy from a non-attacker or heavily damaged mon onto an active/main attacker that reduces energyGap!
    else if(dstGapAfter<dstGapBefore&&(srcThreatBefore===0||(srcGapBefore===0&&srcThreatAfter>=srcThreatBefore)||(src.damage>=g.maxHP(src)*0.6&&!isSrcActive))){
     const dstMain=isDstActive||top(dst).ex||top(dst).stage>0;
     if(dstMain&&(!isSrcActive||srcThreatBefore===0))score=155+(isDstActive?25:0)+(dstGapAfter===0?30:0);
    }

    if(score>0&&(!best||score>best.score)){
     best={useful:true,energyId:e.id,targetId:dst.id,score};
    }
   }
  }
 }
 return best||{useful:false,energyId:null,targetId:null,score:-20};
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
    // Active choice in setup: prefer low-retreat 1-prize starter / Joltik / Fan Rotom / Budew / Iron Thorns over trapped 3-4 retreat ex!
    const desc=lineDescendants(c,evoIndex);
    let score=120-(c.retreat||0)*25+(c.hp||0)/25;
    if(c.ex&&c.ability?.effect!=='initialization'){
     if((c.retreat||0)>=3)score-=75;
     else if(desc.length===0&&!(c.attacks||[]).some(a=>(a.damage||0)>=120))score-=40;
    }
    if(c.ability?.effect==='initialization')score+=85;
    if((c.attacks||[]).some(a=>['joltCharge','itemlock'].includes(a.effect))||c.ability?.effect==='fanCall'||c.ability?.effect==='safeguard')score+=45;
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

 function deckRefillGain(a){
  if(a.type!=='play')return 0;
  const card=p.hand.find(c=>c.id===a.id);
  if(!card)return 0;
  const ds=drawSpecForAction(g,seat,a);
  if(ds.returnsHand&&ds.draw>0){
   return Math.max(0,deckAfterDraw(g,seat,ds)-p.deck.length);
  }
  if(card.key==='palPad')return Math.min(2,p.discard.filter(c=>def(c).kind==='supporter').length);
  if(card.key==='rod')return Math.min(3,p.discard.filter(c=>g.recoverable(c,false)).length);
  if(card.key==='sacredAsh')return Math.min(5,p.discard.filter(c=>def(c).kind==='pokemon').length);
  return 0;
 }
 const hasRefillInHand=pool.some(a=>deckRefillGain(a)>0);

 function applyDeckGuard(a,rawScore){
  // When deck is already empty and we cannot win this turn, prioritize legal deck-refill cards (Iono / Pal Pad / Super Rod)
  // so we survive next turn's draw step!
  const refillGain=deckRefillGain(a);
  if(p.deck.length===0&&refillGain>0&&!canWinNow){
   return Math.max(rawScore,260+Math.min(30,refillGain*5));
  }
  const ds=drawSpecForAction(g,seat,a);
  if(ds.draw<=0)return rawScore;
  const afterLen=deckAfterDraw(g,seat,ds);
  // Universal Deck-out Protection: never draw ourselves to 0 deck unless we can win THIS turn
  // (either already winning or drawing known top-deck cards after paying discard costs unlocks a winning KO!).
  if(p.deck.length>0&&afterLen===0&&!canWinNow){
   if(drawUnlocksImmediateWin(a,ds))return rawScore;
   return -120;
  }
  let adjusted=rawScore;
  // Soft thin-deck conservation: scale penalty continuously by remaining turn buffer, refill availability,
  // current attack readiness, and hand size — avoiding hard cutoffs so desperate turns still draw for outs!
  if(afterLen<p.deck.length&&!canWinNow&&!hasTopDeck){
   const turnsNeeded=Math.max(1,Math.ceil(p.prizes.length/2));
   const safetyTarget=turnsNeeded+(hasRefillInHand?1:3);
   if(afterLen<safetyTarget){
    const deficit=safetyTarget-afterLen;
    const hasPlayableAttack=atkInfo.useful||projInfo.useful;
    const hasKO=atkInfo.ko||projInfo.ko;
    const handComfortable=p.hand.length>=6;
    if(hasKO)adjusted-=deficit*75+(handComfortable?45:0);
    else if(hasPlayableAttack)adjusted-=deficit*55+(handComfortable?40:0);
    else adjusted-=deficit*22+(p.hand.length>=8?35:0);
   }
  }
  // When deck is very thin (<= 5) and we already have a KO attack ready, conserve remaining cards!
  if(p.deck.length<=5&&afterLen<=2&&atkInfo.ko)return Math.min(adjusted,-20);
  return adjusted;
 }

 // Precompute paid-retreat vs zero-energy-loss free-switch threats AND KO/prize upgrades
 // (crucial for energy-discard decks like Raging Bolt AND prize-route switching like Joltik -> Iron Hands!).
 const curActiveThreat=teacherAttackThreat(g,seat,p.active);
 const curActivePrizes=atkInfo.useful&&atkInfo.ko?(atkInfo.guaranteedPrizes||1):0;
 const canLegalRetreat=allowed(g,{type:'retreat'});
 const freeRetreat=Boolean(p.active&&g.retreatCost(p.active)===0);
 let bestPaidRetreatThreat=0,bestPaidRetreatPrizes=0,bestPaidRetreatWins=false;
 if(canLegalRetreat){
  for(const b of p.bench){
   const sim=simulateRetreat(g,seat,b.id);
   if(!sim)continue;
   bestPaidRetreatThreat=Math.max(bestPaidRetreatThreat,teacherAttackThreat(sim,seat,sim.p(seat).active));
   const rAtk=activeAttackInfo(sim,seat);
   if(rAtk.useful&&rAtk.ko){
    bestPaidRetreatPrizes=Math.max(bestPaidRetreatPrizes,rAtk.guaranteedPrizes||1);
    if(rAtk.gameWinning)bestPaidRetreatWins=true;
   }
  }
 }
 let bestFreeSwitchThreat=0;
 for(const b of p.bench){
  const sim=simulateFreeSwitch(g,seat,b.id);
  bestFreeSwitchThreat=Math.max(bestFreeSwitchThreat,teacherAttackThreat(sim,seat,sim.p(seat).active));
 }
 const paidRetreatLosesValue=!freeRetreat&&bestFreeSwitchThreat>bestPaidRetreatThreat+40;
 const kieranAvailable=!p.flags.supporter&&p.hand.some(x=>x.key==='kieran'&&allowed(g,{type:'play',id:x.id}));
 const switchItemAvailable=p.hand.some(x=>x.key==='switch'&&allowed(g,{type:'play',id:x.id}));
 const willHandWipeNow=!p.flags.supporter&&!canWinNow&&!hasTopDeck&&pool.some(a=>{
  if(a.type!=='play')return false;
  const k=p.hand.find(c=>c.id===a.id)?.key;
  if(!HAND_WIPE_SUPPORTERS.has(k))return false;
  const base=k==='research'&&p.hand.length>=6&&hasFreeInfoAction?90:160+(p.hand.length<=3?35:0);
  return applyDeckGuard(a,base)>=155;
 });

 function scoreAction(a){
  if(a.type==='end')return 0;

  // 1) Attacks: Game-winning KO is #1 priority (950); normal attacks wait until setup/draw/attach finish (85..115).
  if(a.type==='attack'){
   const plan=teacherAttackPlan(g,seat,a);
   if(!plan.useful)return -10;
   if(plan.gameWinning)return 950+Math.min(40,plan.effectiveDamage/10);
   const utilVal=utilityAttackValue(g,seat,plan.resolved,evoIndex);
   const atkVal=Math.max(plan.effectiveDamage,utilVal);
   const recoilPen=plan.selfKO&&!plan.winSafe?-300:0;
   const prizeBonus=plan.effectiveKo?Math.min(20,(plan.guaranteedPrizes-1)*10):0;
   return (plan.effectiveKo?115:85)+prizeBonus+Math.min(20,atkVal/20)+(plan.score<0?plan.score:0)+recoilPen;
  }

  // 2) Abilities (Principle 2 & 6 + Deck-out guard): Free draw/search strictly BEFORE manual energy attach!
  if(a.type==='ability'){
   const m=g.mon(a.id,seat),eff=g.abilityEffect(m);
   if(eff==='cursedBlast'){
    const blast=cursedBlastPlan(g,seat,m);
    return blast.useful?blast.score:-15;
   }
   if(eff==='overvolt'){
    const ov=overvoltPlan(g,seat,m);
    return ov.useful?ov.score:-20;
   }
   if(eff==='happySwitch'){
    const hs=happySwitchPlan(g,seat,evoIndex);
    return hs.useful?hs.score:-20;
   }
   if(eff==='runDraw'){
    if(inPlay(p).length<=1)return -100;
    if(m.id===p.active?.id&&m.energies.length>=2&&curActiveThreat>=80)return -30;
    if(hasTopDeck&&hasFreeNoShuffleDraw)return 20;
    return applyDeckGuard(a,245);
   }
   if(eff==='teleportBack'){
    if(inPlay(p).length<=1)return -100;
    const canEvoActive=p.hand.some(c=>def(c).kind==='pokemon'&&def(c).stage>0&&(g.canEvolve(m,c)||(p.hand.some(x=>x.key==='candy')&&g.canCandy(m,c))));
    if(canEvoActive)return -30;
    const bestBenchProm=Math.max(0,...p.bench.map(b=>promoteTargetValue(g,seat,b,evoIndex)));
    return (bestFreeSwitchThreat>curActiveThreat+20||bestBenchProm>=220)?205:-20;
   }
   if(eff==='toxicPowder'){
    const activeGuts=Boolean(p.active&&top(p.active).attacks?.some(x=>x.effect==='gutsSwing'));
    const benchGutsReady=p.bench.some(b=>top(b).attacks?.some(x=>x.effect==='gutsSwing')&&canSwitchToBenchNow(g,seat,b));
    if(!activeGuts&&benchGutsReady)return 110; // Wait until Conkeldurr switches into Active!
    if(p.active?.poisoned&&opp.active?.poisoned)return -20;
    const ownPoisonDmg=g.s.stadium?.card?.key==='perilousJungle'&&p.active&&top(p.active).type!=='D'?30:10;
    if(p.active&&g.maxHP(p.active)-p.active.damage<=ownPoisonDmg&&!activeGuts)return -30;
    return activeGuts?245:220;
   }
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
    if(eff==='psychicEmbrace'){
     const discardPsychic=p.discard.find(c=>def(c).basic&&def(c).energy==='P');
     if(!discardPsychic)return -20;
     const bestTarget=Math.max(-100,...inPlay(p)
      .filter(t=>top(t).type==='P'&&t.damage+20<g.maxHP(t))
      .map(t=>teacherAttachmentValue(g,seat,t,discardPsychic,evoIndex,{fromHand:false,selfDamage:20})));
     return bestTarget>0?applyDeckGuard(a,235):-20;
    }
    if(eff==='tealDance')return applyDeckGuard(a,235);
    return applyDeckGuard(a,hasTopDeck?380:190);
   }
   return applyDeckGuard(a,200);
  }

  // 3) Retreat: prioritize game-winning & higher-prize KO switches (e.g. Joltik -> Iron Hands +1 prize / Miraidon cooldown reset),
  // prefer free/zero-loss retreat over Kieran, and let Switch/Kieran win when paid retreat sacrifices energy damage!
  if(a.type==='retreat'){
   const unlocksEngine=p.bench.some(m=>activeUnlocksBenchEngine(g,seat,m));
   if(bestPaidRetreatWins&&!atkInfo.gameWinning){
    if(freeRetreat)return 290;
    if(paidRetreatLosesValue&&(switchItemAvailable||kieranAvailable))return 140;
    return 260;
   }
   if(bestPaidRetreatPrizes>curActivePrizes){
    if(freeRetreat)return 245;
    if(paidRetreatLosesValue&&(switchItemAvailable||kieranAvailable))return 135;
    return 210;
   }
   if(freeRetreat&&unlocksEngine)return 250;
   if(bestPaidRetreatThreat>curActiveThreat+40){
    if(freeRetreat)return 195;
    if(paidRetreatLosesValue&&(switchItemAvailable||kieranAvailable))return 120;
    return 168;
   }
   if(unlocksEngine)return 175;
   // Switch into bench Conkeldurr when Brute Bonnet's Toxic Powder is ready on board!
   const hasReadyToxic=inPlay(p).some(x=>g.abilityEffect(x)==='toxicPowder'&&x.used!==g.s.turn);
   if(hasReadyToxic&&!top(p.active).attacks?.some(x=>x.effect==='gutsSwing')&&p.bench.some(b=>top(b).attacks?.some(x=>x.effect==='gutsSwing'))){
    return freeRetreat?205:170;
   }
   // Free retreat into bench Joltik when Active cannot attack and Joltik can Jolt Charge (now or with hand energy)!
   if(freeRetreat&&curActiveThreat===0&&p.bench.some(b=>top(b).attacks?.some(x=>x.effect==='joltCharge')&&(bestEnergyGap(g,b)===0||(!p.flags.energy&&p.hand.some(c=>def(c).kind==='energy'))))){
    return 185;
   }
   // Also allow free (0-cost) retreat out of an endangered 2-prize ex that cannot attack when opp <= 2 prizes!
   if(freeRetreat&&curActiveThreat===0&&opp.prizes.length<=2&&top(p.active).ex&&p.bench.some(m=>!top(m).ex))return 140;
   return -15;
  }

  // 4) Stadium effect
  if(a.type==='stadium'){
   const stKey=g.s.stadium?.card?.key;
   if(hasTopDeck&&hasFreeNoShuffleDraw&&cardShufflesDeck(g.s.stadium?.card))return 15;
   if(willHandWipeNow&&stKey==='spikemuth')return 150;
   if(stKey==='artazon'){
    if(p.bench.length>=g.benchLimit(p)||!hasUnseenMatchingCard(g,seat,c=>c.kind==='pokemon'&&c.stage===0&&!c.ex))return -15;
   }
   if(stKey==='spikemuth'){
    if(!hasUnseenMatchingCard(g,seat,c=>Boolean(c.marnie)))return -15;
   }
   if(stKey==='townStore'){
    if(!hasUnseenMatchingCard(g,seat,c=>c.kind==='tool'))return -15;
    return 225;
   }
   if(stKey==='grandTree'){
    return 260;
   }
   if(stKey==='nightAcademy'){
    if(p.deck.length===0)return 265;
    const aboutToDiscardHand=!p.flags.supporter&&p.hand.some(c=>['research','carmine'].includes(c.key))&&p.hand.length>=3;
    return aboutToDiscardHand?180:-20;
   }
   return 215;
  }

  // 5) Play card from hand
  const card=p.hand.find(c=>c.id===a.id),c=def(card);
  if(!c)return 10;

  // Avoid shuffling away known stacked top-deck cards while free non-shuffle draw is available!
  const shufflePenalty=hasTopDeck&&hasFreeNoShuffleDraw&&cardShufflesDeck(c)?-260:0;

  // Evolutions: high priority (unlocks abilities & attackers BEFORE energy attach!).
  // Exception: Noctowl (Jewel Search) requires a Tera Pokemon on board — HOLD Noctowl in hand until a Tera Pokemon is in play!
  if(c.kind==='pokemon'&&c.stage>0){
   if(c.ability?.effect==='jewelSearch'){
    const hasTeraOnBoard=inPlay(p).some(m=>top(m).tera);
    if(hasTeraOnBoard)return 285+shufflePenalty;
    const hasTeraInDeck=[...keys].some(k=>CARDS[k]?.tera);
    if(hasTeraInDeck)return -15;
   }
   const isEngine=Boolean(c.ability?.effect&&ENGINE_ABILITIES.has(c.ability.effect));
   return 265+(isEngine?15:0);
  }
  // Basic Pokemon to bench
  if(c.kind==='pokemon'){
   if(c.tera&&!inPlay(p).some(m=>top(m).tera)&&p.hand.some(x=>def(x).ability?.effect==='jewelSearch'))return 250;
   const sameNameOnBoard=inPlay(p).filter(m=>top(m).name===c.name).length;
   if(c.ability?.effect==='fanCall'&&sameNameOnBoard>=1&&p.bench.length>=2)return -25;
   if(p.bench.length<3)return 225;
   const val=searchCardValue(g,seat,card,evoIndex);
   const fragileExRisk=Boolean(c.ex&&opp.prizes.length<=2&&!(c.attacks||[]).some(x=>(x.damage||0)>=180));
   if(val>=140&&!fragileExRisk)return 205;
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
   if(TM_TOOL_KEYS.has(card.key)){
    if(atkInfo.ko||atkInfo.gameWinning)return -30;
    const bestTm=Math.max(-100,...inPlay(p).filter(m=>!m.tool).map(m=>toolTargetValue(g,seat,m,card,evoIndex)));
    return bestTm>0?135:-30;
   }
   const bestTarget=Math.max(-100,...inPlay(p).filter(m=>!m.tool).map(m=>toolTargetValue(g,seat,m,card,evoIndex)));
   if(bestTarget<=0)return -20;
   // High-synergy engine tools (Ancient Booster on Brute Bonnet, Bravery Charm/Luxurious Cape on Scream Tail/Drifloon) go BEFORE Embrace/Poison!
   if(card.key==='ancientBooster'&&bestTarget>=280)return 248;
   if(['braveryCharm','luxuriousCape'].includes(card.key)&&bestTarget>=230)return 240;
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
   if(card.key==='grandTree'&&inPlay(p).some(m=>top(m).stage===0&&m.born<g.s.turn&&p.turns>1&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).length>0))return 235;
   if(card.key==='areaZero'&&inPlay(p).some(m=>top(m).tera)&&(p.bench.length>=4||inPlay(p).some(m=>top(m).key==='terapagos')))return 225;
   if(card.key==='perilousJungle'&&hasPoisonEngine(g,seat)&&opp.active&&top(opp.active).type!=='D')return 175;
   if(card.key==='watchtower'){
    const ownColorlessAb=inPlay(p).filter(m=>top(m).type==='C'&&top(m).ability).length;
    const oppColorlessAb=inPlay(opp).filter(m=>top(m).type==='C'&&top(m).ability).length;
    if(ownColorlessAb>oppColorlessAb)return -25;
   }
   if(g.s.stadium&&g.s.stadium.owner!==seat)return 140;
   return 125;
  }

  // Rare Candy: only play when it actually evolves an in-play Basic into a Stage-2 in hand!
  if(card.key==='candy'){
   const validPair=p.hand.some(x=>def(x).kind==='pokemon'&&def(x).stage===2&&inPlay(p).some(m=>monCanEvolveNow(g,seat,m)&&(evoIndex.stage2ByBasic.get(top(m).name)||[]).includes(x.key)));
   return validPair?260:-40;
  }

  // Turo / Penny / Scoop Up Cyclone: NEVER pick up our ONLY Pokemon in play (instant board-wipe loss!),
  // and only recover damaged/trapped Pokemon, NEVER burn healthy energized Pokemon!
  if(card.key==='turo'){
   if(p.bench.length===0)return -1000;
   const bestRet=Math.max(-120,...inPlay(p).map(m=>teacherReturnTargetValue(g,seat,m)));
   return bestRet>25?145:-40;
  }
  if(card.key==='penny'||card.key==='scoopCyclone'){
   if(p.bench.length===0)return -1000;
   const cands=inPlay(p).filter(m=>card.key==='scoopCyclone'||top(m).stage===0);
   const bestRet=Math.max(-120,...cands.map(m=>teacherReturnTargetValue(g,seat,m,{keepsAttachments:true})));
   return bestRet>35?150:-40;
  }

  // Tool Scrapper: ONLY play when opponent has at least 1 tool to remove!
  if(card.key==='toolScrapper'){
   return inPlay(opp).some(m=>m.tool)?175:-40;
  }

  // Energy Switch: guarded by happySwitchPlan so it never shuffles energy pointlessly!
  if(card.key==='energySwitch'){
   const es=happySwitchPlan(g,seat,evoIndex);
   return es.useful?es.score:-30;
  }

  // Briar: ONLY play when our Tera attacker's attack DAMAGE can actually KO opponent's ACTIVE Pokemon this turn!
  if(card.key==='briar'){
   const teraHitsActiveKO=view=>{
    if(!view)return false;
    const vp=view.p(seat),vo=view.p(1-seat),am=vp.active;
    if(!am||!top(am).tera||!vo.active)return false;
    for(const index of [...top(am).attacks.map((_,i)=>i),99]){
     for(const sub of expandAttackActions(view,{type:'attack',id:am.id,index})){
      const ev=evaluateAttackCandidate(view,seat,sub);
      if(ev?.useful&&ev.activeDamageKO)return true;
     }
    }
    return false;
   };
   const activeTeraKO=teraHitsActiveKO(g);
   const projTeraKO=!activeTeraKO&&projInfo.view&&projInfo.view!==g&&teraHitsActiveKO(projInfo.view);
   if(!activeTeraKO&&!projTeraKO)return -35;
   const oppPrizes=opp.active&&top(opp.active).ex?2:1;
   return p.prizes.length<=oppPrizes+1?310:245;
  }

  // Gust Supporters / Items (Principle 4a): only play when bench target is meaningfully better than active and we can attack!
  if(GUST_CARDS.has(card.key)){
   if(!opp.bench.length)return -50;
   const curActiveVal=opponentTargetValue(g,seat,opp.active);
   const bestBenchVal=Math.max(-1000,...opp.bench.map(m=>opponentTargetValue(g,seat,m)));
   if(bestBenchVal>=4000)return 320; // Sets up immediate game-winning KO!
   const canAttackNow=atkInfo.bestDamage>0||projInfo.bestDamage>0||bestPaidRetreatThreat>=60||bestFreeSwitchThreat>=60;
   if(!canAttackNow)return -30;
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
   if(card.key==='crispin'){
    const needsAccel=inPlay(p).some(m=>{
     const gap=bestEnergyGap(g,m);
     return gap>=1&&gap<=(p.flags.energy?1:2)&&(top(m).ex||top(m).tera||(top(m).attacks||[]).some(a=>(a.damage||0)>=120));
    });
    if(needsAccel)return applyDeckGuard(a,248+shufflePenalty);
   }
   return applyDeckGuard(a,220+shufflePenalty);
  }

  // Energy recovery items
  if(ENERGY_RECOVERY_CARDS.has(card.key)){
   const rv=teacherRecoveryValue(g,seat,card);
   if(rv>=200)return applyDeckGuard(a,225+shufflePenalty);
   if(willHandWipeNow&&HAND_TUTOR_ITEMS.has(card.key))return applyDeckGuard(a,(rv>0?150:-30)+shufflePenalty);
   return applyDeckGuard(a,(rv>0?175:-30)+shufflePenalty);
  }

  // Energy search items (Energy Search Pro, Earthen Vessel, Energy Search, Electric Generator)
  if(ENERGY_SEARCH_CARDS.has(card.key)){
   if(card.key==='vessel'){
    const hasEmbraceInPlay=inPlay(p).some(m=>g.abilityEffect(m)==='psychicEmbrace');
    const discardPsychic=p.discard.filter(x=>def(x).basic&&def(x).energy==='P').length;
    if(hasEmbraceInPlay&&discardPsychic<3)return 242+shufflePenalty;
   }
   if(card.key==='electricGenerator')return 222+shufflePenalty;
   return (card.key==='energypro'?235:210)+shufflePenalty;
  }

  // Bench / Pokemon search items
  if(BENCH_BALL_CARDS.has(card.key)){
   return (p.bench.length<g.benchLimit(p)?230:-30)+shufflePenalty;
  }
  if(SEARCH_ITEM_CARDS.has(card.key)){
   if(card.key==='stretcher'&&stretcherValue(g,seat,evoIndex)<=0)return -25;
   if(card.key==='sacredAsh'){
    const discMons=p.discard.filter(x=>def(x).kind==='pokemon').length;
    return (discMons>=2||p.deck.length<=6)?applyDeckGuard(a,165+shufflePenalty):-20;
   }
   if(willHandWipeNow&&HAND_TUTOR_ITEMS.has(card.key))return 150+shufflePenalty;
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
const BASIC_ENERGY_BY_TYPE=Object.fromEntries(
 Object.entries(CARDS)
  .filter(([,c])=>c.kind==='energy'&&c.basic&&c.energy)
  .map(([k,c])=>[c.energy,k]),
);
const ENERGY_ENTRIES=Object.entries(CARDS)
 .filter(([,c])=>c.kind==='energy'&&c.name)
 .sort((a,b)=>b[1].name.length-a[1].name.length);

function energyKeyFromTitle(title){
 if(!title)return null;
 for(const [key,c] of ENERGY_ENTRIES){
  if(title.includes(c.name))return key;
 }
 for(const [sym,label] of Object.entries(TYPES)){
  if(BASIC_ENERGY_BY_TYPE[sym]&&new RegExp(`(?:基本)?${label}能量`).test(title)){
   return BASIC_ENERGY_BY_TYPE[sym];
  }
 }
 if(/精神拥抱/.test(title))return BASIC_ENERGY_BY_TYPE.P||'psychic';
 return null;
}

function resolveChoiceEnergy(g,seat,spec,context){
 const p=g.p(seat),title=spec.title||'';
 // 1) Direct hand energy play (most authoritative).
 if(context?.cardId){
  const handEnergy=p.hand.find(c=>c.id===context.cardId&&def(c).kind==='energy');
  if(handEnergy)return {card:handEnergy,fromHand:true,knownColor:true,discardPool:false};
 }

 // Check whether this Pokemon-target choice is an energy attachment / transfer prompt.
 const isTool=/附上/.test(title);
 const isDiscardPoolTarget=!isTool&&(
  (context?.cardKey==='sada'&&/古代宝可梦/.test(title))
  ||(context?.cardKey==='glassTrumpet'&&/无属性备战宝可梦/.test(title))
 );
 const isEnergyTarget=!isTool&&(isDiscardPoolTarget||/附着|转附|附能/.test(title));
 if(!isEnergyTarget)return null;
 if(isDiscardPoolTarget)return {card:null,fromHand:false,knownColor:false,discardPool:true};

 // 2) Structured selection history (handles Crispin, N's PP Up, Energy Switch, Jolt Charge, TM Turbo, etc.).
 const queue=[];
 for(const step of context?.selections||[]){
  const stepCards=step.cards||[],stepTargets=step.targets||[],stepTitle=step.title||'';
  if(stepTargets.length===0&&stepCards.length>0&&stepCards.every(k=>CARDS[k]?.kind==='energy')){
   if(/加入手牌/.test(stepTitle)){
    for(const k of stepCards){
     const idx=queue.indexOf(k);
     if(idx>=0)queue.splice(idx,1);
    }
   }else{
    queue.push(...stepCards);
   }
  }else if(stepTargets.length>0&&/附着|转附|附能/.test(stepTitle)){
   const usedKey=energyKeyFromTitle(stepTitle);
   const idx=usedKey?queue.indexOf(usedKey):0;
   if(idx>=0)queue.splice(idx,1);
   else if(queue.length)queue.shift();
  }
 }

 const selfDamage=/精神拥抱/.test(title)?20:0;
 const titleKey=energyKeyFromTitle(title);
 if(queue.length>0){
  const key=titleKey&&queue.includes(titleKey)?titleKey:queue[0];
  // Reorder queue copy so the currently prompted energy is at index 0 for whole-bundle planning.
  const orderedQueue=[...queue];
  const kIdx=orderedQueue.indexOf(key);
  if(kIdx>0){orderedQueue.splice(kIdx,1);orderedQueue.unshift(key);}
  return {card:{key,id:`choice-energy-${key}`},fromHand:false,knownColor:true,discardPool:false,selfDamage,queue:orderedQueue};
 }

 // 3) Title-based fallback when selection history is absent.
 if(titleKey){
  return {card:{key:titleKey,id:`choice-energy-${titleKey}`},fromHand:false,knownColor:true,discardPool:false,selfDamage,queue:[titleKey]};
 }

 // 4) Color genuinely unknown: preserve uncertainty instead of fabricating a color.
 return {card:null,fromHand:false,knownColor:false,discardPool:false,queue:[]};
}

// Whole-bundle combinatorial energy allocation planner (Jolt Charge, Overvolt, Electric Generator, Burning Charge).
// Evaluates complete multi-energy assignments simultaneously via memoized exact DP so 2G+2L completes
// 2G+1L on Iron Leaves ex (360 OHKO vs Charizard) + 1L on Pikachu ex instead of splitting 1G1L / 1G1L,
// and Overvolt Discharge strictly honors canAttackThisTurn lethal targets while excluding the self-KO'ing Magneton!
function scoreMonWithBundle(g,seat,m,addedKeys,evoIndex,{isJoltCharge=false,isMainPhaseAccel=false,excludeMonId=null}={}){
 if(!addedKeys.length)return 0;
 if(excludeMonId&&m.id===excludeMonId)return -1e6;
 const p=g.p(seat),mc=top(m),isActive=p.active?.id===m.id;
 if(isJoltCharge&&isActive&&mc.attacks?.some(a=>a.effect==='joltCharge')&&p.bench.some(b=>top(b).ex||top(b).hp>=100)){
  return -200*addedKeys.length;
 }
 // Avoid dumping G/L energy onto support exs whose attacks still require an unprovided color (e.g. Lillie's Clefairy PC)!
 const allGL=addedKeys.every(k=>['G','L'].includes(CARDS[k]?.energy));
 if(allGL){
  const hasCompatibleAttack=(mc.attacks||[]).some(a=>{
   const cost=[...g.attackCost(m,a)];
   const pool=g.energyPool(m);
   for(const t of cost.filter(x=>x!=='C')){
    const i=pool.indexOf(t);
    if(i>=0)pool.splice(i,1);
    else if(t!=='G'&&t!=='L'&&!(mc.key==='pikachu'&&t==='M'))return false;
   }
   return true;
  });
  if(!hasCompatibleAttack)return -120*addedKeys.length;
 }

 const sim=cloneGame(g,seat),sm=sim.mon(m.id,seat);
 if(!sm)return -100;
 for(let i=0;i<addedKeys.length;i++){
  sm.energies.push({key:addedKeys[i],id:`bundle-e-${i}`});
 }
 const beforeGap=bestEnergyGap(g,m),afterGap=bestEnergyGap(sim,sm);
 const beforeThreat=teacherAttackThreat(g,seat,m),afterThreat=teacherAttackThreat(sim,seat,sm);
 const matchup=matchupAttackerBonus(g,seat,mc,m);
 const canAttackNow=isMainPhaseAccel&&(isActive||(excludeMonId&&p.active?.id===excludeMonId)||canSwitchToBenchNow(g,seat,m));

 // Measure per-attack completion & gap progress across ALL real attacks (handles both 1st & 2nd attacks like Amp LCCC / Carnelian RWL).
 let bestAttackUnlock=0,bestGapProgress=0,usefulCount=0;
 // Count how many added energies actually reduce the gap of at least one real attack.
 {
  const stepSim=cloneGame(g,seat),stepMon=stepSim.mon(m.id,seat);
  for(let i=0;i<addedKeys.length;i++){
   const prevGaps=(mc.attacks||[]).map(a=>energyGap(stepSim,stepMon,a));
   const prevTh=teacherAttackThreat(stepSim,seat,stepMon);
   stepMon.energies.push({key:addedKeys[i],id:`step-e-${i}`});
   const nextGaps=(mc.attacks||[]).map(a=>energyGap(stepSim,stepMon,a));
   const nextTh=teacherAttackThreat(stepSim,seat,stepMon);
   if(nextGaps.some((ng,idx)=>ng<prevGaps[idx])||nextTh>prevTh+10)usefulCount++;
  }
 }
 const wastedCount=addedKeys.length-usefulCount;

 for(const a of mc.attacks||[]){
  const oldG=energyGap(g,m,a),newG=energyGap(sim,sm,a);
  if(newG>=oldG)continue;
  const isStrong=(a.damage||0)>=120||STRONG_ATTACK_EFFECTS.has(a.effect);
  if(!isStrong&&mc.ex)continue;
  if(oldG>0&&newG===0){
   // Completed an entire attack! Evaluate actual threat/KO/prize-route value on the board!
   const atkVal=Math.max(afterThreat,a.damage||0);
   let unlock=520+atkVal*0.85+matchup*1.15;
   if(canAttackNow){
    const atk=activeAttackInfo(planningView(sim,seat,sm),seat);
    if(atk.gameWinning)unlock=Math.max(unlock,6000+atk.bestDamage);
    else if(atk.ko)unlock=Math.max(unlock,1400+atk.guaranteedPrizes*200+atk.bestDamage);
    else unlock+=140;
   }else if(isJoltCharge&&g.p(1-seat).active){
    // Next-turn KO & prize-route credit for Jolt Charge (rewards Iron Hands +1 extra prize, Iron Leaves 360 OHKO, Pikachu 300 OHKO!).
    const nextAtk=activeAttackInfo(planningView(sim,seat,sm),seat);
    if(nextAtk.useful&&nextAtk.gameWinning)unlock+=480+nextAtk.guaranteedPrizes*150;
    else if(nextAtk.useful&&nextAtk.ko)unlock+=180+nextAtk.guaranteedPrizes*180;
   }
   bestAttackUnlock=Math.max(bestAttackUnlock,unlock);
  }else{
   const hasChargedBenchRelay=isJoltCharge&&p.bench.some(b=>b.id!==m.id&&bestEnergyGap(g,b)===0&&teacherAttackThreat(g,seat,b)>=100);
   const prog=(oldG-newG)*55+(newG===1?65:0)+Math.min(35,(a.damage||0)/8)+matchup*0.45+(canAttackNow?25:0)+(hasChargedBenchRelay?45:0);
   bestGapProgress=Math.max(bestGapProgress,prog);
  }
 }
 // Also check direct evolutions in hand/deck for Basic starters (e.g. Eevee -> Flareon/Leafeon, Joltik -> Galvantula).
 if(bestAttackUnlock===0&&mc.stage===0){
  for(const key of monEvolutionGoals(g,seat,m)){
   if(key===null)continue;
   const evoDef=CARDS[key];
   if(!evoDef)continue;
   const evoMatchup=matchupAttackerBonus(g,seat,evoDef,m);
   const beforeEvo=planningView(g,seat,m,null,key);
   const afterEvo=cloneGame(beforeEvo,seat);
   const em=afterEvo.p(seat).active;
   for(let i=0;i<addedKeys.length;i++)em.energies.push({key:addedKeys[i],id:`evo-b-${i}`});
   for(const a of evoDef.attacks||[]){
    if(!((a.damage||0)>=120||STRONG_ATTACK_EFFECTS.has(a.effect)))continue;
    const oldG=energyGap(beforeEvo,beforeEvo.p(seat).active,a),newG=energyGap(afterEvo,em,a);
    if(newG>=oldG)continue;
    if(oldG>0&&newG===0){
     bestAttackUnlock=Math.max(bestAttackUnlock,360+(a.damage||0)*0.6+evoMatchup*0.85);
    }else{
     bestGapProgress=Math.max(bestGapProgress,(oldG-newG)*48+(newG===1?50:0)+evoMatchup*0.35);
    }
   }
  }
 }

 let total=bestAttackUnlock>0?bestAttackUnlock:bestGapProgress;
 if(total===0&&afterThreat>beforeThreat+15)total=120+(afterThreat-beforeThreat)*0.5;
 // Penalize wasted excess energies so leftover energies flow to a 2nd attacker instead of overcharging!
 total-=wastedCount*75;
 if(beforeGap===0&&bestAttackUnlock===0&&afterThreat<=beforeThreat+15)total-=80*addedKeys.length;
 return total;
}

function planEnergyBundleTarget(g,seat,queue,options,evoIndex,{allToOne=false,isJoltCharge=false,isMainPhaseAccel=false,excludeMonId=null}={}){
 if(!queue||!queue.length||!options.length)return null;
 const rawValid=options.filter(o=>o.mon&&g.owner(o.mon)===seat);
 const nonExcluded=excludeMonId?rawValid.filter(o=>o.mon.id!==excludeMonId):rawValid;
 const validOpts=nonExcluded.length?nonExcluded:rawValid;
 if(!validOpts.length)return null;
 const bundleOpts={isJoltCharge,isMainPhaseAccel,excludeMonId};

 if(allToOne||queue.length===1){
  let bestOpt=null,bestScore=-Infinity;
  for(const o of validOpts){
   const sc=scoreMonWithBundle(g,seat,o.mon,queue,evoIndex,bundleOpts);
   if(sc>bestScore){bestScore=sc;bestOpt=o;}
  }
  return bestOpt?.id??null;
 }

 // Exact DP over distinct energy key counts (e.g. Jolt Charge has at most 2G+2L -> 9 states x <=6 mons = <=54 ops!).
 const keyTypes=[];
 const counts=[];
 for(const k of queue){
  const idx=keyTypes.indexOf(k);
  if(idx<0){keyTypes.push(k);counts.push(1);}
  else counts[idx]++;
 }
 const currentKey=queue[0];
 const currentTypeIdx=keyTypes.indexOf(currentKey);
 const nMons=validOpts.length;

 // Enumerate all non-empty and empty sub-multisets up to `counts`.
 const subVectors=[];
 const curVec=Array(keyTypes.length).fill(0);
 const genVec=d=>{
  if(d===keyTypes.length){subVectors.push([...curVec]);return;}
  for(let v=0;v<=counts[d];v++){curVec[d]=v;genVec(d+1);}
 };
 genVec(0);

 const vecToKeys=vec=>{
  const out=[];
  for(let d=0;d<vec.length;d++)for(let c=0;c<vec[d];c++)out.push(keyTypes[d]);
  return out;
 };
 const scoreCache=new Map();
 const monVecScore=(mi,vec)=>{
  const sig=`${mi}:${vec.join(',')}`;
  if(scoreCache.has(sig))return scoreCache.get(sig);
  const val=scoreMonWithBundle(g,seat,validOpts[mi].mon,vecToKeys(vec),evoIndex,bundleOpts);
  scoreCache.set(sig,val);
  return val;
 };

 const dpMemo=new Map();
 const solve=(mi,rem)=>{
  const remSum=rem.reduce((a,b)=>a+b,0);
  if(remSum===0)return {score:0,alloc:[]};
  if(mi===nMons)return {score:-1e9,alloc:[]};
  const key=`${mi}:${rem.join(',')}`;
  if(dpMemo.has(key))return dpMemo.get(key);
  let best={score:-1e9,alloc:null};
  for(const take of subVectors){
   let ok=true;
   for(let d=0;d<rem.length;d++){if(take[d]>rem[d]){ok=false;break;}}
   if(!ok)continue;
   const nextRem=rem.map((r,d)=>r-take[d]);
   const sub=solve(mi+1,nextRem);
   if(sub.score<=-1e8)continue;
   const sc=monVecScore(mi,take)+sub.score;
   if(sc>best.score){
    best={score:sc,alloc:[{mi,take},...sub.alloc]};
   }
  }
  dpMemo.set(key,best);
  return best;
 };

 const res=solve(0,counts);
 if(!res.alloc||res.score<=-1e8)return null;
 // Pick the mon assigned at least 1 copy of currentKey (if multiple, prioritize the one with highest bundle delta!).
 const recipients=res.alloc
  .filter(x=>x.take[currentTypeIdx]>0)
  .sort((a,b)=>monVecScore(b.mi,b.take)-monVecScore(a.mi,a.take)||a.mi-b.mi);
 return recipients.length?validOpts[recipients[0].mi].id:null;
}

function resolveRuntimeAttackAction(view,context,spec){
 const base=context?.action;
 if(!base||base.type!=='attack')return null;
 const resolved=view.attackFor(base.index,base.copyIndex??null,base.nightId??null);
 if(resolved?.effect==='nightJoker'&&base.nightId===undefined){
  const title=spec?.title||'';
  const match=view.nightOptions().find(o=>title.startsWith(`${o.name}：`));
  if(match)return {...base,nightId:match.id};
 }
 return base;
}

function counterTargetValue(g,seat,option,spec,context){
 const m=option.mon,p=g.p(seat),c=top(m),title=spec.title||'';
 const isAttackEffect=context?.action?.type==='attack'||/幻影潜袭|飞来横祸/.test(title);
 if(isAttackEffect&&g.protectedEffect(m))return -500;
 const remMatch=title.match(/还剩(\d+)个/)||title.match(/放置(\d+)个/);
 const remCounters=remMatch?Number(remMatch[1]):(/飞来横祸/.test(title)?2:/飞身入场/.test(title)?1:6);
 // Account for pending counters already assigned to m during multi-step phantomCounters resolution!
 const assignedMatch=(option.hint||'').match(/已分配(\d+)个/);
 const pendingCounters=assignedMatch?Number(assignedMatch[1]):0;
 const hp=Math.max(0,g.maxHP(m)-m.damage-pendingCounters*10);
 if(hp<=0)return -450;
 const prizes=c.ex?2:1;
 const canKO=remCounters*10>=hp;
 const ab=c.ability?.effect;
 const engineBonus=ab&&ACTIVE_ENGINE_ABILITIES.has(ab)?240:ab&&ENGINE_ABILITIES.has(ab)?150:0;
 const oppThreat=teacherAttackThreat(g,1-seat,m);
 const threatBonus=oppThreat>0?120+Math.min(100,oppThreat/5):0;
 if(canKO){
  if(prizes>=p.prizes.length)return 5000+prizes*100-hp;
  return 1200*prizes+engineBonus+threatBonus+m.energies.length*50-hp;
 }
 return engineBonus+threatBonus+m.energies.length*45+Math.max(0,300-hp)/3;
}

function adrenaTargetValue(g,seat,m,context){
 const p=g.p(seat),opp=g.p(1-seat),c=top(m);
 const remHp=Math.max(0,g.maxHP(m)-m.damage);
 if(remHp<=0)return -450;
 const fromTarget=(context?.selections||[]).find(s=>s.targets?.length)?.targets?.[0];
 const fromMon=fromTarget?g.mon(fromTarget.id,seat):null;
 const countStep=(context?.selections||[]).find(s=>/移动的伤害指示物数量/.test(s.title||''));
 let moveDmg=fromMon?Math.min(30,fromMon.damage):30;
 const numMatch=(countStep?.optionIds?.[0]||'').match(/(\d+)/);
 if(numMatch&&Number(numMatch[1])>=1&&Number(numMatch[1])<=3){
  moveDmg=Math.min(moveDmg,Number(numMatch[1])*10);
 }
 const prizes=c.ex?2:1;
 const ab=c.ability?.effect;
 const isLockThreat=(c.attacks||[]).some(a=>a.effect==='itemlock')||ab==='seaCurse';
 const engineBonus=(ab&&ACTIVE_ENGINE_ABILITIES.has(ab)?240:ab&&ENGINE_ABILITIES.has(ab)?150:0)+(isLockThreat?220:0);
 const oppThreat=teacherAttackThreat(g,1-seat,m);
 const threatBonus=oppThreat>0?120+Math.min(100,oppThreat/5):0;

 // 1) Direct KO via Adrena-Brain transfer!
 if(moveDmg>=remHp){
  if(prizes>=p.prizes.length)return 5000+prizes*100-remHp;
  return 1300*prizes+engineBonus+threatBonus+m.energies.length*50-remHp;
 }

 const atk=activeAttackInfo(g,seat);
 const isOppActive=opp.active?.id===m.id;
 const activePlan=atk.action?teacherAttackPlan(g,seat,atk.action):null;
 const oppActiveTarget=activePlan?.preview?.targets?.find(t=>!t.bench);
 const activeAlreadyKO=Boolean(oppActiveTarget?.knockOut);
 const activeDirectDmg=oppActiveTarget?.damage??atk.bestDamage;
 const existingBenchPrizes=activePlan&&!activeAlreadyKO?activePlan.guaranteedPrizes:0;
 // 2) Avoid overkill on an opponent Active that our current active attack ALREADY directly KOs when bench targets exist!
 if(isOppActive&&atk.useful&&activeAlreadyKO&&opp.bench.length>0){
  return -350;
 }
 // 3) Turning a non-KO on opponent Active into a KO via Adrena-Brain (including 2+1 dual-hit game wins like Shadow Bullet)!
 if(isOppActive&&atk.useful&&!activeAlreadyKO&&activeDirectDmg>0&&activeDirectDmg+moveDmg>=remHp){
  const totalPrizes=prizes+existingBenchPrizes;
  if(totalPrizes>=p.prizes.length)return 4800+totalPrizes*100;
  return 1400*prizes+existingBenchPrizes*400+engineBonus+threatBonus+m.energies.length*50;
 }
 // 4) Bringing an unprotected bench Pokemon into Phantom Dive (60) / Hex Hurl (20) counter-KO range!
 const counterBudget=activePlan?.resolved?.effect==='phantom'?60:activePlan?.resolved?.effect==='hexHurl'?20:0;
 if(!isOppActive&&counterBudget>0&&!g.protectedEffect(m)&&remHp>counterBudget&&remHp<=counterBudget+moveDmg){
  return 950*prizes+engineBonus+threatBonus+m.energies.length*45+Math.max(0,300-remHp)/3;
 }
 // Non-KO chip damage fallback: value engine/threat/energy/low-HP without pretending we gusted m into Active!
 return engineBonus+threatBonus+m.energies.length*45+Math.max(0,300-remHp)/3;
}

function attackOpponentTargetValue(g,seat,option,spec,context){
 const m=option.mon,p=g.p(seat),opp=g.p(1-seat),c=top(m),title=spec.title||'';
 if(/伤害指示物|幻影潜袭|飞来横祸|飞身入场|咒怨炸弹/.test(title)){
  return counterTargetValue(g,seat,option,spec,context);
 }
 const view=cloneGame(g,seat);
 const action=resolveRuntimeAttackAction(view,context,spec);
 if(!action)return opponentTargetValue(g,seat,m);
 const resolved=view.attackFor(action.index,action.copyIndex??null,action.nightId??null);
 const preview=view.previewAttack(action.index,action.energyIds??null,action.copyIndex??null,action.nightId??null);
 const t=preview?.targets?.find(x=>x.targetId===m.id);
 if(!t)return opponentTargetValue(g,seat,m);

 const hasNonDamageEffect=Boolean(
  resolved&&(
   (resolved.effect==='coolingJet'&&c.stage>0&&!view.protectedEffect(m))
   ||(resolved.effect==='burnSelf'&&!view.protectedEffect(m)&&!view.stadiumProtect(m))
   ||['itemlock','phantom','hexHurl'].includes(resolved.effect)
  ),
 );
 if(t.hpLoss<=0&&!hasNonDamageEffect)return -500;

 const activeMon=view.p(seat).active;
 const spikesDmg=(!t.bench&&view.abilityEffect(m)==='spikes'&&t.hpLoss>0&&t.knockOut)?60:0;
 const selfDmg=(resolved?.effect==='burnSelf'?90:resolved?.effect==='tackleSelf'?10:0)+spikesDmg;
 const selfKO=Boolean(activeMon&&selfDmg>0&&activeMon.damage+selfDmg>=view.maxHP(activeMon));
 const ownPrizes=activeMon&&top(activeMon).ex?2:1;
 const oppWinConds=selfKO?(Number(opp.prizes.length<=ownPrizes)+Number(p.bench.length===0)):0;

 let prizes=c.ex?2:1;
 if(resolved?.effect==='amp')prizes+=1;
 if(!t.bench&&p.flags.briar&&activeMon&&top(activeMon).tera)prizes+=1;
 const oppBoardWiped=t.knockOut&&!t.bench&&opp.bench.length===0;
 const myWinConds=t.knockOut?(Number(prizes>=p.prizes.length)+Number(oppBoardWiped)):0;
 const winSafe=oppWinConds===0||myWinConds>oppWinConds;

 const ab=c.ability?.effect;
 const engineBonus=ab&&ACTIVE_ENGINE_ABILITIES.has(ab)?250:ab&&ENGINE_ABILITIES.has(ab)?160:0;
 const oppThreat=teacherAttackThreat(g,1-seat,m);
 const threatBonus=oppThreat>0?140+Math.min(120,oppThreat/5):0;

 if(t.knockOut){
  if(myWinConds>oppWinConds&&myWinConds>0)return 5000+prizes*100+t.hpLoss;
  if(selfKO&&oppWinConds>myWinConds)return -600;
  const selfPen=selfKO&&!winSafe?-1000:0;
  return 1200*prizes+engineBonus+threatBonus+Math.min(3,m.energies.length)*60+t.hpLoss+selfPen;
 }
 return t.hpLoss*4+(c.ex?40:0)+engineBonus*0.5+threatBonus*0.5+Math.min(3,m.energies.length)*35+(t.hpAfter<=60?45:0);
}

export function teacherAnswer(g,seat,spec,context,{knownDeckTop=[]}={}){
 const p=g.p(seat),opp=g.p(1-seat);
 const keys=deckCardKeys(g,seat),evoIndex=buildEvolutionIndex(keys);

 // Exact energy-discard attack planner (Make It Rain / Bellowing Thunder).
 if(context?.action?.type==='attack'&&/淘金潮|极雷轰/.test(spec.title)){
  const plan=teacherAttackPlan(g,seat,context.action);
  const ids=spec.options.filter(o=>plan.energyIds?.includes(o.card?.id)).map(o=>o.id);
  if(validAnswer(spec,ids))return ids;
 }

 // Interactive copy / Night Joker move selection (e.g. Mew copying N's Zoroark ex's Night Joker).
 if(context?.action?.type==='attack'&&/暗夜王牌：选择/.test(spec.title)){
  const view=cloneGame(g,seat),nOpts=view.nightOptions();
  const ranked=spec.options.map((o,i)=>{
   const match=nOpts.find(x=>x.id===o.id||(x.sourceId===o.mon?.id&&`${x.sourceName} · ${x.name}`===o.label));
   const ev=match?teacherAttackPlan(g,seat,{...context.action,nightId:match.id}):null;
   const score=ev?.useful?(ev.gameWinning?5000:0)+ev.guaranteedPrizes*500+(ev.effectiveKo?500:0)+ev.effectiveDamage+(ev.score<0?ev.score:0):-100;
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
  if(ranked.length&&validAnswer(spec,[ranked[0].o.id]))return [ranked[0].o.id];
 }
 if(context?.action?.type==='attack'&&/基因侵入：选择/.test(spec.title)){
  const view=cloneGame(g,seat),cOpts=view.copyOptions();
  const ranked=spec.options.map((o,i)=>{
   const match=cOpts.find(x=>String(x.index)===o.id||`${x.name} ${x.damageText||x.damage||'—'}`===o.label);
   const ev=match?teacherAttackPlan(g,seat,{...context.action,copyIndex:match.index}):null;
   const score=ev?.useful?(ev.gameWinning?5000:0)+ev.guaranteedPrizes*500+(ev.effectiveKo?500:0)+ev.effectiveDamage+(ev.score<0?ev.score:0):-100;
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
  if(ranked.length&&validAnswer(spec,[ranked[0].o.id]))return [ranked[0].o.id];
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

 // Modal choice for Wellspring Mask Ogerpon ex (激流水泵): shuffle 3 energies back for 120 bench snipe ONLY if an unprotected non-Tera bench target exists!
 if(/激流水泵：是否/.test(spec.title)){
  const hasBenchTarget=opp.bench.some(b=>!top(b).tera&&!g.protectedEffect(b));
  const wantYes=hasBenchTarget;
  const match=spec.options.find(o=>o.id===(wantYes?'yes':'no'))
   ||spec.options.find(o=>wantYes?/追加|放回能量/.test(o.label||''):/不放回/.test(o.label||''))
   ||spec.options[0];
  if(match&&validAnswer(spec,[match.id]))return [match.id];
 }

 // Modal choice & energy transfer for Iron Leaves ex (快速游标): switch in ONLY if board energies unlock Prism Edge (GGC 180 / 360 Grass-weak) and improve on Active!
 if(/快速游标：是否/.test(spec.title)){
  const allBoardEnergies=inPlay(p).flatMap(m=>m.energies);
  const grassCount=allBoardEnergies.filter(e=>def(e).energy==='G'||def(e).energy==='*').length;
  const leavesMon=p.bench.find(m=>top(m).key==='ironLeaves')||inPlay(p).find(m=>top(m).key==='ironLeaves');
  let wantYes=false;
  if(leavesMon&&grassCount>=2&&allBoardEnergies.length>=3){
   const curThreat=p.active?teacherAttackThreat(g,seat,p.active):0;
   const sim=planningView(g,seat,leavesMon);
   const sm=sim.p(seat).active;
   // Give it G, G, C to evaluate Prism Edge threat accurately.
   const pool=[...allBoardEnergies];
   let gNeed=2,cNeed=1;
   for(const e of pool){
    if(gNeed>0&&(def(e).energy==='G'||def(e).energy==='*')){sm.energies.push(structuredClone(e));gNeed--;}
    else if(cNeed>0){sm.energies.push(structuredClone(e));cNeed--;}
   }
   const leavesThreat=teacherAttackThreat(sim,seat,sm);
   wantYes=leavesThreat>curThreat+40;
  }
  const match=spec.options.find(o=>o.id===(wantYes?'yes':'no'))
   ||spec.options.find(o=>wantYes?/使用快速游标/.test(o.label||''):/不使用/.test(o.label||''))
   ||spec.options[0];
  if(match&&validAnswer(spec,[match.id]))return [match.id];
 }
 if(/快速游标：选择任意数量的能量转附给铁斑叶ex/.test(spec.title)){
  const grassOpts=spec.options.filter(o=>o.card&&(def(o.card).energy==='G'||def(o.card).energy==='*'));
  const otherOpts=spec.options.filter(o=>!grassOpts.includes(o));
  const picked=[];
  for(const o of grassOpts){if(picked.length<2)picked.push(o.id);}
  for(const o of [...otherOpts,...grassOpts]){
   if(picked.length>=3)break;
   if(!picked.includes(o.id))picked.push(o.id);
  }
  if(validAnswer(spec,picked))return picked;
 }

 // Modal choice for Brock's Scouting (小刚的发掘): 2 Basics vs 1 Evolution.
 if(/小刚的发掘/.test(spec.title)&&spec.options.length===2&&spec.options.every(o=>!o.card&&!o.mon)){
  const needsEvo=inPlay(p).some(m=>{
   const evos=evoIndex.byFrom.get(top(m).name)||[];
   return evos.length>0&&!evos.some(k=>p.hand.some(c=>c.key===k));
  });
  const wantEvo=needsEvo&&(p.bench.length>=3||p.bench.length>=g.benchLimit(p));
  const targetMode=wantEvo?'evolved':'basic';
  const match=spec.options.find(o=>o.ruleFacts?.options?.some(f=>f.mode===targetMode))
   ||spec.options.find(o=>o.id===targetMode)
   ||spec.options.find(o=>wantEvo?/进化/.test(o.label||''):/基础/.test(o.label||''))
   ||spec.options[0];
  if(match&&validAnswer(spec,[match.id]))return [match.id];
 }

 // Eri (枇琶): discard up to 2 of OPPONENT'S BEST items (NOT lowest-value cards)!
 if(/枇琶：选择最多2张物品弃掉/.test(spec.title)){
  const highPriorityItems=new Set(['candy','energypro','secretbox','preciousTrolley','prime','catcher','ultra','vessel','stretcher','electricGenerator','superretrieval','masterBall','scoopCyclone','poffin','nest','switch']);
  const ranked=spec.options.map((o,i)=>{
   const k=o.card?.key;
   const c=k?CARDS[k]:null;
   const score=(c?.ace?240:0)+(highPriorityItems.has(k)?160:60);
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
  const ids=ranked.slice(0,Math.min(spec.max,ranked.length)).map(x=>x.o.id);
  if(validAnswer(spec,ids))return ids;
 }

 // Tool Scrapper (道具拆除器): ONLY remove OPPONENT'S tools, NEVER our own!
 if(/道具拆除器：选择最多2张宝可梦道具/.test(spec.title)){
  const oppToolIds=new Set(inPlay(opp).filter(m=>m.tool).map(m=>m.tool.id));
  const oppOpts=spec.options.filter(o=>oppToolIds.has(o.card?.id)||oppToolIds.has(o.id));
  if(oppOpts.length){
   const ranked=oppOpts.map((o,i)=>{
    const k=o.card?.key;
    const score=(['heroCape','braveryCharm','luxuriousCape','ancientBooster','sparklingCrystal','bindingMochi'].includes(k)?200:120)+(CARDS[k]?.ace?60:0);
    return {o,i,score};
   }).sort((a,b)=>b.score-a.score||a.i-b.i);
   const ids=ranked.slice(0,Math.min(spec.max,ranked.length)).map(x=>x.o.id);
   if(validAnswer(spec,ids))return ids;
  }
 }

 // Happy Switch / Energy Switch: use happySwitchPlan for source energy AND target mon!
 if(/(?:幸福切换|能量转移)：选择自己场上1张已附着的基本能量/.test(spec.title)){
  const plan=happySwitchPlan(g,seat,evoIndex);
  if(plan.useful&&plan.energyId){
   const match=spec.options.find(o=>o.id===plan.energyId||o.card?.id===plan.energyId);
   if(match&&validAnswer(spec,[match.id]))return [match.id];
  }
 }
 if(/(?:幸福切换|能量转移).*转附/.test(spec.title)&&spec.options.every(o=>o.mon)){
  const plan=happySwitchPlan(g,seat,evoIndex);
  if(plan.useful&&plan.targetId){
   const match=spec.options.find(o=>o.mon?.id===plan.targetId);
   if(match&&validAnswer(spec,[match.id]))return [match.id];
  }
 }

 // Strange Hacking (奇异侵入): consolidate damage counters onto highest-prize KO'able opponent Pokemon
 // WITHOUT EVER resurrecting an already-KO'd target! Stop immediately once current KOs already win the game!
 const parseHintMovable=opt=>{
  const m=(opt?.hint||'').match(/可移动(\d+)个/);
  return m?Number(m[1]):(opt?.mon?Math.floor(opt.mon.damage/10):0);
 };
 const safeMovableFrom=(mon,hintMax=null)=>{
  if(!mon)return 0;
  const rawMax=hintMax===null?Math.floor(mon.damage/10):hintMax;
  // If mon is ALREADY at or above lethal HP, ONLY move strict overkill surplus counters (never save it!).
  if(mon.damage>=g.maxHP(mon)){
   const overkill=Math.floor((mon.damage-g.maxHP(mon))/10);
   return Math.max(0,Math.min(rawMax,overkill));
  }
  return Math.max(0,rawMax);
 };
 if(/奇异侵入：选择移出指示物的目标/.test(spec.title)){
  const oppMons=inPlay(opp);
  const alreadyKOPrizes=oppMons.filter(m=>m.damage>=g.maxHP(m)).reduce((acc,m)=>acc+(top(m).ex?2:1),0);
  const oppAllKO=oppMons.length>0&&oppMons.every(m=>m.damage>=g.maxHP(m));
  if((alreadyKOPrizes>=p.prizes.length||oppAllKO)&&validAnswer(spec,[]))return [];

  const eligible=oppMons.filter(m=>!g.protectedEffect(m));
  const safeMap=new Map();
  for(const o of spec.options){
   if(o.mon)safeMap.set(o.mon.id,safeMovableFrom(o.mon,parseHintMovable(o)));
  }
  const totalSafe=[...safeMap.values()].reduce((a,b)=>a+b,0);
  const koTarget=eligible
   .filter(t=>{
    const rem=g.maxHP(t)-t.damage;
    if(rem<=0)return false; // Already KO'd!
    const availForT=totalSafe-(safeMap.get(t.id)||0);
    return availForT>=Math.ceil(rem/10);
   })
   .sort((a,b)=>(top(b).ex?2:1)-(top(a).ex?2:1)||(g.maxHP(a)-a.damage)-(g.maxHP(b)-b.damage))[0];
  if(!koTarget){
   if(validAnswer(spec,[]))return [];
  }else{
   // Pick a source with strictly positive safeMovable (prefer alive non-target first, then overkill surplus).
   const srcOpts=spec.options
    .filter(o=>o.mon&&o.mon.id!==koTarget.id&&(safeMap.get(o.mon.id)||0)>0)
    .sort((a,b)=>{
     const aDead=a.mon.damage>=g.maxHP(a.mon)?1:0;
     const bDead=b.mon.damage>=g.maxHP(b.mon)?1:0;
     return aDead-bDead||(safeMap.get(b.mon.id)||0)-(safeMap.get(a.mon.id)||0);
    });
   if(srcOpts.length&&validAnswer(spec,[srcOpts[0].id]))return [srcOpts[0].id];
   if(validAnswer(spec,[]))return [];
  }
 }
 if(/奇异侵入：选择接收目标/.test(spec.title)){
  const eligible=inPlay(opp).filter(m=>!g.protectedEffect(m));
  const totalSafe=eligible.reduce((acc,m)=>acc+safeMovableFrom(m),0);
  const ranked=spec.options.map((o,i)=>{
   const m=o.mon,rem=g.maxHP(m)-m.damage;
   if(rem<=0)return {o,i,score:-1000}; // Never waste counters on an already-KO'd target!
   const availForM=totalSafe-safeMovableFrom(m);
   const canKO=availForM>=Math.ceil(rem/10);
   const score=(canKO?2000*(top(m).ex?2:1):0)+(top(m).ex?120:0)-rem;
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);
  if(ranked.length&&validAnswer(spec,[ranked[0].o.id]))return [ranked[0].o.id];
 }
 if(/奇异侵入：移动几个/.test(spec.title)){
  const lastSrc=context?.selections?.slice().reverse().find(s=>/移出指示物/.test(s.title||'')&&s.targets?.length)?.targets?.[0];
  const lastDest=context?.selections?.slice().reverse().find(s=>/接收目标/.test(s.title||'')&&s.targets?.length)?.targets?.[0];
  const srcMon=lastSrc?g.mon(lastSrc.id,1-seat):null;
  const destMon=lastDest?g.mon(lastDest.id,1-seat):null;
  const maxSafeSrc=srcMon&&srcMon.damage>=g.maxHP(srcMon)?Math.max(1,Math.floor((srcMon.damage-g.maxHP(srcMon))/10)):Infinity;
  const sorted=[...spec.options].sort((a,b)=>(numericChoiceValue(a)??0)-(numericChoiceValue(b)??0));
  if(destMon){
   const needed=Math.ceil(Math.max(0,g.maxHP(destMon)-destMon.damage)/10);
   const targetCount=Math.min(needed||1,maxSafeSrc);
   const exact=sorted.find(o=>numericChoiceValue(o)===targetCount)
    ||sorted.filter(o=>(numericChoiceValue(o)??0)<=maxSafeSrc).at(-1)
    ||sorted[0];
   if(exact&&validAnswer(spec,[exact.id]))return [exact.id];
  }
  const safeBest=sorted.filter(o=>(numericChoiceValue(o)??0)<=maxSafeSrc).at(-1)||sorted[0];
  if(safeBest&&validAnswer(spec,[safeBest.id]))return [safeBest.id];
 }

 // Numeric choice ONLY when options are pure numeric counts (never intercept Pokemon target choices!).
 if(/分配几个|伤害指示物/.test(spec.title)&&spec.options.length>0&&spec.options.every(o=>!o.mon&&numericChoiceValue(o)!==null)){
  if(/分配几个/.test(spec.title)){
   const lastTarget=context?.selections?.slice().reverse().find(s=>s.targets?.length)?.targets?.at(-1);
   const targetMon=(lastTarget&&opp.bench.find(m=>m.id===lastTarget.id))
    ||opp.bench.find(m=>spec.title.includes(top(m).name));
   if(targetMon){
    const remHp=Math.max(0,g.maxHP(targetMon)-targetMon.damage);
    const needed=Math.ceil(remHp/10);
    if(needed>0){
     const sorted=[...spec.options].sort((a,b)=>(numericChoiceValue(a)??0)-(numericChoiceValue(b)??0));
     const exact=sorted.find(o=>numericChoiceValue(o)===needed)||sorted.at(-1);
     if(exact&&validAnswer(spec,[exact.id]))return [exact.id];
    }
   }
  }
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

 // Pokemon target choices (energy attach, tool attach, evolve, gust, promote, Turo, Adrena, attack targets).
 const hasMons=spec.options.length>0&&spec.options.every(o=>o.mon);
 if(hasMons){
  const energyInfo=resolveChoiceEnergy(g,seat,spec,context);
  const toolCard=context?.cardId&&p.hand.find(c=>c.id===context.cardId&&def(c).kind==='tool');
  const uniqueDiscardBasic=energyInfo?.discardPool
   ?[...new Map(p.discard.filter(c=>def(c).basic).map(c=>[c.key,c])).values()]
   :[];
  const isMultiCharge=/电电充能|过量放电|燃烧充能|电气发生器/.test(spec.title);
  const isOvervolt=/过量放电/.test(spec.title);
  const isMainPhaseAccel=isOvervolt||/电气发生器/.test(spec.title);
  // Whole-bundle combinatorial planner for multi-energy accelerators (Jolt Charge, Overvolt, Electric Generator, Burning Charge)!
  // For Overvolt & Electric Generator, run even on the final energy (queue.length >= 1) so execution stays 100% consistent
  // with the winning plan and NEVER attaches energy to the self-KO'ing Magneton!
  if(isMultiCharge&&energyInfo&&!energyInfo.discardPool&&energyInfo.queue?.length>=(isMainPhaseAccel?1:2)&&spec.min===1&&spec.max===1){
   const plannedId=planEnergyBundleTarget(g,seat,energyInfo.queue,spec.options,evoIndex,{
    allToOne:/燃烧充能/.test(spec.title),
    isJoltCharge:/电电充能/.test(spec.title),
    isMainPhaseAccel,
    excludeMonId:isOvervolt?(context?.action?.id||null):null,
   });
   if(plannedId&&validAnswer(spec,[plannedId]))return [plannedId];
  }
  const ranked=spec.options.map((o,i)=>{
   const m=o.mon;let score=0;
   if(/弗图博士.*收回/.test(spec.title))score=teacherReturnTargetValue(g,seat,m);
   else if(/牡丹|宝可梦旋风回收机/.test(spec.title))score=teacherReturnTargetValue(g,seat,m,{keepsAttachments:true});
   else if(/伟大巨树：选择基础宝可梦/.test(spec.title)){
    const s2Keys=evoIndex.stage2ByBasic.get(top(m).name)||[];
    const s1Keys=evoIndex.byFrom.get(top(m).name)||[];
    const s2Bonus=s2Keys.length?220+Math.max(0,...s2Keys.map(k=>matchupAttackerBonus(g,seat,CARDS[k])+((CARDS[k]?.ability?.effect&&ENGINE_ABILITIES.has(CARDS[k].ability.effect))?90:0))):0;
    const s1Bonus=s1Keys.length?100:0;
    score=s2Bonus+s1Bonus+(m.energies.length*20)+(m.id===p.active?.id?25:0);
   }
   else if(/亢奋脑力.*从哪只/.test(spec.title))score=Math.min(30,m.damage)+(g.maxHP(m)-m.damage<=30?20:0);
   else if(energyInfo&&g.owner(m)===seat){
    if(energyInfo.discardPool){
     score=uniqueDiscardBasic.length
      ?Math.max(...uniqueDiscardBasic.map(e=>teacherAttachmentValue(g,seat,m,e,evoIndex,{fromHand:false,multiCharge:isMultiCharge})))
      :unknownEnergyAttachmentValue(g,seat,m);
    }else if(energyInfo.card){
     score=teacherAttachmentValue(g,seat,m,energyInfo.card,evoIndex,{fromHand:energyInfo.fromHand,selfDamage:energyInfo.selfDamage||0,multiCharge:isMultiCharge});
    }else{
     score=unknownEnergyAttachmentValue(g,seat,m);
    }
   }else if(toolCard&&g.owner(m)===seat)score=toolTargetValue(g,seat,m,toolCard,evoIndex);
   else if(g.owner(m)!==seat){
    if(/咒怨炸弹/.test(spec.title)){
     const srcMon=context?.action?.id?g.mon(context.action.id,seat):null;
     const blast=srcMon?cursedBlastPlan(g,seat,srcMon):null;
     score=blast?.useful&&blast.targetId===m.id?10000:counterTargetValue(g,seat,o,spec,context);
    }else if(/亢奋脑力：选择对方宝可梦/.test(spec.title)){
     score=adrenaTargetValue(g,seat,m,context);
    }else if(context?.action?.type==='attack'||/伤害指示物|飞身入场/.test(spec.title)){
     score=attackOpponentTargetValue(g,seat,o,spec,context);
    }else{
     score=opponentTargetValue(g,seat,m);
    }
   }else if(/新的战斗|换入|交换/.test(spec.title))score=promoteTargetValue(g,seat,m,evoIndex);
   else{
    const ready=top(m).attacks.some(a=>g.energyOK(m,g.attackCost(m,a)));
    score=(ready?120:0)+(g.maxHP(m)-m.damage)/10+(top(m).ex?5:0);
   }
   return {o,i,score};
  }).sort((a,b)=>b.score-a.score||a.i-b.i);

  let n=Math.min(spec.max,Math.max(spec.min,1));
  // Multi-target free energy acceleration (Sada / Glass Trumpet): take up to spec.max useful targets,
  // and submit ids in spec.options order so engine processing order matches TrainingEnv's recorded selections order!
  if(energyInfo?.discardPool&&spec.max>n){
   const usefulCount=ranked.filter(x=>x.score>0).length;
   n=Math.min(spec.max,Math.max(spec.min,usefulCount||n));
  }
  const ids=ranked.slice(0,n).map(x=>x.o.id);
  if(energyInfo?.discardPool&&ids.length>1){
   const optOrder=new Map(spec.options.map((o,i)=>[o.id,i]));
   ids.sort((a,b)=>optOrder.get(a)-optOrder.get(b));
  }
  if(validAnswer(spec,ids))return ids;
 }

 // Card search / recovery / prize selection (Principle 5: greedy iterative diversity for multi-pick!).
 const isCardChoice=spec.options.length>0&&spec.options.some(o=>o.card?.key);
 if(isCardChoice){
  // Crispin (赤松) exact 2-energy + hand-vs-attach planner for Eevee Box & multi-color Tera decks!
  // Step 1/2: pick 2 distinct Basic energies that best unlock a same-turn attack/KO via (1 free board attach + optional manual attach).
  if(/赤松：选择第[12]张不同属性的基本能量/.test(spec.title)&&spec.options.every(o=>o.card?.key&&def(o.card)?.kind==='energy')){
   const priorEnergyKeys=(context?.selections||[]).flatMap(s=>s.cards||[]).filter(k=>CARDS[k]?.kind==='energy');
   const evalCrispinPair=(kA,kB)=>{
    let best=-1e6;
    const keys=kB?[kA,kB]:[kA];
    // Try attaching each energy directly to a board mon (and optionally manual-attaching the other if !p.flags.energy).
    for(const m of inPlay(p)){
     for(let i=0;i<keys.length;i++){
      const boardKey=keys[i],handKey=keys.length>1?keys[1-i]:null;
      if(keys.length===1){
       // Only 1 energy picked -> goes to hand, NOT board!
       const sc=!p.flags.energy?teacherAttachmentValue(g,seat,m,{key:boardKey,id:'cr-h'},evoIndex,{fromHand:true}):20;
       if(sc>best)best=sc;
       continue;
      }
      const bundle=p.flags.energy?[boardKey]:[boardKey,handKey];
      const sc=scoreMonWithBundle(g,seat,m,bundle,evoIndex,{isMainPhaseAccel:true});
      if(sc>best)best=sc;
      // Also check splitting: attach boardKey to m, manual attach handKey to another mon!
      if(!p.flags.energy&&handKey){
       const scSplit=scoreMonWithBundle(g,seat,m,[boardKey],evoIndex,{isMainPhaseAccel:true});
       if(scSplit>best)best=scSplit;
      }
     }
    }
    return best;
   };
   const uniqueOpts=[];
   const seenTypes=new Set();
   for(const o of spec.options){
    const et=def(o.card).energy;
    if(!seenTypes.has(et)){seenTypes.add(et);uniqueOpts.push(o);}
   }
   let bestOpt=null,bestScore=-Infinity;
   if(priorEnergyKeys.length===0&&uniqueOpts.length>=2){
    for(let i=0;i<uniqueOpts.length;i++){
     for(let j=i+1;j<uniqueOpts.length;j++){
      const sc=evalCrispinPair(uniqueOpts[i].card.key,uniqueOpts[j].card.key);
      if(sc>bestScore){bestScore=sc;bestOpt=uniqueOpts[i];}
     }
    }
   }else{
    for(const o of uniqueOpts){
     const sc=priorEnergyKeys.length?evalCrispinPair(priorEnergyKeys[0],o.card.key):evalCrispinPair(o.card.key,null);
     if(sc>bestScore){bestScore=sc;bestOpt=o;}
    }
   }
   if(bestOpt&&bestScore>-1e5&&validAnswer(spec,[bestOpt.id]))return [bestOpt.id];
  }
  // Step 3: "赤松：选择1张能量加入手牌" — REMEMBER: the OTHER energy gets attached to board for FREE!
  // So pick the hand card that leaves the BEST free-attach energy for the board (critical when p.flags.energy is already true!).
  if(/赤松：选择1张能量加入手牌/.test(spec.title)&&spec.options.length>=2&&spec.options.every(o=>o.card?.key&&def(o.card)?.kind==='energy')){
   let bestHandOpt=spec.options[0],bestTotal=-Infinity;
   for(const handOpt of spec.options){
    const boardOpt=spec.options.find(x=>x.id!==handOpt.id);
    if(!boardOpt)continue;
    let bestBoard=-1e6;
    for(const m of inPlay(p)){
     const scBoard=scoreMonWithBundle(g,seat,m,[boardOpt.card.key],evoIndex,{isMainPhaseAccel:true});
     const scBoth=!p.flags.energy?scoreMonWithBundle(g,seat,m,[boardOpt.card.key,handOpt.card.key],evoIndex,{isMainPhaseAccel:true}):scBoard;
     const val=Math.max(scBoard,scBoth);
     if(val>bestBoard)bestBoard=val;
    }
    // Slight preference to keep a color we don't already hold in hand when both board outcomes tie.
    const dupHandPen=p.hand.some(c=>def(c).kind==='energy'&&def(c).energy===def(handOpt.card).energy)?-8:0;
    const total=bestBoard+dupHandPen;
    if(total>bestTotal){bestTotal=total;bestHandOpt=handOpt;}
   }
   if(validAnswer(spec,[bestHandOpt.id]))return [bestHandOpt.id];
  }

  // Per-target energy pick (e.g. Sada / Glass Trumpet: "给X选择1张...基本能量") scores directly for target mon!
  if(/给.+选择1张.*基本能量/.test(spec.title)&&spec.options.every(o=>o.card?.key&&def(o.card)?.kind==='energy')){
   const priorTargetStep=(context?.selections||[]).find(s=>s.targets?.length>0);
   const priorEnergyPicks=(context?.selections||[]).filter(s=>s.targets?.length===0&&/选择1张.*基本能量/.test(s.title||'')).length;
   const targetId=priorTargetStep?.targets?.[priorEnergyPicks]?.id;
   const indexedMon=targetId?g.mon(targetId,seat):null;
   const targetMon=(indexedMon&&spec.title.includes(`给${top(indexedMon).name}选择`))
    ?indexedMon
    :inPlay(p).find(m=>spec.title.includes(`给${top(m).name}选择`));
   if(targetMon){
    const ranked=spec.options.map((o,i)=>({
     o,i,
     score:teacherAttachmentValue(g,seat,targetMon,o.card,evoIndex,{fromHand:false}),
    })).sort((a,b)=>b.score-a.score||a.i-b.i);
    const ids=ranked.slice(0,Math.min(spec.max,Math.max(spec.min,1))).map(x=>x.o.id);
    if(validAnswer(spec,ids))return ids;
   }
  }

  const remaining=[...spec.options];
  const picked=[],pickedKeys=new Set();
  const maxTake=Math.min(spec.max,remaining.length);
  const isRecovery=/回收|弃牌区/.test(spec.title);
  const directToBench=/直接放入备战区|放入备战区|深钵镇/.test(spec.title)||Boolean(context?.cardKey&&BENCH_BALL_CARDS.has(context.cardKey));
  while(picked.length<maxTake&&remaining.length>0){
   let bestIdx=0,bestScore=-Infinity;
   for(let i=0;i<remaining.length;i++){
    const o=remaining[i];
    const score=o.card?.key?searchCardValue(g,seat,o.card,evoIndex,pickedKeys,{directToBench,isRecovery}):0;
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
