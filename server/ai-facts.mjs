import {Game,def,inPlay} from '../dist/engine.js';
import {evolutionFacts} from './ai-evolution.mjs';
import {attachmentFacts} from './ai-attachments.mjs';

// Derived rule facts only: never inspect hidden card identities, rank or select actions.
export function survivalFacts(g,seat){
 const p=g.p(seat),count=inPlay(p).length,limit=g.benchLimit(p),setup=g.s.phase==='setup',replacements=p.bench.filter(m=>m.damage<g.maxHP(m)).length;
 return {phase:setup?'opening_placement':'battle',pokemonInPlay:count,benchCount:p.bench.length,benchLimit:limit,emptyBenchSlots:Math.max(0,limit-p.bench.length),
  activeRemainingHP:p.active?Math.max(0,g.maxHP(p.active)-p.active.damage):null,
  activeIsOnlyPokemon:!!p.active&&count===1,
  remainingBenchPokemon:replacements,noReplacementAfterActiveKO:!!p.active&&replacements===0,
  rule:setup?'准备阶段可收回重摆，不会因暂时场空立即输；正式对局中，结算后场上没有可继续战斗的宝可梦会触发场空败北条件。':'结算后己方场上没有可继续战斗的宝可梦会触发场空败北条件，不必等对手拿完奖赏；同时达成的胜负条件由引擎判定。'};
}

function stadiumUse(g,seat,key){
 const p=g.p(seat),slots=Math.max(0,g.benchLimit(p)-p.bench.length);
 if(key==='nightAcademy')return {summary:'手牌1张放回己方牌库顶，不洗牌。',destination:'deckTop',maxCards:1,shufflesDeck:false};
 if(key==='townStore')return {summary:'从牌库找1张宝可梦道具加入手牌并洗牌。',destination:'hand',maxCards:1,searchResultUnknown:true,shufflesDeck:true};
 if(key==='grandTree')return {summary:'可从牌库将已在场的基础宝可梦进化至1阶，再选2阶。随后洗牌。',destination:'field',maxCards:2,searchResultUnknown:true,shufflesDeck:true};
 if(key==='artazon')return {summary:'检索最多1只无规则框基础宝可梦直接放入备战区，然后洗牌；不经过手牌，不触发从手牌登场的特性。',destination:'bench',maxBenchAdded:Math.min(1,slots),searchResultUnknown:true,shufflesDeck:true};
 if(key==='levincia'){const n=p.discard.filter(c=>def(c).kind==='energy'&&def(c).basic&&def(c).energy==='L').length;return {summary:'从弃牌区回收最多2张基本雷能量到手牌，不附能，不增加场上宝可梦。',destination:'hand',eligibleInDiscard:n,maxRecovered:Math.min(2,n),fieldPokemonDelta:0};}
 if(key==='spikemuth')return {summary:'检索最多1张玛俐的宝可梦加入手牌，然后洗牌；不直接放入场上。',destination:'hand',maxCards:1,fieldPokemonDelta:0,searchResultUnknown:true,shufflesDeck:true};
 return null;
}

function viewWithCard(g,seat,card,stadium=false){
 // Sharing read-only zones is safe: Game.check does not execute or mutate an action.
 const p=g.p(seat),player={...p,hand:stadium?p.hand.filter(c=>c.id!==card.id):p.hand.some(c=>c.id===card.id)?p.hand:[...p.hand,card]};
 return new Game({...g.s,current:seat,players:g.s.players.map((p,i)=>i===seat?player:p),...(stadium?{stadium:{card,owner:seat,usedTurn:-1}}:{})});
}
function checkAction(g,action){try{g.check(action);return {legal:true};}catch(e){return {legal:false,reason:e.message};}}

export function cardUseEffect(g,seat,card){
 const p=g.p(seat),c=def(card),key=card.key,slots=Math.max(0,g.benchLimit(p)-p.bench.length);
 if(c.kind==='pokemon')return c.stage===0?{summary:g.s.phase==='setup'&&!p.active?'将基础宝可梦放入战斗场。':'将基础宝可梦从手牌放入备战区；登场效果另行结算。',fieldPokemonDelta:1,pokemonAfterDirectPlacement:inPlay(p).length+1}:{summary:'选择匹配的场上宝可梦进化；保留原宝可梦及附着牌，场上宝可梦总数不增加。',fieldPokemonDelta:0};
 if(c.kind==='energy')return {summary:key==='jet'?'通常附能次数消耗1次；附给备战宝可梦时，还会将它与战斗宝可梦交换，不增加宝可梦数量。':'将这张能量附着给稍后选择的己方宝可梦；通常附能次数消耗1次，不增加宝可梦数量。',fieldPokemonDelta:0,manualEnergyUses:1,...(g.p(seat).hand.some(c=>c.id===card.id)?{attachmentComparison:attachmentFacts(g,seat,card)}:{})};
 if(c.kind==='tool')return {summary:'将道具附着给稍后选择的己方宝可梦；道具效果及是否被消除由当前场面决定。',fieldPokemonDelta:0,...(g.p(seat).hand.some(c=>c.id===card.id)?{attachmentComparison:attachmentFacts(g,seat,card)}:{})};
 if(c.kind==='stadium'){
  const view=viewWithCard(g,seat,card,true),use=stadiumUse(view,seat,key),availability=use?checkAction(view,{type:'stadium'}):null;
  return {summary:'替换场上的竞技场；出牌本身不会自动发动竞技场的主动检索或回收效果。',fieldPokemonDelta:0,replaces:g.s.stadium?def(g.s.stadium.card).name:null,...(use?{separateActivation:{...use,availableAfterPlay:availability.legal,...(!availability.legal?{unavailableReason:availability.reason}:{})}}:{})};
 }
 if(key==='electricGenerator')return {summary:c.text,destination:'bench',maxBasicEnergy:2,manualEnergyUses:0,shufflesDeck:true};
 if(key==='brock')return {summary:c.text,destination:'hand',maxCards:2,searchResultUnknown:true,shufflesDeck:true};
 if(key==='sacredAsh')return {summary:c.text,destination:'deck',maxCards:5,shufflesDeck:true};
 if(key==='eri')return {summary:c.text,destination:'opponentDiscard',maxCards:2};
 if(key==='poffin'||key==='nest')return {summary:key==='poffin'?'检索最多2只HP不超过70的基础宝可梦直接放入备战区，然后洗牌。':'检索最多1只基础宝可梦直接放入备战区，然后洗牌。',destination:'bench',maxBenchAdded:Math.min(key==='poffin'?2:1,slots),searchResultUnknown:true,shufflesDeck:true};
 if(['ultra','pad','cilan','technoRadar','hilda','bug'].includes(key))return {summary:'按卡面条件检索并加入手牌，然后洗牌；拿到基础宝可梦后仍需另行从手牌摆放，进化卡仍需另行进化。',destination:'hand',fieldPokemonDelta:0,searchResultUnknown:true,shufflesDeck:true,...(key==='ultra'?{discardOtherHandCards:2}:key==='technoRadar'?{discardOtherHandCards:1}:{})};
 if(key==='arven')return {summary:'检索最多1张物品和1张宝可梦道具加入手牌，然后洗牌；取得的牌不会在本动作中自动使用。',destination:'hand',fieldPokemonDelta:0,maxItems:1,maxTools:1,shufflesDeck:true};
 if(key==='energypro'||key==='energysearch'||key==='vessel')return {summary:'按卡面条件检索基本能量到手牌，然后洗牌；不会直接附能，也不会增加场上宝可梦。',destination:'hand',fieldPokemonDelta:0,searchResultUnknown:true,shufflesDeck:true,...(key==='energypro'?{atMostOnePerEnergyType:true}:{})};
 if(key==='superretrieval'||key==='energyRetrieval'){
  const n=p.discard.filter(c=>def(c).kind==='energy'&&def(c).basic).length;
  return {summary:key==='superretrieval'?'弃另外2张手牌，再回收出牌前弃牌区中最多4张基本能量到手牌；不能回收本次弃作费用的能量。':'从弃牌区回收最多2张基本能量到手牌。',destination:'hand',fieldPokemonDelta:0,eligibleInDiscard:n,maxRecovered:Math.min(key==='superretrieval'?4:2,n),...(key==='superretrieval'?{discardOtherHandCards:2}:{})};
 }
 if(key==='research')return {summary:'弃掉其他全部手牌，抽最多7张；不会直接增加场上宝可梦。',fieldPokemonDelta:0,otherHandCardsDiscarded:p.hand.filter(c=>c.id!==card.id).length,cardsDrawn:Math.min(7,p.deck.length)};
 if(key==='cipher')return {summary:'选择2张牌，洗其余牌库，再将所选牌按指定顺序放在牌库顶；本动作不把它们加入手牌。',destination:'deck_top',fieldPokemonDelta:0,cardsDrawn:0,shufflesDeck:true};
 if(key==='candy')return {summary:'按神奇糖果条件进化场上的基础宝可梦，场上宝可梦总数不增加。',fieldPokemonDelta:0};
 if(key==='switch'||key==='prime'||key==='kieran')return {summary:'按所选效果交换战斗与备战宝可梦（乌栗也可选择增伤）；交换不会增加场上宝可梦总数。',fieldPokemonDelta:0};
 return null;
}

export function directActionEffect(g,seat,action){
 if(action.type==='play'){const card=g.p(seat).hand.find(c=>c.id===action.id);if(!card)return null;const effect=cardUseEffect(g,seat,card),evolution=evolutionFacts(g,seat,card);return evolution?{...effect,evolutionComparison:evolution}:effect;}
 if(action.type==='stadium')return stadiumUse(g,seat,g.s.stadium?.card.key);
 if(action.type==='end')return {summary:'结束本回合并结算宝可梦检查；若对局未结束，再开始对方回合。',fieldPokemonDelta:0};
 if(action.type==='ready')return {summary:'确认当前开局摆放，不会自动补放手牌中的基础宝可梦。',fieldPokemonDelta:0};
 if(action.type==='setupReturn')return {summary:'将已摆放的宝可梦收回手牌；这是准备阶段的调整，不因暂时没有战斗宝可梦而判负。',fieldPokemonDelta:-1};
 if(action.type==='retreat')return {summary:'支付撤退费用后交换战斗与备战宝可梦；场上宝可梦总数不增加。',fieldPokemonDelta:0};
 return null;
}

export function acquiredCardUseFacts(g,seat,card){
 const availability=checkAction(viewWithCard(g,seat,card),{type:'play',id:card.id}),effect=cardUseEffect(g,seat,card);
 return {...(effect?{directEffect:effect}:{}),playableWithCurrentResources:availability.legal,...(!availability.legal?{unavailableReason:availability.reason}:{})};
}
