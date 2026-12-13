import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {legalBattleActions} from '../dist/battle-records.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {legalActions,actionDescription} from '../server/ai-policy.mjs';
import {candidateFacts,decisionTask} from '../server/ai-decisions.mjs';
import {survivalFacts,cardUseEffect,directActionEffect,acquiredCardUseFacts} from '../server/ai-facts.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';
import {modelRequest} from '../server/ai-client.mjs';

const deck={id:'facts-test',name:'规则事实测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`facts-${serial++}`});
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:5,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.bench=[];p.hand=[];p.discard=[];p.deck=[card('gimmighoul'),card('gholdengo'),card('metal')];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}
 return g;
}
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('facts test did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}

test('survival facts distinguish a lone active, available replacements and temporary empty slots',()=>{
 const g=battle(),p=g.p();p.active.damage=20;const before=structuredClone(g.s),solo=survivalFacts(g,1);
 assert.equal(solo.pokemonInPlay,1);assert.equal(solo.benchCount,0);assert.equal(solo.activeRemainingHP,50);assert.equal(solo.noReplacementAfterActiveKO,true);assert.match(solo.rule,/不必等对手拿完奖赏/);assert.deepEqual(g.s,before);
 p.bench=[g.makeMon(card('mew'))];assert.equal(survivalFacts(g,1).noReplacementAfterActiveKO,false);p.bench[0].damage=180;assert.equal(survivalFacts(g,1).remainingBenchPokemon,0);assert.equal(survivalFacts(g,1).noReplacementAfterActiveKO,true);
 p.active=null;p.bench[0].damage=0;assert.equal(survivalFacts(g,1).activeRemainingHP,null);assert.equal(survivalFacts(g,1).activeIsOnlyPokemon,false);assert.equal(survivalFacts(g,1).remainingBenchPokemon,1);
 g.s.stadium={card:card('areaZero'),owner:1,usedTurn:-1};p.active=g.makeMon(card('ogerpon'));assert.equal(survivalFacts(g,1).benchLimit,8);assert.equal(survivalFacts(g,1).emptyBenchSlots,7);
});

test('setup risk describes a later defeat condition and never treats legal rearrangement as an immediate loss',()=>{
 const g=battle();g.s.phase='setup';g.s.setupDone=[false,false];const facts=survivalFacts(g,1);assert.equal(facts.phase,'opening_placement');assert.match(facts.rule,/不会因暂时场空立即输/);
 const actions=legalActions({game:g,phase:'battle',busy:false},1);assert.ok(actions.some(a=>a.type==='setupReturn'));assert.ok(actions.some(a=>a.type==='ready'));
 const effect=directActionEffect(g,1,{type:'setupReturn',id:g.p().active.id});assert.equal(effect.fieldPokemonDelta,-1);assert.match(effect.summary,/不因暂时没有战斗宝可梦而判负/);
});

test('the reported opening exposes Artazon activation separately from an unproductive Levincia',()=>{
 const g=battle(),p=g.p();p.hand=['artazon','levincia','energypro','water'].map(card);const before=structuredClone(g.s),facts=p.hand.map(c=>candidateFacts(g,{type:'play',id:c.id},1));
 const artazon=facts.find(c=>c.cardKey==='artazon').directEffect,levincia=facts.find(c=>c.cardKey==='levincia').directEffect;
 assert.equal(artazon.fieldPokemonDelta,0);assert.match(artazon.summary,/不会自动发动/);assert.equal(artazon.separateActivation.availableAfterPlay,true);assert.equal(artazon.separateActivation.destination,'bench');assert.equal(artazon.separateActivation.maxBenchAdded,1);assert.equal(artazon.separateActivation.searchResultUnknown,true);
 assert.equal(levincia.separateActivation.eligibleInDiscard,0);assert.equal(levincia.separateActivation.maxRecovered,0);assert.equal(levincia.separateActivation.availableAfterPlay,false);assert.match(levincia.separateActivation.unavailableReason,/没有基本雷能量/);assert.deepEqual(g.s,before);
 p.discard.push(card('lightning'));const next=cardUseEffect(g,1,p.hand[1]);assert.equal(next.separateActivation.eligibleInDiscard,1);assert.equal(next.separateActivation.availableAfterPlay,true);
 p.itemLockTurn=g.s.turn;p.itemLockName='痒痒花粉';assert.equal(cardUseEffect(g,1,p.hand[0]).separateActivation.availableAfterPlay,true);
});

test('placement, evolution, search-to-hand and search-to-bench have different direct effects',()=>{
 const g=battle();
 assert.equal(cardUseEffect(g,1,card('gimmighoul')).fieldPokemonDelta,1);assert.equal(cardUseEffect(g,1,card('gholdengo')).fieldPokemonDelta,0);assert.equal(cardUseEffect(g,1,card('candy')).fieldPokemonDelta,0);
 const ultra=cardUseEffect(g,1,card('ultra'));assert.equal(ultra.destination,'hand');assert.equal(ultra.fieldPokemonDelta,0);assert.equal(ultra.discardOtherHandCards,2);assert.match(ultra.summary,/仍需另行从手牌摆放/);
 for(const key of ['poffin','nest']){const effect=cardUseEffect(g,1,card(key));assert.equal(effect.destination,'bench');assert.equal(effect.searchResultUnknown,true);assert.equal(effect.shufflesDeck,true);assert.equal(effect.maxBenchAdded,key==='poffin'?2:1);}
 g.p().bench=Array.from({length:4},()=>g.makeMon(card('gimmighoul')));assert.equal(cardUseEffect(g,1,card('poffin')).maxBenchAdded,1);
 assert.equal(cardUseEffect(g,1,card('energypro')).fieldPokemonDelta,0);assert.equal(cardUseEffect(g,1,card('energypro')).atMostOnePerEnergyType,true);assert.equal(cardUseEffect(g,1,card('cipher')).cardsDrawn,0);assert.equal(cardUseEffect(g,1,card('cipher')).destination,'deck_top');
});

test('Arven options expose recovery resources and item-lock conditions without automatically using the selected card',()=>{
 const g=battle(),p=g.p(),options=['poffin','superretrieval','balloon','poffin'].map(key=>{const c=card(key);return {id:c.id,card:c,label:key};});p.itemLockTurn=g.s.turn;p.itemLockName='痒痒花粉';
 const spec={title:'派帕：选择最多1张物品',owner:1,min:0,max:1,options},before=structuredClone(g.s),obs=observation({game:g},1,spec),[poffin,retrieval,balloon]=obs.choice.options;
 assert.match(obs.choice.useFactsScope,/本次选卡不会自动执行/);assert.equal(poffin.useFacts.directEffect.destination,'bench');assert.equal(poffin.useFacts.playableWithCurrentResources,false);assert.match(poffin.useFacts.unavailableReason,/物品/);assert.equal(retrieval.useFacts.directEffect.eligibleInDiscard,0);assert.equal(balloon.useFacts.playableWithCurrentResources,true);assert.deepEqual(g.s,before);
 const compact=compactObservation(obs),group=compact.choice.options.find(o=>o.useFactsRef==='poffin');assert.equal(group.ids.length,2);assert.equal(compact.cardRules.poffin.useFacts.directEffect.destination,'bench');assert.equal(compact.cardRules.superretrieval.useFacts.directEffect.maxRecovered,0);
 delete p.itemLockTurn;p.hand=[card('water'),card('fire')];p.discard=[card('metal'),card('psychic'),card('dark')];const facts=acquiredCardUseFacts(g,1,card('superretrieval'));assert.equal(facts.playableWithCurrentResources,true);assert.equal(facts.directEffect.maxRecovered,3);assert.equal(facts.directEffect.discardOtherHandCards,2);assert.match(facts.directEffect.summary,/不能回收本次弃作费用/);
});

test('hidden choice cards receive no acquisition facts and generic search options keep their original scope',()=>{
 const g=battle(),spec={title:'派帕：选择最多1张物品',owner:1,min:1,max:1,hidden:true,options:[{id:'hidden',card:{hidden:true}}]},obs=observation({game:g},1,spec);assert.equal(obs.choice.options[0].useFacts,undefined);
 const other=observation({game:g},1,{...spec,title:'弃掉1张手牌',hidden:false,options:[{id:'o0',card:card('poffin')}]});assert.equal(other.choice.useFactsScope,undefined);assert.equal(other.choice.options[0].useFacts,undefined);
});

test('facts do not enumerate a hidden deck or prizes, infer matching search targets, or mutate the game',()=>{
 const g=battle(),p=g.p(),keys=['artazon','levincia','poffin','nest','arven','ultra','superretrieval','energypro','research'];p.hand=keys.map(card);
 const hidden=cards=>new Proxy(cards,{get(target,key){if(key==='length')return target.length;throw Error('hidden identity inspected: '+String(key));}});p.deck=hidden([card('gimmighoul'),card('gholdengo'),card('metal')]);p.prizes=hidden([card('fire')]);g.opp().hand=hidden([card('colressTenacity')]);
 for(const c of p.hand){assert.doesNotThrow(()=>cardUseEffect(g,1,c));assert.doesNotThrow(()=>acquiredCardUseFacts(g,1,c));}
 assert.equal(cardUseEffect(g,1,p.hand.find(c=>c.key==='poffin')).maxBenchAdded,2,'upper bound uses slots, not actual hidden matching count');assert.doesNotThrow(()=>survivalFacts(g,1));
});

test('derived effects agree with engine placement, activation and card-to-hand resolution',async()=>{
 for(const key of ['nest','poffin']){
  const g=battle(),p=g.p(),c=card(key);p.hand=[c];p.deck=[card('gimmighoul'),card('gimmighoul'),card('metal')];const effect=cardUseEffect(g,1,c),count=p.bench.length;
  await g.act({type:'play',id:c.id},async s=>s.options.slice(0,s.max).map(o=>o.id));assert.equal(p.bench.length-count,effect.maxBenchAdded);
 }
 const g=battle(),p=g.p(),c=card('artazon');p.hand=[c];const effect=cardUseEffect(g,1,c);await g.act({type:'play',id:c.id},()=>{throw Error('playing a stadium must not search');});assert.equal(p.bench.length,0);await g.act({type:'stadium'},async s=>[s.options[0].id]);assert.equal(p.bench.length,effect.separateActivation.maxBenchAdded);
});

test('model requests retain risk and deduplicated direct effects without tactical scores or changed candidate IDs',()=>{
 const g=battle();g.p().hand=['artazon','levincia','nest','nest'].map(card);const r={game:g,phase:'battle',busy:false},actions=legalActions(r,1),candidates=actions.map((a,i)=>({id:`a${i}`,description:actionDescription(g,a,1),...candidateFacts(g,a,1)})),obs={...observation(r,1),decisionTask:decisionTask('action'),candidates},before=structuredClone(g.s),request=modelRequest(obs,{type:'object'},'test'),body=JSON.parse(request.body),sent=JSON.parse(body.messages[1].content);
 assert.equal(sent.survival.noReplacementAfterActiveKO,true);assert.deepEqual(sent.candidates.map(c=>c.id),candidates.map(c=>c.id));const nest=sent.candidates.filter(c=>c.cardKey==='nest');assert.ok(nest.every(c=>c.directEffectRef==='nest'&&!c.directEffect));assert.equal(sent.cardRules.nest.directEffect.destination,'bench');assert.deepEqual(actions,legalBattleActions(g,1));assert.deepEqual(g.s,before);assert.ok(!/"(?:score|priority|recommendation)"/.test(JSON.stringify(sent)));assert.match(body.messages[0].content,/不预测对手必然击倒/);assert.match(body.messages[0].content,/不是优先级或评分/);
 g.s.phase='setup';g.s.setupDone=[false,false];const setupObs={...observation(r,1),candidates};assert.equal(compactObservation(setupObs).survival.noReplacementAfterActiveKO,true);
});

test('the model may still choose end with an empty bench and legal placement/search actions',async t=>{
 const g=battle(),p=g.p();p.hand=['gimmighoul','artazon','poffin'].map(card);let calls=0;const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'autonomous-facts',decide:async obs=>{
  calls++;assert.equal(obs.survival.noReplacementAfterActiveKO,true);assert.ok(obs.candidates.some(c=>c.directEffect?.fieldPokemonDelta===1));assert.ok(obs.candidates.some(c=>c.cardKey==='poffin'));return {actionId:obs.candidates.find(c=>c.description==='结束回合').id,plan:'由模型自主决定本回合结束'};
 }},report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);
 await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,1);assert.equal(p.bench.length,0);assert.equal(p.hand.length,3);assert.equal(r.errors[1],null);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});
