import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,ActionCancelled} from '../dist/engine.js';
import {recordingObservation} from '../dist/battle-records.js';
import {observation,compactObservation} from '../server/ai-observation.mjs';
import {candidateFacts} from '../server/ai-decisions.mjs';
import {deckEffectFacts} from '../server/ai-deck-effects.mjs';
import {AIDecisionHistory} from '../server/ai-history.mjs';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';

const deck={id:'knowledge',name:'已知牌顶测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`knowledge-${serial++}`});
function battle(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:4,current:1,setupDone:[true,true],logs:[]});for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.bench=[];p.hand=[];p.flags={};p.turns=2;p.deck=['metal','grass','water','fire','gholdengo','arven','dark','fighting'].map(card);p.prizes=Array.from({length:2},()=>card('fire'));}return g;}
const keys=(g,seat=1)=>g.deckKnowledge.facts(seat).cards.map(c=>c.key);
async function cipher(g){const p=g.p(),c=card('cipher');p.hand.push(c);const chosen=p.deck.filter(c=>['gholdengo','metal'].includes(c.key));await g.act({type:'play',id:c.id},async spec=>spec.title.includes('下次先抽')?[chosen.find(c=>c.key==='gholdengo').id]:chosen.map(c=>c.id));return chosen;}

test('Cipher remembers only the selected ordered prefix; draw advances it and a deck shuffle invalidates it',async()=>{
 const g=battle();assert.deepEqual(keys(g),[]);await cipher(g);assert.deepEqual(keys(g),['gholdengo','metal']);assert.deepEqual(keys(g,0),[]);
 const obs=observation({game:g},1),compact=compactObservation(obs);assert.deepEqual(compact.knownDeckTop.cards,[{position:1,key:'gholdengo'},{position:2,key:'metal'}]);assert.equal(compact.cardRules.gholdengo.attacks[0].cost,'M');
 g.draw(g.p(),1);assert.deepEqual(keys(g),['metal']);g.shuffle(g.p().deck);assert.deepEqual(keys(g),[]);assert.equal(g.deckKnowledge.facts(1).lastChange.type,'shuffled');assert.equal(g.deckKnowledge.facts(1).lastChange.knownCardsInvalidated,1);
});

test('the reported Cipher then Pokegear sequence exposes the shuffle consequence and forgets the old plan',async()=>{
 const g=battle();await cipher(g);g.p().flags={};const c=card('pokegear');g.p().hand.push(c);const fact=candidateFacts(g,{type:'play',id:c.id},1).deckEffect;
 assert.equal(fact.wholeDeckShuffled,true);assert.equal(fact.knownTopInvalidated,2);assert.match(fact.orderEffect,/位置会失效/);
 let seen=false;await g.act({type:'play',id:c.id},async spec=>{seen=true;assert.deepEqual(keys(g),spec.view.map(c=>c.key));assert.equal(keys(g,0).length,0);return spec.options.slice(0,1).map(o=>o.id);});assert.ok(seen);assert.deepEqual(keys(g),[]);assert.equal(g.deckKnowledge.facts(1).lastChange.type,'shuffled');
});

test('Iono shuffles hands to bottom rather than the whole deck and consumes only drawn top positions',async()=>{
 const g=battle(),p=g.p();g.deckKnowledge.remember(1,p.deck.slice(0,4),'test-reveal',4);const c=card('iono');p.hand=[c];const facts=deckEffectFacts(g,1,{type:'play',id:c.id});
 assert.equal(facts.wholeDeckShuffled,false);assert.equal(facts.existingTopOrderPreservedBeforeDraw,true);assert.equal(facts.knownTopCardsConsumed,2);
 await g.act({type:'play',id:c.id},()=>{throw Error('no choices');});assert.deepEqual(keys(g),['water','fire']);
});

test('Judge invalidates both decks; shuffling an unrelated array never invalidates a known top',async()=>{
 const g=battle();for(const seat of [0,1])g.deckKnowledge.remember(seat,g.p(seat).deck.slice(0,2),'test-reveal',4);g.shuffle([card('grass'),card('metal')]);assert.equal(keys(g).length,2);
 const c=card('judge');g.p().hand=[c];assert.equal(deckEffectFacts(g,1,{type:'play',id:c.id}).bothDecksShuffled,true);await g.act({type:'play',id:c.id},()=>{throw Error('no choices');});assert.deepEqual(keys(g),[]);assert.deepEqual(keys(g,0),[]);
});

test('Recon consumes the viewed top two without forgetting a previously known third card',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('drakloakM2b'));g.deckKnowledge.remember(1,p.deck.slice(0,4),'test-reveal',4);const before=p.deck.slice(2,4).map(c=>c.key);
 const fact=deckEffectFacts(g,1,{type:'ability',id:p.active.id});assert.equal(fact.wholeDeckShuffled,false);assert.equal(fact.topPositionsConsumed,2);
 await g.act({type:'ability',id:p.active.id},async spec=>{assert.equal(keys(g).length,2);return [spec.options[0].id];});assert.deepEqual(keys(g),before);assert.deepEqual(p.deck.slice(0,2).map(c=>c.key),before);
});

test('removing a known searched card updates the prefix before a later choice; public milling consumes opponent top',async()=>{
 const g=battle(),p=g.p();g.deckKnowledge.remember(1,p.deck.slice(0,3),'test-reveal',4);g.takeFromDeck(p,p.deck[1].id);assert.deepEqual(keys(g),['metal','water']);
 p.active=g.makeMon(card('slitherWing'));p.active.energies=[card('fighting')];g.deckKnowledge.remember(0,g.p(0).deck.slice(0,3),'test-reveal',4);await g.act({type:'attack',id:p.active.id,index:0},()=>{throw Error('no choices');});assert.deepEqual(keys(g,0),['water'],'milling and the following automatic turn draw each consume one known position');
});

test('cancelled and failed actions restore private knowledge together with the game state',async()=>{
 const g=battle(),p=g.p();g.deckKnowledge.remember(1,p.deck.slice(0,2),'test-reveal',4);const c=card('cipher');p.hand=[c];const state=structuredClone(g.s),knowledge=structuredClone(g.deckKnowledge.seats);
 await assert.rejects(g.act({type:'play',id:c.id},async spec=>spec.title.includes('下次先抽')?['invalid']:spec.options.slice(0,2).map(o=>o.id)));assert.deepEqual(g.s,state);assert.deepEqual(g.deckKnowledge.seats,knowledge);
 const balloon=card('balloon');g.p().hand=[balloon];await assert.rejects(g.act({type:'play',id:balloon.id},async()=>null),ActionCancelled);assert.deepEqual(g.deckKnowledge.seats,knowledge);
});

test('knowledge does not inspect hidden identities and stays private in player views while own training observations retain it',async()=>{
 const g=battle();await cipher(g);const known=observation({game:g},1).knownDeckTop,recorded=recordingObservation(g,1);assert.deepEqual(recorded.knownDeckTop,known);assert.deepEqual(recorded.state.players[1].deck[0],{hidden:true});assert.deepEqual(observation({game:g},0).knownDeckTop.cards,[]);
 const hidden=cards=>new Proxy(cards,{get(a,k){if(k==='length')return a.length;throw Error('hidden identity read: '+String(k));}});g.p().deck=hidden([card('turo'),card('water')]);g.p().prizes=hidden([card('arven')]);g.opp().deck=hidden([card('boss')]);g.opp().hand=hidden([card('judge')]);
 assert.deepEqual(observation({game:g},1).knownDeckTop,known);assert.deepEqual(keys(g),['gholdengo','metal']);
});

test('known top changes distinguish positions in repeat detection and a new game starts without inherited memory',()=>{
 const g=battle(),history=new AIDecisionHistory();g.deckKnowledge.remember(1,g.p().deck.slice(0,2),'test-reveal',4);const obs=observation({game:g},1);history.context(obs);history.settle(history.action(obs,{type:'end'},'结束回合',{source:'千问模型'}),'completed');
 g.deckKnowledge.remember(1,g.p().deck.slice(0,2).reverse(),'test-reveal',4);assert.equal(history.context(observation({game:g},1)).repetition,undefined);g.newGame(0,[deck,deck]);assert.deepEqual(keys(g),[]);
});

test('the model remains free to choose a legal shuffle that destroys its known top',async t=>{
 const g=battle();await cipher(g);g.p().flags={};const gear=card('pokegear');g.p().hand=[gear];let calls=0;
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'autonomous-shuffle',decide:async obs=>{calls++;if(obs.choice)return {ids:[]};if(calls===1){assert.equal(obs.knownDeckTop.cards.length,2);assert.equal(obs.candidates.find(c=>c.cardKey==='pokegear').deckEffect.knownTopInvalidated,2);return {actionId:obs.candidates.find(c=>c.cardKey==='pokegear').id};}assert.deepEqual(obs.knownDeckTop.cards,[]);return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};}},report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);
 const deadline=Date.now()+4000;while(g.s.current!==0||r.busy){if(Date.now()>deadline)throw Error('model did not progress');await new Promise(r=>setTimeout(r,2));}assert.equal(calls,3);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});
