import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {CARDS} from '../dist/data.js';
import {opponentNextTurnFacts,compactOpponentThreats} from '../server/ai-opponent-threats.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';

let serial=0;const card=key=>({key,id:`public-threat-${serial++}`}),deck={id:'fixture',name:'公开威胁测试',list:{charmander:4,fire:56}};
function battle(own='gholdengo',opponent='dragapult'){
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:7,current:1,first:0,setupDone:[true,true],logs:[]});
 for(const [i,p]of g.s.players.entries()){p.active=g.makeMon(card(i===1?own:opponent));p.bench=[];p.hand=[];p.discard=[];p.deck=Array.from({length:10},()=>card('fire'));p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}
 return g;
}
const facts=g=>opponentNextTurnFacts(g,1),ready=(f,index)=>f.attacks.find(a=>a.index===index&&!a.conditions.length),target=(a,id)=>a.targets.find(t=>t.targetId===id);

test('public next-turn damage uses engine weakness, tools and prize conditions, resets old bonuses, and reports field-loss risk',()=>{
 const g=battle('gholdengo','nDarmanitan'),own=g.p(1),opp=g.p(0);opp.active.energies=['fire','fire','grass'].map(card);opp.active.tool=card('defiance');opp.flags.bonus=40;opp.prizes.splice(0,2);own.prizes.splice(0,4);own.active.damage=40;
 const before=structuredClone(g.s),f=facts(g),r=target(ready(f,1),own.active.id);assert.equal(f.turn,8);assert.equal(r.damageMin,240);assert.equal(r.damageMax,240);assert.equal(r.koPossible,true);assert.equal(r.koIfConditionsMet,true);assert.equal(f.risks[0].koPossibleReady,true);assert.equal(f.risks[0].noReplacementAfterKO,true);assert.deepEqual(g.s,before);
});

test('one-basic-Energy threats are conditional and list only properties that actually meet the original attack cost',()=>{
 const g=battle(),opp=g.p(0),own=g.p(1);opp.active.energies=[card('fire')];own.active.damage=80;
 const f=facts(g);assert.ok(!ready(f,1));const conditional=f.attacks.filter(a=>a.index===1);assert.equal(conditional.length,1);assert.equal(conditional[0].addedBasicTypes,'P');assert.deepEqual(conditional[0].conditions,['one_basic_energy_from_unknown_hand']);assert.equal(target(conditional[0],own.active.id).damageMax,200);assert.equal(f.risks[0].koPossibleConditional,true);assert.equal(f.risks[0].koPossibleReady,false);
});

test('Gholdengo uses an explicitly unknown hand-Energy bound rather than real hidden card identities',()=>{
 const g=battle('charmander','gholdengo'),opp=g.p(0);opp.active.energies=[card('metal')];opp.hand=['turo','cipher','grass'].map(card);const a=facts(g);assert.equal(ready(a,0).unknownResource,'hand_basic_energy');assert.deepEqual(ready(a,0).discardCountRange,[0,4]);assert.equal(ready(a,0).targets[0].damageMin,0);assert.equal(ready(a,0).targets[0].damageMax,200);assert.equal(ready(a,0).targets[0].koIfConditionsMet,false);
 opp.hand=['metal','metal','metal'].map(card);opp.deck.reverse();opp.deck[0]=card('nZoroark');opp.prizes=opp.prizes.map(()=>card('mew'));g.p(1).hand=[card('boss'),card('metal')];assert.deepEqual(facts(g),a);
});

test('threat calculation never enumerates either hidden zone, reads deck lists, uses RNG or mutates public state',()=>{
 const g=battle('charmander','gholdengo');g.p(0).active.energies=[card('metal')];const publicBefore=structuredClone(g.s.players.map(p=>({active:p.active,bench:p.bench,discard:p.discard,flags:p.flags})));
 for(const p of g.s.players){for(const zone of ['hand','deck','prizes']){const n=p[zone].length;p[zone]=new Proxy([],{get(a,k){if(k==='length')return n;throw Error(`hidden ${zone} read: ${String(k)}`);}});}Object.defineProperty(p,'deckList',{get(){throw Error('deck list read');}});}
 g.rng=()=>{throw Error('RNG read');};assert.doesNotThrow(()=>facts(g));assert.deepEqual(g.s.players.map(p=>({active:p.active,bench:p.bench,discard:p.discard,flags:p.flags})),publicBefore);
});

test('public Bellowing Thunder resources and Endure produce a possible range without falsely claiming a knockout',()=>{
 const g=battle('pikachu','ragingBolt'),opp=g.p(0);opp.active.energies=['lightning','fighting','grass'].map(card);const f=facts(g),a=ready(f,1),r=target(a,g.p(1).active.id);assert.equal(a.publicResource,'field_basic_energy');assert.deepEqual(a.discardCountRange,[0,3]);assert.equal(r.damageMin,0);assert.equal(r.damageMax,210);assert.equal(r.hpAfterWorst,10);assert.equal(r.endureApplied,true);assert.equal(r.koPossible,false);
});

test('bench attacker damage remains conditional on switching in; paid retreat resources are not assumed free',()=>{
 const g=battle(),opp=g.p(0),m=g.makeMon(card('nDarmanitan'));m.energies=['fire','fire','grass'].map(card);opp.bench=[m];g.p(1).active.damage=100;
 const f=facts(g),a=f.attacks.find(a=>a.attackerId===m.id&&a.index===1&&!a.addedBasicTypes);assert.equal(a.from,'bench');assert.deepEqual(a.conditions,['switch_to_active_without_losing_counted_resources']);assert.equal(target(a,g.p(1).active.id).koPossible,true);assert.equal(f.risks[0].koPossibleReady,false);assert.equal(f.risks[0].koPossibleConditional,true);
});

test('public copied and borrowed attacks use the user Pokemon type and original copy costs, without hidden search',()=>{
 const g=battle('gholdengo','mew');g.p(0).active.energies=['fire','fire','fire'].map(card);let f=facts(g),a=ready(f,0);assert.equal(a.copyIndex,0);assert.equal(a.name,'淘金潮');assert.equal(a.unknownResource,'hand_basic_energy');
 g.p(0).active=g.makeMon(card('nZoroark'));g.p(0).active.energies=['dark','dark'].map(card);g.p(0).bench=[g.makeMon(card('nDarmanitan'))];g.p(1).discard=[card('fire'),card('grass')];f=facts(g);a=f.attacks.find(a=>a.nightId?.endsWith('/1')&&!a.conditions.length);assert.ok(a);assert.equal(a.name,'焚身加农炮');assert.equal(target(a,g.p(1).active.id).damageMax,90);
});

test('future attack locks and first-turn restrictions remain blockers, but expired current-turn bonuses do not carry over',()=>{
 const g=battle('charmander','bloodmoon');g.p(0).active.energies=Array.from({length:5},()=>card('fire'));g.p(0).active.attackBlockedTurn=8;let f=facts(g);assert.ok(!f.attacks.some(a=>!a.conditions.length));assert.ok(f.unavailable.some(a=>a.reason.includes('无法使用招式')));
 delete g.p(0).active.attackBlockedTurn;g.p(0).turns=0;g.s.first=0;f=facts(g);assert.equal(f.attacks.length,0);assert.ok(f.unavailable.some(a=>a.reason.includes('先攻')));
});

test('Phantom Dive reports allocated bench counters separately and respects effect protection',()=>{
 const g=battle(),own=g.p(1),opp=g.p(0);opp.active.energies=['fire','psychic'].map(card);const exposed=g.makeMon(card('gimmighoul')),protectedMon=g.makeMon(card('gimmighoul'));exposed.damage=20;protectedMon.energies=[card('mist')];own.bench=[exposed,protectedMon];
 const a=ready(facts(g),1),r=target(a,exposed.id),safe=target(a,protectedMon.id);assert.equal(r.kind,'allocated_counters');assert.equal(r.damageMax,0);assert.equal(r.hpLossMax,50);assert.equal(r.koPossible,true);assert.equal(r.koIfConditionsMet,false);assert.equal(safe.hpLossMax,0);assert.equal(safe.koPossible,false);
});

test('Festival double attacks and random damage are marked explicitly and keep conditional upper bounds',()=>{
 const g=battle('pikachu','dipplin'),opp=g.p(0);opp.active.energies=[card('grass')];opp.bench=Array.from({length:5},()=>g.makeMon(card('charmander')));opp.active.tool=card('vitality');g.s.stadium={card:card('grounds'),owner:0,usedTurn:-1};let a=ready(facts(g),0);assert.equal(a.hitsMax,2);assert.equal(a.targets[0].damageMax,220);assert.equal(a.targets[0].koPossible,true);
 const key=Object.keys(CARDS).find(k=>CARDS[k].attacks?.some(a=>a.effect==='tripleStab'));opp.active=g.makeMon(card(key));opp.active.energies=['fire','fire','fire'].map(card);a=ready(facts(g),CARDS[key].attacks.findIndex(a=>a.effect==='tripleStab'));assert.equal(a.randomOutcome,true);assert.equal(a.targets[0].damageMin,0);assert.ok(a.targets[0].damageMax>=30);
});

test('observation compaction preserves every threat scenario and risk without adding scores or reordering legal candidates',()=>{
 const g=battle();g.p(0).active.energies=['fire','psychic'].map(card);const obs={...observation({game:g},1),candidates:[{id:'a0',description:'结束回合'},{id:'a1',description:'认输'}]},before=structuredClone(obs),wire=compactObservation(obs),compact=compactOpponentThreats(obs.opponentNextTurn);
 assert.deepEqual(wire.opponentNextTurn,compact);assert.equal(compact.attacks.length,obs.opponentNextTurn.attacks.length);assert.deepEqual(wire.candidates,obs.candidates);assert.deepEqual(obs,before);assert.ok(!/"(?:score|priority|recommendation)"/.test(JSON.stringify(compact)));
 g.s.phase='setup';assert.equal(facts(g),null);g.s.phase='play';g.s.current=0;assert.equal(facts(g),null);g.s.current=1;g.p(0).deck=[];assert.equal(facts(g).noStartDraw,true);
});

test('a healthy model may still end its turn with a public knockout threat and its choice is never overridden',async t=>{
 const g=battle('charmander','dragapult');g.p(0).active.energies=['fire','psychic'].map(card);const rooms=new Rooms();let calls=0;
 const ai=new AIPlayers(rooms,{client:{model:'autonomous-threat-model',decide:async obs=>{calls++;assert.equal(obs.opponentNextTurn.risks[0].koPossibleReady,true);assert.ok(obs.candidates.every(c=>!('score'in c)&&!('priority'in c)));return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};}},report:()=>{}});t.after(()=>ai.close());const host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';rooms.bump(r);
 const deadline=Date.now()+4000;while(g.s.current!==0||r.busy){if(Date.now()>deadline)throw Error('model did not progress');await new Promise(r=>setTimeout(r,2));}
 assert.equal(calls,1);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('结束回合')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});
