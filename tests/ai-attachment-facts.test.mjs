import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {attachmentFacts} from '../server/ai-attachments.mjs';
import {candidateFacts} from '../server/ai-decisions.mjs';
import {observation} from '../server/ai-observation.mjs';
import {modelRequest} from '../server/ai-client.mjs';

const deck={id:'attachment-facts',name:'附着事实测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`attach-${serial++}`});
function battle(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:4,current:1,setupDone:[true,true],logs:[]});for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.bench=[];p.hand=[];p.discard=[];p.flags={};p.turns=2;}return g;}
const target=(facts,id)=>facts.options.find(o=>o.targetId===id);

test('Grass enables Gimmighoul Messenger but cannot meet the next-stage Gholdengo Metal requirement',()=>{
 const g=battle(),p=g.p(),c=card('grass');p.hand=[c];p.deckList={gimmighoul:4,gholdengo:4,grass:4};const before=structuredClone(g.s),facts=attachmentFacts(g,1,c),m=target(facts,p.active.id);
 assert.deepEqual(m.attacks.find(r=>r[0]===0).slice(1,7),['C','C','C','',false,true]);
 assert.deepEqual(m.nextStageEnergyCosts[0],{cardKey:'gholdengo',inHand:false,costs:[[0,'M','M','M','M']]});assert.deepEqual(facts.handBasicEnergy,[1,0]);assert.deepEqual(g.s,before);
 const metal=card('metal');p.hand=[metal];assert.deepEqual(target(attachmentFacts(g,1,metal),p.active.id).nextStageEnergyCosts[0].costs,[[0,'M','M','M','']]);
});

test('Munkidori Steel supplies only the colorless attack part and retreat; Dark satisfies its ability condition',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('munkidoriM2c'));p.bench=[g.makeMon(card('gimmighoul'))];p.bench[0].damage=20;const metal=card('metal'),dark=card('dark');p.hand=[metal,dark];
 const steel=target(attachmentFacts(g,1,metal),p.active.id);assert.deepEqual(steel.attacks[0].slice(1,7),['PC','PC','PC','P',false,false]);assert.deepEqual(steel.ability.energyConditionSatisfied,[false,false]);assert.deepEqual(steel.ability.canUseNow,[false,false]);assert.deepEqual(steel.retreat.canUseNow,[false,true]);
 const evil=target(attachmentFacts(g,1,dark),p.active.id);assert.deepEqual(evil.ability.energyConditionSatisfied,[false,true]);assert.deepEqual(evil.ability.canUseNow,[false,true]);
 p.flags.retreated=true;assert.deepEqual(target(attachmentFacts(g,1,metal),p.active.id).retreat.canUseNow,[false,false]);g.opp().active=g.makeMon(card('flutterMane'));assert.deepEqual(target(attachmentFacts(g,1,dark),p.active.id).ability.canUseNow,[false,false]);
});

test('Balloon reports free retreat without giving a bench Pokemon the ability to attack; Jamming suppresses it',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('gimmighoul'));p.bench=[m];const c=card('balloon');p.hand=[c];const facts=attachmentFacts(g,1,c),active=target(facts,p.active.id),bench=target(facts,m.id);
 assert.deepEqual(active.retreat.cost,[2,0]);assert.deepEqual(active.retreat.canUseNow,[false,true]);assert.deepEqual(bench.retreat.cost,[2,0]);assert.ok(bench.attacks.every(r=>r[6]===false));
 await g.act({type:'play',id:c.id},async spec=>{const obs=observation({game:g},1,spec,{action:{type:'play',id:c.id},cardId:c.id});assert.equal(obs.choice.attachmentComparison.options.length,2);return [m.id];});assert.equal(g.retreatCost(p.bench[0]),0);
 p.active.tool=null;p.hand=[card('balloon')];g.s.stadium={card:card('jamming'),owner:0,usedTurn:-1};assert.deepEqual(target(attachmentFacts(g,1,p.hand[0]),p.active.id).retreat.cost,[2,2]);
});

test('Jet Energy reports its actual switch, while multi-unit special Energy and new tool attacks use engine costs',()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('gimmighoul'));p.bench=[m];const jet=card('jet');p.hand=[jet];const facts=target(attachmentFacts(g,1,jet),m.id);assert.deepEqual(facts.position,['bench','active']);assert.equal(facts.attacks[0][6],true);
 p.active=g.makeMon(card('dragapult'));const neo=card('neoUpper');p.hand=[neo];const multi=target(attachmentFacts(g,1,neo),p.active.id);assert.deepEqual(multi.energyPool,[[],['*','*']]);assert.ok(multi.attacks.some(r=>r[0]===1&&r[4]===''&&r[6]));
 const tm=card('tm');p.hand=[tm];p.active.energies=[card('fire')];const tool=target(attachmentFacts(g,1,tm),p.active.id);assert.ok(tool.attacks.some(r=>r[0]===99&&r[1]===null&&r[3]==='C'));
});

test('attaching hand Energy exposes reduced Gholdengo ammunition and respects current attack restrictions',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('gholdengo'));p.active.energies=[card('metal')];const c=card('grass');p.hand=[c,card('fire')];const facts=target(attachmentFacts(g,1,c),p.active.id);assert.deepEqual(facts.attacks[0].slice(7),[100,50]);
 p.active.status='asleep';assert.deepEqual(target(attachmentFacts(g,1,c),p.active.id).attacks[0].slice(5,7),[false,false]);
 p.active=g.makeMon(card('charmander'));const charm=card('braveryCharm');p.hand=[charm];assert.deepEqual(target(attachmentFacts(g,1,charm),p.active.id).remainingHP,[70,120]);
});

test('attachment facts neither enumerate hidden zones, call RNG nor mutate cards, flags or field state',()=>{
 const g=battle(),p=g.p(),c=card('metal');p.hand=[c];p.deckList={gimmighoul:4,gholdengo:4,metal:4};const known=structuredClone({hand:p.hand,active:p.active,flags:p.flags,logs:g.s.logs});
 const hidden=items=>new Proxy(items,{get(a,k){if(k==='length')return a.length;throw Error('hidden identity read: '+String(k));}});p.deck=hidden([card('cipher')]);p.prizes=hidden([card('water')]);g.opp().hand=hidden([card('turo')]);g.opp().deck=hidden([card('arven')]);g.rng=()=>{throw Error('RNG used');};
 const facts=attachmentFacts(g,1,c);assert.equal(facts.options.length,1);assert.ok(!JSON.stringify(facts).includes('cipher'));assert.deepEqual({hand:p.hand,active:p.active,flags:p.flags,logs:g.s.logs},known);
});

test('compaction shares attachment table format and equivalent targets without dropping IDs or choosing a tactic',()=>{
 const g=battle(),p=g.p();p.bench=[g.makeMon(card('gimmighoul')),g.makeMon(card('gimmighoul'))];p.hand=[card('grass'),card('metal')];const candidates=p.hand.map((c,i)=>({id:`a${i}`,...candidateFacts(g,{type:'play',id:c.id},1)})),obs={...observation({game:g},1),candidates},before=structuredClone(obs),request=modelRequest(obs,{},'test'),sent=JSON.parse(JSON.parse(request.body).messages[1].content);
 assert.ok(sent.attachmentFormat.attackColumns.includes('canAttackAfter'));for(const c of p.hand){const facts=sent.cardRules[c.key].directEffect.attachmentComparison;assert.equal(facts.scope,undefined);assert.deepEqual(new Set(facts.options.flatMap(o=>o.targetIds||[o.targetId])),new Set([p.active.id,...p.bench.map(m=>m.id)]));}
 assert.deepEqual(sent.candidates.map(c=>c.id),candidates.map(c=>c.id));assert.deepEqual(obs,before);assert.ok(!/"(?:score|priority|recommendation)"/.test(JSON.stringify(sent)));
});

test('action requests send attachment outcomes once while the following target choice retains full before/after comparisons',()=>{
 const g=battle(),p=g.p(),mon=g.makeMon(card('munkidori'));mon.energies=[card('psychic')];p.bench=[mon];const c=card('dark');p.hand=[c];
 const raw=attachmentFacts(g,1,c),obs={...observation({game:g},1),candidates:[{id:'a0',...candidateFacts(g,{type:'play',id:c.id},1)}]},wire=JSON.parse(JSON.parse(modelRequest(obs,{},'test').body).messages[1].content),facts=wire.cardRules.dark.directEffect.attachmentComparison;
 assert.deepEqual(wire.attachmentFormat.attackColumns,['index','costAfter','missingAfter','canAttackAfter','baseDamageAfter']);
 for(const expected of raw.options){const sent=facts.options.find(o=>(o.targetIds||[o.targetId]).includes(expected.targetId));assert.deepEqual(sent.attacks,expected.attacks.map(r=>[r[0],r[3],r[4],r[6],r[8]]));assert.deepEqual(wire.attachmentBefore[expected.targetId].attacks,expected.attacks.map(r=>[r[0],r[5],r[7]]));assert.equal(sent.position,expected.position[1]);assert.equal(sent.energyPool,expected.energyPool[1].join(''));}
 const spec={title:'将基本恶能量附着给哪只宝可梦？',min:1,max:1,options:[p.active,mon].map((m,i)=>({id:`o${i}`,card:m.stack.at(-1),mon:m}))},choice=observation({game:g},1,spec,{cardId:c.id,action:{type:'play',id:c.id}}),targetWire=JSON.parse(JSON.parse(modelRequest(choice,{},'test').body).messages[1].content);
 assert.equal(targetWire.attachmentFormat.attackColumns.length,9);assert.deepEqual(targetWire.choice.attachmentComparison.options.find(o=>o.targetId===mon.id).ability.energyConditionSatisfied,[false,true]);
});

test('a healthy model can still choose Steel for Munkidori and end without being overridden by the new facts',async t=>{
 const g=battle(),p=g.p(),mon=g.makeMon(card('munkidoriM2c'));p.bench=[mon];p.hand=[card('metal')];let calls=0;
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'autonomous-attachment',decide:async obs=>{calls++;if(obs.choice){const fact=obs.choice.attachmentComparison.options.find(o=>o.targetId===mon.id);assert.deepEqual(fact.ability.energyConditionSatisfied,[false,false]);return {ids:[obs.choice.options.find(o=>o.mon.id===mon.id).id]};}return {actionId:obs.candidates.find(c=>c.description===(calls===1?'附着 基本钢能量':'结束回合')).id};}},report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);
 const deadline=Date.now()+4000;while(g.s.current!==0||r.busy){if(Date.now()>deadline)throw Error('model did not progress');await new Promise(r=>setTimeout(r,2));}
 assert.equal(mon.energies[0].key,'metal');assert.equal(calls,3);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));assert.equal(def(mon.energies[0]).energy,'M');
});
