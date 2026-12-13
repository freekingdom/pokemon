import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {Game} from '../dist/engine.js';
import {TrainingEnv,trainingCatalog,seededRandom} from '../training/env.mjs';
import {trainingFieldFacts} from '../training/features.mjs';
import {randomEnergyPayment} from '../training/agents.mjs';
import {validAnswer} from '../server/ai-policy.mjs';

test('training public numeric fields never enumerate hidden zones and hide opposing setup abilities',()=>{
 const g=new Game(null,()=>.25),d={id:'fixture',name:'数字字段测试',list:{charmander:4,fire:56}};g.newGame(0,[d,d]);
 let id=100;const card=key=>({key,id:`feature-${id++}`});g.p(0).active=g.makeMon(card('gholdengo'));g.p(1).active=g.makeMon(card('charmander'));
 const before=trainingFieldFacts(g,0);g.p(1).active=g.makeMon(card('flutterMane'));assert.deepEqual(trainingFieldFacts(g,0),before);assert.equal(Object.keys(before.monsters).length,1);
 g.s.phase='play';g.p(0).active.energies=[card('metal')];
 for(const p of g.s.players)for(const zone of ['hand','deck','prizes']){const n=p[zone].length;p[zone]=new Proxy([],{get(a,k){if(k==='length')return n;throw Error('hidden zone read');}});}
 const facts=trainingFieldFacts(g,0);assert.equal(Object.keys(facts.monsters).length,2);assert.equal(facts.monsters[g.p(0).active.id].attacks[0].costs[0].missing,'');
});

test('ended-episode bootstrap views use the requested player perspective and are unavailable during live play',async()=>{
 const env=new TrainingEnv();try{const p=await env.reset({seed:12});assert.throws(()=>env.finalView(1));const concede=p.decision.candidates.find(c=>c.action.type==='concede');await env.step({decisionId:p.decision.id,actionId:concede.id});
  for(const seat of [0,1]){const final=env.finalView(seat);assert.equal(final.player,seat);assert.equal(final.decision,null);assert.ok(final.observation.state.players[seat].hand.every(c=>c.key));assert.ok(final.observation.state.players[1-seat].hand.every(c=>c.hidden&&!c.key));assert.equal(final.observation.state.players[1-seat].deckList,undefined);}
 }finally{await env.close();}
});

test('random baseline Energy payments explore different legal combinations without fallback tactical scoring',()=>{
 const rng=seededRandom(42),spec={min:0,max:3,energyCost:3,options:[{id:'a',energyUnits:3},{id:'b',energyUnits:2},{id:'c',energyUnits:2},{id:'d',energyUnits:1}]},seen=new Set();
 for(let i=0;i<100;i++){const ids=randomEnergyPayment(spec,rng);assert.ok(validAnswer(spec,ids));seen.add(ids.join(','));}
 assert.ok(seen.has('a'));assert.ok(seen.has('b,c'));assert.ok(seen.has('b,d'));assert.ok(seen.has('c,d'));
});

test('baseline RPC returns seeded legal selections and final-view errors never expose another hand',()=>{
 const requests=[{requestId:1,command:'reset',options:{seed:100,decks:['preset-festival','preset-gholdengo']}},
  {requestId:2,command:'baseline',kind:'random'},{requestId:3,command:'final_view',seat:1},
  {requestId:4,command:'reset',options:{seed:100,decks:['preset-festival','preset-gholdengo']}},{requestId:5,command:'baseline',kind:'random'},
  {requestId:6,command:'catalog'},{requestId:7,command:'shutdown'}];
 const rows=execFileSync(process.execPath,['tools/training-env.mjs'],{input:requests.map(r=>JSON.stringify(r)).join('\n')+'\n',encoding:'utf8',timeout:10000}).trim().split('\n').map(JSON.parse);
 assert.equal(rows[1].result.actionId,rows[4].result.actionId);assert.ok(rows[2].error);assert.match(rows[5].result.rulesFingerprint,/^[a-f0-9]{64}$/);assert.equal(trainingCatalog().rulesFingerprint,rows[5].result.rulesFingerprint);
});

test('diagnostic truncation RPC is explicit, bounded to its environment and keeps actual rewards zero',()=>{
 const requests=[{requestId:1,command:'configure',options:{size:2}},
  {requestId:2,command:'batch_reset',options:{seed:100}},
  {requestId:3,command:'truncate',envId:0,reason:'policy_loop'},
  {requestId:4,command:'observe',envId:1},{requestId:5,command:'shutdown'}];
 const rows=execFileSync(process.execPath,['tools/training-env.mjs'],{input:requests.map(r=>JSON.stringify(r)).join('\n')+'\n',encoding:'utf8',timeout:10000}).trim().split('\n').map(JSON.parse);
 assert.equal(rows[2].result.info.reason,'policy_loop');assert.equal(rows[2].result.info.winner,null);assert.deepEqual(rows[2].result.rewards,[0,0]);assert.equal(rows[2].result.terminated,false);assert.equal(rows[3].result.truncated,false);assert.ok(rows[3].result.decision);
});
