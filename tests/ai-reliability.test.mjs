import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {AIDecisionHistory} from '../server/ai-history.mjs';
import {AIModelError} from '../server/ai-errors.mjs';
import {OllamaClient,modelRequest} from '../server/ai-client.mjs';
import {observation} from '../server/ai-observation.mjs';
import {legalActions,actionDescription} from '../server/ai-policy.mjs';
import {candidateFacts} from '../server/ai-decisions.mjs';

const schema={type:'object',properties:{actionId:{type:'string',enum:['a0']}},required:['actionId']};
function controller(decide){
 let now=10000;const reports=[],ai=new AIPlayers({}, {client:{model:'test',decide},report:m=>reports.push(m),now:()=>now});
 const e={r:{phase:'battle',game:{s:{phase:'play',turn:2,current:1}}},controller:new AbortController(),history:new AIDecisionHistory(),plan:null,fallbackUntil:0,fallbackScope:null,fallbackFailures:0,fallbackAction:null};
 const obs=()=>({phase:'play',turn:e.r.game.s.turn,current:1,candidates:[{id:'a0',description:'结束回合'}]});
 return {ai,e,reports,advance:ms=>{now+=ms;},decide:()=>ai.decision(e,obs(),schema,()=>({actionId:'a0'}),r=>r.actionId==='a0')};
}

test('a single timeout suppresses only a short interval, then the next independent decision is model-owned',async()=>{
 let calls=0;const c=controller(async()=>{if(++calls===1)throw new AIModelError('timeout','模型响应超时');return {actionId:'a0',plan:'自己的计划'};});
 assert.equal((await c.decide()).source,'规则回退');c.advance(4999);assert.match((await c.decide()).reason,/本步未调用模型/);assert.equal(calls,1);
 c.advance(2);assert.equal((await c.decide()).source,'千问模型');assert.equal(calls,2);assert.equal(c.e.fallbackFailures,0);assert.equal(c.e.fallbackUntil,0);
});

test('new turns retry immediately even before cooldown expires; repeated failures are capped at 15 seconds per turn',async()=>{
 let calls=0;const c=controller(async()=>{calls++;throw new AIModelError('network_error','模型服务拒绝连接');});
 await c.decide();assert.equal(c.e.fallbackUntil,15000);c.e.r.game.s.turn=4;
 await c.decide();assert.equal(calls,2);assert.equal(c.e.fallbackFailures,1,'a fresh turn starts with the minimum delay');
 c.advance(5000);await c.decide();assert.equal(c.e.fallbackUntil,25000);
 c.advance(10000);await c.decide();assert.equal(c.e.fallbackUntil,40000);
 c.advance(15000);await c.decide();assert.equal(c.e.fallbackUntil,55000);
});

test('invalid model output does not create a time-based cooldown and busy service gets only a one-second delay',async()=>{
 let calls=0;const c=controller(async()=>++calls===1?{actionId:'forged'}:{actionId:'a0'});
 const failed=await c.decide();assert.match(failed.reason,/invalid_selection/);assert.equal((await c.decide()).source,'千问模型');assert.equal(calls,2);
 const busy=controller(async()=>{throw new AIModelError('busy','模型繁忙');});await busy.decide();assert.equal(busy.e.fallbackUntil,11000);
});

const deck={id:'reliability',name:'测试卡组',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`reliability-${serial++}`});
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('reliability test did not progress');await new Promise(r=>setTimeout(r,2));}}

test('failed target selection finishes only that action with fallback, then returns the next action to the model',async t=>{
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:4,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('charmander'));p.bench=[];p.hand=[];p.flags={};p.turns=2;}
 g.p(1).hand=[card('fire')];let calls=0;
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'action-boundary',decide:async obs=>{
  calls++;if(obs.choice)return {ids:['invented']};
  return {actionId:obs.candidates.find(c=>c.description===(calls===1?'附着 基本火能量':'结束回合')).id,plan:'模型自主决定后续动作'};
 }},report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);
 await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,3);assert.equal(g.p(1).active.energies.length,1);
 assert.ok(g.s.logs.some(l=>l.text.includes('invalid_selection')));assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('结束回合')));assert.equal(r.errors[1],null);
});

test('failed action effect chains do not repeatedly call the model even after their short cooldown has elapsed',async()=>{
 let calls=0;const c=controller(async()=>{calls++;throw new AIModelError('timeout','模型响应超时');});
 c.e.r.busy=true;c.e.inflight='original-action';await c.decide();c.advance(20000);
 assert.equal((await c.decide()).source,'规则回退');assert.equal(calls,1);assert.match((await c.decide()).reason,/当前动作结算/);
 c.e.r.busy=false;c.e.fallbackAction=null;await c.decide();assert.equal(calls,2);
});

test('backend diagnostics identify HTTP, memory, missing models, protocol errors and empty/truncated answers without raw response leakage',async()=>{
 const cases=[
  [()=>new Response('{"error":"model requires more system memory: private-response-secret"}',{status:500}),'backend_memory',500],
  [()=>new Response('{"error":"model private-response-secret not found"}',{status:404}),'backend_model_missing',404],
  [()=>new Response('private-response-secret',{status:502}),'http_error',502],
  [()=>new Response('private-response-secret'),'response_json_invalid',200],
  [()=>Response.json({error:'context limit exceeded private-response-secret'}),'backend_context',200],
  [()=>Response.json({message:{content:'private-response-secret'}}),'output_json_invalid',200],
  [()=>Response.json({message:{content:''}}),'output_empty',200],
  [()=>Response.json({done_reason:'length',message:{content:'private-response-secret'}}),'output_truncated',200],
 ];
 for(const [response,code,status]of cases){const reports=[],client=new OllamaClient({fetchImpl:async()=>response(),report:m=>reports.push(m)});await assert.rejects(client.decide({},schema),e=>e.code===code);assert.equal(reports.length,1);assert.equal(reports[0].errorCode,code);assert.equal(reports[0].httpStatus,status);assert.ok(reports[0].errorStage);assert.ok(!JSON.stringify(reports).includes('private-response-secret'));assert.equal(client.active,0);}
 const reports=[],network=new OllamaClient({report:m=>reports.push(m),fetchImpl:async()=>{throw new TypeError('private-response-secret',{cause:{code:'ECONNREFUSED'}});}});
 await assert.rejects(network.decide({},schema),/拒绝连接/);assert.equal(reports[0].networkCode,'ECONNREFUSED');assert.equal(reports[0].errorStage,'transport');assert.ok(!JSON.stringify(reports).includes('private-response-secret'));
});

test('specific failures and request IDs are included in battle logs without exposing backend replies',async()=>{
 const client=new OllamaClient({fetchImpl:async()=>new Response('{"error":"out of memory private-response-secret"}',{status:500})}),c=controller(client.decide.bind(client));c.ai.client=client;
 const d=await c.decide();c.e.r.game.log=text=>{c.e.log=text;};c.ai.record(c.e,d,'出牌');
 assert.match(c.e.log,/HTTP 500/);assert.match(c.e.log,/内存不足/);assert.match(c.e.log,/backend_memory/);assert.match(c.e.log,new RegExp(d.metrics.callId));assert.equal(c.reports[0].retryAfterMs,5000);assert.ok(!JSON.stringify(c.reports).includes('private-response-secret'));
});

test('formal battle compression preserves all candidates, damage/HP comparisons, resource identities and special Energy',()=>{
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:4,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.active.born=-1;p.bench=[];p.hand=[];p.discard=[];p.flags={};p.turns=2;}
 g.p(1).active.energies=[card('metal')];g.p(1).hand=['gholdengo','fire','grass','water','balloon'].map(card);g.p(1).discard=['arven','cipher','turo'].map(card);
 g.p(0).active=g.makeMon(card('dragapult'));g.p(0).active.energies=[card('neoUpper')];g.p(0).active.tool=card('balloon');
 const r={game:g,phase:'battle',busy:false},actions=legalActions(r,1),candidates=actions.map((a,i)=>({id:`a${i}`,description:actionDescription(g,a,1),...candidateFacts(g,a,1)}));
 const obs={...observation(r,1),candidates,memory:{text:'自己的计划'}},before=structuredClone(obs),request=modelRequest(obs,schema,'test'),sent=JSON.parse(JSON.parse(request.body).messages[1].content);
 assert.equal(request.metrics.inputProfile,'play_compact');assert.deepEqual(sent.candidates.map(c=>c.id),candidates.map(c=>c.id));assert.deepEqual(sent.players[1].hand.map(c=>[c.id,c.key]),g.p(1).hand.map(c=>[c.id,c.key]));assert.deepEqual(sent.memory,obs.memory);assert.deepEqual(sent.survival,obs.survival);
 assert.equal(sent.cardRules.cipher.text,undefined);assert.equal(sent.cardRules.cipher.name,def({key:'cipher'}).name);assert.equal(sent.cardRules.balloon.text,obs.cardRules.balloon.text);
 const original=obs.candidates.find(c=>c.cardKey==='gholdengo').directEffect.evolutionComparison.options[0],pair=sent.cardRules.gholdengo.directEffect.evolutionComparison.options[0];
 assert.equal(pair.before.remainingHP,original.before.remainingHP);assert.equal(pair.after.remainingHP,original.after.remainingHP);assert.deepEqual(pair.after.ability,original.after.ability);
 assert.deepEqual(pair.after.attacks[0].energyCosts,[{cost:'M',missing:''}]);assert.deepEqual(pair.after.attacks[0].damageByDiscardCount.rows,original.after.attacks[0].damageByDiscardCount.map(r=>[r.discardCount,r.damage,r.hpAfter,r.knockOut]));
 assert.equal(sent.players[0].active.retreat.cost,0);assert.equal(sent.players[0].active.energies[0].provides.count,2);assert.deepEqual(obs,before);assert.ok(request.metrics.observationChars<request.metrics.rawObservationChars*.8);
 assert.ok(!/"(?:score|priority|recommendation)"/.test(JSON.stringify(sent)));
 // The discarded face is restored if the engine exposes it as a retrieval option.
 const choice={title:'选择弃牌回收',min:1,max:1,options:[{id:'o0',card:g.p(1).discard[1]}]},selected=modelRequest(observation(r,1,choice),{},'test');assert.equal(JSON.parse(JSON.parse(selected.body).messages[1].content).cardRules.cipher.text,def({key:'cipher'}).text);
});
