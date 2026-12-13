import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {AISetupGuard} from '../server/ai-setup-guard.mjs';
import {observation} from '../server/ai-observation.mjs';
import {modelRequest} from '../server/ai-client.mjs';

const deck={id:'guard',name:'准备阶段防循环测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`guard-${serial++}`});
function setup(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);g.p(1).hand=[card('genesect'),card('fire')];return g;}
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('setup guard did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}
function managed(t,g,decide){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'setup-guard-model',decide},report:()=>{},reportDiscard:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r,e:ai.entries.get(r.code)};}
const loopChoice=obs=>obs.candidates.find(c=>c.description.startsWith(obs.players[1].active?'收回准备阶段':'摆放')).id;
const zones=g=>structuredClone({hand:g.p(1).hand,active:g.p(1).active,bench:g.p(1).bench,ready:g.s.setupDone[1]});

test('the reported one-basic setup loop receives review with all choices intact, then pauses before a ninth call',async t=>{
 const g=setup(),hand=structuredClone(g.p(1).hand),seen=[];
 const {rooms,r,e}=managed(t,g,async obs=>{seen.push(structuredClone(obs));return {actionId:loopChoice(obs),plan:'private-model-plan'};});
 await until(()=>e.paused);assert.equal(seen.length,8);assert.equal(seen[3].setupReview,undefined);assert.equal(seen[4].setupReview.stage,'reconsider');assert.equal(seen[5].setupReview.stage,'reconsider');assert.ok(seen[5].candidates.some(c=>c.description==='准备完成'));assert.ok(seen[5].candidates.some(c=>c.description.startsWith('收回准备阶段')));
 const sent=JSON.parse(JSON.parse(modelRequest(seen[4],{},'test').body).messages[1].content);assert.deepEqual(sent.setupReview,seen[4].setupReview);assert.deepEqual(sent.candidates,seen[4].candidates);
 assert.equal(r.aiStatus.state,'paused');assert.equal(r.aiStatus.reason,'setup_loop');assert.equal(r.aiStatus.canResume,true);assert.match(r.aiStatus.message,/重新评估后仍未推进/);assert.equal(g.s.setupDone[1],false);assert.equal(g.p(1).active,null);assert.deepEqual(new Set(g.p(1).hand.map(c=>c.id)),new Set(hand.map(c=>c.id)));assert.equal(e.fallbackUntil,0);
 const before=structuredClone(g.s);for(let i=0;i<20;i++)rooms.bump(r);await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));assert.equal(seen.length,8);assert.deepEqual(g.s,before);assert.equal(e.queued,null);assert.equal(e.running,false);assert.ok(!JSON.stringify(rooms.view(r,0)).includes('private-model-plan'));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('a model that reconsiders can choose ready itself without an automatic setup completion or pause',async t=>{
 const g=setup();let calls=0;
 const {e}=managed(t,g,async obs=>{calls++;const ready=obs.candidates.find(c=>c.description==='准备完成');return {actionId:obs.setupReview&&ready?ready.id:loopChoice(obs),plan:'模型重新选择当前摆放'};});
 await until(()=>g.s.setupDone[1]);assert.equal(calls,6);assert.ok(!e.paused);assert.equal(g.p(1).active.stack[0].key,'genesect');assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('准备完成')));
});

test('a genuinely new arrangement clears the active review and lets the model continue normal setup choices',async t=>{
 const g=setup();g.p(1).hand.push(card('psyduck'));let calls=0;
 const {e}=managed(t,g,async obs=>{calls++;if(calls===6){assert.ok(obs.setupReview);return {actionId:obs.candidates.find(c=>c.description==='摆放 可达鸭').id};}if(calls===7){assert.equal(obs.setupReview,undefined);return {actionId:obs.candidates.find(c=>c.description==='准备完成').id};}return {actionId:loopChoice(obs)};});
 await until(()=>g.s.setupDone[1]);assert.equal(calls,7);assert.ok(!e.paused);assert.equal(g.p(1).bench[0].stack[0].key,'psyduck');
});

test('polling, opponent edits and hidden setup identities cannot inflate or reset own-position loop counts',()=>{
 const g=setup(),guard=new AISetupGuard(),read=revision=>guard.observe(observation({game:g},1),g,revision);
 assert.equal(read(0),null);for(let i=0;i<10;i++){g.p(0).hand.reverse();g.s.setupDone[0]=!g.s.setupDone[0];assert.equal(read(0),null);}assert.equal(guard.positions.size,1);
 const c=g.p(1).hand[0];g.setupAction({type:'play',id:c.id},1);assert.equal(read(1),null);g.setupAction({type:'setupReturn',id:c.id},1);assert.equal(read(2),null);
 g.setupAction({type:'play',id:c.id},1);assert.equal(read(3),null);g.setupAction({type:'setupReturn',id:c.id},1);const result=read(4);assert.equal(result.sameOwnPositionVisits,3);assert.equal(read(4),result);
 g.p(0).active=g.makeMon(card('pecharunt'));g.p(0).hand=[card('nZoroark')];assert.equal(read(4),result);assert.ok(!JSON.stringify(result).includes('nZoroark'));
});

test('equivalent card IDs and hand/bench ordering cannot evade the guard; ordinary battle decisions are excluded',()=>{
 const g=setup(),guard=new AISetupGuard();let obs=observation({game:g},1);for(let rev=0;rev<5;rev++){obs.players[1].hand.reverse();for(const c of obs.players[1].hand)c.id='changed-'+rev;const result=guard.observe(obs,g,rev);if(rev===4)assert.equal(result.stage,'pause');}
 obs.phase='play';assert.equal(guard.observe(obs,g,6),null);assert.equal(guard.positions.size,0);obs.phase='setup';assert.equal(guard.observe(obs,{},0),null);
});

test('a host may explicitly retry while preserving its board and private plan; duplicate and unauthorized retries fail',async t=>{
 const g=setup(),seen=[];let finish=false;
 const {ai,r,e}=managed(t,g,async obs=>{seen.push(structuredClone(obs));return {actionId:finish&&obs.players[1].active?obs.candidates.find(c=>c.description==='准备完成').id:loopChoice(obs),plan:finish?'新的模型计划':'private-plan: retain across pause'};});
 await until(()=>e.paused);const before=zones(g);assert.throws(()=>ai.resume(r,1),/没有可重新思考/);assert.deepEqual(zones(g),before);finish=true;ai.resume(r,0);assert.deepEqual(zones(g),before);assert.throws(()=>ai.resume(r,0),/没有可重新思考/);
 await until(()=>g.s.setupDone[1]);assert.equal(seen[8].setupReview.manualRetry,true);assert.equal(seen[8].memory.text,'private-plan: retain across pause');assert.equal(seen.length,10);assert.ok(!e.paused);assert.equal(e.plan.text,'新的模型计划');
});

test('an explicit retry that still loops is bounded again, and a cancelled room cannot be resumed',async t=>{
 const g=setup();let calls=0;const {ai,r,e,rooms}=managed(t,g,async obs=>{calls++;return {actionId:loopChoice(obs)};});await until(()=>e.paused);const first=calls;ai.resume(r,0);await until(()=>e.paused);assert.equal(calls-first,8);const frozen=calls;rooms.cancel(r,0);assert.throws(()=>ai.resume(r,0),/没有可重新思考/);await new Promise(resolve=>setImmediate(resolve));assert.equal(calls,frozen);assert.equal(ai.entries.size,0);assert.equal(e.setupGuard.positions.size,0);assert.equal(r.aiStatus.canResume,undefined);
});

test('cancellation during a review discards late results and clears the guard without changing the board',async t=>{
 const g=setup();let calls=0,release,aborted=false;
 const {rooms,r,e}=managed(t,g,async(obs,schema,signal)=>{calls++;if(calls===5){assert.ok(obs.setupReview);signal.addEventListener('abort',()=>{aborted=true;});return new Promise(resolve=>{release=()=>resolve({actionId:loopChoice(obs),plan:'late-private-plan'});});}return {actionId:loopChoice(obs)};});
 await until(()=>release);rooms.cancel(r,0);const before=zones(g);release();await new Promise(resolve=>setImmediate(resolve));assert.deepEqual(zones(g),before);assert.equal(calls,5);assert.ok(aborted);assert.equal(e.setupGuard.positions.size,0);assert.equal(e.plan,null);
});
