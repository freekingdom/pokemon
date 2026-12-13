import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';
import {legalActions,actionDescription} from '../server/ai-policy.mjs';
import {candidateFacts,decisionTask} from '../server/ai-decisions.mjs';
import {modelRequest} from '../server/ai-client.mjs';

const deck={id:'setup-test',name:'准备阶段测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`setup-test-${serial++}`});
function setup(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);g.p(0).hand=Array.from({length:3},()=>card('charmander'));g.p(1).hand=[card('charmander'),card('fire')];return g;}
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('setup test did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}
function managed(t,g,decide){
 const discarded=[],metrics=[],rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'setup-model',decide},report:m=>metrics.push(m),reportDiscard:e=>discarded.push(e)}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';
 t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r,e:ai.entries.get(r.code),discarded,metrics};
}
function request(g){
 const r={game:g,phase:'battle',busy:false},candidates=legalActions(r,1).map((a,i)=>({id:`a${i}`,description:actionDescription(g,a,1),...candidateFacts(g,a,1)}));
 return {...observation(r,1),decisionTask:decisionTask('action'),candidates,recentActions:[],memory:null};
}
const schema=obs=>({type:'object',properties:{actionId:{type:'string',enum:obs.candidates.map(c=>c.id)},plan:{type:'string',maxLength:96}},required:['actionId','plan'],additionalProperties:false});

test('concurrent human setup edits, readiness and harmless room updates reuse the in-flight AI decision',async t=>{
 const g=setup(),aiCard=g.p(1).hand[0].id;let release,calls=0;
 const {rooms,r,discarded}=managed(t,g,async(obs,format,signal,{onMetrics})=>{
  calls++;onMetrics({callId:`setup-${calls}`,status:'ok',elapsedMs:1});
  if(calls===1){assert.equal(obs.players[1].active,null);return new Promise(resolve=>{release=()=>resolve({actionId:obs.candidates.find(c=>c.description.startsWith('摆放')).id,plan:'模型自主选择开局'});});}
  assert.equal(obs.players[1].active.id,aiCard);return {actionId:obs.candidates.find(c=>c.description==='准备完成').id};
 });
 await until(()=>release);const [a,b,c]=g.p(0).hand;
 for(const action of [{type:'play',id:a.id},{type:'play',id:b.id},{type:'setupReturn',id:b.id},{type:'play',id:c.id},{type:'ready'}])rooms.action(r,0,action,r.setupRevisions[0]);
 rooms.bump(r);rooms.bump(r);assert.equal(r.setupRevisions[1],0);release();
 await until(()=>g.s.phase==='play'&&!r.busy);assert.equal(calls,2,'one placement and one ready call, without recalculation');assert.equal(discarded.length,0);assert.equal(g.p(1).active.id,aiCard);assert.equal(r.errors[1],null);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('an AI-side setup revision change still discards an obsolete decision and regenerates its candidates',async t=>{
 const g=setup();let release,calls=0;
 const {rooms,r,e,discarded}=managed(t,g,async(obs,format,signal,{onMetrics})=>{
  calls++;onMetrics({callId:`private-call-${calls}`,status:'ok'});if(calls===1)return new Promise(resolve=>{release=()=>resolve({actionId:obs.candidates.find(c=>c.description.startsWith('摆放')).id,plan:'private-plan: obsolete'});});
  return {actionId:obs.candidates.find(c=>c.description==='准备完成').id};
 });
 await until(()=>release);const id=g.p(1).hand[0].id;rooms.action(r,1,{type:'play',id},r.setupRevisions[1]);release();await until(()=>g.s.setupDone[1]);
 assert.equal(calls,2);assert.equal(g.p(1).active.id,id);assert.deepEqual(discarded,[{callId:'private-call-1',step:'action',reason:'own_setup_changed'}]);assert.ok(!JSON.stringify(discarded).includes('private-plan'));assert.equal(e.plan,null);assert.equal(r.errors[1],null);
});

for(const kind of ['already_ready','phase_changed','game_replaced'])test(`setup decision is not executed after ${kind}`,async t=>{
 const g=setup();let release,calls=0;
 const {rooms,r,discarded}=managed(t,g,async obs=>{calls++;return new Promise(resolve=>{release=()=>resolve({actionId:obs.candidates.find(c=>c.description.startsWith('摆放')).id});});});
 await until(()=>release);
 if(kind==='already_ready'){rooms.action(r,1,{type:'play',id:g.p(1).hand[0].id},r.setupRevisions[1]);rooms.action(r,1,{type:'ready'},r.setupRevisions[1]);}
 else if(kind==='phase_changed'){g.s.phase='play';g.s.current=0;g.s.setupDone=[true,true];rooms.bump(r);}
 else{r.game=new Game(structuredClone(g.s));r.game.s.setupDone[1]=true;rooms.bump(r);}
 const before=structuredClone(r.game.s);release();await until(()=>discarded.length);assert.equal(calls,1);assert.equal(discarded[0].reason,kind);assert.deepEqual(r.game.s,before);
});

test('compact setup requests retain every candidate, own card identity, deck count, available basic role and private plan',()=>{
 for(const preset of DECKS){
  const g=new Game(null,()=>.25);g.newGame(0,[preset,preset]);const obs=request(g);obs.memory={text:'模型自己的开局目标',turn:0,phase:'setup'};obs.recentActions=[{step:1,phase:'setup',turn:0,kind:'action',action:{type:'setupReturn',id:'previous'},description:'收回准备阶段宝可梦',source:'model',outcome:'completed'}];obs.repetition={sameVisiblePositionVisits:2};
  const before=structuredClone(obs),result=modelRequest(obs,schema(obs),'test'),body=JSON.parse(result.body),sent=JSON.parse(body.messages[1].content);
  assert.equal(result.metrics.inputProfile,'setup_compact');assert.deepEqual(sent.candidates,obs.candidates);assert.deepEqual(sent.players[1].hand.map(c=>[c.id,c.key]),g.p(1).hand.map(c=>[c.id,c.key]));assert.deepEqual(sent.memory,obs.memory);assert.deepEqual(sent.repetition,obs.repetition);assert.equal(sent.recentActions[0].outcome,'completed');assert.equal(sent.recentActions[0].action.type,'setupReturn');
  assert.deepEqual(Object.fromEntries(sent.ownDeck.cards.map(c=>[c.key,c.count])),g.p(1).deckList);
  for(const c of g.p(1).hand){const rule=sent.cardRules[c.key];assert.equal(rule.name,def(c).name);if(def(c).kind==='pokemon'&&def(c).stage===0){assert.equal(rule.hp,def(c).hp);assert.equal(rule.retreat,def(c).retreat);assert.deepEqual(rule.ability,def(c).ability);assert.equal(rule.attacks.length,def(c).attacks.length);}else assert.equal(rule.text,undefined);}
  assert.equal(sent.knownResources,undefined);assert.equal(sent.recentLogs,undefined);assert.equal(sent.players[0].handCount,undefined);assert.equal(sent.players[1].flags,undefined);
  assert.deepEqual(obs,before);const full=modelRequest({...obs,phase:'play'},schema(obs),'test');assert.ok(result.metrics.inputChars<full.metrics.inputChars*.8,preset.name+' must keep a meaningful setup input reduction');
 }
});

test('setup input does not change when hidden identities or the opposing hidden arrangement change',()=>{
 const g=setup(),obs=request(g),before=compactObservation(obs);g.p(0).active=g.makeMon(g.p(0).hand.shift());g.p(0).bench=[g.makeMon(g.p(0).hand.shift())];g.p(0).hand=[card('nZoroark')];g.p(0).deck=[card('colressTenacity')];g.p(1).deck.reverse();
 assert.deepEqual(compactObservation(request(g)),before);const text=JSON.stringify(before);for(const key of ['nZoroark','colressTenacity'])assert.ok(!text.includes(key));
});

test('a stable setup deck and card prefix survives placement and return while all rearrangement choices remain available',()=>{
 const g=setup(),first=request(g),before=JSON.stringify(compactObservation(first));g.setupAction({type:'play',id:g.p(1).hand[0].id},1);const next=request(g),after=JSON.stringify(compactObservation(next));
 assert.equal(before.slice(0,before.indexOf('"players"')),after.slice(0,after.indexOf('"players"')));const placed=compactObservation(next);assert.equal(placed.players[1].active.id,g.p(1).active.id);assert.ok(placed.candidates.some(c=>c.description.startsWith('收回准备阶段')));assert.ok(placed.candidates.some(c=>c.description==='准备完成'));assert.ok(placed.candidates.some(c=>c.description==='认输并结束对局'));
 const isolated=compactObservation(next);isolated.candidates.length=0;assert.ok(next.candidates.length);g.setupAction({type:'setupReturn',id:g.p(1).active.id},1);const returned=compactObservation(request(g)),initial=compactObservation(first);for(const value of [returned,initial])value.players[1].hand.sort((a,b)=>a.id.localeCompare(b.id));assert.deepEqual(returned,initial);
});

test('setup effect choices and ordinary battle requests keep the full effect/resource protocol',()=>{
 const g=setup(),basic=g.p(1).hand[0],choice={title:'对手重抽后补放基础宝可梦',owner:1,min:0,max:1,options:[{id:'o0',card:basic}]},obs={...observation({game:g},1,choice),allowedOperations:['select']};
 const result=modelRequest(obs,{type:'object'},'test'),body=JSON.parse(result.body),sent=JSON.parse(body.messages[1].content);assert.equal(result.metrics.inputProfile,'full');assert.equal(sent.choice.options[0].id,'o0');assert.ok(sent.knownResources);assert.ok(sent.cardRules[basic.key].attacks);assert.match(body.messages[0].content,/先选动作，再分步选目标和资源/);
 g.s.phase='play';g.p(1).active=g.makeMon(basic);g.p(1).active.energies=[card('fire')];const full=JSON.parse(JSON.parse(modelRequest(request(g),{type:'object'},'test').body).messages[1].content);assert.ok(full.players[1].active.energyPool);assert.ok(full.knownResources);
});
