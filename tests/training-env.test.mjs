import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {DECKS} from '../dist/data.js';
import {TrainingEnv,TrainingBatch,trainingCatalog,seededRandom} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';

const fixture={id:'training-fixture',name:'训练接口测试',list:{galarMeowth:4,charmander:4,balloon:4,cipher:4,metal:44}};
const resetOptions={seed:10,first:0,decks:[fixture,fixture]};
const act=(env,p,predicate)=>{const c=p.decision.candidates.find(predicate);assert.ok(c,'missing action');return env.step({decisionId:p.decision.id,actionId:c.id});};
const select=(env,p,ids,operation='select')=>env.step({decisionId:p.decision.id,operation,ids});
async function start(env,options=resetOptions,benches=false){
 let p=await env.reset(options);
 while(p.decision&&(p.observation.state.phase==='setup'||p.decision.kind==='choice')){
  if(p.decision.kind==='choice'){p=await select(env,p,p.decision.choice.options.slice(0,p.decision.choice.min).map(o=>o.id));continue;}
  const own=p.observation.state.players[p.player],place=p.decision.candidates.find(c=>c.action.type==='play');
  p=await act(env,p,c=>own.active&&(!benches||!place)?c.action.type==='ready':c.id===place?.id);
 }
 return p;
}

test('training seeds and independent vector environments reproduce complete legal trajectories without a DB or model',async()=>{
 const batch=new TrainingBatch({size:2,maxSteps:140});try{
  const first=await batch.reset({seed:23}),again=await batch.reset({seed:23});
  assert.deepEqual(again.map(p=>p.observation),first.map(p=>p.observation));assert.notDeepEqual(first[0].observation,first[1].observation);
  const other=new TrainingEnv({maxSteps:140});try{
   let a=await batch.envs[0].reset({seed:23}),b=await other.reset({seed:23}),agentA=baselineAgent('fallback',23),agentB=baselineAgent('fallback',23);
   while(a.decision){assert.deepEqual(a.observation,b.observation);assert.deepEqual(a.rewards,b.rewards);const sa=agentA(a),sb=agentB(b);assert.deepEqual({...sa,decisionId:null},{...sb,decisionId:null});[a,b]=await Promise.all([batch.envs[0].step(sa),other.step(sb)]);}
   assert.deepEqual(a.observation,b.observation);assert.ok(a.terminated||a.truncated);
  }finally{await other.close();}
 }finally{await batch.close();}
});

test('training packets hide both decks, both prize identities, opposing hand and setup field; callers cannot mutate engine state',async()=>{
 const env=new TrainingEnv();try{
  const p=await env.reset(resetOptions),own=p.observation.state.players[0],opponent=p.observation.state.players[1];assert.ok(own.hand.every(c=>c.key));assert.ok(opponent.hand.every(c=>c.hidden&&!c.key));assert.ok(own.deck.every(c=>c.hidden));assert.equal(opponent.deckList,undefined);assert.equal(opponent.active,null);
  const before=env.observe();p.observation.state.players[0].hand.length=0;p.decision.candidates[0].action.type='concede';assert.deepEqual(env.observe(),before);
  let next=await act(env,before,c=>c.action.type==='play');assert.ok(next.decision.candidates.some(c=>c.action.type==='setupReturn'));next=await act(env,next,c=>c.action.type==='ready');assert.equal(next.player,1);assert.equal(next.observation.state.players[0].active,null);
  const catalog=trainingCatalog();catalog.decks[0].list={};assert.ok(Object.keys(trainingCatalog().decks[0].list).length);
 }finally{await env.close();}
});

test('training rejects stale and forged IDs, arbitrary command fields and invalid resource selections before mutating state',async()=>{
 const env=new TrainingEnv();try{
  let p=await start(env),before=env.observe();const c=p.decision.candidates.find(c=>c.features.cardKey==='metal');assert.ok(c);
  for(const s of [{decisionId:'stale',actionId:c.id},{decisionId:p.decision.id,actionId:'a01'},{decisionId:p.decision.id,actionId:c.id,action:{type:'concede'}}]){await assert.rejects(env.step(s));assert.deepEqual(env.observe(),before);}
  p=await act(env,p,row=>row.id===c.id);assert.equal(p.decision.kind,'choice');before=env.observe();const id=p.decision.choice.options[0].id;
  for(const ids of [[id,id],['o01'],['o999'],[]]){await assert.rejects(select(env,p,ids));assert.deepEqual(env.observe(),before);}
  p=await select(env,p,[id]);assert.equal(p.observation.state.players[p.player].active.energies[0].key,'metal');
 }finally{await env.close();}
});

test('training cancellation, resetting and closing a pending target choice release engine callbacks and restore staged resources',async()=>{
 const env=new TrainingEnv();let p=await start(env),source=p.decision.candidates.find(c=>c.features.cardKey==='metal'),transaction=p.decision.id;p=await act(env,p,c=>c.id===source.id);assert.ok(p.decision.allowedOperations.includes('cancel'));
 p=await select(env,p,[],'cancel');assert.ok(p.observation.state.players[0].hand.some(c=>c.id===source.action.id));assert.equal(p.observation.state.players[0].active.energies.length,0);
 assert.deepEqual(p.info.lastActionResult,{id:transaction,seat:0,status:'cancelled',type:'play'});
 p=await act(env,p,c=>c.action.id===source.action.id);assert.equal(p.decision.kind,'choice');p=await env.reset(resetOptions);assert.equal(p.steps,0);assert.equal(p.episode,2);
 p=await start(env);p=await act(env,p,c=>c.features.cardKey==='metal');await env.close();assert.throws(()=>env.observe(),/Reset/);await env.close();
});

test('policy-loop truncation rolls back a pending action, labels interruption and never creates a game loss',async()=>{
 const env=new TrainingEnv();try{
  let p=await start(env);const before=structuredClone(p.observation.state.players[0]),transaction=p.decision.id;
  p=await act(env,p,c=>c.features.cardKey==='metal');assert.equal(p.decision.kind,'choice');
  await assert.rejects(env.truncate('arbitrary'),/Unknown diagnostic/);assert.equal(env.observe().decision.id,p.decision.id);
  p=await env.truncate('policy_loop');assert.equal(p.truncated,true);assert.equal(p.terminated,false);assert.equal(p.info.reason,'policy_loop');assert.equal(p.info.winner,null);assert.deepEqual(p.rewards,[0,0]);assert.equal(p.info.interruptedAction,true);
  assert.deepEqual(p.observation.state.players[0],before);assert.deepEqual(p.info.lastActionResult,{id:transaction,seat:0,status:'interrupted',type:'play'});
  assert.ok(env.finalView(1).observation.state.players[0].hand.every(c=>c.hidden));await assert.rejects(env.truncate(),/not active/);
 }finally{await env.close();}
});

test('policy-loop stop at a root decision does not invent an interrupted action or overwrite its prior result',async()=>{
 const env=new TrainingEnv();try{
  const before=await start(env),end=await env.truncate();assert.equal(end.info.interruptedAction,undefined);assert.deepEqual(end.info.lastActionResult,before.info.lastActionResult);assert.deepEqual(end.rewards,[0,0]);assert.equal(end.info.winner,null);
 }finally{await env.close();}
});

test('step limits truncate rather than award a win and roll back a partially resolved action',async()=>{
 const env=new TrainingEnv({maxSteps:5});try{
  const p=await start(env,{...resetOptions,seed:4});assert.equal(p.steps,4);const source=p.decision.candidates.find(c=>c.features.cardKey==='metal'),end=await act(env,p,c=>c.id===source.id);
  assert.equal(end.truncated,true);assert.equal(end.terminated,false);assert.equal(end.decision,null);assert.equal(end.info.interruptedAction,true);assert.equal(end.info.reason,'max_steps');assert.deepEqual(end.rewards,[0,0]);assert.equal(end.info.winner,null);assert.equal(end.observation.state.players[0].active.energies.length,0);assert.ok(end.observation.state.players[0].hand.some(c=>c.id===source.action.id));await assert.rejects(env.step({decisionId:p.decision.id,actionId:source.id}),/not active/);
  assert.deepEqual(end.info.lastActionResult,{id:p.decision.id,seat:0,status:'interrupted',type:'play'});
 }finally{await env.close();}
});

test('concession produces real terminal rewards and turn limits produce no synthetic victory',async()=>{
 const env=new TrainingEnv({maxTurns:1});try{
  let p=await env.reset(resetOptions);p=await act(env,p,c=>c.action.type==='concede');assert.equal(p.terminated,true);assert.equal(p.truncated,false);assert.deepEqual(p.rewards,[-1,1]);
  p=await start(env);p=await act(env,p,c=>c.action.type==='end');assert.equal(p.truncated,true);assert.equal(p.info.reason,'max_turns');assert.deepEqual(p.rewards,[0,0]);
 }finally{await env.close();}
});

test('a legal deck search exposes all selectable cards sorted independently of physical deck order and retains known ordered tops',async()=>{
 const env=new TrainingEnv();try{
  let p=await start(env),guard=0;
  while(!p.decision.candidates.some(c=>c.features.cardKey==='cipher')){assert.ok(++guard<20);p=await act(env,p,c=>c.action.type==='end');}
  // First-player first-turn supporters may be illegal; the loop above waits for a legal candidate.
  p=await act(env,p,c=>c.features.cardKey==='cipher');assert.equal(p.decision.kind,'choice');const options=p.decision.choice.options;
  assert.equal(options.length,p.observation.state.players[p.player].deck.length);assert.deepEqual(options.map(o=>o.card.key),options.map(o=>o.card.key).sort((a,b)=>a.localeCompare(b)));assert.ok(options.every((o,i)=>o.id===`o${i}`));
  const chosen=options.slice(0,2);p=await select(env,p,chosen.map(o=>o.id));assert.equal(p.decision.kind,'choice');p=await select(env,p,[p.decision.choice.options[1].id]);
  assert.equal(p.observation.knownDeckTop.cards.length,2);assert.ok(p.observation.state.players[p.player].deck.every(c=>c.hidden));
 }finally{await env.close();}
});

test('forced promotions belong to the opposing policy and hidden prize options remain masked',async()=>{
 const env=new TrainingEnv(),d={id:'meowths',name:'补位测试',list:{galarMeowth:4,metal:56}};try{
  let seed,p;for(seed=1;seed<300;seed++){p=await env.reset({seed,first:0,decks:[d,d]});if(p.observation.state.players[0].hand.filter(c=>c.key==='galarMeowth').length<2)continue;
   p=await act(env,p,c=>c.action.type==='play');p=await act(env,p,c=>c.action.type==='ready');if(p.observation.state.players[1].hand.filter(c=>c.key==='galarMeowth').length>=2)break;
  }assert.ok(seed<300);
  p=await start(env,{seed,first:0,decks:[d,d]},true);p=await act(env,p,c=>c.features.cardKey==='metal');p=await select(env,p,[p.decision.choice.options.find(o=>o.field.zone==='active').id]);
  p=await act(env,p,c=>c.action.type==='end');p=await act(env,p,c=>c.action.type==='end');p=await act(env,p,c=>c.action.type==='attack'&&c.action.index===1);
  let promotion=false,prizes=false,steps=0;while(!(promotion&&prizes)&&p.decision&&steps++<16){
   if(p.decision.kind==='action'){p=await act(env,p,c=>p.player===1?c.action.type==='end':c.action.type==='attack'&&c.action.index===1);continue;}
   if(p.player===1){promotion=true;assert.ok(p.decision.choice.options.every(o=>o.mon&&o.field.owner===1));assert.equal(p.info.actionContext,undefined);assert.ok(p.observation.state.players[0].hand.every(c=>c.hidden));}
   if(p.decision.choice.options.every(o=>o.card?.hidden)){prizes=true;assert.ok(p.decision.choice.options.every(o=>!o.card.key&&!o.label));}
   p=await select(env,p,p.decision.choice.options.slice(0,p.decision.choice.min).map(o=>o.id));
  }assert.ok(promotion&&prizes);
 }finally{await env.close();}
});

test('vector batches isolate invalid commands, and every preset has a bounded baseline trajectory',async()=>{
 const batch=new TrainingBatch({size:2,maxSteps:180});try{
  const packets=await batch.reset(),results=await batch.step([{envId:0,selection:{decisionId:'forged',actionId:'a0'}},{envId:1,selection:baselineAgent('fallback')(packets[1])}]);assert.ok(results[0].error);assert.ok(results[1].transition);assert.deepEqual(batch.envs[0].observe(),packets[0]);await assert.rejects(batch.step([{envId:2,selection:{}}]));
 }finally{await batch.close();}
 for(let i=0;i<DECKS.length;i++){const env=new TrainingEnv({maxSteps:180}),agents=[baselineAgent('fallback',i),baselineAgent('random',i+200)];try{let p=await env.reset({seed:i+5,decks:[DECKS[i].id,DECKS[(i+1)%DECKS.length].id]});while(p.decision)p=await env.step(agents[p.player](p));assert.ok(p.terminated||p.truncated);}finally{await env.close();}}
});

test('stdio RPC handles malformed input, vector reset/step and EOF without starting a server',()=>{
 const input=['bad-json',{requestId:1,command:'configure',options:{size:2}},{requestId:2,command:'batch_reset',options:{seed:50}},{requestId:3,command:'batch_step',commands:[{envId:0,selection:{decisionId:'1:0',actionId:'a999'}}]},{requestId:4,command:'shutdown'}].map(v=>typeof v==='string'?v:JSON.stringify(v)).join('\n')+'\n';
 const rows=execFileSync(process.execPath,['tools/training-env.mjs'],{input,encoding:'utf8',timeout:10000}).trim().split('\n').map(JSON.parse);assert.ok(rows[0].error);assert.equal(rows[1].result.size,2);assert.equal(rows[2].result.length,2);assert.ok(rows[3].result[0].error);assert.equal(rows[4].result.closed,true);
});

test('dependency-free Python bridge can reset, step and batch independent episodes and reports invalid configuration',()=>{
 const script=`from training.pokemon_env import PokemonEnv
with PokemonEnv(size=2) as env:
    p = env.reset(seed=15)
    c = next(c for c in p['decision']['candidates'] if c['action']['type'] == 'play')
    p = env.step({'decisionId': p['decision']['id'], 'actionId': c['id']})
    assert p['steps'] == 1
    assert len(env.batch_reset(seed=40)) == 2
try:
    PokemonEnv(size=0)
    raise AssertionError('configuration accepted')
except ValueError:
    pass
print('ok')`;
 assert.equal(execFileSync('python3',['-B','-c',script],{encoding:'utf8',timeout:10000}).trim(),'ok');
});

test('seed validation rejects non-integer inputs rather than silently wrapping them',()=>{for(const value of [-1,NaN,1.5,2**32])assert.throws(()=>seededRandom(value));});

test('real rare-candy choices retain their selected evolution and projected target facts after the item leaves hand',async()=>{
 const d={id:'candy-facts',name:'糖果上下文测试',list:{togepi:4,togekiss:4,candy:4,metal:48}},env=new TrainingEnv({maxSteps:300}),agent=baselineAgent('fallback',14);let p,source;
 try{
  for(let seed=1;seed<=8&&!source;seed++){
   p=await env.reset({seed,decks:[d,d],first:0});
   while(p.decision){source=p.decision.kind==='action'&&p.decision.candidates.find(c=>c.features.cardKey==='candy'&&c.features.ruleFacts?.options.length);if(source)break;p=await env.step(agent(p));}
  }
  assert.ok(source);p=await act(env,p,c=>c.id===source.id);assert.equal(p.decision.kind,'choice');assert.equal(p.info.actionContext.cardKey,'candy');
  const evo=p.decision.choice.options[0];assert.equal(evo.card.key,'togekiss');assert.ok(evo.ruleFacts.options.length);p=await select(env,p,[evo.id]);
  assert.ok(p.info.actionContext.selections.some(s=>s.cards.includes('togekiss')));assert.ok(p.decision.choice.options.every(o=>o.ruleFacts.options.every(f=>f.after.cardKey==='togekiss')));
  p=await select(env,p,[p.decision.choice.options[0].id]);assert.equal(p.info.lastActionResult.status,'completed');assert.equal(p.decision.kind,'action');
 }finally{await env.close();}
});
