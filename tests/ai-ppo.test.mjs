import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync,readFileSync} from 'node:fs';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Game,def,RuleError} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers,safeFallbackAnswer} from '../server/ai.mjs';
import {PPOClient,DEFAULT_PPO_CHECKPOINT,DEFAULT_PPO_PYTHON,isPpoSupportedDeck,matchPpoDeckId,buildPpoPacket} from '../server/ai-ppo.mjs';
import {guardSetupActiveLead,guardTrappedDiscardChoice,isTrappedActive,searchWithinTurn} from '../training/search.mjs';
import {fallbackAnswer} from '../server/ai-policy.mjs';
import {createGameServer} from '../server.mjs';

const festival=DECKS.find(d=>d.id==='preset-festival');
const gholdengo=DECKS.find(d=>d.id==='preset-gholdengo');
const charizard=DECKS.find(d=>d.id==='preset-fire');

async function until(fn,ms=8000){
 const deadline=Date.now()+ms;
 while(!fn()){
  if(Date.now()>deadline)throw Error('Condition timed out');
  await new Promise(r=>setTimeout(r,5));
 }
}

async function humanReady(rooms,r){
 if(r.phase==='initiative')rooms.initiative(r,r.coin,0);
 await until(()=>r.game);
 const basic=r.game.p(0).hand.find(c=>def(c).kind==='pokemon'&&def(c).stage===0);
 rooms.action(r,0,{type:'play',id:basic.id},r.setupRevisions[0]);
 rooms.action(r,0,{type:'ready'},r.setupRevisions[0]);
 await until(()=>r.game.s.phase==='play'||r.pending?.spec.owner===0);
 for(let i=0;r.pending?.spec.owner===0&&i<50;i++){
  const wire=r.pending.wire;
  rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));
  await new Promise(r=>setImmediate(r));
 }
 await until(()=>!r.busy&&r.game.s.phase==='play');
}

const dummyQwen={model:'qwen-mock',status:async()=>({available:true,model:'qwen-mock',message:'qwen ready'}),decide:async()=>{throw Error('qwen should not be called');}};

test('PPO deck filter accepts exact Festival and Gholdengo lists (including personal copies) and rejects others',()=>{
 assert.equal(matchPpoDeckId(festival),'preset-festival');
 assert.equal(matchPpoDeckId(gholdengo),'preset-gholdengo');
 assert.equal(isPpoSupportedDeck({...festival,id:'my-custom-copy',name:'我的祭典复制'}),true);
 assert.equal(isPpoSupportedDeck(charizard),false);
 const edited={...festival,list:{...festival.list,grass:festival.list.grass-1,fire:1}};
 assert.equal(isPpoSupportedDeck(edited),false);
});

test('AIPlayers enforces engine validation and PPO deck restriction',t=>{
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:{model:'ppo:mock',close(){}}});
 t.after(()=>ai.close());
 assert.throws(()=>ai.create('u1',festival,gholdengo,{engine:'unknown'}),RuleError);
 assert.throws(()=>ai.create('u1',charizard,gholdengo,{engine:'ppo'}),RuleError);
 assert.throws(()=>ai.create('u1',festival,charizard,{engine:'ppo'}),RuleError);
 const modified={...gholdengo,list:{...gholdengo.list,metal:gholdengo.list.metal-1,water:gholdengo.list.water+1}};
 assert.throws(()=>ai.create('u1',festival,modified,{engine:'ppo'}),RuleError);
 const seat=ai.create('u1',festival,gholdengo,{engine:'ppo'});
 assert.equal(seat.aiEngine,'ppo');
 assert.equal(rooms.get(seat.code).aiStatus.engine,'ppo');
});

test('fallback engine plays full turns without calling Qwen or PPO and logs rule strategy',async t=>{
 let qwenCalls=0,ppoCalls=0;
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{
  client:{model:'qwen-mock',decide:async()=>{qwenCalls++;throw Error('should not call qwen');}},
  ppoClient:{model:'ppo:mock',decide:async()=>{ppoCalls++;throw Error('should not call ppo');},close(){}},
  report:()=>{},
 });
 t.after(()=>ai.close());
 const seat=ai.create('u-rule',charizard,gholdengo,{engine:'fallback'});
 const r=rooms.get(seat.code);
 await humanReady(rooms,r);
 rooms.action(r,0,{type:'end'},r.revision);
 await until(()=>r.game.s.phase==='finished'||r.pending?.spec.owner===0||(!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=1));
 if(r.pending?.spec.owner===0){const wire=r.pending.wire;rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));}
 await until(()=>r.game.s.phase==='finished'||(!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=1));
 assert.equal(qwenCalls,0);
 assert.equal(ppoCalls,0);
 assert.ok(r.game.s.logs.some(l=>l.text.includes('[AI决策·规则策略]')));
});

test('PPO engine uses training packets, records model decisions, and safely falls back on errors and loop stops',async t=>{
 const reported=[],packets=[];
 let mode='normal';
 const mockPpo={
  model:'ppo:mock-stage1',
  status:async()=>({available:true,model:'ppo:mock-stage1',message:'ready'}),
  closeRoom(){},
  close(){},
  async decide(roomId,packet,signal,{onMetrics}={}){
   packets.push(packet);
   const d=packet.decision;
   if(mode==='error'){
    const m={callId:'ppo-err',engine:'ppo',model:'ppo:mock-stage1',decisionKind:d.kind,decisionId:d.id,status:'error',errorCode:'ppo_worker_exited',errorStage:'inference',errorMessage:'PPO 推理进程已退出',elapsedMs:3};
    onMetrics?.(m);
    throw Error('worker crashed');
   }
   if(mode==='loop'){
    const m={callId:'ppo-loop',engine:'ppo',model:'ppo:mock-stage1',decisionKind:d.kind,decisionId:d.id,status:'loop_stop',loopStop:true,repeatCount:8,elapsedMs:2};
    onMetrics?.(m);
    return {selection:null,automatic:false,loopStop:true,repeatCount:8,modelSteps:0,elapsedMs:2};
   }
   if(mode==='invalid'){
    const m={callId:'ppo-bad',engine:'ppo',model:'ppo:mock-stage1',decisionKind:d.kind,decisionId:d.id,status:'ok',modelSteps:1,chosenProbability:0.5,value:0.1,elapsedMs:2};
    onMetrics?.(m);
    return {selection:{decisionId:d.id,actionId:'a9999'},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.5,value:0.1,elapsedMs:2};
   }
   const m={callId:`ppo-${packets.length}`,engine:'ppo',model:'ppo:mock-stage1',decisionKind:d.kind,decisionId:d.id,status:'ok',modelSteps:1,chosenProbability:0.875,entropy:0.2,value:0.42,elapsedMs:4};
   onMetrics?.(m);
   if(d.kind==='action'){
    const prefer=d.candidates.find(c=>c.action.type==='play')||d.candidates.find(c=>c.action.type==='ready')||d.candidates.find(c=>c.action.type==='end')||d.candidates[0];
    return {selection:{decisionId:d.id,actionId:prefer.id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.875,entropy:0.2,value:0.42,elapsedMs:4};
   }
   const ids=d.choice.options.slice(0,d.choice.min).map(o=>o.id);
   return {selection:{decisionId:d.id,operation:'select',ids},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.9,entropy:0.1,value:0.4,elapsedMs:3};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,report:m=>reported.push(m)});
 t.after(()=>ai.close());
 const seat=ai.create('u-ppo',festival,gholdengo,{engine:'ppo'});
 const r=rooms.get(seat.code);
 await humanReady(rooms,r);

 // Verify training packet structure & zero hidden setup name leaks in public logs.
 assert.ok(packets.length>=1);
 assert.ok(packets[0].observation.fieldFacts);
 assert.ok(packets[0].observation.knownDeckTop);
 const setupLogs=r.game.s.logs.filter(l=>l.turn===0&&l.text.includes('[AI决策·PPO模型]'));
 assert.ok(setupLogs.length>=1);
 assert.ok(setupLogs.every(l=>!l.text.includes('索财灵')&&!l.text.includes('赛富豪')&&l.text.includes('概率87.5%')));

 // Trigger loop_stop fallback on next turn, then invalid selection, then normal again.
 mode='loop';
 rooms.action(r,0,{type:'end'},r.revision);
 await until(()=>reported.some(m=>m.status==='loop_fallback'));
 mode='invalid';
 await until(()=>reported.some(m=>m.status==='invalid'&&m.fallback===true)||r.game.s.current===0);
 mode='normal';
 await until(()=>!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=1);
 assert.ok(r.game.s.logs.some(l=>l.text.includes('[AI决策·规则回退]')&&l.text.includes('ppo_loop_stop')));
 assert.ok(reported.some(m=>m.engine==='ppo'&&m.status==='ok'&&m.chosenProbability===0.875));
});

test('HTTP API exposes multi-engine status and enforces PPO deck rules while keeping Qwen defaults',async()=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-ppo-http-'));
 const mockPpo={
  model:'ppo:http-test',
  status:async()=>({available:true,model:'ppo:http-test',label:'PPO 模型',steps:300000,supportedDecks:['preset-festival','preset-gholdengo'],message:'PPO mock ready'}),
  decide:async(roomId,packet,{onMetrics}={})=>{
   const d=packet.decision;
   const sel=d.kind==='action'?{decisionId:d.id,actionId:(d.candidates.find(c=>c.action.type==='ready'||c.action.type==='end'||c.action.type==='play')||d.candidates[0]).id}:{decisionId:d.id,operation:'select',ids:d.choice.options.slice(0,d.choice.min).map(o=>o.id)};
   onMetrics?.({callId:'ppo-http-1',engine:'ppo',model:'ppo:http-test',status:'ok',elapsedMs:1});
   return {selection:sel,automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.9,value:0.1,elapsedMs:1};
  },
  closeRoom(){},
  close(){},
 };
 const server=createGameServer(undefined,{
  publicOrigin:'',
  usersFile:path.join(dir,'users.json'),
  aiClient:{model:'qwen-http-test',status:async()=>({available:false,model:'qwen-http-test',message:'qwen offline'}),decide:async()=>{throw Error('offline');}},
  ppoClient:mockPpo,
 });
 await server.authReady;
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const base=`http://127.0.0.1:${server.address().port}`;
 try{
  const loginRes=await fetch(base+'/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:'admin',password:'123456'})});
  assert.equal(loginRes.status,200);
  const cookie=loginRes.headers.get('set-cookie').split(';')[0];
  const req=async(route,body,token)=>{
   const res=await fetch(base+route,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(token?{Authorization:'Bearer '+token}:{}),Cookie:cookie},...(body===undefined?{}:{body:JSON.stringify(body)})});
   return {status:res.status,data:await res.json()};
  };
  const status=await req('/api/ai/status');
  assert.equal(status.status,200);
  assert.equal(status.data.model,'qwen-http-test');
  assert.equal(status.data.engines.ppo.available,true);
  assert.equal(status.data.engines.fallback.available,true);

  const own=(await req('/api/collection')).data.collection;
  const fest=own.decks.find(d=>d.id==='preset-festival');
  const ghold=own.decks.find(d=>d.id==='preset-gholdengo');
  const fire=own.decks.find(d=>d.id==='preset-fire');
  assert.ok(fest&&ghold&&fire);

  // Reject unsupported deck for PPO
  const bad=await req('/api/ai/rooms',{deckId:fire.id,aiDeckId:ghold.id,aiEngine:'ppo'});
  assert.equal(bad.status,400);
  assert.match(bad.data.error,/祭典乐舞.*赛富豪/);

  // Accept Festival vs Gholdengo for PPO
  const ok=await req('/api/ai/rooms',{deckId:fest.id,aiDeckId:ghold.id,aiEngine:'ppo'});
  assert.equal(ok.status,201);
  assert.equal(ok.data.aiEngine,'ppo');
  const view=await req(`/api/rooms/${ok.data.code}/state`,undefined,ok.data.token);
  assert.equal(view.data.ai.engine,'ppo');
  assert.equal(view.data.ai.engineLabel,'PPO 模型');
  assert.equal((await req(`/api/rooms/${ok.data.code}/cancel`,{},ok.data.token)).status,200);

  // Allow non-Stage-1 deck for fallback engine
  const fb=await req('/api/ai/rooms',{deckId:fire.id,aiDeckId:ghold.id,aiEngine:'fallback'});
  assert.equal(fb.status,201);
  assert.equal(fb.data.aiEngine,'fallback');
  assert.equal((await req(`/api/rooms/${fb.data.code}/cancel`,{},fb.data.token)).status,200);
 }finally{
  server.closeAllConnections();
  await new Promise(resolve=>server.close(resolve));
  await rm(dir,{recursive:true,force:true});
 }
});

test('human KO triggering AI bench promotion sends opponent engineActionId without opponent actionContext and settles to completed',async t=>{
 const receivedPackets=[],commits=[],notifies=[];
 const mockPpo={
  model:'ppo:sync-mock',
  closeRoom(){},
  close(){},
  commit(roomId,proposalId){commits.push({roomId,proposalId});},
  rollback(){},
  notify(roomId,pkt){notifies.push({roomId,result:pkt.info?.lastActionResult});},
  async decide(roomId,packet,{onMetrics}={}){
   receivedPackets.push(structuredClone(packet));
   const d=packet.decision;
   const sel=d.kind==='choice'?{decisionId:d.id,operation:'select',ids:['o0']}:{decisionId:d.id,actionId:d.candidates[0].id};
   onMetrics?.({callId:'ppo-sync',engine:'ppo',model:'ppo:sync-mock',status:'ok',elapsedMs:1});
   return {proposalId:`p-${receivedPackets.length}`,selection:sel,automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.9,value:0.2,elapsedMs:1};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('u-ko',festival,gholdengo,{engine:'ppo'});
 const r=rooms.get(seat.code);
 // Build a deterministic play board where human active (Dipplin with Grass energy) KOs AI active (10 HP left) while both players have 6 prizes and AI has 2 bench mons.
 r.coin=0;r.phase='battle';
 const g=new Game(null,()=>0.25);
 g.newGame(0,[festival,gholdengo]);
 Object.assign(g.s,{phase:'play',turn:4,current:0,logs:[]});
 const mk=(key,id)=>({key,id});
 const dipplin=g.makeMon(mk('dipplin','h-act'));dipplin.energies=[mk('grass','h-e1')];
 const gimmighoul=g.makeMon(mk('gimmighoul','a-act'));gimmighoul.damage=60; // 70 HP - 60 = 10 HP left
 g.p(0).active=dipplin;g.p(0).bench=[g.makeMon(mk('grookey','h-b1'))];g.p(0).turns=2;g.p(0).prizes=Array.from({length:6},(_,i)=>mk('grass',`hp-${i}`));
 g.p(1).active=gimmighoul;g.p(1).bench=[g.makeMon(mk('gimmighoul','a-b1')),g.makeMon(mk('togepi','a-b2'))];g.p(1).turns=2;g.p(1).prizes=Array.from({length:6},(_,i)=>mk('metal',`ap-${i}`));
 r.game=g;
 rooms.bump(r);

 // Human attacks to KO AI active, forcing AI to promote from bench.
 rooms.action(r,0,{type:'attack',index:0,id:dipplin.id},r.revision);
 // Answer human prize selection when prompted.
 await until(()=>r.pending?.spec.owner===0||!r.busy);
 while(r.pending?.spec.owner===0){
  const wire=r.pending.wire;
  rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));
  await new Promise(resolve=>setTimeout(resolve,5));
 }
 await until(()=>!r.busy&&notifies.some(n=>n.result?.seat===0&&n.result?.type==='attack'&&n.result?.status==='completed'));

 const promoPacket=receivedPackets.find(p=>p.decision?.kind==='choice');
 assert.ok(promoPacket,'expected AI promotion choice packet');
 assert.ok(promoPacket.info.engineActionId,'human-triggered choice must include engineActionId');
 assert.equal(promoPacket.info.actionContext,undefined,'must never leak opponent actionContext');
 assert.ok(commits.length>=1,'promotion choice proposal must be committed');
 const settled=notifies.find(n=>n.result?.id===promoPacket.info.engineActionId);
 assert.ok(settled,'must notify Python when opponent action settles');
 assert.equal(settled.result.status,'completed');
});

test('stale PPO proposals roll back and fallback replacements sync the actually executed action',async t=>{
 let resolvePending;
 const rollbacks=[],commits=[],externals=[],notifies=[];
 let callNum=0;
 const mockPpo={
  model:'ppo:sync-mock2',
  closeRoom(){},
  close(){},
  commit(roomId,proposalId){commits.push(proposalId);},
  rollback(roomId,proposalId){rollbacks.push(proposalId);},
  recordExternal(roomId,packet,selection,proposalId){externals.push({decisionId:packet.decision?.id,selection,proposalId});},
  notify(roomId,pkt){notifies.push(pkt.info?.lastActionResult);},
  async decide(roomId,packet,{onMetrics}={}){
   callNum++;
   onMetrics?.({callId:`ppo-r-${callNum}`,engine:'ppo',model:'ppo:sync-mock2',status:'ok',elapsedMs:1});
   if(callNum===1){
    // Pause first decision so we can bump setup revision and force stale discard.
    return new Promise(resolve=>{
     resolvePending=()=>resolve({proposalId:'p-stale',selection:{decisionId:packet.decision.id,actionId:packet.decision.candidates[0].id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.8,value:0.1,elapsedMs:1});
    });
   }
   // Second decision returns an invalid actionId so AI falls back to rule strategy and syncs actual action.
   return {proposalId:'p-invalid',selection:{decisionId:packet.decision.id,actionId:'a999'},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.5,value:0.1,elapsedMs:1};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('u-rb',festival,gholdengo,{engine:'ppo'});
 const r=rooms.get(seat.code);
 if(r.phase==='initiative')rooms.initiative(r,r.coin,0);
 await until(()=>resolvePending);
 // Mutate AI setup revision while proposal p-stale is in flight -> triggers stale discard & rollback.
 r.setupRevisions[1]++;
 resolvePending();
 await until(()=>rollbacks.includes('p-stale'));
 assert.equal(commits.includes('p-stale'),false);
 // Next decision gets invalid actionId -> triggers fallback + recordExternal with p-invalid and actual executed actionId.
 await until(()=>externals.some(x=>x.proposalId==='p-invalid'));
 const ext=externals.find(x=>x.proposalId==='p-invalid');
 assert.ok(/^a\d+$/.test(ext.selection.actionId));
 assert.equal(commits.includes('p-invalid'),false);
 assert.ok(notifies.some(n=>n?.id===ext.decisionId&&n?.status==='completed'));
});

test('leaving an AI room rolls back an in-flight PPO proposal and keeps its episode across multiplayer',async t=>{
 const proposals=[],rolled=[],closed=[];
 const mock={
  model:'ppo:pause-test',close(){},closeRoom(id){closed.push(id);},rollback(id,p){rolled.push(p);},
  decide(room,packet){
   return new Promise(resolve=>proposals.push(()=>resolve({proposalId:'pending',selection:{decisionId:packet.decision.id,actionId:packet.decision.candidates[0].id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.8,value:0.1,elapsedMs:1})));
  },
 };
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mock,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('p',festival,gholdengo,{engine:'ppo'}),r=rooms.get(seat.code);
 if(r.phase==='initiative')rooms.initiative(r,r.coin,0);
 const e=ai.entries.get(r.code);
 await until(()=>proposals.length===1);
 const snapshot=structuredClone(r.game.s);
 ai.setSuspended(r,0,true);
 const multi=rooms.create('p');
 rooms.cancel(rooms.get(multi.code),0);
 proposals[0]();
 await until(()=>!e.running);
 assert.deepEqual(rolled,['pending']);
 assert.deepEqual(r.game.s,snapshot);
 assert.equal(e.ppoDecisionIndex,0);
 assert.equal(rooms.current('p','ai').code,r.code);
 ai.setSuspended(r,0,false);
 await until(()=>proposals.length===2);
 assert.equal(ai.entries.get(r.code),e);
 assert.deepEqual(closed,[]);
});

test('real Stage-1 PPO checkpoint plays live web room turns read-only without modifying checkpoint',async t=>{
 if(!existsSync(DEFAULT_PPO_PYTHON)||!existsSync(DEFAULT_PPO_CHECKPOINT)){
  t.skip('Local PPO runtime or trained Stage-1 checkpoint not available');
  return;
 }
 const hashOf=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
 const beforeHash=hashOf(DEFAULT_PPO_CHECKPOINT);
 const ppoClient=new PPOClient();
 const metrics=[];
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient,report:m=>metrics.push(m)});
 t.after(()=>ai.close());

 const st=await ai.health();
 assert.equal(st.engines.ppo.available,true,st.engines.ppo.message);
 assert.equal(st.engines.ppo.allowAllDecks,true,st.engines.ppo.message);
 assert.equal(st.engines.ppo.searchEnabled,true,st.engines.ppo.message);
 assert.ok(Number.isInteger(st.engines.ppo.steps)&&st.engines.ppo.steps>=0);

 const dragapult=DECKS.find(d=>d.id==='preset-dragapult');
 const eeveeBox=DECKS.find(d=>d.id==='preset-eevee-box');
 for(const [humanDeck,botDeck] of [[festival,gholdengo],[dragapult,eeveeBox]]){
  const seat=ai.create('u-live',humanDeck,botDeck,{engine:'ppo'});
  const r=rooms.get(seat.code);
  await humanReady(rooms,r);
  for(let turn=0;turn<5;turn++){
   if(r.game.s.phase==='finished')break;
   if(!r.busy&&r.game.s.current===0)rooms.action(r,0,{type:'end'},r.revision);
   await until(()=>r.game.s.phase==='finished'||r.pending?.spec.owner===0||(!r.busy&&r.game.s.current===0&&r.game.p(1).turns>turn),15000);
   while(r.pending?.spec.owner===0){
    const wire=r.pending.wire;
    rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));
    await new Promise(resolve=>setTimeout(resolve,5));
   }
   await until(()=>r.game.s.phase==='finished'||(!r.busy&&r.game.s.current===0),15000);
  }
  assert.ok(r.game.s.logs.some(l=>l.text.includes('[AI决策·PPO模型]')));
  assert.equal(r.errors[1],null);
  const inspected=await ppoClient.inspectRoom(r.code);
  if(r.game.s.phase!=='finished'){
   assert.equal(inspected.exists,true);
   assert.equal(inspected.hasPendingProposal,false,'all executed decisions must be committed');
   assert.ok(inspected.events.some(ev=>ev.status==='completed'),'settled decisions must transition to completed in Python history');
   rooms.cancel(r,0);
  }
 }

 // Also verify real Python worker settles opponent-triggered KO promotion choice from submitted -> completed.
 {
  const seat=ai.create('u-live-ko',festival,gholdengo,{engine:'ppo'});
  const r=rooms.get(seat.code);
  r.coin=0;r.phase='battle';
  const g=new Game(null,()=>0.25);
  g.newGame(0,[festival,gholdengo]);
  Object.assign(g.s,{phase:'play',turn:4,current:0,logs:[]});
  const mk=(key,id)=>({key,id});
  const dipplin=g.makeMon(mk('dipplin','lh-act'));dipplin.energies=[mk('grass','lh-e1')];
  const gimmighoul=g.makeMon(mk('gimmighoul','la-act'));gimmighoul.damage=60;
  g.p(0).active=dipplin;g.p(0).bench=[g.makeMon(mk('grookey','lh-b1'))];g.p(0).turns=2;g.p(0).prizes=Array.from({length:6},(_,i)=>mk('grass',`lhp-${i}`));
  g.p(1).active=gimmighoul;g.p(1).bench=[g.makeMon(mk('gimmighoul','la-b1')),g.makeMon(mk('togepi','la-b2'))];g.p(1).turns=2;g.p(1).prizes=Array.from({length:6},(_,i)=>mk('metal',`lap-${i}`));
  r.game=g;
  rooms.bump(r);

  rooms.action(r,0,{type:'attack',index:0,id:dipplin.id},r.revision);
  await until(()=>r.pending?.spec.owner===0||!r.busy,15000);
  while(r.pending?.spec.owner===0){
   const wire=r.pending.wire;
   rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));
   await new Promise(resolve=>setTimeout(resolve,5));
  }
  await until(()=>!r.busy,15000);
  const inspected=await ppoClient.inspectRoom(r.code);
  const promoEvents=inspected.events.filter(ev=>ev.kind==='option');
  assert.ok(promoEvents.length>=1,'expected promotion choice in Python history');
  assert.equal(promoEvents[0].status,'completed','opponent-triggered promotion choice must settle to completed');
  if(r.phase!=='cancelled'&&r.game.s.phase!=='finished')rooms.cancel(r,0);
 }

 assert.ok(metrics.length>=6,`expected >=6 PPO decisions, got ${metrics.length}`);
 assert.ok(metrics.some(m=>m.engine==='ppo'&&m.status==='ok'&&typeof m.chosenProbability==='number'&&typeof m.value==='number'));
 assert.equal(metrics.some(m=>m.status==='error'||m.status==='invalid'),false,`unexpected PPO error: ${JSON.stringify(metrics)}`);
 assert.equal(hashOf(DEFAULT_PPO_CHECKPOINT),beforeHash,'checkpoint file must remain completely untouched');
});

test('AI speed pacing, mid-battle setSpeed, setup privacy, and HTTP ai-speed route work cleanly',async t=>{
 const rooms=new Rooms();
 let fakeNow=10000;
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:{model:'ppo:mock',close(){}},now:()=>fakeNow});
 t.after(()=>ai.close());

 // Invalid speed rejected on create
 assert.throws(()=>ai.create('u-bad',festival,gholdengo,{engine:'fallback',speed:'turbo'}),/速度档位/);

 // Slow speed applies pacing delay and hides card names during setup
 const seat=ai.create('u-pace',festival,gholdengo,{engine:'fallback',speed:'slow'});
 const r=rooms.get(seat.code);
 const e=ai.entries.get(seat.code);
 assert.equal(seat.aiSpeed,'slow');
 assert.equal(r.aiStatus.speed,'slow');
 assert.equal(r.aiStatus.speedLabel,'慢速');
 assert.ok(ai.stepDelay(e)>0);

 // Switching to fast mid-battle cancels pending timer and finishes setup promptly without leaking card names
 assert.throws(()=>ai.setSpeed(r,1,'fast'),/调整速度/);
 assert.throws(()=>ai.setSpeed(r,0,'invalid'),/速度档位/);
 ai.setSpeed(r,0,'fast');
 assert.equal(r.aiStatus.speed,'fast');
 assert.equal(r.aiStatus.speedLabel,'极速');
 assert.equal(ai.stepDelay(e),0);

 await humanReady(rooms,r);
 // Setup broadcast must never leak hidden card names
 assert.ok(!/索财灵|赛富豪|裹蜜虫|啃果虫/.test(r.aiStatus.lastAction||''),`setup leaked card name: ${r.aiStatus.lastAction}`);

 // End human turn so AI executes play actions and broadcasts public action text
 if(r.game.s.current===0)rooms.action(r,0,{type:'end'},r.revision);
 await until(()=>r.game.s.phase==='finished'||(!r.busy&&r.game.s.current===0),5000);
 assert.ok(r.aiStatus.lastAction&&r.aiStatus.lastAction.length>0,'expected public lastAction after AI turn');
 rooms.cancel(r,0);
});

test('AIPlayers allows all valid decks when PPOClient reports supportsAllDecks()',t=>{
 const gardevoir=DECKS.find(d=>d.id==='preset-gardevoir');
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{
  client:dummyQwen,
  ppoClient:{model:'ppo:multi-attn',supportsAllDecks:()=>true,close(){}},
 });
 t.after(()=>ai.close());
 const seat=ai.create('u-all',charizard,gardevoir,{engine:'ppo'});
 assert.equal(seat.aiEngine,'ppo');
 assert.equal(rooms.get(seat.code).aiStatus.engine,'ppo');
 rooms.cancel(rooms.get(seat.code),0);
});

test('buildPpoPacket attaches per-option attack_choice ruleFacts matching TrainingEnv',()=>{
 const nZoroarkDeck=DECKS.find(d=>d.id==='preset-n-zoroark');
 const g=new Game(null,()=>0.25);
 g.newGame(0,[nZoroarkDeck,festival]);
 Object.assign(g.s,{phase:'play',turn:4,current:0,logs:[]});
 const mk=(key,id)=>({key,id});
 const zoro=g.makeMon(mk('nZoroark','nz-act'));
 zoro.energies=[mk('dark','d1'),mk('dark','d2')];
 const reshiram=g.makeMon(mk('nReshiram','nr-b1'));
 const target=g.makeMon(mk('dipplin','opp-act'));
 g.p(0).active=zoro;g.p(0).bench=[reshiram];g.p(0).turns=2;g.p(0).prizes=Array.from({length:6},(_,i)=>mk('dark',`p0-${i}`));
 g.p(1).active=target;g.p(1).bench=[g.makeMon(mk('grookey','opp-b1'))];g.p(1).turns=2;g.p(1).prizes=Array.from({length:6},(_,i)=>mk('grass',`p1-${i}`));
 const spec={
  owner:0,
  title:'暗夜王牌：选择自己备战N的宝可梦的招式',
  min:1,
  max:1,
  options:[
   {id:`${reshiram.id}/0`,label:'N的莱希拉姆 · 强力怒火',card:reshiram.stack[0]},
   {id:`${reshiram.id}/1`,label:'N的莱希拉姆 · 耀眼光束',card:reshiram.stack[0]},
  ],
 };
 const built=buildPpoPacket(
  {game:g,activeAction:null,lastActionResult:null},
  0,
  {episode:1,steps:1,decisionIndex:0,context:{seat:0,action:{type:'attack',index:0,id:zoro.id},selections:[],decisionIndex:0,cardId:null,cardKey:'nZoroark'}},
  {pending:{spec,ids:['w0','w1']}},
 );
 const opts=built.packet.decision.choice.options;
 assert.equal(opts.length,2);
 assert.equal(opts[0].ruleFacts?.kind,'attack_choice');
 assert.equal(opts[1].ruleFacts?.kind,'attack_choice');
 assert.equal(opts[0].ruleFacts.options[0].damage,0);
 assert.equal(opts[1].ruleFacts.options[0].damage,170);
 assert.equal(opts[1].ruleFacts.options[0].knockOut,true);
});

test('web PPO guardrail search overrides action, executes plannedChoices, syncs recordExternal, and falls back safely on errors/stale state',async t=>{
 const commits=[],rollbacks=[],externals=[],decideKinds=[],searchCalls=[];
 let mode='override_with_plan';
 let releaseStaleSearch=null;
 const mockPpo={
  model:'ppo:search-web-mock',
  supportsAllDecks:()=>true,
  status:async()=>({available:true,model:'ppo:search-web-mock',allowAllDecks:true,message:'mock ready'}),
  commit(roomId,proposalId){commits.push(proposalId);},
  rollback(roomId,proposalId){rollbacks.push(proposalId);},
  recordExternal(roomId,packet,selection,proposalId){externals.push({kind:packet.decision?.kind,selection,proposalId});},
  notify(){},
  closeRoom(){},
  close(){},
  async scoreBatch(){return {results:[],elapsedMs:0.1};},
  async valueBatch(){return {values:[],elapsedMs:0.1};},
  async decide(roomId,packet,signal,{onMetrics}={}){
   const d=packet.decision;
   decideKinds.push(d.kind);
   onMetrics?.({callId:`ppo-s-${decideKinds.length}`,engine:'ppo',model:'ppo:search-web-mock',decisionKind:d.kind,decisionId:d.id,status:'ok',chosenProbability:0.8,value:0.1,elapsedMs:1});
   if(d.kind==='action'){
    const endCand=d.candidates.find(c=>c.action.type==='end')||d.candidates[0];
    const cancelGuardIds=mode==='blocked_override'?d.candidates.filter(c=>c.action.type==='play').map(c=>c.id):[];
    return {cancelGuardIds,proposalId:`p-${decideKinds.length}`,selection:{decisionId:d.id,actionId:endCand.id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.8,value:0.1,elapsedMs:1};
   }
   return {proposalId:`p-${decideKinds.length}`,selection:{decisionId:d.id,operation:'select',ids:['o0']},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.8,value:0.1,elapsedMs:1};
  },
 };

 const searchStub=async(state,seat,client,opts)=>{
  searchCalls.push({seat,roomId:opts.roomId,strictGuardrail:opts.strictGuardrail,hasKnownDeckTop:Boolean(opts.knownDeckTop),hasSignal:Boolean(opts.signal)});
  if(mode==='override_with_plan'||mode==='blocked_override'){
   const bossCard=state.players[seat].hand.find(c=>c.key==='boss');
   if(bossCard){
    return {
     overridden:true,
     reason:'deterministic_prize_gain',
     chosenAction:{type:'play',id:bossCard.id},
     plannedChoices:[['h-b2']],
     plannedChoiceLabels:['啃果虫'],
     elapsedMs:12.5,
     stats:{simulations:18},
    };
   }
   return {overridden:false,reason:'keep_policy_top',chosenAction:{type:'end'},plannedChoices:[],elapsedMs:4.0,stats:{simulations:4}};
  }
  if(mode==='throw_error'){
   throw new Error('simulated search crash');
  }
  if(mode==='stale_during_search'){
   await new Promise(resolve=>{releaseStaleSearch=resolve;});
   if(mode==='pause_and_throw')throw Error('search timed out after leaving');
   return {overridden:false,reason:'keep_policy_top',chosenAction:{type:'end'},plannedChoices:[],elapsedMs:2.0,stats:{simulations:1}};
  }
  return {overridden:false,reason:'keep_policy_top',chosenAction:{type:'end'},plannedChoices:[],elapsedMs:1.0,stats:{simulations:1}};
 };

 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,ppoSearch:true,searchFn:searchStub,report:()=>{}});
 t.after(()=>ai.close());

 const health=await ai.health();
 assert.equal(health.engines.ppo.searchEnabled,true);

 const aiNoSearch=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,ppoSearch:false,report:()=>{}});
 t.after(()=>aiNoSearch.close());
 assert.equal((await aiNoSearch.health()).engines.ppo.searchEnabled,false);

 function setupAiTurnRoom(userId){
  const seat=ai.create(userId,festival,gholdengo,{engine:'ppo'});
  const r=rooms.get(seat.code);
  r.coin=1;r.phase='battle';
  const g=new Game(null,()=>0.25);
  g.newGame(1,[festival,gholdengo]);
  Object.assign(g.s,{phase:'play',turn:4,current:1,logs:[]});
  const mk=(key,id)=>({key,id});
  g.p(0).active=g.makeMon(mk('dipplin','h-act'));
  g.p(0).bench=[g.makeMon(mk('grookey','h-b1')),g.makeMon(mk('applinGrass','h-b2'))];
  g.p(0).turns=2;g.p(0).prizes=Array.from({length:6},(_,i)=>mk('grass',`hp-${i}`));
  g.p(1).active=g.makeMon(mk('gholdengo','a-act'));
  g.p(1).bench=[g.makeMon(mk('gimmighoul','a-b1'))];
  g.p(1).hand=[mk('boss','a-boss')];
  g.p(1).turns=2;g.p(1).prizes=Array.from({length:6},(_,i)=>mk('metal',`ap-${i}`));
  r.game=g;
  rooms.bump(r);
  return r;
 }

 // 1. Action override (end -> play:boss) + plannedChoices (['h-b2']) + recordExternal sync.
 {
  const r=setupAiTurnRoom('u-search-1');
  await until(()=>!r.busy&&r.game.s.current===0,5000);
  assert.equal(r.game.p(0).active.id,'h-b2','Boss plannedChoices must pull h-b2 into active');
  assert.equal(r.game.p(1).hand.some(c=>c.id==='a-boss'),false,'Boss card must have been played');
  assert.ok(searchCalls.length>=1&&searchCalls[0].strictGuardrail===true&&searchCalls[0].roomId===r.code&&searchCalls[0].hasKnownDeckTop&&searchCalls[0].hasSignal);
  assert.equal(decideKinds.includes('choice'),false,'plannedChoices should satisfy Boss target without calling ppoClient.decide for choice');
  assert.ok(externals.some(x=>x.kind==='action'&&x.proposalId==='p-1'),'overridden action must sync via recordExternal replacing proposal p-1');
  assert.ok(externals.some(x=>x.kind==='choice'&&x.proposalId===null),'search-planned choice must sync via recordExternal');
  assert.equal(commits.includes('p-1'),false,'overridden proposal p-1 must NOT be committed');
  assert.ok(r.game.s.logs.some(l=>l.text.includes('战术护栏搜索修正（更优拿奖路线）')));
  assert.ok(r.game.s.logs.some(l=>l.text.includes('战术护栏搜索计划目标')));
  rooms.cancel(r,0);
 }

 // The search must not reopen a transaction skipped after repeated rollbacks.
 {
  mode='blocked_override';
  const prevExternals=externals.length;
  const r=setupAiTurnRoom('u-search-cancelled');
  await until(()=>!r.busy&&r.game.s.current===0,5000);
  assert.equal(r.game.p(0).active.id,'h-act');
  assert.ok(r.game.p(1).hand.some(c=>c.id==='a-boss'));
  assert.equal(externals.length,prevExternals);
  rooms.cancel(r,0);
 }

 // 2. Search throws an error -> seamlessly falls back to raw PPO decision (commits proposal, no crash/cooldown).
 {
  mode='throw_error';
  const prevCommits=commits.length;
  const r=setupAiTurnRoom('u-search-2');
  await until(()=>!r.busy&&r.game.s.current===0,5000);
  assert.ok(commits.length>prevCommits,'raw PPO decision must still commit cleanly after search error');
  assert.equal(r.errors[1],null);
  assert.equal(r.game.p(1).hand.some(c=>c.id==='a-boss'),true,'raw PPO chose end without playing Boss');
  rooms.cancel(r,0);
 }

 // 3. Room revision changes while search is in flight -> discards & rolls back proposal cleanly.
 {
  mode='stale_during_search';
  const prevRollbacks=rollbacks.length;
  const r=setupAiTurnRoom('u-search-3');
  await until(()=>releaseStaleSearch!==null,5000);
  r.revision++;
  mode='noop';
  releaseStaleSearch();
  await until(()=>rollbacks.length>prevRollbacks,5000);
  assert.ok(rollbacks.length>prevRollbacks,'stale state during search must roll back proposal');
  rooms.cancel(r,0);
 }
 // A search timeout after leaving must not trigger a raw action in a suspended room.
 {
  releaseStaleSearch=null;mode='stale_during_search';
  const r=setupAiTurnRoom('u-search-paused');
  await until(()=>releaseStaleSearch!==null);
  const before=structuredClone(r.game.s),prevRollbacks=rollbacks.length,prevCommits=commits.length;
  ai.setSuspended(r,0,true);
  mode='pause_and_throw';
  releaseStaleSearch();
  await until(()=>!ai.entries.get(r.code).running);
  assert.equal(rollbacks.length,prevRollbacks+1);
  assert.equal(commits.length,prevCommits);
  assert.deepEqual(r.game.s,before);
  rooms.cancel(r,0);
 }
});

test('web PPO promotion search overrides suicidal Festival Lead 2nd-attack promotion and syncs recordExternal',async t=>{
 const froslass=DECKS.find(d=>d.id==='preset-froslass');
 const externals=[],commits=[];
 const mockPpo={
  model:'ppo:promo-search-mock',
  supportsAllDecks:()=>true,
  commit(roomId,proposalId){commits.push(proposalId);},
  rollback(){},
  recordExternal(roomId,packet,selection,proposalId){externals.push({kind:packet.decision?.kind,selection,proposalId});},
  notify(){},
  closeRoom(){},
  close(){},
  async scoreBatch(){return {results:[],elapsedMs:0.1};},
  async valueBatch(packets){return {values:packets.map(()=>-0.4),elapsedMs:0.1};},
  async decide(roomId,packet,signal,{onMetrics}={}){
   const d=packet.decision;
   onMetrics?.({callId:'ppo-promo-1',engine:'ppo',model:'ppo:promo-search-mock',decisionKind:d.kind,decisionId:d.id,status:'ok',chosenProbability:0.95,value:-0.4,elapsedMs:1});
   if(d.kind==='choice'){
    // Deliberately pick Snorunt (60 HP -> dies immediately to Dipplin's 2nd Friend Ring!).
    const snoruntOpt=d.choice.options.find(o=>o.mon?.stack?.at(-1)?.key==='snorunt')||d.choice.options[0];
    return {proposalId:'p-promo',selection:{decisionId:d.id,operation:'select',ids:[snoruntOpt.id]},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.95,value:-0.4,elapsedMs:1};
   }
   return {proposalId:'p-act',selection:{decisionId:d.id,actionId:d.candidates[0].id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.9,value:-0.4,elapsedMs:1};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,ppoSearch:true,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('u-promo-fest',festival,froslass,{engine:'ppo'});
 const r=rooms.get(seat.code);
 r.coin=0;r.phase='battle';
 const g=new Game(null,()=>0.25);
 g.newGame(0,[festival,froslass]);
 Object.assign(g.s,{phase:'play',turn:4,current:0,logs:[],stadium:{card:{id:'h-grounds',key:'grounds'},owner:0,usedTurn:-1}});
 const mk=(key,id)=>({key,id});
 const dipplin=g.makeMon(mk('dipplin','h-dip'));dipplin.energies=[mk('grass','h-e1')];
 g.p(0).active=dipplin;
 g.p(0).bench=[
  g.makeMon(mk('thwackey','h-b1')),g.makeMon(mk('goldeen','h-b2')),
  g.makeMon(mk('psyduck','h-b3')),g.makeMon(mk('applinGrass','h-b4')),
  g.makeMon(mk('grookey','h-b5')),
 ];
 g.p(0).turns=2;g.p(0).prizes=Array.from({length:6},(_,i)=>mk('grass',`hp-${i}`));
 const morgrem=g.makeMon(mk('marnieMorgrem','a-morg'));
 g.p(1).active=morgrem;
 g.p(1).bench=[
  g.makeMon(mk('snorunt','a-snorunt')),
  g.makeMon(mk('marnieImpidimp','a-imp')),
  g.makeMon(mk('munkidoriCSV8','a-munki')),
 ];
 g.p(1).turns=2;g.p(1).prizes=Array.from({length:6},(_,i)=>mk('dark',`ap-${i}`));
 r.game=g;
 rooms.bump(r);

 // Human attacks with Dipplin's Friend Ring -> KOs Morgrem, triggers Festival Lead 2nd attack!
 rooms.action(r,0,{type:'attack',index:0,id:dipplin.id},r.revision);
 await until(()=>r.pending?.spec.owner===0||!r.busy);
 while(r.pending?.spec.owner===0){
  const wire=r.pending.wire;
  rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));
  await new Promise(resolve=>setTimeout(resolve,5));
 }
 await until(()=>!r.busy,5000);
 assert.equal(r.game.p(1).active.id,'a-munki','Promotion search must override Snorunt -> Munkidori (110 HP survives 2nd Friend Ring)');
 assert.equal(r.game.p(0).flags.combo,true,'Festival Lead 2nd attack must be active');
 assert.ok(externals.some(x=>x.kind==='choice'&&x.proposalId==='p-promo'),'Overridden promotion choice must sync via recordExternal');
 assert.equal(commits.includes('p-promo'),false,'Overridden promotion proposal must NOT be committed');
 assert.ok(r.game.s.logs.some(l=>l.text.includes('补位抗连击防即死')));
 rooms.cancel(r,0);
});

test('PPO hidden prize fallback and Snorunt iceshard do not crash when opponent active is null after KO',async t=>{
 const froslass=DECKS.find(d=>d.id==='preset-froslass');
 const g=new Game(null,()=>0.25);
 g.newGame(0,[gholdengo,froslass]);
 Object.assign(g.s,{phase:'play',turn:10,current:1,logs:[]});
 const mk=(key,id)=>({key,id});
 g.p(0).active=null;
 g.p(0).bench=[g.makeMon(mk('gimmighoul','p0-gm'))];
 g.p(0).prizes=Array.from({length:6},(_,i)=>mk('metal',`p0-pr-${i}`));
 const grim=g.makeMon(mk('marnieGrimmsnarl','p1-grim'));
 grim.energies=[mk('dark','p1-d1'),mk('dark','p1-d2')];
 g.p(1).active=grim;
 g.p(1).bench=[g.makeMon(mk('snorunt','p1-snorunt')),g.makeMon(mk('munkidoriCSV8','p1-munki'))];
 g.p(1).prizes=Array.from({length:6},(_,i)=>mk('dark',`p1-pr-${i}`));

 // 1) buildPpoPacket must mask hidden prize cards inside choiceSpec too.
 const rawHiddenSpec={owner:1,title:'AI · 雪妖女：拿取1张奖赏卡',min:1,max:1,hidden:true,options:g.p(1).prizes.map(c=>({id:c.id,card:c}))};
 const built=buildPpoPacket({game:g,activeAction:null,lastActionResult:null},1,{episode:1,steps:1,decisionIndex:1,context:null,lastResult:null},{
  pending:{spec:rawHiddenSpec,ids:rawHiddenSpec.options.map((_,i)=>`w${i}`)},
 });
 assert.ok(built.choiceSpec.options.every(o=>o.card?.hidden===true&&!o.card?.key),'choiceSpec must mask hidden prize card identities');
 assert.deepEqual(fallbackAnswer(g,1,built.choiceSpec,null),['o0']);

 // 2) Non-hidden energy choice while opp.active is null and Snorunt (iceshard) is on board must not crash.
 const visibleEnergySpec={owner:1,title:'选择1张能量卡',min:1,max:1,options:[{id:'o0',card:mk('dark','e-vis')}]};
 assert.deepEqual(safeFallbackAnswer(g,1,visibleEnergySpec,null),['o0']);

 // 3) End-to-end AIPlayers: Grimmsnarl KO -> hidden prize pick with PPO error fallback must succeed without pausing in error state.
 const dummyQwen={model:'qwen-unused',decide:async()=>{throw Error('qwen should not be called');}};
 const mockPpo={
  model:'ppo:mock-ko-fallback',
  supportsAllDecks:()=>true,
  status:async()=>({available:true,model:'ppo:mock-ko-fallback',allowAllDecks:true}),
  closeRoom(){},commit(){},rollback(){},notify(){},recordExternal(){},
  async decide(_roomId,packet){
   const d=packet.decision;
   if(d.kind==='choice'&&d.choice.options.some(o=>o.card?.hidden)){
    throw Error('simulated worker error on hidden prize');
   }
   if(d.kind==='choice'){
    return {proposalId:'p-c',selection:{decisionId:d.id,operation:'select',ids:[d.choice.options[0].id]},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.9,value:0.2,elapsedMs:1};
   }
   const atk=d.candidates.find(c=>c.action.type==='attack');
   return {proposalId:'p-a',selection:{decisionId:d.id,actionId:atk.id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.95,value:0.3,elapsedMs:1};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,ppoSearch:false,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('u-ko-prize',gholdengo,froslass,{engine:'ppo'});
 const r=rooms.get(seat.code);
 r.coin=0;r.phase='battle';
 const g2=new Game(null,()=>0.25);
 g2.newGame(0,[gholdengo,froslass]);
 Object.assign(g2.s,{phase:'play',turn:10,current:1,logs:[]});
 g2.p(0).turns=5;g2.p(1).turns=5;
 g2.p(0).active=g2.makeMon(mk('munkidoriM2c','h-munki'));
 g2.p(0).bench=[g2.makeMon(mk('gimmighoul','h-gm'))];
 g2.p(0).prizes=Array.from({length:6},(_,i)=>mk('metal',`hp-${i}`));
 const grim2=g2.makeMon(mk('marnieGrimmsnarl','a-grim'));
 grim2.energies=[mk('dark','ad1'),mk('dark','ad2')];
 g2.p(1).active=grim2;
 g2.p(1).bench=[g2.makeMon(mk('snorunt','a-snorunt')),g2.makeMon(mk('munkidoriCSV8','a-munki'))];
 g2.p(1).hand=[];
 g2.p(1).prizes=Array.from({length:6},(_,i)=>mk('dark',`ap-${i}`));
 r.game=g2;
 rooms.bump(r);

 await until(()=>r.pending?.spec.owner===0||r.aiStatus?.state==='error',5000);
 assert.notEqual(r.aiStatus?.state,'error','AI must not crash into error state during hidden prize fallback');
 assert.equal(g2.p(1).prizes.length,5,'AI must successfully take 1 prize card');
 assert.equal(r.pending?.spec.owner,0,'Match must advance cleanly to human active promotion');
 rooms.cancel(r,0);
});

test('setup active-lead guardrail prevents leading Bloodmoon Ursaluna ex when a starter Basic is in hand and syncs via recordExternal',async t=>{
 const nZoro=DECKS.find(d=>d.id==='preset-n-zoroark');
 const dragapult=DECKS.find(d=>d.id==='preset-selfdestruct-dragapult');
 const mk=(key,id)=>({key,id});

 // 1) Unit checks: overrides Bloodmoon -> nZorua; leaves normal starters alone; leaves sole Bloodmoon alone.
 const gUnit=new Game(null,()=>0.25);
 gUnit.newGame(0,[dragapult,nZoro]);
 gUnit.p(1).active=null;
 gUnit.p(1).bench=[];
 gUnit.p(1).hand=[mk('bloodmoon','u-bm'),mk('nZorua','u-zr'),mk('nDarumaka','u-dm'),mk('dark','u-d1')];
 const cands=[
  {id:'a0',action:{type:'play',id:'u-bm'}},
  {id:'a1',action:{type:'play',id:'u-zr'}},
  {id:'a2',action:{type:'play',id:'u-dm'}},
 ];
 const resBad=guardSetupActiveLead(gUnit,1,cands,{type:'play',id:'u-bm'});
 assert.equal(resBad.overridden,true);
 assert.equal(resBad.reason,'setup_avoid_trapped_lead');
 assert.equal(resBad.chosenAction.id,'u-zr');
 const resNormal=guardSetupActiveLead(gUnit,1,cands,{type:'play',id:'u-dm'});
 assert.equal(resNormal.overridden,false,'Must not interfere when PPO picks a normal starter');
 gUnit.p(1).hand=[mk('bloodmoon','u-bm'),mk('dark','u-d1')];
 const resSole=guardSetupActiveLead(gUnit,1,[{id:'a0',action:{type:'play',id:'u-bm'}}],{type:'play',id:'u-bm'});
 assert.equal(resSole.overridden,false,'Must not override when Bloodmoon is the sole Basic');

 // 2) End-to-end AIPlayers setup flow: PPO proposes Bloodmoon -> guardrail places nZorua in Active and syncs via recordExternal.
 const commits=[],externals=[];
 const mockPpo={
  model:'ppo:mock-setup-guard',
  supportsAllDecks:()=>true,
  status:async()=>({available:true,model:'ppo:mock-setup-guard',allowAllDecks:true}),
  closeRoom(){},rollback(){},notify(){},
  commit(_r,id){commits.push(id);},
  recordExternal(_r,_pkt,sel,pid){externals.push({sel,pid});},
  async decide(_roomId,packet){
   const d=packet.decision;
   const bm=d.candidates.find(c=>c.action.type==='play'&&c.features?.cardKey==='bloodmoon');
   if(bm&&!packet.observation.state.players[1].active){
    return {proposalId:'p-bm-lead',selection:{decisionId:d.id,actionId:bm.id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.93,value:0.05,elapsedMs:1};
   }
   const ready=d.candidates.find(c=>c.action.type==='ready')||d.candidates[0];
   return {proposalId:'p-ready',selection:{decisionId:d.id,actionId:ready.id},automatic:false,loopStop:false,modelSteps:1,chosenProbability:1,value:0.05,elapsedMs:1};
  },
 };
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:mockPpo,ppoSearch:true,report:()=>{}});
 t.after(()=>ai.close());
 const seat=ai.create('u-setup-guard',dragapult,nZoro,{engine:'ppo'});
 const r=rooms.get(seat.code);
 r.coin=0;r.phase='battle';
 const g2=new Game(null,()=>0.25);
 g2.newGame(0,[dragapult,nZoro]);
 g2.p(1).active=null;g2.p(1).bench=[];
 g2.p(1).hand=[mk('bloodmoon','a-bm'),mk('nZorua','a-zr'),mk('dark','a-d1'),mk('lillie','a-l1')];
 r.game=g2;
 rooms.bump(r);

 await until(()=>g2.s.setupDone[1]||r.aiStatus?.state==='error',5000);
 assert.equal(g2.p(1).active?.stack.at(-1).key,'nZorua','Setup guardrail must lead nZorua instead of Bloodmoon Ursaluna ex');
 assert.equal(commits.includes('p-bm-lead'),false,'Overridden setup proposal must NOT be committed');
 assert.ok(externals.some(x=>x.pid==='p-bm-lead'),'Overridden setup action must sync via recordExternal');
 assert.ok(g2.s.logs.some(l=>l.text.includes('起手避开高撤退卡死前排')));
 rooms.cancel(r,0);
});

test('trapped-active discard guardrail protects Turo during Secret Box discard cost and searchWithinTurn escapes trapped Bloodmoon',async t=>{
 const nZoro=DECKS.find(d=>d.id==='preset-n-zoroark');
 const dragapult=DECKS.find(d=>d.id==='preset-selfdestruct-dragapult');
 const mk=(key,id)=>({key,id});

 // 1) Unit check: Bloodmoon at 0 energy (0 opp prizes) is trapped; at 4 opp prizes it is ready (1 energy) -> not trapped.
 const g=new Game(null,()=>0.25);
 g.newGame(0,[dragapult,nZoro]);
 Object.assign(g.s,{phase:'play',turn:3,current:1});
 g.p(0).active=g.makeMon(mk('dreepyM2b','h-dr'));
 g.p(0).prizes=Array.from({length:6},(_,i)=>mk('psychic',`hp-${i}`));
 g.p(1).active=g.makeMon(mk('bloodmoon','a-bm'));
 g.p(1).bench=[g.makeMon(mk('nZoroark','a-zr')),g.makeMon(mk('nReshiram','a-rs'))];
 g.p(1).bench[0].energies=[mk('dark','d1'),mk('dark','d2')];
 g.p(1).hand=[mk('turo','c-turo'),mk('ultra','c-ultra'),mk('poffin','c-poffin'),mk('defiance','c-def'),mk('nCastle','c-castle')];
 assert.equal(isTrappedActive(g,1),true,'0-energy Bloodmoon at 0 opp prizes must be detected as trapped');

 const discardSpec={
  owner:1,
  title:'秘密箱：选择必须弃掉的3张手牌',
  min:3,
  max:3,
  hidden:false,
  options:g.p(1).hand.map(c=>({id:c.id,card:c})),
 };
 // PPO proposes discarding [c-turo (o0), c-ultra (o1), c-castle (o4)] -> guardrail must protect c-turo (o0)!
 const dGuard=guardTrappedDiscardChoice(g,1,discardSpec,discardSpec.options,['o0','o1','o4']);
 assert.equal(dGuard.overridden,true);
 assert.equal(dGuard.reason,'trapped_active_protect_escape');
 assert.equal(dGuard.chosenIds.includes('o0'),false,'Professor Turo must be protected from Secret Box discard when Bloodmoon is trapped');
 assert.equal(dGuard.chosenIds.length,3);

 // When opponent has already taken 4 prizes (2 left), Bloodmoon costs only C (1 energy) -> not trapped.
 g.p(0).prizes=g.p(0).prizes.slice(0,2);
 assert.equal(isTrappedActive(g,1),false,'Bloodmoon at 4 opponent prizes (cost C) must NOT be marked trapped');

 // 2) searchWithinTurn Step 4d: Bloodmoon trapped in Active, N's Zoroark ex (2 Dark) + N's Reshiram on bench,
 //    Turo in hand; mock PPO prefers `end` (98%) -> searchWithinTurn must override to play Turo and attack!
 const gEsc=new Game(null,()=>0.25);
 gEsc.newGame(0,[dragapult,nZoro]);
 Object.assign(gEsc.s,{phase:'play',turn:5,current:1});
 gEsc.p(0).turns=2;gEsc.p(1).turns=3;
 gEsc.p(0).active=gEsc.makeMon(mk('dragapult','h-dp'));
 gEsc.p(0).bench=[gEsc.makeMon(mk('drakloakM2b','h-dk'))];
 gEsc.p(0).prizes=Array.from({length:6},(_,i)=>mk('psychic',`hp-${i}`));
 gEsc.p(1).active=gEsc.makeMon(mk('bloodmoon','a-bm'));
 const zoro=gEsc.makeMon(mk('nZoroark','a-zr'));
 zoro.energies=[mk('dark','d1'),mk('dark','d2')];
 gEsc.p(1).bench=[zoro,gEsc.makeMon(mk('nReshiram','a-rs'))];
 gEsc.p(1).hand=[mk('turo','c-turo')];
 gEsc.p(1).prizes=Array.from({length:6},(_,i)=>mk('dark',`ap-${i}`));

 const mockSearchPpo={
  async scoreBatch(packets){
   return {
    results:packets.map(pkt=>{
     const d=pkt.decision;
     if(d.kind==='action'){
      const endC=d.candidates.find(c=>c.action.type==='end');
      const atkC=d.candidates.find(c=>c.action.type==='attack');
      return {
       value:-0.2,
       candidates:d.candidates.map(c=>({
        ...c,
        kind:'action',
        probability:atkC?(c.id===atkC.id?0.9:0.1/(Math.max(1,d.candidates.length-1))):(endC&&c.id===endC.id?0.98:0.02/Math.max(1,d.candidates.length-1)),
       })),
      };
     }
     return {
      value:-0.2,
      candidates:(d.choice?.options||[]).map((o,idx)=>({id:o.id,kind:'choice',probability:idx===0?0.9:0.1})),
     };
    }),
   };
  },
  async valueBatch(packets){
   return {values:packets.map(()=>-0.2)};
  },
 };

 const searchRes=await searchWithinTurn(gEsc.s,1,mockSearchPpo,{strictGuardrail:true});
 assert.equal(searchRes.overridden,true,'Trapped-active guardrail must override passive end turn');
 assert.equal(searchRes.chosenAction.type,'play');
 assert.equal(searchRes.chosenAction.id,'c-turo','Must play Professor Turo to free trapped Bloodmoon Ursaluna ex');
 assert.equal(searchRes.reason,'trapped_active_escape');
});

test('real Stage 7 PPO default checkpoint supports all 239 expanded cards and plays live turns',async t=>{
 if(!existsSync(DEFAULT_PPO_PYTHON)||!existsSync(DEFAULT_PPO_CHECKPOINT)){
  t.skip('Local PPO venv or default Stage 7 checkpoint not installed');
  return;
 }
 const ppo=new PPOClient({checkpoint:DEFAULT_PPO_CHECKPOINT,python:DEFAULT_PPO_PYTHON,deterministic:true});
 const rooms=new Rooms();
 const ai=new AIPlayers(rooms,{client:dummyQwen,ppoClient:ppo,report:()=>{}});
 t.after(()=>{ai.close();ppo.close();});
 const st=await ppo.status({refresh:true});
 assert.equal(st.available,true,st.message);
 assert.equal(st.allowAllDecks,true);
 assert.equal(st.supportsExpandedCards,true);
 assert.equal(st.cardVocabulary,239);
 const stage7Deck=JSON.parse(readFileSync(path.resolve('training/configs/stage7-decks-phase3.json'),'utf8'))[0];
 const customDeck={id:stage7Deck.id,name:stage7Deck.name,list:stage7Deck.list};
 const seat=ai.create('u-s7',customDeck,customDeck,{engine:'ppo'});
 const r=rooms.get(seat.code);
 await humanReady(rooms,r);
 rooms.action(r,0,{type:'end'},r.revision);
 await until(()=>r.game.s.phase==='finished'||r.pending?.spec.owner===0||(!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=1),15000);
 assert.ok(r.game.p(1).turns>=1||r.game.s.phase==='finished');
 assert.ok(r.game.s.logs.some(l=>l.text.includes('[AI决策·PPO模型]')));
});

test('ppo-search engine bypasses rule guardrails and runs real Stage 9 closed-decklist search live',async t=>{
 // 1. Mock test: verify ppo-search opens room with ownDeckList, passes search:true, and NEVER calls legacy rule guardrail searchFn
 let openedArgs=null,legacyGuardrailCalled=0,decideSearchFlags=[];
 const mockPpo={
  model:'ppo:mock-s9',
  supportsAllDecks:()=>true,
  supportsExpandedCards:()=>true,
  status:async()=>({available:true,model:'ppo:mock-s9',checkpointName:'mock.pt',allowAllDecks:true,supportsExpandedCards:true,stage9SearchAvailable:true,stage9ValueNetLoaded:false}),
  async openRoom(roomId,opts){openedArgs={roomId,...opts};},
  closeRoom(){},
  notify(){},
  commit(){},
  rollback(){},
  recordExternal(){},
  close(){},
  async decide(roomId,packet,signal,{onMetrics,search}={}){
   decideSearchFlags.push(Boolean(search));
   const d=packet.decision;
   const selection=d.kind==='action'
    ?{decisionId:d.id,actionId:d.candidates[0].id}
    :{decisionId:d.id,operation:'select',ids:d.choice.options.slice(0,d.choice.min).map(o=>o.id)};
   const s9={searched:packet.observation.state.phase==='play',flippedTop1:false,simSteps:12,valueNet:false};
   onMetrics?.({callId:'s9-1',engine:'ppo-search',model:'ppo:mock-s9',status:'ok',elapsedMs:10,stage9Search:s9});
   return {proposalId:'p1',selection,automatic:false,loopStop:false,modelSteps:1,chosenProbability:0.6,value:0.15,stage9Search:s9};
  },
 };
 const rooms1=new Rooms();
 const ai1=new AIPlayers(rooms1,{
  client:dummyQwen,
  ppoClient:mockPpo,
  ppoSearch:true,
  searchFn:async()=>{legacyGuardrailCalled++;return null;},
  promotionSearchFn:async()=>{legacyGuardrailCalled++;return null;},
  report:()=>{},
 });
 t.after(()=>ai1.close());
 const h=await ai1.health();
 assert.equal(h.engines['ppo-search'].available,true);
 assert.equal(h.engines['ppo-search'].stage9Search,true);
 assert.ok(h.engines['ppo-search'].message.includes('PPO + 暗表搜索'));

 const seat1=ai1.create('u-s9m',festival,gholdengo,{engine:'ppo-search'});
 const r1=rooms1.get(seat1.code);
 await humanReady(rooms1,r1);
 rooms1.action(r1,0,{type:'end'},r1.revision);
 await until(()=>r1.game.s.phase==='finished'||(!r1.busy&&r1.game.s.current===0&&r1.game.p(1).turns>=1),10000);
 assert.equal(openedArgs?.search,true);
 assert.equal(openedArgs?.seat,1);
 assert.ok(openedArgs?.ownDeckList&&typeof openedArgs.ownDeckList==='object');
 assert.ok(decideSearchFlags.length>0&&decideSearchFlags.every(Boolean));
 assert.equal(legacyGuardrailCalled,0,'ppo-search must never invoke legacy rule-based tactical guardrail');
 assert.ok(r1.game.s.logs.some(l=>l.text.includes('[AI决策·PPO暗表搜索]')));

 // 2. Real Python worker + SearchEnv live play check (when local runtime & checkpoint exist)
 if(!existsSync(DEFAULT_PPO_PYTHON)||!existsSync(DEFAULT_PPO_CHECKPOINT)){
  return;
 }
 const ppo=new PPOClient({checkpoint:DEFAULT_PPO_CHECKPOINT,python:DEFAULT_PPO_PYTHON,deterministic:true});
 const rooms2=new Rooms();
 const metrics=[];
 const ai2=new AIPlayers(rooms2,{client:dummyQwen,ppoClient:ppo,report:m=>metrics.push(m)});
 t.after(()=>{ai2.close();ppo.close();});
 const st=await ai2.health({refresh:true});
 assert.equal(st.engines['ppo-search'].available,true,st.engines['ppo-search'].message);
 const joltik=DECKS.find(d=>d.id==='preset-joltik');
 const seat2=ai2.create('u-s9live',festival,joltik,{engine:'ppo-search'});
 const r2=rooms2.get(seat2.code);
 await humanReady(rooms2,r2);
 rooms2.action(r2,0,{type:'end'},r2.revision);
 await until(()=>r2.game.s.phase==='finished'||r2.pending?.spec.owner===0||(!r2.busy&&r2.game.s.current===0&&r2.game.p(1).turns>=1),30000);
 assert.equal(r2.errors[1],null);
 assert.ok(r2.game.p(1).turns>=1||r2.game.s.phase==='finished');
 assert.ok(metrics.some(m=>m.engine==='ppo-search'&&m.stage9Search&&!m.stage9Search.error),'Real Stage 9 search metrics must be recorded without error');
 assert.equal(metrics.some(m=>m.stage9Search?.error),false,'Real Stage 9 search must not silently fail');
});
