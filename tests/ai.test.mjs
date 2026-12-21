import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,energyPaymentValid} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {OllamaClient} from '../server/ai-client.mjs';
import {observation,legalActions,rankActions,validAnswer,fallbackAnswer} from '../server/ai-policy.mjs';

let sequence=0;const card=key=>({key,id:`ai-test-${sequence++}`});
const simple={id:'simple',name:'基础练习',list:{charmander:4,fire:56}};
async function until(fn,ms=4000){const deadline=Date.now()+ms;while(!fn()){if(Date.now()>deadline)throw Error('AI did not make progress');await new Promise(r=>setTimeout(r,2));}}
function battle(){const g=new Game(null,()=>.25);g.newGame(0,[simple,simple]);Object.assign(g.s,{phase:'play',turn:5,current:1,logs:[]});for(const p of g.s.players){p.active=g.makeMon(card('charmander'));p.bench=[];p.hand=[];p.deck=[card('fire'),card('fire'),card('grass')];p.discard=[];p.flags={};p.turns=3;p.prizes=Array.from({length:6},()=>card('fire'));}return g;}
const unavailable={model:'test-model',status:async()=>({available:false}),decide:async()=>{throw Error('offline');}};
function pair(t,client=unavailable,deck=simple){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client}),seat=ai.create('human',simple,deck),r=rooms.get(seat.code);t.after(()=>ai.close());return {rooms,ai,seat,r};}
async function humanReady(rooms,r){
 if(r.phase==='initiative')rooms.initiative(r,r.coin,0);await until(()=>r.game);
 const basic=r.game.p(0).hand.find(c=>def(c).kind==='pokemon'&&def(c).stage===0);rooms.action(r,0,{type:'play',id:basic.id},r.setupRevisions[0]);rooms.action(r,0,{type:'ready'},r.setupRevisions[0]);
 await until(()=>r.game.s.phase==='play'||r.pending?.spec.owner===0);
 for(let i=0;r.pending?.spec.owner===0&&i<50;i++){const wire=r.pending.wire;rooms.answer(r,0,wire.id,fallbackAnswer(r.game,0,wire));await new Promise(r=>setImmediate(r));}
 await until(()=>!r.busy&&r.game.s.phase==='play');
}

test('model adapter sends constrained JSON to only the configured backend and validates HTTP responses',async()=>{
 let request;const client=new OllamaClient({fetchImpl:async(url,options)=>{request={url:String(url),options,body:JSON.parse(options.body)};return new Response(JSON.stringify({done:true,done_reason:'stop',message:{content:'{"actionId":"a1"}'}}));}});
 const schema={type:'object',properties:{actionId:{type:'string',enum:['a1']}}};assert.deepEqual(await client.decide({candidates:[{id:'a1'}]},schema),{actionId:'a1'});assert.equal(request.url,'http://127.0.0.1:11434/api/chat');assert.equal(request.body.stream,false);assert.deepEqual(request.body.format,schema);assert.equal(client.active,0);assert.equal(request.body.model,'qwen3:4b-instruct-2507-q4_K_M');
 for(const payload of ['bad-json',JSON.stringify({done_reason:'length',message:{content:'{}'}}),JSON.stringify({message:{content:'bad-json'}})]){const c=new OllamaClient({fetchImpl:async()=>new Response(payload)});await assert.rejects(c.decide({},schema));assert.equal(c.active,0);}
 assert.throws(()=>new OllamaClient({baseUrl:'file:///tmp/ollama'}));assert.throws(()=>new OllamaClient({timeout:0}));
});

test('model timeout aborts a request and releases the concurrency slot; cancellation and busy requests are bounded',async()=>{
 const client=new OllamaClient({timeout:50,fetchImpl:async(url,{signal})=>new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(Error('aborted')),{once:true}))});
 const pending=client.decide({},{});await assert.rejects(client.decide({},{}),/繁忙/);await assert.rejects(pending,/超时/);assert.equal(client.active,0);
 const controller=new AbortController(),next=client.decide({},{},controller.signal);controller.abort();await assert.rejects(next,/aborted/);assert.equal(client.active,0);
});

test('model health distinguishes a missing model and unavailable service without exposing backend addresses',async()=>{
 for(const [models,available]of [[[{name:'qwen3:4b-instruct-2507-q4_K_M'}],true],[[],false]]){const client=new OllamaClient({fetchImpl:async()=>Response.json({models})});const status=await client.status();assert.equal(status.available,available);assert.ok(!JSON.stringify(status).includes('127.0.0.1'));}
 assert.equal((await new OllamaClient({fetchImpl:async()=>{throw Error('offline');}}).status()).available,false);
});

test('AI observation never contains opponent hand, deck order, prizes, room tokens or hidden setup cards',()=>{
 const g=battle(),r={game:g,tokens:['secret-human-token','secret-ai-token']};g.p(0).hand=[card('colressTenacity')];g.p(0).deck=[card('nZoroark')];g.p(0).prizes=[card('neoUpper')];g.p(1).prizes=[card('luminous')];
 const wire={title:'隐藏选择',min:1,max:1,options:[{id:'opaque',card:{hidden:true}}],hidden:true};let text=JSON.stringify(observation(r,1,wire));for(const value of ['colressTenacity','nZoroark','neoUpper','luminous','secret-human-token','secret-ai-token',g.p(0).hand[0].id,g.p(0).deck[0].id,g.p(1).prizes[0].id])assert.ok(!text.includes(value),value);
 g.s.phase='setup';g.p(0).active=g.makeMon(card('pecharunt'));g.p(0).bench=[g.makeMon(card('ironBundle'))];text=JSON.stringify(observation(r,1));assert.ok(!text.includes('pecharunt'));assert.ok(!text.includes('ironBundle'));assert.equal(observation(r,1).players[0].active,null);
});

test('legal actions respect phase and resource limits while leaving legal surrender and setup rearrangement to the model',()=>{
 const g=battle(),r={game:g,phase:'battle',busy:false};g.p(1).hand=[card('fire'),card('research')];g.p(1).flags={energy:true,supporter:true};let actions=legalActions(r,1);assert.ok(actions.some(a=>a.type==='end'));assert.ok(!actions.some(a=>a.type==='play'));assert.deepEqual(legalActions(r,0),[]);
 g.s.phase='setup';g.s.setupDone=[false,false];g.p(1).active=null;g.p(1).hand=[card('fire'),card('charmander')];actions=legalActions(r,1);assert.deepEqual(actions,[{type:'play',id:g.p(1).hand[1].id},{type:'concede'}]);
 assert.ok(!actions.some(a=>['setupReturn','end'].includes(a.type)));g.p(1).active=g.makeMon(g.p(1).hand[1]);assert.ok(legalActions(r,1).some(a=>a.type==='setupReturn'));g.s.setupDone[1]=true;assert.deepEqual(legalActions(r,1),[{type:'concede'}]);
});

test('fallback selections honor multi-unit Energy payments, exact counts, hidden cards and optional empty selections',()=>{
 const g=battle();for(const units of [[3,1,1],[2,2,1],[1,1,1],[3,3]])for(const cost of [1,2,3]){
  const spec={title:'撤退费用',options:units.map((energyUnits,i)=>({id:String(i),energyUnits})),min:1,max:3,energyCost:cost},ids=fallbackAnswer(g,1,spec);assert.ok(validAnswer(spec,ids));assert.ok(energyPaymentValid(spec.options,ids,cost));
 }
 const exact={title:'弃掉2张卡牌',options:[card('grass'),card('charizard'),card('fire')].map(c=>({id:c.id,card:c})),min:2,max:2};assert.equal(fallbackAnswer(g,1,exact).length,2);assert.equal(validAnswer(exact,[exact.options[0].id,exact.options[0].id]),false);assert.equal(validAnswer(exact,['forged','also-forged']),false);
 assert.deepEqual(fallbackAnswer(g,1,{title:'没有目标',options:[],min:0,max:0}),[]);
 assert.equal(fallbackAnswer(g,1,{title:'拿奖赏',options:[{id:'opaque',card:{hidden:true}}],min:1,max:1})[0],'opaque');
});

test('offline AI prepares concurrently and retries the model in a new turn before completing fallback play',async t=>{
 let calls=0;const {rooms,r,ai}=pair(t,{...unavailable,decide:async()=>{calls++;throw Error('offline');}});await humanReady(rooms,r);assert.equal(r.game.s.current,0);assert.ok(r.game.s.setupDone[1]);assert.equal(rooms.current('human').mode,'ai');
 rooms.action(r,0,{type:'end'},r.revision);await until(()=>!r.busy&&r.game.s.current===0&&r.game.s.turn>=3);assert.equal(calls,2);assert.ok(r.game.p(1).active.energies.length);assert.equal(r.aiStatus.state,'fallback');assert.equal(r.errors[1],null);assert.equal(ai.entries.size,1);
 const multi=rooms.create('human');
 assert.equal(rooms.current('human','multiplayer').code,multi.code);
 assert.equal(rooms.current('human','ai').code,r.code);
 assert.throws(()=>ai.create('human',simple,simple),/已有一局人机/);
 assert.throws(()=>rooms.create('human'),/已在房间/);assert.throws(()=>rooms.join(r.code,'stranger'),/两位/);
});

test('an AI game and a guest seat coexist and cancellation only releases the matching mode',t=>{
 const {rooms,r,ai}=pair(t);
 const host=rooms.create('friend'),guest=rooms.join(host.code,'human');
 assert.equal(rooms.current('human','multiplayer').token,guest.token);
 assert.throws(()=>rooms.auth(r.code,guest.token,'human'));
 assert.throws(()=>ai.setSuspended(rooms.get(host.code),0,true));
 rooms.cancel(rooms.get(host.code),0);
 assert.equal(rooms.current('human','multiplayer'),null);
 assert.equal(rooms.current('human','ai').code,r.code);
 const other=rooms.create('human');
 rooms.cancel(r,0);
 assert.equal(rooms.current('human','ai'),null);
 assert.equal(rooms.current('human','multiplayer').code,other.code);
 const next=ai.create('human',simple,simple);
 assert.notEqual(next.code,r.code);
 assert.equal(rooms.current('human','ai').code,next.code);
});

test('navigation suspension drops a late decision, keeps seat and preserves setup guard',async t=>{
 let resolve;
 const {rooms,r,ai}=pair(t,{...unavailable,decide:()=>new Promise(done=>{resolve=done;})});
 r.coin=1;rooms.bump(r);await until(()=>resolve);
 const entry=ai.entries.get(r.code);
 ai.setSuspended(r,0,true);
 resolve({actionId:'first'});
 await until(()=>!entry.running);
 assert.equal(r.phase,'initiative');
 assert.equal(rooms.current('human','ai').suspended,true);
 assert.equal(ai.needed(entry),false);
 entry.paused=true;entry.pauseReason='setup_loop';
 ai.setSuspended(r,0,false);
 assert.equal(entry.paused,true);
 assert.equal(ai.needed(entry),false);
 entry.paused=false;entry.pauseReason=null;
 const prior=resolve;rooms.bump(r);
 await until(()=>resolve!==prior);
 resolve({actionId:'first'});
 await until(()=>r.game);
 assert.equal(ai.entries.get(r.code),entry);
});

test('invalid model action IDs fall back and cannot create arbitrary engine commands',async t=>{
 let calls=0;const {rooms,r}=pair(t,{...unavailable,decide:async()=>{calls++;return {actionId:'concede',action:{type:'concede'}};}});await humanReady(rooms,r);rooms.action(r,0,{type:'end'},r.revision);await until(()=>!r.busy&&r.game.s.current===0&&r.game.s.turn>=3);assert.equal(r.game.s.winner,null);assert.ok(calls>=2,'invalid output must not suppress subsequent independent model decisions');
});

test('cancelled or finished rooms abort pending model requests and discard late decisions',async t=>{
 let resolveRequest,aborted=false;const client={...unavailable,decide:async(obs,schema,signal)=>{signal.addEventListener('abort',()=>{aborted=true;});return new Promise(resolve=>{resolveRequest=()=>resolve({actionId:schema.properties.actionId.enum[0]});});}};
 const {rooms,r,ai}=pair(t,client);if(r.phase==='initiative')rooms.initiative(r,r.coin,0);r.game.p(1).hand.push(card('pidgey'));await until(()=>resolveRequest);rooms.cancel(r,0);const snapshot=structuredClone(r.game.s);assert.equal(aborted,true);resolveRequest();await new Promise(r=>setImmediate(r));assert.deepEqual(r.game.s,snapshot);assert.equal(ai.entries.size,0);assert.equal(rooms.current('human'),null);
});

test('every existing preset can play several fallback turns without an unresolved robot choice',async t=>{
 for(const deck of DECKS){const {rooms,r,ai}=pair(t,unavailable,deck);await humanReady(rooms,r);
  for(let n=0;n<1500;n++){
   if(r.pending?.spec.owner===0){const spec=r.pending.wire;rooms.answer(r,0,spec.id,fallbackAnswer(r.game,0,spec));}
   if(r.game.s.phase==='finished'||!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=4)break;
   if(!r.busy&&r.game.s.current===0)rooms.action(r,0,{type:'end'},r.revision);await new Promise(r=>setTimeout(r,2));
  }
  assert.ok(r.game.s.phase==='finished'||!r.busy&&r.game.s.current===0&&r.game.p(1).turns>=4,deck.name);assert.equal(r.aiStatus.state==='error',false,deck.name);assert.equal(r.errors[1],null,deck.name);ai.close();
 }
});

test('robot answers opponent-turn forced switches using model option aliases, with illegal answers falling back safely',async t=>{
 for(const invalid of [false,true]){
  let calls=0;const client={...unavailable,decide:async(obs,schema)=>{calls++;assert.ok(obs.choice);assert.equal(obs.current,0);assert.equal(obs.seat,1);assert.deepEqual(schema.properties.ids.items.enum,['o0','o1']);return {ids:invalid?['invented']:['o1']};}};
  const {rooms,r,ai}=pair(t,client);r.phase='battle';r.game=battle();const g=r.game;g.s.current=0;const bundle=g.makeMon(card('ironBundle'));g.p(0).bench=[bundle];g.p(1).bench=[g.makeMon(card('pidgey')),g.makeMon(card('psyduck'))];const selected=g.p(1).bench[1];
  rooms.action(r,0,{type:'ability',id:bundle.id},r.revision);await until(()=>!r.busy);assert.equal(r.errors[0],null);assert.equal(calls,1);if(!invalid)assert.equal(g.p(1).active.id,selected.id);assert.equal(g.s.current,0);assert.ok(g.p(0).discard.some(c=>c.key==='ironBundle'));assert.equal(rooms.view(r,0).choice,null);ai.close();
 }
});

test('AI winning the initiative starts the game itself, and a finished battle releases its scheduler',async t=>{
 const {rooms,r,ai}=pair(t);r.coin=1;rooms.bump(r);await until(()=>r.game);assert.equal(r.game.s.first,1);rooms.action(r,0,{type:'concede'},r.setupRevisions[0]);await until(()=>ai.entries.size===0);assert.equal(r.game.s.winner,1);assert.equal(r.aiStatus.state,'finished');assert.equal(rooms.current('human'),null);
});
