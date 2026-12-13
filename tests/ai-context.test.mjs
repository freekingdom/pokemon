import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {OllamaClient,modelRequest} from '../server/ai-client.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';
import {validAnswer} from '../server/ai-policy.mjs';

let serial=0;const card=key=>({key,id:`context-${serial++}`}),simple={id:'simple',name:'测试卡组',list:{charmander:4,fire:56}};
function battle(){const g=new Game(null,()=>.25);g.newGame(0,[simple,DECKS.find(d=>d.id==='preset-gholdengo')]);Object.assign(g.s,{phase:'play',turn:7,current:1,setupDone:[true,true],logs:[]});for(const p of g.s.players){p.active=g.makeMon(card('gholdengo'));p.bench=[];p.hand=[];p.discard=[];p.flags={};p.turns=3;p.prizes=Array.from({length:6},()=>card('fire'));}return g;}
async function until(fn){const deadline=Date.now()+4000;while(!fn()){if(Date.now()>deadline)throw Error('context test did not progress');await new Promise(r=>setTimeout(r,2));}}
function managed(t,g,client,report=()=>{}){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client,report}),host=ai.create('human',simple,simple),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r,e:ai.entries.get(r.code)};}

test('own deck and known resources are complete, while unlocated counts never reveal actual prizes or deck contents',()=>{
 const g=battle(),p=g.p(1);p.deckList={gholdengo:4,metal:4,balloon:1};p.active.energies=[card('metal')];p.hand=[card('metal')];p.discard=[card('metal')];g.s.stadium=null;
 const before=structuredClone(g.s),obs=observation({game:g},1);assert.equal(obs.ownDeck.cards.reduce((n,c)=>n+c.count,0),9);assert.deepEqual(obs.knownResources.cards.find(c=>c.key==='metal'),{key:'metal',initial:4,hand:1,discard:1,inPlay:1,stadium:0,unlocated:1});assert.equal(obs.knownResources.basicEnergy.hand[0].count,1);assert.deepEqual(g.s,before);
 p.deck=[card('luminous'),card('fire')];p.prizes=[card('neoUpper')];g.p(0).deck=[card('nZoroark')];g.p(0).hand=[card('colressTenacity')];const a=observation({game:g},1);
 p.deck.reverse();p.deck[0]=card('water');p.prizes=[card('reversal')];g.p(0).deck=[card('charizard')];g.p(0).hand=[card('research')];assert.deepEqual(observation({game:g},1),a);
 const text=JSON.stringify(a);for(const privateKey of ['luminous','neoUpper','nZoroark','colressTenacity'])assert.ok(!text.includes(privateKey));assert.equal(a.players[0].hand,undefined);
});

test('preparation observations do not reveal hidden opposing abilities indirectly through derived costs',()=>{
 const g=battle();g.s.phase='setup';g.p(1).active=g.makeMon(card('bloodmoon'));g.p(1).bench=[g.makeMon(card('latias'))];g.p(0).active=g.makeMon(card('charmander'));const before=observation({game:g},1);g.p(0).active=g.makeMon(card('flutterMane'));assert.deepEqual(observation({game:g},1),before);
});

test('actual attack costs, typed deficits, multi-unit special Energy and retreat reductions are factual and unranked',()=>{
 const g=battle(),p=g.p(1);p.active.energies=[card('metal')];let obs=observation({game:g},1),m=obs.players[1].active;assert.deepEqual(m.attacks[0].energyCosts,[{cost:'M',costText:'钢',missing:[],energySatisfied:true}]);
 p.active=g.makeMon(card('genesect'));p.active.energies=[card('metal')];m=observation({game:g},1).players[1].active;assert.deepEqual(m.attacks[0].energyCosts[0].missing,['M','C']);
 p.active=g.makeMon(card('dragapult'));p.active.energies=[card('neoUpper')];p.active.tool=card('balloon');m=observation({game:g},1).players[1].active;assert.deepEqual(m.energyPool,['*','*']);assert.equal(m.energies[0].provides.count,2);assert.equal(m.attacks[1].energyCosts[0].energySatisfied,true);assert.equal(m.retreat.cost,0);assert.equal(m.retreat.energySatisfied,true);
 assert.ok(!/utility|recommendations|score/.test(JSON.stringify(obs)));
});

test('model history retains gameplay events rather than being filled by decision provenance or diagnostics',()=>{
 const g=battle();g.log('对手将裹蜜虫进化登场。');for(let i=0;i<20;i++){g.log('[AI决策·千问模型] 完成选择。');g.log('[AI调用] input=100');}g.log('本方抽1张牌。');assert.deepEqual(observation({game:g},1).recentLogs,['对手将裹蜜虫进化登场。','本方抽1张牌。']);
});

test('compact search requests retain every selectable instance and ordered reveal while eliminating duplicate card text and schema',()=>{
 const g=battle(),options=Array.from({length:35},(_,i)=>({id:`o${i}`,card:card(i<20?'metal':'gholdengo'),label:i<20?'基本钢能量':'赛富豪ex'})),spec={title:'暗码迷的解读：选择2张卡牌',min:2,max:2,options,view:[card('metal'),card('gholdengo'),card('metal')]};
 const obs=observation({game:g},1,spec),before=structuredClone(obs),compact=compactObservation(obs),groups=compact.choice.options;assert.equal(groups.length,2);assert.equal(groups[0].ids.length,20);assert.equal(groups[1].ids.length,15);assert.deepEqual(groups.flatMap(o=>o.ids||[o.id]),options.map(o=>o.id));assert.deepEqual(compact.choice.view.map(c=>c.key),['metal','gholdengo','metal']);assert.deepEqual(obs,before);
 assert.ok(validAnswer(spec,[groups[0].ids[0],groups[0].ids[1]]));assert.ok(!validAnswer(spec,[groups[0].ids[0],groups[0].ids[0]]));
 const schema={type:'object',properties:{ids:{type:'array',items:{enum:options.map(o=>o.id)}}}},request=modelRequest(obs,schema,'test'),body=JSON.parse(request.body);assert.deepEqual(body.format,schema);assert.equal(JSON.parse(body.messages[1].content).responseSchema,undefined);assert.equal(body.messages[1].content.includes('responseSchema'),false);assert.ok(request.metrics.observationChars<request.metrics.rawObservationChars*.8);
});

test('sparse resource requests retain exact nonzero counts and the initial deck without repeating zero fields',()=>{
 const g=battle();g.p(1).deckList={metal:4,gholdengo:4};g.p(1).hand=[card('metal')];const obs=observation({game:g},1),compact=compactObservation(obs),metal=compact.knownResources.cards.find(c=>c.key==='metal');assert.deepEqual(metal,{key:'metal',hand:1,unlocated:3});assert.equal(compact.ownDeck.cards.find(c=>c.key==='metal').count,4);assert.equal(obs.knownResources.cards.find(c=>c.key==='metal').discard,0);
});

test('compact target options refer to known field IDs and preserve custom effect labels without duplicating attachments',()=>{
 const g=battle(),m=g.p(1).active,obs=observation({game:g},1,{title:'附能目标',min:1,max:1,options:[{id:'o0',mon:m,card:m.stack.at(-1),label:'自定义招式或效果目标'}]});const compact=compactObservation(obs);assert.equal(compact.choice.options[0].monId,m.id);assert.equal(compact.choice.options[0].mon,undefined);assert.equal(compact.choice.options[0].label,'自定义招式或效果目标');assert.equal(compact.players[1].active.id,m.id);assert.equal(compact.cardRules.gholdengo.name,'赛富豪ex');
});

test('Cipher search aliases hide deck order and still resolve two identical copies and their chosen top-deck order correctly',async t=>{
 const g=battle(),p=g.p(1),metals=[card('metal'),card('metal')];p.hand=[card('cipher')];p.deck=[card('water'),metals[0],card('fire'),metals[1],card('gholdengo')];let selected=false,ordered=false;
 const client={model:'cipher-model',decide:async obs=>{if(obs.choice){if(obs.choice.title.includes('下次先抽')){ordered=true;return {ids:[obs.choice.options[1].id]};}selected=true;assert.deepEqual(obs.choice.options.map(o=>o.card.key),['fire','gholdengo','metal','metal','water']);return {ids:obs.choice.options.filter(o=>o.card.key==='metal').map(o=>o.id)};}return {actionId:obs.candidates.find(c=>c.description===(selected?'结束回合':'使用 暗码迷的解读')).id};}};
 const {r}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);assert.ok(selected&&ordered);assert.deepEqual(new Set(p.deck.slice(0,2).map(c=>c.id)),new Set(metals.map(c=>c.id)));assert.equal(r.errors[1],null);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('the model can create, revise and clear its private plan across actions, effects and turns without public leakage',async t=>{
 const g=battle();g.p(1).hand=[card('metal')];let calls=0,choice=false;
 const client={model:'plan-model',decide:async(obs,schema)=>{calls++;if(obs.choice){choice=true;assert.equal(obs.memory.text,'private-plan: give an Energy');return {ids:[obs.choice.options[0].id],plan:'private-plan: preserve remaining resources'};}assert.ok(schema.required.includes('plan'));if(calls===1){assert.equal(obs.memory,null);return {actionId:obs.candidates.find(c=>c.description==='附着 基本钢能量').id,plan:'private-plan: give an Energy'};}assert.equal(obs.memory.text,calls===3?'private-plan: preserve remaining resources':'private-plan: next turn');return {actionId:obs.candidates.find(c=>c.description==='结束回合').id,plan:calls===3?'private-plan: next turn':''};}};
 const {rooms,r,e}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);assert.ok(choice);assert.equal(e.plan.text,'private-plan: next turn');assert.ok(!JSON.stringify(rooms.view(r,0)).includes('private-plan'));assert.ok(!JSON.stringify(g.s).includes('private-plan'));
 rooms.action(r,0,{type:'end'},r.revision);await until(()=>calls===4&&!r.busy&&g.s.current===0);assert.equal(e.plan,null);
});

test('illegal model answers and fallback decisions cannot replace a previously saved model plan',async t=>{
 const g=battle();const {r,e}=managed(t,g,{model:'bad-plan',decide:async obs=>{assert.equal(obs.memory.text,'private-plan: original');return {actionId:'forged',plan:'private-plan: invalid'};}});e.plan={text:'private-plan: original',turn:5,phase:'play'};await until(()=>g.s.current===0&&!r.busy);assert.equal(e.plan.text,'private-plan: original');assert.ok(g.s.logs.some(l=>l.text.includes('规则回退')));assert.ok(!JSON.stringify(r.game.s).includes('private-plan'));
});

test('cancellation discards late plan updates and newly created rooms have no inherited plan',async t=>{
 const g=battle();let resolve;const {rooms,r,ai,e}=managed(t,g,{model:'late-plan',decide:async obs=>new Promise(done=>{resolve=()=>done({actionId:obs.candidates.find(c=>c.description==='结束回合').id,plan:'private-plan: too late'});})});e.plan={text:'private-plan: current',turn:7,phase:'play'};await until(()=>resolve);rooms.cancel(r,0);assert.equal(e.plan,null);resolve();await new Promise(r=>setImmediate(r));assert.equal(e.plan,null);assert.equal(ai.entries.size,0);const host=ai.create('human',simple,simple);assert.equal(ai.entries.get(host.code).plan,null);
});

test('model telemetry reports request size, wall time and Ollama timing without logging prompts, plans or card choices',async()=>{
 const reports=[];const client=new OllamaClient({report:m=>reports.push(m),fetchImpl:async()=>Response.json({message:{content:JSON.stringify({actionId:'a0',plan:'private-plan: never log'})},prompt_eval_count:1200,eval_count:30,load_duration:2e6,prompt_eval_duration:3e6,eval_duration:4e6,total_duration:9e6})});
 await client.decide({phase:'play',turn:2,secret:'private-card-content',choice:{title:'暗码迷的解读：选择2张',options:[]}},{});assert.equal(reports.length,1);const m=reports[0];assert.equal(m.status,'ok');assert.equal(m.inputTokens,1200);assert.equal(m.outputTokens,30);assert.equal(m.loadMs,2);assert.equal(m.promptEvalMs,3);assert.equal(m.generationMs,4);assert.equal(m.choiceTitle,'暗码迷的解读：选择2张');assert.ok(m.inputChars>0&&m.requestBytes>m.inputBytes&&m.elapsedMs>=0);assert.ok(!JSON.stringify(reports).includes('private-'));
});

test('timeouts, busy responses and malformed responses are distinguished in metrics and never expose response text',async()=>{
 const reports=[];const client=new OllamaClient({timeout:50,report:m=>reports.push(m),fetchImpl:async(url,{signal})=>new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(Error('network private-message')),{once:true}))});const first=client.decide({phase:'play'},{});await assert.rejects(client.decide({},{}),/繁忙/);await assert.rejects(first,/超时/);assert.deepEqual(reports.map(m=>m.status),['busy','timeout']);assert.ok(reports[1].inputChars>0&&reports[1].elapsedMs>=40);
 const malformed=new OllamaClient({report:m=>reports.push(m),fetchImpl:async()=>new Response('private-invalid-response')});await assert.rejects(malformed.decide({},{}));assert.equal(reports.at(-1).status,'error');assert.ok(!JSON.stringify(reports).includes('private-'));
});

test('large selections receive a longer default budget while explicit timeouts remain authoritative',async()=>{
 const options=Array.from({length:25},(_,i)=>({id:`o${i}`,card:{hidden:true}})),reports=[],fetchImpl=async()=>Response.json({message:{content:'{"ids":["o0"]}'}});
 const client=new OllamaClient({report:m=>reports.push(m),fetchImpl});await client.decide({choice:{title:'大型检索',options}},{});await client.decide({},{});assert.equal(reports[0].timeoutMs,60000);assert.equal(reports[1].timeoutMs,30000);
 const explicit=new OllamaClient({timeout:75,report:m=>reports.push(m),fetchImpl});await explicit.decide({choice:{title:'大型检索',options}},{});assert.equal(reports[2].timeoutMs,75);
});

test('large action requests also receive the extended timeout, with a bounded output budget based on selection size',async()=>{
 const reports=[],bodies=[],fetchImpl=async(url,{body})=>{bodies.push(JSON.parse(body));return Response.json({message:{content:'{"actionId":"a0","plan":""}'},prompt_eval_count:7800});};
 const client=new OllamaClient({report:m=>reports.push(m),fetchImpl});
 await client.decide({phase:'play',payload:'x'.repeat(13000)},{});assert.equal(reports[0].timeoutMs,60000);assert.equal(reports[0].timeoutProfile,'large_request');assert.equal(reports[0].outputBudgetTokens,384);assert.equal(bodies[0].options.num_predict,384);assert.equal(reports[0].contextNearLimit,true);
 await client.decide({choice:{min:0,max:60,options:[]}},{});assert.equal(reports[1].outputBudgetTokens,864);
 await client.decide({choice:{min:0,max:100,options:[]}},{});assert.equal(reports[2].outputBudgetTokens,896);
 const explicit=new OllamaClient({timeout:75,report:m=>reports.push(m),fetchImpl});await explicit.decide({payload:'x'.repeat(13000)},{});assert.equal(reports.at(-1).timeoutMs,75);
});

test('controller diagnoses invalid selections and retries independent actions without leaking model answers',async t=>{
 const reports=[],g=battle();const client={model:'metrics-model',decide:async(obs,schema,signal,{onMetrics})=>{onMetrics({callId:'test-call',inputChars:123,inputTokens:45,elapsedMs:67,status:'ok'});return {actionId:'forged',plan:'private-plan: invalid'};}};const {r}=managed(t,g,client,m=>reports.push(m));await until(()=>g.s.current===0&&!r.busy);assert.equal(reports.length,2);assert.ok(reports.every(m=>m.status==='invalid'&&m.errorCode==='invalid_selection'));const log=g.s.logs.find(l=>l.text.includes('test-call')).text;assert.ok(log.includes('输入123字/45 tokens')&&log.includes('67ms'));assert.ok(!log.includes('private-plan'));assert.ok(g.s.logs.some(l=>l.text.includes('invalid_selection')));
});

test('an archive write warning never masquerades as an engine error or overrides a healthy model decision',async t=>{
 const g=battle();let calls=0;const {ai,r}=managed(t,g,{model:'model',decide:async obs=>{calls++;return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};}});const e=ai.entries.get(r.code);e.inflight='previous-action';r.errors[1]={recording:true,message:'archive retry pending'};await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,1);assert.equal(e.fallbackUntil,0);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('结束回合')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});
