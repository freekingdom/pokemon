import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {AIDecisionHistory,AI_HISTORY_LIMIT} from '../server/ai-history.mjs';
import {observation,phaseRules} from '../server/ai-observation.mjs';
import {modelRequest} from '../server/ai-client.mjs';

const deck={id:'history',name:'历史测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`history-${serial++}`});
const model={source:'千问模型'};
function setup(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);g.p(1).hand=[card('charmander'),card('charmander'),card('fire')];return g;}
async function until(fn){const deadline=Date.now()+4000;while(!fn()){if(Date.now()>deadline)throw Error('history test did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}
function managed(t,g,client){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client,report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r,e:ai.entries.get(r.code)};}

test('phase rules explain setup completion and reversibility, then change to turn and effect rules',()=>{
 const g=setup(),obs=observation({game:g},1),text=obs.phaseRules.join('');assert.match(text,/准备阶段/);assert.match(text,/备战区可以为空/);assert.match(text,/不会抽牌、触发登场特性或推进回合/);assert.match(text,/双方独立准备/);assert.match(text,/ready表示/);
 g.s.phase='play';const play=observation({game:g},1,{title:'附能目标',min:1,max:1,options:[]}).phaseRules.join('');assert.match(play,/先攻玩家的第一个回合不能攻击或使用支援者/);assert.match(play,/当前正在结算一个效果/);assert.ok(!play.includes('第一只摆放'));assert.match(phaseRules('initiative').join(''),/尚未抽取起手牌/);
});

test('reported setup loop now carries completed actions and factual repeat notices without forcing or blocking a model choice',async t=>{
 const g=setup();g.p(1).hand=[card('charmander'),card('fire')];let calls=0;const seen=[];
 const {r,e,rooms}=managed(t,g,{model:'loop-test',decide:async obs=>{
  calls++;seen.push(structuredClone(obs));assert.match(obs.phaseRules.join(''),/ready表示/);
  if(calls===3){assert.equal(obs.repetition.sameVisiblePositionVisits,2);assert.equal(obs.repetition.stepsSincePreviousVisit,2);assert.deepEqual(obs.recentActions.map(e=>[e.action.type,e.outcome]),[['play','completed'],['setupReturn','completed']]);}
  if(calls===4){assert.ok(obs.repetition);assert.ok(obs.candidates.some(c=>c.description.startsWith('收回准备阶段')));}
  const description=calls===6?'准备完成':calls%2?'摆放':'收回准备阶段';return {actionId:obs.candidates.find(c=>c.description.startsWith(description)).id,plan:`模型自己的计划 ${calls}`};
 }});
 await until(()=>g.s.setupDone[1]);assert.equal(calls,6);assert.equal(seen[4].repetition.sameVisiblePositionVisits,3);assert.equal(e.fallbackUntil,0);assert.equal(g.s.phase,'setup');assert.equal(g.p(1).active.stack[0].key,'charmander');assert.equal(e.history.entries.at(-1).outcome,'completed');
 assert.ok(!JSON.stringify(rooms.view(r,0)).includes('recentActions'));assert.ok(!JSON.stringify(g.s).includes('模型自己的计划'));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('pending actions, submitted targets and completed effects are distinguishable in subsequent model requests',async t=>{
 const g=setup();Object.assign(g.s,{phase:'play',turn:5,current:1,setupDone:[true,true]});g.p(1).active=g.makeMon(card('charmander'));g.p(1).hand=[card('fire')];g.p(0).active=g.makeMon(card('charmander'));let calls=0;const seen=[];
 const {r}=managed(t,g,{model:'target-test',decide:async obs=>{calls++;seen.push(structuredClone(obs));if(obs.choice){assert.equal(obs.recentActions.at(-1).outcome,'pending');return {ids:[obs.choice.options[0].id]};}if(calls>1){assert.equal(obs.recentActions[0].outcome,'completed');assert.equal(obs.recentActions[1].outcome,'submitted');assert.equal(obs.recentActions[1].targets[0].monId,g.p(1).active.id);}return {actionId:obs.candidates.find(c=>c.description===(calls===1?'附着 基本火能量':'结束回合')).id};}});
 await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,3);assert.equal(seen[1].recentActions[0].outcome,'pending');assert.equal(g.p(1).active.energies.length,1);
});

test('cancelled actions are remembered as cancelled and a repeated position remains available to the model',async t=>{
 const g=setup();Object.assign(g.s,{phase:'play',turn:5,current:1,setupDone:[true,true]});g.p(1).active=g.makeMon(card('charmander'));g.p(1).hand=[card('balloon')];g.p(0).active=g.makeMon(card('charmander'));let cancelled=false,noticed=false;
 const {r,e}=managed(t,g,{model:'cancel-test',decide:async obs=>{if(obs.choice){cancelled=true;return {operation:'cancel',ids:[]};}if(cancelled){noticed=true;assert.equal(obs.recentActions[0].outcome,'cancelled');assert.equal(obs.recentActions[1].operation,'cancel');assert.ok(obs.repetition);assert.ok(obs.candidates.some(c=>c.description==='使用 气球'));}return {actionId:obs.candidates.find(c=>c.description===(cancelled?'结束回合':'使用 气球')).id};}});
 await until(()=>g.s.current===0&&!r.busy);assert.ok(noticed);assert.equal(e.fallbackUntil,0);assert.equal(g.p(1).hand[0].key,'balloon');
});

test('repetition ignores hand ordering and diagnostics, counts actual operations only, and resets across turns',()=>{
 const g=setup(),history=new AIDecisionHistory(),obs=observation({game:g},1),before=structuredClone(obs);assert.equal(history.context(obs).repetition,undefined);assert.equal(history.context(obs).repetition,undefined);
 history.settle(history.action(obs,{type:'setupReturn',id:'known-card'},'收回',model),'completed');const reordered=structuredClone(obs);reordered.players[1].hand.reverse();reordered.recentLogs.push('新的日志');reordered.memory={text:'新计划'};assert.equal(history.context(reordered).repetition.sameVisiblePositionVisits,2);assert.equal(history.context(reordered).repetition.sameVisiblePositionVisits,2);
 const changed=structuredClone(obs);changed.players[1].flags={attached:true};assert.equal(history.context(changed).repetition,undefined);changed.turn=1;assert.equal(history.context(changed).repetition,undefined);assert.deepEqual(obs,before);
});

test('history and repeat detection consume only masked inputs and retain no hidden prize identity or opposing setup cards',()=>{
 const g=setup(),history=new AIDecisionHistory(),spec={title:'选择奖赏卡',min:1,max:1,options:[{id:'o0',card:{hidden:true}}]},obs=observation({game:g},1,spec);history.context(obs);history.choice(obs,{ids:['o0']},model);
 g.p(0).hand=g.p(0).hand.map(()=>card('nZoroark'));g.p(0).active=g.makeMon(card('pecharunt'));g.p(0).bench=[g.makeMon(card('ironBundle'))];g.p(1).deck.reverse();g.p(1).prizes.reverse();const after=observation({game:g},1,spec);assert.deepEqual(after,obs);const context=history.context(after),text=JSON.stringify(context);assert.ok(context.repetition);assert.deepEqual(context.recentActions[0].targets,[{hidden:true}]);for(const key of ['nZoroark','pecharunt','ironBundle'])assert.ok(!text.includes(key));
});

test('history is bounded, passes through request compaction, and is cleared when its room ends',async t=>{
 const g=setup(),history=new AIDecisionHistory(),obs=observation({game:g},1);for(let i=0;i<30;i++)history.settle(history.action(obs,{type:'play',id:`known-${i}`},'摆放 小火龙',model),'completed');const context=history.context(obs);assert.equal(context.recentActions.length,AI_HISTORY_LIMIT);assert.equal(context.recentActions.at(-1).step,30);const request=modelRequest({...obs,...context},{},'test'),body=JSON.parse(request.body),sent=JSON.parse(body.messages[1].content);assert.deepEqual(sent.recentActions,context.recentActions);assert.deepEqual(sent.phaseRules,obs.phaseRules);assert.match(body.messages[0].content,/不是禁止动作或战术指令/);
 let resolve;const {rooms,r,e,ai}=managed(t,g,{model:'late-history',decide:async input=>new Promise(done=>{resolve=()=>done({actionId:input.candidates.find(c=>c.description.startsWith('摆放')).id});})});e.history.settle(e.history.action(obs,{type:'play',id:'old'},'旧动作',model),'completed');await until(()=>resolve);rooms.cancel(r,0);resolve();await new Promise(done=>setImmediate(done));assert.equal(e.history.entries.length,0);assert.equal(e.history.positions.size,0);assert.equal(e.historyAction,null);const host=ai.create('other',deck,deck);assert.equal(ai.entries.get(host.code).history.entries.length,0);
});
