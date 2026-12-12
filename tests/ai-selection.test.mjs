import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {legalBattleActions,recordingObservation} from '../dist/battle-records.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {legalActions} from '../server/ai-policy.mjs';
import {candidateFacts,decisionTask,validSelectionShape} from '../server/ai-decisions.mjs';
import {modelRequest,AI_PLAN_LIMIT} from '../server/ai-client.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';

let serial=0;
const card=key=>({key,id:`selection-${serial++}`});
const deck={id:'selection-test',name:'策略选择测试',list:{charmander:4,fire:56}};
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);
 Object.assign(g.s,{phase:'play',current:1,turn:5,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.bench=[];p.hand=[];p.deck=[card('gholdengo'),card('charmander'),card('fire'),card('water')];p.prizes=Array.from({length:6},()=>card('fire'));p.discard=[];p.turns=3;p.flags={};}
 return g;
}
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('selection test did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}
function managed(t,g,client){
 const rooms=new Rooms(),ai=new AIPlayers(rooms,{client,report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);
 r.phase='battle';r.game=g;t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r};
}

test('AI and recording use the same engine-validated actions without tactical filtering or reordering',()=>{
 const g=battle(),r={game:g,phase:'battle',busy:false};
 g.p().active=g.makeMon(card('mew'));g.p().active.energies=['fire','fire','fire'].map(card);g.p().bench=[g.makeMon(card('nZoroark'))];g.p().hand=['ultra','fire','grass','research','metal'].map(card);
 const before=structuredClone(g.s),actions=legalBattleActions(g,1);
 assert.deepEqual(legalActions(r,1),actions);assert.deepEqual(recordingObservation(g,1).legalActions,actions);
 assert.ok(actions.some(a=>a.type==='concede'));assert.ok(actions.some(a=>a.type==='end'));assert.ok(actions.some(a=>a.type==='attack'&&a.copyIndex!==undefined));
 for(const a of actions)assert.doesNotThrow(()=>g.check(a));assert.deepEqual(g.s,before);
 g.p().flags.energy=true;g.p().flags.supporter=true;
 const restricted=legalActions(r,1);for(const c of g.p().hand.filter(c=>['fire','grass','metal','research'].includes(c.key)))assert.ok(!restricted.some(a=>a.id===c.id));
 for(const own of [true,false])for(const opponent of [true,false]){
  const next=battle();next.p().active=own?next.makeMon(card('mew')):null;next.opp().active=opponent?next.opp().active:null;next.p().bench=[next.makeMon(card('mew'))];
  assert.doesNotThrow(()=>legalActions({game:next,phase:'battle',busy:false},1));
 }
});

test('candidate facts explain the selected card and later choices without looking into hidden cards',()=>{
 const g=battle(),c=card('ultra');g.p().hand=[c,card('fire'),card('grass')];const action={type:'play',id:c.id},before=structuredClone(g.s);
 const facts=candidateFacts(g,action,1);assert.equal(facts.cardKey,'ultra');assert.match(facts.effect,/2张手牌/);assert.match(facts.effect,/弃牌区/);assert.equal(facts.followUp,'targets_and_resources_if_needed');assert.ok(!JSON.stringify(facts).includes('gholdengo'));assert.deepEqual(g.s,before);
 g.p().deck.reverse();g.opp().hand=[card('colressTenacity')];g.p().prizes=[card('neoUpper')];assert.deepEqual(candidateFacts(g,action,1),facts);
 g.s=before;assert.deepEqual(g.s,before);
 const obs={...observation({game:g},1),decisionTask:decisionTask('action'),candidates:[{id:'a0',description:'使用 高级球',...facts}]},compact=compactObservation(obs);
 assert.equal(compact.candidates[0].effect,undefined);assert.equal(compact.candidates[0].cardKey,'ultra');assert.equal(compact.cardRules.ultra.text,facts.effect);assert.equal(obs.candidates[0].effect,facts.effect);
 const request=modelRequest(obs,{type:'object'},'test'),body=JSON.parse(request.body),sent=JSON.parse(body.messages[1].content);
 assert.equal(sent.decisionTask.legality,'engine_validated_actions');assert.equal(sent.decisionTask.objective,'choose_best');assert.equal(request.metrics.candidateCount,1);
 assert.match(body.messages[0].content,/不负责判断动作是否合法/);assert.match(body.messages[0].content,/先选动作，再分步选目标和资源/);assert.match(body.messages[0].content,/不要返回完整评分表/);
});

test('selection protocol rejects extra commands, state changes, target overrides and malformed private plans',()=>{
 for(const kind of ['action','initiative']){
  assert.ok(validSelectionShape({actionId:'a0'},kind,AI_PLAN_LIMIT));assert.ok(validSelectionShape({actionId:'a0',plan:'保存资源'},kind,AI_PLAN_LIMIT));
  for(const extra of [{action:{type:'concede'}},{targetId:'other'},{energyIds:[]},{fallbackAction:{type:'concede'}},{state:{winner:1}},{scores:[]},{plan:5},{plan:'x'.repeat(AI_PLAN_LIMIT+1)}])assert.equal(validSelectionShape({actionId:'a0',...extra},kind,AI_PLAN_LIMIT),false);
 }
 assert.ok(validSelectionShape({ids:['o0']},'effect_choice',AI_PLAN_LIMIT));assert.ok(validSelectionShape({operation:'cancel',ids:[]},'effect_choice',AI_PLAN_LIMIT));assert.equal(validSelectionShape({ids:['o0'],action:{type:'concede'}},'effect_choice',AI_PLAN_LIMIT),false);
 for(const value of [null,[],true,'a0'])assert.equal(validSelectionShape(value,'action',AI_PLAN_LIMIT),false);
});

test('model chooses Ultra Ball, then its discard and search targets, then Energy and its target without code ranking its choices',async t=>{
 const g=battle(),p=g.p(),target=p.active.id;p.hand=['ultra','fire','grass','research','metal'].map(card);let searched=false,attached=false;const steps=[];
 const client={model:'selection-model',decide:async(obs,schema)=>{
  assert.equal(obs.decisionTask.objective,'choose_best');assert.ok(!/"(?:score|priority|recommendation)"/.test(JSON.stringify(obs)));
  if(obs.choice){
   steps.push(obs.choice.title);assert.equal(obs.decisionTask.legality,'engine_validated_options');assert.deepEqual(schema.properties.ids.items.enum,obs.choice.options.map(o=>o.id));
   if(obs.choice.title.includes('弃'))return {ids:obs.choice.options.filter(o=>['fire','grass'].includes(o.card?.key)).map(o=>o.id)};
   if(obs.choice.title.includes('高级球')){searched=true;return {ids:[obs.choice.options.find(o=>o.card?.key==='gholdengo').id]};}
   attached=true;return {ids:[obs.choice.options.find(o=>o.mon?.id===target).id]};
  }
  assert.equal(obs.decisionTask.legality,'engine_validated_actions');assert.equal(obs.decisionTask.execution,'select_action_then_choose_targets_and_resources');assert.deepEqual(schema.properties.actionId.enum,obs.candidates.map(c=>c.id));
  assert.ok(obs.candidates.every(c=>!Object.hasOwn(c,'action')));
  const description=!searched?'使用 高级球':!attached?'附着 基本钢能量':'结束回合',chosen=obs.candidates.find(c=>c.description===description);assert.ok(chosen,description);steps.push(description);
  // The model may select end even though draw-supporter/attack candidates are legal.
  if(attached){assert.ok(obs.candidates.some(c=>c.cardKey==='research'));assert.ok(obs.candidates.some(c=>c.description.includes('使用招式')));}
  return {actionId:chosen.id,plan:'先找到赛富豪，再决定后续资源安排'};
 }};
 const {r}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);
 assert.equal(steps.length,6);assert.equal(steps[0],'使用 高级球');assert.match(steps[1],/弃/);assert.match(steps[2],/高级球/);assert.equal(steps[3],'附着 基本钢能量');assert.match(steps[4],/附着/);assert.equal(steps[5],'结束回合');
 assert.ok(p.hand.some(c=>c.key==='gholdengo'));assert.ok(p.hand.some(c=>c.key==='research'));assert.deepEqual(p.active.energies.map(c=>c.key),['metal']);assert.deepEqual(p.discard.map(c=>c.key).sort(),['fire','grass','ultra']);assert.equal(r.errors[1],null);
 assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

for(const payload of [{action:{type:'concede'}},{targetId:'forged-target'},{fallbackAction:{type:'concede'}}])test(`a valid model ID cannot smuggle ${Object.keys(payload)[0]} into execution`,async t=>{
 const g=battle();let calls=0;const {r}=managed(t,g,{model:'injected-selection',decide:async obs=>{calls++;return {actionId:obs.candidates.find(c=>c.description==='结束回合').id,...payload};}});
 await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,1);assert.equal(g.s.winner,null);assert.ok(g.s.logs.some(l=>l.text.includes('规则回退')&&l.text.includes('模型选择无效')));assert.equal(r.errors[1],null);
});

test('even valid choice IDs cannot carry extra commands, and invalid choices fall back through engine validation',async t=>{
 const g=battle(),p=g.p();p.hand=[card('metal')];let choices=0;
 const {r}=managed(t,g,{model:'choice-injection',decide:async obs=>{
  if(obs.choice){choices++;return {ids:[obs.choice.options[0].id],action:{type:'concede'}};}
  return {actionId:obs.candidates.find(c=>c.description==='附着 基本钢能量').id};
 }});
 await until(()=>g.s.current===0&&!r.busy);assert.equal(choices,1);assert.equal(g.s.winner,null);assert.ok(p.active.energies.some(c=>c.key==='metal'));assert.ok(g.s.logs.some(l=>l.text.includes('规则回退')));assert.equal(r.errors[1],null);
});

test('late model choices are discarded when the room changes and the next request regenerates legal actions',async t=>{
 const g=battle(),p=g.p();p.hand=[card('metal')];let release,calls=0;
 const {rooms,r}=managed(t,g,{model:'late-selection',decide:async obs=>{
  calls++;if(calls===1){const chosen=obs.candidates.find(c=>c.cardKey==='metal');return new Promise(resolve=>{release=()=>resolve({actionId:chosen.id});});}
  assert.ok(obs.candidates.every(c=>c.cardKey!=='metal'));return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};
 }});
 await until(()=>release);p.flags.energy=true;rooms.bump(r);release();await until(()=>g.s.current===0&&!r.busy);
 assert.equal(calls,2);assert.equal(p.active.energies.length,0);assert.ok(p.hand.some(c=>c.key==='metal'));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('the engine revalidates a previously legal command instead of trusting a candidate ID as permission',()=>{
 const g=battle(),rooms=new Rooms(),host=rooms.create('human');rooms.join(host.code,'robot');const r=rooms.get(host.code);r.game=g;r.phase='battle';g.p().hand=[card('metal')];
 const command=legalActions(r,1).find(a=>a.id===g.p().hand[0].id);assert.ok(command);g.p().flags.energy=true;const before=structuredClone(g.s);
 assert.throws(()=>rooms.action(r,1,command,r.revision),/每回合只能/);assert.deepEqual(g.s,before);
});
