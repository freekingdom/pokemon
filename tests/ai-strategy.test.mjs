import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {attackPlan,attachmentValue,bestAttachment} from '../server/ai-tactics.mjs';
import {legalActions,rankActions,fallbackAnswer,observation} from '../server/ai-policy.mjs';
let serial=0;const card=key=>({key,id:`strategy-${serial++}`});
const simple={id:'simple',name:'策略验证',list:{charmander:4,fire:56}};
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0,[simple,DECKS.find(d=>d.id==='preset-gholdengo')]);Object.assign(g.s,{phase:'play',turn:7,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gholdengo'));p.bench=[];p.hand=[];p.discard=[];p.deck=[card('fire'),card('grass'),card('water')];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}
 g.p(1).bench=[g.makeMon(card('galarMeowth'))];g.p(1).bench[0].energies=['lightning','dark','fire','water'].map(card);g.p(1).hand=['metal','fire','dark','water','lightning'].map(card);return g;
}
async function until(fn){const deadline=Date.now()+4000;while(!fn()){if(Date.now()>deadline)throw Error('strategy did not progress');await new Promise(r=>setTimeout(r,2));}}
function managed(t,g,client){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client}),host=ai.create('human',simple,simple),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r};}

test('fallback scoring in the reported Meowth position prioritizes Metal for Gholdengo',()=>{
 const g=battle(),p=g.p(1),meowth=p.bench[0],metal=p.hand[0],fire=p.hand[1],before=structuredClone(g.s);
 assert.equal(attachmentValue(g,1,meowth,fire),0);assert.ok(attachmentValue(g,1,p.active,metal)>attachmentValue(g,1,meowth,metal));assert.equal(bestAttachment(g,1,fire),0);
 const spec={title:'将基本钢能量附着给哪只宝可梦？',min:1,max:1,options:[p.active,meowth].map(m=>({id:m.id,card:m.stack.at(-1),mon:m}))},context={cardId:metal.id};
 assert.deepEqual(fallbackAnswer(g,1,spec,context),[p.active.id]);
 const ranked=rankActions({game:g},1,legalActions({game:g,phase:'battle',busy:false},1));assert.equal(ranked[0].action.type,'play');assert.equal(ranked[0].action.id,metal.id);assert.deepEqual(g.s,before);
});

test('Make It Rain uses dynamic damage and the fewest hand Energy needed for a knockout, leaving attached Energy untouched',async()=>{
 const g=battle(),p=g.p(1);p.active.energies=[card('metal')];g.p(0).active=g.makeMon(card('dipplin'));p.hand=['metal','fire','dark','water'].map(card);
 const action={type:'attack',id:p.active.id,index:0},before=structuredClone(g.s),plan=attackPlan(g,1,action);assert.equal(plan.ko,true);assert.equal(plan.damage,80);assert.equal(plan.energyIds.length,2);assert.ok(plan.energyIds.every(id=>p.hand.find(c=>c.id===id).key!=='metal'));assert.deepEqual(g.s,before);
 g.p(0).bench=[g.makeMon(card('charmander'))];await g.act(plan.action,async s=>s.options.slice(0,s.min).map(o=>o.id));assert.equal(p.active.energies[0].key,'metal');assert.equal(p.hand.filter(c=>plan.energyIds.includes(c.id)).length,0);assert.equal(p.discard.filter(c=>def(c).basic).length,2);
});

test('dynamic bench-count damage and zero-ammo attacks are evaluated rather than printed multipliers',()=>{
 const g=battle();g.p(1).active=g.makeMon(card('dipplin'));g.p(1).active.energies=[card('grass')];g.p(1).bench=Array.from({length:5},()=>g.makeMon(card('pidgey')));let plan=attackPlan(g,1,{type:'attack',id:g.p(1).active.id,index:0});assert.equal(plan.damage,70);assert.ok(plan.label.includes('5只备战'));assert.ok(plan.useful);
 g.p(1).active=g.makeMon(card('gholdengo'));g.p(1).active.energies=[card('metal')];g.p(1).hand=[];plan=attackPlan(g,1,{type:'attack',id:g.p(1).active.id,index:0});assert.equal(plan.damage,0);assert.equal(plan.useful,false);
});

test('a valid model pass is honored even with a lethal attack available and receives no tactical recommendations',async t=>{
 const g=battle();g.p(1).active.energies=[card('metal')];g.p(0).active.damage=180;
 const client={model:'pass-model',decide:async obs=>{assert.ok(obs.candidates.some(c=>c.description.includes('淘金潮')));assert.ok(obs.candidates.every(c=>!('utility'in c)&&!('score'in c)));assert.equal(obs.recommendations,undefined);return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};}};const {r}=managed(t,g,client);
 await until(()=>g.s.current===0&&!r.busy);assert.equal(g.p(0).active.damage,180);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('结束回合')));assert.ok(!g.s.logs.some(l=>l.text.includes('策略校正')||l.text.includes('淘金潮弃掉')));
 assert.ok(!g.s.logs.filter(l=>l.text.includes('[AI决策')).some(l=>l.text.includes('strategy-')));
});

test('the fallback action cap never limits or replaces a healthy model decision',async t=>{
 const g=battle();g.p(1).active.energies=[card('metal')];let called=false;const {ai,r}=managed(t,g,{model:'pass-model',decide:async obs=>{called=true;assert.ok(obs.candidates.some(c=>c.description.includes('附着')));return {actionId:obs.candidates.find(c=>c.description==='结束回合').id};}});const e=ai.entries.get(r.code);e.turn='play:7';e.count=25;
 await until(()=>g.s.current===0&&!r.busy);assert.ok(called);assert.equal(g.p(0).active.damage,0);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('fallback search finds missing Metal instead of repeatedly fetching unrelated Energy',()=>{
 const g=battle(),spec={title:'大地容器：选择最多2张基本能量',min:0,max:2,options:['fire','dark','metal','water'].map(key=>({id:key,card:card(key)}))};
 assert.ok(fallbackAnswer(g,1,spec).includes('metal'));
 g.p(1).hand=[card('metal')];const obs=observation({game:g},1);assert.equal(obs.players[1].hand[0].energyType,'M');assert.equal(obs.cardRules.gholdengo.attacks[0].costText,'钢');
});

test('a useful bench attacker is preferred for retreat over an idle or weak active Pokemon',()=>{
 const g=battle();g.p(1).active=g.makeMon(card('galarMeowth'));g.p(1).active.energies=[card('lightning')];g.p(1).bench=[g.makeMon(card('gholdengo'))];g.p(1).bench[0].energies=[card('metal')];
 const options=[g.p(1).active,g.p(1).bench[0]].map(m=>({id:m.id,card:m.stack.at(-1),mon:m}));assert.deepEqual(fallbackAnswer(g,1,{title:'选择新的战斗宝可梦',min:1,max:1,options}),[g.p(1).bench[0].id]);
 const ranked=rankActions({game:g},1,legalActions({game:g,phase:'battle',busy:false},1));assert.ok(ranked.find(c=>c.action.type==='retreat').score>ranked.find(c=>c.action.type==='attack').score);
});

test('copied and borrowed attacks are explicit candidates with their own dynamic damage and validated costs',()=>{
 const g=battle();g.p(1).active=g.makeMon(card('mew'));g.p(1).active.energies=['grass','grass','grass'].map(card);let attacks=legalActions({game:g,phase:'battle',busy:false},1).filter(a=>a.type==='attack');assert.ok(attacks.some(a=>a.copyIndex===0));for(const a of attacks){assert.doesNotThrow(()=>g.check(a));assert.ok(attackPlan(g,1,a).damage>0);}
 g.p(1).active=g.makeMon(card('nZoroark'));g.p(1).active.energies=['dark','dark'].map(card);g.p(1).bench=[g.makeMon(card('nDarmanitan'))];attacks=legalActions({game:g,phase:'battle',busy:false},1).filter(a=>a.type==='attack');assert.equal(attacks.length,2);assert.ok(attacks.every(a=>a.nightId));for(const a of attacks){assert.doesNotThrow(()=>g.check(a));assert.doesNotThrow(()=>attackPlan(g,1,a));}
});

test('a healthy model can deliberately attach surplus Energy to Meowth without fallback scoring overriding the target',async t=>{
 const g=battle();g.p(1).hand=[card('fire')];const meowth=g.p(1).bench[0];let attached=false;
 const client={model:'independent-model',decide:async obs=>{assert.equal(obs.recommendations,undefined);if(obs.choice){assert.ok(obs.choice.options.every(o=>!('utility'in o)&&!('score'in o)));attached=true;return {ids:[obs.choice.options.find(o=>o.mon?.id===meowth.id).id]};}return {actionId:obs.candidates.find(c=>c.description===(attached?'结束回合':'附着 基本火能量')).id};}};
 const {r}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);assert.equal(meowth.energies.length,5);assert.equal(g.p(1).active.energies.length,0);assert.ok(!g.s.logs.some(l=>l.text.includes('策略校正')||l.text.includes('规则回退')));
});

test('the model chooses attack resource quantities, including overkill, and handles hidden prizes using masked options',async t=>{
 const g=battle();g.p(1).active.energies=[card('metal')];g.p(0).active.damage=180;let resources=false,prizes=false;
 const client={model:'resource-model',decide:async obs=>{if(obs.choice){if(obs.choice.title.includes('淘金潮')){resources=true;assert.equal(obs.choice.options.length,5);return {ids:obs.choice.options.map(o=>o.id)};}prizes=true;assert.ok(obs.choice.options.every(o=>o.card?.hidden&&!o.card?.key));return {ids:obs.choice.options.slice(0,obs.choice.min).map(o=>o.id)};}return {actionId:obs.candidates.find(c=>c.description.includes('淘金潮')).id};}};
 const {r}=managed(t,g,client);await until(()=>g.s.phase==='finished');await r.task;assert.ok(resources&&prizes);assert.ok(g.s.logs.some(l=>l.text.includes('淘金潮弃掉5张')));assert.equal(g.p(1).active.energies.length,1);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('legal model cancellation restores the staged card without being mistaken for a failed or invalid decision',async t=>{
 const g=battle(),tool=card('balloon');g.p(1).hand=[tool];let cancelled=false;
 const client={model:'cancel-model',decide:async obs=>{if(obs.choice){assert.ok(obs.allowedOperations.includes('cancel'));cancelled=true;return {operation:'cancel',ids:[]};}return {actionId:obs.candidates.find(c=>c.description===(cancelled?'结束回合':'使用 气球')).id};}};
 const {ai,r}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);assert.ok(g.p(1).hand.some(c=>c.id===tool.id));assert.ok(!g.p(1).active.tool);assert.equal(ai.entries.get(r.code).fallbackUntil,0);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('取消本次操作')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('the model can go back and change a damage-counter target before committing the allocation',async t=>{
 const g=battle();g.p(1).active=g.makeMon(card('dragapult'));g.p(1).active.energies=['fire','psychic'].map(card);g.p(0).bench=[g.makeMon(card('gholdengo')),g.makeMon(card('gholdengo'))];let wentBack=false;
 const client={model:'back-model',decide:async obs=>{if(!obs.choice)return {actionId:obs.candidates.find(c=>c.description.includes('幻影潜袭')).id};if(obs.choice.title.includes('分配几个')){assert.ok(obs.allowedOperations.includes('back'));if(!wentBack){wentBack=true;return {operation:'back',ids:[]};}return {ids:[obs.choice.options.find(o=>o.label.startsWith('6个')).id]};}return {ids:[obs.choice.options[wentBack?1:0].id]};}};
 const {r}=managed(t,g,client);await until(()=>g.s.current===0&&!r.busy);assert.ok(wentBack);assert.deepEqual(g.p(0).bench.map(m=>m.damage),[0,60]);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('返回上一步选择')));assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});

test('the model may choose second after winning initiative rather than the controller always choosing first',async t=>{
 const rooms=new Rooms();let initiative=false;
 const client={model:'initiative-model',decide:async obs=>{if(obs.phase==='initiative'){initiative=true;assert.ok(obs.ownDeck.cards.length);assert.equal(obs.opponentDeck,undefined);return {actionId:'second'};}return {actionId:(obs.candidates.find(c=>c.description==='准备完成')||obs.candidates.find(c=>c.description.startsWith('摆放'))).id};}};
 const ai=new AIPlayers(rooms,{client});t.after(()=>ai.close());const seat=ai.create('human',simple,simple),r=rooms.get(seat.code);r.coin=1;rooms.bump(r);await until(()=>r.game?.s.setupDone[1]);assert.ok(initiative);assert.equal(r.game.s.first,0);assert.ok(r.game.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('选择后攻')));
});

test('healthy model surrender remains a model choice and fallback never selects surrender',async t=>{
 const g=battle(),client={model:'concede-model',decide:async obs=>({actionId:obs.candidates.find(c=>c.description==='认输并结束对局').id})};
 const {r}=managed(t,g,client);await until(()=>g.s.phase==='finished');assert.equal(g.s.winner,0);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('认输')));
 const other=battle();assert.ok(rankActions({game:other},1,legalActions({game:other,phase:'battle',busy:false},1)).every(c=>!['concede','setupReturn'].includes(c.action.type)));
});
