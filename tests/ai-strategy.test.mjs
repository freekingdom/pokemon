import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {attackPlan,attachmentValue,bestAttachment} from '../server/ai-tactics.mjs';
import {legalActions,rankActions,fallbackAnswer,correctAnswer,observation} from '../server/ai-policy.mjs';
let serial=0;const card=key=>({key,id:`strategy-${serial++}`});
const simple={id:'simple',name:'策略验证',list:{charmander:4,fire:56}};
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0,[simple,DECKS.find(d=>d.id==='preset-gholdengo')]);Object.assign(g.s,{phase:'play',turn:7,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gholdengo'));p.bench=[];p.hand=[];p.discard=[];p.deck=[card('fire'),card('grass'),card('water')];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}
 g.p(1).bench=[g.makeMon(card('galarMeowth'))];g.p(1).bench[0].energies=['lightning','dark','fire','water'].map(card);g.p(1).hand=['metal','fire','dark','water','lightning'].map(card);return g;
}
async function until(fn){const deadline=Date.now()+4000;while(!fn()){if(Date.now()>deadline)throw Error('strategy did not progress');await new Promise(r=>setTimeout(r,2));}}
function managed(t,g,client){const rooms=new Rooms(),ai=new AIPlayers(rooms,{client}),host=ai.create('human',simple,simple),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);return {rooms,ai,r};}

test('the reported Meowth position prioritizes Metal for Gholdengo and rejects further off-type overattachment',()=>{
 const g=battle(),p=g.p(1),meowth=p.bench[0],metal=p.hand[0],fire=p.hand[1],before=structuredClone(g.s);
 assert.equal(attachmentValue(g,1,meowth,fire),0);assert.ok(attachmentValue(g,1,p.active,metal)>attachmentValue(g,1,meowth,metal));assert.equal(bestAttachment(g,1,fire),0);
 const spec={title:'将基本钢能量附着给哪只宝可梦？',min:1,max:1,options:[p.active,meowth].map(m=>({id:m.id,card:m.stack.at(-1),mon:m}))},context={cardId:metal.id};
 assert.deepEqual(fallbackAnswer(g,1,spec,context),[p.active.id]);assert.deepEqual(correctAnswer(g,1,spec,[meowth.id],context).ids,[p.active.id]);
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

test('a model repeatedly asking to pass is corrected into a damaging attack, and model/correction provenance is public without hand disclosures',async t=>{
 const g=battle();g.p(1).active.energies=[card('metal')];const client={model:'pass-model',decide:async obs=>({actionId:obs.candidates.find(c=>c.description==='结束回合').id})};const {r}=managed(t,g,client);
 await until(()=>g.s.current===0&&!r.busy);assert.equal(g.p(0).active.damage,250);assert.ok(g.s.logs.some(l=>l.text.includes('千问模型')&&l.text.includes('策略校正')&&l.text.includes('有效攻击')));assert.ok(g.s.logs.some(l=>l.text.includes('淘金潮弃掉5张')));
 assert.ok(!g.s.logs.filter(l=>l.text.includes('[AI决策')).some(l=>l.text.includes('strategy-')));
});

test('the per-turn action cap still attacks before ending instead of silently passing',async t=>{
 const g=battle();g.p(1).active.energies=[card('metal')];const {ai,r}=managed(t,g,{model:'unused',decide:async()=>assert.fail('budget should use a local attack')});const e=ai.entries.get(r.code);e.turn='play:7';e.count=24;
 await until(()=>g.s.current===0&&!r.busy);assert.ok(g.p(0).active.damage>0);assert.ok(g.s.logs.some(l=>l.text.includes('规则策略')&&l.text.includes('本回合攻击')));
});

test('fallback search finds missing Metal instead of repeatedly fetching unrelated Energy',()=>{
 const g=battle(),spec={title:'大地容器：选择最多2张基本能量',min:0,max:2,options:['fire','dark','metal','water'].map(key=>({id:key,card:card(key)}))};
 assert.ok(fallbackAnswer(g,1,spec).includes('metal'));assert.ok(correctAnswer(g,1,spec,['fire','dark']).ids.includes('metal'));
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
