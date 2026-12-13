import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def} from '../dist/engine.js';
import {rankActions,legalActions,fallbackAnswer,numericChoiceValue,choiceScores} from '../server/ai-policy.mjs';
import {returnTargetValue,recoveryValue} from '../server/ai-tactics.mjs';

let serial=0;const card=key=>({key,id:`fallback-resource-${serial++}`});
function battle(){
 const g=new Game(null,()=>.25),deck={id:'fixture',name:'资源回退测试',list:{charmander:4,fire:56}};g.newGame(0,[deck,deck]);
 Object.assign(g.s,{phase:'play',turn:8,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gholdengo'));p.bench=[];p.hand=[];p.discard=[];p.turns=4;p.flags={};p.prizes=Array.from({length:6},()=>card('fire'));}
 return g;
}
const ranked=g=>rankActions({game:g},1,legalActions({game:g,phase:'battle'},1));
const options=cards=>cards.map((c,i)=>({id:`o${i}`,card:c,label:def(c).name}));

test('fallback does not return a healthy armed Gholdengo before its attack, and never reads hidden opposing hands to value Turo',()=>{
 const g=battle(),p=g.p(1);p.active.energies=[card('metal')];p.bench=[g.makeMon(card('gholdengo'))];p.bench[0].damage=10;p.hand=['turo','fire','lightning'].map(card);
 const rows=ranked(g);assert.ok(rows.find(r=>r.action.type==='attack').score>rows.find(r=>r.action.id===p.hand[0].id).score);
 assert.ok(returnTargetValue(g,1,p.active)<0);p.active.damage=100;
 g.p(0).hand=new Proxy([],{get(a,k){if(k==='length')return 8;throw Error('hidden hand read');}});
 assert.doesNotThrow(()=>returnTargetValue(g,1,p.active));
});

test('fallback recovers missing Metal, then arms the active Gholdengo before investing Water or Dark in a benched Munkidori',async()=>{
 const g=battle(),p=g.p(1);p.active.damage=70;p.bench=[g.makeMon(card('munkidori'))];p.bench[0].energies=[card('psychic')];p.hand=['superretrieval','water','dark','arven','pad'].map(card);p.discard=['metal','lightning','grass','fire'].map(card);
 const recovery=p.hand[0];assert.equal(ranked(g)[0].action.id,recovery.id);
 await g.act({type:'play',id:recovery.id},async spec=>fallbackAnswer(g,1,{...spec,options:options(spec.options.map(o=>o.card))},{action:{type:'play',id:recovery.id}}).map(id=>spec.options[Number(id.slice(1))].id));
 const metal=p.hand.find(c=>c.key==='metal');assert.ok(metal);assert.ok(p.hand.some(c=>c.key==='water'));assert.equal(p.hand.filter(c=>def(c).basic).length,6);
 assert.equal(ranked(g)[0].action.id,metal.id);
 const spec={title:'将基本钢能量附着给哪只宝可梦？',min:1,max:1,options:[p.active,...p.bench].map((m,i)=>({id:`o${i}`,card:m.stack.at(-1),mon:m}))};
 assert.deepEqual(fallbackAnswer(g,1,spec,{cardId:metal.id}),['o0']);
});

test('fallback protects attack ammunition and the missing typed Energy when choosing discard costs',()=>{
 const g=battle(),p=g.p(1);p.hand=['metal','water','arven','pad','gholdengo'].map(card);p.active=g.makeMon(card('gimmighoul'));
 const spec={title:'高级球：弃掉另外2张手牌',min:2,max:2,options:options(p.hand)},chosen=fallbackAnswer(g,1,spec);
 assert.ok(chosen.every(id=>!['metal','water','gholdengo'].includes(spec.options.find(o=>o.id===id).card.key)));
 p.active=g.makeMon(card('gholdengo'));assert.ok(choiceScores(g,1,spec).filter(r=>['metal','water'].includes(r.o.card.key)).every(r=>r.score<0));
});

test('fallback refuses net-negative Energy recovery when it cannot unlock an attack, and recovers the full eligible quantity',()=>{
 const g=battle(),p=g.p(1);p.flags.energy=true;p.hand=['superretrieval','water','dark'].map(card);p.discard=[card('metal')];assert.ok(recoveryValue(g,1,p.hand[0])<0);
 const spec={title:'超级能量回收：回收最多4张基本能量（本次费用不可选）',min:0,max:4,options:options(['metal','grass','water','dark','fire'].map(card))};assert.equal(fallbackAnswer(g,1,spec).length,4);
 spec.title='能量回收：选择最多2张基本能量';spec.max=2;assert.equal(fallbackAnswer(g,1,spec).length,2);
});

test('numeric choice aliases preserve damage-counter quantities instead of treating o0, o1, o2 as equal',async()=>{
 const g=battle(),p=g.p(1),m=g.makeMon(card('munkidori'));p.bench=[m];m.energies=[card('dark')];p.active.damage=80;
 let quantity;
 await g.act({type:'ability',id:m.id},async spec=>{
  const aliased={...spec,options:spec.options.map((o,i)=>({...o,id:`o${i}`}))},answer=fallbackAnswer(g,1,aliased);if(spec.title.includes('数量')){quantity=answer;assert.equal(numericChoiceValue(aliased.options[2]),3);}
  return answer.map(id=>spec.options[Number(id.slice(1))].id);
 });
 assert.deepEqual(quantity,['o2']);assert.equal(p.active.damage,50);assert.equal(g.p(0).active.damage,30);
 assert.equal(numericChoiceValue({id:'o9',label:'3个（30伤害）'}),3);assert.equal(numericChoiceValue({id:'3',card:card('fire')}),null);
});

test('fallback attack resource choices use enough Energy for a knockout under aliased target IDs',()=>{
 const g=battle(),p=g.p(1);p.active.energies=[card('metal')];p.hand=['metal','water','fire','dark'].map(card);g.p(0).active=g.makeMon(card('dipplin'));
 const spec={title:'淘金潮：选择弃掉的基本能量',min:0,max:4,options:options(p.hand)},ids=fallbackAnswer(g,1,spec,{action:{type:'attack',id:p.active.id,index:0}});assert.equal(ids.length,2);assert.ok(!ids.includes('o0'));
});
