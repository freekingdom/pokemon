import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,ActionCancelled,top} from '../dist/engine.js';
let nextId=0;
const card=key=>({key,id:`cancel-${nextId++}`});
const first=spec=>spec.options.slice(0,spec.min).map(o=>o.id);
function battle(){
 let seed=7;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0);
 Object.assign(g.s,{phase:'play',turn:5,current:0});
 for(const p of g.s.players){p.active=g.makeMon(card('charmander'));p.active.born=1;p.bench=[g.makeMon(card('pidgey'))];p.hand=[];p.discard=[];p.deck=[card('fire'),card('grass'),card('pidgeot')];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}
 return g;
}
async function cancelAt(g,action,step){
 const snapshot=structuredClone(g.s);let calls=0;
 await assert.rejects(g.act(action,async spec=>{assert.equal(spec.canCancel,true,spec.title);return calls++===step?null:first(spec);}),ActionCancelled);
 assert.equal(calls,step+1);assert.deepEqual(g.s,snapshot);assert.equal(g.busy,false);assert.equal(g.pendingAction,null);
 g.check(action);
}
test('Kieran can be cancelled both at effect selection and at the subsequent switch target',async()=>{
 for(const step of [0,1]){const g=battle(),c=card('kieran');g.p().hand=[c];await cancelAt(g,{type:'play',id:c.id},step);assert.equal(g.p().flags.supporter,undefined);assert.equal(g.p().discard.length,0);}
 const g=battle(),c=card('kieran');g.p().hand=[c];await cancelAt(g,{type:'play',id:c.id},0);
 await g.act({type:'play',id:c.id},async spec=>spec.title.includes('选择效果')?['damage']:first(spec));
 assert.equal(g.p().flags.supporter,true);assert.equal(g.p().flags.bonus,30);assert.equal(g.p().hand.length,0);
});
test('energy, tool and evolution target cancellation restores the exact hand and field',async()=>{
 for(const key of ['grass','tm','charmeleon']){const g=battle(),c=card(key);g.p().hand=[c];await cancelAt(g,{type:'play',id:c.id},0);assert.equal(top(g.p().active).name,'小火龙');}
});
test('retreat can be cancelled at either target or energy cost without consuming retreat',async()=>{
 for(const step of [0,1]){const g=battle();g.p().active.energies=[card('fire'),card('grass')];await cancelAt(g,{type:'retreat'},step);}
});
test('Ultra Ball can cancel its cost; opening the deck commits its card and discarded costs',async()=>{
 const g=battle(),c=card('ultra');g.p().hand=[c,card('grass'),card('fire')];await cancelAt(g,{type:'play',id:c.id},0);
 let searches=0;await g.act({type:'play',id:c.id},async spec=>{
  if(spec.title.includes('必须弃掉')){assert.equal(spec.canCancel,true);return first(spec);}
  assert.equal(spec.canCancel,false);return searches++===0?null:[];
 });assert.equal(searches,2);assert.equal(g.p().discard.length,3);assert.equal(g.p().hand.length,0);
});
test('Rare Candy can cancel after selecting the evolution but before selecting its target',async()=>{
 const g=battle(),c=card('candy');g.p().hand=[c,card('charizard')];await cancelAt(g,{type:'play',id:c.id},1);
});
test('Munkidori cancellation at the final target restores ability usage and all damage',async()=>{
 const g=battle(),m=g.makeMon(card('munkidori'));g.p().bench=[m];m.energies=[card('dark')];g.p().active.damage=20;
 await cancelAt(g,{type:'ability',id:m.id},2);
});
test('revealed deck cards and coin results cannot be cancelled to replay the action',async()=>{
 const g=battle(),m=g.makeMon(card('drakloak'));g.p().bench=[m];let calls=0;
 await g.act({type:'ability',id:m.id},async spec=>{assert.equal(spec.canCancel,false);return calls++===0?null:first(spec);});
 assert.equal(calls,2);assert.equal(m.used,g.s.turn);assert.equal(g.p().hand.length,1);
 const hammer=card('hammer');g.p().hand=[hammer];g.opp().active.energies=[card('fire')];let flips=0;g.rng=()=>{flips++;return 0;};let targets=0;
 await g.act({type:'play',id:hammer.id},async spec=>{assert.equal(spec.canCancel,false);return targets++===0?null:first(spec);});
 assert.equal(flips,1);assert.equal(g.opp().active.energies.length,0);
});
test('Turo target may cancel; mandatory promotion after returning the active cannot',async()=>{
 const g=battle(),c=card('turo');g.p().hand=[c];await cancelAt(g,{type:'play',id:c.id},0);
 let calls=0;await g.act({type:'play',id:c.id},async spec=>{assert.equal(spec.canCancel,calls===0);return calls++===1?null:first(spec);});
 assert.equal(calls,3);assert.equal(top(g.p().active).name,'波波');assert.equal(g.p().flags.supporter,true);
});
