import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {choiceGroups,choicePosition} from '../dist/choices.js';
let uid=90000;const card=key=>({key,id:'choice-'+uid++});
function field(){const g=new Game(null,()=>0.4);g.newGame(0);g.s.phase='play';g.s.turn=5;g.s.current=0;for(const p of g.s.players){p.turns=3;p.flags={};p.active=g.makeMon(card('dreepy'));p.bench=[g.makeMon(card('dreepy')),g.makeMon(card('budew'))];}return g;}

test('Energy attachment distinguishes identical active and bench Pokemon and still attaches to the chosen instance',async()=>{
 const g=field(),p=g.p(),energy=card('psychic'),target=p.bench[0];p.hand=[energy];target.energies=[card('fire')];
 await g.act({type:'play',id:energy.id},async spec=>{
  assert.deepEqual(spec.options.map(o=>o.field),[{owner:0,zone:'active',slot:0},{owner:0,zone:'bench',slot:1},{owner:0,zone:'bench',slot:2}]);
  const groups=choiceGroups(spec.options,spec.owner);assert.deepEqual(groups.map(g=>g.title),['我方战斗场','我方备战区']);assert.equal(groups[0].items.length,1);assert.equal(groups[1].items.length,2);
  assert.equal(choicePosition(spec.options[1]),'备战位 1');assert.equal(choicePosition(spec.options[2]),'备战位 2');return [target.id];
 });
 assert.equal(p.active.energies.length,0);assert.deepEqual(target.energies.map(c=>c.key),['fire','psychic']);
});
test('custom field selectors infer actual side and bench slot without changing option IDs or original click indices',async()=>{
 const g=field(),o=g.opp(),options=[o.bench[1],o.active,o.bench[0]].map(m=>({id:m.id,card:m.stack.at(-1),label:'目标'}));
 const ids=await g.pick(async spec=>{
  const groups=choiceGroups(spec.options,spec.owner);assert.deepEqual(groups.map(g=>g.title),['对方战斗场','对方备战区']);assert.equal(groups[0].items[0].index,1);assert.deepEqual(groups[1].items.map(e=>e.index),[0,2]);assert.equal(groups[1].items[0].option.field.slot,2);return [groups[0].items[0].option.id];
 },'选择对手目标',options);assert.deepEqual(ids,[o.active.id]);assert.equal(options.some(o=>o.field),false);
 // A promotion decision belongs to the defending player, so its bench is "my" bench.
 await g.pickMon(async spec=>{assert.equal(choiceGroups(spec.options,spec.owner)[0].title,'我方备战区');return [o.bench[0].id];},'补位',o.bench,1);
});
test('hand and deck searches remain ungrouped; filtering field targets preserves their real bench positions',async()=>{
 const g=field();await g.pickCards(async spec=>{assert.equal(choiceGroups(spec.options,spec.owner),null);return [];},'检索',g.p().deck,0,1);
 await g.pickMon(async spec=>{assert.equal(spec.options[0].field.slot,2);assert.equal(choiceGroups(spec.options,spec.owner)[0].title,'我方备战区');return [spec.options[0].id];},'只选第二个备战位',[g.p().bench[1]]);
});
