import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,top} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {candidateFacts} from '../server/ai-decisions.mjs';
import {evolutionFacts} from '../server/ai-evolution.mjs';
import {observation,compactObservation} from '../server/ai-observation.mjs';

const deck={id:'evolution-test',name:'进化预览测试',list:{charmander:4,fire:56}};
let serial=0;const card=key=>({key,id:`evolution-${serial++}`});
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);Object.assign(g.s,{phase:'play',turn:4,current:1,setupDone:[true,true],logs:[]});
 for(const p of g.s.players){p.active=g.makeMon(card('gimmighoul'));p.active.born=-1;p.bench=[];p.hand=[];p.discard=[];p.deck=[card('metal'),card('water'),card('fire')];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=2;p.flags={};}
 g.p(0).active=g.makeMon(card('drakloakM2b'));g.p().active.energies=[card('metal')];g.p().hand=['gholdengo','fire','metal','metal'].map(card);return g;
}
const facts=g=>evolutionFacts(g,1,g.p().hand.find(c=>c.key==='gholdengo'));
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('evolution test did not progress');await new Promise(resolve=>setTimeout(resolve,2));}}

test('reported Gholdengo opportunity includes HP, draw ability, paid costs and all current hand-Energy damage amounts',async()=>{
 const g=battle(),before=structuredClone(g.s),preview=facts(g),pair=preview.options[0],attack=pair.after.attacks[0];
 assert.equal(pair.before.remainingHP,70);assert.equal(pair.after.remainingHP,260);assert.equal(pair.remainingHPChange,190);assert.equal(pair.after.ability.name,'嘉奖硬币');assert.equal(pair.after.ability.canUseNow,true);assert.equal(pair.after.ability.cardsDrawnNow,2);assert.equal(attack.printedCost,'M');assert.equal(attack.energyCosts[0].energySatisfied,true);assert.equal(attack.canUseNow,true);assert.equal(attack.maxDiscardableBasicEnergy,3);
 assert.deepEqual(attack.damageByDiscardCount.map(r=>[r.discardCount,r.damage,r.knockOut]),[[0,0,false],[1,50,false],[2,100,true],[3,150,true]]);assert.match(preview.scope,/不假定抽到新牌/);assert.deepEqual(g.s,before);
 const evo=g.p().hand[0],id=g.p().active.id;await g.act({type:'play',id:evo.id},async()=>[id]);assert.equal(g.maxHP(g.p().active),pair.after.maxHP);assert.equal(g.p().active.energies.length,1);assert.equal(g.previewAttack(0,g.p().hand.filter(c=>def(c).basic).slice(0,2).map(c=>c.id)).targets[0].damage,100);
});

test('each legal active or bench evolution target has separate HP, ability and attack availability facts',()=>{
 const g=battle(),bench=g.makeMon(card('gimmighoul'));bench.born=-1;bench.damage=10;g.p().bench=[bench];const options=facts(g).options;
 assert.deepEqual(options.map(o=>o.targetId),[g.p().active.id,bench.id]);assert.deepEqual(options.map(o=>o.zone),['active','bench']);assert.equal(options[1].after.remainingHP,250);assert.equal(options[1].after.ability.cardsDrawnNow,1);assert.equal(options[1].after.attacks[0].canUseNow,false);assert.match(options[1].after.attacks[0].unavailableReason,/备战区/);assert.equal(options[1].after.attacks[0].preview,undefined);
});

test('evolution retains damage, Energy, tools and ability-use flags while removing statuses and attack restrictions',async()=>{
 const g=battle(),p=g.p(),m=p.active;m.damage=40;m.tool=card('braveryCharm');m.status='asleep';m.poisoned=true;m.burned=true;m.attackBlockedTurn=g.s.turn;m.used=g.s.turn;const pair=facts(g).options[0];
 assert.equal(pair.before.maxHP,120);assert.equal(pair.before.remainingHP,80);assert.equal(pair.after.maxHP,260);assert.equal(pair.after.remainingHP,220);assert.equal(pair.damageRetained,40);assert.equal(pair.after.ability.canUseNow,false);assert.equal(pair.after.attacks[0].canUseNow,true);
 const c=p.hand[0];await g.act({type:'play',id:c.id},async()=>[m.id]);assert.equal(p.active.damage,40);assert.equal(p.active.status,null);assert.equal(p.active.poisoned,false);assert.equal(p.active.burned,false);assert.equal(p.active.used,g.s.turn);assert.equal(p.active.tool.key,'braveryCharm');assert.equal(g.maxHP(p.active)-p.active.damage,pair.after.remainingHP);
});

test('ability suppression and missing typed Energy are respected after evolution',()=>{
 const g=battle();g.opp().active=g.makeMon(card('flutterMane'));let after=facts(g).options[0].after;assert.equal(after.ability.name,'嘉奖硬币');assert.equal(after.ability.effective,false);assert.equal(after.ability.canUseNow,false);assert.match(after.ability.unavailableReason,/暗夜振翼/);
 g.opp().active=g.makeMon(card('drakloakM2b'));g.p().active.energies=[card('water')];after=facts(g).options[0].after;assert.equal(after.attacks[0].energyCosts[0].energySatisfied,false);assert.deepEqual(after.attacks[0].energyCosts[0].missing,['M']);assert.equal(after.attacks[0].canUseNow,false);assert.equal(after.attacks[0].preview,undefined);
});

test('a direct HP drop that would KO the evolved Pokemon does not promise usable attacks or abilities',()=>{
 const g=battle(),m=g.makeMon(card('snorunt'));m.born=-1;m.tool=card('braveryCharm');m.damage=100;g.p().active=m;g.p().hand=[card('froslass')];const pair=evolutionFacts(g,1,g.p().hand[0]).options[0];
 assert.ok(pair.before.remainingHP>0);assert.equal(pair.after.maxHP,90);assert.equal(pair.after.remainingHP,0);assert.equal(pair.after.ability.canUseNow,false);assert.ok(pair.after.attacks.every(a=>!a.canUseNow));
});

test('on-evolution searches and attachments are described without inventing their hidden resources',()=>{
 const g=battle(),m=g.makeMon(card('charmander'));m.stack.push(card('charmeleon'));m.born=-1;g.p().active=m;g.p().hand=[card('charizard')];const pair=evolutionFacts(g,1,g.p().hand[0]).options[0];
 assert.equal(pair.onEvolutionEffect.name,'烈炎支配');assert.match(pair.onEvolutionEffect.note,/未假定检索或附能结果/);assert.ok(pair.after.attacks[0].energyCosts[0].missing.length);assert.equal(pair.after.attacks[0].canUseNow,false);assert.equal(pair.after.attacks[0].preview,undefined);assert.equal(m.energies.length,0);
});

test('Rare Candy previews all legal card/target pairs and deduplicates identical evolution copies',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('ralts'));p.active.born=-1;const bench=g.makeMon(card('charmander'));bench.born=-1;p.bench=[bench];p.hand=['candy','gardevoir','charizard','charizard'].map(card);const candy=p.hand[0],preview=evolutionFacts(g,1,candy);
 assert.equal(preview.options.length,2);const fire=preview.options.find(o=>o.evolutionCardKey==='charizard');assert.equal(fire.evolutionCardIds.length,2);assert.equal(fire.targetId,bench.id);assert.equal(fire.after.maxHP,330);assert.equal(fire.after.attacks[0].canUseNow,false);
 await g.act({type:'play',id:candy.id},async spec=>spec.title.includes('手中的2阶')?[fire.evolutionCardIds[0]]:spec.title.includes('对应的基础')?[bench.id]:[]);assert.equal(top(bench).name,'喷火龙ex');assert.equal(g.maxHP(bench),fire.after.maxHP);assert.equal(p.hand.filter(c=>c.key==='charizard').length,1);
});

test('illegal evolution timing produces no comparison or fake legal candidate',()=>{
 const g=battle(),c=g.p().hand[0];g.p().turns=1;assert.equal(evolutionFacts(g,1,c),null);g.p().turns=2;g.p().active.born=g.s.turn;assert.equal(evolutionFacts(g,1,c),null);g.p().active.born=-1;g.p().active.evolved=g.s.turn;assert.equal(evolutionFacts(g,1,c),null);assert.equal(candidateFacts(g,{type:'play',id:c.id},1).directEffect.evolutionComparison,undefined);
});

test('Eevee ex evolution exceptions and modified Energy costs use the actual engine rules',()=>{
 const g=battle(),m=g.makeMon(card('eeveeEx'));m.born=-1;m.energies=['fire','water','lightning'].map(card);m.tool=card('sparklingCrystal');g.p().active=m;g.p().hand=[card('flareon')];const pair=evolutionFacts(g,1,g.p().hand[0]).options[0];
 assert.equal(pair.after.name,'火伊布ex');const attack=pair.after.attacks[1];assert.equal(attack.printedCost,'RWL');assert.ok(attack.energyCosts.every(c=>c.cost.length===2));assert.ok(attack.energyCosts.some(c=>c.energySatisfied));assert.equal(attack.canUseNow,true);
});

test('Reversal Energy is re-evaluated after stage changes and borrowed attacks remain factual variants',()=>{
 const g=battle(),m=g.makeMon(card('grookey'));m.born=-1;m.energies=[card('reversal')];g.opp().prizes.pop();g.p().active=m;g.p().hand=[card('thwackey')];const after=evolutionFacts(g,1,g.p().hand[0]).options[0].after;assert.ok(after.attacks.some(a=>a.energyCosts.some(c=>c.energySatisfied)));
 const n=g.makeMon(card('nZorua'));n.born=-1;n.energies=['dark','dark'].map(card);g.p().active=n;g.p().bench=[g.makeMon(card('nReshiram'))];g.p().hand=[card('nZoroark')];const attack=evolutionFacts(g,1,g.p().hand[0]).options[0].after.attacks[0];assert.equal(attack.printedCost,'DD');assert.equal(attack.canUseNow,true);assert.equal(attack.variants.length,g.nightOptions().length);assert.ok(attack.variants.every(v=>v.canUseNow&&v.preview));
});

test('evolution target selection retains comparisons through choice alias compaction',async()=>{
 const g=battle(),p=g.p(),c=p.hand[0],id=p.active.id;let checked=false;
 await g.act({type:'play',id:c.id},async spec=>{const obs=observation({game:g},1,spec),compact=compactObservation(obs);checked=true;assert.equal(compact.choice.evolutionComparison.options[0].targetId,id);assert.equal(compact.choice.evolutionComparison.options[0].after.remainingHP,260);assert.equal(compact.choice.options[0].monId,id);return [id];});assert.equal(checked,true);
});

test('same-name evolution prints are distinguished using the selected action rather than guessed from the choice title',()=>{
 const g=battle(),m=g.makeMon(card('charmander'));m.born=-1;g.p().active=m;g.p().hand=['charmeleon','charmeleon151'].map(card);const selected=g.p().hand[1],spec={title:'选择进化为火恐龙的宝可梦',owner:1,min:1,max:1,options:[{id:m.id,card:m.stack[0],mon:m}]};
 assert.equal(observation({game:g},1,spec).choice.evolutionComparison,undefined);const obs=observation({game:g},1,spec,{action:{type:'play',id:selected.id}});assert.equal(obs.choice.evolutionComparison.options[0].after.cardKey,'charmeleon151');
});

test('evolution preview never scans hidden zones, calls RNG or mutates the real game',()=>{
 const g=battle(),p=g.p(),known=structuredClone({hand:p.hand,active:p.active,logs:g.s.logs}),hidden=items=>new Proxy(items,{get(a,k){if(k==='length')return a.length;throw Error('hidden identity read: '+String(k));}});let rng=0;g.rng=()=>{rng++;throw Error('RNG used');};p.deck=hidden([card('colressTenacity'),card('nZoroark')]);p.prizes=hidden([card('metal')]);g.opp().hand=hidden([card('cipher')]);g.opp().deck=hidden([card('candy')]);g.opp().prizes=hidden([card('fire')]);
 const preview=facts(g);assert.equal(preview.options[0].after.ability.cardsDrawnNow,2);assert.equal(preview.options[0].after.attacks[0].maxDiscardableBasicEnergy,3);assert.ok(!JSON.stringify(preview).includes('colressTenacity'));assert.equal(rng,0);assert.deepEqual({hand:p.hand,active:p.active,logs:g.s.logs},known);
});

test('evolution damage includes engine weakness modifiers rather than treating printed damage as final damage',()=>{
 const g=battle();g.opp().active=g.makeMon(card('froslass'));const attack=facts(g).options[0].after.attacks[0];assert.equal(attack.damageByDiscardCount[1].damage,100);assert.equal(attack.damageByDiscardCount[1].knockOut,true);
});

test('a healthy model may still skip legal evolution and choose the basic Pokemon attack without an override',async t=>{
 const g=battle(),p=g.p();let calls=0;const rooms=new Rooms(),ai=new AIPlayers(rooms,{client:{model:'autonomous-evolution',decide:async obs=>{
  calls++;if(obs.choice)return {ids:[]};const candidate=obs.candidates.find(c=>c.cardKey==='gholdengo');assert.equal(candidate.directEffect.evolutionComparison.options[0].after.attacks[0].damageByDiscardCount[2].damage,100);return {actionId:obs.candidates.find(c=>c.description.includes('使用招式小使者')).id};
 }},report:()=>{}}),host=ai.create('human',deck,deck),r=rooms.get(host.code);r.game=g;r.phase='battle';t.after(()=>ai.close());rooms.bump(r);
 await until(()=>g.s.current===0&&!r.busy);assert.equal(calls,2);assert.equal(top(p.active).name,'索财灵');assert.ok(p.hand.some(c=>c.key==='gholdengo'));assert.equal(r.errors[1],null);assert.ok(!g.s.logs.some(l=>l.text.includes('规则回退')));
});
