import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {CARDS} from '../dist/data.js';
import {trainingActionFacts,trainingChoiceFacts,trainingMonProfile} from '../training/decision-facts.mjs';

function fixture(){
 const g=new Game(null,()=>.25),deck={name:'facts',list:{charmander:4,fire:56}};g.newGame(0,[deck,deck]);
 let serial=100;const card=key=>({key,id:`facts-${serial++}`});
 g.s.phase='play';g.s.turn=5;g.s.current=0;g.s.setupDone=[true,true];
 for(const p of g.s.players){p.turns=2;p.flags={};p.discard=[];p.prizes=Array(6).fill({hidden:true});p.bench=[];}
 const p=g.p(0);p.active=g.makeMon(card('gimmighoul'));p.active.born=1;p.active.damage=20;p.active.status='asleep';p.active.energies=[card('metal'),card('metal')];
 p.hand=['gholdengo','metal','metal','fire','balloon'].map(card);g.p(1).active=g.makeMon(card('charizard'));g.p(1).active.born=1;
 return {g,card};
}

test('evolution facts match actual HP, preserved damage/attachments, ability and attack preview without mutating the game',async()=>{
 const {g}=fixture(),p=g.p(),source=p.hand.find(c=>c.key==='gholdengo'),before=structuredClone(g.s),rng=()=>{throw Error('randomness used');};g.rng=rng;
 const facts=trainingActionFacts(g,0,{type:'play',id:source.id});assert.equal(facts.kind,'evolution');assert.equal(facts.options.length,1);
 const row=facts.options[0];assert.equal(row.before.maxHP,CARDS.gimmighoul.hp);assert.equal(row.after.maxHP,CARDS.gholdengo.hp);assert.equal(row.after.damage,20);assert.equal(row.after.energyCount,2);assert.equal(row.after.ability.usable,true);assert.equal(row.after.ability.knownDrawCount,2);
 assert.deepEqual(g.s,before);await g.act({type:'play',id:source.id},async spec=>[spec.options[0].id]);
 const actual=trainingMonProfile(g,0,g.p().active);assert.deepEqual(row.after,actual);assert.equal(row.after.attacks[0].damageUpperBound,g.previewAttack(0).targets[0].damage);assert.equal(g.p().active.status,null);
});

test('bench projections explicitly require switching and do not pretend a bench attack is immediately legal',()=>{
 const {g,card}=fixture(),p=g.p();const m=g.makeMon(card('gimmighoul'));m.born=1;m.energies=[card('metal'),card('metal')];p.bench.push(m);
 const row=trainingActionFacts(g,0,{type:'play',id:p.hand[0].id}).options.find(o=>o.targetId===m.id);
 assert.equal(row.after.active,false);assert.equal(row.after.attacks[0].usable,false);assert.equal(row.after.attacks[0].requiresSwitch,true);assert.equal(row.after.attacks[0].damageKnown,true);
});

test('energy projections account for the hand energy spent; balloon projections report retreat changes without choosing targets',()=>{
 const {g}=fixture(),p=g.p();p.active.status=null;
 const energy=p.hand.find(c=>c.key==='metal'),before=structuredClone(g.s),e=trainingActionFacts(g,0,{type:'play',id:energy.id}).options[0];
 assert.equal(e.after.energyCount,e.before.energyCount+1);assert.deepEqual(g.s,before);
 p.active.stack.push(p.hand[0]);
 const projected=trainingActionFacts(g,0,{type:'play',id:energy.id}).options[0];assert.equal(projected.after.attacks[0].handEnergyForDamage,projected.before.attacks[0].handEnergyForDamage-1);assert.equal(projected.after.attacks[0].damageUpperBound,projected.before.attacks[0].damageUpperBound-50);
 const balloon=p.hand.find(c=>c.key==='balloon'),tool=trainingActionFacts(g,0,{type:'play',id:balloon.id}).options[0];assert.ok(tool.after.retreatCost<tool.before.retreatCost);
});

test('projection facts never enumerate opposing hands, decks or prizes, or either deck/prize order',()=>{
 const {g}=fixture(),source=g.p().hand[0],before=trainingActionFacts(g,0,{type:'play',id:source.id});
 for(const [seat,p] of g.s.players.entries())for(const zone of ['deck','prizes',...(seat===1?['hand']:[])]){
  const length=p[zone].length;p[zone]=new Proxy([],{get(a,k){if(k==='length')return length;throw Error(`Hidden identity access: ${seat} ${zone}`);}});
 }
 assert.deepEqual(trainingActionFacts(g,0,{type:'play',id:source.id}),before);
});

test('rare-candy facts follow the selected evolution card across resource/target stages',()=>{
 const {g,card}=fixture(),p=g.p();p.active=g.makeMon(card('togepi'));p.active.born=1;p.active.status=null;
 const candy=card('candy'),evo=card('togekiss');p.hand.push(candy,evo);
 const root=trainingActionFacts(g,0,{type:'play',id:candy.id});assert.equal(root.options[0].after.cardKey,'togekiss');
 p.hand=p.hand.filter(c=>c.id!==candy.id);p.discard.push(candy);
 const context={seat:0,cardId:candy.id,cardKey:'candy',action:{type:'play',id:candy.id},selections:[{title:'神奇糖果：选择手中的2阶宝可梦',cards:['togekiss'],targets:[]}]};
 const spec={title:'神奇糖果：选择对应的基础宝可梦',options:[{id:p.active.id,mon:p.active}]};
 assert.deepEqual(trainingChoiceFacts(g,0,spec,context),root);
 assert.equal(trainingChoiceFacts(g,1,spec,context),null);
});
