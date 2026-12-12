import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Game,ActionCancelled,inPlay} from '../dist/engine.js';
import {BattleJournal,recordingObservation} from '../dist/battle-records.js';
import {PracticeRecording} from '../dist/practice-recording.js';
import {Users} from '../server/users.mjs';
import {Battles} from '../server/battles.mjs';
import {Rooms} from '../server/rooms.mjs';

// Exercise the actual practice uploader and authoritative room choice/answer path.
// In particular, choices may be recorded while either or both active slots are empty.
function fixture(seat){
 let serial=0;const card=key=>({key,id:`switch-audit-${serial++}`});
 const g=new Game({version:1,phase:'play',turn:4,first:seat,current:seat,setupDone:[true,true],stadium:null,winner:null,reason:'',logs:[],players:[]},()=>.25);
 const mon=key=>g.makeMon(card(key));
 for(let i=0;i<2;i++)g.s.players.push({name:`audit-${i}`,deckList:{},deckId:null,deck:Array.from({length:12},()=>card('fire')),hand:[],discard:[],prizes:Array.from({length:6},()=>card('fire')),active:mon(i===seat?'drakloakM2b':'charizard'),bench:[mon('mew')],turns:2,mulligans:0,flags:{}});
 return {g,card,mon,p:g.p(),o:g.opp(),play:key=>{const c=card(key);g.p().hand.push(c);return {type:'play',id:c.id};}};
}
const first=spec=>spec.options.slice(0,spec.min).map(o=>o.id);
const scenarios=[];
function scenario(name,setup){scenarios.push({name,setup});}
for(const key of ['switch','boss','catcher','prime','kieran'])scenario(key,({p,o,play})=>{
 const own=p.active.id,theirs=o.active.id,next=p.bench[0].id,opponentNext=o.bench[0].id;if(key==='catcher')o.prizes.pop();
 return {action:play(key),choose:s=>s.options.some(o=>o.id==='switch')?['switch']:first(s),verify:g=>{if(['switch','prime','kieran'].includes(key)){assert.equal(g.p().active.id,next);assert.ok(g.p().bench.some(m=>m.id===own));}if(['boss','catcher','prime'].includes(key)){assert.equal(g.opp().active.id,opponentNext);assert.ok(g.opp().bench.some(m=>m.id===theirs));}}};
});
for(const heads of [true,false])scenario(`pokemonCatcher ${heads?'heads':'tails'}`,({g,o,play})=>{g.rng=()=>heads?.25:.75;const target=(heads?o.bench[0]:o.active).id;return {action:play('pokemonCatcher'),verify:g=>assert.equal(g.opp().active.id,target),choices:heads?1:0};});
scenario('jet attachment switches without retreating',({p,play})=>{const id=p.bench[0].id;return {action:play('jet'),choose:s=>[id],verify:g=>{assert.equal(g.p().active.id,id);assert.equal(g.p().active.energies[0].key,'jet');assert.ok(!g.p().flags.retreated);}};});
scenario('rapid Vernier switches before its energy-transfer choice',({p,card,play})=>{p.active.energies=[card('grass'),card('psychic')];return {action:play('ironLeaves'),choose:s=>s.options.some(o=>o.id==='yes')?['yes']:s.options.map(o=>o.id),verify:g=>{assert.equal(g.p().active.stack.at(-1).key,'ironLeaves');assert.equal(g.p().active.energies.length,2);},choices:2};});
scenario('hyper Blower has the opponent choose and discards Iron Bundle',({p,o,mon,card})=>{const m=mon('ironBundle'),id=o.bench[0].id;m.energies=[card('water')];m.tool=card('balloon');p.bench.push(m);return {action:{type:'ability',id:m.id},verify:g=>{assert.equal(g.opp().active.id,id);assert.ok(!inPlay(g.p()).some(x=>x.id===m.id));assert.ok(g.p().discard.some(c=>c.key==='ironBundle'));},choiceOwner:'opponent'};});
scenario('subjugating Chains switches and poisons the new active',({p,mon})=>{p.bench=[mon('pecharunt'),mon('nZorua')];const ability=p.bench[0].id,id=p.bench[1].id;return {action:{type:'ability',id:ability},verify:g=>{assert.equal(g.p().active.id,id);assert.equal(g.p().active.poisoned,true);}};});
for(const select of [true,false])scenario(`Ditto transformation ${select?'selected':'declined'}`,({p,mon,card})=>{p.active=mon('ditto');p.active.energies=[card('psychic')];p.turns=1;p.deck.unshift(card('ironBundle'));return {action:{type:'ability',id:p.active.id},choose:s=>select?[s.options[0].id]:[],verify:g=>{assert.equal(g.p().active.stack.at(-1).key,select?'ironBundle':'ditto');if(select)assert.ok(g.p().discard.some(c=>c.key==='ditto'));}};});
for(const free of [false,true])scenario(`retreat ${free?'free':'paid'}`,({p,card})=>{const target=p.bench[0].id;p.active.energies=[card('psychic')];if(free)p.active.tool=card('balloon');return {action:{type:'retreat'},verify:g=>{assert.equal(g.p().active.id,target);assert.equal(g.p().flags.retreated,true);assert.equal(g.p().discard.filter(c=>c.key==='psychic').length,free?0:1);},choices:2};});
scenario('cancel a staged switch, then continue recording',({g,play})=>{const before=structuredClone(g.s),action=play('switch');return {action,choose:()=>null,outcome:'cancelled',verify:g=>{assert.equal(g.p().active.id,before.players[g.s.current].active.id);assert.ok(g.p().hand.some(c=>c.id===action.id));assert.ok(!g.p().discard.some(c=>c.id===action.id));}};});
scenario('Turo returns a bench evolution stack and preserves the active',({p,mon,card,play})=>{const id=p.active.id,target=mon('charmander');p.bench=[target];target.stack.push(card('charmeleon'),card('charizard'));target.energies=[card('psychic')];target.tool=card('balloon');return {action:play('turo'),choose:()=>[target.id],verify:g=>{assert.equal(g.p().active.id,id);assert.ok(!g.p().bench.length);for(const key of ['charmander','charmeleon','charizard'])assert.ok(g.p().hand.some(c=>c.key===key));for(const key of ['psychic','balloon'])assert.ok(g.p().discard.some(c=>c.key===key));}};});
scenario('Turo removes the last Pokemon and records the finished result',({p,play})=>{p.bench=[];return {action:play('turo'),verify:g=>{assert.equal(g.s.phase,'finished');assert.equal(g.p().active,null);assert.equal(g.s.winner,1-g.s.current);}};});
scenario('Turo removes the sole Tera, trims Area Zero bench, then promotes',({g,p,mon,card,play})=>{p.active=mon('ogerpon');p.bench=Array.from({length:6},()=>mon('mew'));g.s.stadium={card:card('areaZero'),owner:g.s.current,usedTurn:-1};return {action:play('turo'),verify:g=>{assert.ok(g.p().active);assert.equal(g.p().bench.length,4);assert.ok(g.p().discard.some(c=>c.key==='mew'));},emptySeat:'self',choices:3};});
for(const target of ['self','opponent','both'])scenario(`cursed Blast promotion ${target}`,({p,o,mon,card})=>{
 const m=mon('dusclops');if(target==='opponent')p.bench.push(m);else p.active=m;
 if(target!=='self'){o.active=mon('charmander');o.active.damage=20;}m.energies=[card('psychic')];
 return {action:{type:'ability',id:m.id},verify:g=>{assert.ok(g.p().active);assert.ok(g.opp().active);assert.ok(g.p().discard.some(c=>c.key==='dusclops'));},emptySeat:target==='opponent'?'opponent':target==='both'?'both':'self'};
});
scenario('attack KO, Exp Share transfer, prizes and opponent promotion',({p,o,mon,card})=>{p.active=mon('dipplin');p.active.energies=[card('grass')];p.bench=Array.from({length:5},()=>mon('grookey'));o.active=mon('charmander');o.active.energies=[card('fire')];o.bench[0].tool=card('expShare');const next=o.bench[0].id;return {action:{type:'attack',index:0},choose:s=>s.title.includes('学习装置')?[s.options[0].id]:first(s),verify:g=>{const opponent=g.s.players[1-g.s.first];assert.equal(opponent.active.id,next);assert.equal(opponent.active.energies[0].key,'fire');assert.equal(g.s.players[g.s.first].prizes.length,5);},emptySeat:'opponent'};});
scenario('Festival KO promotion keeps the second attack in the same turn',({g,p,o,mon,card})=>{p.active=mon('dipplin');p.active.energies=[card('grass')];p.bench=Array.from({length:5},()=>mon('grookey'));o.active=mon('charmander');g.s.stadium={card:card('grounds'),owner:g.s.current,usedTurn:-1};return {action:{type:'attack',index:0},verify:g=>{assert.equal(g.s.current,g.s.first);assert.equal(g.p().flags.combo,true);assert.equal(g.opp().active.stack.at(-1).key,'mew');},emptySeat:'opponent',secondAttack:true};});
scenario('Technical Machine devolution causes an active KO and promotion',({p,o,card})=>{p.active.energies=[card('fire')];p.active.tool=card('tmDevo');o.active.stack.unshift(card('charmander'));o.active.damage=100;return {action:{type:'attack',index:99},verify:g=>{const opponent=g.s.players[1-g.s.first];assert.equal(opponent.active.stack.at(-1).key,'mew');assert.ok(opponent.hand.some(c=>c.key==='charizard'));assert.ok(opponent.discard.some(c=>c.key==='charmander'));},emptySeat:'opponent'};});
scenario('poison checkup KOs both active Pokemon before both owners promote',({p,o,mon})=>{p.active=mon('charmander');o.active=mon('charmander');for(const x of [p,o]){x.active.damage=60;x.active.poisoned=true;}return {action:{type:'end'},verify:g=>{assert.ok(g.s.players.every(x=>x.active.stack.at(-1).key==='mew'));assert.ok(g.s.players.every(x=>x.prizes.length===5));},emptySeat:'both'};});
scenario('freezing Curtain checkup forces active replacement',({p,mon})=>{p.active=mon('mew');p.active.damage=170;p.bench.push(mon('froslass'));return {action:{type:'end'},verify:g=>{assert.equal(g.s.players[g.s.first].active.stack.at(-1).key,'mew');assert.ok(g.s.players[g.s.first].discard.some(c=>c.key==='mew'));},emptySeat:'self'};});
scenario('preparation returns an active Pokemon before selecting a new one',({g,p,mon})=>{g.s.phase='setup';g.s.setupDone=[false,false];p.active=mon('charmander');return {action:{type:'setupReturn',id:p.active.id},verify:g=>assert.equal(g.p().active,null),setupReplace:true};});

function assertTrace(record,g,startSeat,spec){
 const events=record.events;assert.deepEqual(events.map(e=>e.seq),Array.from({length:events.length},(_,i)=>i+1));assert.equal(record.last_seq,events.length);assert.equal(record.initial_complete,1);
 assert.equal(events.at(-1).type,'action_result');assert.equal(events.at(-1).outcome,spec.outcome||'completed');
 const state=structuredClone(g.s);state.logs=state.logs.slice(-12);assert.deepEqual(events.at(-1).state,state);
 const choices=events.filter(e=>e.type==='choice'),answers=events.filter(e=>e.type==='choice_answer');assert.equal(choices.length,answers.length);if(spec.choices!==undefined)assert.equal(choices.length,spec.choices);
 for(const choice of choices){const answer=answers.find(e=>e.choiceSeq===choice.seq);assert.ok(answer);assert.equal(answer.seat,choice.seat);assert.equal(answer.actionId,choice.actionId);assert.deepEqual(answer.observation.legalActions,[]);assert.deepEqual(choice.observation.legalActions,[]);}
 if(spec.choiceOwner==='opponent')assert.ok(choices.every(e=>e.seat===1-startSeat));
 if(spec.emptySeat)assert.ok(answers.some(e=>spec.emptySeat==='both'?e.state.players.every(p=>!p.active):!e.state.players[spec.emptySeat==='self'?startSeat:1-startSeat].active),'must actually record a transient empty active slot');
 for(const e of events.filter(e=>e.observation)){const p=e.observation.state.players[1-e.seat];assert.ok(p.hand.every(c=>c.hidden));assert.equal(p.deckList,undefined);assert.ok(e.observation.state.players.every(p=>p.deck.every(c=>c.hidden)));}
}

for(const mode of ['practice','multiplayer','ai'])test(`${mode}: return, switch and promotion recording audit`,async t=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-switch-recordings-')),users=new Users(path.join(dir,'users.json'));await users.ready;const battles=new Battles(users.storage);await battles.ready;t.after(async()=>{users.close();await rm(dir,{recursive:true,force:true});});
 for(const scenario of scenarios)await t.test(scenario.name,async()=>{
  const seat=mode==='ai'?1:0,fixtureState=fixture(seat),{g}=fixtureState,spec=scenario.setup(fixtureState),choose=spec.choose||first;
  // A synthetic but internally consistent starting position; no real user data is read.
  for(const p of g.s.players){const cards=[...p.hand,...p.deck,...p.discard,...p.prizes,...inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])])];p.deckList={};for(const c of cards)p.deckList[c.key]=(p.deckList[c.key]||0)+1;}
  let run,id;
  if(mode==='practice'){
   const data=new Map(),storage={getItem:k=>data.get(k)||null,setItem:(k,v)=>data.set(k,v)},recorder=new PracticeRecording(g,{storage,key:'queue',request:(route,body)=>{assert.equal(route,'recordings/practice','a valid effect must never need gap recovery');return battles.practice('audit-owner',body);}});id=recorder.id;recorder.journal.initial();await recorder.flush();
   run=async(action,select=choose)=>{const start=g.s.current;await recorder.begin(start,action);let outcome='completed';try{await g.act(action,async choice=>{recorder.journal.choice(choice);await recorder.flush();const answer=select(choice);recorder.journal.answer(answer);await recorder.flush();return answer;});}catch(e){if(!(e instanceof ActionCancelled))throw e;outcome='cancelled';}recorder.journal.result(outcome);await recorder.flush();assert.equal(recorder.events.length,0);assert.equal(recorder.journal.pending.length,0);};
  }else{
   const rooms=new Rooms(),host=rooms.create('audit-a');rooms.join(host.code,'audit-b');const r=rooms.get(host.code);Object.assign(r,{phase:'battle',game:g,mode});rooms.battles=battles;id=battles.create({mode,source:'server',participants:r.players});r.journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});r.journal.initial();
   run=async(action,select=choose)=>{const start=g.s.current,source=mode==='ai'?'model':'human';rooms.action(r,start,action,g.s.phase==='setup'?r.setupRevisions[start]:r.revision,source);let count=0;while(r.busy){assert.ok(++count<100,'effect did not finish');await new Promise(resolve=>setImmediate(resolve));if(r.pending){const pending=r.pending,selected=select(pending.spec),wire=selected===null?null:selected.map(id=>pending.ids[pending.spec.options.findIndex(o=>o.id===id)]);rooms.answer(r,pending.spec.owner,pending.id,wire,source);}}await r.task;if(r.errors[start])assert.equal(r.errors[start].cancelled,true,r.errors[start].message);assert.equal(r.journal.pending.length,0);};
  }
  await run(spec.action);spec.verify(g);assertTrace(battles.get(id),g,seat,spec);
  if(spec.secondAttack){await run({type:'attack',index:0});assert.equal(g.s.current,1-seat);assertTrace(battles.get(id),g,seat,{});}
  if(spec.setupReplace){const card=g.p().hand[0];await run({type:'play',id:card.id});assert.ok(g.p().active);assertTrace(battles.get(id),g,seat,{});}
  // A completed effect must not poison the next action's legal-action snapshot either.
  if(g.s.phase!=='finished'){await run({type:'concede'});assert.equal(battles.get(id).status,'finished');assertTrace(battles.get(id),g,seat,{});}
 });
});

test('legal-action snapshots tolerate either missing active slot during mandatory resolution',()=>{
 for(const own of [true,false])for(const opposing of [true,false]){
  const {g,p,o}=fixture(0);if(!own)p.active=null;if(!opposing)o.active=null;
  // Bench Mew and an active Mew exercise copy expansion, not just ordinary attacks.
  if(own)p.active=g.makeMon({key:'mew',id:'active-mew'});
  const before=structuredClone(g.s),input=recordingObservation(g,0);if(!own||!opposing)assert.ok(input.legalActions.every(a=>a.type!=='attack'));assert.deepEqual(g.s,before);
 }
});
