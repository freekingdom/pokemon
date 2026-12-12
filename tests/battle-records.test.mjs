import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {Users} from '../server/users.mjs';
import {Battles} from '../server/battles.mjs';
import {Rooms} from '../server/rooms.mjs';
import {AIPlayers} from '../server/ai.mjs';
import {Game,def} from '../dist/engine.js';
import {BattleJournal} from '../dist/battle-records.js';
import {PracticeRecording} from '../dist/practice-recording.js';
import {trainingSamples} from '../server/battle-training.mjs';
const deck={id:'test',name:'训练数据测试',list:{charmander:4,fire:56}};
async function storage(t){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-recordings-')),file=path.join(dir,'users.json'),users=new Users(file);await users.ready;const battles=new Battles(users.storage);await battles.ready;t.after(async()=>{users.close();await rm(dir,{recursive:true,force:true});});return {users,battles,file};}
function game(){const g=new Game(null,()=>.25);g.newGame(0,[deck,deck]);return g;}
function memory(){const data=new Map();return {getItem:k=>data.get(k)||null,setItem:(k,v)=>data.set(k,v)};}
async function until(fn){const end=Date.now()+4000;while(!fn()){if(Date.now()>end)throw Error('recording timeout');await new Promise(r=>setTimeout(r,2));}}

test('new room archives preserve both initial hands, original decks, random tape and exact preparation edits',async t=>{
 const {battles}=await storage(t),rooms=new Rooms();rooms.battles=battles;const a=rooms.create('one'),b=rooms.join(a.code,'two'),r=rooms.get(a.code);rooms.selectDeck(r,0,deck);rooms.selectDeck(r,1,deck);rooms.initiative(r,r.coin,0);const first=battles.get(r.recordingId),initial=first.events[0];assert.equal(first.mode,'multiplayer');assert.equal(first.source,'server');assert.deepEqual(initial.state.players.map(p=>p.hand.length),[7,7]);assert.ok(initial.random.length>100);assert.ok(initial.cards.charmander);assert.ok(initial.setup.coinWinner===0||initial.setup.coinWinner===1);
 const replay=new Game(null,()=>initial.random.shift());replay.newGame(0,[deck,deck]);assert.deepEqual({...replay.s,logs:replay.s.logs.slice(-12)},initial.state);assert.deepEqual(replay.s.logs,initial.logs);
 const basic=r.game.p(1).hand.find(c=>def(c).kind==='pokemon');rooms.action(r,1,{type:'play',id:basic.id},r.setupRevisions[1]);rooms.action(r,1,{type:'setupReturn',id:basic.id},r.setupRevisions[1]);
 const record=battles.get(r.recordingId);assert.deepEqual(record.events.filter(e=>e.type==='action').map(e=>e.action.type),['play','setupReturn']);const before=record.events.find(e=>e.type==='action');assert.ok(before.observation.state.players[0].hand.every(c=>c.hidden));assert.equal(before.observation.state.players[0].deckList,undefined);assert.ok(!JSON.stringify(rooms.view(r,0)).includes('recordingId'));assert.equal(b.token.length,48);
});

test('practice uploads survive restart, are private, ordered and idempotent, and cannot masquerade as verified room data',async t=>{
 const {users,battles,file}=await storage(t),g=new Game(null,()=>.25),local=memory(),id=randomUUID(),owner='private-owner';let offline=true;
 const recorder=new PracticeRecording(g,{id,storage:local,key:'queue',request:async(route,body)=>{if(offline)throw Error('offline');return battles.practice(owner,body);}});g.newGame(0,[deck,deck]);recorder.journal.initial();await assert.rejects(recorder.flush(),/offline/);assert.equal(recorder.events.length,1);offline=false;await recorder.flush();assert.equal(recorder.events.length,0);
 const record=battles.get(id),original=record.events[0];assert.equal(record.source,'browser');assert.equal(record.mode,'practice');assert.deepEqual(await battles.practice(owner,{id,events:[original]}),{id,lastSeq:1,status:'active'});await assert.rejects(battles.practice('stranger',{id,events:[original]}),e=>e.status===403);
 const changed=structuredClone(original);changed.state.turn=9;await assert.rejects(battles.practice(owner,{id,events:[changed]}),e=>e.status===409);
 users.close();const reopened=new Users(file);await reopened.ready;const archive=new Battles(reopened.storage);await archive.ready;t.after(()=>reopened.close());assert.deepEqual(archive.get(id).events[0].state,record.events[0].state);
});

test('practice restoration flushes queued operations and marks interrupted resolutions instead of inventing initial hands',async t=>{
 const {battles}=await storage(t),g=game(),local=memory(),id=randomUUID(),request=async(route,body)=>battles.practice('owner',body);
 const first=new PracticeRecording(g,{id,storage:local,key:'queue',request});first.journal.initial(true);first.journal.begin(0,{type:'ready'});const saved=structuredClone(g.s);
 const restored=new PracticeRecording(new Game(saved),{id,storage:local,key:'queue',request});restored.resume();await restored.flush();const result=battles.get(id);assert.equal(result.initial_complete,0);assert.equal(result.status,'partial');assert.ok(result.events.some(e=>e.type==='action_result'&&e.outcome==='interrupted'));assert.equal(restored.journal.actionId,null);assert.deepEqual([...trainingSamples({...result,status:'finished'})],[]);
});

test('practice uploads rebuild player inputs rather than trusting a browser-supplied omniscient observation',async t=>{
 const {battles}=await storage(t),g=game(),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});journal.initial();journal.begin(0,{type:'concede'});events[1].observation.state=structuredClone(g.s);events[1].observation.injected='do not retain';g.finish(1,'测试完成');journal.result();await battles.practice('owner',{id:journal.id,events});const stored=battles.get(journal.id).events[1];assert.ok(stored.observation.state.players[1].hand.every(c=>c.hidden));assert.equal(stored.observation.state.players[1].deckList,undefined);assert.equal(stored.observation.injected,undefined);assert.equal((await battles.practice('owner',{id:journal.id,events})).lastSeq,3);
});

test('restart preserves archived room events and marks unfinished authoritative games as interrupted',async t=>{
 const {battles,users,file}=await storage(t),g=game(),id=battles.create({mode:'multiplayer',source:'server'}),journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});journal.initial();const before=battles.get(id);users.close();const next=new Users(file);await next.ready;const restored=new Battles(next.storage);await restored.ready;t.after(()=>next.close());const after=restored.get(id);assert.equal(after.status,'interrupted');assert.deepEqual(after.events,before.events);assert.deepEqual([...trainingSamples(after)],[]);
});

test('effect requests and answers preserve private audit cards but use masked option aliases for training',async t=>{
 const {battles}=await storage(t),g=game(),id=battles.create({mode:'ai',source:'server'}),journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});journal.initial();const hidden=g.p(1).hand[0];journal.begin(0,{type:'attack',index:0});const choice=journal.choice({title:'在不看正面的前提下选对手手牌',owner:0,options:[{id:hidden.id,card:hidden}],hidden:true,min:1,max:1});journal.answer([hidden.id],'model');journal.result();journal.begin(1,{type:'concede'});g.finish(0,'测试完成');journal.result();
 const record=battles.get(id),stored=record.events.find(e=>e.type==='choice');assert.equal(stored.spec.options[0].card.id,hidden.id);assert.equal(stored.observation.choice.options[0].card.hidden,true);assert.equal(stored.observation.choice.options[0].id,'o0');assert.equal(stored.observation.state.players[1].hand[0].key,undefined);assert.equal(choice.seq,stored.seq);
 const samples=[...trainingSamples(record,{includeModel:true})],sample=samples.find(s=>s.output.ids);assert.deepEqual(sample.output.ids,['o0']);assert.equal(sample.input.choice.options[0].card.key,undefined);assert.ok(!JSON.stringify(sample.input).includes(hidden.id));assert.equal(sample.input.state.players[1].deckList,undefined);assert.ok(samples.every(s=>!('owner_id'in s)&&!('participants_json'in s)));assert.equal([...trainingSamples(record)].some(s=>s.decisionSource==='model'),false);
});

test('cancelled, failed and unfinished actions are retained for audit and excluded from default training',async t=>{
 const {battles}=await storage(t),g=game(),id=battles.create({mode:'practice',source:'browser'}),journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});journal.initial();journal.begin(0,{type:'play',id:'cancelled'});journal.result('cancelled');journal.begin(0,{type:'play',id:'failed'});journal.result('failed');journal.begin(0,{type:'concede'});g.finish(1,'测试认输');journal.result();const record=battles.get(id),samples=[...trainingSamples(record)];assert.equal(samples.length,1);assert.equal(samples[0].output.action.type,'concede');assert.equal(samples[0].verified,false);assert.equal(samples[0].outcome.winner,1);assert.equal(record.events.filter(e=>e.type==='action').length,3);
});

test('a defending player may concede outside their turn and the recorded legal candidates still include that action',()=>{
 const g=game();g.s.phase='play';g.s.current=0;for(const p of g.s.players)p.active=g.makeMon(p.hand.find(c=>def(c).kind==='pokemon'));const events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});journal.begin(1,{type:'concede'});assert.deepEqual(events[0].observation.legalActions,[{type:'concede'}]);
});

test('AI games archive independent model and fallback sources without exposing stored full states through room views',async t=>{
 const {battles}=await storage(t),rooms=new Rooms();rooms.battles=battles;const ai=new AIPlayers(rooms,{client:{model:'offline',decide:async()=>{throw Error('offline');}}});t.after(()=>ai.close());const host=ai.create('human',deck,deck),r=rooms.get(host.code);r.coin=1;rooms.bump(r);await until(()=>r.game?.s.setupDone[1]);const record=battles.get(r.recordingId);assert.equal(record.mode,'ai');assert.ok(record.events.some(e=>e.type==='action'&&e.source==='fallback'));assert.ok(rooms.view(r,0).state.players[1].hand.every(c=>c.hidden));rooms.action(r,0,{type:'concede'},r.setupRevisions[0]);assert.equal(battles.get(r.recordingId).status,'finished');
});

test('event gaps and batch failures roll back atomically; runtime archive tables do not change users or personal decks',async t=>{
 const {battles,users}=await storage(t),before=users.storage.allUsers(),g=game(),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});journal.initial();journal.begin(0,{type:'ready'});const bad=structuredClone(events[1]);bad.seq=9;await assert.rejects(battles.practice('owner',{id:journal.id,events:[events[0],bad]}),e=>e.status===409);assert.equal(battles.list().length,0);assert.deepEqual(users.storage.allUsers(),before);assert.equal(users.storage.stmt('PRAGMA integrity_check').get().integrity_check,'ok');
});

test('a temporary result write failure does not hide game completion and retries the exact pending event',async t=>{
 const {battles}=await storage(t),rooms=new Rooms();rooms.battles=battles;const host=rooms.create('a');rooms.join(host.code,'b');const r=rooms.get(host.code);rooms.selectDeck(r,0,deck);rooms.selectDeck(r,1,deck);rooms.initiative(r,r.coin,0);const append=battles.append.bind(battles);let fail=true;battles.append=(id,events)=>{if(fail&&events[0].type==='action_result')throw Error('temporary write failure');return append(id,events);};
 const revision=r.revision;rooms.action(r,0,{type:'concede'},r.setupRevisions[0]);assert.equal(r.game.s.phase,'finished');assert.ok(r.revision>revision);assert.equal(r.errors[0].recording,true);assert.equal(r.journal.pending.length,1);assert.equal(battles.get(r.recordingId).status,'active');fail=false;rooms.flushRecordings(r);assert.equal(r.journal.pending.length,0);assert.equal(r.errors[0],null);assert.equal(battles.get(r.recordingId).status,'finished');
});

test('training and raw JSONL export read the configured SQLite file without creating or overwriting data',async t=>{
 const {battles,users}=await storage(t),g=game(),id=battles.create({mode:'multiplayer',source:'server'}),journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});journal.initial();journal.begin(0,{type:'concede'});g.finish(1,'测试完成');journal.result();
 const output=path.join(path.dirname(users.storage.file),'training.jsonl'),raw=path.join(path.dirname(users.storage.file),'raw.jsonl'),tool=new URL('../tools/export-battles.mjs',import.meta.url).pathname;
 execFileSync(process.execPath,[tool,'--database',users.storage.file,'--output',output]);const records=(await readFile(output,'utf8')).trim().split('\n').map(s=>JSON.parse(s));assert.equal(records.length,1);assert.equal(records[0].input.state.players[1].hand[0].key,undefined);assert.equal(records[0].verified,true);assert.equal(records[0].output.action.type,'concede');
 execFileSync(process.execPath,[tool,'--database',users.storage.file,'--output',raw,'--raw']);const audit=JSON.parse((await readFile(raw,'utf8')).trim());assert.equal(audit.events[0].state.players[1].hand.length,7);assert.ok(audit.events[0].state.players[1].hand[0].key);assert.throws(()=>execFileSync(process.execPath,[tool,'--database',users.storage.file,'--output',output],{stdio:'pipe'}));
});

test('Turo returning the active Pokemon records promotion choices and answers without sequence gaps in practice',async t=>{
 const {battles}=await storage(t),g=game(),local=memory();let serial=0;const card=key=>({key,id:`turo-trace-${serial++}`});Object.assign(g.s,{phase:'play',turn:4,current:0,setupDone:[true,true]});for(const p of g.s.players){p.active=g.makeMon(card('drakloakM2b'));p.bench=[g.makeMon(card('munkidoriM2b'))];p.flags={};p.turns=2;}const active=g.p().active,bench=g.p().bench[0];active.damage=40;active.energies=[card('psychic')];active.tool=card('balloon');g.p().hand=[card('turo')];
 const recorder=new PracticeRecording(g,{storage:local,key:'turo',request:(route,body)=>battles.practice('owner',body)});recorder.journal.initial();await recorder.flush();const action={type:'play',id:g.p().hand[0].id};await recorder.begin(0,action);
 await g.act(action,async spec=>{recorder.journal.choice(spec);await recorder.flush();const ids=[spec.options[0].id];recorder.journal.answer(ids);await recorder.flush();return ids;});recorder.journal.result();await recorder.flush();
 const trace=battles.get(recorder.id);assert.deepEqual(trace.events.map(e=>e.seq),[1,2,3,4,5,6,7]);assert.equal(g.p().active.id,bench.id);assert.ok(g.p().hand.some(c=>c.key==='drakloakM2b'));assert.ok(g.p().discard.some(c=>c.key==='psychic'));assert.ok(g.p().discard.some(c=>c.key==='balloon'));assert.equal(trace.events[5].state.players[0].active,null);assert.deepEqual(trace.events[5].observation.legalActions,[]);assert.equal(trace.initial_complete,1);
});
test('failed snapshot construction does not consume event numbers, random samples or new logs',()=>{
 const g=game(),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});journal.initial();g.rng();g.log('应保留的新日志');assert.throws(()=>journal.capture('choice',{spec:{uncloneable:()=>{}}}));assert.equal(journal.seq,1);const next=journal.capture('resume',{source:'rule'});assert.equal(next.seq,2);assert.equal(next.random.length,1);assert.ok(next.logs.some(l=>l.text==='应保留的新日志'));assert.equal(events.length,2);
});
test('a practice gap preserves the valid prefix and local suffix, then continues as an explicitly incomplete archive',async t=>{
 const {battles}=await storage(t),g=game(),local=memory(),warnings=[],request=(route,body)=>route.endsWith('/recover')?battles.recoverPractice('owner',body):battles.practice('owner',body),recorder=new PracticeRecording(g,{storage:local,key:'queue',request,onWarning:m=>warnings.push(m)});
 recorder.journal.initial();recorder.journal.begin(0,{type:'ready'});recorder.journal.seq++;recorder.journal.result('failed','旧版本漏掉事件');const id=recorder.id,knownState=structuredClone(g.s);await recorder.flush();assert.notEqual(recorder.id,id);assert.deepEqual(g.s,knownState);const old=battles.get(id),next=battles.get(recorder.id);assert.deepEqual(old.events.map(e=>e.type),['initial','action','interrupted']);assert.equal(old.initial_complete,0);assert.equal(old.status,'interrupted');assert.equal(next.initial_complete,0);assert.equal(next.events[0].setup.recoveredFrom,id);assert.equal(JSON.parse(local.getItem('queue:recovery:'+id)).events[0].seq,4);assert.equal(warnings.length,1);
 const action={type:'play',id:g.p().hand.find(c=>def(c).kind==='pokemon').id};await recorder.begin(0,action);await g.act(action,async s=>s.options.slice(0,s.min).map(o=>o.id));recorder.journal.result();await recorder.flush();assert.deepEqual(battles.get(recorder.id).events.map(e=>e.seq),[1,2,3]);assert.deepEqual([...trainingSamples({...battles.get(recorder.id),status:'finished'})],[]);
});
test('gap recovery retries an acknowledged-but-lost response idempotently across browser restoration',async t=>{
 const {battles}=await storage(t),g=game(),local=memory();let lose=true;const request=async(route,body)=>{if(route.endsWith('/recover')){const result=await battles.recoverPractice('owner',body);if(lose){lose=false;throw Error('response lost');}return result;}return battles.practice('owner',body);};
 const first=new PracticeRecording(g,{storage:local,key:'queue',request});first.journal.initial();await first.flush();const oldId=first.id;first.journal.seq++;first.journal.capture('resume',{source:'rule'});await assert.rejects(first.flush(),/response lost/);const pending=JSON.parse(local.getItem('queue')).recovery;
 const restored=new PracticeRecording(new Game(structuredClone(g.s)),{id:oldId,storage:local,key:'queue',request});await restored.flush();assert.equal(restored.id,pending.id);assert.equal(battles.list().length,2);assert.equal(battles.get(oldId).events.filter(e=>e.type==='interrupted').length,1);
 const aliased=new PracticeRecording(new Game(structuredClone(g.s)),{id:oldId,storage:local,key:'queue',request});assert.equal(aliased.id,pending.id);assert.equal(aliased.journal.seq,1);
});
test('a gap discovered after begin is recovered before the actual action is executed and receives a fresh action record',async t=>{
 const {battles}=await storage(t),g=game(),recorder=new PracticeRecording(g,{storage:memory(),key:'queue',request:(route,body)=>route.endsWith('/recover')?battles.recoverPractice('owner',body):battles.practice('owner',body)});recorder.journal.initial();await recorder.flush();recorder.journal.seq++;const action={type:'play',id:g.p().hand.find(c=>def(c).kind==='pokemon').id};await recorder.begin(0,action);assert.ok(recorder.journal.actionId);const trace=battles.get(recorder.id);assert.equal(trace.events[0].type,'partial_start');assert.deepEqual(trace.events[1].action,action);
});
test('recovery waits for effect completion, and ordinary network or content conflicts do not discard pending events',async t=>{
 const {battles}=await storage(t),g=game(),routes=[],recorder=new PracticeRecording(g,{storage:memory(),key:'queue',request:(route,body)=>{routes.push(route);return route.endsWith('/recover')?battles.recoverPractice('owner',body):battles.practice('owner',body);}});recorder.journal.initial();await recorder.flush();recorder.journal.seq++;recorder.journal.capture('resume',{source:'rule'});g.busy=true;await assert.rejects(recorder.flush(),e=>e.code==='RECORDING_SEQUENCE_GAP');assert.ok(!routes.some(r=>r.endsWith('/recover')));g.busy=false;await recorder.flush();assert.ok(routes.some(r=>r.endsWith('/recover')));
 const other=new PracticeRecording(game(),{storage:memory(),key:'conflict',request:async()=>{throw Object.assign(Error('同一编号内容冲突'),{status:409});}});other.journal.initial();const id=other.id;await assert.rejects(other.flush(),/内容冲突/);assert.equal(other.id,id);assert.equal(other.events.length,1);assert.equal(other.recovery,null);
});
test('practice recovery is owner-bound and all changes roll back when continuation creation fails',async t=>{
 const {battles,users}=await storage(t),g=game(),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});journal.initial();await battles.practice('owner',{id:journal.id,events});const next=new BattleJournal(g,{trackRandom:false}),event=next.initial(true,{recoveredFrom:journal.id}),body={previousId:journal.id,id:next.id,expectedSeq:2,event};await assert.rejects(battles.recoverPractice('other',body),e=>e.status===403);await assert.rejects(battles.recoverPractice('owner',{...body,expectedSeq:99}),e=>e.status===409);
 users.storage.db.exec("CREATE TRIGGER fail_continuation BEFORE INSERT ON battle_records WHEN NEW.initial_complete=0 BEGIN SELECT RAISE(ABORT,'cannot create continuation'); END;");await assert.rejects(battles.recoverPractice('owner',body),/cannot create continuation/);assert.equal(battles.get(journal.id).status,'active');assert.equal(battles.get(journal.id).initial_complete,1);assert.equal(battles.get(journal.id).events.length,1);
});
