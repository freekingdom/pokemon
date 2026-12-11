import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Writable} from 'node:stream';
import {Users} from '../server/users.mjs';
import {Battles} from '../server/battles.mjs';
import {Game} from '../dist/engine.js';
import {BattleJournal} from '../dist/battle-records.js';
import {archivePage,archiveFilters,exportSelection,streamArchiveExport,deleteArchives} from '../server/battle-admin.mjs';
import {createBattleAdmin,archiveEventLabel} from '../dist/battle-admin.js';
const deck={id:'test',name:'管理记录测试',list:{charmander:4,fire:56}};
async function fixture(t){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-battle-admin-')),users=new Users(path.join(dir,'users.json'));await users.ready;const battles=new Battles(users.storage);await battles.ready;t.after(async()=>{users.close();await rm(dir,{recursive:true,force:true});});return {users,battles,storage:users.storage};}
function record(battles,{mode='practice',name=deck.name,finished=true,source='human'}={}){const g=new Game(null,()=>.25),id=battles.create({mode,source:mode==='practice'?'browser':'server'}),journal=new BattleJournal(g,{id,onEvent:e=>battles.append(id,[e])});g.newGame(0,[{...deck,name},deck]);journal.initial();if(finished){journal.begin(0,{type:'concede'},source);g.finish(1,'测试结束');journal.result();}return id;}
class Download extends Writable{constructor(){super({highWaterMark:32});this.chunks=[];this.on('error',()=>{});}writeHead(status,headers){this.status=status;this.headers=headers;}_write(chunk,encoding,done){this.chunks.push(chunk.toString());done();}records(){return this.chunks.join('').trim().split('\n').filter(Boolean).map(s=>JSON.parse(s));}}

test('archive listing filters all three modes, searches literal wildcard text and paginates without duplicate rows',async t=>{
 const {battles,storage}=await fixture(t);for(let i=0;i<23;i++)record(battles,{mode:['practice','multiplayer','ai'][i%3],name:i===0?'literal_% deck':deck.name,finished:i!==1});
 const a=archivePage(storage,new URLSearchParams('pageSize=5')),b=archivePage(storage,new URLSearchParams('pageSize=5&page=2'));assert.equal(a.total,23);assert.equal(a.finished,22);assert.equal(a.eligible,22);assert.equal(a.battles.length,5);assert.ok(b.battles.every(r=>!a.battles.some(x=>x.id===r.id)));assert.ok(a.battles.every(r=>r.deck_a&&r.deck_b&&r.players.length===2));
 for(const mode of ['practice','multiplayer','ai'])assert.ok(archivePage(storage,new URLSearchParams({mode})).battles.every(r=>r.mode===mode));assert.equal(archivePage(storage,new URLSearchParams({q:'_%'})).total,1);assert.equal(archivePage(storage,new URLSearchParams('status=active')).total,1);assert.equal(archivePage(storage,new URLSearchParams('page=99')).battles.length,0);
});
test('invalid filters, identifiers and pagination fail before querying or streaming private records',async t=>{
 const {storage}=await fixture(t);for(const query of ['mode=bad','status=bad','page=0','pageSize=101','page=NaN','ids=../../bad','ids=','includeModel=yes','serverOnly=2'])assert.throws(()=>archivePage(storage,new URLSearchParams(query)),e=>e.status===400,query);assert.throws(()=>exportSelection(storage,new URLSearchParams('format=csv')),e=>e.status===400);assert.throws(()=>archiveFilters(new URLSearchParams({q:'x'.repeat(81)})),e=>e.status===400);
});
test('streamed exports honor filtered and selected scopes, use player projections and distinguish raw hidden audit data',async t=>{
 const {battles,storage}=await fixture(t),practice=record(battles),ai=record(battles,{mode:'ai',source:'model'});record(battles,{mode:'multiplayer',finished:false});const trained=new Download();await streamArchiveExport(trained,storage,new URLSearchParams('mode=practice'),async()=>{});assert.equal(trained.status,200);assert.match(trained.headers['Content-Disposition'],/attachment.*\.jsonl/);assert.equal(trained.records().length,1);assert.equal(trained.records()[0].battleId,practice);assert.ok(trained.records()[0].input.state.players[1].hand.every(c=>c.hidden));assert.equal(trained.records()[0].verified,false);
 const model=new Download();await streamArchiveExport(model,storage,new URLSearchParams({ids:ai,includeModel:'1',serverOnly:'1'}),async()=>{});assert.equal(model.records().length,1);assert.equal(model.records()[0].decisionSource,'model');assert.equal(model.records()[0].verified,true);
 const raw=new Download();await streamArchiveExport(raw,storage,new URLSearchParams({ids:practice,format:'raw'}),async()=>{});assert.equal(raw.records().length,1);assert.ok(raw.records()[0].events[0].state.players[1].hand[0].key);assert.equal(exportSelection(storage,new URLSearchParams('serverOnly=1')).total,2);
});
test('export client disconnects close their read connection without blocking later archive writes',async t=>{
 const {battles,storage}=await fixture(t);record(battles);const response=new Download();response._write=function(chunk,encoding,done){this.destroy();done();};await streamArchiveExport(response,storage,new URLSearchParams('format=raw'),async()=>{});assert.ok(record(battles));assert.equal(archivePage(storage,new URLSearchParams()).total,2);
});
function uiFixture(){const handlers={},feedback={textContent:''},app={innerHTML:'',addEventListener:(name,fn)=>handlers[name]=fn,querySelector:selector=>app.innerHTML.includes('data-archive-page')?(selector==='[data-archive-feedback]'?feedback:{}):null};let user={id:'one',role:'admin'};const calls=[],downloads=[],result={battles:[{id:'11111111-1111-4111-8111-111111111111',mode:'practice',source:'browser',started_at:'2026-12-11T00:00:00Z',status:'finished',last_seq:3,initial_complete:1,deck_a:'<img src=x onerror=bad()>',deck_b:'B',players:['A','B'],winner:1}],total:1,finished:1,eligible:1,page:1,pageSize:20};let next=async()=>result;
 let confirmation=async()=>false;const confirmations=[],mutations=[];const ui=createBattleAdmin({app,header:()=>'',getUser:()=>user,request:async(url,body)=>{calls.push(url);if(body)mutations.push({url,body});return next(url,body);},confirmDialog:async(...args)=>{confirmations.push(args);return confirmation(...args);},onUnauthorized:()=>{user=null;},download:url=>downloads.push(url)});const click=dataset=>handlers.click({target:{closest:()=>({dataset:{archive:dataset.cmd,...dataset}})}});return {ui,app,handlers,feedback,calls,downloads,result,click,confirmations,mutations,setConfirm:value=>{confirmation=typeof value==='function'?value:async()=>value;},setUser:value=>{user=value;},setNext:value=>{next=value;}};}
test('admin listing escapes uploaded text, links all modes and exports selected records through authenticated routes',async()=>{
 const f=uiFixture();await f.ui.show();assert.match(f.app.innerHTML,/练习/);assert.match(f.app.innerHTML,/双人对战/);assert.match(f.app.innerHTML,/人机对战/);assert.ok(f.app.innerHTML.includes('&lt;img'));assert.ok(!f.app.innerHTML.includes('<img src=x'));
 const id=f.result.battles[0].id;f.handlers.change({target:{matches:s=>s==='[data-archive-select]',checked:true,dataset:{archiveSelect:id}}});assert.match(f.app.innerHTML,/导出所选（1）/);f.setNext(async()=>({total:1,eligible:1}));await f.click({cmd:'export-selected'});assert.equal(f.downloads.length,1);const p=new URL(f.downloads[0],'http://local').searchParams;assert.equal(p.get('ids'),id);assert.equal(p.get('mode'),null);assert.equal(p.get('format'),'training');
});
test('non-admin users and late responses after navigation never render or download archived private data',async()=>{
 const f=uiFixture();f.setUser({id:'ordinary',role:'user'});await f.ui.show();assert.equal(f.calls.length,0);f.setUser({id:'one',role:'admin'});let release;f.setNext(()=>new Promise(resolve=>{release=resolve;}));const pending=f.ui.show();f.ui.reset();f.app.innerHTML='another screen';release(f.result);await pending;assert.equal(f.app.innerHTML,'another screen');
});
test('empty or incomplete export scopes give a visible message instead of starting an unusable download',async()=>{
 const f=uiFixture();await f.ui.show();f.setNext(async()=>({total:1,eligible:0}));await f.click({cmd:'export-filter'});assert.equal(f.downloads.length,0);assert.match(f.feedback.textContent,/没有可导出/);
});
test('detail shows saved target choices, tolerates missing optional log data and exports the exact open battle',async()=>{
 const f=uiFixture();await f.ui.show();f.handlers.change({target:{matches:s=>s==='[data-archive-option]',type:'checkbox',checked:true,dataset:{archiveOption:'serverOnly'}}});
 const game=new Game(null,()=>.25);game.newGame(0,[deck,deck]);const state=structuredClone(game.s),id=f.result.battles[0].id;
 const events=[{seq:1,type:'initial',state,cards:{},source:'rule'},{seq:2,type:'choice',seat:0,state,source:'rule',spec:{title:'选择目标 <script>',min:1,max:1,options:[{id:'chosen',label:'真实目标'},{id:'other',label:'其他目标'}]}},{seq:3,type:'choice_answer',seat:0,state,source:'human',choiceSeq:2,answer:['chosen']}];
 f.setNext(async()=>({...f.result.battles[0],events}));await f.click({cmd:'detail',id});assert.match(f.app.innerHTML,/双方初始手牌与牌表/);await f.click({cmd:'step',step:1});await f.click({cmd:'tab',tab:'decision'});assert.match(f.app.innerHTML,/&lt;script&gt;/);assert.match(f.app.innerHTML,/class="chosen"><span>✓ 真实目标/);assert.ok(!f.app.innerHTML.includes('<script>'));
 f.setNext(async()=>({total:1,eligible:1}));await f.click({cmd:'export-one-raw'});const p=new URL(f.downloads[0],'http://local').searchParams;assert.equal(p.get('ids'),id);assert.equal(p.get('format'),'raw');assert.equal(p.get('serverOnly'),null);
 assert.equal(archiveEventLabel({type:'action',state}), '操作');
});

test('deletion permanently removes selected archives and their events from all modes, without deleting other battles',async t=>{
 const {battles,storage}=await fixture(t),ids=['practice','multiplayer','ai'].map(mode=>record(battles,{mode})),kept=record(battles);
 assert.throws(()=>deleteArchives(storage,{ids:[ids[0],'bad']}),e=>e.status===400);assert.equal(archivePage(storage,new URLSearchParams()).total,4);
 assert.deepEqual(deleteArchives(storage,{ids:[...ids,ids[0]]}),{deleted:3});assert.equal(archivePage(storage,new URLSearchParams()).total,1);assert.equal(exportSelection(storage,new URLSearchParams()).total,1);assert.equal(storage.db.prepare('SELECT COUNT(*) AS n FROM battle_events WHERE battle_id<>?').get(kept).n,0);assert.equal(battles.get(kept).events.length,3);for(const id of ids)assert.throws(()=>battles.get(id),e=>e.status===404);assert.equal(deleteArchives(storage,{ids}).deleted,0);
 for(const ids of [undefined,[],['bad'],Array(201).fill(kept)])assert.throws(()=>deleteArchives(storage,{ids}),e=>e.status===400);assert.equal(battles.get(kept).events.length,3);
});
test('deletion markers and event removal roll back together if SQLite rejects a batch',async t=>{
 const {battles,storage}=await fixture(t),a=record(battles),b=record(battles);storage.db.exec("CREATE TRIGGER fail_archive_delete BEFORE DELETE ON battle_records BEGIN SELECT RAISE(ABORT,'test failure'); END;");assert.throws(()=>deleteArchives(storage,{ids:[a,b]}),/test failure/);assert.equal(archivePage(storage,new URLSearchParams()).total,2);assert.equal(storage.db.prepare('SELECT COUNT(*) AS n FROM battle_deletions').get().n,0);assert.equal(battles.get(a).events.length,3);
});
test('deleted practice cannot be resurrected by retries, and a live journal continues without retaining new private events',async t=>{
 const {battles,storage}=await fixture(t),g=new Game(null,()=>.25),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});g.newGame(0,[deck,deck]);journal.initial();await battles.practice('owner',{id:journal.id,events});deleteArchives(storage,{ids:[journal.id]});
 assert.equal((await battles.practice('owner',{id:journal.id,events})).deleted,true);await assert.rejects(battles.practice('other',{id:journal.id,events}),e=>e.status===403);assert.throws(()=>battles.create({id:journal.id,mode:'practice',source:'browser'}),e=>e.status===409);
 journal.begin(0,{type:'concede'});g.finish(1,'结束');journal.result();const response=await battles.practice('owner',{id:journal.id,events:events.slice(1)});assert.equal(response.lastSeq,3);assert.equal(response.deleted,true);
 const game=new Game(null,()=>.25),id=battles.create({mode:'ai',source:'server'}),live=new BattleJournal(game,{id,onEvent:e=>battles.append(id,[e])});game.newGame(0,[deck,deck]);live.initial();deleteArchives(storage,{ids:[id]});live.begin(0,{type:'concede'});game.finish(1,'继续对战');live.result();assert.equal(live.pending.length,0);assert.equal(archivePage(storage,new URLSearchParams()).total,0);assert.equal(storage.db.prepare('SELECT COUNT(*) AS n FROM battle_events').get().n,0);
 const restarted=new Battles(storage);await restarted.ready;assert.equal(restarted.deleted(journal.id).owner_id,'owner');assert.equal((await restarted.practice('owner',{id:journal.id,events})).deleted,true);
});
test('single and selected deletion require confirmation, target exact IDs and refresh an emptied last page',async()=>{
 const f=uiFixture();await f.ui.show();const id=f.result.battles[0].id;assert.match(f.app.innerHTML,/删除记录/);await f.click({cmd:'delete-one',id});assert.equal(f.mutations.length,0);assert.match(f.confirmations[0][1],/无法恢复/);
 f.handlers.change({target:{matches:s=>s==='[data-archive-select]',checked:true,dataset:{archiveSelect:id}}});assert.match(f.app.innerHTML,/删除所选（1）/);await f.click({cmd:'next'});f.setConfirm(true);f.setNext(async(url,body)=>url==='admin/battles/delete'?{deleted:body.ids.length}:{...f.result,total:0,finished:0,eligible:0,battles:[]});await f.click({cmd:'delete-selected'});assert.deepEqual(f.mutations,[{url:'admin/battles/delete',body:{ids:[id]}}]);assert.match(f.app.innerHTML,/第 1 \/ 1 页/);assert.match(f.app.innerHTML,/删除所选（0）/);assert.match(f.feedback.textContent,/已永久删除 1 局/);
});
test('deletion confirmations that resolve after navigation or a user change cannot send a destructive request',async()=>{
 const f=uiFixture();await f.ui.show();let finish;f.setConfirm(()=>new Promise(resolve=>{finish=resolve;}));const pending=f.click({cmd:'delete-one',id:f.result.battles[0].id});f.ui.reset();f.setUser({id:'other',role:'admin'});f.app.innerHTML='other page';finish(true);await pending;assert.equal(f.mutations.length,0);assert.equal(f.app.innerHTML,'other page');
});
