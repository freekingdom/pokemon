import {createHash,randomUUID} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {AuthError} from './account-model.mjs';
import {recordingObservation} from '../dist/battle-records.js';
import {Game} from '../dist/engine.js';
import {isDeepStrictEqual} from 'node:util';
import {CARDS} from '../dist/data.js';

const check=(ok,msg,status=400)=>{if(!ok)throw new AuthError(msg,status);};
const uuid=id=>typeof id==='string'&&/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(id);
const schema=`CREATE TABLE IF NOT EXISTS battle_recording_schema(version INTEGER PRIMARY KEY CHECK(version=1)) STRICT;
INSERT OR IGNORE INTO battle_recording_schema VALUES(1);
CREATE TABLE IF NOT EXISTS battle_records(id TEXT PRIMARY KEY,mode TEXT NOT NULL CHECK(mode IN ('practice','multiplayer','ai')),source TEXT NOT NULL CHECK(source IN ('server','browser')),owner_id TEXT,participants_json TEXT NOT NULL CHECK(json_valid(participants_json)),started_at TEXT NOT NULL,updated_at TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('active','finished','cancelled','interrupted','partial')),last_seq INTEGER NOT NULL DEFAULT 0,engine_hash TEXT NOT NULL,cards_hash TEXT NOT NULL,initial_complete INTEGER NOT NULL DEFAULT 1 CHECK(initial_complete IN (0,1))) STRICT;
CREATE TABLE IF NOT EXISTS battle_events(battle_id TEXT NOT NULL REFERENCES battle_records(id) ON DELETE CASCADE,seq INTEGER NOT NULL CHECK(seq>0),type TEXT NOT NULL,seat INTEGER,created_at TEXT NOT NULL,event_json TEXT NOT NULL CHECK(json_valid(event_json)),PRIMARY KEY(battle_id,seq)) STRICT;
CREATE TABLE IF NOT EXISTS battle_deletions(id TEXT PRIMARY KEY,owner_id TEXT,source TEXT NOT NULL CHECK(source IN ('server','browser')),deleted_at TEXT NOT NULL) STRICT;
CREATE INDEX IF NOT EXISTS battle_record_order ON battle_records(started_at,id);`;
const hash=file=>createHash('sha256').update(readFileSync(new URL(file,import.meta.url))).digest('hex');
const eventTypes=new Set(['initial','partial_start','resume','action','choice','choice_answer','action_result','cancelled','interrupted']);
export class Battles{
 constructor(storage){this.storage=storage;this.engineHash=hash('../dist/engine.js');this.cardsHash=hash('../dist/data.js');this.ready=storage.ready.then(()=>storage.transaction(()=>{storage.db.exec(schema);check(storage.stmt('SELECT version FROM battle_recording_schema').get()?.version===1,'对局档案版本不受支持。',500);storage.stmt("UPDATE battle_records SET status='interrupted' WHERE source='server' AND status='active'").run();}));this.ready.catch(()=>{});}
 create({id=randomUUID(),mode,source,ownerId=null,participants=[],partial=false}){
  check(!this.deleted(id),'这份对局记录已被管理员删除，不能重新创建。',409);
  const now=new Date().toISOString();this.storage.stmt('INSERT INTO battle_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?)').run(id,mode,source,ownerId,JSON.stringify(participants),now,now,partial?'partial':'active',0,this.engineHash,this.cardsHash,partial?0:1);return id;
 }
 validateEvent(e){check(e&&Number.isSafeInteger(e.seq)&&e.seq>0&&eventTypes.has(e.type),'对局事件无效。');check(e.seat===null||e.seat===0||e.seat===1,'对局事件座位无效。');check(['human','model','fallback','rule'].includes(e.source),'对局事件来源无效。');const s=e.state;check(s&&s.version===1&&['setup','play','finished'].includes(s.phase)&&Array.isArray(s.players)&&s.players.length===2&&Array.isArray(s.logs),'对局快照无效。');for(const p of s.players){check(p&&['hand','deck','prizes','discard','bench'].every(k=>Array.isArray(p[k])&&p[k].length<=120),'对局卡牌区域无效。');const cards=[...p.hand,...p.deck,...p.prizes,...p.discard];for(const m of [p.active,...p.bench].filter(Boolean)){check(Array.isArray(m.stack)&&m.stack.length>0&&m.stack.length<=60&&Array.isArray(m.energies)&&m.energies.length<=60,'对局宝可梦无效。');cards.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));}check(cards.every(c=>Object.hasOwn(CARDS,c?.key)&&typeof c.id==='string'&&c.id.length<=200),'对局卡牌无效。');}}
 deleted(id){return this.storage.stmt('SELECT owner_id,source FROM battle_deletions WHERE id=?').get(id);}
 discarded(id,events){return {id,lastSeq:events.at(-1)?.seq||0,status:'deleted',deleted:true};}
 append(id,events,inTransaction=false){const write=()=>{
  // A deleted live journal still acknowledges writes, without storing private data.
  if(this.deleted(id)){for(const event of events)this.validateEvent(event);return this.discarded(id,events);}
  let row=this.storage.stmt('SELECT * FROM battle_records WHERE id=?').get(id);check(row,'对局档案不存在。',404);
  for(const event of events){this.validateEvent(event);const json=JSON.stringify(event);check(Buffer.byteLength(json)<=1048576,'单条对局事件过大。',413);
   if(event.seq<=row.last_seq){const old=this.storage.stmt('SELECT event_json FROM battle_events WHERE battle_id=? AND seq=?').get(id,event.seq),a=old?JSON.parse(old.event_json):null,b=structuredClone(event);if(row.source==='browser'){if(a)delete a.observation;delete b.observation;}check(isDeepStrictEqual(a,b),'同一事件编号内容不一致，请勿在多个页面继续同一练习。',409);continue;}
   if(event.seq!==row.last_seq+1){const error=new AuthError('对局事件不连续，请先同步之前的操作。',409);error.code='RECORDING_SEQUENCE_GAP';error.expectedSeq=row.last_seq+1;throw error;}check(!['finished','cancelled','interrupted'].includes(row.status),'该对局档案已经结束。',409);
   this.storage.stmt('INSERT INTO battle_events VALUES(?,?,?,?,?,?)').run(id,event.seq,event.type,event.seat,new Date().toISOString(),json);
   let status=event.type==='cancelled'?'cancelled':event.type==='interrupted'?'interrupted':event.state.phase==='finished'?'finished':row.status;
   this.storage.stmt('UPDATE battle_records SET last_seq=?,updated_at=?,status=? WHERE id=?').run(event.seq,new Date().toISOString(),status,id);row={...row,last_seq:event.seq,status};
  }return {id,lastSeq:row.last_seq,status:row.status};
 };return inTransaction?write():this.storage.transaction(write);}
 async practice(ownerId,{id,events}){
  await this.ready;check(uuid(id)&&Array.isArray(events)&&events.length>0&&events.length<=8,'练习记录请求无效。');const first=events[0];for(const event of events)this.validateEvent(event);
  const deleted=this.deleted(id);if(deleted){check(deleted.owner_id===ownerId&&deleted.source==='browser','不能写入这份对局档案。',403);return this.discarded(id,events);}
  // Never accept a browser's identity, ownership or claim of server verification.
  let row=this.storage.stmt('SELECT * FROM battle_records WHERE id=?').get(id);
  if(row)check(row.owner_id===ownerId&&row.source==='browser'&&row.mode==='practice','不能写入这份对局档案。',403);
  else check(first.seq===1&&['initial','partial_start'].includes(first.type),'缺少练习开局记录。');
  // Rebuild visible input from the submitted snapshot instead of trusting hidden input.
  const normalized=events.map(e=>{const copy=structuredClone(e);delete copy.observation;if(e.seat===0||e.seat===1)copy.observation=recordingObservation(new Game(e.state),e.seat,e.spec,{includeActions:e.type==='action'});return copy;});
  return this.storage.transaction(()=>{if(!row)this.create({id,mode:'practice',source:'browser',ownerId,participants:[ownerId,ownerId],partial:first.type==='partial_start'});return this.append(id,normalized,true);});
 }
 async recoverPractice(ownerId,{previousId,id,expectedSeq,event}){
  await this.ready;check(uuid(previousId)&&uuid(id)&&id!==previousId&&Number.isSafeInteger(expectedSeq)&&expectedSeq>1,'练习续记请求无效。');this.validateEvent(event);check(event.seq===1&&event.type==='partial_start'&&event.seat===null&&event.source==='rule'&&event.setup?.recoveredFrom===previousId,'缺少有效的练习恢复点。');check(Buffer.byteLength(JSON.stringify(event))<=1048576,'恢复点过大。',413);
  return this.storage.transaction(()=>{
   const removed=this.deleted(previousId);if(removed){check(removed.owner_id===ownerId&&removed.source==='browser','不能续记这份对局档案。',403);return this.discarded(previousId,[event]);}
   const old=this.storage.stmt('SELECT * FROM battle_records WHERE id=?').get(previousId);check(old?.owner_id===ownerId&&old.source==='browser'&&old.mode==='practice','不能续记这份对局档案。',403);
   const removedContinuation=this.deleted(id);if(removedContinuation){check(removedContinuation.owner_id===ownerId&&removedContinuation.source==='browser','练习恢复点归属无效。',403);return this.discarded(id,[event]);}
   const existing=this.storage.stmt('SELECT * FROM battle_records WHERE id=?').get(id);
   if(existing){check(existing.owner_id===ownerId&&existing.source==='browser'&&existing.mode==='practice'&&!existing.initial_complete,'练习恢复点归属无效。',403);return this.append(id,[event],true);}
   check(old.last_seq+1===expectedSeq&&['active','partial'].includes(old.status),'原记录已经变化，请刷新后继续练习。',409);
   const last=JSON.parse(this.storage.stmt('SELECT event_json FROM battle_events WHERE battle_id=? AND seq=?').get(previousId,old.last_seq).event_json);
   this.append(previousId,[{seq:expectedSeq,type:'interrupted',at:new Date().toISOString(),seat:null,source:'rule',actionId:null,state:last.state,logs:[],random:[],message:'浏览器记录存在缺失，已从当前局面另建不完整续记。',recovery:{continuedAs:id,missingFrom:expectedSeq}}],true);
   this.storage.stmt('UPDATE battle_records SET initial_complete=0 WHERE id=?').run(previousId);
   this.create({id,mode:'practice',source:'browser',ownerId,participants:[ownerId,ownerId],partial:true});return this.append(id,[event],true);
  });
 }
 list(limit=100){return this.storage.stmt('SELECT id,mode,source,started_at,updated_at,status,last_seq,initial_complete FROM battle_records ORDER BY started_at DESC,id LIMIT ?').all(limit);}
 get(id){const record=this.storage.stmt('SELECT * FROM battle_records WHERE id=?').get(id);check(record,'对局档案不存在。',404);return {version:1,...record,participants:JSON.parse(record.participants_json),events:this.storage.stmt('SELECT event_json FROM battle_events WHERE battle_id=? ORDER BY seq').all(id).map(e=>JSON.parse(e.event_json))};}
 interrupt(id){const row=this.storage.stmt('SELECT status FROM battle_records WHERE id=?').get(id);if(row?.status==='active')this.storage.stmt("UPDATE battle_records SET status='interrupted',updated_at=? WHERE id=?").run(new Date().toISOString(),id);}
}
