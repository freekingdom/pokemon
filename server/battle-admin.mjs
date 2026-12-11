import {DatabaseSync} from 'node:sqlite';
import {setImmediate as yieldTurn} from 'node:timers/promises';
import {AuthError} from './account-model.mjs';
import {trainingSamples} from './battle-training.mjs';

const check=(ok,message)=>{if(!ok)throw new AuthError(message,400);};
const integer=(value,fallback,max)=>{const n=value===null?fallback:Number(value);check(Number.isSafeInteger(n)&&n>0&&n<=max,'分页参数无效。');return n;};
export function archiveFilters(params){
 const mode=params.get('mode')||'',status=params.get('status')||'',q=(params.get('q')||'').trim();
 check(!mode||['practice','multiplayer','ai'].includes(mode),'对战模式无效。');check(!status||['active','finished','cancelled','interrupted','partial'].includes(status),'对局状态无效。');check(q.length<=80,'搜索内容最多80个字符。');
 const ids=params.has('ids')?[...new Set(params.get('ids').split(','))]:[];check(ids.length<=200&&ids.every(id=>/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(id)),'选择的对局编号无效，单次最多选择200局。');
 for(const key of ['includeModel','includeFallback','serverOnly'])check(!params.has(key)||['0','1'].includes(params.get(key)),'导出选项无效。');
 const where=[],values=[];if(mode){where.push('b.mode=?');values.push(mode);}if(status){where.push('b.status=?');values.push(status);}if(ids.length){where.push(`b.id IN (${ids.map(()=>'?').join(',')})`);values.push(...ids);}
 if(q){where.push("(b.id LIKE ? ESCAPE '\\' OR json_extract(i.event_json,'$.state.players[0].name') LIKE ? ESCAPE '\\' OR json_extract(i.event_json,'$.state.players[1].name') LIKE ? ESCAPE '\\')");const pattern='%'+q.replace(/[\\%_]/g,'\\$&')+'%';values.push(pattern,pattern,pattern);}
 if(params.get('serverOnly')==='1')where.push("b.source='server'");
 return {mode,status,q,ids,where:where.length?'WHERE '+where.join(' AND '):'',values,includeModel:params.get('includeModel')==='1',includeFallback:params.get('includeFallback')==='1'};
}
const from='FROM battle_records b LEFT JOIN battle_events i ON i.battle_id=b.id AND i.seq=1';
function names(storage,participants){return [0,1].map(index=>{const p=participants[index],key=typeof p==='string'?p:'';if(key.startsWith('ai:'))return 'AI';const user=storage.userById(key.replace(/^user:/,''));return user?.username||`玩家 ${index?'B':'A'}`;});}
export function archivePage(storage,params){
 const filter=archiveFilters(params),page=integer(params.get('page'),1,1000000),pageSize=integer(params.get('pageSize'),20,100);
 return storage.transaction(()=>{
  const counts=storage.db.prepare(`SELECT COUNT(*) AS total,COALESCE(SUM(b.status='finished'),0) AS finished,COALESCE(SUM(b.status='finished' AND b.initial_complete=1),0) AS eligible ${from} ${filter.where}`).get(...filter.values);
  const rows=storage.db.prepare(`SELECT b.id,b.mode,b.source,b.started_at,b.updated_at,b.status,b.last_seq,b.initial_complete,b.participants_json,json_extract(i.event_json,'$.state.players[0].name') AS deck_a,json_extract(i.event_json,'$.state.players[1].name') AS deck_b,json_extract(e.event_json,'$.state.winner') AS winner,json_extract(e.event_json,'$.state.reason') AS reason ${from} LEFT JOIN battle_events e ON e.battle_id=b.id AND e.seq=b.last_seq ${filter.where} ORDER BY b.started_at DESC,b.id DESC LIMIT ? OFFSET ?`).all(...filter.values,pageSize,(page-1)*pageSize);
  return {battles:rows.map(({participants_json,...r})=>({...r,players:names(storage,JSON.parse(participants_json))})),...counts,page,pageSize};
 },false);
}
export function exportSelection(storage,params){
 const filter=archiveFilters(params),format=params.get('format')||'training';check(['training','raw'].includes(format),'导出格式无效。');
 const row=storage.db.prepare(`SELECT COUNT(*) AS total,COALESCE(SUM(b.status='finished' AND b.initial_complete=1),0) AS eligible ${from} ${filter.where}`).get(...filter.values);
 return {...row,format,filter};
}
export function deleteArchives(storage,{ids}={}){
 check(Array.isArray(ids)&&ids.length>0&&ids.length<=200&&ids.every(id=>typeof id==='string'&&/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(id)),'请选择1至200局有效的对战记录。');
 const unique=[...new Set(ids)],placeholders=unique.map(()=>'?').join(',');
 return storage.transaction(()=>{
  const rows=storage.db.prepare(`SELECT id,owner_id,source FROM battle_records WHERE id IN (${placeholders})`).all(...unique),now=new Date().toISOString();
  // Retain only a deletion marker, so browser retries cannot resurrect the archive.
  const marker=storage.stmt('INSERT OR IGNORE INTO battle_deletions VALUES(?,?,?,?)');for(const row of rows)marker.run(row.id,row.owner_id,row.source,now);
  const result=storage.db.prepare(`DELETE FROM battle_records WHERE id IN (${placeholders})`).run(...unique);
  return {deleted:Number(result.changes)};
 });
}
function writable(res){return new Promise(resolve=>{const done=()=>{res.off('drain',done);res.off('close',done);resolve();};res.once('drain',done);res.once('close',done);});}
export async function streamArchiveExport(res,storage,params,authorize){
 const {format,filter}=exportSelection(storage,params),db=new DatabaseSync(storage.file,{readOnly:true});
 try{
  db.exec('BEGIN');res.writeHead(200,{'Content-Type':'application/x-ndjson; charset=utf-8','Content-Disposition':`attachment; filename="battles-${format}-${new Date().toISOString().slice(0,10)}.jsonl"`,'Cache-Control':'no-store'});
  let n=0;for(const row of db.prepare(`SELECT b.* ${from} ${filter.where} ORDER BY b.started_at,b.id`).iterate(...filter.values)){
   if(res.destroyed)return;const battle={...row,events:db.prepare('SELECT event_json FROM battle_events WHERE battle_id=? ORDER BY seq').all(row.id).map(e=>JSON.parse(e.event_json))};
   const records=format==='raw'?[{version:1,...battle}]:trainingSamples(battle,filter);
   for(const record of records){if(res.destroyed)return;if(!res.write(JSON.stringify(record)+'\n'))await writable(res);}
   if(++n%10===0){await yieldTurn();await authorize();}
  }res.end();
 }catch(error){res.destroy(error);}finally{db.close();}
}
