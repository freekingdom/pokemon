import {DatabaseSync} from 'node:sqlite';
import {openSync,writeSync,closeSync,existsSync} from 'node:fs';
import path from 'node:path';
import {resolveStoragePaths} from '../server/storage-paths.mjs';
import {trainingSamples} from '../server/battle-training.mjs';

const args=process.argv.slice(2),value=key=>{const i=args.indexOf(key);return i<0?undefined:args[i+1];},output=value('--output');
if(!output){console.error('用法：node tools/export-battles.mjs --output /数据目录/training.jsonl [--raw] [--include-model] [--include-fallback] [--server-only]');process.exitCode=1;}
else{
 const file=value('--database')||resolveStoragePaths().databaseFile;if(!existsSync(file))throw Error('数据库不存在；导出不会创建新数据库。');
 const db=new DatabaseSync(file,{readOnly:true});let fd,count=0;
 try{
  if(!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='battle_records'").get())throw Error('尚无结构化对局档案；请先更新服务并进行新对局。');
  db.exec('BEGIN');
  fd=openSync(path.resolve(output),'wx',0o600);
  for(const row of db.prepare('SELECT * FROM battle_records ORDER BY started_at,id').iterate()){
   if(args.includes('--server-only')&&row.source!=='server')continue;
   const battle={...row,events:db.prepare('SELECT event_json FROM battle_events WHERE battle_id=? ORDER BY seq').all(row.id).map(e=>JSON.parse(e.event_json))};
   const records=args.includes('--raw')?[{version:1,...battle}]:trainingSamples(battle,{includeModel:args.includes('--include-model'),includeFallback:args.includes('--include-fallback')});
   for(const record of records){const bytes=Buffer.from(JSON.stringify(record)+'\n');let offset=0;while(offset<bytes.length)offset+=writeSync(fd,bytes,offset,bytes.length-offset);count++;}
  }
  console.log(`已导出 ${count} 条${args.includes('--raw')?'完整对局':'玩家视角决策'}，文件：${path.resolve(output)}`);
 }finally{if(fd!==undefined)closeSync(fd);db.close();}
}
