import {DatabaseSync} from 'node:sqlite';
import {mkdir,readFile,readdir,writeFile,chmod,link,unlink,stat,open} from 'node:fs/promises';
import {readFileSync,chmodSync} from 'node:fs';
import {createHash,randomUUID} from 'node:crypto';
import path from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {AuthError,validateUsers,hashPassword} from './account-model.mjs';
import {cleanCollection,validatePresets,updates,check} from './deck-model.mjs';
import {DECKS} from '../dist/data.js';
import {uniqueDeckName} from '../dist/decks.js';

const schema=readFileSync(new URL('./schema.sql',import.meta.url),'utf8');
const sourceHash=sources=>{const h=createHash('sha256');for(const s of sources)h.update(s.name).update('\0').update(s.bytes).update('\0');return h.digest('hex');};
const personal=value=>({...cleanCollection(value),decks:value.decks.map(d=>({...d,subtitle:d.subtitle??'',color:d.color??'grass'})),revision:value.revision});
function validateCollection(c){check(Number.isSafeInteger(c?.revision)&&c.revision>0,'个人卡组版本无效。',500);cleanCollection(c);}

// Missing main files must not turn backups or WAL remnants into a fresh installation.
async function checkNewDatabase(file,legacyFile,plan){
 const directories=[...new Set([path.dirname(file),path.dirname(legacyFile)])];
 async function hasSqliteTrace(directory){
  for(const entry of await readdir(directory,{withFileTypes:true}).catch(e=>{if(e.code==='ENOENT')return [];throw e;})){
   if(/\.(?:sqlite3?|db)(?:$|[.-])|\.initialized$/i.test(entry.name))return true;
   if(entry.isDirectory()&&await hasSqliteTrace(path.join(directory,entry.name)))return true;
  }return false;
 }
 for(const directory of directories){
  check(!await hasSqliteTrace(directory),'检测到已有数据库、备份或残留文件，但指定的数据库不存在；已停止启动，请确认原数据位置或恢复备份。',500);
  if(!plan.users){const entries=await readdir(directory).catch(e=>{if(e.code==='ENOENT')return [];throw e;});check(entries.every(name=>['.DS_Store','.gitkeep','.keep'].includes(name)),'检测到已有数据文件，但没有可用数据库或完整迁移来源；已停止初始化，请检查原数据。',500);}
 }
}

// JSON is read only once, before the first database transaction. Never write back to it.
export async function readLegacy(file){
 const dir=path.dirname(file),sources=[];
 async function load(name,required=false){try{const bytes=await readFile(path.join(dir,name));sources.push({name,bytes});return JSON.parse(bytes.toString('utf8'));}catch(e){if(e.code==='ENOENT'&&!required)return undefined;throw new AuthError(`迁移来源 ${name} 缺失或内容无效，原文件未修改。`,500);}}
 const old=await load(path.basename(file)),deckNames=(await readdir(path.join(dir,'decks')).catch(e=>{if(e.code==='ENOENT')return [];throw e;})).filter(n=>n.endsWith('.json')).sort(),presetsFile=await load('presets.json');
 if(old===undefined){check(presetsFile===undefined&&!deckNames.length,'缺少迁移来源，检测到其他旧数据，已停止初始化。',500);return {sources,users:null,collections:[],presets:{version:1,revision:1,decks:structuredClone(DECKS),contentUpdates:[...updates]}};}
 validateUsers(old);const split=old.deckStorage!==undefined;
 check(!split||old.deckStorage?.version===1&&!Object.hasOwn(old,'presetLibrary')&&!Object.hasOwn(old,'contentUpdates')&&old.users.every(u=>!Object.hasOwn(u,'collection')&&(u.hasDeckFile===undefined||typeof u.hasDeckFile==='boolean')),'检测到混合或无效旧存档，已停止迁移。',500);
 let presets;
 if(split){check(presetsFile,'预组卡文件缺失，已停止迁移。',500);presets=presetsFile;}
 else{
  check(old.presetLibrary===undefined||old.presetLibrary&&typeof old.presetLibrary==='object'&&!Array.isArray(old.presetLibrary),'旧预组卡内容无效。',500);
  presets={...(old.presetLibrary??{version:1,revision:1,decks:structuredClone(DECKS)}),contentUpdates:old.contentUpdates===undefined?(old.presetLibrary?[]:[...updates]):old.contentUpdates};
  if(presetsFile!==undefined)check(isDeepStrictEqual(presetsFile,presets),'迁移目标与合并存档不一致，已停止迁移。',500);
 }
 validatePresets(presets);const collections=[],known=new Set();
 for(const u of old.users){const name=u.id+'.json';known.add(name);let c=u.collection;
  if(deckNames.includes(name)){const disk=await load('decks/'+name,true);check(disk.ownerId===u.id,'个人卡组文件归属无效，已停止迁移。',500);validateCollection(disk);if(c!==undefined)check(isDeepStrictEqual({...c,ownerId:u.id},disk),'个人迁移目标与合并存档不一致。',500);c=disk;}
  else check(!u.hasDeckFile,'个人卡组文件缺失，已停止迁移。',500);
  if(c!==undefined){validateCollection(c);collections.push({userId:u.id,value:personal(c)});}
 }
 check(deckNames.every(n=>known.has(n)),'检测到归属未知的旧卡组文件，已停止迁移。',500);
 return {sources,users:old.users,presets,collections};
}

export class SqliteStore{
 constructor({legacyFile,databaseFile}){this.legacyFile=path.resolve(legacyFile);this.file=path.resolve(databaseFile??path.join(path.dirname(this.legacyFile),'pokemon.sqlite'));this.statements=new Map();this.ready=this.initialize();this.ready.catch(()=>{});}
 stmt(sql){if(!this.statements.has(sql))this.statements.set(sql,this.db.prepare(sql));return this.statements.get(sql);}
 transaction(fn,write=true){this.db.exec(write?'BEGIN IMMEDIATE':'BEGIN');try{const value=fn();check(!value?.then,'SQLite 事务不允许异步回调。',500);this.db.exec('COMMIT');return value;}catch(e){this.db.exec('ROLLBACK');throw e;}}
 async initialize(){
  await mkdir(path.dirname(this.file),{recursive:true,mode:0o700});
  let created=false,committed=false;
  try{
   let marker;try{marker=JSON.parse(await readFile(this.file+'.initialized','utf8'));check(marker?.version===1&&typeof marker.databaseId==='string','数据库初始化标记无效，已停止启动。',500);check((await stat(this.file)).size>0,'数据库已初始化但文件缺失或为空，请恢复备份。',500);}catch(e){if(e.code!=='ENOENT')throw e;if(marker)throw new AuthError('数据库已初始化但文件缺失，请恢复备份。',500);}
   let existing;try{existing=await stat(this.file);}catch(e){if(e.code!=='ENOENT')throw e;}
   let plan;
   if(existing)check(existing.isFile()&&existing.size>0,'已有数据库文件为空或不可用，已停止启动，不会重新初始化；请检查或恢复原数据。',500);
   else{plan=await readLegacy(this.legacyFile);await checkNewDatabase(this.file,this.legacyFile,plan);const handle=await open(this.file,'wx',0o600);await handle.close();created=true;}
   this.db=new DatabaseSync(this.file);await chmod(this.file,0o600);this.db.exec('PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;');
   const tables=this.db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").all();
   if(tables.length){check(tables.some(t=>t.name==='schema_migrations'),'数据库格式不受支持，原数据未修改。',500);check(this.db.prepare('SELECT MAX(version) AS version FROM schema_migrations').get().version===1,'数据库版本不受支持，原数据未修改。',500);this.transaction(()=>this.validate(),false);}
   else{
    check(created,'已有文件不是完整的项目数据库，已停止启动，不会重建或覆盖。',500);
    if(!plan.users){const now=new Date().toISOString();plan.users=[{id:randomUUID(),username:'admin',role:'admin',status:'approved',password:await hashPassword('123456'),createdAt:now,updatedAt:now}];}
    const saved=await this.backupLegacy(plan.sources);
    // Recheck after async backup work; a concurrent legacy writer must not be silently ignored.
    for(const source of plan.sources)check((await readFile(path.join(path.dirname(this.legacyFile),source.name))).equals(source.bytes),'迁移期间旧文件发生变化，请停止旧服务后重试。',500);
    check(sourceHash((await readLegacy(this.legacyFile)).sources)===sourceHash(plan.sources),'迁移期间旧文件列表发生变化，请停止旧服务后重试。',500);
    this.transaction(()=>{this.db.exec(schema);for(const u of plan.users)this.insertUser(u);this.writePresets(plan.presets);for(const c of plan.collections)this.writeCollection(c.userId,c.value);this.applyUpdates();this.validate();this.stmt('INSERT INTO schema_migrations VALUES(1,?,?,?,?)').run(randomUUID(),new Date().toISOString(),saved?.digest??null,saved?.path??null);});
    committed=true;
   }
   const databaseId=this.stmt('SELECT database_id FROM schema_migrations WHERE version=1').get().database_id;check(!marker||marker.databaseId===databaseId,'数据库与初始化标记不一致，请恢复同一份备份。',500);
   if(!marker){try{await writeFile(this.file+'.initialized',JSON.stringify({version:1,databaseId})+'\n',{flag:'wx',mode:0o600});}catch(e){if(e.code!=='EEXIST')throw e;check(JSON.parse(await readFile(this.file+'.initialized','utf8')).databaseId===databaseId,'数据库初始化标记冲突。',500);}}
   this.db.exec('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;');this.secureFiles();
  }catch(e){this.close();if(created&&!committed)await unlink(this.file).catch(cleanup=>{if(cleanup.code!=='ENOENT')throw cleanup;});throw e;}
 }
 secureFiles(){for(const suffix of ['','-wal','-shm'])try{chmodSync(this.file+suffix,0o600);}catch(e){if(e.code!=='ENOENT')throw e;}}
 async backupLegacy(sources){
  if(!sources.length)return null;const digest=sourceHash(sources),directory=path.join(path.dirname(this.file),'backups','before-sqlite-'+digest.slice(0,16));
  await mkdir(directory,{recursive:true,mode:0o700});await chmod(directory,0o700);
  for(const s of sources){const target=path.join(directory,s.name);await mkdir(path.dirname(target),{recursive:true,mode:0o700});try{await writeFile(target,s.bytes,{flag:'wx',mode:0o600});}catch(e){if(e.code!=='EEXIST')throw e;check((await readFile(target)).equals(s.bytes),'迁移备份冲突，原数据未修改。',500);}}
  const manifest=JSON.stringify({version:1,digest,files:sources.map(s=>({name:s.name,sha256:createHash('sha256').update(s.bytes).digest('hex'),bytes:s.bytes.length}))},null,2)+'\n';
  try{await writeFile(path.join(directory,'manifest.json'),manifest,{flag:'wx',mode:0o600});}catch(e){if(e.code!=='EEXIST')throw e;check(await readFile(path.join(directory,'manifest.json'),'utf8')===manifest,'迁移备份清单冲突。',500);}
  return {digest,path:directory};
 }
 validate(){
  check(this.db.prepare('PRAGMA quick_check').get().quick_check==='ok'&&!this.db.prepare('PRAGMA foreign_key_check').get(),'数据库完整性检查失败，已停止启动。',500);
  validateUsers({version:1,users:this.allUsers()});validatePresets(this.readPresets());
  for(const row of this.stmt('SELECT user_id FROM personal_collections').all())validateCollection(this.readCollection(row.user_id));
 }
 user(row){return row?{id:row.id,username:row.username,role:row.role,status:row.status,password:{algorithm:row.password_algorithm,salt:row.password_salt,hash:row.password_hash},createdAt:row.created_at,updatedAt:row.updated_at}:null;}
 allUsers(){return this.stmt('SELECT * FROM users ORDER BY rowid').all().map(row=>this.user(row));}
 userById(id){return this.user(this.stmt('SELECT * FROM users WHERE id=?').get(id));}
 userByName(name){return this.user(this.stmt('SELECT * FROM users WHERE username_key=?').get(name.toLowerCase()));}
 insertUser(u){this.stmt('INSERT INTO users VALUES(?,?,?,?,?,?,?,?,?,?)').run(u.id,u.username,u.username.toLowerCase(),u.role,u.status,u.password.algorithm,u.password.salt,u.password.hash,u.createdAt,u.updatedAt);}
 updateUser(u){this.stmt('UPDATE users SET status=?,password_algorithm=?,password_salt=?,password_hash=?,updated_at=? WHERE id=?').run(u.status,u.password.algorithm,u.password.salt,u.password.hash,u.updatedAt,u.id);}
 readDecks(owner){return this.stmt('SELECT * FROM decks WHERE owner_id IS ? ORDER BY position,row_id').all(owner).map(d=>({...JSON.parse(d.metadata_json),id:d.id,name:d.name,subtitle:d.subtitle,color:d.color,list:Object.fromEntries(this.stmt('SELECT card_key,quantity FROM deck_cards WHERE deck_row_id=? ORDER BY position').all(d.row_id).map(c=>[c.card_key,c.quantity]))}));}
 writeDecks(owner,decks){
  this.stmt('DELETE FROM decks WHERE owner_id IS ?').run(owner);
  decks.forEach((d,i)=>{const {id,name,subtitle,color,list,...metadata}=d;const row=this.stmt('INSERT INTO decks(id,owner_id,name,subtitle,color,metadata_json,position) VALUES(?,?,?,?,?,?,?)').run(id,owner,name,subtitle??'',color??'grass',JSON.stringify(metadata),i).lastInsertRowid;Object.entries(list).forEach(([key,n],position)=>this.stmt('INSERT INTO deck_cards VALUES(?,?,?,?)').run(row,key,n,position));});
 }
 readPresets(){const row=this.stmt('SELECT revision FROM preset_library WHERE id=1').get();check(row,'预组卡目录缺失，已停止启动。',500);return {version:1,revision:row.revision,decks:this.readDecks(null),contentUpdates:this.stmt('SELECT id FROM content_updates ORDER BY position').all().map(r=>r.id)};}
 writePresets(p){this.stmt('INSERT INTO preset_library VALUES(1,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision').run(p.revision);this.writeDecks(null,p.decks);this.db.exec('DELETE FROM content_updates');p.contentUpdates.forEach((id,i)=>this.stmt('INSERT INTO content_updates VALUES(?,?)').run(id,i));}
 readCollection(id){const row=this.stmt('SELECT * FROM personal_collections WHERE user_id=?').get(id);return row?{version:1,revision:row.revision,decks:this.readDecks(id),selected:[row.selected_a,row.selected_b]}:null;}
 writeCollection(id,c){this.stmt('INSERT INTO personal_collections VALUES(?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET revision=excluded.revision,selected_a=excluded.selected_a,selected_b=excluded.selected_b').run(id,c.revision,c.selected[0],c.selected[1]);this.writeDecks(id,c.decks);}
 applyUpdates(){
  const p=this.readPresets();
  if(!p.contentUpdates.includes(updates[0])){const deck=DECKS.find(d=>d.id==='preset-raging-bolt');for(const row of this.stmt('SELECT user_id FROM personal_collections').all()){const c=this.readCollection(row.user_id);if(!c.decks.some(d=>d.id===deck.id)&&c.decks.length<200){c.decks.push({...structuredClone(deck),name:uniqueDeckName(c.decks,deck.name)});if(c.decks.length===1)c.selected=[deck.id,deck.id];c.revision++;this.writeCollection(row.user_id,c);}}}
  for(const [i,id]of updates.entries())if(!p.contentUpdates.includes(id)){const deck=DECKS.find(d=>d.id===(i?'preset-eevee-box':'preset-raging-bolt'));if(!p.decks.some(d=>d.id===deck.id)&&p.decks.length<100){p.decks.push(structuredClone(deck));p.revision++;}p.contentUpdates.push(id);}
  this.writePresets(p);
 }
 async exportBackup(target){await this.ready;const temp=target+'.pending-'+randomUUID();try{await writeFile(temp,'',{flag:'wx',mode:0o600});this.db.prepare('VACUUM INTO ?').run(temp);const copy=new DatabaseSync(temp,{readOnly:true});try{check(copy.prepare('PRAGMA integrity_check').get().integrity_check==='ok','备份完整性检查失败。',500);}finally{copy.close();}await link(temp,target);}finally{await unlink(temp).catch(e=>{if(e.code!=='ENOENT')throw e;});}}
 close(){if(this.db&&!this.closed){this.statements.clear();this.db.close();this.closed=true;}}
}
