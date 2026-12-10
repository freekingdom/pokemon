import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,mkdir,readdir,stat,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {DatabaseSync} from 'node:sqlite';
import {Users} from '../server/users.mjs';
import {Collections} from '../server/collections.mjs';
import {SqliteStore} from '../server/sqlite-store.mjs';
import {hashPassword} from '../server/account-model.mjs';
import {cleanCollection,updates} from '../server/deck-model.mjs';
import {DECKS} from '../dist/data.js';
const put=(file,value)=>writeFile(file,JSON.stringify(value,null,2)+'\n',{mode:0o600});
async function legacy(t,{split=true}={}){
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-sqlite-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'users.json'),password=await hashPassword('Trainer1!'),now='2026-12-01T00:00:00.000Z';
 const accounts=[['admin','admin','approved'],['alice','user','approved'],['bobby','user','disabled'],['pending','user','pending'],['rejected','user','rejected']].map(([username,role,status],i)=>({id:'id-'+i,username,role,status,password,createdAt:now,updatedAt:now}));
 const p={version:1,revision:7,decks:structuredClone(DECKS),contentUpdates:[...updates]};p.decks[0].name='保留共享编辑';
 const a={...cleanCollection({version:1,decks:[...structuredClone(DECKS.slice(0,2)),{id:'draft',name:'原有草稿',subtitle:'',color:'grass',list:{ralts:1}}],selected:[DECKS[1].id,DECKS[1].id]}),revision:9};a.decks[0].name='保留个人编辑';const b={version:1,revision:5,decks:[],selected:[null,null]},collections=new Map([[accounts[1].id,a],[accounts[2].id,b]]),db={version:1,users:accounts};
 if(split){db.deckStorage={version:1};await mkdir(path.join(dir,'decks'));await put(path.join(dir,'presets.json'),p);for(const [id,c]of collections){accounts.find(u=>u.id===id).hasDeckFile=true;await put(path.join(dir,'decks',id+'.json'),{...c,ownerId:id});}}
 else{db.presetLibrary={version:p.version,revision:p.revision,decks:p.decks};db.contentUpdates=[...updates];for(const u of accounts)if(collections.has(u.id))u.collection=collections.get(u.id);}
 await put(file,db);return {dir,file,db,p,collections,aId:accounts[1].id,bId:accounts[2].id};
}
async function open(t,file){const users=new Users(file);t.after(()=>users.close());await users.ready;return {users,library:new Collections(users),store:users.storage};}

for(const split of [false,true])test(`${split?'split':'combined'} JSON imports all identities, statuses, hashes, deck edits, drafts, empty collections and versions with exact backups`,async t=>{
 const old=await legacy(t,{split}),raw=await readFile(old.file),{users,library,store}=await open(t,old.file);
 assert.deepEqual(await library.presets(),{version:old.p.version,revision:old.p.revision,decks:old.p.decks});for(const [id,c]of old.collections)assert.deepEqual(await library.personal(id),c);
 for(const u of old.db.users){const actual=users.storage.userById(u.id);for(const key of ['id','username','role','status','password','createdAt','updatedAt'])assert.deepEqual(actual[key],u[key]);}
 await users.login({username:'alice',password:'Trainer1!'});await assert.rejects(users.login({username:'bobby',password:'Trainer1!'}),/禁用/);await assert.rejects(users.login({username:'pending',password:'Trainer1!'}),/等待/);await assert.rejects(users.login({username:'rejected',password:'Trainer1!'}),/未通过/);
 const migration=store.stmt('SELECT * FROM schema_migrations').get(),manifest=JSON.parse(await readFile(path.join(migration.backup_path,'manifest.json')));assert.ok(manifest.files.length>=1);for(const f of manifest.files){const source=await readFile(path.join(old.dir,f.name)),copy=await readFile(path.join(migration.backup_path,f.name));assert.ok(source.equals(copy));assert.equal((await stat(path.join(migration.backup_path,f.name))).mode&0o777,0o600);}assert.ok(raw.equals(await readFile(old.file)));assert.equal((await stat(store.file)).mode&0o777,0o600);assert.equal(store.stmt('PRAGMA journal_mode').get().journal_mode,'wal');assert.equal(store.stmt('PRAGMA foreign_keys').get().foreign_keys,1);
 const next=await open(t,old.file);for(const [id,c]of old.collections)assert.deepEqual(await next.library.personal(id),c);assert.equal(next.store.stmt('SELECT COUNT(*) AS n FROM schema_migrations').get().n,1);
});

test('SQLite becomes authoritative: later JSON changes do not reimport or restore deleted decks',async t=>{
 const {file,aId}=await legacy(t),{users,library,store}=await open(t,file),c=await library.personal(aId);await library.savePersonal(aId,{...c,decks:[],selected:[null,null]});users.close();await writeFile(file,'invalid legacy JSON');const next=await open(t,file);assert.deepEqual((await next.library.personal(aId)).decks,[]);assert.equal(await readFile(file,'utf8'),'invalid legacy JSON');assert.equal(next.store.file,store.file);
});

for(const kind of ['missing personal','corrupt personal','wrong owner','missing presets','corrupt presets','bad account','orphan deck'])test(`migration rejects ${kind} without rewriting old files or partially importing`,async t=>{
 const old=await legacy(t),own=path.join(old.dir,'decks',old.aId+'.json'),preset=path.join(old.dir,'presets.json');
 if(kind==='missing personal')await rm(own);if(kind==='corrupt personal')await writeFile(own,'broken');if(kind==='wrong owner'){const c=JSON.parse(await readFile(own));c.ownerId=old.bId;await put(own,c);}if(kind==='missing presets')await rm(preset);if(kind==='corrupt presets')await writeFile(preset,'broken');if(kind==='bad account'){old.db.users[1].id='../escape';await put(old.file,old.db);}if(kind==='orphan deck')await put(path.join(old.dir,'decks','orphan.json'),{});
 const raw=await readFile(old.file),u=new Users(old.file);await assert.rejects(u.ready);assert.ok(raw.equals(await readFile(old.file)));await assert.rejects(stat(path.join(old.dir,'pokemon.sqlite')),e=>e.code==='ENOENT');
});

for(const field of ['presetLibrary','contentUpdates'])test(`invalid combined ${field} fails instead of using defaults`,async t=>{
 const old=await legacy(t,{split:false});old.db[field]=null;await put(old.file,old.db);const raw=await readFile(old.file),users=new Users(old.file);await assert.rejects(users.ready);assert.ok(raw.equals(await readFile(old.file)));
});

test('migration interruption rolls back all SQL and retries once from the same exact backup',async t=>{
 const old=await legacy(t),write=SqliteStore.prototype.writeCollection;let calls=0;
 SqliteStore.prototype.writeCollection=function(...args){write.apply(this,args);if(++calls===1)throw Error('simulated migration interruption');};
 try{const users=new Users(old.file);await assert.rejects(users.ready,/simulated/);}finally{SqliteStore.prototype.writeCollection=write;}
 await assert.rejects(stat(path.join(old.dir,'pokemon.sqlite')),e=>e.code==='ENOENT');const {library}=await open(t,old.file);assert.deepEqual(await library.personal(old.aId),old.collections.get(old.aId));assert.equal((await readdir(path.join(old.dir,'backups'))).length,1);
});

test('legacy changes during backup abort import and preserve the new source',async t=>{
 const old=await legacy(t),method=SqliteStore.prototype.backupLegacy;SqliteStore.prototype.backupLegacy=async function(sources){const result=await method.call(this,sources);await writeFile(old.file,'concurrent legacy edit');return result;};try{const u=new Users(old.file);await assert.rejects(u.ready,/发生变化/);}finally{SqliteStore.prototype.backupLegacy=method;}assert.equal(await readFile(old.file,'utf8'),'concurrent legacy edit');
});

test('SQL card insert failure rolls back header, cards, selections and revision together',async t=>{
 const old=await legacy(t),{library,store}=await open(t,old.file),before=await library.personal(old.aId);store.db.exec("CREATE TEMP TRIGGER fail_card BEFORE INSERT ON deck_cards WHEN NEW.card_key='fire' BEGIN SELECT RAISE(ABORT,'disk failure'); END");const c=structuredClone(before);c.decks[0].name='不能部分保存';await assert.rejects(library.savePersonal(old.aId,c));assert.deepEqual(await library.personal(old.aId),before);store.db.exec('DROP TRIGGER fail_card');assert.equal((await library.savePersonal(old.aId,c)).revision,before.revision+1);
});

test('independent SQLite connections see current data and reject stale collection revisions',async t=>{
 const old=await legacy(t),a=await open(t,old.file),b=await open(t,old.file),one=await a.library.personal(old.aId),two=await b.library.personal(old.aId);one.decks[0].name='第一连接保存';await a.library.savePersonal(old.aId,one);two.decks[0].name='旧版本';await assert.rejects(b.library.savePersonal(old.aId,two),e=>e.status===409);assert.equal((await b.library.personal(old.aId)).decks[0].name,'第一连接保存');const login=await a.users.login({username:'admin',password:'Trainer1!'});await a.users.setDisabled(login.token,old.aId,true);await assert.rejects(b.users.login({username:'alice',password:'Trainer1!'}),/禁用/);
});

test('WAL allows a consistent reader snapshot while another connection commits a card save',async t=>{
 const old=await legacy(t),a=await open(t,old.file),b=await open(t,old.file),before=await a.library.personal(old.aId),next=structuredClone(before);a.store.db.exec('BEGIN');assert.equal(a.store.readCollection(old.aId).revision,before.revision);next.decks[0].name='写入不阻塞读取';await b.library.savePersonal(old.aId,next);assert.equal(a.store.readCollection(old.aId).revision,before.revision);a.store.db.exec('COMMIT');assert.equal((await a.library.personal(old.aId)).revision,before.revision+1);
});

test('live backup includes committed WAL contents, has private permissions and restores without sidecars',async t=>{
 const old=await legacy(t),{library,store}=await open(t,old.file),c=await library.personal(old.aId);c.decks[0].name='WAL里的修改';const saved=await library.savePersonal(old.aId,c),target=path.join(old.dir,'snapshot.sqlite');await store.exportBackup(target);assert.equal((await stat(target)).mode&0o777,0o600);const restored=new Users(path.join(old.dir,'unused.json'),{databaseFile:target});t.after(()=>restored.close());await restored.ready;assert.deepEqual(await new Collections(restored).personal(old.aId),saved);await assert.rejects(store.exportBackup(target));
});

test('missing or corrupt initialized database fails closed instead of falling back to old JSON',async t=>{
 const old=await legacy(t),{users,store}=await open(t,old.file);users.close();await rm(store.file);await assert.rejects(new Users(old.file).ready,/文件缺失/);await writeFile(store.file,'bad database');await assert.rejects(new Users(old.file).ready);assert.equal(await readFile(store.file,'utf8'),'bad database');
});

test('custom SQLite path uses the configured old source and existing unknown databases are not overwritten',async t=>{
 const old=await legacy(t),target=path.join(old.dir,'custom','cards.sqlite'),u=new Users(old.file,{databaseFile:target});t.after(()=>u.close());await u.ready;assert.equal(u.storage.file,target);assert.equal(u.db.users.length,5);const other=path.join(old.dir,'unknown.sqlite'),db=new DatabaseSync(other);db.exec('CREATE TABLE unrelated(id INTEGER)');db.close();await assert.rejects(new Users(old.file,{databaseFile:other}).ready,/不受支持/);const check=new DatabaseSync(other);assert.equal(check.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE name='unrelated'").get().n,1);check.close();
});

for(const value of [null,false,0,'',[]])test(`invalid legacy root ${JSON.stringify(value)} never creates default identities`,async t=>{
 const old=await legacy(t,{split:false});await put(old.file,value);const users=new Users(old.file);await assert.rejects(users.ready);assert.deepEqual(JSON.parse(await readFile(old.file)),value);await assert.rejects(stat(path.join(old.dir,'pokemon.sqlite')),e=>e.code==='ENOENT');
});

test('a backup checksum conflict aborts migration without overwriting the backup',async t=>{
 const old=await legacy(t),method=SqliteStore.prototype.backupLegacy;SqliteStore.prototype.backupLegacy=async function(sources){const result=await method.call(this,sources);await writeFile(path.join(result.path,'users.json'),'existing conflicting backup');return method.call(this,sources);};try{await assert.rejects(new Users(old.file).ready,/备份冲突/);}finally{SqliteStore.prototype.backupLegacy=method;}
});

for(const name of ['pokemon.sqlite-wal','pokemon.sqlite-shm','old.sqlite','old.db','backups/snapshot.sqlite','backups/before-sqlite-deadbeef/manifest.json','decks/partial.bin','other-data.json'])test(`existing ${name} prevents fresh initialization when the main database is absent`,async t=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-existing-'));t.after(()=>rm(dir,{recursive:true,force:true}));const target=path.join(dir,name);await mkdir(path.dirname(target),{recursive:true});await writeFile(target,'existing content');const u=new Users(path.join(dir,'users.json'));await assert.rejects(u.ready,/已有|数据/);assert.equal(await readFile(target,'utf8'),'existing content');await assert.rejects(stat(path.join(dir,'pokemon.sqlite')),e=>e.code==='ENOENT');
});

for(const empty of [true,false])test(`an existing ${empty?'zero-byte':'schema-less SQLite'} file is never initialized over`,async t=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-empty-db-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'pokemon.sqlite');if(empty)await writeFile(file,'');else{const db=new DatabaseSync(file);db.exec('PRAGMA user_version=9');db.close();}const before=await readFile(file);await assert.rejects(new Users(path.join(dir,'users.json')).ready,/已有/);assert.ok(before.equals(await readFile(file)));
});

test('existing SQLite is reused without reseeding even when its initialization marker is missing',async t=>{
 const old=await legacy(t),{users,library,store}=await open(t,old.file),c=await library.personal(old.aId);const saved=await library.savePersonal(old.aId,{...c,decks:[],selected:[null,null]});const identity=store.stmt('SELECT database_id FROM schema_migrations').get().database_id;users.close();await rm(store.file+'.initialized');const next=await open(t,old.file);assert.deepEqual(await next.library.personal(old.aId),saved);assert.equal(next.store.stmt('SELECT database_id FROM schema_migrations').get().database_id,identity);assert.equal(next.store.stmt('SELECT COUNT(*) AS n FROM schema_migrations').get().n,1);
});

test('a missing database with stale JSON and a SQLite backup fails instead of importing stale data',async t=>{
 const old=await legacy(t),{users,store}=await open(t,old.file);await store.exportBackup(path.join(old.dir,'backups','saved.sqlite'));users.close();await rm(store.file);await rm(store.file+'.initialized');await assert.rejects(new Users(old.file).ready,/备份/);await assert.rejects(stat(store.file),e=>e.code==='ENOENT');
});
