import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,mkdir,readdir,stat,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Users} from '../server/users.mjs';
import {Collections} from '../server/collections.mjs';
import {DECKS} from '../dist/data.js';

const updates=['raging-bolt-20261209','eevee-box-20261210'];
async function legacy(t){
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-split-'));t.after(()=>rm(dir,{recursive:true,force:true}));
 const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;
 const admin=await users.login({username:'admin',password:'123456'}),a=await users.register({username:'alice',password:'Trainer1!'}),b=await users.register({username:'bobby',password:'Trainer1!'});
 await users.review(admin.token,a.id,'approved');await users.review(admin.token,b.id,'approved');
 await users.mutate(db=>{
  db.presetLibrary={version:1,revision:7,decks:structuredClone(DECKS)};db.presetLibrary.decks[0].name='管理员编辑的预组卡';db.contentUpdates=[...updates];
  const own=db.users.find(u=>u.id===a.id);own.collection={version:1,revision:9,decks:structuredClone(DECKS.slice(0,2)),selected:[DECKS[1].id,DECKS[1].id]};own.collection.decks[0].name='我的原有编辑';own.collection.decks.push({id:'draft',name:'未完成的草稿',list:{ralts:1}});
  db.users.find(u=>u.id===b.id).collection={version:1,revision:5,decks:[],selected:[null,null]};
 });
 return {dir,file,users,admin,a,b,raw:await readFile(file,'utf8'),old:structuredClone(await users.read())};
}
const load=file=>readFile(file,'utf8').then(JSON.parse);
const openLibrary=async users=>{const library=new Collections(users);await library.ready;return library;};

test('combined file migrates without losing credentials, approvals, shared edits, drafts, deletions, selections or revisions',async t=>{
 const {dir,file,users,a,b,raw,old}=await legacy(t),library=await openLibrary(users),db=await load(file);
 assert.equal(db.deckStorage.version,1);assert.equal(Object.hasOwn(db,'presetLibrary'),false);assert.equal(Object.hasOwn(db,'contentUpdates'),false);
 for(const u of db.users){const before=structuredClone(old.users.find(x=>x.id===u.id));delete before.collection;const after=structuredClone(u);delete after.hasDeckFile;assert.deepEqual(after,before);assert.equal(Object.hasOwn(u,'collection'),false);}
 const own=old.users.find(u=>u.id===a.id).collection;assert.deepEqual(await library.personal(a.id),own);assert.deepEqual(await library.personal(b.id),old.users.find(u=>u.id===b.id).collection);
 assert.deepEqual(await library.presets(),old.presetLibrary);assert.deepEqual((await load(library.presetsFile)).contentUpdates,updates);
 assert.deepEqual(await load(library.personalPath(a.id)),{...own,ownerId:a.id});assert.equal(Object.hasOwn(await library.personal(a.id),'ownerId'),false);
 assert.equal(await readFile(path.join(dir,db.deckStorage.backup),'utf8'),raw);
 for(const p of [file,library.presetsFile,library.personalPath(a.id),library.personalPath(b.id),path.join(dir,db.deckStorage.backup)])assert.equal((await stat(p)).mode&0o777,0o600);
 for(const p of [library.deckDirectory,path.join(dir,'backups')])assert.equal((await stat(p)).mode&0o777,0o700);
 const restarted=await openLibrary(new Users(file));assert.deepEqual(await restarted.personal(a.id),own);assert.deepEqual(await restarted.personal(b.id),await library.personal(b.id));assert.deepEqual(await restarted.presets(),old.presetLibrary);
 assert.equal((await restarted.users.login({username:'alice',password:'Trainer1!'})).user.id,a.id);
});

test('ordinary deck saves write only their own file; preset saves do not rewrite accounts or private decks',async t=>{
 const {users,file,admin,a,b}=await legacy(t),library=await openLibrary(users);
 const account=await readFile(file,'utf8'),presets=await readFile(library.presetsFile,'utf8'),other=await readFile(library.personalPath(b.id),'utf8');
 const c=await library.personal(a.id);c.decks[0].name='再次编辑';await library.savePersonal(a.id,c);
 assert.equal(await readFile(file,'utf8'),account);assert.equal(await readFile(library.presetsFile,'utf8'),presets);assert.equal(await readFile(library.personalPath(b.id),'utf8'),other);
 const own=await readFile(library.personalPath(a.id),'utf8'),p=await library.presets();await library.savePreset(admin.token,{...p.decks[0],name:'共享再次编辑'},p.revision);
 assert.equal(await readFile(file,'utf8'),account);assert.equal(await readFile(library.personalPath(a.id),'utf8'),own);assert.equal(await readFile(library.personalPath(b.id),'utf8'),other);
});

test('a blocked personal write does not block another user, shared deck save, or account reset',async t=>{
 const {users,admin,a,b}=await legacy(t),library=await openLibrary(users),store=await library.personalStore(a.id),write=store.write.bind(store);
 let release,started;const gate=new Promise(r=>release=r),entered=new Promise(r=>started=r);store.write=async value=>{started();await gate;return write(value);};
 const c=await library.personal(a.id);c.decks[0].name='等待磁盘';const pending=library.savePersonal(a.id,c);await entered;
 try{
  const other=await library.personal(b.id);other.decks=[{id:'independent',name:'独立保存',list:{}}];other.selected=['independent','independent'];const p=await library.presets();
  await Promise.race([Promise.all([library.savePersonal(b.id,other),library.savePreset(admin.token,{...p.decks[0],name:'独立预组卡'},p.revision),users.reset(admin.token,b.id)]),new Promise((_,reject)=>{const timer=setTimeout(()=>reject(Error('another queue was blocked')),3000);timer.unref();})]);
  assert.equal((await library.personal(b.id)).decks[0].name,'独立保存');assert.equal((await library.presets()).decks[0].name,'独立预组卡');
 }finally{release();await pending;}
 assert.equal((await library.personal(a.id)).decks[0].name,'等待磁盘');
});

test('failed atomic rename preserves prior memory and disk and later saves recover',async t=>{
 const {dir,users,a}=await legacy(t),library=await openLibrary(users),store=await library.personalStore(a.id),before=await library.personal(a.id),file=store.file,raw=await readFile(file,'utf8');
 const blocked=path.join(dir,'blocked');await mkdir(blocked);store.file=blocked;const next=structuredClone(before);next.decks[0].name='失败后重试';
 await assert.rejects(library.savePersonal(a.id,next));store.file=file;
 assert.deepEqual(await library.personal(a.id),before);assert.equal(await readFile(file,'utf8'),raw);assert.ok(!(await readdir(dir)).some(f=>f.endsWith('.tmp')));
 const saved=await library.savePersonal(a.id,next);assert.equal(saved.revision,before.revision+1);assert.equal((await load(file)).decks[0].name,'失败后重试');
});

for(const kind of ['missing personal','corrupt personal','wrong owner','missing presets','corrupt presets'])test(`${kind} fails startup without silently replacing data`,async t=>{
 const {users,file,a,b}=await legacy(t),library=await openLibrary(users),ownFile=library.personalPath(a.id),target=kind.includes('presets')?library.presetsFile:ownFile;
 if(kind.startsWith('missing'))await rm(target);else if(kind==='wrong owner'){const c=await load(target);c.ownerId=b.id;await writeFile(target,JSON.stringify(c));}else await writeFile(target,'{broken json');
 const before=await readFile(target,'utf8').catch(e=>e.code),auth=await readFile(file,'utf8'),other=await readFile(library.personalPath(b.id),'utf8');
 await assert.rejects(new Collections(new Users(file)).ready);assert.equal(await readFile(file,'utf8'),auth);assert.equal(await readFile(target,'utf8').catch(e=>e.code),before);assert.equal(await readFile(library.personalPath(b.id),'utf8'),other);
});

test('bad legacy data is rejected before copying any deck file or rewriting accounts',async t=>{
 const {dir,file,users,b}=await legacy(t);await users.mutate(db=>{db.users.find(u=>u.id===b.id).collection.selected=[];});const raw=await readFile(file,'utf8');
 await assert.rejects(new Collections(users).ready);assert.equal(await readFile(file,'utf8'),raw);assert.deepEqual(await readdir(dir),['users.json']);
});

for(const field of ['presetLibrary','contentUpdates'])test(`invalid legacy ${field} is not replaced with defaults`,async t=>{
 const {dir,file,users}=await legacy(t);await users.mutate(db=>{db[field]=null;});const raw=await readFile(file,'utf8');
 await assert.rejects(new Collections(users).ready);assert.equal(await readFile(file,'utf8'),raw);assert.deepEqual(await readdir(dir),['users.json']);
});

test('interrupted migration retries identical partial files and keeps an exact original backup',async t=>{
 const {dir,file,users,raw,a,old}=await legacy(t);const write=users.write.bind(users);users.write=async db=>{if(db.deckStorage)throw Error('simulated final commit failure');return write(db);};
 const interrupted=new Collections(users);await assert.rejects(interrupted.ready,/simulated/);assert.equal(await readFile(file,'utf8'),raw);const partial=await readFile(interrupted.personalPath(a.id),'utf8');
 const restarted=await openLibrary(new Users(file));assert.equal(await readFile(restarted.personalPath(a.id),'utf8'),partial);assert.deepEqual(await restarted.personal(a.id),old.users.find(u=>u.id===a.id).collection);
 const db=await load(file);assert.equal(await readFile(path.join(dir,db.deckStorage.backup),'utf8'),raw);assert.equal((await readdir(path.join(dir,'backups'))).length,1);
});

test('conflicting migration targets are never overwritten',async t=>{
 const {dir,file,users,a,raw}=await legacy(t);await mkdir(path.join(dir,'decks'));const target=path.join(dir,'decks',a.id+'.json'),conflict='{"existing":"unrelated"}';await writeFile(target,conflict);
 await assert.rejects(new Collections(users).ready,/迁移目标/);assert.equal(await readFile(file,'utf8'),raw);assert.equal(await readFile(target,'utf8'),conflict);assert.deepEqual((await readdir(dir)).sort(),['decks','users.json']);
});

test('unsafe account IDs cannot create paths outside the deck directory',async t=>{
 const {dir,file,users}=await legacy(t);await users.mutate(db=>{db.users[0].id='../escape';});const raw=await readFile(file,'utf8');
 await assert.rejects(new Collections(users).ready,/用户编号/);assert.equal(await readFile(file,'utf8'),raw);assert.deepEqual(await readdir(dir),['users.json']);
});

test('new personal files seed once from current shared decks, and recover a failed account marker without reseeding',async t=>{
 const {users,admin}=await legacy(t),library=await openLibrary(users),newcomer=await users.register({username:'newcomer',password:'Trainer1!'});await users.review(admin.token,newcomer.id,'approved');
 const p=await library.presets();await library.savePreset(admin.token,{...p.decks[0],name:'新用户的初始内容'},p.revision);
 const mutate=users.mutate.bind(users);let fail=true;users.mutate=async fn=>{if(fail){fail=false;throw Error('marker write failed');}return mutate(fn);};
 await assert.rejects(library.personal(newcomer.id),/marker write failed/);const raw=await readFile(library.personalPath(newcomer.id),'utf8');
 const changed=await library.presets();await library.savePreset(admin.token,{...changed.decks[0],name:'之后的共享编辑'},changed.revision);
 const copies=await Promise.all(Array.from({length:10},()=>library.personal(newcomer.id)));assert.ok(copies.every(c=>c.decks[0].name==='新用户的初始内容'&&c.revision===1));assert.equal(await readFile(library.personalPath(newcomer.id),'utf8'),raw);assert.equal((await users.read()).users.find(u=>u.id===newcomer.id).hasDeckFile,true);
});
