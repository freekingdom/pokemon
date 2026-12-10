import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Users} from '../server/users.mjs';
import {Collections} from '../server/collections.mjs';
import {validateDeck} from '../dist/decks.js';
async function fixture(t){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-collections-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;const admin=await users.login({username:'admin',password:'123456'}),a=await users.register({username:'alice',password:'Trainer1!'}),b=await users.register({username:'bobby',password:'Trainer1!'});await users.review(admin.token,a.id,'approved');await users.review(admin.token,b.id,'approved');const library=new Collections(users);await library.ready;return {users,library,file,admin,a,b};}
test('battle decks are current private copies, never shared presets or another account decks',async t=>{
 const {library,a,b}=await fixture(t),own=await library.personal(a.id),other=await library.personal(b.id),original=own.decks[0];
 own.decks=[{...original,id:'a-only',name:'个人改名',list:{ralts:4,psychic:56}}];own.selected=['a-only','a-only'];await library.savePersonal(a.id,own);
 await assert.rejects(library.battleDeck(a.id,original.id),/不在你的/);await assert.rejects(library.battleDeck(b.id,'a-only'),/不在你的/);
 const snapshot=await library.battleDeck(a.id,'a-only');assert.equal(snapshot.name,'个人改名');assert.deepEqual(snapshot.list,{ralts:4,psychic:56});snapshot.name='客户端修改';assert.equal((await library.battleDeck(a.id,'a-only')).name,'个人改名');
 const next=await library.personal(a.id);next.decks=[];next.selected=[null,null];await library.savePersonal(a.id,next);await assert.rejects(library.battleDeck(a.id,'a-only'),/不在你的/);assert.deepEqual(await library.personal(b.id),other);
});
test('saved personal drafts cannot be selected for battle',async t=>{
 const {library,a}=await fixture(t),own=await library.personal(a.id);own.decks.push({id:'draft',name:'个人草稿',list:{ralts:1}});await library.savePersonal(a.id,own);
 await assert.rejects(library.battleDeck(a.id,'draft'),/尚未通过检查/);await assert.rejects(library.battleDeck(a.id,null),/我的卡组/);
});
test('each account is seeded once from independent copies of all shared presets',async t=>{
 const {library,a,b}=await fixture(t),presets=await library.presets(),one=await library.personal(a.id),two=await library.personal(b.id);assert.equal(presets.decks.length,11);assert.ok(presets.decks.every(d=>validateDeck(d).valid));assert.deepEqual(one,two);assert.equal(one.revision,1);one.decks[0].name='私人名称';one.decks[0].list.fire=1;const saved=await library.savePersonal(a.id,one);assert.equal(saved.revision,2);assert.notEqual((await library.personal(b.id)).decks[0].name,'私人名称');assert.notEqual((await library.presets()).decks[0].name,'私人名称');
});
test('private edits, new drafts and battle selections survive service restarts',async t=>{
 const {library,file,a}=await fixture(t),one=await library.personal(a.id);one.decks[0].name='跨浏览器保存';one.decks.push({id:'new-own',name:'个人新草稿',list:{ralts:1}});one.selected=[one.decks[2].id,one.decks[3].id];const saved=await library.savePersonal(a.id,one);
 const restarted=new Users(file);await restarted.ready;const next=new Collections(restarted);await next.ready;assert.deepEqual(await next.personal(a.id),saved);const db=JSON.parse(await readFile(file,'utf8'));assert.equal(Object.hasOwn(db.users.find(u=>u.id===a.id),'collection'),false);assert.equal(JSON.parse(await readFile(next.personalPath(a.id),'utf8')).decks.at(-1).name,'个人新草稿');
});
test('only admin edits or adds valid shared presets; existing personal copies never change',async t=>{
 const {library,users,admin,a,b}=await fixture(t),privateBefore=await library.personal(a.id),presets=await library.presets(),ordinary=await users.login({username:'alice',password:'Trainer1!'}),edited={...presets.decks[0],name:'共享修改'};
 await assert.rejects(library.savePreset(ordinary.token,edited,presets.revision),e=>e.status===403);await assert.rejects(library.savePreset(null,edited,presets.revision),e=>e.status===401);
 const changed=await library.savePreset(admin.token,edited,presets.revision);assert.equal(changed.decks[0].name,'共享修改');assert.deepEqual(await library.personal(a.id),privateBefore);
 const added=await library.savePreset(admin.token,{...edited,id:'shared-new',name:'共享新增'},changed.revision);assert.equal(added.decks.length,12);const newcomer=await library.personal(b.id);assert.equal(newcomer.decks.length,12);assert.equal(newcomer.decks[0].name,'共享修改');assert.deepEqual(await library.personal(a.id),privateBefore);
 const restarted=new Collections(new Users(library.users.file));await restarted.ready;assert.deepEqual(await restarted.presets(),added);
});
test('private drafts are allowed; malformed data and illegal shared decks are rejected without writes',async t=>{
 const {library,admin,a}=await fixture(t),before=await library.personal(a.id),presets=await library.presets();const draft=structuredClone(before);draft.decks[0].list={};await library.savePersonal(a.id,draft);
 for(const patch of [{decks:[]},{selected:['other','other']},{decks:[{id:'bad',name:'bad',list:{unknown:1}}]},{decks:[{id:'bad',name:'bad',list:{ralts:1.5}}]},{decks:[{id:'bad',name:'bad',list:[]}]},{decks:[before.decks[0],before.decks[0]]}])await assert.rejects(library.savePersonal(a.id,{...before,...patch}));
 await assert.rejects(library.savePreset(admin.token,{...presets.decks[0],list:{ralts:1}},presets.revision),/预组卡须通过/);assert.deepEqual(await library.presets(),presets);
});
test('revision conflicts prevent stale tabs from overwriting either private or shared decks',async t=>{
 const {library,admin,a}=await fixture(t),one=await library.personal(a.id),two=structuredClone(one);one.decks[0].name='首先保存';await library.savePersonal(a.id,one);two.decks[0].name='过期保存';await assert.rejects(library.savePersonal(a.id,two),e=>e.status===409);assert.equal((await library.personal(a.id)).decks[0].name,'首先保存');
 const p=await library.presets();await library.savePreset(admin.token,{...p.decks[0],name:'共享首先保存'},p.revision);await assert.rejects(library.savePreset(admin.token,p.decks[1],p.revision),e=>e.status===409);
});
test('parallel writes by different users preserve both collections and account changes',async t=>{
 const {library,users,admin,a,b}=await fixture(t),one=await library.personal(a.id),two=await library.personal(b.id);one.decks[0].name='alice的卡组';two.decks[0].name='bobby的卡组';await Promise.all([library.savePersonal(a.id,one),library.savePersonal(b.id,two),users.reset(admin.token,b.id)]);assert.equal((await library.personal(a.id)).decks[0].name,'alice的卡组');assert.equal((await library.personal(b.id)).decks[0].name,'bobby的卡组');await users.login({username:'bobby',password:'111111'});
});

test('corrupt private collections stop initialization before adding defaults or altering the file',async t=>{
 const {library,file,a}=await fixture(t);await library.personal(a.id);const ownFile=library.personalPath(a.id),broken=JSON.stringify({ownerId:a.id,version:1,revision:1,decks:[],selected:[]});await writeFile(ownFile,broken);const before=await readFile(file,'utf8');const restarted=new Collections(new Users(file));await assert.rejects(restarted.ready);assert.equal(await readFile(file,'utf8'),before);assert.equal(await readFile(ownFile,'utf8'),broken);
});

test('personal deletions and an empty collection persist without affecting presets or other users',async t=>{
 const {library,file,a,b}=await fixture(t),{removePersonalDeck}=await import('../dist/decks.js'),other=await library.personal(b.id),presets=await library.presets();
 let one=await library.personal(a.id);const deleted=one.selected[0];one=await library.savePersonal(a.id,removePersonalDeck(one,deleted));assert.ok(!one.decks.some(d=>d.id===deleted));assert.ok(!one.selected.includes(deleted));
 const empty=await library.savePersonal(a.id,{...one,decks:[],selected:[null,null]});
 const restarted=new Collections(new Users(file));await restarted.ready;assert.deepEqual(await restarted.personal(a.id),empty);assert.deepEqual(await restarted.personal(b.id),other);assert.deepEqual(await restarted.presets(),presets);
 const added=await restarted.savePersonal(a.id,{...empty,decks:[{id:'first-again',name:'重新创建',list:{}}],selected:['first-again','first-again']});assert.equal(added.decks.length,1);
});
test('server rejects new and renamed duplicate names without writing, but permits different accounts to share names',async t=>{
 const {library,file,a,b}=await fixture(t),before=await library.personal(a.id),disk=await readFile(file,'utf8');
 for(const name of [before.decks[0].name,' '+before.decks[0].name+' ']){const next=structuredClone(before);next.decks.push({id:'duplicate',name,list:{}});await assert.rejects(library.savePersonal(a.id,next),/同名卡组/);assert.equal(await readFile(file,'utf8'),disk);}
 const renamed=structuredClone(before);renamed.decks[1].name=before.decks[0].name;await assert.rejects(library.savePersonal(a.id,renamed),/同名卡组/);
 const one=await library.savePersonal(a.id,{...before,decks:[...before.decks,{id:'test',name:'Test',list:{}}]});
 await assert.rejects(library.savePersonal(a.id,{...one,decks:[...one.decks,{id:'test2',name:'ＴＥＳＴ',list:{}}]}),/同名卡组/);
 const other=await library.personal(b.id);other.decks.push({id:'test',name:'Test',list:{}});await library.savePersonal(b.id,other);
 // Older versions permitted duplicates. Keep their saved contents usable while preventing new collisions.
 await (await library.personalStore(a.id)).mutate(c=>{c.decks[1].name=c.decks[0].name;});
 const legacy=await library.personal(a.id);legacy.decks[1].list={};await library.savePersonal(a.id,legacy);
});
