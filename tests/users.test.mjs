import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm,stat} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Users} from '../server/users.mjs';
async function fixture(t){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-users-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;const admin=await users.login({username:'admin',password:'123456'});return {users,file,dir,admin:admin.token};}
const register=(users,username='trainer')=>users.register({username,password:'abcdef'});

test('first start creates one hashed admin; restarting preserves users and changed passwords',async t=>{
 const {users,file}=await fixture(t);await users.changePassword({username:'admin',password:'123456',newPassword:'new-admin'});
 const pending=await register(users);const stored=await readFile(file,'utf8');assert.ok(!stored.includes('123456')&&!stored.includes('new-admin')&&!stored.includes('abcdef'));assert.equal((await stat(file)).mode&0o777,0o600);
 const restarted=new Users(file);await restarted.ready;assert.equal((await restarted.login({username:'admin',password:'new-admin'})).user.role,'admin');assert.equal(restarted.db.users.length,2);assert.equal(restarted.db.users.find(x=>x.id===pending.id).status,'pending');await assert.rejects(restarted.login({username:'admin',password:'123456'}),/不正确/);
});
test('registration never grants privileges; pending and rejected accounts cannot log in',async t=>{
 const {users,admin}=await fixture(t);const u=await users.register({username:'Trainer',password:'abcdef',role:'admin',status:'approved'});assert.equal(u.role,'user');assert.equal(u.status,'pending');assert.equal(u.password,undefined);
 await assert.rejects(users.login({username:'Trainer',password:'abcdef'}),/等待管理员审核/);await assert.rejects(register(users,'trainer'),/已被注册/);
 await users.review(admin,u.id,'rejected');await assert.rejects(users.login({username:'Trainer',password:'abcdef'}),/未通过/);await assert.rejects(users.review(admin,u.id,'approved'),/待审核/);
});
test('approval enables login; ordinary users cannot list, review or reset users',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:'TRAINER',password:'abcdef'});assert.equal((await users.session(session.token)).id,u.id);
 for(const operation of [()=>users.list(session.token),()=>users.review(session.token,u.id,'approved'),()=>users.reset(session.token,u.id)])await assert.rejects(operation(),e=>e.status===403);
 assert.ok((await users.list(admin)).every(u=>!('password'in u)));await assert.rejects(users.list('forged'),e=>e.status===401);
});
test('reset uses 111111, revokes existing sessions, preserves approval and never changes admin',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:u.username,password:'abcdef'});await users.reset(admin,u.id);assert.equal(await users.session(session.token),null);await assert.rejects(users.login({username:u.username,password:'abcdef'}),/不正确/);assert.equal((await users.login({username:u.username,password:'111111'})).user.status,'approved');await assert.rejects(users.reset(admin,users.db.users[0].id),/普通用户/);
});
test('password changes require original credentials, invalidate all sessions, and survive restart',async t=>{
 const {users,admin,file}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const one=await users.login({username:u.username,password:'abcdef'}),two=await users.login({username:u.username,password:'abcdef'});
 await assert.rejects(users.changePassword({username:u.username,password:'wrong!',newPassword:'ghijkl'}),/不正确/);await assert.rejects(users.changePassword({username:'unknown',password:'abcdef',newPassword:'ghijkl'}),/不正确/);await users.changePassword({username:u.username,password:'abcdef',newPassword:'ghijkl'});assert.equal(await users.session(one.token),null);assert.equal(await users.session(two.token),null);
 const next=new Users(file);await next.ready;await next.login({username:u.username,password:'ghijkl'});assert.equal(await next.session(one.token),null);
});
test('expiry and logout revoke sessions without touching the persisted account',async t=>{
 const {users}=await fixture(t),a=await users.login({username:'admin',password:'123456'});users.logout(a.token);assert.equal(await users.session(a.token),null);const b=await users.login({username:'admin',password:'123456'});for(const s of users.sessions.values())s.expires=0;assert.equal(await users.session(b.token),null);assert.equal(users.db.users.length,1);
});
test('concurrent registration serializes file writes and prevents duplicate names',async t=>{
 const {users,file}=await fixture(t);await Promise.all(['one','two','three','four'].map(n=>register(users,n)));const results=await Promise.allSettled([register(users,'duplicate'),register(users,'DUPLICATE')]);assert.equal(results.filter(x=>x.status==='fulfilled').length,1);assert.equal(JSON.parse(await readFile(file,'utf8')).users.length,6);
});
test('invalid or corrupt files fail closed without overwriting them; failed writes leave memory intact',async t=>{
 const {users,file,dir}=await fixture(t);const snapshot=structuredClone(users.db);users.file=path.join(dir,'missing','users.json');await assert.rejects(register(users));assert.deepEqual(users.db,snapshot);users.file=file;await register(users);assert.equal(users.db.users.length,2);
 await writeFile(file,'broken-json');const corrupted=new Users(file);await assert.rejects(corrupted.ready);assert.equal(await readFile(file,'utf8'),'broken-json');
});
test('username and password validation reject malformed or oversized inputs',async t=>{
 const {users}=await fixture(t);for(const username of ['',{},'a','a b','<script>','a'.repeat(33)])await assert.rejects(register(users,username));for(const password of ['',123456,'short','a'.repeat(129)])await assert.rejects(users.register({username:'valid',password}));
});
