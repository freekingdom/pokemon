import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm,stat} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {Users} from '../server/users.mjs';
import {passwordError} from '../dist/password-policy.js';
async function fixture(t){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-users-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;const admin=await users.login({username:'admin',password:'123456'});return {users,file,dir,admin:admin.token};}
const register=(users,username='trainer')=>users.register({username,password:'Trainer1!'});

test('a successful login replaces the same account session without affecting other accounts or saved data',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');
 const one=await users.login({username:u.username,password:'Trainer1!'}),before=structuredClone(users.db);
 await assert.rejects(users.login({username:u.username,password:'wrong!'}),/不正确/);assert.equal((await users.session(one.token)).id,u.id);
 const two=await users.login({username:u.username.toUpperCase(),password:'Trainer1!'});
 assert.equal(await users.session(one.token),null);assert.match(users.sessionMessage(one.token),/其他浏览器或设备/);assert.equal((await users.session(two.token)).id,u.id);assert.ok(await users.session(admin));assert.deepEqual(users.db,before);
 users.logout(one.token);assert.equal(users.sessionMessage(one.token),null);assert.equal((await users.session(two.token)).id,u.id);
 const nextAdmin=await users.login({username:'admin',password:'123456'});assert.equal(await users.session(admin),null);assert.ok(await users.session(nextAdmin.token));assert.ok(await users.session(two.token));
});

test('concurrent logins leave exactly one valid session and failed disabled logins do not replace an active account',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');
 const logins=await Promise.all(Array.from({length:5},()=>users.login({username:u.username,password:'Trainer1!'})));
 const states=await Promise.all(logins.map(s=>users.session(s.token)));assert.equal(states.filter(Boolean).length,1);assert.equal(users.sessions.size,2);assert.ok(await users.session(admin));
 await users.setDisabled(admin,u.id,true);await assert.rejects(users.login({username:u.username,password:'Trainer1!'}),/禁用/);assert.ok(await users.session(admin));assert.equal(users.sessions.size,1);
});

test('replacement notices expire and expired sessions do not block a fresh login',async t=>{
 const {users}=await fixture(t),one=await users.login({username:'admin',password:'123456'});
 for(const s of users.sessions.values())s.expires=0;
 const two=await users.login({username:'admin',password:'123456'});assert.equal(await users.session(one.token),null);assert.equal(users.sessionMessage(one.token),null);
 const three=await users.login({username:'admin',password:'123456'});assert.match(users.sessionMessage(two.token),/其他浏览器或设备/);
 for(const key of users.replacedSessions.keys())users.replacedSessions.set(key,0);
 assert.equal(users.sessionMessage(two.token),null);assert.ok(await users.session(three.token));
});

test('first start creates one hashed admin; restarting preserves users and changed passwords',async t=>{
 const {users,file}=await fixture(t);await users.changePassword({username:'admin',password:'123456',newPassword:'New-admin1!'});
 const pending=await register(users);const stored=JSON.stringify(users.db);assert.ok(!stored.includes('123456')&&!stored.includes('New-admin1!')&&!stored.includes('Trainer1!'));assert.equal((await stat(users.storage.file)).mode&0o777,0o600);
 const restarted=new Users(file);await restarted.ready;assert.equal((await restarted.login({username:'admin',password:'New-admin1!'})).user.role,'admin');assert.equal(restarted.db.users.length,2);assert.equal(restarted.db.users.find(x=>x.id===pending.id).status,'pending');await assert.rejects(restarted.login({username:'admin',password:'123456'}),/不正确/);
});
test('registration never grants privileges; pending and rejected accounts cannot log in',async t=>{
 const {users,admin}=await fixture(t);const u=await users.register({username:'Trainer',password:'Trainer1!',role:'admin',status:'approved'});assert.equal(u.role,'user');assert.equal(u.status,'pending');assert.equal(u.password,undefined);
 await assert.rejects(users.login({username:'Trainer',password:'Trainer1!'}),/等待管理员审核/);await assert.rejects(register(users,'trainer'),/已被注册/);
 await users.review(admin,u.id,'rejected');await assert.rejects(users.login({username:'Trainer',password:'Trainer1!'}),/未通过/);await assert.rejects(users.review(admin,u.id,'approved'),/待审核/);
});
test('approval enables login; ordinary users cannot list, review or reset users',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:'TRAINER',password:'Trainer1!'});assert.equal((await users.session(session.token)).id,u.id);
 for(const operation of [()=>users.list(session.token),()=>users.review(session.token,u.id,'approved'),()=>users.reset(session.token,u.id)])await assert.rejects(operation(),e=>e.status===403);
 assert.ok((await users.list(admin)).every(u=>!('password'in u)));await assert.rejects(users.list('forged'),e=>e.status===401);
});
test('reset uses 111111, revokes existing sessions, preserves approval and never changes admin',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:u.username,password:'Trainer1!'});await users.reset(admin,u.id);assert.equal(await users.session(session.token),null);await assert.rejects(users.login({username:u.username,password:'Trainer1!'}),/不正确/);assert.equal((await users.login({username:u.username,password:'111111'})).user.status,'approved');await assert.rejects(users.reset(admin,users.db.users[0].id),/普通用户/);
});
test('password changes require original credentials, invalidate all sessions, and survive restart',async t=>{
 const {users,admin,file}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const one=await users.login({username:u.username,password:'Trainer1!'}),two=await users.login({username:u.username,password:'Trainer1!'});
 await assert.rejects(users.changePassword({username:u.username,password:'wrong!',newPassword:'Changed2!'}),/不正确/);await assert.rejects(users.changePassword({username:'unknown',password:'Trainer1!',newPassword:'Changed2!'}),/不正确/);await users.changePassword({username:u.username,password:'Trainer1!',newPassword:'Changed2!'});assert.equal(await users.session(one.token),null);assert.equal(await users.session(two.token),null);
 const next=new Users(file);await next.ready;await next.login({username:u.username,password:'Changed2!'});assert.equal(await next.session(one.token),null);
});
test('expiry and logout revoke sessions without touching the persisted account',async t=>{
 const {users}=await fixture(t),a=await users.login({username:'admin',password:'123456'});users.logout(a.token);assert.equal(await users.session(a.token),null);const b=await users.login({username:'admin',password:'123456'});for(const s of users.sessions.values())s.expires=0;assert.equal(await users.session(b.token),null);assert.equal(users.db.users.length,1);
});
test('concurrent registration uses transactions and prevents duplicate names',async t=>{
 const {users,file}=await fixture(t);await Promise.all(['one','two','three','four'].map(n=>register(users,n)));const results=await Promise.allSettled([register(users,'duplicate'),register(users,'DUPLICATE')]);assert.equal(results.filter(x=>x.status==='fulfilled').length,1);assert.equal(users.db.users.length,6);
});
test('failed SQL writes roll back registration and corrupt databases fail closed',async t=>{
 const {users,file}=await fixture(t),snapshot=structuredClone(users.db);users.storage.db.exec("CREATE TEMP TRIGGER fail_register BEFORE INSERT ON users BEGIN SELECT RAISE(ABORT,'simulated disk failure'); END");await assert.rejects(register(users));assert.deepEqual(users.db,snapshot);users.storage.db.exec('DROP TRIGGER fail_register');await register(users);assert.equal(users.db.users.length,2);
 const target=users.storage.file;users.close();await writeFile(target,'broken-sqlite');const corrupted=new Users(file);await assert.rejects(corrupted.ready);assert.equal(await readFile(target,'utf8'),'broken-sqlite');
});
test('username and password validation reject malformed or oversized inputs',async t=>{
 const {users}=await fixture(t);for(const username of ['',{},'a','a b','<script>','a'.repeat(33)])await assert.rejects(register(users,username));for(const password of ['',123456,'short','a'.repeat(129)])await assert.rejects(users.register({username:'valid',password}));
});

test('registration and password changes enforce all strength rules without altering stored data on failure',async t=>{
 const {users,admin,file}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:u.username,password:'Trainer1!'}),before=structuredClone(users.db);
 const invalid=['12345678','abcdefgh','ABCDEFGH','abcdef1!','ABCDEF1!','Abcdefgh','Abcdef12','Ab1!','Abcdef1 ','Abcdef1!\n','Abcdef1!\t','Abcdef1中','A1!'+ 'a'.repeat(126),null,12345678];
 for(const secret of invalid){assert.ok(passwordError(secret));await assert.rejects(users.register({username:'weakuser',password:secret}),/8至128位/);await assert.rejects(users.changePassword({username:u.username,password:'Trainer1!',newPassword:secret}),/8至128位/);}
 assert.deepEqual(users.db,before);assert.equal((await users.session(session.token)).id,u.id);
 for(const secret of ['Abcdef1!','Abcdef1@','Abcdef1#','Abcdef1$','Abcdef1+','Abcdef1-','Abcdef1_','Abcdef1[','Abcdef1\\','Ab1!'+ 'x'.repeat(124)])assert.equal(passwordError(secret),'');
 await users.changePassword({username:u.username,password:'Trainer1!',newPassword:'New-password2!'});assert.equal(await users.session(session.token),null);await users.login({username:u.username,password:'New-password2!'});
});

test('disabled accounts cannot log in or change password, sessions stay revoked after enabling and restart preserves status',async t=>{
 const {users,admin,file}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const one=await users.login({username:u.username,password:'Trainer1!'}),two=await users.login({username:u.username,password:'Trainer1!'}),password=structuredClone(users.db.users.find(x=>x.id===u.id).password);
 assert.equal((await users.setDisabled(admin,u.id,true)).status,'disabled');assert.equal(await users.session(one.token),null);assert.equal(await users.session(two.token),null);assert.equal(users.sessions.size,1);
 await assert.rejects(users.login({username:u.username,password:'Trainer1!'}),e=>e.status===403&&/禁用/.test(e.message));await assert.rejects(users.changePassword({username:u.username,password:'Trainer1!',newPassword:'Changed2!'}),e=>e.status===403);
 const next=new Users(file);await next.ready;await assert.rejects(next.login({username:u.username,password:'Trainer1!'}),/禁用/);assert.deepEqual(next.db.users.find(x=>x.id===u.id).password,password);
 const a=await next.login({username:'admin',password:'123456'});await next.reset(a.token,u.id);assert.equal(next.db.users.find(x=>x.id===u.id).status,'disabled');await assert.rejects(next.login({username:u.username,password:'111111'}),/禁用/);await next.setDisabled(a.token,u.id,false);assert.equal((await next.login({username:u.username,password:'111111'})).user.status,'approved');
 assert.equal(await users.session(one.token),null);assert.equal(await users.session(two.token),null);await users.login({username:u.username,password:'111111'});
});

test('only admins can disable approved ordinary accounts or re-enable disabled accounts',async t=>{
 const {users,admin}=await fixture(t),u=await register(users),pending=await register(users,'pendinguser'),rejected=await register(users,'rejecteduser');await users.review(admin,u.id,'approved');await users.review(admin,rejected.id,'rejected');const session=await users.login({username:u.username,password:'Trainer1!'}),snapshot=structuredClone(users.db);
 await assert.rejects(users.setDisabled('forged',u.id,true),e=>e.status===401);await assert.rejects(users.setDisabled(session.token,u.id,true),e=>e.status===403);
 for(const id of [users.db.users[0].id,pending.id,rejected.id,'missing'])await assert.rejects(users.setDisabled(admin,id,true));
 for(const disabled of [null,'true',1,undefined])await assert.rejects(users.setDisabled(admin,u.id,disabled),/操作无效/);
 await assert.rejects(users.setDisabled(admin,u.id,false),/已禁用/);assert.deepEqual(users.db,snapshot);await users.setDisabled(admin,u.id,true);await assert.rejects(users.review(admin,u.id,'approved'),/待审核/);
});

test('failed disable SQL writes preserve the account and live sessions',async t=>{
 const {users,admin}=await fixture(t),u=await register(users);await users.review(admin,u.id,'approved');const session=await users.login({username:u.username,password:'Trainer1!'}),before=structuredClone(users.db);users.storage.db.exec("CREATE TEMP TRIGGER fail_disable BEFORE UPDATE ON users BEGIN SELECT RAISE(ABORT,'simulated disk failure'); END");await assert.rejects(users.setDisabled(admin,u.id,true));assert.deepEqual(users.db,before);assert.equal((await users.session(session.token)).id,u.id);
});
