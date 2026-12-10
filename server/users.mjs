import {randomBytes,randomUUID,scrypt as scryptCallback,timingSafeEqual,createHash} from 'node:crypto';
import {promisify} from 'node:util';
import {mkdir,readFile,open,rename,unlink,chmod} from 'node:fs/promises';
import path from 'node:path';
import {passwordError} from '../dist/password-policy.js';
const scrypt=promisify(scryptCallback),sessionHash=token=>createHash('sha256').update(token).digest('hex');
export class AuthError extends Error{constructor(message,status=400){super(message);this.status=status;}}
const requireValue=(ok,message,status)=>{if(!ok)throw new AuthError(message,status);};
function username(value){requireValue(typeof value==='string','请填写用户名。');const name=value.trim();requireValue(/^[\p{L}\p{N}_-]{3,32}$/u.test(name),'用户名须为3至32位中英文、数字、下划线或短横线。');return name;}
function password(value){requireValue(typeof value==='string'&&value.length>=6&&value.length<=128,'密码长度须为6至128位。');return value;}
function newPassword(value){const error=passwordError(value);requireValue(!error,error);return value;}
async function hashPassword(value){const salt=randomBytes(16).toString('hex'),hash=await scrypt(value,salt,64);return {algorithm:'scrypt',salt,hash:hash.toString('hex')};}
async function verify(value,record){if(typeof value!=='string'||value.length>128)return false;const hash=await scrypt(value,record.salt,64);return timingSafeEqual(hash,Buffer.from(record.hash,'hex'));}
export const publicUser=u=>({id:u.id,username:u.username,role:u.role,status:u.status,createdAt:u.createdAt,updatedAt:u.updatedAt});

// One service process owns this file. Writes are serialized, then atomically renamed.
export class Users{
 constructor(file){this.file=path.resolve(file);this.sessions=new Map();this.queue=Promise.resolve();this.ready=this.initialize();}
 async initialize(){
  await mkdir(path.dirname(this.file),{recursive:true,mode:0o700});
  try{
   const db=JSON.parse(await readFile(this.file,'utf8'));
   requireValue(db.version===1&&Array.isArray(db.users)&&db.users.length>0,'用户文件格式无效，已停止读取，原文件未修改。',500);
   const names=new Set(),ids=new Set();
   for(const u of db.users){requireValue(typeof u.id==='string'&&!ids.has(u.id)&&username(u.username)===u.username&&!names.has(u.username.toLowerCase())&&['admin','user'].includes(u.role)&&['pending','approved','rejected','disabled'].includes(u.status)&&!(u.role==='admin'&&u.status==='disabled')&&u.password?.algorithm==='scrypt'&&/^[a-f0-9]{32}$/.test(u.password.salt)&&/^[a-f0-9]{128}$/.test(u.password.hash),'用户文件内容无效，原文件未修改。',500);ids.add(u.id);names.add(u.username.toLowerCase());}
   requireValue(db.users.some(u=>u.role==='admin'&&u.status==='approved'),'用户文件缺少已启用的管理员，原文件未修改。',500);
   this.db=db;await chmod(this.file,0o600);
  }catch(e){
   if(e.code!=='ENOENT')throw e;
   const now=new Date().toISOString();this.db={version:1,users:[{id:randomUUID(),username:'admin',role:'admin',status:'approved',password:await hashPassword('123456'),createdAt:now,updatedAt:now}]};await this.write(this.db);
  }
 }
 async write(db){
  const temp=this.file+'.'+randomBytes(8).toString('hex')+'.tmp';let handle;
  try{handle=await open(temp,'wx',0o600);await handle.writeFile(JSON.stringify(db,null,2)+'\n');await handle.sync();await handle.close();handle=null;await rename(temp,this.file);}
  finally{await handle?.close();await unlink(temp).catch(e=>{if(e.code!=='ENOENT')throw e;});}
 }
 async read(){await this.ready;await this.queue;return this.db;}
 async mutate(fn){
  await this.ready;
  const task=this.queue.then(async()=>{const next=structuredClone(this.db),result=await fn(next);await this.write(next);this.db=next;return result;});
  this.queue=task.catch(()=>{});return task;
 }
 async register(input){
  const name=username(input.username),secret=newPassword(input.password),record=await hashPassword(secret);
  return this.mutate(db=>{requireValue(!db.users.some(u=>u.username.toLowerCase()===name.toLowerCase()),'此用户名已被注册。',409);requireValue(db.users.length<10000,'用户数量已达上限，请联系管理员。');const now=new Date().toISOString(),u={id:randomUUID(),username:name,role:'user',status:'pending',password:record,createdAt:now,updatedAt:now};db.users.push(u);return publicUser(u);});
 }
 async credentials(input){
  const name=username(input.username),secret=password(input.password),db=await this.read(),u=db.users.find(u=>u.username.toLowerCase()===name.toLowerCase());
  // Still hash unknown accounts, so failed logins have the same expensive step.
  const valid=await verify(secret,u?.password||db.users[0].password);
  requireValue(u&&valid,'用户名或密码不正确。',401);
  const current=(await this.read()).users.find(x=>x.id===u.id);
  requireValue(current.password.hash===u.password.hash,'密码已更新，请重新输入。',401);
  requireValue(current.status==='approved',current.status==='pending'?'账号正在等待管理员审核，通过后才能登录。':current.status==='disabled'?'账号已被禁用，请联系管理员。':'注册申请未通过审核，请联系管理员。',403);return current;
 }
 async login(input){
  const u=await this.credentials(input),token=randomBytes(32).toString('hex');this.pruneSessions();this.sessions.set(sessionHash(token),{userId:u.id,passwordHash:u.password.hash,expires:Date.now()+7*86400000});return {token,user:publicUser(u)};
 }
 pruneSessions(){for(const [key,s]of this.sessions)if(s.expires<=Date.now())this.sessions.delete(key);requireValue(this.sessions.size<10000,'登录会话过多，请稍后再试。',429);}
 async session(token){
  if(typeof token!=='string'||!/^\w{64}$/.test(token))return null;
  const db=await this.read(),key=sessionHash(token),s=this.sessions.get(key);
  if(!s)return null;const u=db.users.find(u=>u.id===s.userId);
  if(s.expires<=Date.now()||u?.status!=='approved'||u.password.hash!==s.passwordHash){this.sessions.delete(key);return null;}return publicUser(u);
 }
 logout(token){if(typeof token==='string')this.sessions.delete(sessionHash(token));}
 revoke(id){for(const [key,s]of this.sessions)if(s.userId===id)this.sessions.delete(key);}
 async changePassword(input){
  const next=newPassword(input.newPassword),u=await this.credentials(input),record=await hashPassword(next);
  await this.mutate(db=>{const current=db.users.find(x=>x.id===u.id);requireValue(current.status==='approved','账号当前不可用，请联系管理员。',403);requireValue(current.password.hash===u.password.hash,'密码已更新，请重新输入。',401);current.password=record;current.updatedAt=new Date().toISOString();});this.revoke(u.id);
 }
 async admin(token){const u=await this.session(token);requireValue(u,'请先登录。',401);requireValue(u.role==='admin','只有管理员可以执行此操作。',403);return u;}
 async list(token){await this.admin(token);return (await this.read()).users.map(publicUser);}
 async review(token,id,status){
  await this.admin(token);requireValue(['approved','rejected'].includes(status),'审核操作无效。');
  return this.mutate(db=>{const u=db.users.find(x=>x.id===id);requireValue(u&&u.role==='user'&&u.status==='pending','只能审核待审核的普通用户。');u.status=status;u.updatedAt=new Date().toISOString();return publicUser(u);});
 }
 async reset(token,id){
  await this.admin(token);const record=await hashPassword('111111');
  await this.mutate(db=>{const u=db.users.find(x=>x.id===id);requireValue(u&&u.role==='user','只能重置普通用户的密码。');u.password=record;u.updatedAt=new Date().toISOString();});this.revoke(id);
 }
 async setDisabled(token,id,disabled){
  await this.admin(token);requireValue(typeof disabled==='boolean','禁用操作无效。');
  const result=await this.mutate(db=>{const u=db.users.find(x=>x.id===id);requireValue(u&&u.role==='user','只能禁用或启用普通用户。');requireValue(u.status===(disabled?'approved':'disabled'),disabled?'只能禁用已通过审核的用户。':'只能启用已禁用的用户。');u.status=disabled?'disabled':'approved';u.updatedAt=new Date().toISOString();return publicUser(u);});
  this.revoke(id);return result;
 }
}
