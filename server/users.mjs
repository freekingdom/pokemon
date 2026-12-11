import {randomBytes,randomUUID,createHash} from 'node:crypto';
import path from 'node:path';
import {AuthError,username,password,newPassword,hashPassword,verify,publicUser} from './account-model.mjs';
import {SqliteStore} from './sqlite-store.mjs';
export {AuthError,publicUser} from './account-model.mjs';
const sessionHash=token=>createHash('sha256').update(token).digest('hex');
const requireValue=(ok,message,status)=>{if(!ok)throw new AuthError(message,status);};
export class Users{
 constructor(file,{databaseFile}={}){this.file=path.resolve(file);this.sessions=new Map();this.replacedSessions=new Map();this.storage=new SqliteStore({legacyFile:this.file,databaseFile});this.ready=this.storage.ready;}
 get db(){return {version:1,users:this.storage.allUsers()};}
 async read(){await this.ready;return this.db;}
 async register(input){
  const name=username(input.username),record=await hashPassword(newPassword(input.password));await this.ready;
  return this.storage.transaction(()=>{requireValue(!this.storage.userByName(name),'此用户名已被注册。',409);requireValue(this.storage.stmt('SELECT COUNT(*) AS n FROM users').get().n<10000,'用户数量已达上限，请联系管理员。');const now=new Date().toISOString(),u={id:randomUUID(),username:name,role:'user',status:'pending',password:record,createdAt:now,updatedAt:now};this.storage.insertUser(u);return publicUser(u);});
 }
 async credentials(input){
  const name=username(input.username),secret=password(input.password);await this.ready;const u=this.storage.userByName(name),fallback=u??this.storage.user(this.storage.stmt('SELECT * FROM users LIMIT 1').get());
  const valid=await verify(secret,fallback.password);requireValue(u&&valid,'用户名或密码不正确。',401);
  const current=this.storage.userById(u.id);requireValue(current&&current.password.hash===u.password.hash,'密码已更新，请重新输入。',401);
  requireValue(current.status==='approved',current.status==='pending'?'账号正在等待管理员审核，通过后才能登录。':current.status==='disabled'?'账号已被禁用，请联系管理员。':'注册申请未通过审核，请联系管理员。',403);return current;
 }
 async login(input){
  const u=await this.credentials(input),token=randomBytes(32).toString('hex');this.pruneSessions(u.id);this.revoke(u.id,true);this.sessions.set(sessionHash(token),{userId:u.id,passwordHash:u.password.hash,expires:Date.now()+7*86400000});return {token,user:publicUser(u)};
 }
 pruneSessions(replacingId){const now=Date.now();for(const [key,s]of this.sessions)if(s.expires<=now)this.sessions.delete(key);for(const [key,expires]of this.replacedSessions)if(expires<=now)this.replacedSessions.delete(key);requireValue(this.sessions.size<10000||[...this.sessions.values()].some(s=>s.userId===replacingId),'登录会话过多，请稍后再试。',429);}
 async session(token){
  if(typeof token!=='string'||!/^\w{64}$/.test(token))return null;
  await this.ready;const key=sessionHash(token),s=this.sessions.get(key);
  if(!s)return null;const u=this.storage.userById(s.userId);
  if(s.expires<=Date.now()||u?.status!=='approved'||u.password.hash!==s.passwordHash){this.sessions.delete(key);return null;}return publicUser(u);
 }
 sessionMessage(token){if(typeof token!=='string')return null;const key=sessionHash(token),expires=this.replacedSessions.get(key);if(expires>Date.now())return '账号已在其他浏览器或设备登录，请重新登录。';this.replacedSessions.delete(key);return null;}
 logout(token){if(typeof token==='string'){const key=sessionHash(token);this.sessions.delete(key);this.replacedSessions.delete(key);}}
 revoke(id,replaced=false){for(const [key,s]of this.sessions)if(s.userId===id){this.sessions.delete(key);if(replaced&&s.expires>Date.now())this.replacedSessions.set(key,s.expires);}while(this.replacedSessions.size>10000)this.replacedSessions.delete(this.replacedSessions.keys().next().value);}

 async changePassword(input){
  const next=newPassword(input.newPassword),u=await this.credentials(input),record=await hashPassword(next);
  this.storage.transaction(()=>{const current=this.storage.userById(u.id);requireValue(current.status==='approved','账号当前不可用，请联系管理员。',403);requireValue(current.password.hash===u.password.hash,'密码已更新，请重新输入。',401);current.password=record;current.updatedAt=new Date().toISOString();this.storage.updateUser(current);});this.revoke(u.id);
 }
 async admin(token){const u=await this.session(token);requireValue(u,'请先登录。',401);requireValue(u.role==='admin','只有管理员可以执行此操作。',403);return u;}
 async list(token){await this.admin(token);return this.storage.allUsers().map(publicUser);}
 async review(token,id,status){
  await this.admin(token);requireValue(['approved','rejected'].includes(status),'审核操作无效。');
  return this.storage.transaction(()=>{const u=this.storage.userById(id);requireValue(u&&u.role==='user'&&u.status==='pending','只能审核待审核的普通用户。');u.status=status;u.updatedAt=new Date().toISOString();this.storage.updateUser(u);return publicUser(u);});
 }
 async reset(token,id){
  await this.admin(token);const record=await hashPassword('111111');
  this.storage.transaction(()=>{const u=this.storage.userById(id);requireValue(u&&u.role==='user','只能重置普通用户的密码。');u.password=record;u.updatedAt=new Date().toISOString();this.storage.updateUser(u);});this.revoke(id);
 }
 async setDisabled(token,id,disabled){
  await this.admin(token);requireValue(typeof disabled==='boolean','禁用操作无效。');
  const result=this.storage.transaction(()=>{const u=this.storage.userById(id);requireValue(u&&u.role==='user','只能禁用或启用普通用户。');requireValue(u.status===(disabled?'approved':'disabled'),disabled?'只能禁用已通过审核的用户。':'只能启用已禁用的用户。');u.status=disabled?'disabled':'approved';u.updatedAt=new Date().toISOString();this.storage.updateUser(u);return publicUser(u);});this.revoke(id);return result;
 }
 close(){this.storage.close();}
}
