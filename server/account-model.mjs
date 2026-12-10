import {randomBytes,scrypt as scryptCallback,timingSafeEqual} from 'node:crypto';
import {promisify} from 'node:util';
import {passwordError} from '../dist/password-policy.js';
const scrypt=promisify(scryptCallback);
export class AuthError extends Error{constructor(message,status=400){super(message);this.status=status;}}
const requireValue=(ok,message,status)=>{if(!ok)throw new AuthError(message,status);};
export function username(value){requireValue(typeof value==='string','请填写用户名。');const name=value.trim();requireValue(/^[\p{L}\p{N}_-]{3,32}$/u.test(name),'用户名须为3至32位中英文、数字、下划线或短横线。');return name;}
export function password(value){requireValue(typeof value==='string'&&value.length>=6&&value.length<=128,'密码长度须为6至128位。');return value;}
export function newPassword(value){const error=passwordError(value);requireValue(!error,error);return value;}
export async function hashPassword(value){const salt=randomBytes(16).toString('hex'),hash=await scrypt(value,salt,64);return {algorithm:'scrypt',salt,hash:hash.toString('hex')};}
export async function verify(value,record){if(typeof value!=='string'||value.length>128)return false;const hash=await scrypt(value,record.salt,64);return timingSafeEqual(hash,Buffer.from(record.hash,'hex'));}
export const publicUser=u=>({id:u.id,username:u.username,role:u.role,status:u.status,createdAt:u.createdAt,updatedAt:u.updatedAt});


export function validateUsers(db){
 requireValue(db?.version===1&&Array.isArray(db.users)&&db.users.length>0,'用户数据格式无效，原数据未修改。',500);
 const names=new Set(),ids=new Set();
 for(const u of db.users){requireValue(typeof u.id==='string'&&/^[a-zA-Z0-9_-]{1,100}$/.test(u.id)&&!ids.has(u.id)&&username(u.username)===u.username&&!names.has(u.username.toLowerCase())&&['admin','user'].includes(u.role)&&['pending','approved','rejected','disabled'].includes(u.status)&&!(u.role==='admin'&&u.status==='disabled')&&typeof u.createdAt==='string'&&typeof u.updatedAt==='string'&&u.password?.algorithm==='scrypt'&&/^[a-f0-9]{32}$/.test(u.password.salt)&&/^[a-f0-9]{128}$/.test(u.password.hash),'用户数据内容无效，原数据未修改。',500);ids.add(u.id);names.add(u.username.toLowerCase());}
 requireValue(db.users.some(u=>u.role==='admin'&&u.status==='approved'),'数据缺少已启用的管理员，原数据未修改。',500);
}
