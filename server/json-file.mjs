import {randomBytes} from 'node:crypto';
import {mkdir,readFile,open,rename,unlink,chmod} from 'node:fs/promises';
import path from 'node:path';
import {AuthError} from './users.mjs';

export async function writeAtomic(file,bytes){
 const temp=file+'.'+randomBytes(8).toString('hex')+'.tmp';let handle;
 try{handle=await open(temp,'wx',0o600);await handle.writeFile(bytes);await handle.sync();await handle.close();handle=null;await rename(temp,file);}
 finally{await handle?.close();await unlink(temp).catch(e=>{if(e.code!=='ENOENT')throw e;});}
}
export const jsonBytes=value=>JSON.stringify(value,null,2)+'\n';
// Each instance owns one file and one independent queue within the service process.
export class JsonFile{
 constructor(file,validate,initial){this.file=file;this.validate=validate;this.queue=Promise.resolve();this.ready=this.initialize(initial);this.ready.catch(()=>{});}
 async initialize(initial){
  await mkdir(path.dirname(this.file),{recursive:true,mode:0o700});
  try{this.value=JSON.parse(await readFile(this.file,'utf8'));this.validate(this.value);await chmod(this.file,0o600);}
  catch(e){
   if(e.code==='ENOENT'&&initial){this.value=await initial();this.validate(this.value);await this.write(this.value);return;}
   throw new AuthError(`${path.basename(this.file)} 缺失或内容无效，原文件未修改，请检查备份。`,500);
  }
 }
 async write(value){await writeAtomic(this.file,jsonBytes(value));}
 async read(){await this.ready;await this.queue;return structuredClone(this.value);}
 async mutate(fn){
  await this.ready;const task=this.queue.then(async()=>{const next=structuredClone(this.value),result=await fn(next);this.validate(next);await this.write(next);this.value=next;return result;});
  this.queue=task.catch(()=>{});return task;
 }
}
