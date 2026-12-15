// Local JSONL RPC worker for the universal PTCG teacher (training/teacher.mjs).
// Receives only the masked decision packet that policies see; does not modify engine or rulesFingerprint.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import readline from 'node:readline';
import {teacherAgent} from '../training/teacher.mjs';

const teacherFingerprint=createHash('sha256')
 .update(readFileSync(new URL('../training/teacher.mjs',import.meta.url)))
 .update(readFileSync(new URL(import.meta.url)))
 .digest('hex');

const decide=teacherAgent();
const input=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
let closing=false;

for await(const line of input){
 let request;
 try{
  if(line.length>4194304)throw Error('Request exceeds 4 MiB');
  request=JSON.parse(line);
  if(!request||typeof request!=='object'||Array.isArray(request))throw Error('Expected an object');
  let result;
  switch(request.command){
   case 'info':
    result={teacherFingerprint};
    break;
   case 'decide':
    result=decide(request.packet);
    break;
   case 'decide_batch':
    if(!Array.isArray(request.items))throw Error('Expected items array');
    result=request.items.map(item=>({id:item.id,selection:decide(item.packet)}));
    break;
   case 'shutdown':
    result={closed:true};
    closing=true;
    break;
   default:
    throw Error('Unknown command');
  }
  process.stdout.write(JSON.stringify({requestId:request.requestId??null,result})+'\n');
 }catch(error){
  process.stdout.write(JSON.stringify({requestId:request?.requestId??null,error:{message:error.message}})+'\n');
 }
 if(closing)break;
}
input.close();
