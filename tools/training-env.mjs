import readline from 'node:readline';
import {TrainingBatch,trainingCatalog} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';

// Local JSONL RPC. stdout contains responses only; no network listener or DB.
const input=readline.createInterface({input:process.stdin,crlfDelay:Infinity});let batch=new TrainingBatch(),closing=false;
const baselines=new Map();
for await(const line of input){
 let request;
 try{
  if(line.length>2097152)throw Error('Request exceeds 2 MiB');request=JSON.parse(line);if(!request||typeof request!=='object'||Array.isArray(request))throw Error('Expected an object');let result;
  const envId=request.envId??0,env=()=>{if(!Number.isInteger(envId)||!batch.envs[envId])throw Error('Unknown envId');return batch.envs[envId];};
  switch(request.command){
   case 'configure':{const next=new TrainingBatch(request.options||{});await batch.close();batch=next;baselines.clear();result={size:batch.envs.length};break;}
   case 'catalog':result=trainingCatalog();break;
   case 'reset':result=await env().reset(request.options);for(const key of baselines.keys())if(key.startsWith(envId+':'))baselines.delete(key);break;
   case 'observe':result=env().observe();break;
   case 'final_view':result=env().finalView(request.seat);break;
   case 'truncate':result=await env().truncate(request.reason);break;
   case 'baseline':{const packet=env().observe(),kind=request.kind||'random',key=`${envId}:${packet.episode}:${packet.player}:${kind}`;if(!baselines.has(key))baselines.set(key,baselineAgent(kind,(packet.info.seed+packet.player*100003)>>>0));result=baselines.get(key)(packet);break;}
   case 'step':result=await env().step(request.selection);break;
   case 'batch_reset':result=await batch.reset(request.options);baselines.clear();break;
   case 'batch_step':result=await batch.step(request.commands);break;
   case 'close':await env().close();result={closed:true};break;
   case 'shutdown':await batch.close();result={closed:true};closing=true;break;
   default:throw Error('Unknown command');
  }
  process.stdout.write(JSON.stringify({requestId:request.requestId??null,result})+'\n');
 }catch(error){process.stdout.write(JSON.stringify({requestId:request?.requestId??null,error:{message:error.message}})+'\n');}
 if(closing)break;
}
await batch.close();input.close();
