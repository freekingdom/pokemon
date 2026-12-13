import {performance} from 'node:perf_hooks';
import {TrainingBatch,trainingCatalog} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';

const args=process.argv.slice(2),values={games:10,parallel:4,seed:1,maxSteps:1000,maxTurns:200,agent:'fallback',opponent:'random'},names={'--games':'games','--parallel':'parallel','--seed':'seed','--max-steps':'maxSteps','--max-turns':'maxTurns','--agent':'agent','--opponent':'opponent','--deck-a':'deckA','--deck-b':'deckB'};
if(args.includes('--list-decks')){for(const d of trainingCatalog().decks)console.log(d.id+'\t'+d.name);process.exit(0);}
try{
 for(let i=0;i<args.length;i++){const key=names[args[i]];if(!key||args[i+1]===undefined)throw Error('Unknown or missing argument: '+args[i]);const v=args[++i];values[key]=typeof values[key]==='number'?Number(v):v;}
 if(!Number.isInteger(values.games)||values.games<1||values.games>100000)throw Error('games must be 1..100000');if(!Number.isInteger(values.parallel)||values.parallel<1||values.parallel>128)throw Error('parallel must be 1..128');
 if(!Number.isInteger(values.seed)||values.seed<0||values.seed>0xffffffff)throw Error('seed must be an unsigned 32-bit integer');
 const start=performance.now(),totals={games:0,wins:[0,0],ties:0,truncated:0,steps:0},decks=values.deckA||values.deckB?[values.deckA||trainingCatalog().decks[0].id,values.deckB||trainingCatalog().decks[1].id]:undefined;
 for(let offset=0;offset<values.games;offset+=values.parallel){
  const size=Math.min(values.parallel,values.games-offset),batch=new TrainingBatch({size,maxSteps:values.maxSteps,maxTurns:values.maxTurns});
  try{
   const packets=await batch.reset({seed:(values.seed+offset)>>>0,...(decks?{decks}:{})}),agents=packets.map((p,i)=>[baselineAgent(values.agent,(values.seed+offset+i)>>>0),baselineAgent(values.opponent,(values.seed+offset+i+100000)>>>0)]);
   while(packets.some(p=>p.decision)){const commands=packets.flatMap((p,envId)=>p.decision?[{envId,selection:agents[envId][p.player](p)}]:[]);for(const {envId,transition,error}of await batch.step(commands)){if(error)throw Error(`Environment ${envId}: ${error.message}`);packets[envId]=transition;}}
   for(const p of packets){totals.games++;totals.steps+=p.steps;if(p.truncated)totals.truncated++;else if(p.info.winner==='tie')totals.ties++;else totals.wins[p.info.winner]++;console.log(JSON.stringify({type:'episode',game:totals.games,seed:p.info.seed,winner:p.info.winner,terminated:p.terminated,truncated:p.truncated,reason:p.info.reason,steps:p.steps}));}
  }finally{await batch.close();}
 }
 const seconds=(performance.now()-start)/1000;console.log(JSON.stringify({type:'summary',...totals,seconds:Number(seconds.toFixed(3)),stepsPerSecond:Math.round(totals.steps/seconds)}));
}catch(error){console.error(error.message);process.exitCode=1;}
