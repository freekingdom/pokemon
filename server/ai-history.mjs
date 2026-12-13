import {createHash} from 'node:crypto';

export const AI_HISTORY_LIMIT=12;
const source=decision=>({'千问模型':'model','规则回退':'fallback','规则确认':'rule'}[decision.source]||'rule');
// Canonicalize unordered zones, using only the already masked model observation.
function positionKey(obs){
 const sort=items=>items.map(canonical).sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
 function canonical(value,key=''){
  if(Array.isArray(value))return ['hand','bench','energies','discard'].includes(key)?sort(value):value.map(v=>canonical(v));
  if(value&&typeof value==='object')return Object.fromEntries(Object.keys(value).sort().filter(k=>value[k]!==undefined).map(k=>[k,canonical(value[k],k)]));
  return value;
 }
 const facts={phase:obs.phase,turn:obs.turn,current:obs.current,first:obs.first,setupDone:obs.setupDone,players:obs.players,stadium:obs.stadium,knownDeckTop:obs.knownDeckTop?.cards,choice:obs.choice,allowedOperations:obs.allowedOperations,candidates:obs.candidates?.map(c=>c.description).sort()};
 return createHash('sha256').update(JSON.stringify(canonical(facts))).digest('hex');
}

export class AIDecisionHistory{
 constructor(){this.clear();}
 clear(){this.sequence=0;this.entries=[];this.positions=new Map();this.scope=null;}
 add(obs,data){const entry={step:++this.sequence,phase:obs.phase,turn:obs.turn??0,...data};this.entries.push(entry);if(this.entries.length>AI_HISTORY_LIMIT)this.entries.shift();return entry;}
 action(obs,action,description,decision){return this.add(obs,{kind:'action',action:structuredClone(action),description,source:source(decision),outcome:'pending'});}
 settle(entry,outcome,message){if(entry?.outcome!=='pending')return;entry.outcome=outcome;if(message)entry.message=String(message).slice(0,160);}
 choice(obs,result,decision){
  const operation=result.operation||'select',targets=operation==='select'?result.ids.map(id=>{
   const o=obs.choice.options.find(o=>o.id===id);
   // A masked prize choice never retains its real identity or deck position.
   if(o.card?.hidden)return {hidden:true};
   return {...(o.label?{label:o.label}:{}),...(o.card?.key?{cardKey:o.card.key}:{}),...(o.mon?{monId:o.mon.id}:{})};
  }):[];
  return this.add(obs,{kind:'choice',title:obs.choice.title,operation,targets,source:source(decision),outcome:'submitted'});
 }
 context(obs){
  const scope=`${obs.phase}:${obs.turn??0}`;if(this.scope!==scope){this.positions.clear();this.scope=scope;}
  const key=positionKey(obs),last=this.positions.get(key);let visit=last;
  if(!last||last.step!==this.sequence){visit={count:(last?.count||0)+1,step:this.sequence,interval:last?this.sequence-last.step:0};this.positions.delete(key);this.positions.set(key,visit);if(this.positions.size>128)this.positions.delete(this.positions.keys().next().value);}
  return {recentActions:structuredClone(this.entries),...(visit.count>1?{repetition:{sameVisiblePositionVisits:visit.count,stepsSincePreviousVisit:visit.interval,message:`同一阶段/回合内，当前可见局面和选择已第${visit.count}次出现，距上次出现经过${visit.interval}项动作或选择。请结合近期实际操作，自主判断是否调整计划。`}}:{})};
 }
}
