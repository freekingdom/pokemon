import {readFileSync} from 'node:fs';
import {Game} from '../dist/engine.js';
import {trainingCatalog} from '../training/env.mjs';
import {trainingFieldFacts} from '../training/features.mjs';
import {trainingActionFacts,trainingChoiceFacts,trainingResourceFacts} from '../training/decision-facts.mjs';
import {numericChoiceValue} from '../server/ai-policy.mjs';

function visibleGame(visibleState){
 // Keep hidden zones strictly masked ({hidden: true}); never fabricate card keys.
 return new Game(structuredClone(visibleState));
}

function actionFeature(g,seat,a){
 const c=g.p(seat).hand.find(x=>x.id===a.id);
 const m=[g.p(seat).active,...g.p(seat).bench].filter(Boolean).find(x=>x.id===a.id);
 return {
  type:a.type,
  ...(a.id?{sourceId:a.id}:{}),
  ...(c?{cardKey:c.key}:m?{cardKey:m.stack.at(-1).key}:{}),
  ...Object.fromEntries(['index','copyIndex','nightId'].filter(k=>a[k]!==undefined).map(k=>[k,a[k]])),
 };
}

function describeAction(g,seat,a){
 const f=actionFeature(g,seat,a);
 if(a.type==='play')return `play:${f.cardKey||a.id}`;
 if(a.type==='ability')return `ability:${f.cardKey||a.id}`;
 if(a.type==='attack')return `attack:${f.cardKey||'active'}#${a.index}`;
 return a.type;
}

function describeOption(o){
 if(o.mon)return `mon:${o.mon.stack.at(-1).key}(dmg=${o.mon.damage},en=${(o.mon.energies||[]).length})`;
 if(o.card)return o.card.hidden?'card:hidden':`card:${o.card.key}`;
 return `label:${o.label||o.id}`;
}

const args=process.argv.slice(2);
const file=args[0];
const targetSeat=args[1]!==undefined?Number(args[1]):1;
if(!file){
 console.error('Usage: node tools/reconstruct-battle-packets.mjs <battles-training.jsonl> [seat]');
 process.exit(2);
}

const lines=readFileSync(file,'utf8').split('\n').filter(l=>l.trim());
const rows=lines.map(l=>JSON.parse(l));
process.stdout.write(JSON.stringify({type:'catalog',catalog:trainingCatalog()})+'\n');

let decisionIndex=0;
let context=null;
let lastResult=null;

function settleActive(){
 if(!context)return;
 lastResult={
  id:context.txId,
  seat:context.seat,
  status:'completed',
  type:context.action.type,
  ...(context.action.type==='attack'?{attack:{hpLoss:0,knockOuts:0,activeKO:false}}:{}),
 };
 process.stdout.write(JSON.stringify({type:'notify',lastActionResult:lastResult})+'\n');
 context=null;
}

for(const row of rows){
 const seat=row.seat;
 const inp=row.input;
 const s=inp.state;

 // Any new action (from either seat) implies the previous action transaction settled.
 if(!inp.choice){
  settleActive();
 }

 if(seat!==targetSeat){
  if(!inp.choice&&row.output?.action){
   context={seat,txId:`opp:${row.seq}`,action:row.output.action,selections:[],decisionIndex:row.seq,cardId:null,cardKey:null};
  }
  continue;
 }

 const g=visibleGame(s);
 const decisionId=`1:${decisionIndex}`;
 const engineActionId=context?context.txId:null;
 const ownContext=context?.seat===seat?context:null;
 const base={
  episode:1,
  steps:decisionIndex,
  player:seat,
  observation:{
   state:s,
   knownDeckTop:inp.knownDeckTop||{cards:[]},
   fieldFacts:trainingFieldFacts(g,seat),
  },
  rewards:[0,0],
  terminated:s.phase==='finished',
  truncated:false,
  info:{
   seed:0,
   first:s.first,
   reason:'',
   winner:null,
   ...(lastResult?{lastActionResult:structuredClone(lastResult)}:{}),
   ...(engineActionId?{engineActionId}:{}),
   ...(ownContext?{actionContext:structuredClone(ownContext)}:{}),
  },
 };

 if(inp.choice){
  const spec=inp.choice;
  const ordered=[...spec.options];
  if(!spec.view&&!spec.hidden&&ordered.every(o=>o.card?.key&&!o.mon)){
   ordered.sort((a,b)=>a.card.key.localeCompare(b.card.key)||a.id.localeCompare(b.id));
  }
  const origToNew=new Map(ordered.map((o,i)=>[o.id,`o${i}`]));
  const facts=trainingChoiceFacts(g,seat,spec,ownContext);
  const resource=trainingResourceFacts(g,seat,spec,ownContext);
  const options=ordered.map((o,i)=>{
   if(spec.hidden)return {id:`o${i}`,card:{hidden:true}};
   const projections=facts?.options.filter(f=>{
    if(o.mon)return f.targetId===o.mon.id;
    if(facts.kind==='switch')return f.mode===o.id;
    if(facts.kind==='recovery')return f.recoveryId===o.id;
    return f.evolutionCardKey&&f.evolutionCardKey===o.card?.key;
   });
   const numVal=numericChoiceValue(o)??(()=>{const m=o.label?.match(/^额外抽(\d+)张$/);return m?Number(m[1]):null;})();
   return {
    ...structuredClone(o),
    id:`o${i}`,
    ...(numVal!==null?{value:numVal}:{}),
    ...(projections?.length?{ruleFacts:{kind:facts.kind,options:projections}}:{}),
   };
  });
  const choice={
   title:spec.title,
   ...(resource?{resource}:{}),
   min:spec.min,
   max:spec.max,
   ...(spec.energyCost!==undefined?{energyCost:spec.energyCost}:{}),
   ...(spec.view?{view:structuredClone(spec.view)}:{}),
   options,
  };
  const allowedOperations=['select',...(spec.canCancel?['cancel']:[]),...(spec.backLabel?['back']:[])];
  const recordedIds=(row.output?.ids||[]).map(id=>origToNew.get(id)).filter(Boolean);
  const recordedSelection={decisionId,operation:row.output?.operation||'select',ids:recordedIds};
  const packet={...base,decision:{id:decisionId,kind:'choice',choice,allowedOperations}};

  process.stdout.write(JSON.stringify({
   type:'decision',
   seq:row.seq,
   turn:s.turn,
   phase:s.phase,
   seat,
   decisionSource:row.decisionSource,
   prizes:[s.players[0].prizes.length,s.players[1].prizes.length],
   title:spec.title,
   recordedSelection,
   recordedSummary:recordedIds.map(id=>describeOption(options[Number(id.slice(1))])).join(', ')||recordedSelection.operation,
   optionLabels:Object.fromEntries(options.map((o,i)=>[`o${i}`,describeOption(o)])),
   packet,
  })+'\n');

  if(recordedSelection.operation==='select'&&!spec.hidden&&ownContext){
   const chosen=recordedIds.map(id=>ordered[Number(id.slice(1))]).filter(Boolean);
   ownContext.selections.push({
    title:spec.title,
    cards:chosen.filter(o=>o.card&&!o.card.hidden).map(o=>o.card.key),
    targets:chosen.filter(o=>o.mon).map(o=>({id:o.mon.id,cardKey:o.mon.stack.at(-1).key})),
   });
   ownContext.selections=ownContext.selections.slice(-12);
  }
  decisionIndex++;
 }else{
  const actions=inp.legalActions||[];
  const cache=new Map();
  const candidates=actions.map((a,i)=>{
   const features=actionFeature(g,seat,a);
   const key=a.type==='play'?`play:${features.cardKey}`:JSON.stringify(a);
   if(!cache.has(key))cache.set(key,trainingActionFacts(g,seat,a));
   const facts=cache.get(key);
   return {id:`a${i}`,action:structuredClone(a),features:{...features,...(facts?{ruleFacts:facts}:{})}};
  });
  const recAction=row.output?.action;
  const recIdx=actions.findIndex(a=>JSON.stringify(a)===JSON.stringify(recAction));
  const fallbackIdx=recIdx>=0?recIdx:actions.findIndex(a=>a.type===recAction?.type&&a.id===recAction?.id&&a.index===recAction?.index);
  const recordedSelection=fallbackIdx>=0?{decisionId,actionId:`a${fallbackIdx}`}:null;
  const packet={...base,decision:{id:decisionId,kind:'action',candidates}};

  process.stdout.write(JSON.stringify({
   type:'decision',
   seq:row.seq,
   turn:s.turn,
   phase:s.phase,
   seat,
   decisionSource:row.decisionSource,
   prizes:[s.players[0].prizes.length,s.players[1].prizes.length],
   title:'ACTION',
   recordedSelection,
   recordedSummary:recAction?describeAction(g,seat,recAction):'unknown',
   candidateLabels:Object.fromEntries(candidates.map((c,i)=>[`a${i}`,describeAction(g,seat,c.action)])),
   packet,
  })+'\n');

  if(recAction){
   const f=actionFeature(g,seat,recAction);
   context={seat,txId:decisionId,action:recAction,selections:[],decisionIndex,cardId:recAction.type==='play'?recAction.id:null,cardKey:f.cardKey||null};
  }
  decisionIndex++;
 }
}

settleActive();
