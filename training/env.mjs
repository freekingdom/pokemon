import {Game,RuleError,ActionCancelled,CHOICE_BACK,energyPaymentValid} from '../dist/engine.js';
import {DECKS,CARDS} from '../dist/data.js';
import {visibleBattleState,legalBattleActions} from '../dist/battle-records.js';
import {numericChoiceValue} from '../server/ai-policy.mjs';
import {trainingFieldFacts} from './features.mjs';
import {trainingActionFacts,trainingChoiceFacts,trainingResourceFacts} from './decision-facts.mjs';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const integer=(n,min,max,name)=>{if(!Number.isInteger(n)||n<min||n>max)throw new RuleError(`${name} must be an integer in [${min}, ${max}]`);return n;};
export function seededRandom(seed){let state=integer(seed,0,0xffffffff,'seed')>>>0;return ()=>{state=(state+0x6D2B79F5)>>>0;let t=Math.imul(state^(state>>>15),1|state);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296;};}
function deck(value){const d=typeof value==='string'?DECKS.find(d=>d.id===value):value;if(!d)throw new RuleError('Unknown deck');return structuredClone(d);}
const actionFeature=(g,seat,a)=>{const c=g.p(seat).hand.find(c=>c.id===a.id),m=[g.p(seat).active,...g.p(seat).bench].filter(Boolean).find(m=>m.id===a.id);return {type:a.type,...(a.id?{sourceId:a.id}:{}),...(c?{cardKey:c.key}:m?{cardKey:m.stack.at(-1).key}:{}),...Object.fromEntries(['index','copyIndex','nightId'].filter(k=>a[k]!==undefined).map(k=>[k,a[k]]))};};

// Keep instrumentation outside the production engine. Only publish actual
// public HP loss once the entire attack resolves (including promotions).
export class MeasuredGame extends Game{
 damage(attacker,target,base,bench=false){
  const before=Math.max(0,this.maxHP(target)-target.damage);
  const damage=super.damage(attacker,target,base,bench);
  if(this.attackResult&&this.owner(attacker)!==this.owner(target)){
   const after=Math.max(0,this.maxHP(target)-target.damage);
   this.attackResult.hpLoss+=before-after;
   if(before>0&&!after){
    this.attackResult.knockOuts++;
    if(!bench)this.attackResult.activeKO=true;
   }
  }
  return damage;
 }
 async phantomCounters(choose,total=6,name='幻影潜袭'){
  const opp=this.opp(),before=new Set(opp.bench.filter(m=>m.damage<this.maxHP(m)).map(m=>m.id));
  await super.phantomCounters(choose,total,name);
  if(this.attackResult){
   for(const m of opp.bench)if(before.has(m.id)&&m.damage>=this.maxHP(m))this.attackResult.counterKOs++;
  }
 }
}

// One step is exactly one engine action or one engine-requested effect choice.
// This class never starts a server, reads accounts/SQLite, calls a model, or
// silently chooses a target. Its game and pending engine callbacks are private.
export class TrainingEnv{
 #game;#seed;#pending=null;#task=null;#error=null;#waiters=[];#locked=false;#closed=false;#ending=false;#episode=0;#index=0;#steps=0;#truncated=false;#interrupted=false;#reason='';#context=null;#limits;#decision=null;#lastResult=null;
 constructor({maxSteps=1000,maxTurns=200}={}){this.#limits={maxSteps:integer(maxSteps,1,100000,'maxSteps'),maxTurns:integer(maxTurns,1,10000,'maxTurns')};}
 #notify(){for(const done of this.#waiters.splice(0))done();}
 async #wait(){while(this.#task&&!this.#pending)await new Promise(resolve=>this.#waiters.push(resolve));if(this.#error){const e=this.#error;this.#error=null;throw e;}}
 async #interrupt(){if(this.#pending){const pending=this.#pending;this.#pending=null;pending.reject(new ActionCancelled('Training episode interrupted'));}if(this.#task)await this.#task;}
 #choose(spec){return new Promise((resolve,reject)=>{this.#pending={spec,resolve,reject};this.#notify();});}
 #run(action,seat){
  this.#context={seat,action,selections:[],decisionIndex:this.#index,cardId:action.type==='play'?action.id:null,cardKey:this.#game.p(seat).hand.find(c=>c.id===action.id)?.key||[this.#game.p(seat).active,...this.#game.p(seat).bench].find(m=>m?.id===action.id)?.stack.at(-1).key};
  const context=this.#context;
  this.#game.attackResult=action.type==='attack'?{hpLoss:0,knockOuts:0,activeKO:false,counterKOs:0}:null;
  const result=status=>{
   this.#lastResult={id:`${this.#episode}:${context.decisionIndex}`,seat,status,type:action.type};
   if(status==='completed'&&this.#game.attackResult)this.#lastResult.attack={...this.#game.attackResult};
  };
  const s=this.#game.s;if(s.phase==='setup'&&(action.type!=='ready'||!s.setupDone[1-seat])){this.#game.setupAction(action,seat);result('completed');return;}
  if(s.phase==='setup')s.current=seat;
  this.#task=this.#game.act(action,spec=>this.#choose(spec)).then(()=>result('completed')).catch(error=>{result(this.#ending?'interrupted':error instanceof ActionCancelled?'cancelled':'failed');if(!this.#ending&&!(error instanceof ActionCancelled))this.#error=error;}).finally(()=>{this.#pending=null;this.#task=null;this.#notify();});
 }
 #actor(){if(this.#pending)return this.#pending.spec.owner;const s=this.#game.s;return s.phase==='setup'?(s.setupDone[0]?1:0):s.current;}
 #packet(observer=null){
  const g=this.#game,s=g.s,terminated=s.phase==='finished',done=terminated||this.#truncated,seat=observer??this.#actor(),state=visibleBattleState({...s,logs:s.logs.slice(-12)},seat);
  const rewards=terminated?[0,1].map(i=>s.winner==='tie'?0:s.winner===i?1:-1):[0,0];
  const base={episode:this.#episode,steps:this.#steps,player:seat,observation:{state,knownDeckTop:g.deckKnowledge.facts(seat),fieldFacts:trainingFieldFacts(g,seat)},rewards,terminated,truncated:this.#truncated,info:{seed:this.#seed,first:s.first,reason:done?(this.#reason||s.reason):'',winner:terminated?s.winner:null,...(this.#lastResult?{lastActionResult:structuredClone(this.#lastResult)}:{}),...(this.#context?{engineActionId:`${this.#episode}:${this.#context.decisionIndex}`} :{}),...(this.#interrupted?{interruptedAction:true}:{}),...(this.#context?.seat===seat?{actionContext:structuredClone(this.#context)}:{})}};
  if(done){this.#decision=null;return {...base,decision:null};}
  const id=`${this.#episode}:${this.#index}`;
  if(this.#pending){
   const spec=this.#pending.spec,ordered=[...spec.options];if(!spec.view&&!spec.hidden&&ordered.every(o=>o.card?.key&&!o.mon))ordered.sort((a,b)=>a.card.key.localeCompare(b.card.key)||a.id.localeCompare(b.id));
   const facts=trainingChoiceFacts(g,seat,spec,this.#context);
   const resource=trainingResourceFacts(g,seat,spec,this.#context);
   const options=ordered.map((o,i)=>{
    if(spec.hidden)return {id:`o${i}`,card:{hidden:true}};
    const projections=facts?.options.filter(f=>{
     if(facts.kind==='attack_choice')return f.optionId===o.id;
     if(o.mon)return f.targetId===o.mon.id;
     if(facts.kind==='switch')return f.mode===o.id;
     if(facts.kind==='recovery')return f.recoveryId===o.id;
     return f.evolutionCardKey&&f.evolutionCardKey===o.card?.key;
    });
    return {...structuredClone(o),id:`o${i}`,...(numericChoiceValue(o)!==null?{value:numericChoiceValue(o)}:{}),...(projections?.length?{ruleFacts:{kind:facts.kind,options:projections}}:{})};
   });
   const choice={title:spec.title,...(resource?{resource}:{}),min:spec.min,max:spec.max,...(spec.energyCost!==undefined?{energyCost:spec.energyCost}:{}),...(spec.view?{view:structuredClone(spec.view)}:{}),options};
   this.#decision={id,kind:'choice',ordered,spec};return {...base,decision:{id,kind:'choice',choice,allowedOperations:['select',...(spec.canCancel?['cancel']:[]),...(spec.backLabel?['back']:[])]}};
  }
  const actions=legalBattleActions(g,seat);if(!actions.length)throw new RuleError('Engine has no legal decision');
  const cache=new Map();
  this.#decision={id,kind:'action',actions};return {...base,decision:{id,kind:'action',candidates:actions.map((a,i)=>{
   const features=actionFeature(g,seat,a),key=a.type==='play'?`play:${features.cardKey}`:JSON.stringify(a);
   if(!cache.has(key))cache.set(key,trainingActionFacts(g,seat,a));const facts=cache.get(key);
   return {id:`a${i}`,action:structuredClone(a),features:{...features,...(facts?{ruleFacts:facts}:{})}};
  })}};
 }
 async reset({seed=1,decks=[DECKS[0].id,DECKS[1].id],first=seed%2}={}){
  if(this.#locked)throw new RuleError('An environment operation is already in progress');this.#locked=true;
  try{integer(seed,0,0xffffffff,'seed');integer(first,0,1,'first');if(!Array.isArray(decks)||decks.length!==2)throw new RuleError('Choose two decks');const selected=decks.map(deck),g=new MeasuredGame(null,seededRandom(seed));g.newGame(first,selected);
   this.#ending=true;await this.#interrupt();this.#ending=false;this.#game=g;this.#closed=false;this.#error=null;this.#seed=seed;this.#episode++;this.#index=0;this.#steps=0;this.#truncated=false;this.#interrupted=false;this.#reason='';this.#context=null;this.#lastResult=null;return this.#packet();
  }finally{this.#locked=false;}
 }
 observe(){if(this.#locked)throw new RuleError('An environment operation is already in progress');if(!this.#game||this.#closed)throw new RuleError('Reset the environment first');return this.#packet();}
 finalView(seat){integer(seat,0,1,'seat');if(this.#locked||!this.#game||this.#closed||(!this.#truncated&&this.#game.s.phase!=='finished'))throw new RuleError('finalView requires an ended episode');return this.#packet(seat);}
 async truncate(reason='policy_loop'){
  if(reason!=='policy_loop')throw new RuleError('Unknown diagnostic truncation reason');
  if(this.#locked||!this.#game||this.#closed||this.#truncated||this.#game.s.phase==='finished')throw new RuleError('Episode is not active');
  this.#locked=true;try{this.#interrupted=!!this.#pending;this.#ending=true;await this.#interrupt();this.#ending=false;this.#truncated=true;this.#reason=reason;return this.#packet();}finally{this.#locked=false;}
 }
 async step(selection){
  if(this.#locked)throw new RuleError('An environment operation is already in progress');this.#locked=true;
  try{
   if(!this.#game||this.#closed||this.#truncated||this.#game.s.phase==='finished')throw new RuleError('Episode is not active');
   const d=this.#decision;if(!selection||selection.decisionId!==d?.id)throw new RuleError('Stale decisionId');
   if(d.kind==='action'){
    if(Object.keys(selection).some(k=>!['decisionId','actionId'].includes(k)))throw new RuleError('Unexpected action selection field');const index=typeof selection.actionId==='string'?Number(selection.actionId.match(/^a(\d+)$/)?.[1]):NaN,action=d.actions[index];if(!action||selection.actionId!==`a${index}`)throw new RuleError('Unknown actionId');
    const seat=this.#actor();if(action.type==='concede'){this.#context={seat,action,decisionIndex:this.#index,cardId:null};this.#game.finish(1-seat,`${this.#game.p(seat).name}认输`);this.#lastResult={id:d.id,seat,status:'completed',type:'concede'};}else this.#run(action,seat);
   }else{
    if(Object.keys(selection).some(k=>!['decisionId','operation','ids'].includes(k)))throw new RuleError('Unexpected choice selection field');const {operation='select',ids=[]}=selection,spec=d.spec;let answer;
    if(!Array.isArray(ids))throw new RuleError('ids must be an array');
    if(operation==='cancel'&&spec.canCancel)answer=null;
    else if(operation==='back'&&spec.backLabel)answer=CHOICE_BACK;
    else if(operation==='select'){
     if(!Array.isArray(ids)||new Set(ids).size!==ids.length||ids.length<spec.min||ids.length>spec.max)throw new RuleError('Invalid selection count');
     const indexes=ids.map(id=>typeof id==='string'&&/^o\d+$/.test(id)?Number(id.slice(1)):-1);if(indexes.some((i,n)=>i<0||i>=d.ordered.length||ids[n]!==`o${i}`))throw new RuleError('Unknown option ID');answer=indexes.map(i=>d.ordered[i].id);
     if(spec.energyCost!==undefined&&!energyPaymentValid(spec.options,answer,spec.energyCost))throw new RuleError('Invalid Energy payment');
    }else throw new RuleError('Operation not allowed');
    if(operation!=='select'&&ids.length)throw new RuleError('Cancel/back requires empty ids');
    if(operation==='select'&&!spec.hidden&&this.#context?.seat===spec.owner){
     const selected=d.ordered.filter(o=>answer.includes(o.id));
     this.#context.selections.push({title:spec.title,optionIds:answer,cards:selected.filter(o=>o.card&&!o.card.hidden).map(o=>o.card.key),targets:selected.filter(o=>o.mon).map(o=>({id:o.mon.id,cardKey:o.mon.stack.at(-1).key}))});
     this.#context.selections=this.#context.selections.slice(-12);
    }
    const p=this.#pending;this.#pending=null;p.resolve(answer);
   }
   this.#index++;this.#steps++;this.#decision=null;await this.#wait();
   if(this.#game.s.phase!=='finished'&&(this.#steps>=this.#limits.maxSteps||this.#game.s.turn>this.#limits.maxTurns)){
    this.#reason=this.#steps>=this.#limits.maxSteps?'max_steps':'max_turns';this.#interrupted=!!this.#pending;this.#ending=true;await this.#interrupt();this.#ending=false;this.#truncated=true;
   }
   return this.#packet();
  }finally{this.#locked=false;}
 }
 async close(){if(this.#locked)throw new RuleError('An environment operation is already in progress');this.#locked=true;try{this.#ending=true;await this.#interrupt();this.#closed=true;this.#decision=null;}finally{this.#locked=false;}}
}

export class TrainingBatch{
 constructor({size=1,...limits}={}){integer(size,1,128,'size');this.envs=Array.from({length:size},()=>new TrainingEnv(limits));}
 async reset({seed=1,...options}={}){integer(seed,0,0xffffffff,'seed');return Promise.all(this.envs.map((e,i)=>e.reset({...options,seed:(seed+i)>>>0})));}
 async step(commands){if(!Array.isArray(commands)||new Set(commands.map(c=>c.envId)).size!==commands.length)throw new RuleError('Each batch command needs a unique envId');for(const c of commands)integer(c.envId,0,this.envs.length-1,'envId');return Promise.all(commands.map(async({envId,selection})=>{try{return {envId,transition:await this.envs[envId].step(selection)};}catch(error){return {envId,error:{message:error.message}};}}));}
 async close(){await Promise.all(this.envs.map(e=>e.close()));}
}
const core=createHash('sha256'),fingerprint=createHash('sha256');for(const path of ['../dist/engine.js','../dist/data.js','../dist/new-cards.js','../dist/decks.js','../dist/battle-records.js','../dist/deck-knowledge.js','./env.mjs','./features.mjs','./decision-facts.mjs','./agents.mjs','../tools/training-env.mjs','../server/ai-policy.mjs','../server/ai-tactics.mjs','../server/ai-energy-costs.mjs']){
 const bytes=readFileSync(new URL(path,import.meta.url));
 fingerprint.update(bytes);
 if(!['./env.mjs','./decision-facts.mjs'].includes(path))core.update(bytes);
}
const rulesFingerprint=fingerprint.digest('hex'),coreFingerprint=core.digest('hex');
export const trainingCatalog=()=>structuredClone({rulesFingerprint,coreFingerprint,decks:DECKS.map(({id,name,list})=>({id,name,list})),cards:Object.fromEntries(Object.entries(CARDS).map(([key,{image,imageWebp,imageOriginal,sourceUrl,...rule}])=>[key,rule]))});
