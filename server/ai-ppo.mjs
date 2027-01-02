import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {DECKS} from '../dist/data.js';
import {visibleBattleState} from '../dist/battle-records.js';
import {trainingCatalog} from '../training/env.mjs';
import {trainingFieldFacts} from '../training/features.mjs';
import {trainingActionFacts,trainingChoiceFacts,trainingResourceFacts} from '../training/decision-facts.mjs';
import {numericChoiceValue} from './ai-policy.mjs';
import {AIModelError,failureDiagnostics} from './ai-errors.mjs';

export {isStage6Deck} from '../dist/ppo-card-pool.js';

const repoRoot=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
export const DEFAULT_V23_PPO_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r3/ppo-v23/selected_best.pt');
export const DEFAULT_V22_PPO_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r2/exit-iter2/best.pt');
export const DEFAULT_V22_VALUE_REFINED_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r2/value-refined/best.pt');
export const DEFAULT_V22_VALUE_SELECTED_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r2/value-selected/best.pt');
export const DEFAULT_V2_B2_PPO_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r1/b2-ppo/best.pt');
export const DEFAULT_V2_PPO_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r1/b4-exit/best.pt');
export const DEFAULT_V2_VALUE_REFINED_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r1/b4-value-refined/best.pt');
export const DEFAULT_V2_VALUE_CHECKPOINT=path.resolve(repoRoot,'models/v2-full-r1/b3-value/best.pt');
export const LEGACY_STAGE7_PPO_CHECKPOINT=path.resolve(repoRoot,'models/ppo-stage7-latest.pt');
export const DEFAULT_PPO_CHECKPOINT=existsSync(DEFAULT_V23_PPO_CHECKPOINT)
 ?DEFAULT_V23_PPO_CHECKPOINT
 :(existsSync(DEFAULT_V2_B2_PPO_CHECKPOINT)
  ?DEFAULT_V2_B2_PPO_CHECKPOINT
  :(existsSync(DEFAULT_V2_PPO_CHECKPOINT)
   ?DEFAULT_V2_PPO_CHECKPOINT
   :LEGACY_STAGE7_PPO_CHECKPOINT));
export const DEFAULT_STAGE9_VALUE_V3_CHECKPOINT=path.resolve(repoRoot,'models/stage9-value-v3.pt');
export const DEFAULT_STAGE9_VALUE_V2_CHECKPOINT=path.resolve(repoRoot,'models/stage9-value-v2.pt');
export const DEFAULT_STAGE9_VALUE_V1_CHECKPOINT=path.resolve(repoRoot,'models/stage9-value-v1.pt');
const HAS_V2_PPO=existsSync(DEFAULT_V23_PPO_CHECKPOINT)||existsSync(DEFAULT_V2_B2_PPO_CHECKPOINT)||existsSync(DEFAULT_V2_PPO_CHECKPOINT);
export const DEFAULT_STAGE9_VALUE_CHECKPOINT=HAS_V2_PPO&&existsSync(DEFAULT_V22_VALUE_REFINED_CHECKPOINT)
 ?DEFAULT_V22_VALUE_REFINED_CHECKPOINT
 :(HAS_V2_PPO&&existsSync(DEFAULT_V22_VALUE_SELECTED_CHECKPOINT)
  ?DEFAULT_V22_VALUE_SELECTED_CHECKPOINT
  :(HAS_V2_PPO&&existsSync(DEFAULT_V2_VALUE_REFINED_CHECKPOINT)
   ?DEFAULT_V2_VALUE_REFINED_CHECKPOINT
   :(HAS_V2_PPO&&existsSync(DEFAULT_V2_VALUE_CHECKPOINT)
    ?DEFAULT_V2_VALUE_CHECKPOINT
    :(existsSync(DEFAULT_STAGE9_VALUE_V3_CHECKPOINT)
     ?DEFAULT_STAGE9_VALUE_V3_CHECKPOINT
     :(existsSync(DEFAULT_STAGE9_VALUE_V2_CHECKPOINT)?DEFAULT_STAGE9_VALUE_V2_CHECKPOINT:DEFAULT_STAGE9_VALUE_V1_CHECKPOINT)))));
export const LEGACY_STAGE6_PPO_CHECKPOINT=path.resolve(repoRoot,'models/ppo-stage6-all11-u1300-best.pt');
export const LEGACY_STAGE1_PPO_CHECKPOINT=path.resolve(repoRoot,'models/ppo-stage1-best.pt');
export const DEFAULT_PPO_PYTHON=path.resolve(repoRoot,'.runtime/ppo-venv/bin/python');
export const DEFAULT_PPO_THREADS=Math.min(4,Math.max(1,typeof os.availableParallelism==='function'?os.availableParallelism():(os.cpus()?.length||1)));

export const PPO_DECK_IDS=['preset-festival','preset-gholdengo'];
const PPO_PRESET_DECKS=PPO_DECK_IDS.map(id=>DECKS.find(d=>d.id===id)).filter(Boolean);

function canonicalDeckSignature(list){
 if(!list||typeof list!=='object'||Array.isArray(list))return '';
 return Object.entries(list)
  .filter(([,n])=>Number.isInteger(n)&&n>0)
  .sort(([a],[b])=>a.localeCompare(b))
  .map(([k,n])=>`${k}:${n}`)
  .join('|');
}

const PPO_DECK_SIGNATURES=new Map(PPO_PRESET_DECKS.map(d=>[canonicalDeckSignature(d.list),d.id]));

export function matchPpoDeckId(deck){
 if(!deck?.list)return null;
 return PPO_DECK_SIGNATURES.get(canonicalDeckSignature(deck.list))||null;
}

export function isPpoSupportedDeck(deck){
 return Boolean(matchPpoDeckId(deck));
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

export function buildPpoPacket(r,seat,ctx,{actions=null,pending=null}={}){
 const g=r.game,s=g.s,terminated=s.phase==='finished';
 const state=visibleBattleState({...s,logs:s.logs.slice(-12)},seat);
 const rewards=terminated?[0,1].map(i=>s.winner==='tie'?0:s.winner===i?1:-1):[0,0];
 const engineActionId=ctx.engineActionId||r.activeAction?.id||(ctx.context?ctx.context.txId||`${ctx.episode}:${ctx.context.decisionIndex}`:null);
 const ownContext=ctx.context?.seat===seat&&(!r.activeAction||r.activeAction.id===(ctx.context.txId||`${ctx.episode}:${ctx.context.decisionIndex}`))?ctx.context:null;
 const lastResult=ctx.lastResult||r.lastActionResult||null;
 const base={
  episode:ctx.episode,
  steps:ctx.steps,
  player:seat,
  observation:{
   state,
   knownDeckTop:g.deckKnowledge.facts(seat),
   fieldFacts:trainingFieldFacts(g,seat),
  },
  rewards,
  terminated,
  truncated:false,
  info:{
   seed:0,
   first:s.first,
   reason:terminated?(s.reason||''):'',
   winner:terminated?s.winner:null,
   ...(lastResult?{lastActionResult:structuredClone(lastResult)}:{}),
   ...(engineActionId?{engineActionId}:{}),
   ...(ownContext?{actionContext:structuredClone(ownContext)}:{}),
  },
 };
 const decisionId=`${ctx.episode}:${ctx.decisionIndex}`;
 if(pending){
  const spec=pending.spec;
  const entries=spec.options.map((option,index)=>({option,wireId:pending.ids[index]}));
  if(!spec.view&&!spec.hidden&&entries.every(({option})=>option.card?.key&&!option.mon)){
   entries.sort((a,b)=>a.option.card.key.localeCompare(b.option.card.key)||a.option.id.localeCompare(b.option.id));
  }
  const ordered=entries.map(x=>x.option);
  const wireAliases=new Map(entries.map((x,i)=>[`o${i}`,x.wireId]));
  const rawAliases=new Map(entries.map((x,i)=>[`o${i}`,x.option]));
  const facts=trainingChoiceFacts(g,seat,spec,ctx.context);
  const resource=trainingResourceFacts(g,seat,spec,ctx.context);
  const options=ordered.map((o,i)=>{
   if(spec.hidden)return {id:`o${i}`,card:{hidden:true}};
   const projections=facts?.options.filter(f=>{
    if(facts.kind==='attack_choice')return f.optionId===o.id;
    if(o.mon)return f.targetId===o.mon.id;
    if(facts.kind==='switch')return f.mode===o.id;
    if(facts.kind==='recovery')return f.recoveryId===o.id;
    return f.evolutionCardKey&&f.evolutionCardKey===o.card?.key;
   });
   return {
    ...structuredClone(o),
    id:`o${i}`,
    ...(numericChoiceValue(o)!==null?{value:numericChoiceValue(o)}:{}),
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
  const choiceSpec={...spec,options:ordered.map((o,i)=>spec.hidden?{id:`o${i}`,card:{hidden:true}}:{...o,id:`o${i}`})};
  return {
   packet:{...base,decision:{id:decisionId,kind:'choice',choice,allowedOperations}},
   decisionId,
   ordered,
   wireAliases,
   rawAliases,
   choiceSpec,
   allowedOperations,
  };
 }
 const cache=new Map();
 const candidates=(actions||[]).map((a,i)=>{
  const features=actionFeature(g,seat,a);
  const key=a.type==='play'?`play:${features.cardKey}`:JSON.stringify(a);
  if(!cache.has(key))cache.set(key,trainingActionFacts(g,seat,a));
  const facts=cache.get(key);
  return {id:`a${i}`,action:structuredClone(a),features:{...features,...(facts?{ruleFacts:facts}:{})}};
 });
 return {
  packet:{...base,decision:{id:decisionId,kind:'action',candidates}},
  decisionId,
  candidates,
 };
}

function classifyWorkerError(error){
 const code=error?.code||'inference_error';
 if(code==='checkpoint_missing')return new AIModelError('ppo_checkpoint_missing','未找到 PPO 模型权重文件');
 if(code==='checkpoint_incompatible')return new AIModelError('ppo_checkpoint_incompatible','PPO 模型权重与当前规则编码不兼容');
 if(code==='invalid_input')return new AIModelError('ppo_invalid_input','PPO 推理输入格式异常');
 return new AIModelError('ppo_inference_error','PPO 推理进程返回错误');
}

function checkpointLabel(filePath){
 const name=path.basename(filePath||'latest.pt');
 const parent=path.basename(path.dirname(filePath||''));
 return parent?`${parent}/${name}`:name;
}

export class PPOClient{
 constructor({
  checkpoint=process.env.PPO_CHECKPOINT||DEFAULT_PPO_CHECKPOINT,
  valueCheckpoint=process.env.PPO_VALUE_CHECKPOINT||DEFAULT_STAGE9_VALUE_CHECKPOINT,
  python=process.env.PPO_PYTHON||DEFAULT_PPO_PYTHON,
  deterministic=process.env.PPO_STOCHASTIC==='1'?false:true,
  allowAllDecks=process.env.PPO_ALLOW_ALL_DECKS==='1'||(process.env.PPO_ALLOW_ALL_DECKS!=='0'&&[DEFAULT_V23_PPO_CHECKPOINT,DEFAULT_V22_PPO_CHECKPOINT,DEFAULT_V2_B2_PPO_CHECKPOINT,DEFAULT_V2_PPO_CHECKPOINT,DEFAULT_PPO_CHECKPOINT,LEGACY_STAGE7_PPO_CHECKPOINT,LEGACY_STAGE6_PPO_CHECKPOINT].includes(path.resolve(checkpoint))),
  allowExpandedCards=process.env.PPO_ALLOW_EXPANDED_CARDS==='1'||(process.env.PPO_ALLOW_EXPANDED_CARDS!=='0'&&[DEFAULT_V23_PPO_CHECKPOINT,DEFAULT_V22_PPO_CHECKPOINT,DEFAULT_V2_B2_PPO_CHECKPOINT,DEFAULT_V2_PPO_CHECKPOINT,DEFAULT_PPO_CHECKPOINT,LEGACY_STAGE7_PPO_CHECKPOINT].includes(path.resolve(checkpoint))),
  timeout=Number(process.env.PPO_TIMEOUT_MS||15000),
  searchTimeout=Number(process.env.PPO_SEARCH_TIMEOUT_MS||90000),
  initTimeout=Number(process.env.PPO_INIT_TIMEOUT_MS||20000),
  threads=Number(process.env.PPO_THREADS||DEFAULT_PPO_THREADS),
  spawnImpl=spawn,
  existsImpl=existsSync,
 }={}){
  if(!Number.isFinite(timeout)||timeout<=0)throw Error('Invalid PPO timeout');
  if(!Number.isFinite(searchTimeout)||searchTimeout<=0)throw Error('Invalid PPO searchTimeout');
  if(!Number.isFinite(initTimeout)||initTimeout<=0)throw Error('Invalid PPO initTimeout');
  this.checkpoint=path.resolve(checkpoint);
  this.valueCheckpoint=valueCheckpoint?path.resolve(valueCheckpoint):null;
  this.python=python;
  this.deterministic=Boolean(deterministic);
  this.allowAllDecks=Boolean(allowAllDecks);
  this.allowExpandedCards=Boolean(allowExpandedCards);
  this.timeout=timeout;
  this.searchTimeout=Math.max(timeout,searchTimeout);
  this.initTimeout=initTimeout;
  this.threads=Math.max(1,Number.isFinite(threads)?Math.trunc(threads):1);
  this.spawnImpl=spawnImpl;
  this.existsImpl=existsImpl;
  this.model=`ppo:${checkpointLabel(this.checkpoint)}`;
  this.proc=null;
  this.readyPromise=null;
  this.meta=null;
  this.buffer='';
  this.stderrTail='';
  this.reqSeq=0;
  this.callSeq=0;
  this.pending=new Map();
  this.closed=false;
 }

 #rejectAll(error){
  for(const entry of this.pending.values()){
   clearTimeout(entry.timer);
   entry.cleanup?.();
   entry.reject(error);
  }
  this.pending.clear();
 }

 #handleStdout(chunk){
  this.buffer+=chunk.toString('utf8');
  for(let idx=this.buffer.indexOf('\n');idx>=0;idx=this.buffer.indexOf('\n')){
   const line=this.buffer.slice(0,idx).trim();
   this.buffer=this.buffer.slice(idx+1);
   if(!line)continue;
   let msg;
   try{msg=JSON.parse(line);}catch{continue;}
   const entry=this.pending.get(msg.id);
   if(!entry)continue;
   this.pending.delete(msg.id);
   clearTimeout(entry.timer);
   entry.cleanup?.();
   if(msg.ok)entry.resolve(msg.result);
   else entry.reject(classifyWorkerError(msg.error));
  }
 }

 #request(cmd,payload,timeoutMs,signal){
  if(this.closed)return Promise.reject(new AIModelError('ppo_closed','PPO 推理客户端已关闭'));
  if(!this.proc||this.proc.killed||this.proc.exitCode!==null)return Promise.reject(new AIModelError('ppo_worker_unavailable','PPO 推理进程未就绪'));
  if(signal?.aborted)return Promise.reject(Object.assign(Error('aborted'),{name:'AbortError'}));
  const id=++this.reqSeq;
  return new Promise((resolve,reject)=>{
   let cleanup=null;
   const timer=setTimeout(()=>{
    this.pending.delete(id);
    cleanup?.();
    reject(new AIModelError('timeout','PPO 推理响应超时'));
   },timeoutMs);
   timer.unref?.();
   if(signal){
    const onAbort=()=>{
     this.pending.delete(id);
     clearTimeout(timer);
     reject(Object.assign(Error('aborted'),{name:'AbortError'}));
    };
    signal.addEventListener('abort',onAbort,{once:true});
    cleanup=()=>signal.removeEventListener('abort',onAbort);
   }
   this.pending.set(id,{resolve,reject,timer,cleanup});
   try{
    this.proc.stdin.write(JSON.stringify({id,cmd,...payload})+'\n');
   }catch{
    this.pending.delete(id);
    clearTimeout(timer);
    cleanup?.();
    reject(new AIModelError('ppo_worker_write','无法向 PPO 推理进程发送请求'));
   }
  });
 }

 async ensureReady(){
  if(this.closed)throw new AIModelError('ppo_closed','PPO 推理客户端已关闭');
  if(this.meta&&this.proc&&this.proc.exitCode===null&&!this.proc.killed)return this.meta;
  if(this.readyPromise)return this.readyPromise;
  this.readyPromise=(async()=>{
   if(!this.existsImpl(this.python))throw new AIModelError('ppo_python_missing','未检测到本地 PPO Python 运行环境');
   if(!this.existsImpl(this.checkpoint))throw new AIModelError('ppo_checkpoint_missing','未找到 PPO 模型权重文件');
   const hasValCkpt=Boolean(this.valueCheckpoint&&this.existsImpl(this.valueCheckpoint));
   const args=['-B','-m','training.ppo_inference','--checkpoint',this.checkpoint,...(hasValCkpt?['--value-checkpoint',this.valueCheckpoint]:[]),'--node',process.execPath,'--threads',String(this.threads),...(this.deterministic?[]:['--stochastic'])];
   let child;
   try{
    child=this.spawnImpl(this.python,args,{cwd:repoRoot,stdio:['pipe','pipe','pipe']});
   }catch{
    throw new AIModelError('ppo_spawn_failed','无法启动 PPO 推理进程');
   }
   this.proc=child;
   this.buffer='';
   this.stderrTail='';
   child.stdout?.on('data',chunk=>this.#handleStdout(chunk));
   child.stderr?.on('data',chunk=>{this.stderrTail=(this.stderrTail+chunk.toString('utf8')).slice(-1000);});
   child.once('error',()=>{
    if(this.proc===child){this.proc=null;this.meta=null;}
    this.#rejectAll(new AIModelError('ppo_spawn_failed','PPO 推理进程启动失败'));
   });
   child.once('exit',()=>{
    if(this.proc===child){this.proc=null;this.meta=null;}
    this.#rejectAll(new AIModelError('ppo_worker_exited','PPO 推理进程已退出'));
   });
   const meta=await this.#request('init',{catalog:trainingCatalog(),checkpoint:this.checkpoint,deterministic:this.deterministic,...(hasValCkpt?{valueCheckpoint:this.valueCheckpoint}:{})},this.initTimeout);
   this.meta=meta;
   this.model=meta.model||this.model;
   return meta;
  })();
  try{
   return await this.readyPromise;
  }catch(error){
   this.#killProcess();
   throw error;
  }finally{
   this.readyPromise=null;
  }
 }

 #killProcess(){
  const child=this.proc;
  this.proc=null;
  this.meta=null;
  if(!child)return;
  try{child.stdin?.end();}catch{}
  try{child.kill('SIGTERM');}catch{}
 }

 supportsAllDecks(){
  return Boolean(
   this.allowAllDecks
   ||this.meta?.allowAllDecks
   ||this.meta?.multiDeck
   ||(this.meta?.architecture&&this.meta.architecture!=='mlp')
  );
 }

 supportsExpandedCards(){
  if(this.meta&&typeof this.meta.supportsExpandedCards==='boolean')return this.meta.supportsExpandedCards;
  return Boolean(this.allowExpandedCards);
 }

 async status({refresh=false}={}){
  const allDecksInit=this.supportsAllDecks();
  const expandedInit=this.supportsExpandedCards();
  if(this.closed)return {available:false,model:this.model,label:'PPO 模型',allowAllDecks:allDecksInit,supportsExpandedCards:expandedInit,supportedDecks:allDecksInit?null:PPO_DECK_IDS,message:'PPO 推理服务已关闭。'};
  if(refresh&&!this.proc)this.meta=null;
  try{
   const meta=await this.ensureReady();
   const allDecks=this.supportsAllDecks();
   const expanded=this.supportsExpandedCards();
   const arch=meta.architecture||'mlp';
   const name=meta.checkpointName||checkpointLabel(this.checkpoint);
   const verPrefix=meta.modelVersion==='v2'?'v2 ':'';
   const stepsText=Number(meta.steps||0)>0?`，已训练 ${Number(meta.steps).toLocaleString('en-US')} 步`:'';
   const archText=arch!=='mlp'?` · ${arch}`:'';
   const searchText=process.env.PPO_SEARCH!=='0'?'，含战术护栏搜索':'';
   const vocabText=expanded&&meta.cardVocabulary?`支持全部 ${meta.cardVocabulary} 种卡牌与合法卡组`:'支持全部合法卡组';
   return {
    available:true,
    model:meta.model||this.model,
    modelVersion:meta.modelVersion||'v1',
    encoderVersion:meta.encoderVersion??null,
    tier:meta.tier||null,
    trainableParams:meta.trainableParams??null,
    label:'PPO 模型',
    checkpointName:name,
    architecture:arch,
    steps:meta.steps??0,
    cardVocabulary:meta.cardVocabulary??null,
    deterministic:meta.deterministic??this.deterministic,
    allowConcede:Boolean(meta.allowConcede),
    mergeZeroCostRetreat:Boolean(meta.mergeZeroCostRetreat),
    allowAllDecks:allDecks,
    supportsExpandedCards:expanded,
    supportedDecks:allDecks?null:PPO_DECK_IDS,
    stage9SearchAvailable:Boolean(meta.stage9SearchAvailable??true),
    stage9ValueNetLoaded:Boolean(meta.stage9ValueNetLoaded),
    stage9ValueNetName:meta.stage9ValueNetName||null,
    message:allDecks
     ?`PPO 模型已就绪（${verPrefix}${name}${archText}${stepsText}，${vocabText}${searchText}）。`
     :`PPO 模型已就绪（${verPrefix}${name}${stepsText}，限定祭典乐舞／赛富豪${searchText}）。`,
   };
  }catch(error){
   const diag=failureDiagnostics(error,{stage:'status'});
   const allDecks=this.supportsAllDecks();
   const expanded=this.supportsExpandedCards();
   return {
    available:false,
    model:this.model,
    label:'PPO 模型',
    allowAllDecks:allDecks,
    supportsExpandedCards:expanded,
    supportedDecks:allDecks?null:PPO_DECK_IDS,
    errorCode:diag.errorCode,
    message:`${diag.errorMessage}；可切换千问模型或规则策略进行对战。`,
   };
  }
 }

 async openRoom(roomId,{search=false,seat=null,ownDeckList=null}={}){
  if(this.closed)return;
  await this.ensureReady();
  await this.#request('open_room',{roomId:String(roomId),...(search?{search:true}:{}),...(Number.isInteger(seat)?{seat}:{}),...(ownDeckList?{ownDeckList}:{})},this.timeout);
 }

 async notify(roomId,packet){
  if(this.closed||!this.proc||!this.meta)return;
  try{await this.#request('notify',{roomId:String(roomId),packet},Math.min(this.timeout,5000));}catch{}
 }

 async commit(roomId,proposalId){
  if(this.closed||!this.proc||!this.meta||!proposalId)return;
  try{await this.#request('commit',{roomId:String(roomId),proposalId},Math.min(this.timeout,5000));}catch{}
 }

 async rollback(roomId,proposalId=null){
  if(this.closed||!this.proc||!this.meta)return;
  try{await this.#request('rollback',{roomId:String(roomId),proposalId},Math.min(this.timeout,5000));}catch{}
 }

 async recordExternal(roomId,packet,selection,proposalId=null){
  if(this.closed||!this.proc||!this.meta)return;
  try{await this.#request('record_external',{roomId:String(roomId),packet,selection,proposalId},Math.min(this.timeout,5000));}catch{}
 }

 async inspectRoom(roomId){
  await this.ensureReady();
  return this.#request('inspect_room',{roomId:String(roomId)},Math.min(this.timeout,5000));
 }

 async valueBatch(packets,{roomId=null,signal=null}={}){
  await this.ensureReady();
  return this.#request('value_batch',{packets,...(roomId!==null?{roomId:String(roomId)}:{})},this.timeout,signal);
 }

 async scoreBatch(packets,{roomId=null,deterministic=this.deterministic,topK=0,resolve=false,signal=null}={}){
  await this.ensureReady();
  return this.#request('score_batch',{packets,deterministic,topK,resolve,...(roomId!==null?{roomId:String(roomId)}:{})},this.timeout,signal);
 }

 closeRoom(roomId){
  if(this.closed||!this.proc||!this.meta)return;
  this.#request('close_room',{roomId:String(roomId)},2000).catch(()=>{});
 }

 async decide(roomId,packet,signal,{onMetrics,search=false}={}){
  const callId=`ppo-${++this.callSeq}`,started=Date.now();
  const decision=packet?.decision||{};
  const state=packet?.observation?.state||{};
  const useSearch=Boolean(search);
  const metrics={
   callId,
   engine:useSearch?'ppo-search':'ppo',
   model:this.meta?.model||this.model,
   decisionKind:decision.kind||'unknown',
   decisionId:decision.id||null,
   turn:state.turn??0,
   phase:state.phase||'unknown',
   status:'ok',
  };
  let stage='worker';
  try{
   await this.ensureReady();
   metrics.model=this.meta?.model||this.model;
   stage='inference';
   const reqTimeout=useSearch?this.searchTimeout:this.timeout;
   const result=await this.#request('decide',{roomId:String(roomId),packet,deterministic:this.deterministic,...(useSearch?{search:true}:{})},reqTimeout,signal);
   metrics.elapsedMs=Date.now()-started;
   metrics.workerElapsedMs=result.elapsedMs??null;
   metrics.automatic=Boolean(result.automatic);
   metrics.loopStop=Boolean(result.loopStop);
   metrics.modelSteps=result.modelSteps??0;
   metrics.chosenProbability=result.chosenProbability??null;
   metrics.entropy=result.entropy??null;
   metrics.value=result.value??null;
   if(result.stage9Search)metrics.stage9Search=result.stage9Search;
   if(result.loopStop){
    metrics.status='loop_stop';
    metrics.repeatCount=result.repeatCount??0;
   }else if(result.automatic){
    metrics.status='automatic';
   }
   onMetrics?.(metrics);
   return result;
  }catch(error){
   const aborted=Boolean(signal?.aborted||error?.name==='AbortError');
   const timedOut=error instanceof AIModelError&&error.code==='timeout';
   metrics.elapsedMs=Date.now()-started;
   metrics.status=aborted?'cancelled':timedOut?'timeout':'error';
   Object.assign(metrics,failureDiagnostics(error,{stage,cancelled:aborted,timedOut}));
   onMetrics?.(metrics);
   throw error;
  }
 }

 close(){
  if(this.closed)return;
  this.closed=true;
  const child=this.proc;
  this.#rejectAll(new AIModelError('ppo_closed','PPO 推理客户端已关闭'));
  if(!child)return;
  this.proc=null;
  this.meta=null;
  try{
   child.stdin?.write(JSON.stringify({id:++this.reqSeq,cmd:'shutdown'})+'\n');
   child.stdin?.end();
  }catch{}
  const killTimer=setTimeout(()=>{try{if(child.exitCode===null)child.kill('SIGTERM');}catch{}},400);
  killTimer.unref?.();
 }
}
