import {randomUUID} from 'node:crypto';
import {actionKey} from './rooms.mjs';
import {OllamaClient,AI_PLAN_LIMIT} from './ai-client.mjs';
import {PPOClient,isPpoSupportedDeck,isStage6Deck,buildPpoPacket} from './ai-ppo.mjs';
import {searchWithinTurn,searchPromotionChoice,isPromotionChoice,guardSetupActiveLead,guardTrappedDiscardChoice,actionEqual} from '../training/search.mjs';
import {observation,legalActions,rankActions,actionDescription,validAnswer,fallbackAnswer} from './ai-policy.mjs';
import {attackPlan} from './ai-tactics.mjs';
import {ownDeckInfo,phaseRules} from './ai-observation.mjs';
import {AIDecisionHistory} from './ai-history.mjs';
import {decisionTask,candidateFacts,validSelectionShape} from './ai-decisions.mjs';
import {AIModelError,failureDiagnostics} from './ai-errors.mjs';
import {AISetupGuard} from './ai-setup-guard.mjs';
import {RuleError} from '../dist/engine.js';

export const AI_ENGINES=['qwen','ppo','ppo-search','fallback'];
const isPpoEngine=engine=>engine==='ppo'||engine==='ppo-search';
export const AI_SPEEDS=['slow','normal','fast'];
export const AI_SPEED_CONFIG={
 slow:{label:'慢速',actionMs:1600,choiceMs:700},
 normal:{label:'适中',actionMs:900,choiceMs:400},
 fast:{label:'极速',actionMs:0,choiceMs:0},
};
const ENGINE_LABELS={qwen:'千问模型',ppo:'PPO 模型','ppo-search':'PPO + 暗表搜索',fallback:'规则策略'};
const ACTION_LABELS={play:'出牌',ability:'发动特性',attack:'使用招式',end:'结束回合',ready:'准备完成',setupReturn:'收回准备阶段宝可梦',concede:'认输',retreat:'撤退',stadium:'使用竞技场效果'};
const SEARCH_REASON_LABELS={
 deterministic_forced_win:'确定斩杀',
 avoid_terminal_loss:'避开自爆败局',
 avoid_public_opp_lethal:'防对手下回合公开斩杀',
 avoid_public_opp_ko:'避开白送多奖',
 deterministic_prize_gain:'更优拿奖路线',
 retreat_blunder_guard:'避开无效撤退',
 beat_conflicting_stochastic:'优先确定拿奖',
 keep_policy_top:'优化目标选择',
 promotion_survive_immediate_attack:'补位抗连击防即死',
 promotion_avoid_checkup_loss:'补位防检查判负',
 promotion_avoid_checkup_ko:'补位防检查昏厥',
 promotion_avoid_exposed_ex:'避开送出残血ex',
 setup_avoid_trapped_lead:'起手避开高撤退卡死前排',
 trapped_active_protect_escape:'前排卡死保留脱困卡',
 trapped_active_escape:'前排卡死优先脱困',
};

function publicActionNotice(g,action,seat){
 if(g.s.phase==='setup')return action.type==='ready'?'完成起手准备':'摆放起手宝可梦';
 const raw=actionDescription(g,action,seat);
 if(action.type==='attack')return raw.replace(/（[^）]*）$/,'');
 return raw;
}

export function safeFallbackAnswer(g,seat,spec,context=null){
 if(spec.hidden){
  const n=Math.min(spec.max,Math.max(spec.min,spec.options.length?1:0));
  const ids=spec.options.slice(0,n).map(o=>o.id);
  if(validAnswer(spec,ids))return ids;
 }
 try{
  return fallbackAnswer(g,seat,spec,context);
 }catch{
  if(spec.energyCost!==undefined){
   let states=new Map([['0:0',{total:0,ids:[]}]]);
   for(const o of spec.options){
    for(const state of [...states.values()]){
     if(state.ids.length>=spec.max)continue;
     const total=state.total+(o.energyUnits||0),ids=[...state.ids,o.id],key=`${total}:${ids.length}`;
     if(!states.has(key))states.set(key,{total,ids});
    }
   }
   const found=[...states.values()].filter(s=>validAnswer(spec,s.ids)).sort((a,b)=>a.total-b.total||a.ids.length-b.ids.length)[0];
   if(found)return found.ids;
  }
  const n=Math.min(spec.max,Math.max(spec.min,spec.options.length?1:0));
  const ids=spec.options.slice(0,n).map(o=>o.id);
  if(validAnswer(spec,ids))return ids;
  throw Error('没有合法的选择组合。');
 }
}

function ppoContextFor(g,seat,action,decisionIndex,txId){
 const handCard=g.p(seat).hand.find(c=>c.id===action.id);
 const fieldMon=[g.p(seat).active,...g.p(seat).bench].filter(Boolean).find(m=>m.id===action.id);
 return {
  seat,
  txId,
  action:structuredClone(action),
  selections:[],
  decisionIndex,
  cardId:action.type==='play'?action.id:null,
  cardKey:handCard?.key||fieldMon?.stack.at(-1).key||null,
 };
}

export class AIPlayers{
 constructor(rooms,{client=new OllamaClient(),ppoClient=new PPOClient(),defaultSpeed='fast',ppoSearch=process.env.PPO_SEARCH!=='0',ppoSearchOptions=null,searchFn=searchWithinTurn,promotionSearchFn=searchPromotionChoice,report=metrics=>console.info('[AI调用]',JSON.stringify(metrics)),reportDiscard=event=>console.info('[AI结果丢弃]',JSON.stringify(event)),now=Date.now}={}){
  if(!AI_SPEEDS.includes(defaultSpeed))throw new RuleError('不支持的 AI 速度档位，请选择慢速、适中或极速。');
  this.rooms=rooms;this.client=client;this.ppoClient=ppoClient;this.defaultSpeed=defaultSpeed;this.ppoSearch=Boolean(ppoSearch);this.ppoSearchOptions=ppoSearchOptions;this.searchFn=searchFn;this.promotionSearchFn=promotionSearchFn;this.report=report;this.reportDiscard=reportDiscard;this.now=now;this.entries=new Map();this.closed=false;this.ppoEpisodeSeq=0;
 }
 engineModel(engine){return isPpoEngine(engine)?(this.ppoClient?.model||engine):engine==='fallback'?'rule-fallback':this.client.model;}
 async health({refresh=false}={}){
  const [qwen,ppo]=await Promise.all([
   Promise.resolve().then(()=>this.client.status?this.client.status():{available:false,model:this.client.model,message:'千问模型状态检测未配置。'}).catch(()=>({available:false,model:this.client.model,message:'无法读取千问模型状态；可使用 PPO 或规则策略。'})),
   Promise.resolve().then(()=>this.ppoClient?.status?this.ppoClient.status({refresh}):{available:false,model:'ppo',label:'PPO 模型',message:'PPO 模型未配置。'}).catch(()=>({available:false,model:'ppo',label:'PPO 模型',message:'无法读取 PPO 模型状态；可使用千问或规则策略。'})),
  ]);
  const ppoSearchMsg=ppo.available
   ?(ppo.stage9ValueNetLoaded
    ?(ppo.modelVersion==='v2'
     ?`PPO + 暗表搜索已就绪（v2 ${ppo.checkpointName||ppo.model} + ${ppo.stage9ValueNetName}，56实体注意力 · V2.4逐次减半双估值前瞻 3.2s/4.8s）。`
     :`PPO + 暗表搜索已就绪（${ppo.checkpointName||ppo.model} + ${ppo.stage9ValueNetName}，跨回合闭表前瞻，零单卡规则）。`)
    :`PPO + 暗表搜索已就绪（${ppo.checkpointName||ppo.model}，跨回合闭表前瞻，零单卡规则；未检测到独立价值网络，当前使用策略内置价值头）。`)
   :ppo.message;
  return {
   ...qwen,
   engines:{
    ppo:{...ppo,label:'PPO 模型',searchEnabled:this.ppoSearch&&typeof this.ppoClient?.scoreBatch==='function'&&typeof this.ppoClient?.valueBatch==='function'},
    'ppo-search':{...ppo,label:'PPO + 暗表搜索',stage9Search:true,message:ppoSearchMsg},
    qwen:{...qwen,label:'千问模型'},
    fallback:{available:true,model:'rule-fallback',label:'规则策略',message:'内置规则策略随时可用，无需加载外部模型。'},
   },
  };
 }
 create(player,humanDeck,botDeck,{engine='qwen',speed=this.defaultSpeed}={}){
  const selectedEngine=engine??'qwen';
  const selectedSpeed=speed??this.defaultSpeed;
  if(!AI_ENGINES.includes(selectedEngine))throw new RuleError('不支持的 AI 策略类型，请选择 PPO 模型、PPO + 暗表搜索、千问模型或规则策略。');
  if(!AI_SPEEDS.includes(selectedSpeed))throw new RuleError('不支持的 AI 速度档位，请选择慢速、适中或极速。');
  if(isPpoEngine(selectedEngine)){
   if(!this.ppoClient?.supportsExpandedCards?.()&&(!isStage6Deck(humanDeck)||!isStage6Deck(botDeck)))throw new RuleError('含新增卡牌，暂不支持当前 PPO 模型，可切双人/千问/规则策略。');
   if(!this.ppoClient?.supportsAllDecks?.()&&(!isPpoSupportedDeck(humanDeck)||!isPpoSupportedDeck(botDeck))){
    throw new RuleError('PPO 模型目前仅支持「祭典乐舞」与「赛富豪」两套标准卡组，请先选择这两套卡组或切换千问／规则策略。');
   }
  }
  const seat=this.rooms.create(player,'ai:'+randomUUID()),r=this.rooms.get(seat.code);
  try{
   r.aiEngine=selectedEngine;
   r.aiStatus={state:'waiting',message:'等待开始',model:this.engineModel(selectedEngine),engine:selectedEngine,engineLabel:ENGINE_LABELS[selectedEngine],speed:selectedSpeed,speedLabel:AI_SPEED_CONFIG[selectedSpeed].label,lastAction:''};
   this.rooms.selectDeck(r,0,humanDeck);this.rooms.selectDeck(r,1,{...botDeck,name:('AI · '+botDeck.name).slice(0,80)});
   const e={
    r,seat:1,engine:selectedEngine,speed:selectedSpeed,controller:new AbortController(),running:false,queued:null,delayTimer:null,lastStepAt:0,lastActionText:'',closed:false,blocked:new Set(),turn:null,count:0,
    fallbackUntil:0,fallbackScope:null,fallbackFailures:0,fallbackAction:null,inflight:null,plan:null,history:new AIDecisionHistory(),historyAction:null,setupGuard:new AISetupGuard(),
    ppoEpisode:isPpoEngine(selectedEngine)?++this.ppoEpisodeSeq:0,ppoRoomOpened:false,ppoDecisionIndex:0,ppoSteps:0,ppoContext:null,ppoSearchPlan:null,ppoLastResult:null,ppoNotifiedResultKey:null,ppoPendingResults:[],ppoSuppressNotify:false,
   };
   e.unsubscribe=this.rooms.subscribe(r,()=>{this.settleHistory(e);this.schedule(e);});this.entries.set(r.code,e);this.schedule(e);return {...seat,mode:'ai',aiEngine:selectedEngine,aiSpeed:selectedSpeed};
  }catch(error){this.rooms.cancel(r,0);throw error;}
 }
 terminal(e){return this.closed||e.closed||e.r.phase==='cancelled'||e.r.game?.s.phase==='finished';}
 stop(e){
  if(e.closed)return;e.closed=true;e.plan=null;e.history.clear();e.setupGuard.reset();e.historyAction=null;e.ppoContext=null;e.ppoSearchPlan=null;e.controller.abort();clearImmediate(e.queued);e.queued=null;clearTimeout(e.delayTimer);e.delayTimer=null;e.unsubscribe?.();
  if(isPpoEngine(e.engine))try{this.ppoClient?.closeRoom?.(e.r.code);}catch{}
  if(e.r.phase==='cancelled'||e.r.game?.s.phase==='finished')e.r.aiStatus={state:'finished',message:e.r.phase==='cancelled'?'对局已取消':'本局已结束',model:this.engineModel(e.engine),engine:e.engine,engineLabel:ENGINE_LABELS[e.engine],speed:e.speed,speedLabel:AI_SPEED_CONFIG[e.speed].label,lastAction:e.lastActionText};
  this.entries.delete(e.r.code);
 }
 captureRoomResult(e){
  const res=e.r.lastActionResult;
  if(!res)return;
  const key=`${res.id}:${res.status}`;
  if(key===e.ppoNotifiedResultKey)return;
  e.ppoNotifiedResultKey=key;
  const copy=structuredClone(res);
  e.ppoLastResult=copy;
  if(isPpoEngine(e.engine)){
   if(e.running||e.ppoSuppressNotify)e.ppoPendingResults.push(copy);
   else this.ppoClient?.notify?.(e.r.code,{info:{lastActionResult:copy}});
  }
 }
 flushPpoResults(e){
  if(!isPpoEngine(e.engine)||!e.ppoPendingResults.length)return;
  const queued=e.ppoPendingResults.splice(0);
  for(const res of queued)this.ppoClient?.notify?.(e.r.code,{info:{lastActionResult:res}});
 }
 settleHistory(e){
  this.captureRoomResult(e);
  if(e.r.busy)return;
  const error=e.r.errors[e.seat];
  const outcome=error?.cancelled?'cancelled':error&&!error.recording?'failed':'completed';
  if(e.historyAction){
   e.history.settle(e.historyAction,outcome,error&&!error.recording?error.message:undefined);
   e.historyAction=null;
  }
  if(e.ppoContext)e.ppoContext=null;
  if(e.ppoSearchPlan)e.ppoSearchPlan=null;
 }
 needed(e){if(e.paused||e.r.suspended)return false;const r=e.r,s=r.game?.s;return r.phase==='initiative'&&r.coin===e.seat||r.pending?.spec.owner===e.seat||!r.busy&&s&&(s.phase==='setup'&&!s.setupDone[e.seat]||s.phase==='play'&&s.current===e.seat);}
 stepDelay(e){
  const cfg=AI_SPEED_CONFIG[e.speed]||AI_SPEED_CONFIG.fast;
  const target=(e.r.game?.s.phase==='setup'||e.r.pending?.spec.owner===e.seat)?cfg.choiceMs:cfg.actionMs;
  if(target<=0)return 0;
  if(!e.lastStepAt)return Math.min(target,450);
  return Math.max(0,target-Math.max(0,this.now()-e.lastStepAt));
 }
 runPump(e){
  this.pump(e).catch(error=>{if(!this.terminal(e)){console.error('AI decision failed:',error.message);this.status(e,'fallback','AI 正在使用规则策略继续。');}});
 }
 schedule(e){
  if(this.terminal(e)){this.stop(e);return;}if(e.running||e.queued||e.delayTimer||!this.needed(e))return;
  const waitMs=this.stepDelay(e);
  if(waitMs>0){
   e.delayTimer=setTimeout(()=>{e.delayTimer=null;this.runPump(e);},waitMs);
   return;
  }
  e.queued=setImmediate(()=>{e.queued=null;this.runPump(e);});
 }
 status(e,state,message,extra={}){
  const r=e.r,model=this.engineModel(e.engine),speed=e.speed,speedLabel=AI_SPEED_CONFIG[speed].label,lastAction=extra.lastAction??e.lastActionText;
  if(r.aiStatus?.state===state&&r.aiStatus?.message===message&&r.aiStatus?.model===model&&r.aiStatus?.speed===speed&&r.aiStatus?.lastAction===lastAction)return;
  r.aiStatus={state,message,model,engine:e.engine,engineLabel:ENGINE_LABELS[e.engine],speed,speedLabel,lastAction,...extra};
  this.rooms.bump(r);
 }
 setSpeed(r,seat,speed){
  const e=this.entries.get(r.code);
  if(seat!==0||r.mode!=='ai'||!e||this.terminal(e))throw new RuleError('当前没有可调整速度的人机对局。');
  if(!AI_SPEEDS.includes(speed))throw new RuleError('不支持的 AI 速度档位，请选择慢速、适中或极速。');
  e.speed=speed;
  const prev=r.aiStatus||{};
  r.aiStatus={...prev,speed,speedLabel:AI_SPEED_CONFIG[speed].label,engine:e.engine,engineLabel:ENGINE_LABELS[e.engine],model:this.engineModel(e.engine),lastAction:e.lastActionText};
  if(e.delayTimer){clearTimeout(e.delayTimer);e.delayTimer=null;}
  this.rooms.bump(r);
  this.schedule(e);
 }
 // Navigation pauses are independent of the setup-loop guard and PPO episode.
 setSuspended(r,seat,suspended){
  const e=this.entries.get(r.code);
  if(seat!==0||r.mode!=='ai'||!e||this.terminal(e))throw new RuleError('没有可切换的人机对局。');
  if(!!r.suspended===suspended)return;
  r.suspended=suspended;
  if(suspended){
   clearTimeout(e.delayTimer);e.delayTimer=null;
   clearImmediate(e.queued);e.queued=null;
  }
  this.rooms.bump(r);
 }
 resume(r,seat){
  const e=this.entries.get(r.code);
  if(seat!==0||r.mode!=='ai'||!e||this.terminal(e)||!e.paused||e.pauseReason!=='setup_loop'||r.busy||r.pending||r.game?.s.phase!=='setup'||r.game.s.setupDone[e.seat])throw new RuleError('当前没有可重新思考的 AI 准备阶段暂停。');
  e.setupGuard.retry(r.game);e.paused=false;e.pauseReason=null;e.fallbackUntil=0;e.fallbackFailures=0;e.fallbackAction=null;
  r.game.log('[AI防循环] 已按请求重新评估当前开局摆放。');this.status(e,'thinking','AI 正在重新审视开局摆放…');this.schedule(e);
 }
 fallbackScope(e){const s=e.r.game?.s;return e.r.phase==='initiative'?'initiative':`${s?.phase}:${s?.turn}:${s?.current}`;}
 refreshFallback(e){const scope=this.fallbackScope(e);if(e.fallbackScope!==scope){e.fallbackScope=scope;e.fallbackUntil=0;e.fallbackFailures=0;}}
 fallbackActive(e){this.refreshFallback(e);return !!e.fallbackAction||this.now()<e.fallbackUntil;}
 beginFallback(e,failure){
  this.refreshFallback(e);e.fallbackFailures++;
  const code=failure.errorCode,invalid=code?.startsWith('invalid_selection')||code?.startsWith('output_')||code?.startsWith('response_')||code==='ppo_loop_stop';
  const delay=invalid?0:code==='busy'?1000:Math.min(15000,5000*2**Math.min(2,e.fallbackFailures-1));
  e.fallbackUntil=this.now()+delay;
  e.fallbackReason=code==='timeout'?'模型响应超时':code==='busy'?'模型繁忙':code==='ppo_loop_stop'?'检测到重复循环':code?.startsWith('invalid_selection')?'模型选择无效':'模型调用失败';
  if(e.r.busy||e.r.pending)e.fallbackAction=e.inflight||'effect';
  return delay;
 }
 async decision(e,obs,schema,fallback,validate){
  if(this.fallbackActive(e))return {value:fallback(),source:'规则回退',reason:e.fallbackAction?'当前动作结算回退（本步未调用模型，结算完成后重新评估）':`${e.fallbackReason}后的短暂回退期（本步未调用模型，剩余${Math.max(0,e.fallbackUntil-this.now())}ms；新回合重新尝试）`};
  const request={...obs,...e.history.context(obs),memory:e.plan?{...e.plan}:null},format={...schema,properties:{...schema.properties,plan:{type:'string',maxLength:AI_PLAN_LIMIT}},required:obs.choice?schema.required:[...schema.required,'plan']};let metrics;
  try{const result=await this.client.decide(request,format,e.controller.signal,{onMetrics:m=>{metrics=m;}});if(!validSelectionShape(result,obs.choice?'effect_choice':'action',AI_PLAN_LIMIT))throw new AIModelError('invalid_selection_shape','模型选择字段或计划格式不正确');if(!validate(result))throw new AIModelError('invalid_selection','模型返回的编号、选择数量或资源组合不在合法选项内');e.fallbackUntil=0;e.fallbackFailures=0;return {value:result,source:'千问模型',metrics};}
  catch(error){if(e.controller.signal.aborted)throw error;const failure=metrics?.errorCode?{errorCode:metrics.errorCode,errorMessage:metrics.errorMessage}:failureDiagnostics(error,{stage:'selection'});if(metrics){Object.assign(metrics,failure);if(failure.errorCode.startsWith('invalid_selection')){metrics.status='invalid';metrics.errorStage='selection';}}
   const retryAfterMs=this.beginFallback(e,failure);if(metrics)metrics.retryAfterMs=retryAfterMs;
   return {value:fallback(),source:'规则回退',reason:`${e.fallbackReason}（${failure.errorCode}：${failure.errorMessage}）`,metrics};}
  finally{if(metrics)try{this.report(metrics);}catch{/* Reporting must not change the selected action. */}}
 }
 ppoState(e){
  return {episode:e.ppoEpisode,steps:e.ppoSteps,decisionIndex:e.ppoDecisionIndex,context:e.ppoContext,lastResult:e.ppoLastResult,engineActionId:e.r.activeAction?.id||null};
 }
 async ppoDecision(e,packet,fallback,validate){
  const useStage9Search=e.engine==='ppo-search';
  if(this.fallbackActive(e)){
   const reason=e.fallbackAction?'当前动作结算回退（本步未调用模型，结算完成后重新评估）':`${e.fallbackReason}后的短暂回退期（本步未调用模型，剩余${Math.max(0,e.fallbackUntil-this.now())}ms；新回合重新尝试）`;
   const metrics={engine:e.engine,model:this.engineModel(e.engine),decisionKind:packet.decision?.kind||'unknown',decisionId:packet.decision?.id||null,turn:packet.observation?.state?.turn??0,phase:packet.observation?.state?.phase||'unknown',status:'fallback_cooldown',fallback:true,reason};
   try{this.report(metrics);}catch{}
   return {value:fallback(),source:'规则回退',reason,metrics,proposalId:null};
  }
  let metrics,proposalId=null;
  try{
   if(!e.ppoRoomOpened&&typeof this.ppoClient?.openRoom==='function'){
    await this.ppoClient.openRoom(e.r.code,{search:useStage9Search,seat:e.seat,ownDeckList:e.r.decks[e.seat]?.list||null});
    e.ppoRoomOpened=true;
   }
   const result=await this.ppoClient.decide(e.r.code,packet,e.controller.signal,{onMetrics:m=>{metrics=m;},search:useStage9Search});
   proposalId=result?.proposalId??null;
   if(result?.loopStop)throw new AIModelError('ppo_loop_stop',`PPO 检测到重复状态循环（重复${result.repeatCount??0}次）`);
   const selection=result?.selection;
   if(!selection||!validate(selection))throw new AIModelError('invalid_selection','PPO 模型返回的动作编号、选择数量或资源组合不在合法范围内');
   e.fallbackUntil=0;e.fallbackFailures=0;
   if(result.automatic){
    return {value:selection,source:'PPO自动确认',reason:'唯一必选或零费撤退合并确认',metrics,proposalId};
   }
   const s9=result.stage9Search;
   if(s9?.error)console.warn('[PPO暗表搜索异常]',s9.error);
   const reason=s9?.error?`暗表搜索异常回退（${String(s9.error).slice(0,80)}）`:s9?.flippedTop1?'暗表搜索跨回合修正（零规则）':s9?.searched?'暗表搜索确认':undefined;
   return {value:selection,source:useStage9Search?'PPO暗表搜索':'PPO模型',...(reason?{reason}:{}),metrics,proposalId,cancelGuardIds:result.cancelGuardIds};
  }catch(error){
   if(e.controller.signal.aborted){
    if(proposalId)this.ppoClient?.rollback?.(e.r.code,proposalId);
    throw error;
   }
   const failure=metrics?.errorCode?{errorCode:metrics.errorCode,errorMessage:metrics.errorMessage}:failureDiagnostics(error,{stage:'selection'});
   if(!metrics){
    metrics={engine:e.engine,model:this.engineModel(e.engine),decisionKind:packet.decision?.kind||'unknown',decisionId:packet.decision?.id||null,turn:packet.observation?.state?.turn??0,phase:packet.observation?.state?.phase||'unknown',status:'error'};
   }
   Object.assign(metrics,failure);
   metrics.fallback=true;
   if(failure.errorCode==='ppo_loop_stop'){metrics.status='loop_fallback';metrics.errorStage='loop';}
   else if(failure.errorCode.startsWith('invalid_selection')){metrics.status='invalid';metrics.errorStage='selection';}
   const retryAfterMs=this.beginFallback(e,failure);
   metrics.retryAfterMs=retryAfterMs;
   return {value:fallback(),source:'规则回退',reason:`${e.fallbackReason}（${failure.errorCode}：${failure.errorMessage}）`,metrics,proposalId};
  }finally{
   if(metrics)try{this.report(metrics);}catch{/* Reporting must not change the selected action. */}
  }
 }
 rememberPlan(e,decision){const plan=decision.value?.plan;if(decision.source==='千问模型'&&typeof plan==='string'&&plan.length<=AI_PLAN_LIMIT)e.plan=plan.trim()?{text:plan.trim(),turn:e.r.game?.s.turn??0,phase:e.r.game?.s.phase||e.r.phase}:null;}
 journalSource(source){return source==='千问模型'||source==='PPO模型'||source==='PPO暗表搜索'?'model':source==='规则确认'||source==='PPO自动确认'?'rule':'fallback';}
 record(e,decision,label){
  const m=decision.metrics;
  if(isPpoEngine(m?.engine)){
   const stats=[];
   if(typeof m.chosenProbability==='number')stats.push(`概率${(m.chosenProbability*100).toFixed(1)}%`);
   if(typeof m.value==='number')stats.push(`估值${m.value>=0?'+':''}${m.value.toFixed(2)}`);
   if(m.stage9Search?.searched)stats.push(`推演${m.stage9Search.simSteps}步${m.stage9Search.timedOut?'·限时收束':''}`);
   if(m.modelSteps)stats.push(`分步${m.modelSteps}`);
   const detail=stats.length?`；${stats.join(' ')}`:'';
   const timing=m.callId?`；调用${m.callId}${m.elapsedMs===undefined?'':` 耗时${m.elapsedMs}ms`}`:'';
   e.r.game.log(`[AI决策·${decision.source}] ${label}${decision.reason?'；'+decision.reason:''}${detail}${timing}。`);
   return;
  }
  e.r.game.log(`[AI决策·${decision.source}] ${label}${decision.reason?'；'+decision.reason:''}${m?`；调用${m.callId} 输入${m.inputChars??0}字${m.inputTokens===undefined?'':`/${m.inputTokens} tokens`}，耗时${m.elapsedMs}ms`:''}。`);
 }
 discarded(decision,step,reason){try{this.reportDiscard({callId:decision.metrics?.callId,...(decision.metrics?.engine?{engine:decision.metrics.engine}:{}),step,reason});}catch{/* Diagnostics must not affect a later decision. */}}
 async pump(e){
  if(this.terminal(e)||e.r.suspended||e.running)return;e.running=true;const r=e.r,seat=e.seat;
  try{
   if(r.phase==='initiative'){
    if(r.coin!==seat)return;
    const revision=r.revision;
    if(e.engine==='fallback'||isPpoEngine(e.engine)){
     this.status(e,'thinking',isPpoEngine(e.engine)?'PPO 对局正在确认先后攻…':'规则策略正在选择先后攻…');
     const decision=isPpoEngine(e.engine)
      ?{value:{actionId:'first'},source:'规则确认',reason:'PPO 模型不参与先后攻投币'}
      :{value:{actionId:'first'},source:'规则策略'};
     if(this.terminal(e)||r.suspended||r.phase!=='initiative'||r.revision!==revision)return;
     this.rooms.initiative(r,seat,seat,this.journalSource(decision.source));
     e.lastStepAt=this.now();
     this.record(e,decision,'选择先攻');
     this.rooms.bump(r);
     return;
    }
    this.status(e,'thinking','AI 正在选择先后攻…');
    const candidates=[{id:'first',description:'选择先攻'},{id:'second',description:'选择后攻'}],schema={type:'object',properties:{actionId:{type:'string',enum:['first','second']}},required:['actionId'],additionalProperties:false};
    const obs={phase:'initiative',seat,decisionTask:decisionTask('initiative'),phaseRules:phaseRules('initiative'),ownDeck:ownDeckInfo(r.decks[seat]),opponentDeckName:r.decks[1-seat].name,candidates};
    const decision=await this.decision(e,obs,schema,()=>({actionId:'first'}),x=>x&&['first','second'].includes(x.actionId));
    if(this.terminal(e)||r.suspended||r.phase!=='initiative'||r.revision!==revision)return;this.rememberPlan(e,decision);const first=decision.value.actionId==='first'?seat:1-seat,label=decision.value.actionId==='first'?'选择先攻':'选择后攻';this.rooms.initiative(r,seat,first,this.journalSource(decision.source));e.lastStepAt=this.now();e.history.settle(e.history.action(obs,{type:'initiative',first},label,decision),'completed');this.record(e,decision,label);this.rooms.bump(r);return;
   }
   if(!r.game)return;
   const turn=`${r.game.s.phase}:${r.game.s.turn}`;if(e.turn!==turn){e.turn=turn;e.count=0;e.blocked.clear();}
   if(!r.busy)e.fallbackAction=null;
   if(e.inflight&&!r.busy){if(r.errors[seat]?.cancelled&&e.cancelDecision)this.record(e,e.cancelDecision,'取消本次操作');else if(r.errors[seat]&&!r.errors[seat].cancelled&&!r.errors[seat].recording){e.blocked.add(e.inflight);this.beginFallback(e,{errorCode:'engine_settlement'});e.fallbackReason='上一步结算失败，已恢复状态';}e.inflight=null;e.cancelDecision=null;}
   if(r.pending?.spec.owner===seat){
    const pending=r.pending,wire=pending.wire;
    if(isPpoEngine(e.engine)){
     const built=buildPpoPacket(r,seat,this.ppoState(e),{pending});
     const {packet,decisionId,wireAliases,rawAliases,choiceSpec,allowedOperations}=built;
     const fallback=()=>({decisionId,operation:'select',ids:safeFallbackAnswer(r.game,seat,choiceSpec,e.actionContext)});
     this.status(e,this.fallbackActive(e)?'fallback':'thinking',this.fallbackActive(e)?'规则策略正在完成当前动作':e.engine==='ppo-search'?'PPO 暗表搜索正在评估目标…':'PPO 正在选择目标…');
     const validate=x=>{
      if(!x||x.decisionId!==decisionId)return false;
      const op=x.operation??'select';
      if(!allowedOperations.includes(op)||!Array.isArray(x.ids))return false;
      return op==='select'?validAnswer(choiceSpec,x.ids):x.ids.length===0;
     };
     let decision=null;
     let usedSearchPlan=false;
     if(e.ppoSearchPlan){
      if(e.ppoContext?.txId!==e.ppoSearchPlan.actionTxId){
       e.ppoSearchPlan=null;
      }else if(!pending.spec.hidden&&e.ppoSearchPlan.step<e.ppoSearchPlan.choices.length){
       const rawIds=e.ppoSearchPlan.choices[e.ppoSearchPlan.step++];
       const aliasIds=[];
       let mappedAll=Array.isArray(rawIds);
       if(mappedAll){
        for(const rid of rawIds){
         const idx=built.ordered.findIndex((o,i)=>o.id===rid&&!aliasIds.includes(`o${i}`));
         if(idx<0){mappedAll=false;break;}
         aliasIds.push(`o${idx}`);
        }
       }
       const planned={decisionId,operation:'select',ids:aliasIds};
       if(mappedAll&&validate(planned)){
        usedSearchPlan=true;
        decision={
         value:planned,
         source:'PPO模型',
         reason:`战术护栏搜索计划目标（${SEARCH_REASON_LABELS[e.ppoSearchPlan.reason]||e.ppoSearchPlan.reason}）`,
         metrics:{
          engine:'ppo',
          model:this.engineModel('ppo'),
          decisionKind:'choice',
          decisionId,
          turn:packet.observation?.state?.turn??0,
          phase:packet.observation?.state?.phase||'unknown',
          status:'ok',
          searchPlanned:true,
          searchReason:e.ppoSearchPlan.reason,
         },
         proposalId:null,
        };
        try{this.report(decision.metrics);}catch{}
       }else{
        e.ppoSearchPlan=null;
       }
      }
     }
     if(!decision){
      decision=await this.ppoDecision(e,packet,fallback,validate);
     }
     if(this.terminal(e)||r.suspended||r.pending!==pending){
      if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
      this.discarded(decision,'choice','pending_changed');
      return;
     }
     if(!usedSearchPlan&&decision.source==='PPO模型'&&this.ppoSearch&&typeof this.ppoClient?.valueBatch==='function'&&isPromotionChoice(r.game,seat,pending.spec)){
      try{
       const polAlias=decision.value?.ids?.[0];
       const polRaw=polAlias?rawAliases.get(polAlias):null;
       const promoRes=await this.promotionSearchFn(r.game.s,seat,pending.spec,this.ppoClient,{
        policyOptionId:polRaw?.id??null,
        activeAction:r.activeAction,
        roomId:r.code,
        knownDeckTop:r.game.deckKnowledge.facts(seat),
        signal:e.controller.signal,
       });
       if(this.terminal(e)||r.suspended||r.pending!==pending){
        if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
        this.discarded(decision,'choice','pending_changed');
        return;
       }
       if(promoRes?.overridden&&promoRes.chosenOptionId){
        const idx=built.ordered.findIndex(o=>o.id===promoRes.chosenOptionId);
        if(idx>=0){
         const altSelection={decisionId,operation:'select',ids:[`o${idx}`]};
         if(validate(altSelection)&&altSelection.ids[0]!==polAlias){
          decision.value=altSelection;
          usedSearchPlan=true;
          const tag=SEARCH_REASON_LABELS[promoRes.reason]||promoRes.reason;
          decision.reason=decision.reason?`${decision.reason}；战术护栏搜索修正（${tag}）`:`战术护栏搜索修正（${tag}）`;
          if(decision.metrics){
           decision.metrics.searchOverride=true;
           decision.metrics.searchReason=promoRes.reason;
           decision.metrics.searchElapsedMs=promoRes.elapsedMs;
          }
         }
        }
       }
      }catch(err){
       if(e.controller.signal.aborted){
        if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
        throw err;
       }
       if(this.terminal(e)||r.suspended||r.pending!==pending){
        if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
        this.discarded(decision,'choice','pending_changed');
        return;
       }
       console.warn('[PPO补位搜索回退]',err?.message||err);
      }
     }
     if(!usedSearchPlan&&decision.source==='PPO模型'&&this.ppoSearch&&(decision.value?.operation??'select')==='select'&&Array.isArray(decision.value?.ids)){
      const guardRes=guardTrappedDiscardChoice(r.game,seat,pending.spec,built.ordered,decision.value.ids);
      if(guardRes?.overridden&&Array.isArray(guardRes.chosenIds)){
       const altSelection={decisionId,operation:'select',ids:guardRes.chosenIds};
       if(validate(altSelection)){
        decision.value=altSelection;
        usedSearchPlan=true;
        const tag=SEARCH_REASON_LABELS[guardRes.reason]||guardRes.reason;
        decision.reason=decision.reason?`${decision.reason}；战术护栏修正（${tag}）`:`战术护栏修正（${tag}）`;
        if(decision.metrics){
         decision.metrics.searchOverride=true;
         decision.metrics.searchReason=guardRes.reason;
        }
       }
      }
     }
     const result=decision.value,op=result.operation??'select';
     const executedSelection={decisionId,operation:op,ids:op==='select'?[...result.ids]:[]};
     e.ppoSuppressNotify=true;
     try{
      this.rooms.answer(r,seat,wire.id,op==='cancel'?null:op==='back'?'back':result.ids.map(id=>wireAliases.get(id)),this.journalSource(decision.source));
     }catch(err){
      e.ppoSuppressNotify=false;
      e.ppoSearchPlan=null;
      if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
      throw err;
     }
     e.lastStepAt=this.now();
     if(decision.source==='规则回退'||usedSearchPlan)this.ppoClient?.recordExternal?.(r.code,packet,executedSelection,decision.proposalId);
     else if(decision.proposalId)this.ppoClient?.commit?.(r.code,decision.proposalId);
     e.ppoDecisionIndex++;e.ppoSteps++;
     if(op==='select'&&!pending.spec.hidden&&e.ppoContext?.seat===seat){
      const selected=result.ids.map(id=>rawAliases.get(id)).filter(Boolean);
      e.ppoContext.selections.push({
       title:pending.spec.title,
       cards:selected.filter(o=>o.card&&!o.card.hidden).map(o=>o.card.key),
       targets:selected.filter(o=>o.mon).map(o=>({id:o.mon.id,cardKey:o.mon.stack.at(-1).key})),
      });
      e.ppoContext.selections=e.ppoContext.selections.slice(-12);
     }
     if(op==='cancel')e.cancelDecision=decision;
     else this.record(e,decision,op==='back'?'返回上一步选择':'完成效果选择（不公开私有选项）');
     e.ppoSuppressNotify=false;
     this.flushPpoResults(e);
     return;
    }
    const ordered=[...wire.options];
    // Search results reveal card identities, not the current order of the deck.
    if(!wire.view&&ordered.every(o=>o.card?.key&&!o.mon))ordered.sort((a,b)=>a.card.key.localeCompare(b.card.key)||a.id.localeCompare(b.id));
    const aliases=new Map(ordered.map((o,i)=>[`o${i}`,o.id])),spec={...wire,options:ordered.map((o,i)=>({...o,id:`o${i}`}))},context=e.inflight&&r.game.s.current===seat?e.actionContext:null,fallback=()=>({ids:safeFallbackAnswer(r.game,seat,spec,context)});
    if(e.engine==='fallback'){
     this.status(e,'thinking','规则策略正在选择目标…');
     const decision=spec.max===0?{value:{ids:[]},source:'规则确认',reason:'无需选择的确认步骤'}:{value:fallback(),source:'规则策略'};
     if(this.terminal(e)||r.suspended||r.pending!==pending)return;
     this.record(e,decision,'完成效果选择（不公开私有选项）');
     this.rooms.answer(r,seat,wire.id,decision.value.ids.map(id=>aliases.get(id)),this.journalSource(decision.source));
     e.lastStepAt=this.now();
     return;
    }
    this.status(e,this.fallbackActive(e)?'fallback':'thinking',this.fallbackActive(e)?'规则策略正在完成当前动作':'AI 正在选择目标…');
    const operations=['select',...(spec.canCancel?['cancel']:[]),...(spec.backLabel?['back']:[])];
    const schema={type:'object',properties:{operation:{type:'string',enum:operations},ids:{type:'array',items:{type:'string',enum:spec.options.map(o=>o.id)},minItems:0,maxItems:spec.max,uniqueItems:true}},required:['ids'],additionalProperties:false};
    const obs={...observation(r,seat,spec,context),decisionTask:decisionTask('effect_choice'),allowedOperations:operations};
    const validate=x=>x&&((x.operation===undefined||x.operation==='select')?validAnswer(spec,x.ids):operations.includes(x.operation)&&Array.isArray(x.ids)&&x.ids.length===0);
    const decision=spec.max===0?{value:{ids:[]},source:'规则确认',reason:'无需选择的确认步骤'}:await this.decision(e,obs,schema,fallback,validate);
    if(this.terminal(e)||r.suspended||r.pending!==pending)return;
    this.rememberPlan(e,decision);const result=decision.value;if(result.operation==='cancel')e.cancelDecision=decision;else this.record(e,decision,result.operation==='back'?'返回上一步选择':'完成效果选择（不公开私有选项）');
    this.rooms.answer(r,seat,wire.id,result.operation==='cancel'?null:result.operation==='back'?'back':result.ids.map(id=>aliases.get(id)),this.journalSource(decision.source));e.lastStepAt=this.now();e.history.choice(obs,result,decision);return;
   }
   if(r.busy||!this.needed(e))return;
   let actions=legalActions(r,seat,e.blocked);
   if(!actions.length){e.paused=true;this.status(e,'error','AI 当前没有可执行的操作，可取消对局后重试。');return;}
   const candidates=actions.map((action,i)=>({id:`a${i}`,action,description:actionDescription(r.game,action,seat),...candidateFacts(r.game,action,seat),...(action.type==='attack'?{preview:r.game.previewAttack(action.index,null,action.copyIndex??null,action.nightId??null)}:{})}));
   const fallback=()=>{let pool=actions;if(e.count>=24&&r.game.s.phase==='play')pool=actions.filter(a=>['attack','end'].includes(a.type));const best=rankActions(r,seat,pool)[0];if(!best)throw Error('没有可执行的回退动作');const chosen=candidates.find(c=>c.action===best.action),action=best.action.type==='attack'?attackPlan(r.game,seat,best.action).action:best.action;return {actionId:chosen.id,fallbackAction:action};};
   const game=r.game,phase=game.s.phase;let revision=phase==='setup'?r.setupRevisions[seat]:r.revision;
   if(e.engine==='fallback'){
    this.status(e,'thinking','规则策略正在决策…');
    const decision={value:fallback(),source:'规则策略'};
    const chosen=candidates.find(c=>c.id===decision.value.actionId),action=decision.value.fallbackAction;
    const notice=publicActionNotice(r.game,action,seat);
    const played=r.game.p(seat).hand.find(c=>c.id===action.id);e.actionContext={action,cardId:played?.id,cardKey:played?.key};e.count++;e.inflight=actionKey(action);
    this.record(e,decision,ACTION_LABELS[action.type]||'执行动作');
    this.rooms.action(r,seat,action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision,'fallback');
    e.lastStepAt=this.now();e.lastActionText=notice;
    this.status(e,'acting',`AI：${notice}`,{lastAction:notice});
    return;
   }
   if(isPpoEngine(e.engine)){
    e.ppoSearchPlan=null;
    const {packet,decisionId}=buildPpoPacket(r,seat,this.ppoState(e),{actions});
    this.status(e,this.fallbackActive(e)?'fallback':'thinking',this.fallbackActive(e)?'PPO 短暂回退，规则策略继续中':e.engine==='ppo-search'?'PPO 暗表搜索正在跨回合推演…':'PPO 正在思考…');
    if(phase!=='setup')revision=r.revision;
    const decision=await this.ppoDecision(e,packet,()=>({decisionId,...fallback()}),x=>x&&x.decisionId===decisionId&&candidates.some(c=>c.id===x.actionId));
    const stale=this.terminal(e)?'battle_ended':r.suspended?'suspended':r.game!==game?'game_replaced':r.phase!=='battle'||game.s.phase!==phase?'phase_changed':r.busy||r.pending?'effect_pending':phase==='setup'?(game.s.setupDone[seat]?'already_ready':r.setupRevisions[seat]!==revision?'own_setup_changed':null):r.revision!==revision?'room_revision_changed':null;
    if(stale){
     if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
     this.discarded(decision,'action',stale);
     return;
    }
    let chosen=candidates.find(c=>c.id===decision.value.actionId),action=decision.source==='规则回退'?decision.value.fallbackAction:chosen.action;
    let searchOverridden=false;
    let searchPlan=null;
    if(decision.source==='PPO模型'&&phase==='setup'&&this.ppoSearch&&candidates.length>1){
     const setupGuardRes=guardSetupActiveLead(game,seat,candidates,action);
     if(setupGuardRes?.overridden&&setupGuardRes.chosenAction){
      const overrideCand=candidates.find(c=>actionEqual(c.action,setupGuardRes.chosenAction));
      if(overrideCand&&overrideCand.id!==chosen.id){
       chosen=overrideCand;
       action=overrideCand.action;
       searchOverridden=true;
       const tag=SEARCH_REASON_LABELS[setupGuardRes.reason]||setupGuardRes.reason;
       decision.reason=decision.reason?`${decision.reason}；战术护栏修正（${tag}）`:`战术护栏修正（${tag}）`;
       if(decision.metrics){
        decision.metrics.searchOverride=true;
        decision.metrics.searchReason=setupGuardRes.reason;
       }
      }
     }
    }
    if(decision.source==='PPO模型'&&phase==='play'&&game.s.current===seat&&candidates.length>1&&this.ppoSearch&&typeof this.ppoClient?.scoreBatch==='function'&&typeof this.ppoClient?.valueBatch==='function'){
     try{
      const searchRes=await this.searchFn(game.s,seat,this.ppoClient,{
       strictGuardrail:true,
       roomId:r.code,
       knownDeckTop:game.deckKnowledge.facts(seat),
       signal:e.controller.signal,
       ...(this.ppoSearchOptions||{}),
      });
      const staleAfterSearch=this.terminal(e)?'battle_ended':r.suspended?'suspended':r.game!==game?'game_replaced':r.phase!=='battle'||game.s.phase!==phase?'phase_changed':r.busy||r.pending?'effect_pending':r.revision!==revision?'room_revision_changed':null;
      if(staleAfterSearch){
       if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
       this.discarded(decision,'action',staleAfterSearch);
       return;
      }
      if(searchRes?.chosenAction){
       if(searchRes.overridden){
        const overrideCand=candidates.find(c=>actionEqual(c.action,searchRes.chosenAction));
        // Search cannot reopen a transaction the acting policy just skipped.
        if(overrideCand&&!decision.cancelGuardIds?.includes(overrideCand.id)){
         if(overrideCand.id!==chosen.id){
          chosen=overrideCand;
          action=overrideCand.action;
          searchOverridden=true;
          const tag=SEARCH_REASON_LABELS[searchRes.reason]||searchRes.reason;
          decision.reason=decision.reason?`${decision.reason}；战术护栏搜索修正（${tag}）`:`战术护栏搜索修正（${tag}）`;
          if(decision.metrics){
           decision.metrics.searchOverride=true;
           decision.metrics.searchReason=searchRes.reason;
           decision.metrics.searchElapsedMs=searchRes.elapsedMs;
           decision.metrics.searchSimulations=searchRes.stats?.simulations??0;
          }
         }
         if(searchRes.plannedChoices?.length){
          searchPlan={actionTxId:decisionId,choices:searchRes.plannedChoices.map(ids=>[...ids]),labels:[...(searchRes.plannedChoiceLabels||[])],reason:searchRes.reason,step:0};
         }
        }
       }else if(searchRes.plannedChoices?.length&&actionEqual(searchRes.chosenAction,chosen.action)){
        searchPlan={actionTxId:decisionId,choices:searchRes.plannedChoices.map(ids=>[...ids]),labels:[...(searchRes.plannedChoiceLabels||[])],reason:searchRes.reason,step:0};
        if(decision.metrics){
         decision.metrics.searchChoicePlan=true;
         decision.metrics.searchReason=searchRes.reason;
         decision.metrics.searchElapsedMs=searchRes.elapsedMs;
         decision.metrics.searchSimulations=searchRes.stats?.simulations??0;
        }
       }
      }
     }catch(err){
      if(e.controller.signal.aborted){
       if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
       throw err;
      }
      // Only fall back to the policy if the turn is still current after the failed search.
      if(this.terminal(e)||r.suspended||r.game!==game||r.busy||r.pending||r.revision!==revision){
       if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
       this.discarded(decision,'action','room_changed');
       return;
      }
      console.warn('[PPO战术搜索回退]',err?.message||err);
     }
    }
    const notice=publicActionNotice(r.game,action,seat);
    const played=r.game.p(seat).hand.find(c=>c.id===action.id);e.actionContext={action,cardId:played?.id,cardKey:played?.key};
    const decisionIndex=e.ppoDecisionIndex;
    const executedSelection={decisionId,actionId:chosen.id};
    e.ppoContext=ppoContextFor(r.game,seat,action,decisionIndex,decisionId);
    e.ppoSearchPlan=searchPlan;
    e.ppoSuppressNotify=true;
    try{
     this.rooms.action(r,seat,action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision,this.journalSource(decision.source),decisionId);
    }catch(err){
     e.ppoSuppressNotify=false;
     e.ppoContext=null;
     e.ppoSearchPlan=null;
     if(decision.proposalId)this.ppoClient?.rollback?.(r.code,decision.proposalId);
     throw err;
    }
    if(decision.source==='规则回退'||searchOverridden)this.ppoClient?.recordExternal?.(r.code,packet,executedSelection,decision.proposalId);
    else if(decision.proposalId)this.ppoClient?.commit?.(r.code,decision.proposalId);
    e.ppoDecisionIndex++;e.ppoSteps++;e.lastStepAt=this.now();e.lastActionText=notice;
    if(decision.source==='规则回退'){e.count++;e.fallbackAction=actionKey(action);}
    e.inflight=actionKey(action);
    this.record(e,decision,ACTION_LABELS[action.type]||'执行动作');
    if(!r.busy){e.ppoContext=null;e.ppoSearchPlan=null;}
    e.ppoSuppressNotify=false;
    this.flushPpoResults(e);
    this.status(e,this.fallbackActive(e)?'fallback':'acting',`AI：${notice}`,{lastAction:notice});
    return;
   }
   const schema={type:'object',properties:{actionId:{type:'string',enum:candidates.map(c=>c.id)}},required:['actionId'],additionalProperties:false};
   const obs={...observation(r,seat),decisionTask:decisionTask('action'),candidates:candidates.map(({action,...candidate})=>candidate)};
   const review=e.setupGuard.observe(obs,game,revision);
   if(review?.stage==='pause'){
    e.paused=true;e.pauseReason='setup_loop';const message=review.message+' 可以让 AI 重新思考，或结束本局。';game.log('[AI防循环] '+review.message);this.status(e,'paused',message,{reason:'setup_loop',canResume:true});return;
   }
   if(review){obs.setupReview=review;if(review.reviewStarted)game.log('[AI防循环] 检测到准备阶段无进展往返，已要求模型重新审视选择。');}
   this.status(e,this.fallbackActive(e)?'fallback':'thinking',this.fallbackActive(e)?'模型短暂回退，AI 使用规则策略继续':review?'AI 检测到重复摆放，正在重新审视开局…':'AI 正在思考…');
   if(phase!=='setup')revision=r.revision;
   const decision=await this.decision(e,obs,schema,fallback,x=>x&&candidates.some(c=>c.id===x.actionId));
   const stale=this.terminal(e)?'battle_ended':r.suspended?'suspended':r.game!==game?'game_replaced':r.phase!=='battle'||game.s.phase!==phase?'phase_changed':r.busy||r.pending?'effect_pending':phase==='setup'?(game.s.setupDone[seat]?'already_ready':r.setupRevisions[seat]!==revision?'own_setup_changed':null):r.revision!==revision?'room_revision_changed':null;
   if(stale){this.discarded(decision,'action',stale);return;}
   this.rememberPlan(e,decision);
   const chosen=candidates.find(c=>c.id===decision.value.actionId),action=decision.source==='规则回退'?decision.value.fallbackAction:chosen.action;
   const notice=publicActionNotice(r.game,action,seat);
   const played=r.game.p(seat).hand.find(c=>c.id===action.id);e.actionContext={action,cardId:played?.id,cardKey:played?.key};if(decision.source==='规则回退')e.count++;e.inflight=actionKey(action);if(decision.source==='规则回退')e.fallbackAction=e.inflight;
   this.record(e,decision,ACTION_LABELS[action.type]||'执行动作');
   e.historyAction=e.history.action(obs,action,chosen.description,decision);
   this.rooms.action(r,seat,action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision,this.journalSource(decision.source));
   e.lastStepAt=this.now();e.lastActionText=notice;
   this.status(e,this.fallbackActive(e)?'fallback':'acting',`AI：${notice}`,{lastAction:notice});
  }catch(error){
   e.history.settle(e.historyAction,'failed',error.message);e.historyAction=null;
   if(e.ppoContext){e.ppoLastResult={id:`${e.ppoEpisode}:${e.ppoContext.decisionIndex}`,seat,status:'failed',type:e.ppoContext.action.type};e.ppoContext=null;}
   e.ppoSearchPlan=null;
   if(!this.terminal(e)){e.paused=true;this.status(e,'error','AI 未能完成当前结算，可取消对局后重试。');console.error('AI engine failed:',error.message);}
  }finally{
   e.running=false;
   e.ppoSuppressNotify=false;
   this.flushPpoResults(e);
   if(this.terminal(e))this.stop(e);
   else if(this.needed(e))this.schedule(e);
   else if(!e.paused&&!r.suspended){
    e.lastStepAt=0;
    const suffix=e.lastActionText?`（AI 上一步：${e.lastActionText}）`:'';
    this.status(e,this.fallbackActive(e)?'fallback':'waiting',this.fallbackActive(e)?'模型短暂回退，下一回合重新尝试':`等待你的操作${suffix}`);
   }
  }
 }
 close(){
  this.closed=true;
  for(const e of [...this.entries.values()]){this.stop(e);if(e.r.phase!=='cancelled'&&e.r.game?.s.phase!=='finished')this.rooms.cancel(e.r,0,'rule');}
  try{this.ppoClient?.close?.();}catch{}
 }
}
