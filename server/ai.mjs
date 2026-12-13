import {randomUUID} from 'node:crypto';
import {actionKey} from './rooms.mjs';
import {OllamaClient,AI_PLAN_LIMIT} from './ai-client.mjs';
import {observation,legalActions,rankActions,actionDescription,validAnswer,fallbackAnswer} from './ai-policy.mjs';
import {attackPlan} from './ai-tactics.mjs';
import {ownDeckInfo,phaseRules} from './ai-observation.mjs';
import {AIDecisionHistory} from './ai-history.mjs';
import {decisionTask,candidateFacts,validSelectionShape} from './ai-decisions.mjs';
import {AIModelError,failureDiagnostics} from './ai-errors.mjs';
import {AISetupGuard} from './ai-setup-guard.mjs';
import {RuleError} from '../dist/engine.js';

export class AIPlayers{
 constructor(rooms,{client=new OllamaClient(),report=metrics=>console.info('[AI调用]',JSON.stringify(metrics)),reportDiscard=event=>console.info('[AI结果丢弃]',JSON.stringify(event)),now=Date.now}={}){this.rooms=rooms;this.client=client;this.report=report;this.reportDiscard=reportDiscard;this.now=now;this.entries=new Map();this.closed=false;}
 create(player,humanDeck,botDeck){
  const seat=this.rooms.create(player),r=this.rooms.get(seat.code);
  try{
   this.rooms.join(r.code,'ai:'+randomUUID());r.mode='ai';r.aiStatus={state:'waiting',message:'等待开始',model:this.client.model};
   this.rooms.selectDeck(r,0,humanDeck);this.rooms.selectDeck(r,1,{...botDeck,name:('AI · '+botDeck.name).slice(0,80)});
   const e={r,seat:1,controller:new AbortController(),running:false,queued:null,closed:false,blocked:new Set(),turn:null,count:0,fallbackUntil:0,fallbackScope:null,fallbackFailures:0,fallbackAction:null,inflight:null,plan:null,history:new AIDecisionHistory(),historyAction:null,setupGuard:new AISetupGuard()};
   e.unsubscribe=this.rooms.subscribe(r,()=>{this.settleHistory(e);this.schedule(e);});this.entries.set(r.code,e);this.schedule(e);return {...seat,mode:'ai'};
  }catch(error){this.rooms.cancel(r,0);throw error;}
 }
 terminal(e){return this.closed||e.closed||e.r.phase==='cancelled'||e.r.game?.s.phase==='finished';}
 stop(e){if(e.closed)return;e.closed=true;e.plan=null;e.history.clear();e.setupGuard.reset();e.historyAction=null;e.controller.abort();clearImmediate(e.queued);e.unsubscribe?.();if(e.r.phase==='cancelled'||e.r.game?.s.phase==='finished')e.r.aiStatus={state:'finished',message:e.r.phase==='cancelled'?'对局已取消':'本局已结束',model:this.client.model};this.entries.delete(e.r.code);}
 settleHistory(e){if(!e.historyAction||e.r.busy)return;const error=e.r.errors[e.seat];e.history.settle(e.historyAction,error?.cancelled?'cancelled':error&&!error.recording?'failed':'completed',error&&!error.recording?error.message:undefined);e.historyAction=null;}
 needed(e){if(e.paused)return false;const r=e.r,s=r.game?.s;return r.phase==='initiative'&&r.coin===e.seat||r.pending?.spec.owner===e.seat||!r.busy&&s&&(s.phase==='setup'&&!s.setupDone[e.seat]||s.phase==='play'&&s.current===e.seat);}
 schedule(e){
  if(this.terminal(e)){this.stop(e);return;}if(e.running||e.queued||!this.needed(e))return;
  e.queued=setImmediate(()=>{e.queued=null;this.pump(e).catch(error=>{if(!this.terminal(e)){console.error('AI decision failed:',error.message);this.status(e,'fallback','AI 正在使用规则策略继续。');}});});
 }
 status(e,state,message,extra={}){const r=e.r;if(r.aiStatus?.state===state&&r.aiStatus?.message===message)return;r.aiStatus={state,message,model:this.client.model,...extra};this.rooms.bump(r);}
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
  const code=failure.errorCode,invalid=code?.startsWith('invalid_selection')||code?.startsWith('output_')||code?.startsWith('response_');
  const delay=invalid?0:code==='busy'?1000:Math.min(15000,5000*2**Math.min(2,e.fallbackFailures-1));
  e.fallbackUntil=this.now()+delay;
  e.fallbackReason=code==='timeout'?'模型响应超时':code==='busy'?'模型繁忙':code?.startsWith('invalid_selection')?'模型选择无效':'模型调用失败';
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
 rememberPlan(e,decision){const plan=decision.value?.plan;if(decision.source==='千问模型'&&typeof plan==='string'&&plan.length<=AI_PLAN_LIMIT)e.plan=plan.trim()?{text:plan.trim(),turn:e.r.game?.s.turn??0,phase:e.r.game?.s.phase||e.r.phase}:null;}
 record(e,decision,label){const m=decision.metrics;e.r.game.log(`[AI决策·${decision.source}] ${label}${decision.reason?'；'+decision.reason:''}${m?`；调用${m.callId} 输入${m.inputChars??0}字${m.inputTokens===undefined?'':`/${m.inputTokens} tokens`}，耗时${m.elapsedMs}ms`:''}。`);}
 discarded(decision,step,reason){try{this.reportDiscard({callId:decision.metrics?.callId,step,reason});}catch{/* Diagnostics must not affect a later decision. */}}
 async pump(e){
  if(this.terminal(e)||e.running)return;e.running=true;const r=e.r,seat=e.seat;
  try{
   if(r.phase==='initiative'){
    if(r.coin!==seat)return;this.status(e,'thinking','AI 正在选择先后攻…');const revision=r.revision;
    const candidates=[{id:'first',description:'选择先攻'},{id:'second',description:'选择后攻'}],schema={type:'object',properties:{actionId:{type:'string',enum:['first','second']}},required:['actionId'],additionalProperties:false};
    const obs={phase:'initiative',seat,decisionTask:decisionTask('initiative'),phaseRules:phaseRules('initiative'),ownDeck:ownDeckInfo(r.decks[seat]),opponentDeckName:r.decks[1-seat].name,candidates};
    const decision=await this.decision(e,obs,schema,()=>({actionId:'first'}),x=>x&&['first','second'].includes(x.actionId));
    if(this.terminal(e)||r.phase!=='initiative'||r.revision!==revision)return;this.rememberPlan(e,decision);const first=decision.value.actionId==='first'?seat:1-seat,label=decision.value.actionId==='first'?'选择先攻':'选择后攻';this.rooms.initiative(r,seat,first,decision.source==='千问模型'?'model':'fallback');e.history.settle(e.history.action(obs,{type:'initiative',first},label,decision),'completed');this.record(e,decision,label);this.rooms.bump(r);return;
   }
   if(!r.game)return;
   const turn=`${r.game.s.phase}:${r.game.s.turn}`;if(e.turn!==turn){e.turn=turn;e.count=0;e.blocked.clear();}
   if(!r.busy)e.fallbackAction=null;
   if(e.inflight&&!r.busy){if(r.errors[seat]?.cancelled&&e.cancelDecision)this.record(e,e.cancelDecision,'取消本次操作');else if(r.errors[seat]&&!r.errors[seat].cancelled&&!r.errors[seat].recording){e.blocked.add(e.inflight);this.beginFallback(e,{errorCode:'engine_settlement'});e.fallbackReason='上一步结算失败，已恢复状态';}e.inflight=null;e.cancelDecision=null;}
   if(r.pending?.spec.owner===seat){
    const pending=r.pending,wire=pending.wire,ordered=[...wire.options];
    // Search results reveal card identities, not the current order of the deck.
    if(!wire.view&&ordered.every(o=>o.card?.key&&!o.mon))ordered.sort((a,b)=>a.card.key.localeCompare(b.card.key)||a.id.localeCompare(b.id));
    const aliases=new Map(ordered.map((o,i)=>[`o${i}`,o.id])),spec={...wire,options:ordered.map((o,i)=>({...o,id:`o${i}`}))},context=e.inflight&&r.game.s.current===seat?e.actionContext:null,fallback=()=>({ids:fallbackAnswer(r.game,seat,spec,context)});
    this.status(e,this.fallbackActive(e)?'fallback':'thinking',this.fallbackActive(e)?'规则策略正在完成当前动作':'AI 正在选择目标…');
    const operations=['select',...(spec.canCancel?['cancel']:[]),...(spec.backLabel?['back']:[])];
    const schema={type:'object',properties:{operation:{type:'string',enum:operations},ids:{type:'array',items:{type:'string',enum:spec.options.map(o=>o.id)},minItems:0,maxItems:spec.max,uniqueItems:true}},required:['ids'],additionalProperties:false};
    const obs={...observation(r,seat,spec,context),decisionTask:decisionTask('effect_choice'),allowedOperations:operations};
    const validate=x=>x&&((x.operation===undefined||x.operation==='select')?validAnswer(spec,x.ids):operations.includes(x.operation)&&Array.isArray(x.ids)&&x.ids.length===0);
    const decision=spec.max===0?{value:{ids:[]},source:'规则确认',reason:'无需选择的确认步骤'}:await this.decision(e,obs,schema,fallback,validate);
    if(this.terminal(e)||r.pending!==pending)return;
    this.rememberPlan(e,decision);const result=decision.value;if(result.operation==='cancel')e.cancelDecision=decision;else this.record(e,decision,result.operation==='back'?'返回上一步选择':'完成效果选择（不公开私有选项）');
    this.rooms.answer(r,seat,wire.id,result.operation==='cancel'?null:result.operation==='back'?'back':result.ids.map(id=>aliases.get(id)),decision.source==='千问模型'?'model':decision.source==='规则回退'?'fallback':'rule');e.history.choice(obs,result,decision);return;
   }
   if(r.busy||!this.needed(e))return;
   let actions=legalActions(r,seat,e.blocked);
   if(!actions.length){e.paused=true;this.status(e,'error','AI 当前没有可执行的操作，可取消对局后重试。');return;}
   const candidates=actions.map((action,i)=>({id:`a${i}`,action,description:actionDescription(r.game,action,seat),...candidateFacts(r.game,action,seat),...(action.type==='attack'?{preview:r.game.previewAttack(action.index,null,action.copyIndex??null,action.nightId??null)}:{})}));
   const fallback=()=>{let pool=actions;if(e.count>=24&&r.game.s.phase==='play')pool=actions.filter(a=>['attack','end'].includes(a.type));const best=rankActions(r,seat,pool)[0];if(!best)throw Error('没有可执行的回退动作');const chosen=candidates.find(c=>c.action===best.action),action=best.action.type==='attack'?attackPlan(r.game,seat,best.action).action:best.action;return {actionId:chosen.id,fallbackAction:action};};
   const game=r.game,phase=game.s.phase;let revision=phase==='setup'?r.setupRevisions[seat]:r.revision;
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
   const stale=this.terminal(e)?'battle_ended':r.game!==game?'game_replaced':r.phase!=='battle'||game.s.phase!==phase?'phase_changed':r.busy||r.pending?'effect_pending':phase==='setup'?(game.s.setupDone[seat]?'already_ready':r.setupRevisions[seat]!==revision?'own_setup_changed':null):r.revision!==revision?'room_revision_changed':null;
   if(stale){this.discarded(decision,'action',stale);return;}
   this.rememberPlan(e,decision);
   const chosen=candidates.find(c=>c.id===decision.value.actionId),action=decision.source==='规则回退'?decision.value.fallbackAction:chosen.action;
   const played=r.game.p(seat).hand.find(c=>c.id===action.id);e.actionContext={action,cardId:played?.id,cardKey:played?.key};if(decision.source==='规则回退')e.count++;e.inflight=actionKey(action);if(decision.source==='规则回退')e.fallbackAction=e.inflight;
   this.record(e,decision,{play:'出牌',ability:'发动特性',attack:'使用招式',end:'结束回合',ready:'准备完成',setupReturn:'收回准备阶段宝可梦',concede:'认输',retreat:'撤退',stadium:'使用竞技场效果'}[action.type]||'执行动作');
   e.historyAction=e.history.action(obs,action,chosen.description,decision);
   this.rooms.action(r,seat,action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision,decision.source==='千问模型'?'model':'fallback');
  }catch(error){
   e.history.settle(e.historyAction,'failed',error.message);e.historyAction=null;
   if(!this.terminal(e)){e.paused=true;this.status(e,'error','AI 未能完成当前结算，可取消对局后重试。');console.error('AI engine failed:',error.message);}
  }finally{
   e.running=false;
   if(this.terminal(e))this.stop(e);
   else if(this.needed(e))this.schedule(e);
   else if(!e.paused)this.status(e,this.fallbackActive(e)?'fallback':'waiting',this.fallbackActive(e)?'模型短暂回退，下一回合重新尝试':'等待你的操作');
  }
 }
 close(){this.closed=true;for(const e of [...this.entries.values()]){this.stop(e);if(e.r.phase!=='cancelled'&&e.r.game?.s.phase!=='finished')this.rooms.cancel(e.r,0,'rule');}}
}
