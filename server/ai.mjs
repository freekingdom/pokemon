import {randomUUID} from 'node:crypto';
import {actionKey} from './rooms.mjs';
import {OllamaClient} from './ai-client.mjs';
import {observation,legalActions,rankActions,validAnswer,fallbackAnswer,choiceScores,correctAnswer} from './ai-policy.mjs';
import {attackPlan} from './ai-tactics.mjs';
import {def} from '../dist/engine.js';

const defCard=(g,seat,a)=>{const card=g.p(seat).hand.find(c=>c.id===a.id);return card?def(card):null;};

export class AIPlayers{
 constructor(rooms,{client=new OllamaClient()}={}){this.rooms=rooms;this.client=client;this.entries=new Map();this.closed=false;}
 create(player,humanDeck,botDeck){
  const seat=this.rooms.create(player),r=this.rooms.get(seat.code);
  try{
   this.rooms.join(r.code,'ai:'+randomUUID());r.mode='ai';r.aiStatus={state:'waiting',message:'等待开始',model:this.client.model};
   this.rooms.selectDeck(r,0,humanDeck);this.rooms.selectDeck(r,1,{...botDeck,name:('AI · '+botDeck.name).slice(0,80)});
   const e={r,seat:1,controller:new AbortController(),running:false,queued:null,closed:false,blocked:new Set(),turn:null,count:0,fallbackUntil:0,inflight:null};
   e.unsubscribe=this.rooms.subscribe(r,()=>this.schedule(e));this.entries.set(r.code,e);this.schedule(e);return {...seat,mode:'ai'};
  }catch(error){this.rooms.cancel(r,0);throw error;}
 }
 terminal(e){return this.closed||e.closed||e.r.phase==='cancelled'||e.r.game?.s.phase==='finished';}
 stop(e){if(e.closed)return;e.closed=true;e.controller.abort();clearImmediate(e.queued);e.unsubscribe?.();if(e.r.phase==='cancelled'||e.r.game?.s.phase==='finished')e.r.aiStatus={...e.r.aiStatus,state:'finished',message:e.r.phase==='cancelled'?'对局已取消':'本局已结束'};this.entries.delete(e.r.code);}
 needed(e){if(e.paused)return false;const r=e.r,s=r.game?.s;return r.phase==='initiative'&&r.coin===e.seat||r.pending?.spec.owner===e.seat||!r.busy&&s&&(s.phase==='setup'&&!s.setupDone[e.seat]||s.phase==='play'&&s.current===e.seat);}
 schedule(e){
  if(this.terminal(e)){this.stop(e);return;}if(e.running||e.queued||!this.needed(e))return;
  e.queued=setImmediate(()=>{e.queued=null;this.pump(e).catch(error=>{if(!this.terminal(e)){console.error('AI decision failed:',error.message);this.status(e,'fallback','AI 正在使用规则策略继续。');}});});
 }
 status(e,state,message){const r=e.r;if(r.aiStatus?.state===state&&r.aiStatus?.message===message)return;r.aiStatus={state,message,model:this.client.model};this.rooms.bump(r);}
 async decision(e,obs,schema,fallback,validate){
  if(Date.now()<e.fallbackUntil)return {value:fallback(),source:'规则回退',reason:e.fallbackReason};
  try{const result=await this.client.decide(obs,schema,e.controller.signal);if(!validate(result))throw Error('模型选择无效');return {value:result,source:'千问模型'};}
  catch(error){if(e.controller.signal.aborted)throw error;e.fallbackUntil=Date.now()+60000;e.fallbackReason=['模型繁忙','模型响应超时','模型选择无效','模型未完成回答'].includes(error.message)?error.message:'模型调用失败';return {value:fallback(),source:'规则回退',reason:e.fallbackReason};}
 }
 record(e,decision,label,correction){e.r.game.log(`[AI决策·${decision.source}] ${label}${decision.reason?'；'+decision.reason:''}${correction?'；策略校正：'+correction:''}。`);}
 async pump(e){
  if(this.terminal(e)||e.running)return;e.running=true;const r=e.r,seat=e.seat;
  try{
   if(r.phase==='initiative'){if(r.coin===seat)this.rooms.initiative(r,seat,seat);return;}
   if(!r.game)return;
   const turn=`${r.game.s.phase}:${r.game.s.turn}`;if(e.turn!==turn){e.turn=turn;e.count=0;e.blocked.clear();}
   if(e.inflight&&!r.busy){if(r.errors[seat]){e.blocked.add(e.inflight);e.fallbackUntil=Date.now()+60000;e.fallbackReason='上一步结算失败，已恢复状态';}e.inflight=null;}
   if(r.pending?.spec.owner===seat){
    const pending=r.pending,wire=pending.wire,spec={...wire,options:wire.options.map((o,i)=>({...o,id:`o${i}`}))},context=e.inflight&&r.game.s.current===seat?e.actionContext:null,fallback=()=>({ids:fallbackAnswer(r.game,seat,spec,context)});
    this.status(e,Date.now()<e.fallbackUntil?'fallback':'thinking',Date.now()<e.fallbackUntil?'规则策略正在完成选择':'AI 正在选择目标…');
    const schema={type:'object',properties:{ids:{type:'array',items:{type:'string',enum:spec.options.map(o=>o.id)},minItems:spec.min,maxItems:spec.max,uniqueItems:true}},required:['ids'],additionalProperties:false};
    const scores=choiceScores(r.game,seat,spec,context),obs={...observation(r,seat,spec),recommendations:scores.map(x=>({id:x.o.id,utility:x.score}))};
    const decision=spec.hidden||spec.max===0?{value:fallback(),source:'规则策略',reason:'隐藏信息或确认步骤'}:await this.decision(e,obs,schema,fallback,x=>x&&validAnswer(spec,x.ids));
    if(this.terminal(e)||r.pending!==pending)return;
    const result=correctAnswer(r.game,seat,spec,decision.value.ids,context);this.record(e,decision,'完成效果选择（不公开私有选项）',result.reason);
    this.rooms.answer(r,seat,wire.id,result.ids.map(id=>wire.options[Number(id.slice(1))].id));return;
   }
   if(r.busy||!this.needed(e))return;
   let actions=legalActions(r,seat,e.blocked);if(e.count>=24&&r.game.s.phase==='play')actions=actions.filter(a=>['attack','end'].includes(a.type));
   // A Festival Dance continuation must finish its attack if ending is unavailable.
   if(!actions.length)actions=legalActions(r,seat).filter(a=>['end','ready','attack'].includes(a.type));
   if(!actions.length){e.paused=true;this.status(e,'error','AI 当前没有可执行的操作，可取消对局后重试。');return;}
   const candidates=rankActions(r,seat,actions),fallback=()=>({actionId:candidates[0].id});
   this.status(e,Date.now()<e.fallbackUntil?'fallback':'thinking',Date.now()<e.fallbackUntil?'模型暂不可用，AI 使用规则策略继续':'AI 正在思考…');const revision=r.revision,game=r.game;
   const schema={type:'object',properties:{actionId:{type:'string',enum:candidates.map(c=>c.id)}},required:['actionId'],additionalProperties:false};
   const obs={...observation(r,seat),candidates:candidates.map(({id,description,score})=>({id,description,utility:score}))};
   const decision=actions.length===1||e.count>=24?{value:fallback(),source:'规则策略',reason:e.count>=24?'完成本回合攻击或收束':'只有一个可用动作'}:await this.decision(e,obs,schema,fallback,x=>x&&candidates.some(c=>c.id===x.actionId));
   if(this.terminal(e)||r.game!==game||r.revision!==revision)return;
   let chosen=candidates.find(c=>c.id===decision.value.actionId),correction;
   const attack=candidates.find(c=>{if(c.action.type!=='attack')return false;const plan=attackPlan(r.game,seat,c.action);return plan.useful&&plan.score>=0;});
   if(chosen.action.type==='end'&&attack){chosen=attack;correction='存在有效攻击，优先攻击再结束回合';}
   else if(chosen.action.type==='play'&&chosen.score<0&&defCard(r.game,seat,chosen.action)?.kind==='energy'){chosen=candidates.find(c=>c.score>=0)||chosen;correction='避免无收益的重复附能';}
   const action=chosen.action.type==='attack'?attackPlan(r.game,seat,chosen.action).action:chosen.action;
   const played=r.game.p(seat).hand.find(c=>c.id===action.id);e.actionContext={action,cardId:played?.id,cardKey:played?.key};e.count++;e.inflight=actionKey(action);
   this.record(e,decision,{play:'出牌',ability:'发动特性',attack:'使用招式',end:'结束回合',ready:'准备完成',retreat:'撤退',stadium:'使用竞技场效果'}[action.type]||'执行动作',correction);
   this.rooms.action(r,seat,action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision);
  }catch(error){
   if(!this.terminal(e)){e.paused=true;this.status(e,'error','AI 未能完成当前结算，可取消对局后重试。');console.error('AI engine failed:',error.message);}
  }finally{
   e.running=false;
   if(this.terminal(e))this.stop(e);
   else if(this.needed(e))this.schedule(e);
   else if(!e.paused)this.status(e,Date.now()<e.fallbackUntil?'fallback':'waiting',Date.now()<e.fallbackUntil?'模型暂不可用，AI 使用规则策略继续':'等待你的操作');
  }
 }
 close(){this.closed=true;for(const e of [...this.entries.values()]){this.stop(e);if(e.r.phase!=='cancelled'&&e.r.game?.s.phase!=='finished')this.rooms.cancel(e.r,0);}}
}
