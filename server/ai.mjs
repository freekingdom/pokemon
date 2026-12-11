import {randomUUID} from 'node:crypto';
import {actionKey} from './rooms.mjs';
import {OllamaClient} from './ai-client.mjs';
import {observation,legalActions,rankActions,validAnswer,fallbackAnswer} from './ai-policy.mjs';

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
  if(Date.now()<e.fallbackUntil)return fallback();
  try{const result=await this.client.decide(obs,schema,e.controller.signal);if(!validate(result))throw Error('模型选择无效');return result;}
  catch(error){if(e.controller.signal.aborted)throw error;e.fallbackUntil=Date.now()+60000;return fallback();}
 }
 async pump(e){
  if(this.terminal(e)||e.running)return;e.running=true;const r=e.r,seat=e.seat;
  try{
   if(r.phase==='initiative'){if(r.coin===seat)this.rooms.initiative(r,seat,seat);return;}
   if(!r.game)return;
   const turn=`${r.game.s.phase}:${r.game.s.turn}`;if(e.turn!==turn){e.turn=turn;e.count=0;e.blocked.clear();}
   if(e.inflight&&!r.busy){if(r.errors[seat]){e.blocked.add(e.inflight);e.fallbackUntil=Date.now()+60000;}e.inflight=null;}
   if(r.pending?.spec.owner===seat){
    const pending=r.pending,wire=pending.wire,spec={...wire,options:wire.options.map((o,i)=>({...o,id:`o${i}`}))},fallback=()=>({ids:fallbackAnswer(r.game,seat,spec)});
    this.status(e,Date.now()<e.fallbackUntil?'fallback':'thinking',Date.now()<e.fallbackUntil?'规则策略正在完成选择':'AI 正在选择目标…');
    const schema={type:'object',properties:{ids:{type:'array',items:{type:'string',enum:spec.options.map(o=>o.id)},minItems:spec.min,maxItems:spec.max,uniqueItems:true}},required:['ids'],additionalProperties:false};
    const result=spec.hidden||spec.max===0?fallback():await this.decision(e,observation(r,seat,spec),schema,fallback,x=>x&&validAnswer(spec,x.ids));
    if(this.terminal(e)||r.pending!==pending)return;
    this.rooms.answer(r,seat,wire.id,result.ids.map(id=>wire.options[Number(id.slice(1))].id));return;
   }
   if(r.busy||!this.needed(e))return;
   let actions=legalActions(r,seat,e.blocked);if(e.count>=24&&r.game.s.phase==='play')actions=actions.filter(a=>a.type==='end');
   // A Festival Dance continuation must finish its attack if ending is unavailable.
   if(!actions.length)actions=legalActions(r,seat).filter(a=>['end','ready','attack'].includes(a.type));
   if(!actions.length){e.paused=true;this.status(e,'error','AI 当前没有可执行的操作，可取消对局后重试。');return;}
   const candidates=rankActions(r,seat,actions),fallback=()=>({actionId:candidates[0].id});
   this.status(e,Date.now()<e.fallbackUntil?'fallback':'thinking',Date.now()<e.fallbackUntil?'模型暂不可用，AI 使用规则策略继续':'AI 正在思考…');const revision=r.revision,game=r.game;
   const schema={type:'object',properties:{actionId:{type:'string',enum:candidates.map(c=>c.id)}},required:['actionId'],additionalProperties:false};
   const obs={...observation(r,seat),candidates:candidates.map(({id,description})=>({id,description}))};
   const result=actions.length===1||e.count>=24?fallback():await this.decision(e,obs,schema,fallback,x=>x&&candidates.some(c=>c.id===x.actionId));
   if(this.terminal(e)||r.game!==game||r.revision!==revision)return;
   const chosen=candidates.find(c=>c.id===result.actionId);e.count++;e.inflight=actionKey(chosen.action);
   this.rooms.action(r,seat,chosen.action,r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision);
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
