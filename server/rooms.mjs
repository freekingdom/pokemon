import {randomBytes, randomInt} from 'node:crypto';
import {Game, RuleError, ActionCancelled, CHOICE_BACK, energyPaymentValid} from '../dist/engine.js';
import {validateDeck} from '../dist/decks.js';
import {BattleJournal,battleActionCandidates,visibleBattleState} from '../dist/battle-records.js';

const check=(ok,message)=>{if(!ok)throw new RuleError(message);};
const secret=()=>randomBytes(24).toString('hex');
export const actionKey=a=>`${a.type}:${a.id??''}:${a.index??''}`;
export const actionCandidates=battleActionCandidates;

// The authoritative state never leaves this process. Browser state is a projection.
export const projectState=(game,seat)=>visibleBattleState(game.s,seat);

export class Rooms{
 constructor(){this.rooms=new Map();this.usedCodes=new Set();this.players=new Set();this.memberships={multiplayer:new Map(),ai:new Map()};}
 identify(token){if(token&&this.players.has(token))return token;const player=secret();this.players.add(player);return player;}
 current(player,mode){
  // Keep the legacy single-seat lookup for pre-split clients only.
  if(mode===undefined)return this.current(player,'multiplayer')??this.current(player,'ai');
  check(mode==='multiplayer'||mode==='ai','对战模式无效。');
  const seats=this.memberships[mode],member=seats.get(player),r=member&&this.rooms.get(member.code);
  if(!r||r.phase==='cancelled'||r.game?.s.phase==='finished'){seats.delete(player);return null;}
  return {...member,token:r.tokens[member.seat],active:true,...(mode==='ai'?{mode,aiEngine:r.aiEngine,suspended:!!r.suspended}:{})};
 }
 available(player,mode='multiplayer'){
  const active=this.current(player,mode);
  check(!active,mode==='ai'?'你已有一局人机对战，请先继续或结束该对局。':`你已在房间 ${active?.code} 中，请先结束对战或由房主取消房间。`);
 }
 release(r){
  const seats=this.memberships[r.mode];
  for(const player of r.players)if(seats.get(player)?.code===r.code)seats.delete(player);
 }
 create(player=this.identify(),bot=null){
  const mode=bot?'ai':'multiplayer';
  this.available(player,mode);
  for(const [code,r] of this.rooms)if(Date.now()-r.touched>24*60*60*1000&&!r.busy&&(r.phase==='cancelled'||r.game?.s.phase==='finished'))this.rooms.delete(code);
  check([...this.rooms.values()].filter(r=>r.phase!=='cancelled'&&r.game?.s.phase!=='finished').length<100&&this.usedCodes.size<900000,'当前未结束的房间过多，请先结束对战或取消不用的房间。');
  let code;do{code=String(randomInt(100000,1000000));}while(this.usedCodes.has(code));this.usedCodes.add(code);
  const room={code,mode,players:[player,bot],tokens:[secret(),bot?secret():null],decks:[null,null],phase:'lobby',coin:null,game:null,busy:false,pending:null,revision:0,setupRevisions:[0,0],listeners:new Set(),errors:[null,null],touched:Date.now(),actionSeq:0,activeAction:null,lastActionResult:null};
  this.memberships[mode].set(player,{code,seat:0});
  this.rooms.set(code,room);return {code,token:room.tokens[0],seat:0};
 }
 get(code){const r=this.rooms.get(String(code));check(r,'房间不存在或服务已重启，请重新创建房间。');r.touched=Date.now();return r;}
 join(code,player=this.identify()){this.available(player);const r=this.get(code);check(r.phase!=='cancelled','房主已取消这个房间，不能再加入。');check(r.mode==='multiplayer'&&!r.tokens[1]&&r.phase==='lobby','房间已有两位训练家，不能再加入。');r.players[1]=player;r.tokens[1]=secret();this.memberships.multiplayer.set(player,{code:r.code,seat:1});this.bump(r);return {code:r.code,token:r.tokens[1],seat:1};}
 auth(code,token,player){const r=this.get(code),seat=token?r.tokens.indexOf(token):-1;check(seat>=0&&(!player||r.players[seat]===player),'座位凭证无效，请重新加入房间。');return {r,seat};}
 cancel(r,seat,source='human'){
  check(seat===0,'只有房主可以取消房间。');check(r.phase!=='cancelled'&&r.game?.s.phase!=='finished','房间已取消或对战已经结束。');
  if(r.journal)r.journal.capture(source==='rule'?'interrupted':'cancelled',{seat,source});r.phase='cancelled';const pending=r.pending;r.pending=null;this.release(r);this.bump(r);pending?.reject(new ActionCancelled('房主已取消房间。'));
 }
 bump(r){r.revision++;for(const fn of [...r.listeners])fn();}
 subscribe(r,fn){r.listeners.add(fn);return ()=>r.listeners.delete(fn);}
 recordResult(r,seat,outcome='completed',message=''){try{r.journal?.result(outcome,message);}catch(error){r.errors[seat]={id:secret(),message:'对局记录暂未保存，正在等待重试同步。',recording:true};console.error('Battle recording failed:',error.message);}}
 flushRecordings(r){if(!r.journal?.pending.length)return;try{r.journal.flush();for(const seat of [0,1])if(r.errors[seat]?.recording)r.errors[seat]=null;this.bump(r);}catch{/* Keep the unacknowledged event for the next sync. */}}
 selectDeck(r,seat,deck){
  check(r.phase==='lobby','对局开始后不能更换卡组。');
  check(deck&&typeof deck.name==='string'&&deck.name.length<=80&&deck.list&&Object.keys(deck.list).length<=120,'卡组资料无效。');
  const clean={id:typeof deck.id==='string'?deck.id.slice(0,100):null,name:deck.name.trim(),list:structuredClone(deck.list)};
  const result=validateDeck(clean);check(result.valid,result.errors.join(' '));r.decks[seat]=clean;
  if(r.decks.every(Boolean)&&r.tokens.every(Boolean)){r.phase='initiative';r.coin=randomInt(2);}
  this.bump(r);
 }
 initiative(r,seat,first,source='human'){
  check(r.phase==='initiative'&&r.coin===seat,'请由投币获胜的训练家选择先后攻。');check(first===0||first===1,'先后攻选择无效。');
  r.game=new Game();if(this.battles){const id=this.battles.create({mode:r.mode==='ai'?'ai':'multiplayer',source:'server',participants:r.players,ownerId:r.players[0]});r.recordingId=id;r.journal=new BattleJournal(r.game,{id,onEvent:e=>this.battles.append(id,[e])});}
  r.game.newGame(first,r.decks);r.journal?.initial(false,{coinWinner:r.coin,first,source});r.phase='battle';r.setupRevisions=[r.revision+1,r.revision+1];this.bump(r);
 }
 legal(r,seat){
  const g=r.game,result={};if(!g||r.phase==='cancelled')return result;
  const actions=actionCandidates(g,seat);
  for(const a of actions){try{check(!r.busy,'请先完成当前效果的结算。');if(g.s.phase==='setup')g.checkSetup(a,seat);else{check(g.s.current===seat,'正在等待对方操作。');g.check(a);}result[actionKey(a)]={ok:true,msg:'使用条件通过 · 确认后继续选择目标'};}catch(e){result[actionKey(a)]={ok:false,msg:e.message};}}
  return result;
 }
 view(r,seat){
  return {code:r.code,seat,revision:r.revision,phase:r.phase,coin:r.coin,busy:r.busy,...(r.mode==='ai'?{mode:'ai',suspended:!!r.suspended,ai:structuredClone(r.aiStatus)}:{}),
   players:r.tokens.map((t,i)=>({joined:!!t,ready:!!r.decks[i],name:r.decks[i]?.name||null,...(i===seat?{deckId:r.decks[i]?.id||null}:{})})),
   state:r.phase!=='cancelled'&&r.game?projectState(r.game,seat):null,legal:this.legal(r,seat),error:r.errors[seat],
   actionRevision:r.game?.s.phase==='setup'?r.setupRevisions[seat]:r.revision,
   waitingFor:r.pending?.spec.owner??(r.busy?r.game?.s.current:null),
   choice:r.pending?.spec.owner===seat?r.pending.wire:null};
 }
 choose(r,spec){
  check(r.phase!=='cancelled','房间已取消。');return new Promise((resolve,reject)=>{
   const id=secret(),ids=spec.options.map(()=>secret());
   const wire={...structuredClone(spec),id,options:spec.options.map((o,i)=>spec.hidden?{id:ids[i],card:{hidden:true}}:{...structuredClone(o),id:ids[i]})};
   r.journal?.choice(spec);r.pending={id,spec,ids,wire,resolve,reject};this.bump(r);
  });
 }
 answer(r,seat,id,answer,source='human'){
  const p=r.pending;check(p&&p.id===id,'这一步选择已失效，请等待界面同步。');check(p.spec.owner===seat,'只能完成自己一方的选择。');
  let value;
  if(answer===null){check(p.spec.canCancel,'本次效果已经开始结算，需要完成当前选择。');value=null;}
  else if(answer==='back'){check(p.spec.backLabel,'这一步不能返回。');value=CHOICE_BACK;}
  else{check(Array.isArray(answer)&&answer.length>=p.spec.min&&answer.length<=p.spec.max&&new Set(answer).size===answer.length&&answer.every(x=>p.ids.includes(x)),'选择数量或目标不符合规则。');value=answer.map(x=>p.spec.options[p.ids.indexOf(x)].id);if(p.spec.energyCost!==undefined)check(energyPaymentValid(p.spec.options,value,p.spec.energyCost),'请选择足够支付撤退费用的能量，不要多弃能量。');}
  r.journal?.answer(value,source);r.pending=null;this.bump(r);p.resolve(value);
 }
 action(r,seat,action,revision,source='human',actionId=null){
  check(r.game&&r.phase==='battle','对局尚未开始或房间已取消。');check(revision===(r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision),'牌桌已更新，请按最新状态重新操作。');check(!r.busy,'请先完成当前效果的结算。');
  check(action&&['play','ready','setupReturn','end','retreat','stadium','ability','attack','concede'].includes(action.type),'无效操作。');
  const txId=typeof actionId==='string'&&actionId?actionId:`${r.code}:tx:${++r.actionSeq}`;
  const finishResult=(status,type)=>({id:txId,seat,status,type,...(status==='completed'&&type==='attack'?{attack:{hpLoss:0,knockOuts:0,activeKO:false}}:{})});
  // Conceding is always attributed to the authenticated seat, even out of turn.
  if(action.type==='concede'){check(r.game.s.phase!=='finished','对局已经结束。');r.journal?.begin(seat,{type:'concede'},source);r.game.finish(1-seat,`${r.game.p(seat).name}认输`);r.lastActionResult=finishResult('completed','concede');this.recordResult(r,seat);this.release(r);this.bump(r);return;}
  // Accept an explicit allow-list of command fields. Client state, owner and RNG are ignored.
  const a=Object.fromEntries(['type','id','index','energyIds','copyIndex','nightId'].filter(k=>Object.hasOwn(action,k)).map(k=>[k,action[k]]));
  if(r.game.s.phase==='setup'){
   r.game.checkSetup(a,seat);
   if(a.type!=='ready'||!r.game.s.setupDone[1-seat]){r.journal?.begin(seat,a,source);r.game.setupAction(a,seat);r.setupRevisions[seat]++;r.errors[seat]=null;r.lastActionResult=finishResult('completed',a.type);this.recordResult(r,seat);this.bump(r);return;}
   r.game.s.current=seat;
  }else check(r.game.s.current===seat,'只能在自己的操作阶段出牌。');
  r.game.check(a);r.journal?.begin(seat,a,source);if(r.game.s.phase==='setup')r.setupRevisions[seat]++;r.errors=[null,null];r.busy=true;r.activeAction={id:txId,seat,type:a.type};let outcome='completed',message='';
  r.task=r.game.act(a,spec=>this.choose(r,spec)).catch(e=>{
   outcome=e instanceof ActionCancelled?'cancelled':'failed';message=e instanceof RuleError?e.message:'结算异常';
   if(r.phase!=='cancelled')r.errors[seat]={id:secret(),message:e instanceof RuleError?e.message:'结算未完成，已恢复操作前的牌桌。',...(e instanceof ActionCancelled?{cancelled:true}:{})};
   if(!(e instanceof RuleError||e instanceof ActionCancelled))console.error('Room action failed:',e);
  }).finally(()=>{if(r.phase!=='cancelled'){r.lastActionResult=finishResult(outcome,a.type);this.recordResult(r,seat,outcome,message);}else r.lastActionResult=finishResult('interrupted',a.type);r.activeAction=null;r.pending=null;r.busy=false;if(r.game.s.phase==='finished')this.release(r);this.bump(r);});
  this.bump(r);
 }
}
