import {randomBytes, randomInt} from 'node:crypto';
import {Game, RuleError, ActionCancelled, CHOICE_BACK, inPlay, top, energyPaymentValid} from '../dist/engine.js';
import {validateDeck} from '../dist/decks.js';

const check=(ok,message)=>{if(!ok)throw new RuleError(message);};
const secret=()=>randomBytes(24).toString('hex');
export const actionKey=a=>`${a.type}:${a.id??''}:${a.index??''}`;
export function actionCandidates(g,seat){
 const p=g.p(seat),actions=['ready','end','retreat','stadium'].map(type=>({type}));
 for(const c of p.hand)actions.push({type:'play',id:c.id});
 for(const m of inPlay(p)){actions.push({type:'ability',id:m.id},{type:'setupReturn',id:m.id});for(const index of [...top(m).attacks.map((_,i)=>i),99])actions.push({type:'attack',id:m.id,index});}
 return actions;
}
const masked=cards=>cards.map(()=>({hidden:true}));

// The authoritative state never leaves this process. Browser state is a projection.
export function projectState(game,seat){
 const s=structuredClone(game.s);
 for(const [i,p] of s.players.entries()){
  p.deck=masked(p.deck);p.prizes=masked(p.prizes);
  if(i!==seat){p.hand=masked(p.hand);delete p.deckList;delete p.deckId;
   if(s.phase==='setup'){p.active=null;p.bench=[];}
  }
 }
 return s;
}

export class Rooms{
 constructor(){this.rooms=new Map();this.usedCodes=new Set();this.players=new Set();this.memberships=new Map();}
 identify(token){if(token&&this.players.has(token))return token;const player=secret();this.players.add(player);return player;}
 current(player){
  const member=this.memberships.get(player),r=member&&this.rooms.get(member.code);
  if(!r||r.phase==='cancelled'||r.game?.s.phase==='finished'){this.memberships.delete(player);return null;}
  return {...member,token:r.tokens[member.seat],active:true,...(r.mode==='ai'?{mode:'ai'}:{})};
 }
 available(player){const active=this.current(player);check(!active,`你已在房间 ${active?.code} 中，请先结束对战或由房主取消房间。`);}
 release(r){for(const player of r.players)if(this.memberships.get(player)?.code===r.code)this.memberships.delete(player);}
 create(player=this.identify()){
  this.available(player);
  for(const [code,r] of this.rooms)if(Date.now()-r.touched>24*60*60*1000&&!r.busy&&(r.phase==='cancelled'||r.game?.s.phase==='finished'))this.rooms.delete(code);
  check([...this.rooms.values()].filter(r=>r.phase!=='cancelled'&&r.game?.s.phase!=='finished').length<100&&this.usedCodes.size<900000,'当前未结束的房间过多，请先结束对战或取消不用的房间。');
  let code;do{code=String(randomInt(100000,1000000));}while(this.usedCodes.has(code));this.usedCodes.add(code);
  const room={code,players:[player,null],tokens:[secret(),null],decks:[null,null],phase:'lobby',coin:null,game:null,busy:false,pending:null,revision:0,setupRevisions:[0,0],listeners:new Set(),errors:[null,null],touched:Date.now()};
  this.memberships.set(player,{code,seat:0});
  this.rooms.set(code,room);return {code,token:room.tokens[0],seat:0};
 }
 get(code){const r=this.rooms.get(String(code));check(r,'房间不存在或服务已重启，请重新创建房间。');r.touched=Date.now();return r;}
 join(code,player=this.identify()){this.available(player);const r=this.get(code);check(r.phase!=='cancelled','房主已取消这个房间，不能再加入。');check(!r.tokens[1]&&r.phase==='lobby','房间已有两位训练家，不能再加入。');r.players[1]=player;r.tokens[1]=secret();this.memberships.set(player,{code:r.code,seat:1});this.bump(r);return {code:r.code,token:r.tokens[1],seat:1};}
 auth(code,token,player){const r=this.get(code),seat=token?r.tokens.indexOf(token):-1;check(seat>=0&&(!player||r.players[seat]===player),'座位凭证无效，请重新加入房间。');return {r,seat};}
 cancel(r,seat){
  check(seat===0,'只有房主可以取消房间。');check(r.phase!=='cancelled'&&r.game?.s.phase!=='finished','房间已取消或对战已经结束。');
  r.phase='cancelled';const pending=r.pending;r.pending=null;this.release(r);this.bump(r);pending?.reject(new ActionCancelled('房主已取消房间。'));
 }
 bump(r){r.revision++;for(const fn of [...r.listeners])fn();}
 subscribe(r,fn){r.listeners.add(fn);return ()=>r.listeners.delete(fn);}
 selectDeck(r,seat,deck){
  check(r.phase==='lobby','对局开始后不能更换卡组。');
  check(deck&&typeof deck.name==='string'&&deck.name.length<=80&&deck.list&&Object.keys(deck.list).length<=120,'卡组资料无效。');
  const clean={id:typeof deck.id==='string'?deck.id.slice(0,100):null,name:deck.name.trim(),list:structuredClone(deck.list)};
  const result=validateDeck(clean);check(result.valid,result.errors.join(' '));r.decks[seat]=clean;
  if(r.decks.every(Boolean)&&r.tokens.every(Boolean)){r.phase='initiative';r.coin=randomInt(2);}
  this.bump(r);
 }
 initiative(r,seat,first){
  check(r.phase==='initiative'&&r.coin===seat,'请由投币获胜的训练家选择先后攻。');check(first===0||first===1,'先后攻选择无效。');
  r.game=new Game();r.game.newGame(first,r.decks);r.phase='battle';r.setupRevisions=[r.revision+1,r.revision+1];this.bump(r);
 }
 legal(r,seat){
  const g=r.game,result={};if(!g||r.phase==='cancelled')return result;
  const actions=actionCandidates(g,seat);
  for(const a of actions){try{check(!r.busy,'请先完成当前效果的结算。');if(g.s.phase==='setup')g.checkSetup(a,seat);else{check(g.s.current===seat,'正在等待对方操作。');g.check(a);}result[actionKey(a)]={ok:true,msg:'使用条件通过 · 确认后继续选择目标'};}catch(e){result[actionKey(a)]={ok:false,msg:e.message};}}
  return result;
 }
 view(r,seat){
  return {code:r.code,seat,revision:r.revision,phase:r.phase,coin:r.coin,busy:r.busy,...(r.mode==='ai'?{mode:'ai',ai:structuredClone(r.aiStatus)}:{}),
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
   r.pending={id,spec,ids,wire,resolve,reject};this.bump(r);
  });
 }
 answer(r,seat,id,answer){
  const p=r.pending;check(p&&p.id===id,'这一步选择已失效，请等待界面同步。');check(p.spec.owner===seat,'只能完成自己一方的选择。');
  let value;
  if(answer===null){check(p.spec.canCancel,'本次效果已经开始结算，需要完成当前选择。');value=null;}
  else if(answer==='back'){check(p.spec.backLabel,'这一步不能返回。');value=CHOICE_BACK;}
  else{check(Array.isArray(answer)&&answer.length>=p.spec.min&&answer.length<=p.spec.max&&new Set(answer).size===answer.length&&answer.every(x=>p.ids.includes(x)),'选择数量或目标不符合规则。');value=answer.map(x=>p.spec.options[p.ids.indexOf(x)].id);if(p.spec.energyCost!==undefined)check(energyPaymentValid(p.spec.options,value,p.spec.energyCost),'请选择足够支付撤退费用的能量，不要多弃能量。');}
  r.pending=null;this.bump(r);p.resolve(value);
 }
 action(r,seat,action,revision){
  check(r.game&&r.phase==='battle','对局尚未开始或房间已取消。');check(revision===(r.game.s.phase==='setup'?r.setupRevisions[seat]:r.revision),'牌桌已更新，请按最新状态重新操作。');check(!r.busy,'请先完成当前效果的结算。');
  check(action&&['play','ready','setupReturn','end','retreat','stadium','ability','attack','concede'].includes(action.type),'无效操作。');
  // Conceding is always attributed to the authenticated seat, even out of turn.
  if(action.type==='concede'){check(r.game.s.phase!=='finished','对局已经结束。');r.game.finish(1-seat,`${r.game.p(seat).name}认输`);this.release(r);this.bump(r);return;}
  // Accept an explicit allow-list of command fields. Client state, owner and RNG are ignored.
  const a=Object.fromEntries(['type','id','index','energyIds','copyIndex','nightId'].filter(k=>Object.hasOwn(action,k)).map(k=>[k,action[k]]));
  if(r.game.s.phase==='setup'){
   r.game.checkSetup(a,seat);r.setupRevisions[seat]++;
   if(a.type!=='ready'||!r.game.s.setupDone[1-seat]){r.game.setupAction(a,seat);r.errors[seat]=null;this.bump(r);return;}
   r.game.s.current=seat;
  }else check(r.game.s.current===seat,'只能在自己的操作阶段出牌。');
  r.game.check(a);r.errors=[null,null];r.busy=true;
  r.task=r.game.act(a,spec=>this.choose(r,spec)).catch(e=>{
   if(r.phase!=='cancelled')r.errors[seat]={id:secret(),message:e instanceof RuleError?e.message:'结算未完成，已恢复操作前的牌桌。',...(e instanceof ActionCancelled?{cancelled:true}:{})};
   if(!(e instanceof RuleError||e instanceof ActionCancelled))console.error('Room action failed:',e);
  }).finally(()=>{r.pending=null;r.busy=false;if(r.game.s.phase==='finished')this.release(r);this.bump(r);});
  this.bump(r);
 }
}
