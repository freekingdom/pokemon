import {top,inPlay,CHOICE_BACK} from './engine.js';
import {CARDS} from './data.js';

// Audit snapshots are private. Only this projection may be used as a player's input.
export function visibleBattleState(state,seat){
 const s=structuredClone(state);
 for(const [i,p]of s.players.entries()){
  p.deck=p.deck.map(()=>({hidden:true}));p.prizes=p.prizes.map(()=>({hidden:true}));
  if(i!==seat){p.hand=p.hand.map(()=>({hidden:true}));delete p.deckList;delete p.deckId;if(s.phase==='setup'){p.active=null;p.bench=[];}}
 }
 return s;
}
export function battleActionCandidates(g,seat){
 const p=g.p(seat),actions=['ready','end','retreat','stadium'].map(type=>({type}));
 for(const c of p.hand)actions.push({type:'play',id:c.id});
 for(const m of inPlay(p)){actions.push({type:'ability',id:m.id},{type:'setupReturn',id:m.id});for(const index of [...top(m).attacks.map((_,i)=>i),99])actions.push({type:'attack',id:m.id,index});}
 return actions;
}
export function newBattleId(){if(crypto.randomUUID)return crypto.randomUUID();const bytes=crypto.getRandomValues(new Uint8Array(16));bytes[6]=(bytes[6]&15)|64;bytes[8]=(bytes[8]&63)|128;const h=[...bytes].map(n=>n.toString(16).padStart(2,'0')).join('');return `${h.slice(0,8)}-${h.slice(8,12)}-${h.slice(12,16)}-${h.slice(16,20)}-${h.slice(20)}`;}
export function legalBattleActions(g,seat){
 if(g.s.phase==='finished')return [];if(g.s.phase!=='setup'&&g.s.current!==seat)return [{type:'concede'}];
 return [...battleActionCandidates(g,seat),{type:'concede'}].flatMap(a=>{
  if(a.type!=='attack'||g.s.phase!=='play')return [a];
  // Neither attacks nor copied attacks exist until both mandatory promotions finish.
  if(!g.p(seat).active||!g.p(1-seat).active||a.id!==g.p(seat).active.id)return [];
  const attack=g.attackFor(a.index);
  if(attack?.effect==='copy')return g.copyOptions().map(o=>({...a,copyIndex:o.index}));
  if(attack?.effect==='nightJoker')return g.nightOptions().map(o=>({...a,nightId:o.id}));return [a];
 }).filter(a=>{try{if(a.type==='concede')g.check(a);else g.s.phase==='setup'?g.checkSetup(a,seat):g.check(a);return true;}catch{return false;}});
}
export function recordingObservation(game,seat,spec,{includeActions=true}={}){return {state:visibleBattleState(cleanState(game.s),seat),knownDeckTop:game.deckKnowledge.facts(seat),legalActions:spec||!includeActions?[]:legalBattleActions(game,seat),...(spec?{choice:{...structuredClone(spec),options:spec.options.map((o,i)=>spec.hidden?{id:`o${i}`,card:{hidden:true}}:{...structuredClone(o),id:`o${i}`})}}:{})};}
function cleanState(s){const {recordingId,...state}=s;return structuredClone({...state,logs:s.logs.slice(-12)});}
export class BattleJournal{
 constructor(game,{id=newBattleId(),seq=0,onEvent=()=>{},trackRandom=true}={}){
  this.game=game;this.id=id;this.seq=seq;this.onEvent=onEvent;this.random=[];this.pending=[];this.logOffset=game.s?.logs.length||0;this.actionId=null;
  if(trackRandom){const rng=game.rng;game.rng=()=>{const n=rng.call(game);this.random.push(n);return n;};}
 }
 capture(type,{seat=null,source='human',...data}={}){
  this.flush();
  const g=this.game,logsReset=g.s.logs.length<this.logOffset,logs=g.s.logs.slice(logsReset?0:this.logOffset);
  const state=cleanState(g.s),event={seq:this.seq+1,type,at:new Date().toISOString(),seat,source,actionId:this.actionId,state,logs:structuredClone(logs),logsReset,random:[...this.random],...structuredClone(data)};
  if(seat===0||seat===1)event.observation=recordingObservation(g,seat,data.spec,{includeActions:type==='action'});
  // Failed snapshot construction must not consume an event number or RNG/log tape.
  this.seq=event.seq;this.logOffset=g.s.logs.length;this.random.splice(0);
  this.pending.push(event);this.flush();return event;
 }
 flush(){while(this.pending.length){this.onEvent(this.pending[0]);this.pending.shift();}}
 initial(partial=false,setup={}){this.logOffset=0;const keys=new Set(this.game.s.players.flatMap(p=>Object.keys(p.deckList||{})));return this.capture(partial?'partial_start':'initial',{source:'rule',setup,cards:Object.fromEntries([...keys].map(key=>[key,CARDS[key]]))});}
 begin(seat,action,source='human'){this.actionId=`action-${this.seq+1}`;return this.capture('action',{seat,source,action});}
 choice(spec){this.choiceSpec=structuredClone(spec);const event=this.capture('choice',{seat:spec.owner,source:'rule',spec});this.choiceSeq=event.seq;return event;
 }
 answer(answer,source='human'){
  const spec=this.choiceSpec,value=answer===CHOICE_BACK?'back':answer;
  const output=Array.isArray(value)?value.map(id=>`o${spec.options.findIndex(o=>o.id===id)}`):value;
  return this.capture('choice_answer',{seat:spec.owner,source,choiceSeq:this.choiceSeq,answer:value,output});
 }
 result(outcome='completed',message=''){const actionId=this.actionId;this.actionId=null;return this.capture('action_result',{source:'rule',actionId,outcome,message});}
}
