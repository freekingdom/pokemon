import {BattleJournal,newBattleId} from './battle-records.js';

// Browser-supplied practice is archived separately from authoritative room games.
export class PracticeRecording{
 constructor(game,{id=newBattleId(),storage,key,request,onWarning=()=>{}}){
  this.game=game;this.id=id;this.storage=storage;this.key=key;this.request=request;this.onWarning=onWarning;this.events=[];
  let previous;try{previous=JSON.parse(storage.getItem(key));}catch{}
  if(previous?.id===id&&Array.isArray(previous.events))this.events=previous.events;
  this.journal=new BattleJournal(game,{id,seq:previous?.id===id?previous.seq:0,onEvent:e=>{this.events.push(e);this.persist();}});
  if(previous?.id===id)this.journal.actionId=previous.actionId||null;
 }
 persist(){try{this.storage.setItem(this.key,JSON.stringify({id:this.id,seq:this.journal.seq,actionId:this.journal.actionId,events:this.events}));}catch{this.onWarning('对局记录暂存空间不足，请保持页面打开并恢复服务连接。');}}
 async flush(){
  if(this.sending)return this.sending;
  this.sending=(async()=>{while(this.events.length){const batch=this.events.slice(0,2),last=batch.at(-1).seq,controller=new AbortController(),timer=setTimeout(()=>controller.abort(),15000);let result;try{result=await this.request('recordings/practice',{id:this.id,events:batch},controller.signal);}finally{clearTimeout(timer);}if(result.id!==this.id||result.lastSeq<last)throw Error('对局记录同步未确认，请重试。');this.events.splice(0,batch.length);this.persist();}})();
  try{await this.sending;}finally{this.sending=null;}
 }
 async tryFlush(){try{await this.flush();return true;}catch{this.onWarning('对局记录已暂存在本浏览器，恢复连接后将重试；同步成功前不能开始下一步操作。');return false;}}
 resume(){if(this.journal.actionId)this.journal.result('interrupted','页面恢复，未完成的操作已恢复到上次存档');this.journal.capture('resume',{source:'rule'});}
}
