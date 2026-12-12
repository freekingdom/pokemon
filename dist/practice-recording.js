import {BattleJournal,newBattleId} from './battle-records.js';

// Browser-supplied practice is archived separately from authoritative room games.
export class PracticeRecording{
 constructor(game,{id=newBattleId(),storage,key,request,onWarning=()=>{},onRecovered=()=>{}}){
  this.game=game;this.id=id;this.storage=storage;this.key=key;this.request=request;this.onWarning=onWarning;this.onRecovered=onRecovered;this.events=[];
  let previous;try{previous=JSON.parse(storage.getItem(key));}catch{}
  if(previous?.recoveredFrom===id&&typeof previous.id==='string')this.id=id=previous.id;
  this.recoveredFrom=previous?.id===id?previous.recoveredFrom:undefined;
  if(previous?.id===id&&Array.isArray(previous.events))this.events=previous.events;this.recovery=previous?.id===id?previous.recovery:null;
  this.journal=new BattleJournal(game,{id,seq:previous?.id===id?previous.seq:0,onEvent:e=>{this.events.push(e);this.persist();}});
  if(previous?.id===id)this.journal.actionId=previous.actionId||null;
 }
 persist(){try{this.storage.setItem(this.key,JSON.stringify({id:this.id,seq:this.journal.seq,actionId:this.journal.actionId,events:this.events,recovery:this.recovery,recoveredFrom:this.recoveredFrom}));}catch{this.onWarning('对局记录暂存空间不足，请保持页面打开并恢复服务连接。');}}
 async recover(error){
  if(this.game.busy)throw error||Error('当前效果尚未结算，完成后再恢复记录。');
  if(!this.recovery){
   const id=newBattleId(),snapshot=new BattleJournal(this.game,{id,trackRandom:false});
   this.recovery={previousId:this.id,id,expectedSeq:error.expectedSeq,event:snapshot.initial(true,{recoveredFrom:this.id,reason:'recording_sequence_gap'})};
   // Keep the unsent suffix locally; missing history is never fabricated as training data.
   try{this.storage.setItem(this.key+':recovery:'+this.id,JSON.stringify({id:this.id,seq:this.journal.seq,events:this.events}));this.storage.setItem(this.key,JSON.stringify({id:this.id,seq:this.journal.seq,actionId:this.journal.actionId,events:this.events,recovery:this.recovery}));}catch(e){this.recovery=null;throw Error('恢复记录前无法保留本地暂存，请先释放浏览器存储空间。');}
  }
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),15000);let result;try{result=await this.request('recordings/practice/recover',this.recovery,controller.signal);}finally{clearTimeout(timer);}
  if(result.deleted&&result.id===this.id){this.events=[];this.recovery=null;this.persist();this.onWarning('本局记录已被管理员删除，后续不再保存记录。');return;}
  if(result.id!==this.recovery.id||result.lastSeq<1)throw Error('练习恢复点尚未确认，请重试。');
  this.recoveredFrom=this.id;this.id=this.recovery.id;Object.assign(this.journal,{id:this.id,seq:1,actionId:null,choiceSpec:null,choiceSeq:null,pending:[],random:[],logOffset:this.game.s.logs.length});this.events=[];this.recovery=null;this.persist();this.onRecovered();
  this.onWarning('缺失的历史无法补回，旧记录已保留；本局已从当前局面续记，并标为初始记录不完整。');
 }
 async flush(){
  if(this.sending)return this.sending;
  this.sending=(async()=>{if(this.recovery)await this.recover();while(this.events.length){const batch=this.events.slice(0,2);if(batch.length===2&&batch[1].seq!==batch[0].seq+1)batch.pop();const last=batch.at(-1).seq,controller=new AbortController(),timer=setTimeout(()=>controller.abort(),15000);let result;try{result=await this.request('recordings/practice',{id:this.id,events:batch},controller.signal);}catch(e){if(e.code==='RECORDING_SEQUENCE_GAP'&&!this.game.busy){await this.recover(e);continue;}throw e;}finally{clearTimeout(timer);}if(result.id!==this.id||result.lastSeq<last)throw Error('对局记录同步未确认，请重试。');this.events.splice(0,batch.length);this.persist();}})();
  try{await this.sending;}finally{this.sending=null;}
 }
 async begin(seat,action){await this.flush();this.journal.begin(seat,action);await this.flush();if(!this.journal.actionId){this.journal.begin(seat,action);await this.flush();}if(!this.journal.actionId)throw Error('操作记录尚未就绪，请重试。');}
 async tryFlush(){try{await this.flush();return true;}catch{this.onWarning('对局记录已暂存在本浏览器，恢复连接后将重试；同步成功前不能开始下一步操作。');return false;}}
 resume(){if(this.journal.actionId)this.journal.result('interrupted','页面恢复，未完成的操作已恢复到上次存档');this.journal.capture('resume',{source:'rule'});}
}
