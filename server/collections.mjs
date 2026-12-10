import {cleanDeck,cleanCollection,seed,publicCollection,publicPresets,check} from './deck-model.mjs';
import {deckNameKey,deckNameError} from '../dist/decks.js';
import {validateDeck} from '../dist/decks.js';

export class Collections{
 constructor(users){this.users=users;this.storage=users.storage;this.ready=users.ready;}
 async presets(){await this.ready;return this.storage.transaction(()=>publicPresets(this.storage.readPresets()),false);}
 async personal(id){
  await this.ready;const existing=this.storage.transaction(()=>this.storage.readCollection(id),false);if(existing)return publicCollection(existing);
  return this.storage.transaction(()=>{check(this.storage.userById(id),'账号不存在。',401);const c=this.storage.readCollection(id)??seed(this.storage.readPresets());this.storage.writeCollection(id,c);return publicCollection(c);});
 }
 async savePersonal(id,value){
  const clean=cleanCollection(value);await this.ready;
  return this.storage.transaction(()=>{check(this.storage.userById(id),'账号不存在。',401);const current=this.storage.readCollection(id);check(current&&value.revision===current.revision,'卡组已在其他页面更新，请刷新卡组后重试。',409);
   for(const d of clean.decks){const before=current.decks.find(old=>old.id===d.id);if(!before||deckNameKey(before.name)!==deckNameKey(d.name)){const error=deckNameError(clean.decks,d.name,d.id);check(!error,error);}}
   const next={...clean,revision:current.revision+1};this.storage.writeCollection(id,next);return publicCollection(next);
  });
 }
 async battleDeck(id,deckId){
  check(typeof deckId==='string'&&deckId.length>0,'请选择「我的卡组」中的卡组。');const own=await this.personal(id),deck=own.decks.find(d=>d.id===deckId);check(deck,'这副卡组不在你的「我的卡组」中，请先加入个人卡组后再对战。');const result=validateDeck(deck);check(result.valid,'个人卡组尚未通过检查：'+result.errors.join(' '));return deck;
 }
 async savePreset(token,deck,revision){
  await this.users.admin(token);await this.ready;const clean=cleanDeck(deck,true);
  return this.storage.transaction(()=>{const p=this.storage.readPresets();check(revision===p.revision,'预组卡已更新，请重新打开预组卡列表后重试。',409);const index=p.decks.findIndex(d=>d.id===clean.id);check(index>=0||p.decks.length<100,'预组卡最多100副。');if(index>=0)p.decks[index]=clean;else p.decks.push(clean);p.revision++;this.storage.writePresets(p);return publicPresets(p);});
 }
}
