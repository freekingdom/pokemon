import {CARDS,DECKS} from '../dist/data.js';
import {validateDeck,deckNameKey,deckNameError,uniqueDeckName} from '../dist/decks.js';
import {AuthError} from './users.mjs';
const check=(ok,message,status=400)=>{if(!ok)throw new AuthError(message,status);};
function cleanDeck(deck,shared=false){
 check(deck&&typeof deck==='object'&&!Array.isArray(deck)&&typeof deck.id==='string'&&/^[a-zA-Z0-9_-]{1,100}$/.test(deck.id),'卡组编号无效。');
 check(typeof deck.name==='string'&&deck.name.trim()&&deck.name.length<=40,'卡组名称须为1至40个字符。');
 check(deck.list&&typeof deck.list==='object'&&!Array.isArray(deck.list)&&Object.keys(deck.list).length<=Object.keys(CARDS).length,'卡表格式无效。');
 for(const [key,n]of Object.entries(deck.list))check(Object.hasOwn(CARDS,key)&&Number.isInteger(n)&&n>=1&&n<=60,'存在未收录的卡牌或无效数量。');
 const clean={id:deck.id,name:deck.name.trim(),subtitle:typeof deck.subtitle==='string'?deck.subtitle.slice(0,80):'',color:['fire','dragon'].includes(deck.color)?deck.color:'grass',list:structuredClone(deck.list)};
 if(shared){const result=validateDeck(clean);check(result.valid,'预组卡须通过组卡检查：'+result.errors.join(' '));}return clean;
}
function cleanCollection(value){
 check(value?.version===1&&Array.isArray(value.decks)&&value.decks.length<=200,'我的卡组最多200副。');
 const decks=value.decks.map(d=>cleanDeck(d)),ids=new Set(decks.map(d=>d.id));check(ids.size===decks.length,'卡组编号不能重复。');
 check(Array.isArray(value.selected)&&value.selected.length===2&&value.selected.every(id=>decks.length?typeof id==='string'&&ids.has(id):id===null),'请为练习双方选择已有卡组。');
 return {version:1,decks,selected:[...value.selected]};
}
function seed(presets){const decks=structuredClone(presets.decks);return {version:1,revision:1,decks,selected:[decks[0].id,(decks[1]||decks[0]).id]};}
export class Collections{
 constructor(users){this.users=users;this.ready=this.initialize();}
 async initialize(){
  const db=await this.users.read();
  for(const u of db.users)if(u.collection!==undefined){cleanCollection(u.collection);check(Number.isSafeInteger(u.collection.revision)&&u.collection.revision>0,'个人卡组版本无效，原文件未修改。',500);}

  if(db.presetLibrary===undefined)await this.users.mutate(next=>{next.presetLibrary??={version:1,revision:1,decks:DECKS.map(d=>cleanDeck(d,true))};});
  const data=await this.users.read(),presets=data.presetLibrary;
  check(presets?.version===1&&Number.isSafeInteger(presets.revision)&&presets.revision>0&&Array.isArray(presets.decks)&&presets.decks.length>0&&presets.decks.length<=100,'预组卡文件内容无效，原文件未修改。',500);
  const ids=new Set();for(const d of presets.decks){cleanDeck(d,true);check(!ids.has(d.id),'预组卡编号重复，原文件未修改。',500);ids.add(d.id);}
  // This requested new bundle is appended once. Never restore a subsequently deleted personal copy.
  if(!data.contentUpdates?.includes('raging-bolt-20261209'))await this.users.mutate(next=>{
   if(next.contentUpdates?.includes('raging-bolt-20261209'))return;
   const deck=cleanDeck(DECKS.find(d=>d.id==='preset-raging-bolt'),true),p=next.presetLibrary;
   if(!p.decks.some(d=>d.id===deck.id)&&p.decks.length<100){p.decks.push(structuredClone(deck));p.revision++;}
   for(const u of next.users){const c=u.collection;if(c&&!c.decks.some(d=>d.id===deck.id)&&c.decks.length<200){const copy={...structuredClone(deck),name:uniqueDeckName(c.decks,deck.name)};c.decks.push(copy);if(c.decks.length===1)c.selected=[copy.id,copy.id];c.revision++;}}
   next.contentUpdates=[...(next.contentUpdates||[]),'raging-bolt-20261209'];
  });
  // Publish this bundle to the shared library; existing personal decks remain independent.
  if(!(await this.users.read()).contentUpdates?.includes('eevee-box-20261210'))await this.users.mutate(next=>{
   if(next.contentUpdates?.includes('eevee-box-20261210'))return;
   const deck=cleanDeck(DECKS.find(d=>d.id==='preset-eevee-box'),true),p=next.presetLibrary;
   if(!p.decks.some(d=>d.id===deck.id)&&p.decks.length<100){p.decks.push(structuredClone(deck));p.revision++;}
   next.contentUpdates=[...(next.contentUpdates||[]),'eevee-box-20261210'];
  });
 }
 async presets(){await this.ready;return structuredClone((await this.users.read()).presetLibrary);}
 async personal(id){
  await this.ready;let db=await this.users.read(),u=db.users.find(u=>u.id===id);check(u,'账号不存在。',401);
  if(u.collection===undefined)await this.users.mutate(next=>{const own=next.users.find(u=>u.id===id);own.collection??=seed(next.presetLibrary);});
  db=await this.users.read();return structuredClone(db.users.find(u=>u.id===id).collection);
 }
 async savePersonal(id,value){
  const clean=cleanCollection(value);await this.personal(id);
  return this.users.mutate(db=>{
   const u=db.users.find(u=>u.id===id);check(value.revision===u.collection.revision,'卡组已在其他页面更新，请刷新卡组后重试。',409);
   // Existing duplicate names remain editable; only new or renamed decks must be unique.
   for(const d of clean.decks){const before=u.collection.decks.find(old=>old.id===d.id);if(!before||deckNameKey(before.name)!==deckNameKey(d.name)){const error=deckNameError(clean.decks,d.name,d.id);check(!error,error);}}
   u.collection={...clean,revision:u.collection.revision+1};return structuredClone(u.collection);
  });
 }
 async battleDeck(id,deckId){
  check(typeof deckId==='string'&&deckId.length>0,'请选择「我的卡组」中的卡组。');
  const own=await this.personal(id),deck=own.decks.find(d=>d.id===deckId);
  check(deck,'这副卡组不在你的「我的卡组」中，请先加入个人卡组后再对战。');
  const result=validateDeck(deck);check(result.valid,'个人卡组尚未通过检查：'+result.errors.join(' '));
  return deck;
 }
 async savePreset(token,deck,revision){
  await this.users.admin(token);await this.ready;const clean=cleanDeck(deck,true);
  return this.users.mutate(db=>{const p=db.presetLibrary;check(revision===p.revision,'预组卡已更新，请重新打开预组卡列表后重试。',409);const index=p.decks.findIndex(d=>d.id===clean.id);check(index>=0||p.decks.length<100,'预组卡最多100副。');if(index>=0)p.decks[index]=clean;else p.decks.push(clean);p.revision++;return structuredClone(p);});
 }
}
