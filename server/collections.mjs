import {mkdir,readFile} from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {isDeepStrictEqual} from 'node:util';
import {JsonFile,writeAtomic,jsonBytes} from './json-file.mjs';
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
const publicCollection=c=>({version:c.version,revision:c.revision,decks:structuredClone(c.decks),selected:[...c.selected]});
const publicPresets=p=>({version:p.version,revision:p.revision,decks:structuredClone(p.decks)});
function validatePersonal(value,id){cleanCollection(value);check(value.ownerId===id&&Number.isSafeInteger(value.revision)&&value.revision>0,'个人卡组文件归属或版本无效。',500);}
function validatePresets(p){
 check(p?.version===1&&Number.isSafeInteger(p.revision)&&p.revision>0&&Array.isArray(p.decks)&&p.decks.length>0&&p.decks.length<=100,'预组卡文件内容无效，原文件未修改。',500);
 const ids=new Set();for(const d of p.decks){cleanDeck(d,true);check(!ids.has(d.id),'预组卡编号重复。',500);ids.add(d.id);}
 check(Array.isArray(p.contentUpdates)&&p.contentUpdates.every(v=>typeof v==='string'),'预组卡更新记录无效。',500);
}
const updates=['raging-bolt-20261209','eevee-box-20261210'];
export class Collections{
 constructor(users){this.users=users;this.directory=path.dirname(users.file);this.presetsFile=path.join(this.directory,'presets.json');this.deckDirectory=path.join(this.directory,'decks');this.personalFiles=new Map();this.ready=this.initialize();this.ready.catch(()=>{});}
 personalPath(id){check(typeof id==='string'&&/^[a-zA-Z0-9_-]{1,100}$/.test(id),'用户编号无效。',500);return path.join(this.deckDirectory,id+'.json');}
 async initialize(){
  let db=await this.users.read();for(const u of db.users)this.personalPath(u.id);
  if(db.deckStorage===undefined)await this.migrate();
  db=await this.users.read();check(db.deckStorage?.version===1&&!Object.hasOwn(db,'presetLibrary')&&!Object.hasOwn(db,'contentUpdates')&&db.users.every(u=>!Object.hasOwn(u,'collection')&&(u.hasDeckFile===undefined||typeof u.hasDeckFile==='boolean')),'检测到新旧混合或无效卡组存档，请检查备份，原文件未修改。',500);
  this.presetStore=new JsonFile(this.presetsFile,validatePresets);await this.presetStore.ready;
  for(const u of db.users)if(u.hasDeckFile){const store=new JsonFile(this.personalPath(u.id),v=>validatePersonal(v,u.id));await store.ready;this.personalFiles.set(u.id,Promise.resolve(store));}
  await this.applyUpdates(db);
 }
 async migrate(){
  // Publish all card files first, then atomically switch the account file to the new layout.
  // Interrupted copies can be retried; a conflicting target is never overwritten.
  await this.users.mutate(async db=>{
   if(db.deckStorage!==undefined)return;
   const raw=await readFile(this.users.file,'utf8');check(isDeepStrictEqual(JSON.parse(raw),db),'用户文件已被其他进程修改，请停止其他服务后重试。',500);
   const hasPresets=db.presetLibrary!==undefined;check(!hasPresets||db.presetLibrary&&typeof db.presetLibrary==='object'&&!Array.isArray(db.presetLibrary),'旧预组卡内容无效，原文件未修改。',500);
   const presets={...(hasPresets?db.presetLibrary:{version:1,revision:1,decks:DECKS.map(d=>cleanDeck(d,true))}),contentUpdates:structuredClone(db.contentUpdates===undefined?(hasPresets?[]:updates):db.contentUpdates)};validatePresets(presets);
   const plans=[{file:this.presetsFile,value:presets}];
   for(const u of db.users){this.personalPath(u.id);if(u.collection!==undefined){const value={...structuredClone(u.collection),ownerId:u.id};validatePersonal(value,u.id);plans.push({file:this.personalPath(u.id),value});}}
   // Validate every old record and partial target before writing anything.
   for(const plan of plans){try{const existing=JSON.parse(await readFile(plan.file,'utf8'));check(isDeepStrictEqual(existing,plan.value),'迁移目标与旧存档不一致，原文件未修改，请检查备份。',500);plan.exists=true;}catch(e){if(e.code!=='ENOENT')throw e;}}
   const backupDir=path.join(this.directory,'backups'),backup=path.join(backupDir,'users.before-deck-split.'+createHash('sha256').update(raw).digest('hex').slice(0,12)+'.json');
   await mkdir(backupDir,{recursive:true,mode:0o700});try{check(await readFile(backup,'utf8')===raw,'迁移备份内容不匹配，原文件未修改。',500);}catch(e){if(e.code!=='ENOENT')throw e;await writeAtomic(backup,raw);}
   for(const plan of plans)if(!plan.exists){await mkdir(path.dirname(plan.file),{recursive:true,mode:0o700});await writeAtomic(plan.file,jsonBytes(plan.value));}
   for(const u of db.users){if(u.collection!==undefined)u.hasDeckFile=true;delete u.collection;}
   delete db.presetLibrary;delete db.contentUpdates;db.deckStorage={version:1,backup:path.relative(this.directory,backup)};
  });
 }
 async applyUpdates(db){
  let shared=await this.presetStore.read();
  if(!shared.contentUpdates.includes(updates[0])){
   const deck=cleanDeck(DECKS.find(d=>d.id==='preset-raging-bolt'),true);
   for(const u of db.users)if(u.hasDeckFile){const store=await this.personalFiles.get(u.id),c=await store.read();if(!c.decks.some(d=>d.id===deck.id)&&c.decks.length<200)await store.mutate(next=>{const copy={...structuredClone(deck),name:uniqueDeckName(next.decks,deck.name)};next.decks.push(copy);if(next.decks.length===1)next.selected=[copy.id,copy.id];next.revision++;});}
   await this.presetStore.mutate(p=>{if(!p.decks.some(d=>d.id===deck.id)&&p.decks.length<100){p.decks.push(structuredClone(deck));p.revision++;}p.contentUpdates.push(updates[0]);});
  }
  shared=await this.presetStore.read();if(!shared.contentUpdates.includes(updates[1]))await this.presetStore.mutate(p=>{const deck=cleanDeck(DECKS.find(d=>d.id==='preset-eevee-box'),true);if(!p.decks.some(d=>d.id===deck.id)&&p.decks.length<100){p.decks.push(deck);p.revision++;}p.contentUpdates.push(updates[1]);});
 }
 async presets(){await this.ready;return publicPresets(await this.presetStore.read());}
 async personalStore(id){
  await this.ready;const u=(await this.users.read()).users.find(u=>u.id===id);check(u,'账号不存在。',401);
  if(!this.personalFiles.has(id)){
   const pending=(async()=>{const store=new JsonFile(this.personalPath(id),v=>validatePersonal(v,id),u.hasDeckFile?undefined:async()=>({...seed(await this.presets()),ownerId:id}));await store.ready;
    if(!u.hasDeckFile)await this.users.mutate(db=>{const own=db.users.find(u=>u.id===id);check(own,'账号不存在。',401);own.hasDeckFile=true;});return store;})();
   this.personalFiles.set(id,pending);pending.catch(()=>{if(this.personalFiles.get(id)===pending)this.personalFiles.delete(id);});
  }
  return this.personalFiles.get(id);
 }
 async personal(id){return publicCollection(await (await this.personalStore(id)).read());}
 async savePersonal(id,value){
  const clean=cleanCollection(value),store=await this.personalStore(id);
  return store.mutate(next=>{
   check(value.revision===next.revision,'卡组已在其他页面更新，请刷新卡组后重试。',409);
   for(const d of clean.decks){const before=next.decks.find(old=>old.id===d.id);if(!before||deckNameKey(before.name)!==deckNameKey(d.name)){const error=deckNameError(clean.decks,d.name,d.id);check(!error,error);}}
   Object.assign(next,clean,{revision:next.revision+1});return publicCollection(next);
  });
 }
 async battleDeck(id,deckId){
  check(typeof deckId==='string'&&deckId.length>0,'请选择「我的卡组」中的卡组。');
  const own=await this.personal(id),deck=own.decks.find(d=>d.id===deckId);
  check(deck,'这副卡组不在你的「我的卡组」中，请先加入个人卡组后再对战。');
  const result=validateDeck(deck);check(result.valid,'个人卡组尚未通过检查：'+result.errors.join(' '));return deck;
 }
 async savePreset(token,deck,revision){
  await this.users.admin(token);await this.ready;const clean=cleanDeck(deck,true);
  return this.presetStore.mutate(p=>{check(revision===p.revision,'预组卡已更新，请重新打开预组卡列表后重试。',409);const index=p.decks.findIndex(d=>d.id===clean.id);check(index>=0||p.decks.length<100,'预组卡最多100副。');if(index>=0)p.decks[index]=clean;else p.decks.push(clean);p.revision++;return publicPresets(p);});
 }
}
