import {CARDS,DECKS} from './data.js';
export const COLLECTION_KEY='pokemon-duel-collection-v1';
export const CATEGORIES=['pokemon','supporter','item','tool','stadium','energy'];
const own=(obj,key)=>Object.hasOwn(obj,key);
export const deckNameKey=name=>name.trim().normalize('NFKC').toLowerCase();
export function deckNameError(decks,name,id=null){
 if(!name.trim())return '请先填写卡组名称。';
 if(decks.some(d=>d.id!==id&&deckNameKey(d.name)===deckNameKey(name)))return '已有同名卡组，请换一个名称。';
 return '';
}
export function uniqueDeckName(decks,name){
 const base=name.trim().slice(0,40)||'未命名卡组';let candidate=base;
 for(let n=2;deckNameError(decks,candidate);n++){const suffix=` (${n})`;candidate=base.slice(0,40-suffix.length)+suffix;}
 return candidate;
}
export function removePersonalDeck(collection,id){
 const next=structuredClone(collection);next.decks=next.decks.filter(d=>d.id!==id);
 const fallback=(next.decks.find(d=>validateDeck(d).valid)||next.decks[0])?.id??null;
 next.selected=next.selected.map(selected=>next.decks.some(d=>d.id===selected)?selected:fallback);
 return next;
}
export function deckStats(list={}){
 const stats={total:0,pokemon:0,supporter:0,item:0,tool:0,stadium:0,energy:0,basic:0,ace:0};
 for(const [key,n] of Object.entries(list)){
  const c=own(CARDS,key)&&CARDS[key];if(!c||!Number.isInteger(n)||n<1)continue;
  stats.total+=n;stats[c.kind]+=n;if(c.kind==='pokemon'&&c.stage===0)stats.basic+=n;if(c.ace)stats.ace+=n;
 }
 stats.trainer=stats.supporter+stats.item+stats.tool+stats.stadium;return stats;
}
export function validateDeck(deck){
 const errors=[],counts=new Map(),list=deck?.list;
 if(!deck||typeof deck.name!=='string'||!deck.name.trim())errors.push('请填写卡组名称。');
 if(!list||typeof list!=='object'||Array.isArray(list))return {valid:false,errors:[...errors,'卡表格式无效。'],stats:deckStats()};
 for(const [key,n] of Object.entries(list)){
  if(!own(CARDS,key)){errors.push(`存在未收录的卡牌：${key}。`);continue;}
  if(!Number.isInteger(n)||n<1||n>60){errors.push(`${CARDS[key].name}的数量须为1至60的整数。`);continue;}
  const c=CARDS[key];if(!(c.kind==='energy'&&c.basic))counts.set(c.name,(counts.get(c.name)||0)+n);
 }
 const stats=deckStats(list);
 if(stats.total!==60)errors.push(`卡组须正好60张，当前${stats.total}张。`);
 for(const [name,n] of counts)if(n>4)errors.push(`同名卡「${name}」合计${n}张，最多4张（不同版本合并计算）。`);
 if(stats.ace>1)errors.push('整副卡组最多只能有1张ACE SPEC。');
 if(!stats.basic)errors.push('至少需要1张基础宝可梦。');
 return {valid:errors.length===0,errors,stats};
}
export function cardAddError(list,key){
 if(!own(CARDS,key))return '这张卡尚未收录。';
 if(deckStats(list).total>=60)return '卡组已满60张，请先移除卡牌。';
 const c=CARDS[key];
 if(!(c.kind==='energy'&&c.basic)&&Object.entries(list).filter(([k])=>own(CARDS,k)&&CARDS[k].name===c.name).reduce((s,[,n])=>s+n,0)>=4)return `同名卡「${c.name}」最多4张，不同版本合并计算。`;
 if(c.ace&&deckStats(list).ace>=1)return '每副卡组最多1张ACE SPEC。';
 return '';
}
export function initialCollection(){return {version:1,decks:DECKS.map((d,i)=>({...structuredClone(d),id:d.id})),selected:['preset-fire','preset-festival']};}
export function normalizeCollection(raw){
 if(raw?.version!==1||!Array.isArray(raw.decks))return initialCollection();
 const ids=new Set(),decks=[];
 for(const d of raw.decks){
  if(!d||typeof d.id!=='string'||!d.id||ids.has(d.id)||typeof d.name!=='string'||!d.list||typeof d.list!=='object'||Array.isArray(d.list))continue;
  const list=Object.fromEntries(Object.entries(d.list).filter(([k,n])=>own(CARDS,k)&&Number.isInteger(n)&&n>0&&n<=60));
  decks.push({id:d.id,name:d.name.slice(0,40),subtitle:typeof d.subtitle==='string'?d.subtitle.slice(0,80):'',color:['fire','dragon'].includes(d.color)?d.color:'grass',list});ids.add(d.id);
 }
 // Add newly shipped presets once, preserving all saved edits and selections.
 for(const d of initialCollection().decks)if(!ids.has(d.id)){decks.push(d);ids.add(d.id);}
 const selected=[0,1].map(i=>ids.has(raw.selected?.[i])?raw.selected[i]:(i?'preset-festival':'preset-fire'));
 return {version:1,decks,selected};
}
export function loadCollection(storage){try{return normalizeCollection(JSON.parse(storage.getItem(COLLECTION_KEY)));}catch{return initialCollection();}}
export function saveCollection(storage,value){storage.setItem(COLLECTION_KEY,JSON.stringify(value));}
export function selectedDecks(collection){return collection.selected.map(id=>collection.decks.find(d=>d.id===id)).filter(Boolean);}
// Legacy browser collections are unowned. Offer explicit, deduplicated import only.
export function legacyDecksForImport(raw,current){
 const fingerprint=d=>JSON.stringify([d.name,Object.entries(d.list).sort(([a],[b])=>a.localeCompare(b))]);
 const known=new Set([...DECKS,...current.decks].map(fingerprint));
 return normalizeCollection(raw).decks.filter(d=>!known.has(fingerprint(d)));
}
