import {CARDS} from '../dist/data.js';
import {validateDeck} from '../dist/decks.js';
import {AuthError} from './account-model.mjs';
export const check=(ok,message,status=400)=>{if(!ok)throw new AuthError(message,status);};
export function cleanDeck(deck,shared=false){
 check(deck&&typeof deck==='object'&&!Array.isArray(deck)&&typeof deck.id==='string'&&/^[a-zA-Z0-9_-]{1,100}$/.test(deck.id),'卡组编号无效。');
 check(typeof deck.name==='string'&&deck.name.trim()&&deck.name.length<=40,'卡组名称须为1至40个字符。');
 check(deck.list&&typeof deck.list==='object'&&!Array.isArray(deck.list)&&Object.keys(deck.list).length<=Object.keys(CARDS).length,'卡表格式无效。');
 for(const [key,n]of Object.entries(deck.list))check(Object.hasOwn(CARDS,key)&&Number.isInteger(n)&&n>=1&&n<=60,'存在未收录的卡牌或无效数量。');
 const clean={id:deck.id,name:deck.name.trim(),subtitle:typeof deck.subtitle==='string'?deck.subtitle.slice(0,80):'',color:['fire','dragon'].includes(deck.color)?deck.color:'grass',list:structuredClone(deck.list)};
 if(shared){const result=validateDeck(clean);check(result.valid,'预组卡须通过组卡检查：'+result.errors.join(' '));}return clean;
}
export function cleanCollection(value){
 check(value?.version===1&&Array.isArray(value.decks)&&value.decks.length<=200,'我的卡组最多200副。');
 const decks=value.decks.map(d=>cleanDeck(d)),ids=new Set(decks.map(d=>d.id));check(ids.size===decks.length,'卡组编号不能重复。');
 check(Array.isArray(value.selected)&&value.selected.length===2&&value.selected.every(id=>decks.length?typeof id==='string'&&ids.has(id):id===null),'请为练习双方选择已有卡组。');
 return {version:1,decks,selected:[...value.selected]};
}
export function seed(presets){const decks=structuredClone(presets.decks);return {version:1,revision:1,decks,selected:[decks[0].id,(decks[1]||decks[0]).id]};}
export const publicCollection=c=>({version:c.version,revision:c.revision,decks:structuredClone(c.decks),selected:[...c.selected]});
export const publicPresets=p=>({version:p.version,revision:p.revision,decks:structuredClone(p.decks)});
export function validatePresets(p){
 check(p?.version===1&&Number.isSafeInteger(p.revision)&&p.revision>0&&Array.isArray(p.decks)&&p.decks.length>0&&p.decks.length<=100,'预组卡文件内容无效，原文件未修改。',500);
 const ids=new Set();for(const d of p.decks){cleanDeck(d,true);check(!ids.has(d.id),'预组卡编号重复。',500);ids.add(d.id);}
 check(Array.isArray(p.contentUpdates)&&p.contentUpdates.every(v=>typeof v==='string'),'预组卡更新记录无效。',500);
}
export const updates=['raging-bolt-20261209','eevee-box-20261210'];
