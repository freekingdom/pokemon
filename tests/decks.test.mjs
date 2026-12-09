import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,inPlay} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {COLLECTION_KEY,initialCollection,loadCollection,saveCollection,normalizeCollection,validateDeck,cardAddError,selectedDecks} from '../dist/decks.js';

const valid=()=>({id:'custom',name:'虫甲圣测试卡组',list:{rellor:4,rabsca:4,grass:52}});
test('presets seed exactly once and saved edits, new decks and both selections survive reload',()=>{
 const values=new Map(),storage={getItem:k=>values.get(k)||null,setItem:(k,v)=>values.set(k,v)};
 const original=JSON.stringify(DECKS),c=loadCollection(storage);assert.equal(c.decks.length,DECKS.length);
 c.decks[1].list.applinDragon--;c.decks[1].list.rellor=1;c.decks.push(valid());c.selected=['custom','preset-festival'];
 saveCollection(storage,c);const loaded=loadCollection(storage);
 assert.deepEqual(loaded.decks.map(d=>d.list),c.decks.map(d=>d.list));assert.deepEqual(loaded.selected,c.selected);assert.equal(loaded.decks.length,DECKS.length+1);
 assert.equal(selectedDecks(loaded)[0].name,valid().name);assert.equal(JSON.stringify(DECKS),original);
 assert.ok(values.has(COLLECTION_KEY));
});
test('corrupt or unavailable browser storage falls back without damaging starting decks',()=>{
 assert.deepEqual(loadCollection({getItem:()=>'{broken'}),initialCollection());
 assert.deepEqual(loadCollection({getItem:()=>{throw Error('blocked');}}),initialCollection());
 assert.throws(()=>saveCollection({setItem:()=>{throw Error('quota');}},initialCollection()),/quota/);
 const c=normalizeCollection({version:1,decks:[{id:'x',name:'draft',list:{rellor:1,unknown:8,grass:-2,fire:1.5}}],selected:['missing','x']});
 assert.equal(c.decks.length,DECKS.length+1);assert.deepEqual(c.decks.find(d=>d.id==='x').list,{rellor:1});assert.deepEqual(c.selected,['preset-fire','x']);
});
test('deck validation counts the same name across printings, with a basic energy exception',()=>{
 const d=valid();assert.equal(validateDeck(d).valid,true);
 d.list={charmander:4,charmeleon:3,charmeleon151:2,fire:51};
 assert.ok(validateDeck(d).errors.some(x=>x.includes('火恐龙')&&x.includes('5张')));
 assert.ok(cardAddError({charmeleon:3,charmeleon151:1},'charmeleon151').includes('同名卡'));
 assert.equal(cardAddError({grass:40},'grass'),'');
});
test('playable decks require 60 cards, a Basic, a name and at most one ACE SPEC',()=>{
 for(const d of [{name:'draft',list:{rellor:1}},{name:'no basic',list:{rabsca:4,grass:56}},{name:'two ACE',list:{rellor:4,maxbelt:1,stamp:1,grass:54}},{name:'',list:valid().list},{name:'unknown',list:{rellor:4,grass:55,unknown:1}},{name:'invalid',list:{rellor:4,grass:55.5}}])assert.equal(validateDeck(d).valid,false);
 assert.ok(cardAddError(valid().list,'rellor').includes('60'));
 assert.ok(cardAddError({maxbelt:1},'stamp').includes('ACE'));
});
test('custom game uses independent 60-card snapshots; later editing cannot change an active game',()=>{
 let seed=99;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296),d=valid();
 g.newGame(1,[d,DECKS[0]]);assert.equal(g.p(0).name,d.name);assert.equal(g.p(0).deckId,'custom');assert.deepEqual(g.p(0).deckList,d.list);
 const all=p=>[...p.deck,...p.hand,...p.discard,...p.prizes,...inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])])];
 assert.equal(all(g.p(0)).length,60);assert.equal(all(g.p(1)).length,60);assert.equal(all(g.p(0)).filter(c=>c.key==='rabsca').length,4);
 d.list.rabsca=1;d.name='已编辑';assert.equal(g.p(0).deckList.rabsca,4);assert.notEqual(g.p(0).name,d.name);
 const restored=new Game(JSON.parse(JSON.stringify(g.s)));assert.equal(restored.p(0).deckList.rabsca,4);assert.equal(restored.p(0).hand.some(c=>def(c).stage===0),true);
 const snapshot=structuredClone(g.s);assert.throws(()=>g.newGame(0,[{name:'bad',list:{grass:60}},DECKS[1]]),/基础宝可梦/);assert.deepEqual(g.s,snapshot);
});

test('personal deck names reject normalized duplicates and copies always get an available short name',async()=>{
 const {deckNameError,uniqueDeckName}=await import('../dist/decks.js');
 const decks=[{id:'a',name:'我的卡组'},{id:'b',name:'我的卡组 (2)'},{id:'c',name:'Test'}];
 assert.match(deckNameError(decks,' 我的卡组 ','new'),/同名/);
 assert.match(deckNameError(decks,'ＴＥＳＴ','new'),/同名/);
 assert.equal(deckNameError(decks,'我的卡组','a'),'');
 assert.equal(uniqueDeckName(decks,'我的卡组'),'我的卡组 (3)');
 const name='长'.repeat(40),next=uniqueDeckName([{id:'a',name}],name);assert.equal(next.length,40);assert.ok(next.endsWith(' (2)'));assert.equal(deckNameError([{id:'a',name}],next),'');
});
test('deleting a selected deck prefers a playable replacement and supports removing the final deck',async()=>{
 const {removePersonalDeck}=await import('../dist/decks.js');
 const c={version:1,decks:[{...valid(),id:'old'},{id:'draft',name:'草稿',list:{}},valid()],selected:['old','custom']},before=structuredClone(c);
 const next=removePersonalDeck(c,'old');assert.deepEqual(next.selected,['custom','custom']);assert.deepEqual(c,before);
 const last=removePersonalDeck({version:1,decks:[valid()],selected:['custom','custom']},'custom');assert.deepEqual(last.decks,[]);assert.deepEqual(last.selected,[null,null]);assert.deepEqual(selectedDecks(last),[]);
 assert.deepEqual(removePersonalDeck(c,'missing'),c);
});
