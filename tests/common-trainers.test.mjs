import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Game,ActionCancelled,RuleError,def,inPlay} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {validateDeck} from '../dist/decks.js';
import {Rooms} from '../server/rooms.mjs';
let uid=0;
const card=key=>({key,id:`common-trainer-${uid++}`});
const first=spec=>spec.options.slice(0,spec.min).map(o=>o.id);
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0);Object.assign(g.s,{phase:'play',turn:5,current:0});
 for(const p of g.s.players){p.active=g.makeMon(card('charmander'));p.active.born=1;p.bench=[g.makeMon(card('pidgey')),g.makeMon(card('joltik'))];p.hand=[];p.discard=[];p.deck=Array.from({length:12},(_,i)=>card(i%2?'fire':'grass'));p.prizes=Array.from({length:6},()=>card('dark'));p.turns=3;p.flags={};}
 return g;
}
const allCards=g=>g.s.players.flatMap(p=>[...p.deck,...p.hand,...p.prizes,...p.discard,...inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])])]);

test('three new Trainers retain exact Simplified Chinese prints, local images and unchanged preset lists',()=>{
 const source=JSON.parse(readFileSync(new URL('../dist/card-source.json',import.meta.url),'utf8'));
 for(const [key,name,kind,set,index]of [['switch','宝可梦交替','item','CSVM1aC','017'],['energyRetrieval','能量回收','item','CSVM2cC','010'],['research','博士的研究','supporter','CSVM1aC','026']]){
  const c=CARDS[key];assert.equal(c.name,name);assert.equal(c.kind,kind);assert.equal(c.set,set);assert.equal(c.cardIndex,index);assert.equal(c.text,source.cards[key].data.description);assert.equal(c.sourceUrl,`https://tcg.mik.moe/card/${set}/${index}`);
  const png=readFileSync(new URL('../dist/'+c.image,import.meta.url));assert.equal(png.subarray(0,8).toString('hex'),'89504e470d0a1a0a');assert.equal(png.readUInt32BE(16),300);assert.equal(png.readUInt32BE(20),419);
 }
 assert.equal(DECKS.length,10);assert.ok(DECKS.every(d=>validateDeck(d).valid));
});
test('Switch swaps the selected own bench Pokemon, clears effects and keeps damage, attachments and turn allowances',async()=>{
 const g=battle(),p=g.p(),old=p.active,target=p.bench[1],c=card('switch');p.hand=[c];old.energies=[card('fire'),card('fire')];old.tool=card('balloon');old.damage=20;old.used=5;old.status='confused';old.attackBlockedTurn=5;old.attackBlockedReason='血月';old.retreatBlockedTurn=5;target.energies=[card('lightning')];target.damage=10;const cards=allCards(g).map(c=>c.id).sort(),opponent=structuredClone(g.opp());
 await g.act({type:'play',id:c.id},async s=>{assert.deepEqual(s.options.map(o=>o.id),p.bench.map(m=>m.id));assert.ok(s.options.every(o=>o.field.owner===0&&o.field.zone==='bench'));return [target.id];});
 assert.equal(p.active,target);assert.ok(p.bench.includes(old));assert.deepEqual(old.energies.map(c=>c.key),['fire','fire']);assert.equal(old.tool.key,'balloon');assert.equal(old.damage,20);assert.equal(old.used,5);assert.equal(old.status,null);assert.equal(old.attackBlockedTurn,undefined);assert.equal(old.retreatBlockedTurn,undefined);assert.equal(target.energies[0].key,'lightning');assert.equal(target.damage,10);assert.equal(p.flags.retreated,undefined);assert.equal(p.flags.energy,undefined);assert.equal(g.s.current,0);assert.deepEqual(g.opp(),opponent);assert.deepEqual(allCards(g).map(c=>c.id).sort(),cards);assert.ok(p.discard.some(x=>x.id===c.id));
});
test('Switch works after retreat, while asleep or paralyzed, and under retreat prevention; no bench blocks use',async()=>{
 for(const status of ['asleep','paralyzed']){const g=battle(),p=g.p(),c=card('switch');p.hand=[c];p.flags.retreated=true;p.active.status=status;p.active.retreatBlockedTurn=5;assert.throws(()=>g.check({type:'retreat'}));await g.act({type:'play',id:c.id},first);assert.equal(p.flags.retreated,true);assert.equal(g.s.current,0);}
 const g=battle(),c=card('switch');g.p().hand=[c];g.p().bench=[];const before=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},first),/备战区/);assert.deepEqual(g.s,before);
});
test('cancelling Switch or Energy Retrieval restores the entire action before any effect is resolved',async()=>{
 for(const key of ['switch','energyRetrieval']){const g=battle(),c=card(key);g.p().hand=[c];g.p().discard=[card('fire')];const before=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async spec=>{assert.equal(spec.canCancel,true);return null;}),ActionCancelled);assert.deepEqual(g.s,before);assert.equal(g.busy,false);}
});
test('Energy Retrieval offers only own discarded basic Energy, reveals chosen copies and allows one or two',async()=>{
 for(const amount of [1,2]){const g=battle(),p=g.p(),c=card('energyRetrieval');p.hand=[c];const basics=[card('fire'),card('fire'),card('water')];p.discard=[...basics,card('jet'),card('mist'),card('charmander')];p.active.energies=[card('fire')];g.opp().discard=[card('fire')];p.deck=[];const count=allCards(g).length;
  await g.act({type:'play',id:c.id},async s=>{assert.equal(s.min,1);assert.equal(s.max,2);assert.deepEqual(s.options.map(o=>o.id),basics.map(c=>c.id));return basics.slice(0,amount).map(c=>c.id);});assert.deepEqual(p.hand.map(c=>c.id),basics.slice(0,amount).map(c=>c.id));assert.equal(p.discard.filter(c=>def(c).basic).length,3-amount);assert.ok(g.s.logs.some(l=>l.text.includes('展示并加入手牌')&&l.text.includes('基本火能量')));assert.equal(p.flags.supporter,undefined);assert.equal(p.flags.energy,undefined);assert.equal(allCards(g).length,count);
 }
});
test('Energy Retrieval cannot be played with no basic target or select zero, special, attached, opposing or duplicate cards',async()=>{
 for(const keys of [[],['jet','mist'],['charmander']]){const g=battle(),c=card('energyRetrieval');g.p().hand=[c];g.p().discard=keys.map(card);const before=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},first),/弃牌区没有基本能量/);assert.deepEqual(g.s,before);}
 const g=battle(),p=g.p(),c=card('energyRetrieval'),basic=card('fire'),special=card('jet'),attached=card('water'),theirs=card('grass');p.hand=[c];p.discard=[basic,special];p.active.energies=[attached];g.opp().discard=[theirs];const before=structuredClone(g.s);
 for(const ids of [[],[special.id],[attached.id],[theirs.id],[basic.id,basic.id]]){await assert.rejects(g.act({type:'play',id:c.id},async()=>ids),RuleError);assert.deepEqual(g.s,before);}
});
test('both new Items respect Sticky Powder and Sea Curse, while Research remains a Supporter',async()=>{
 for(const key of ['switch','energyRetrieval'])for(const lock of ['powder','sea']){const g=battle(),c=card(key);g.p().hand=[c];g.p().discard=[card('fire')];if(lock==='powder')g.p().itemLockTurn=5;else g.opp().active=g.makeMon(card('jellicent'));assert.throws(()=>g.check({type:'play',id:c.id}),/物品|海之咒术/);}
 const g=battle(),c=card('research');g.p().hand=[c];g.p().itemLockTurn=5;g.opp().active=g.makeMon(card('jellicent'));await g.act({type:'play',id:c.id},()=>assert.fail('Research needs no choice'));assert.equal(g.p().hand.length,7);
});
test('Research discards all remaining hand cards, then draws exactly seven in deck order without shuffling or leaking draws',async()=>{
 const g=battle(),p=g.p(),c=card('research');p.hand=[card('fire'),c,card('boss'),card('jet')];p.deck=['grass','water','metal','psychic','dark','lightning','fighting','gholdengo'].map(card);const ids=p.deck.slice(0,7).map(c=>c.id),all=allCards(g).map(c=>c.id).sort(),other=structuredClone(g.opp());g.rng=()=>assert.fail('Research never shuffles');
 await g.act({type:'play',id:c.id},()=>assert.fail('Research has no selection'));assert.deepEqual(p.hand.map(c=>c.id),ids);assert.deepEqual(p.discard.map(c=>c.key),['research','fire','boss','jet']);assert.deepEqual(p.deck.map(c=>c.key),['gholdengo']);assert.equal(p.flags.supporter,true);assert.equal(g.s.current,0);assert.equal(g.s.turn,5);assert.ok(!g.s.logs.some(l=>l.text.includes('基本钢能量')));assert.deepEqual(g.opp(),other);assert.deepEqual(allCards(g).map(c=>c.id).sort(),all);
});
test('Research works as the last hand card, draws all remaining cards from a short deck and does not immediately lose',async()=>{
 for(const n of [1,3,7]){const g=battle(),p=g.p(),c=card('research');p.hand=[c];p.deck=Array.from({length:n},()=>card('fire'));await g.act({type:'play',id:c.id},first);assert.equal(p.hand.length,n);assert.equal(p.deck.length,0);assert.equal(g.s.phase,'play');assert.equal(p.flags.supporter,true);}
 const g=battle(),p=g.p(),c=card('research');p.hand=[c,card('fire')];p.deck=[];await g.act({type:'play',id:c.id},first);assert.equal(p.hand.length,0);assert.deepEqual(p.discard.map(c=>c.key),['research','fire']);assert.equal(g.s.phase,'play');
 const h=battle(),only=card('research');h.p().hand=[only];h.p().deck=[];assert.throws(()=>h.check({type:'play',id:only.id}),/没有可弃/);
});
test('Research respects first-player first-turn restriction and the shared once-per-turn Supporter limit',async()=>{
 const g=battle(),p=g.p(),c=card('research');p.hand=[c];p.turns=1;assert.throws(()=>g.check({type:'play',id:c.id}),/先攻/);g.s.first=1;await g.act({type:'play',id:c.id},first);assert.equal(p.flags.supporter,true);
 for(const key of ['research','boss']){const next=card(key);p.hand.push(next);assert.throws(()=>g.check({type:'play',id:next.id}),/最多使用1张支援者/);}
 const h=battle(),r=card('research');h.p().hand=[r];h.p().flags.supporter=true;assert.throws(()=>h.check({type:'play',id:r.id}),/最多使用1张支援者/);
});
test('rooms keep new Trainer choices private, reject opposing answers and synchronize results with hidden hand draws',async()=>{
 const rooms=new Rooms(),host=rooms.create();rooms.join(host.code);const room=rooms.get(host.code);room.game=battle();room.phase='battle';const g=room.game,p=g.p();
 for(const key of ['switch','energyRetrieval']){const c=card(key);p.hand=[c];p.discard.push(card('fire'));rooms.action(room,0,{type:'play',id:c.id},room.revision);const mine=rooms.view(room,0),other=rooms.view(room,1);assert.ok(mine.choice);assert.equal(other.choice,null);assert.throws(()=>rooms.answer(room,1,mine.choice.id,[mine.choice.options[0].id]),/自己/);rooms.answer(room,0,mine.choice.id,[mine.choice.options[0].id]);await room.task;assert.equal(room.busy,false);assert.ok(rooms.view(room,1).state.players[0].hand.every(c=>c.hidden&&!c.key));}
 const c=card('research');p.hand=[c,card('water')];rooms.action(room,0,{type:'play',id:c.id},room.revision);await room.task;const mine=rooms.view(room,0),other=rooms.view(room,1);assert.equal(mine.state.players[0].hand.length,7);assert.ok(mine.state.players[0].hand.every(c=>c.key));assert.equal(other.state.players[0].hand.length,7);assert.ok(other.state.players[0].hand.every(c=>c.hidden&&!c.key&&!c.id));assert.equal(other.state.players[0].flags.supporter,true);assert.equal(mine.choice,null);assert.equal(room.busy,false);
});
