import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {CARDS,DECKS} from '../dist/data.js';
import {Game,def,inPlay} from '../dist/engine.js';
import {Rooms} from '../server/rooms.mjs';

let serial=0;
const card=key=>({key,id:`colress-${serial++}`});
function battle(){
 const g=new Game(null,()=>.25);g.newGame(0);Object.assign(g.s,{phase:'play',turn:5,current:0});
 for(const p of g.s.players){p.active=g.makeMon(card('charmander'));p.bench=[];p.deck=[card('grounds'),card('fire'),card('jet'),card('charizard')];p.hand=[];p.discard=[];p.prizes=Array.from({length:6},()=>card('grass'));p.turns=3;p.flags={};}
 g.p().hand=[card('colressTenacity')];g.s.logs=[];return g;
}
const play=(g,choose)=>g.act({type:'play',id:g.p().hand.find(c=>c.key==='colressTenacity').id},choose);
const ids=g=>g.s.players.flatMap(p=>[...p.hand,...p.deck,...p.discard,...p.prizes,...inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])])]).map(c=>c.id).sort();

test('Colress retains its exact Simplified Chinese print, source text and cached local images',()=>{
 const c=CARDS.colressTenacity,r=JSON.parse(readFileSync(new URL('../dist/card-source.json',import.meta.url))).cards.colressTenacity;
 assert.equal(c.name,'阿克罗玛的执念');assert.equal(c.kind,'supporter');assert.equal(c.set,'CSV9.5C');assert.equal(c.cardIndex,'184');assert.equal(c.text,'选择自己牌库中的竞技场和能量各1张，在给对手看过之后，加入手牌。并重洗牌库。');assert.equal(c.rawText,r.data.description);
 assert.equal(c.sourceUrl,'https://tcg.mik.moe/card/CSV9.5C/184');assert.equal(r.data.cardType,'Supporter');assert.ok(c.imageWebp.endsWith('.webp'));
 const png=readFileSync(new URL('../dist/'+c.image,import.meta.url));assert.equal(png.subarray(0,8).toString('hex'),'89504e470d0a1a0a');assert.equal(png.readUInt32BE(16),300);assert.equal(png.readUInt32BE(20),419);
 assert.equal(DECKS.length,11);assert.ok(DECKS.every(d=>!Object.hasOwn(d.list,'colressTenacity')));
});

test('Colress searches one Stadium and one basic or special Energy, reveals only chosen cards and shuffles once',async()=>{
 for(const energy of ['fire','jet','luminous','reversal','neoUpper']){
  const g=battle(),p=g.p(),o=structuredClone(g.opp()),before=ids(g),stadium=p.deck[0],chosen=card(energy);p.deck[1]=chosen;
  // Preserve the inventory after replacing the fixture Energy.
  const inventory=ids(g);p.flags.energy=true;p.flags.stadium=true;g.s.stadium={card:card('jamming'),owner:1};const field=structuredClone(g.s.stadium);let choices=0,shuffles=0;const shuffle=g.shuffle.bind(g);g.shuffle=a=>{shuffles++;return shuffle(a);};
  await play(g,async spec=>{assert.equal(spec.owner,0);assert.equal(spec.min,0);assert.equal(spec.max,1);assert.equal(spec.canCancel,false);const kind=choices++===0?'stadium':'energy';assert.ok(spec.options.every(o=>def(o.card).kind===kind));return [kind==='stadium'?stadium.id:chosen.id];});
  assert.equal(choices,2);assert.equal(shuffles,1);assert.deepEqual(p.hand.map(c=>c.id),[stadium.id,chosen.id]);assert.equal(p.discard[0].key,'colressTenacity');assert.equal(p.flags.supporter,true);assert.equal(p.flags.energy,true);assert.equal(p.flags.stadium,true);assert.equal(g.s.current,0);assert.deepEqual(g.s.stadium,field);assert.deepEqual(g.opp(),o);
  // The field Stadium was added after the inventory snapshot.
  assert.deepEqual(ids(g).filter(id=>id!==field.card.id),inventory);assert.equal(before.length,inventory.length);assert.ok(g.s.logs.some(l=>l.text.includes('展示并加入手牌')&&l.text.includes('祭典会场')&&l.text.includes(CARDS[energy].name)));assert.ok(!g.s.logs.find(l=>l.text.startsWith('阿克罗玛的执念展示')).text.includes('喷火龙'));
 }
});

test('either category may be omitted, and an unsuccessful hidden search still consumes the Supporter and shuffles',async()=>{
 for(const mode of ['stadium','energy','none','no-target']){
  const g=battle(),p=g.p();if(mode==='no-target')p.deck=[card('charizard'),card('arven')];const before=ids(g);let choices=0,shuffles=0;const shuffle=g.shuffle.bind(g);g.shuffle=a=>{shuffles++;return shuffle(a);};
  await play(g,async spec=>{choices++;const wanted=mode==='stadium'?spec.title.includes('竞技场'):mode==='energy'?spec.title.includes('能量'):false;return wanted&&spec.options.length?[spec.options[0].id]:[];});
  assert.equal(shuffles,1);assert.equal(p.hand.length,['stadium','energy'].includes(mode)?1:0);assert.equal(p.flags.supporter,true);assert.equal(p.discard[0].key,'colressTenacity');assert.deepEqual(ids(g),before);assert.ok(choices<=2);
 }
});

test('first-player first-turn, used-Supporter and empty-deck restrictions reject use without changing state',()=>{
 for(const mode of ['first','used','empty']){
  const g=battle();if(mode==='first'){g.p().turns=1;g.s.first=0;}if(mode==='used')g.p().flags.supporter=true;if(mode==='empty')g.p().deck=[];const before=structuredClone(g.s);
  assert.throws(()=>g.check({type:'play',id:g.p().hand[0].id}),mode==='first'?/先攻/:mode==='used'?/支援者/:/牌库为空/);assert.deepEqual(g.s,before);
 }
});

test('Item lock and Sea Curse do not block Colress, and it consumes the shared Supporter allowance',async()=>{
 const g=battle(),p=g.p();p.itemLockTurn=5;g.opp().active=g.makeMon(card('jellicent'));await play(g,async()=>[]);p.hand.push(card('research'));assert.throws(()=>g.check({type:'play',id:p.hand.at(-1).id}),/支援者/);
});

test('selection validation rejects taking two Stadiums, the wrong card kind or a card outside the deck',async()=>{
 for(const mode of ['two','wrong','foreign']){
  const g=battle();g.p().deck.push(card('artazon'));
  const before=structuredClone(g.s);await assert.rejects(play(g,async spec=>mode==='two'?spec.options.map(o=>o.id):[mode==='wrong'?g.p().deck.find(c=>c.key==='fire').id:'foreign-card']),/选择数量或目标/);assert.deepEqual(g.s,before);
 }
});

test('two-player rooms keep both choices private and publish selected names while hands stay hidden',async()=>{
 const rooms=new Rooms(),host=rooms.create();rooms.join(host.code);const room=rooms.get(host.code);room.game=battle();room.phase='battle';const g=room.game,p=g.p(),stadium=p.deck[0],energy=p.deck.find(c=>c.key==='jet');
 rooms.action(room,0,{type:'play',id:p.hand[0].id},room.revision);
 for(const selected of [stadium,energy]){
  const own=rooms.view(room,0),opponent=rooms.view(room,1);assert.ok(own.choice);assert.equal(opponent.choice,null);assert.ok(opponent.state.players[0].deck.every(c=>c.hidden&&!c.key));assert.equal(own.choice.canCancel,false);const option=own.choice.options.find(o=>o.card.id===selected.id);assert.ok(option);
  assert.throws(()=>rooms.answer(room,1,own.choice.id,[option.id]),/自己/);assert.throws(()=>rooms.answer(room,0,own.choice.id,null),/已经开始结算/);rooms.answer(room,0,own.choice.id,[option.id]);await new Promise(resolve=>setImmediate(resolve));
 }
 await room.task;assert.equal(room.busy,false);assert.deepEqual(p.hand.map(c=>c.id),[stadium.id,energy.id]);const opponent=rooms.view(room,1);assert.ok(opponent.state.players[0].hand.every(c=>c.hidden&&!c.key&&!c.id));assert.ok(opponent.state.logs.some(l=>l.text.includes('祭典会场')&&l.text.includes('喷射能量')));
});
