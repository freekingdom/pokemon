import test from 'node:test';
import assert from 'node:assert/strict';
import {Rooms,projectState,actionKey} from '../server/rooms.mjs';
import {Game,inPlay,def} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
let uid=0;const card=key=>({key,id:`room-test-${uid++}`});
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function pair(){const rooms=new Rooms(),a=rooms.create(),b=rooms.join(a.code),r=rooms.get(a.code);return {rooms,a,b,r};}
function battle(){const x=pair();x.r.game=new Game();x.r.game.newGame(0);x.r.phase='battle';const g=x.r.game;Object.assign(g.s,{phase:'play',current:0,turn:5});for(const p of g.s.players){p.active=g.makeMon(card('bloodmoon'));p.bench=[g.makeMon(card('joltik'))];p.hand=[card('grass')];p.deck=Array.from({length:12},()=>card('fire'));p.prizes=Array.from({length:6},()=>card('dark'));p.discard=[];p.turns=3;p.flags={};}return {...x,g};}
async function finish(rooms,r){for(let n=0;n<100&&r.busy;n++){if(r.pending){const v=rooms.view(r,r.pending.spec.owner);rooms.answer(r,r.pending.spec.owner,v.choice.id,v.choice.options.slice(0,v.choice.min).map(o=>o.id));}await tick();}assert.equal(r.busy,false);await r.task;}

test('room numbers only admit two seats; tokens authenticate each seat and are never broadcast',()=>{
 const {rooms,a,b,r}=pair();assert.match(a.code,/^\d{6}$/);assert.notEqual(a.token,b.token);assert.equal(rooms.auth(a.code,a.token).seat,0);assert.equal(rooms.auth(a.code,b.token).seat,1);assert.throws(()=>rooms.auth(a.code,''));assert.throws(()=>rooms.auth(a.code,'wrong'));assert.throws(()=>rooms.join(a.code),/两位/);assert.ok(!JSON.stringify(rooms.view(r,0)).includes(b.token));
});
test('both browsers independently submit valid deck snapshots, then only coin winner chooses initiative',()=>{
 const {rooms,r}=pair(),deck=structuredClone(DECKS[5]);rooms.selectDeck(r,0,deck);assert.equal(r.phase,'lobby');deck.list.joltik=1;assert.equal(r.decks[0].list.joltik,2);assert.throws(()=>rooms.selectDeck(r,1,deck),/60/);rooms.selectDeck(r,1,DECKS[4]);assert.equal(r.phase,'initiative');assert.throws(()=>rooms.initiative(r,1-r.coin,0),/投币/);rooms.initiative(r,r.coin,1);assert.equal(r.game.s.first,1);assert.equal(r.game.s.current,0);assert.throws(()=>rooms.selectDeck(r,0,DECKS[0]),/开始后/);
});
test('wire projections reveal only own hand, never either deck order, prizes, opposite deck list or setup field',()=>{
 const {rooms,r,g}=battle();g.opp().hand=[card('cipher')];const view=rooms.view(r,0);assert.equal(view.state.players[0].hand[0].key,'grass');assert.deepEqual(view.state.players[1].hand,[{hidden:true}]);for(const p of view.state.players){assert.ok(p.deck.every(c=>c.hidden&&!c.key&&!c.id));assert.ok(p.prizes.every(c=>c.hidden&&!c.key&&!c.id));}assert.equal(view.state.players[1].deckList,undefined);assert.ok(view.state.players[0].deckList);assert.equal(view.state.players[1].active.stack[0].key,'bloodmoon');
 g.s.phase='setup';const privateSetup=projectState(g,0);assert.equal(privateSetup.players[1].active,null);assert.deepEqual(privateSetup.players[1].bench,[]);privateSetup.players[0].hand=[];assert.equal(g.p().hand.length,1);
});
test('server rejects out-of-turn, opposing card IDs, stale revisions and overlapping actions without mutation',async()=>{
 const {rooms,r,g}=battle(),snapshot=structuredClone(g.s);assert.throws(()=>rooms.action(r,1,{type:'end'},r.revision),/自己的/);assert.throws(()=>rooms.action(r,0,{type:'play',id:g.opp().hand[0].id},r.revision));assert.throws(()=>rooms.action(r,0,{type:'end'},-1),/更新/);assert.deepEqual(g.s,snapshot);
 rooms.action(r,0,{type:'play',id:g.p().hand[0].id},r.revision);assert.throws(()=>rooms.action(r,0,{type:'end'},r.revision),/结算/);const before=structuredClone(g.s);const choice=rooms.view(r,0).choice;assert.throws(()=>rooms.answer(r,1,choice.id,[choice.options[0].id]),/自己/);assert.throws(()=>rooms.answer(r,0,choice.id,['forged']),/目标/);assert.deepEqual(g.s,before);rooms.answer(r,0,choice.id,null);await r.task;assert.deepEqual(g.s,snapshot);assert.equal(r.busy,false);
});
test('energy target choices are private, distinguish active/bench and conserve attachments through sync',async()=>{
 const {rooms,r,g}=battle(),id=g.p().hand[0].id,target=g.p().bench[0].id;rooms.action(r,0,{type:'play',id},r.revision);const a=rooms.view(r,0),b=rooms.view(r,1);assert.equal(b.choice,null);assert.equal(b.waitingFor,0);assert.deepEqual(a.choice.options.map(o=>o.field.zone),['active','bench']);assert.ok(a.choice.options.every(o=>o.id!==o.mon.id));const selection=a.choice.options.find(o=>o.mon.id===target);rooms.answer(r,0,a.choice.id,[selection.id]);await r.task;assert.equal(g.p().bench[0].energies[0].id,id);assert.equal(g.p().flags.energy,true);assert.equal(rooms.view(r,1).state.players[0].bench[0].energies[0].key,'grass');assert.throws(()=>rooms.answer(r,0,a.choice.id,[selection.id]),/失效/);
});
test('private deck search stays private while publicly revealed search results enter synchronized hand counts',async()=>{
 const {rooms,r,g}=battle();g.p().hand=[card('cipher')];g.p().deck=[card('joltik'),card('mew'),card('dark')];rooms.action(r,0,{type:'play',id:g.p().hand[0].id},r.revision);const view=rooms.view(r,0);assert.ok(view.choice.options.length===3);assert.equal(rooms.view(r,1).choice,null);assert.equal(JSON.stringify(rooms.view(r,1)).includes('room-test-'+(uid-2)),false);assert.throws(()=>rooms.answer(r,0,view.choice.id,null),/结算/);await finish(rooms,r);assert.ok(!g.s.logs.some(l=>l.text.includes('暗码迷')&&l.text.includes('梦幻')));
});
test('defender Exp Share, blind prizes and mandatory promotion are routed to correct browser mid-attack',async()=>{
 const {rooms,r,g}=battle();g.p().active=g.makeMon(card('ironHands'));g.p().active.energies=['lightning','lightning','grass'].map(card);g.opp().active=g.makeMon(card('joltik'));g.opp().active.energies=[card('grass')];g.opp().bench[0].tool=card('expShare');
 rooms.action(r,0,{type:'attack',index:0,id:g.p().active.id},r.revision);assert.equal(r.pending.spec.owner,1);assert.ok(r.pending.spec.title.includes('学习装置'));assert.equal(rooms.view(r,0).choice,null);const defender=rooms.view(r,1).choice;rooms.answer(r,1,defender.id,[defender.options[0].id]);await tick();
 const prize=rooms.view(r,0).choice;assert.equal(prize.hidden,true);for(const option of prize.options){assert.deepEqual(option.card,{hidden:true});assert.equal(option.label,undefined);assert.equal(option.mon,undefined);assert.ok(!g.p().prizes.some(c=>c.id===option.id));}assert.throws(()=>rooms.answer(r,0,prize.id,null),/结算/);rooms.answer(r,0,prize.id,prize.options.slice(0,prize.min).map(o=>o.id));await tick();assert.equal(r.pending.spec.owner,1);assert.equal(rooms.view(r,0).choice,null);await finish(rooms,r);assert.equal(g.s.current,1);assert.equal(g.p(1).active.energies[0].key,'grass');assert.equal(g.p(0).prizes.length,5);
});
test('out-of-turn concession belongs to the authenticated player, never to a submitted owner',()=>{
 const {rooms,r,g}=battle();rooms.action(r,1,{type:'concede',owner:0},r.revision);assert.equal(g.s.winner,0);assert.equal(g.s.phase,'finished');
});
test('all preset pairs can complete setup and alternate turns through room commands',async()=>{
 for(const deck of DECKS){const {rooms,r}=pair();rooms.selectDeck(r,0,deck);rooms.selectDeck(r,1,DECKS[5]);rooms.initiative(r,r.coin,0);for(let i=0;i<2;i++){const p=r.game.p(i),c=p.hand.find(c=>def(c).kind==='pokemon'&&def(c).stage===0);rooms.action(r,i,{type:'play',id:c.id},rooms.view(r,i).actionRevision);await r.task;rooms.action(r,i,{type:'ready'},rooms.view(r,i).actionRevision);await finish(rooms,r);}assert.equal(r.game.s.phase,'play');assert.equal(r.game.s.current,0);assert.equal(rooms.view(r,1).legal[actionKey({type:'end'})].ok,false);for(let i=0;i<2;i++){rooms.action(r,i,{type:'end'},r.revision);await finish(rooms,r);}assert.equal(r.game.s.current,0);assert.equal(r.game.p().turns,2);}
});

test('one browser identity owns only one unresolved room, including across reconnects and joined seats',()=>{
 const rooms=new Rooms(),host=rooms.identify(),guest=rooms.identify(),other=rooms.identify();
 const a=rooms.create(host),b=rooms.join(a.code,guest),spare=rooms.create(other);
 assert.equal(rooms.identify(host),host);assert.equal(rooms.current(host).token,a.token);assert.equal(rooms.current(guest).token,b.token);
 for(const player of [host,guest]){assert.throws(()=>rooms.create(player),/已在房间/);assert.throws(()=>rooms.join(spare.code,player),/已在房间/);}
 assert.throws(()=>rooms.auth(a.code,a.token,guest),/凭证/);
 // An unfinished room does not expire just because nobody has opened it for a day.
 rooms.get(a.code).touched=0;rooms.create();assert.equal(rooms.current(host).code,a.code);
});
test('only host cancels; cancellation permanently closes that number and releases both players',()=>{
 const {rooms,a,b,r}=pair(),[host,guest]=r.players;
 assert.throws(()=>rooms.cancel(r,1),/房主/);assert.equal(r.phase,'lobby');rooms.cancel(r,0);
 assert.equal(rooms.view(r,0).phase,'cancelled');assert.equal(rooms.view(r,1).state,null);assert.equal(rooms.current(host),null);assert.equal(rooms.current(guest),null);
 assert.throws(()=>rooms.join(a.code),/取消/);assert.throws(()=>rooms.selectDeck(r,0,DECKS[0]),/开始后/);
 const next=rooms.create(host);assert.notEqual(next.code,a.code);assert.equal(rooms.join(next.code,guest).seat,1);assert.equal(rooms.auth(a.code,b.token,guest).seat,1);
});
test('cancel during a pending transaction stops resolution and cannot release a subsequently created room',async()=>{
 const {rooms,r,g}=battle(),host=r.players[0],guest=r.players[1];rooms.action(r,0,{type:'play',id:g.p().hand[0].id},r.revision);const choice=rooms.view(r,0).choice;
 rooms.cancel(r,0);const next=rooms.create(host);rooms.join(next.code,guest);await r.task;
 assert.equal(r.busy,false);assert.equal(r.phase,'cancelled');assert.equal(rooms.view(r,0).state,null);assert.equal(rooms.current(host).code,next.code);assert.equal(rooms.current(guest).code,next.code);
 assert.throws(()=>rooms.answer(r,0,choice.id,[choice.options[0].id]),/失效/);assert.throws(()=>rooms.action(r,0,{type:'end'},r.revision),/取消/);
});
test('finishing a game releases both memberships and allows each player to create a new room',()=>{
 const {rooms,r,g}=battle(),[host,guest]=r.players;rooms.action(r,1,{type:'concede'},r.revision);assert.equal(g.s.phase,'finished');assert.equal(rooms.current(host),null);assert.equal(rooms.current(guest),null);assert.doesNotThrow(()=>rooms.create(host));assert.doesNotThrow(()=>rooms.create(guest));
});
test('both prepare concurrently with their own revisions, either can ready first, then begin exactly once',async()=>{
 const {rooms,r}=pair();rooms.selectDeck(r,0,DECKS[5]);rooms.selectDeck(r,1,DECKS[1]);rooms.initiative(r,r.coin,1);
 const g=r.game,revision=[0,1].map(i=>rooms.view(r,i).actionRevision),ids=[0,1].map(i=>g.p(i).hand.find(c=>def(c).kind==='pokemon'&&def(c).stage===0).id);
 assert.equal(rooms.view(r,1).legal[actionKey({type:'play',id:ids[1]})].ok,true);
 rooms.action(r,0,{type:'play',id:ids[0]},revision[0]);rooms.action(r,1,{type:'play',id:ids[1]},revision[1]);
 assert.equal(g.p(0).active.id,ids[0]);assert.equal(g.p(1).active.id,ids[1]);assert.equal(rooms.view(r,0).state.players[1].active,null);assert.equal(rooms.view(r,1).state.players[0].active,null);
 assert.throws(()=>rooms.action(r,0,{type:'setupReturn',id:ids[1]},rooms.view(r,0).actionRevision),/请选择/);
 rooms.action(r,1,{type:'ready'},rooms.view(r,1).actionRevision);assert.deepEqual(g.s.setupDone,[false,true]);assert.equal(g.s.phase,'setup');assert.equal(g.p(0).prizes.length,0);
 assert.throws(()=>rooms.action(r,1,{type:'setupReturn',id:ids[1]},rooms.view(r,1).actionRevision),/准备完成/);
 rooms.action(r,0,{type:'setupReturn',id:ids[0]},rooms.view(r,0).actionRevision);rooms.action(r,0,{type:'play',id:ids[0]},rooms.view(r,0).actionRevision);const lastRevision=rooms.view(r,0).actionRevision;
 rooms.action(r,0,{type:'ready'},lastRevision);await finish(rooms,r);
 assert.equal(g.s.phase,'play');assert.equal(g.s.current,1);assert.equal(g.s.turn,1);assert.deepEqual(g.s.players.map(p=>p.prizes.length),[6,6]);assert.deepEqual(g.s.players.map(p=>p.turns),[0,1]);
 assert.throws(()=>rooms.action(r,0,{type:'ready'},lastRevision));assert.deepEqual(g.s.players.map(p=>p.prizes.length),[6,6]);
});
