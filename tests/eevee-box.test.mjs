import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {CARDS,DECKS} from '../dist/data.js';
import {Game,ActionCancelled,top,inPlay} from '../dist/engine.js';
import {validateDeck} from '../dist/decks.js';
import {Users} from '../server/users.mjs';
import {Collections} from '../server/collections.mjs';
import {Rooms} from '../server/rooms.mjs';
let n=0;const card=key=>({key,id:'eevee-test-'+n++});
const first=s=>s.options.slice(0,s.min).map(o=>o.id),full=s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){const g=new Game(null,()=>.25);g.newGame(0);Object.assign(g.s,{phase:'play',turn:5,current:0});for(const p of g.s.players){p.active=g.makeMon(card('terapagos'));p.bench=[g.makeMon(card('pidgey151'))];p.hand=[];p.discard=[];p.deck=Array.from({length:12},()=>card('grass'));p.prizes=Array.from({length:6},()=>card('grass'));p.turns=3;p.flags={};}return g;}
const count=g=>g.s.players.reduce((n,p)=>n+p.hand.length+p.deck.length+p.discard.length+p.prizes.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+Number(!!m.tool),0),0)+Number(!!g.s.stadium);
async function play(g,key,choose=first){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);}

test('Eevee box matches all screenshot counts, print variants and single ACE SPEC',()=>{
 const d=DECKS.find(d=>d.id==='preset-eevee-box'),v=validateDeck(d);assert.equal(v.valid,true);assert.deepEqual([v.stats.pokemon,v.stats.trainer,v.stats.energy,v.stats.ace],[22,30,8,1]);assert.equal(d.list.hoothoot+d.list.hoothoot95,4);assert.equal(d.list.flareon,2);assert.equal(d.list.noctowl,4);assert.equal(d.list.fire,2);assert.equal(d.list.water,2);
 for(const [k,set]of Object.entries({leafeon:'CSV9.5C',flareon:'CSV9.5C',wellspring:'CSV8C',pidgey151:'151C',terapagos:'CSV9.5C',eevee:'CSV9.5C',eeveeEx:'CSV9.5C',pidgeot4:'CSV4C'}))assert.equal(CARDS[k].set,set);
 assert.equal(CARDS.sparklingCrystal.kind,'tool');assert.equal(CARDS.sparklingCrystal.ace,true);assert.equal(DECKS.length,11);
});
test('Eevee box can set up against all eleven presets while conserving 120 cards',async()=>{
 for(const other of DECKS){const g=new Game();g.newGame(0,[DECKS.at(-1),other]);for(let i=0;i<2;i++){const c=g.p().hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);await g.act({type:'play',id:c.id},first);await g.act({type:'ready'},first);}assert.equal(g.s.phase,'play');assert.equal(count(g),120);}
});
test('Boost Evolution allows first-turn and just-played active Eevee, but not benched Eevee or second evolution',async()=>{
 const g=battle(),p=g.p();p.turns=1;p.active=g.makeMon(card('eevee'));p.hand=[card('flareon')];p.active.energies=[card('fire')];p.active.damage=10;p.active.status='confused';assert.equal(g.canEvolve(p.active,p.hand[0]),true);await g.act({type:'play',id:p.hand[0].id},first);assert.equal(top(p.active).name,'火伊布ex');assert.equal(p.active.energies.length,1);assert.equal(p.active.damage,10);assert.equal(p.active.status,null);assert.equal(g.canEvolve(p.active,card('leafeon')),false);
 const h=battle(),q=h.p();q.turns=1;q.bench=[h.makeMon(card('eevee'))];assert.equal(h.canEvolve(q.bench[0],card('leafeon')),false);h.switchTo(q,q.bench[0].id);assert.equal(h.canEvolve(q.active,card('leafeon')),true);
});
test('Rainbow DNA only permits ex evolution from hand under normal timing, never TM evolution from deck',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('eeveeEx'));assert.equal(g.canEvolve(p.active,card('leafeon')),false);p.active.born=1;assert.equal(g.canEvolve(p.active,card('leafeon')),true);p.turns=1;assert.equal(g.canEvolve(p.active,card('leafeon')),false);p.turns=3;p.hand=[card('leafeon')];await g.act({type:'play',id:p.hand[0].id},first);assert.equal(top(p.active).name,'叶伊布ex');assert.equal(p.active.stack[0].key,'eeveeEx');
 const h=battle(),q=h.p();q.bench=[h.makeMon(card('eeveeEx'))];q.active.tool=card('tm');q.active.energies=[card('grass')];q.deck=[card('flareon')];await h.act({type:'attack',index:99},full);assert.equal(top(q.bench[0]).name,'伊布ex');assert.equal(q.deck[0].key,'flareon');
});
test('Green Storm counts opponent energy units across the whole field, including specials and excluding own energy',()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('leafeon'));p.active.energies=['grass','fire','water'].map(card);o.active=g.makeMon(card('pidgeot4'));o.active.energies=[card('neoUpper')];o.bench[0].energies=[card('jet'),card('water')];assert.equal(g.previewAttack(0).targets[0].base,240);p.bench[0].energies=[card('lightning')];assert.equal(g.previewAttack(0).targets[0].base,240);
});
test('Moss Agate heals only own bench by up to 100 without going negative',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('leafeon'));p.active.energies=['grass','fire','water'].map(card);p.active.damage=50;o.active=g.makeMon(card('ragingBolt'));p.bench=[g.makeMon(card('eeveeEx')),g.makeMon(card('wellspring'))];p.bench[0].damage=150;p.bench[1].damage=30;await g.act({type:'attack',index:1},first);assert.equal(o.active.damage,230);assert.equal(p.active.damage,50);assert.deepEqual(p.bench.map(m=>m.damage),[50,0]);
});
test('Burning Charge searches basic energy only and attaches both to a single chosen Pokemon',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('flareon'));p.active.energies=['fire','jet'].map(card);p.deck=['fire','water','jet','eevee'].map(card);const before=count(g);await g.act({type:'attack',index:0},s=>{if(s.title.includes('最多2张')){assert.deepEqual(s.options.map(o=>o.card.key),['fire','water']);return full(s);}if(s.title.includes('哪只'))return [p.bench[0].id];return first(s);});assert.deepEqual(p.bench[0].energies.map(c=>c.key),['fire','water']);assert.equal(p.flags.energy,undefined);assert.equal(count(g),before);
});
test('Carnelian locks Flareon for its next own turn and clears on switching',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('flareon'));p.active.energies=['fire','water','lightning'].map(card);await g.act({type:'attack',index:1},first);g.s.current=0;g.s.turn=7;assert.throws(()=>g.check({type:'attack',index:1}),/红玉髓/);g.switchTo(p,p.bench[0].id);assert.equal(p.bench[0].attackBlockedTurn,undefined);
});
test('Sparkling Crystal removes any one cost type, only on Tera and not under Jamming Tower',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('flareon'));p.active.tool=card('sparklingCrystal');p.active.energies=['water','lightning'].map(card);assert.equal(g.attackCost(p.active,top(p.active).attacks[1]),'WL');assert.doesNotThrow(()=>g.check({type:'attack',index:1}));p.active.energies=['fire','water'].map(card);assert.doesNotThrow(()=>g.check({type:'attack',index:1}));g.s.stadium={card:card('jamming'),owner:1};assert.throws(()=>g.check({type:'attack',index:1}),/能量不足/);g.s.stadium=null;p.active=g.makeMon(card('pidgeot4'));p.active.tool=card('sparklingCrystal');p.active.energies=[card('fire')];assert.throws(()=>g.check({type:'attack',index:0}),/能量不足/);
});
test('Crystal can make a one-energy Tera attack free and also discounts a TM attack',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('wellspring'));p.active.tool=card('sparklingCrystal');assert.equal(g.attackCost(p.active,top(p.active).attacks[0]),'');assert.doesNotThrow(()=>g.check({type:'attack',index:0}));assert.equal(g.attackCost(p.active,{cost:'C',effect:'tm'}),'');
});
test('Gravity Mountain reduces only Stage 2 HP, resolves resulting KOs, and removal restores max HP',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('leafeon'));o.active=g.makeMon(card('pidgeot4'));o.active.damage=250;const reduced=o.active;await play(g,'gravityMountain');assert.equal(g.maxHP(reduced),250);assert.equal(top(o.active).name,'波波');assert.equal(p.prizes.length,4);assert.equal(g.maxHP(p.active),270);
 const h=battle(),q=h.p();q.active=h.makeMon(card('pidgeot4'));q.active.damage=200;h.s.stadium={card:card('gravityMountain'),owner:0};assert.equal(h.maxHP(q.active),250);await play(h,'jamming');assert.equal(h.maxHP(q.active),280);assert.equal(q.active.damage,200);
});
test('Unified Beatdown is forbidden on going-second first turn, including Mew copy; scales to eight bench',()=>{
 const g=battle(),p=g.p();g.s.current=1;g.p().turns=1;g.p().active.energies=['fire','water'].map(card);assert.throws(()=>g.check({type:'attack',index:0}),/同盟打击/);g.p().active=g.makeMon(card('mew'));g.p().active.energies=['fire','water','grass'].map(card);assert.throws(()=>g.check({type:'attack',index:0,copyIndex:0}),/同盟打击/);g.s.current=0;g.s.stadium={card:card('areaZero'),owner:0};p.bench=Array.from({length:8},()=>g.makeMon(card('eevee')));assert.equal(g.previewAttack(0).targets[0].base,240);
});
test('Crown Opal protects against non-Colorless Basic damage for next opponent turn but allows attack effects',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=['grass','water','lightning'].map(card);await g.act({type:'attack',index:1},first);assert.equal(p.active.crownOpalTurn,6);o.active=g.makeMon(card('wellspring'));o.active.energies=[card('water')];assert.equal(g.previewAttack(0).targets[0].damage,0);await g.act({type:'attack',index:0},first);assert.equal(p.active.damage,0);assert.equal(p.active.retreatBlockedTurn,7);
});
test('Crown Opal permits Colorless Basics, evolved attacks and expired damage; switching and evolution clear shield',()=>{
 const g=battle(),p=g.p(),o=g.opp();o.active.crownOpalTurn=5;p.active=g.makeMon(card('eeveeEx'));assert.equal(g.calculateDamage(p.active,o.active,100).damage,100);p.active=g.makeMon(card('flareon'));assert.equal(g.calculateDamage(p.active,o.active,100).damage,100);p.active=g.makeMon(card('mew'));assert.equal(g.calculateDamage(p.active,o.active,100).damage,0);g.s.turn=7;assert.equal(g.calculateDamage(p.active,o.active,100).damage,100);g.switchTo(o,o.bench[0].id);assert.equal(o.bench[0].crownOpalTurn,undefined);
});
test('Glass Trumpet requires own Tera, Colorless bench and basic discard, attaches one to each distinct target',async()=>{
 const g=battle(),p=g.p();p.bench=[g.makeMon(card('eeveeEx')),g.makeMon(card('noctowl')),g.makeMon(card('leafeon'))];p.discard=['fire','water','jet'].map(card);await play(g,'glassTrumpet',s=>{if(s.title.includes('不同')){assert.deepEqual(s.options.map(o=>o.card.key),['eeveeEx','noctowl']);return full(s);}assert.ok(s.options.every(o=>CARDS[o.card.key].basic));return first(s);});assert.deepEqual(p.bench.map(m=>m.energies.length),[1,1,0]);assert.equal(p.flags.energy,undefined);assert.ok(p.discard.some(c=>c.key==='jet'));
 const h=battle(),q=h.p();q.active=h.makeMon(card('hoothoot'));q.hand=[card('glassTrumpet')];q.discard=[card('grass')];assert.throws(()=>h.check({type:'play',id:q.hand[0].id}),/太晶/);
});
test('Glass Trumpet supports one target or one energy and rolls back cancelled staging',async()=>{
 const g=battle(),p=g.p();p.discard=[card('water')];await play(g,'glassTrumpet',full);assert.equal(p.bench[0].energies.length,1);
 const h=battle(),q=h.p();q.discard=[card('grass')];q.hand=[card('glassTrumpet')];const before=structuredClone(h.s);await assert.rejects(h.act({type:'play',id:q.hand[0].id},s=>s.title.includes('选择1张')?null:first(s)),ActionCancelled);assert.deepEqual(h.s,before);
});
test('Briar requires exactly two opposing prizes, can be used without a Tera, and consumes supporter use',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('hoothoot'));p.hand=[card('briar')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/2张/);o.prizes.splice(2);await g.act({type:'play',id:p.hand[0].id},first);assert.equal(p.flags.briar,true);assert.equal(p.flags.supporter,true);p.hand=[card('boss')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/支援者/);
});
test('Briar adds a prize only for Tera attack-damage KO of opposing active, not bench, non-Tera or checkup',async()=>{
 for(const [tera,bench,damage,extra]of [[true,false,true,1],[false,false,true,0],[true,true,true,0],[true,false,false,0]]){const g=battle(),p=g.p(),o=g.opp();if(!tera)p.active=g.makeMon(card('pidgeot4'));p.flags.briar=true;const target=bench?o.bench[0]:o.active;target.damage=999;const normal=top(target).ex?2:1;await g.resolveKOs(first,damage?new Set([target.id]):false);assert.equal(p.prizes.length,6-normal-extra);}
});
test('Briar survives opposing prize changes after use and adds to an actual Tera attack knockout',async()=>{
 const g=battle(),p=g.p(),o=g.opp();o.prizes.splice(2);await play(g,'briar');o.prizes.pop();p.active=g.makeMon(card('flareon'));p.active.energies=['fire','water','lightning'].map(card);o.active.damage=10;await g.act({type:'attack',index:1},first);assert.equal(p.prizes.length,3);assert.equal(top(o.active).name,'波波');
});
test('Torrential Pump may decline returning energy, preserving attachments and dealing only 100',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('wellspring'));p.active.energies=['water','fire','grass'].map(card);await g.act({type:'attack',index:1},s=>s.title.includes('是否')?['no']:first(s));assert.equal(o.active.damage,100);assert.equal(o.bench[0].damage,0);assert.equal(p.active.energies.length,3);
});
test('Torrential Pump returns chosen attached energy to own deck and hits exactly one bench for 120',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('wellspring'));p.active.energies=['water','fire','grass','lightning'].map(card);o.bench=[g.makeMon(card('slitherWing')),g.makeMon(card('slitherWing'))];const before=count(g);await g.act({type:'attack',index:1},s=>s.title.includes('是否')?['yes']:s.title.includes('放回牌库的')?s.options.slice(0,3).map(o=>o.id):s.title.includes('120伤害')?[o.bench[0].id]:first(s));assert.equal(o.active.damage,100);assert.deepEqual(o.bench.map(m=>m.damage),[120,0]);assert.deepEqual(p.active.energies.map(c=>c.key),['lightning']);assert.equal(p.deck.length,15);assert.equal(p.discard.length,0);assert.equal(count(g),before);
});
test('Crystal-discounted Pump with only two energies returns both and can still hit bench; Tera bench remains protected',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('wellspring'));p.active.tool=card('sparklingCrystal');p.active.energies=['water','jet'].map(card);o.bench=[g.makeMon(card('eeveeEx'))];assert.doesNotThrow(()=>g.check({type:'attack',index:1}));await g.act({type:'attack',index:1},s=>s.title.includes('是否')?['yes']:s.title.includes('放回牌库的')?full(s):first(s));assert.equal(p.active.energies.length,0);assert.equal(o.bench[0].damage,0);assert.equal(p.deck.length,14);
});
test('Eevee tackle applies 10 self-damage without own weakness or resistance',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('eevee'));p.active.energies=['water','jet'].map(card);await g.act({type:'attack',index:0},first);assert.equal(p.active.damage,10);assert.equal(g.p(1).active.damage,30);
});
test('shared Eevee preset migration is once-only and preserves all existing personal edits and selections',async t=>{
 const dir=await mkdtemp(path.join(tmpdir(),'eevee-migration-'));t.after(()=>rm(dir,{recursive:true,force:true}));const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;let lib;const login=await users.login({username:'admin',password:'123456'});
 const db=structuredClone(users.db);users.close();await rm(path.join(dir,'pokemon.sqlite'));await rm(path.join(dir,'pokemon.sqlite.initialized'));{db.contentUpdates=['raging-bolt-20261209'];const decks=structuredClone(DECKS.filter(d=>d.id!=='preset-eevee-box'));db.presetLibrary={version:1,revision:1,decks};const c=db.users[0].collection={version:1,revision:1,decks:structuredClone(decks),selected:[decks[0].id,decks[0].id]};c.decks[0].name='保留我的编辑';}await writeFile(file,JSON.stringify(db));const before=structuredClone(db.users[0].collection);
 lib=new Collections(new Users(file));await lib.ready;assert.deepEqual(await lib.personal(login.user.id),before);assert.equal((await lib.presets()).decks.length,11);lib.storage.transaction(()=>{const p=lib.storage.readPresets();p.decks=p.decks.filter(d=>d.id!=='preset-eevee-box');lib.storage.writePresets(p);});const restarted=new Collections(new Users(file));await restarted.ready;assert.equal((await restarted.presets()).decks.some(d=>d.id==='preset-eevee-box'),false);
});
test('online Eevee deck selection validates snapshots and shared effect choices stay private to owner',async()=>{
 const rooms=new Rooms(),a=rooms.create(),b=rooms.join(a.code),r=rooms.get(a.code);rooms.selectDeck(r,0,DECKS.at(-1));rooms.selectDeck(r,1,DECKS[0]);rooms.initiative(r,r.coin,0);const g=battle();r.game=g;const p=g.p();p.active=g.makeMon(card('flareon'));p.active.energies=['fire','jet'].map(card);p.deck=['water','grass'].map(card);rooms.action(r,0,{type:'attack',index:0},r.revision);await new Promise(resolve=>setImmediate(resolve));assert.ok(rooms.view(r,0).choice);assert.equal(rooms.view(r,1).choice,null);assert.ok(rooms.view(r,1).state.players[0].deck.every(c=>c.hidden));while(r.pending){const v=rooms.view(r,0),c=v.choice;rooms.answer(r,0,c.id,c.options.slice(0,c.min).map(o=>o.id));await new Promise(resolve=>setImmediate(resolve));}await r.task;assert.equal(g.s.current,1);
});
