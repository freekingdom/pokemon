import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {CARDS,DECKS} from '../dist/data.js';
import {Game,RuleError,ActionCancelled,top,inPlay} from '../dist/engine.js';
import {validateDeck,deckStats,removePersonalDeck} from '../dist/decks.js';
import {Users} from '../server/users.mjs';
import {Collections} from '../server/collections.mjs';
import {Rooms} from '../server/rooms.mjs';
let uid=0;const card=key=>({key,id:`bolt-${uid++}`});
const first=s=>s.options.slice(0,s.min).map(o=>o.id),full=s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){const g=new Game(null,()=>.25);g.newGame(0);Object.assign(g.s,{phase:'play',turn:5,current:0});for(const p of g.s.players){p.active=g.makeMon(card('ragingBolt'));p.bench=[g.makeMon(card('ogerpon'))];p.hand=[];p.discard=[];p.deck=Array.from({length:15},()=>card('grass'));p.prizes=Array.from({length:6},()=>card('grass'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=first){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
const count=g=>g.s.players.reduce((n,p)=>n+p.hand.length+p.deck.length+p.discard.length+p.prizes.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+Number(!!m.tool),0),0)+Number(!!g.s.stadium);

test('Raging Bolt screenshot preserves all versions and exactly 21 Pokemon, 28 Trainers and 11 Energy',()=>{
 const d=DECKS.find(d=>d.id==='preset-raging-bolt'),v=validateDeck(d);assert.equal(d.id,'preset-raging-bolt');assert.equal(v.valid,true);assert.deepEqual([v.stats.pokemon,v.stats.trainer,v.stats.energy,v.stats.ace],[21,28,11,1]);assert.equal(d.list.sada,4);assert.equal(d.list.areaZero,2);assert.equal(d.list.lightning,3);assert.equal(d.list.ogerpon+d.list.ogerpon95,3);assert.equal(d.list.hoothoot+d.list.hoothoot95,3);assert.equal(d.list.fanRotom+d.list.fanRotom95,2);
 for(const [k,set]of Object.entries({ogerpon:'CSV8C',ogerpon95:'CSV9.5C',mewPromo:'SVP',slitherWing:'CSV6C',ragingBolt95:'CSV9.5C',ragingBolt:'CSV7C',ragingBoltPlain:'CSV8C',squawkabilly:'CSV2C',ditto:'151C',bloodmoon95:'CSV9.5C',hoothoot:'CSV9C',hoothoot95:'CSV9.5C',fanRotom:'CSV9C',fanRotom95:'CSV9.5C',noctowl:'CSV9C'}))assert.equal(CARDS[k].set,set,k);
 assert.equal(CARDS.ragingBolt.ancient,true);assert.equal(CARDS.ragingBoltPlain.ancient,true);assert.equal(CARDS.slitherWing.ancient,true);assert.equal(CARDS.ogerpon.tera,true);assert.equal(CARDS.hoothoot.hp,70);assert.equal(CARDS.hoothoot95.hp,80);assert.equal(CARDS.hoothoot95.ability.effect,'insomnia');
});
test('all preset decks and pairings can set up without losing or duplicating cards',async()=>{
 for(const other of DECKS){const g=new Game();g.newGame(0,[DECKS.find(d=>d.id==='preset-raging-bolt'),other]);for(let i=0;i<2;i++){const c=g.p().hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);await g.act({type:'play',id:c.id},first);await g.act({type:'ready'},first);}assert.equal(g.s.phase,'play');assert.equal(count(g),120);}
});
test('Teal Dance attaches only a hand Grass basic to its own user, then draws, and is once per Pokemon across prints',async()=>{
 const g=battle(),p=g.p(),one=p.bench[0],two=g.makeMon(card('ogerpon95'));p.bench.push(two);p.hand=['grass','grass','fire','luminous'].map(card);p.flags.energy=true;const n=count(g);await g.act({type:'ability',id:one.id},async s=>{assert.ok(s.options.every(o=>o.card.key==='grass'));return first(s);});assert.equal(one.energies[0].key,'grass');assert.equal(p.flags.energy,true);assert.equal(count(g),n);assert.throws(()=>g.check({type:'ability',id:one.id}),/已经/);await g.act({type:'ability',id:two.id},first);assert.equal(two.energies.length,1);
 const h=battle();h.p().hand=[card('fire')];assert.throws(()=>h.check({type:'ability',id:h.p().bench[0].id}),/基本草能量/);h.p().hand=[card('grass')];h.p().deck=[];await h.act({type:'ability',id:h.p().bench[0].id},first);assert.equal(h.p().bench[0].energies.length,1);assert.equal(h.s.phase,'play');
});
test('Myriad Leaf counts both active Energy units, including Neo Upper, and ignores bench Energy',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('ogerpon'));p.active.energies=[card('grass'),card('grass'),card('grass')];p.bench[0].energies=Array.from({length:5},()=>card('grass'));g.opp().active=g.makeMon(card('gardevoir'));g.opp().active.energies=[card('neoUpper'),card('psychic')];assert.equal(g.previewAttack(0).targets[0].damage,210);
});
test('Bellowing Thunder selects exact own attached basic cards, preserves specials and hand Energy, and previews without mutation',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=['lightning','fighting','jet'].map(card);p.bench[0].energies=['grass','grass','luminous'].map(card);p.hand=[card('grass')];o.active.energies=[card('fire')];const ids=[p.active.energies[0].id,p.bench[0].energies[0].id],before=structuredClone(g.s),n=count(g);assert.equal(g.previewAttack(1).targets[0].damage,280);assert.equal(g.previewAttack(1,ids).targets[0].damage,140);assert.deepEqual(g.s,before);
 await g.act({type:'attack',index:1,energyIds:ids},first);assert.equal(o.active.damage,140);assert.deepEqual(p.active.energies.map(c=>c.key),['fighting','jet']);assert.deepEqual(p.bench[0].energies.map(c=>c.key),['grass','luminous']);assert.equal(p.hand[0].key,'grass');assert.equal(count(g),n);
});
test('Bellowing Thunder rejects hand, opposing, special and duplicate cards and requires Lightning plus Fighting before paying',async()=>{
 const g=battle(),p=g.p();p.active.energies=['lightning','fighting','jet'].map(card);p.hand=[card('grass')];g.opp().active.energies=[card('grass')];const before=structuredClone(g.s);
 for(const ids of [[p.hand[0].id],[g.opp().active.energies[0].id],[p.active.energies[2].id],[p.active.energies[0].id,p.active.energies[0].id]]){await assert.rejects(g.act({type:'attack',index:1,energyIds:ids},first),RuleError);assert.deepEqual(g.s,before);}
 p.active.energies=[card('lightning')];assert.throws(()=>g.check({type:'attack',index:1,energyIds:[]}),/能量/);
});
test('Bellowing Thunder permits zero damage and confusion tails never discards selected Energy',async()=>{
 const g=battle(),p=g.p();p.active.energies=['lightning','fighting'].map(card);await g.act({type:'attack',index:1,energyIds:[]},first);assert.equal(g.opp().active.damage,0);assert.equal(p.active.energies.length,2);
 const h=battle(),q=h.p();q.active.energies=['lightning','fighting'].map(card);q.active.status='confused';h.rng=()=>.9;await h.act({type:'attack',index:1,energyIds:q.active.energies.map(c=>c.id)},first);assert.equal(q.active.energies.length,2);assert.equal(q.active.damage,30);
});
test('Mew can copy Bellowing Thunder using own field Energy and Raging Bolt roars away the hand before drawing six',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('mewPromo'));p.active.energies=['lightning','fighting','grass'].map(card);p.bench[0].energies=[card('grass')];const ids=p.active.energies.slice(0,1).map(c=>c.id);await g.act({type:'attack',index:0,copyIndex:1,energyIds:ids},first);assert.equal(g.p(1).active.damage,70);assert.equal(p.active.energies.length,2);
 const h=battle(),q=h.p();q.active.energies=[card('grass')];q.hand=[card('fire'),card('boss')];await h.act({type:'attack',index:0},first);assert.equal(q.hand.length,6);assert.deepEqual(q.discard.map(c=>c.key),['fire','boss']);assert.equal(h.p(1).active.damage,0);
});
test('Sada attaches to different Ancient Pokemon, only uses discard basics and draws three without spending manual attachment',async()=>{
 const g=battle(),p=g.p();p.bench.push(g.makeMon(card('slitherWing')));p.discard=['grass','lightning','jet'].map(card);p.flags.energy=true;let targetCalls=0;await play(g,'sada',async s=>{if(s.title.includes('不同')){targetCalls++;assert.ok(s.options.every(o=>CARDS[o.card.key].ancient));return full(s);}return first(s);});assert.equal(targetCalls,1);assert.equal(p.active.energies.length,1);assert.equal(p.bench[1].energies.length,1);assert.equal(p.bench[0].energies.length,0);assert.ok(p.discard.some(c=>c.key==='jet'));assert.equal(p.hand.length,3);assert.equal(p.flags.energy,true);assert.equal(p.flags.supporter,true);
});
test('Sada cannot draw without an eligible attachment, works with one Energy and empty deck, and can cancel all staged choices',async()=>{
 const g=battle(),p=g.p(),c=card('sada');p.hand=[c];p.discard=[card('jet')];assert.throws(()=>g.check({type:'play',id:c.id}),/基本能量/);p.discard=[card('grass')];p.active=g.makeMon(card('mew'));assert.throws(()=>g.check({type:'play',id:c.id}),/古代/);p.active=g.makeMon(card('ragingBolt'));p.deck=[];const before=structuredClone(g.s);let step=0;await assert.rejects(g.act({type:'play',id:c.id},async s=>step++===1?null:first(s)),ActionCancelled);assert.deepEqual(g.s,before);await g.act({type:'play',id:c.id},first);assert.equal(g.p().active.energies.length,1);assert.equal(g.s.phase,'play');
});
test('Energy Switch moves one selected attached basic between different own Pokemon and can cancel target selection',async()=>{
 const g=battle(),p=g.p(),c=card('energySwitch');p.hand=[c];p.active.energies=['grass','jet'].map(card);const before=structuredClone(g.s);let step=0;await assert.rejects(g.act({type:'play',id:c.id},async s=>step++===1?null:first(s)),ActionCancelled);assert.deepEqual(g.s,before);await g.act({type:'play',id:c.id},async s=>{assert.ok(!s.options.some(o=>o.id===p.active.id));return first(s);});assert.deepEqual(g.p().active.energies.map(c=>c.key),['jet']);assert.equal(g.p().bench[0].energies[0].key,'grass');assert.equal(g.p().flags.energy,undefined);
});
test('Squawkabilly and Fan Rotom abilities are first-turn only and shared once across all copies and prints',async()=>{
 const g=battle(),p=g.p();p.turns=1;const a=g.makeMon(card('fanRotom')),b=g.makeMon(card('fanRotom95'));p.bench=[a,b];p.deck=['hoothoot','noctowl','ditto','squawkabilly','grass','ogerpon'].map(card);await g.act({type:'ability',id:a.id},async s=>{assert.deepEqual(s.options.map(o=>o.card.key),['hoothoot','noctowl','ditto']);return full(s);});assert.throws(()=>g.check({type:'ability',id:b.id}),/同名特性/);assert.equal(p.hand.length,3);
 const c=g.makeMon(card('squawkabilly')),d=g.makeMon(card('squawkabilly'));p.bench=[c,d];p.deck=Array.from({length:8},()=>card('grass'));await g.act({type:'ability',id:c.id},first);assert.equal(p.hand.length,6);assert.equal(p.discard.length,3);assert.throws(()=>g.check({type:'ability',id:d.id}),/同名特性/);p.turns=2;p.flags={};a.used=-1;p.bench=[a];assert.throws(()=>g.check({type:'ability',id:a.id}),/第一个回合/);
});
test('Noctowl only offers Jewel Search after evolving from hand with a Tera present, never from TM evolution',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('hoothoot'));p.active.born=1;p.hand=[card('noctowl')];p.deck=['boss','nest','balloon','areaZero','grass','ogerpon'].map(card);await g.act({type:'play',id:p.hand[0].id},async s=>s.title.includes('是否')?['yes']:s.title.startsWith('寻找宝石')?s.options.slice(0,2).map(o=>o.id):first(s));assert.deepEqual(p.hand.map(c=>c.key),['boss','nest']);assert.equal(top(p.active).name,'猫头夜鹰');assert.throws(()=>g.check({type:'ability',id:p.active.id}),/自动生效|登场/);
 const h=battle(),q=h.p();q.bench=[h.makeMon(card('hoothoot'))];q.active.tool=card('tm');q.active.energies=[card('grass')];q.deck=[card('noctowl')];await h.act({type:'attack',index:99},async s=>{assert.ok(!s.title.startsWith('寻找宝石'));return full(s);});assert.equal(top(q.bench[0]).name,'猫头夜鹰');
});
test('Ditto replaces only from its own first-turn active position, discards all attachments and skips hand-entry abilities',async()=>{
 const g=battle(),p=g.p();p.turns=1;p.active=g.makeMon(card('ditto'));p.active.energies=[card('grass')];p.active.tool=card('balloon');p.deck=[card('ditto'),card('hawlucha'),card('noctowl')];const id=p.active.id,n=count(g);await g.act({type:'ability',id},async s=>{assert.deepEqual(s.options.map(o=>o.card.key),['hawlucha']);return full(s);});assert.equal(top(p.active).name,'摔角鹰人');assert.deepEqual(p.discard.map(c=>c.key),['ditto','grass','balloon']);assert.equal(p.active.energies.length,0);assert.equal(count(g),n);assert.ok(!g.s.logs.some(l=>l.text.startsWith('飞身入场')));
 const h=battle(),q=h.p();q.bench=[h.makeMon(card('ditto'))];q.turns=1;assert.throws(()=>h.check({type:'ability',id:q.bench[0].id}),/战斗场/);
});
test('Area Zero permits eight bench slots only for the player who already has a Tera; ninth and full-five Tera entry fail',async()=>{
 const g=battle(),p=g.p();g.s.stadium={card:card('areaZero'),owner:0};p.bench=[p.bench[0],...Array.from({length:6},()=>g.makeMon(card('joltik')))];assert.equal(g.benchLimit(p),8);await play(g,'hoothoot');assert.equal(p.bench.length,8);const c=card('ogerpon');p.hand=[c];assert.throws(()=>g.check({type:'play',id:c.id}),/已满/);
 const h=battle(),q=h.p();h.s.stadium={card:card('areaZero'),owner:0};q.bench=Array.from({length:5},()=>h.makeMon(card('joltik')));q.hand=[card('ogerpon')];assert.equal(h.benchLimit(q),5);assert.throws(()=>h.check({type:'play',id:q.hand[0].id}),/已满/);
});
test('replacing Area Zero makes both owners choose discarded stacks in stadium-holder order without prizes or KO flags',async()=>{
 const g=battle();g.s.stadium={card:card('areaZero'),owner:1};for(const p of g.s.players){p.bench=[p.bench[0],...Array.from({length:7},()=>g.makeMon(card('joltik')))];p.bench[1].energies=[card('grass')];p.bench[1].tool=card('balloon');}const n=count(g),owners=[];await play(g,'jamming',async s=>{owners.push(s.owner);if(s.owner===0)assert.equal(g.p(1).bench.length,5);assert.equal(s.canCancel,false);return s.options.slice(1,4).map(o=>o.id);});assert.deepEqual(owners,[1,0]);for(const p of g.s.players){assert.equal(p.bench.length,5);assert.equal(p.prizes.length,6);assert.equal(p.koTurn,undefined);assert.ok(p.discard.some(c=>c.key==='balloon'));}assert.equal(count(g),n+1);
});
test('losing the last Tera by KO trims before promotion, while Turo and TM devolution trim before further resolution',async()=>{
 const g=battle(),p=g.p(),o=g.opp();g.s.stadium={card:card('areaZero'),owner:0};p.active=g.makeMon(card('ogerpon'));p.active.damage=210;p.bench=Array.from({length:8},()=>g.makeMon(card('hoothoot')));const titles=[];await g.resolveKOs(async s=>{titles.push(s.title);return first(s);},true);assert.equal(p.bench.length,4);assert.ok(titles.findIndex(t=>t.startsWith('零之'))<titles.findIndex(t=>t.includes('新的战斗')));assert.equal(o.prizes.length,4);
 const h=battle(),q=h.p();h.s.stadium={card:card('areaZero'),owner:0};q.active=h.makeMon(card('ogerpon'));q.bench=Array.from({length:8},()=>h.makeMon(card('hoothoot')));await play(h,'turo',first);assert.equal(q.bench.length,4);assert.equal(top(q.active).name,'咕咕');
});
test('Land Thunder targets either opposing zone, counts own attached Energy units and respects bench protection',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('ragingBoltPlain'));p.active.energies=['lightning','fighting','luminous'].map(card);o.bench=[g.makeMon(card('bloodmoon'))];assert.equal(g.previewAttack(0).targets[1].damage,90);await g.act({type:'attack',index:0},async s=>s.title.startsWith('落雷风暴')?[o.bench[0].id]:first(s));assert.equal(o.bench[0].damage,90);
});
test('Slither Wing mills one card, self-damages 90, applies Burn checkup and preserves normal confusion separately',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('slitherWing'));p.active.energies=['fighting','fighting'].map(card);o.active=g.makeMon(card('ragingBolt'));g.rng=()=>.9;await g.act({type:'attack',index:1},first);assert.equal(p.active.damage,90);assert.equal(o.active.damage,140);assert.equal(o.active.burned,true);o.active.status='confused';g.rng=()=>.1;await g.act({type:'end'},first);assert.equal(o.active.damage,160);assert.equal(o.active.burned,false);assert.equal(o.active.status,'confused');
 const h=battle(),q=h.p();q.active=h.makeMon(card('slitherWing'));q.active.energies=[card('fighting')];const firstCard=h.opp().deck[0];await h.act({type:'attack',index:0},first);assert.equal(h.p(1).discard[0].id,firstCard.id);
});
test('Burn is blocked by Mist, cleared by switching and Festival Grounds, and can KO during checkup',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('slitherWing'));p.active.energies=['fighting','fighting'].map(card);o.active.energies=[card('mist')];await g.act({type:'attack',index:1},first);assert.equal(o.active.burned,undefined);
 o.active.burned=true;g.switchTo(o,o.bench[0].id);assert.equal(o.bench.at(-1).burned,false);o.active.burned=true;o.active.energies=[card('grass')];g.s.stadium={card:card('grounds'),owner:0};g.clearConditions();assert.equal(o.active.burned,false);
 const h=battle();h.p().active=h.makeMon(card('joltik'));h.p().active.damage=10;h.p().active.burned=true;h.rng=()=>.9;await h.checkup(first);assert.equal(h.p(1).prizes.length,5);
});
test('Fan Rotom attack fails without Stadium; first Hoothoot flips three times and anniversary Hoothoot has Insomnia',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('fanRotom'));p.active.energies=[card('grass')];await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,0);assert.equal(g.s.current,1);
 const h=battle(),q=h.p();q.active=h.makeMon(card('hoothoot'));q.active.energies=[card('grass')];const flips=[.1,.9,.1];h.rng=()=>flips.shift()??.1;await h.act({type:'attack',index:0},first);assert.equal(h.p(1).active.damage,20);const mon=h.makeMon(card('hoothoot95'));mon.status='asleep';q.bench.push(mon);h.clearConditions();assert.equal(mon.status,null);
});
test('Raging Bolt bundle migrates once into existing account files without overwriting edits or restoring later deletions',async()=>{
 const dir=mkdtempSync(path.join(tmpdir(),'bolt-migration-'));try{const file=path.join(dir,'users.json'),users=new Users(file);await users.ready;let lib;const login=await users.login({username:'admin',password:'123456'});
 const db=structuredClone(users.db);users.close();rmSync(path.join(dir,'pokemon.sqlite'));rmSync(path.join(dir,'pokemon.sqlite.initialized'));{const decks=structuredClone(DECKS.filter(d=>d.id!=='preset-raging-bolt'));db.presetLibrary={version:1,revision:1,decks};const c=db.users[0].collection={version:1,revision:1,decks:structuredClone(decks),selected:[decks[0].id,decks[1].id]};c.decks[0].name='我的原有编辑';}writeFileSync(file,JSON.stringify(db));
 lib=new Collections(new Users(file));await lib.ready;const migrated=await lib.personal(login.user.id);assert.equal(migrated.decks.length,11);assert.equal(migrated.decks[0].name,'我的原有编辑');assert.equal(migrated.decks.at(-1).id,'preset-raging-bolt');assert.equal((await lib.presets()).decks.length,11);const saved=await lib.savePersonal(login.user.id,removePersonalDeck(migrated,'preset-raging-bolt'));const restarted=new Collections(new Users(file));await restarted.ready;assert.deepEqual(await restarted.personal(login.user.id),saved);
 }finally{rmSync(dir,{recursive:true,force:true});}
});
test('rooms keep stadium trimming choices with each owner and hide Bellowing Thunder opponents hand',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code);r.game=battle();r.phase='battle';const g=r.game;g.s.stadium={card:card('areaZero'),owner:1};for(const p of g.s.players)p.bench=[p.bench[0],...Array.from({length:7},()=>g.makeMon(card('joltik')))];g.p().hand=[card('jamming')];rooms.action(r,0,{type:'play',id:g.p().hand[0].id},r.revision);assert.equal(r.pending.spec.owner,1);assert.equal(rooms.view(r,0).choice,null);let v=rooms.view(r,1).choice;rooms.answer(r,1,v.id,v.options.slice(0,v.min).map(o=>o.id));await new Promise(resolve=>setImmediate(resolve));assert.equal(r.pending.spec.owner,0);v=rooms.view(r,0).choice;rooms.answer(r,0,v.id,v.options.slice(0,v.min).map(o=>o.id));await r.task;assert.deepEqual(g.s.players.map(p=>p.bench.length),[5,5]);assert.equal(r.busy,false);
});

test('devolution removes the last Tera and bench trimming may discard the damaged unevolved Pokemon before KO',async()=>{
 const g=battle(),p=g.p(),o=g.opp();g.s.stadium={card:card('areaZero'),owner:1};p.active.tool=card('tmDevo');p.active.energies=[card('grass')];const tera=g.makeMon(card('charmeleon'));tera.stack.push(card('charizard'));tera.damage=100;o.active=g.makeMon(card('ragingBolt'));o.bench=[tera,...Array.from({length:7},()=>g.makeMon(card('hoothoot')))];const n=count(g);await g.act({type:'attack',index:99},async s=>s.title.startsWith('零之')?s.options.slice(0,3).map(o=>o.id):first(s));assert.equal(o.bench.length,5);assert.equal(p.prizes.length,6);assert.ok(o.hand.some(c=>c.key==='charizard'));assert.ok(o.discard.some(c=>c.id===tera.id));assert.equal(count(g),n);
});
test('expanded bench searches can fill slot eight, preserve count and reject overfilling through Nest Ball',async()=>{
 const g=battle(),p=g.p();g.s.stadium={card:card('areaZero'),owner:0};p.bench=[p.bench[0],...Array.from({length:6},()=>g.makeMon(card('joltik')))];p.deck=[card('hoothoot')];await play(g,'nest',full);assert.equal(p.bench.length,8);const c=card('nest');p.hand.push(c);assert.throws(()=>g.check({type:'play',id:c.id}),/备战区已满/);
});
