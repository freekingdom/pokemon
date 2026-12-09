import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,top,inPlay,ActionCancelled} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {deckStats,validateDeck,initialCollection,normalizeCollection,cardAddError} from '../dist/decks.js';
import {Rooms} from '../server/rooms.mjs';
let uid=220000;const card=key=>({key,id:`gard-${uid++}`});
const first=async s=>s.options.slice(0,s.min).map(o=>o.id),full=async s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){let seed=92;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0,[DECKS[7],DECKS[0]]);Object.assign(g.s,{phase:'play',current:0,turn:5});for(const p of g.s.players){p.active=g.makeMon(card('bloodmoon'));p.bench=[];p.hand=[];p.deck=Array.from({length:20},()=>card('fire'));p.discard=[];p.prizes=Array.from({length:6},()=>card('psychic'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
function count(g){return g.s.players.reduce((s,p)=>s+p.hand.length+p.deck.length+p.prizes.length+p.discard.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+!!m.tool,0),0)+!!g.s.stadium;}
function embraceGame(key='gardevoir'){const g=battle(),p=g.p();p.active=g.makeMon(card(key));p.bench=[g.makeMon(card('screamTail'))];p.discard=['psychic','psychic','psychic','psychic','dark','luminous'].map(card);return g;}
const embrace=(g,target,choose)=>g.act({type:'ability',id:g.p().active.id},choose|| (async s=>s.title.includes('选择附能')?[target.id]:first(s)));

test('Gardevoir preset matches 17 Pokemon, 33 Trainers, 10 Energy and exact Chinese prints',()=>{
 const d=DECKS[7];assert.equal(d.id,'preset-gardevoir');assert.equal(validateDeck(d).valid,true);assert.deepEqual(d.list,{ralts:3,mew:1,screamTail:1,munkidoriCBB6:3,lillieClefairy:1,frillish:2,kirlia:2,jellicent:1,gardevoir:1,gardevoirL1:1,fezCSV8:1,arven:2,iono:4,turo:1,lillie:4,artazon:2,nest:2,candy:2,catcher:1,ultra:4,rod:1,vessel:3,secretbox:1,stretcher:2,braveryCharm:1,balloon:1,tm:1,tmDevo:1,dark:3,psychic:7});const s=deckStats(d.list);assert.deepEqual([s.total,s.pokemon,s.trainer,s.energy,s.ace],[60,17,33,10,1]);
 for(const [k,set]of Object.entries({ralts:'CSV2C',kirlia:'CSV2C',gardevoir:'CSV2C',gardevoirL1:'CSVL1C',screamTail:'CSVL2C',munkidoriCBB6:'CBB6C',frillish:'CSV10.6C',jellicent:'CSV10.6C'}))assert.equal(CARDS[k].set,set);assert.equal(CARDS.kirlia.ability,null);assert.equal(CARDS.secretbox.ace,true);assert.match(cardAddError({gardevoir:3,gardevoirL1:1},'gardevoir'),/同名/);
});
test('Gardevoir migration preserves seven saved presets, drafts, assignments and active game',()=>{
 const old=initialCollection();old.decks=old.decks.filter(d=>d.id!=='preset-gardevoir');old.decks[6].name='我的自爆多龙';old.decks.push({id:'mine',name:'我的草稿',list:{gardevoir:1}});old.selected=['mine','preset-selfdestruct-dragapult'];const g=battle(),state=structuredClone(g.s),next=normalizeCollection(old);assert.deepEqual(next.selected,old.selected);assert.deepEqual(next.decks.slice(0,old.decks.length).map(d=>[d.id,d.name,d.list]),old.decks.map(d=>[d.id,d.name,d.list]));assert.equal(next.decks.length,DECKS.length+1);assert.equal(normalizeCollection(next).decks.length,next.decks.length);assert.deepEqual(g.s,state);
});
test('Psychic Embrace is unlimited for both Gardevoir prints, recovers only basic Psychic and adds two counters each time',async()=>{
 for(const key of ['gardevoir','gardevoirL1']){const g=embraceGame(key),p=g.p(),target=p.bench[0],before=count(g);for(let n=0;n<4;n++)await embrace(g,target,async s=>{if(s.title.includes('选择附能'))return [target.id];assert.ok(s.options.every(o=>o.card.key==='psychic'));return first(s);});assert.equal(target.damage,80);assert.equal(target.energies.length,4);assert.equal(p.flags.energy,undefined);assert.deepEqual(p.discard.map(c=>c.key),['dark','luminous']);assert.equal(g.s.current,0);assert.equal(count(g),before);}
});
test('Psychic Embrace filters non-Psychic and lethal targets, allows only HP strictly above 20',()=>{
 const g=embraceGame(),p=g.p(),scream=p.bench[0];p.bench.push(g.makeMon(card('charizard')),g.makeMon(card('munkidoriCBB6')));scream.damage=70;assert.ok(!g.psychicEmbraceTargets().includes(scream));assert.ok(!g.psychicEmbraceTargets().includes(p.bench[1]));scream.damage=60;assert.ok(g.psychicEmbraceTargets().includes(scream));p.active.damage=290;p.bench[2].damage=90;scream.damage=70;assert.throws(()=>g.check({type:'ability',id:p.active.id}),/必须仍有HP/);
});
test('Psychic Embrace can use Bravery Charm increased HP and cannot self-KO through attack protection',async()=>{
 const g=embraceGame(),target=g.p().bench[0];target.tool=card('braveryCharm');target.damage=110;await embrace(g,target);assert.equal(target.damage,130);assert.equal(g.maxHP(target),140);assert.ok(!g.psychicEmbraceTargets().includes(target));target.energies.push(card('mist'));assert.ok(!g.psychicEmbraceTargets().includes(target));g.s.stadium={card:card('jamming'),owner:1};assert.ok(!g.psychicEmbraceTargets().includes(target));
});
test('Psychic Embrace permits self-attachment, normal attachment and reuse between Adrena-Brain actions',async()=>{
 const g=embraceGame(),p=g.p(),target=p.bench[0],mon=g.makeMon(card('munkidoriCBB6'));mon.energies=[card('dark')];p.bench.push(mon);await embrace(g,target);await embrace(g,target);await g.act({type:'ability',id:mon.id},async s=>s.title.includes('数量')?['3']:s.title.includes('对方')?[g.opp().active.id]:[target.id]);assert.equal(target.damage,10);await embrace(g,target);assert.equal(target.damage,30);await embrace(g,p.active);assert.equal(p.active.damage,20);assert.equal(p.active.energies.length,1);await play(g,'psychic',async()=>[target.id]);assert.equal(target.energies.length,4);assert.equal(p.flags.energy,true);
});
test('Psychic Embrace cancellation at target or discard energy preserves all zones and usage',async()=>{
 for(const step of [0,1]){const g=embraceGame(),before=structuredClone(g.s);let n=0;await assert.rejects(embrace(g,g.p().bench[0],async s=>n++===step?null:first(s)),ActionCancelled);assert.deepEqual(g.s,before);}
});
test('Psychic Embrace works on own first turn and newly evolved Gardevoir, but not without eligible discard',async()=>{
 const g=embraceGame();g.p().turns=1;g.s.turn=1;await embrace(g,g.p().active);assert.equal(g.p().active.energies.length,1);g.p().discard=[card('luminous'),card('dark')];assert.throws(()=>g.check({type:'ability',id:g.p().active.id}),/基本超/);
 const h=battle(),p=h.p();p.active=h.makeMon(card('kirlia'));p.active.born=1;p.discard=[card('psychic')];await play(h,'gardevoir',first);await embrace(h,p.active);assert.equal(p.active.damage,20);assert.equal(top(p.active).key,'gardevoir');
});
test('Jellicent Sea Curse blocks opponent Items and Tools only while active; attached Tools remain effective',async()=>{
 const g=battle(),p=g.p(),o=g.opp();o.active=g.makeMon(card('jellicent'));p.active.tool=card('balloon');assert.equal(g.toolKey(p.active),'balloon');for(const key of ['nest','ultra','secretbox','braveryCharm','tm']){const c=card(key);p.hand=[c,card('fire'),card('fire'),card('fire')];assert.throws(()=>g.check({type:'play',id:c.id}),/海之咒术/,key);}for(const key of ['psychic','arven','artazon','frillish']){const c=card(key);p.hand=[c];assert.doesNotThrow(()=>g.check({type:'play',id:c.id}),key);}g.s.stadium={card:card('jamming'),owner:1};p.hand=[card('nest')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/海之咒术/);o.bench=[g.makeMon(card('bloodmoon'))];g.switchTo(o,o.bench[0].id);assert.doesNotThrow(()=>g.check({type:'play',id:p.hand[0].id}));
});
test('Sea Curse does not restrict own side and stops immediately after Jellicent leaves play',()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('jellicent'));p.hand=[card('braveryCharm')];assert.doesNotThrow(()=>g.check({type:'play',id:p.hand[0].id}));o.active=g.makeMon(card('jellicent'));assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/海之咒术/);o.active=g.makeMon(card('frillish'));assert.doesNotThrow(()=>g.check({type:'play',id:p.hand[0].id}));
});
test('Frillish Sea Shadow locks Items for next opponent turn, permits Tools, and expires',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('frillish'));p.active.energies=[card('psychic')];await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,20);const item=card('nest'),tool=card('balloon');o.hand=[item,tool];assert.throws(()=>g.check({type:'play',id:item.id}),/物品封锁/);assert.doesNotThrow(()=>g.check({type:'play',id:tool.id}));await g.act({type:'end'},first);await g.act({type:'end'},first);assert.doesNotThrow(()=>g.check({type:'play',id:item.id}));
});
test('Kirlia Psychic is 60 plus 20 per Energy, including two units from one Neo Upper',()=>{
 const g=battle();g.p().active=g.makeMon(card('kirlia'));g.opp().active=g.makeMon(card('gardevoir'));g.opp().active.energies=[card('neoUpper'),card('psychic')];assert.equal(g.attackBase(g.p().active,top(g.p().active).attacks[1]).damage,120);assert.equal(g.previewAttack(1).targets[0].damage,120);assert.equal(g.previewAttack(0).targets[0].damage,30);
});
test('Scream Tail preview and actual attack select any target, use own counters and apply bench protection',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('screamTail'));p.active.damage=60;p.active.energies=[card('psychic'),card('dark')];p.active.tool=card('vitality');const target=g.makeMon(card('munkidori'));o.bench=[target];let preview=g.previewAttack(1);assert.equal(preview.targets.length,2);assert.equal(preview.targets[0].damage,130);assert.equal(preview.targets[1].damage,120);o.bench.push(g.makeMon(card('shaymin')));assert.equal(g.previewAttack(1).targets[1].damage,0);o.bench.pop();target.damage=0;await g.act({type:'attack',index:1},async s=>s.title.includes('凶暴吼叫')?[target.id]:first(s));assert.ok(o.discard.some(c=>c.key==='munkidori'));assert.equal(p.prizes.length,5);assert.equal(g.s.current,1);
});
test('Scream Tail cannot damage a protected bench but active weakness and resistance still apply',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('screamTail'));p.active.damage=40;p.active.energies=[card('psychic'),card('dark')];o.active=g.makeMon(card('hawlucha'));const tera=g.makeMon(card('charizard'));o.bench=[tera];assert.equal(g.previewAttack(1).targets[0].damage,160);assert.equal(g.previewAttack(1).targets[1].damage,0);await g.act({type:'attack',index:1},async s=>s.title.includes('凶暴吼叫')?[tera.id]:first(s));assert.equal(tera.damage,0);assert.equal(o.active.damage,0);
});
test('Scream Tail zero counters gives zero damage; copied Roaring Scream uses Mew own counters',async()=>{
 const g=battle();g.p().active=g.makeMon(card('screamTail'));g.p().active.tool=card('vitality');assert.ok(g.previewAttack(1).targets.every(t=>t.damage===0));g.p().active=g.makeMon(card('mew'));g.p().active.damage=30;g.p().active.energies=['dark','psychic','psychic'].map(card);g.opp().active=g.makeMon(card('screamTail'));g.opp().active.damage=70;assert.equal(g.previewAttack(0,null,1).targets[0].damage,60);await g.act({type:'attack',index:0,copyIndex:1},first);assert.ok(g.opp().discard.some(c=>c.key==='screamTail'));
});
test('Jellicent Power Press needs four energy units for 80 bonus and supports Neo Upper counted by provider',()=>{
 const g=battle(),m=g.makeMon(card('jellicent'));g.p().active=m;for(const n of [2,3,4,5]){m.energies=Array.from({length:n},()=>card('psychic'));assert.equal(g.previewAttack(0).targets[0].damage,n>=4?160:80);}m.energies=[card('neoUpper'),card('psychic'),card('psychic')];assert.equal(g.previewAttack(0).targets[0].damage,80);
 // A Stage 2 copying the effect is not currently in the pool; count API is still used consistently.
 m.energies.push(card('dark'));assert.equal(g.previewAttack(0).targets[0].damage,160);
});
test('Miracle Force cures confusion after successful attack, but failed confusion keeps it and cannot bypass paralysis',async()=>{
 const g=embraceGame(),p=g.p();p.active.energies=['psychic','psychic','dark'].map(card);p.active.status='confused';g.rng=()=>.1;await g.act({type:'attack',index:0},first);assert.equal(p.active.status,null);assert.equal(g.p(1).active.damage,190);
 const h=embraceGame(),q=h.p();q.active.energies=['psychic','psychic','dark'].map(card);q.active.status='confused';h.rng=()=>.9;await h.act({type:'attack',index:0},first);assert.equal(q.active.status,'confused');assert.equal(q.active.damage,30);assert.equal(h.p().active.damage,0);q.active.status='paralyzed';h.s.current=0;assert.throws(()=>h.check({type:'attack',index:0}),/麻痹/);
});
test('Gardevoir and Jellicent evolve normally or by TM, retaining damage, Energy and Tools',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('frillish'));p.active=m;m.born=1;m.damage=20;m.energies=[card('psychic')];m.tool=card('balloon');await play(g,'jellicent',first);assert.equal(m.damage,20);assert.equal(m.energies.length,1);assert.equal(m.tool.key,'balloon');
 const h=battle();h.p().active=h.makeMon(card('mew'));h.p().active.tool=card('tm');h.p().active.energies=[card('dark')];h.p().bench=[h.makeMon(card('kirlia'))];h.p().deck=[card('gardevoirL1'),...h.p().deck];await h.act({type:'attack',index:99},full);assert.equal(top(h.p(0).bench[0]).key,'gardevoirL1');assert.equal(h.s.current,1);
});
test('online Psychic Embrace routes private discard selection, rejects noneligible target and remains reusable',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code),g=embraceGame();r.game=g;r.phase='battle';const target=g.p().bench[0],action={type:'ability',id:g.p().active.id};rooms.action(r,0,action,r.revision);let c=rooms.view(r,0).choice;assert.equal(rooms.view(r,1).choice,null);assert.equal(c.options[1].field.zone,'bench');assert.throws(()=>rooms.answer(r,0,c.id,['forged']),/目标/);rooms.answer(r,0,c.id,[c.options.find(o=>o.mon.id===target.id).id]);await new Promise(setImmediate);c=rooms.view(r,0).choice;assert.ok(c.options.every(o=>o.card.key==='psychic'));rooms.answer(r,0,c.id,[c.options[0].id]);await r.task;assert.equal(target.damage,20);assert.equal(rooms.view(r,1).state.players[0].bench[0].energies.length,1);assert.doesNotThrow(()=>g.check(action));
});
