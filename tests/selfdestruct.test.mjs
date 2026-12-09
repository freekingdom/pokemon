import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,top,inPlay,ActionCancelled,energyPaymentValid} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {deckStats,validateDeck,initialCollection,normalizeCollection,cardAddError} from '../dist/decks.js';
import {Rooms} from '../server/rooms.mjs';

let uid=190000;const card=key=>({key,id:`blast-${uid++}`});
const first=async s=>s.options.slice(0,s.min).map(o=>o.id),full=async s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){let seed=73;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0,[DECKS[6],DECKS[0]]);Object.assign(g.s,{phase:'play',current:0,turn:5});for(const p of g.s.players){p.active=g.makeMon(card('bloodmoon'));p.bench=[];p.hand=[];p.deck=Array.from({length:20},()=>card('fire'));p.discard=[];p.prizes=Array.from({length:6},()=>card('psychic'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
function count(g){return g.s.players.reduce((s,p)=>s+p.hand.length+p.deck.length+p.prizes.length+p.discard.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+!!m.tool,0),0)+!!g.s.stadium;}

test('self-destruct Dragapult matches screenshot 23/30/7, print variants and singleton Neo Upper',()=>{
 const d=DECKS[6];assert.equal(d.id,'preset-selfdestruct-dragapult');assert.equal(d.name,'自爆多龙');assert.deepEqual(d.list,{budew:2,munkidoriM2b:1,duskull:2,latias:1,dusclops:2,dusknoir:1,hawlucha95:1,fezCSV8:1,dreepyM2b:4,drakloakM2b:4,dragapult:3,bloodmoon:1,iono:4,boss:3,turo:1,hilda:1,lillie:4,jamming:2,catcher:3,ultra:3,poffin:4,stretcher:2,pad:3,fire:1,psychic:2,luminous:3,neoUpper:1});const s=deckStats(d.list);assert.deepEqual([s.total,s.pokemon,s.trainer,s.energy,s.ace],[60,23,30,7,1]);assert.equal(validateDeck(d).valid,true);
 for(const [k,set]of Object.entries({duskull:'CSV8C',dusclops:'CSV8C',dusknoir:'CSV8C',munkidoriM2b:'CSVM2bC',dreepyM2b:'CSVM2bC',drakloakM2b:'CSVM2bC',hawlucha95:'CSV9.5C',hilda:'CSV10.6C',neoUpper:'CSVM2bC',luminous:'CSVM2bC'}))assert.equal(CARDS[k].set,set);
 assert.equal(CARDS.neoUpper.ace,true);assert.match(cardAddError({dreepy:4},'dreepyM2b'),/同名/);assert.match(cardAddError({neoUpper:1},'stamp'),/ACE/);
});
test('new preset migrates once while retaining six edited decks, custom drafts, assignments and game',()=>{
 const old=initialCollection();old.decks=old.decks.filter(d=>d.id!==DECKS[6].id);old.decks[2].name='我的旧多龙';old.decks[2].list.fire=2;old.decks.push({id:'draft',name:'自建草稿',list:{duskull:1}});old.selected=['draft','preset-joltik'];const before=structuredClone(old),g=battle(),state=structuredClone(g.s),next=normalizeCollection(old);assert.deepEqual(old,before);assert.deepEqual(next.selected,old.selected);assert.deepEqual(next.decks.slice(0,old.decks.length).map(d=>[d.id,d.name,d.list]),old.decks.map(d=>[d.id,d.name,d.list]));assert.equal(next.decks.length,DECKS.length+1);assert.equal(normalizeCollection(next).decks.length,DECKS.length+1);assert.deepEqual(g.s,state);
});
test('Luminous pays one arbitrary type but never two; basic energy does not disable it',()=>{
 const g=battle(),m=g.p().active;m.energies=[card('luminous')];for(const t of 'GRWLPFDMNC')assert.equal(g.energyOK(m,t),true,t);assert.equal(g.energyOK(m,'RP'),false);m.energies.push(card('fire'));assert.equal(g.energyOK(m,'RP'),true);assert.equal(g.energyOK(m,'PP'),false);assert.equal(g.energyOK(m,'RRC'),false);assert.equal(g.energyCount(m),2);
});
test('Luminous becomes Colorless with any other special energy and recovers after removal',()=>{
 const g=battle(),m=g.p().active,l=card('luminous');for(const key of ['luminous','neoUpper','jet','mist']){m.energies=[l,card(key)];assert.equal(g.energyProfile(m,l).type,'C',key);assert.equal(g.provides(m,'D'),false,key);m.energies.pop();assert.equal(g.energyProfile(m,l).type,'*');}m.energies.push(card('dark'));assert.equal(g.energyProfile(m,l).type,'*');
});
test('Neo Upper supplies one Colorless before Stage 2, then two arbitrary energy after evolution',()=>{
 const g=battle(),m=g.makeMon(card('dreepyM2b'));g.p().active=m;m.energies=[card('neoUpper')];assert.deepEqual(g.energyPool(m),['C']);assert.equal(g.energyOK(m,'P'),false);g.evolve(m,card('drakloakM2b'));assert.equal(g.energyCount(m),1);g.evolve(m,card('dragapult'));assert.equal(g.energyOK(m,'RP'),true);assert.equal(g.energyOK(m,'RPC'),false);assert.equal(g.energyCount(m),2);g.s.stadium={card:card('jamming'),owner:1};assert.equal(g.energyOK(m,'RP'),true);m.stack.pop();assert.deepEqual(g.energyPool(m),['C']);
});
test('Neo Upper is one attachment but counts twice for opposing Psychic damage',()=>{
 const g=battle(),m=g.makeMon(card('dragapult'));g.opp().active=m;m.energies=[card('neoUpper')];g.p().active=g.makeMon(card('rabsca'));assert.equal(g.attackBase(g.p().active,top(g.p().active).attacks[0]).damage,70);m.energies.push(card('luminous'));assert.equal(g.energyCount(m),3);assert.equal(g.energyProfile(m,m.energies[1]).type,'C');
});
test('Neo Upper attachment obeys normal quota and Budew Item lock does not block Energy',async()=>{
 const g=battle();g.p().itemLockTurn=g.s.turn;await play(g,'neoUpper',first);assert.equal(g.p().active.energies[0].key,'neoUpper');assert.equal(g.p().flags.energy,true);const e=card('luminous');g.p().hand.push(e);assert.throws(()=>g.check({type:'play',id:e.id}),/只能/);
});
test('Luminous enables Adrena-Brain without Dark basics; another special energy disables it',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('munkidoriM2b'));p.bench=[m];p.active.damage=30;m.energies=[card('luminous')];await g.act({type:'ability',id:m.id},async s=>s.title.includes('数量')?['3']:s.title.includes('对方')?[g.opp().active.id]:[p.active.id]);assert.equal(p.active.damage,0);assert.equal(g.opp().active.damage,30);m.used=-1;p.active.damage=10;m.energies.push(card('jet'));assert.throws(()=>g.check({type:'ability',id:m.id}),/恶/);
});
test('Hilda reveals one evolution and any Energy, including Neo Upper; excludes Basics and Trainers',async()=>{
 const g=battle(),p=g.p();p.deck=['dreepyM2b','dusclops','neoUpper','luminous','fire','boss'].map(card);let n=0;await play(g,'hilda',async s=>{assert.equal(s.min,0);assert.equal(s.max,1);if(n++===0){assert.deepEqual(s.options.map(o=>o.card.key),['dusclops']);return full(s);}assert.deepEqual(s.options.map(o=>o.card.key),['neoUpper','luminous','fire']);return [s.options[0].id];});assert.deepEqual(p.hand.map(c=>c.key),['dusclops','neoUpper']);assert.equal(p.flags.supporter,true);assert.ok(g.s.logs.some(l=>l.text.includes('斗子展示')&&l.text.includes('彷徨夜灵')&&l.text.includes('新冲天能量')));const c=card('hilda');p.hand.push(c);assert.throws(()=>g.check({type:'play',id:c.id}),/最多使用1/);
});
test('Hilda allows category search failure, and cannot be used by first player on first turn',async()=>{
 const g=battle();g.p().deck=[card('dreepyM2b')];await play(g,'hilda',first);assert.equal(g.p().hand.length,0);assert.equal(g.p().deck.length,1);const h=battle(),c=card('hilda');h.s.turn=1;h.p().turns=1;h.p().hand=[c];assert.throws(()=>h.check({type:'play',id:c.id}),/先攻/);
});
test('Dusclops Cursed Blast puts five counters, ignores attack protection and gives opponent one prize',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),m=g.makeMon(card('dusclops')),target=g.makeMon(card('charizard'));p.bench=[m];o.bench=[target,g.makeMon(card('rabsca'))];target.energies=[card('mist')];const before=count(g);let selected=false;await g.act({type:'ability',id:m.id},async s=>{if(s.title.includes('咒怨炸弹')){selected=true;assert.deepEqual(s.options.map(x=>x.field.zone),['active','bench','bench']);assert.equal(s.canCancel,true);return [target.id];}assert.equal(s.owner,1);return first(s);});assert.equal(selected,true);assert.equal(target.damage,50);assert.equal(p.bench.length,0);assert.equal(o.prizes.length,5);assert.ok(p.discard.some(c=>c.key==='dusclops'));assert.equal(g.s.current,0);assert.equal(g.s.turn,5);assert.equal(p.flags.retreated,undefined);assert.equal(count(g),before);
});
test('Dusknoir Cursed Blast puts 13 counters and resolves both KOs/prizes/promotions without losing energy',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),m=g.makeMon(card('dusknoir'));p.active=m;p.bench=[g.makeMon(card('dragapult'))];p.bench[0].energies=[card('neoUpper')];m.stack.unshift(card('duskull'),card('dusclops'));m.energies=[card('luminous')];o.active=g.makeMon(card('munkidori'));o.bench=[g.makeMon(card('bloodmoon'))];const before=count(g),owners=[];await g.act({type:'ability',id:m.id},async s=>{owners.push(s.owner);return first(s);});assert.equal(top(p.active).key,'dragapult');assert.equal(p.active.energies[0].key,'neoUpper');assert.equal(top(o.active).key,'bloodmoon');assert.equal(p.prizes.length,5);assert.equal(o.prizes.length,5);assert.ok(owners.includes(0)&&owners.includes(1));assert.deepEqual(p.discard.map(c=>c.key).sort(),['dusknoir','duskull','dusclops','luminous'].sort());assert.equal(count(g),before);assert.equal(p.damageKoTurn,undefined);assert.equal(o.damageKoTurn,undefined);assert.equal(g.s.phase,'play');
});
test('Cursed Blast can cancel before target confirmation, restoring all zones and ability usage',async()=>{
 const g=battle(),m=g.makeMon(card('dusknoir'));g.p().bench=[m];const before=structuredClone(g.s);await assert.rejects(g.act({type:'ability',id:m.id},async()=>null),ActionCancelled);assert.deepEqual(g.s,before);
});
test('Damp on either side prevents Cursed Blast from active or bench',()=>{
 for(const owner of [0,1]){const g=battle(),m=g.makeMon(card('dusclops'));g.p().bench=[m];g.p(owner).bench.push(g.makeMon(card('psyduck')));assert.throws(()=>g.check({type:'ability',id:m.id}),/湿气/);}
});
test('Duskull Revive restores only Duskull from discard, respects bench slots, ends turn without damage',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('duskull'));p.active.energies=[card('luminous')];p.bench=Array.from({length:3},()=>g.makeMon(card('budew')));p.discard=['duskull','duskull','duskull','dusclops','budew'].map(card);const before=count(g);await g.act({type:'attack',index:0},async s=>{assert.equal(s.max,2);assert.ok(s.options.every(o=>o.card.key==='duskull'));return full(s);});assert.equal(p.bench.length,5);assert.ok(p.bench.slice(3).every(m=>top(m).key==='duskull'&&m.born===5&&m.damage===0));assert.equal(p.discard.filter(c=>c.key==='duskull').length,1);assert.equal(o.active.damage,0);assert.equal(g.s.current,1);assert.equal(count(g),before);
});
test('Duskull Revive permits zero targets even with a full bench and an empty discard',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('duskull'));p.active.energies=[card('psychic')];p.bench=Array.from({length:5},()=>g.makeMon(card('budew')));await g.act({type:'attack',index:0},first);assert.equal(p.bench.length,5);assert.equal(g.s.current,1);
});
test('Dusknoir Shadow Bind requires PPC, deals 150 and blocks retreat for opponent next turn',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dusknoir'));p.active.energies=[card('neoUpper'),card('psychic')];o.bench=[g.makeMon(card('budew'))];o.active.energies=[card('luminous'),card('fire'),card('fire')];await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,150);assert.equal(o.active.retreatBlockedTurn,g.s.turn);assert.throws(()=>g.check({type:'retreat'}),/无法撤退/);
});
test('retreat can pay two energy with one Neo Upper and three with Neo plus one basic',async()=>{
 for(const key of ['dragapult','dusknoir']){const g=battle(),p=g.p(),m=g.makeMon(card(key));p.active=m;p.bench=[g.makeMon(card('budew'))];m.energies=[card('neoUpper'),card('psychic')];const cost=g.retreatCost(m);await g.act({type:'retreat'},async s=>s.energyCost===undefined?first(s):s.options.filter(o=>cost===3||o.card.key==='neoUpper').map(o=>o.id));assert.equal(top(p.active).key,'budew');assert.equal(p.discard.length,cost===3?2:1);assert.equal(m.energies.length,cost===3?0:1);}
});
test('retreat rejects underpayment and redundant payment without mutating state',async()=>{
 const options=[{id:'double',energyUnits:2},{id:'one',energyUnits:1}];assert.equal(energyPaymentValid(options,['double'],2),true);assert.equal(energyPaymentValid(options,['one'],2),false);assert.equal(energyPaymentValid(options,['double','one'],2),false);assert.equal(energyPaymentValid(options,['double'],1),true);const g=battle(),p=g.p();p.active=g.makeMon(card('charizard'));p.active.energies=[card('neoUpper'),card('psychic')];p.bench=[g.makeMon(card('budew'))];const before=structuredClone(g.s);await assert.rejects(g.act({type:'retreat'},async s=>s.energyCost===undefined?first(s):[s.options[1].id]),/足够支付/);assert.deepEqual(g.s,before);
});
test('online retreat keeps pending choice after invalid energy payment; valid weighted payment synchronizes',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code),g=battle();r.game=g;r.phase='battle';g.p().active=g.makeMon(card('charizard'));g.p().active.energies=[card('neoUpper'),card('psychic')];g.p().bench=[g.makeMon(card('budew'))];rooms.action(r,0,{type:'retreat'},r.revision);let c=rooms.view(r,0).choice;rooms.answer(r,0,c.id,[c.options[0].id]);await new Promise(setImmediate);c=rooms.view(r,0).choice;assert.equal(c.energyCost,2);assert.deepEqual(c.options.map(o=>o.energyUnits),[2,1]);assert.throws(()=>rooms.answer(r,0,c.id,[c.options[1].id]),/足够支付/);assert.equal(rooms.view(r,0).choice.id,c.id);assert.throws(()=>rooms.answer(r,0,c.id,c.options.map(o=>o.id)),/多弃/);rooms.answer(r,0,c.id,[c.options[0].id]);await r.task;assert.equal(top(g.p().active).key,'budew');assert.deepEqual(g.p().discard.map(c=>c.key),['neoUpper']);assert.equal(rooms.view(r,1).state.players[0].bench[0].energies[0].key,'psychic');
});
test('online Cursed Blast switches private choices to opponent for prize and own promotion',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code),g=battle();r.game=g;r.phase='battle';g.p().bench=[g.makeMon(card('dusclops'))];rooms.action(r,0,{type:'ability',id:g.p().bench[0].id},r.revision);let c=rooms.view(r,0).choice;assert.match(c.title,/咒怨炸弹/);assert.equal(rooms.view(r,1).choice,null);rooms.answer(r,0,c.id,[c.options[0].id]);await new Promise(setImmediate);c=rooms.view(r,1).choice;assert.equal(c.owner,1);assert.equal(c.hidden,true);assert.equal(rooms.view(r,0).choice,null);rooms.answer(r,1,c.id,[c.options[0].id]);await r.task;assert.equal(g.opp().prizes.length,5);assert.equal(g.opp().active.damage,50);assert.equal(g.p().bench.length,0);assert.ok(rooms.view(r,0).state.players[1].hand.every(c=>c.hidden));
});
