import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,top,inPlay,ActionCancelled} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {deckStats,validateDeck,initialCollection,normalizeCollection} from '../dist/decks.js';
import {Rooms} from '../server/rooms.mjs';
let uid=260000;const card=key=>({key,id:`n-${uid++}`});
const first=async s=>s.options.slice(0,s.min).map(o=>o.id),full=async s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){let seed=66;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0,[DECKS[8],DECKS[0]]);Object.assign(g.s,{phase:'play',current:0,turn:5});for(const p of g.s.players){p.active=g.makeMon(card('bloodmoon'));p.bench=[];p.hand=[];p.deck=Array.from({length:20},()=>card('dark'));p.discard=[];p.prizes=Array.from({length:6},()=>card('dark'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
function count(g){return g.s.players.reduce((s,p)=>s+p.hand.length+p.deck.length+p.prizes.length+p.discard.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+!!m.tool,0),0)+!!g.s.stadium;}
function nightGame(){const g=battle(),p=g.p();p.active=g.makeMon(card('nZoroark'));p.active.energies=[card('dark'),card('dark')];p.bench=[g.makeMon(card('nDarmanitan')),g.makeMon(card('nReshiram'))];return g;}
const nightId=(g,key,effect)=>g.nightOptions().find(a=>a.sourceName===CARDS[key].name&&(effect===undefined||a.effect===effect)).id;

test('N Zoroark matches screenshot 18/34/8, four Zoroark, two Reshiram and singleton Secret Box',()=>{
 const d=DECKS[8];assert.equal(d.id,'preset-n-zoroark');assert.equal(validateDeck(d).valid,true);assert.deepEqual(d.list,{budew:1,nDarumaka:2,nDarmanitan:2,munkidori95:1,fezCSV8:1,nZorua:4,nZoroark:4,nReshiram:2,bloodmoon:1,iono:2,boss:2,turo:2,cilan:2,blackbelt:1,hilda:1,lillie:4,artazon:1,nCastle:2,palPad:1,catcher:2,ultra:1,picnic:1,poffin:4,secretbox:1,stretcher:2,nPP:2,pad:1,defiance:1,hourglass:1,dark:6,reversal:2});const s=deckStats(d.list);assert.deepEqual([s.total,s.pokemon,s.trainer,s.energy,s.ace],[60,18,34,8,1]);assert.equal(CARDS.munkidori95.set,'CSV9.5C');for(const k of ['nDarumaka','nDarmanitan','nZorua','nZoroark','nReshiram']){assert.equal(CARDS[k].set,'CSV10C');assert.equal(CARDS[k].n,true);}
});
test('new N preset migrates once while preserving previous eight edits, custom drafts and selections',()=>{
 const old=initialCollection();old.decks=old.decks.filter(d=>d.id!=='preset-n-zoroark');old.decks[7].name='我的沙奈朵';old.decks.push({id:'mine',name:'草稿',list:{nZorua:1}});old.selected=['mine','preset-gardevoir'];const g=battle(),state=structuredClone(g.s),next=normalizeCollection(old);assert.deepEqual(next.selected,old.selected);assert.deepEqual(next.decks.slice(0,old.decks.length).map(d=>[d.id,d.name,d.list]),old.decks.map(d=>[d.id,d.name,d.list]));assert.equal(next.decks.length,DECKS.length+1);assert.equal(normalizeCollection(next).decks.length,next.decks.length);assert.deepEqual(g.s,state);
});
test('Trade discards chosen hand card, draws two per individual Zoroark, and permits one-card deck',async()=>{
 const g=nightGame(),p=g.p(),second=g.makeMon(card('nZoroark'));p.bench.push(second);p.hand=[card('reversal')];const before=count(g);await g.act({type:'ability',id:p.active.id},first);assert.equal(p.hand.length,2);assert.equal(p.discard[0].key,'reversal');assert.throws(()=>g.check({type:'ability',id:p.active.id}),/已经/);p.deck=[card('fire')];await g.act({type:'ability',id:second.id},first);assert.equal(p.hand.length,2);assert.equal(p.deck.length,0);assert.equal(g.s.phase,'play');assert.equal(count(g),before-17);
});
test('Trade refuses empty hand/deck and cancellation before discarding restores usage and all cards',async()=>{
 const g=nightGame(),p=g.p();assert.throws(()=>g.check({type:'ability',id:p.active.id}),/手牌/);p.hand=[card('dark')];p.deck=[];assert.throws(()=>g.check({type:'ability',id:p.active.id}),/牌库/);p.deck=[card('fire')];const before=structuredClone(g.s);await assert.rejects(g.act({type:'ability',id:p.active.id},async()=>null),ActionCancelled);assert.deepEqual(g.s,before);
});
test('Night Joker selects only current own benched N Pokemon printed attacks and ignores their energy costs',async()=>{
 const g=nightGame(),p=g.p();p.bench.push(g.makeMon(card('charizard')),g.makeMon(card('nZoroark')));assert.equal(g.nightOptions().length,4);assert.ok(g.nightChoices().every(o=>o.field.zone==='bench'&&o.label.includes('N的')));const id=nightId(g,'nReshiram','');assert.doesNotThrow(()=>g.check({type:'attack',index:0,nightId:id}));assert.equal(g.previewAttack(0,null,null,id).targets[0].damage,170);await g.act({type:'attack',index:0,nightId:id},first);assert.equal(g.p(1).active.damage,170);assert.equal(p.bench[1].energies.length,0);assert.equal(p.active.energies.length,2);
});
test('Night Joker damage uses user counters and Dark weakness, not benched Reshiram damage or Dragon type',async()=>{
 const g=nightGame(),p=g.p(),o=g.opp();p.active.damage=60;p.bench[1].damage=10;o.active=g.makeMon(card('munkidori'));o.bench=[g.makeMon(card('bloodmoon'))];p.active.tool=card('defiance');o.prizes.pop();const id=nightId(g,'nReshiram','rage20');assert.equal(g.previewAttack(0,null,null,id).targets[0].damage,300);await g.act({type:'attack',index:0,nightId:id},first);assert.equal(p.prizes.length,5);assert.ok(o.discard.some(c=>c.key==='munkidori'));assert.equal(p.bench[1].damage,10);
});
test('Night Joker rejects wrong source, stale source, a foreign attack or inadequate own energy',()=>{
 const g=nightGame(),p=g.p();assert.throws(()=>g.check({type:'attack',index:0,nightId:'forged/1'}),/备战区/);const id=nightId(g,'nReshiram','rage20');p.bench.splice(1,1);assert.throws(()=>g.check({type:'attack',index:0,nightId:id}),/备战区/);p.active.energies=[card('reversal')];g.opp().prizes.pop();assert.throws(()=>g.check({type:'attack',index:0}),/能量/);p.active.energies=[card('dark'),card('dark')];p.bench=[];assert.throws(()=>g.check({type:'attack',index:0}),/N的宝可梦/);
});
test('Night Joker can choose its attack through a private pending selector when not preselected',async()=>{
 const g=nightGame(),id=nightId(g,'nDarmanitan','backdraft');g.opp().discard=[card('fire'),card('dark'),card('jet')];await g.act({type:'attack',index:0},async s=>{assert.match(s.title,/暗夜王牌/);assert.equal(s.owner,0);return [id];});assert.equal(g.p(1).active.damage,60);
});
test('Backdraft counts only opposing basic Energy cards, not special units or own discard',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('nDarmanitan'));p.active.energies=[card('dark'),card('dark')];g.opp().discard=['fire','dark','reversal','neoUpper'].map(card);p.discard=Array.from({length:7},()=>card('dark'));assert.equal(g.previewAttack(0).targets[0].damage,60);await g.act({type:'attack',index:0},first);assert.equal(g.p(1).active.damage,60);
});
test('Fire Cannon borrowed by Zoroark discards user Energy only and hits active plus exactly one bench',async()=>{
 const g=nightGame(),p=g.p(),o=g.opp();p.bench[0].energies=[card('fire')];const victim=g.makeMon(card('munkidori'));o.bench=[victim,g.makeMon(card('bloodmoon'))];const before=count(g),id=nightId(g,'nDarmanitan','fireCannon'),preview=g.previewAttack(0,null,null,id);assert.deepEqual(preview.targets.map(t=>t.damage),[90,90,90]);await g.act({type:'attack',index:0,nightId:id},async s=>s.title.includes('加农炮')?[victim.id]:first(s));assert.equal(p.active.energies.length,0);assert.equal(p.bench[0].energies.length,1);assert.equal(o.active.damage,90);assert.equal(victim.damage,90);assert.equal(o.bench[1].damage,0);assert.equal(p.discard.length,2);assert.equal(count(g),before);
});
test('Fire Cannon discards every Energy even with no bench or protected bench',async()=>{
 for(const protectedBench of [false,true]){const g=nightGame(),p=g.p(),o=g.opp(),id=nightId(g,'nDarmanitan','fireCannon');if(protectedBench)o.bench=[g.makeMon(card('charizard'))];await g.act({type:'attack',index:0,nightId:id},first);assert.equal(p.active.energies.length,0);assert.equal(o.active.damage,90);if(protectedBench)assert.equal(o.bench[0].damage,0);}
});
test('Mew may copy enemy Night Joker but must then borrow from its own N bench and use Mew properties',async()=>{
 const g=nightGame(),p=g.p(),o=g.opp();p.active=g.makeMon(card('mew'));p.active.energies=['psychic','dark','dark'].map(card);p.active.damage=30;o.active=g.makeMon(card('nZoroark'));o.bench=[g.makeMon(card('nReshiram'))];const id=nightId(g,'nReshiram','rage20');assert.doesNotThrow(()=>g.check({type:'attack',index:0,copyIndex:0,nightId:id}));assert.equal(g.previewAttack(0,null,0,id).targets[0].damage,60);await g.act({type:'attack',index:0,copyIndex:0,nightId:id},first);assert.equal(o.active.damage,60);const h=battle();h.p().active=h.makeMon(card('mew'));h.p().active.energies=['dark','dark','dark'].map(card);h.opp().active=h.makeMon(card('nZoroark'));assert.throws(()=>h.check({type:'attack',index:0}),/复制/);
});
test('N Castle removes both players N retreat cost, including N basics, but not ordinary Pokemon',()=>{
 const g=nightGame(),p=g.p(),o=g.opp();o.active=g.makeMon(card('nDarmanitan'));g.s.stadium={card:card('nCastle'),owner:1};assert.equal(g.retreatCost(p.active),0);assert.equal(g.retreatCost(o.active),0);assert.equal(g.retreatCost(p.bench[1]),0);o.bench=[g.makeMon(card('munkidori'))];assert.equal(g.retreatCost(o.bench[0]),1);g.s.stadium={card:card('jamming'),owner:0};assert.equal(g.retreatCost(p.active),2);
});
test('Reversal supplies three arbitrary units only for non-rule Evolution when prizes are behind, updates dynamically',()=>{
 const g=nightGame(),p=g.p(),m=p.bench[0];m.energies=[card('reversal')];assert.equal(g.energyCount(m),1);g.opp().prizes.pop();assert.equal(g.energyOK(m,'RRC'),true);assert.equal(g.energyOK(m,'RRL'),true);assert.equal(g.energyOK(m,'RRCC'),false);assert.equal(g.energyCount(m),3);assert.equal(g.energyCount(structuredClone(m)),3);p.active.energies=[card('reversal')];assert.equal(g.energyCount(p.active),1);p.bench[1].energies=[card('reversal')];assert.equal(g.energyCount(p.bench[1]),1);p.prizes.pop();assert.equal(g.energyCount(m),1);p.prizes.pop();assert.equal(g.energyCount(m),1);
});
test('Reversal can pay three retreat units with one card and suppresses Luminous while Jamming does not suppress it',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('nDarmanitan'));p.active=m;m.energies=[card('reversal'),card('luminous')];p.bench=[g.makeMon(card('budew'))];g.opp().prizes.pop();g.s.stadium={card:card('jamming'),owner:1};assert.equal(g.energyProfile(m,m.energies[1]).type,'C');await g.act({type:'retreat'},async s=>s.energyCost===undefined?first(s):[s.options[0].id]);assert.equal(p.discard[0].key,'reversal');assert.equal(m.energies[0].key,'luminous');assert.equal(g.energyProfile(m,m.energies[0]).type,'*');
});
test('N PP Up attaches exactly one discarded basic to a benched N Pokemon, preserves normal quota and can cancel',async()=>{
 const g=nightGame(),p=g.p();p.discard=[card('fire'),card('reversal')];const target=p.bench[1];await play(g,'nPP',async s=>s.title.includes('哪只')?[target.id]:first(s));assert.equal(target.energies[0].key,'fire');assert.equal(p.flags.energy,undefined);assert.deepEqual(p.discard.map(c=>c.key),['reversal','nPP']);p.discard.push(card('dark'));const use=card('nPP');p.hand=[use];const before=structuredClone(g.s);let step=0;await assert.rejects(g.act({type:'play',id:use.id},async s=>step++===1?null:first(s)),ActionCancelled);assert.deepEqual(g.s,before);
});
test('N PP Up cannot target active N or ordinary bench and cannot attach special Energy',()=>{
 const g=nightGame(),p=g.p(),item=card('nPP');p.hand=[item];p.discard=[card('reversal')];assert.throws(()=>g.check({type:'play',id:item.id}),/基本能量/);p.discard=[card('dark')];p.bench=[g.makeMon(card('munkidori'))];assert.throws(()=>g.check({type:'play',id:item.id}),/备战区/);
});
test('Cilan fetches up to three Pokemon ex, reveals names and consumes supporter quota',async()=>{
 const g=nightGame(),p=g.p();p.deck=['nZoroark','bloodmoon','fezCSV8','nZorua','secretbox','fire'].map(card);await play(g,'cilan',async s=>{assert.equal(s.max,3);assert.deepEqual(s.options.map(o=>o.card.key),['nZoroark','bloodmoon','fezCSV8']);return full(s);});assert.equal(p.hand.length,3);assert.equal(p.flags.supporter,true);assert.ok(g.s.logs.some(l=>l.text.includes('检索')&&l.text.includes('N的索罗亚克ex')));
});
test('Pal Pad recovers only up to two Supporters into deck, permits partial choice and preserves normal supporter quota',async()=>{
 const g=nightGame(),p=g.p();p.discard=['cilan','boss','turo','nPP','nZorua','dark'].map(card);const before=count(g);await play(g,'palPad',async s=>{assert.ok(s.options.every(o=>def(o.card).kind==='supporter'));assert.equal(s.max,2);return [s.options[0].id];});assert.ok(p.deck.some(c=>c.key==='cilan'));assert.ok(p.discard.some(c=>c.key==='boss'));assert.equal(p.flags.supporter,undefined);assert.equal(count(g),before+1);
});
test('Defiance Band adds 30 before weakness only when behind and never adds bench damage; Jamming negates it',()=>{
 const g=nightGame(),p=g.p(),o=g.opp();p.active.tool=card('defiance');o.active=g.makeMon(card('munkidori'));assert.equal(g.calculateDamage(p.active,o.active,100).damage,200);o.prizes.pop();assert.equal(g.calculateDamage(p.active,o.active,100).damage,260);const b=g.makeMon(card('munkidori'));o.bench=[b];assert.equal(g.calculateDamage(p.active,b,90,true).damage,90);g.s.stadium={card:card('jamming'),owner:0};assert.equal(g.calculateDamage(p.active,o.active,100).damage,200);
});
test('Powerglass triggers only own active holder at end, attaches basic Energy optionally, not restricted by prize count',async()=>{
 const g=nightGame(),p=g.p();p.active.tool=card('hourglass');p.bench[0].tool=card('hourglass');p.discard=['fire','reversal'].map(card);p.flags.energy=true;const before=count(g);await g.act({type:'end'},async s=>{assert.match(s.title,/力之沙漏/);assert.deepEqual(s.options.map(o=>o.card.key),['fire']);assert.equal(s.min,0);return full(s);});assert.equal(p.active.energies.length,3);assert.equal(p.bench[0].energies.length,0);assert.equal(p.flags.energy,true);assert.equal(count(g),before);
});
test('Powerglass may reattach an Energy just discarded by Fire Cannon; Jamming suppresses trigger',async()=>{
 const g=nightGame(),p=g.p();p.active.tool=card('hourglass');await g.act({type:'attack',index:0,nightId:nightId(g,'nDarmanitan','fireCannon')},async s=>s.title.includes('力之沙漏')?full(s):first(s));assert.equal(p.active.energies.length,1);assert.equal(p.discard.length,1);const h=nightGame();h.p().active.tool=card('hourglass');h.p().discard=[card('dark')];h.s.stadium={card:card('jamming'),owner:0};await h.act({type:'end'},async()=>{assert.fail('Jamming must suppress Powerglass');});assert.equal(h.p(0).active.energies.length,2);
});
test('online Night Joker validates source choice and syncs copied damage without spending bench Energy',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code),g=nightGame();r.game=g;r.phase='battle';assert.throws(()=>rooms.action(r,0,{type:'attack',index:0,nightId:'forged'},r.revision),/备战区/);const id=nightId(g,'nReshiram','');rooms.action(r,0,{type:'attack',index:0,nightId:id},r.revision);await r.task;assert.equal(g.p(1).active.damage,170);assert.equal(rooms.view(r,1).state.players[0].bench[1].energies.length,0);
});
test('online Trade privately chooses cost, restores on cancel, and opponent never receives drawn card faces',async()=>{
 const rooms=new Rooms(),a=rooms.create();rooms.join(a.code);const r=rooms.get(a.code),g=nightGame();r.game=g;r.phase='battle';g.p().hand=[card('reversal')];const action={type:'ability',id:g.p().active.id};rooms.action(r,0,action,r.revision);let v=rooms.view(r,0);assert.equal(rooms.view(r,1).choice,null);rooms.answer(r,0,v.choice.id,null);await r.task;assert.equal(g.p().hand.length,1);assert.doesNotThrow(()=>g.check(action));rooms.action(r,0,action,r.revision);v=rooms.view(r,0);rooms.answer(r,0,v.choice.id,[v.choice.options[0].id]);await r.task;const enemy=rooms.view(r,1);assert.equal(enemy.state.players[0].hand.length,2);assert.ok(enemy.state.players[0].hand.every(c=>c.hidden));assert.equal(enemy.state.players[0].discard[0].key,'reversal');
});
