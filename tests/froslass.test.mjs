import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,top,inPlay,RuleError} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {validateDeck,deckStats,normalizeCollection,initialCollection} from '../dist/decks.js';
let uid=90000;const card=key=>({key,id:`frost-${uid++}`});
const first=async spec=>spec.options.slice(0,spec.min).map(o=>o.id);
const full=async spec=>spec.options.slice(0,spec.max).map(o=>o.id);
function battle(){let seed=31;const g=new Game(null,()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0,[DECKS[3],DECKS[0]]);Object.assign(g.s,{phase:'play',turn:5,current:0});for(const p of g.s.players){p.active=g.makeMon(card('munkidoriCSV8'));p.bench=[];p.hand=[];p.discard=[];p.deck=Array.from({length:20},()=>card('dark'));p.prizes=Array.from({length:6},()=>card('dark'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
function evolved(g,keys){const cards=keys.map(card),m=g.makeMon(cards[0]);m.stack=cards;m.born=1;return m;}

test('Froslass screenshot preset is exactly 60 cards with 19 Pokemon, 32 Trainers and 9 Energy',()=>{
 const d=DECKS[3];assert.equal(d.id,'preset-froslass');assert.equal(validateDeck(d).valid,true);
 assert.deepEqual(d.list,{budew:1,maractus:1,snorunt:3,froslass:2,munkidoriCSV8:4,marnieImpidimp:3,marnieMorgrem:2,marnieGrimmsnarl:2,bloodmoon:1,arven:4,iono:3,boss:3,lillie:4,spikemuth:3,nest:1,candy:1,catcher:2,rod:1,poffin:1,secretbox:1,stretcher:2,pad:2,balloon:1,tmTurbo:1,tm:1,tmDevo:1,dark:9});
 const s=deckStats(d.list);assert.deepEqual([s.pokemon,s.trainer,s.energy,s.total,s.ace],[19,32,9,60,1]);
 for(const k of ['marnieImpidimp','marnieMorgrem','marnieGrimmsnarl','maractus'])assert.equal(CARDS[k].set,'CSV10C');assert.equal(CARDS.snorunt.set,'CSV6C');assert.equal(CARDS.froslass.set,'CSV7C');assert.equal(CARDS.bloodmoon.set,'CSV8C');
});
test('new Froslass deck migrates once while preserving edited decks and both player selections',()=>{
 const c=initialCollection();c.decks=c.decks.filter(d=>d.id!=='preset-froslass');c.decks[0].name='我的喷火龙';c.selected=['preset-dragapult','preset-festival'];const old=structuredClone(c);
 const next=normalizeCollection(c);assert.deepEqual(next.selected,old.selected);assert.deepEqual(next.decks.slice(0,old.decks.length).map(d=>({id:d.id,name:d.name,list:d.list})),old.decks.map(d=>({id:d.id,name:d.name,list:d.list})));assert.equal(next.decks.length,DECKS.length);assert.deepEqual(normalizeCollection(next).decks.map(d=>d.list),next.decks.map(d=>d.list));
});
test('Freezing Shroud stacks from both fields at each checkup and ignores attack-effect protections',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.bench=[g.makeMon(card('froslass'))];o.bench=[g.makeMon(card('froslass')),g.makeMon(card('rabsca')),g.makeMon(card('snorunt'))];o.active.energies=[card('mist')];
 await g.act({type:'end'},first);assert.equal(p.active.damage,20);assert.equal(o.active.damage,20);assert.equal(o.bench[1].damage,20);assert.equal(o.bench[2].damage,0);assert.equal(p.bench[0].damage,0);assert.equal(o.bench[0].damage,0);
 await g.act({type:'end'},first);assert.equal(p.active.damage,40);assert.equal(o.active.damage,40);
});
test('checkup KOs award prizes before next draw without enabling last-opponent-turn KO abilities',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.bench=[g.makeMon(card('froslass'))];o.active.damage=100;const replacement=g.makeMon(card('fezCSV8'));o.bench=[replacement];
 await g.act({type:'end'},first);assert.equal(p.prizes.length,5);assert.equal(o.active.id,replacement.id);assert.equal(o.active.damage,10);assert.equal(o.lastKO,false);assert.equal(o.lastDamageKO,false);
 assert.throws(()=>g.check({type:'ability',id:replacement.id}),/上个对手回合/);assert.ok(g.s.logs.some(l=>l.text.includes('昏厥（宝可梦检查）')));
});
test('checkup simultaneous last-prize victories are a tie, not an attacker victory',async()=>{
 const g=battle();for(const p of g.s.players){p.active.damage=100;p.bench=[g.makeMon(card('froslass'))];p.prizes=[card('dark')];}
 await g.act({type:'end'},first);assert.equal(g.s.phase,'finished');assert.equal(g.s.winner,'tie');
});
test('Festival first hit does not run checkup; its second hit runs it once',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.energies=[card('grass')];p.bench=[g.makeMon(card('froslass'))];g.s.stadium={card:card('grounds'),owner:0,usedTurn:-1};
 await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,20);assert.equal(p.active.damage,0);assert.equal(p.flags.combo,true);
 await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,50);assert.equal(p.active.damage,10);
});
test('Punk Up attaches up to five dark Energy only to Marnie Pokemon when evolved from hand',async()=>{
 const g=battle(),p=g.p(),m=evolved(g,['marnieImpidimp','marnieMorgrem']);p.bench=[m];const c=card('marnieGrimmsnarl');p.hand=[c];let attachments=0;
 await g.act({type:'play',id:c.id},async spec=>{if(spec.title.includes('附着给')){attachments++;assert.deepEqual(spec.options.map(o=>o.id),[m.id]);return [m.id];}return full(spec);});
 assert.equal(m.energies.length,5);assert.equal(attachments,5);assert.equal(p.active.energies.length,0);assert.equal(p.flags.energy,undefined);
});
test('Rare Candy triggers Punk Up while TM Evolution never triggers it',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('marnieImpidimp'));m.born=1;p.bench=[m];p.hand=[card('candy'),card('marnieGrimmsnarl')];await g.act({type:'play',id:p.hand[0].id},async spec=>spec.title.includes('基本恶能量')?full(spec):[spec.options[0].id]);assert.equal(m.energies.length,5);
 const h=battle(),q=h.p(),bench=evolved(h,['marnieImpidimp','marnieMorgrem']);q.bench=[bench];q.active.tool=card('tm');q.active.energies=[card('dark')];q.deck.unshift(card('marnieGrimmsnarl'));await h.act({type:'attack',index:99},full);assert.equal(top(bench).name,'玛俐的长毛巨魔ex');assert.equal(bench.energies.length,0);
});
test('Shadow Bullet deals normal active damage and exactly 30 bench damage without belt bonuses',async()=>{
 for(const protectedBench of [false,true]){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('marnieGrimmsnarl'));p.active.energies=[card('dark'),card('dark')];p.active.tool=card('maxbelt');o.active=g.makeMon(card('charizard'));const bench=g.makeMon(card(protectedBench?'charizard':'fezCSV8'));o.bench=[bench];const preview=g.previewAttack(0);assert.equal(preview.targets[0].damage,230);assert.equal(preview.targets[1].damage,protectedBench?0:30);await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,230);assert.equal(bench.damage,protectedBench?0:30);}
});
test('Blood Moon cost drops with opponent prizes taken and locks all attacks next own turn',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),m=g.makeMon(card('bloodmoon'));p.active=m;p.bench=[g.makeMon(card('budew'))];o.active=g.makeMon(card('charizard'));m.energies=[card('dark'),card('dark')];
 assert.throws(()=>g.check({type:'attack',index:0}),/能量不足/);o.prizes.splice(0,3);assert.equal(g.attackCost(m,top(m).attacks[0]),'CC');await g.act({type:'attack',index:0},first);assert.equal(o.active.damage,240);
 await g.act({type:'end'},first);assert.throws(()=>g.check({type:'attack',index:0}),/血月/);g.switchTo(p,p.bench[0].id);assert.equal(m.attackBlockedTurn,undefined);g.switchTo(p,m.id);assert.doesNotThrow(()=>g.check({type:'attack',index:0}));
 const h=battle();h.p().active=h.makeMon(card('bloodmoon'));h.opp().prizes=[card('dark')];assert.equal(h.attackCost(h.p().active,top(h.p().active).attacks[0]),'');assert.doesNotThrow(()=>h.check({type:'attack',index:0}));
});
test('Maractus retaliates only for active attack-damage KOs and its counters are not attack damage',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('charizard'));p.active.energies=[card('fire'),card('fire')];p.active.damage=300;p.bench=[g.makeMon(card('budew'))];o.active=g.makeMon(card('maractus'));o.bench=[g.makeMon(card('snorunt'))];await g.act({type:'attack',index:0},first);assert.equal(p.prizes.length,5);assert.equal(o.prizes.length,4);assert.equal(p.damageKoTurn,undefined);assert.equal(o.damageKoTurn,5);
 const h=battle(),q=h.p(),r=h.opp();q.active=g.makeMon(card('fezCSV8'));q.active.energies=[card('dark'),card('dark'),card('dark')];const bench=h.makeMon(card('maractus'));bench.damage=10;r.bench=[bench];await h.act({type:'attack',index:0},async spec=>spec.title.includes('残忍箭矢')?[bench.id]:first(spec));assert.equal(q.active.damage,0);
});
test('Maractus Corner blocks retreat but a switching effect clears the restriction',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('maractus'));p.active.energies=[card('dark')];o.active.energies=[card('dark')];const m=g.makeMon(card('snorunt'));o.bench=[m];await g.act({type:'attack',index:0},first);assert.throws(()=>g.check({type:'retreat'}),/穷追不舍/);const original=o.active;await play(g,'jet',async()=>[m.id]);assert.equal(original.retreatBlockedTurn,undefined);
});
test('Snorunt Ice Shard adds 30 only against Fighting Pokemon',()=>{const g=battle(),m=g.makeMon(card('snorunt'));g.p().active=m;g.opp().active=g.makeMon(card('hawlucha'));assert.equal(g.previewAttack(0).baseLabel,'冰砾：10＋对手为斗属性30');assert.equal(g.previewAttack(0).targets[0].damage,40);g.opp().active=g.makeMon(card('budew'));assert.equal(g.previewAttack(0).targets[0].damage,10);});
test('Secret Box pays three other cards, allows cancelling cost, and retrieves four distinct categories',async()=>{
 const g=battle(),p=g.p(),c=card('secretbox');p.hand=[c,card('dark'),card('dark'),card('dark')];p.deck=[card('poffin'),card('tmTurbo'),card('arven'),card('spikemuth'),card('dark')];const snapshot=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async()=>null),RuleError);assert.deepEqual(g.s,snapshot);await g.act({type:'play',id:c.id},full);assert.equal(g.p().discard.length,4);assert.deepEqual(g.p().hand.map(c=>CARDS[c.key].kind),['item','tool','supporter','stadium']);assert.equal(g.p().flags.supporter,undefined);
});
test('Nest Ball places basic ex directly on bench and never triggers hand-entry abilities',async()=>{
 const g=battle(),p=g.p();g.opp().bench=[g.makeMon(card('budew'))];p.deck=[card('bloodmoon'),card('hawlucha')];await play(g,'nest',async spec=>[spec.options[0].id]);assert.equal(top(p.bench[0]).name,'月月熊 赫月ex');await play(g,'nest',full);assert.equal(g.opp().bench[0].damage,0);assert.equal(p.bench.length,2);
});
test('Spikemuth Gym is usable once per player turn and searches only Marnie Pokemon',async()=>{
 const g=battle(),p=g.p();g.s.stadium={card:card('spikemuth'),owner:0,usedTurn:-1};p.deck=[card('marnieImpidimp'),card('marnieMorgrem'),card('munkidoriCSV8')];await g.act({type:'stadium'},async spec=>{assert.ok(spec.options.every(o=>CARDS[o.card.key].marnie));return full(spec);});assert.equal(p.hand.length,1);assert.throws(()=>g.check({type:'stadium'}),/已经使用/);await g.act({type:'end'},first);g.p().deck.unshift(card('marnieImpidimp'));await g.act({type:'stadium'},full);assert.equal(g.p().hand.length,2);
});
test('Turbo Energize attaches only basic Energy to bench, then discards the TM and ends turn',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('budew'));p.active.energies=[card('dark')];p.active.tool=card('tmTurbo');const m=g.makeMon(card('marnieImpidimp'));p.bench=[m];p.deck=[card('jet'),card('dark'),card('fire')];
 await g.act({type:'attack',index:99},async spec=>{if(spec.title.includes('哪只备战')){assert.deepEqual(spec.options.map(o=>o.id),[m.id]);return [m.id];}return full(spec);});assert.deepEqual(m.energies.map(c=>c.key),['dark','fire']);assert.equal(p.flags.energy,undefined);assert.equal(p.active.tool,null);assert.equal(g.s.current,1);
});
test('Devolution keeps Energy and damage, returns the top card, respects Mist and veil, and resolves KOs',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.tool=card('tmDevo');p.active.energies=[card('dark')];o.active=evolved(g,['charmander','charmeleon','charizard']);o.active.damage=80;o.active.energies=[card('fire'),card('fire')];o.active.tool=card('brave');
 const ko=evolved(g,['marnieImpidimp','marnieMorgrem','marnieGrimmsnarl']);ko.damage=110;const mist=evolved(g,['pidgey','pidgeotto','pidgeot']);mist.energies=[card('mist')];const veil=evolved(g,['charmander','charmeleon']);o.bench=[ko,mist,veil];
 await g.act({type:'attack',index:99},first);assert.equal(top(o.active).name,'火恐龙');assert.equal(o.active.damage,80);assert.equal(o.active.energies.length,2);assert.equal(o.active.tool.key,'brave');assert.equal(mist.stack.length,3);assert.equal(veil.stack.length,2);assert.ok(o.hand.some(c=>c.key==='charizard'));assert.ok(o.hand.some(c=>c.key==='marnieGrimmsnarl'));assert.equal(p.prizes.length,5);assert.equal(o.lastDamageKO,false);
});
test('Devolution snapshots Sphere Shield before an active Rabsca devolves',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.tool=card('tmDevo');p.active.energies=[card('dark')];o.active=evolved(g,['rellor','rabsca']);const bench=evolved(g,['marnieImpidimp','marnieMorgrem','marnieGrimmsnarl']);o.bench=[bench];
 await g.act({type:'attack',index:99},first);assert.equal(top(o.active).name,'虫滚泥');assert.equal(bench.stack.length,3);assert.equal(top(bench).name,'玛俐的长毛巨魔ex');assert.deepEqual(o.hand.filter(c=>['rabsca','marnieGrimmsnarl'].includes(c.key)).map(c=>c.key),['rabsca']);
});
test('Jamming Tower suppresses both new TMs and prevents their end-turn discard',async()=>{
 for(const key of ['tmTurbo','tmDevo']){const g=battle(),p=g.p();p.active.tool=card(key);p.active.energies=[card('dark')];p.bench=[g.makeMon(card('budew'))];g.opp().active=evolved(g,['charmander','charmeleon']);g.s.stadium={card:card('jamming'),owner:1};assert.throws(()=>g.check({type:'attack',index:99}),/阻碍之塔/);await g.act({type:'end'},first);assert.equal(p.active.tool.key,key);}
});
