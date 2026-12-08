import test from 'node:test';
import assert from 'node:assert/strict';
import {CARDS,DECKS} from '../dist/data.js';
import {Game,top,inPlay} from '../dist/engine.js';
import {validateDeck,deckStats,normalizeCollection,initialCollection} from '../dist/decks.js';
let uid=50000;const card=key=>({key,id:'drag-'+uid++});
const choose=async spec=>spec.options.slice(0,spec.min).map(x=>x.id);
const full=async spec=>spec.options.slice(0,spec.max).map(x=>x.id);
const last=async spec=>spec.options.slice(-spec.max).map(x=>x.id);
function rng(seed=17){return ()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296;}
function battle(){const g=new Game(null,rng());g.newGame(0,[DECKS[2],DECKS[0]]);g.s.phase='play';g.s.turn=5;g.s.current=0;for(const [i,p]of g.s.players.entries()){p.active=g.makeMon(card(i?'charizard':'dragapult'));p.bench=[];p.prizes=Array.from({length:6},()=>card('fire'));p.hand=[];p.deck=Array.from({length:20},()=>card('fire'));p.discard=[];p.turns=3;p.flags={};p.lastKO=false;p.lastDamageKO=false;}return g;}
async function play(g,key,chooser=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},chooser);return c;}
function count(g){return g.s.players.reduce((s,p)=>s+p.deck.length+p.hand.length+p.discard.length+p.prizes.length+inPlay(p).reduce((n,m)=>n+m.stack.length+m.energies.length+!!m.tool,0),0)+!!g.s.stadium;}

test('Dragapult preset matches all screenshot quantities, exact prints and 17/34/9 categories',()=>{
 const d=DECKS.find(d=>d.id==='preset-dragapult');assert.equal(validateDeck(d).valid,true);
 assert.deepEqual(d.list,{budew:2,munkidoriCSV8:2,hawlucha:1,fezCSV8:1,dreepy:4,drakloak:4,dragapult:3,iono:3,boss:3,crispin:3,lillie:4,jamming:2,catcher:2,ultra:3,hammer:3,poffin:4,stamp:1,stretcher:2,pad:4,dark:3,fire:3,psychic:3});
 const s=deckStats(d.list);assert.deepEqual([s.total,s.pokemon,s.trainer,s.energy],[60,17,34,9]);
 for(const key of ['munkidoriCSV8','fezCSV8','dreepy','drakloak'])assert.equal(CARDS[key].set,'CSV8C');assert.equal(CARDS.dragapult.set,'CSV9.5C');assert.equal(CARDS.hawlucha.set,'CSV1C');
 assert.equal(CARDS.munkidoriCSV8.ability.effect,CARDS.munkidori.ability.effect);assert.equal(CARDS.fezCSV8.ability.effect,CARDS.fez.ability.effect);
});
test('new preset migrates into existing saved collections once and never overwrites edits or choices',()=>{
 const old=initialCollection();old.decks=old.decks.slice(0,2);old.decks[0].name='我修改的喷火龙';old.decks[0].list.fire=5;old.selected=['preset-festival','preset-fire'];
 const next=normalizeCollection(old);assert.equal(next.decks.length,DECKS.length);assert.deepEqual(next.decks[0].list,old.decks[0].list);assert.equal(next.decks[0].name,old.decks[0].name);assert.deepEqual(next.selected,old.selected);
 assert.equal(normalizeCollection(next).decks.length,DECKS.length);assert.ok(next.decks.some(d=>d.id==='preset-dragapult'));
});
test('every ordered pair of all presets supports setup, turn cycling, snapshots and 120-card conservation',async()=>{
 for(const a of DECKS)for(const b of DECKS){const g=new Game(null,rng(73));g.newGame(0,[a,b]);for(let n=0;n<2;n++){const c=g.p().hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);await g.act({type:'play',id:c.id},choose);await g.act({type:'ready'},choose);}assert.equal(count(g),120);for(let n=0;n<4;n++)await g.act({type:'end'},choose);assert.equal(count(g),120);assert.equal(g.p(0).name,a.name);assert.equal(g.p(1).name,b.name);assert.deepEqual(new Game(JSON.parse(JSON.stringify(g.s))).p(0).deckList,a.list);}
});
test('Drakloak Recon Directive keeps the chosen top card private, bottoms the other without shuffling and is per Pokemon',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('drakloak'));p.deck=[card('fire'),card('psychic'),card('grass'),card('boss')];const ids=p.deck.map(c=>c.id);g.rng=()=>{throw Error('must not shuffle');};
 await g.act({type:'ability',id:p.active.id},last);assert.equal(p.hand[0].id,ids[1]);assert.deepEqual(p.deck.map(c=>c.id),[ids[2],ids[3],ids[0]]);assert.ok(!g.s.logs.slice(-2).some(l=>l.text.includes('基本超能量')));assert.throws(()=>g.check({type:'ability',id:p.active.id}),/已经/);
 const second=g.makeMon(card('drakloak'));p.bench=[second];await g.act({type:'ability',id:second.id},choose);assert.equal(p.hand.length,2);
});
test('Recon Directive works with one remaining card and is blocked with an empty deck',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('drakloak'));p.deck=[card('stamp')];await g.act({type:'ability',id:p.active.id},choose);assert.equal(p.hand[0].key,'stamp');assert.equal(p.deck.length,0);p.active.used=-1;assert.throws(()=>g.check({type:'ability',id:p.active.id}),/牌库为空/);
});
test('Crispin finds different basic Energy types, chooses one for hand, attaches the other without using the manual quota',async()=>{
 const g=battle(),p=g.p();p.deck=[card('fire'),card('fire'),card('psychic'),card('jet')];const m=g.makeMon(card('drakloak'));p.bench=[m];let turn=0;
 await play(g,'crispin',async spec=>{if(spec.title.includes('选择第')){turn++;if(turn===2)assert.ok(spec.options.every(o=>o.card.key==='psychic'));return spec.options.slice(0,1).map(o=>o.id);}if(spec.title.includes('加入手牌'))return [spec.options.find(o=>o.card.key==='psychic').id];return [m.id];});
 assert.equal(p.hand[0].key,'psychic');assert.equal(m.energies[0].key,'fire');assert.equal(p.flags.energy,undefined);assert.equal(p.flags.supporter,true);assert.equal(p.deck.some(c=>c.key==='jet'),true);
});
test('Crispin finding only one Energy puts it into hand and cannot attach it',async()=>{
 const g=battle(),p=g.p();p.deck=[card('psychic'),card('jet')];await play(g,'crispin',full);assert.deepEqual(p.hand.map(c=>c.key),['psychic']);assert.equal(p.active.energies.length,0);assert.equal(p.deck[0].key,'jet');
});
test('Crushing Hammer uses a random coin, manually targets any opposing field Energy and does nothing on tails',async()=>{
 for(const heads of [true,false]){const g=battle(),p=g.p(),o=g.opp(),m=g.makeMon(card('drakloak'));m.energies=[card('psychic'),card('mist')];o.bench=[m];g.rng=()=>heads?0.1:0.9;await play(g,'hammer',async spec=>spec.title.includes('附有能量')?[m.id]:[m.energies[1].id]);assert.equal(m.energies.length,heads?1:2);assert.equal(o.discard.filter(c=>c.key==='mist').length,heads?1:0);assert.ok(p.discard.some(c=>c.key==='hammer'));}
 const g=battle(),c=card('hammer');g.p().hand=[c];assert.throws(()=>g.check({type:'play',id:c.id}),/没有可弃掉的能量/);
});
test('Budew attacks without Energy and locks only Items for exactly the next opposing turn',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('budew'));o.active=g.makeMon(card('grookey'));o.active.energies=[card('mist')];assert.equal(CARDS.budew.attacks[0].cost,'');assert.doesNotThrow(()=>g.check({type:'attack',index:0}));await g.act({type:'attack',index:0},choose);assert.equal(o.active.damage,10);
 const item=card('poffin'),tool=card('balloon'),supporter=card('blackbelt');o.hand=[item,tool,supporter];assert.throws(()=>g.check({type:'play',id:item.id}),/痒痒花粉/);assert.doesNotThrow(()=>g.check({type:'play',id:tool.id}));assert.doesNotThrow(()=>g.check({type:'play',id:supporter.id}));await g.act({type:'end'},choose);await g.act({type:'end'},choose);assert.doesNotThrow(()=>g.check({type:'play',id:item.id}));
});
test('Flying Entry triggers only when played from hand, can affect a lone bench and bypasses attack protections',async()=>{
 for(const n of [1,2]){const g=battle(),o=g.opp();o.bench=[g.makeMon(card('rabsca')),g.makeMon(card('charizard'))].slice(0,n);o.bench[0].energies=[card('mist')];await play(g,'hawlucha',full);assert.ok(o.bench.every(m=>m.damage===10));assert.equal(o.active.damage,0);}
 const g=battle(),o=g.opp();o.bench=[g.makeMon(card('grookey'))];g.p().deck=[card('hawlucha')];await play(g,'poffin',full);assert.equal(o.bench[0].damage,0);assert.equal(top(g.p().bench[0]).name,'摔角鹰人');assert.ok(g.s.logs.some(l=>l.text.includes('从牌库直接放入备战区')));assert.ok(g.s.logs.some(l=>l.text.includes('飞身入场未触发')));
});
function counterChooser(groups){let i=0;return async spec=>{if(spec.title.includes('选择放置伤害'))return [groups[i][0]];if(spec.title.includes('分配几个'))return [String(groups[i++][1])];return choose(spec);};}
test('Phantom Dive deals ordinary active damage and manually divides exactly six counters over the bench',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('psychic')];p.active.tool=card('vitality');o.bench=[g.makeMon(card('charizard')),g.makeMon(card('fezCSV8'))];const preview=g.previewAttack(1);assert.equal(preview.targets[0].damage,210);assert.ok(preview.notes.some(n=>n.includes('6个伤害指示物')));
 await g.act({type:'attack',index:1},counterChooser([[o.bench[0].id,2],[o.bench[1].id,4]]));assert.equal(o.active.damage,210);assert.deepEqual(o.bench.map(m=>m.damage),[20,40]);assert.equal(g.s.current,1);
});
test('Phantom counters bypass Tera and Flower Veil, but Mist, Charmeleon and Rabsca block attack effects',async()=>{
 const g=battle(),o=g.opp();o.bench=['charizard','shaymin','charmeleon','pidgeot'].map(k=>g.makeMon(card(k)));o.bench[3].energies=[card('mist')];await g.phantomCounters(counterChooser(o.bench.map((m,i)=>[m.id,i<2?2:1])));assert.deepEqual(o.bench.map(m=>m.damage),[20,20,0,0]);
 o.bench=[g.makeMon(card('rabsca')),g.makeMon(card('fezCSV8'))];await g.phantomCounters(counterChooser([[o.bench[1].id,6]]));assert.equal(o.bench[1].damage,0);
});
test('counter-only KO gives a prize and Flip the Script eligibility without falsely enabling attack-damage revenge',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('psychic')];const m=g.makeMon(card('budew'));o.bench=[m];await g.act({type:'attack',index:1},counterChooser([[m.id,6]]));assert.equal(p.prizes.length,5);assert.equal(o.lastKO,true);assert.equal(o.lastDamageKO,false);assert.equal(o.active.damage,200);
});
test('Phantom Dive can take active and bench prizes together after all counters are assigned',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('psychic')];o.active.damage=150;const small=g.makeMon(card('budew'));o.bench=[small,g.makeMon(card('fezCSV8'))];await g.act({type:'attack',index:1},counterChooser([[small.id,6]]));assert.equal(p.prizes.length,3);assert.equal(top(o.active).name,'吉雉鸡ex');assert.equal(o.lastDamageKO,true);
});
test('Jamming Tower suppresses tool damage, Air Balloon and TM attacks, and effects return when removed',()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.tool=card('brave');assert.equal(g.calculateDamage(p.active,o.active,100).damage,260);g.s.stadium={card:card('jamming'),owner:1};assert.equal(g.calculateDamage(p.active,o.active,100).damage,200);assert.ok(g.calculateDamage(p.active,o.active,100).notes.some(n=>n.includes('阻碍之塔')));
 p.active=g.makeMon(card('pidgey'));p.active.tool=card('balloon');assert.equal(g.retreatCost(p.active),1);g.discardStadium();assert.equal(g.retreatCost(p.active),0);
 p.active.tool=card('tm');p.active.energies=[card('fire')];g.s.stadium={card:card('jamming'),owner:1};assert.throws(()=>g.check({type:'attack',index:99}),/阻碍之塔/);g.discardStadium();assert.doesNotThrow(()=>g.check({type:'attack',index:99}));
});
test('TM stays attached at end of turn under Jamming Tower and is discarded normally once Tower is gone',async()=>{
 const g=battle(),p=g.p();p.active.tool=card('tm');g.s.stadium={card:card('jamming'),owner:1};await g.act({type:'end'},choose);assert.equal(p.active.tool.key,'tm');g.discardStadium();await g.act({type:'end'},choose);await g.act({type:'end'},choose);assert.equal(p.active.tool,null);assert.ok(p.discard.some(c=>c.key==='tm'));
});
test('Rare Candy can evolve Dreepy directly into Dragapult using the shared evolution lineage',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('dreepy'));p.active.born=1;p.hand=[card('dragapult')];await play(g,'candy',full);assert.equal(top(p.active).name,'多龙巴鲁托ex');assert.equal(p.active.stack.length,2);
});

test('Phantom Dive can return from quantity to target selection without replaying the attack',async()=>{
 const {CHOICE_BACK}=await import('../dist/engine.js');const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('psychic')];
 const a=g.makeMon(card('charizard')),b=g.makeMon(card('fezCSV8'));o.bench=[a,b];let targets=0,counts=0;
 await g.act({type:'attack',index:1},async spec=>{
  if(spec.title.includes('选择放置伤害'))return [(targets++===0?a:b).id];
  if(spec.title.includes('分配几个')){assert.equal(spec.canCancel,false);assert.equal(spec.backLabel,'重新选择宝可梦');assert.equal(o.active.damage,200);assert.equal(a.damage,0);assert.equal(b.damage,0);return counts++===0?CHOICE_BACK:['6'];}
  return choose(spec);
 });assert.equal(targets,2);assert.equal(a.damage,0);assert.equal(b.damage,60);assert.equal(o.active.damage,200);assert.equal(g.s.current,1);
 assert.equal(g.s.logs.filter(l=>l.text.includes('使用「幻影潜袭」')).length,1);
});
test('changing Phantom target repeatedly keeps earlier allocations and remaining count intact',async()=>{
 const {CHOICE_BACK}=await import('../dist/engine.js');const g=battle(),o=g.opp();const a=g.makeMon(card('charizard')),b=g.makeMon(card('fezCSV8'));o.bench=[a,b];let targets=0,counts=0;
 await g.phantomCounters(async spec=>{
  if(spec.title.includes('选择放置伤害')){const left=targets===0?6:4;assert.ok(spec.title.includes(`还剩${left}个`));assert.equal(a.damage,0);return [(targets++===0?a:b).id];}
  assert.equal(spec.options.length,counts===0?6:4);return [ ['2'],CHOICE_BACK,CHOICE_BACK,['4'] ][counts++];
 });assert.equal(targets,4);assert.equal(a.damage,20);assert.equal(b.damage,40);
});
test('Phantom allocations may be reset before the last quantity is confirmed',async()=>{
 const {CHOICE_BACK}=await import('../dist/engine.js');const g=battle(),o=g.opp();const a=g.makeMon(card('charizard')),b=g.makeMon(card('fezCSV8'));o.bench=[a,b];let targets=0,counts=0;
 await g.phantomCounters(async spec=>{
  if(spec.title.includes('选择放置伤害')){targets++;if(targets===2){assert.equal(spec.backLabel,'重新分配全部');assert.equal(a.damage,0);return CHOICE_BACK;}if(targets===3){assert.ok(spec.title.includes('还剩6个'));assert.equal(spec.backLabel,undefined);assert.ok(spec.options.every(o=>o.hint.includes('已分配0个')));}return [(targets===1?a:b).id];}
  return [counts++===0?'3':'6'];
 });assert.equal(a.damage,0);assert.equal(b.damage,60);assert.equal(targets,3);
});

test('zero-Energy Budew is blocked only on the starting player first turn, regardless of A or B',async()=>{
 for(const first of [0,1])for(const current of [0,1]){
  const g=battle();Object.assign(g.s,{first,current,turn:current===first?1:2});const p=g.p(),o=g.opp();p.turns=1;p.active=g.makeMon(card('budew'));o.active=g.makeMon(card('applinDragon'));
  assert.equal(p.active.energies.length,0);
  if(current===first){await assert.rejects(g.act({type:'attack',index:0},choose),/先攻玩家的第一个回合不能攻击/);assert.equal(o.active.damage,0);}
  else{await g.act({type:'attack',index:0},choose);assert.equal(o.active.damage,10);assert.equal(o.itemLockTurn,g.s.turn);assert.equal(g.s.current,first);}
 }
});
