import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,def,top,inPlay,RuleError} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import fs from 'node:fs';
let uid=1000;const card=key=>({key,id:'test-'+uid++});
const choose=async spec=>spec.options.slice(0,spec.min).map(x=>x.id);
const full=async spec=>spec.options.slice(0,spec.max).map(x=>x.id);
function rng(seed=1){return ()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296;}
function battle(){const g=new Game(null,rng());g.newGame(0);g.s.phase='play';g.s.turn=5;g.s.current=0;for(const [i,p]of g.s.players.entries()){p.active=g.makeMon(card(i?'dipplin':'charizard'));p.bench=[];p.prizes=Array.from({length:6},()=>card('fire'));p.hand=[];p.deck=Array.from({length:20},()=>card('fire'));p.discard=[];p.turns=3;p.flags={};p.lastKO=false;p.lastDamageKO=false;}return g;}
async function play(g,key,chooser=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},chooser);return c;}
function cardCount(g){return g.s.players.reduce((sum,p)=>sum+p.deck.length+p.hand.length+p.discard.length+p.prizes.length+inPlay(p).reduce((s,m)=>s+m.stack.length+m.energies.length+!!m.tool,0),0)+(!!g.s.stadium);}
test('both requested decks have 60 cards, correct substitutions and singleton ACE SPEC',()=>{for(const d of DECKS){assert.equal(Object.values(d.list).reduce((a,b)=>a+b),60);assert.equal(Object.entries(d.list).filter(([k])=>CARDS[k].ace).reduce((a,[,n])=>a+n,0),1);const counts={};for(const [k,n]of Object.entries(d.list))counts[CARDS[k].name]=(counts[CARDS[k].name]||0)+n;for(const [name,n]of Object.entries(counts))if(!name.startsWith('基本'))assert.ok(n<=4,name);}assert.equal(DECKS[0].list.candy,3);assert.equal(DECKS[0].list.ultra,4);assert.equal(DECKS[0].list.boss,2);assert.equal(DECKS[1].list.brave,2);});
test('shuffle conserves cards and varies between seeds; opening basics and mulligans',()=>{const a=new Game(null,rng(9)),b=new Game(null,rng(19));a.newGame(0);b.newGame(0);assert.equal(cardCount(a),120);assert.notDeepEqual(a.p().hand,b.p().hand);for(const p of a.s.players)assert.ok(p.hand.some(c=>def(c).stage===0));});
test('manual setup, prizes, first draw and first-turn rules',async()=>{const g=new Game(null,rng(99));g.newGame(0);for(let i=0;i<2;i++){const p=g.p(),basic=p.hand.find(c=>def(c).stage===0);await g.act({type:'play',id:basic.id},choose);await g.act({type:'ready'},choose);}assert.equal(g.s.phase,'play');assert.equal(g.s.current,0);assert.equal(g.p().prizes.length,6);assert.equal(g.s.turn,1);assert.equal(cardCount(g),120);g.p().active.energies=[card('fire'),card('fire')];assert.throws(()=>g.check({type:'attack',index:0}),/先攻/);g.p().hand.push(card('lillie'));assert.throws(()=>g.check({type:'play',id:g.p().hand.at(-1).id}),/先攻/);await g.act({type:'end'},choose);assert.equal(g.s.current,1);assert.equal(g.p().turns,1);});
test('one manual energy, jet switch and tool occupancy',async()=>{const g=battle(),p=g.p();const bench=g.makeMon(card('pidgey'));p.bench.push(bench);await play(g,'jet',async spec=>spec.options.filter(o=>o.id===bench.id).map(o=>o.id));assert.equal(p.active,bench);assert.equal(p.flags.energy,true);const e=card('fire');p.hand.push(e);assert.throws(()=>g.check({type:'play',id:e.id}),/只能/);await play(g,'balloon');assert.equal(g.retreatCost(p.active),0);p.bench[0].tool=card('tm');const tool=card('brave');p.hand.push(tool);assert.throws(()=>g.check({type:'play',id:tool.id}),/只能附着/);});
test('normal evolution and Rare Candy enforce age, turn and lineage',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('charmander'));const evo=card('charmeleon');p.hand.push(evo);assert.throws(()=>g.check({type:'play',id:evo.id}),/没有可进化/);p.active.born=1;await g.act({type:'play',id:evo.id},choose);const final=card('charizard');p.hand.push(final);assert.throws(()=>g.check({type:'play',id:final.id}),/没有可进化/);p.active=g.makeMon(card('pidgey'));p.active.born=1;p.hand=[card('candy'),card('charizard')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/匹配/);p.hand.push(card('pidgeot'));await g.act({type:'play',id:p.hand[0].id},choose);assert.equal(top(p.active).name,'大比鸟ex');assert.equal(p.active.stack.length,2);});
test('Rare Candy into Charizard triggers manual Infernal Reign, no attachment quota',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('charmander'));p.active.born=1;p.hand=[card('candy'),card('charizard')];await g.act({type:'play',id:p.hand[0].id},full);assert.equal(top(p.active).name,'喷火龙ex');assert.equal(p.active.energies.length,3);assert.equal(p.flags.energy,undefined);});
test('Ultra Ball discards exactly two other cards and cancels atomically',async()=>{const g=battle(),p=g.p();p.hand=[card('ultra'),card('grass')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/另外2/);p.hand.push(card('dark'));p.deck.push(card('pidgeot'));await g.act({type:'play',id:p.hand[0].id},full);assert.equal(p.discard.length,3);assert.equal(p.hand[0].key,'pidgeot');const c=card('ultra');p.hand.push(c,card('fire'),card('fire'));const snapshot=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async()=>null),RuleError);assert.deepEqual(g.s,snapshot);});
test('supporter quota, Iono bottom placement, Lillie draws eight at six prizes',async()=>{const g=battle(),p=g.p(),o=g.opp();p.hand=[card('fire'),card('dark')];const bottomIds=p.hand.map(c=>c.id);await play(g,'iono',choose);assert.ok(bottomIds.every(id=>p.deck.slice(-2).some(c=>c.id===id)));assert.equal(p.hand.length,6);assert.equal(o.hand.length,6);const s=card('lillie');p.hand.push(s);assert.throws(()=>g.check({type:'play',id:s.id}),/最多使用1/);p.flags={};await g.act({type:'play',id:s.id},choose);assert.equal(p.hand.length,8);});
test('Counter Catcher requires more prizes and opponent bench',async()=>{const g=battle(),p=g.p();p.hand=[card('catcher')];assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/没有备战/);const target=g.makeMon(card('grookey'));g.opp().bench.push(target);assert.throws(()=>g.check({type:'play',id:p.hand[0].id}),/奖赏卡/);g.opp().prizes.pop();await g.act({type:'play',id:p.hand[0].id},choose);assert.equal(g.opp().active.id,target.id);});
test('ability quotas shared for Pidgeot; Thwackey needs Festival Lead not stadium',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('thwackey'));assert.throws(()=>g.check({type:'ability',id:p.active.id}),/祭典乐舞/);p.active=g.makeMon(card('goldeen'));const m=g.makeMon(card('thwackey'));p.bench=[m];await g.act({type:'ability',id:m.id},full);assert.equal(p.hand.length,1);assert.throws(()=>g.check({type:'ability',id:m.id}),/已经/);p.bench=[g.makeMon(card('pidgeot')),g.makeMon(card('pidgeot'))];await g.act({type:'ability',id:p.bench[0].id},full);assert.throws(()=>g.check({type:'ability',id:p.bench[1].id}),/最多1次/);});
test('damage adds Brave Bangle before weakness and prize scaling for Charizard',()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.tool=card('brave');p.flags.bonus=40;o.active=g.makeMon(card('charizard'));assert.equal(g.damage(p.active,o.active,100),340);p.active=g.makeMon(card('charizard'));o.active=g.makeMon(card('dipplin'));assert.equal(g.damage(p.active,o.active,180),180);});
test('Festival Lead double attack, KO manual promotion, no actions between attacks',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('seaking'));p.active.energies=[card('grass')];o.active=g.makeMon(card('applinGrass'));const next=g.makeMon(card('charizard'));o.bench=[next];g.s.stadium={card:card('grounds'),owner:0,usedTurn:-1};await g.act({type:'attack',index:0},choose);assert.equal(g.s.current,0);assert.equal(p.flags.combo,true);assert.equal(o.active.id,next.id);assert.equal(p.prizes.length,5);assert.throws(()=>g.check({type:'retreat'}),/连续攻击/);const t=card('lillie');p.hand.push(t);assert.throws(()=>g.check({type:'play',id:t.id}),/连续攻击/);await g.act({type:'attack',index:0},choose);assert.equal(g.s.current,1);assert.equal(o.active.damage,60);});
test('Shaymin and Tera bench protection do not protect against Adrena-Brain',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('fez'));const small=g.makeMon(card('grookey')),tera=g.makeMon(card('charizard'));o.bench=[small,tera,g.makeMon(card('shaymin'))];assert.equal(g.damage(p.active,small,100,true),0);assert.equal(g.damage(p.active,tera,100,true),0);p.active=g.makeMon(card('munkidori'));p.active.energies=[card('dark')];p.active.damage=30;await g.act({type:'ability',id:p.active.id},async spec=>{if(spec.title.includes('数量'))return ['3'];if(spec.title.includes('对方'))return [small.id];return [p.active.id];});assert.equal(small.damage,30);assert.equal(p.active.damage,0);});
test('Mist and Festival Grounds prevent confusion but do not prevent attack damage',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('munkidori'));p.active.energies=[card('fire'),card('dark')];assert.throws(()=>g.check({type:'attack',index:0}),/属性/);assert.equal(g.protectedEffect(o.active),false);o.active.energies=[card('mist')];assert.equal(g.protectedEffect(o.active),true);g.s.stadium={card:card('grounds'),owner:0};o.active.status='confused';g.clearConditions();assert.equal(o.active.status,null);});
test('retreat pays selected energy once, preserves the quota for Jet switches',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('charizard'));p.active.energies=[card('fire'),card('dark'),card('jet')];const next=g.makeMon(card('pidgey'));p.bench=[next];await g.act({type:'retreat'},choose);assert.equal(p.active.id,next.id);assert.equal(p.discard.length,2);assert.throws(()=>g.check({type:'retreat'}),/只能撤退/);});
test('TM evolves newly played bench on second player first turn, no hand-play ability trigger',async()=>{const g=battle(),p=g.p();g.s.first=1;p.turns=1;p.active=g.makeMon(card('goldeen'));p.active.energies=[card('grass')];p.active.tool=card('tm');const bench=g.makeMon(card('pidgey'));p.bench=[bench];p.deck=[card('pidgeotto'),...p.deck];await g.act({type:'attack',index:99},full);assert.equal(top(bench).name,'比比鸟');assert.equal(g.s.current,1);assert.ok(p.discard.some(c=>c.key==='tm'));});
test('deck-out only at start of turn; drawing last deck with effect is allowed',async()=>{const g=battle(),p=g.p();p.deck=[];g.draw(p,3);assert.equal(g.s.phase,'play');g.s.current=1;await g.act({type:'end'},choose);assert.equal(g.s.phase,'finished');assert.equal(g.s.winner,1);});
test('KO condition tracks previous opponent turn only, not an earlier own-turn KO',()=>{const g=battle(),p=g.p();p.koTurn=3;p.damageKoTurn=3;g.s.turn=6;g.beginTurn();assert.equal(p.lastKO,false);p.koTurn=7;g.s.turn=7;g.beginTurn();assert.equal(p.lastKO,true);assert.equal(p.lastDamageKO,false);});
test('many complete setup and pass-turn games conserve 120 cards',async()=>{for(let seed=1;seed<35;seed++){const g=new Game(null,rng(seed));g.newGame(seed%2);for(let i=0;i<2;i++){const c=g.p().hand.find(c=>def(c).stage===0);await g.act({type:'play',id:c.id},choose);await g.act({type:'ready'},choose);}let n=0;while(g.s.phase==='play'&&n++<130){assert.equal(cardCount(g),120);await g.act({type:'end'},choose);}assert.equal(g.s.phase,'finished');assert.equal(cardCount(g),120);}});
test('all collected prints match retained Chinese source stats, attack text, and local PNGs',()=>{
 const source=JSON.parse(fs.readFileSync(new URL('../dist/card-source.json',import.meta.url),'utf8'));
 assert.equal(Object.keys(source.cards).length,239);
 for(const key of Object.keys(source.cards)){
  const c=CARDS[key],r=source.cards[key],d=r.data,p=d.pokemonAttr;
  assert.equal(c.name,d.name,key);assert.equal(c.set,r.setCode,key);assert.equal(c.cardIndex,r.cardIndex,key);
  assert.ok(c.image.startsWith('./assets/cards/'),key);
  const png=fs.readFileSync(new URL('../dist/'+c.image.slice(2),import.meta.url));assert.equal(png.subarray(0,8).toString('hex'),'89504e470d0a1a0a',key);
  assert.ok(png.readUInt32BE(16)>=200&&png.readUInt32BE(20)>=280,key);
  if(p){assert.equal(c.hp,p.hp,key);assert.equal(c.retreat,p.retreatCost,key);assert.equal(c.type,p.energyType,key);assert.equal(c.weak,p.weakness?.energy||null,key);assert.equal(c.resist,p.resistance?.energy||null,key);assert.equal(c.attacks.length,p.attack.length,key);for(let i=0;i<p.attack.length;i++){assert.equal(c.attacks[i].name,p.attack[i].name,key);assert.equal(c.attacks[i].cost,p.attack[i].cost==='0'?'':p.attack[i].cost,key);assert.equal(c.attacks[i].text,p.attack[i].text,key);}assert.equal(c.ability?.name,p.ability[0]?.name,key);}
 }
});
test('anniversary Grookey is MEP52 equivalent, with only GG 40 attack',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('grookey'));assert.equal(CARDS.grookey.set,'30thP');assert.equal(CARDS.grookey.cardIndex,'022');assert.equal(CARDS.grookey.attacks.length,1);assert.equal(CARDS.grookey.attacks[0].damage,40);p.active.energies=[card('grass')];assert.throws(()=>g.check({type:'attack',index:0}),/能量/);p.active.energies.push(card('grass'));await g.act({type:'attack',index:0},choose);assert.equal(g.p(1).active.damage,40);});
test('unrestricted Quick Search and Boom Boom Groove keep chosen card private',async()=>{for(const effect of ['quick','groove']){const g=battle(),p=g.p();p.active=g.makeMon(card(effect==='quick'?'pidgeot':'goldeen'));const m=effect==='quick'?p.active:g.makeMon(card('thwackey'));if(effect==='groove')p.bench.push(m);p.deck=[card('brave')];await g.act({type:'ability',id:m.id},full);assert.equal(p.hand[0].key,'brave');assert.ok(g.s.logs.some(l=>l.text.includes('无需向对手展示')));assert.ok(!g.s.logs.some(l=>l.text.includes('英勇手镯')));}});
test('restricted search reveals the selected Supporter to the opponent',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('tatsugiri'));p.deck=[card('boss'),card('fire')];await g.act({type:'ability',id:p.active.id},full);assert.equal(p.hand[0].key,'boss');assert.ok(g.s.logs.some(l=>l.text.includes('老大的指令')));});
test('normal evolution preserves damage, energy and tool, and clears confusion',async()=>{const g=battle(),p=g.p();const m=g.makeMon(card('charmander'));m.born=1;m.damage=30;m.energies=[card('fire')];m.tool=card('brave');m.status='confused';p.active=m;await play(g,'charmeleon',choose);assert.equal(m.damage,30);assert.equal(m.energies.length,1);assert.equal(m.tool.key,'brave');assert.equal(m.status,null);assert.equal(m.stack.length,2);});
test('Super Rod recovers Pokemon and basic energy, excludes special energy, shuffles',async()=>{const g=battle(),p=g.p();p.discard=[card('jet'),card('mist'),card('charizard'),card('grass')];const seen=[];await play(g,'rod',async spec=>{seen.push(...spec.options.map(o=>o.card.key));return spec.options.slice(0,spec.max).map(o=>o.id);});assert.deepEqual(seen,['charizard','grass']);assert.deepEqual(p.discard.map(c=>c.key).sort(),['jet','mist','rod']);assert.ok(p.deck.some(c=>c.key==='charizard'));});
test('Lana excludes Pokemon ex and special energy, returns eligible cards to hand',async()=>{const g=battle(),p=g.p();p.discard=[card('jet'),card('charizard'),card('grookey'),card('grass')];await play(g,'lana');assert.deepEqual(p.hand.map(c=>c.key).sort(),['grass','grookey']);assert.ok(p.discard.some(c=>c.key==='charizard'));});
test('Picnic Basket heals both players and bench by exactly 30 without going negative',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active.damage=50;o.active.damage=20;p.bench=[g.makeMon(card('pidgey'))];p.bench[0].damage=10;await play(g,'picnic');assert.equal(p.active.damage,20);assert.equal(o.active.damage,0);assert.equal(p.bench[0].damage,0);const c=card('picnic');p.hand.push(c);p.active.damage=0;assert.throws(()=>g.check({type:'play',id:c.id}),/没有可以恢复/);});
test('Artazon only fetches a non-rule Basic and is once per stadium per turn',async()=>{const g=battle(),p=g.p();g.s.stadium={card:card('artazon'),owner:1,usedTurn:-1};p.deck=[card('charizard'),card('pidgeot'),card('fez'),card('grookey')];await g.act({type:'stadium'},full);assert.equal(p.bench[0].stack[0].key,'grookey');assert.equal(p.deck.length,3);assert.throws(()=>g.check({type:'stadium'}),/已经使用/);});
test('Unfair Stamp requires last-turn KO and draws 5 versus 2 without supporter quota',async()=>{const g=battle(),p=g.p(),o=g.opp();const c=card('stamp');p.hand=[c,card('grass')];assert.throws(()=>g.check({type:'play',id:c.id}),/没有宝可梦昏厥/);p.lastKO=true;await g.act({type:'play',id:c.id},choose);assert.equal(p.hand.length,5);assert.equal(o.hand.length,2);assert.equal(p.flags.supporter,undefined);});
test('Turo returns entire evolution stack, discards attached cards and manually promotes',async()=>{const g=battle(),p=g.p();const m=g.makeMon(card('charmander'));m.stack.push(card('charmeleon'),card('charizard'));m.energies=[card('fire'),card('mist')];m.tool=card('maxbelt');p.active=m;const bench=g.makeMon(card('pidgey'));p.bench.push(bench);await play(g,'turo',choose);assert.equal(p.active.id,bench.id);assert.deepEqual(p.hand.map(c=>c.key).sort(),['charmander','charmeleon','charizard'].sort());assert.deepEqual(p.discard.map(c=>c.key).sort(),['fire','maxbelt','mist','turo']);});
test('TM attack ends the turn even if the user has Festival Lead and Grounds',async()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('goldeen'));p.active.energies=[card('grass')];p.active.tool=card('tm');g.s.stadium={card:card('grounds'),owner:0};await g.act({type:'attack',index:99},choose);assert.equal(g.s.current,1);assert.ok(p.discard.some(c=>c.key==='tm'));});
test('Burning Darkness scales from opponent prizes taken, not own prizes',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('fire')];o.active=g.makeMon(card('charizard'));o.prizes.splice(0,4);p.prizes.splice(0,5);await g.act({type:'attack',index:0},choose);assert.equal(o.active.damage,300);});
test('zero base damage gets no bonuses, and Brave Bangle excludes rule-box attacker',()=>{const g=battle(),p=g.p(),o=g.opp();o.active=g.makeMon(card('charizard'));p.active=g.makeMon(card('dipplin'));p.active.tool=card('brave');p.flags.bonus=40;assert.equal(g.damage(p.active,o.active,0),0);p.active=g.makeMon(card('charizard'));p.active.tool=card('brave');p.flags={};assert.equal(g.damage(p.active,o.active,100),100);});
test('bench damage ignores bonuses, weakness and resistance',()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('fez'));p.active.tool=card('maxbelt');p.flags.bonus=40;const m=g.makeMon(card('pidgeot'));o.bench=[m];assert.equal(g.damage(p.active,m,100,true),100);});
test('taking two ex prizes and opponent promotion are decided by their respective owners',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.energies=[card('grass')];p.bench=Array.from({length:5},()=>g.makeMon(card('grookey')));o.active=g.makeMon(card('charizard'));o.active.damage=200;o.bench=[g.makeMon(card('goldeen'))];p.active.tool=card('brave');const prompts=[];await g.act({type:'attack',index:0},async spec=>{prompts.push(spec);return spec.options.slice(0,spec.min).map(o=>o.id);});assert.equal(p.prizes.length,4);assert.equal(prompts.find(s=>s.hidden).owner,0);assert.equal(prompts.find(s=>s.title.includes('新的战斗')).owner,1);});
test('Mist blocks new attack effects while preserving existing confusion; Grounds cures it',async()=>{const g=battle(),p=g.p();p.active.status='confused';await play(g,'mist',choose);assert.equal(p.active.status,'confused');assert.equal(g.protectedEffect(p.active),true);await play(g,'grounds');assert.equal(p.active.status,null);});
test('sixth bench Pokemon and non-Basic placement are rejected',()=>{const g=battle(),p=g.p();p.bench=Array.from({length:5},()=>g.makeMon(card('pidgey')));const c=card('grookey');p.hand.push(c);assert.throws(()=>g.check({type:'play',id:c.id}),/最多5/);p.bench=[];const evo=card('pidgeot');p.hand.push(evo);assert.throws(()=>g.check({type:'play',id:evo.id}),/没有可进化/);});
test('draw effects take only remaining cards without falsely reporting the requested count',async()=>{const g=battle(),p=g.p();p.deck=[card('fire')];p.hand=[];await play(g,'lillie',choose);assert.equal(p.hand.length,1);assert.equal(g.s.phase,'play');assert.ok(g.s.logs.at(-1).text.includes('抽1张'));assert.ok(g.s.logs.at(-1).text.includes('牌库不足'));});
test('either player can concede, including setup and the Festival second-attack window',async()=>{
 for(const current of [0,1])for(const phase of ['setup','play','combo']){
  const g=battle();g.s.current=current;
  if(phase==='setup'){g.s.phase='setup';g.p().active=null;}
  if(phase==='combo')g.p().flags.combo=true;
  const before=structuredClone(g.s.players),turn=g.s.turn;
  await g.act({type:'concede'},async()=>{assert.fail('concession must not require any card selection');});
  assert.equal(g.s.phase,'finished');assert.equal(g.s.winner,1-current);assert.equal(g.s.reason,`${before[current].name}认输`);
  assert.equal(g.s.turn,turn);assert.deepEqual(g.s.players,before);
  assert.ok(g.s.logs.at(-1).text.includes('认输'));
  assert.throws(()=>g.check({type:'end'}),/已结束/);
  assert.throws(()=>g.check({type:'concede'}),/已结束/);
 }
});
test('attack preview adds Brave Bangle before Grass weakness, is pure and matches the actual hit',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.energies=[card('grass')];p.active.tool=card('brave');p.bench=Array.from({length:5},()=>g.makeMon(card('grookey')));o.active=g.makeMon(card('charizard'));o.active.damage=20;
 const before=structuredClone(g.s),target=o.active,oldRng=g.rng;g.rng=()=>assert.fail('preview must not consume randomness');
 const preview=g.previewAttack(0),hit=preview.targets[0];assert.equal(hit.damage,260);assert.equal(hit.hpBefore,310);assert.equal(hit.hpAfter,50);assert.equal(hit.hpLoss,260);assert.equal(hit.knockOut,false);assert.deepEqual(hit.steps.map(s=>s.operation),['base','add','multiply']);assert.equal(hit.steps[1].label,'英勇手镯');assert.deepEqual(g.s,before);g.rng=oldRng;
 await g.act({type:'attack',index:0},choose);assert.equal(target.damage-before.players[1].active.damage,hit.damage);
});
test('damage preview distinguishes overkill damage from actual HP lost',()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.tool=card('brave');p.bench=Array.from({length:5},()=>g.makeMon(card('grookey')));o.active=g.makeMon(card('charizard'));o.active.damage=300;const hit=g.previewAttack(0).targets[0];assert.equal(hit.damage,260);assert.equal(hit.hpLoss,30);assert.equal(hit.hpAfter,0);assert.equal(hit.knockOut,true);});
test('damage preview applies supporter and tool to active ex but not non-ex targets',()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('seaking'));p.active.tool=card('brave');p.flags.bonus=40;o.active=g.makeMon(card('fez'));let hit=g.previewAttack(0).targets[0];assert.equal(hit.damage,130);assert.deepEqual(hit.steps.filter(s=>s.operation==='add').map(s=>s.label),['空手道王的修炼','英勇手镯']);o.active=g.makeMon(card('dipplin'));hit=g.previewAttack(0).targets[0];assert.equal(hit.damage,60);assert.ok(hit.notes.some(n=>n.includes('不生效')));});
test('snipe preview covers every target and the target selector carries matching damage hints',async()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('fez'));p.active.energies=[card('fire'),card('fire'),card('fire')];p.active.tool=card('maxbelt');p.flags.bonus=40;o.active=g.makeMon(card('charizard'));const benchEx=g.makeMon(card('fez'));o.bench=[g.makeMon(card('grookey')),benchEx,g.makeMon(card('charizard')),g.makeMon(card('shaymin'))];const preview=g.previewAttack(0);assert.deepEqual(preview.targets.map(t=>t.damage),[190,0,100,0,0]);let prompted=false;await g.act({type:'attack',index:0},async spec=>{if(spec.title.includes('残忍箭矢')){prompted=true;assert.ok(spec.options.find(o=>o.id===benchEx.id).hint.includes('100伤害'));return [benchEx.id];}return choose(spec);});assert.ok(prompted);assert.equal(benchEx.damage,100);});
test('dynamic damage and Festival second attack are previewed per hit',()=>{const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('charizard'));o.prizes.splice(0,4);assert.equal(g.previewAttack(0).targets[0].base,300);p.active=g.makeMon(card('chiyu'));p.lastDamageKO=false;assert.equal(g.previewAttack(1).targets[0].base,50);p.lastDamageKO=true;assert.equal(g.previewAttack(1).targets[0].base,140);p.active=g.makeMon(card('dipplin'));p.bench=[g.makeMon(card('grookey'))];g.s.stadium={card:card('grounds'),owner:0};const first=g.previewAttack(0);p.flags.combo=true;const second=g.previewAttack(0);assert.equal(first.targets[0].damage,second.targets[0].damage);assert.ok(first.notes.some(n=>n.includes('只计算一击')));assert.ok(second.notes.some(n=>n.includes('第二次攻击')));});
test('non-damage and confusion previews do not imply guaranteed damage',()=>{const g=battle(),p=g.p();p.active=g.makeMon(card('pidgey'));p.active.tool=card('maxbelt');p.flags.bonus=40;const family=g.previewAttack(0);assert.equal(family.targets[0].damage,0);assert.equal(family.noDamage,true);p.active=g.makeMon(card('charizard'));p.active.status='confused';assert.ok(g.previewAttack(0).notes.some(n=>n.includes('反面时攻击失败')));});
test('resistance in the shared damage calculation cannot turn damage into healing',()=>{const g=battle(),p=g.p(),o=g.opp();const original=CARDS.tatsugiri.type;try{CARDS.tatsugiri.type='F';p.active=g.makeMon(card('tatsugiri'));o.active=g.makeMon(card('pidgeot'));const hit=g.calculateDamage(p.active,o.active,20);assert.equal(hit.damage,0);assert.equal(hit.hpLoss,0);assert.equal(hit.hpAfter,280);assert.ok(hit.steps.some(s=>s.operation==='subtract'&&s.amount===30));}finally{CARDS.tatsugiri.type=original;}});

test('Rellor matches the requested CSV9C 016 print and Collect draws only available cards',async()=>{
 assert.equal(CARDS.rellor.set,'CSV9C');assert.equal(CARDS.rellor.cardIndex,'016');assert.equal(CARDS.rellor.hp,40);
 assert.deepEqual(CARDS.rellor.attacks.map(a=>[a.name,a.cost,a.damage]),[['招来','C',0],['滚动','G',10]]);
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('rellor'));p.active.energies=[card('grass')];p.deck=[card('rabsca')];
 const before=o.active.damage;assert.equal(g.previewAttack(0).noDamage,true);await g.act({type:'attack',index:0},choose);
 assert.equal(p.hand.at(-1).key,'rabsca');assert.equal(p.deck.length,0);assert.equal(o.active.damage,before);assert.equal(g.s.current,1);assert.equal(g.s.phase,'play');
});
test('Rabsca evolves from Rellor and Psychic preview matches attached-energy scaling and weakness',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('rellor'));p.active.born=1;p.active.energies=[card('grass')];
 await play(g,'rabsca',choose);assert.equal(top(p.active).name,'虫甲圣');assert.equal(top(p.active).hp,70);
 o.active=g.makeMon(card('charizard'));o.active.energies=[card('fire'),card('fire'),card('jet')];p.active.tool=card('brave');
 const preview=g.previewAttack(0);assert.equal(preview.targets[0].damage,(10+3*30+30)*2);assert.ok(preview.baseLabel.includes('3个能量'));
 await g.act({type:'attack',index:0},choose);assert.equal(o.active.damage,preview.targets[0].damage);
});
test('Spherical Shield protects all benched Pokemon including ex and itself, but not the Active',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('fez'));p.active.energies=[card('grass'),card('grass'),card('grass')];
 const shield=g.makeMon(card('rabsca')),ex=g.makeMon(card('pidgeot'));o.bench=[shield,ex];
 const preview=g.previewAttack(0);assert.equal(preview.targets.find(t=>t.targetId===ex.id).damage,0);assert.equal(preview.targets.find(t=>t.targetId===shield.id).damage,0);assert.equal(preview.targets[0].damage,100);
 assert.ok(preview.targets.find(t=>t.targetId===ex.id).steps.some(s=>s.label.includes('球形护盾')));assert.equal(g.protectedEffect(ex),true);assert.equal(g.protectedEffect(o.active),false);
 await g.act({type:'attack',index:0},async spec=>spec.options.filter(x=>x.id===ex.id).map(x=>x.id));assert.equal(ex.damage,0);
 o.bench=[ex];o.active=shield;assert.equal(g.calculateDamage(p.active,ex,100,true).damage,0);assert.equal(g.calculateDamage(p.active,shield,100).damage,100);
 o.active=g.makeMon(card('dipplin'));assert.equal(g.calculateDamage(p.active,ex,100,true).damage,100);assert.equal(g.protectedEffect(ex),false);
});
test('Spherical Shield does not block Adrena-Brain ability damage counters',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('munkidori'));p.active.energies=[card('dark')];p.active.damage=30;
 o.bench=[g.makeMon(card('rabsca')),g.makeMon(card('pidgeot'))];const target=o.bench[1];
 await g.act({type:'ability',id:p.active.id},async spec=>spec.title.includes('对方')?[target.id]:spec.title.includes('数量')?['3']:[p.active.id]);
 assert.equal(target.damage,30);assert.equal(p.active.damage,0);
});

test('Applin Find a Friend accepts any single available Energy and resolves search on a later turn',async()=>{
 for(const energy of ['grass','fire','dark','jet','mist']){
  const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('applinDragon'));p.active.energies=[card(energy)];p.deck=[card('rabsca'),card('grass'),card('boss')];
  const id=p.active.id,before=o.active.damage;assert.equal(g.energyOK(p.active,'C'),true);assert.doesNotThrow(()=>g.check({type:'attack',id,index:0}));
  const seen=[];await g.act({type:'attack',id,index:0},async spec=>{seen.push(...spec.options.map(o=>o.card.key));return [spec.options[0].id];});
  assert.deepEqual(seen,['rabsca']);assert.equal(p.hand[0].key,'rabsca');assert.equal(o.active.damage,before);assert.equal(g.s.current,1);assert.equal(p.active.energies[0].key,energy);
 }
});
test('Find a Friend remains blocked on the starting first turn and Rollout still requires Grass plus Fire',()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('applinDragon'));p.active.energies=[card('grass')];
 assert.throws(()=>g.check({type:'attack',id:p.active.id,index:1}),/能量/);p.turns=1;
 assert.throws(()=>g.check({type:'attack',id:p.active.id,index:0}),/先攻/);
 g.s.first=1;assert.doesNotThrow(()=>g.check({type:'attack',id:p.active.id,index:0}));
});
test('a benched TM holder cannot attack; an active TM holder evolves benched Charmeleon but never itself',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('tatsugiri'));p.active.energies=[card('fire')];
 const bench=g.makeMon(card('charmeleon'));bench.energies=[card('fire')];bench.tool=card('tm');p.bench=[bench];p.deck=[card('charizard'),card('fire')];
 assert.throws(()=>g.check({type:'attack',id:bench.id,index:99}),/备战区/);
 p.active.tool=card('tm');const offered=[];await g.act({type:'attack',id:p.active.id,index:99},async spec=>{offered.push(spec.options.map(o=>o.id));return spec.options.slice(0,spec.max).map(o=>o.id);});
 assert.equal(top(bench).name,'喷火龙ex');assert.equal(top(p.active).name,'米立龙');assert.ok(offered.every(ids=>!ids.includes(p.active.id)));
});

test('Counter Catcher preserves all attached Energy, including a Charizard evolved through TM',async()=>{
 const g=battle(),p=g.p(),o=g.opp();
 const user=g.makeMon(card('tatsugiri'));user.energies=[card('fire')];user.tool=card('tm');p.active=user;
 const zard=g.makeMon(card('charmeleon'));zard.energies=[card('fire'),card('fire')];zard.tool=card('maxbelt');zard.damage=60;p.bench=[zard];
 const attached=structuredClone(zard.energies);p.deck=[card('charizard'),...p.deck];o.prizes.pop();
 const enemy=g.makeMon(card('fez'));enemy.energies=[card('fire'),card('dark')];o.bench=[enemy];
 await g.act({type:'attack',id:user.id,index:99},full);
 assert.equal(top(zard).name,'喷火龙ex');assert.deepEqual(zard.energies,attached);assert.equal(zard.tool.key,'maxbelt');assert.equal(zard.damage,60);
 assert.equal(user.tool,null);assert.equal(user.energies.length,1);assert.ok(!g.s.logs.some(l=>l.text.includes('烈炎支配附着')));
 await g.act({type:'end'},choose);
 const kieran=card('kieran');p.hand.push(kieran);
 await g.act({type:'play',id:kieran.id},async spec=>spec.title.includes('选择效果')?['switch']:[zard.id]);
 assert.equal(p.active.id,zard.id);const before=inPlay(p).map(m=>({id:m.id,energies:structuredClone(m.energies)}));
 const catcher=card('catcher');p.hand.push(catcher);await g.act({type:'play',id:catcher.id},async()=>[enemy.id]);
 assert.equal(o.active.id,enemy.id);assert.deepEqual(inPlay(p).map(m=>({id:m.id,energies:m.energies})),before);
 assert.deepEqual(zard.energies,attached);assert.equal(zard.damage,60);assert.equal(zard.tool.key,'maxbelt');assert.equal(o.active.energies.length,2);
});
test('Counter Catcher cancellation, retry and save restore preserve Energy on both sides',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=[card('fire'),card('fire')];o.active.energies=[card('grass')];
 const target=g.makeMon(card('charizard'));target.energies=[card('fire'),card('fire')];o.bench=[target];o.prizes.pop();
 const c=card('catcher');p.hand=[c];const snapshot=structuredClone(g.s);
 await assert.rejects(g.act({type:'play',id:c.id},async()=>null),RuleError);assert.deepEqual(g.s,snapshot);
 await g.act({type:'play',id:c.id},async()=>[target.id]);const restored=new Game(JSON.parse(JSON.stringify(g.s)));
 assert.equal(restored.p().active.energies.length,2);assert.equal(restored.opp().active.energies.length,2);assert.equal(restored.opp().bench[0].energies.length,1);
});

test('TM evolution from a zero-Energy Charmeleon never supplies Infernal Reign Energy',async()=>{
 const g=battle(),p=g.p();const user=g.makeMon(card('munkidori'));user.energies=[card('jet')];user.tool=card('tm');p.active=user;
 const zard=g.makeMon(card('charmeleon'));p.bench=[zard];const fire=Array.from({length:5},()=>card('fire'));p.deck=[card('charizard'),...fire];
 await g.act({type:'attack',id:user.id,index:99},full);
 assert.equal(top(zard).name,'喷火龙ex');assert.equal(zard.energies.length,0);assert.deepEqual(p.deck.map(c=>c.id).sort(),fire.map(c=>c.id).sort());
 assert.ok(g.s.logs.some(l=>l.text.includes('未触发烈炎支配')&&l.text.includes('附着能量0张')));assert.equal(user.energies[0].key,'jet');
});
