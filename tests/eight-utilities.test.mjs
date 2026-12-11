import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {CARDS,DECKS} from '../dist/data.js';
import {Game,ActionCancelled,RuleError,def,top,inPlay} from '../dist/engine.js';
import {validateDeck} from '../dist/decks.js';
import {Rooms,projectState} from '../server/rooms.mjs';
let n=0;const card=key=>({key,id:'eight-'+n++}),first=s=>s.options.slice(0,s.min).map(o=>o.id);
function battle(){const g=new Game(null,()=>.25);g.newGame(0);Object.assign(g.s,{phase:'play',turn:5,current:0});for(const p of g.s.players){p.active=g.makeMon(card('charizard'));p.active.born=1;p.bench=[g.makeMon(card('pidgey')),g.makeMon(card('joltik'))];p.deck=Array.from({length:15},()=>card('grass'));p.hand=[];p.discard=[];p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};}return g;}
async function play(g,key,choose=first){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
const ids=g=>g.s.players.flatMap(p=>[...p.hand,...p.deck,...p.discard,...p.prizes,...inPlay(p).flatMap(m=>[...m.stack,...m.energies,...(m.tool?[m.tool]:[])])]).map(c=>c.id).sort();
const utilityKeys=['judge','pokemonCatcher','enhancedHammer','rescueBoard','ironBundle','flutterMane','technoRadar','pecharunt'];

test('eight utility cards retain exact simplified prints, local images, text and unchanged valid presets',()=>{
 const source=JSON.parse(readFileSync(new URL('../dist/card-source.json',import.meta.url)));
 for(const [i,key]of utilityKeys.entries()){const c=CARDS[key],r=source.cards[key];assert.equal(c.name,['裁判','宝可梦捕捉器','改造之锤','紧急滑板','铁包袱','振翼发','高科技雷达','桃歹郎ex'][i]);assert.equal(c.cardIndex,['206','033','158','173','053','079','164','116'][i]);assert.equal(c.set,i===0?'CSV10C':i===1?'30thDC':'CSV9.5C');assert.equal(c.rawText,r.data.description);assert.equal(c.sourceUrl,`https://tcg.mik.moe/card/${c.set}/${c.cardIndex}`);assert.ok(c.imageWebp.endsWith('.webp'));const png=readFileSync(new URL('../dist/'+c.image,import.meta.url));assert.equal(png.subarray(0,8).toString('hex'),'89504e470d0a1a0a');assert.equal(png.readUInt32BE(16),300);assert.equal(png.readUInt32BE(20),419);}
 assert.equal(Object.keys(CARDS).length,183);assert.ok(CARDS.ironBundle.future&&CARDS.technoRadar.future&&CARDS.flutterMane.ancient&&CARDS.pecharunt.ex);assert.equal(CARDS.pecharunt.attacks[0].name,'焦躁爆破');assert.equal(DECKS.length,11);assert.ok(DECKS.every(d=>validateDeck(d).valid));
});
test('Judge shuffles both hands back, draws four each, preserves card counts and never reveals drawn cards',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),c=card('judge');p.hand=[c,card('boss'),card('water')];o.hand=[card('mew')];p.deck=Array.from({length:8},()=>card('psychic'));o.deck=Array.from({length:8},()=>card('metal'));const before=ids(g);await g.act({type:'play',id:c.id},()=>assert.fail('Judge requires no choices'));
 assert.equal(p.hand.length,4);assert.equal(o.hand.length,4);assert.equal(p.discard[0].key,'judge');assert.equal(p.flags.supporter,true);assert.equal(g.s.current,0);assert.deepEqual(ids(g),before);assert.ok(!JSON.stringify(g.s.logs).includes('基本钢能量'));assert.ok(projectState(g,0).players[1].hand.every(c=>c.hidden));
 const next=card('judge');p.hand.push(next);assert.throws(()=>g.check({type:'play',id:next.id}),/支援者/);
});
test('Judge draws as much as available, uses no prizes, and obeys first-turn restrictions',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.deck=[];o.deck=[];o.hand=[card('metal')];await play(g,'judge');assert.equal(p.hand.length,0);assert.equal(o.hand.length,1);assert.equal(g.s.phase,'play');assert.equal(p.prizes.length,6);
 const h=battle();h.p().turns=1;const c=card('judge');h.p().hand=[c];assert.throws(()=>h.check({type:'play',id:c.id}),/先攻/);
});
test('Pokemon Catcher heads uses the attacker selection; tails uses no selection; both consume the Item',async()=>{
 for(const heads of [true,false]){const g=battle(),o=g.opp(),old=o.active,target=o.bench[1],c=card('pokemonCatcher');g.p().hand=[c];old.energies=[card('jet')];old.status='confused';old.poisoned=true;old.attackBlockedTurn=6;g.rng=()=>heads?.25:.75;const before=ids(g);let prompts=0;await g.act({type:'play',id:c.id},async s=>{prompts++;assert.equal(s.owner,0);assert.equal(s.canCancel,false);assert.deepEqual(s.options.map(x=>x.id),o.bench.map(x=>x.id));return [target.id];});assert.equal(prompts,heads?1:0);assert.equal(o.active,heads?target:old);assert.equal(old.energies[0].key,'jet');if(heads){assert.equal(old.status,null);assert.equal(old.poisoned,false);assert.equal(old.attackBlockedTurn,undefined);}assert.ok(g.p().discard.some(x=>x.id===c.id));assert.equal(g.p().flags.supporter,undefined);assert.deepEqual(ids(g),before);}
 const g=battle();g.opp().bench=[];const c=card('pokemonCatcher');g.p().hand=[c];assert.throws(()=>g.check({type:'play',id:c.id}),/备战/);
});
test('Enhanced Hammer offers only opposing attached special Energy and does not flip or spend retreat',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),target=o.bench[1],special=card('reversal'),basic=card('fire');target.energies=[basic,special];o.active.energies=[card('water')];p.active.energies=[card('jet')];p.discard=[card('mist')];g.rng=()=>assert.fail('Enhanced Hammer never flips');
 await play(g,'enhancedHammer',async s=>{assert.equal(s.owner,0);if(s.options[0].mon){assert.deepEqual(s.options.map(x=>x.id),[target.id]);return [target.id];}assert.deepEqual(s.options.map(x=>x.id),[special.id]);return [special.id];});assert.deepEqual(target.energies,[basic]);assert.ok(o.discard.some(c=>c.id===special.id));assert.equal(p.active.energies[0].key,'jet');assert.equal(p.flags.retreated,undefined);
 const c=card('enhancedHammer');p.hand=[c];assert.throws(()=>g.check({type:'play',id:c.id}),/特殊能量/);
});
test('Enhanced Hammer and Radar staging can cancel without losing Item, cost or flags',async()=>{
 for(const key of ['enhancedHammer','technoRadar']){const g=battle(),c=card(key);g.p().hand=[c,card('fire')];g.opp().bench[0].energies=[card('mist')];const before=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async s=>{assert.equal(s.canCancel,true);return null;}),ActionCancelled);assert.deepEqual(g.s,before);}
});
test('Rescue Board calculates remaining HP dynamically and is disabled by Jamming Tower',()=>{
 const g=battle(),m=g.p().active;m.tool=card('rescueBoard');assert.equal(g.retreatCost(m),1);m.damage=299;assert.equal(g.retreatCost(m),1);m.damage=300;assert.equal(g.retreatCost(m),0);g.s.stadium={card:card('jamming'),owner:1};assert.equal(g.retreatCost(m),2);g.s.stadium={card:card('gravityMountain'),owner:1};m.damage=270;assert.equal(g.maxHP(m),300);assert.equal(g.retreatCost(m),0);m.status='asleep';assert.throws(()=>g.check({type:'retreat'}),/睡眠/);m.status=null;m.retreatBlockedTurn=5;assert.throws(()=>g.check({type:'retreat'}),/撤退/);
});
test('Techno Radar discards exactly one other hand card, searches only Future Pokemon and places them in hand',async()=>{
 const g=battle(),p=g.p(),c=card('technoRadar'),cost=card('fire');p.hand=[c,cost];p.deck=['ironBundle','ironHands','ironLeaves','futureBooster','technoRadar','miraidon','grass'].map(card);const future=p.deck.filter(c=>['ironBundle','ironHands','ironLeaves'].includes(c.key)),before=ids(g);await g.act({type:'play',id:c.id},async s=>{if(s.title.includes('弃掉'))return [cost.id];assert.equal(s.canCancel,false);assert.equal(s.min,0);assert.equal(s.max,2);assert.deepEqual(s.options.map(o=>o.id),future.map(c=>c.id));return future.slice(0,2).map(c=>c.id);});assert.deepEqual(p.hand.map(c=>c.key),['ironBundle','ironHands']);assert.deepEqual(p.discard.map(c=>c.key),['technoRadar','fire']);assert.equal(p.bench.length,2);assert.deepEqual(ids(g),before);assert.ok(g.s.logs.some(l=>l.text.includes('铁包袱')&&l.text.includes('检索')));
});
test('Techno Radar permits failed searches but needs another hand card and a nonempty deck',async()=>{
 const g=battle();g.p().hand=[card('grass')];g.p().deck=[card('fire')];await play(g,'technoRadar',first);assert.equal(g.p().hand.length,0);assert.equal(g.p().deck.length,1);
 for(const emptyDeck of [false,true]){const h=battle(),c=card('technoRadar');h.p().hand=emptyDeck?[c,card('fire')]:[c];if(emptyDeck)h.p().deck=[];assert.throws(()=>h.check({type:'play',id:c.id}),/手牌|牌库/);}
});
test('new Items and Rescue Board respect item lock, Sea Curse, and tool occupancy',()=>{
 for(const key of ['pokemonCatcher','enhancedHammer','technoRadar','rescueBoard']){const g=battle(),c=card(key);g.p().hand=[c,card('fire')];g.opp().active=g.makeMon(card('jellicent'));g.opp().bench[0].energies=[card('jet')];assert.throws(()=>g.check({type:'play',id:c.id}),/海之咒术/);g.opp().active=g.makeMon(card('charmander'));g.p().itemLockTurn=5;if(key!=='rescueBoard')assert.throws(()=>g.check({type:'play',id:c.id}),/物品封锁/);else{assert.doesNotThrow(()=>g.check({type:'play',id:c.id}));for(const m of inPlay(g.p()))m.tool=card('balloon');assert.throws(()=>g.check({type:'play',id:c.id}),/附着/);}}
});
test('Iron Bundle forces its opponent to choose, then discards itself and attachments without KO or prizes',async()=>{
 const g=battle(),p=g.p(),o=g.opp(),m=g.makeMon(card('ironBundle'));p.bench.push(m);m.energies=[card('water')];m.tool=card('rescueBoard');const target=o.bench[1],before=ids(g),prizes=o.prizes.length;await g.act({type:'ability',id:m.id},async s=>{assert.equal(s.owner,1);assert.equal(s.canCancel,false);assert.ok(s.options.every(x=>x.field.owner===1&&x.field.zone==='bench'));return [target.id];});assert.equal(o.active,target);assert.ok(!p.bench.includes(m));assert.ok(['ironBundle','water','rescueBoard'].every(key=>p.discard.some(c=>c.key===key)));assert.equal(o.prizes.length,prizes);assert.equal(p.koTurn,undefined);assert.equal(p.damageKoTurn,undefined);assert.equal(p.flags.retreated,undefined);assert.deepEqual(ids(g),before);
});
test('Iron Bundle cannot use Hyper Blower from active or without opposing bench; Damp does not prevent discarding',async()=>{
 const g=battle();g.p().active=g.makeMon(card('ironBundle'));assert.throws(()=>g.check({type:'ability',id:g.p().active.id}),/备战区/);const m=g.makeMon(card('ironBundle'));g.p().bench.push(m);g.opp().bench=[];assert.throws(()=>g.check({type:'ability',id:m.id}),/对手/);g.opp().bench=[g.makeMon(card('psyduck'))];await g.act({type:'ability',id:m.id},first);assert.ok(g.p().discard.some(c=>c.key==='ironBundle'));assert.equal(g.opp().active.stack[0].key,'psyduck');
});
test('Cooling Jet blocks only evolved targets, respects Mist, and switching clears the attack effect',async()=>{
 for(const key of ['gardevoir','charizard','miraidon'])for(const mist of [false,true]){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('ironBundle'));p.active.energies=['water','grass','metal'].map(card);o.active=g.makeMon(card(key));if(mist)o.active.energies=[card('mist')];await g.act({type:'attack',index:0},first);assert.equal(g.s.current,1);const blocked=CARDS[key].stage>0&&!mist;assert.equal(o.active.attackBlockedTurn===6,blocked);if(blocked)assert.throws(()=>g.check({type:'attack',index:0}),/冷却喷射/);const old=o.active;g.switchTo(o,o.bench[0].id);assert.equal(old.attackBlockedTurn,undefined);}
});
test('Flutter Mane suppresses only opposing active abilities and restores them immediately on switching',async()=>{
 const g=battle(),p=g.p(),o=g.opp();o.active=g.makeMon(card('flutterMane'));p.active=g.makeMon(card('mew'));p.bench=[g.makeMon(card('mew'))];assert.equal(g.abilityEffect(p.active),null);assert.equal(g.abilityEffect(p.bench[0]),'restart');assert.throws(()=>g.check({type:'ability',id:p.active.id}),/暗夜振翼/);assert.doesNotThrow(()=>g.check({type:'ability',id:p.bench[0].id}));g.switchTo(o,o.bench[0].id);assert.equal(g.abilityEffect(p.active),'restart');assert.equal(top(p.active).ability.name,'再起动');
 p.active=g.makeMon(card('flutterMane'));o.active=g.makeMon(card('flutterMane'));assert.equal(g.abilityEffect(p.active),'midnightFlutter');assert.equal(g.abilityEffect(o.active),'midnightFlutter');
});
test('Flutter Mane disables active Skyline, Seasoned Skill, Damp and Stubborn Heart while bench abilities remain effective',()=>{
 const g=battle(),p=g.p(),o=g.opp();o.active=g.makeMon(card('flutterMane'));p.active=g.makeMon(card('latias'));p.bench=[g.makeMon(card('mew'))];assert.equal(g.retreatCost(p.bench[0]),0);p.bench[0]=g.makeMon(card('charmander'));assert.equal(g.retreatCost(p.bench[0]),1);p.bench.push(g.makeMon(card('latias')));assert.equal(g.retreatCost(p.bench[0]),0);
 p.active=g.makeMon(card('bloodmoon'));o.prizes=o.prizes.slice(0,1);assert.equal(g.attackCost(p.active,top(p.active).attacks[0]),'CCCCC');g.switchTo(o,o.bench[0].id);assert.equal(g.attackCost(p.active,top(p.active).attacks[0]),'');
 o.active=g.makeMon(card('flutterMane'));p.active=g.makeMon(card('psyduck'));p.bench=[g.makeMon(card('dusknoir'))];assert.doesNotThrow(()=>g.check({type:'ability',id:p.bench[0].id}));p.bench.push(g.makeMon(card('psyduck')));assert.throws(()=>g.check({type:'ability',id:p.bench[0].id}),/湿气/);
 o.active=g.makeMon(card('pikachu'));p.active=g.makeMon(card('flutterMane'));assert.equal(g.calculateDamage(p.active,o.active,500).endured,false);g.switchTo(p,p.bench[0].id);assert.equal(g.calculateDamage(p.active,o.active,500).endured,true);
});
test('Flutter Mane prevents active evolution triggers but leaves bench evolution triggers usable',async()=>{
 for(const active of [true,false]){const g=battle(),p=g.p();g.opp().active=g.makeMon(card('flutterMane'));const m=g.makeMon(card('charmeleon'));m.born=1;if(active)p.active=m;else p.bench=[m];let prompted=false;await play(g,'charizard',async s=>{if(s.title.includes('选择进化'))return [m.id];prompted=true;return [];});assert.equal(prompted,!active);assert.equal(top(m).name,'喷火龙ex');}
});
test('Festival Dance recovers after Flutter Mane is knocked out, but stops when a new Flutter Mane is promoted',async()=>{
 for(const promotedFlutter of [false,true]){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('dipplin'));p.active.energies=[card('grass')];p.bench=[g.makeMon(card('thwackey'))];o.active=g.makeMon(card(promotedFlutter?'charmander':'flutterMane'));o.active.damage=top(o.active).hp-10;o.bench=[g.makeMon(card(promotedFlutter?'flutterMane':'charmander'))];g.s.stadium={card:card('grounds'),owner:0};if(!promotedFlutter)assert.throws(()=>g.check({type:'ability',id:p.bench[0].id}),/祭典乐舞/);await g.act({type:'attack',index:0},first);assert.equal(!!p.flags.combo,!promotedFlutter);assert.equal(g.s.current,promotedFlutter?1:0);}
});
test('Wonder Kiss cannot trigger from active Togekiss knocking out suppressing Flutter Mane; bench Togekiss can',async()=>{
 for(const active of [true,false]){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card(active?'togekiss':'charizard'));p.active.energies=Array.from({length:3},()=>card('fire'));p.bench=active?[]:[g.makeMon(card('togekiss'))];o.active=g.makeMon(card('flutterMane'));o.bench=[g.makeMon(card('charmander'))];await g.act({type:'attack',index:0},first);assert.equal(p.prizes.length,active?5:4);assert.equal(g.s.logs.some(l=>l.text.includes('奇迹之吻投币')),!active);}
});
test('Flutter Mane suppression changes Freezing Shroud sources and which Pokemon have an ability during checkup',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('froslass'));p.bench=[];o.active=g.makeMon(card('flutterMane'));await g.checkup(first);assert.equal(o.active.damage,0);p.bench.push(g.makeMon(card('froslass')));await g.checkup(first);assert.equal(p.active.damage,0);assert.equal(o.active.damage,10);
});
test('Hex Hurl allocates exactly two counters among bench targets, with Mist and Sphere protection',async()=>{
 for(const protection of ['none','mist','sphere']){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('flutterMane'));p.active.energies=Array.from({length:3},()=>card('grass'));o.active=g.makeMon(card('charizard'));o.bench=[g.makeMon(card('gholdengo'))];const target=o.bench[0];if(protection==='mist')target.energies=[card('mist')];if(protection==='sphere')o.bench.push(g.makeMon(card('rabsca')));await g.act({type:'attack',index:0},async s=>s.title.includes('分配几个')?['2']:s.title.includes('选择放置')?[target.id]:first(s));assert.equal(target.damage,protection==='none'?20:0);assert.equal(o.active.damage,90);}
});
test('Pecharunt swaps only eligible Dark bench Pokemon, poisons the new active, and shares the once-per-turn limit',async()=>{
 const g=battle(),p=g.p(),source=g.makeMon(card('pecharunt')),second=g.makeMon(card('pecharunt')),target=g.makeMon(card('nZorua')),old=p.active;p.bench=[source,second,target,g.makeMon(card('mew'))];old.status='asleep';old.poisoned=true;const before=ids(g);await g.act({type:'ability',id:source.id},async s=>{assert.deepEqual(s.options.map(x=>x.id),[target.id]);return [target.id];});assert.equal(p.active,target);assert.equal(target.poisoned,true);assert.equal(old.status,null);assert.equal(old.poisoned,false);assert.equal(p.flags.retreated,undefined);assert.equal(p.flags.energy,undefined);assert.deepEqual(ids(g),before);assert.throws(()=>g.check({type:'ability',id:second.id}),/同名/);
});
test('Pecharunt rejects missing targets, supports cancellation, and its active ability is suppressed by Flutter Mane',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('pecharunt'));assert.throws(()=>g.check({type:'ability',id:p.active.id}),/恶属性/);p.bench.push(g.makeMon(card('nZorua')));const before=structuredClone(g.s);await assert.rejects(g.act({type:'ability',id:p.active.id},async()=>null),ActionCancelled);assert.deepEqual(g.s,before);g.opp().active=g.makeMon(card('flutterMane'));assert.throws(()=>g.check({type:'ability',id:p.active.id}),/暗夜振翼/);
});
test('poison coexists with confusion and Burn, ticks on both turns and clears on switching or evolution',async()=>{
 const g=battle(),p=g.p();p.active.poisoned=true;p.active.burned=true;p.active.status='confused';await g.act({type:'end'},first);assert.equal(p.active.damage,30);assert.equal(p.active.poisoned,true);assert.equal(p.active.status,'confused');assert.equal(p.active.burned,false);await g.act({type:'end'},first);assert.equal(p.active.damage,40);const old=p.active;g.switchTo(p,p.bench[0].id);assert.equal(old.poisoned,false);assert.equal(old.status,null);const m=g.makeMon(card('nZorua'));p.bench.push(m);m.poisoned=true;g.evolve(m,card('nZoroark'));assert.equal(m.poisoned,false);
});
test('Festival Grounds prevents Pecharunt poison when the switched Pokemon has Energy',async()=>{
 const g=battle(),p=g.p(),source=g.makeMon(card('pecharunt')),target=g.makeMon(card('nZorua'));p.bench=[source,target];target.energies=[card('dark')];g.s.stadium={card:card('grounds'),owner:0};await g.act({type:'ability',id:source.id},first);assert.equal(p.active,target);assert.equal(target.poisoned,false);await g.act({type:'end'},first);assert.equal(target.damage,0);
});
test('poison KO gives normal prizes, never attack-damage bonuses or Last Damage KO flags',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card('nZorua'));p.active.damage=top(p.active).hp-10;p.active.poisoned=true;const owner=p.active.id;o.flags.briar=true;await g.act({type:'end'},first);assert.ok(p.discard.some(c=>c.id===owner));assert.equal(o.prizes.length,5);assert.equal(p.damageKoTurn,undefined);assert.equal(p.koTurn,undefined);assert.equal(g.s.current,1);
});
test('Irritated Burst counts opponents prizes in preview and execution, including Mew copying it',async()=>{
 for(const copied of [false,true])for(const taken of [0,2,4]){const g=battle(),p=g.p(),o=g.opp();p.active=g.makeMon(card(copied?'mew':'pecharunt'));p.active.energies=Array.from({length:3},()=>card('dark'));o.active=g.makeMon(card(copied?'pecharunt':'charizard'));o.prizes=o.prizes.slice(taken);const preview=g.previewAttack(0,null,copied?0:null);assert.equal(preview.targets[0].base,taken*60);await g.act({type:'attack',index:0,...(copied?{copyIndex:0}:{})},first);assert.ok(g.s.logs.some(l=>l.text.includes(`受到${taken*60}点`)));}
});
test('online Iron Bundle presents choice only to opponent and preserves private hand/deck projections',async()=>{
 const rooms=new Rooms(),a=rooms.create(),b=rooms.join(a.code),r=rooms.get(a.code),g=battle();r.game=g;r.phase='battle';const source=g.makeMon(card('ironBundle'));g.p().bench.push(source);g.p().hand=[card('judge')];g.opp().hand=[card('pecharunt')];rooms.action(r,0,{type:'ability',id:source.id},r.revision);await new Promise(resolve=>setImmediate(resolve));assert.equal(rooms.view(r,0).choice,null);const v=rooms.view(r,1),choice=v.choice;assert.ok(choice);assert.equal(choice.canCancel,false);assert.ok(v.state.players[0].hand.every(c=>c.hidden));assert.throws(()=>rooms.answer(r,0,choice.id,[choice.options[0].id]));rooms.answer(r,1,choice.id,[choice.options.at(-1).id]);await r.task;assert.equal(r.busy,false);assert.ok(g.p().discard.some(c=>c.id===source.id));assert.equal(rooms.view(r,0).choice,null);
});
