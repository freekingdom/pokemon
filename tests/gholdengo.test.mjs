import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,top,def,inPlay,RuleError} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {deckStats,validateDeck,initialCollection,normalizeCollection} from '../dist/decks.js';
let uid=120000;const card=key=>({key,id:`gold-${uid++}`});
const first=async s=>s.options.slice(0,s.min).map(o=>o.id),full=async s=>s.options.slice(0,s.max).map(o=>o.id);
function battle(){let n=67;const g=new Game(null,()=>((n=Math.imul(n,1664525)+1013904223|0)>>>0)/4294967296);g.newGame(0,[DECKS[4],DECKS[3]]);Object.assign(g.s,{phase:'play',current:0,turn:5});for(const p of g.s.players){p.active=g.makeMon(card('genesect'));p.bench=[];p.hand=[];p.deck=Array.from({length:20},()=>card('metal'));p.discard=[];p.prizes=Array.from({length:6},()=>card('metal'));p.flags={};p.turns=3;}return g;}
async function play(g,key,choose=full){const c=card(key);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;}
function evolved(g,keys){const stack=keys.map(card),m=g.makeMon(stack[0]);m.stack=stack;m.born=1;return m;}

test('Gholdengo screenshot quantities are exactly 15 Pokemon, 34 Trainers, 11 Energy and one ACE',()=>{
 const d=DECKS[4];assert.equal(d.id,'preset-gholdengo');assert.equal(validateDeck(d).valid,true);
 assert.deepEqual(d.list,{togepi:1,munkidoriM2c:1,gimmighoul:4,togekiss:1,fezM2c:1,genesect:2,galarMeowth:1,gholdengo:4,arven:3,boss:3,turo:1,cipher:4,artazon:1,levincia:1,nest:3,candy:1,pokegear:1,picnic:1,superretrieval:4,vessel:1,poffin:4,stretcher:1,energypro:1,pad:1,balloon:3,dark:1,fighting:1,fire:1,grass:1,lightning:2,metal:3,psychic:1,water:1});
 const s=deckStats(d.list);assert.deepEqual([s.pokemon,s.trainer,s.energy,s.ace],[15,34,11,1]);assert.equal(CARDS.galarMeowth.cardIndex,'080');assert.equal(CARDS.genesect.set,'CSV10.5C');assert.equal(CARDS.togekiss.set,'SVP');
 for(const k of ['gimmighoul','gholdengo','munkidoriM2c','fezM2c'])assert.equal(CARDS[k].set,'CSVM2cC');
});
test('Gholdengo preset is added once while old edits, custom decks, selections and current game survive',()=>{
 const old=initialCollection();old.decks=old.decks.slice(0,4);old.decks[3].name='我的雪妖女';old.decks.push({id:'custom-gold',name:'我的草稿',list:{gholdengo:2,metal:5}});old.selected=['preset-froslass','custom-gold'];const game=battle(),snapshot=structuredClone(game.s),next=normalizeCollection(old);
 assert.deepEqual(next.selected,old.selected);assert.deepEqual(next.decks.slice(0,old.decks.length).map(d=>({id:d.id,name:d.name,list:d.list})),old.decks.map(d=>({id:d.id,name:d.name,list:d.list})));assert.equal(next.decks.length,DECKS.length+1);assert.equal(normalizeCollection(next).decks.length,DECKS.length+1);assert.deepEqual(game.s,snapshot);
});
test('Coin Bonus draws two on the Active, one on the bench and is per Pokemon per turn',async()=>{
 const g=battle(),p=g.p();p.active=evolved(g,['gimmighoul','gholdengo']);const m=evolved(g,['gimmighoul','gholdengo']);p.bench=[m];
 await g.act({type:'ability',id:p.active.id},first);assert.equal(p.hand.length,2);await g.act({type:'ability',id:m.id},first);assert.equal(p.hand.length,3);assert.throws(()=>g.check({type:'ability',id:m.id}),/已经/);g.switchTo(p,m.id);assert.throws(()=>g.check({type:'ability',id:m.id}),/已经/);
 p.active.used=-1;p.deck=[card('metal')];await g.act({type:'ability',id:p.active.id},first);assert.equal(p.hand.length,4);assert.equal(g.s.phase,'play');p.active.used=-1;assert.throws(()=>g.check({type:'ability',id:p.active.id}),/牌库为空/);
});
test('Metallic Signal reveals up to two Metal evolution Pokemon and each Genesect may use it',async()=>{
 const g=battle(),p=g.p(),second=g.makeMon(card('genesect'));p.bench=[second];p.deck=['gholdengo','gholdengo','genesect','galarMeowth','togekiss','metal'].map(card);let offered=[];
 await g.act({type:'ability',id:p.active.id},async s=>{offered=s.options.map(o=>o.card.key);return full(s);});assert.deepEqual(offered,['gholdengo','gholdengo']);assert.equal(p.hand.length,2);assert.throws(()=>g.check({type:'ability',id:p.active.id}),/已经/);p.deck.push(card('gholdengo'));await g.act({type:'ability',id:second.id},full);assert.equal(p.hand.length,3);assert.ok(g.s.logs.some(l=>l.text.includes('赛富豪ex')));
});
test('Make It Rain previews selected Energy and discards only those hand basics, preserving attachments',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=evolved(g,['gimmighoul','gholdengo']);p.active.energies=[card('metal')];p.hand=['metal','fire','water','jet','boss'].map(card);const selected=[p.hand[0].id,p.hand[2].id];
 const before=structuredClone(g.s);assert.equal(g.previewAttack(0).targets[0].damage,150);assert.equal(g.previewAttack(0,selected).targets[0].damage,100);assert.deepEqual(g.s,before);
 await g.act({type:'attack',index:0,energyIds:selected},first);assert.equal(o.active.damage,100);assert.deepEqual(p.discard.map(c=>c.key),['metal','water']);assert.deepEqual(p.hand.map(c=>c.key),['fire','jet','boss']);assert.equal(p.active.energies[0].key,'metal');
});
test('Make It Rain validates hand-only basics, uniqueness and Metal cost; zero selection does zero damage',async()=>{
 const g=battle(),p=g.p();p.active=evolved(g,['gimmighoul','gholdengo']);p.active.energies=[card('metal')];p.hand=['jet','metal'].map(card);
 for(const ids of [[p.hand[0].id],[p.active.energies[0].id],[p.hand[1].id,p.hand[1].id],['missing']])assert.throws(()=>g.check({type:'attack',index:0,energyIds:ids}),RuleError);
 p.active.energies=[card('grass')];assert.throws(()=>g.check({type:'attack',index:0,energyIds:[]}),/能量/);p.active.energies=[card('metal')];p.active.tool=card('vitality');await g.act({type:'attack',index:0,energyIds:[]},first);assert.equal(g.p(1).active.damage,0);assert.equal(p.hand.length,2);
});
test('Make It Rain supports manual engine choices, but confusion tails never discards selected hand Energy',async()=>{
 const g=battle(),p=g.p();p.active=evolved(g,['gimmighoul','gholdengo']);p.active.energies=[card('metal')];p.hand=['metal','fire','jet'].map(card);let offered=[];await g.act({type:'attack',index:0},async s=>{offered=s.options.map(o=>o.card.key);return [s.options[1].id];});assert.deepEqual(offered,['metal','fire']);assert.equal(g.p(1).active.damage,50);
 const h=battle(),q=h.p();q.active=evolved(h,['gimmighoul','gholdengo']);q.active.energies=[card('metal')];q.active.status='confused';q.hand=[card('metal')];h.rng=()=>.9;await h.act({type:'attack',index:0,energyIds:[q.hand[0].id]},first);assert.equal(q.hand.length,1);assert.equal(q.discard.length,0);assert.equal(q.active.damage,30);
});
test('Make It Rain shares weakness, resistance, tool and Protect Charge calculations with its preview',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active=evolved(g,['gimmighoul','gholdengo']);p.active.energies=[card('metal')];p.active.tool=card('vitality');p.hand=[card('metal'),card('fire')];o.active=g.makeMon(card('togekiss'));o.active.damageReductionTurn=g.s.turn;const ids=p.hand.map(c=>c.id),preview=g.previewAttack(0,ids).targets[0];assert.equal(preview.damage,190);o.bench=[g.makeMon(card('genesect'))];await g.act({type:'attack',index:0,energyIds:ids},first);assert.equal(p.prizes.length,5);assert.ok(g.s.logs.some(l=>l.text.includes('190点伤害')));
});
test('Superior Energy Retrieval excludes freshly discarded costs, permits fewer than four and cancels before payment',async()=>{
 const g=battle(),p=g.p(),c=card('superretrieval');p.hand=[c,card('metal'),card('fire')];assert.throws(()=>g.check({type:'play',id:c.id}),/弃牌区/);const original=[card('metal'),card('water'),card('jet')];p.discard=original;const state=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async()=>null),RuleError);assert.deepEqual(g.s,state);
 const q=g.p();let costs;await g.act({type:'play',id:c.id},async s=>{if(s.title.includes('另外')){costs=s.options.map(o=>o.id);return full(s);}assert.ok(s.options.every(o=>!costs.includes(o.id)&&def(o.card).basic));return [s.options[0].id];});assert.equal(q.hand.length,1);assert.equal(q.hand[0].id,original[0].id);assert.ok(q.discard.some(c=>c.key==='fire'));assert.ok(q.discard.some(c=>c.id===original[1].id));
});
test('Earthen Vessel requires another card, permits cancelling before cost and searches only basic Energy',async()=>{
 const g=battle(),p=g.p(),c=card('vessel');p.hand=[c];assert.throws(()=>g.check({type:'play',id:c.id}),/另外1/);p.hand.push(card('boss'));p.deck=['metal','water','jet','gholdengo'].map(card);const before=structuredClone(g.s);await assert.rejects(g.act({type:'play',id:c.id},async()=>null),RuleError);assert.deepEqual(g.s,before);
 await g.act({type:'play',id:c.id},full);assert.deepEqual(g.p().hand.map(c=>c.key),['metal','water']);assert.deepEqual(g.p().discard.map(c=>c.key),['vessel','boss']);
});
test('Energy Search Pro can fetch all eight distinct basic types but never a repeated type or special Energy',async()=>{
 const g=battle(),p=g.p();p.deck=['metal','metal','water','fire','grass','dark','fighting','lightning','psychic','jet'].map(card);await play(g,'energypro',async s=>{const types=s.options.map(o=>def(o.card).energy);assert.ok(!types.some(t=>p.hand.some(c=>def(c).energy===t)));return s.options.length?[s.options[0].id]:[];});assert.equal(p.hand.length,8);assert.equal(new Set(p.hand.map(c=>def(c).energy)).size,8);assert.ok(!p.hand.some(c=>c.key==='jet'));assert.equal(p.deck.length,2);
});
test('Ciphermaniac selects exactly two arbitrary cards, orders the top privately and handles a one-card deck',async()=>{
 const g=battle(),p=g.p();p.deck=['metal','water','gholdengo','fire'].map(card);const ids=[p.deck[1].id,p.deck[2].id];await play(g,'cipher',async s=>s.title.includes('最上方')?[ids[1]]:ids);assert.deepEqual(p.deck.slice(0,2).map(c=>c.id),[ids[1],ids[0]]);assert.equal(p.hand.length,0);assert.equal(p.flags.supporter,true);assert.ok(!g.s.logs.some(l=>l.text.includes('赛富豪ex')));
 const h=battle();h.p().deck=[card('water')];await play(h,'cipher',full);assert.equal(h.p().deck.length,1);assert.equal(h.p().deck[0].key,'water');
});
test('Pokegear sees at most seven, only selects a Supporter, reveals it and leaves others in deck',async()=>{
 const g=battle(),p=g.p();p.deck=['metal','water','fire','arven','grass','dark','jet','boss'].map(card);await play(g,'pokegear',async s=>{assert.equal(s.view.length,7);assert.deepEqual(s.options.map(o=>o.card.key),['arven']);return full(s);});assert.deepEqual(p.hand.map(c=>c.key),['arven']);assert.equal(p.deck.length,7);assert.ok(p.deck.some(c=>c.key==='boss'));
 const h=battle();h.p().deck=[card('metal')];await play(h,'pokegear',first);assert.equal(h.p().hand.length,0);assert.equal(h.p().deck.length,1);
});
test('Levincia recovers only basic Lightning, once per player turn, with no deck requirement',async()=>{
 const g=battle(),p=g.p();g.s.stadium={card:card('levincia'),owner:1,usedTurn:-1};p.deck=[];p.discard=['lightning','lightning','metal','jet'].map(card);await g.act({type:'stadium'},full);assert.deepEqual(p.hand.map(c=>c.key),['lightning','lightning']);assert.throws(()=>g.check({type:'stadium'}),/已经使用/);await g.act({type:'end'},first);g.p().discard=[card('lightning')];await g.act({type:'stadium'},full);assert.equal(g.p().hand.at(-1).key,'lightning');
});
test('Protect Charge reduces only next opposing turn after weakness and clears on switching or evolution',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.active.energies=['metal','metal','fire'].map(card);const user=p.active;p.bench=[g.makeMon(card('gimmighoul'))];o.active=g.makeMon(card('charmander'));o.active.energies=[card('fire'),card('fire')];const replacement=g.makeMon(card('charmander'));replacement.energies=[card('fire'),card('fire')];o.bench=[replacement];await g.act({type:'attack',index:0},first);assert.equal(user.damageReductionTurn,g.s.turn);assert.equal(g.previewAttack(1).targets[0].damage,30);await g.act({type:'attack',index:1},first);assert.equal(user.damage,30);assert.equal(g.calculateDamage(o.active,user,50).damage,100);g.switchTo(p,p.bench[0].id);assert.equal(user.damageReductionTurn,undefined);
 const mon=g.makeMon(card('gimmighoul'));mon.damageReductionTurn=100;g.evolve(mon,card('gholdengo'));assert.equal(mon.damageReductionTurn,undefined);
});
test('Wonder Kiss flips once for an active KO, can add an ex prize, never for a bench-only KO',async()=>{
 for(const heads of [true,false]){const g=battle(),p=g.p(),o=g.opp();p.bench=[g.makeMon(card('togekiss')),g.makeMon(card('togekiss'))];o.active.damage=220;o.bench=[g.makeMon(card('genesect'))];let flips=0;g.rng=()=>{flips++;return heads?.1:.9;};await g.resolveKOs(first,false);assert.equal(flips,1);assert.equal(p.prizes.length,heads?3:4);}
 const h=battle();h.p().bench=[h.makeMon(card('togekiss'))];const ko=h.makeMon(card('genesect'));ko.damage=220;h.opp().bench=[ko];h.rng=()=>{assert.fail('bench-only KO must not flip');};await h.resolveKOs(first,false);assert.equal(h.p().prizes.length,4);
});
test('Wonder Kiss can take the last Prize and also triggers for checkup and ability KOs',async()=>{
 const g=battle(),p=g.p(),o=g.opp();p.bench=[g.makeMon(card('togekiss')),g.makeMon(card('froslass'))];o.active.damage=210;o.bench=[g.makeMon(card('genesect'))];p.prizes=[card('metal'),card('metal'),card('metal')];g.rng=()=>.1;await g.act({type:'end'},first);assert.equal(g.s.phase,'finished');assert.equal(g.s.winner,0);assert.ok(g.s.logs.some(l=>l.text.includes('奇迹之吻')));
 const h=battle();h.p().bench=[h.makeMon(card('togekiss'))];h.opp().active.damage=220;h.opp().bench=[h.makeMon(card('genesect'))];h.rng=()=>.1;await h.resolveKOs(first,false);assert.equal(h.p().prizes.length,3);
});
test('Rare Candy follows Togepi lineage without needing Togetic in the card shop',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('togepi'));p.active.born=1;p.active.damage=10;p.active.energies=[card('metal')];p.hand=[card('togekiss')];await play(g,'candy',full);assert.equal(top(p.active).name,'波克基斯');assert.equal(p.active.stack.length,2);assert.equal(p.active.damage,10);assert.equal(p.active.energies.length,1);
 const h=battle();h.p().hand=[card('togekiss'),card('candy')];assert.throws(()=>h.check({type:'play',id:h.p().hand[1].id}),/匹配/);
});
test('Galarian Meowth uses the actual anniversary Pay Day and hand-size attack, not an unrelated ability',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('galarMeowth'));assert.equal(top(p.active).ability,null);p.active.energies=[card('metal')];p.hand=['fire','water','grass'].map(card);assert.equal(g.previewAttack(1).targets[0].damage,30);await g.act({type:'attack',index:0},first);assert.equal(p.hand.length,4);assert.equal(g.p(1).active.damage,10);
});
test('Gimmighoul Messenger searches only basic Energy and Togepi chooses a face-down hand card before revealing it',async()=>{
 const g=battle(),p=g.p();p.active=g.makeMon(card('gimmighoul'));p.active.energies=[card('metal')];p.deck=['water','metal','jet','boss'].map(card);await g.act({type:'attack',index:0},full);assert.deepEqual(p.hand.map(c=>c.key),['water','metal']);assert.equal(g.p(1).active.damage,0);
 const h=battle(),q=h.p(),o=h.opp();q.active=h.makeMon(card('togepi'));q.active.energies=[card('metal')];o.hand=[card('boss'),card('fire')];const chosen=o.hand[1];let steps=0;await h.act({type:'attack',index:0},async s=>{steps++;if(s.hidden){assert.equal(s.owner,0);assert.equal(s.hiddenLabel,'对手手牌');return [chosen.id];}assert.equal(s.view[0].id,chosen.id);return [];});assert.equal(steps,2);assert.deepEqual(o.hand.map(c=>c.key),['boss','metal']);assert.ok(o.deck.some(c=>c.id===chosen.id));
});
