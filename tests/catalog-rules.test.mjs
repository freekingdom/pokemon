import test from 'node:test';
import assert from 'node:assert/strict';
import {Game,top} from '../dist/engine.js';
import {CARDS,DECKS} from '../dist/data.js';
import {CATALOG_RULES} from '../dist/catalog-rules.js';
import {cardAddError,validateDeck} from '../dist/decks.js';
import {isStage6Deck} from '../dist/ppo-card-pool.js';

let seq=0;
const card=key=>({key,id:'rules-'+seq++});
const min=s=>s.options.slice(0,s.min).map(x=>x.id);
const max=s=>s.options.slice(0,s.max).map(x=>x.id);
function battle(a='miraidon',b='charizard'){
 const g=new Game(null,()=>.2);
 g.newGame(0);
 Object.assign(g.s,{phase:'play',turn:5,current:0});
 for(const [i,p] of g.s.players.entries()){
  p.active=g.makeMon(card(i?b:a));p.active.born=1;
  p.bench=['pidgey','joltik'].map(k=>g.makeMon(card(k)));
  p.hand=[];p.discard=[];p.deck=Array.from({length:15},()=>card('grass'));
  p.prizes=Array.from({length:6},()=>card('fire'));p.turns=3;p.flags={};
 }
 return g;
}
async function play(g,k,choose=min){
 const c=card(k);g.p().hand.push(c);await g.act({type:'play',id:c.id},choose);return c;
}
const use=(g,m=g.p().active,choose=min)=>g.act({type:'ability',id:m.id},choose);
const stadium={type:'stadium'};
const attack=index=>({type:'attack',index});

test('29 distinct CN records use verified print ids, can enter constructed decks and stay outside PPO',()=>{
 const keys=Object.keys(CATALOG_RULES);
 assert.equal(keys.length,29);
 const prints=new Set(Object.entries(CARDS).filter(([key])=>!keys.includes(key)).map(([,c])=>c.sourceUrl));
 for(const key of keys){
  const c=CARDS[key];
  assert.equal(c.sourceUrl,'https://tcg.mik.moe/card/'+c.set+'/'+c.cardIndex);
  assert.ok(!prints.has(c.sourceUrl));prints.add(c.sourceUrl);
  assert.ok(!c.textOnly&&c.image&&c.imageWebp&&c.imageOriginal);
  assert.equal(isStage6Deck({list:{[key]:1}}),false);
  assert.ok(validateDeck({name:'验证卡组',list:{[key]:1,joltik:2,lightning:57}}).valid,key);
 }
 assert.ok(cardAddError({grandTree:1},'enrichingEnergy'));
 assert.ok(!CARDS.battleCage);
 assert.ok(DECKS.every(isStage6Deck));
});

test('Generator privately views the top five and distributes only basic lightning to lightning bench',async()=>{
 const g=battle(),p=g.p();p.bench.push(g.makeMon(card('magnemite')));
 p.deck=['lightning','grass','prismEnergy','lightning','fire','lightning'].map(card);
 let count=0;
 await play(g,'electricGenerator',s=>{
  if(s.view){assert.equal(s.view.length,5);assert.equal(s.options.length,2);assert.equal(s.canCancel,false);return max(s);}
  assert.deepEqual(s.options.map(x=>x.id),p.bench.slice(1).map(m=>m.id));
  return [s.options[count++].id];
 });
 assert.deepEqual(p.bench.map(m=>m.energies.length),[0,1,1]);
 assert.equal(p.deck.length,4);assert.ok(!p.flags.energy);
 const h=battle();h.p().bench.pop();await assert.rejects(play(h,'electricGenerator'),/备战/);
});

test('Overvolt transfers basic cards, prizes self KO, and respects Damp',async()=>{
 const g=battle(),p=g.p(),m=g.makeMon(card('magneton'));p.bench.push(m);
 p.discard=['fire','water','metal','grass','spikyEnergy'].map(card);
 await use(g,m,max);
 assert.deepEqual(p.active.energies.map(c=>c.key),['fire','water','metal']);
 assert.equal(g.opp().prizes.length,5);assert.ok(!p.bench.includes(m));assert.ok(!p.flags.energy);
 const h=battle('magneton','psyduck');await assert.rejects(use(h),/湿气/);
 const k=battle('magneton');await use(k);assert.equal(k.opp().prizes.length,5);
});

test('Dudunsparce draws first then returns its full stack without a prize, Abra must be active',async()=>{
 const g=battle('dunsparce'),p=g.p(),m=p.active;
 await play(g,'dudunsparce');m.tool=card('rigidBand');m.energies=[card('prismEnergy')];
 await use(g);
 assert.deepEqual(p.hand.map(c=>c.key),['grass','grass','grass']);
 for(const key of ['dunsparce','dudunsparce','prismEnergy','rigidBand'])assert.ok(p.deck.some(c=>c.key===key));
 assert.equal(top(p.active).key,'pidgey');assert.equal(g.opp().prizes.length,6);
 const h=battle('abra');await assert.rejects(use(h,h.p().bench[0]=h.makeMon(card('abra'))),/战斗场/);
 await use(h);assert.equal(h.p().deck.length,16);assert.equal(h.p().hand.length,0);
});

test('Blissey transfers only a basic energy to a different Pokemon once and optionally refills to six',async()=>{
 const g=battle('chansey'),p=g.p(),m=p.active;
 await play(g,'blissey');m.energies=['prismEnergy','fire','water','grass'].map(card);
 await use(g);
 assert.equal(p.bench[0].energies[0].key,'fire');assert.equal(m.energies.length,3);
 await assert.rejects(use(g),/已经使用/);
 await g.act(attack(0),min);assert.equal(p.hand.length,6);
 const h=battle('blissey');h.p().active.energies=['grass','fire','water'].map(card);
 await h.act(attack(0),s=>s.title.includes('报恩')?['no']:min(s));assert.equal(h.p(0).hand.length,0);
});

test('Chansey can use its attach attack after a manual attachment without moving special energy',async()=>{
 const g=battle('chansey'),p=g.p();await play(g,'fire');p.hand=['grass','enrichingEnergy'].map(card);
 await g.act(attack(0),min);
 assert.deepEqual(p.active.energies.map(c=>c.key),['fire','grass']);assert.equal(p.hand.length,1);
});

test('Toxic Powder needs Booster, poisons both actives and unlocks Guts Swing + Mochi',async()=>{
 const g=battle('conkeldurr'),p=g.p(),m=p.active,b=g.makeMon(card('bruteBonnet'));p.bench.push(b);
 await assert.rejects(use(g,b),/古代/);
 m.tool=card('bindingMochi');b.tool=card('ancientBooster');
 assert.throws(()=>g.check(attack(1)),/能量/);
 await use(g,b);assert.ok(m.poisoned&&g.opp().active.poisoned);
 assert.equal(g.attackCost(m,top(m).attacks[1]),'');assert.equal(g.previewAttack(1).targets[0].damage,290);
 m.status='asleep';assert.throws(()=>g.check(attack(1)),/睡眠/);
 m.status=null;await g.act(attack(1),min);assert.equal(g.p(1).active.damage,300);
});

test('Gurdurr deals damage and mills in addition to the next turn draw, Conkeldurr confuses itself',async()=>{
 const g=battle('gurdurr'),o=g.opp();g.p().active.energies=['fighting','grass','fire'].map(card);
 await g.act(attack(1),min);assert.equal(o.active.damage,60);assert.equal(o.discard.length,1);assert.equal(o.deck.length,13);
 const h=battle('conkeldurr');h.p().active.energies=[card('fighting')];
 await h.act(attack(0),min);assert.equal(h.p(0).active.status,'confused');
});

test('Psychic counts energy units, Strange Hacking redistributes only unprotected counters before KO',async()=>{
 const g=battle('alakazam'),o=g.opp();g.p().active.energies=[card('psychic')];
 o.active.energies=[card('neoUpper')];o.active.damage=50;o.bench[0].energies=[card('mist')];
 assert.equal(g.previewAttack(1).targets[0].damage,110);
 await g.act(attack(0),s=>{
  if(s.title.includes('接收'))assert.deepEqual(s.options.map(x=>x.id),[o.bench[1].id]);
  return max(s);
 });
 assert.equal(o.active.status,'confused');assert.equal(o.active.damage,0);assert.equal(o.bench.length,1);
 assert.equal(g.p(0).prizes.length,5);assert.equal(o.damageKoTurn,undefined);
 const h=battle('kadabra');h.opp().active.energies=[card('fire')];assert.equal(h.previewAttack(0).targets[0].damage,40);
});

test('Brock searches disjoint choices and Eri reveals privately, discarding items only',async()=>{
 for(const mode of ['basic','evolved']){
  const g=battle();g.p().deck=['timburr','abra','alakazam','fire'].map(card);
  await play(g,'brock',s=>s.options[0]?.id==='basic'?[mode]:max(s));
  assert.deepEqual(g.p().hand.map(c=>c.key),mode==='basic'?['timburr','abra']:['alakazam']);
 }
 const g=battle(),o=g.opp();o.hand=['ultra','penny','rockyHelmet','candy','nest'].map(card);
 await play(g,'eri',s=>{assert.equal(s.owner,0);assert.equal(s.view.length,5);assert.equal(s.max,2);assert.equal(s.canCancel,false);return max(s);});
 assert.deepEqual(o.hand.map(c=>c.key),['penny','rockyHelmet','nest']);
 assert.ok(!JSON.stringify(g.s.logs).includes('牡丹'));
});

test('Sacred Ash recovers five Pokemon at most and shuffles away known top',async()=>{
 const g=battle(),p=g.p();p.discard=['fire','penny',...Array(6).fill('abra')].map(card);
 g.deckKnowledge.remember(0,p.deck.slice(0,2),'test',5);await play(g,'sacredAsh',max);
 assert.equal(p.deck.length,20);assert.deepEqual(p.discard.map(x=>x.key),['fire','penny','abra','sacredAsh']);
 assert.deepEqual(g.deckKnowledge.facts(0).cards,[]);
});

test('Night Academy preserves known order and works with empty deck, Town Store fetches only tools',async()=>{
 const g=battle(),p=g.p();p.hand=[card('abra')];g.deckKnowledge.remember(0,p.deck.slice(0,1),'test',5);
 await play(g,'nightAcademy');await g.act(stadium,min);
 assert.deepEqual(g.deckKnowledge.facts(0).cards.map(c=>c.key),['abra','grass']);assert.equal(p.deck[0].key,'abra');
 assert.throws(()=>g.check(stadium),/已经使用/);
 const h=battle();h.p().deck=[];h.p().hand=[card('fire')];await play(h,'nightAcademy');await h.act(stadium,min);assert.equal(h.p().deck.length,1);
 const k=battle();k.p().deck=['fire','candy','gravityGem'].map(card);await play(k,'townStore');await k.act(stadium,max);
 assert.equal(k.p().hand[0].key,'gravityGem');
});

test('Grand Tree respects first turn and new entrants, can chain two legal deck evolutions',async()=>{
 const g=battle('timburr'),p=g.p();p.deck=['conkeldurr','gurdurr','alakazam'].map(card);
 await play(g,'grandTree');p.turns=1;assert.throws(()=>g.check(stadium));p.turns=2;
 p.active.born=g.s.turn;assert.throws(()=>g.check(stadium));p.active.born=1;await g.act(stadium,max);
 assert.deepEqual(p.active.stack.map(c=>c.key),['timburr','gurdurr','conkeldurr']);
 assert.equal(p.deck.length,1);assert.throws(()=>g.check(stadium));
});

test('Retreat stacks both active Gems, Beach discount only on basics, jamming disables tools',()=>{
 const g=battle('timburr','gurdurr'),m=g.p().active,t=g.opp().active;
 m.tool=card('gravityGem');t.tool=card('gravityGem');assert.equal(g.retreatCost(m),4);
 g.s.stadium={card:card('beachCourt')};assert.equal(g.retreatCost(m),3);assert.equal(g.retreatCost(t),5);
 g.s.stadium={card:card('jamming')};assert.equal(g.retreatCost(m),2);
});

test('Prism changes on evolution, Enriching draws four only from hand',async()=>{
 const g=battle('timburr'),m=g.p().active;await play(g,'prismEnergy');assert.ok(g.provides(m,'F'));
 await play(g,'gurdurr');assert.ok(!g.provides(m,'F'));assert.deepEqual(g.energyPool(m),['C']);
 const h=battle();await play(h,'enrichingEnergy');assert.equal(h.p().hand.length,4);
});

test('Chestplate and Band reduce damage after weakness, never below zero or when disabled',()=>{
 const g=battle('kadabra','gurdurr'),m=g.p().active,t=g.opp().active;
 for(const key of ['rockChestplate','rigidBand']){
  t.tool=card(key);assert.equal(g.calculateDamage(m,t,40).damage,50);
  assert.equal(g.calculateDamage(m,t,20,true).damage,0);
 }
 g.s.stadium={card:card('jamming')};assert.equal(g.calculateDamage(m,t,40).damage,80);
});

test('Helmet and multiple Spiky Energy trigger through a knockout, never on zero damage or bench damage',async()=>{
 const g=battle('magnemite','joltik'),m=g.p().active,t=g.opp().active;
 m.energies=[card('lightning')];t.tool=card('rockyHelmet');t.energies=['spikyEnergy','spikyEnergy'].map(card);
 g.damage(m,t,0);assert.equal(m.damage,0);
 const bench=g.opp().bench[0];bench.tool=card('rockyHelmet');g.damage(m,bench,10,true);assert.equal(m.damage,0);
 t.damage=10;await g.act(attack(0),min);
 assert.equal(g.p(0).prizes.length,5);assert.equal(g.p(1).prizes.length,5);
});

test('AI receives usable card descriptions and accounts for the stadium leaving hand',async()=>{
 const {cardUseEffect}=await import('../server/ai-facts.mjs');
 const {legalActions,rankActions,observation}=await import('../server/ai-policy.mjs');
 const g=battle('blissey'),r={game:g,phase:'battle'},p=g.p();
 p.hand=[card('nightAcademy')];
 assert.equal(cardUseEffect(g,0,p.hand[0]).separateActivation.availableAfterPlay,false);
 p.hand.push(card('abra'));
 assert.equal(cardUseEffect(g,0,p.hand[0]).separateActivation.availableAfterPlay,true);
 p.hand=Object.keys(CATALOG_RULES).map(card);
 p.active.energies=[card('grass')];
 const obs=observation(r,0);
 const ranked=rankActions(r,0,legalActions(r,0));
 assert.ok(ranked.some(x=>x.action.type==='ability'&&x.action.id===p.active.id));
 for(const c of p.hand){
  assert.equal(obs.cardRules[c.key].name,CARDS[c.key].name);
  assert.doesNotThrow(()=>cardUseEffect(g,0,c));
 }
});

test('catalog search handles aliases, and CN scans appear in detail and deck covers',async t=>{
 const {createCollectionUI}=await import('../dist/collection.js');
 const events={},results={},button={};let details;
 const app={addEventListener:(k,cb)=>{events[k]=cb;},querySelector:()=>results,ownerDocument:{querySelector:()=>button}};
 const prev=globalThis.window;
 t.after(()=>{if(prev===undefined)delete globalThis.window;else globalThis.window=prev;});
 globalThis.window={scrollTo(){}};
 const d={name:'试验',id:'d',list:{blissey:2,chansey:3,fire:55}};
 const ui=createCollectionUI({app,esc:String,header:()=>'',cardHTML:({key})=>CARDS[key].name,
  getUser:()=>({}),getCollection:()=>({decks:[d],selected:['d','d']}),legacyDecks:()=>[],
  dialog:(name,body)=>{details=body;},toast:assert.fail});
 ui.open();
 assert.match(app.innerHTML,/239种简中/);
 for(const [value,name] of [['比瓦','枇琶'],['刺刺能量','尖钉能量'],['伟大之树','伟大巨树']]){
  events.input({target:{id:'card-search',value}});assert.ok(results.innerHTML.includes(name));
 }
 for(const key of Object.keys(CATALOG_RULES)){
  events.click({target:{closest:()=>({dataset:{lib:'card',key}})}});
  assert.ok(details.includes(CARDS[key].imageOriginal));
  assert.doesNotMatch(details,/undefined|src=""/);
 }
 ui.open('decks');assert.ok(app.innerHTML.includes(CARDS.blissey.imageWebp));assert.doesNotMatch(app.innerHTML,/src="undefined"/);
});
