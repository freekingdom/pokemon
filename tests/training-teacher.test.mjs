import assert from 'node:assert/strict';
import test from 'node:test';
import {CARDS, DECKS} from '../dist/data.js';
import {Game} from '../dist/engine.js';
import {TrainingEnv, trainingCatalog} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';
import {canSwitchToBenchNow, planEnergyPayment, rankTeacherActions, teacherAnswer, teacherAgent} from '../training/teacher.mjs';

function makeMon(id, keys, {energies = [], tool = null, damage = 0, born = 0, evolved = -1} = {}) {
 return {
  id,
  stack: keys.map((key, i) => ({key, id: `${id}-s${i}`})),
  energies: energies.map((key, i) => ({key, id: `${id}-e${i}`})),
  tool: tool ? {key: tool, id: `${id}-t`} : null,
  damage,
  born,
  evolved,
  used: -1,
  status: null,
 };
}

function makeState({turn = 4, current = 1, stadium = null, p0 = {}, p1 = {}} = {}) {
 const basePlayer = (idx, over) => ({
  name: `P${idx}`,
  deckId: idx === 0 ? 'preset-festival' : 'preset-gholdengo',
  deckList: {...DECKS.find(d => d.id === (over.deckId || (idx === 0 ? 'preset-festival' : 'preset-gholdengo'))).list},
  deck: [],
  hand: [],
  discard: [],
  prizes: Array.from({length: over.prizeCount ?? 6}, (_, i) => ({key: 'grass', id: `${idx}-pr${i}`})),
  active: null,
  bench: [],
  turns: 2,
  mulligans: 0,
  flags: {},
  lastKO: false,
  lastDamageKO: false,
  koNow: false,
  damageKoNow: false,
  ...over,
 });
 return {
  version: 1,
  phase: 'play',
  turn,
  first: 0,
  current,
  setupDone: [true, true],
  stadium,
  winner: null,
  reason: null,
  logs: [],
  players: [basePlayer(0, p0), basePlayer(1, p1)],
 };
}

test('Principle 1: mulligan bonus draw always takes maximum extra cards', () => {
 const g = new Game(makeState());
 const spec = {
  title: '对手多重抽3次，选择额外抽牌数',
  min: 1,
  max: 1,
  options: [
   {id: '0', label: '额外抽0张'},
   {id: '1', label: '额外抽1张'},
   {id: '2', label: '额外抽2张'},
   {id: '3', label: '额外抽3张'},
  ],
 };
 assert.deepEqual(teacherAnswer(g, 1, spec, {}), ['3']);
});

test('Principle 2 & 3: free draw/search and evolution strictly precede manual energy attach, and energy targets ready attacker', () => {
 // Scenario mirrors Turn 7: active Gholdengo ex (0 energy) + bench Genesect ex + Fezandipiti ex (lastKO=true),
 // hand has only Lightning energy (does not unlock Gholdengo's Metal cost).
 const state = makeState({
  turn: 7,
  current: 1,
  p0: {
   active: makeMon('0-act', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   bench: [makeMon('0-b0', ['grookey', 'thwackey'])],
   prizeCount: 4,
  },
  p1: {
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
   bench: [makeMon('1-ge', ['genesect']), makeMon('1-fz', ['fezM2c'])],
   hand: [{key: 'lightning', id: '1-e1'}],
   deck: [{key: 'metal', id: '1-d1'}, {key: 'energypro', id: '1-d2'}, {key: 'nest', id: '1-d3'}],
   lastKO: true,
   prizeCount: 5,
  },
 });
 const g = new Game(state);
 const legal = [
  {type: 'end'},
  {type: 'play', id: '1-e1'},
  {type: 'ability', id: '1-gh'},
  {type: 'ability', id: '1-ge'},
  {type: 'ability', id: '1-fz'},
 ];
 const ranked = rankTeacherActions(g, 1, legal);
 assert.equal(ranked[0].action.type, 'ability', 'must draw/search before attaching non-matching energy');
 assert.ok(ranked.find(r => r.action.id === '1-e1').score < 0, 'must not waste hand-scaler energy on 2-gap Genesect');

 // Scenario mirrors Turn 9: active Genesect ex (1 Lightning, needs MMC) + bench Gholdengo ex (0 energy, needs M),
 // attaching Metal must target Gholdengo ex (unlocks attack) instead of Genesect ex (still 1 short).
 const state9 = makeState({
  turn: 9,
  current: 1,
  p0: {
   active: makeMon('0-act', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   prizeCount: 2,
  },
  p1: {
   active: makeMon('1-ge', ['genesect'], {energies: ['lightning'], tool: 'balloon'}),
   bench: [makeMon('1-gh', ['gimmighoul', 'gholdengo'])],
   hand: [{key: 'metal', id: '1-m1'}, {key: 'fire', id: '1-f1'}, {key: 'water', id: '1-w1'}],
   prizeCount: 5,
  },
 });
 const g9 = new Game(state9);
 const attachSpec = {
  title: '将基本钢能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: g9.p(1).active, label: '盖诺赛克特ex'},
   {id: 'o1', mon: g9.p(1).bench[0], label: '赛富豪ex'},
  ],
 };
 const ans = teacherAnswer(g9, 1, attachSpec, {action: {type: 'play', id: '1-m1'}, cardId: '1-m1'});
 assert.deepEqual(ans, ['o1'], 'Metal energy should target Gholdengo ex (unlocks attack) over Genesect ex');
});

test('Principle 4: gust prioritizes active search engine over 0-energy basic, and 2-prize endgame promotion avoids 2-prize ex', () => {
 const state = makeState({
  turn: 5,
  current: 1,
  p0: {
   active: makeMon('0-act', ['psyduckPromo']),
   bench: [
    makeMon('0-gr', ['grookey']),
    makeMon('0-th', ['grookey', 'thwackey']),
   ],
   prizeCount: 6,
  },
  p1: {
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal']}),
   hand: [{key: 'fire', id: '1-f1'}, {key: 'water', id: '1-w1'}],
  },
 });
 const g = new Game(state);
 const gustSpec = {
  title: '选择要拉到战斗场的对方备战宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: g.p(0).bench[0], label: '敲音猴'},
   {id: 'o1', mon: g.p(0).bench[1], label: '啪咚猴'},
  ],
 };
 assert.deepEqual(teacherAnswer(g, 1, gustSpec, {}), ['o1'], 'Boss should target Thwackey engine over Grookey');

 // Opponent has 2 prizes left -> KO promotion must pick 1-prize wall over non-attacking 2-prize ex.
 const stateEnd = makeState({
  turn: 8,
  current: 0,
  p0: {
   active: makeMon('0-act', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   prizeCount: 2,
  },
  p1: {
   active: null,
   bench: [
    makeMon('1-ge', ['genesect'], {energies: ['lightning']}),
    makeMon('1-mw', ['galarMeowth']),
   ],
   prizeCount: 5,
  },
 });
 const gEnd = new Game(stateEnd);
 const promoSpec = {
  title: 'AI：请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gEnd.p(1).bench[0], label: '盖诺赛克特ex'},
   {id: 'o1', mon: gEnd.p(1).bench[1], label: '伽勒尔 喵喵'},
  ],
 };
 assert.deepEqual(teacherAnswer(gEnd, 1, promoSpec, {}), ['o1'], 'Must promote 1-prize wall when opponent has 2 prizes left');
});

test('Principle 5: universal multi-pick Poffin diversity, Rare Candy gating, and duplicate discard preference', () => {
 // Festival Poffin with empty bench should pick 1 Applin + 1 Grookey (both core evolution lines!).
 const stateFest = makeState({
  turn: 2,
  current: 0,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-act', ['psyduckPromo']),
   bench: [],
  },
  p1: {active: makeMon('1-act', ['gimmighoul'])},
 });
 const gFest = new Game(stateFest);
 const poffinFest = {
  title: '友好宝芬：选择最多2只HP不超过70的基础宝可梦',
  min: 0,
  max: 2,
  options: [
   {id: 'o0', card: {key: 'applinGrass', id: 'c0'}},
   {id: 'o1', card: {key: 'applinDragon', id: 'c1'}},
   {id: 'o2', card: {key: 'grookey', id: 'c2'}},
   {id: 'o3', card: {key: 'goldeen', id: 'c3'}},
  ],
 };
 const pickedFest = teacherAnswer(gFest, 0, poffinFest, {});
 assert.equal(pickedFest.length, 2, 'Poffin must pick 2 basics, not 1');
 const pickedKeys = pickedFest.map(id => poffinFest.options.find(o => o.id === id).card.key);
 assert.ok(pickedKeys.includes('grookey') && (pickedKeys.includes('applinGrass') || pickedKeys.includes('applinDragon')),
  `Expected Applin + Grookey diversity, got ${pickedKeys}`);

 // Arven item search without Stage-2 in hand must NOT pick Rare Candy over Energy Search Pro / Poffin.
 const stateGho = makeState({
  turn: 3,
  current: 1,
  p0: {active: makeMon('0-act', ['psyduckPromo'])},
  p1: {
   active: makeMon('1-act', ['gimmighoul']),
   bench: [],
   hand: [{key: 'arven', id: '1-arv'}],
  },
 });
 const gGho = new Game(stateGho);
 const arvenSpec = {
  title: '派帕：选择最多1张物品',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'candy', id: 'd0'}},
   {id: 'o1', card: {key: 'energypro', id: 'd1'}},
   {id: 'o2', card: {key: 'poffin', id: 'd2'}},
  ],
 };
 assert.deepEqual(teacherAnswer(gGho, 1, arvenSpec, {}), ['o1'], 'Arven should choose Energy Search Pro over unusable Rare Candy');

 // Discard prompt should discard excess duplicate evolution rather than unique Poffin / Basic Energy.
 const stateDisc = makeState({
  turn: 5,
  current: 1,
  p0: {active: makeMon('0-act', ['applinGrass', 'dipplin'])},
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo'], {energies: ['metal']}),
   bench: [],
   hand: [
    {key: 'poffin', id: 'h0'},
    {key: 'gholdengo', id: 'h1'},
    {key: 'gholdengo', id: 'h2'},
    {key: 'grass', id: 'h3'},
   ],
  },
 });
 const gDisc = new Game(stateDisc);
 const discSpec = {
  title: '超级能量回收：弃掉另外2张手牌',
  min: 2,
  max: 2,
  options: gDisc.p(1).hand.map((c, i) => ({id: `o${i}`, card: c})),
 };
 const discAns = teacherAnswer(gDisc, 1, discSpec, {});
 assert.deepEqual(discAns.sort(), ['o1', 'o2'], 'Should discard excess Gholdengo ex duplicates instead of Poffin or Basic Energy');
});

test('Principle 6: shuffle searches precede Cipher, and non-shuffle draw precedes shuffle when knownDeckTop is stacked', () => {
 const state = makeState({
  turn: 4,
  current: 1,
  p0: {active: makeMon('0-act', ['psyduckPromo'])},
  p1: {
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
   bench: [makeMon('1-ge', ['genesect'])],
   hand: [{key: 'cipher', id: 'h-cip'}, {key: 'poffin', id: 'h-pof'}],
   deck: [{key: 'gholdengo', id: 'd1'}, {key: 'gimmighoul', id: 'd2'}, {key: 'metal', id: 'd3'}, {key: 'nest', id: 'd4'}, {key: 'fire', id: 'd5'}],
  },
 });
 const g = new Game(state);
 const legal = [
  {type: 'end'},
  {type: 'play', id: 'h-cip'},
  {type: 'play', id: 'h-pof'},
  {type: 'ability', id: '1-ge'},
  {type: 'ability', id: '1-gh'},
 ];

 // Before Cipher: shuffling search (metalSignal / poffin) must outrank Cipher!
 const before = rankTeacherActions(g, 1, legal, {knownDeckTop: []});
 const idxPof = before.findIndex(x => x.action.id === 'h-pof');
 const idxSig = before.findIndex(x => x.action.id === '1-ge');
 const idxCip = before.findIndex(x => x.action.id === 'h-cip');
 assert.ok(idxSig < idxCip && idxPof < idxCip, 'Shuffle searches must execute before Cipher');

 // After Cipher (knownDeckTop populated): non-shuffle draw (coinBonus) must execute before shuffle (metalSignal / poffin)!
 const after = rankTeacherActions(g, 1, legal, {knownDeckTop: [{key: 'energypro'}, {key: 'metal'}]});
 assert.equal(after[0].action.id, '1-gh', 'Non-shuffle draw must immediately draw stacked top cards');
 const afterDraw = after.findIndex(x => x.action.id === '1-gh');
 const afterSig = after.findIndex(x => x.action.id === '1-ge');
 const afterPof = after.findIndex(x => x.action.id === 'h-pof');
 assert.ok(afterDraw < afterSig && afterDraw < afterPof, 'Shuffle searches must not wipe stacked knownDeckTop before draw');
});

test('Regression: Kieran chooses engine option id "damage" vs ex, and Jet Energy preview never mutates observation state', () => {
 // 1) Kieran vs ex when active can attack must select 'damage', not fall back to 'switch'.
 const stateKieran = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   bench: [
    makeMon('0-thw', ['grookey', 'thwackey']),
    makeMon('0-gr', ['grookey']),
    makeMon('0-app', ['applinGrass']),
   ],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
  },
 });
 const gKieran = new Game(stateKieran);
 const kieranSpec = {
  title: '乌栗：选择效果',
  min: 1,
  max: 1,
  options: [
   {id: 'switch', label: '与备战宝可梦交换'},
   {id: 'damage', label: '本回合对战斗宝可梦ex／V的招式伤害＋30'},
  ],
 };
 assert.deepEqual(teacherAnswer(gKieran, 0, kieranSpec, {}), ['damage'], 'Kieran must pick damage against ex when active can attack');

 // 2) Jet Energy evaluation on a bench mon must NOT mutate active's status/field in the original state!
 const stateJet = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-festival',
   active: {...makeMon('0-act', ['psyduckPromo']), status: 'asleep', poisoned: true, burned: true},
   bench: [makeMon('0-dip', ['applinGrass', 'dipplin'])],
   hand: [{key: 'jet', id: '0-jet'}],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
  },
 });
 const beforeSnapshot = JSON.stringify(stateJet);
 const gJet = new Game(stateJet);
 rankTeacherActions(gJet, 0, [{type: 'end'}, {type: 'play', id: '0-jet'}]);
 assert.equal(JSON.stringify(stateJet), beforeSnapshot, 'Jet Energy preview must not mutate original state');
 assert.equal(gJet.p(0).active.id, '0-act');
 assert.equal(gJet.p(0).active.status, 'asleep');
 assert.equal(gJet.p(0).active.poisoned, true);
 assert.equal(gJet.p(0).active.burned, true);
});

test('Regression: already-retreated turn (flags.retreated) does not overestimate bench energy attach via Balloon', () => {
 const baseTurn = (retreated) => makeState({
  turn: 5,
  current: 1,
  p0: {
   deckId: 'preset-gholdengo',
   active: makeMon('0-gh', ['gimmighoul', 'gholdengo']),
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-ge', ['genesect'], {energies: ['metal', 'lightning']}),
   bench: [makeMon('1-gh', ['gimmighoul', 'gholdengo'])],
   hand: [
    {key: 'metal', id: '1-m1'},
    {key: 'balloon', id: '1-bal'},
    {key: 'fire', id: '1-f1'},
    {key: 'water', id: '1-w1'},
    {key: 'grass', id: '1-g1'},
    {key: 'dark', id: '1-d1'},
    {key: 'psychic', id: '1-p1'},
    {key: 'fighting', id: '1-ft1'},
   ],
   flags: retreated ? {retreated: true} : {},
  },
 });
 const attachChoice = (g) => ({
  title: '将基本钢能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: g.p(1).active, label: '盖诺赛克特ex'},
   {id: 'o1', mon: g.p(1).bench[0], label: '赛富豪ex'},
  ],
 });
 const ctx = {action: {type: 'play', id: '1-m1'}, cardId: '1-m1'};
 const gCanRetreat = new Game(baseTurn(false));
 const gAlreadyRetreated = new Game(baseTurn(true));
 assert.deepEqual(
  teacherAnswer(gCanRetreat, 1, attachChoice(gCanRetreat), ctx),
  ['o1'],
  'When retreat via Balloon is still available, Metal should go to bench Gholdengo ex',
 );
 assert.deepEqual(
  teacherAnswer(gAlreadyRetreated, 1, attachChoice(gAlreadyRetreated), ctx),
  ['o0'],
  'When flags.retreated=true, Metal should unlock active Genesect ex instead of assuming another retreat',
 );
});

test('Regression: Kieran matches TrainingEnv remapped o0/o1 via ruleFacts.mode, and retreat-tool preview uses real engine check', async () => {
 // 1) TrainingEnv remapped o0/o1 Kieran choice with ruleFacts.mode
 const stateKieran = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   bench: [
    makeMon('0-thw', ['grookey', 'thwackey']),
    makeMon('0-gr', ['grookey']),
    makeMon('0-app', ['applinGrass']),
   ],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
  },
 });
 const gKieran = new Game(stateKieran);
 const remappedKieran = {
  title: '乌栗：选择效果',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', label: '与备战宝可梦交换', ruleFacts: {kind: 'switch', options: [{mode: 'switch'}]}},
   {id: 'o1', label: '本回合对战斗宝可梦ex／V的招式伤害＋30', ruleFacts: {kind: 'switch', options: [{mode: 'damage'}]}},
  ],
 };
 assert.deepEqual(teacherAnswer(gKieran, 0, remappedKieran, {}), ['o1'], 'Must match remapped o1 via ruleFacts.mode === "damage"');

 // Also verify inside a real TrainingEnv episode (seed=650003) that Kieran selects remapped o1 (damage mode).
 const env = new TrainingEnv({maxSteps: 600, maxTurns: 60});
 const teacher = teacherAgent();
 try {
  let pkt = await env.reset({seed: 650003, decks: ['preset-festival', 'preset-gholdengo'], first: 0});
  let sawKieranDamage = false;
  while (pkt.decision) {
   const sel = teacher(pkt);
   if (pkt.decision.kind === 'choice' && /乌栗：选择效果/.test(pkt.decision.choice.title)) {
    const chosen = pkt.decision.choice.options.find(o => o.id === sel.ids[0]);
    if (chosen?.ruleFacts?.options?.[0]?.mode === 'damage') sawKieranDamage = true;
   }
   pkt = await env.step(sel);
  }
  assert.equal(sawKieranDamage, true, 'Real TrainingEnv seed=650003 must trigger Kieran damage selection via remapped option id');
 } finally {
  await env.close();
 }

 // 2) Retreat-tool engine check: paralyzed + Balloon, retreat=2 (0 energy) + Rescue Board (-1),
 //    non-Future (0 energy) + Future Booster, Jamming Tower + Balloon vs healthy + Balloon.
 const buildRetreatCase = ({status = null, toolKey = 'balloon', energies = [], stadium = null}) => makeState({
  turn: 5,
  current: 1,
  stadium,
  p0: {
   deckId: 'preset-gholdengo',
   active: makeMon('0-gh', ['gimmighoul', 'gholdengo']),
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: {...makeMon('1-ge', ['genesect'], {energies}), status},
   bench: [makeMon('1-gh', ['gimmighoul', 'gholdengo'])],
   hand: [{key: toolKey, id: '1-tl'}, {key: 'metal', id: '1-m1'}],
  },
 });

 for (const [label, opts, expected] of [
  ['healthy active (0E) + Balloon', {toolKey: 'balloon'}, true],
  ['paralyzed active (0E) + Balloon', {status: 'paralyzed', toolKey: 'balloon'}, false],
  ['retreat=2 (0E) + Rescue Board (-1)', {toolKey: 'rescueBoard'}, false],
  ['non-Future active (0E) + Future Booster', {toolKey: 'futureBooster'}, false],
  ['Jamming Tower disables Balloon', {toolKey: 'balloon', stadium: {card: {key: 'jamming', id: 'st-jam'}, owner: 0}}, false],
 ]) {
  const st = buildRetreatCase(opts);
  const snapshot = JSON.stringify(st);
  const g = new Game(st);
  assert.equal(canSwitchToBenchNow(g, 1, g.p(1).bench[0]), expected, `${label}: expected canSwitchToBenchNow=${expected}`);
  assert.equal(JSON.stringify(st), snapshot, `${label}: engine retreat simulation must not mutate original state`);
 }
});

test('Regression: 4 universal fixes — deck-out guard, primary energy & pivot guard, pre-attach lethal search, free retreat over Kieran', () => {
 // 1) Deck-out protection: 1 card left in deck, cannot win this turn -> must NOT click Coin Bonus to deck out to 0!
 const stDeckOut = makeState({
  turn: 21,
  current: 1,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal'], damage: 140}),
   bench: [makeMon('1-fz', ['fezM2c'])],
   deck: [{key: 'togekiss', id: 'd-last'}],
   hand: [{key: 'fire', id: '1-f1'}],
   prizeCount: 1,
  },
 });
 const gDeckOut = new Game(stDeckOut);
 const deckOutRanked = rankTeacherActions(gDeckOut, 1, [
  {type: 'end'},
  {type: 'ability', id: '1-gh'},
 ]);
 assert.equal(deckOutRanked[0].action.type, 'end', 'Must refuse drawing last card to deck=0 when unable to win this turn');

 // 2) Primary energy color in Earthen Vessel & no pointless extra energy on 1-prize basic pivot!
 const stVessel = makeState({
  turn: 1,
  current: 1,
  p0: {active: makeMon('0-gol', ['goldeen'])},
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-mw', ['galarMeowth'], {energies: ['fighting']}),
   bench: [makeMon('1-gm', ['gimmighoul'])],
   hand: [{key: 'fire', id: '1-f1'}],
  },
 });
 const gVessel = new Game(stVessel);
 const vesselSpec = {
  title: '大地容器：选择最多2张基本能量',
  min: 0,
  max: 2,
  options: [
   {id: 'o0', card: {key: 'dark', id: 'c0'}},
   {id: 'o1', card: {key: 'fighting', id: 'c1'}},
   {id: 'o2', card: {key: 'metal', id: 'c2'}},
  ],
 };
 const vesselPick = teacherAnswer(gVessel, 1, vesselSpec, {});
 assert.ok(vesselPick.includes('o2'), `Earthen Vessel in Gholdengo deck must prioritize Metal energy, got ${vesselPick}`);
 // Do NOT pile Fire energy onto Galar Meowth when it already has Fighting (meets retreat=1, no attack gap progress)!
 const fireRank = rankTeacherActions(gVessel, 1, [{type: 'end'}, {type: 'play', id: '1-f1'}]);
 assert.equal(fireRank[0].action.type, 'end', 'Must not attach pointless Fire energy to already-retreatable 1-prize Galar Meowth');

 // 3) Search-before-attach lethal math: Dipplin (0E, Grass + Kieran in hand, 5 bench, Festival Grounds) vs 260 HP Gholdengo ex
 //    Boom Boom Groove MUST pick Brave Bangle (+30 -> 130x2=260 exact OHKO!) over redundant Grass energy!
 const stPreAttachLethal = makeState({
  turn: 5,
  current: 0,
  stadium: {card: {key: 'grounds', id: 'st-g'}, owner: 0},
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin']),
   bench: [
    makeMon('0-th1', ['grookey', 'thwackey']),
    makeMon('0-sk', ['goldeen', 'seaking']),
    makeMon('0-b2', ['grookey']),
    makeMon('0-b3', ['applinGrass']),
    makeMon('0-b4', ['psyduckPromo']),
   ],
   hand: [{key: 'grass', id: 'h-g'}, {key: 'kieran', id: 'h-k'}],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
  },
 });
 const gPre = new Game(stPreAttachLethal);
 const grooveSpec = {
  title: '咚咚大鼓：选择任意1张卡牌',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'grass', id: 'd0'}},
   {id: 'o1', card: {key: 'brave', id: 'd1'}},
   {id: 'o2', card: {key: 'grounds', id: 'd2'}},
  ],
 };
 assert.deepEqual(teacherAnswer(gPre, 0, grooveSpec, {}), ['o1'], 'Pre-attach Boom Boom Groove must pick Brave Bangle for exact 260 OHKO');

 // 4) Free retreat (Balloon) saves Supporter slot instead of burning Kieran on switch!
 const stFreeRetreat = makeState({
  turn: 13,
  current: 0,
  stadium: {card: {key: 'grounds', id: 'st-g'}, owner: 0},
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-th0', ['grookey', 'thwackey'], {tool: 'balloon'}),
   bench: [
    makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
    makeMon('0-th1', ['grookey', 'thwackey']),
    makeMon('0-th2', ['grookey', 'thwackey']),
    makeMon('0-th3', ['grookey', 'thwackey']),
    makeMon('0-gr', ['grookey']),
   ],
   hand: [{key: 'kieran', id: 'h-k'}, {key: 'blackbelt', id: 'h-bb'}, {key: 'brave', id: 'h-br'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
   prizeCount: 2,
  },
 });
 const gFree = new Game(stFreeRetreat);
 const rankedFree = rankTeacherActions(gFree, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'play', id: 'h-k'},
  {type: 'play', id: 'h-bb'},
 ]);
 assert.equal(rankedFree[0].action.type, 'retreat', 'Must use free Balloon retreat instead of wasting Supporter on Kieran switch');
 assert.ok(rankedFree.find(x => x.action.id === 'h-k').score < 0, 'Kieran switch must be suppressed when free retreat is available');
});

test('Regression: engine-backed projections — known-top-deck winning draw, Raging Bolt paid-retreat vs Kieran, Jamming Tower tool check', () => {
 // 1) Deck-out guard MUST allow drawing the last card when knownDeckTop gives an immediate game-winning KO!
 const stWinDraw = makeState({
  turn: 21,
  current: 1,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {damage: 30, energies: ['grass']}), // 50 HP remaining!
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal']}),
   deck: [{key: 'fire', id: 'd-last'}],
   hand: [],
   prizeCount: 1,
  },
 });
 const gWinDraw = new Game(stWinDraw);
 const winDrawRanked = rankTeacherActions(
  gWinDraw,
  1,
  [{type: 'end'}, {type: 'ability', id: '1-gh'}],
  {knownDeckTop: {cards: [{key: 'fire', position: 1}]}},
 );
 assert.equal(winDrawRanked[0].action.type, 'ability', 'Must draw known last Fire energy to deal 50 damage and win immediately');

 // 2) Paid retreat loses field energy (Raging Bolt drops from 280 KO to 210 miss) -> must prefer Kieran switch over paid retreat!
 const stBolt = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-og', ['ogerpon'], {energies: ['grass']}), // retreat=1 -> paid retreat discards this Grass energy!
   bench: [makeMon('0-rb', ['ragingBolt'], {energies: ['lightning', 'fighting', 'grass']})], // 4 total field energies = 280 dmg!
   hand: [{key: 'kieran', id: 'h-k'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']), // 260 HP
   prizeCount: 4,
  },
 });
 const gBolt = new Game(stBolt);
 const boltRanked = rankTeacherActions(gBolt, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'play', id: 'h-k'},
 ]);
 assert.equal(boltRanked[0].action.id, 'h-k', 'Must choose Kieran switch to keep 4th field energy for 280 KO instead of paid retreat (210)');

 // 3) Under Jamming Tower, Brave Bangle is disabled by engine -> Boom Boom Groove must NOT falsely think Brave Bangle KOs!
 const stJam = makeState({
  turn: 5,
  current: 0,
  stadium: {card: {key: 'jamming', id: 'st-jam'}, owner: 1},
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   bench: [
    makeMon('0-th1', ['grookey', 'thwackey']),
    makeMon('0-b1', ['grookey']),
    makeMon('0-b2', ['applinGrass']),
    makeMon('0-b3', ['goldeen']),
    makeMon('0-b4', ['psyduckPromo']),
   ], // 5 bench -> 100 base damage against non-Grass-resistant ex
   hand: [],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-fz', ['fezM2c'], {damage: 90}), // 210 - 90 = 120 HP remaining!
  },
 });
 const gJam = new Game(stJam);
 const jamGroove = {
  title: '咚咚大鼓：选择任意1张卡牌',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'brave', id: 'd0'}},
   {id: 'o1', card: {key: 'kieran', id: 'd1'}},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gJam, 0, jamGroove, {}),
  ['o1'],
  'Under Jamming Tower, Brave Bangle gives 0 damage; must choose Kieran (+30 -> 130 >= 120 real KO)',
 );
});

test('Regression: simulation fidelity — Research discard cost, Neo Upper 2-unit retreat, Jellicent seaCurse tool lock', () => {
 // 1) Research discards existing hand energy -> 1 known Fire on top only yields 50 dmg (cannot KO 80 HP Dipplin),
 //    so deck-out guard MUST reject Research instead of falsely counting discarded hand energy for 100 dmg!
 const stRes = makeState({
  turn: 20,
  current: 1,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}), // 80 HP remaining
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal']}),
   deck: [{key: 'fire', id: 'd-last'}],
   hand: [{key: 'research', id: 'h-res'}, {key: 'water', id: 'h-w'}], // Research discards h-w!
   prizeCount: 1,
  },
 });
 const gRes = new Game(stRes);
 const resRanked = rankTeacherActions(
  gRes,
  1,
  [{type: 'end'}, {type: 'play', id: 'h-res'}],
  {knownDeckTop: {cards: [{key: 'fire', position: 1}]}},
 );
 assert.equal(resRanked[0].action.type, 'end', 'Research discards old hand energy so 1 top Fire only deals 50 < 80; must NOT deck out');

 // 2) Multi-unit Special Energy (Neo Upper provides 2 energy on Stage-2 Gardevoir ex, retreat=2):
 //    Engine allows retreating Gardevoir ex with 1 Neo Upper Energy, and retreating preserves bench attacker threat ->
 //    teacher must pick retreat instead of burning Kieran!
 const stNeo = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-gd', ['ralts', 'kirlia', 'gardevoir'], {energies: ['neoUpper']}), // retreat=2, Neo Upper = 2 units!
   bench: [makeMon('0-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal']})],
   hand: [{key: 'kieran', id: 'h-k'}, {key: 'fire', id: 'h-f1'}, {key: 'water', id: 'h-w1'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-festival',
   active: makeMon('1-dip', ['applinGrass', 'dipplin']), // 80 HP -> bench Gholdengo KOs with 2 hand energies
   prizeCount: 4,
  },
 });
 const gNeo = new Game(stNeo);
 const neoRanked = rankTeacherActions(gNeo, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'play', id: 'h-k'},
 ]);
 assert.equal(neoRanked[0].action.type, 'retreat', 'Gardevoir ex with 2-unit Neo Upper Energy must recognize legal retreat instead of burning Kieran');

 // 3) Opponent active Jellicent ex (seaCurse blocks playing Tools from hand!):
 //    Boom Boom Groove must check engine legality and NOT pick Brave Bangle over playable Kieran (+30)!
 const stJel = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-festival',
   active: makeMon('0-dip', ['applinGrass', 'dipplin'], {energies: ['grass']}),
   bench: [
    makeMon('0-th1', ['grookey', 'thwackey']),
    makeMon('0-b1', ['grookey']),
    makeMon('0-b2', ['applinGrass']),
    makeMon('0-b3', ['goldeen']),
    makeMon('0-b4', ['psyduckPromo']),
   ], // 100 base damage -> 200 vs Grass-weak Jellicent? Wait: let's set damage so +30 matters!
   hand: [],
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-jel', ['frillish', 'jellicent'], {damage: 150}), // 270 - 150 = 120 HP remaining (Jellicent is Lightning-weak, not Grass-weak)
  },
 });
 const gJel = new Game(stJel);
 const jelGroove = {
  title: '咚咚大鼓：选择任意1张卡牌',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'brave', id: 'd0'}},
   {id: 'o1', card: {key: 'kieran', id: 'd1'}},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gJel, 0, jelGroove, {}),
  ['o1'],
  'Under Jellicent ex seaCurse (tools blocked), Boom Boom Groove must choose playable Kieran instead of blocked Brave Bangle',
 );
});

test('Regression: shared planEnergyPayment makes retreat preview and TrainingEnv-sorted payment choose identical cards', () => {
 // Seaking (retreat=1) has Jet Energy attached first, Basic Grass attached second.
 // Bench Raging Bolt has 3 basic energies; opponent active is 260 HP Gholdengo ex.
 // Preview discards Jet -> keeps 4 basic energies (280 KO).
 // TrainingEnv sorts options alphabetically by card key: grass -> o0, jet -> o1.
 // teacherAnswer MUST ALSO discard Jet (o1), NOT grass (o0)!
 const st = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-sk', ['goldeen', 'seaking'], {energies: ['jet', 'grass']}),
   bench: [makeMon('0-rb', ['ragingBolt'], {energies: ['lightning', 'fighting', 'grass']})],
   hand: [{key: 'kieran', id: 'h-k'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']), // 260 HP
  },
 });
 const g = new Game(st);
 // 1) Preview recognizes paid retreat discards Jet (preserving 4 basic energies = 280 KO), so retreat beats Kieran!
 const ranked = rankTeacherActions(g, 0, [{type: 'end'}, {type: 'retreat'}, {type: 'play', id: 'h-k'}]);
 assert.equal(ranked[0].action.type, 'retreat', 'Retreat discarding Jet preserves all 4 basic energies and saves Kieran');

 // 2) Actual TrainingEnv-sorted menu puts grass at o0 and jet at o1; teacherAnswer MUST still pick o1 (jet)!
 const grassCard = g.p(0).active.energies[1];
 const jetCard = g.p(0).active.energies[0];
 const envSortedSpec = {
  title: '撤退：弃掉1个能量',
  min: 1,
  max: 1,
  energyCost: 1,
  options: [
   {id: 'o0', card: grassCard, energyUnits: 1, label: '基本草能量'},
   {id: 'o1', card: jetCard, energyUnits: 1, label: '喷射能量'},
  ],
 };
 assert.deepEqual(
  teacherAnswer(g, 0, envSortedSpec, {action: {type: 'retreat'}}),
  ['o1'],
  'TrainingEnv-sorted payment must discard Jet (o1) to match preview and keep all 4 Basic Energies',
 );

 // 3) Order-invariance check on planEnergyPayment directly regardless of input array order.
 const orderA = planEnergyPayment([
  {id: 'a', card: grassCard, units: 1},
  {id: 'b', card: jetCard, units: 1},
 ], 1);
 const orderB = planEnergyPayment([
  {id: 'b', card: jetCard, units: 1},
  {id: 'a', card: grassCard, units: 1},
 ], 1);
 assert.deepEqual(orderA, ['b']);
 assert.deepEqual(orderB, ['b']);
});

test('Regression Batch 1.1: copy & nightJoker (incl. copy->nightJoker chain) resolve accurately across all teacher paths without mutating state', () => {
 // 1) Active N's Zoroark ex (1 Dark) + benched N's Reshiram: 2nd Dark unlocks Night Joker -> prioritizes Zoroark over Zorua.
 const stAttach = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-zo', ['nZorua', 'nZoroark'], {energies: ['dark']}),
   bench: [
    makeMon('0-re', ['nReshiram']),
    makeMon('0-za', ['nZorua']),
   ],
   hand: [{key: 'dark', id: 'h-d'}],
   deck: [{key: 'dark', id: 'd-1'}],
  },
  p1: {
   active: makeMon('1-act', ['charmander']),
  },
 });
 const snapAttach = JSON.stringify(stAttach);
 const gAttach = new Game(stAttach);
 const attachRanked = rankTeacherActions(gAttach, 0, [{type: 'end'}, {type: 'play', id: 'h-d'}]);
 assert.equal(attachRanked[0].action.id, 'h-d', '2nd Dark energy unlocking Night Joker must rank above end');
 assert.ok(attachRanked[0].score >= 195, `Expected high attach score for Night Joker unlock, got ${attachRanked[0].score}`);
 const attachAns = teacherAnswer(gAttach, 0, {
  title: '将基本恶能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gAttach.p(0).active, label: 'N的索罗亚克ex'},
   {id: 'o1', mon: gAttach.p(0).bench[1], label: 'N的索罗亚'},
  ],
 }, {action: {type: 'play', id: 'h-d'}, cardId: 'h-d'});
 assert.deepEqual(attachAns, ['o0'], '2nd Dark energy must go to N Zoroark ex (170 dmg) instead of N Zorua (20 dmg)');
 assert.equal(JSON.stringify(gAttach.s), snapAttach, 'Night Joker evaluation must never mutate Game state');

 // 2) Damaged active N's Zoroark ex (130 dmg, 2 Dark) + benched N's Reshiram (rage20 = 260 dmg): must NOT retreat!
 const stNoRetreat = makeState({
  turn: 15,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-zo', ['nZorua', 'nZoroark'], {energies: ['dark', 'dark'], damage: 130}),
   bench: [
    makeMon('0-re', ['nReshiram']),
    makeMon('0-da', ['nDarumaka', 'nDarmanitan'], {energies: ['dark', 'dark']}),
   ],
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']), // 260 HP -> KO by rage20!
   prizeCount: 4,
  },
 });
 const gNoRetreat = new Game(stNoRetreat);
 const noRetRanked = rankTeacherActions(gNoRetreat, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'attack', id: '0-zo', index: 0, nightId: '0-re/0'},
  {type: 'attack', id: '0-zo', index: 0, nightId: '0-re/1'},
 ]);
 assert.equal(noRetRanked[0].action.type, 'attack', 'Active N Zoroark ex with 260-dmg Night Joker KO must attack, not retreat');
 assert.equal(noRetRanked[0].action.nightId, '0-re/0', 'Must pick 260-dmg rage20 KO over 170-dmg pureFlame');

 // 3) Full copy -> nightJoker chain: Mew ex (3 energies + benched N's Reshiram) facing opponent N's Zoroark ex!
 const stChain = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-mew', ['mew'], {energies: ['dark', 'dark', 'dark']}),
   bench: [
    makeMon('0-za', ['nZorua']),
    makeMon('0-re', ['nReshiram']),
   ],
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-n-zoroark',
   active: makeMon('1-zo', ['nZorua', 'nZoroark'], {damage: 120}), // 160 HP left -> 170 pureFlame wins!
   prizeCount: 4,
  },
 });
 const snapChain = JSON.stringify(stChain);
 const gChain = new Game(stChain);
 const chainRanked = rankTeacherActions(gChain, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'attack', id: '0-mew', index: 0, copyIndex: 0},
 ]);
 assert.equal(chainRanked[0].action.type, 'attack', 'Mew ex copying Night Joker with benched N Reshiram must see game-winning KO');
 assert.ok(chainRanked[0].score >= 950, `Expected game-winning attack score >= 950, got ${chainRanked[0].score}`);
 assert.equal(JSON.stringify(gChain.s), snapChain, 'copy -> nightJoker chain must not mutate state');

 // Interactive Night Joker choice under TrainingEnv remapped o0/o1 option ids must choose pureFlame (170) over scratch (20).
 const nightChoiceSpec = {
  title: '暗夜王牌：选择自己备战N的宝可梦的招式',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gChain.p(0).bench[0], label: 'N的索罗亚 · 抓'},
   {id: 'o1', mon: gChain.p(0).bench[1], label: 'N的莱希拉姆 · 力量愤怒'},
   {id: 'o2', mon: gChain.p(0).bench[1], label: 'N的莱希拉姆 · 纯真火焰'},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gChain, 0, nightChoiceSpec, {action: {type: 'attack', id: '0-mew', index: 0, copyIndex: 0}}),
  ['o2'],
  'Interactive copy -> nightJoker choice must pick winning 170-dmg 纯真火焰 (o2)',
 );
});

test('Regression Batch 1.2: structured non-hand energy resolution (Jolt Charge, Crispin, Sada, unknown color)', () => {
 // 1) Jolt Charge with EMPTY hand: must attach Lightning to benched Iron Hands ex, NEVER already-ready 30-HP Joltik!
 const stJolt = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-jo', ['joltik'], {energies: ['lightning']}),
   bench: [
    makeMon('0-ih', ['ironHands']),
    makeMon('0-pk', ['pikachu']),
   ],
   hand: [],
  },
  p1: {
   active: makeMon('1-act', ['charmander']),
  },
 });
 const gJolt = new Game(stJolt);
 const joltSpec = {
  title: '电电充能：将基本雷能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gJolt.p(0).active, label: '电电虫'},
   {id: 'o1', mon: gJolt.p(0).bench[0], label: '铁臂膀ex'},
   {id: 'o2', mon: gJolt.p(0).bench[1], label: '皮卡丘ex'},
  ],
 };
 const joltCtx = {
  action: {type: 'attack', id: '0-jo', index: 0},
  selections: [
   {title: '电电充能：选择最多2张基本草能量', cards: ['grass'], targets: []},
   {title: '电电充能：选择最多2张基本雷能量', cards: ['lightning', 'lightning'], targets: []},
   {title: '电电充能：将基本草能量附着给哪只宝可梦？', cards: ['pikachu'], targets: [{id: '0-pk', cardKey: 'pikachu'}]},
  ],
 };
 const joltPick = teacherAnswer(gJolt, 0, joltSpec, joltCtx);
 assert.notEqual(joltPick[0], 'o0', 'Jolt Charge must NEVER dump deck energy onto already-ready 30-HP Joltik');

 // 2) Crispin structured selections: picked [grass, lightning], put grass in hand -> remaining lightning must target Iron Hands / Pikachu (not Joltik).
 const crispinSpec = {
  title: '赤松：将剩余的能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gJolt.p(0).active, label: '电电虫'},
   {id: 'o1', mon: gJolt.p(0).bench[0], label: '铁臂膀ex'},
  ],
 };
 const crispinCtx = {
  action: {type: 'play', id: 'h-cr'},
  cardKey: 'crispin',
  selections: [
   {title: '赤松：选择最多2张属性各不相同的基本能量', cards: ['grass', 'lightning'], targets: []},
   {title: '赤松：选择1张能量加入手牌', cards: ['grass'], targets: []},
  ],
 };
 assert.deepEqual(teacherAnswer(gJolt, 0, crispinSpec, crispinCtx), ['o1'], 'Crispin must resolve remaining lightning from selections and attach to Iron Hands ex');

 // 3) Unknown energy color prompt: must preserve uncertainty and still avoid dumping onto already-ready Joltik.
 const unknownSpec = {
  title: '特殊效果：将能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gJolt.p(0).active, label: '电电虫'},
   {id: 'o1', mon: gJolt.p(0).bench[0], label: '铁臂膀ex'},
  ],
 };
 assert.deepEqual(teacherAnswer(gJolt, 0, unknownSpec, {selections: []}), ['o1'], 'Unknown-color attach must not fall back to ready-mon bias');

 // 4) Sada multi-target selection (min=1, max=2) must select BOTH Ancient Pokemon, and step 2 picks the exact missing color per target!
 const stSada = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-rb1', ['ragingBolt'], {energies: ['lightning']}), // needs Fighting!
   bench: [makeMon('0-rb2', ['ragingBoltPlain'], {energies: ['fighting']})], // needs Lightning!
   discard: [{key: 'lightning', id: 'disc-l'}, {key: 'fighting', id: 'disc-f'}],
  },
  p1: {active: makeMon('1-act', ['gimmighoul', 'gholdengo'])},
 });
 const gSada = new Game(stSada);
 const sadaMonSpec = {
  title: '奥琳博士的气魄：选择最多2只不同的古代宝可梦',
  min: 1,
  max: 2,
  options: [
   {id: 'o0', mon: gSada.p(0).active, label: '猛雷鼓ex'},
   {id: 'o1', mon: gSada.p(0).bench[0], label: '猛雷鼓'},
  ],
 };
 const sadaMons = teacherAnswer(gSada, 0, sadaMonSpec, {cardKey: 'sada', selections: []});
 assert.equal(sadaMons.length, 2, 'Sada must pick up to 2 Ancient Pokemon when 2 discard energies are available');

 const sadaEnergySpec = {
  title: '奥琳博士的气魄：给猛雷鼓ex选择1张弃牌区基本能量',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'fighting', id: 'disc-f'}, label: '基本斗能量'},
   {id: 'o1', card: {key: 'lightning', id: 'disc-l'}, label: '基本雷能量'},
  ],
 };
 const sadaEnergyPick = teacherAnswer(gSada, 0, sadaEnergySpec, {
  cardKey: 'sada',
  selections: [{title: sadaMonSpec.title, cards: ['ragingBolt', 'ragingBoltPlain'], targets: [{id: '0-rb1', cardKey: 'ragingBolt'}, {id: '0-rb2', cardKey: 'ragingBoltPlain'}]}],
 });
 assert.deepEqual(sadaEnergyPick, ['o0'], 'Sada step 2 must attach Fighting (o0) to Lightning-holding Raging Bolt ex to unlock Bellowing Thunder');
});

test('Regression Batch 1.3: attack target selection respects Tera/Shaymin protection, KO priority, counter placement, and self-recoil', () => {
 // 1) Land Thunder (90 dmg): active Fan Rotom (70 HP, KO) vs benched Tera Ogerpon (0 dmg protected!) -> MUST target Fan Rotom!
 const stBolt = makeState({
  turn: 14,
  current: 1,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-rotom', ['fanRotom95']), // 70 HP -> KO!
   bench: [
    makeMon('0-og', ['ogerpon']), // Tera -> 0 bench damage!
    makeMon('0-la', ['latias']), // 210 HP -> 90 dmg, no KO
   ],
  },
  p1: {
   deckId: 'preset-raging-bolt',
   active: makeMon('1-rbp', ['ragingBoltPlain'], {energies: ['fighting', 'lightning', 'grass']}),
  },
 });
 const gBolt = new Game(stBolt);
 const boltSpec = {
  title: '落雷风暴：选择对手的1只宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gBolt.p(0).active, label: '旋转洛托姆', hint: '对方战斗场 · 90伤害 · HP 70 → 0（昏厥）'},
   {id: 'o1', mon: gBolt.p(0).bench[0], label: '厄诡椪 碧草面具ex', hint: '对方备战区 1 · 0伤害 · HP 210 → 210'},
   {id: 'o2', mon: gBolt.p(0).bench[1], label: '拉帝亚斯ex', hint: '对方备战区 2 · 90伤害 · HP 210 → 120'},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gBolt, 1, boltSpec, {action: {type: 'attack', id: '1-rbp', index: 0}}),
  ['o0'],
  'Land Thunder must target KO-able active Fan Rotom instead of 0-damage Tera bench Ogerpon',
 );

 // 2) Phantom Dive bench counter placement must NOT be hijacked by numeric-choice regex, must avoid protectedEffect bench, and must not overkill!
 const stPhantom = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {energies: ['psychic', 'fire']}),
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']),
   bench: [
    makeMon('1-prot', ['gimmighoul'], {energies: ['mist']}), // protectedEffect = true!
    makeMon('1-ko', ['grookey'], {damage: 40}), // 70 HP, 30 left -> 3 counters KO!
   ],
  },
 });
 const gPhantom = new Game(stPhantom);
 const phantomTargetSpec = {
  title: '幻影潜袭：选择放置伤害指示物的备战目标（还剩6个）',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gPhantom.p(1).bench[0], label: '索财灵'},
   {id: 'o1', mon: gPhantom.p(1).bench[1], label: '敲音猴'},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gPhantom, 0, phantomTargetSpec, {action: {type: 'attack', id: '0-dp', index: 1}}),
  ['o1'],
  'Phantom Dive must skip Mist-protected bench target (o0) and target KO-able Grookey (o1)',
 );

 const phantomCountSpec = {
  title: '幻影潜袭：向敲音猴分配几个？',
  min: 1,
  max: 1,
  options: [1, 2, 3, 4, 5, 6].map((n, i) => ({id: `o${i}`, label: `${n}个伤害指示物（${n * 10}HP）`, value: n})),
 };
 assert.deepEqual(
  teacherAnswer(gPhantom, 0, phantomCountSpec, {
   action: {type: 'attack', id: '0-dp', index: 1},
   selections: [{title: phantomTargetSpec.title, cards: ['grookey'], targets: [{id: '1-ko', cardKey: 'grookey'}]}],
  }),
  ['o2'],
  'Phantom Dive count selection should place exact 3 counters (o2) to KO 30-HP Grookey instead of wasting all 6',
 );

 // 3) Adrena-Brain source selection ("移动伤害指示物") must NOT be hijacked by numeric-choice regex!
 const stAdrena = makeState({
  turn: 6,
  current: 0,
  p0: {
   active: makeMon('0-a', ['munkidori95'], {energies: ['dark'], damage: 10}),
   bench: [makeMon('0-b', ['nZorua', 'nZoroark'], {damage: 60})],
  },
  p1: {active: makeMon('1-act', ['charmander'])},
 });
 const gAdrena = new Game(stAdrena);
 const adrenaSrcSpec = {
  title: '亢奋脑力：从哪只己方宝可梦移动伤害指示物？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gAdrena.p(0).active, label: '愿增猿'},
   {id: 'o1', mon: gAdrena.p(0).bench[0], label: 'N的索罗亚克ex'},
  ],
 };
 assert.deepEqual(teacherAnswer(gAdrena, 0, adrenaSrcSpec, {action: {type: 'ability', id: '0-a'}}), ['o1'], 'Adrena-Brain must pick 60-dmg Zoroark (o1) over 10-dmg Munkidori (o0)');
});

test('Regression Batch 1.4: end-to-end Sada order sync, Phantom Dive multi-step counters, and burnSelf empty-bench tie guard', async () => {
 // Helper mirroring TrainingEnv's exact choice remapping & context.selections recording!
 async function runActionWithEnvChoices(g, seat, action) {
  const ctx = {
   seat,
   action,
   selections: [],
   cardId: action.type === 'play' ? action.id : null,
   cardKey: g.p(seat).hand.find(c => c.id === action.id)?.key
    || [g.p(seat).active, ...g.p(seat).bench].find(m => m?.id === action.id)?.stack.at(-1).key,
  };
  await g.act(action, async spec => {
   const ordered = [...spec.options];
   if (!spec.view && !spec.hidden && ordered.every(o => o.card?.key && !o.mon)) {
    ordered.sort((a, b) => a.card.key.localeCompare(b.card.key) || a.id.localeCompare(b.id));
   }
   const mappedSpec = {
    ...spec,
    options: ordered.map((o, i) => (spec.hidden ? {id: `o${i}`, card: {hidden: true}} : {...structuredClone(o), id: `o${i}`})),
   };
   const picked = teacherAnswer(g, spec.owner, mappedSpec, spec.owner === seat ? ctx : undefined);
   const answer = picked.map(id => ordered[Number(id.slice(1))].id);
   if (!spec.hidden && spec.owner === seat) {
    // Exact TrainingEnv line 120-121 semantics: d.ordered.filter(o => answer.includes(o.id))
    const selected = ordered.filter(o => answer.includes(o.id));
    ctx.selections.push({
     title: spec.title,
     cards: selected.filter(o => o.card && !o.card.hidden).map(o => o.card.key),
     targets: selected.filter(o => o.mon).map(o => ({id: o.mon.id, cardKey: o.mon.stack.at(-1).key})),
    });
   }
   return answer;
  });
 }

 // 1) End-to-end Sada with TWO same-name Raging Bolt ex where bench (o1) outranks active (o0) or vice-versa:
 //    active has Fighting (needs Lightning), bench has Lightning (needs Fighting).
 //    Even if teacher ranks active vs bench in opposite order to spec.options, both MUST get their missing color!
 const stSadaE2E = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   // Active already has Fighting (needs Lightning), Bench has Lightning (needs Fighting).
   // Put Fighting-holding mon on bench? Wait: in engine inPlay(p) is [active, ...bench], so active is o0, bench is o1.
   // Give bench mon higher attach score? Make bench active-swap unlock or give bench Fighting and active Lightning,
   // AND give active a second energy so bench (1->0 gap) outranks active (already 0 gap or different score)!
   // Specifically: active has ['fighting'] (gap 1 -> 0 with lightning), bench has ['lightning'] (gap 1 -> 0 with fighting).
   // Add 2 more energies to bench so both need opposite colors, and test BOTH orientations (o0=F/o1=L AND o0=L/o1=F)!
   active: makeMon('0-rb-a', ['ragingBolt'], {energies: ['fighting', 'grass']}), // needs Lightning; active -> higher score than bench
   bench: [makeMon('0-rb-b', ['ragingBolt'], {energies: ['lightning']})], // needs Fighting
   hand: [{key: 'sada', id: 'h-sada'}],
   discard: [{key: 'fighting', id: 'd-f'}, {key: 'lightning', id: 'd-l'}],
   deck: [{key: 'grass', id: 'dk-1'}, {key: 'grass', id: 'dk-2'}, {key: 'grass', id: 'dk-3'}],
  },
  p1: {active: makeMon('1-act', ['gimmighoul', 'gholdengo'])},
 });
 // Also test the reverse-ranked case where bench (o1) outranks active (o0) so ranked order is [o1, o0]!
 const stSadaReverse = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   // Active has Fighting + Grass (already has Fighting, needs Lightning); Bench has Lightning (needs Fighting).
   // Make bench outrank active by giving active 0 energy (gap 2->1) and bench 1 Lightning (gap 1->0 -> higher score!),
   // wait: to reproduce exact F+F / L+L bug, give o0 (active) ['fighting'] with tool? No, give o0 (active) ['fighting']
   // and o1 (bench) ['lightning'] — wait: active gets +20, so to make o1 outrank o0 while BOTH have 1 color:
   // Put o0 (active) = ragingBoltPlain(['fighting']) (max 130 dmg) and o1 (bench) = ragingBolt(['lightning']) (bellowingThunder 210+ dmg -> higher threat -> o1 outranks o0!!).
   // Even better, two identical-name ragingBolt where o0 (active) has ['fighting'] (needs L) and o1 (bench) has ['lightning'] + canSwitchToBenchNow:
   // Actually with two same-name ragingBolt, let's test BOTH: same-name (active=F, bench=L) AND reverse-ranked (active=ragingBoltPlain[F], bench=ragingBolt[L])!
   active: makeMon('0-rb-act', ['ragingBoltPlain'], {energies: ['fighting']}), // o0: 130 dmg, needs L
   bench: [makeMon('0-rb-ben', ['ragingBolt'], {energies: ['lightning'], tool: 'balloon'}), makeMon('0-og', ['ogerpon'], {energies: ['grass', 'grass', 'grass']})], // o1: 280 dmg, outranks o0!
   hand: [{key: 'sada', id: 'h-sada'}],
   discard: [{key: 'fighting', id: 'd-f'}, {key: 'lightning', id: 'd-l'}],
   deck: [{key: 'grass', id: 'dk-1'}, {key: 'grass', id: 'dk-2'}, {key: 'grass', id: 'dk-3'}],
  },
  p1: {active: makeMon('1-act', ['gimmighoul', 'gholdengo'])},
 });
 // Same-name reversed-rank Sada: BOTH are named 猛雷鼓ex, active (o0) is attackBlocked so bench (o1) strictly outranks o0!
 const blockedActive = makeMon('0-rb-blk', ['ragingBolt'], {energies: ['fighting'], tool: 'balloon'});
 blockedActive.attackBlockedTurn = 5;
 const stSadaSameNameReversed = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: blockedActive, // o0: 猛雷鼓ex (fighting, blocked -> lower score)
   bench: [makeMon('0-rb-ben2', ['ragingBolt'], {energies: ['lightning']})], // o1: 猛雷鼓ex (lightning, higher score!)
   hand: [{key: 'sada', id: 'h-sada'}],
   discard: [{key: 'fighting', id: 'd-f'}, {key: 'lightning', id: 'd-l'}],
   deck: [{key: 'grass', id: 'dk-1'}, {key: 'grass', id: 'dk-2'}, {key: 'grass', id: 'dk-3'}],
  },
  p1: {active: makeMon('1-act', ['gimmighoul', 'gholdengo'])},
 });
 for (const st of [stSadaE2E, stSadaReverse, stSadaSameNameReversed]) {
  const g = new Game(st);
  await runActionWithEnvChoices(g, 0, {type: 'play', id: 'h-sada'});
  const actE = g.p(0).active.energies.map(e => e.key);
  const benE = g.p(0).bench[0].energies.map(e => e.key);
  assert.ok(actE.includes('fighting') && actE.includes('lightning'), `Active should have both F and L, got ${actE}`);
  assert.ok(benE.includes('fighting') && benE.includes('lightning'), `Bench should have both F and L, got ${benE}`);
 }

 // 2) End-to-end Phantom Dive multi-step counter distribution: TWO 30-HP bench targets MUST both be KO'd (3 + 3, NOT 6 + 0)!
 const stPhantomE2E = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {energies: ['psychic', 'fire']}),
   prizeCount: 6,
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']), // 260 HP -> survives 200 dmg with 60 HP left
   bench: [
    makeMon('1-b0', ['grookey'], {damage: 40}), // 30 HP left
    makeMon('1-b1', ['grookey'], {damage: 40}), // 30 HP left
   ],
   prizeCount: 6,
  },
 });
 const gPh = new Game(stPhantomE2E);
 await runActionWithEnvChoices(gPh, 0, {type: 'attack', id: '0-dp', index: 1});
 assert.equal(gPh.p(1).bench.length, 0, 'Phantom Dive must distribute 3 + 3 counters to KO BOTH 30-HP bench Grookeys');
 assert.equal(gPh.p(0).prizes.length, 4, 'Attacker must take 2 prizes from the double bench KO');

 // 3) End-to-end burnSelf (Slither Wing) with empty bench: attacking directly causes a TIE, NOT a guaranteed win!
 //    Teacher must bench the Basic Pokemon from hand FIRST (turning tie into clean win), and must NOT score direct attack >= 950!
 const stRecoil = makeState({
  turn: 10,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-sw', ['slitherWing'], {energies: ['fighting', 'fighting'], damage: 60}), // 80 HP left <= 90 recoil -> selfKO!
   bench: [],
   hand: [{key: 'hoothoot', id: 'h-hh'}],
   prizeCount: 1,
  },
  p1: {
   active: makeMon('1-act', ['charmander']), // 70 HP -> KO!
   bench: [makeMon('1-ben', ['charmander'])],
   prizeCount: 6,
  },
 });
 // Confirm engine really resolves direct attack with empty bench as a TIE:
 const gDirectTie = new Game(structuredClone(stRecoil));
 await runActionWithEnvChoices(gDirectTie, 0, {type: 'attack', id: '0-sw', index: 1});
 assert.equal(gDirectTie.s.winner, 'tie', 'Engine resolves self-KO with empty bench + last prize as tie');

 // Confirm teacher does NOT mark direct attack as 950 game-winning and plays Basic to bench first!
 const gRecoil = new Game(structuredClone(stRecoil));
 const recoilRanked = rankTeacherActions(gRecoil, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-hh'},
  {type: 'attack', id: '0-sw', index: 1},
 ]);
 const atkEntry = recoilRanked.find(r => r.action.type === 'attack');
 assert.ok(atkEntry.score < 0, `Empty-bench self-KO tie must NOT be scored as guaranteed win, got ${atkEntry.score}`);
 assert.equal(recoilRanked[0].action.id, 'h-hh', 'Teacher must bench Hoothoot first before burnSelf');

 // After benching Hoothoot, attack IS a guaranteed win (>= 950) and resolves to winner === 0!
 await runActionWithEnvChoices(gRecoil, 0, {type: 'play', id: 'h-hh'});
 const afterBenchRanked = rankTeacherActions(gRecoil, 0, [
  {type: 'end'},
  {type: 'attack', id: '0-sw', index: 1},
 ]);
 assert.ok(afterBenchRanked[0].score >= 950, `With bench backup, burnSelf IS a guaranteed win (>= 950), got ${afterBenchRanked[0].score}`);
 await runActionWithEnvChoices(gRecoil, 0, {type: 'attack', id: '0-sw', index: 1});
 assert.equal(gRecoil.s.winner, 0, 'Benching first turns Slither Wing burnSelf into a clean victory');

 // 4) End-to-end Raging Bolt (50 HP left) + Land Thunder vs active Maractus (spikes 60 recoil) with empty bench:
 //    4a) Bench has only Tera Ogerpon (0 bench damage) -> only Maractus can be hit -> KO triggers 60 spikes -> TIE!
 //        Root action must NOT score >= 950; teacher benches Hoothoot first, then wins cleanly!
 const stSpikesTie = makeState({
  turn: 12,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-rbp', ['ragingBoltPlain'], {energies: ['lightning', 'fighting', 'grass'], damage: 80}), // 50 HP left <= 60 spikes!
   bench: [],
   hand: [{key: 'hoothoot', id: 'h-hh'}],
   prizeCount: 1,
  },
  p1: {
   active: makeMon('1-ma', ['maractus'], {damage: 30}), // 80 HP left -> KO by 90 dmg Land Thunder, triggers 60 spikes!
   bench: [makeMon('1-og', ['ogerpon'])], // Tera -> 0 bench damage!
   prizeCount: 6,
  },
 });
 const gSpikesTie = new Game(structuredClone(stSpikesTie));
 await runActionWithEnvChoices(gSpikesTie, 0, {type: 'attack', id: '0-rbp', index: 0});
 assert.equal(gSpikesTie.s.winner, 'tie', 'Engine resolves Land Thunder KO on active Maractus with empty bench as tie');

 const gSpikesFix = new Game(structuredClone(stSpikesTie));
 const spikesRanked = rankTeacherActions(gSpikesFix, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-hh'},
  {type: 'attack', id: '0-rbp', index: 0},
 ]);
 const ltEntry = spikesRanked.find(r => r.action.type === 'attack');
 assert.ok(ltEntry.score < 0, `Land Thunder into Maractus spikes empty-bench tie must NOT score as guaranteed win, got ${ltEntry.score}`);
 assert.equal(spikesRanked[0].action.id, 'h-hh', 'Teacher must bench Hoothoot before Land Thunder into Maractus');
 await runActionWithEnvChoices(gSpikesFix, 0, {type: 'play', id: 'h-hh'});
 const spikesAfterBench = rankTeacherActions(gSpikesFix, 0, [{type: 'end'}, {type: 'attack', id: '0-rbp', index: 0}]);
 assert.ok(spikesAfterBench[0].score >= 950, `With bench backup, Land Thunder KO on Maractus wins cleanly, got ${spikesAfterBench[0].score}`);
 await runActionWithEnvChoices(gSpikesFix, 0, {type: 'attack', id: '0-rbp', index: 0});
 assert.equal(gSpikesFix.s.winner, 0, 'Benching first turns Land Thunder vs Maractus into a clean victory');

 //    4b) If opponent ALSO has a non-Tera KO-able bench target (Charmander 70 HP), Land Thunder IS a clean win
 //        even with empty bench by sniping Charmander instead of active Maractus!
 const stSpikesSnipeWin = makeState({
  turn: 12,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-rbp', ['ragingBoltPlain'], {energies: ['lightning', 'fighting', 'grass'], damage: 80}), // 50 HP left
   bench: [],
   prizeCount: 1,
  },
  p1: {
   active: makeMon('1-ma', ['maractus'], {damage: 30}), // spikes -> tie!
   bench: [makeMon('1-ch', ['charmander'])], // 70 HP -> safe KO win!
   prizeCount: 6,
  },
 });
 const gSnipeWin = new Game(stSpikesSnipeWin);
 const snipeRanked = rankTeacherActions(gSnipeWin, 0, [{type: 'end'}, {type: 'attack', id: '0-rbp', index: 0}]);
 assert.ok(snipeRanked[0].score >= 950, `Safe bench KO avoids Maractus spikes and IS a guaranteed win, got ${snipeRanked[0].score}`);
 await runActionWithEnvChoices(gSnipeWin, 0, {type: 'attack', id: '0-rbp', index: 0});
 assert.equal(gSnipeWin.s.winner, 0, 'Land Thunder must snipe benched Charmander instead of active Maractus to win cleanly');
});

test('Regression Batch 2: soft thin-deck draw conservation avoids needless deckout while still drawing for outs when stuck', () => {
 // 1) Thin deck (5 cards, no refill), comfortable hand (7 cards), attack ALREADY ready:
 //    must attack instead of spinning Trade down to 3 cards.
 const stConserve = makeState({
  turn: 12,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-zo', ['nZorua', 'nZoroark'], {energies: ['dark', 'dark']}),
   bench: [makeMon('0-re', ['nReshiram'])],
   hand: Array.from({length: 7}, (_, i) => ({key: 'dark', id: `h-${i}`})),
   deck: Array.from({length: 5}, (_, i) => ({key: 'dark', id: `d-${i}`})),
   prizeCount: 4,
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']),
   prizeCount: 6,
  },
 });
 const gConserve = new Game(stConserve);
 const conserveRanked = rankTeacherActions(gConserve, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-zo'},
  {type: 'attack', id: '0-zo', index: 0, nightId: '0-re/1'},
 ]);
 assert.equal(conserveRanked[0].action.type, 'attack', 'With attack ready, comfortable hand, and thin deck, attack should beat non-essential Trade');

 // 2) Thin deck (4 cards -> afterLen = 2) with NO playable attack and small hand (3 cards):
 //    soft conservation must NOT hard-block drawing for outs!
 const stDesperate = makeState({
  turn: 12,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-zo', ['nZorua', 'nZoroark'], {energies: ['dark']}), // 1 energy short, no energy in hand!
   bench: [makeMon('0-re', ['nReshiram'])],
   hand: [{key: 'nZorua', id: 'h-0'}, {key: 'nCastle', id: 'h-1'}, {key: 'boss', id: 'h-2'}],
   deck: Array.from({length: 4}, (_, i) => ({key: 'dark', id: `d-${i}`})),
   prizeCount: 4,
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']),
   prizeCount: 2,
  },
 });
 const gDesp = new Game(stDesperate);
 const despRanked = rankTeacherActions(gDesp, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-zo'},
 ]);
 assert.equal(despRanked[0].action.type, 'ability', 'When no attack is available on a 4-card deck, soft guard must still allow Trade to draw for outs');
 assert.ok(despRanked[0].score > 0, `Expected positive Trade score when needing outs, got ${despRanked[0].score}`);

 // 3) Empty deck (0 cards, cannot win this turn) with legal Iono refill in hand (7 cards -> puts 6 back, draws 4 -> 2 cards in deck!):
 //    must play Iono BEFORE attacking so we survive next turn's draw step!
 const stRefill = makeState({
  turn: 16,
  current: 0,
  p0: {
   deckId: 'preset-n-zoroark',
   active: makeMon('0-zo', ['nZorua', 'nZoroark'], {energies: ['dark', 'dark']}),
   bench: [makeMon('0-re', ['nReshiram'])],
   hand: [{key: 'iono', id: 'h-iono'}, ...Array.from({length: 6}, (_, i) => ({key: 'dark', id: `h-${i}`}))],
   deck: [],
   prizeCount: 4,
  },
  p1: {
   active: makeMon('1-act', ['gimmighoul', 'gholdengo']),
   prizeCount: 6,
  },
 });
 const gRefill = new Game(stRefill);
 const refillRanked = rankTeacherActions(gRefill, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-iono'},
  {type: 'attack', id: '0-zo', index: 0, nightId: '0-re/1'},
 ]);
 assert.equal(refillRanked[0].action.id, 'h-iono', 'At 0 cards in deck without immediate win, teacher must play Iono to refill deck before attacking');
});

test('Universal teacher runs cleanly across multiple decks and leaves rulesFingerprint unchanged', async () => {
 const catalog = trainingCatalog();
 assert.ok(catalog.rulesFingerprint.startsWith('d8742a1e'), `Unexpected rulesFingerprint change: ${catalog.rulesFingerprint}`);

 const env = new TrainingEnv({maxSteps: 600, maxTurns: 80});
 const teacher = teacherAgent();
 const pairs = [
  ['preset-festival', 'preset-gholdengo'],
  ['preset-fire', 'preset-dragapult'],
  ['preset-gardevoir', 'preset-raging-bolt'],
 ];
 try {
  for (let i = 0; i < pairs.length; i++) {
   const fb = baselineAgent('fallback', 1234 + i);
   let p = await env.reset({seed: 5500 + i, decks: pairs[i], first: i % 2});
   let steps = 0;
   while (p.decision) {
    const sel = p.player === 0 ? teacher(p) : fb(p);
    p = await env.step(sel);
    steps++;
   }
   assert.ok(steps > 0);
   assert.ok(p.terminated || p.truncated);
  }
 } finally {
  await env.close();
 }
});
