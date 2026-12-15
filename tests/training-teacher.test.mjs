import assert from 'node:assert/strict';
import test from 'node:test';
import {CARDS, DECKS} from '../dist/data.js';
import {Game} from '../dist/engine.js';
import {TrainingEnv, trainingCatalog} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';
import {canSwitchToBenchNow, rankTeacherActions, teacherAnswer, teacherAgent} from '../training/teacher.mjs';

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
   deck: [{key: 'gholdengo', id: 'd1'}, {key: 'gimmighoul', id: 'd2'}],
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

 // Also verify inside a real TrainingEnv episode (seed=650013) that Kieran selects remapped o1 (damage mode).
 const env = new TrainingEnv({maxSteps: 600, maxTurns: 60});
 const teacher = teacherAgent();
 try {
  let pkt = await env.reset({seed: 650013, decks: ['preset-festival', 'preset-gholdengo'], first: 0});
  let sawKieranDamage = false;
  while (pkt.decision) {
   const sel = teacher(pkt);
   if (pkt.decision.kind === 'choice' && /乌栗：选择效果/.test(pkt.decision.choice.title)) {
    const chosen = pkt.decision.choice.options.find(o => o.id === sel.ids[0]);
    if (chosen?.ruleFacts?.options?.[0]?.mode === 'damage') sawKieranDamage = true;
   }
   pkt = await env.step(sel);
  }
  assert.equal(sawKieranDamage, true, 'Real TrainingEnv seed=650013 must trigger Kieran damage selection via remapped option id');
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
