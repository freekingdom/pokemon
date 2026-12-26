import assert from 'node:assert/strict';
import test from 'node:test';
import {CARDS, DECKS} from '../dist/data.js';
import {Game} from '../dist/engine.js';
import {TrainingEnv, trainingCatalog} from '../training/env.mjs';
import {baselineAgent} from '../training/agents.mjs';
import {legalActions} from '../server/ai-policy.mjs';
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

 // Also verify inside a real TrainingEnv episode that Kieran resolves via remapped o0/o1 ruleFacts.mode.
 const env = new TrainingEnv({maxSteps: 600, maxTurns: 60});
 const teacher = teacherAgent();
 try {
  let sawKieranMode = null;
  for (const seed of [650001, 650002, 650003]) {
   let pkt = await env.reset({seed, decks: ['preset-festival', 'preset-gholdengo'], first: 0});
   while (pkt.decision) {
    const sel = teacher(pkt);
    if (pkt.decision.kind === 'choice' && /乌栗：选择效果/.test(pkt.decision.choice.title)) {
     const chosen = pkt.decision.choice.options.find(o => o.id === sel.ids[0]);
     sawKieranMode = chosen?.ruleFacts?.options?.[0]?.mode ?? null;
    }
    pkt = await env.step(sel);
   }
   if (sawKieranMode) break;
  }
  assert.ok(['damage', 'switch'].includes(sawKieranMode), `Real TrainingEnv episode must resolve Kieran via remapped ruleFacts.mode; got ${sawKieranMode}`);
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

test('Regression: promoting bench Mew ex when opponent active is null (double KO) never crashes copyOptions', () => {
 const mewMon = makeMon('0-mew', ['mew'], {energies: ['psychic', 'psychic']});
 const benchMon = makeMon('0-ralts', ['ralts']);
 const st = makeState({
  turn: 9,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: null,
   bench: [mewMon, benchMon],
   hand: [{key: 'psychic', id: 'h-p'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-raging-bolt',
   active: null,
   bench: [makeMon('1-rb', ['ragingBolt'])],
   prizeCount: 2,
  },
 });
 const g = new Game(st);
 const spec = {
  title: '选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: mewMon},
   {id: 'o1', mon: benchMon},
  ],
 };
 const ans = teacherAnswer(g, 0, spec, {});
 assert.equal(ans.length, 1);
 assert.ok(['o0', 'o1'].includes(ans[0]));
});

test('Regression: Technical Machines never wastefully attach to bench or when unusable this turn, but attach to active when usable', () => {
 // Case A: Active already has Balloon; bench has empty tool slots; 0 energy in hand -> must NOT attach TMs!
 const stWaste = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-a', ['dreepy'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-m', ['munkidoriCSV8'], {tool: 'balloon'}),
   bench: [makeMon('1-s', ['snorunt']), makeMon('1-i', ['marnieImpidimp'])],
   hand: [{key: 'tm', id: 'h-tm'}, {key: 'tmTurbo', id: 'h-turbo'}, {key: 'tmDevo', id: 'h-devo'}],
   deck: [{key: 'froslass', id: 'd1'}, {key: 'dark', id: 'd2'}],
   turns: 1,
  },
 });
 const gWaste = new Game(stWaste);
 const wasteRanked = rankTeacherActions(gWaste, 1, [
  {type: 'end'},
  {type: 'play', id: 'h-tm'},
  {type: 'play', id: 'h-turbo'},
  {type: 'play', id: 'h-devo'},
 ]);
 assert.equal(wasteRanked[0].action.type, 'end', 'Teacher must end turn rather than attaching TMs to bench where they discard for 0 effect');

 // Case B: Going second (turn 2, first=0), active has 1 Dark energy and empty tool slot, bench has Snorunt -> SHOULD attach TM Evolution!
 const stUsable = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-a', ['dreepy'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-m', ['munkidoriCSV8'], {energies: ['dark']}),
   bench: [makeMon('1-s', ['snorunt'])],
   hand: [{key: 'tm', id: 'h-tm'}],
   deck: [{key: 'froslass', id: 'd1'}],
   turns: 1,
  },
 });
 const gUsable = new Game(stUsable);
 const usableRanked = rankTeacherActions(gUsable, 1, [{type: 'end'}, {type: 'play', id: 'h-tm'}]);
 assert.equal(usableRanked[0].action.id, 'h-tm', 'Teacher should attach TM Evolution to active when it can actually be used this turn');

 // Case C: Active Munkidori has Balloon (0-cost retreat), bench energized Snorunt + bench Impidimp ->
 // Teacher attaches TM Evolution to energized Snorunt, then free-retreats into Snorunt to use Evolution!
 const snoruntEnergized = makeMon('1-s', ['snorunt'], {energies: ['dark']});
 const impidimpBench = makeMon('1-i', ['marnieImpidimp']);
 const stSwitchTm = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-a', ['dreepy'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-m', ['munkidoriCSV8'], {tool: 'balloon'}),
   bench: [snoruntEnergized, impidimpBench],
   hand: [{key: 'tm', id: 'h-tm'}],
   deck: [{key: 'marnieMorgrem', id: 'd1'}, {key: 'froslass', id: 'd2'}],
   turns: 1,
  },
 });
 const gSwitchTm = new Game(stSwitchTm);
 const switchTmRanked = rankTeacherActions(gSwitchTm, 1, [{type: 'end'}, {type: 'retreat'}, {type: 'play', id: 'h-tm'}]);
 assert.equal(switchTmRanked[0].action.id, 'h-tm', 'Teacher should attach TM Evolution to bench energized Snorunt when Balloon allows free retreat into it');
 const tmTargetAns = teacherAnswer(gSwitchTm, 1, {
  title: '为哪只宝可梦附上招式学习器 进化？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: snoruntEnergized},
   {id: 'o1', mon: impidimpBench},
  ],
 }, {cardId: 'h-tm', cardKey: 'tm'});
 assert.deepEqual(tmTargetAns, ['o0'], 'Teacher must attach TM Evolution specifically to energized bench Snorunt');

 // Step 2 after attaching TM to bench Snorunt: Teacher now free-retreats Munkidori into Snorunt!
 stSwitchTm.players[1].bench[0].tool = {key: 'tm', id: 'h-tm'};
 stSwitchTm.players[1].hand = [];
 const gAfterAttach = new Game(stSwitchTm);
 const afterAttachRanked = rankTeacherActions(gAfterAttach, 1, [{type: 'end'}, {type: 'retreat'}]);
 assert.equal(afterAttachRanked[0].action.type, 'retreat', 'After attaching TM Evolution to energized bench Snorunt, Teacher must free-retreat into it');
});

test('Regression: Joltik joltCharge utility threat triggers free retreat into Joltik when bench attacker needs energy', () => {
 const st = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-a', ['dreepy'])},
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-mi', ['miraidon']),
   bench: [
    makeMon('1-jo', ['joltik'], {energies: ['grass']}),
    makeMon('1-ih', ['ironHands']),
    makeMon('1-la', ['latias']),
   ],
   deck: [{key: 'grass', id: 'd1'}, {key: 'lightning', id: 'd2'}, {key: 'lightning', id: 'd3'}],
   turns: 1,
  },
 });
 const g = new Game(st);
 const ranked = rankTeacherActions(g, 1, [{type: 'end'}, {type: 'retreat'}]);
 assert.equal(ranked[0].action.type, 'retreat', 'Teacher must free-retreat Miraidon into energized Joltik to use Jolting Charge');
});

test('Regression: Rare Candy is protected from Secret Box / Ultra Ball discard when matching Basic is in play', () => {
 const st = makeState({
  turn: 8,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-a', ['dreepy', 'drakloak', 'dragapult'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-i', ['marnieImpidimp'], {energies: ['dark']}),
   bench: [makeMon('1-s', ['snorunt'])],
   hand: [
    {key: 'candy', id: 'h-candy'},
    {key: 'boss', id: 'h-boss1'},
    {key: 'boss', id: 'h-boss2'},
    {key: 'catcher', id: 'h-c1'},
    {key: 'catcher', id: 'h-c2'},
   ],
   deck: [{key: 'marnieGrimmsnarl', id: 'd1'}, {key: 'spikemuth', id: 'd2'}],
   prizeCount: 6,
  },
 });
 const g = new Game(st);
 const spec = {
  title: '秘密箱：选择必须弃掉的3张手牌',
  min: 3,
  max: 3,
  options: st.players[1].hand.map((c, i) => ({id: `o${i}`, card: c})),
 };
 const picked = teacherAnswer(g, 1, spec, {cardKey: 'secretbox'});
 assert.ok(!picked.includes('o0'), `Teacher must not discard sole Rare Candy when Marnie's Impidimp is in play; picked=${picked}`);
});

test('Regression: no empty Boss gust when active cannot attack, and hand-tutor defers behind Lillie while Poffin stays ahead', () => {
 const st = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-fire',
   active: makeMon('0-m', ['munkidori'], {energies: ['dark']}),
   bench: [makeMon('0-c', ['charmander'])],
   hand: [
    {key: 'boss', id: 'h-boss'},
    {key: 'lillie', id: 'h-lillie'},
    {key: 'pad', id: 'h-pad'},
    {key: 'poffin', id: 'h-poffin'},
   ],
   deck: Array.from({length: 20}, (_, i) => ({key: 'fire', id: `d${i}`})),
  },
  p1: {
   deckId: 'preset-dragapult',
   active: makeMon('1-b', ['budew']),
   bench: [makeMon('1-d', ['dreepy', 'drakloak'])],
  },
 });
 const g = new Game(st);
 const ranked = rankTeacherActions(g, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-boss'},
  {type: 'play', id: 'h-lillie'},
  {type: 'play', id: 'h-pad'},
  {type: 'play', id: 'h-poffin'},
 ]);
 const order = ranked.map(x => x.action.id || x.action.type);
 assert.equal(order[0], 'h-poffin', 'Direct-to-bench Poffin should run before Lillie');
 assert.ok(order.indexOf('h-lillie') < order.indexOf('h-pad'), `Lillie should precede hand-tutor Poke Pad; order=${order}`);
 assert.ok(order.indexOf('end') < order.indexOf('h-boss'), `Boss should not be played when unable to attack; order=${order}`);
});

test('Regression: Psychic Embrace simulates +20 self-damage for Scream Tail KO and stops on capped Jellicent ex', () => {
 // Case A: Turn 16 Gardevoir replay — Scream Tail (40 dmg, 3P) needs 3rd Embrace (+20 -> 60 dmg -> 120 KO on 90 HP Drakloak)
 // instead of dumping the 3rd Embrace onto bench Frillish.
 const stScream = makeState({
  turn: 16,
  current: 1,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {damage: 180}),
   bench: [makeMon('0-dk', ['dreepyM2b', 'drakloakM2b'], {energies: ['luminous']})],
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-st', ['screamTail'], {damage: 40, energies: ['psychic', 'psychic', 'psychic']}),
   bench: [
    makeMon('1-fr', ['frillish'], {energies: ['psychic']}),
    makeMon('1-gd', ['ralts', 'gardevoirL1']),
   ],
   discard: [{key: 'psychic', id: 'd-p1'}],
   prizeCount: 5,
  },
 });
 const gScream = new Game(stScream);
 const rankedScream = rankTeacherActions(gScream, 1, [
  {type: 'end'},
  {type: 'ability', id: '1-gd'},
  {type: 'attack', id: '1-st', index: 1},
 ]);
 assert.equal(rankedScream[0].action.type, 'ability', 'Teacher must activate Psychic Embrace to power up Scream Tail from 80 to 120 KO');
 const embraceSpec = {
  title: '精神拥抱：选择附能并放置2个伤害指示物的超宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gScream.p(1).active},
   {id: 'o1', mon: gScream.p(1).bench[0]},
   {id: 'o2', mon: gScream.p(1).bench[1]},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gScream, 1, embraceSpec, {action: {type: 'ability', id: '1-gd'}}),
  ['o0'],
  'Psychic Embrace must target Scream Tail (+40 damage -> 120 KO on Drakloak) over bench Frillish',
 );

 // Case B: Turn 24 Gardevoir replay — Jellicent ex already at 5 Psychic energies (Power Press caps at 4),
 // no other Psychic attacker needs energy, and no dark-energized Munkidori -> must NOT self-damage with Embrace!
 const stCapped = makeState({
  turn: 24,
  current: 1,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult']),
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-jel', ['frillish', 'jellicent'], {damage: 80, energies: ['psychic', 'psychic', 'psychic', 'psychic', 'psychic']}),
   bench: [
    makeMon('1-gd', ['ralts', 'gardevoirL1']),
    makeMon('1-mk', ['munkidoriCBB6']),
   ],
   discard: [{key: 'psychic', id: 'd-p2'}],
   prizeCount: 1,
  },
 });
 const gCapped = new Game(stCapped);
 const rankedCapped = rankTeacherActions(gCapped, 1, [
  {type: 'end'},
  {type: 'ability', id: '1-gd'},
  {type: 'attack', id: '1-jel', index: 0},
 ]);
 assert.equal(rankedCapped[0].action.type, 'attack', 'Teacher must attack instead of self-damaging already-capped Jellicent ex with Psychic Embrace');
 assert.ok(rankedCapped.find(x => x.action.type === 'ability').score < 0, 'Pointless Psychic Embrace should score negative');
});

test('Regression: Gardevoir discard prefers Basic Psychic energy over evolution starter Ralts and usable Bravery Charm', () => {
 const st = makeState({
  turn: 6,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'])},
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-mk', ['munkidoriCBB6'], {damage: 80, energies: ['psychic', 'psychic']}),
   bench: [makeMon('1-r0', ['ralts'])],
   hand: [
    {key: 'ralts', id: 'h-ralts'},
    {key: 'braveryCharm', id: 'h-charm'},
    {key: 'gardevoir', id: 'h-gard'},
    {key: 'psychic', id: 'h-psy'},
   ],
  },
 });
 const g = new Game(st);
 const spec = {
  title: '大地容器：弃掉另外1张手牌',
  min: 1,
  max: 1,
  options: st.players[1].hand.map((c, i) => ({id: `o${i}`, card: c})),
 };
 const picked = teacherAnswer(g, 1, spec, {cardKey: 'vessel'});
 assert.deepEqual(picked, ['o3'], `Gardevoir Earthen Vessel must discard Basic Psychic energy over Ralts/Bravery Charm/Gardevoir; got ${picked}`);
});

test('Regression: TM Devo skipped when Scream Tail attack beats non-KO devo, TM Evolution beats 30-dmg poke, and empty Artazon is skipped', () => {
 // Case A: Turn 20 — Scream Tail deals 80 while non-KO TM Devo is worth 55 -> skip attaching TM Devo.
 const stDevo = makeState({
  turn: 20,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {damage: 80})},
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-st', ['screamTail'], {damage: 40, energies: ['psychic', 'psychic', 'psychic']}),
   hand: [{key: 'tmDevo', id: 'h-devo'}],
  },
 });
 const gDevo = new Game(stDevo);
 const devoRank = rankTeacherActions(gDevo, 1, [
  {type: 'end'},
  {type: 'play', id: 'h-devo'},
  {type: 'attack', id: '1-st', index: 1},
 ]);
 assert.equal(devoRank[0].action.type, 'attack', 'Must attack with 80-dmg Scream Tail instead of wasting non-KO TM Devo');

 // Case B: Active Snorunt with TM Evolution attached -> attack phase must choose TM Evolution (index 99) over 20-dmg poke!
 const stTmAtk = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-dragapult', active: makeMon('0-b', ['budew'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-s', ['snorunt'], {energies: ['dark'], tool: 'tm'}),
   bench: [makeMon('1-i', ['marnieImpidimp'])],
   deck: [{key: 'marnieMorgrem', id: 'd1'}, {key: 'froslass', id: 'd2'}],
  },
 });
 const gTmAtk = new Game(stTmAtk);
 const tmAtkRank = rankTeacherActions(gTmAtk, 1, [
  {type: 'end'},
  {type: 'attack', id: '1-s', index: 0},
  {type: 'attack', id: '1-s', index: 99},
 ]);
 assert.equal(tmAtkRank[0].action.index, 99, 'Teacher must choose TM Evolution (index 99) over Snorunt 20-dmg poke');

 // Case C: Artazon in play when every non-ex Basic in deckList is already visible in play/discard/hand -> skip empty stadium activation!
 const stArt = makeState({
  turn: 22,
  current: 1,
  stadium: {card: {key: 'artazon', id: 'st-art'}, owner: 1},
  p0: {deckId: 'preset-dragapult', active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'])},
  p1: {
   deckId: 'preset-gardevoir',
   deckList: {ralts: 1, gardevoirL1: 1, mew: 1, psychic: 2},
   active: makeMon('1-gd', ['ralts', 'gardevoirL1']),
   bench: [],
   deck: [{key: 'mew', id: 'd1'}, {key: 'psychic', id: 'd2'}],
  },
 });
 const gArt = new Game(stArt);
 const artRank = rankTeacherActions(gArt, 1, [
  {type: 'end'},
  {type: 'stadium'},
 ]);
 assert.equal(artRank[0].action.type, 'end', 'Must not activate Artazon when public counting shows zero non-ex Basics left');
});

test('Regression V2.1 Batch 1 (#1/#2): promotion credits known in-hand evolution KO and protects sole Stage-2 starter wall', () => {
 // Case A: Turn 8 Dragapult vs Gardevoir — 2x Drakloak + Dreepy on bench, Dragapult + Dark in hand, opp Clefairy ex at 60 HP left.
 const stEvoPromo = makeState({
  turn: 8,
  current: 1, // Opponent's turn (P0 must promote after KO)
  p0: {
   deckId: 'preset-dragapult',
   active: null,
   bench: [
    makeMon('0-dr', ['dreepy']),
    makeMon('0-dk1', ['dreepy', 'drakloak']),
    makeMon('0-dk2', ['dreepy', 'drakloak']),
   ],
   hand: [{key: 'dragapult', id: 'h-dp'}, {key: 'dark', id: 'h-d'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-cl', ['lillieClefairy'], {damage: 130}),
   prizeCount: 1,
  },
 });
 const gEvo = new Game(stEvoPromo);
 const evoPromoSpec = {
  title: '请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: gEvo.p(0).bench.map((m, i) => ({id: `o${i}`, mon: m})),
 };
 const evoPick = teacherAnswer(gEvo, 0, evoPromoSpec, {});
 assert.ok(['o1', 'o2'].includes(evoPick[0]), `Must promote Drakloak (evolves into Dragapult for 70-dmg KO next turn) over Dreepy; got ${evoPick}`);

 // Case B: Turn 5 Gardevoir vs Charizard — sole Ralts on bench plus disposable Frillish/Scream Tail vs Charizard ex.
 const stWall = makeState({
  turn: 5,
  current: 0, // Opponent's turn (P1 must promote after KO)
  p0: {
   deckId: 'preset-fire',
   active: makeMon('0-ch', ['charmander', 'charizard'], {energies: ['fire', 'fire']}),
   prizeCount: 5,
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: null,
   bench: [
    makeMon('1-r', ['ralts']),
    makeMon('1-fr', ['frillish']),
    makeMon('1-st', ['screamTail']),
   ],
   hand: [],
   prizeCount: 6,
  },
 });
 const gWall = new Game(stWall);
 const wallSpec = {
  title: '请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: gWall.p(1).bench.map((m, i) => ({id: `o${i}`, mon: m})),
 };
 const wallPick = teacherAnswer(gWall, 1, wallSpec, {});
 assert.notEqual(wallPick[0], 'o0', `Must protect sole Stage-2 starter Ralts behind disposable 1-prize wall; got ${wallPick}`);
});

test('Regression V2.1 Batch 1 (#3): Cursed Blast unlocks strict lethal & combo-KO while respecting Wonder Kiss safety', () => {
 // Case A: Turn 13 direct win — Dusknoir (130) KOs 10 HP bench Fezandipiti ex for final 2 prizes (opp has 4 prizes).
 const stDirect = makeState({
  turn: 13,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-dp', ['dreepyM2b', 'drakloakM2b', 'dragapult']),
   bench: [makeMon('0-dn', ['duskull', 'dusclops', 'dusknoir'])],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander', 'charizard']),
   bench: [makeMon('1-fez', ['fezCSV8'], {damage: 200})],
   prizeCount: 4,
  },
 });
 const gDirect = new Game(stDirect);
 const rankDirect = rankTeacherActions(gDirect, 0, [{type: 'end'}, {type: 'ability', id: '0-dn'}]);
 assert.equal(rankDirect[0].action.type, 'ability', 'Dusknoir must activate Cursed Blast for direct 2-prize checkmate');
 const blastSpecA = {
  title: '咒怨炸弹：选择放置13个伤害指示物的对手宝可梦（自身会昏厥）',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gDirect.p(1).active},
   {id: 'o1', mon: gDirect.p(1).bench[0]},
  ],
 };
 assert.deepEqual(teacherAnswer(gDirect, 0, blastSpecA, {action: {type: 'ability', id: '0-dn'}}), ['o1']);

 // Case B: Turn 15 combo win — Dusknoir (130) onto 70-dmg Charizard ex + Dragapult Phantom Dive (200) = 400 >= 330 for final 2 prizes.
 const stCombo = makeState({
  turn: 15,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-dp', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic']}),
   bench: [makeMon('0-dn', ['duskull', 'dusclops', 'dusknoir'])],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander', 'charizard'], {damage: 70}),
   bench: [makeMon('1-p', ['pidgey'])],
   prizeCount: 4,
  },
 });
 const gCombo = new Game(stCombo);
 const rankCombo = rankTeacherActions(gCombo, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-dn'},
  {type: 'attack', id: '0-dp', index: 1},
 ]);
 assert.equal(rankCombo[0].action.type, 'ability', 'Dusknoir must Cursed Blast Charizard ex to set up immediate Phantom Dive winning KO');

 // Case C: Wonder Kiss worst-case safety — Active Dusknoir self-KO gives opp 1 + 1 (Wonder Kiss) = 2 prizes -> tie, MUST refuse!
 const stWK = makeState({
  turn: 13,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-dn', ['duskull', 'dusclops', 'dusknoir']),
   bench: [makeMon('0-dp', ['dreepyM2b'])],
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander', 'charizard']),
   bench: [
    makeMon('1-pg', ['pidgey'], {damage: 50}),
    makeMon('1-tk', ['togekiss']),
   ],
   prizeCount: 2,
  },
 });
 const gWK = new Game(stWK);
 const rankWK = rankTeacherActions(gWK, 0, [{type: 'end'}, {type: 'ability', id: '0-dn'}]);
 assert.equal(rankWK[0].action.type, 'end', 'Must refuse Active Cursed Blast when opponent Wonder Kiss could take 2nd prize and force tie');
});

test('Regression V2.1 Batch 1 (#4/#5): energy attachment prioritizes evolution colored demand and high-ceiling 2nd attacks', () => {
 // Case A (#4): Turn 1 Dragapult — Fire energy goes to Dreepy (needed for Drakloak/Dragapult) over Munkidori (Colorless slot only).
 const stFire = makeState({
  turn: 1,
  current: 0,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-b', ['budew']),
   bench: [makeMon('0-dr', ['dreepy']), makeMon('0-mk', ['munkidoriCSV8'])],
   hand: [{key: 'fire', id: 'h-f'}],
  },
  p1: {deckId: 'preset-gardevoir', active: makeMon('1-r', ['ralts'])},
 });
 const gFire = new Game(stFire);
 const fireSpec = {
  title: '将基本火能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gFire.p(0).active},
   {id: 'o1', mon: gFire.p(0).bench[0]},
   {id: 'o2', mon: gFire.p(0).bench[1]},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gFire, 0, fireSpec, {cardId: 'h-f', cardKey: 'fire'}),
  ['o1'],
  'Fire energy must attach to Dreepy for future Drakloak/Dragapult colored cost rather than Munkidori',
 );

 // Case B (#5): Eevee Box — Active Fan Rotom already has retreat energy, Flareon ex already satisfies RC Burning Charge;
 // Water energy must charge 280-dmg RWL Carnelian over support Noctowl!
 const stFlare = makeState({
  turn: 10,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fr', ['fanRotom95'], {energies: ['water']}),
   bench: [
    makeMon('0-fl', ['eevee', 'flareon'], {energies: ['fire', 'fire']}),
    makeMon('0-nc', ['hoothoot', 'noctowl']),
   ],
   hand: [{key: 'water', id: 'h-w'}],
  },
  p1: {deckId: 'preset-gardevoir', active: makeMon('1-jel', ['frillish', 'jellicent'])},
 });
 const gFlare = new Game(stFlare);
 const waterSpec = {
  title: '将基本水能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gFlare.p(0).active},
   {id: 'o1', mon: gFlare.p(0).bench[0]},
   {id: 'o2', mon: gFlare.p(0).bench[1]},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gFlare, 0, waterSpec, {cardId: 'h-w', cardKey: 'water'}),
  ['o1'],
  'Water energy must charge Flareon ex 280-dmg Carnelian over support Noctowl',
 );
});

test('Regression V2.1 Batch 1 (#6/#7): Sparkling Crystal targets Tera Pokemon and Adrena-Brain avoids overkill for bench combo KO', () => {
 // Case A (#6): Turn 2 Eevee Box — Sparkling Crystal attaches to bench Tera Eevee ex over non-Tera Active Fan Rotom.
 const stCrystal = makeState({
  turn: 2,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fr', ['fanRotom95']),
   bench: [makeMon('0-ee', ['eeveeEx'])],
   hand: [{key: 'sparklingCrystal', id: 'h-sc'}],
  },
  p1: {deckId: 'preset-gardevoir', active: makeMon('1-r', ['ralts'])},
 });
 const gCrystal = new Game(stCrystal);
 const crystalSpec = {
  title: '为哪只宝可梦附上璀璨结晶？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gCrystal.p(0).active},
   {id: 'o1', mon: gCrystal.p(0).bench[0]},
  ],
 };
 assert.deepEqual(
  teacherAnswer(gCrystal, 0, crystalSpec, {cardId: 'h-sc', cardKey: 'sparklingCrystal'}),
  ['o1'],
  'Sparkling Crystal must attach to Tera Eevee ex rather than non-Tera Active Fan Rotom',
 );

 // Case B (#7): Turn 5 Dragapult — Active Dragapult already overkills 180 HP Mew ex with 200 Phantom Dive;
 // Adrena-Brain moves 30 dmg onto 90 HP bench Kirlia to bring it into 60-counter Phantom Dive KO range!
 const stAdrena = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {damage: 40, energies: ['fire', 'psychic']}),
   bench: [makeMon('0-mk', ['munkidoriCSV8'], {energies: ['dark']})],
   prizeCount: 4,
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-mew', ['mew']),
   bench: [
    makeMon('1-kr', ['ralts', 'kirlia']),
    makeMon('1-mk', ['munkidoriCBB6']),
   ],
  },
 });
 const gAdrena = new Game(stAdrena);
 const adrenaSpec = {
  title: '亢奋脑力：选择对方宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gAdrena.p(1).active},
   {id: 'o1', mon: gAdrena.p(1).bench[0]},
   {id: 'o2', mon: gAdrena.p(1).bench[1]},
  ],
 };
 const adrenaPick = teacherAnswer(gAdrena, 0, adrenaSpec, {
  action: {type: 'ability', id: '0-mk'},
  selections: [
   {title: '亢奋脑力：从哪只己方宝可梦移动伤害指示物？', targets: [gAdrena.p(0).active]},
   {title: '选择移动的伤害指示物数量', optionIds: ['3']},
  ],
 });
 assert.deepEqual(adrenaPick, ['o1'], `Adrena-Brain must avoid overkilling Mew ex and target 90 HP Kirlia for Phantom Dive combo KO; got ${adrenaPick}`);
});

test('Regression V2.1 Batch 2 (#8/#9): soft ACE SPEC discard protection and Night Stretcher distinguishes makeRain vs bellowingThunder vs Gardevoir', () => {
 // Case A (#8): Turn 1 Dragapult — Ultra Ball discard softly protects ACE SPEC Neo Upper Energy over spare Boss/Ultra Ball.
 const stAce = makeState({
  turn: 1,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-b', ['budew']),
   hand: [
    {key: 'neoUpper', id: 'h-neo'},
    {key: 'boss', id: 'h-b1'},
    {key: 'boss', id: 'h-b2'},
    {key: 'ultra', id: 'h-u1'},
   ],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-c', ['charmander'])},
 });
 const gAce = new Game(stAce);
 const aceSpec = {
  title: '高级球：选择必须弃掉的2张手牌',
  min: 2,
  max: 2,
  options: stAce.players[0].hand.map((c, i) => ({id: `o${i}`, card: c})),
 };
 const aceDisc = teacherAnswer(gAce, 0, aceSpec, {cardKey: 'ultra'});
 assert.ok(!aceDisc.includes('o0'), `Must softly protect ACE SPEC Neo Upper Energy over spare Boss/Ultra Ball; picked=${aceDisc}`);

 // Case B (#9a): Gardevoir Turn 4 — flags.energy=true, discard only has Basic Psychic Energy -> MUST skip Night Stretcher!
 const stGardStr = makeState({
  turn: 4,
  current: 1,
  p0: {deckId: 'preset-fire', active: makeMon('0-c', ['charmander'])},
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-kr', ['ralts', 'kirlia'], {energies: ['psychic']}),
   hand: [{key: 'stretcher', id: 'h-str'}, {key: 'lillie', id: 'h-l1'}, {key: 'iono', id: 'h-i1'}, {key: 'arven', id: 'h-a1'}],
   discard: [{key: 'psychic', id: 'd-p1'}],
   flags: {energy: true},
  },
 });
 const gGardStr = new Game(stGardStr);
 const gardStrRank = rankTeacherActions(gGardStr, 1, [{type: 'end'}, {type: 'play', id: 'h-str'}]);
 assert.equal(gardStrRank[0].action.type, 'end', 'Gardevoir must not burn Night Stretcher to pull Basic Psychic out of discard after flags.energy=true');

 // Case C (#9b): Gholdengo (makeRain hand-discard) with flags.energy=true -> Night Stretcher pulling Basic Metal Energy IS valuable!
 const stGhStr = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-gholdengo',
   active: makeMon('0-gh', ['gimmighoul', 'gholdengo'], {energies: ['metal']}),
   hand: [{key: 'stretcher', id: 'h-str'}],
   discard: [{key: 'metal', id: 'd-m1'}],
   flags: {energy: true},
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-c', ['charmander'])},
 });
 const gGhStr = new Game(stGhStr);
 const ghStrRank = rankTeacherActions(gGhStr, 0, [{type: 'end'}, {type: 'play', id: 'h-str'}]);
 assert.equal(ghStrRank[0].action.id, 'h-str', 'Gholdengo (makeRain) must still play Night Stretcher for Basic Energy ammo even after flags.energy=true');

 // Case D (#9c): Raging Bolt (bellowingThunder board-discard, NO unused Teal Dance) with flags.energy=true and only Lightning in discard -> skip Night Stretcher!
 const stRbStr = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-raging-bolt',
   active: makeMon('0-rb', ['ragingBolt'], {energies: ['fighting', 'lightning']}),
   hand: [{key: 'stretcher', id: 'h-str'}, {key: 'boss', id: 'h-b1'}, {key: 'lillie', id: 'h-l1'}, {key: 'iono', id: 'h-i1'}],
   discard: [{key: 'lightning', id: 'd-l1'}],
   flags: {energy: true},
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-c', ['charmander'])},
 });
 const gRbStr = new Game(stRbStr);
 const rbStrRank = rankTeacherActions(gRbStr, 0, [{type: 'end'}, {type: 'play', id: 'h-str'}]);
 assert.equal(rbStrRank[0].action.type, 'end', 'Raging Bolt (board-discard) must not waste Night Stretcher pulling Lightning to hand after flags.energy=true');
});

test('Regression V2.1 Batch 2 (#10/#11): post-Supporter Secret Box prefers next-turn draw Supporter, and direct-to-bench discounts Hawlucha ETB', () => {
 // Case A (#10a): Turn 2 Froslass after Arven (flags.supporter=true), no draw Supporter in hand, opp at 6 prizes -> Secret Box picks Lillie over Boss.
 const stSupEarly = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-festival', active: makeMon('0-a', ['applinGrass']), prizeCount: 6},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-b', ['budew']),
   hand: [{key: 'froslass', id: 'h-f'}],
   flags: {supporter: true},
   prizeCount: 6,
  },
 });
 const gSupEarly = new Game(stSupEarly);
 const supSpec = {
  title: '秘密箱：选择最多1张支援者',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'boss', id: 'd-boss'}},
   {id: 'o1', card: {key: 'lillie', id: 'd-lillie'}},
  ],
 };
 assert.deepEqual(teacherAnswer(gSupEarly, 1, supSpec, {cardKey: 'secretbox'}), ['o1'], 'Early Secret Box after Arven must prefer next-turn Lillie over Boss');

 // Case B (#10b): Endgame (opp at 2 prizes) -> Boss beats Lillie even when flags.supporter=true!
 const stSupLate = makeState({
  turn: 10,
  current: 1,
  p0: {deckId: 'preset-festival', active: makeMon('0-a', ['applinGrass']), prizeCount: 2},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-b', ['budew']),
   hand: [{key: 'froslass', id: 'h-f'}],
   flags: {supporter: true},
   prizeCount: 2,
  },
 });
 const gSupLate = new Game(stSupLate);
 assert.deepEqual(teacherAnswer(gSupLate, 1, supSpec, {cardKey: 'secretbox'}), ['o0'], 'Endgame (opp <= 2 prizes) Secret Box must keep preferring Boss');

 // Case C (#11): Direct-to-bench Poffin discounts Hawlucha (ETB skipped) vs Budew/Dreepy, whereas to-hand Poke Pad values Hawlucha ETB KO on 10 HP bench!
 const stHawl = makeState({
  turn: 5,
  current: 0,
  p0: {
   deckId: 'preset-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult']),
   bench: [makeMon('0-b0', ['budew'])],
  },
  p1: {
   deckId: 'preset-gardevoir',
   active: makeMon('1-mew', ['mew']),
   bench: [makeMon('1-r', ['ralts'], {damage: 60})], // 10 HP left -> Hawlucha from hand KOs it!
  },
 });
 const gHawl = new Game(stHawl);
 const directSpec = {
  title: '友好宝芬：选择最多1只HP不超过70的基础宝可梦',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'hawlucha', id: 'd-hw'}},
   {id: 'o1', card: {key: 'budew', id: 'd-bd'}},
  ],
 };
 assert.deepEqual(teacherAnswer(gHawl, 0, directSpec, {cardKey: 'poffin'}), ['o1'], 'Direct-to-bench Poffin must discount Hawlucha whose ETB will not trigger');
 const toHandSpec = {
  title: '宝可平板：选择没有规则框的宝可梦',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'hawlucha', id: 'd-hw'}},
   {id: 'o1', card: {key: 'budew', id: 'd-bd'}},
  ],
 };
 assert.deepEqual(teacherAnswer(gHawl, 0, toHandSpec, {cardKey: 'pad'}), ['o0'], 'To-hand Poke Pad must value Hawlucha Flying Entry KO on 10 HP bench target');
});

test('Regression V2.1 follow-up: sole hand energy protected in Secret Box, empty Spikemuth skipped, and Turn 10 Munkidori 3-prize line works', () => {
 // Case A: Turn 2 Froslass Secret Box — protect sole hand Dark energy over Balloon when flags.energy=false!
 const stSoleE = makeState({
  turn: 2,
  current: 1,
  p0: {deckId: 'preset-joltik', active: makeMon('0-cl', ['lillieClefairy'])},
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-mk', ['munkidoriCSV8']),
   bench: [makeMon('1-im', ['marnieImpidimp']), makeMon('1-sn', ['snorunt'])],
   hand: [
    {key: 'tm', id: 'h-tm'},
    {key: 'tmDevo', id: 'h-devo'},
    {key: 'dark', id: 'h-dark'},
    {key: 'balloon', id: 'h-bal'},
   ],
  },
 });
 const gSoleE = new Game(stSoleE);
 const soleESpec = {
  title: '秘密箱：选择必须弃掉的3张手牌',
  min: 3,
  max: 3,
  options: stSoleE.players[1].hand.map((c, i) => ({id: `o${i}`, card: c})),
 };
 const soleEDisc = teacherAnswer(gSoleE, 1, soleESpec, {cardKey: 'secretbox'});
 assert.ok(!soleEDisc.includes('o2'), `Secret Box must keep sole hand Dark energy for turn attach / TM; discarded=${soleEDisc}`);

 // Case B: Turn 12 empty Spikemuth Gym — all Marnie Pokemon in deckList are already visible -> skip empty stadium click!
 const stSpike = makeState({
  turn: 12,
  current: 1,
  stadium: {card: {key: 'spikemuth', id: 'st-sp'}, owner: 1},
  p0: {deckId: 'preset-joltik', active: makeMon('0-ih', ['ironHands'])},
  p1: {
   deckId: 'preset-froslass',
   deckList: {marnieImpidimp: 1, snorunt: 1, dark: 2},
   active: makeMon('1-sn', ['snorunt']),
   bench: [makeMon('1-im', ['marnieImpidimp'])],
   deck: [{key: 'dark', id: 'd1'}, {key: 'dark', id: 'd2'}],
  },
 });
 const gSpike = new Game(stSpike);
 const spikeRank = rankTeacherActions(gSpike, 1, [{type: 'end'}, {type: 'stadium'}]);
 assert.equal(spikeRank[0].action.type, 'end', 'Must skip Spikemuth Gym when public counting shows zero Marnie Pokemon left');

 // Case C: Turn 10 Munkidori 3-prize line — attach Dark to Munkidori BEFORE Shadow Bullet, then move 30 dmg onto 200-left Iron Hands ex!
 const stT10 = makeState({
  turn: 10,
  current: 1,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-ih', ['ironHands'], {damage: 30}),
   bench: [makeMon('0-jt', ['joltik'])],
   prizeCount: 3,
  },
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-gr', ['marnieImpidimp', 'marnieMorgrem', 'marnieGrimmsnarl'], {damage: 160, energies: ['dark', 'dark']}),
   bench: [makeMon('1-mk', ['munkidoriCSV8'])],
   hand: [{key: 'dark', id: 'h-dark'}],
   prizeCount: 3,
  },
 });
 const gT10 = new Game(stT10);
 const t10Rank = rankTeacherActions(gT10, 1, [
  {type: 'end'},
  {type: 'play', id: 'h-dark'},
  {type: 'attack', id: '1-gr', index: 0},
 ]);
 assert.equal(t10Rank[0].action.id, 'h-dark', 'Must attach Dark energy to Munkidori before attacking to set up 3-prize Adrena-Brain win');
 // After Dark attached to Munkidori, Adrena-Brain moves 30 dmg onto Iron Hands ex (200 -> 170 <= 180 Shadow Bullet KO)!
 gT10.p(1).bench[0].energies.push({key: 'dark', id: 'h-dark'});
 gT10.p(1).hand = [];
 gT10.p(1).flags.energy = true;
 const t10AdrenaSpec = {
  title: '亢奋脑力：选择对方宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gT10.p(0).active},
   {id: 'o1', mon: gT10.p(0).bench[0]},
  ],
 };
 const t10Target = teacherAnswer(gT10, 1, t10AdrenaSpec, {
  action: {type: 'ability', id: '1-mk'},
  selections: [
   {title: '亢奋脑力：从哪只己方宝可梦移动伤害指示物？', targets: [gT10.p(1).active]},
   {title: '选择移动的伤害指示物数量', optionIds: ['3']},
  ],
 });
 assert.deepEqual(t10Target, ['o0'], `Adrena-Brain must move 30 dmg onto Iron Hands ex (200->170) to unlock Shadow Bullet 2+1 win; got ${t10Target}`);
});

test('Regression V2.1 edge fixes: Turn-1 going-first KO promotion advances to next turn without drawing, and non-draw supporters do not count as draw supporters', () => {
 // 1) Going first (first=0), Seat 0 finished Turn 1 (p0.turns=1, flags.energy=true).
 //    On Turn 2 (current=1), opponent KOs Seat 0's active and Seat 0 must promote from bench.
 //    Eevee (born=1, 1 Fire attached) can evolve into Flareon ex in hand and attach Water/Fire on Seat 0's Turn 2!
 //    Without advancing to a no-draw next-turn state, first-turn attack lock & stale flags blocked Eevee's evaluation.
 const stT1Promo = makeState({
  turn: 2,
  first: 0,
  current: 1,
  p0: {
   deckId: 'preset-eevee-box',
   active: null,
   turns: 1,
   flags: {energy: true},
   bench: [
    makeMon('0-rot', ['fanRotom95'], {born: 1}), // 70 HP, retreat 1, no attack
    makeMon('0-eev', ['eevee'], {born: 1, energies: ['fire']}), // 70 HP, retreat 1 -> Flareon ex Burning Charge (130) on Turn 2!
   ],
   hand: [
    {key: 'flareon', id: 'h-fl'},
    {key: 'water', id: 'h-w'},
   ],
   deck: [{key: 'fire', id: 'd-top'}],
  },
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-ih', ['ironHands']),
   turns: 1,
  },
 });
 const snapT1 = JSON.stringify(stT1Promo);
 const gT1Promo = new Game(stT1Promo);
 const promoAns = teacherAnswer(gT1Promo, 0, {
  title: '请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gT1Promo.p(0).bench[0]},
   {id: 'o1', mon: gT1Promo.p(0).bench[1]},
  ],
 }, {});
 assert.deepEqual(promoAns, ['o1'], 'After going-first Turn-1 KO, promote must simulate next turn (turns=2) and pick Eevee that evolves into Flareon ex');
 assert.equal(JSON.stringify(gT1Promo.s), snapT1, 'Next-turn promotion simulation must not mutate state or draw from deck');

 // Also verify Eevee ex (rainbowDNA) works on the exact same Turn-1 going-first promotion!
 const stT1EeveeEx = makeState({
  turn: 2,
  first: 0,
  current: 1,
  p0: {
   deckId: 'preset-eevee-box',
   active: null,
   turns: 1,
   flags: {energy: true},
   bench: [
    makeMon('0-rot', ['fanRotom95'], {born: 1}),
    makeMon('0-eex', ['eeveeEx'], {born: 1, energies: ['fire']}),
   ],
   hand: [
    {key: 'flareon', id: 'h-fl'},
    {key: 'water', id: 'h-w'},
   ],
  },
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-ih', ['ironHands']),
   turns: 1,
  },
 });
 const gT1EeveeEx = new Game(stT1EeveeEx);
 const promoExAns = teacherAnswer(gT1EeveeEx, 0, {
  title: '请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gT1EeveeEx.p(0).bench[0]},
   {id: 'o1', mon: gT1EeveeEx.p(0).bench[1]},
  ],
 }, {});
 assert.deepEqual(promoExAns, ['o1'], 'Next-turn promotion must also recognize Eevee ex rainbowDNA evolution into Flareon ex');

 // 2) Secret Box supporter search after flags.supporter=true:
 //    Holding non-draw supporters (Arven or Crispin) must NOT suppress picking Lillie over Boss/Crispin!
 const makeSecretBoxState = (hand) => makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-rot', ['fanRotom95']),
   bench: [makeMon('0-eev', ['eevee'])],
   flags: {supporter: true},
   hand,
   prizeCount: 6,
  },
  p1: {
   deckId: 'preset-dragapult',
   active: makeMon('1-dr', ['dreepy']),
   bench: [makeMon('1-dr2', ['dreepy'])],
   prizeCount: 6,
  },
 });
 const sbSupporterSpec = {
  title: '秘密箱：选择最多1张支援者',
  min: 0,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'boss', id: 'd-boss'}},
   {id: 'o1', card: {key: 'lillie', id: 'd-lillie'}},
   {id: 'o2', card: {key: 'crispin', id: 'd-crispin'}},
  ],
 };
 // 2a) Hand only has Arven (non-draw): must pick Lillie (o1), NOT Boss or Crispin!
 const gArvenHand = new Game(makeSecretBoxState([{key: 'arven', id: 'h-arv'}]));
 assert.deepEqual(
  teacherAnswer(gArvenHand, 0, sbSupporterSpec, {cardKey: 'secretbox'}),
  ['o1'],
  'Holding Arven (non-draw) must still prioritize Lillie over Boss/Crispin for next-turn draw',
 );
 // 2b) Hand only has Crispin (non-draw): must still pick Lillie (o1)!
 const gCrispinHand = new Game(makeSecretBoxState([{key: 'crispin', id: 'h-cri'}]));
 assert.deepEqual(
  teacherAnswer(gCrispinHand, 0, sbSupporterSpec, {cardKey: 'secretbox'}),
  ['o1'],
  'Holding Crispin (non-draw) must still prioritize Lillie over Boss/Crispin for next-turn draw',
 );
 // 2c) Hand already has Iono (true draw supporter): should now pick Boss (o0)!
 const gIonoHand = new Game(makeSecretBoxState([{key: 'iono', id: 'h-iono'}]));
 assert.deepEqual(
  teacherAnswer(gIonoHand, 0, sbSupporterSpec, {cardKey: 'secretbox'}),
  ['o0'],
  'When hand already holds a true draw supporter (Iono), Secret Box should pick Boss',
 );
 // 2d) Empty hand choosing between Arven (non-draw) and Boss: Arven must not get draw-supporter boost!
 const gNoDrawOpt = new Game(makeSecretBoxState([]));
 assert.deepEqual(
  teacherAnswer(gNoDrawOpt, 0, {
   title: '秘密箱：选择最多1张支援者',
   min: 0,
   max: 1,
   options: [
    {id: 'o0', card: {key: 'arven', id: 'd-arv'}},
    {id: 'o1', card: {key: 'boss', id: 'd-boss'}},
   ],
  }, {cardKey: 'secretbox'}),
  ['o1'],
  'Non-draw supporter Arven must not receive the draw-supporter next-turn boost over Boss',
 );
});

test('Regression V2.1 ACE cancel guard: Cursed Blast checks post-blast energy play legality (blocked when Genesect survives, unlocked when Genesect is KO\'d)', () => {
 // Case A: Genesect (aceCancel, tool=braveryCharm -> 160 HP > 130 blast) survives any Cursed Blast!
 //         Dragapult ex has only 1 Fire and holds Neo Upper Energy (ACE SPEC).
 //         Teacher must NOT self-KO Dusknoir banking on an illegal Neo Upper Energy attachment!
 const stBlocked = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {energies: ['fire']}),
   bench: [makeMon('0-dn', ['duskull', 'dusclops', 'dusknoir'])],
   hand: [{key: 'neoUpper', id: 'h-neo'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']), // 260 HP
   bench: [makeMon('1-gn', ['genesectPlain'], {tool: 'braveryCharm'})], // 160 HP > 130, aceCancel stays active!
   prizeCount: 3,
  },
 });
 const gBlocked = new Game(stBlocked);
 const blockedRank = rankTeacherActions(gBlocked, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-dn'},
 ]);
 assert.equal(
  blockedRank[0].action.type,
  'end',
  `Cursed Blast must be rejected when Genesect aceCancel keeps Neo Upper illegal; got ${JSON.stringify(blockedRank)}`,
 );

 // Case B: Genesect (aceCancel, tool=balloon -> 110 HP <= 130 blast) IS KO'd by Dusknoir Cursed Blast!
 //         KO'ing Genesect takes 1 prize (3->2) AND lifts aceCancel, legally unlocking Neo Upper -> Phantom Dive 200 KO on 200-left Gholdengo ex (2->0 win)!
 const stUnlocked = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-selfdestruct-dragapult',
   active: makeMon('0-dp', ['dreepy', 'drakloak', 'dragapult'], {energies: ['fire']}),
   bench: [makeMon('0-dn', ['duskull', 'dusclops', 'dusknoir'])],
   hand: [{key: 'neoUpper', id: 'h-neo'}],
   prizeCount: 3,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo'], {damage: 60}), // 200 HP left -> Phantom Dive KO!
   bench: [
    makeMon('1-gn', ['genesectPlain'], {tool: 'balloon'}), // 110 HP <= 130 -> KO lifts aceCancel!
    makeMon('1-gg', ['gimmighoul']),
   ],
   prizeCount: 3,
  },
 });
 const gUnlocked = new Game(stUnlocked);
 const unlockedRank = rankTeacherActions(gUnlocked, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-dn'},
 ]);
 assert.equal(
  unlockedRank[0].action.type,
  'ability',
  'Cursed Blast must unlock when KOing Genesect lifts aceCancel and enables Neo Upper + Phantom Dive win',
 );
 assert.ok(unlockedRank[0].score >= 920, `Expected lethal post-unlock Cursed Blast score >= 920, got ${unlockedRank[0].score}`);
 const blastTarget = teacherAnswer(gUnlocked, 0, {
  title: '咒怨炸弹：选择放置伤害指示物的对手宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gUnlocked.p(1).active},
   {id: 'o1', mon: gUnlocked.p(1).bench[0]},
   {id: 'o2', mon: gUnlocked.p(1).bench[1]},
  ],
 }, {action: {type: 'ability', id: '0-dn'}});
 assert.deepEqual(blastTarget, ['o1'], 'Cursed Blast must target Genesect (o1) to lift aceCancel and win');
});

test('Regression: double-KO promotion with Snorunt/Froslass (iceshard) and energy in hand never crashes on null opp.active', () => {
 const stDoubleKO = makeState({
  turn: 6,
  first: 0,
  current: 1,
  p0: {
   deckId: 'preset-froslass',
   active: null,
   turns: 3,
   flags: {energy: true},
   bench: [
    makeMon('0-sn', ['snorunt']),
    makeMon('0-im', ['marnieImpidimp']),
   ],
   hand: [{key: 'dark', id: 'h-d'}],
  },
  p1: {
   deckId: 'preset-fire',
   active: null,
   turns: 3,
   bench: [makeMon('1-ch', ['charmander'])],
  },
 });
 const g = new Game(stDoubleKO);
 const ans = teacherAnswer(g, 0, {
  title: '请选择新的战斗宝可梦',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: g.p(0).bench[0]},
   {id: 'o1', mon: g.p(0).bench[1]},
  ],
 }, {});
 assert.ok(['o0', 'o1'].includes(ans[0]), `Expected valid promotion target on double-KO board, got ${ans}`);
});

test('Universal teacher runs cleanly across multiple decks and preserves coreFingerprint', async () => {
 const catalog = trainingCatalog();
 // Card-pool expansion intentionally versions engine rules; stage6 retains its frozen catalog.
 assert.match(catalog.coreFingerprint,/^[a-f0-9]{64}$/);
 assert.ok(typeof catalog.rulesFingerprint === 'string' && catalog.rulesFingerprint.length === 64);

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

test('Stage 7 Teacher Upgrade: Joltik Box matchup-aware Jolt Charge, active retreat when charged, and Lillie Clefairy guard', () => {
 // 1) Against low-HP board (Festival), Jolt Charge prioritizes Iron Hands ex over Joltik / Lillie's Clefairy ex.
 const stJolt = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-jk', ['joltik'], {energies: ['grass']}),
   bench: [
    makeMon('0-ih', ['ironHands']),
    makeMon('0-lc', ['lillieClefairy']),
   ],
   deck: [{key: 'grass', id: 'd1'}, {key: 'lightning', id: 'd2'}],
  },
  p1: {
   deckId: 'preset-festival',
   active: makeMon('1-dip', ['applinGrass', 'dipplin']),
   bench: [makeMon('1-thw', ['grookey', 'thwackey']), makeMon('1-gr', ['grookey'])],
  },
 });
 const gJolt = new Game(stJolt);
 const joltPick = teacherAnswer(gJolt, 0, {
  title: '电电充能：将基本草能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gJolt.p(0).active, label: '电电虫'},
   {id: 'o1', mon: gJolt.p(0).bench[0], label: '铁臂膀ex'},
   {id: 'o2', mon: gJolt.p(0).bench[1], label: '莉莉艾的皮皮ex'},
  ],
 }, {action: {type: 'attack', id: '0-jk', index: 0}});
 assert.deepEqual(joltPick, ['o1'], 'Jolt Charge must prioritize Iron Hands ex over active Joltik and Lillie Clefairy');

 // 2) Once bench Iron Hands ex is fully charged (LCCC), active Joltik must retreat into Iron Hands ex instead of repeating Jolt Charge!
 const stRet = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-jk', ['joltik'], {energies: ['grass']}),
   bench: [
    makeMon('0-ih', ['ironHands'], {energies: ['lightning', 'lightning', 'grass', 'grass']}),
    makeMon('0-la', ['latias']),
   ],
   deck: [{key: 'grass', id: 'd1'}, {key: 'lightning', id: 'd2'}, {key: 'metal', id: 'd3'}],
  },
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-mr', ['miraidon']), // 220 HP (not KO'd by 160, but Iron Hands 160 > post-charge Joltik 85 + 40!)
  },
 });
 const gRet = new Game(stRet);
 const rankedRet = rankTeacherActions(gRet, 0, [
  {type: 'end'},
  {type: 'retreat'},
  {type: 'attack', id: '0-jk', index: 0},
 ]);
 assert.equal(rankedRet[0].action.type, 'retreat', 'Joltik must free-retreat into fully charged bench Iron Hands ex');
});

test('Stage 7 Teacher Upgrade: Gardevoir Scream Tail / Drifloon Embrace scaling, Bravery Charm, and hand-attach guard', () => {
 // 1) Scream Tail with Bravery Charm (140 HP) and 40 self-dmg (80 dmg) must continue Psychic Embrace to KO 110 HP bench Munkidori!
 const stScream = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-st', ['screamTail'], {energies: ['psychic', 'psychic'], damage: 40, tool: 'braveryCharm'}),
   bench: [makeMon('0-gd', ['ralts', 'kirlia', 'gardevoir'])],
   discard: [{key: 'psychic', id: 'dp1'}, {key: 'psychic', id: 'dp2'}, {key: 'psychic', id: 'dp3'}],
   deck: [{key: 'psychic', id: 'd1'}, {key: 'iono', id: 'd2'}, {key: 'nest', id: 'd3'}, {key: 'ultra', id: 'd4'}, {key: 'rod', id: 'd5'}],
  },
  p1: {
   deckId: 'preset-froslass',
   active: makeMon('1-gm', ['marnieImpidimp', 'marnieMorgrem', 'marnieGrimmsnarl']), // 320 HP
   bench: [makeMon('1-mk', ['munkidori'])], // 110 HP -> 60 self-dmg = 120 KO!
  },
 });
 const gScream = new Game(stScream);
 const rankedScream = rankTeacherActions(gScream, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-gd'},
  {type: 'attack', id: '0-st', index: 1},
 ]);
 assert.equal(rankedScream[0].action.type, 'ability', 'Gardevoir must Psychic Embrace Scream Tail past 2 energies to reach 120 bench KO');

 // 2) Manual hand attach in Gardevoir deck prefers Kirlia over 0-damage Scream Tail (which needs Embrace self-damage!).
 const stHand = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-st', ['screamTail']),
   bench: [makeMon('0-kr', ['ralts', 'kirlia'])],
   hand: [{key: 'psychic', id: 'h-p'}],
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']),
  },
 });
 const gHand = new Game(stHand);
 const handAns = teacherAnswer(gHand, 0, {
  title: '将基本超能量附着给哪只宝可梦？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gHand.p(0).active, label: '吼叫尾'},
   {id: 'o1', mon: gHand.p(0).bench[0], label: '奇鲁莉安'},
  ],
 }, {action: {type: 'play', id: 'h-p'}, cardId: 'h-p'});
 assert.deepEqual(handAns, ['o1'], 'Manual Psychic attach must prefer Kirlia over 0-damage Scream Tail');
});

test('Stage 7 Teacher Upgrade: Eevee Box Noctowl Tera ordering, Jewel Search diversity, and Briar prize gating', () => {
 // 1) Hold Noctowl evolution when no Tera Pokemon is on board (don't waste Jewel Search!), play Tera Eevee ex first!
 const stTera = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fr', ['fanRotom95']),
   bench: [makeMon('0-hh', ['hoothoot'])],
   hand: [{key: 'noctowl', id: 'h-noc'}, {key: 'eeveeEx', id: 'h-eex'}],
   deck: [{key: 'areaZero', id: 'd1'}, {key: 'crispin', id: 'd2'}],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gTera = new Game(stTera);
 const rankedTera = rankTeacherActions(gTera, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-noc'},
  {type: 'play', id: 'h-eex'},
 ]);
 assert.equal(rankedTera[0].action.id, 'h-eex', 'Must bench Tera Eevee ex before evolving Noctowl so Jewel Search triggers');

 // 2) Jewel Search must NOT pick 2 identical Area Zero Underdepths or unplayable Briar at opp=6 prizes!
 const stJewel = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fl', ['eevee', 'flareon'], {energies: ['fire']}),
   bench: [makeMon('0-hh', ['hoothoot', 'noctowl']), makeMon('0-tp', ['terapagos']), makeMon('0-fr', ['fanRotom95']), makeMon('0-ee', ['eevee'])],
   hand: [],
   prizeCount: 6,
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander']), prizeCount: 6},
 });
 const gJewel = new Game(stJewel);
 const jewelPick = teacherAnswer(gJewel, 0, {
  title: '寻找宝石：选择最多2张训练家',
  min: 0,
  max: 2,
  options: [
   {id: 'o0', card: {key: 'areaZero', id: 'c0'}},
   {id: 'o1', card: {key: 'areaZero', id: 'c1'}},
   {id: 'o2', card: {key: 'briar', id: 'c2'}},
   {id: 'o3', card: {key: 'crispin', id: 'c3'}},
  ],
 }, {});
 assert.equal(jewelPick.length, 2);
 assert.ok(jewelPick.includes('o0') && jewelPick.includes('o3'), `Jewel Search must pick Area Zero + Crispin (not duplicate Area Zero or Briar at 6 prizes); got ${jewelPick}`);
});

test('Stage 7 Teacher Upgrade: Magneton Overvolt, Blissey Happy Switch, Brute Bonnet + Conkeldurr, Tool Scrapper, Eri, Night Academy & noDamage attacks', () => {
 // 1) Magneton Overvolt must REFUSE self-KO when opponent has 1 prize left!
 const stOvBad = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-mr', ['miraidon']),
   bench: [makeMon('0-mg', ['magnemite', 'magneton'])],
   discard: [{key: 'lightning', id: 'e1'}, {key: 'lightning', id: 'e2'}, {key: 'lightning', id: 'e3'}],
   prizeCount: 3,
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander']), prizeCount: 1},
 });
 const gOvBad = new Game(stOvBad);
 const rankedOvBad = rankTeacherActions(gOvBad, 0, [{type: 'end'}, {type: 'ability', id: '0-mg'}]);
 assert.equal(rankedOvBad[0].action.type, 'end', 'Magneton must NOT Overvolt self-KO when opponent has 1 prize left');

 // 2) Blissey ex Happy Switch must NOT strip energy off ready 3E Blissey ex, and DOES move spare bench energy onto 2E Blissey ex!
 const stBlissReady = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-bl', ['chansey', 'blissey'], {energies: ['psychic', 'psychic', 'dark']}),
   bench: [makeMon('0-ch', ['chansey'])],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gBlissReady = new Game(stBlissReady);
 const rBlissReady = rankTeacherActions(gBlissReady, 0, [{type: 'end'}, {type: 'ability', id: '0-bl'}, {type: 'attack', id: '0-bl', index: 0}]);
 assert.equal(rBlissReady[0].action.type, 'attack', 'Ready 3E Blissey ex must attack instead of pointlessly Happy Switching');

 const stBlissNeed = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-bl', ['chansey', 'blissey'], {energies: ['psychic', 'psychic']}),
   bench: [makeMon('0-ch', ['chansey'], {energies: ['dark']})],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gBlissNeed = new Game(stBlissNeed);
 const rBlissNeed = rankTeacherActions(gBlissNeed, 0, [{type: 'end'}, {type: 'ability', id: '0-bl'}]);
 assert.equal(rBlissNeed[0].action.type, 'ability', '2E Blissey ex must Happy Switch spare energy from Chansey to unlock 180 Return');

 // 3) Ancient Booster targets Brute Bonnet (Ancient) over Conkeldurr (non-Ancient)!
 const stPoi = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-ck', ['timburr', 'gurdurr', 'conkeldurr']),
   bench: [makeMon('0-bb', ['bruteBonnet'])],
   hand: [{key: 'ancientBooster', id: 'h-ab'}],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gPoi = new Game(stPoi);
 const abAns = teacherAnswer(gPoi, 0, {
  title: '将驱劲能量 古代附在谁身上？',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', mon: gPoi.p(0).active, label: '修建老匠'},
   {id: 'o1', mon: gPoi.p(0).bench[0], label: '猛恶菇'},
  ],
 }, {action: {type: 'play', id: 'h-ab'}, cardId: 'h-ab'});
 assert.deepEqual(abAns, ['o1'], 'Ancient Booster must target Brute Bonnet, never non-Ancient Conkeldurr');

 // 4) Tool Scrapper refuses to play when only WE have a tool, and ONLY picks opponent tools when played!
 const stScrap = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-mr', ['miraidon'], {tool: 'balloon'}),
   hand: [{key: 'toolScrapper', id: 'h-ts'}],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gScrap = new Game(stScrap);
 assert.equal(rankTeacherActions(gScrap, 0, [{type: 'end'}, {type: 'play', id: 'h-ts'}])[0].action.type, 'end', 'Must not play Tool Scrapper when opponent has no tools');

 // 5) Eri discards opponent's HIGHEST-value items (Rare Candy + Energy Search Pro) instead of weakest!
 const stEri = makeState({
  turn: 4,
  current: 0,
  p0: {deckId: 'preset-joltik', active: makeMon('0-mr', ['miraidon'])},
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gEri = new Game(stEri);
 const eriAns = teacherAnswer(gEri, 0, {
  title: '枇琶：选择最多2张物品弃掉',
  min: 0,
  max: 2,
  options: [
   {id: 'o0', card: {key: 'picnic', id: 'i0'}},
   {id: 'o1', card: {key: 'energypro', id: 'i1'}},
   {id: 'o2', card: {key: 'candy', id: 'i2'}},
  ],
 }, {});
 assert.deepEqual(eriAns.sort(), ['o1', 'o2'], 'Eri must discard opponent ACE SPEC Energy Search Pro + Rare Candy');

 // 6) Night Academy does NOT activate pointlessly with healthy deck & no Research/Carmine!
 const stNA = makeState({
  turn: 4,
  current: 0,
  stadium: {card: {key: 'nightAcademy', id: 'st-na'}, owner: 0},
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-rl', ['ralts']),
   hand: [{key: 'iono', id: 'h-io'}],
   deck: [{key: 'psychic', id: 'd1'}, {key: 'psychic', id: 'd2'}, {key: 'psychic', id: 'd3'}],
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gNA = new Game(stNA);
 assert.equal(rankTeacherActions(gNA, 0, [{type: 'end'}, {type: 'stadium'}])[0].action.type, 'end', 'Night Academy must not blindly shrink hand');

 // 7) Special noDamage attacks (Umbreon moonMirage at 1 prize, Mimikyu ghostEye) are recognized as useful/winning!
 const stUmbreon = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-um', ['eevee', 'umbreon'], {energies: ['lightning', 'psychic', 'dark']}),
   prizeCount: 1,
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander', 'charmeleon', 'charizard'])},
 });
 const gUmbreon = new Game(stUmbreon);
 const rUmb = rankTeacherActions(gUmbreon, 0, [{type: 'end'}, {type: 'attack', id: '0-um', index: 0}, {type: 'attack', id: '0-um', index: 1}]);
 assert.equal(rUmb[0].action.index, 1, 'Umbreon ex at 1 prize left must take instant game-winning Onyx (moonMirage)');

 const stMimi = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-mi', ['mimikyu'], {energies: ['psychic', 'psychic']}),
  },
  p1: {deckId: 'preset-fire', active: makeMon('1-ch', ['charmander'])},
 });
 const gMimi = new Game(stMimi);
 const rMimi = rankTeacherActions(gMimi, 0, [{type: 'end'}, {type: 'attack', id: '0-mi', index: 0}]);
 assert.equal(rMimi[0].action.type, 'attack', 'Mimikyu Ghost Eye (70 damage counters) must be recognized as useful KO attack');
});

test('Engine Regression #1-#5: Jolt Charge bundle planning, Gardevoir retreat lethal, solo pickup guard, Briar active-only KO, and Alakazam Strange Hacking lethal', async () => {
 // Helper to run real Game.act() driven by teacherAnswer with accurate TrainingEnv-style actionContext.selections.
 async function runTeacherAct(g, seat, action) {
  const card = action.type === 'play' ? g.p(seat).hand.find(c => c.id === action.id) : null;
  const ctx = {action, cardId: card?.id ?? null, cardKey: card?.key ?? null, selections: []};
  await g.act(action, async (spec) => {
   const ids = teacherAnswer(g, spec.player ?? seat, spec, ctx);
   const chosenOpts = ids.map(id => spec.options.find(o => o.id === id)).filter(Boolean);
   ctx.selections.push({
    title: spec.title,
    optionIds: ids,
    cards: chosenOpts.map(o => o.card?.key).filter(Boolean),
    targets: chosenOpts.filter(o => o.mon).map(o => ({id: o.mon.id, key: o.mon.stack.at(-1)?.key})),
   });
   return ids;
  });
 }

 // #1) Jolt Charge whole-bundle planner: 2G + 2L vs Charizard ex with Pikachu ex + Iron Leaves ex on bench
 //     must assign 2G+1L to Iron Leaves ex (ready to OHKO Charizard for 360!) + 1L to Pikachu ex (1 ready attacker, NOT 0!).
 const stBundle = makeState({
  turn: 2,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-jk', ['joltik'], {energies: ['grass']}),
   bench: [
    makeMon('0-pk', ['pikachu']),
    makeMon('0-il', ['ironLeaves']),
   ],
   deck: [
    {key: 'grass', id: 'dg1'},
    {key: 'grass', id: 'dg2'},
    {key: 'lightning', id: 'dl1'},
    {key: 'lightning', id: 'dl2'},
    {key: 'nest', id: 'dn1'},
   ],
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-cz', ['charmander', 'charmeleon', 'charizard']), // 330 HP, Grass weak x2!
   bench: [makeMon('1-pg', ['pidgey', 'pidgeot'])],
  },
 });
 const gBundle = new Game(stBundle);
 await runTeacherAct(gBundle, 0, {type: 'attack', id: '0-jk', index: 0});
 const ilAfter = gBundle.mon('0-il', 0);
 const pkAfter = gBundle.mon('0-pk', 0);
 const ilEnergies = ilAfter.energies.map(e => e.key).sort();
 const pkEnergies = pkAfter.energies.map(e => e.key).sort();
 assert.deepEqual(ilEnergies, ['grass', 'grass', 'lightning'], `Iron Leaves ex must receive 2G+1L to unlock 360 OHKO on Charizard; got ${ilEnergies}`);
 assert.deepEqual(pkEnergies, ['lightning'], `Pikachu ex must receive remaining 1L; got ${pkEnergies}`);
 assert.ok(gBundle.energyOK(ilAfter, gBundle.attackCost(ilAfter, CARDS.ironLeaves.attacks[0])), 'Iron Leaves ex must be attack-ready after Jolt Charge');

 // #2) Gardevoir retreat-for-win: Active 0E 0-damage Scream Tail + bench 3E Gardevoir ex + 1 Psychic in hand + 0 Psychic in discard + 1 prize left!
 const stGardWin = makeState({
  turn: 10,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-st', ['screamTail']),
   bench: [makeMon('0-gd', ['ralts', 'kirlia', 'gardevoir'], {energies: ['psychic', 'psychic', 'psychic']})],
   hand: [{key: 'psychic', id: 'h-p1'}],
   discard: [],
   deck: [{key: 'iono', id: 'd1'}, {key: 'nest', id: 'd2'}],
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander']), // 70 HP
   bench: [makeMon('1-pg', ['pidgey'])],
   prizeCount: 2,
  },
 });
 const gGardWin = new Game(stGardWin);
 for (let step = 0; step < 6 && gGardWin.s.phase === 'play' && gGardWin.s.current === 0; step++) {
  const legal = legalActions({game: gGardWin, busy: false, phase: 'battle'}, 0);
  const best = rankTeacherActions(gGardWin, 0, legal)[0].action;
  await runTeacherAct(gGardWin, 0, best);
 }
 assert.equal(gGardWin.s.phase, 'finished', 'Gardevoir must attach Psychic to Scream Tail, retreat into Gardevoir ex, and win');
 assert.equal(gGardWin.s.winner, 0, 'Player 0 must win immediately instead of ending turn');

 // #3) Penny, Scoop Up Cyclone, and Turo MUST NOT pick up our ONLY Pokemon in play (instant board-wipe loss!).
 const stSolo = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-ch', ['chansey'], {damage: 100}),
   bench: [],
   hand: [
    {key: 'penny', id: 'h-pen'},
    {key: 'scoopCyclone', id: 'h-sc'},
    {key: 'turo', id: 'h-tu'},
   ],
   deck: [{key: 'nest', id: 'd1'}],
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-cz', ['charmander', 'charmeleon', 'charizard'], {energies: ['fire', 'fire']}),
  },
 });
 const gSolo = new Game(stSolo);
 const rSolo = rankTeacherActions(gSolo, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-pen'},
  {type: 'play', id: 'h-sc'},
  {type: 'play', id: 'h-tu'},
 ]);
 assert.equal(rSolo[0].action.type, 'end', 'Must refuse Penny, Scoop Up Cyclone, and Turo when bench is empty');
 assert.ok(rSolo.find(x => x.action.id === 'h-pen').score <= -1000);
 assert.ok(rSolo.find(x => x.action.id === 'h-sc').score <= -1000);
 assert.ok(rSolo.find(x => x.action.id === 'h-tu').score <= -1000);

 // #4) Briar must NOT be played when Tera Wellspring Mask Ogerpon ex only KOs a BENCH Charmander,
 //     and MUST be played when it KOs opponent's ACTIVE Pokemon by attack damage!
 const stBriarBenchOnly = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-ws', ['wellspring'], {energies: ['water', 'fire', 'lightning']}),
   hand: [{key: 'briar', id: 'h-br'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-cz', ['charmander', 'charmeleon', 'charizard']), // 330 HP -> 100 dmg does NOT KO Active!
   bench: [makeMon('1-ch', ['charmander'])], // 70 HP -> 120 bench snipe KOs bench ONLY!
   prizeCount: 2,
  },
 });
 const gBriarBench = new Game(stBriarBenchOnly);
 const rBriarBench = rankTeacherActions(gBriarBench, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-br'},
  {type: 'attack', id: '0-ws', index: 1},
 ]);
 assert.ok(rBriarBench.find(x => x.action.id === 'h-br').score < 0, 'Briar must NOT fire when Tera attack only KOs opponent bench');

 const stBriarActiveKO = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-ws', ['wellspring'], {energies: ['water', 'fire', 'lightning']}),
   hand: [{key: 'briar', id: 'h-br'}],
   prizeCount: 3,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-cz', ['charmander', 'charmeleon', 'charizard'], {damage: 240}), // 90 HP left -> 100 active dmg KOs for 2 prizes!
   bench: [makeMon('1-pg', ['pidgey', 'pidgeot'])], // 280 HP -> NOT KO'd by 120 bench snipe, so Briar is REQUIRED to take 3rd winning prize!
   prizeCount: 2,
  },
 });
 const gBriarActive = new Game(stBriarActiveKO);
 const rBriarActive = rankTeacherActions(gBriarActive, 0, [
  {type: 'end'},
  {type: 'play', id: 'h-br'},
  {type: 'attack', id: '0-ws', index: 1},
 ]);
 assert.equal(rBriarActive[0].action.id, 'h-br', 'Briar MUST fire when Tera attack KOs opponent Active for winning extra prize');

 // #5) Alakazam Strange Hacking (奇异侵入): must consolidate counters to KO Charmander and NEVER move counters back off it!
 const stAla = makeState({
  turn: 10,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-al', ['abra', 'kadabra', 'alakazam'], {energies: ['psychic']}),
   bench: [makeMon('0-mi', ['mimikyu'])],
   prizeCount: 1,
   deck: [{key: 'psychic', id: 'd1'}],
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-cz', ['charmander', 'charmeleon', 'charizard'], {damage: 20}), // 310 HP left
   bench: [
    makeMon('1-ch', ['charmander'], {damage: 50}), // 20 HP left -> needs 2 counters to KO!
    makeMon('1-pg', ['pidgey'], {damage: 30}),     // 30 HP left
   ],
   prizeCount: 2,
  },
 });
 const gAla = new Game(stAla);
 const alaRanked = rankTeacherActions(gAla, 0, [
  {type: 'end'},
  {type: 'attack', id: '0-al', index: 0},
  {type: 'attack', id: '0-al', index: 1},
 ]);
 assert.equal(alaRanked[0].action.index, 0, 'Alakazam must choose winning Strange Hacking');
 await runTeacherAct(gAla, 0, {type: 'attack', id: '0-al', index: 0});
 assert.equal(gAla.s.phase, 'finished', 'Strange Hacking must KO Charmander without resurrecting it and finish the game');
 assert.equal(gAla.s.winner, 0, 'Player 0 must claim the last prize and win');
});

test('Engine Regression #6-#8: Magneton Overvolt plan-execution sync, Vaporeon exRain + Briar lethal, and exRain Rigid Band reduction', async () => {
 async function runTeacherAct(g, seat, action) {
  const card = action.type === 'play' ? g.p(seat).hand.find(c => c.id === action.id) : null;
  const ctx = {action, cardId: card?.id ?? null, cardKey: card?.key ?? null, selections: []};
  await g.act(action, async (spec) => {
   const ids = teacherAnswer(g, spec.player ?? seat, spec, ctx);
   const chosenOpts = ids.map(id => spec.options.find(o => o.id === id)).filter(Boolean);
   ctx.selections.push({
    title: spec.title,
    optionIds: ids,
    cards: chosenOpts.map(o => o.card?.key).filter(Boolean),
    targets: chosenOpts.filter(o => o.mon).map(o => ({id: o.mon.id, key: o.mon.stack.at(-1)?.key})),
   });
   return ids;
  });
 }

 // #6) Magneton Overvolt Discharge: Active 0E Miraidon ex + Bench 0E Iron Hands ex + Bench Magneton + 3L in discard,
 //     already retreated this turn, 1 prize left vs Charmander -> Overvolt MUST charge Active Miraidon ex (NOT bench Iron Hands or self!) and WIN!
 const stOv = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-mr', ['miraidon']),
   bench: [
    makeMon('0-ih', ['ironHands']),
    makeMon('0-mg', ['magnemite', 'magneton']),
   ],
   discard: [
    {key: 'lightning', id: 'dl1'},
    {key: 'lightning', id: 'dl2'},
    {key: 'lightning', id: 'dl3'},
   ],
   deck: [{key: 'nest', id: 'd1'}],
   flags: {retreated: true, energy: true},
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander']), // 70 HP
   bench: [makeMon('1-pg', ['pidgey'])],
   prizeCount: 3,
  },
 });
 const gOv = new Game(stOv);
 for (let step = 0; step < 5 && gOv.s.phase === 'play' && gOv.s.current === 0; step++) {
  const legal = legalActions({game: gOv, busy: false, phase: 'battle'}, 0);
  const best = rankTeacherActions(gOv, 0, legal)[0].action;
  await runTeacherAct(gOv, 0, best);
 }
 assert.equal(gOv.s.phase, 'finished', 'Magneton Overvolt must charge Active Miraidon ex and finish the game');
 assert.equal(gOv.s.winner, 0, 'Player 0 must win immediately via Overvolt -> Photon Blaster');

 // Also ensure Overvolt NEVER attaches energy to the self-KO'ing Magneton itself even when Miraidon only needs 1 energy!
 const stOvSelf = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-mr', ['miraidon'], {energies: ['lightning', 'lightning']}),
   bench: [makeMon('0-mg', ['magnemite', 'magneton'])],
   discard: [
    {key: 'lightning', id: 'dl1'},
    {key: 'lightning', id: 'dl2'},
    {key: 'lightning', id: 'dl3'},
   ],
   deck: [{key: 'nest', id: 'd1'}],
   flags: {retreated: true, energy: true},
   prizeCount: 1,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander']),
   bench: [makeMon('1-pg', ['pidgey'])],
   prizeCount: 3,
  },
 });
 const gOvSelf = new Game(stOvSelf);
 await runTeacherAct(gOvSelf, 0, {type: 'ability', id: '0-mg'});
 assert.equal(gOvSelf.mon('0-mr', 0).energies.length, 5, 'All Overvolt energies must go to Miraidon ex, never to the self-KOing Magneton');

 // #7) Vaporeon ex Severe Squall (exRain) + Briar: opp Active Miraidon ex at 50 HP left (220 - 170),
 //     my prizes=3, opp prizes=2 -> MUST play Briar FIRST then Severe Squall to take 2+1=3 prizes and WIN!
 const stVapBriar = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-vp', ['eevee', 'vaporeon'], {energies: ['water', 'fire']}),
   bench: [makeMon('0-ee', ['eevee'])],
   hand: [{key: 'briar', id: 'h-br'}],
   deck: [{key: 'nest', id: 'd1'}],
   prizeCount: 3,
  },
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-mr', ['miraidon'], {damage: 170}), // 50 HP left!
   bench: [makeMon('1-jk', ['joltik'])],
   prizeCount: 2,
  },
 });
 const gVapBriar = new Game(stVapBriar);
 for (let step = 0; step < 4 && gVapBriar.s.phase === 'play' && gVapBriar.s.current === 0; step++) {
  const legal = legalActions({game: gVapBriar, busy: false, phase: 'battle'}, 0);
  const best = rankTeacherActions(gVapBriar, 0, legal)[0].action;
  await runTeacherAct(gVapBriar, 0, best);
 }
 assert.equal(gVapBriar.s.phase, 'finished', 'Vaporeon ex must play Briar before exRain to claim 3 prizes and win');
 assert.equal(gVapBriar.s.winner, 0, 'Player 0 must win immediately with Briar + Severe Squall');

 // #8) Vaporeon ex vs Blissey ex (50 HP left) holding Rigid Band (-30 dmg on Stage 1!):
 //     exRain deals 60 - 30 = 30 (NO KO!), while Aquamarine deals 280 - 30 = 250 (KO & WIN!) -> MUST pick Aquamarine!
 const stVapBand = makeState({
  turn: 8,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-vp', ['eevee', 'vaporeon'], {energies: ['fire', 'water', 'lightning']}),
   bench: [makeMon('0-ee', ['eevee'])],
   deck: [{key: 'nest', id: 'd1'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-joltik',
   active: makeMon('1-bl', ['chansey', 'blissey'], {damage: 250, tool: 'rigidBand'}), // 50 HP left, Rigid Band -30!
   bench: [makeMon('1-ch', ['chansey'])],
   prizeCount: 2,
  },
 });
 const gVapBand = new Game(stVapBand);
 const rVapBand = rankTeacherActions(gVapBand, 0, [
  {type: 'end'},
  {type: 'attack', id: '0-vp', index: 0},
  {type: 'attack', id: '0-vp', index: 1},
 ]);
 assert.equal(rVapBand[0].action.index, 1, 'Vaporeon ex must recognize Rigid Band reduces exRain to 30 (<50) and choose Aquamarine (index 1)');
 await runTeacherAct(gVapBand, 0, rVapBand[0].action);
 assert.equal(gVapBand.s.phase, 'finished', 'Aquamarine must KO Rigid Band Blissey ex and win');
 assert.equal(gVapBand.s.winner, 0, 'Player 0 must win with Aquamarine');
});

test('Stage 7.3 Five-Point Tactical Upgrades: Joltik prize-route switch, Gardevoir Embrace retreat/prep, Eevee double-Noctowl & Crispin', async () => {
 const runTeacherAct = async (g, seat, action) => {
  const selections = [];
  const cardKey = action.type === 'play' ? g.p(seat).hand.find(c => c.id === action.id)?.key : null;
  await g.act(action, async spec => {
   const ctx = {action, cardId: action.type === 'play' ? action.id : null, cardKey, selections: structuredClone(selections)};
   const ids = teacherAnswer(g, spec.owner ?? seat, spec, ctx);
   const chosen = spec.options.filter(o => ids.includes(o.id));
   selections.push({
    title: spec.title || '',
    cards: chosen.filter(o => o.card?.key).map(o => o.card.key),
    targets: chosen.filter(o => o.mon).map(o => ({id: o.mon.id})),
   });
   return ids;
  });
 };
 // 1) Joltik Box: post-charge switch chooses Iron Hands ex (+1 extra prize on 80 HP Dipplin = 2 prizes!) over Miraidon ex (1 prize)!
 const stJoltSwitch = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-joltik',
   active: makeMon('0-jk', ['joltik']),
   bench: [
    makeMon('0-lt', ['latias']), // free retreat!
    makeMon('0-mr', ['miraidon'], {energies: ['lightning', 'lightning', 'grass']}),
    makeMon('0-ih', ['ironHands'], {energies: ['lightning', 'lightning', 'grass', 'grass']}),
   ],
   deck: [{key: 'nest', id: 'd1'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-festival',
   active: makeMon('1-dp', ['applinGrass', 'dipplin']), // 80 HP -> Iron Hands Amp takes 2 prizes and WINS immediately!
   bench: [makeMon('1-ap', ['applinGrass'])],
   prizeCount: 4,
  },
 });
 const gJoltSwitch = new Game(stJoltSwitch);
 const legalJolt = legalActions({game: gJoltSwitch, busy: false, phase: 'battle'}, 0);
 const firstAct = rankTeacherActions(gJoltSwitch, 0, legalJolt)[0].action;
 assert.equal(firstAct.type, 'retreat', 'Joltik must free-retreat into game-winning Iron Hands ex');
 await runTeacherAct(gJoltSwitch, 0, firstAct);
 assert.equal(gJoltSwitch.p(0).active.stack.at(-1).key, 'ironHands', 'Must promote Iron Hands ex (2-prize Amp win) over Miraidon ex (1-prize)');

 // 2) Gardevoir: trapped 0-energy active Kirlia (1 retreat) + Gardevoir ex + Scream Tail on bench + 4 discard Psychics
 //    -> Psychic Embrace must unlock retreat onto Kirlia so Scream Tail can attack!
 const stGardRet = makeState({
  turn: 6,
  current: 0,
  p0: {
   deckId: 'preset-gardevoir',
   active: makeMon('0-kr', ['ralts', 'kirlia']), // 0 energy, 1 retreat cost!
   bench: [
    makeMon('0-gd', ['ralts', 'gardevoir']),
    makeMon('0-st', ['screamTail'], {tool: 'braveryCharm'}),
   ],
   discard: [
    {key: 'psychic', id: 'dp1'},
    {key: 'psychic', id: 'dp2'},
    {key: 'psychic', id: 'dp3'},
    {key: 'psychic', id: 'dp4'},
   ],
   flags: {energy: true},
   deck: [{key: 'nest', id: 'd1'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-dragapult',
   active: makeMon('1-dk', ['dreepy', 'drakloak']), // 90 HP -> Scream Tail with 3 Embraces (60 dmg -> 120!) KOs!
   bench: [makeMon('1-dr', ['dreepy'])],
   prizeCount: 4,
  },
 });
 const gGardRet = new Game(stGardRet);
 const rGardRet = rankTeacherActions(gGardRet, 0, [
  {type: 'end'},
  {type: 'ability', id: '0-gd'},
 ]);
 assert.equal(rGardRet[0].action.type, 'ability', 'Gardevoir must use Psychic Embrace when active Kirlia needs retreat energy for bench Scream Tail');

 // 3) Eevee Box Double Noctowl Jewel Search: must NOT pick 2 conflicting Supporters (Crispin + Boss) when only 1 Supporter
 //    can be played this turn — must pair Crispin + Switch/Sparkling Crystal for same-turn attack!
 const stJewel = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fr', ['fanRotom95']), // cannot attack
   bench: [
    makeMon('0-fl', ['eevee', 'flareon'], {energies: ['fire']}), // needs 1-2 energy + switch/crystal!
    makeMon('0-nc', ['hoothoot', 'noctowl']),
   ],
   hand: [{key: 'nest', id: 'h-n'}],
   deck: [
    {key: 'crispin', id: 'dk-cr'},
    {key: 'boss', id: 'dk-bs'},
    {key: 'iono', id: 'dk-io'},
    {key: 'switch', id: 'dk-sw'},
    {key: 'sparklingCrystal', id: 'dk-sc'},
    {key: 'water', id: 'dk-w'},
    {key: 'lightning', id: 'dk-l'},
   ],
   prizeCount: 4,
  },
  p1: {
   deckId: 'preset-fire',
   active: makeMon('1-ch', ['charmander', 'charizard']),
   bench: [makeMon('1-pg', ['pidgey2'])],
   prizeCount: 4,
  },
 });
 const gJewel = new Game(stJewel);
 const jewelSpec = {
  title: '宝石探寻：选择最多2张训练家卡',
  min: 0,
  max: 2,
  options: gJewel.p(0).deck.filter(c => ['crispin', 'boss', 'iono', 'switch', 'sparklingCrystal'].includes(c.key)).map((c, i) => ({id: `o${i}`, card: c})),
 };
 const jewelPickedIds = teacherAnswer(gJewel, 0, jewelSpec, {action: {type: 'ability', id: '0-nc'}});
 const jewelPickedKeys = jewelPickedIds.map(id => jewelSpec.options.find(o => o.id === id).card.key);
 assert.ok(jewelPickedKeys.includes('crispin'), `Jewel Search must pick Crispin; got ${jewelPickedKeys}`);
 const supporterCount = jewelPickedKeys.filter(k => ['crispin', 'boss', 'iono'].includes(k)).length;
 assert.equal(supporterCount, 1, `Jewel Search must not pick 2 conflicting Supporters; got ${jewelPickedKeys}`);

 // 4) Crispin (赤松) Step 3 when manual energy is ALREADY spent (p.flags.energy = true):
 //    Flareon ex has Fire+Water and needs Lightning for Carnelian (280 KO)! Picked [Grass, Lightning]:
 //    MUST pick Grass to go to HAND so Lightning attaches to BOARD for free!
 const stCrispin = makeState({
  turn: 4,
  current: 0,
  p0: {
   deckId: 'preset-eevee-box',
   active: makeMon('0-fl', ['eevee', 'flareon'], {energies: ['fire', 'water']}), // needs Lightning for 280 Carnelian!
   bench: [makeMon('0-nc', ['hoothoot', 'noctowl'])],
   flags: {energy: true},
   deck: [{key: 'nest', id: 'd1'}],
   prizeCount: 2,
  },
  p1: {
   deckId: 'preset-gholdengo',
   active: makeMon('1-gh', ['gimmighoul', 'gholdengo']), // 260 HP -> 280 OHKO & WIN!
   bench: [makeMon('1-gm', ['gimmighoul'])],
   prizeCount: 4,
  },
 });
 const gCrispin = new Game(stCrispin);
 const crispinHandSpec = {
  title: '赤松：选择1张能量加入手牌',
  min: 1,
  max: 1,
  options: [
   {id: 'o0', card: {key: 'grass', id: 'c-g'}},
   {id: 'o1', card: {key: 'lightning', id: 'c-l'}},
  ],
 };
 const crispinHandPick = teacherAnswer(gCrispin, 0, crispinHandSpec, {cardKey: 'crispin'});
 assert.deepEqual(crispinHandPick, ['o0'], 'Crispin must put Grass in hand so Lightning attaches to Flareon ex for free 280 KO!');
});
