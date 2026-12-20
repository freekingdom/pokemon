import test from 'node:test';
import assert from 'node:assert/strict';
import {DECKS} from '../dist/data.js';
import {Game} from '../dist/engine.js';
import {PPOClient, DEFAULT_PPO_CHECKPOINT} from '../server/ai-ppo.mjs';
import {
  sanitizeStateForSearch,
  isDeterministicAction,
  searchWithinTurn,
  searchPromotionChoice,
  assessPublicOpponentThreat,
  stateSignature,
} from '../training/search.mjs';

function makeMon(id, keys, {damage = 0, energies = [], tool = null, born = 1, evolved = -1, used = -1} = {}) {
  const arr = Array.isArray(keys) ? keys : [keys];
  return {
    id,
    stack: arr.map((key, i) => ({id: i === 0 ? id : `${id}-evo${i}`, key})),
    energies: energies.map((key, i) => ({id: `${id}-e${i}`, key})),
    tool: tool ? {id: `${id}-tool`, key: tool} : null,
    damage,
    born,
    evolved,
    used,
    status: null,
  };
}

function makeJoltikT8State() {
  const deckFest = DECKS.find(d => d.id === 'preset-festival');
  const deckJoltik = DECKS.find(d => d.id === 'preset-joltik');
  return {
    version: 1,
    phase: 'play',
    turn: 8,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: {card: {id: '0-grounds', key: 'grounds'}, owner: 0, usedTurn: -1},
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '祭典乐舞',
        deckList: structuredClone(deckFest.list),
        deckId: deckFest.id,
        deck: [{id: '0-secret-deck', key: 'boss'}, ...Array.from({length: 20}, (_, i) => ({id: `0-dk-${i}`, key: 'grass'}))],
        hand: [{id: '0-secret-hand', key: 'kieran'}, {id: '0-secret-hand2', key: 'lillie'}],
        discard: [{id: '0-d1', key: 'dipplin'}],
        prizes: [{id: '0-secret-prize', key: 'boss'}],
        active: makeMon('0-dip1', ['applinGrass', 'dipplin'], {energies: ['grass'], tool: 'maxbelt', born: 5, evolved: 7}),
        bench: [
          makeMon('0-thw1', ['grookey', 'thwackey'], {born: 1, evolved: 3}),
          makeMon('0-thw2', ['grookey', 'thwackey'], {born: 3, evolved: 7}),
          makeMon('0-app2', ['applinGrass'], {born: 7}),
          makeMon('0-dip2', ['applinGrass', 'dipplin'], {born: 3, evolved: 5}),
        ],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 电电虫',
        deckList: structuredClone(deckJoltik.list),
        deckId: deckJoltik.id,
        deck: [{id: '1-secret-deck', key: 'ironLeaves'}, ...Array.from({length: 20}, (_, i) => ({id: `1-dk-${i}`, key: 'lightning'}))],
        hand: [
          {id: '1-bloodmoon', key: 'bloodmoon'},
          {id: '1-mew', key: 'mew'},
          {id: '1-nest', key: 'nest'},
          {id: '1-fb', key: 'futureBooster'},
        ],
        discard: [{id: '1-dis1', key: 'pikachu'}],
        prizes: Array.from({length: 4}, (_, i) => ({id: `1-secret-prize-${i}`, key: 'boss'})),
        active: makeMon('1-pika2', ['pikachu'], {energies: ['grass'], born: 6}),
        bench: [
          makeMon('1-latias', ['latias'], {born: 2}),
          makeMon('1-miraidon', ['miraidon'], {born: 2, used: 8}),
          makeMon('1-hands1', ['ironHands'], {born: 4}),
          makeMon('1-hands2', ['ironHands'], {born: 4}),
        ],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: true,
        lastDamageKO: true,
      },
    ],
  };
}

function makeSelfDestructT11State() {
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  return {
    version: 1,
    phase: 'play',
    turn: 11,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: {card: {id: '0-lev', key: 'levincia'}, owner: 0, usedTurn: -1},
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 5}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-gho-act', ['gimmighoul', 'gholdengo'], {energies: ['metal'], born: 2, evolved: 4}),
        bench: [
          makeMon('0-meow', ['galarMeowth'], {born: 2}),
          makeMon('0-gho2', ['gimmighoul', 'gholdengo'], {born: 2, evolved: 6}),
          makeMon('0-gho3', ['gimmighoul', 'gholdengo'], {born: -1, evolved: 4}),
          makeMon('0-togepi', ['togepi'], {born: 6}),
          makeMon('0-gene', ['genesect'], {tool: 'balloon', born: 2}),
        ],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [
          {id: '1-t11-dreepy', key: 'dreepyM2b'},
          {id: '1-t11-dragapult', key: 'dragapult'},
          {id: '1-t11-psychic', key: 'psychic'},
        ],
        discard: [{id: '1-dis1', key: 'duskull'}],
        prizes: Array.from({length: 6}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'luminous'], born: 1, evolved: 7}),
        bench: [
          makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: -1, evolved: 11}),
          makeMon('1-munki', ['munkidoriM2b'], {born: -1}),
          makeMon('1-budew', ['budew'], {born: -1}),
          makeMon('1-drak', ['dreepyM2b', 'drakloakM2b'], {born: 9, evolved: 11, used: 11}),
          makeMon('1-latias', ['latias'], {born: 11}),
        ],
        turns: 6,
        mulligans: 0,
        flags: {energy: true},
        lastKO: true,
        lastDamageKO: true,
      },
    ],
  };
}

function makeSelfDestructT13RetreatState() {
  const s = makeSelfDestructT11State();
  s.turn = 13;
  s.players[0].prizes = [{id: '0-pr-last', key: 'metal'}];
  s.players[0].bench = s.players[0].bench.filter(m => m.id !== '0-togepi');
  s.players[1].prizes = s.players[1].prizes.slice(0, 5);
  s.players[1].turns = 7;
  s.players[1].active = makeMon('1-drag-t13', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['psychic'], born: 9, evolved: 13});
  s.players[1].bench = [
    makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: -1, evolved: 11}),
    makeMon('1-munki', ['munkidoriM2b'], {born: -1}),
    makeMon('1-budew', ['budew'], {born: -1}),
    makeMon('1-latias', ['latias'], {born: 11}),
    makeMon('1-dreepy-t13', ['dreepyM2b'], {born: 13}),
  ];
  s.players[1].hand = [
    {id: '1-t13-dead1', key: 'dusknoir'},
    {id: '1-t13-dead2', key: 'dragapult'},
  ];
  s.players[1].flags = {energy: true};
  return s;
}

function makeEarlyStochasticState() {
  const deckFest = DECKS.find(d => d.id === 'preset-festival');
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  return {
    version: 1,
    phase: 'play',
    turn: 2,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '祭典乐舞',
        deckList: structuredClone(deckFest.list),
        deckId: deckFest.id,
        deck: Array.from({length: 45}, (_, i) => ({id: `0-dk-${i}`, key: 'grass'})),
        hand: Array.from({length: 5}, (_, i) => ({id: `0-hd-${i}`, key: 'grass'})),
        discard: [],
        prizes: Array.from({length: 6}, (_, i) => ({id: `0-pr-${i}`, key: 'grass'})),
        active: makeMon('0-grookey', ['grookey'], {born: -1}),
        bench: [makeMon('0-app', ['applinGrass'], {born: 1})],
        turns: 1,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 45}, (_, i) => ({id: `1-dk-${i}`, key: 'metal'})),
        hand: [
          {id: '1-lillie', key: 'lillie'},
          {id: '1-gho-evo', key: 'gholdengo'},
          {id: '1-sup-ret', key: 'superretrieval'},
        ],
        discard: [],
        prizes: Array.from({length: 6}, (_, i) => ({id: `1-pr-${i}`, key: 'metal'})),
        active: makeMon('1-gimmi', ['gimmighoul'], {born: -1}),
        bench: [],
        turns: 1,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };
}

test('sanitizeStateForSearch strips all hidden opponent hand, deck and prize card keys', () => {
  const raw = makeJoltikT8State();
  const sanitized = sanitizeStateForSearch(raw, 1);

  assert.equal(sanitized.players[0].deckList, undefined);
  assert.equal(sanitized.players[0].deckId, undefined);
  assert.ok(sanitized.players[0].hand.every(c => c.hidden === true && c.id.startsWith('__h_')));
  assert.ok(sanitized.players[0].deck.every(c => c.hidden === true && c.id.startsWith('__h_')));
  assert.ok(sanitized.players[1].deck.every(c => c.hidden === true && c.id.startsWith('__h_')));
  assert.ok(sanitized.players[0].prizes.every(c => c.hidden === true && c.id.startsWith('__h_')));
  assert.ok(sanitized.players[1].prizes.every(c => c.hidden === true && c.id.startsWith('__h_')));
  // Ensure no real hidden IDs survived.
  const serialized = JSON.stringify(sanitized);
  assert.ok(!serialized.includes('secret'));
  // Own hand stays intact.
  assert.deepEqual(sanitized.players[1].hand.map(c => c.key), ['bloodmoon', 'mew', 'nest', 'futureBooster']);
});

test('isDeterministicAction accurately separates deterministic and stochastic actions', () => {
  const g = new Game(makeJoltikT8State());
  assert.equal(isDeterministicAction(g, 1, {type: 'end'}), true);
  assert.equal(isDeterministicAction(g, 1, {type: 'retreat'}), true);
  assert.equal(isDeterministicAction(g, 1, {type: 'play', id: '1-bloodmoon'}), true);
  assert.equal(isDeterministicAction(g, 1, {type: 'play', id: '1-fb'}), true);
  assert.equal(isDeterministicAction(g, 1, {type: 'play', id: '1-nest'}), false);

  const g2 = new Game(makeSelfDestructT11State());
  assert.equal(isDeterministicAction(g2, 1, {type: 'ability', id: '1-dusknoir'}), true);
  assert.equal(isDeterministicAction(g2, 1, {type: 'attack', id: '1-drag', index: 1}), true);
});

test('live u240 searchWithinTurn verifies T8 Joltik, T11/T13 SelfDestruct, stochastic safety, and room immutability', async () => {
  const client = new PPOClient({checkpoint: 'models/ppo-stage5-v8-u240-best.pt', deterministic: true});
  try {
    await client.ensureReady();
    await client.openRoom('search-readonly-check');
    const beforeRoom = await client.inspectRoom('search-readonly-check');

    // 1. 电电虫 T8: overrides play:nest (100%) -> play:bloodmoon (0-energy 血月 KO)
    const t8 = await searchWithinTurn(makeJoltikT8State(), 1, client, {roomId: 'search-readonly-check'});
    assert.equal(t8.policyTopLabel, 'play:nest');
    assert.equal(t8.overridden, true);
    assert.equal(t8.chosenLabel, 'play:bloodmoon');
    assert.ok(t8.plannedSequence.some(s => s.includes('attack:血月')));
    assert.ok(t8.topLines[0].prizesTaken >= 1);

    // 2. 自爆多龙 T11: finds cursedBlast(赛富豪ex) -> 幻影潜袭 (+3/-1 prizes) beating direct 幻影潜袭 (+1/-0)
    const t11 = await searchWithinTurn(makeSelfDestructT11State(), 1, client);
    assert.equal(t11.chosenLabel, 'ability:dusknoir(cursedBlast)');
    assert.deepEqual(t11.plannedChoiceLabels, ['赛富豪ex']);
    assert.equal(t11.topLines[0].prizesTaken, 3);
    assert.equal(t11.topLines[0].prizesGiven, 1);
    const directLine = t11.topLines.find(l => l.rootLabel === 'attack:幻影潜袭');
    assert.ok(directLine && t11.topLines[0].vOwn > directLine.vOwn + 0.15);

    // 3. 自爆多龙 T13: overrides wasteful retreat discarding psychic energy -> 喷射头击, avoids suicide cursedBlast
    const t13 = await searchWithinTurn(makeSelfDestructT13RetreatState(), 1, client);
    assert.equal(t13.policyTopLabel, 'retreat');
    assert.equal(t13.overridden, true);
    assert.equal(t13.chosenLabel, 'attack:喷射头击');
    const suicideLine = t13.topLines.find(l => l.rootLabel.includes('cursedBlast'));
    assert.ok(suicideLine && suicideLine.terminal === -1);

    // 4. Stochastic safety: early turn play:lillie is NOT falsely overridden by end
    const early = await searchWithinTurn(makeEarlyStochasticState(), 1, client);
    assert.equal(early.policyTopLabel, 'play:lillie');
    assert.equal(early.overridden, false);
    assert.equal(early.chosenLabel, 'play:lillie');

    // 5. Read-only room state invariant: search never mutates room history
    const afterRoom = await client.inspectRoom('search-readonly-check');
    assert.deepEqual(afterRoom, beforeRoom);
  } finally {
    client.close();
  }
});

function makeStubPpoClient({preferActionMatcher, value = 0.0} = {}) {
  return {
    async scoreBatch(packets) {
      return {
        results: packets.map(pkt => {
          const d = pkt.decision;
          if (!d) return {value, selection: null, candidates: []};
          if (d.kind === 'action') {
            let bestIdx = 0;
            if (preferActionMatcher) {
              const found = d.candidates.findIndex(c => preferActionMatcher(c.action));
              if (found >= 0) bestIdx = found;
            }
            const candidates = d.candidates.map((c, i) => ({
              kind: 'action',
              id: c.id,
              action: c.action,
              index: i,
              probability: i === bestIdx ? 0.95 : 0.05 / Math.max(1, d.candidates.length - 1),
            }));
            return {
              value,
              chosenIndex: bestIdx,
              chosenProbability: candidates[bestIdx].probability,
              entropy: 0.1,
              selection: {decisionId: d.id, actionId: d.candidates[bestIdx].id},
              candidates,
            };
          }
          // Choice prompt: pick first option deterministically.
          const opts = d.choice.options || [];
          const count = Math.max(d.choice.min, Math.min(1, opts.length));
          const ids = opts.slice(0, count).map(o => o.id);
          return {
            value,
            chosenIndex: 0,
            chosenProbability: 1.0,
            entropy: 0.0,
            selection: {decisionId: d.id, operation: 'select', ids},
            candidates: opts.map((o, i) => ({
              kind: 'option',
              id: o.id,
              label: o.label || '',
              index: i,
              probability: i === 0 ? 0.9 : 0.1 / Math.max(1, opts.length - 1),
            })),
          };
        }),
        elapsedMs: 0.1,
      };
    },
    async valueBatch(packets) {
      return {values: packets.map(() => value), elapsedMs: 0.1};
    },
  };
}

function makeOppPromotionForcedWinState({gholdengoDamage = 0} = {}) {
  // Opponent active: 50HP togepi (KO'd by cursedBlast -> 1 prize, leaving ownPrizes = 2).
  // Opponent bench: damaged 200HP-left genesect ex (2 prizes, KO'd by phantomDive 200 -> win!)
  //                 AND gholdengo ex (260HP - gholdengoDamage, 2 prizes).
  // When gholdengoDamage === 0, opponent can promote full-HP gholdengo and SURVIVE phantomDive (200 < 260)!
  // When gholdengoDamage === 80, opponent loses to phantomDive (200 >= 180) regardless of promotion!
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  return {
    version: 1,
    phase: 'play',
    turn: 9,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-togepi', ['togepi'], {born: 2}),
        bench: [
          // Give genesect metal energy so fallbackAnswer promotes genesect (higher attack threat)!
          makeMon('0-gene', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gho', ['gimmighoul', 'gholdengo'], {damage: gholdengoDamage, energies: [], born: 2, evolved: 4}),
        ],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-lillie', key: 'lillie'}],
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        bench: [
          makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
          makeMon('1-dreepy', ['dreepyM2b'], {born: 3}),
        ],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };
}

test('cooperative win depending on opponent promotion is NOT marked deterministic_forced_win, while unconditional win IS', async () => {
  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'play' && a.id === '1-lillie',
    value: 0.1,
  });

  // Case A: Opponent can promote full-HP Gholdengo (260HP) and survive Phantom Dive (200 dmg).
  // Even though fallbackAnswer promotes Genesect ex (giving a cooperative win), search MUST NOT
  // falsely claim deterministic_forced_win or override Lillie!
  const coopState = makeOppPromotionForcedWinState({gholdengoDamage: 0});
  const resCoop = await searchWithinTurn(coopState, 1, stub);
  assert.equal(resCoop.policyTopLabel, 'play:lillie');
  assert.notEqual(resCoop.reason, 'deterministic_forced_win');
  assert.equal(resCoop.overridden, false);
  assert.equal(resCoop.chosenLabel, 'play:lillie');

  // Case B: Opponent Gholdengo has 80 damage (180HP left), so BOTH promotions (Genesect 200HP & Gholdengo 180HP)
  // are KO'd by Phantom Dive -> unconditional forced win across ALL opponent choices!
  const trueWinState = makeOppPromotionForcedWinState({gholdengoDamage: 80});
  const resWin = await searchWithinTurn(trueWinState, 1, stub);
  assert.equal(resWin.policyTopLabel, 'play:lillie');
  assert.equal(resWin.overridden, true);
  assert.equal(resWin.reason, 'deterministic_forced_win');
  assert.equal(resWin.chosenLabel, 'ability:dusknoir(cursedBlast)');
});

test('maxSimulations budget is strictly enforced including inside multi-target choice branching', async () => {
  const stub = makeStubPpoClient({value: 0.0});
  const state = makeSelfDestructT11State();

  const res1 = await searchWithinTurn(state, 1, stub, {maxSimulations: 1});
  assert.ok(res1.stats.simulations <= 1, `Expected simulations <= 1, got ${res1.stats.simulations}`);

  const res3 = await searchWithinTurn(state, 1, stub, {maxSimulations: 3});
  assert.ok(res3.stats.simulations <= 3, `Expected simulations <= 3, got ${res3.stats.simulations}`);
});

test('Area Zero 8-bench sequential opponent choices (discard 3 then promote) cannot falsely trigger deterministic_forced_win', async () => {
  // Stadium: Area Zero. Opponent active is their sole Tera Pokemon (Pikachu ex, 80 dmg => 120HP left, 2 prizes).
  // Opponent bench has 8 Pokemon: 4 damaged Genesect ex (200HP left, energy-loaded so fallback promotes one)
  // + 4 full-HP Gholdengo ex (260HP, survives 200dmg Phantom Dive!).
  // After Cursed Blast KOs Pikachu ex (+2 prizes, ownPrizes 4->2), opponent must:
  //   1) discard 3 of 8 bench Pokemon (56 combinations), then
  //   2) promote 1 of remaining 5 (280 total combinations).
  // Search MUST mark verification non-exhaustive / non-forced and keep play:lillie.
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const state = {
    version: 1,
    phase: 'play',
    turn: 9,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: {card: {id: '0-az', key: 'areaZero'}, owner: 0, usedTurn: -1},
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-pika-tera', ['pikachu'], {damage: 80, born: 2}),
        bench: [
          makeMon('0-gene-1', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gene-2', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gene-3', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gene-4', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gho-1', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-2', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-3', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-4', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
        ],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-lillie', key: 'lillie'}],
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        bench: [
          makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
          makeMon('1-dreepy', ['dreepyM2b'], {born: 3}),
        ],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'play' && a.id === '1-lillie',
    value: 0.1,
  });
  const res = await searchWithinTurn(state, 1, stub);
  assert.equal(res.policyTopLabel, 'play:lillie');
  assert.notEqual(res.reason, 'deterministic_forced_win');
  assert.equal(res.overridden, false);
  assert.equal(res.chosenLabel, 'play:lillie');
});

test('opponent Togekiss Wonder Kiss coin flip on active Dusknoir self-KO cancels deterministic_forced_win', async () => {
  // Both players have 2 prizes left. Our active is Dusknoir, bench has ready Dragapult ex.
  // Opponent active is Genesect ex (200HP left, 2 prizes), bench has Togekiss (Wonder Kiss:
  // on active KO, flip a coin; heads = +1 extra prize => opponent takes 2 prizes and WINS immediately!).
  // Fixed tails rng=0.99 would falsely make Cursed Blast -> promote Dragapult -> Phantom Dive look like a win;
  // coin-flip tracking + adversarial heads/tails check MUST reject deterministic_forced_win and keep Lillie.
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const state = {
    version: 1,
    phase: 'play',
    turn: 11,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 2}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-gene', ['genesect'], {damage: 20, born: 2}),
        bench: [
          makeMon('0-togekiss', ['togepi', 'togekiss'], {born: 2, evolved: 6}),
        ],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-lillie', key: 'lillie'}],
        discard: [],
        prizes: Array.from({length: 2}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
        bench: [
          makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        ],
        turns: 6,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'play' && a.id === '1-lillie',
    value: 0.1,
  });
  const res = await searchWithinTurn(state, 1, stub);
  assert.equal(res.policyTopLabel, 'play:lillie');
  assert.notEqual(res.reason, 'deterministic_forced_win');
  assert.equal(res.overridden, false);
  assert.equal(res.chosenLabel, 'play:lillie');
});

function makeComboDeckoutAreaZeroWonderKissState() {
  // Exact combined endgame:
  // - Opponent deck is EMPTY (0 cards) => simply clicking `end` is an unconditional verifiedWin by deck-out!
  // - Opponent has 2 prizes left, Area Zero active, sole Tera active (Pikachu ex 120HP left),
  //   8 bench Pokemon including Togekiss (Wonder Kiss) + damaged Genesect ex + full-HP Gholdengo ex.
  // - Our active is Dusknoir, bench has ready Dragapult ex, ownPrizes = 3, hand has Lillie.
  // Cursed Blast triggers 280 Area Zero branches + 50% Wonder Kiss instant loss, so it MUST NEVER
  // inherit `end`'s deck-out win; search MUST pick `end` as the sole verifiedWin!
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  return {
    version: 1,
    phase: 'play',
    turn: 15,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: {card: {id: '0-az', key: 'areaZero'}, owner: 0, usedTurn: -1},
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: [], // 0 cards left -> deck-out on opponent's turn start!
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 2}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-pika-tera', ['pikachu'], {damage: 80, born: 2}),
        bench: [
          makeMon('0-togekiss', ['togepi', 'togekiss'], {born: 2, evolved: 6}),
          makeMon('0-gene-1', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gene-2', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gene-3', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2}),
          makeMon('0-gho-1', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-2', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-3', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
          makeMon('0-gho-4', ['gimmighoul', 'gholdengo'], {damage: 0, born: 2, evolved: 4}),
        ],
        turns: 7,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 12}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-lillie', key: 'lillie'}],
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
        bench: [
          makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        ],
        turns: 8,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };
}

test('failed verification never inherits end deck-out win: picks direct end over risky Cursed Blast + Wonder Kiss', async () => {
  const state = makeComboDeckoutAreaZeroWonderKissState();

  // Even when Policy prefers Cursed Blast (or Lillie), direct `end` is the sole verifiedWin!
  for (const matcher of [
    a => a.type === 'play' && a.id === '1-lillie',
    a => a.type === 'ability' && a.id === '1-dusknoir',
  ]) {
    const stub = makeStubPpoClient({preferActionMatcher: matcher, value: 0.1});
    const res = await searchWithinTurn(state, 1, stub);
    assert.equal(res.chosenLabel, 'end');
    assert.equal(res.overridden, true);
    assert.equal(res.reason, 'deterministic_forced_win');
    const blastLine = res.topLines.find(l => l.rootLabel.includes('cursedBlast'));
    assert.ok(!blastLine || blastLine.winStatus !== 'verifiedWin', `cursedBlast must not be verifiedWin: ${JSON.stringify(blastLine)}`);
    const endLine = res.topLines.find(l => l.rootLabel === 'end');
    assert.equal(endLine?.winStatus, 'verifiedWin');
  }
});

test('total actual Game.act calls (search + verify + close) strictly match stats.simulations and never exceed maxSimulations', async () => {
  const origAct = Game.prototype.act;
  let actualCalls = 0;
  Game.prototype.act = function (...actArgs) {
    actualCalls++;
    return origAct.apply(this, actArgs);
  };
  try {
    const stub = makeStubPpoClient({
      preferActionMatcher: a => a.type === 'play' && a.id === '1-lillie',
      value: 0.1,
    });
    const comboState = makeComboDeckoutAreaZeroWonderKissState();
    const areaZeroOnlyState = structuredClone(comboState);
    // Non-empty opponent deck so adversarial verification actually runs on Cursed Blast!
    areaZeroOnlyState.players[0].deck = Array.from({length: 10}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'}));

    for (const [st, budget] of [
      [comboState, 64],
      [areaZeroOnlyState, 64],
      [areaZeroOnlyState, 16],
      [makeSelfDestructT11State(), 1],
    ]) {
      actualCalls = 0;
      const res = await searchWithinTurn(st, 1, stub, {maxSimulations: budget});
      const sumParts = res.stats.searchSimulations + res.stats.verifySimulations + res.stats.closeSimulations;
      assert.equal(res.stats.simulations, sumParts, 'simulations must equal sum of breakdown counters');
      assert.equal(actualCalls, res.stats.simulations, `actual Game.act calls (${actualCalls}) must match reported simulations (${res.stats.simulations})`);
      assert.ok(actualCalls <= budget, `actual Game.act calls (${actualCalls}) exceeded maxSimulations (${budget})`);
    }
  } finally {
    Game.prototype.act = origAct;
  }
});

test('unverified win line never shadows avoid_terminal_loss, and non-play phases exit safely with 0 simulations', async () => {
  // 1. Setup phase exits safely with 0 simulations.
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const setupState = new Game().newGame(0, [deckSD, deckSD]);
  const stubSetup = makeStubPpoClient({value: 0.0});
  const resSetup = await searchWithinTurn(setupState, 0, stubSetup);
  assert.equal(resSetup.overridden, false);
  assert.equal(resSetup.reason, 'non_play_or_off_turn');
  assert.equal(resSetup.stats.simulations, 0);

  // 2. Suicide avoidance when Policy prefers suicide Cursed Blast (opp has 1 prize left).
  const suicideState = makeSelfDestructT13RetreatState();
  const suicideStub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'ability' && a.id === '1-dusknoir',
    value: 0.5,
  });
  const resRescue = await searchWithinTurn(suicideState, 1, suicideStub);
  assert.equal(resRescue.overridden, true);
  assert.equal(resRescue.reason, 'avoid_terminal_loss');
  assert.notEqual(resRescue.chosenLabel, 'ability:dusknoir(cursedBlast)');

  // 3. Unverified Area Zero win leaf (assigned rootValue=+0.8) MUST NOT shadow a verified prize-gain line
  //    when another actionable root line exists.
  //    Setup: ownPrizes = 3, active Dragapult ex (ready for Phantom Dive), bench Dusknoir, hand has Boss's Orders.
  //    Opponent active is sole Tera Pikachu ex (120HP left, 2 prizes), bench has 8 Pokemon (Togekiss + 3 Genesect + 4 Gholdengo).
  //    - Cursed Blast on Tera Pikachu ex -> Area Zero 8-choose-3 (56) -> Phantom Dive KOs promoted Genesect/Togekiss => `unverified` (rootValue=+0.8)!
  //    - Policy prefers `end` (value=-0.2).
  //    - `play:boss(0-gene-1) -> attack:幻影潜袭` KOs Genesect ex (+2 prizes, leaves Pikachu ex alive so NO Area Zero!) => safe `deterministic_prize_gain` (+0.3)!
  //    Without filtering `unverified` out of actionable lines, `cursedBlast` (+0.8) would shadow `play:boss` (+0.3)!
  const areaZeroState = makeComboDeckoutAreaZeroWonderKissState();
  areaZeroState.players[0].deck = Array.from({length: 10}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'}));
  areaZeroState.players[0].prizes = Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'}));
  areaZeroState.players[1].prizes = Array.from({length: 3}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'}));
  areaZeroState.players[1].active = makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5});
  areaZeroState.players[1].bench = [
    makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
    makeMon('1-dreepy', ['dreepyM2b'], {born: 3}),
  ];
  // Remove Togekiss from bench so Boss -> Genesect KO has 0 coin flips and stays purely Area-Zero-vs-Boss test.
  areaZeroState.players[0].bench[0] = makeMon('0-gene-0', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2});
  areaZeroState.players[1].hand = [{id: '1-boss', key: 'boss'}];
  const shadowStub = {
    async scoreBatch(packets) {
      return {
        results: packets.map(pkt => {
          const d = pkt.decision;
          if (!d) return {value: 0.8, selection: null, candidates: []};
          if (d.kind === 'action') {
            const bi = Math.max(0, d.candidates.findIndex(c => c.action.type === 'end'));
            return {
              value: 0.8,
              chosenIndex: bi,
              chosenProbability: 0.9,
              entropy: 0.1,
              selection: {decisionId: d.id, actionId: d.candidates[bi].id},
              candidates: d.candidates.map((c, i) => ({
                kind: 'action', id: c.id, action: c.action, index: i,
                probability: i === bi ? 0.9 : 0.1 / Math.max(1, d.candidates.length - 1),
              })),
            };
          }
          const opts = d.choice.options || [];
          let bi = opts.findIndex(o => o.mon?.id === '0-gene-0' || o.mon?.id === '0-pika-tera');
          if (bi < 0) bi = 0;
          const count = Math.max(d.choice.min, Math.min(1, opts.length));
          const ids = count === 1 ? [opts[bi].id] : opts.slice(0, count).map(o => o.id);
          return {
            value: 0.8,
            chosenIndex: bi,
            chosenProbability: 0.9,
            entropy: 0.1,
            selection: {decisionId: d.id, operation: 'select', ids},
            candidates: opts.map((o, i) => ({kind: 'option', id: o.id, label: o.label || '', index: i, probability: i === bi ? 0.9 : 0.1 / Math.max(1, opts.length - 1)})),
          };
        }),
        elapsedMs: 0.1,
      };
    },
    async valueBatch(packets) {
      // Give +0.3 to any leaf that took prizes (boss -> phantomDive), -0.2 to `end` (0 prizes).
      return {
        values: packets.map(pkt => pkt.observation.state.players[1].prizes.length < 3 ? 0.3 : -0.2),
        elapsedMs: 0.1,
      };
    },
  };
  const resShadow = await searchWithinTurn(areaZeroState, 1, shadowStub, {maxSimulations: 96});
  const shadowBlast = resShadow.topLines.find(l => l.rootLabel.includes('cursedBlast'));
  assert.ok(shadowBlast, 'Expected cursedBlast branch to appear in topLines');
  assert.equal(shadowBlast.winStatus, 'unverified', 'Expected Area Zero cursedBlast branch to be unverified');
  assert.equal(resShadow.overridden, true);
  assert.equal(resShadow.reason, 'deterministic_prize_gain');
  assert.equal(resShadow.chosenLabel, 'play:boss');
});

test('unverified route never alters plannedChoices target when keeping PolicyTop action', async () => {
  // Area Zero 8-bench endgame (non-empty opponent deck, ownPrizes = 3):
  // Policy prefers Cursed Blast targeting full-HP Gholdengo ex (`0-gho-1`, no KO), while Cursed Blast
  // targeting Tera Pikachu ex (+2 prizes) -> Area Zero 8-choose-3 (56) -> Phantom Dive KOs promoted Genesect (+2 -> WIN!)
  // hits branch truncation => `winStatus === 'unverified'` with rootValue=+0.8 > -0.2!
  // Search MUST confirm `cursedBlast` produced `unverified`, keep `cursedBlast`, and NOT emit plannedChoices to Pikachu ex!
  const state = makeComboDeckoutAreaZeroWonderKissState();
  state.players[0].deck = Array.from({length: 10}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'}));
  state.players[0].prizes = Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'}));
  state.players[0].bench[0] = makeMon('0-gene-0', ['genesect'], {damage: 20, energies: ['metal', 'metal', 'metal'], born: 2});
  state.players[1].prizes = Array.from({length: 3}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'}));
  state.players[1].active = makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5});
  state.players[1].bench = [
    makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
    makeMon('1-dreepy', ['dreepyM2b'], {born: 3}),
  ];
  state.players[1].hand = [];

  const stub = {
    async scoreBatch(packets) {
      return {
        results: packets.map(pkt => {
          const d = pkt.decision;
          if (!d) return {value: 0.8, selection: null, candidates: []};
          if (d.kind === 'action') {
            const bi = Math.max(0, d.candidates.findIndex(c => c.action.type === 'ability' && c.action.id === '1-dusknoir'));
            return {
              value: 0.8,
              chosenIndex: bi,
              chosenProbability: 0.95,
              entropy: 0.1,
              selection: {decisionId: d.id, actionId: d.candidates[bi].id},
              candidates: d.candidates.map((c, i) => ({
                kind: 'action', id: c.id, action: c.action, index: i,
                probability: i === bi ? 0.95 : 0.05 / Math.max(1, d.candidates.length - 1),
              })),
            };
          }
          // For cursedBlast target choice, Policy prefers Gholdengo ex (`0-gho-1`)!
          const opts = d.choice.options || [];
          let bi = opts.findIndex(o => o.mon?.id === '0-gho-1');
          if (bi < 0) bi = 0;
          const count = Math.max(d.choice.min, Math.min(1, opts.length));
          const ids = count === 1 ? [opts[bi].id] : opts.slice(0, count).map(o => o.id);
          return {
            value: 0.8,
            chosenIndex: bi,
            chosenProbability: 0.9,
            entropy: 0.1,
            selection: {decisionId: d.id, operation: 'select', ids},
            candidates: opts.map((o, i) => ({
              kind: 'option', id: o.id, label: o.label || '', index: i,
              probability: i === bi ? 0.9 : 0.1 / Math.max(1, opts.length - 1),
            })),
          };
        }),
        elapsedMs: 0.1,
      };
    },
    async valueBatch(packets) {
      return {values: packets.map(() => -0.2), elapsedMs: 0.1};
    },
  };

  const res = await searchWithinTurn(state, 1, stub);
  assert.equal(res.policyTopLabel, 'ability:dusknoir(cursedBlast)');
  assert.equal(res.chosenLabel, 'ability:dusknoir(cursedBlast)');
  assert.equal(res.overridden, false);
  assert.deepEqual(res.plannedChoices, []);
  assert.deepEqual(res.plannedChoiceLabels, []);
  const blastDiag = res.topLines.find(l => l.rootLabel.includes('cursedBlast'));
  assert.ok(blastDiag, 'Expected cursedBlast branch to appear in topLines');
  assert.equal(blastDiag.winStatus, 'unverified');
  assert.ok(res.stats.verifySimulations > 0, 'Expected adversarial verifier to actually inspect cursedBlast');
});

test('closeLeafToEndTurn updates prizesTaken accurately on poison checkup KO', async () => {
  // Opponent active has 10HP left and is poisoned; we have 1 prize left and a Psychic energy in hand.
  // Both direct `end` AND `play:psychic -> auto-close end` win via poison checkup KO and MUST report prizesTaken === 1!
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const poisonedActive = makeMon('0-togepi', ['togepi'], {damage: 40, born: 2});
  poisonedActive.poisoned = true;
  const state = {
    version: 1,
    phase: 'play',
    turn: 9,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 15}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: poisonedActive,
        bench: [makeMon('0-gho', ['gimmighoul', 'gholdengo'], {born: 2, evolved: 4})],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 15}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-psy', key: 'psychic'}],
        discard: [],
        prizes: [{id: '1-pr-last', key: 'fire'}],
        active: makeMon('1-dreepy', ['dreepyM2b'], {born: 1}),
        bench: [],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'play' && a.id === '1-psy',
    value: 0.2,
  });
  // maxDepth: 1 so `play:psychic` stays unended at depth 1 and MUST be closed by `closeLeafToEndTurn`!
  const res = await searchWithinTurn(state, 1, stub, {maxDepth: 1, allowClosingAttack: false});
  const endLine = res.topLines.find(l => l.rootLabel === 'end');
  const psyLine = res.topLines.find(l => l.rootLabel === 'play:psychic');
  assert.equal(endLine?.winStatus, 'verifiedWin');
  assert.equal(endLine?.prizesTaken, 1);
  assert.equal(psyLine?.winStatus, 'verifiedWin');
  assert.equal(psyLine?.prizesTaken, 1);
});

test('opponent turn and finished game return cleanly with non_play_or_off_turn without throwing', async () => {
  const stub = makeStubPpoClient({value: 0.0});
  const playState = makeSelfDestructT11State();

  // Opponent's turn (current = 0, searching for seat = 1)
  const oppTurnState = structuredClone(playState);
  oppTurnState.current = 0;
  const resOpp = await searchWithinTurn(oppTurnState, 1, stub);
  assert.equal(resOpp.chosenAction, null);
  assert.equal(resOpp.overridden, false);
  assert.equal(resOpp.reason, 'non_play_or_off_turn');
  assert.equal(resOpp.stats.simulations, 0);
  assert.equal(resOpp.stats.batchesCalled, 0);

  // Finished game
  const finishedState = structuredClone(playState);
  finishedState.phase = 'finished';
  finishedState.winner = 0;
  const resFin = await searchWithinTurn(finishedState, 1, stub);
  assert.equal(resFin.chosenAction, null);
  assert.equal(resFin.overridden, false);
  assert.equal(resFin.reason, 'non_play_or_off_turn');
  assert.equal(resFin.stats.simulations, 0);
  assert.equal(resFin.stats.batchesCalled, 0);
});

test('ordinary prize-gain override is blocked when adversarial check finds immediate loss risk (Wonder Kiss)', async () => {
  // Own prizes = 4 (so KOing 2-prize active Genesect does NOT win -> ordinary deterministic_prize_gain).
  // Opponent prizes = 2, active Genesect (200HP left), bench Togekiss (Wonder Kiss).
  // PolicyTop = end (value = -0.2). Under tails rng=0.99, active Dusknoir Cursed Blast -> promote Dragapult ->
  // Phantom Dive looks like net +1 prize (value = +0.4). Under heads, Wonder Kiss takes 2 prizes and WE LOSE!
  // Search MUST verify risk and refuse to override `end`.
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const state = {
    version: 1,
    phase: 'play',
    turn: 11,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 16}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 2}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-gene', ['genesect'], {damage: 20, born: 2}),
        bench: [makeMon('0-togekiss', ['togepi', 'togekiss'], {born: 2, evolved: 6})],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 16}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [],
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-dusknoir', ['duskull', 'dusclops', 'dusknoir'], {born: 1, evolved: 7}),
        bench: [
          makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        ],
        turns: 6,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  const stub = {
    async scoreBatch(packets) {
      return {
        results: packets.map(pkt => {
          const d = pkt.decision;
          if (!d) return {value: 0.0, selection: null, candidates: []};
          if (d.kind === 'action') {
            const bi = Math.max(0, d.candidates.findIndex(c => c.action.type === 'end'));
            return {
              value: 0.0, chosenIndex: bi, chosenProbability: 0.9, entropy: 0.1,
              selection: {decisionId: d.id, actionId: d.candidates[bi].id},
              candidates: d.candidates.map((c, i) => ({
                kind: 'action', id: c.id, action: c.action, index: i,
                probability: i === bi ? 0.9 : 0.1 / Math.max(1, d.candidates.length - 1),
              })),
            };
          }
          const opts = d.choice.options || [];
          const count = Math.max(d.choice.min, Math.min(1, opts.length));
          return {
            value: 0.0, chosenIndex: 0, chosenProbability: 1, entropy: 0,
            selection: {decisionId: d.id, operation: 'select', ids: opts.slice(0, count).map(o => o.id)},
            candidates: opts.map((o, i) => ({kind: 'option', id: o.id, label: o.label || '', index: i, probability: i === 0 ? 0.9 : 0.1 / Math.max(1, opts.length - 1)})),
          };
        }),
        elapsedMs: 0.1,
      };
    },
    async valueBatch(packets) {
      return {
        values: packets.map(pkt => pkt.observation.state.players[1].prizes.length < 4 ? 0.4 : -0.2),
        elapsedMs: 0.1,
      };
    },
  };

  const res = await searchWithinTurn(state, 1, stub);
  const blastLine = res.topLines.find(l => l.rootLabel.includes('cursedBlast'));
  assert.ok(blastLine && blastLine.prizesTaken >= 2, 'Expected cursedBlast prize line to be expanded');
  assert.equal(res.overridden, false);
  assert.equal(res.chosenLabel, 'end');
  assert.ok(res.stats.verifySimulations > 0, 'Expected adversarial risk verification to run');
});

test('multi-stage choice prefix replay works cleanly for Glass Trumpet (multi-select bench then single-select energies)', async () => {
  const deckEevee = DECKS.find(d => d.id === 'preset-eevee-box');
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const state = {
    version: 1,
    phase: 'play',
    turn: 5,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 30}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 6}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-gho', ['gimmighoul', 'gholdengo'], {born: 1, evolved: 3}),
        bench: [],
        turns: 3,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: '伊布盒',
        deckList: structuredClone(deckEevee.list),
        deckId: deckEevee.id,
        deck: Array.from({length: 30}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [{id: '1-trumpet', key: 'glassTrumpet'}],
        discard: [
          {id: '1-dis-f', key: 'fire'},
          {id: '1-dis-w', key: 'water'},
          {id: '1-dis-l', key: 'lightning'},
        ],
        prizes: Array.from({length: 6}, (_, i) => ({id: `1-pr-${i}`, key: 'fire'})),
        active: makeMon('1-tera', ['eeveeEx'], {born: 1}), // Tera Pokemon in play
        bench: [
          makeMon('1-noct1', ['hoothoot', 'noctowl'], {born: 1, evolved: 3}),
          makeMon('1-rotom', ['fanRotom'], {born: 1}),
        ],
        turns: 3,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  // Multi-select step 1 picks BOTH colorless bench Pokemon (2 targets), step 2 branches over discard basic energies.
  const stub = {
    async scoreBatch(packets) {
      return {
        results: packets.map(pkt => {
          const d = pkt.decision;
          if (!d) return {value: 0.1, selection: null, candidates: []};
          if (d.kind === 'action') {
            const bi = Math.max(0, d.candidates.findIndex(c => c.action.type === 'play' && c.action.id === '1-trumpet'));
            return {
              value: 0.1, chosenIndex: bi, chosenProbability: 0.9, entropy: 0.1,
              selection: {decisionId: d.id, actionId: d.candidates[bi].id},
              candidates: d.candidates.map((c, i) => ({
                kind: 'action', id: c.id, action: c.action, index: i,
                probability: i === bi ? 0.9 : 0.1 / Math.max(1, d.candidates.length - 1),
              })),
            };
          }
          const opts = d.choice.options || [];
          const count = d.choice.max >= 2 ? Math.min(2, opts.length) : Math.max(d.choice.min, 1);
          return {
            value: 0.1, chosenIndex: 0, chosenProbability: 0.9, entropy: 0.1,
            selection: {decisionId: d.id, operation: 'select', ids: opts.slice(0, count).map(o => o.id)},
            candidates: opts.map((o, i) => ({
              kind: 'option', id: o.id, label: o.label || '', index: i,
              probability: i === 0 ? 0.6 : 0.4 / Math.max(1, opts.length - 1),
            })),
          };
        }),
        elapsedMs: 0.1,
      };
    },
    async valueBatch(packets) {
      return {values: packets.map(() => 0.1), elapsedMs: 0.1};
    },
  };

  const res = await searchWithinTurn(state, 1, stub, {maxDepth: 1, allowClosingAttack: false});
  assert.equal(res.stats.errors, 0, 'Multi-stage Glass Trumpet prefix replay must not error');
  const trumpetLine = res.topLines.find(l => l.rootLabel === 'play:glassTrumpet');
  assert.ok(trumpetLine, 'Expected play:glassTrumpet branch in topLines');
  assert.ok(trumpetLine.sequence[0].includes('咕咕') || trumpetLine.sequence[0].includes('猫头夜鹰') || trumpetLine.sequence[0].includes('能量'));
});

test('independent tier ordering beats extreme Critic outputs (+5.0 / -5.0)', async () => {
  // Case A: verifiedWin (`attack:喷射头击` KOing last prize) MUST beat `end` even when Critic outputs +5.0 for `end`!
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const deckSD = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const winState = {
    version: 1,
    phase: 'play',
    turn: 9,
    first: 0,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 15}, (_, i) => ({id: `0-dk-${i}`, key: 'metal'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'metal'})),
        discard: [],
        prizes: Array.from({length: 3}, (_, i) => ({id: `0-pr-${i}`, key: 'metal'})),
        active: makeMon('0-togepi', ['togepi'], {born: 2}),
        bench: [makeMon('0-gho', ['gimmighoul', 'gholdengo'], {born: 2, evolved: 4})],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 自爆多龙',
        deckList: structuredClone(deckSD.list),
        deckId: deckSD.id,
        deck: Array.from({length: 15}, (_, i) => ({id: `1-dk-${i}`, key: 'fire'})),
        hand: [],
        discard: [],
        prizes: [{id: '1-pr-last', key: 'fire'}],
        active: makeMon('1-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire'], born: 1, evolved: 5}),
        bench: [],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };
  const extremeWinStub = makeStubPpoClient({preferActionMatcher: a => a.type === 'end', value: 5.0});
  const resWin = await searchWithinTurn(winState, 1, extremeWinStub);
  assert.equal(resWin.overridden, true);
  assert.equal(resWin.reason, 'deterministic_forced_win');
  assert.equal(resWin.chosenLabel, 'attack:喷射头击');

  // Case B: safe `end` (even with extreme Critic -5.0) MUST beat confirmed suicide `cursedBlast` (terminal=-1)!
  const suicideState = makeSelfDestructT13RetreatState();
  const extremeLossStub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'ability' && a.id === '1-dusknoir',
    value: -5.0,
  });
  const resSafe = await searchWithinTurn(suicideState, 1, extremeLossStub);
  assert.equal(resSafe.overridden, true);
  assert.equal(resSafe.reason, 'avoid_terminal_loss');
  assert.notEqual(resSafe.chosenLabel, 'ability:dusknoir(cursedBlast)');
});

test('stateSignature distinguishes evolution eligibility, discard resources, and stadium usedTurn', () => {
  const base = makeSelfDestructT11State();
  const sigBase = stateSignature(base, 1);

  const diffBorn = structuredClone(base);
  diffBorn.players[1].bench[1].born = base.turn; // Cannot evolve this turn vs born < turn
  assert.notEqual(stateSignature(diffBorn, 1), sigBase);

  const diffEvolved = structuredClone(base);
  diffEvolved.players[1].bench[0].evolved = -1; // Evolved earlier vs evolved this turn
  assert.notEqual(stateSignature(diffEvolved, 1), sigBase);

  const diffDiscard = structuredClone(base);
  diffDiscard.players[1].discard.push({id: '1-dis-psy', key: 'psychic'});
  assert.notEqual(stateSignature(diffDiscard, 1), sigBase);

  const diffStadiumUsed = structuredClone(base);
  diffStadiumUsed.stadium.usedTurn = base.turn;
  assert.notEqual(stateSignature(diffStadiumUsed, 1), sigBase);
});

test('roomId and knownDeckTop are propagated read-only across all scoreBatch and valueBatch calls', async () => {
  const state = makeSelfDestructT11State();
  state.players[1].hand = [{id: '1-rod', key: 'rod'}];
  state.players[1].discard = [{id: '1-dis-fire', key: 'fire'}];

  const seenRoomIds = [];
  const seenKnownTops = [];
  const baseStub = makeStubPpoClient({value: 0.0});
  const spyClient = {
    async scoreBatch(packets, opts = {}) {
      seenRoomIds.push(['score', opts.roomId]);
      for (const p of packets) seenKnownTops.push(p.observation.knownDeckTop?.cards || []);
      return baseStub.scoreBatch(packets, opts);
    },
    async valueBatch(packets, opts = {}) {
      seenRoomIds.push(['value', opts.roomId]);
      for (const p of packets) seenKnownTops.push(p.observation.knownDeckTop?.cards || []);
      return baseStub.valueBatch(packets, opts);
    },
  };

  await searchWithinTurn(state, 1, spyClient, {
    roomId: 'room-ro-42',
    knownDeckTop: {cards: [{position: 1, key: 'boss'}]},
    maxDepth: 2,
  });

  assert.ok(seenRoomIds.length >= 2, 'Expected both scoreBatch and valueBatch calls');
  assert.ok(seenRoomIds.every(([, rid]) => rid === 'room-ro-42'), `All RPCs must pass roomId read-only: ${JSON.stringify(seenRoomIds)}`);
  // Non-shuffling root/end packets preserve knownDeckTop `boss`; shuffling `rod` clears it to [].
  assert.ok(seenKnownTops.some(cards => cards.length === 1 && cards[0].key === 'boss'), 'Expected knownDeckTop boss to propagate');
  assert.ok(seenKnownTops.some(cards => cards.length === 0), 'Expected shuffling action (rod) to clear knownDeckTop');
});

test('verifiedWin prefers shortest-depth lethal over extra preparatory plays (Froslass T15 Shadow Bullet)', async () => {
  const deckFroslass = DECKS.find(d => d.id === 'preset-froslass');
  const deckGard = DECKS.find(d => d.id === 'preset-gardevoir');
  const state = {
    version: 1,
    phase: 'play',
    turn: 15,
    first: 1,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '沙奈朵',
        deckList: structuredClone(deckGard.list),
        deckId: deckGard.id,
        deck: Array.from({length: 12}, (_, i) => ({id: `0-dk-${i}`, key: 'psychic'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'psychic'})),
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `0-pr-${i}`, key: 'psychic'})),
        active: makeMon('0-clefairy', ['lillieClefairy'], {damage: 10, born: 2}), // 190 HP -> 180 left (1-shot by Shadow Bullet 180)
        bench: [
          makeMon('0-fez', ['fezCSV8'], {damage: 180, born: 2}), // 210 HP -> 30 left (sniped by Shadow Bullet 30)
          makeMon('0-gard', ['ralts', 'kirlia', 'gardevoir'], {damage: 0, born: 1, evolved: 5}),
        ],
        turns: 7,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 雪妖女',
        deckList: structuredClone(deckFroslass.list),
        deckId: deckFroslass.id,
        deck: Array.from({length: 12}, (_, i) => ({id: `1-dk-${i}`, key: 'dark'})),
        hand: [{id: '1-dark-extra', key: 'dark'}], // Extra energy that PPO strongly prefers playing first!
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `1-pr-${i}`, key: 'dark'})),
        active: makeMon('1-grimm', ['marnieImpidimp', 'marnieMorgrem', 'marnieGrimmsnarl'], {energies: ['dark', 'dark'], born: 1, evolved: 15}),
        bench: [
          makeMon('1-fros', ['snorunt', 'froslass'], {born: 1, evolved: 3}),
        ],
        turns: 8,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  // PPO strongly prefers playing the extra Dark energy (prob=0.95) before attacking,
  // making `play:dark -> attack:暗影子弹` (depth=2) have higher prior score than `attack:暗影子弹` (depth=1).
  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'play' && a.id === '1-dark-extra',
    value: 0.4,
  });
  const res = await searchWithinTurn(state, 1, stub);
  assert.equal(res.overridden, true);
  assert.equal(res.reason, 'deterministic_forced_win');
  assert.equal(res.chosenLabel, 'attack:暗影子弹', 'Must pick 1-step lethal directly instead of extra play:dark');
  assert.deepEqual(res.plannedChoices, [['0-fez']]);
});

test('searchPromotionChoice survives Festival Lead 2nd attack (Munkidori 110HP over Snorunt/Impidimp 60HP)', async () => {
  const deckFest = DECKS.find(d => d.id === 'preset-festival');
  const deckFroslass = DECKS.find(d => d.id === 'preset-froslass');
  const state = {
    version: 1,
    phase: 'play',
    turn: 4,
    first: 1,
    current: 0, // Opponent (Festival) just KO'd our active with 1st Friend Ring; 2nd attack pending!
    setupDone: [true, true],
    stadium: {card: {id: '0-grounds', key: 'grounds'}, owner: 0, usedTurn: -1},
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '祭典乐舞',
        deckList: structuredClone(deckFest.list),
        deckId: deckFest.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `0-dk-${i}`, key: 'grass'})),
        hand: Array.from({length: 5}, (_, i) => ({id: `0-hd-${i}`, key: 'grass'})),
        discard: [],
        prizes: Array.from({length: 5}, (_, i) => ({id: `0-pr-${i}`, key: 'grass'})),
        active: makeMon('0-dipplin', ['applinGrass', 'dipplin'], {energies: ['grass'], born: 1, evolved: 4}),
        bench: [
          makeMon('0-thwack', ['grookey', 'thwackey'], {born: 1, evolved: 4}),
          makeMon('0-goldeen', ['goldeen'], {born: 2}),
          makeMon('0-psyduck', ['psyduck'], {born: 2}),
          makeMon('0-applin', ['applinGrass'], {born: 2}),
          makeMon('0-grookey', ['grookey'], {born: 2}),
        ], // 5 bench mons => Friend Ring does 100 damage (200 vs Dark weakness!)
        turns: 2,
        mulligans: 0,
        flags: {}, // combo not yet set because promote runs inside resolveKOs before flags.combo=true!
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 雪妖女',
        deckList: structuredClone(deckFroslass.list),
        deckId: deckFroslass.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `1-dk-${i}`, key: 'dark'})),
        hand: [],
        discard: [],
        prizes: Array.from({length: 5}, (_, i) => ({id: `1-pr-${i}`, key: 'dark'})),
        active: null,
        bench: [
          makeMon('1-snorunt', ['snorunt'], {born: 1}), // 60 HP -> dies to 100
          makeMon('1-imp', ['marnieImpidimp'], {born: 1}), // 60 HP weak Grass -> dies to 200
          makeMon('1-munki', ['munkidoriCSV8'], {born: 1}), // 110 HP Psychic -> survives 100!
        ],
        turns: 2,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };
  const pendingSpec = {
    owner: 1,
    title: 'AI · 雪妖女：请选择新的战斗宝可梦',
    min: 1,
    max: 1,
    options: state.players[1].bench.map(m => ({id: m.id, mon: m, label: m.stack.at(-1).key})),
  };
  const stub = makeStubPpoClient({value: -0.5});
  const res = await searchPromotionChoice(state, 1, pendingSpec, stub, {
    policyOptionId: '1-snorunt',
    activeAction: {type: 'attack'},
  });
  assert.equal(res.immediateOppAttack, true);
  assert.equal(res.overridden, true);
  assert.equal(res.reason, 'promotion_survive_immediate_attack');
  assert.equal(res.chosenOptionId, '1-munki');
});

test('searchPromotionChoice protects crippled unready 2-prize ex (Gholdengo T8) without overriding ready attacker or 1-prize pivot', async () => {
  const deckDrag = DECKS.find(d => d.id === 'preset-dragapult');
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const makeBoard = ({fezEnergies = [], extraBench = []} = {}) => ({
    version: 1,
    phase: 'play',
    turn: 8,
    first: 1,
    current: 0,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '多龙巴鲁托',
        deckList: structuredClone(deckDrag.list),
        deckId: deckDrag.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `0-dk-${i}`, key: 'fire'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'fire'})),
        discard: [],
        prizes: Array.from({length: 5}, (_, i) => ({id: `0-pr-${i}`, key: 'fire'})),
        active: makeMon('0-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 6}),
        bench: [makeMon('0-drak', ['dreepyM2b', 'drakloakM2b'], {born: 2, evolved: 4})],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 18}, (_, i) => ({id: `1-dk-${i}`, key: 'metal'})),
        hand: [],
        discard: [],
        prizes: Array.from({length: 5}, (_, i) => ({id: `1-pr-${i}`, key: 'metal'})),
        active: null,
        bench: [
          makeMon('1-fez', ['fezCSV8'], {damage: 60, energies: fezEnergies, born: 1}), // 210 - 60 = 150 HP left (OHKO'd by 200!)
          makeMon('1-gene', ['genesect'], {damage: 0, born: 1}), // 220 HP -> survives 200!
          ...extraBench,
        ],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  });
  const stub = makeStubPpoClient({value: -0.4});

  // A. Crippled 0-energy Fezandipiti ex -> overridden to full-HP Genesect ex.
  const sA = makeBoard();
  const specA = {owner: 1, title: 'AI · 赛富豪：请选择新的战斗宝可梦', min: 1, max: 1, options: sA.players[1].bench.map(m => ({id: m.id, mon: m, label: m.stack.at(-1).key}))};
  const resA = await searchPromotionChoice(sA, 1, specA, stub, {policyOptionId: '1-fez', activeAction: {type: 'attack'}});
  assert.equal(resA.immediateOppAttack, false);
  assert.equal(resA.overridden, true);
  assert.equal(resA.reason, 'promotion_avoid_exposed_ex');
  assert.equal(resA.chosenOptionId, '1-gene');

  // B. Loaded Fezandipiti ex (3 energies, ready to attack on our upcoming turn) -> NOT overridden.
  const sB = makeBoard({fezEnergies: ['metal', 'metal', 'metal']});
  const specB = {owner: 1, title: 'AI · 赛富豪：请选择新的战斗宝可梦', min: 1, max: 1, options: sB.players[1].bench.map(m => ({id: m.id, mon: m, label: m.stack.at(-1).key}))};
  const resB = await searchPromotionChoice(sB, 1, specB, stub, {policyOptionId: '1-fez', activeAction: {type: 'attack'}});
  assert.equal(resB.overridden, false);
  assert.equal(resB.chosenOptionId, '1-fez');

  // C. 1-prize pivot (Gimmighoul) chosen by PPO -> NOT overridden.
  const sC = makeBoard({extraBench: [makeMon('1-gimmi', ['gimmighoul'], {born: 2})]});
  const specC = {owner: 1, title: 'AI · 赛富豪：请选择新的战斗宝可梦', min: 1, max: 1, options: sC.players[1].bench.map(m => ({id: m.id, mon: m, label: m.stack.at(-1).key}))};
  const resC = await searchPromotionChoice(sC, 1, specC, stub, {policyOptionId: '1-gimmi', activeAction: {type: 'attack'}});
  assert.equal(resC.overridden, false);
  assert.equal(resC.chosenOptionId, '1-gimmi');
});

test('1-ply public opponent reply guard avoids opponent visible lethal (avoid_public_opp_lethal) and blocks lethal-exposing overrides', async () => {
  const deckDrag = DECKS.find(d => d.id === 'preset-dragapult');
  const deckGho = DECKS.find(d => d.id === 'preset-gholdengo');
  const state = {
    version: 1,
    phase: 'play',
    turn: 9,
    first: 1,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '多龙巴鲁托',
        deckList: structuredClone(deckDrag.list),
        deckId: deckDrag.id,
        deck: Array.from({length: 14}, (_, i) => ({id: `0-dk-${i}`, key: 'fire'})),
        hand: Array.from({length: 4}, (_, i) => ({id: `0-hd-${i}`, key: 'fire'})),
        discard: [],
        prizes: Array.from({length: 2}, (_, i) => ({id: `0-pr-${i}`, key: 'fire'})), // 2 prizes left -> KO'ing Fez ex WINS!
        active: makeMon('0-drag', ['dreepyM2b', 'drakloakM2b', 'dragapult'], {energies: ['fire', 'psychic'], born: 1, evolved: 5}),
        bench: [makeMon('0-drak', ['dreepyM2b', 'drakloakM2b'], {born: 2, evolved: 4})],
        turns: 4,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 赛富豪',
        deckList: structuredClone(deckGho.list),
        deckId: deckGho.id,
        deck: Array.from({length: 14}, (_, i) => ({id: `1-dk-${i}`, key: 'metal'})),
        hand: [],
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `1-pr-${i}`, key: 'metal'})),
        active: makeMon('1-fez', ['fezCSV8'], {damage: 60, tool: 'balloon', born: 1}), // 150 HP left, free retreat via Balloon!
        bench: [
          makeMon('1-gene', ['genesect'], {damage: 0, born: 1}), // 220 HP -> survives Dragapult 200 (and 60 counters on Fez leaves 90 HP -> 0 KOs!)
        ],
        turns: 5,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  };

  // Sanity-check assessPublicOpponentThreat directly on opponent's turn after `end`.
  const endState = structuredClone(state);
  endState.current = 0;
  endState.turn = 10;
  const directThreat = await assessPublicOpponentThreat(endState, 1);
  assert.equal(directThreat.oppPublicWin, true);
  assert.equal(directThreat.oppPublicPrizes, 2);

  // Policy prefers `end` (which loses next turn to Dragapult's visible Phantom Dive!).
  // Retreating free via Balloon into full-HP Genesect ex survives with 0 KOs -> `avoid_public_opp_lethal`!
  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'end',
    value: -0.3,
  });
  const res = await searchWithinTurn(state, 1, stub);
  assert.equal(res.overridden, true);
  assert.equal(res.reason, 'avoid_public_opp_lethal');
  assert.equal(res.chosenLabel, 'retreat');
});

test('assessPublicOpponentThreat accounts for opponent public retreat (Mew ex / Balloon / paid) and does not waste Counter Catcher on free retreaters', async () => {
  const deckJoltik = DECKS.find(d => d.id === 'preset-joltik');
  const deckEevee = DECKS.find(d => d.id === 'preset-eevee-box');
  const makeState = oppBench => ({
    version: 1,
    phase: 'play',
    turn: 5,
    first: 1,
    current: 1,
    setupDone: [true, true],
    stadium: null,
    winner: null,
    reason: '',
    logs: [],
    players: [
      {
        name: '电电虫',
        deckList: structuredClone(deckJoltik.list),
        deckId: deckJoltik.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `0-dk-${i}`, key: 'lightning'})),
        hand: Array.from({length: 3}, (_, i) => ({id: `0-hd-${i}`, key: 'lightning'})),
        discard: [],
        prizes: Array.from({length: 4}, (_, i) => ({id: `0-pr-${i}`, key: 'lightning'})), // opponent ahead on prizes (4 vs 5) -> Counter Catcher legal!
        active: makeMon('0-hands', ['ironHands'], {
          energies: ['lightning', 'lightning', 'grass', 'grass'],
          tool: 'futureBooster',
          born: 2,
        }),
        bench: oppBench,
        turns: 2,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
      {
        name: 'AI · 伊布box',
        deckList: structuredClone(deckEevee.list),
        deckId: deckEevee.id,
        deck: Array.from({length: 20}, (_, i) => ({id: `1-dk-${i}`, key: 'water'})),
        hand: [{id: '1-cc', key: 'catcher'}],
        discard: [],
        prizes: Array.from({length: 5}, (_, i) => ({id: `1-pr-${i}`, key: 'water'})),
        active: makeMon('1-rotom', ['fanRotom'], {born: 1}), // 70 HP -> Amp You Very Much takes 2 prizes!
        bench: [makeMon('1-eevee', ['eeveeEx'], {born: 1})],
        turns: 3,
        mulligans: 0,
        flags: {},
        lastKO: false,
        lastDamageKO: false,
      },
    ],
  });

  // Case A: Opponent bench has Mew ex (0 retreat cost).
  // Pulling Mew ex active STILL lets opponent free-retreat back into Iron Hands ex -> Amp You Very Much (2 prizes)!
  const stateMew = makeState([makeMon('0-mew', ['mew'], {born: 1})]);
  const afterCatcherMew = structuredClone(stateMew);
  afterCatcherMew.players[0].active = stateMew.players[0].bench[0];
  afterCatcherMew.players[0].bench = [stateMew.players[0].active];
  afterCatcherMew.current = 0;
  afterCatcherMew.turn = 6;
  const mewThreat = await assessPublicOpponentThreat(afterCatcherMew, 1);
  assert.equal(mewThreat.evaluated, true);
  assert.equal(mewThreat.oppPublicPrizes, 2, 'Mew ex 0-cost retreat into Iron Hands ex must still count as 2-prize Amp threat');

  // Therefore searchWithinTurn must NOT falsely override `end` to waste Counter Catcher on Mew ex!
  const stub = makeStubPpoClient({
    preferActionMatcher: a => a.type === 'end',
    value: -0.6,
  });
  const resMew = await searchWithinTurn(stateMew, 1, stub);
  assert.equal(resMew.overridden, false, 'Must not waste Counter Catcher pulling a 0-retreat Mew ex');
  assert.equal(resMew.chosenLabel, 'end');

  // Case B: Contrast with a genuinely trapped bench Pokemon (Bloodmoon Ursaluna ex, 3 retreat, 0 energy, no Latias/Balloon).
  const stateTrapped = makeState([makeMon('0-ursa', ['bloodmoon'], {born: 1})]);
  const afterCatcherTrapped = structuredClone(stateTrapped);
  afterCatcherTrapped.players[0].active = stateTrapped.players[0].bench[0];
  afterCatcherTrapped.players[0].bench = [stateTrapped.players[0].active];
  afterCatcherTrapped.current = 0;
  afterCatcherTrapped.turn = 6;
  const trappedThreat = await assessPublicOpponentThreat(afterCatcherTrapped, 1);
  assert.equal(trappedThreat.evaluated, true);
  assert.equal(trappedThreat.oppPublicPrizes, 0, 'Genuinely trapped Bloodmoon Ursaluna ex cannot retreat to Iron Hands ex');

  const resTrapped = await searchWithinTurn(stateTrapped, 1, stub);
  assert.equal(resTrapped.overridden, true, 'Counter Catcher stalling a genuinely trapped target must still trigger avoid_public_opp_ko');
  assert.equal(resTrapped.reason, 'avoid_public_opp_ko');
  assert.equal(resTrapped.chosenLabel, 'play:catcher');
});



