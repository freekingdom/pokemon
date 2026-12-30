import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import readline from 'node:readline';

import {CARDS, DECKS} from '../dist/data.js';
import {Game} from '../dist/engine.js';
import {validateDeck} from '../dist/decks.js';
import {visibleBattleState} from '../dist/battle-records.js';
import {TrainingEnv, seededRandom} from '../training/env.mjs';
import {BeliefTracker, countPublicCards, determinizeState, sampleClosedOpponentDeck, seededRng} from '../training/determinize.mjs';

function loadAll19Decks() {
  const custom = JSON.parse(readFileSync(resolve('training/configs/stage7-decks-phase3.json'), 'utf8'));
  return [...DECKS, ...custom];
}

function advanceSetup(env, seat0 = 0) {
  return (async () => {
    let pkt = env.observe();
    let safety = 0;
    while (pkt.observation.state.phase === 'setup' && safety++ < 40) {
      const d = pkt.decision;
      if (d.kind === 'action') {
        const play = d.candidates.find(c => c.action.type === 'play');
        const ready = d.candidates.find(c => c.action.type === 'ready');
        const pick = (!pkt.observation.state.players[pkt.player].active && play) ? play : (ready || play || d.candidates[0]);
        pkt = await env.step({decisionId: d.id, actionId: pick.id});
      } else {
        const ids = d.choice.options.slice(0, d.choice.min).map(o => o.id);
        pkt = await env.step({decisionId: d.id, operation: 'select', ids});
      }
    }
    return pkt;
  })();
}

function countAllCardsInPlayer(state, seat) {
  const p = state.players[seat];
  const counts = countPublicCards(state, seat);
  for (const c of [...p.deck, ...p.prizes]) {
    assert.ok(!c.hidden && CARDS[c.key], `Hidden or invalid card left in determinized zone: ${JSON.stringify(c)}`);
    counts[c.key] = (counts[c.key] || 0) + 1;
  }
  return counts;
}

test('Stage 9.0 Zero-Leak Invariant: mutating all hidden zones and opp deckList/deckId produces identical worlds', () => {
  const all19 = loadAll19Decks();
  const g = new Game(null, seededRandom(12345));
  g.newGame(0, [DECKS[0], DECKS[1]]);
  // Complete setup directly
  for (const seat of [0, 1]) {
    const basic = g.p(seat).hand.find(c => CARDS[c.key].kind === 'pokemon' && CARDS[c.key].stage === 0);
    g.setupAction({type: 'play', id: basic.id}, seat);
    g.setupAction({type: 'ready'}, seat);
  }
  for (const p of g.s.players) p.prizes.push(...p.deck.splice(0, 6));
  g.s.phase = 'play';
  g.s.current = 0;
  g.s.turn = 1;

  // Build two states with IDENTICAL visible state for seat 0,
  // but WILDLY mutated hidden zones AND swapped opponent deckList / deckId!
  const stateA = structuredClone(g.s);
  const stateB = structuredClone(g.s);
  stateB.players[1].hand = stateB.players[1].hand.map((_, i) => ({id: `mut_h_${i}`, key: 'boss'}));
  stateB.players[1].deck = stateB.players[1].deck.map((_, i) => ({id: `mut_d_${i}`, key: 'fire'}));
  stateB.players[1].prizes = stateB.players[1].prizes.map((_, i) => ({id: `mut_p_${i}`, key: 'iono'}));
  stateB.players[1].deckList = structuredClone(DECKS[5].list);
  stateB.players[1].deckId = 'completely-different-secret-deck';
  stateB.players[1].name = '炽焰喷火龙-绝密卡组名';
  stateB.players[0].deck.reverse();
  stateB.players[0].prizes.reverse();

  const detA = determinizeState(stateA, 0, {seed: 9001, archetypeCatalog: all19});
  const detB = determinizeState(stateB, 0, {seed: 9001, archetypeCatalog: all19});

  assert.deepEqual(detA.state, detB.state, 'Determinized world MUST be bit-for-bit invariant to all hidden info, opp deckList, and opp name');
  assert.equal(detA.state.players[1].name, '对手', 'Opponent deck display name must be sanitized');
  assert.deepEqual(detA.meta, detB.meta);

  // Verify exact 60-card legality on both seats
  const ownCounts = countAllCardsInPlayer(detA.state, 0);
  const oppCounts = countAllCardsInPlayer(detA.state, 1);
  assert.deepEqual(ownCounts, DECKS[0].list, 'Own reconstructed 60-card multiset must match own exact deckList');
  assert.equal(Object.values(oppCounts).reduce((a, b) => a + b, 0), 60, 'Opp reconstructed deck must total 60 cards');
  for (const [k, n] of Object.entries(oppCounts)) {
    const d = CARDS[k];
    if (!(d.kind === 'energy' && d.basic)) {
      assert.ok(n <= (d.ace ? 1 : 4), `Illegal copy count for ${k}: ${n}`);
    }
  }
  const oppAceCount = Object.entries(oppCounts).reduce((acc, [k, n]) => acc + (CARDS[k]?.ace ? n : 0), 0);
  assert.ok(oppAceCount <= 1, `Opp ACE SPEC count exceeded 1: ${oppAceCount}`);
});

test('Stage 9.0 Closed-Decklist Uncertainty: 2 Boss in opp discard lowers risk without forcing 0% Boss', () => {
  const all19 = loadAll19Decks();
  const fireDeck = DECKS.find(d => d.id === 'preset-fire');
  assert.ok(fireDeck, 'preset-fire must exist');

  // Publicly seen opponent cards: Charmander + Pidgey on board + 2 Boss + Arven in discard
  const oppPublic = {charmander: 1, pidgey: 1, boss: 2, arven: 1, fire: 2};
  let worldsWithZeroBossLeft = 0;
  let worldsWithMoreBossLeft = 0;

  for (let s = 1; s <= 60; s++) {
    const {deckList} = sampleClosedOpponentDeck(oppPublic, {}, 60, all19, seededRng(s * 7919), {jitterSlots: 5});
    assert.equal(Object.values(deckList).reduce((a, b) => a + b, 0), 60);
    assert.ok((deckList.boss || 0) >= 2 && (deckList.boss || 0) <= 4);
    const remainingBoss = (deckList.boss || 0) - oppPublic.boss;
    if (remainingBoss === 0) worldsWithZeroBossLeft++;
    if (remainingBoss >= 1) worldsWithMoreBossLeft++;
  }

  assert.ok(worldsWithZeroBossLeft > 0, 'Some closed-decklist worlds should assume opponent ran only 2 Boss');
  assert.ok(worldsWithMoreBossLeft > 0, 'Some closed-decklist worlds should keep risk that opponent ran 3-4 Boss');
});

test('Stage 9.0 Legal Prize Checking (查奖): full-deck search deduces prized cards, top-N view peek does not', () => {
  const joltikDeck = DECKS.find(d => d.id === 'preset-joltik');
  assert.ok(joltikDeck && (joltikDeck.list.ironHands || 0) >= 1, 'preset-joltik should contain ironHands');

  const tracker = new BeliefTracker(0, joltikDeck.list);

  // Craft a legal visible state for seat 0:
  // Suppose joltikDeck has N ironHands and M miraidon; ALL ironHands are prized, 0 miraidon are prized!
  const nIronHands = joltikDeck.list.ironHands;
  const nMiraidon = joltikDeck.list.miraidon;
  const g = new Game(null, seededRandom(77));
  g.newGame(0, [joltikDeck, DECKS[0]]);
  const s = visibleBattleState(g.s, 0);
  s.phase = 'play';
  s.turn = 1;
  // Make hand contain just 1 nest ball + 1 basic (not ironHands/miraidon) so counts are crystal clear
  s.players[0].hand = [{id: 'h0', key: 'nest'}];
  s.players[0].active = {id: 'a0', stack: [{id: 'a0', key: 'joltik'}], energies: [], tool: null, damage: 0};
  s.players[0].bench = [];
  s.players[0].discard = [];
  s.players[0].prizes = Array.from({length: 6}, () => ({hidden: true}));
  s.players[0].deck = Array.from({length: 52}, () => ({hidden: true}));

  // 1) Top-7 Pokégear peek (has `view`) must NOT trigger full-deck prize deduction!
  tracker.observe({
    player: 0,
    observation: {state: s, knownDeckTop: {cards: []}},
    decision: {
      id: '1:1',
      kind: 'choice',
      choice: {
        title: '宝可装置3.0：从牌库顶7张选最多1张支援者',
        view: [{id: 'v0', key: 'arven'}],
        options: [{id: 'o0', card: {id: 'v0', key: 'arven'}}],
      },
    },
  });
  assert.deepEqual(tracker.inferredPrizes(), {}, 'Top-N view peek must NEVER falsely claim cards are prized');

  // 2) Full-deck Nest Ball search showing all Miraidon in deck, and ZERO Iron Hands in deck!
  const options = [];
  let oi = 0;
  for (let i = 0; i < nMiraidon; i++) {
    options.push({id: `o${oi++}`, card: {id: `d_m_${i}`, key: 'miraidon'}});
  }
  // Include all other basics except ironHands & active joltik
  for (const [k, cnt] of Object.entries(joltikDeck.list)) {
    const d = CARDS[k];
    if (!d || d.kind !== 'pokemon' || d.stage !== 0) continue;
    if (k === 'ironHands' || k === 'miraidon') continue;
    const inDeck = k === 'joltik' ? Math.max(0, cnt - 1) : cnt;
    for (let i = 0; i < inDeck; i++) {
      options.push({id: `o${oi++}`, card: {id: `d_${k}_${i}`, key: k}});
    }
  }

  tracker.observe({
    player: 0,
    observation: {state: s, knownDeckTop: {cards: []}},
    decision: {
      id: '1:2',
      kind: 'choice',
      choice: {
        title: '巢穴球：选择1只基础宝可梦直接放入备战区',
        options,
      },
    },
  });

  assert.equal(tracker.ownPrizeExact.ironHands, nIronHands, 'Should legally deduce all missing ironHands are in prizes');
  assert.equal(tracker.ownPrizeExact.miraidon, 0, 'Should legally deduce 0 miraidon are in prizes');

  // 3) Every determinized world MUST place ironHands in own.prizes and 0 ironHands in own.deck!
  for (let seed = 1; seed <= 20; seed++) {
    const det = determinizeState(s, 0, {seed, belief: tracker});
    const prizedIH = det.state.players[0].prizes.filter(c => c.key === 'ironHands').length;
    const deckIH = det.state.players[0].deck.filter(c => c.key === 'ironHands').length;
    const prizedMir = det.state.players[0].prizes.filter(c => c.key === 'miraidon').length;
    assert.equal(prizedIH, nIronHands, `World seed=${seed} must pin ironHands into prizes`);
    assert.equal(deckIH, 0, `World seed=${seed} must NOT hallucinate prized ironHands in deck`);
    assert.equal(prizedMir, 0, `World seed=${seed} must NOT put 0-prized miraidon into prizes`);
  }

  // 4) Taking a prize card that reveals ironHands into hand should decrement ownPrizeExact!
  const sAfterPrize = structuredClone(s);
  sAfterPrize.players[0].prizes.pop();
  sAfterPrize.players[0].hand.push({id: 'p_taken_1', key: 'ironHands'});
  tracker.observe({
    player: 0,
    observation: {state: sAfterPrize, knownDeckTop: {cards: []}},
    decision: {id: '1:3', kind: 'action', candidates: []},
  });
  assert.equal(tracker.ownPrizeExact.ironHands, nIronHands - 1, 'Taking ironHands from prizes must decrement known prized count');
});

test('Stage 9.0 Eri opponent hand view tracking and shuffle invalidation', () => {
  const tracker = new BeliefTracker(0, DECKS[0].list);
  const g = new Game(null, seededRandom(88));
  g.newGame(0, [DECKS[0], DECKS[1]]);
  const s = visibleBattleState(g.s, 0);
  s.phase = 'play';
  s.turn = 1;
  s.players[1].hand = [{hidden: true}, {hidden: true}, {hidden: true}];
  s.players[1].deck = Array.from({length: 40}, () => ({hidden: true}));

  tracker.observe({
    player: 0,
    observation: {state: s, knownDeckTop: {cards: []}},
    decision: {
      id: '1:1',
      kind: 'choice',
      choice: {
        title: '枇琶：选择最多2张物品弃掉',
        view: [{id: 'oh1', key: 'boss'}, {id: 'oh2', key: 'iono'}, {id: 'oh3', key: 'nest'}],
        options: [{id: 'o0', card: {id: 'oh3', key: 'nest'}}],
      },
    },
  });
  assert.deepEqual(tracker.knownOppHand, {boss: 1, iono: 1, nest: 1});

  // Nest is discarded by Eri -> remaining known opp hand is {boss: 1, iono: 1}
  const s2 = structuredClone(s);
  s2.players[1].hand = [{hidden: true}, {hidden: true}];
  s2.players[1].discard.push({id: 'oh3', key: 'nest'});
  tracker.observe({
    player: 0,
    observation: {state: s2, knownDeckTop: {cards: []}},
    decision: {id: '1:2', kind: 'action', candidates: []},
  });
  assert.deepEqual(tracker.knownOppHand, {boss: 1, iono: 1});

  // Determinized worlds MUST include boss and iono in opp.hand!
  const det = determinizeState(s2, 0, {seed: 5, belief: tracker});
  const oppHandKeys = det.state.players[1].hand.map(c => c.key).sort();
  assert.deepEqual(oppHandKeys, ['boss', 'iono']);

  // Opponent shuffles hand into deck (opp.deck grows) -> stale memory cleared!
  const s3 = structuredClone(s2);
  s3.players[1].deck.push({hidden: true}, {hidden: true});
  tracker.observe({
    player: 0,
    observation: {state: s3, knownDeckTop: {cards: []}},
    decision: {id: '1:3', kind: 'action', candidates: []},
  });
  assert.deepEqual(tracker.knownOppHand, {});
});

test('Stage 9.0 search-env worker: determinize_many, clone_slot, and multi-turn batch_step rollout', async () => {
  // Start a real TrainingEnv game and advance past setup
  const env = new TrainingEnv({maxSteps: 400, maxTurns: 100});
  await env.reset({seed: 31415, decks: ['preset-joltik', 'preset-fire'], first: 0});
  const startPkt = await advanceSetup(env);
  assert.equal(startPkt.observation.state.phase, 'play');
  const seat = startPkt.player;
  const tracker = new BeliefTracker(seat);
  tracker.observe(startPkt);

  // Spawn standalone tools/search-env.mjs worker
  const child = spawn(process.execPath, [resolve('tools/search-env.mjs')], {
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const rl = readline.createInterface({input: child.stdout});
  const pending = new Map();
  let seq = 0;
  rl.on('line', line => {
    const msg = JSON.parse(line);
    const p = pending.get(msg.requestId);
    if (p) {
      pending.delete(msg.requestId);
      if (msg.error) p.reject(new Error(msg.error.message));
      else p.resolve(msg.result);
    }
  });
  const call = (command, fields = {}) => new Promise((resolveReq, rejectReq) => {
    const requestId = ++seq;
    pending.set(requestId, {resolve: resolveReq, reject: rejectReq});
    child.stdin.write(JSON.stringify({requestId, command, ...fields}) + '\n');
  });

  try {
    const cfgRes = await call('configure', {
      options: {customDeckFile: 'training/configs/stage7-decks-phase3.json', maxSteps: 200, maxTurns: 50},
    });
    assert.equal(cfgRes.archetypes, 19, 'Should load all 11 presets + 8 Stage 7 custom decks');

    // Determinize K=4 parallel worlds in one RPC
    const worlds = await call('determinize_many', {
      items: [0, 1, 2, 3].map(k => ({
        slotId: `w${k}`,
        visibleState: startPkt.observation.state,
        knownDeckTop: startPkt.observation.knownDeckTop,
        belief: tracker.export(),
        seat,
        seed: 500 + k,
      })),
    });
    assert.equal(worlds.length, 4);
    for (const w of worlds) {
      assert.ok(w.packet.decision && w.packet.decision.kind === 'action');
    }

    // Clone world w0 into w0_branch
    const cloned = await call('clone_slot', {fromSlotId: 'w0', toSlotId: 'w0_branch', rngSeed: 999});
    assert.equal(cloned.slotId, 'w0_branch');
    assert.equal(cloned.packet.decision.candidates.length, worlds[0].packet.decision.candidates.length);

    // Roll out all 5 slots for 30 batched steps (crossing turns!)
    const active = new Map();
    for (const w of worlds) active.set(w.slotId, w.packet);
    active.set(cloned.slotId, cloned.packet);

    let maxTurnReached = 0;
    for (let stepIdx = 0; stepIdx < 30; stepIdx++) {
      const commands = [];
      for (const [slotId, pkt] of active.entries()) {
        if (!pkt.decision) continue;
        const d = pkt.decision;
        if (d.kind === 'action') {
          // Avoid concede; prefer attack > play > end
          const nonConcede = d.candidates.filter(c => c.action.type !== 'concede');
          const atk = nonConcede.find(c => c.action.type === 'attack');
          const end = nonConcede.find(c => c.action.type === 'end');
          const pick = atk || (stepIdx % 5 === 4 && end) || nonConcede[0];
          commands.push({slotId, selection: {decisionId: d.id, actionId: pick.id}});
        } else {
          const ids = d.choice.options.slice(0, d.choice.min).map(o => o.id);
          commands.push({slotId, selection: {decisionId: d.id, operation: 'select', ids}});
        }
      }
      if (!commands.length) break;
      const results = await call('batch_step', {commands});
      for (const r of results) {
        assert.ok(!r.error, `Search slot ${r.slotId} errored: ${r.error?.message}`);
        active.set(r.slotId, r.transition);
        maxTurnReached = Math.max(maxTurnReached, r.transition.observation.state.turn);
      }
    }

    assert.ok(maxTurnReached >= 2, `Expected multi-turn rollout, reached turn ${maxTurnReached}`);
    const rel = await call('release_slots', {slotIds: [...active.keys()]});
    assert.equal(rel.activeSlots, 0);
    await call('shutdown');
  } finally {
    rl.close();
    child.kill();
    await env.close();
  }
});

test('Stage 9.0 Live TrainingEnv Prize Checking: real Nest Ball / Ultra Ball search matches true prizes', async () => {
  // Find a seed on preset-joltik where seat 0 starts with nest in hand after setup
  const env = new TrainingEnv({maxSteps: 200, maxTurns: 50});
  try {
    let foundVerified = false;
    for (let seed = 100; seed < 140 && !foundVerified; seed++) {
      await env.reset({seed, decks: ['preset-joltik', 'preset-fire'], first: 0});
      let pkt = await advanceSetup(env);
      const tracker = new BeliefTracker(0);
      tracker.observe(pkt);
      const nestCand = pkt.decision?.candidates?.find(c => c.action.type === 'play' && c.features.cardKey === 'nest');
      if (!nestCand) continue;
      // Play Nest Ball -> enters full-deck Basic Pokemon search choice!
      pkt = await env.step({decisionId: pkt.decision.id, actionId: nestCand.id});
      tracker.observe(pkt);
      assert.equal(pkt.decision.kind, 'choice');
      // Verify BeliefTracker populated exact prize counts (0 or positive) for ALL Basic Pokemon in preset-joltik!
      const joltikList = DECKS.find(d => d.id === 'preset-joltik').list;
      const basicKeys = Object.keys(joltikList).filter(k => CARDS[k].kind === 'pokemon' && CARDS[k].stage === 0);
      for (const k of basicKeys) {
        assert.ok(k in tracker.ownPrizeExact, `Live Nest Ball must deduce exact prize count for Basic Pokemon ${k}`);
        assert.ok(tracker.ownPrizeExact[k] >= 0 && tracker.ownPrizeExact[k] <= 6);
      }
      // Determinize with this tracker and confirm every Basic Pokemon prize count matches tracker exactly!
      const det = determinizeState(pkt.observation.state, 0, {seed: 123, belief: tracker});
      for (const k of basicKeys) {
        const simPrized = det.state.players[0].prizes.filter(c => c.key === k).length;
        assert.equal(simPrized, tracker.ownPrizeExact[k], `Determinized prizes for ${k} must match live Nest Ball deduction`);
      }
      foundVerified = true;
    }
    assert.ok(foundVerified, 'Expected to find a seed with Turn-1 Nest Ball in preset-joltik');
  } finally {
    await env.close();
  }
});

test('Stage 9.0 Regression #1 (5,000 worlds): alternate printings of same printed card name never exceed 4 copies', () => {
  const all19 = loadAll19Decks();
  // Exact Codex adversarial scenario: opp shows `munkidori` (while preset-froslass has 4x `munkidoriCSV8`) + snorunt + marnieImpidimp
  const oppPublic = {munkidori: 1, snorunt: 1, marnieImpidimp: 1};
  for (let s = 1; s <= 5000; s++) {
    const {deckList} = sampleClosedOpponentDeck(oppPublic, {}, 60, all19, seededRng(s * 1009), {jitterSlots: 4});
    const res = validateDeck({name: 'sim', list: deckList});
    assert.ok(res.valid, `Seed ${s} produced illegal deck: ${res.errors.join('; ')}`);
  }
});

test('Stage 9.0 Regression #2: opponent playing Iono clears knownOppHand even when opp deck shrinks', () => {
  const tracker = new BeliefTracker(0, DECKS[0].list);
  const g = new Game(null, seededRandom(99));
  g.newGame(0, [DECKS[0], DECKS[1]]);
  const s1 = visibleBattleState(g.s, 0);
  s1.phase = 'play';
  s1.players[1].hand = [{hidden: true}, {hidden: true}];
  s1.players[1].deck = Array.from({length: 51}, () => ({hidden: true}));

  // AI plays Eri and sees [boss, iono] in opp hand
  tracker.observe({
    player: 0,
    observation: {state: s1, knownDeckTop: {cards: []}},
    decision: {
      id: '1:1',
      kind: 'choice',
      choice: {
        title: '枇琶：选择最多2张物品弃掉',
        view: [{id: 'oh1', key: 'boss'}, {id: 'oh2', key: 'iono'}],
        options: [],
      },
    },
  });
  assert.deepEqual(tracker.knownOppHand, {boss: 1, iono: 1});

  // Next turn: opponent plays Iono -> puts 1 card on bottom, draws 6 prizes -> deck SHRINKS 51 -> 46!
  const s2 = structuredClone(s1);
  s2.players[1].discard.push({id: 'oh2', key: 'iono'});
  s2.players[1].hand = Array.from({length: 6}, () => ({hidden: true}));
  s2.players[1].deck = Array.from({length: 46}, () => ({hidden: true}));
  tracker.observe({
    player: 0,
    observation: {state: s2, knownDeckTop: {cards: []}},
    decision: {id: '1:2', kind: 'action', candidates: []},
  });
  assert.deepEqual(tracker.knownOppHand, {}, 'Iono must clear stale knownOppHand even when opp deck shrinks from 51 to 46');
});

test('Stage 9.0 Regression #3: determinizeState rejects setup phase cleanly instead of producing 59-card states', () => {
  const g = new Game(null, seededRandom(11));
  g.newGame(0, [DECKS[0], DECKS[1]]);
  const basic0 = g.p(0).hand.find(c => CARDS[c.key].kind === 'pokemon' && CARDS[c.key].stage === 0);
  g.setupAction({type: 'play', id: basic0.id}, 0);
  g.setupAction({type: 'ready'}, 0);
  assert.equal(g.s.phase, 'setup');
  assert.throws(() => determinizeState(g.s, 1, {seed: 1}), /phase === "play"/);
});

test('Stage 9.0 Regression #5: Brock (小刚的发掘) and Thwackey Groove (咚咚大鼓) prize checking both work via context and title', () => {
  const festivalDeck = DECKS.find(d => d.id === 'preset-festival');
  assert.ok(festivalDeck);
  const g = new Game(null, seededRandom(55));
  g.newGame(0, [festivalDeck, DECKS[0]]);
  const s = visibleBattleState(g.s, 0);
  s.phase = 'play';
  s.turn = 2;
  s.players[0].hand = [];
  s.players[0].active = {id: 'a0', stack: [{id: 'a0', key: 'dipplin'}], energies: [], tool: null, damage: 0};
  s.players[0].bench = [{id: 'b0', stack: [{id: 'b0', key: 'thwackey'}], energies: [], tool: null, damage: 0}];
  s.players[0].discard = [];
  s.players[0].prizes = Array.from({length: 6}, () => ({hidden: true}));
  s.players[0].deck = Array.from({length: 52}, () => ({hidden: true}));

  // 1) Thwackey Groove (`咚咚大鼓：选择任意1张卡牌`) with `stamp` (1-of ACE SPEC) missing from deck -> prized!
  const tracker1 = new BeliefTracker(0, festivalDeck.list);
  const deckOpts = [];
  let idx = 0;
  for (const [k, cnt] of Object.entries(festivalDeck.list)) {
    let rem = cnt - (k === 'dipplin' ? 1 : 0) - (k === 'thwackey' ? 1 : 0) - (k === 'stamp' ? 1 : 0);
    for (let i = 0; i < rem; i++) deckOpts.push({id: `o${idx++}`, card: {id: `c_${idx}`, key: k}});
  }
  tracker1.observe({
    player: 0,
    observation: {state: s, knownDeckTop: {cards: []}},
    info: {actionContext: {seat: 0, action: {type: 'ability', id: 'b0'}, cardKey: 'thwackey', selections: []}},
    decision: {
      id: '1:5',
      kind: 'choice',
      choice: {title: '咚咚大鼓：选择任意1张卡牌', options: deckOpts},
    },
  });
  assert.equal(tracker1.ownPrizeExact.stamp, 1, '咚咚大鼓 must deduce missing ACE SPEC stamp is prized');
  assert.equal(tracker1.ownPrizeExact.boss, 0, '咚咚大鼓 must deduce seen boss is 0-prized');

  // 2) Brock (`小刚的发掘`) selecting basic mode with a 1-of basic missing -> prized!
  const custom = JSON.parse(readFileSync(resolve('training/configs/stage7-decks-phase3.json'), 'utf8'));
  const poisonDeck = custom.find(d => d.id === 's7-poison');
  assert.ok(poisonDeck && poisonDeck.list.brock > 0);
  const tracker2 = new BeliefTracker(0, poisonDeck.list);
  const s2 = structuredClone(s);
  s2.players[0].deckList = structuredClone(poisonDeck.list);
  s2.players[0].active = {id: 'a0', stack: [{id: 'a0', key: 'timburr'}], energies: [], tool: null, damage: 0};
  s2.players[0].bench = [];
  const basicOpts = [];
  let bi = 0;
  const targetBasic = Object.keys(poisonDeck.list).find(k => k !== 'timburr' && CARDS[k].kind === 'pokemon' && CARDS[k].stage === 0);
  assert.ok(targetBasic);
  for (const [k, cnt] of Object.entries(poisonDeck.list)) {
    if (CARDS[k].kind !== 'pokemon' || CARDS[k].stage !== 0) continue;
    let rem = cnt - (k === 'timburr' ? 1 : 0) - (k === targetBasic ? 1 : 0);
    for (let i = 0; i < rem; i++) basicOpts.push({id: `o${bi++}`, card: {id: `b_${bi}`, key: k}});
  }
  tracker2.observe({
    player: 0,
    observation: {state: s2, knownDeckTop: {cards: []}},
    info: {actionContext: {seat: 0, action: {type: 'play', id: 'h_brock'}, cardKey: 'brock', selections: [{title: '小刚的发掘', optionIds: ['basic']}]}},
    decision: {
      id: '1:6',
      kind: 'choice',
      choice: {title: '小刚的发掘', options: basicOpts},
    },
  });
  assert.equal(tracker2.ownPrizeExact[targetBasic], 1, `小刚的发掘 must deduce 1 prized copy of ${targetBasic}`);
});

test('Stage 9.3c Public Opponent Hand Tracking: Crispin, Pokégear, Stretcher vs Super Rod, chronological Lillie reset, and no double-subtract', () => {
  const g = new Game(null, seededRandom(123));
  g.newGame(0, [DECKS[0], DECKS[1]]);
  const base = visibleBattleState(g.s, 0);
  base.phase = 'play';
  base.first = 0; // Seat 0 plays odd turns (1,3,5...), Seat 1 (opponent) plays even turns (2,4,6...)
  base.turn = 1;
  base.players[1].name = '电电虫';
  base.players[1].hand = Array.from({length: 5}, () => ({hidden: true}));
  base.players[1].deck = Array.from({length: 35}, () => ({hidden: true}));
  base.players[1].discard = [];
  base.logs = [];

  const tracker = new BeliefTracker(0, DECKS[0].list);
  tracker.observe({player: 0, observation: {state: base, knownDeckTop: {cards: []}}, decision: {id: '1:1', kind: 'action', candidates: []}});

  // Turn 2 (opponent): Pokégear reveals Boss, Crispin reveals Lightning+Metal and attaches Lightning -> Metal & Boss stay in opp hand!
  const sT3 = structuredClone(base);
  sT3.turn = 3;
  sT3.players[1].discard.push({id: 'od1', key: 'pokegear'}, {id: 'od2', key: 'crispin'});
  sT3.players[1].active = {id: 'oa0', stack: [{id: 'oa0', key: 'pikachu'}], energies: [{id: 'oe1', key: 'lightning'}], tool: null, damage: 0};
  sT3.logs = [
    {turn: 2, text: '电电虫使用宝可装置3.0。'},
    {turn: 2, text: '宝可装置3.0展示并加入手牌：老大的指令。'},
    {turn: 2, text: '电电虫使用赤松。'},
    {turn: 2, text: '赤松展示：基本雷能量、基本钢能量。'},
    {turn: 2, text: '赤松为皮卡丘ex附着基本雷能量（不占通常附能次数）。'},
  ];
  tracker.observe({player: 0, observation: {state: sT3, knownDeckTop: {cards: []}}, decision: {id: '1:2', kind: 'action', candidates: []}});
  assert.equal(tracker.knownOppHand.boss, 1, 'Pokégear-revealed Boss must be pinned in knownOppHand');
  assert.equal(tracker.knownOppHand.metal, 1, 'Unattached Crispin Metal energy must be pinned in knownOppHand');
  assert.equal(tracker.knownOppHand.lightning || 0, 0, 'Attached Crispin Lightning energy must NOT stay in knownOppHand');

  // Determinized worlds MUST place BOTH Boss and Metal energy into opp.hand!
  const detT3 = determinizeState(sT3, 0, {seed: 77, belief: tracker});
  const oppHandT3 = detT3.state.players[1].hand.map(c => c.key);
  assert.ok(oppHandT3.includes('boss'), 'Determinized opp.hand must include revealed Boss');
  assert.ok(oppHandT3.includes('metal'), 'Determinized opp.hand must include revealed Metal energy');

  // Turn 4 (opponent): plays Lillie (wipes old Boss+Metal!), then plays Stretcher -> recovers Pikachu ex to hand,
  // then plays Super Rod -> shuffles Fire+Charmander into DECK (must NOT pin into hand!), then Arven -> finds Nest+Charm,
  // then plays Nest immediately -> only Pikachu ex & Charm stay in knownOppHand!
  const sT5 = structuredClone(sT3);
  sT5.turn = 5;
  sT5.players[1].discard.push({id: 'od3', key: 'lillie'}, {id: 'od4', key: 'stretcher'}, {id: 'od5', key: 'rod'}, {id: 'od6', key: 'arven'}, {id: 'od7', key: 'nest'});
  sT5.logs = [
    ...sT3.logs.slice(-2),
    {turn: 4, text: '电电虫使用莉莉艾的决心。'},
    {turn: 4, text: '电电虫重新洗手并抽6张。'},
    {turn: 4, text: '电电虫使用夜间担架。'},
    {turn: 4, text: '回收皮卡丘ex。'},
    {turn: 4, text: '电电虫使用厉害钓竿。'},
    {turn: 4, text: '回收基本火能量、小火龙。'},
    {turn: 4, text: '电电虫使用派帕。'},
    {turn: 4, text: '派帕找到巢穴球、勇气护符。'},
    {turn: 4, text: '电电虫使用巢穴球。'},
  ];
  tracker.observe({player: 0, observation: {state: sT5, knownDeckTop: {cards: []}}, decision: {id: '1:3', kind: 'action', candidates: []}});
  assert.deepEqual(tracker.knownOppHand, {pikachu: 1, braveryCharm: 1}, 'Lillie must clear old pins, Stretcher pins hand, Super Rod ignores deck, played Nest subtracts');

  // Turn 6 (opponent): Eri-like 2-copy Boss no-double-subtraction check!
  tracker.knownOppHand = {boss: 2};
  const sT7 = structuredClone(sT5);
  sT7.turn = 7;
  sT7.players[1].discard.push({id: 'od8', key: 'boss'});
  sT7.logs = [...sT5.logs.slice(-6), {turn: 6, text: '电电虫使用老大的指令。'}];
  tracker.observe({player: 0, observation: {state: sT7, knownDeckTop: {cards: []}}, decision: {id: '1:4', kind: 'action', candidates: []}});
  assert.equal(tracker.knownOppHand.boss, 1, 'Playing 1 of 2 known Boss copies must subtract exactly 1, never double-subtract');

  // Review Regression #2: Lillie reset + Pokégear reveals Boss + Earthen Vessel unlogged-discards Boss in SAME turn!
  // Boss MUST be subtracted via public discard delta even though Lillie reset happened earlier in the same turn!
  const sT9 = structuredClone(sT7);
  sT9.turn = 9;
  sT9.players[1].discard.push(
    {id: 'od9', key: 'lillie'},
    {id: 'od10', key: 'pokegear'},
    {id: 'od11', key: 'vessel'},
    {id: 'od12', key: 'boss'}, // Earthen Vessel cost discarded without a discard-name log!
  );
  sT9.logs = [
    ...sT7.logs.slice(-2),
    {turn: 8, text: '电电虫使用莉莉艾的决心。'},
    {turn: 8, text: '电电虫重新洗手并抽6张。'},
    {turn: 8, text: '电电虫使用宝可装置3.0。'},
    {turn: 8, text: '宝可装置3.0展示并加入手牌：老大的指令。'},
    {turn: 8, text: '电电虫使用大地容器。'},
    {turn: 8, text: '电电虫检索基本火能量，并洗牌。'},
  ];
  tracker.observe({player: 0, observation: {state: sT9, knownDeckTop: {cards: []}}, decision: {id: '1:5', kind: 'action', candidates: []}});
  assert.equal(tracker.knownOppHand.boss || 0, 0, 'Unlogged Earthen Vessel discard of Boss after Lillie MUST be subtracted');
  assert.equal(tracker.knownOppHand.fire, 1, 'Fire energy searched after Earthen Vessel MUST remain in knownOppHand');

  // Review Regression #2b: Alternate printing name constraint (knownOppHand has `munkidori`, archetype uses `munkidoriM2c`)
  const gholdengoDeck = DECKS.find(d => d.id === 'preset-gholdengo');
  assert.ok(gholdengoDeck && gholdengoDeck.list.munkidoriM2c === 1);
  const {deckList: sampledAlt} = sampleClosedOpponentDeck(
    {gimmighoul: 2, gholdengo: 2, genesect: 1},
    {munkidori: 1}, // Printed name 愿增猿 resolved to default key `munkidori`
    60,
    [gholdengoDeck],
    seededRng(42),
    {jitterSlots: 0},
  );
  assert.equal(
    (sampledAlt.munkidori || 0) + (sampledAlt.munkidoriM2c || 0),
    1,
    'Should satisfy 愿增猿 name constraint using archetype printing munkidoriM2c without injecting duplicate munkidori',
  );
});

test('Stage 10 minOwnDeckCounts: legally visible own-deck options never get prized across 30 seeds and do not double-count knownDeckTop', () => {
  const dragapultDeck = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  assert.ok(dragapultDeck);
  const oneOfKeys = Object.entries(dragapultDeck.list)
    .filter(([, n]) => n === 1)
    .map(([k]) => k)
    .slice(0, 4);
  assert.ok(oneOfKeys.length >= 3, 'Expected >=3 1-of cards in preset-selfdestruct-dragapult');

  const g = new Game(null, seededRandom(707));
  g.newGame(0, [dragapultDeck, DECKS[0]]);
  const s = visibleBattleState(g.s, 0);
  s.phase = 'play';
  s.turn = 4;
  s.players[0].hand = [];
  s.players[0].discard = [];
  const activeKey = Object.keys(dragapultDeck.list).find(k => CARDS[k]?.kind === 'pokemon' && CARDS[k]?.stage === 0 && dragapultDeck.list[k] >= 2);
  assert.ok(activeKey);
  s.players[0].active = {id: 'a0', stack: [{id: 'a0', key: activeKey}], energies: [], tool: null, damage: 0};
  s.players[0].bench = [];
  s.players[0].prizes = Array.from({length: 6}, () => ({hidden: true}));
  s.players[0].deck = Array.from({length: 53}, () => ({hidden: true}));

  const minOwnDeckCounts = Object.fromEntries(oneOfKeys.map(k => [k, 1]));
  const knownDeckTop = {cards: [{position: 1, key: oneOfKeys[0]}, {position: 2, key: oneOfKeys[1]}]};

  for (let seed = 1; seed <= 30; seed++) {
    const det = determinizeState(s, 0, {seed, knownDeckTop, minOwnDeckCounts});
    const deckKeys = det.state.players[0].deck.map(c => c.key);
    const prizeKeys = det.state.players[0].prizes.map(c => c.key);
    assert.equal(deckKeys.length, 53);
    assert.equal(prizeKeys.length, 6);
    assert.equal(deckKeys[0], oneOfKeys[0], `seed=${seed}: top[0] must match knownDeckTop[0]`);
    assert.equal(deckKeys[1], oneOfKeys[1], `seed=${seed}: top[1] must match knownDeckTop[1]`);
    for (const k of oneOfKeys) {
      assert.ok(deckKeys.includes(k), `seed=${seed}: pinned 1-of ${k} must remain in own.deck`);
      assert.ok(!prizeKeys.includes(k), `seed=${seed}: pinned 1-of ${k} must NEVER be placed in own.prizes`);
      assert.equal(deckKeys.filter(x => x === k).length, 1, `seed=${seed}: 1-of ${k} must not be duplicated`);
    }
  }
});

test('Stage 10 Determinize RNG consistency: 100 seeds match exact pre-change 4-shuffle stream when minOwnDeckCounts is absent/empty', () => {
  const dragapultDeck = DECKS.find(d => d.id === 'preset-selfdestruct-dragapult');
  const fireDeck = DECKS.find(d => d.id === 'preset-fire');
  assert.ok(dragapultDeck && fireDeck);

  const g = new Game(null, seededRandom(909));
  g.newGame(0, [dragapultDeck, fireDeck]);
  const s = visibleBattleState(g.s, 0);
  s.phase = 'play';
  s.turn = 4;
  s.players[0].hand = [];
  s.players[0].discard = [];
  const activeKey = Object.keys(dragapultDeck.list).find(k => CARDS[k]?.kind === 'pokemon' && CARDS[k]?.stage === 0 && dragapultDeck.list[k] >= 2);
  assert.ok(activeKey);
  s.players[0].active = {id: 'a0', stack: [{id: 'a0', key: activeKey}], energies: [], tool: null, damage: 0};
  s.players[0].bench = [];
  s.players[0].prizes = Array.from({length: 6}, () => ({hidden: true}));
  s.players[0].deck = Array.from({length: 53}, () => ({hidden: true}));

  const refShuffle = (arr, rng) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  };
  const ownPublic = countPublicCards(s, 0);
  const baseFreeKeys = [];
  for (const k of Object.keys(dragapultDeck.list).sort()) {
    const rem = Math.max(0, dragapultDeck.list[k] - (ownPublic[k] || 0));
    for (let i = 0; i < rem; i++) baseFreeKeys.push(k);
  }

  for (let seed = 1; seed <= 100; seed++) {
    const detOmitted = determinizeState(s, 0, {seed});
    const detNull = determinizeState(s, 0, {seed, minOwnDeckCounts: null});
    const detEmpty = determinizeState(s, 0, {seed, minOwnDeckCounts: {}});

    // 1. Omitted, null, and {} must be bit-for-bit identical across all hidden zones (own + opp)
    for (const [label, other] of [['null', detNull], ['empty', detEmpty]]) {
      assert.deepEqual(other.state.players[0].deck.map(c => c.key), detOmitted.state.players[0].deck.map(c => c.key), `seed=${seed} (${label}): own.deck drift`);
      assert.deepEqual(other.state.players[0].prizes.map(c => c.key), detOmitted.state.players[0].prizes.map(c => c.key), `seed=${seed} (${label}): own.prizes drift`);
      assert.deepEqual(other.state.players[1].hand.map(c => c.key), detOmitted.state.players[1].hand.map(c => c.key), `seed=${seed} (${label}): opp.hand drift`);
      assert.deepEqual(other.state.players[1].prizes.map(c => c.key), detOmitted.state.players[1].prizes.map(c => c.key), `seed=${seed} (${label}): opp.prizes drift`);
      assert.deepEqual(other.state.players[1].deck.map(c => c.key), detOmitted.state.players[1].deck.map(c => c.key), `seed=${seed} (${label}): opp.deck drift`);
    }

    // 2. Exact pre-change 4-shuffle RNG sequence guard (catches any extra shuffleInPlace immediately!)
    const rng = seededRng(seed);
    const freePool = [...baseFreeKeys];
    const forcedDeck = [];
    const ownPrizes = [];
    refShuffle(freePool, rng);
    while (ownPrizes.length < 6 && freePool.length > 0) ownPrizes.push(freePool.pop());
    refShuffle(forcedDeck, rng);
    refShuffle(ownPrizes, rng);
    const deckTail = [...forcedDeck, ...freePool];
    refShuffle(deckTail, rng);

    assert.deepEqual(
      detOmitted.state.players[0].prizes.map(c => c.key),
      ownPrizes,
      `seed=${seed}: own.prizes diverged from exact pre-change 4-shuffle RNG sequence`,
    );
    assert.deepEqual(
      detOmitted.state.players[0].deck.map(c => c.key),
      deckTail.slice(0, 53),
      `seed=${seed}: own.deck diverged from exact pre-change 4-shuffle RNG sequence`,
    );
  }
});

test('Stage 9.0 Regression #5: stale knownOppHand pushing oppPublic+knownOppHand > 4 copies or > 1 ACE SPEC never fails validateDeck', () => {
  const all19 = loadAll19Decks();
  // Exact production crash: 4x nZoroark already public (board+discard) + 1 stale nZoroark in knownOppHand (4+1=5!)
  // PLUS 1x ACE SPEC public (`secretbox`) + 1 stale ACE SPEC (`prime`) in knownOppHand!
  const oppPublic = {nZoroark: 4, nZorua: 4, secretbox: 1};
  const staleKnownOppHand = {nZoroark: 2, prime: 1, iono: 5};
  for (let s = 1; s <= 500; s++) {
    const {deckList} = sampleClosedOpponentDeck(oppPublic, staleKnownOppHand, 60, all19, seededRng(s * 7919), {jitterSlots: 4});
    const res = validateDeck({name: 'sim', list: deckList});
    assert.ok(res.valid, `Seed ${s} produced illegal deck: ${res.errors.join('; ')}`);
    assert.ok((deckList.nZoroark || 0) <= 4, `Seed ${s}: nZoroark exceeded 4 copies (${deckList.nZoroark})`);
    assert.ok((deckList.iono || 0) <= 4, `Seed ${s}: iono exceeded 4 copies (${deckList.iono})`);
    assert.equal(deckList.secretbox, 1, `Seed ${s}: public ACE SPEC secretbox must be preserved`);
    assert.equal(deckList.prime || 0, 0, `Seed ${s}: stale second ACE SPEC must be clamped out`);
  }
});
