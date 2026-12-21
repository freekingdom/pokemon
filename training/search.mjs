/**
 * Standalone read-only within-turn deterministic lightweight search + Value Network evaluation.
 *
 * Design invariants:
 * 1. Zero hidden-information cheating: every simulated Game is initialized strictly from
 *    visibleBattleState(state, seat) — opponent hand, both decks, and face-down prizes
 *    never retain real card keys inside search rollouts.
 * 2. Zero production engine / checkpoint mutation: uses dist/engine.js read-only copies
 *    and PPOClient's stateless scoreBatch / valueBatch RPCs.
 * 3. Deterministic coin-flip conservatism: sim.rng returns 0.99 (tails) so search never
 *    gambles on lucky coin flips and stays 100% reproducible.
 */
import {Game, def, top, inPlay, ActionCancelled} from '../dist/engine.js';
import {visibleBattleState, legalBattleActions} from '../dist/battle-records.js';
import {fallbackAnswer as rawFallbackAnswer, numericChoiceValue, validAnswer} from '../server/ai-policy.mjs';

function fallbackAnswer(g, seat, spec, context = null) {
  if (spec.hidden) {
    const n = Math.min(spec.max, Math.max(spec.min, spec.options.length ? 1 : 0));
    const ids = spec.options.slice(0, n).map(o => o.id);
    if (validAnswer(spec, ids)) return ids;
  }
  try {
    return rawFallbackAnswer(g, seat, spec, context);
  } catch {
    if (spec.energyCost !== undefined) {
      const states = new Map([['0:0', {total: 0, ids: []}]]);
      for (const o of spec.options) {
        for (const state of [...states.values()]) {
          if (state.ids.length >= spec.max) continue;
          const total = state.total + (o.energyUnits || 0);
          const ids = [...state.ids, o.id];
          const key = `${total}:${ids.length}`;
          if (!states.has(key)) states.set(key, {total, ids});
        }
      }
      const found = [...states.values()]
        .filter(s => validAnswer(spec, s.ids))
        .sort((a, b) => a.total - b.total || a.ids.length - b.ids.length)[0];
      if (found) return found.ids;
    }
    const n = Math.min(spec.max, Math.max(spec.min, spec.options.length ? 1 : 0));
    const ids = spec.options.slice(0, n).map(o => o.id);
    if (validAnswer(spec, ids)) return ids;
    throw Error('没有合法的选择组合。');
  }
}
import {trainingFieldFacts} from './features.mjs';
import {trainingActionFacts, trainingChoiceFacts, trainingResourceFacts} from './decision-facts.mjs';

const HIDDEN_PREFIX = '__h_';
// Non-basic, non-energy, non-pokemon placeholder purely so engine.js def(card).name
// never crashes when moving hidden deck/prize stubs during simulation.
// Stripped back to {hidden: true} before every neural-network encoding.
const HIDDEN_STUB_KEY = 'pokegear';

const DETERMINISTIC_TRAINERS = new Set([
  'briar', 'glassTrumpet', 'energySwitch', 'switch', 'energyRetrieval',
  'palPad', 'nPP', 'superretrieval', 'enhancedHammer', 'candy',
  'boss', 'catcher', 'prime', 'rod', 'lana', 'stretcher',
  'picnic', 'blackbelt', 'kieran', 'turo',
]);

const DECK_SEARCH_EVOLVE_ABILITIES = new Set(['infernal', 'punk', 'jewelSearch']);

const DETERMINISTIC_ABILITIES = new Set([
  'cursedBlast', 'adrena', 'psychicEmbrace', 'subjugatingChains', 'hyperBlower',
]);

const STOCHASTIC_ATTACK_EFFECTS = new Set([
  'tm', 'turbo', 'family', 'joltCharge', 'friend', 'messenger',
  'burningCharge', 'charmVoice', 'millOne', 'tripleStab', 'whirlpool',
  'discardDraw6',
]);

// Effects whose damage/KO cannot be determined from opponent's public board alone
// (hand-dependent damage or zero-damage deck search).
const UNPREDICTABLE_OPP_ATTACK_EFFECTS = new Set([
  'tm', 'turbo', 'family', 'joltCharge', 'friend', 'messenger',
  'burningCharge', 'makeRain', 'bellowingThunder', 'whirlpool',
]);

const COUNTER_OR_BENCH_ATTACK_EFFECTS = new Set([
  'phantom', 'hexHurl', 'shadowbullet', 'torrentialPump', 'fireCannon', 'bench30',
]);

const BRANCHING_CHOICE_ACTIONS = new Set([
  'retreat', 'switch', 'boss', 'catcher', 'prime', 'kieran', 'turo',
  'cursedBlast', 'adrena', 'energy', 'energySwitch', 'nPP', 'glassTrumpet',
  'stretcher', 'energyRetrieval', 'enhancedHammer',
]);

export function sanitizeStateForSearch(rawState, seat) {
  const s = visibleBattleState({...rawState, logs: []}, seat);
  for (let i = 0; i < s.players.length; i++) {
    const p = s.players[i];
    p.deck = p.deck.map((_, k) => ({id: `${HIDDEN_PREFIX}d_${i}_${k}`, key: HIDDEN_STUB_KEY, hidden: true}));
    p.prizes = p.prizes.map((_, k) => ({id: `${HIDDEN_PREFIX}p_${i}_${k}`, key: HIDDEN_STUB_KEY, hidden: true}));
    if (i !== seat) {
      p.hand = p.hand.map((_, k) => ({id: `${HIDDEN_PREFIX}h_${i}_${k}`, key: HIDDEN_STUB_KEY, hidden: true}));
    } else {
      // Preserve any already-hidden card stub in own hand without leaking a fake key.
      p.hand = p.hand.map((c, k) => (c?.hidden || !c?.key)
        ? {id: c?.id || `${HIDDEN_PREFIX}oh_${i}_${k}`, key: HIDDEN_STUB_KEY, hidden: true}
        : c);
    }
  }
  return s;
}

class TrackedGame extends Game {
  constructor(state, coinOutcomes = null) {
    let coinIdx = 0;
    let inShuffle = false;
    let coinFlips = 0;
    super(state, () => {
      if (inShuffle) return 0.99;
      coinFlips++;
      const idx = coinIdx++;
      return coinOutcomes && idx < coinOutcomes.length ? coinOutcomes[idx] : 0.99;
    });
    this._getCoinFlips = () => coinFlips;
    this._setInShuffle = v => { inShuffle = v; };
  }

  shuffle(a) {
    this._setInShuffle(true);
    try {
      return super.shuffle(a);
    } finally {
      this._setInShuffle(false);
    }
  }

  getCoinFlips() {
    return this._getCoinFlips();
  }
}

function seedDeckKnowledge(sim, seat, knownDeckTop) {
  if (!knownDeckTop) return;
  // Support raw DeckKnowledge.seats array (internal propagation) OR public DeckKnowledge.facts(seat) object/array.
  if (Array.isArray(knownDeckTop) && knownDeckTop.length === 2 && knownDeckTop[0]?.cards && knownDeckTop[1]?.cards) {
    sim.deckKnowledge.seats = structuredClone(knownDeckTop);
    return;
  }
  const cards = Array.isArray(knownDeckTop)
    ? knownDeckTop
    : Array.isArray(knownDeckTop.cards)
      ? knownDeckTop.cards
      : [];
  const ordered = [...cards]
    .filter(c => c && c.key)
    .sort((a, b) => (a.position ?? 0) - (b.position ?? 0));
  sim.deckKnowledge.seats[seat] = {
    cards: ordered.map((c, i) => ({id: c.id || `__known_top_${seat}_${i}`, key: c.key})),
    lastChange: knownDeckTop.lastChange ? {...knownDeckTop.lastChange} : null,
  };
}

function makeSim(sanitizedState, coinOutcomes = null, {knownDeckTop = null, seat = 0} = {}) {
  // Deterministic conservative RNG (0.99 => tails on coin flips by default),
  // while separately tracking non-shuffle coin-flip RNG calls.
  const sim = new TrackedGame(structuredClone(sanitizedState), coinOutcomes);
  if (knownDeckTop) seedDeckKnowledge(sim, seat, knownDeckTop);
  return sim;
}

function cleanStateForPacket(rawState, seat) {
  const s = visibleBattleState({...rawState, logs: []}, seat);
  for (const p of s.players) {
    p.hand = p.hand.map(c => (c?.hidden || c?.id?.startsWith?.(HIDDEN_PREFIX))
      ? {id: c.id || `${HIDDEN_PREFIX}card`, hidden: true}
      : c);
    p.discard = p.discard.map(c => (c?.hidden || c?.id?.startsWith?.(HIDDEN_PREFIX))
      ? {id: c.id || `${HIDDEN_PREFIX}card`, hidden: true}
      : c);
  }
  return s;
}

function actionFeature(g, seat, a) {
  const c = g.p(seat).hand.find(x => x.id === a.id);
  const m = [g.p(seat).active, ...g.p(seat).bench].filter(Boolean).find(x => x.id === a.id);
  return {
    type: a.type,
    ...(a.id ? {sourceId: a.id} : {}),
    ...(c ? {cardKey: c.key} : m ? {cardKey: m.stack.at(-1).key} : {}),
    ...Object.fromEntries(['index', 'copyIndex', 'nightId'].filter(k => a[k] !== undefined).map(k => [k, a[k]])),
  };
}

export function legalSearchActions(g, seat) {
  return legalBattleActions(g, seat).filter(a => {
    if (a.type === 'concede') return false;
    if (a.id && String(a.id).startsWith(HIDDEN_PREFIX)) return false;
    return true;
  });
}

export function buildSearchPacket(g, seat, {
  actions = null,
  pendingSpec = null,
  context = null,
  episode = 0,
  steps = 0,
  decisionIndex = 0,
  valueOnly = false,
} = {}) {
  const s = g.s;
  const terminated = s.phase === 'finished';
  const state = cleanStateForPacket(s, seat);
  const rewards = terminated ? [0, 1].map(i => (s.winner === 'tie' ? 0 : s.winner === i ? 1 : -1)) : [0, 0];
  const base = {
    episode,
    steps,
    player: seat,
    observation: {
      state,
      knownDeckTop: g.deckKnowledge.facts(seat),
      fieldFacts: trainingFieldFacts(g, seat),
    },
    rewards,
    terminated,
    truncated: false,
    info: {
      seed: 0,
      first: s.first,
      reason: terminated ? (s.reason || '') : '',
      winner: terminated ? s.winner : null,
      ...(context?.seat === seat ? {actionContext: structuredClone(context)} : {}),
    },
  };
  if (valueOnly || terminated) {
    return {packet: {...base, decision: null}};
  }
  const decisionId = `${episode}:${decisionIndex}`;
  if (pendingSpec) {
    const spec = pendingSpec;
    const ordered = [...spec.options];
    if (!spec.view && !spec.hidden && ordered.every(o => o.card?.key && !o.mon)) {
      ordered.sort((a, b) => a.card.key.localeCompare(b.card.key) || a.id.localeCompare(b.id));
    }
    const facts = trainingChoiceFacts(g, seat, spec, context);
    const resource = trainingResourceFacts(g, seat, spec, context);
    const options = ordered.map((o, i) => {
      if (spec.hidden) return {id: `o${i}`, card: {hidden: true}};
      const projections = facts?.options.filter(f => {
        if (facts.kind === 'attack_choice') return f.optionId === o.id;
        if (o.mon) return f.targetId === o.mon.id;
        if (facts.kind === 'switch') return f.mode === o.id;
        if (facts.kind === 'recovery') return f.recoveryId === o.id;
        return f.evolutionCardKey && f.evolutionCardKey === o.card?.key;
      });
      return {
        ...structuredClone(o),
        id: `o${i}`,
        ...(numericChoiceValue(o) !== null ? {value: numericChoiceValue(o)} : {}),
        ...(projections?.length ? {ruleFacts: {kind: facts.kind, options: projections}} : {}),
      };
    });
    const choice = {
      title: spec.title,
      ...(resource ? {resource} : {}),
      min: spec.min,
      max: spec.max,
      ...(spec.energyCost !== undefined ? {energyCost: spec.energyCost} : {}),
      ...(spec.view ? {view: structuredClone(spec.view)} : {}),
      options,
    };
    const allowedOperations = ['select', ...(spec.canCancel ? ['cancel'] : []), ...(spec.backLabel ? ['back'] : [])];
    return {
      packet: {...base, decision: {id: decisionId, kind: 'choice', choice, allowedOperations}},
      ordered,
    };
  }
  const list = actions ?? legalSearchActions(g, seat);
  const cache = new Map();
  const candidates = list.map((a, i) => {
    const features = actionFeature(g, seat, a);
    const key = a.type === 'play' ? `play:${features.cardKey}` : JSON.stringify(a);
    if (!cache.has(key)) cache.set(key, trainingActionFacts(g, seat, a));
    const facts = cache.get(key);
    return {id: `a${i}`, action: structuredClone(a), features: {...features, ...(facts ? {ruleFacts: facts} : {})}};
  });
  return {
    packet: {...base, decision: {id: decisionId, kind: 'action', candidates}},
    candidates,
  };
}

export function isDeterministicAction(g, seat, action) {
  if (!action) return false;
  if (action.type === 'end' || action.type === 'retreat') return true;
  if (action.type === 'concede' || action.type === 'ready' || action.type === 'setupReturn') return false;
  const p = g.p(seat);
  if (action.type === 'stadium') {
    return g.s.stadium?.card.key === 'levincia';
  }
  if (action.type === 'ability') {
    const m = inPlay(p).find(x => x.id === action.id);
    if (!m) return false;
    return DETERMINISTIC_ABILITIES.has(g.abilityEffect(m));
  }
  if (action.type === 'attack') {
    if (!p.active || p.active.status === 'confused') return false;
    const atk = g.attackFor(action.index, action.copyIndex ?? null, action.nightId ?? null);
    if (!atk) return false;
    if (STOCHASTIC_ATTACK_EFFECTS.has(atk.effect)) return false;
    return true;
  }
  if (action.type === 'play') {
    const card = p.hand.find(c => c.id === action.id);
    if (!card || card.hidden) return false;
    const c = def(card);
    if (c.kind === 'energy' || c.kind === 'tool' || c.kind === 'stadium') return true;
    if (c.kind === 'pokemon') {
      if (!c.stage) return true;
      return !DECK_SEARCH_EVOLVE_ABILITIES.has(c.ability?.effect);
    }
    if (card.key === 'candy') {
      // Candy is deterministic unless evolving a deck-search Stage 2 (charizard / grimmsnarl).
      const evos = p.hand.filter(h => !h.hidden && inPlay(p).some(m => g.canCandy(m, h)));
      return evos.length > 0 && evos.every(h => !DECK_SEARCH_EVOLVE_ABILITIES.has(def(h).ability?.effect));
    }
    return DETERMINISTIC_TRAINERS.has(card.key);
  }
  return false;
}

export function describeActionShort(g, seat, action) {
  if (!action) return 'none';
  const p = g.p(seat);
  if (action.type === 'end') return 'end';
  if (action.type === 'retreat') return 'retreat';
  if (action.type === 'stadium') return `stadium:${g.s.stadium?.card.key || '?'}`;
  if (action.type === 'play') {
    const c = p.hand.find(x => x.id === action.id);
    return `play:${c?.key || action.id}`;
  }
  if (action.type === 'ability') {
    const m = inPlay(p).find(x => x.id === action.id);
    return `ability:${m ? top(m).key : action.id}(${m ? g.abilityEffect(m) : '?'})`;
  }
  if (action.type === 'attack') {
    const atk = g.attackFor(action.index, action.copyIndex ?? null, action.nightId ?? null);
    const suffix = action.copyIndex !== undefined ? `[copy:${action.copyIndex}]` : action.nightId ? `[night:${action.nightId}]` : '';
    return `attack:${atk?.name || action.index}${suffix}`;
  }
  return action.type;
}

function actionChoiceKind(g, seat, action) {
  if (action.type === 'retreat') return 'retreat';
  if (action.type === 'ability') {
    const m = inPlay(g.p(seat)).find(x => x.id === action.id);
    return m ? g.abilityEffect(m) : null;
  }
  if (action.type === 'play') {
    const c = g.p(seat).hand.find(x => x.id === action.id);
    if (!c) return null;
    const d = def(c);
    if (d.kind === 'energy') return 'energy';
    return c.key;
  }
  return null;
}

function canMonAttackNow(g, seat, m) {
  if (!m) return false;
  const p = g.p(seat);
  if (p.turns === 1 && g.s.current === g.s.first) return false;
  if (m.attackBlockedTurn === g.s.turn) return false;
  const attacks = [...top(m).attacks];
  const ta = g.toolAttack(m);
  if (ta) attacks.push(ta);
  return attacks.some(a => g.energyOK(m, g.attackCost(m, a)));
}

function tacticalChoiceOptionIds(g, seat, action, spec) {
  const kind = actionChoiceKind(g, seat, action);
  const extra = [];
  if (kind === 'retreat' || kind === 'switch') {
    // Always consider bench Pokemon that can attack right now (e.g. 0-energy Bloodmoon).
    for (const o of spec.options) {
      if (o.mon && canMonAttackNow(g, seat, o.mon)) extra.push(o.id);
    }
  } else if (kind === 'cursedBlast') {
    // Always consider opponent's active Pokemon (primary combo target with active attack!)
    // plus lowest-HP KO bench target and highest-HP damaged/ex target.
    const opp = g.p(1 - seat);
    if (opp.active && spec.options.some(o => o.id === opp.active.id)) {
      extra.push(opp.active.id);
    }
    const koBench = spec.options
      .filter(o => o.mon && o.mon.id !== opp.active?.id && g.maxHP(o.mon) - o.mon.damage <= 130)
      .sort((a, b) => (top(b.mon).ex ? 1 : 0) - (top(a.mon).ex ? 1 : 0) || (g.maxHP(a.mon) - a.mon.damage) - (g.maxHP(b.mon) - b.mon.damage));
    if (koBench.length) extra.push(koBench[0].id);
  } else if (kind === 'boss' || kind === 'catcher' || kind === 'prime') {
    // Consider lowest remaining HP and highest prize (ex) bench targets.
    const oppBench = spec.options.filter(o => o.mon && g.owner(o.mon) === 1 - seat);
    if (oppBench.length) {
      const sorted = [...oppBench].sort((a, b) => (g.maxHP(a.mon) - a.mon.damage) - (g.maxHP(b.mon) - b.mon.damage));
      extra.push(sorted[0].id);
      const exTarget = sorted.find(o => top(o.mon).ex);
      if (exTarget) extra.push(exTarget.id);
    }
  } else if (kind === 'energy') {
    // Consider active and any bench Pokemon that becomes attack-ready with this energy.
    const p = g.p(seat);
    for (const o of spec.options) {
      if (!o.mon) continue;
      if (o.mon.id === p.active?.id) extra.push(o.id);
    }
  }
  return extra;
}

function tacticalRootAnchors(g, seat, actions) {
  const p = g.p(seat);
  const benchFullNext = p.bench.length >= g.benchLimit(p) - 1;
  const anchors = [];
  for (const a of actions) {
    if (!isDeterministicAction(g, seat, a)) continue;
    if (a.type === 'end' || a.type === 'attack' || a.type === 'retreat') {
      anchors.push(a);
      continue;
    }
    if (a.type === 'ability') {
      const m = inPlay(p).find(x => x.id === a.id);
      const eff = m ? g.abilityEffect(m) : null;
      if (eff === 'cursedBlast' || eff === 'adrena' || eff === 'subjugatingChains') anchors.push(a);
      continue;
    }
    if (a.type === 'play') {
      const card = p.hand.find(c => c.id === a.id);
      if (!card) continue;
      const d = def(card);
      if (d.kind === 'energy') {
        anchors.push(a);
      } else if (d.kind === 'pokemon' && !d.stage) {
        // Basic Pokemon that can immediately attack (e.g. Bloodmoon) or when bench has 1 slot left.
        const mockMon = g.makeMon(card);
        const instantAtk = d.attacks.some(atk => g.energyOK(mockMon, g.attackCost(mockMon, atk)));
        if (instantAtk || benchFullNext) anchors.push(a);
      } else if (['boss', 'catcher', 'prime', 'switch', 'kieran', 'blackbelt', 'briar'].includes(card.key)) {
        anchors.push(a);
      }
    }
  }
  return anchors;
}

export function actionEqual(a, b) {
  if (!a || !b) return false;
  return a.type === b.type
    && (a.id ?? null) === (b.id ?? null)
    && (a.index ?? null) === (b.index ?? null)
    && (a.copyIndex ?? null) === (b.copyIndex ?? null)
    && (a.nightId ?? null) === (b.nightId ?? null);
}

function dedupeActions(actions) {
  const out = [];
  const seen = new Set();
  for (const a of actions) {
    const k = JSON.stringify([a.type, a.id ?? null, a.index ?? null, a.copyIndex ?? null, a.nightId ?? null]);
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(a);
  }
  return out;
}

function dedupePlaySameCard(g, seat, actions) {
  // Multiple copies of the identical card in hand (e.g. 2x psychic energy) produce identical transitions.
  const p = g.p(seat);
  const seenCardKey = new Set();
  return actions.filter(a => {
    if (a.type !== 'play') return true;
    const c = p.hand.find(x => x.id === a.id);
    if (!c) return true;
    if (seenCardKey.has(c.key)) return false;
    seenCardKey.add(c.key);
    return true;
  });
}

function selectActionsToExpand(g, seat, candidates, policyScores, {limit, includeAnchors = true}) {
  const probById = new Map();
  for (const item of policyScores?.candidates || []) {
    if (item.kind === 'action') probById.set(item.id, item.probability);
  }
  const detCandidates = candidates
    .map(c => ({action: c.action, id: c.id, prob: probById.get(c.id) ?? 0}))
    .filter(x => isDeterministicAction(g, seat, x.action))
    .sort((a, b) => b.prob - a.prob);

  const picked = [];
  const pickedActions = [];
  const addItem = item => {
    if (pickedActions.some(a => actionEqual(a, item.action))) return;
    picked.push(item);
    pickedActions.push(item.action);
  };

  // Dedupe identical card keys among play actions while preserving highest-prob copy.
  const dedupedDet = [];
  const seenPlayKey = new Set();
  const hand = g.p(seat).hand;
  for (const item of detCandidates) {
    if (item.action.type === 'play') {
      const c = hand.find(x => x.id === item.action.id);
      if (c) {
        if (seenPlayKey.has(c.key)) continue;
        seenPlayKey.add(c.key);
      }
    }
    dedupedDet.push(item);
  }

  for (const item of dedupedDet.slice(0, limit)) addItem(item);

  if (includeAnchors) {
    const anchors = dedupePlaySameCard(g, seat, tacticalRootAnchors(g, seat, dedupedDet.map(x => x.action)));
    for (const anc of anchors) {
      const found = dedupedDet.find(x => actionEqual(x.action, anc));
      if (found) addItem(found);
    }
  }
  return picked;
}

/**
 * Expand one deterministic action from `baseState`, optionally branching on single-target
 * choice prompts (e.g. retreat target, cursedBlast target, boss target, energy target).
 * Returns an array of `{state, choiceLabels, choiceIds, hadNonTrivialOppChoice}` outcomes.
 */
async function expandAction(baseState, seat, action, ppoClient, {
  choiceBranchWidth = 3,
  maxChoiceBranches = 4,
  maxSimulations = Infinity,
  knownDeckTop = null,
  roomId = null,
  signal = null,
  stats,
}) {
  const outcomes = [];
  const queue = [{prefix: [], labels: []}];
  const baseSim = makeSim(baseState, null, {knownDeckTop, seat});
  const choiceKind = actionChoiceKind(baseSim, seat, action);
  const allowBranch = BRANCHING_CHOICE_ACTIONS.has(choiceKind);
  let decisionSeq = 0;

  while (queue.length && outcomes.length < maxChoiceBranches && stats.simulations < maxSimulations) {
    const job = queue.shift();
    const sim = makeSim(baseState, null, {knownDeckTop, seat});
    const context = {
      seat,
      action,
      selections: [],
      decisionIndex: 0,
      cardId: action.type === 'play' ? action.id : null,
      cardKey: sim.p(seat).hand.find(c => c.id === action.id)?.key
        || inPlay(sim.p(seat)).find(m => m.id === action.id)?.stack.at(-1).key,
    };
    const labels = [...job.labels];
    const rawChoicePath = [];
    // Complete history of non-mandatory, non-hidden choice steps for accurate multi-stage prefix replay
    // (e.g. Glass Trumpet: step 1 multi-select bench -> step 2 single-select energy).
    const prefixHistory = [];
    let stepIdx = 0;
    let branchedHere = false;
    let hadNonTrivialOppChoice = false;

    const choose = async spec => {
      // Opponent choices (e.g. promotion after KO, expShare, hyperBlower): deterministic fallback.
      // Track whenever opponent had >=2 legal choices so forced-win claims can be adversarially verified.
      if (spec.owner !== seat) {
        if (!spec.hidden && (spec.options.length > spec.min || spec.min !== spec.max)) {
          hadNonTrivialOppChoice = true;
        }
        return fallbackAnswer(sim, spec.owner, spec, null);
      }
      // Hidden prize picks are symmetric; pick first N directly.
      if (spec.hidden) {
        return spec.options.slice(0, spec.min).map(o => o.id);
      }
      // Unique mandatory choice (or 0-cost retreat payment).
      if (spec.energyCost === 0 && spec.min === 0) {
        rawChoicePath.push([]);
        return [];
      }
      if (spec.min === spec.max && spec.options.length === spec.min) {
        const chosenIds = spec.options.map(o => o.id);
        rawChoicePath.push(chosenIds);
        recordSelection(context, spec, chosenIds);
        return chosenIds;
      }

      // Replay prefix if this job is an enqueued branch.
      if (stepIdx < job.prefix.length) {
        const chosenIds = job.prefix[stepIdx++];
        prefixHistory.push(chosenIds);
        rawChoicePath.push(chosenIds);
        recordSelection(context, spec, chosenIds);
        return chosenIds;
      }

      // Query PPO policy for this choice prompt.
      const built = buildSearchPacket(sim, seat, {
        pendingSpec: spec,
        context,
        decisionIndex: ++decisionSeq,
      });
      stats.batchesCalled++;
      const res = await ppoClient.scoreBatch([built.packet], {
        roomId,
        deterministic: true,
        topK: 0,
        resolve: true,
        ...(signal ? {signal} : {}),
      });
      const item = res.results[0];

      // Decide whether to branch on single-target choices (first branching prompt per job).
      if (
        allowBranch
        && !branchedHere
        && spec.min === 1
        && spec.max === 1
        && !spec.view
        && spec.options.length > 1
        && queue.length + outcomes.length + 1 < maxChoiceBranches
      ) {
        branchedHere = true;
        const optCands = (item.candidates || [])
          .filter(c => c.kind === 'option')
          .sort((a, b) => b.probability - a.probability);

        const candidateRawIds = [];
        // Keep Policy top-1 first, then inject tactical choice anchors, then remaining Policy top-K.
        if (optCands.length > 0) {
          const oi0 = Number(String(optCands[0].id).slice(1));
          const raw0 = built.ordered[oi0];
          if (raw0) candidateRawIds.push(raw0.id);
        }
        for (const tid of tacticalChoiceOptionIds(sim, seat, action, spec)) {
          if (!candidateRawIds.includes(tid)) candidateRawIds.push(tid);
        }
        for (const c of optCands.slice(1, choiceBranchWidth)) {
          const oi = Number(String(c.id).slice(1));
          const rawOpt = built.ordered[oi];
          if (rawOpt && !candidateRawIds.includes(rawOpt.id)) candidateRawIds.push(rawOpt.id);
        }
        const limitedIds = candidateRawIds.slice(0, maxChoiceBranches);
        if (limitedIds.length > 0) {
          const firstId = limitedIds[0];
          const firstOpt = spec.options.find(o => o.id === firstId);
          for (const altId of limitedIds.slice(1)) {
            if (queue.length + outcomes.length + 1 >= maxChoiceBranches) break;
            const altOpt = spec.options.find(o => o.id === altId);
            queue.push({
              prefix: [...prefixHistory, [altId]],
              labels: [...labels, altOpt?.label || altId],
            });
          }
          labels.push(firstOpt?.label || firstId);
          stepIdx++;
          prefixHistory.push([firstId]);
          rawChoicePath.push([firstId]);
          recordSelection(context, spec, [firstId]);
          return [firstId];
        }
      }

      // Convert policy selection (`o0`, `o1`, ...) back to raw engine option IDs.
      const sel = item.selection;
      let rawIds = null;
      if (sel?.operation === 'select' && Array.isArray(sel.ids)) {
        rawIds = sel.ids.map(oid => {
          const oi = Number(String(oid).slice(1));
          return built.ordered[oi]?.id;
        }).filter(Boolean);
      }
      if (!rawIds || rawIds.length < spec.min || rawIds.length > spec.max) {
        rawIds = fallbackAnswer(sim, seat, spec, context);
      }
      const chosenLabels = rawIds.map(id => spec.options.find(o => o.id === id)?.label || id);
      labels.push(chosenLabels.join('+'));
      stepIdx++;
      prefixHistory.push(rawIds);
      rawChoicePath.push(rawIds);
      recordSelection(context, spec, rawIds);
      return rawIds;
    };

    try {
      stats.simulations++;
      stats.searchSimulations++;
      await sim.act(action, choose);
      outcomes.push({
        state: sim.s,
        deckKnowledge: structuredClone(sim.deckKnowledge.seats),
        choiceLabels: labels,
        choiceIds: rawChoicePath,
        hadNonTrivialOppChoice,
        hadCoinFlip: sim.getCoinFlips() > 0,
      });
    } catch (err) {
      if (!(err instanceof ActionCancelled)) {
        stats.errors++;
      }
    }
  }
  return outcomes;
}

function recordSelection(context, spec, ids) {
  const chosen = ids.map(id => spec.options.find(o => o.id === id)).filter(Boolean);
  context.selections.push({
    title: spec.title,
    cards: chosen.filter(o => o.card?.key && !o.mon).map(o => o.card.key),
    targets: chosen.filter(o => o.mon).map(o => ({id: o.mon.id, cardKey: top(o.mon).key})),
  });
}

const HAND_WIPE_STOCHASTIC = new Set(['research', 'lillie', 'iono', 'judge', 'stamp']);
const BENCH_FILLING_STOCHASTIC = new Set(['nest', 'poffin']);
const DRAW_ENGINE_ABILITIES = new Set([
  'coinBonus', 'recon', 'flip', 'restart', 'tandem', 'metalSignal', 'quick', 'groove',
  'trade', 'tealDance', 'fanCall', 'squawk', 'attract', 'jewelSearch', 'infernal', 'punk',
]);

function unlocksDrawEngine(g, seat, action) {
  if (!action || action.type !== 'play') return false;
  const c = g.p(seat).hand.find(x => x.id === action.id);
  if (!c) return false;
  const d = def(c);
  if (d.kind === 'pokemon' && DRAW_ENGINE_ABILITIES.has(d.ability?.effect)) return true;
  if (c.key === 'stretcher' || c.key === 'superretrieval' || c.key === 'energyRetrieval') return true;
  return false;
}

function stochasticConflictsWithLine(g, seat, policyAction, bestLine) {
  if (!policyAction || !bestLine) return false;
  const p = g.p(seat);
  const lastBenchSlot = p.bench.length >= g.benchLimit(p) - 1;
  const linePlaysBasicToBench = bestLine.rootAction?.type === 'play'
    && (() => {
      const c = p.hand.find(x => x.id === bestLine.rootAction.id);
      return Boolean(c && def(c).kind === 'pokemon' && !def(c).stage);
    })();
  const lineUsesHandCard = bestLine.rootAction?.type === 'play';

  // Case 1: Bench-filling search on the LAST bench slot blocks playing a Basic from hand (e.g. Joltik T8 Bloodmoon).
  if (lastBenchSlot && linePlaysBasicToBench) {
    if (policyAction.type === 'stadium' && g.s.stadium?.card.key === 'artazon') return true;
    if (policyAction.type === 'ability') {
      const m = inPlay(p).find(x => x.id === policyAction.id);
      if (m && g.abilityEffect(m) === 'tandem') return true;
    }
    if (policyAction.type === 'play') {
      const c = p.hand.find(x => x.id === policyAction.id);
      if (c && BENCH_FILLING_STOCHASTIC.has(c.key)) return true;
    }
  }

  // Case 2: Hand-wiping draw (Research/Lillie/Iono/Judge/Stamp/Squawk) destroys a hand-card combo
  // that already yields a prize KO this turn.
  if (lineUsesHandCard && bestLine.prizesTaken > 0) {
    if (policyAction.type === 'ability') {
      const m = inPlay(p).find(x => x.id === policyAction.id);
      if (m && g.abilityEffect(m) === 'squawk') return true;
    }
    if (policyAction.type === 'play') {
      const c = p.hand.find(x => x.id === policyAction.id);
      if (c && HAND_WIPE_STOCHASTIC.has(c.key)) return true;
    }
  }
  return false;
}

async function closeLeafToEndTurn(leaf, seat, {
  stats = null,
  maxSimulations = Infinity,
  baseOwnPrizes = null,
  baseOppPrizes = null,
} = {}) {
  if (leaf.state.phase === 'finished' || leaf.state.current !== seat) return true;
  if (stats && stats.simulations >= maxSimulations) return false;
  const sim = makeSim(leaf.state, null, {knownDeckTop: leaf.deckKnowledge, seat});
  try {
    if (stats) {
      stats.simulations++;
      stats.closeSimulations++;
    }
    await sim.act({type: 'end'}, async spec => {
      if (spec.owner !== seat) {
        if (!spec.hidden && (spec.options.length > spec.min || spec.min !== spec.max)) {
          leaf.hadNonTrivialOppChoice = true;
        }
        return fallbackAnswer(sim, spec.owner, spec, null);
      }
      if (spec.hidden) return spec.options.slice(0, spec.min).map(o => o.id);
      return fallbackAnswer(sim, seat, spec, null);
    });
    leaf.state = sim.s;
    leaf.deckKnowledge = structuredClone(sim.deckKnowledge.seats);
    leaf.endedTurn = true;
    if (baseOwnPrizes !== null) {
      leaf.prizesTaken = baseOwnPrizes - leaf.state.players[seat].prizes.length;
    }
    if (baseOppPrizes !== null) {
      leaf.prizesGiven = baseOppPrizes - leaf.state.players[1 - seat].prizes.length;
    }
    if (Array.isArray(leaf.actionPath)) {
      leaf.actionPath = [...leaf.actionPath, {action: {type: 'end'}, ownChoiceIds: []}];
    }
    if (sim.getCoinFlips() > 0) leaf.hadCoinFlip = true;
    return true;
  } catch {
    return false;
  }
}

function enumerateOpponentAnswers(spec, maxAnswers = 12) {
  if (spec.hidden) return {answers: [spec.options.slice(0, spec.min).map(o => o.id)], truncated: false};
  const max = Math.min(spec.max, spec.options.length);
  const answers = [];
  let truncated = false;
  if (spec.min === 0) answers.push([]);
  if (spec.min <= 1 && max >= 1) {
    for (const o of spec.options) {
      if (answers.length >= maxAnswers) {
        truncated = true;
        break;
      }
      answers.push([o.id]);
    }
  }
  if (spec.min > 1) {
    // Enumerate up to maxAnswers combinations for multi-pick opponent prompts (e.g. Area Zero discard).
    const combo = [];
    const build = start => {
      if (truncated) return;
      if (combo.length === spec.min) {
        if (answers.length >= maxAnswers) {
          truncated = true;
          return;
        }
        answers.push([...combo]);
        return;
      }
      for (let i = start; i < spec.options.length; i++) {
        combo.push(spec.options[i].id);
        build(i + 1);
        combo.pop();
        if (truncated) return;
      }
    };
    build(0);
  } else if (max > 1 && spec.options.length > 1) {
    // Variable-size multi-pick (min <= 1 < max) has > maxAnswers combinations if not enumerated.
    truncated = true;
  }
  return {
    answers: answers.length ? answers : [spec.options.slice(0, spec.min).map(o => o.id)],
    truncated,
  };
}

/**
 * Execute one action enumerating ALL legal opponent choices and coin-flip outcomes (heads/tails)
 * up to `maxBranches`. Returns `{states, exhaustive}`:
 * - `exhaustive === false` whenever any opponent combination list or branch queue was truncated
 *   (e.g. Area Zero 8-choose-3 = 56 followed by 5 promotions = 280), so incomplete verification
 *   can NEVER be misclassified as an unconditional forced win.
 */
async function expandAdversarialBranchesForStep(baseState, seat, action, ownChoiceIds, {
  maxBranches = 16,
  maxCoinFlips = 3,
  stopIfIncomplete = false,
  incompleteBranchCap = 4,
  stats = null,
  maxSimulations = Infinity,
} = {}) {
  const results = [];
  const queue = [{oppPrefix: [], coinPrefix: []}];
  let exhaustive = true;

  while (queue.length && results.length < maxBranches && (!stats || stats.simulations < maxSimulations)) {
    if (!exhaustive && (stopIfIncomplete || results.length >= incompleteBranchCap)) {
      break;
    }
    const job = queue.shift();
    let coinIdx = 0;
    let inShuffle = false;
    let coinOverflow = false;
    const coinHistory = [];
    let ownIdx = 0;
    let ownDiverged = false;
    let oppIdx = 0;
    const oppHistory = [];

    const sim = new Game(structuredClone(baseState), () => {
      if (inShuffle) return 0.99;
      if (coinIdx < job.coinPrefix.length) {
        const val = job.coinPrefix[coinIdx++];
        coinHistory.push(val);
        return val;
      }
      if (coinIdx >= maxCoinFlips) {
        coinOverflow = true;
        exhaustive = false;
        coinIdx++;
        coinHistory.push(0.99);
        return 0.99;
      }
      // Branch BOTH tails (0.99) and heads (0.01) for every real coin flip!
      const effectiveCap = exhaustive ? maxBranches : Math.min(maxBranches, incompleteBranchCap);
      if (!stopIfIncomplete || exhaustive) {
        if (queue.length + results.length + 1 < effectiveCap) {
          queue.push({oppPrefix: [...oppHistory], coinPrefix: [...coinHistory, 0.01]});
        } else {
          exhaustive = false;
        }
      }
      coinIdx++;
      coinHistory.push(0.99);
      return 0.99;
    });
    const origShuffle = sim.shuffle.bind(sim);
    sim.shuffle = a => {
      inShuffle = true;
      try {
        return origShuffle(a);
      } finally {
        inShuffle = false;
      }
    };

    const choose = async spec => {
      // Hidden prize picks are symmetric for both players and never branch or consume choice indices.
      if (spec.hidden) return spec.options.slice(0, spec.min).map(o => o.id);
      if (spec.owner !== seat) {
        if (oppIdx < job.oppPrefix.length) {
          const ans = job.oppPrefix[oppIdx++];
          oppHistory.push(ans);
          return ans;
        }
        const {answers: legalOpp, truncated} = enumerateOpponentAnswers(spec, maxBranches);
        if (truncated) exhaustive = false;
        const effectiveCap = exhaustive ? maxBranches : Math.min(maxBranches, incompleteBranchCap);
        if (legalOpp.length > 1 && (!stopIfIncomplete || exhaustive)) {
          for (const alt of legalOpp.slice(1)) {
            if (queue.length + results.length + 1 < effectiveCap) {
              queue.push({oppPrefix: [...oppHistory, alt], coinPrefix: [...coinHistory]});
            } else {
              exhaustive = false;
              break;
            }
          }
        }
        const chosen = legalOpp[0];
        oppIdx++;
        oppHistory.push(chosen);
        return chosen;
      }
      if (spec.energyCost === 0 && spec.min === 0) return [];
      if (!ownDiverged && ownIdx < (ownChoiceIds?.length || 0)) {
        const want = ownChoiceIds[ownIdx++];
        if (
          Array.isArray(want)
          && want.length >= spec.min
          && want.length <= Math.min(spec.max, spec.options.length)
          && want.every(id => spec.options.some(o => o.id === id))
        ) {
          return want;
        }
        ownDiverged = true;
      }
      return fallbackAnswer(sim, seat, spec, null);
    };

    try {
      if (stats) {
        stats.simulations++;
        stats.verifySimulations++;
      }
      await sim.act(action, choose);
      results.push(sim.s);
      if (coinOverflow) exhaustive = false;
    } catch {
      results.push(null);
    }
  }
  if (queue.length > 0) exhaustive = false;
  return {states: results, exhaustive};
}

/**
 * Adversarially verify whether `actionPath` (a sequence of `{action, ownChoiceIds}`) truly forces
 * a win (`winner === seat`) against EVERY legal opponent choice AND EVERY coin-flip outcome along the path,
 * strictly within the shared `maxSimulations` budget.
 * Returns:
 * - `{status: 'verifiedWin'}` ONLY when verification is 100% exhaustive and every single branch wins.
 * - `{status: 'refuted', escapeState}` when a concrete counterexample (opponent survives or wins) is found.
 * - `{status: 'unverified'}` when branch truncation or simulation budget stopped verification early.
 */
async function verifyForcedWinAgainstOpponent(rootState, seat, actionPath, {stats = null, maxSimulations = Infinity} = {}) {
  async function checkFrom(state, stepIndex, alreadyIncomplete = false) {
    if (!state) return {status: 'refuted', escapeState: null, exhaustive: true};
    if (state.phase === 'finished') {
      return state.winner === seat
        ? {status: 'verifiedWin', exhaustive: true}
        : {status: 'refuted', escapeState: state, exhaustive: true};
    }
    if (state.current !== seat) {
      return {status: 'refuted', escapeState: state, exhaustive: true};
    }
    if (stepIndex >= actionPath.length) {
      return {status: 'refuted', escapeState: state, exhaustive: true};
    }
    if (stats && stats.simulations >= maxSimulations) {
      return {status: 'unverified', escapeState: null, exhaustive: false};
    }

    const step = actionPath[stepIndex];
    const simCheck = makeSim(state);
    const legal = legalSearchActions(simCheck, seat);
    const stepLegal = legal.some(a => actionEqual(a, step.action));

    if (stepLegal) {
      const {states: oppStates, exhaustive} = await expandAdversarialBranchesForStep(
        state,
        seat,
        step.action,
        step.ownChoiceIds,
        {
          maxBranches: alreadyIncomplete ? 2 : 16,
          stopIfIncomplete: alreadyIncomplete,
          incompleteBranchCap: 2,
          stats,
          maxSimulations,
        }
      );
      if (oppStates.length === 0) {
        return exhaustive
          ? {status: 'refuted', escapeState: state, exhaustive: true}
          : {status: 'unverified', escapeState: null, exhaustive: false};
      }
      let allExhaustive = exhaustive && !alreadyIncomplete;
      // Once exhaustiveness is already lost (e.g. Area Zero 56 combinations), `verifiedWin` is
      // mathematically impossible; probe at most 1 sample branch to catch obvious refutations
      // without burning the entire simulation budget on nested truncated trees.
      const toCheck = allExhaustive ? oppStates : oppStates.slice(0, 1);
      for (const nextState of toCheck) {
        const sub = await checkFrom(nextState, stepIndex + 1, !allExhaustive);
        if (!sub.exhaustive) allExhaustive = false;
        if (sub.status === 'refuted') {
          // Check if another immediate deterministic attack from `nextState` unconditionally rescues the win.
          let rescued = false;
          if (
            allExhaustive
            && nextState && nextState.phase === 'play' && nextState.current === seat
            && stepIndex + 1 >= actionPath.length - 1
            && (!stats || stats.simulations < maxSimulations)
          ) {
            const altAttacks = legalSearchActions(makeSim(nextState), seat).filter(
              a => a.type === 'attack' && isDeterministicAction(makeSim(nextState), seat, a)
            );
            for (const atk of altAttacks) {
              if (stats && stats.simulations >= maxSimulations) {
                allExhaustive = false;
                break;
              }
              const {states: atkBranches, exhaustive: atkExh} = await expandAdversarialBranchesForStep(
                nextState, seat, atk, [], {stopIfIncomplete: true, stats, maxSimulations}
              );
              if (atkExh && atkBranches.length > 0 && atkBranches.every(st => st && st.phase === 'finished' && st.winner === seat)) {
                rescued = true;
                break;
              }
            }
          }
          if (!rescued) {
            return {status: 'refuted', escapeState: sub.escapeState || nextState || state, exhaustive: allExhaustive};
          }
        } else if (sub.status === 'unverified') {
          allExhaustive = false;
        }
      }
      if (allExhaustive) return {status: 'verifiedWin', exhaustive: true};
      return {status: 'unverified', escapeState: null, exhaustive: false};
    }
    return {status: 'refuted', escapeState: state, exhaustive: true};
  }

  return checkFrom(rootState, 0, false);
}

/**
 * Adversarially verify that an ordinary (non-forced-win) prize-gain override candidate does NOT
 * expose an immediate-loss branch (e.g. opponent Wonder Kiss heads) or lose its net-prize advantage
 * under any legal opponent choice or coin-flip outcome, strictly within `maxSimulations`.
 */
async function verifyPrizeOverrideSafety(rootState, seat, actionPath, {
  baseOwnPrizes,
  baseOppPrizes,
  requiredMinNetPrizes = null,
  requirePositiveTaken = false,
  stats = null,
  maxSimulations = Infinity,
} = {}) {
  async function checkBranches(state, stepIndex) {
    if (!state) return {safe: false, reason: 'invalid_state'};
    if (state.phase === 'finished') {
      if (state.winner === 1 - seat) return {safe: false, reason: 'immediate_loss_risk'};
      if (state.winner === seat) return {safe: true};
      // Tie: check prize constraints.
      const taken = baseOwnPrizes - state.players[seat].prizes.length;
      const given = baseOppPrizes - state.players[1 - seat].prizes.length;
      if (requirePositiveTaken && taken <= 0) return {safe: false, reason: 'no_guaranteed_prize'};
      if (requiredMinNetPrizes !== null && (taken - given) < requiredMinNetPrizes) {
        return {safe: false, reason: 'prize_advantage_lost'};
      }
      return {safe: true};
    }
    if (state.current !== seat || stepIndex >= actionPath.length) {
      const taken = baseOwnPrizes - state.players[seat].prizes.length;
      const given = baseOppPrizes - state.players[1 - seat].prizes.length;
      if (requirePositiveTaken && taken <= 0) return {safe: false, reason: 'no_guaranteed_prize'};
      if (requiredMinNetPrizes !== null && (taken - given) < requiredMinNetPrizes) {
        return {safe: false, reason: 'prize_advantage_lost'};
      }
      return {safe: true};
    }
    if (stats && stats.simulations >= maxSimulations) {
      return {safe: false, reason: 'budget_exhausted'};
    }
    const step = actionPath[stepIndex];
    const legal = legalSearchActions(makeSim(state), seat);
    if (!legal.some(a => actionEqual(a, step.action))) {
      return {safe: false, reason: 'followup_illegal_under_opp_response'};
    }
    const {states, exhaustive} = await expandAdversarialBranchesForStep(
      state, seat, step.action, step.ownChoiceIds, {stopIfIncomplete: true, stats, maxSimulations}
    );
    if (!exhaustive || states.length === 0) {
      return {safe: false, reason: 'unverified_branches'};
    }
    for (const nextState of states) {
      const sub = await checkBranches(nextState, stepIndex + 1);
      if (!sub.safe) return sub;
    }
    return {safe: true};
  }

  return checkBranches(rootState, 0);
}

function leafTier(leaf) {
  // Independent 3-tier terminal precedence immune to unbounded Critic linear outputs:
  // tier 2 = verifiedWin, tier 1 = normal/unverified, tier 0 = confirmed loss (terminal === -1).
  if (leaf.winStatus === 'verifiedWin') return 2;
  if (leaf.terminal === -1) return 0;
  return 1;
}

function compareLeaf(a, b) {
  const tierDiff = leafTier(b) - leafTier(a);
  if (tierDiff !== 0) return tierDiff;
  // Among verified forced wins, always prefer the shortest action sequence (cleanest lethal).
  if (leafTier(a) === 2 && a.depth !== b.depth) {
    return a.depth - b.depth;
  }
  return b.score - a.score;
}

function chooseDefensivePromotionForSeat(sim, seat, spec) {
  const mons = spec.options.filter(o => o.mon);
  if (!mons.length) return fallbackAnswer(sim, seat, spec, null);
  const scored = mons.map(o => {
    const m = o.mon;
    const remHp = Math.max(0, sim.maxHP(m) - (m.damage || 0));
    // Prefer higher remaining HP, preferring non-ex slightly on close HP ties to limit prize risk.
    const score = remHp - (top(m).ex ? 30 : 0);
    return {id: o.id, score};
  }).sort((a, b) => b.score - a.score);
  return [scored[0].id];
}

function previewMaxDamage(preview) {
  if (!preview) return 0;
  let maxDmg = preview.base?.damage ?? 0;
  if (Array.isArray(preview.targets)) {
    for (const t of preview.targets) {
      if ((t?.damage ?? 0) > maxDmg) maxDmg = t.damage;
    }
  }
  return maxDmg;
}

/**
 * Pure-engine 1-ply opponent public threat assessment (ZERO hidden information).
 * Evaluates attacks `opp = 1 - seat` can legally declare with its currently visible
 * board (with opponent hand stripped): both direct active attacks and legal public
 * retreats (0-cost retreats like Mew ex / Balloon / Latias ex / N's Castle, or paid
 * retreats using already-attached energy) into a ready bench attacker.
 * Handles multi-attack abilities like Festival Lead natively through the engine.
 */
export async function assessPublicOpponentThreat(postTurnState, seat, {
  maxAttacks = 2,
  maxRetreatTargets = 1,
  stats = null,
  maxSimulations = Infinity,
} = {}) {
  const opp = 1 - seat;
  if (!postTurnState || postTurnState.phase !== 'play' || postTurnState.current !== opp) {
    return {oppPublicWin: false, oppPublicPrizes: 0, evaluated: true, worstState: postTurnState};
  }
  const cleanState = structuredClone(postTurnState);
  cleanState.players[opp].hand = [];
  const checkSim = makeSim(cleanState);
  if (!checkSim.p(opp).active) {
    return {oppPublicWin: false, oppPublicPrizes: 0, evaluated: true, worstState: cleanState};
  }

  const rankThreatAttacks = sim => legalSearchActions(sim, opp)
    .filter(a => {
      if (a.type !== 'attack') return false;
      const atk = sim.attackFor(a.index, a.copyIndex ?? null, a.nightId ?? null);
      if (!atk) return false;
      if (UNPREDICTABLE_OPP_ATTACK_EFFECTS.has(atk.effect)) return false;
      const preview = sim.previewAttack(a.index, null, a.copyIndex ?? null, a.nightId ?? null);
      return previewMaxDamage(preview) > 0 || COUNTER_OR_BENCH_ATTACK_EFFECTS.has(atk.effect);
    })
    .map(a => {
      const atk = sim.attackFor(a.index, a.copyIndex ?? null, a.nightId ?? null);
      const preview = sim.previewAttack(a.index, null, a.copyIndex ?? null, a.nightId ?? null);
      const ko = Array.isArray(preview?.targets) && preview.targets.some(t => t?.knockOut);
      const est = (ko ? 500 : 0) + previewMaxDamage(preview) + (COUNTER_OR_BENCH_ATTACK_EFFECTS.has(atk?.effect) ? 60 : 0);
      return {action: a, est};
    })
    .sort((a, b) => b.est - a.est)
    .slice(0, maxAttacks);

  const directAttacks = checkSim.p(opp).active.status === 'confused' ? [] : rankThreatAttacks(checkSim);

  const canRetreat = maxRetreatTargets > 0
    && checkSim.p(opp).bench.length > 0
    && legalSearchActions(checkSim, opp).some(a => a.type === 'retreat');
  const retreatCandidates = [];
  if (canRetreat) {
    for (const b of checkSim.p(opp).bench) {
      if (b.status === 'confused') continue;
      const projSim = makeSim(cleanState);
      projSim.switchTo(projSim.p(opp), b.id);
      const bAttacks = rankThreatAttacks(projSim);
      if (bAttacks.length > 0) {
        retreatCandidates.push({benchId: b.id, bestEst: bAttacks[0].est});
      }
    }
    retreatCandidates.sort((a, b) => b.bestEst - a.bestEst);
  }
  const topRetreats = retreatCandidates.slice(0, maxRetreatTargets);

  if (!directAttacks.length && !topRetreats.length) {
    return {oppPublicWin: false, oppPublicPrizes: 0, evaluated: true, worstState: cleanState};
  }

  const baseOppPrizes = cleanState.players[opp].prizes.length;
  let oppPublicWin = false;
  let oppPublicPrizes = 0;
  let worstState = cleanState;
  let evaluated = true;

  const runAttackFromState = async (baseState, atk) => {
    if (stats && stats.simulations >= maxSimulations) {
      evaluated = false;
      return false;
    }
    const sim = makeSim(baseState);
    const choose = async spec => {
      if (spec.hidden) return spec.options.slice(0, spec.min).map(o => o.id);
      if (spec.owner === seat) {
        if (!sim.p(seat).active && spec.min === 1 && spec.max === 1 && spec.options.every(o => o.mon)) {
          return chooseDefensivePromotionForSeat(sim, seat, spec);
        }
        return fallbackAnswer(sim, seat, spec, null);
      }
      return fallbackAnswer(sim, opp, spec, null);
    };
    try {
      if (stats) {
        stats.simulations++;
        stats.verifySimulations++;
      }
      await sim.act(atk, choose);
      // If opponent's ability granted a follow-up combo attack (e.g. Festival Lead), simulate it too.
      if (sim.s.phase === 'play' && sim.s.current === opp && sim.p(opp).flags?.combo) {
        const comboAttacks = legalSearchActions(sim, opp).filter(a => {
          if (a.type !== 'attack') return false;
          const aDef = sim.attackFor(a.index, a.copyIndex ?? null, a.nightId ?? null);
          return aDef && !UNPREDICTABLE_OPP_ATTACK_EFFECTS.has(aDef.effect);
        });
        if (comboAttacks.length > 0) {
          if (!stats || stats.simulations < maxSimulations) {
            if (stats) {
              stats.simulations++;
              stats.verifySimulations++;
            }
            const bestCombo = comboAttacks.map(a => ({
              action: a,
              est: previewMaxDamage(sim.previewAttack(a.index, null, a.copyIndex ?? null, a.nightId ?? null)),
            })).sort((a, b) => b.est - a.est)[0].action;
            await sim.act(bestCombo, choose);
          } else {
            evaluated = false;
          }
        }
      }
      const won = sim.s.phase === 'finished' && sim.s.winner === opp;
      const taken = baseOppPrizes - sim.s.players[opp].prizes.length;
      if ((won && !oppPublicWin) || (won === oppPublicWin && taken > oppPublicPrizes)) {
        oppPublicWin = oppPublicWin || won;
        oppPublicPrizes = Math.max(oppPublicPrizes, taken);
        worstState = sim.s;
      } else {
        oppPublicWin = oppPublicWin || won;
        oppPublicPrizes = Math.max(oppPublicPrizes, taken);
      }
    } catch {
      // Ignore illegal or cancelled simulated opponent attack.
    }
    return true;
  };

  for (const {action: atk} of directAttacks) {
    if (oppPublicWin) break;
    const ok = await runAttackFromState(cleanState, atk);
    if (!ok) break;
  }

  for (const {benchId} of topRetreats) {
    if (oppPublicWin) break;
    if (stats && stats.simulations + 2 > maxSimulations) {
      evaluated = false;
      break;
    }
    const retreatSim = makeSim(cleanState);
    try {
      if (stats) {
        stats.simulations++;
        stats.verifySimulations++;
      }
      await retreatSim.act({type: 'retreat'}, async spec => {
        if (spec.hidden) return spec.options.slice(0, spec.min).map(o => o.id);
        if (spec.energyCost !== undefined) {
          return spec.energyCost === 0 ? [] : fallbackAnswer(retreatSim, opp, spec, null);
        }
        if (spec.owner === opp && spec.options.every(o => o.mon)) {
          const hit = spec.options.find(o => o.id === benchId || o.mon?.id === benchId);
          if (hit) return [hit.id];
        }
        return fallbackAnswer(retreatSim, spec.owner, spec, null);
      });
      if (retreatSim.s.phase !== 'play' || retreatSim.s.current !== opp || retreatSim.p(opp).active?.id !== benchId) {
        continue;
      }
      const postRetreatAttacks = rankThreatAttacks(retreatSim);
      for (const {action: atk} of postRetreatAttacks) {
        if (oppPublicWin) break;
        const ok = await runAttackFromState(retreatSim.s, atk);
        if (!ok) break;
      }
    } catch {
      // Ignore illegal or cancelled simulated opponent retreat.
    }
  }

  return {oppPublicWin, oppPublicPrizes, evaluated, worstState};
}

/**
 * Score a Basic Pokemon card as an opening Turn-0 Active lead during setup.
 * Strictly penalizes heavy-retreat / late-game finisher traps (Bloodmoon Ursaluna ex,
 * Iron Hands ex, 3-cost 2-prize support exs) so the setup guardrail only overrides
 * genuinely catastrophic opening leads without interfering with normal starter choices.
 */
export function setupLeadScore(cardDef) {
  if (!cardDef || cardDef.kind !== 'pokemon' || cardDef.stage !== 0) return -999;
  const attacks = Array.isArray(cardDef.attacks) ? cardDef.attacks : [];
  const minAtkCost = attacks.length ? Math.min(...attacks.map(a => (a.cost || '').length)) : 99;
  const retreat = Number.isFinite(cardDef.retreat) ? cardDef.retreat : 1;
  const abilityEff = cardDef.ability?.effect || null;

  // Late-game finisher that costs 5 energy at 0 opponent prizes and 3 retreat.
  if (abilityEff === 'seasoned') return -100;
  // Heavy-retreat (3+) Pokemon that also cannot attack for < 3 energy (e.g. Iron Hands ex).
  if (retreat >= 3 && minAtkCost >= 3) return -80;
  // 2-prize support ex that needs 3+ energy to attack (e.g. Fezandipiti ex, Latias ex).
  if (cardDef.ex && minAtkCost >= 3) return -50;
  // Heavy-retreat (3+) Pokemon needing 2+ energy to attack.
  if (retreat >= 3 && minAtkCost >= 2) return -35;

  let score = 0;
  if (retreat === 0) score += 20;
  else if (retreat === 1 && !cardDef.ex) score += 15;
  else if (retreat === 1) score += 8;
  if (minAtkCost === 0) score += 12;
  else if (minAtkCost === 1) score += 10;
  if (cardDef.ex) score -= 10;
  return score;
}

/**
 * Setup-phase active-lead guardrail:
 * When choosing the very first Active Pokemon in setup, prevent leading with a trapped
 * late-game/heavy-retreat Pokemon (e.g. Bloodmoon Ursaluna ex, Iron Hands ex, Fezandipiti ex)
 * whenever a clean low-retreat / normal starter Basic exists in hand.
 */
export function guardSetupActiveLead(game, seat, candidates, policyAction) {
  if (!game || game.s?.phase !== 'setup') return {overridden: false, chosenAction: policyAction, reason: 'not_setup'};
  const own = game.p(seat);
  if (!own || own.active) return {overridden: false, chosenAction: policyAction, reason: 'active_already_set'};
  if (!policyAction || policyAction.type !== 'play') return {overridden: false, chosenAction: policyAction, reason: 'not_play'};

  const playCands = (candidates || [])
    .map(c => c?.action || c)
    .filter(a => a && a.type === 'play' && a.id)
    .map(action => {
      const card = own.hand.find(h => h.id === action.id);
      const cardDef = card ? def(card) : null;
      return {action, card, cardDef, score: setupLeadScore(cardDef)};
    })
    .filter(x => x.cardDef && x.cardDef.kind === 'pokemon' && x.cardDef.stage === 0);

  if (playCands.length < 2) return {overridden: false, chosenAction: policyAction, reason: 'single_basic'};
  const chosen = playCands.find(x => actionEqual(x.action, policyAction));
  if (!chosen) return {overridden: false, chosenAction: policyAction, reason: 'chosen_not_found'};

  // Only intervene when PPO selected a genuinely trapped/bad opening lead (<= -40).
  if (chosen.score > -40) return {overridden: false, chosenAction: policyAction, reason: 'policy_lead_acceptable'};

  const sorted = [...playCands].sort((a, b) => b.score - a.score);
  const best = sorted[0];
  if (!best || best.score < 0 || actionEqual(best.action, policyAction)) {
    return {overridden: false, chosenAction: policyAction, reason: 'no_better_basic'};
  }
  return {
    overridden: true,
    chosenAction: best.action,
    reason: 'setup_avoid_trapped_lead',
    chosenCardKey: chosen.card?.key || null,
    replacementCardKey: best.card?.key || null,
  };
}

/**
 * Determine whether `seat`'s current Active Pokemon is genuinely trapped:
 * - High retreat cost that cannot be paid with attached energy right now, AND
 * - Cannot attack now or even with 1 more energy attachment (e.g. Bloodmoon Ursaluna ex
 *   at 0-3 opponent prizes, Iron Hands ex at 0 energy, or a heavy-retreat support/wall).
 */
export function isTrappedActive(game, seat) {
  if (!game || game.s?.phase !== 'play') return false;
  const p = game.p(seat);
  const m = p?.active;
  if (!m) return false;
  const c = top(m);
  if (!c) return false;

  const retreatCost = game.retreatCost(m);
  const eCount = game.energyCount(m);
  if (retreatCost < 2 || retreatCost <= eCount) return false;

  // Self-accelerating engine actives (e.g. Gardevoir ex Psychic Embrace) are not trapped.
  if (game.abilityEffect(m) === 'psychicEmbrace') return false;

  const blockedNow = m.attackBlockedTurn === game.s.turn;
  const attacks = [...(c.attacks || [])];
  const tmAtk = game.toolAttack(m);
  if (tmAtk) attacks.push(tmAtk);

  if (!blockedNow) {
    for (const a of attacks) {
      const cost = game.attackCost(m, a);
      if (game.energyOK(m, cost)) return false;
    }
  }

  const minActualCost = attacks.length
    ? Math.min(...attacks.map(a => (game.attackCost(m, a) || '').length))
    : 99;

  if (game.abilityEffect(m) === 'seasoned') {
    return blockedNow || minActualCost >= eCount + 2;
  }
  if (retreatCost >= 3) {
    return blockedNow || minActualCost >= eCount + 2;
  }
  // For retreat 2, only treat as trapped when blocked or 3+ energy away from any attack.
  return blockedNow || minActualCost >= eCount + 3;
}

/**
 * Check whether a hand card can rescue `seat`'s currently trapped Active Pokemon.
 */
export function isEscapeCardForTrappedActive(game, seat, cardDef) {
  if (!game || !cardDef) return false;
  const p = game.p(seat);
  const m = p?.active;
  if (!m) return false;
  const c = top(m);
  const key = cardDef.key;
  if (!key) return false;

  if (['turo', 'switch', 'prime', 'jet'].includes(key)) return true;
  if (key === 'latias' && c.stage === 0) return true;
  if (key === 'nCastle' && c.n) return true;
  const jamming = game.s.stadium?.card?.key === 'jamming';
  const retreatCost = game.retreatCost(m);
  const eCount = game.energyCount(m);
  if (key === 'balloon' && !jamming && !m.tool && Math.max(0, retreatCost - 2) <= eCount + 1) return true;
  if (key === 'beachCourt' && c.stage === 0 && Math.max(0, retreatCost - 1) <= eCount) return true;
  return false;
}

/**
 * Hand-discard cost guardrail when Active Pokemon is trapped:
 * Prevents PPO from discarding life-saving escape cards (e.g. Professor Turo's Scenario,
 * Switch, Prime Catcher, Jet Energy, Latias ex) during Secret Box / Ultra Ball / Trade /
 * Earthen Vessel discard costs whenever non-escape hand cards are available.
 */
export function guardTrappedDiscardChoice(game, seat, spec, orderedOptions, policyIds) {
  if (!game || !spec || !Array.isArray(orderedOptions) || !Array.isArray(policyIds)) {
    return {overridden: false, chosenIds: policyIds, reason: 'invalid_input'};
  }
  if (game.s?.phase !== 'play' || spec.hidden || spec.owner !== seat) {
    return {overridden: false, chosenIds: policyIds, reason: 'not_applicable'};
  }
  if (!spec.min || policyIds.length < spec.min) {
    return {overridden: false, chosenIds: policyIds, reason: 'not_discard_cost'};
  }
  if (!/弃掉.*手牌/.test(spec.title || '')) {
    return {overridden: false, chosenIds: policyIds, reason: 'not_hand_discard'};
  }
  if (!orderedOptions.every(o => o?.card && !o.mon)) {
    return {overridden: false, chosenIds: policyIds, reason: 'not_card_options'};
  }
  if (!isTrappedActive(game, seat)) {
    return {overridden: false, chosenIds: policyIds, reason: 'active_not_trapped'};
  }

  const aliasToIndex = alias => {
    const m = /^o(\d+)$/.exec(String(alias));
    return m ? Number(m[1]) : -1;
  };
  const isOptEscape = idx => {
    const opt = orderedOptions[idx];
    if (!opt?.card?.key) return false;
    return isEscapeCardForTrappedActive(game, seat, def(opt.card));
  };

  const chosenSet = new Set(policyIds);
  const badAliases = policyIds.filter(alias => {
    const idx = aliasToIndex(alias);
    return idx >= 0 && isOptEscape(idx);
  });
  if (!badAliases.length) {
    return {overridden: false, chosenIds: policyIds, reason: 'no_escape_discarded'};
  }

  // Collect all unselected non-escape alternatives.
  const replacementPool = [];
  for (let i = 0; i < orderedOptions.length; i++) {
    const alias = `o${i}`;
    if (chosenSet.has(alias)) continue;
    if (isOptEscape(i)) continue;
    replacementPool.push({alias, idx: i, card: orderedOptions[i].card, def: def(orderedOptions[i].card)});
  }
  if (!replacementPool.length) {
    return {overridden: false, chosenIds: policyIds, reason: 'no_non_escape_alternative'};
  }

  // Prefer discarding lowest-impact cards first (duplicate stadiums/tools/items/basics over draw supporters & evolutions).
  const discardValue = d => {
    if (!d) return 5;
    if (d.ace) return 90;
    if (d.kind === 'supporter') return ['lillie', 'iono', 'arven', 'boss', 'cilan', 'hilda', 'sada', 'crispin'].includes(d.key) ? 75 : 55;
    if (d.kind === 'pokemon' && d.stage > 0) return 70;
    if (d.kind === 'energy') return 45;
    if (d.kind === 'tool') return 30;
    if (d.kind === 'stadium') return 25;
    if (d.kind === 'item') return ['candy', 'stretcher', 'rod', 'catcher'].includes(d.key) ? 60 : 28;
    return 35;
  };
  replacementPool.sort((a, b) => discardValue(a.def) - discardValue(b.def) || a.idx - b.idx);

  const nextIds = [...policyIds];
  let swapped = 0;
  for (const bad of badAliases) {
    const rep = replacementPool.shift();
    if (!rep) break;
    const pos = nextIds.indexOf(bad);
    if (pos >= 0) {
      nextIds[pos] = rep.alias;
      swapped++;
    }
  }
  if (!swapped) {
    return {overridden: false, chosenIds: policyIds, reason: 'no_swap'};
  }
  return {
    overridden: true,
    chosenIds: nextIds,
    reason: 'trapped_active_protect_escape',
  };
}

/**
 * Detect whether `spec` is a post-KO active promotion choice for `seat`.
 */
export function isPromotionChoice(game, seat, spec) {
  if (!game || !spec || game.s.phase !== 'play') return false;
  const own = game.p(seat);
  if (!own || own.active || !own.bench.length) return false;
  if (spec.owner !== seat || spec.hidden || spec.min !== 1 || spec.max !== 1) return false;
  if (!Array.isArray(spec.options) || spec.options.length < 2) return false;
  return spec.options.every(o => o.mon && own.bench.some(b => b.id === o.mon.id));
}

/**
 * Pure-engine 1-ply promotion lookahead (ZERO card-specific rules, ZERO hidden info).
 * Evaluates every legal bench promotion candidate against:
 * 1) Immediate opponent attack (e.g. Festival Lead 2nd attack, mid-turn ability KO, or own recoil KO),
 * 2) Between-turn checkup survival (poison / burn / Freezing Shroud),
 * 3) Next-turn visible opponent OHKO risk on an unready 2-prize ex.
 */
export async function searchPromotionChoice(rawState, seat, pendingSpec, ppoClient, options = {}) {
  const {
    policyOptionId = null,
    activeAction = null,
    roomId = null,
    knownDeckTop = null,
    signal = null,
    maxSimulations = 24,
  } = options;
  const started = performance.now();
  const stats = {simulations: 0, searchSimulations: 0, verifySimulations: 0, closeSimulations: 0, batchesCalled: 0, errors: 0};
  const rootState = sanitizeStateForSearch(rawState, seat);
  const rootSim = makeSim(rootState, null, {knownDeckTop, seat});
  const own = rootState.players[seat];
  const oppIdx = 1 - seat;
  const opp = rootState.players[oppIdx];

  if (!pendingSpec?.options?.length || own.active || pendingSpec.options.length < 2) {
    return {
      chosenOptionId: policyOptionId || pendingSpec?.options?.[0]?.id || null,
      policyOptionId,
      overridden: false,
      reason: 'not_applicable',
      immediateOppAttack: false,
      elapsedMs: Number((performance.now() - started).toFixed(2)),
      stats,
      candidates: [],
    };
  }

  // Determine via pure engine rules whether opponent will attack BEFORE `seat`'s next turn:
  // - Opponent's turn & KO happened via non-attack (ability/trainer) => opponent still attacks this turn.
  // - Opponent's turn & attack KO with Festival Lead active + Festival Grounds & combo not yet used => 2nd attack!
  // - Own turn & KO happened during own attack (recoil / checkup) => opponent's turn is immediately next.
  const festivalComboPending = (
    rootState.current === oppIdx
    && activeAction?.type === 'attack'
    && activeAction.index !== 99
    && Boolean(opp.active)
    && rootSim.abilityEffect(opp.active) === 'festival'
    && rootState.stadium?.card?.key === 'grounds'
    && !opp.flags?.combo
  );
  const oppMidTurnNonAttackKO = rootState.current === oppIdx && activeAction && activeAction.type !== 'attack';
  const ownTurnEndKO = rootState.current === seat && (activeAction?.type === 'attack' || activeAction?.type === 'end');
  const immediateOppAttack = Boolean(festivalComboPending || oppMidTurnNonAttackKO || ownTurnEndKO);

  const baseOppPrizes = opp.prizes.length;
  const evaluated = [];
  const valuePackets = [];

  for (const opt of pendingSpec.options) {
    const monId = opt.mon?.id || opt.id;
    const candState = structuredClone(rootState);
    const pOwn = candState.players[seat];
    const bIdx = pOwn.bench.findIndex(m => m.id === monId);
    if (bIdx < 0) continue;
    const [promoted] = pOwn.bench.splice(bIdx, 1);
    pOwn.active = promoted;
    const isEx = Boolean(top(promoted).ex);
    const remHp = Math.max(0, rootSim.maxHP(promoted) - (promoted.damage || 0));

    let immediateWinLoss = false;
    let immediatePrizesLost = 0;
    let checkupLoss = false;
    let checkupPrizesLost = 0;
    let canAttackOwnTurn = false;
    let nextTurnOppWin = false;
    let nextTurnOppPrizes = 0;
    let evalState = candState;

    if (immediateOppAttack) {
      const oppAttackState = structuredClone(candState);
      oppAttackState.current = oppIdx;
      if (ownTurnEndKO) {
        oppAttackState.turn = candState.turn + 1;
        oppAttackState.players[oppIdx].flags = {};
      } else if (festivalComboPending) {
        oppAttackState.players[oppIdx].flags = {...(oppAttackState.players[oppIdx].flags || {}), combo: true};
      }
      const threat = await assessPublicOpponentThreat(oppAttackState, seat, {maxAttacks: 2, stats, maxSimulations});
      immediateWinLoss = threat.oppPublicWin;
      immediatePrizesLost = threat.oppPublicPrizes;
      evalState = threat.worstState || oppAttackState;
    } else {
      // Opponent's attack finished: run between-turn checkup first (poison/burn/Freezing Shroud)
      // ONLY when opponent's turn is actually ending (not during a mid-turn own self-KO like Dusknoir).
      const postCheckupSim = makeSim(candState);
      if (rootState.current === oppIdx) {
        try {
          await postCheckupSim.checkup(async spec => {
            if (spec.hidden) return spec.options.slice(0, spec.min).map(o => o.id);
            if (spec.owner === seat && !postCheckupSim.p(seat).active && spec.options.every(o => o.mon)) {
              return chooseDefensivePromotionForSeat(postCheckupSim, seat, spec);
            }
            return fallbackAnswer(postCheckupSim, spec.owner, spec, null);
          });
        } catch {
          // Ignore unexpected checkup errors.
        }
      }
      checkupLoss = postCheckupSim.s.phase === 'finished' && postCheckupSim.s.winner === oppIdx;
      checkupPrizesLost = baseOppPrizes - postCheckupSim.s.players[oppIdx].prizes.length;

      // Prepare upcoming (or continuing) own-turn state to check immediate attack readiness and Critic value.
      const ownTurnState = structuredClone(postCheckupSim.s);
      if (ownTurnState.phase === 'play') {
        ownTurnState.current = seat;
        if (rootState.current === oppIdx) {
          ownTurnState.turn = candState.turn + 1;
          ownTurnState.players[seat].flags = {};
        }
        const ownSim = makeSim(ownTurnState, null, {knownDeckTop, seat});
        canAttackOwnTurn = legalSearchActions(ownSim, seat).some(a => {
          if (a.type !== 'attack') return false;
          const preview = ownSim.previewAttack(a.index, null, a.copyIndex ?? null, a.nightId ?? null);
          const atk = ownSim.attackFor(a.index, a.copyIndex ?? null, a.nightId ?? null);
          return previewMaxDamage(preview) > 0 || COUNTER_OR_BENCH_ATTACK_EFFECTS.has(atk?.effect);
        });
        evalState = ownTurnState;

        // Also assess opponent's visible next-turn active attack threat if this mon stays active.
        const nextOppState = structuredClone(postCheckupSim.s);
        nextOppState.current = oppIdx;
        nextOppState.turn = candState.turn + 2;
        nextOppState.players[oppIdx].flags = {};
        const threat = await assessPublicOpponentThreat(nextOppState, seat, {maxAttacks: 2, stats, maxSimulations});
        nextTurnOppWin = threat.oppPublicWin;
        nextTurnOppPrizes = threat.oppPublicPrizes;
      } else {
        evalState = postCheckupSim.s;
      }
    }

    const entry = {
      optionId: opt.id,
      monId,
      label: opt.label || top(promoted).name,
      isEx,
      remHp,
      immediateWinLoss,
      immediatePrizesLost,
      checkupLoss,
      checkupPrizesLost,
      canAttackOwnTurn,
      nextTurnOppWin,
      nextTurnOppPrizes,
      value: 0,
      evalState,
    };
    evaluated.push(entry);
    if (evalState.phase === 'play') {
      const simForVal = makeSim(evalState, null, {knownDeckTop, seat});
      valuePackets.push({idx: evaluated.length - 1, packet: buildSearchPacket(simForVal, seat, {valueOnly: true}).packet});
    } else if (evalState.phase === 'finished') {
      entry.value = evalState.winner === seat ? 1 : evalState.winner === oppIdx ? -1 : 0;
    }
  }

  if (valuePackets.length > 0 && typeof ppoClient?.valueBatch === 'function') {
    stats.batchesCalled++;
    const res = await ppoClient.valueBatch(valuePackets.map(x => x.packet), {
      roomId,
      ...(signal ? {signal} : {}),
    });
    for (let i = 0; i < valuePackets.length; i++) {
      evaluated[valuePackets[i].idx].value = res.values[i];
    }
  }

  const polEntry = evaluated.find(c => c.optionId === policyOptionId || c.monId === policyOptionId) || evaluated[0];
  let chosen = polEntry;
  let overridden = false;
  let reason = 'keep_policy_top';

  if (polEntry && evaluated.length >= 2) {
    if (immediateOppAttack) {
      const sorted = [...evaluated].sort((a, b) => {
        if (a.immediateWinLoss !== b.immediateWinLoss) return a.immediateWinLoss ? 1 : -1;
        if (a.immediatePrizesLost !== b.immediatePrizesLost) return a.immediatePrizesLost - b.immediatePrizesLost;
        if (Math.abs(b.value - a.value) > 1e-4) return b.value - a.value;
        return b.remHp - a.remHp;
      });
      const best = sorted[0];
      const strictlySafer = (
        (polEntry.immediateWinLoss && !best.immediateWinLoss)
        || (best.immediateWinLoss === polEntry.immediateWinLoss && best.immediatePrizesLost < polEntry.immediatePrizesLost)
      );
      if (strictlySafer && best.optionId !== polEntry.optionId) {
        chosen = best;
        overridden = true;
        reason = 'promotion_survive_immediate_attack';
      }
    } else {
      // 1) Avoid immediate checkup loss or checkup KO.
      if (polEntry.checkupLoss || polEntry.checkupPrizesLost > 0) {
        const safer = evaluated
          .filter(c => (
            (polEntry.checkupLoss && !c.checkupLoss)
            || (!polEntry.checkupLoss && !c.checkupLoss && c.checkupPrizesLost < polEntry.checkupPrizesLost)
          ))
          .sort((a, b) => {
            if (a.checkupPrizesLost !== b.checkupPrizesLost) return a.checkupPrizesLost - b.checkupPrizesLost;
            return b.value - a.value;
          });
        if (safer.length > 0 && safer[0].optionId !== polEntry.optionId) {
          chosen = safer[0];
          overridden = true;
          reason = polEntry.checkupLoss ? 'promotion_avoid_checkup_loss' : 'promotion_avoid_checkup_ko';
        }
      }
      // 2) Guard against exposing an unready 2-prize ex to an immediate visible 2-prize OHKO (e.g. crippled Fezandipiti ex vs Dragapult).
      if (
        !overridden
        && polEntry.isEx
        && !polEntry.canAttackOwnTurn
        && (polEntry.nextTurnOppWin || polEntry.nextTurnOppPrizes >= 2)
      ) {
        const safer = evaluated
          .filter(c => (
            c.optionId !== polEntry.optionId
            && !c.checkupLoss
            && c.checkupPrizesLost === 0
            && (
              (polEntry.nextTurnOppWin && !c.nextTurnOppWin)
              || (!c.nextTurnOppWin && c.nextTurnOppPrizes < polEntry.nextTurnOppPrizes)
            )
            && c.value >= polEntry.value - 0.08
          ))
          .sort((a, b) => {
            if (a.nextTurnOppWin !== b.nextTurnOppWin) return a.nextTurnOppWin ? 1 : -1;
            if (a.nextTurnOppPrizes !== b.nextTurnOppPrizes) return a.nextTurnOppPrizes - b.nextTurnOppPrizes;
            if (Math.abs(b.value - a.value) > 1e-4) return b.value - a.value;
            return b.remHp - a.remHp;
          });
        if (safer.length > 0) {
          chosen = safer[0];
          overridden = true;
          reason = 'promotion_avoid_exposed_ex';
        }
      }
    }
  }

  return {
    chosenOptionId: chosen?.optionId ?? policyOptionId,
    chosenLabel: chosen?.label ?? '',
    policyOptionId,
    overridden,
    reason,
    immediateOppAttack,
    elapsedMs: Number((performance.now() - started).toFixed(2)),
    stats,
    candidates: evaluated.map(({evalState: _ignored, ...rest}) => rest),
  };
}

export function stateSignature(state, seat) {
  const own = state.players[seat];
  const opp = state.players[1 - seat];
  const monSig = m => m
    ? `${m.stack.at(-1).key}:${m.damage}:${m.energies.map(e => e.key).sort().join(',')}:${m.tool?.key || ''}:${m.born < state.turn ? 1 : 0}:${m.evolved === state.turn ? 1 : 0}:${m.used === state.turn ? 1 : 0}:${m.status || ''}:${m.poisoned ? 1 : 0}:${m.burned ? 1 : 0}:${m.attackBlockedTurn === state.turn ? 1 : 0}:${m.retreatBlockedTurn === state.turn ? 1 : 0}:${m.damageReductionTurn === state.turn ? 1 : 0}:${m.crownOpalTurn === state.turn ? 1 : 0}`
    : '-';
  return JSON.stringify([
    state.phase,
    state.turn,
    state.current,
    state.winner,
    own.prizes.length,
    opp.prizes.length,
    own.hand.map(c => (c.hidden ? '?' : c.key)).sort(),
    own.discard.map(c => (c.hidden ? '?' : c.key)).sort(),
    monSig(own.active),
    own.bench.map(monSig).sort(),
    monSig(opp.active),
    opp.bench.map(monSig).sort(),
    own.flags?.energy ? 1 : 0,
    own.flags?.retreated ? 1 : 0,
    own.flags?.supporter ? 1 : 0,
    own.flags?.stadium ? 1 : 0,
    own.flags?.bonus || 0,
    own.flags?.briar ? 1 : 0,
    own.flags?.combo ? 1 : 0,
    own.flags?.subjugatingChains ? 1 : 0,
    own.flags?.flip ? 1 : 0,
    own.flags?.quick ? 1 : 0,
    opp.itemLockTurn === state.turn + 1 ? 1 : 0,
    state.stadium?.card?.key || '',
    state.stadium?.usedTurn === state.turn ? 1 : 0,
  ]);
}

async function evaluateLeaves(leaves, seat, ppoClient, {roomId = null, signal = null, valueMode = 'neg_opp', rootValue = 0.0, stats}) {
  // Build both seat-perspective and opponent-perspective value packets for every non-terminal leaf
  // so we can compare value modes cleanly in a single batched forward pass!
  const ownPackets = [];
  const ownIdx = [];
  const oppPackets = [];
  const oppIdx = [];

  for (let i = 0; i < leaves.length; i++) {
    const leaf = leaves[i];
    if (leaf.winStatus === 'unverified') {
      // Unverified win (branch/budget truncated without counterexample): NEVER inherit terminal +1
      // or substitute another route's state; score conservatively as non-terminal baseline.
      leaf.terminal = null;
      leaf.vOwn = rootValue;
      leaf.vNegOpp = rootValue;
      leaf.value = rootValue;
      continue;
    }
    if (leaf.state.phase === 'finished') {
      if (leaf.state.winner === seat && leaf.winStatus !== 'verifiedWin') {
        leaf.terminal = null;
        leaf.vOwn = rootValue;
        leaf.vNegOpp = rootValue;
        leaf.value = rootValue;
        continue;
      }
      const term = leaf.state.winner === 'tie' ? 0 : leaf.state.winner === seat ? 1 : -1;
      leaf.terminal = term;
      leaf.vOwn = term;
      leaf.vNegOpp = term;
      leaf.value = term;
      continue;
    }
    leaf.terminal = null;
    const sim = makeSim(leaf.state, null, {knownDeckTop: leaf.deckKnowledge, seat});
    ownPackets.push(buildSearchPacket(sim, seat, {valueOnly: true}).packet);
    ownIdx.push(i);
    if (valueMode !== 'own_post' && leaf.state.current !== seat) {
      // Start of opponent's turn: only encode opponent-perspective packets when needed by valueMode.
      oppPackets.push(buildSearchPacket(sim, 1 - seat, {valueOnly: true}).packet);
      oppIdx.push(i);
    } else {
      leaf.vNegOpp = null;
    }
  }

  const allPackets = [...ownPackets, ...oppPackets];
  if (allPackets.length > 0) {
    stats.batchesCalled++;
    const res = await ppoClient.valueBatch(allPackets, {roomId, ...(signal ? {signal} : {})});
    const vals = res.values;
    for (let k = 0; k < ownIdx.length; k++) {
      leaves[ownIdx[k]].vOwn = vals[k];
    }
    for (let k = 0; k < oppIdx.length; k++) {
      leaves[oppIdx[k]].vNegOpp = -vals[ownPackets.length + k];
    }
  }

  for (const leaf of leaves) {
    if (leaf.terminal !== null || leaf.winStatus === 'unverified') continue;
    if (leaf.state.current !== seat) {
      if (valueMode === 'own_post') leaf.value = leaf.vOwn;
      else if (valueMode === 'hybrid') leaf.value = 0.5 * leaf.vOwn + 0.5 * leaf.vNegOpp;
      else leaf.value = leaf.vNegOpp; // 'neg_opp'
    } else {
      // Still our turn (budget prevented closing): keep own value for diagnostics.
      leaf.vNegOpp = leaf.vOwn;
      leaf.value = leaf.vOwn;
    }
  }
}

/**
 * Run standalone within-turn deterministic beam search + Value Network evaluation.
 *
 * @param {object} rawState - Engine Game.s (will be strictly sanitized via visibleBattleState)
 * @param {number} seat - Acting player seat (0 or 1)
 * @param {object} ppoClient - Ready PPOClient instance with scoreBatch & valueBatch
 * @param {object} [options]
 */
export async function searchWithinTurn(rawState, seat, ppoClient, options = {}) {
  const {
    maxDepth = 3,
    beamWidth = 6,
    rootBranchLimit = 6,
    childBranchLimit = 4,
    choiceBranchWidth = 3,
    maxChoiceBranches = 4,
    maxSimulations = 64,
    priorWeight = 0.025,
    detOverrideMargin = 0.12,
    passiveOverrideMargin = 0.20,
    choiceOverrideMargin = 0.15,
    stochasticOverrideMargin = 0.20,
    strictGuardrail = true,
    allowClosingAttack = true,
    valueMode = 'own_post',
    roomId = null,
    knownDeckTop = null,
    signal = null,
  } = options;

  const started = performance.now();
  const stats = {
    simulations: 0,
    searchSimulations: 0,
    verifySimulations: 0,
    closeSimulations: 0,
    batchesCalled: 0,
    errors: 0,
  };
  // Reserve a slice of maxSimulations for turn-closing and adversarial verification
  // so total engine calls (search + verify + close) strictly obey maxSimulations.
  const searchBudget = maxSimulations >= 16
    ? Math.max(1, maxSimulations - Math.min(28, Math.floor(maxSimulations / 3)))
    : maxSimulations;

  const rootState = sanitizeStateForSearch(rawState, seat);
  const rootSim = makeSim(rootState, null, {knownDeckTop, seat});
  const rootDeckKnowledge = structuredClone(rootSim.deckKnowledge.seats);

  // Guard non-play / off-turn / finished states BEFORE querying legal actions so opponent turns
  // and finished games never throw "No legal actions available for search".
  if (rootState.phase === 'finished' || (rootState.phase === 'play' && rootState.current !== seat)) {
    return {
      chosenAction: null,
      chosenLabel: 'none',
      plannedChoices: [],
      plannedChoiceLabels: [],
      plannedSequence: [],
      policyTopAction: null,
      policyTopLabel: 'none',
      policyTopProb: 0,
      policyTopDeterministic: false,
      rootValue: null,
      overridden: false,
      reason: 'non_play_or_off_turn',
      elapsedMs: Number((performance.now() - started).toFixed(2)),
      stats,
      leafCount: 0,
      topLines: [],
    };
  }

  const rootActions = legalSearchActions(rootSim, seat);
  if (!rootActions.length) {
    if (rootState.phase !== 'play') {
      return {
        chosenAction: null,
        chosenLabel: 'none',
        plannedChoices: [],
        plannedChoiceLabels: [],
        plannedSequence: [],
        policyTopAction: null,
        policyTopLabel: 'none',
        policyTopProb: 0,
        policyTopDeterministic: false,
        rootValue: null,
        overridden: false,
        reason: 'non_play_or_off_turn',
        elapsedMs: Number((performance.now() - started).toFixed(2)),
        stats,
        leafCount: 0,
        topLines: [],
      };
    }
    throw new Error('No legal actions available for search');
  }

  // Step 1: Score root state with PPO Policy + Value.
  const rootBuilt = buildSearchPacket(rootSim, seat, {actions: rootActions});
  stats.batchesCalled++;
  const rootRes = await ppoClient.scoreBatch([rootBuilt.packet], {
    roomId,
    deterministic: true,
    topK: 0,
    resolve: false,
    ...(signal ? {signal} : {}),
  });
  const rootEval = rootRes.results[0];
  const rootValue = rootEval.value;

  const sortedRootPolicy = (rootEval.candidates || [])
    .filter(c => c.kind === 'action')
    .sort((a, b) => b.probability - a.probability);
  const policyTopCand = sortedRootPolicy[0];
  const policyTopAction = policyTopCand?.action || rootActions[0];
  const policyTopProb = policyTopCand?.probability ?? 0;
  const policyTopDeterministic = isDeterministicAction(rootSim, seat, policyTopAction);

  // Only run play-phase within-turn search when it is `seat`'s active turn with >=2 legal actions.
  if (rootState.phase !== 'play' || rootState.current !== seat || rootActions.length === 1) {
    return {
      chosenAction: policyTopAction,
      chosenLabel: describeActionShort(rootSim, seat, policyTopAction),
      plannedChoices: [],
      plannedChoiceLabels: [],
      plannedSequence: [],
      policyTopAction,
      policyTopLabel: describeActionShort(rootSim, seat, policyTopAction),
      policyTopProb,
      policyTopDeterministic,
      rootValue,
      overridden: false,
      reason: (rootState.phase !== 'play' || rootState.current !== seat) ? 'non_play_or_off_turn' : 'single_legal_action',
      elapsedMs: Number((performance.now() - started).toFixed(2)),
      stats,
      leafCount: 0,
      topLines: [],
    };
  }

  // Step 2: Expand deterministic beam up to maxDepth.
  const rootToExpand = selectActionsToExpand(rootSim, seat, rootBuilt.candidates, rootEval, {
    limit: rootBranchLimit,
    includeAnchors: true,
  });
  // Always ensure policyTopAction (when deterministic) is first in expansion order so its baseline is never pruned.
  if (policyTopDeterministic) {
    const idx = rootToExpand.findIndex(x => actionEqual(x.action, policyTopAction));
    if (idx > 0) {
      const [item] = rootToExpand.splice(idx, 1);
      rootToExpand.unshift(item);
    } else if (idx < 0) {
      const cand = rootBuilt.candidates.find(c => actionEqual(c.action, policyTopAction));
      if (cand) rootToExpand.unshift({action: cand.action, id: cand.id, prob: policyTopProb});
    }
  }
  // When our Active is trapped, guarantee any deterministic escape action in hand is included in root expansion.
  if (isTrappedActive(rootSim, seat)) {
    const ownHand = rootSim.p(seat).hand;
    for (const cand of rootBuilt.candidates) {
      if (cand.action.type !== 'play' || !cand.action.id) continue;
      const card = ownHand.find(h => h.id === cand.action.id);
      if (!card || !isEscapeCardForTrappedActive(rootSim, seat, def(card))) continue;
      if (!isDeterministicAction(rootSim, seat, cand.action)) continue;
      if (!rootToExpand.some(x => actionEqual(x.action, cand.action))) {
        const scored = sortedRootPolicy.find(s => actionEqual(s.action, cand.action));
        rootToExpand.push({action: cand.action, id: cand.id, prob: scored?.probability ?? 0.001});
      }
    }
  }

  const baseOwnPrizes = rootState.players[seat].prizes.length;
  const baseOppPrizes = rootState.players[1 - seat].prizes.length;

  const leaves = [];
  let frontier = [];
  const seenAtDepth = new Set();

  // Depth 1 expansion
  for (const item of rootToExpand) {
    if (stats.simulations >= searchBudget) break;
    const stepLabel = describeActionShort(rootSim, seat, item.action);
    const outcomes = await expandAction(rootState, seat, item.action, ppoClient, {
      choiceBranchWidth,
      maxChoiceBranches,
      maxSimulations: searchBudget,
      knownDeckTop: rootDeckKnowledge,
      roomId,
      signal,
      stats,
    });
    for (const [outIdx, out] of outcomes.entries()) {
      const label = out.choiceLabels.length ? `${stepLabel}(${out.choiceLabels.join(',')})` : stepLabel;
      const node = {
        rootAction: item.action,
        rootProb: item.prob,
        rootLabel: stepLabel,
        rootChoiceIds: out.choiceIds || [],
        rootChoiceLabels: out.choiceLabels || [],
        rootChoiceIsPolicyTop: outIdx === 0,
        actionPath: [{action: item.action, ownChoiceIds: out.choiceIds || []}],
        hadNonTrivialOppChoice: Boolean(out.hadNonTrivialOppChoice),
        hadCoinFlip: Boolean(out.hadCoinFlip),
        sequence: [label],
        state: out.state,
        deckKnowledge: out.deckKnowledge,
        depth: 1,
        endedTurn: out.state.phase === 'finished' || out.state.current !== seat,
        prizesTaken: baseOwnPrizes - out.state.players[seat].prizes.length,
        prizesGiven: baseOppPrizes - out.state.players[1 - seat].prizes.length,
      };
      if (node.endedTurn) {
        leaves.push(node);
      } else {
        const sig = stateSignature(node.state, seat);
        if (!seenAtDepth.has(sig)) {
          seenAtDepth.add(sig);
          frontier.push(node);
        }
      }
    }
  }

  // Depths 2 .. maxDepth (+ optional closing attack ply)
  const totalPlies = allowClosingAttack ? maxDepth + 1 : maxDepth;
  for (let depth = 2; depth <= totalPlies && frontier.length > 0 && stats.simulations < searchBudget; depth++) {
    const closingOnly = depth > maxDepth;

    // Score all frontier nodes in ONE batched policy+value call!
    const packets = [];
    const builtList = [];
    const sims = [];
    for (const node of frontier) {
      const sim = makeSim(node.state, null, {knownDeckTop: node.deckKnowledge, seat});
      const actions = legalSearchActions(sim, seat);
      const built = buildSearchPacket(sim, seat, {actions});
      sims.push(sim);
      builtList.push(built);
      packets.push(built.packet);
    }

    stats.batchesCalled++;
    const batchRes = await ppoClient.scoreBatch(packets, {
      roomId,
      deterministic: true,
      topK: 0,
      resolve: false,
      ...(signal ? {signal} : {}),
    });

    // Attach heuristic value to frontier nodes and prioritize:
    // 1. Tactical combo nodes that have an attack immediately ready (e.g. cursedBlast(active) -> phantomDive)
    // 2. Highest intermediate Value, with up to 3 variants per rootAction.
    const scoredFrontier = frontier.map((node, idx) => {
      const hasAttack = builtList[idx].candidates.some(c => c.action.type === 'attack');
      return {
        node,
        sim: sims[idx],
        built: builtList[idx],
        evalRes: batchRes.results[idx],
        v: batchRes.results[idx].value,
        hasAttack,
        sortKey: batchRes.results[idx].value + (hasAttack ? 0.15 : 0),
      };
    }).sort((a, b) => b.sortKey - a.sortKey);

    // Ensure diversity across root actions in the beam so promising 2-step setups aren't starved.
    const beam = [];
    const perRootCount = new Map();
    for (const entry of scoredFrontier) {
      if (beam.length >= beamWidth) break;
      const rk = JSON.stringify(entry.node.rootAction);
      const cnt = perRootCount.get(rk) || 0;
      if (cnt >= 3 && scoredFrontier.length > beamWidth) continue;
      perRootCount.set(rk, cnt + 1);
      beam.push(entry);
    }
    if (beam.length < beamWidth) {
      for (const entry of scoredFrontier) {
        if (beam.length >= beamWidth) break;
        if (!beam.includes(entry)) beam.push(entry);
      }
    }

    const nextFrontier = [];
    const nextSeen = new Set();

    for (const entry of beam) {
      if (stats.simulations >= searchBudget) break;
      let children = selectActionsToExpand(entry.sim, seat, entry.built.candidates, entry.evalRes, {
        limit: childBranchLimit,
        includeAnchors: true,
      });
      if (closingOnly) {
        // Closing ply only expands immediate attacks (and end as baseline).
        children = children.filter(c => c.action.type === 'attack' || c.action.type === 'end');
      }
      if (children.length === 0) {
        leaves.push(entry.node);
        continue;
      }

      for (const child of children) {
        if (stats.simulations >= searchBudget) break;
        const stepLabel = describeActionShort(entry.sim, seat, child.action);
        const outcomes = await expandAction(entry.node.state, seat, child.action, ppoClient, {
          choiceBranchWidth,
          maxChoiceBranches: Math.min(maxChoiceBranches, 3),
          maxSimulations: searchBudget,
          knownDeckTop: entry.node.deckKnowledge,
          roomId,
          signal,
          stats,
        });
        for (const out of outcomes) {
          const label = out.choiceLabels.length ? `${stepLabel}(${out.choiceLabels.join(',')})` : stepLabel;
          const childNode = {
            rootAction: entry.node.rootAction,
            rootProb: entry.node.rootProb,
            rootLabel: entry.node.rootLabel,
            rootChoiceIds: entry.node.rootChoiceIds,
            rootChoiceLabels: entry.node.rootChoiceLabels,
            rootChoiceIsPolicyTop: entry.node.rootChoiceIsPolicyTop,
            actionPath: [...entry.node.actionPath, {action: child.action, ownChoiceIds: out.choiceIds || []}],
            hadNonTrivialOppChoice: entry.node.hadNonTrivialOppChoice || Boolean(out.hadNonTrivialOppChoice),
            hadCoinFlip: entry.node.hadCoinFlip || Boolean(out.hadCoinFlip),
            sequence: [...entry.node.sequence, label],
            state: out.state,
            deckKnowledge: out.deckKnowledge,
            depth,
            endedTurn: out.state.phase === 'finished' || out.state.current !== seat,
            prizesTaken: baseOwnPrizes - out.state.players[seat].prizes.length,
            prizesGiven: baseOppPrizes - out.state.players[1 - seat].prizes.length,
          };
          if (childNode.endedTurn || depth === totalPlies) {
            leaves.push(childNode);
          } else {
            const sig = stateSignature(childNode.state, seat);
            if (!nextSeen.has(sig)) {
              nextSeen.add(sig);
              nextFrontier.push(childNode);
            }
          }
        }
      }
    }
    frontier = nextFrontier;
  }

  // Any remaining unexpanded frontier nodes become leaves.
  for (const node of frontier) leaves.push(node);

  // Close every non-terminal leaf to end-of-turn within the shared simulation budget so leaves
  // share the post-turn (current = 1 - seat) critic distribution without exceeding maxSimulations.
  for (const leaf of leaves) {
    leaf.winStatus = null;
    if (leaf.state.phase !== 'finished' && leaf.state.current === seat) {
      await closeLeafToEndTurn(leaf, seat, {stats, maxSimulations, baseOwnPrizes, baseOppPrizes});
    }
  }

  // Pass 1: Immediately certify unconditional wins (zero non-trivial opponent choices, zero coin flips).
  for (const leaf of leaves) {
    if (leaf.state.phase === 'finished' && leaf.state.winner === seat && !leaf.hadNonTrivialOppChoice && !leaf.hadCoinFlip) {
      leaf.winStatus = 'verifiedWin';
    }
  }
  const hasUnconditionalVerifiedWin = leaves.some(l => l.winStatus === 'verifiedWin');

  // Pass 2: Adversarially verify conditional/random wins within the shared maxSimulations budget.
  // Never substitute `rootState -> end` when verification fails or is truncated!
  for (const leaf of leaves) {
    if (leaf.state.phase === 'finished' && leaf.state.winner === seat && leaf.winStatus !== 'verifiedWin') {
      if (hasUnconditionalVerifiedWin) {
        // An unconditional verifiedWin (e.g. direct `end` deck-out) already exists; never waste
        // verification budget or risk preferring a conditional/coin-flip line over it.
        leaf.winStatus = 'unverified';
        continue;
      }
      const check = await verifyForcedWinAgainstOpponent(rootState, seat, leaf.actionPath, {stats, maxSimulations});
      leaf.winStatus = check.status;
      if (check.status === 'refuted' && check.escapeState) {
        leaf.state = check.escapeState;
        leaf.endedTurn = check.escapeState.phase === 'finished' || check.escapeState.current !== seat;
        if (!leaf.endedTurn) {
          await closeLeafToEndTurn(leaf, seat, {stats, maxSimulations, baseOwnPrizes, baseOppPrizes});
        }
        leaf.prizesTaken = baseOwnPrizes - leaf.state.players[seat].prizes.length;
        leaf.prizesGiven = baseOppPrizes - leaf.state.players[1 - seat].prizes.length;
      }
    }
  }

  // Step 3: Batch-evaluate ALL leaves in ONE forward pass.
  await evaluateLeaves(leaves, seat, ppoClient, {roomId, signal, valueMode, rootValue, stats});

  // Compute pure value + prior score; terminal precedence (`verifiedWin > normal > confirmedLoss`)
  // is enforced independently via `compareLeaf` so unbounded Critic outputs can never break ordering.
  for (const leaf of leaves) {
    const priorBonus = priorWeight * leaf.rootProb;
    leaf.score = leaf.value + priorBonus;
  }

  // Group leaves into:
  // 1) `diagByRoot`: all leaves (kept purely for diagnostic `topLines` reporting).
  // 2) `actionableByRoot` / `actionablePolicyChoiceByRoot`: ONLY closed, verified/normal leaves
  //    (`endedTurn === true && winStatus !== 'unverified'`) used for ALL root arbitration AND
  //    `plannedChoices` emission — guaranteeing an unverified or unclosed leaf can NEVER alter
  //    either the chosen root action OR its choice target!
  const diagByRoot = new Map();
  const actionableByRoot = new Map();
  const actionablePolicyChoiceByRoot = new Map();
  for (const leaf of leaves) {
    const rk = JSON.stringify(leaf.rootAction);
    const prevDiag = diagByRoot.get(rk);
    if (!prevDiag || compareLeaf(leaf, prevDiag) < 0) {
      diagByRoot.set(rk, leaf);
    }
    if (leaf.endedTurn && leaf.winStatus !== 'unverified') {
      const prevAct = actionableByRoot.get(rk);
      if (!prevAct || compareLeaf(leaf, prevAct) < 0) {
        actionableByRoot.set(rk, leaf);
      }
      if (leaf.rootChoiceIsPolicyTop) {
        const prevPol = actionablePolicyChoiceByRoot.get(rk);
        if (!prevPol || compareLeaf(leaf, prevPol) < 0) {
          actionablePolicyChoiceByRoot.set(rk, leaf);
        }
      }
    }
  }

  const rankedLines = [...diagByRoot.values()].sort(compareLeaf);
  const actionableLines = [...actionableByRoot.values()].sort(compareLeaf);
  const bestDet = actionableLines[0] || null;
  const endLine = actionableByRoot.get(JSON.stringify({type: 'end'})) || null;
  const baselineEndV = endLine ? endLine.value : rootValue;

  // Lazy memoized 1-ply public opponent threat check (strictly within `maxSimulations`).
  const ensureOppThreat = async leaf => {
    if (!leaf) return {oppPublicWin: false, oppPublicPrizes: 0, evaluated: true};
    if (leaf.oppThreatChecked) {
      return {
        oppPublicWin: Boolean(leaf.oppPublicWin),
        oppPublicPrizes: leaf.oppPublicPrizes ?? 0,
        evaluated: Boolean(leaf.oppThreatEvaluated),
      };
    }
    leaf.oppThreatChecked = true;
    if (leaf.terminal !== null || leaf.winStatus === 'verifiedWin' || leaf.winStatus === 'unverified' || leaf.state?.phase !== 'play' || leaf.state?.current !== 1 - seat) {
      leaf.oppPublicWin = false;
      leaf.oppPublicPrizes = 0;
      leaf.oppThreatEvaluated = true;
      return {oppPublicWin: false, oppPublicPrizes: 0, evaluated: true};
    }
    const threat = await assessPublicOpponentThreat(leaf.state, seat, {maxAttacks: 2, stats, maxSimulations});
    leaf.oppPublicWin = Boolean(threat.oppPublicWin);
    leaf.oppPublicPrizes = threat.oppPublicPrizes ?? 0;
    leaf.oppThreatEvaluated = Boolean(threat.evaluated);
    return threat;
  };

  // Step 4: Decision arbitration between Policy top action and Best Deterministic Line.
  let chosenAction = policyTopAction;
  let overridden = false;
  let reason = 'keep_policy_top';

  if (bestDet) {
    const bestHasCombat = bestDet.prizesTaken > 0 || bestDet.sequence.some(s => s.startsWith('attack:'));
    if (bestDet.winStatus === 'verifiedWin' && !actionEqual(bestDet.rootAction, policyTopAction)) {
      chosenAction = bestDet.rootAction;
      overridden = true;
      reason = 'deterministic_forced_win';
    } else if (policyTopDeterministic) {
      const policyKey = JSON.stringify(policyTopAction);
      const policyLine = actionablePolicyChoiceByRoot.get(policyKey) || actionableByRoot.get(policyKey);
      // Never override a deterministic PolicyTop whose own rollout wasn't evaluated!
      if (policyLine) {
        const policyUnlocksDraw = unlocksDrawEngine(rootSim, seat, policyTopAction);
        const polNetPrizes = policyLine.prizesTaken - policyLine.prizesGiven;
        const passiveAllowed = !strictGuardrail || policyTopAction.type === 'retreat';
        const polThreat = await ensureOppThreat(policyLine);

        // 4a. Hard lethal-defense guard: if PolicyTop leaves an unconditional public-board lethal
        //     for opponent next turn, prefer any verified non-losing alternative that prevents it.
        if (polThreat.oppPublicWin && policyLine.terminal !== -1) {
          for (const cand of actionableLines.slice(0, 5)) {
            if (actionEqual(cand.rootAction, policyTopAction)) continue;
            if (cand.terminal === -1) continue;
            const candThreat = await ensureOppThreat(cand);
            if (!candThreat.evaluated || candThreat.oppPublicWin) continue;
            let riskOk = true;
            if (cand.hadCoinFlip || cand.hadNonTrivialOppChoice) {
              const safety = await verifyPrizeOverrideSafety(rootState, seat, cand.actionPath, {
                baseOwnPrizes,
                baseOppPrizes,
                stats,
                maxSimulations,
              });
              riskOk = safety.safe;
            }
            if (riskOk) {
              chosenAction = cand.rootAction;
              overridden = true;
              reason = 'avoid_public_opp_lethal';
              break;
            }
          }
        }

        // 4b. Standard suicide-rescue / deterministic prize-gain / retreat blunder guard,
        //     now gated against opening opponent public lethal or bad 2-ply prize trades.
        if (!overridden) {
          for (const cand of actionableLines.slice(0, 3)) {
            if (actionEqual(cand.rootAction, policyTopAction)) break;
            const candNetPrizes = cand.prizesTaken - cand.prizesGiven;
            const strictPrizeImprovement = candNetPrizes > polNetPrizes;
            const policyIsSuicide = policyLine.terminal === -1 && cand.terminal !== -1;
            const allowed = policyIsSuicide || !policyUnlocksDraw || strictPrizeImprovement;
            const requiredMargin = (strictPrizeImprovement || policyIsSuicide) ? detOverrideMargin : passiveOverrideMargin;
            if (
              allowed
              && (policyIsSuicide || strictPrizeImprovement || passiveAllowed)
              && (policyIsSuicide || (cand.score > policyLine.score + requiredMargin && cand.value > policyLine.value + requiredMargin * 0.85))
            ) {
              if (!policyIsSuicide) {
                const candThreat = await ensureOppThreat(cand);
                // Never override into an unconditional public-board loss when PolicyTop survives.
                if (candThreat.oppPublicWin && !polThreat.oppPublicWin) continue;
                // Never override for +1 prize if opponent immediately takes back strictly more visible prizes.
                if (
                  strictPrizeImprovement
                  && candThreat.evaluated
                  && polThreat.evaluated
                  && candThreat.oppPublicPrizes > polThreat.oppPublicPrizes
                  && (candNetPrizes - candThreat.oppPublicPrizes) <= (polNetPrizes - polThreat.oppPublicPrizes)
                ) {
                  continue;
                }
              }
              let riskOk = true;
              if (!policyIsSuicide && strictPrizeImprovement && (cand.hadCoinFlip || cand.hadNonTrivialOppChoice)) {
                const safety = await verifyPrizeOverrideSafety(rootState, seat, cand.actionPath, {
                  baseOwnPrizes,
                  baseOppPrizes,
                  requiredMinNetPrizes: polNetPrizes + 1,
                  stats,
                  maxSimulations,
                });
                riskOk = safety.safe;
              }
              if (riskOk) {
                chosenAction = cand.rootAction;
                overridden = true;
                reason = policyIsSuicide ? 'avoid_terminal_loss' : strictPrizeImprovement ? 'deterministic_prize_gain' : 'retreat_blunder_guard';
                break;
              }
            }
          }
        }

        // 4c. Free 2-prize exposure guard: if a passive/non-scoring PolicyTop exposes >=2 guaranteed
        //     visible prizes next turn and an alternative saves >=2 prizes without sacrificing value.
        if (!overridden && !policyUnlocksDraw && polNetPrizes <= 0 && polThreat.evaluated && polThreat.oppPublicPrizes >= 2) {
          for (const cand of actionableLines.slice(0, 5)) {
            if (actionEqual(cand.rootAction, policyTopAction)) continue;
            if (cand.terminal === -1) continue;
            const candNetPrizes = cand.prizesTaken - cand.prizesGiven;
            if (candNetPrizes < polNetPrizes) continue;
            if (cand.value < policyLine.value - 0.05) continue;
            const candThreat = await ensureOppThreat(cand);
            if (!candThreat.evaluated || candThreat.oppPublicWin) continue;
            if (candThreat.oppPublicPrizes > polThreat.oppPublicPrizes - 2) continue;
            let riskOk = true;
            if (cand.hadCoinFlip || cand.hadNonTrivialOppChoice) {
              const safety = await verifyPrizeOverrideSafety(rootState, seat, cand.actionPath, {
                baseOwnPrizes,
                baseOppPrizes,
                stats,
                maxSimulations,
              });
              riskOk = safety.safe;
            }
            if (riskOk) {
              chosenAction = cand.rootAction;
              overridden = true;
              reason = 'avoid_public_opp_ko';
              break;
            }
          }
        }

        // 4d. Trapped-active escape guard: if our Active is genuinely trapped (e.g. Bloodmoon Ursaluna ex
        //     at 0 energy, retreat 3) and PolicyTop ends the turn without attacking or escaping, prefer
        //     a deterministic line that actually escapes the trapped Active or unlocks an attack.
        const rootTrapped = isTrappedActive(rootSim, seat);
        const policyHasAttack = policyLine.sequence.some(s => s.startsWith('attack:'));
        const policyStillTrapped = rootTrapped && !policyHasAttack && policyLine.state && isTrappedActive(makeSim(policyLine.state, null, {knownDeckTop, seat}), seat);
        if (!overridden && policyStillTrapped && !policyUnlocksDraw && polNetPrizes <= 0) {
          for (const cand of actionableLines.slice(0, 8)) {
            if (actionEqual(cand.rootAction, policyTopAction)) continue;
            if (cand.terminal === -1) continue;
            const candNetPrizes = cand.prizesTaken - cand.prizesGiven;
            if (candNetPrizes < polNetPrizes) continue;
            const candHasAttack = cand.sequence.some(s => s.startsWith('attack:'));
            const candEscaped = candHasAttack || (cand.state && !isTrappedActive(makeSim(cand.state, null, {knownDeckTop, seat}), seat));
            if (!candEscaped) continue;
            if (cand.value < policyLine.value - (candHasAttack ? 0.12 : 0.08)) continue;
            const candThreat = await ensureOppThreat(cand);
            if (candThreat.oppPublicWin && !polThreat.oppPublicWin) continue;
            let riskOk = true;
            if (cand.hadCoinFlip || cand.hadNonTrivialOppChoice) {
              const safety = await verifyPrizeOverrideSafety(rootState, seat, cand.actionPath, {
                baseOwnPrizes,
                baseOppPrizes,
                stats,
                maxSimulations,
              });
              riskOk = safety.safe;
            }
            if (riskOk) {
              chosenAction = cand.rootAction;
              overridden = true;
              reason = 'trapped_active_escape';
              break;
            }
          }
        }
      }
    } else {
      // Policy top action is stochastic (draw / search).
      // Only override when the stochastic action ACTUALLY conflicts with bestDet (e.g. fills last bench slot
      // needed by Bloodmoon, or wipes hand cards needed for a prize KO) AND bestDet takes prizes with clear gain.
      const conflicts = stochasticConflictsWithLine(rootSim, seat, policyTopAction, bestDet);
      const requirePrize = strictGuardrail ? bestDet.prizesTaken > 0 : bestHasCombat;
      if (conflicts && requirePrize && bestDet.value > baselineEndV + stochasticOverrideMargin) {
        const bestThreat = await ensureOppThreat(bestDet);
        const endThreat = endLine ? await ensureOppThreat(endLine) : {oppPublicWin: false};
        let riskOk = !(bestThreat.oppPublicWin && !endThreat.oppPublicWin);
        if (riskOk && (bestDet.hadCoinFlip || bestDet.hadNonTrivialOppChoice)) {
          const safety = await verifyPrizeOverrideSafety(rootState, seat, bestDet.actionPath, {
            baseOwnPrizes,
            baseOppPrizes,
            requirePositiveTaken: true,
            stats,
            maxSimulations,
          });
          riskOk = safety.safe;
        }
        if (riskOk) {
          chosenAction = bestDet.rootAction;
          overridden = true;
          reason = 'beat_conflicting_stochastic';
        } else {
          reason = 'keep_stochastic_policy';
        }
      } else {
        reason = conflicts ? 'keep_stochastic_policy' : 'defer_to_nonconflicting_stochastic';
      }
    }
  }

  const chosenKey = JSON.stringify(chosenAction);
  const chosenLine = actionableByRoot.get(chosenKey) || null;
  const chosenPolicyChoiceLine = actionablePolicyChoiceByRoot.get(chosenKey) || null;
  // Only emit plannedChoices if (a) action was overridden, (b) forced terminal win,
  // (c) avoids terminal suicide or public opponent lethal, (d) strictly more net prizes with clear
  // Value gain (risk-verified and not opening opponent lethal), or (only when !strictGuardrail) soft choiceOverrideMargin.
  let emitPlannedChoices = false;
  if (chosenLine && chosenLine.rootChoiceIds?.length) {
    if (overridden || chosenLine.winStatus === 'verifiedWin') {
      emitPlannedChoices = true;
    } else if (!chosenLine.rootChoiceIsPolicyTop && chosenPolicyChoiceLine) {
      const altNet = chosenLine.prizesTaken - chosenLine.prizesGiven;
      const polNet = chosenPolicyChoiceLine.prizesTaken - chosenPolicyChoiceLine.prizesGiven;
      const polSuicide = chosenPolicyChoiceLine.terminal === -1 && chosenLine.terminal !== -1;
      const softChoiceOk = !strictGuardrail && chosenLine.value > chosenPolicyChoiceLine.value + choiceOverrideMargin;
      if (polSuicide || softChoiceOk) {
        emitPlannedChoices = true;
      } else {
        const polChoiceThreat = await ensureOppThreat(chosenPolicyChoiceLine);
        const altChoiceThreat = await ensureOppThreat(chosenLine);
        if (polChoiceThreat.oppPublicWin && altChoiceThreat.evaluated && !altChoiceThreat.oppPublicWin && chosenLine.terminal !== -1) {
          let riskOk = true;
          if (chosenLine.hadCoinFlip || chosenLine.hadNonTrivialOppChoice) {
            const safety = await verifyPrizeOverrideSafety(rootState, seat, chosenLine.actionPath, {
              baseOwnPrizes,
              baseOppPrizes,
              stats,
              maxSimulations,
            });
            riskOk = safety.safe;
          }
          if (riskOk) emitPlannedChoices = true;
        } else if (
          altNet > polNet
          && chosenLine.value > chosenPolicyChoiceLine.value + detOverrideMargin
          && !(altChoiceThreat.oppPublicWin && !polChoiceThreat.oppPublicWin)
        ) {
          let riskOk = true;
          if (chosenLine.hadCoinFlip || chosenLine.hadNonTrivialOppChoice) {
            const safety = await verifyPrizeOverrideSafety(rootState, seat, chosenLine.actionPath, {
              baseOwnPrizes,
              baseOppPrizes,
              requiredMinNetPrizes: polNet + 1,
              stats,
              maxSimulations,
            });
            riskOk = safety.safe;
          }
          if (riskOk) emitPlannedChoices = true;
        }
      }
    }
  }
  return {
    chosenAction,
    chosenLabel: describeActionShort(rootSim, seat, chosenAction),
    plannedChoices: emitPlannedChoices ? chosenLine.rootChoiceIds : [],
    plannedChoiceLabels: emitPlannedChoices ? (chosenLine.rootChoiceLabels || []) : [],
    plannedSequence: chosenLine?.sequence || [],
    policyTopAction,
    policyTopLabel: describeActionShort(rootSim, seat, policyTopAction),
    policyTopProb,
    policyTopDeterministic,
    rootValue,
    overridden,
    reason,
    elapsedMs: Number((performance.now() - started).toFixed(2)),
    stats,
    leafCount: leaves.length,
    topLines: rankedLines.slice(0, 8).map(l => ({
      rootLabel: l.rootLabel,
      rootChoiceLabels: l.rootChoiceLabels || [],
      rootProb: Number(l.rootProb.toFixed(4)),
      sequence: l.sequence,
      depth: l.depth,
      endedTurn: l.endedTurn,
      terminal: l.terminal,
      winStatus: l.winStatus,
      value: Number(l.value.toFixed(4)),
      vOwn: Number(l.vOwn.toFixed(4)),
      vNegOpp: l.vNegOpp === null || l.vNegOpp === undefined ? null : Number(l.vNegOpp.toFixed(4)),
      score: Number(l.score.toFixed(4)),
      prizesTaken: l.prizesTaken,
      prizesGiven: l.prizesGiven,
      oppPublicWin: Boolean(l.oppPublicWin),
      oppPublicPrizes: l.oppPublicPrizes ?? 0,
    })),
  };
}
