#!/usr/bin/env node
/**
 * Stage 9.0 standalone search simulation worker (JSONL over stdin/stdout).
 *
 * Strictly isolated from `tools/training-env.mjs` and `training/env.mjs` so
 * `rulesFingerprint`, `coreFingerprint`, `layoutFingerprint`, and `stage7Fingerprint`
 * remain 100% unchanged.
 *
 * Produces observation packets with the exact same schema as `TrainingEnv` so the
 * existing Python `Encoder` + `ChoiceController` + PyTorch policy/value network can
 * evaluate simulated worlds directly without any adapter layer.
 */
import readline from 'node:readline';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {Game, RuleError, ActionCancelled, CHOICE_BACK, energyPaymentValid} from '../dist/engine.js';
import {DECKS} from '../dist/data.js';
import {visibleBattleState, legalBattleActions} from '../dist/battle-records.js';
import {numericChoiceValue} from '../server/ai-policy.mjs';
import {trainingFieldFacts} from '../training/features.mjs';
import {trainingActionFacts, trainingChoiceFacts, trainingResourceFacts} from '../training/decision-facts.mjs';
import {BeliefTracker, determinizeState, seededRng} from '../training/determinize.mjs';

const actionFeature = (g, seat, a) => {
  const c = g.p(seat).hand.find(c => c.id === a.id);
  const m = [g.p(seat).active, ...g.p(seat).bench].filter(Boolean).find(m => m.id === a.id);
  return {
    type: a.type,
    ...(a.id ? {sourceId: a.id} : {}),
    ...(c ? {cardKey: c.key} : m ? {cardKey: m.stack.at(-1).key} : {}),
    ...Object.fromEntries(['index', 'copyIndex', 'nightId'].filter(k => a[k] !== undefined).map(k => [k, a[k]])),
  };
};

export class SearchSlot {
  #game; #seed; #pending = null; #task = null; #error = null; #waiters = [];
  #locked = false; #ending = false; #episode = 1; #index = 0; #steps = 0;
  #truncated = false; #interrupted = false; #reason = ''; #context = null;
  #decision = null; #lastResult = null; #limits;

  constructor(game, seed = 1, {maxSteps = 400, maxTurns = 100} = {}) {
    this.#game = game;
    this.#seed = seed >>> 0;
    this.#limits = {maxSteps, maxTurns};
  }

  hasPending() {
    return Boolean(this.#pending || this.#task);
  }

  #notify() {
    for (const done of this.#waiters.splice(0)) done();
  }

  async #wait() {
    while (this.#task && !this.#pending) {
      await new Promise(resolve => this.#waiters.push(resolve));
    }
    if (this.#error) {
      const e = this.#error;
      this.#error = null;
      throw e;
    }
  }

  async #interrupt() {
    if (this.#pending) {
      const pending = this.#pending;
      this.#pending = null;
      pending.reject(new ActionCancelled('Search simulation closed'));
    }
    if (this.#task) await this.#task;
  }

  #choose(spec) {
    return new Promise((resolve, reject) => {
      this.#pending = {spec, resolve, reject};
      this.#notify();
    });
  }

  #actor() {
    if (this.#pending) return this.#pending.spec.owner;
    const s = this.#game.s;
    return s.phase === 'setup' ? (s.setupDone[0] ? 1 : 0) : s.current;
  }

  #run(action, seat) {
    const p = this.#game.p(seat);
    this.#context = {
      seat,
      action,
      selections: [],
      decisionIndex: this.#index,
      cardId: action.type === 'play' ? action.id : null,
      cardKey: p.hand.find(c => c.id === action.id)?.key || [p.active, ...p.bench].find(m => m?.id === action.id)?.stack.at(-1).key,
    };
    const context = this.#context;
    this.#game.attackResult = action.type === 'attack' ? {hpLoss: 0, knockOuts: 0, activeKO: false, counterKOs: 0} : null;
    const result = status => {
      this.#lastResult = {id: `${this.#episode}:${context.decisionIndex}`, seat, status, type: action.type};
      if (status === 'completed' && this.#game.attackResult) {
        this.#lastResult.attack = {...this.#game.attackResult};
      }
    };
    const s = this.#game.s;
    if (s.phase === 'setup' && (action.type !== 'ready' || !s.setupDone[1 - seat])) {
      this.#game.setupAction(action, seat);
      result('completed');
      return;
    }
    if (s.phase === 'setup') s.current = seat;
    this.#task = this.#game.act(action, spec => this.#choose(spec))
      .then(() => result('completed'))
      .catch(error => {
        result(this.#ending ? 'interrupted' : error instanceof ActionCancelled ? 'cancelled' : 'failed');
        if (!this.#ending && !(error instanceof ActionCancelled)) this.#error = error;
      })
      .finally(() => {
        this.#pending = null;
        this.#task = null;
        this.#notify();
      });
  }

  observe(observer = null) {
    const g = this.#game;
    const s = g.s;
    const terminated = s.phase === 'finished';
    const done = terminated || this.#truncated;
    const seat = observer ?? this.#actor();
    const state = visibleBattleState({...s, logs: s.logs.slice(-12)}, seat);
    const rewards = terminated ? [0, 1].map(i => s.winner === 'tie' ? 0 : s.winner === i ? 1 : -1) : [0, 0];
    const base = {
      episode: this.#episode,
      steps: this.#steps,
      player: seat,
      observation: {
        state,
        knownDeckTop: g.deckKnowledge.facts(seat),
        fieldFacts: trainingFieldFacts(g, seat),
      },
      rewards,
      terminated,
      truncated: this.#truncated,
      info: {
        seed: this.#seed,
        first: s.first,
        reason: done ? (this.#reason || s.reason) : '',
        winner: terminated ? s.winner : null,
        ...(this.#lastResult ? {lastActionResult: structuredClone(this.#lastResult)} : {}),
        ...(this.#context ? {engineActionId: `${this.#episode}:${this.#context.decisionIndex}`} : {}),
        ...(this.#interrupted ? {interruptedAction: true} : {}),
        ...(this.#context?.seat === seat ? {actionContext: structuredClone(this.#context)} : {}),
      },
    };
    if (done) {
      this.#decision = null;
      return {...base, decision: null};
    }
    const id = `${this.#episode}:${this.#index}`;
    if (this.#pending) {
      const spec = this.#pending.spec;
      const ordered = [...spec.options];
      if (!spec.view && !spec.hidden && ordered.every(o => o.card?.key && !o.mon)) {
        ordered.sort((a, b) => a.card.key.localeCompare(b.card.key) || a.id.localeCompare(b.id));
      }
      const facts = trainingChoiceFacts(g, seat, spec, this.#context);
      const resource = trainingResourceFacts(g, seat, spec, this.#context);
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
      this.#decision = {id, kind: 'choice', ordered, spec};
      return {
        ...base,
        decision: {
          id,
          kind: 'choice',
          choice,
          allowedOperations: ['select', ...(spec.canCancel ? ['cancel'] : []), ...(spec.backLabel ? ['back'] : [])],
        },
      };
    }
    const actions = legalBattleActions(g, seat);
    if (!actions.length) throw new RuleError('Search slot has no legal decision');
    const cache = new Map();
    this.#decision = {id, kind: 'action', actions};
    return {
      ...base,
      decision: {
        id,
        kind: 'action',
        candidates: actions.map((a, i) => {
          const features = actionFeature(g, seat, a);
          const key = a.type === 'play' ? `play:${features.cardKey}` : JSON.stringify(a);
          if (!cache.has(key)) cache.set(key, trainingActionFacts(g, seat, a));
          const facts = cache.get(key);
          return {id: `a${i}`, action: structuredClone(a), features: {...features, ...(facts ? {ruleFacts: facts} : {})}};
        }),
      },
    };
  }

  async step(selection) {
    if (this.#locked) throw new RuleError('Slot operation already in progress');
    this.#locked = true;
    try {
      if (this.#truncated || this.#game.s.phase === 'finished') {
        throw new RuleError('Simulated episode is not active');
      }
      const d = this.#decision;
      if (!selection || selection.decisionId !== d?.id) {
        throw new RuleError(`Stale decisionId: expected ${d?.id}, got ${selection?.decisionId}`);
      }
      if (d.kind === 'action') {
        const index = typeof selection.actionId === 'string' ? Number(selection.actionId.match(/^a(\d+)$/)?.[1]) : NaN;
        const action = d.actions[index];
        if (!action || selection.actionId !== `a${index}`) throw new RuleError('Unknown actionId');
        const seat = this.#actor();
        if (action.type === 'concede') {
          this.#context = {seat, action, decisionIndex: this.#index, cardId: null};
          this.#game.finish(1 - seat, `${this.#game.p(seat).name}认输`);
          this.#lastResult = {id: d.id, seat, status: 'completed', type: 'concede'};
        } else {
          this.#run(action, seat);
        }
      } else {
        const {operation = 'select', ids = []} = selection;
        const spec = d.spec;
        let answer;
        if (operation === 'cancel' && spec.canCancel) answer = null;
        else if (operation === 'back' && spec.backLabel) answer = CHOICE_BACK;
        else if (operation === 'select') {
          if (!Array.isArray(ids) || new Set(ids).size !== ids.length || ids.length < spec.min || ids.length > spec.max) {
            throw new RuleError('Invalid selection count');
          }
          const indexes = ids.map(id => typeof id === 'string' && /^o\d+$/.test(id) ? Number(id.slice(1)) : -1);
          if (indexes.some((i, n) => i < 0 || i >= d.ordered.length || ids[n] !== `o${i}`)) {
            throw new RuleError('Unknown option ID');
          }
          answer = indexes.map(i => d.ordered[i].id);
          if (spec.energyCost !== undefined && !energyPaymentValid(spec.options, answer, spec.energyCost)) {
            throw new RuleError('Invalid Energy payment');
          }
        } else {
          throw new RuleError('Operation not allowed');
        }
        if (operation === 'select' && !spec.hidden && this.#context?.seat === spec.owner) {
          const selected = d.ordered.filter(o => answer.includes(o.id));
          this.#context.selections.push({
            title: spec.title,
            optionIds: answer,
            cards: selected.filter(o => o.card && !o.card.hidden).map(o => o.card.key),
            targets: selected.filter(o => o.mon).map(o => ({id: o.mon.id, cardKey: o.mon.stack.at(-1).key})),
          });
          this.#context.selections = this.#context.selections.slice(-12);
        }
        const p = this.#pending;
        this.#pending = null;
        p.resolve(answer);
      }
      this.#index++;
      this.#steps++;
      this.#decision = null;
      await this.#wait();
      if (this.#game.s.phase !== 'finished' && (this.#steps >= this.#limits.maxSteps || this.#game.s.turn > this.#limits.maxTurns)) {
        this.#reason = this.#steps >= this.#limits.maxSteps ? 'max_steps' : 'max_turns';
        this.#interrupted = !!this.#pending;
        this.#ending = true;
        await this.#interrupt();
        this.#ending = false;
        this.#truncated = true;
      }
      return this.observe();
    } finally {
      this.#locked = false;
    }
  }

  // Public coin outcomes are locked only until the observed choice is reached.
  // Game.random commits the action. Preserve that side effect and advance the
  // simulation RNG normally, without using the live game's random state.
  replayFlips(flips) {
    if (!Array.isArray(flips) || flips.some(x => typeof x !== 'boolean')) {
      throw new RuleError('Invalid public coin results');
    }
    const game = this.#game;
    const random = game.random;
    let used = 0;
    if (flips.length) {
      game.random = function () {
        const draw = random.call(this);
        return used < flips.length ? (flips[used++] ? 0.25 : 0.75) : draw;
      };
    }
    return () => {
      if (flips.length) delete game.random;
      if (used !== flips.length) throw new RuleError('Public coin results did not match choice replay');
    };
  }

  clone(rngSeed = null) {
    if (this.hasPending()) {
      throw new RuleError('Cannot clone a SearchSlot mid-choice; clone at root action nodes');
    }
    const nextSeed = (rngSeed ?? (this.#seed + 104729)) >>> 0;
    const clonedState = structuredClone(this.#game.s);
    const clonedGame = new Game(clonedState, seededRng(nextSeed));
    clonedGame.deckKnowledge.seats = structuredClone(this.#game.deckKnowledge.seats);
    const copy = new SearchSlot(clonedGame, nextSeed, this.#limits);
    copy.#episode = this.#episode;
    copy.#index = this.#index;
    copy.#steps = this.#steps;
    copy.#truncated = this.#truncated;
    copy.#reason = this.#reason;
    return copy;
  }

  async promoteAndAdvance(seat, monId, advanceMode = 'none') {
    if (this.#locked) throw new RuleError('Slot operation already in progress');
    if (this.hasPending()) throw new RuleError('Cannot promote on a slot with pending choice');
    this.#locked = true;
    try {
      const g = this.#game;
      if (this.#truncated || g.s.phase !== 'play') {
        throw new RuleError('Simulated episode is not in play phase');
      }
      const p = g.p(seat);
      if (p.active) throw new RuleError('Player already has an active Pokemon');
      if (!p.bench.some(m => m.id === monId)) throw new RuleError(`Bench Pokemon ${monId} not found`);
      g.switchTo(p, monId);
      this.#index++;
      this.#steps++;
      this.#decision = null;
      if (advanceMode === 'endTurn') {
        const actor = g.p();
        const actMon = actor.active;
        // Faithful mirror of engine.js post-attack Festival Lead 2nd-attack branch
        if (actMon && g.abilityEffect(actMon) === 'festival' && g.s.stadium?.card.key === 'grounds' && !actor.flags.combo) {
          actor.flags.combo = true;
        } else {
          this.#task = g.endTurn(spec => this.#choose(spec))
            .catch(error => {
              if (!this.#ending && !(error instanceof ActionCancelled)) this.#error = error;
            })
            .finally(() => {
              this.#pending = null;
              this.#task = null;
              this.#notify();
            });
          await this.#wait();
        }
      } else if (advanceMode === 'afterCheckup') {
        if (g.s.phase !== 'finished') {
          g.s.current = 1 - g.s.current;
          g.beginTurn();
        }
      }
      return this.observe();
    } finally {
      this.#locked = false;
    }
  }

  async applyOpponentTurnBoardChoice(seat, mode, monIds) {
    if (this.#locked) throw new RuleError('Slot operation already in progress');
    if (this.hasPending()) throw new RuleError('Cannot apply opponent-turn board choice on a slot with pending choice');
    this.#locked = true;
    try {
      const g = this.#game;
      if (this.#truncated || g.s.phase !== 'play') {
        throw new RuleError('Simulated episode is not in play phase');
      }
      const p = g.p(seat);
      if (!Array.isArray(monIds) || !monIds.length || new Set(monIds).size !== monIds.length) {
        throw new RuleError('Invalid monIds for opponent-turn board choice');
      }
      if (mode === 'bench_discard') {
        for (const monId of monIds) {
          const idx = p.bench.findIndex(m => m.id === monId);
          if (idx < 0) throw new RuleError(`Bench Pokemon ${monId} not found`);
          const [m] = p.bench.splice(idx, 1);
          p.discard.push(...m.stack, ...m.energies, ...(m.tool ? [m.tool] : []));
        }
      } else if (mode === 'bench_switch') {
        if (monIds.length !== 1) throw new RuleError('bench_switch requires exactly 1 monId');
        if (!p.active) throw new RuleError('Player has no active Pokemon to switch');
        if (!p.bench.some(m => m.id === monIds[0])) throw new RuleError(`Bench Pokemon ${monIds[0]} not found`);
        g.switchTo(p, monIds[0]);
      } else {
        throw new RuleError(`Unknown opponent-turn board choice mode: ${mode}`);
      }
      this.#index++;
      this.#steps++;
      this.#decision = null;
      return this.observe();
    } finally {
      this.#locked = false;
    }
  }

  async close() {
    this.#ending = true;
    await this.#interrupt();
    this.#ending = false;
    this.#decision = null;
  }
}

function loadArchetypeCatalog(customDeckFile = null) {
  const catalog = [...DECKS];
  if (customDeckFile) {
    const raw = JSON.parse(readFileSync(resolve(customDeckFile), 'utf8'));
    const extras = Array.isArray(raw) ? raw : (raw.decks || []);
    for (const d of extras) {
      if (d?.list) catalog.push(d);
    }
  }
  return catalog;
}

function canonicalActionSig(a) {
  return JSON.stringify(Object.fromEntries(Object.entries(a).sort(([x], [y]) => x.localeCompare(y))));
}

function resolveSemanticChoiceSelection(packet, sem) {
  const d = packet?.decision;
  if (!d || d.kind !== 'choice') return null;
  const op = sem?.operation || 'select';
  if (op === 'cancel' || op === 'back') {
    if (!(d.allowedOperations || []).includes(op)) return null;
    return {decisionId: d.id, operation: op, ids: []};
  }
  const options = d.choice?.options || [];
  const used = new Set();
  const ids = [];
  for (const sig of sem?.optionSigs || []) {
    let found = null;
    if (sig.monId) {
      found = options.find(o => !used.has(o.id) && o.mon?.id === sig.monId);
    }
    if (!found && sig.cardId) {
      found = options.find(o => !used.has(o.id) && o.card?.id === sig.cardId);
    }
    if (!found && sig.cardKey) {
      found = options.find(o => !used.has(o.id) && !o.mon && o.card?.key === sig.cardKey);
      if (!found) found = options.find(o => !used.has(o.id) && o.card?.key === sig.cardKey);
    }
    if (!found && sig.label !== undefined) {
      found = options.find(o => !used.has(o.id) && o.label === sig.label);
    }
    if (!found && sig.value !== undefined) {
      found = options.find(o => !used.has(o.id) && o.value === sig.value);
    }
    if (!found) return null;
    used.add(found.id);
    ids.push(found.id);
  }
  return {decisionId: d.id, operation: 'select', ids};
}

if (import.meta.url === `file://${process.argv[1]}`) {
  let archetypeCatalog = [...DECKS];
  let defaultLimits = {maxSteps: 400, maxTurns: 100};
  const slots = new Map();
  const trackers = new Map();

  const rl = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  const reply = (requestId, payload) => {
    process.stdout.write(JSON.stringify({requestId, ...payload}) + '\n');
  };

  const handle = async req => {
    const {command} = req;
    if (command === 'configure') {
      const opts = req.options || {};
      archetypeCatalog = loadArchetypeCatalog(opts.customDeckFile || null);
      defaultLimits = {
        maxSteps: opts.maxSteps ?? 400,
        maxTurns: opts.maxTurns ?? 100,
      };
      return {archetypes: archetypeCatalog.length, ...defaultLimits};
    }
    if (command === 'belief_create') {
      const {trackerId, seat, ownDeckList = null} = req;
      trackers.set(trackerId, new BeliefTracker(seat, ownDeckList));
      return {trackerId, seat};
    }
    if (command === 'belief_observe') {
      const {trackerId, packet} = req;
      const tracker = trackers.get(trackerId);
      if (!tracker) throw new RuleError(`Unknown trackerId: ${trackerId}`);
      tracker.observe(packet);
      return {
        trackerId,
        inferredPrizes: tracker.inferredPrizes(),
        ownPrizeExact: structuredClone(tracker.ownPrizeExact),
        knownOppHand: structuredClone(tracker.knownOppHand),
        revealedOppKeys: [...tracker.revealedOppKeys].sort(),
      };
    }
    if (command === 'belief_observe_many') {
      const out = [];
      for (const item of req.items || []) {
        const tracker = trackers.get(item.trackerId);
        if (!tracker) throw new RuleError(`Unknown trackerId: ${item.trackerId}`);
        tracker.observe(item.packet);
        out.push({
          trackerId: item.trackerId,
          ownPrizeExact: structuredClone(tracker.ownPrizeExact),
          knownOppHand: structuredClone(tracker.knownOppHand),
          revealedOppKeys: [...tracker.revealedOppKeys].sort(),
        });
      }
      return out;
    }
    if (command === 'belief_release') {
      for (const id of req.trackerIds || (req.trackerId ? [req.trackerId] : [])) {
        trackers.delete(id);
      }
      return {activeTrackers: trackers.size};
    }
    if (command === 'determinize') {
      const {slotId, visibleState, knownDeckTop = null, belief = null, trackerId = null, minOwnDeckCounts = null, seat, seed = 1, jitterSlots = 4, posteriorTemp = 1.0} = req;
      const old = slots.get(slotId);
      if (old) await old.close();
      const resolvedBelief = trackerId ? trackers.get(trackerId) : belief;
      const det = determinizeState(visibleState, seat, {
        seed, knownDeckTop, belief: resolvedBelief, minOwnDeckCounts, archetypeCatalog, jitterSlots, posteriorTemp,
      });
      const slot = new SearchSlot(det.game, seed, defaultLimits);
      slots.set(slotId, slot);
      return {slotId, packet: slot.observe(), meta: det.meta};
    }
    if (command === 'determinize_many') {
      const out = [];
      for (const item of req.items || []) {
        const old = slots.get(item.slotId);
        if (old) await old.close();
        const resolvedBelief = item.trackerId ? trackers.get(item.trackerId) : (item.belief ?? null);
        const det = determinizeState(item.visibleState, item.seat, {
          seed: item.seed ?? 1,
          knownDeckTop: item.knownDeckTop ?? null,
          belief: resolvedBelief,
          minOwnDeckCounts: item.minOwnDeckCounts ?? null,
          archetypeCatalog,
          jitterSlots: item.jitterSlots ?? 4,
          posteriorTemp: item.posteriorTemp ?? 1.0,
        });
        const slot = new SearchSlot(det.game, item.seed ?? 1, defaultLimits);
        slots.set(item.slotId, slot);
        out.push({slotId: item.slotId, packet: slot.observe(), meta: det.meta});
      }
      return out;
    }
    if (command === 'clone_slot') {
      const src = slots.get(req.fromSlotId);
      if (!src) throw new RuleError(`Unknown fromSlotId: ${req.fromSlotId}`);
      const old = slots.get(req.toSlotId);
      if (old) await old.close();
      const copy = src.clone(req.rngSeed ?? null);
      slots.set(req.toSlotId, copy);
      return {slotId: req.toSlotId, packet: copy.observe()};
    }
    if (command === 'clone_and_step_many') {
      const out = [];
      for (const item of req.items || []) {
        const src = slots.get(item.fromSlotId);
        if (!src) {
          out.push({slotId: item.toSlotId, error: {message: `Unknown fromSlotId: ${item.fromSlotId}`}});
          continue;
        }
        const old = slots.get(item.toSlotId);
        if (old) await old.close();
        try {
          const copy = src.clone(item.rngSeed ?? null);
          slots.set(item.toSlotId, copy);
          const initPkt = copy.observe();
          if (item.actionSignature !== undefined) {
            const cand = (initPkt.decision?.candidates || []).find(
              c => canonicalActionSig(c.action) === item.actionSignature
            );
            if (!cand) {
              out.push({slotId: item.toSlotId, error: {message: 'Candidate action not legal in cloned world'}});
              continue;
            }
            const after = await copy.step({decisionId: initPkt.decision.id, actionId: cand.id});
            out.push({slotId: item.toSlotId, transition: after});
          } else {
            out.push({slotId: item.toSlotId, transition: initPkt});
          }
        } catch (error) {
          out.push({slotId: item.toSlotId, error: {message: error.message}});
        }
      }
      return out;
    }
    if (command === 'clone_and_replay_choice_many') {
      const out = [];
      for (const item of req.items || []) {
        const src = slots.get(item.fromSlotId);
        if (!src) {
          out.push({slotId: item.toSlotId, error: {message: `Unknown fromSlotId: ${item.fromSlotId}`}});
          continue;
        }
        const old = slots.get(item.toSlotId);
        if (old) await old.close();
        try {
          const copy = src.clone(item.rngSeed ?? null);
          slots.set(item.toSlotId, copy);
          let curPkt = copy.observe();
          // 1. Replay initiating root action
          const cand = (curPkt.decision?.candidates || []).find(
            c => canonicalActionSig(c.action) === item.rootActionSignature
          );
          if (!cand) {
            out.push({slotId: item.toSlotId, error: {message: 'Root action not legal during choice replay'}});
            continue;
          }
          const finishReplay = copy.replayFlips(item.revealedFlips ?? []);
          curPkt = await copy.step({decisionId: curPkt.decision.id, actionId: cand.id});
          // 2. Replay prior choice prefix within the same transaction
          let replayOk = true;
          for (const pref of item.prefixSelections || []) {
            const sel = resolveSemanticChoiceSelection(curPkt, pref);
            if (!sel) {
              replayOk = false;
              break;
            }
            curPkt = await copy.step(sel);
          }
          finishReplay();
          if (!replayOk || curPkt.decision?.kind !== 'choice'
              || (item.currentChoiceTitle && curPkt.decision.choice?.title !== item.currentChoiceTitle)) {
            out.push({slotId: item.toSlotId, error: {message: 'Choice replay diverged from expected menu'}});
            continue;
          }
          // 3. Execute this candidate branch's choice selection!
          const branchSel = resolveSemanticChoiceSelection(curPkt, item.branchSelection);
          if (!branchSel) {
            out.push({slotId: item.toSlotId, error: {message: 'Candidate choice option unavailable in determinized world'}});
            continue;
          }
          const after = await copy.step(branchSel);
          out.push({slotId: item.toSlotId, transition: after});
        } catch (error) {
          out.push({slotId: item.toSlotId, error: {message: error.message}});
        }
      }
      return out;
    }
    if (command === 'clone_and_promote_many') {
      const out = [];
      for (const item of req.items || []) {
        const src = slots.get(item.fromSlotId);
        if (!src) {
          out.push({slotId: item.toSlotId, error: {message: `Unknown fromSlotId: ${item.fromSlotId}`}});
          continue;
        }
        const old = slots.get(item.toSlotId);
        if (old) await old.close();
        try {
          const copy = src.clone(item.rngSeed ?? null);
          slots.set(item.toSlotId, copy);
          const after = await copy.promoteAndAdvance(item.seat, item.monId, item.advanceMode || 'none');
          out.push({slotId: item.toSlotId, transition: after});
        } catch (error) {
          out.push({slotId: item.toSlotId, error: {message: error.message}});
        }
      }
      return out;
    }
    if (command === 'clone_and_opp_board_many') {
      const out = [];
      for (const item of req.items || []) {
        const src = slots.get(item.fromSlotId);
        if (!src) {
          out.push({slotId: item.toSlotId, error: {message: `Unknown fromSlotId: ${item.fromSlotId}`}});
          continue;
        }
        const old = slots.get(item.toSlotId);
        if (old) await old.close();
        try {
          const copy = src.clone(item.rngSeed ?? null);
          slots.set(item.toSlotId, copy);
          const after = await copy.applyOpponentTurnBoardChoice(item.seat, item.mode, item.monIds || []);
          out.push({slotId: item.toSlotId, transition: after});
        } catch (error) {
          out.push({slotId: item.toSlotId, error: {message: error.message}});
        }
      }
      return out;
    }
    if (command === 'batch_step') {
      return Promise.all((req.commands || []).map(async ({slotId, selection}) => {
        const slot = slots.get(slotId);
        if (!slot) return {slotId, error: {message: `Unknown slotId: ${slotId}`}};
        try {
          return {slotId, transition: await slot.step(selection)};
        } catch (error) {
          return {slotId, error: {message: error.message}};
        }
      }));
    }
    if (command === 'release_slots') {
      for (const id of req.slotIds || []) {
        const s = slots.get(id);
        if (s) {
          await s.close();
          slots.delete(id);
        }
      }
      return {activeSlots: slots.size};
    }
    if (command === 'shutdown') {
      for (const s of slots.values()) await s.close();
      slots.clear();
      trackers.clear();
      return {ok: true};
    }
    throw new RuleError(`Unknown search-env command: ${command}`);
  };

  let chain = Promise.resolve();
  rl.on('line', line => {
    if (!line.trim()) return;
    chain = chain.then(async () => {
      let req;
      try {
        req = JSON.parse(line);
        const result = await handle(req);
        reply(req.requestId, {result});
        if (req.command === 'shutdown') rl.close();
      } catch (error) {
        reply(req?.requestId ?? null, {error: {message: error.message}});
      }
    });
  });
}
