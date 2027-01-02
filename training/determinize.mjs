/**
 * Stage 9.0: Closed-Decklist Belief Tracking & Cheat-Free Determinization.
 *
 * Design invariants:
 * 1. STRICT ZERO-LEAK: Never reads hidden opponent hand, opponent deckList/deckId,
 *    hidden decks, or hidden prizes. Every input state is defensively passed through
 *    `visibleBattleState(state, seat)` before any inspection.
 * 2. LEGAL PRIZE MAPPING (查奖): `BeliefTracker` observes ONLY the legal packet stream
 *    delivered to `seat` (including filtered full-deck search choices, `heavyBall` prize
 *    view, `eri` opponent hand view, and prize-take hand diffs) to deduce exact own prized
 *    card counts legally.
 * 3. CLOSED-DECKLIST OPPONENT BELIEF: Opponent hidden cards are sampled strictly from
 *    opponent public cards (board + discard + stadium) via Bayesian archetype posterior
 *    plus legal count jitter (so e.g. seeing 2 Boss in discard reduces but does not force
 *    0% Boss probability).
 * 4. ZERO FINGERPRINT IMPACT: Completely outside `env.mjs`, `dist/*`, and hashed RL modules.
 */
import {CARDS, DECKS} from '../dist/data.js';
import {Game, inPlay} from '../dist/engine.js';
import {visibleBattleState} from '../dist/battle-records.js';
import {validateDeck} from '../dist/decks.js';

export function seededRng(seed = 1) {
  let state = (Number(seed) >>> 0);
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function addCount(map, key, delta = 1) {
  if (!key || !CARDS[key]) return;
  map[key] = (map[key] || 0) + delta;
  if (map[key] <= 0) delete map[key];
}

function sumCounts(map) {
  let total = 0;
  for (const v of Object.values(map)) total += v;
  return total;
}

function multisetToArray(map) {
  const out = [];
  for (const key of Object.keys(map).sort()) {
    const n = map[key] || 0;
    for (let i = 0; i < n; i++) out.push(key);
  }
  return out;
}

/**
 * Counts all publicly visible cards belonging to `seat` in a (visible) battle state:
 * - active + bench (full evolution stack, attached energies, tool)
 * - discard pile
 * - stadium in play if owned by `seat`
 * - non-hidden cards in hand (populated for own seat, empty for opponent)
 */
export function countPublicCards(state, seat) {
  const counts = {};
  const p = state.players[seat];
  if (!p) return counts;
  for (const m of inPlay(p)) {
    for (const c of m.stack || []) if (c && !c.hidden && c.key) addCount(counts, c.key, 1);
    for (const e of m.energies || []) if (e && !e.hidden && e.key) addCount(counts, e.key, 1);
    if (m.tool && !m.tool.hidden && m.tool.key) addCount(counts, m.tool.key, 1);
  }
  for (const c of p.discard || []) {
    if (c && !c.hidden && c.key) addCount(counts, c.key, 1);
  }
  for (const c of p.hand || []) {
    if (c && !c.hidden && c.key) addCount(counts, c.key, 1);
  }
  if (state.stadium?.owner === seat && state.stadium.card && !state.stadium.card.hidden && state.stadium.card.key) {
    addCount(counts, state.stadium.card.key, 1);
  }
  return counts;
}

// Predicates for FULL-DECK searches in `dist/engine.js` where `choice.options` exposes
// EVERY remaining card in `own.deck` matching the filter.
// Top-N peeks (`pokegear`, `bug`, `attract`, `electricGenerator`, `explorer`) have `choice.view`
// and are explicitly excluded so they never falsely mark unseen cards as prized.
const isPok = d => d.kind === 'pokemon';
const isBasicPok = d => d.kind === 'pokemon' && d.stage === 0;
const isEvoPok = d => d.kind === 'pokemon' && (d.stage || 0) > 0;
const isBasicEnergy = d => d.kind === 'energy' && !!d.basic;

// Opponent / mutual hand-replacing cards: if any of these enter discard (or squawkabilly
// triggers), previously revealed opponent hand cards (e.g. from Eri or public searches) are invalid!
const OPP_HAND_RESET_CARDS = new Set(['iono', 'judge', 'research', 'lillie', 'lacey', 'stamp', 'carmine']);
const OWN_HAND_RESET_CARDS = new Set(['iono', 'judge', 'stamp']);

// Reverse lookup from printed card name -> card keys (supports alternate printings cleanly).
const CARD_KEYS_BY_NAME = new Map();
for (const [k, def] of Object.entries(CARDS)) {
  if (!def?.name) continue;
  if (!CARD_KEYS_BY_NAME.has(def.name)) CARD_KEYS_BY_NAME.set(def.name, []);
  CARD_KEYS_BY_NAME.get(def.name).push(k);
}
for (const keys of CARD_KEYS_BY_NAME.values()) keys.sort();

function resolveCardKeyByName(name, oppPublic = null) {
  const clean = String(name || '').trim();
  if (!clean) return null;
  const keys = CARD_KEYS_BY_NAME.get(clean);
  if (!keys || !keys.length) return null;
  if (keys.length === 1) return keys[0];
  if (oppPublic) {
    const seen = keys.find(k => (oppPublic[k] || 0) > 0);
    if (seen) return seen;
  }
  return keys[0];
}

function subtractKnownByName(knownOppHand, name, count = 1) {
  if (!name || count <= 0) return;
  let rem = count;
  for (const k of Object.keys(knownOppHand).sort()) {
    if (rem <= 0) break;
    if (CARDS[k]?.name !== name) continue;
    const take = Math.min(rem, knownOppHand[k] || 0);
    if (take > 0) {
      knownOppHand[k] -= take;
      if (knownOppHand[k] <= 0) delete knownOppHand[k];
      rem -= take;
    }
  }
}

function parseCardNameList(raw, oppPublic = null) {
  const clean = String(raw || '').trim();
  if (!clean || clean === '0张卡牌' || clean === '未选择卡牌' || clean === '未选取卡牌') return [];
  const out = [];
  for (const part of clean.split('、')) {
    const key = resolveCardKeyByName(part, oppPublic);
    if (key) out.push(key);
  }
  return out;
}

function extractNewLogEntries(prevTail, logs) {
  const list = Array.isArray(logs) ? logs : [];
  const sigs = list.map(e => `${e?.turn ?? ''}|${typeof e === 'string' ? e : (e?.text ?? '')}`);
  const prevLen = prevTail.length;
  const curLen = sigs.length;
  let overlap = 0;
  for (let k = Math.min(prevLen, curLen); k > 0; k--) {
    let ok = true;
    for (let i = 0; i < k; i++) {
      if (prevTail[prevLen - k + i] !== sigs[i]) {
        ok = false;
        break;
      }
    }
    if (ok) {
      overlap = k;
      break;
    }
  }
  return {newEntries: list.slice(overlap), nextTail: sigs.slice(-24)};
}

function turnOwnerSeat(turn, first) {
  if (!Number.isInteger(turn) || turn < 1 || (first !== 0 && first !== 1)) return null;
  return (turn % 2 === 1) ? first : (1 - first);
}

// Primary structured matcher by `actionContext.cardKey` / ability / stadium / attack effect.
// Avoids fragile Chinese title dependencies wherever `actionContext` is present.
function matchPredicateByContext(choice, actionContext) {
  if (!actionContext?.action) return null;
  const title = String(choice.title || '');
  const aType = actionContext.action.type;
  const key = actionContext.cardKey;
  const cardDef = key ? CARDS[key] : null;

  if (aType === 'stadium') {
    if (title.startsWith('城镇百货：')) return d => d.kind === 'tool';
    if (title.startsWith('深钵镇：')) return d => isBasicPok(d) && !d.ex;
    if (title.startsWith('尖钉镇道馆：')) return d => !!d.marnie;
    return null;
  }

  if (aType === 'ability' && cardDef?.ability?.effect) {
    const eff = cardDef.ability.effect;
    if (eff === 'quick' || eff === 'groove') return () => true;
    if (eff === 'fanCall') return d => isPok(d) && d.type === 'C' && (d.hp || 0) <= 100;
    if (eff === 'metalSignal') return d => isEvoPok(d) && d.type === 'M';
    if (eff === 'tandem') return d => isBasicPok(d) && d.type === 'L';
    return null;
  }

  if (aType === 'attack' && cardDef) {
    if (title.startsWith('呼朋引伴：')) return isBasicPok;
    if (title.startsWith('找朋友：')) return isPok;
    if (title.startsWith('小使者：')) return isBasicEnergy;
    if (title.startsWith('能量涡轮：选择最多2张基本能量')) return isBasicEnergy;
    if (title.startsWith('电电充能：选择最多2张基本草能量')) return d => isBasicEnergy(d) && d.energy === 'G';
    if (title.startsWith('电电充能：选择最多2张基本雷能量')) return d => isBasicEnergy(d) && d.energy === 'L';
    return null;
  }

  if (aType === 'play' && key) {
    // Evolving from hand may trigger on-evolve full-deck search abilities!
    if (cardDef?.kind === 'pokemon') {
      if (title.startsWith('烈炎支配（可选）：选择最多3张基本火能量')) return d => isBasicEnergy(d) && d.energy === 'R';
      if (title.startsWith('庞克泵感（可选）：选择最多5张基本恶能量')) return d => isBasicEnergy(d) && d.energy === 'D';
      if (title.startsWith('寻找宝石：选择最多2张训练家')) return d => ['supporter', 'item', 'tool', 'stadium'].includes(d.kind);
      return null;
    }
    if (key === 'nest' || key === 'preciousTrolley') return isBasicPok;
    if (key === 'poffin') return d => isBasicPok(d) && (d.hp || 0) <= 70;
    if (key === 'ultra' && title.includes('宝可梦')) return isPok;
    if (key === 'masterBall') return isPok;
    if (key === 'cilan') return d => isPok(d) && !!d.ex;
    if (key === 'pad') return d => isPok(d) && !d.ex;
    if (key === 'jacq') return isEvoPok;
    if (key === 'technoRadar' && title.includes('未来宝可梦')) return d => isPok(d) && !!d.future;
    if (key === 'vessel' && title.includes('基本能量')) return isBasicEnergy;
    if (key === 'energysearch') return isBasicEnergy;
    if (key === 'energypro' && title.includes('第1种基本能量')) return isBasicEnergy;
    if (key === 'crispin' && title.includes('第1张不同属性的基本能量')) return isBasicEnergy;
    if (key === 'cipher' && title.includes('选择2张卡牌')) return () => true;
    if (key === 'brock' && actionContext.selections?.length) {
      const mode = actionContext.selections[0]?.optionIds?.[0];
      if (mode === 'basic') return isBasicPok;
      if (mode === 'evolved') return isEvoPok;
    }
    if (key === 'arven' || key === 'secretbox') {
      if (title.includes('物品')) return d => d.kind === 'item';
      if (title.includes('宝可梦道具')) return d => d.kind === 'tool';
      if (title.includes('支援者')) return d => d.kind === 'supporter';
      if (title.includes('竞技场')) return d => d.kind === 'stadium';
    }
    if (key === 'colressTenacity') {
      if (title.includes('竞技场')) return d => d.kind === 'stadium';
      if (title.includes('能量')) return d => d.kind === 'energy';
    }
    if (key === 'hilda') {
      if (title.includes('进化宝可梦')) return isEvoPok;
      if (title.includes('能量')) return d => d.kind === 'energy';
    }
    if (key === 'candy') {
      if (title.startsWith('烈炎支配（可选）：选择最多3张基本火能量')) return d => isBasicEnergy(d) && d.energy === 'R';
      if (title.startsWith('庞克泵感（可选）：选择最多5张基本恶能量')) return d => isBasicEnergy(d) && d.energy === 'D';
    }
  }
  return null;
}

const FULL_DECK_SEARCH_RULES = [
  // Full unrestricted deck searches (every card in deck is shown)
  {test: t => t.includes('音速搜索：选择任意1张卡牌') || t.includes('咚咚大鼓：选择任意1张卡牌') || t.startsWith('暗码迷的解读：选择2张卡牌'), pred: () => true},
  // Specific multi-step Trainer searches
  {test: t => t.startsWith('派帕：选择最多1张物品') || t.startsWith('秘密箱：选择最多1张物品'), pred: d => d.kind === 'item'},
  {test: t => t.startsWith('派帕：选择最多1张宝可梦道具') || t.startsWith('秘密箱：选择最多1张宝可梦道具') || t.startsWith('城镇百货：'), pred: d => d.kind === 'tool'},
  {test: t => t.startsWith('秘密箱：选择最多1张支援者'), pred: d => d.kind === 'supporter'},
  {test: t => t.startsWith('秘密箱：选择最多1张竞技场') || t.startsWith('阿克罗玛的执念：选择最多1张竞技场'), pred: d => d.kind === 'stadium'},
  {test: t => t.startsWith('阿克罗玛的执念：选择最多1张能量') || t.startsWith('斗子：选择最多1张能量'), pred: d => d.kind === 'energy'},
  {test: t => t.startsWith('斗子：选择最多1张进化宝可梦') || t.startsWith('吉尼亚：'), pred: isEvoPok},
  {test: t => t.startsWith('寻找宝石：选择最多2张训练家'), pred: d => ['supporter', 'item', 'tool', 'stadium'].includes(d.kind)},
  // Pokemon searches
  {test: t => t.startsWith('高级球：选择1张宝可梦') || t.startsWith('大师球：') || t.startsWith('找朋友：'), pred: isPok},
  {test: t => t.startsWith('巢穴球：') || t.startsWith('贵重推车：') || t.startsWith('呼朋引伴：'), pred: isBasicPok},
  {test: t => t.startsWith('友好宝芬：'), pred: d => isBasicPok(d) && (d.hp || 0) <= 70},
  {test: t => t.startsWith('深钵镇：'), pred: d => isBasicPok(d) && !d.ex},
  {test: t => t.startsWith('席蓝：'), pred: d => isPok(d) && !!d.ex},
  {test: t => t.startsWith('宝可平板：'), pred: d => isPok(d) && !d.ex},
  {test: t => t.startsWith('高科技雷达：选择最多2张未来宝可梦'), pred: d => isPok(d) && !!d.future},
  {test: t => t.startsWith('串联装置：'), pred: d => isBasicPok(d) && d.type === 'L'},
  {test: t => t.startsWith('金属信号：'), pred: d => isEvoPok(d) && d.type === 'M'},
  {test: t => t.startsWith('风扇呼唤：'), pred: d => isPok(d) && d.type === 'C' && (d.hp || 0) <= 100},
  {test: t => t.startsWith('尖钉镇道馆：'), pred: d => !!d.marnie},
  // Energy searches from full deck (exact first-step prompts only!)
  {test: t => t.startsWith('大地容器：选择最多2张基本能量') || t.startsWith('能量输送：') || t.startsWith('小使者：') || t.startsWith('能量涡轮：选择最多2张基本能量') || t.startsWith('能量输送PRO：选择第1种基本能量') || t.startsWith('赤松：选择第1张不同属性的基本能量'), pred: isBasicEnergy},
  {test: t => t.startsWith('烈炎支配（可选）：选择最多3张基本火能量'), pred: d => isBasicEnergy(d) && d.energy === 'R'},
  {test: t => t.startsWith('庞克泵感（可选）：选择最多5张基本恶能量'), pred: d => isBasicEnergy(d) && d.energy === 'D'},
  {test: t => t.startsWith('电电充能：选择最多2张基本草能量'), pred: d => isBasicEnergy(d) && d.energy === 'G'},
  {test: t => t.startsWith('电电充能：选择最多2张基本雷能量'), pred: d => isBasicEnergy(d) && d.energy === 'L'},
];

function matchFullDeckSearchPredicate(choice, actionContext) {
  if (!choice || choice.view) return null; // Top-N view peeks are NOT full-deck searches!
  const title = String(choice.title || '');
  // Exclude discard/hand-cost/attach/evolve prompts explicitly (do NOT exclude '备战' since nest/trolley/tandem put onto bench!)
  if (title.includes('弃牌区') || title.includes('弃掉') || title.includes('附着给') || title.includes('进化为')) {
    return null;
  }
  const byContext = matchPredicateByContext(choice, actionContext);
  if (byContext) return byContext;
  for (const rule of FULL_DECK_SEARCH_RULES) {
    if (rule.test(title)) return rule.pred;
  }
  // Fallback for Brock's Scouting (`小刚的发掘`) when actionContext has selections
  if ((title === '小刚的发掘' || title === '小刚的搜索') && actionContext?.selections?.length) {
    const mode = actionContext.selections[0]?.optionIds?.[0];
    if (mode === 'basic') return isBasicPok;
    if (mode === 'evolved') return isEvoPok;
  }
  return null;
}

/**
 * Pure player-perspective belief tracker that observes ONLY legal packets for `seat`.
 * Tracks:
 * - `ownPrizeExact`: map[cardKey -> exact integer count legally deduced in own prizes]
 *   (A value of 0 means we legally proved 0 copies of `cardKey` are in prizes.)
 * - `knownOppHand`: map[cardKey -> lower-bound count legally seen in opp hand via e.g. Eri]
 */
export class BeliefTracker {
  constructor(seat, ownDeckList = null) {
    this.seat = seat;
    this.ownDeckList = ownDeckList ? structuredClone(ownDeckList) : null;
    this.ownPrizeExact = {}; // key -> exact known count in own.prizes (including 0!)
    this.knownOppHand = {};  // key -> known copies in opp.hand
    this.revealedOppKeys = new Set(); // cardKeys legally seen from opp in this game (never cleared by Iono)
    this._prev = null;
    this._pendingHeavyBall = null;
    this._seenLogTail = [];
    this._lastOppRecoveryToHand = false;
  }

  observe(packet) {
    if (!packet?.observation?.state) return;
    const state = visibleBattleState(packet.observation.state, this.seat);
    const own = state.players[this.seat];
    const opp = state.players[1 - this.seat];
    if (!own || !opp) return;

    if (!this.ownDeckList && own.deckList) {
      this.ownDeckList = structuredClone(own.deckList);
    }

    const curHandIds = new Set((own.hand || []).filter(c => c && !c.hidden && c.id).map(c => c.id));
    const curHandById = new Map((own.hand || []).filter(c => c && !c.hidden && c.id).map(c => [c.id, c.key]));
    const curOwnPrizesLen = (own.prizes || []).length;
    const curOwnDeckLen = (own.deck || []).length;
    const curOppPublic = countPublicCards(state, 1 - this.seat);
    const curOppDiscardCounts = {};
    for (const c of opp.discard || []) if (c && !c.hidden && c.key) addCount(curOppDiscardCounts, c.key, 1);
    const curOwnDiscardCounts = {};
    for (const c of own.discard || []) if (c && !c.hidden && c.key) addCount(curOwnDiscardCounts, c.key, 1);
    const curOppDeckLen = (opp.deck || []).length;
    const curOppHandLen = (opp.hand || []).length;

    // 1. Reconcile pending Hisuian Heavy Ball swap once the choice finishes
    if (this._pendingHeavyBall && packet.decision?.kind !== 'choice') {
      const beforePrizes = this._pendingHeavyBall.prizes;
      const beforeHandIds = this._pendingHeavyBall.handIds;
      const addedKeys = [];
      for (const [id, key] of curHandById.entries()) {
        if (!beforeHandIds.has(id)) addedKeys.push(key);
      }
      if (addedKeys.length === 1 && beforePrizes[addedKeys[0]] > 0) {
        beforePrizes[addedKeys[0]] -= 1;
        beforePrizes.heavyBall = (beforePrizes.heavyBall || 0) + 1;
      }
      if (this.ownDeckList) {
        for (const k of Object.keys(this.ownDeckList)) {
          this.ownPrizeExact[k] = beforePrizes[k] || 0;
        }
      }
      this._pendingHeavyBall = null;
    }

    // 2. Track prize-taking into own hand
    if (this._prev && curOwnPrizesLen < this._prev.ownPrizesLen) {
      const takenCount = this._prev.ownPrizesLen - curOwnPrizesLen;
      const addedKeys = [];
      for (const [id, key] of curHandById.entries()) {
        if (!this._prev.handIds.has(id)) addedKeys.push(key);
      }
      // Clean case: deck didn't shrink on the same step, so newly added hand cards came strictly from prizes
      if (curOwnDeckLen === this._prev.ownDeckLen && addedKeys.length === takenCount) {
        for (const key of addedKeys) {
          if (key in this.ownPrizeExact) {
            this.ownPrizeExact[key] = Math.max(0, this.ownPrizeExact[key] - 1);
          }
        }
      } else {
        // Simultaneous draw + prize take: keep 0-entries (still 0!) but drop positive exact pins to stay sound
        for (const [k, v] of Object.entries(this.ownPrizeExact)) {
          if (v > 0) delete this.ownPrizeExact[k];
        }
      }
    }

    // 3. Chronologically track 100% legal public opponent hand reveals from visible game logs
    //    (e.g. Crispin remaining energy, Arven, Pokégear, Secret Box, Hilda, Ultra Ball, Stretcher, Devolution),
    //    then reconcile any unlogged public zone diffs without double-subtracting!
    const {newEntries, nextTail} = extractNewLogEntries(this._seenLogTail, state.logs);
    this._seenLogTail = nextTail;
    const oppSeat = 1 - this.seat;
    const oppName = String(opp.name || '');
    const firstSeat = state.first;
    const logSubtractedByName = {};
    const addedInLogs = {};
    let logHadReset = false;

    const noteLogSubtract = (name, n = 1) => {
      if (!name || n <= 0) return;
      subtractKnownByName(this.knownOppHand, name, n);
      subtractKnownByName(addedInLogs, name, n);
      logSubtractedByName[name] = (logSubtractedByName[name] || 0) + n;
    };
    const noteLogAdd = (key, n = 1) => {
      if (!key || n <= 0) return;
      addCount(this.knownOppHand, key, n);
      addCount(addedInLogs, key, n);
      this.revealedOppKeys.add(key);
    };

    for (const entry of newEntries) {
      const turn = typeof entry === 'object' ? entry?.turn : null;
      const text = String(typeof entry === 'string' ? entry : (entry?.text || ''));
      if (!text || (Number.isInteger(turn) && turn < 1)) continue;
      const owner = turnOwnerSeat(turn, firstSeat);

      // Mutual or opponent hand resets wipe all prior revealed opponent hand memory cleanly
      if (text.includes('双方手牌洗匀置于牌库底')
          || (owner === oppSeat && (
            text.includes('重新洗手并抽')
            || text.includes('弃掉全部手牌')
            || text.includes('英武重抽')
          ))) {
        this.knownOppHand = {};
        for (const k of Object.keys(addedInLogs)) delete addedInLogs[k];
        this._lastOppRecoveryToHand = false;
        logHadReset = true;
        continue;
      }

      // Opponent Pokemon devolved during our turn -> top evolution card legally enters opp.hand!
      if (owner === this.seat) {
        const mDevo = text.match(/^(.+?)退化为.+，移除的进化卡加入手牌/);
        if (mDevo) {
          const k = resolveCardKeyByName(mDevo[1], curOppPublic);
          if (k) noteLogAdd(k, 1);
        }
        continue;
      }

      if (owner !== oppSeat) continue;

      // Track whether a recovery card puts cards into hand (`夜间担架`/`水莲的照顾`) vs deck (`厉害钓竿`)
      if (oppName && (text === `${oppName}使用夜间担架。` || text === `${oppName}使用水莲的照顾。`)) {
        this._lastOppRecoveryToHand = true;
      } else if (oppName && text === `${oppName}使用厉害钓竿。`) {
        this._lastOppRecoveryToHand = false;
      }

      // Public opponent plays/discards from hand AFTER earlier reveals in the same turn
      let m;
      if (oppName && text.startsWith(oppName)) {
        const rest = text.slice(oppName.length);
        if ((m = rest.match(/^使用(.+)。$/))) {
          const playedName = m[1];
          noteLogSubtract(playedName, 1);
          const pk = resolveCardKeyByName(playedName, curOppPublic);
          if (pk && OPP_HAND_RESET_CARDS.has(pk)) {
            this.knownOppHand = {};
            for (const k of Object.keys(addedInLogs)) delete addedInLogs[k];
            logHadReset = true;
          }
          continue;
        }
        if ((m = rest.match(/^打出(.+)。$/))
            || (m = rest.match(/^附上(.+)。$/))
            || (m = rest.match(/^将(.+)放入备战区。$/))
            || (m = rest.match(/^将(.+)进化登场。$/))) {
          noteLogSubtract(m[1], 1);
          continue;
        }
        if ((m = rest.match(/^为.+附着(.+)。$/))) {
          noteLogSubtract(m[1], 1);
          continue;
        }
        if ((m = rest.match(/^检索(.+)，并洗牌。$/))) {
          const body = m[1];
          if (!body.includes('直接放入备战区') && !body.includes('无需向对手展示') && body !== '未选取卡牌') {
            for (const k of parseCardNameList(body, curOppPublic)) noteLogAdd(k, 1);
          }
          continue;
        }
      }

      // Discard costs & hand discards during opponent's turn
      if ((m = text.match(/费用：弃掉(.+)。$/)) || (m = text.match(/^交易弃掉(.+)，抽\d+张牌。$/))) {
        for (const part of m[1].split('、')) noteLogSubtract(part.trim(), 1);
        continue;
      }
      if ((m = text.match(/^淘金潮弃掉\d+张手牌基本能量：(.+)；/))) {
        for (const part of m[1].split('、')) noteLogSubtract(part.trim(), 1);
        continue;
      }

      // Public trainer/ability reveals into opponent's hand
      if ((m = text.match(/^赤松展示：(.+)。$/))) {
        for (const k of parseCardNameList(m[1], curOppPublic)) noteLogAdd(k, 1);
        continue;
      }
      if ((m = text.match(/^赤松为.+附着(.+)（不占通常附能次数）。$/))) {
        noteLogSubtract(m[1].trim(), 1);
        continue;
      }
      if ((m = text.match(/^(?:派帕|捕虫套装|揽客)找到(.+?)(?:，其余洗回)?。$/))
          || (m = text.match(/^(?:宝可装置3\.0|秘密箱|斗子|阿克罗玛的执念|能量输送PRO|能量回收)展示并加入手牌：(.+?)(?:，并洗牌)?。$/))
          || (m = text.match(/^超级能量回收展示并回收：(.+)。$/))) {
        for (const k of parseCardNameList(m[1], curOppPublic)) noteLogAdd(k, 1);
        continue;
      }
      if ((m = text.match(/^酿光市回收(\d+)张基本雷能量。$/))) {
        const n = Number(m[1]) || 0;
        const lk = resolveCardKeyByName('基本雷能量', curOppPublic);
        if (lk && n > 0) noteLogAdd(lk, n);
        continue;
      }
      if ((m = text.match(/^回收(.+)。$/))) {
        if (this._lastOppRecoveryToHand) {
          for (const k of parseCardNameList(m[1], curOppPublic)) noteLogAdd(k, 1);
        }
        this._lastOppRecoveryToHand = false;
      }
    }

    // 3b. Reconcile against public zone diffs / unlogged hand resets (e.g. Earthen Vessel unlogged discard,
    //     truncated >12-line turns, or direct Eri updates). ALWAYS check unlogged public deltas even after a reset!
    if (this._prev && Object.keys(this.knownOppHand).length > 0) {
      let unloggedReset = curOppHandLen === 0;
      if (!unloggedReset && !logHadReset) {
        if (newEntries.length === 0 && curOppDeckLen > this._prev.oppDeckLen) {
          unloggedReset = true;
        }
        if (!unloggedReset) {
          for (const key of OPP_HAND_RESET_CARDS) {
            if ((curOppDiscardCounts[key] || 0) > (this._prev.oppDiscardCounts[key] || 0)) {
              unloggedReset = true;
              break;
            }
          }
        }
        if (!unloggedReset) {
          for (const key of OWN_HAND_RESET_CARDS) {
            if ((curOwnDiscardCounts[key] || 0) > (this._prev.ownDiscardCounts[key] || 0)) {
              unloggedReset = true;
              break;
            }
          }
        }
      }
      if (unloggedReset) {
        // Keep only net cards revealed AFTER the truncated reset (inside `newEntries`), dropping pre-turn stale pins
        this.knownOppHand = (curOppHandLen === 0 || Object.keys(addedInLogs).length === 0)
          ? {}
          : structuredClone(addedInLogs);
      }
      // ALWAYS subtract unlogged public card appearances (e.g. Earthen Vessel / Techno Radar discard costs
      // that move a revealed card to discard without naming it in logs), even if Lillie/Iono happened earlier in the turn!
      if (Object.keys(this.knownOppHand).length > 0) {
        const publicDeltaByName = {};
        for (const [k, count] of Object.entries(curOppPublic)) {
          const prevCount = this._prev.oppPublic[k] || 0;
          if (count > prevCount && CARDS[k]?.name) {
            publicDeltaByName[CARDS[k].name] = (publicDeltaByName[CARDS[k].name] || 0) + (count - prevCount);
          }
        }
        for (const [name, delta] of Object.entries(publicDeltaByName)) {
          const rem = delta - (logSubtractedByName[name] || 0);
          if (rem > 0) subtractKnownByName(this.knownOppHand, name, rem);
        }
      }
    }

    // 3c. Soundness clamp: total pinned opponent hand cards can never exceed actual opp hand size,
    // and public + knownOppHand can never violate 4-copy / 1-ACE-SPEC deck legality (e.g. stale hand pin after unlogged discard/shuffle).
    if (curOppHandLen === 0 || sumCounts(this.knownOppHand) > curOppHandLen) {
      this.knownOppHand = {};
    } else if (Object.keys(this.knownOppHand).length > 0) {
      this.knownOppHand = clampKnownOppHandAgainstPublic(this.knownOppHand, curOppPublic);
    }

    // 4. Inspect legal choice observations when it's our decision
    if (packet.player === this.seat && packet.decision?.kind === 'choice') {
      const choice = packet.decision.choice;
      const title = String(choice?.title || '');

      // Case A: Hisuian Heavy Ball (`洗翠的沉重球`) directly views ALL own prizes!
      if (title.startsWith('洗翠的沉重球') && Array.isArray(choice.view)) {
        const prizeCounts = {};
        for (const c of choice.view) {
          if (c && !c.hidden && c.key) addCount(prizeCounts, c.key, 1);
        }
        if (this.ownDeckList) {
          for (const k of Object.keys(this.ownDeckList)) {
            this.ownPrizeExact[k] = prizeCounts[k] || 0;
          }
        }
        this._pendingHeavyBall = {prizes: prizeCounts, handIds: new Set(curHandIds)};
      }
      // Case B: Eri (`枇琶`) directly views ALL opponent hand cards!
      else if (title.startsWith('枇琶') && Array.isArray(choice.view)) {
        const oppHand = {};
        for (const c of choice.view) {
          if (c && !c.hidden && c.key) {
            addCount(oppHand, c.key, 1);
            this.revealedOppKeys.add(c.key);
          }
        }
        this.knownOppHand = oppHand;
      }
      // Case C: Full-deck filtered search → legal Prize Checking (查奖)!
      else if (this.ownDeckList) {
        const pred = matchFullDeckSearchPredicate(choice, packet.info?.actionContext);
        if (pred) {
          const seenInDeck = {};
          for (const o of choice.options || []) {
            if (o?.card && !o.card.hidden && o.card.key) {
              addCount(seenInDeck, o.card.key, 1);
            }
          }
          const publicOwn = countPublicCards(state, this.seat);
          for (const [k, deckTotal] of Object.entries(this.ownDeckList)) {
            const cardDef = CARDS[k];
            if (!cardDef || !pred(cardDef)) continue;
            const inferred = deckTotal - (publicOwn[k] || 0) - (seenInDeck[k] || 0);
            if (inferred >= 0 && inferred <= curOwnPrizesLen) {
              this.ownPrizeExact[k] = inferred;
            }
          }
        }
      }
    }

    // 5. Soundness check: clamp `ownPrizeExact` against currently unaccounted own cards
    if (this.ownDeckList) {
      const publicOwn = countPublicCards(state, this.seat);
      let pinnedSum = 0;
      for (const [k, v] of Object.entries(this.ownPrizeExact)) {
        const remaining = Math.max(0, (this.ownDeckList[k] || 0) - (publicOwn[k] || 0));
        if (v > remaining) {
          this.ownPrizeExact[k] = remaining;
        }
        pinnedSum += this.ownPrizeExact[k];
      }
      if (pinnedSum > curOwnPrizesLen) {
        // Sound fallback if an unseen rule shifted prizes unexpectedly
        for (const [k, v] of Object.entries(this.ownPrizeExact)) {
          if (v > 0) delete this.ownPrizeExact[k];
        }
      }
    }

    // Record all currently public opponent cards into persistent revealed archetype set (1b)
    for (const k of Object.keys(curOppPublic)) this.revealedOppKeys.add(k);
    for (const k of Object.keys(this.knownOppHand)) this.revealedOppKeys.add(k);

    this._prev = {
      handIds: curHandIds,
      ownPrizesLen: curOwnPrizesLen,
      ownDeckLen: curOwnDeckLen,
      oppPublic: curOppPublic,
      oppDiscardCounts: curOppDiscardCounts,
      ownDiscardCounts: curOwnDiscardCounts,
      oppDeckLen: curOppDeckLen,
      oppHandLen: curOppHandLen,
    };
  }

  /** Returns only keys with positive known prized count (human-readable summary). */
  inferredPrizes() {
    const out = {};
    for (const [k, v] of Object.entries(this.ownPrizeExact)) {
      if (v > 0) out[k] = v;
    }
    return out;
  }

  export() {
    return structuredClone({
      seat: this.seat,
      ownDeckList: this.ownDeckList,
      ownPrizeExact: this.ownPrizeExact,
      knownOppHand: this.knownOppHand,
      revealedOppKeys: [...this.revealedOppKeys].sort(),
    });
  }

  static fromExport(data) {
    const t = new BeliefTracker(data.seat, data.ownDeckList);
    t.ownPrizeExact = structuredClone(data.ownPrizeExact || {});
    t.knownOppHand = structuredClone(data.knownOppHand || {});
    t.revealedOppKeys = new Set(Array.isArray(data.revealedOppKeys) ? data.revealedOppKeys : []);
    return t;
  }
}

// Generic closed-decklist meta staples for realistic count jitter (boss/iono/catcher/etc.)
const META_JITTER_STAPLES = [
  {key: 'boss', min: 0, max: 4, weight: 3.0},
  {key: 'iono', min: 0, max: 4, weight: 2.5},
  {key: 'arven', min: 0, max: 4, weight: 2.0},
  {key: 'research', min: 0, max: 4, weight: 2.0},
  {key: 'catcher', min: 0, max: 2, weight: 1.8},
  {key: 'nest', min: 0, max: 4, weight: 1.8},
  {key: 'ultra', min: 0, max: 4, weight: 1.8},
  {key: 'stretcher', min: 0, max: 3, weight: 1.4},
  {key: 'rod', min: 0, max: 2, weight: 1.2},
  {key: 'switch', min: 0, max: 2, weight: 1.2},
  {key: 'turo', min: 0, max: 2, weight: 1.0},
  {key: 'vessel', min: 0, max: 3, weight: 1.0},
  {key: 'pokegear', min: 0, max: 3, weight: 0.9},
  {key: 'jamming', min: 0, max: 2, weight: 0.8},
].filter(s => Boolean(CARDS[s.key]));

// Generic full-catalog evolution & basic-energy indexes (0 hardcoded card names!)
// Allows determinization to anticipate unseen Stage-1/Stage-2 evolutions and matching
// attack energies even when facing a brand-new custom/rogue human decklist.
const PRESET_USED_KEYS = new Set(DECKS.flatMap(d => Object.keys(d?.list || {})));
const DIRECT_EVOS_BY_NAME = new Map();
const BASIC_ENERGY_BY_SYMBOL = new Map();
const STAGE2_SKIP_ITEM_KEYS = [];
for (const [k, def] of Object.entries(CARDS)) {
  if (!def) continue;
  if (def.kind === 'pokemon' && def.from) {
    const parentName = String(def.from);
    if (!DIRECT_EVOS_BY_NAME.has(parentName)) DIRECT_EVOS_BY_NAME.set(parentName, []);
    DIRECT_EVOS_BY_NAME.get(parentName).push(k);
  } else if (def.kind === 'energy' && def.basic && def.energy) {
    if (!BASIC_ENERGY_BY_SYMBOL.has(def.energy)) BASIC_ENERGY_BY_SYMBOL.set(def.energy, k);
  } else if (def.kind === 'item' && !def.ace) {
    const txt = String(def.text || '');
    if (txt.includes('2阶进化') && txt.includes('跳过')) STAGE2_SKIP_ITEM_KEYS.push(k);
  }
}
for (const list of DIRECT_EVOS_BY_NAME.values()) {
  list.sort((a, b) => (Number(PRESET_USED_KEYS.has(b)) - Number(PRESET_USED_KEYS.has(a))) || a.localeCompare(b));
}

function maxCopiesAllowed(key) {
  const d = CARDS[key];
  if (!d) return 0;
  if (d.kind === 'energy' && d.basic) return 60;
  if (d.ace) return 1;
  return 4;
}

function hasAceSpec(deckList) {
  for (const [k, n] of Object.entries(deckList)) {
    if (n > 0 && CARDS[k]?.ace) return true;
  }
  return false;
}

function printedNameCount(deckList, name) {
  let total = 0;
  for (const [k, n] of Object.entries(deckList)) {
    if (n > 0 && CARDS[k]?.name === name) total += n;
  }
  return total;
}

function clampKnownOppHandAgainstPublic(knownOppHand, oppPublic) {
  const clamped = {};
  const usedByName = {};
  let aceUsed = hasAceSpec(oppPublic || {});
  for (const [k, n] of Object.entries(oppPublic || {})) {
    const d = CARDS[k];
    if (!d || n <= 0 || (d.kind === 'energy' && d.basic)) continue;
    usedByName[d.name] = (usedByName[d.name] || 0) + n;
  }
  for (const [k, n] of Object.entries(knownOppHand || {})) {
    const d = CARDS[k];
    if (!d || n <= 0) continue;
    if (d.kind === 'energy' && d.basic) {
      clamped[k] = n;
      continue;
    }
    if (d.ace) {
      if (!aceUsed) {
        clamped[k] = 1;
        usedByName[d.name] = (usedByName[d.name] || 0) + 1;
        aceUsed = true;
      }
      continue;
    }
    const limit = maxCopiesAllowed(k);
    const rem = Math.max(0, limit - (usedByName[d.name] || 0));
    const keep = Math.min(n, rem);
    if (keep > 0) {
      clamped[k] = keep;
      usedByName[d.name] = (usedByName[d.name] || 0) + keep;
    }
  }
  return clamped;
}

function basicPokemonCount(deckList) {
  let total = 0;
  for (const [k, n] of Object.entries(deckList)) {
    if (n > 0 && CARDS[k] && isBasicPok(CARDS[k])) total += n;
  }
  return total;
}

function canAddCopy(deckList, key, customMax = 4) {
  const d = CARDS[key];
  if (!d) return false;
  if (d.kind === 'energy' && d.basic) return true;
  if (d.ace && hasAceSpec(deckList)) return false;
  const limit = Math.min(customMax, d.ace ? 1 : 4);
  return printedNameCount(deckList, d.name) < limit;
}

function enforcePrintedNameLimits(deckList, required) {
  const byName = new Map();
  for (const [k, n] of Object.entries(deckList)) {
    const d = CARDS[k];
    if (!d || n <= 0 || (d.kind === 'energy' && d.basic)) continue;
    if (!byName.has(d.name)) byName.set(d.name, []);
    byName.get(d.name).push(k);
  }
  for (const [name, keys] of byName.entries()) {
    let total = keys.reduce((s, k) => s + (deckList[k] || 0), 0);
    while (total > 4) {
      const removable = keys.filter(k => (deckList[k] || 0) > (required[k] || 0));
      if (!removable.length) break;
      // Prefer dropping alternate printings that have 0 required copies first
      removable.sort((a, b) => (required[a] || 0) - (required[b] || 0));
      addCount(deckList, removable[0], -1);
      total--;
    }
  }
}

/**
 * Infers a single closed-decklist 60-card opponent deck sample strictly from opponent's
 * public cards (board + discard + stadium) and known revealed hand cards (e.g. Eri).
 * NEVER accepts or inspects the real `opp.deckList` or `opp.deckId`.
 */
export function sampleClosedOpponentDeck(oppPublic, knownOppHand, totalCards, archetypeCatalog, rng, {
  jitterSlots = 4,
  posteriorTemp = 1.0,
} = {}) {
  const safeKnownOppHand = clampKnownOppHandAgainstPublic(knownOppHand, oppPublic);
  const required = {};
  for (const [k, n] of Object.entries(oppPublic || {})) addCount(required, k, n);
  for (const [k, n] of Object.entries(safeKnownOppHand)) addCount(required, k, n);
  const catalog = (archetypeCatalog && archetypeCatalog.length) ? archetypeCatalog : DECKS;

  // Step A: Bayesian archetype log-likelihood over observed public + known hand cards
  // Match by printed card name so alternate printings (e.g. munkidori vs munkidoriCSV8) match cleanly!
  const scored = catalog.map(deck => {
    const list = deck.list || {};
    let logLik = 0.0;
    let mismatches = 0;
    for (const [k, obsCount] of Object.entries(required)) {
      const def = CARDS[k];
      const expected = (def && !(def.kind === 'energy' && def.basic))
        ? printedNameCount(list, def.name)
        : (list[k] || 0);
      const isSignature = def?.kind === 'pokemon' || def?.ace;
      if (expected >= obsCount) {
        // Reward observing cards present in this archetype (stronger for Pokemon/ACE SPEC)
        logLik += obsCount * (isSignature ? 2.6 : 0.9);
      } else {
        const excess = obsCount - expected;
        mismatches += excess;
        // Soft mismatch penalty (never -Infinity so tech cards never break sampling)
        logLik -= excess * (isSignature ? 4.5 : 1.6);
      }
    }
    return {deck, logLik, mismatches};
  });

  const maxLog = Math.max(...scored.map(x => x.logLik));
  const weights = scored.map(x => Math.exp((x.logLik - maxLog) / Math.max(0.25, posteriorTemp)));
  const weightSum = weights.reduce((a, b) => a + b, 0);
  let r = rng() * weightSum;
  let chosen = scored[scored.length - 1];
  for (let i = 0; i < scored.length; i++) {
    r -= weights[i];
    if (r <= 0) {
      chosen = scored[i];
      break;
    }
  }

  // Start from sampled archetype list (or empty homebrew fallback if heavily mismatched)
  const deckList = {};
  const observedTotal = sumCounts(required);
  const useHomebrewFallback = observedTotal >= 6 && chosen.mismatches >= Math.ceil(observedTotal * 0.55);
  if (!useHomebrewFallback) {
    for (const [k, n] of Object.entries(chosen.deck.list || {})) {
      if (CARDS[k] && n > 0) deckList[k] = n;
    }
  }

  // Enforce every required (public + legally revealed) card is included.
  // For `oppPublic`, enforce exact printing key; for `knownOppHand` (which may come from printed-name logs
  // across alternate printings like Munkidori), satisfy by printed card name so we never inject a wrong printing!
  for (const [k, pubN] of Object.entries(oppPublic || {})) {
    if (!CARDS[k] || pubN <= 0) continue;
    if ((deckList[k] || 0) < pubN) deckList[k] = pubN;
  }
  const reqByName = {};
  for (const [k, reqN] of Object.entries(required)) {
    const def = CARDS[k];
    if (!def || reqN <= 0) continue;
    if (def.kind === 'energy' && def.basic) {
      if ((deckList[k] || 0) < reqN) deckList[k] = reqN;
    } else {
      reqByName[def.name] = (reqByName[def.name] || 0) + reqN;
    }
  }
  for (const [name, needTotal] of Object.entries(reqByName)) {
    const curTotal = printedNameCount(deckList, name);
    if (curTotal < needTotal) {
      const deficit = needTotal - curTotal;
      // Prefer a printing already present in deckList or oppPublic, falling back to knownOppHand key
      const keys = CARD_KEYS_BY_NAME.get(name) || [];
      const targetKey = keys.find(k => (deckList[k] || 0) > 0)
        || keys.find(k => (oppPublic?.[k] || 0) > 0)
        || keys.find(k => (knownOppHand?.[k] || 0) > 0)
        || keys[0];
      if (targetKey) addCount(deckList, targetKey, deficit);
    }
  }

  // Step A2: Generic full-catalog evolution & attack-energy completion for novel / custom opponent lines
  // Whenever opponent reveals a Basic or Stage-1 Pokemon whose higher evolution is absent from `deckList`
  // (e.g. off-meta splash or full `homebrew_fallback`), sample its catalog evolution line (+ Stage-2 skip
  // item & required basic attack energy) so search anticipates next-turn evolutions!
  const trackedLineKeys = new Set(Object.keys(required).filter(k => CARDS[k]?.kind === 'pokemon'));
  for (const [reqKey, reqN] of Object.entries(required)) {
    const def = CARDS[reqKey];
    if (!def || def.kind !== 'pokemon' || reqN <= 0) continue;
    const evos1 = DIRECT_EVOS_BY_NAME.get(def.name) || [];
    if (!evos1.length) continue;
    const hasHigherInDeck = evos1.some(e1 => {
      if ((deckList[e1] || 0) > 0 || printedNameCount(deckList, CARDS[e1]?.name) > 0) return true;
      const evos2 = DIRECT_EVOS_BY_NAME.get(CARDS[e1]?.name) || [];
      return evos2.some(e2 => (deckList[e2] || 0) > 0 || printedNameCount(deckList, CARDS[e2]?.name) > 0);
    });
    if (hasHigherInDeck) continue;
    const completeProb = useHomebrewFallback ? 0.92 : 0.78;
    if (rng() >= completeProb) continue;

    const e1Key = evos1[Math.floor(rng() * Math.min(evos1.length, 2))];
    const e1Def = CARDS[e1Key];
    const evos2 = e1Def ? (DIRECT_EVOS_BY_NAME.get(e1Def.name) || []) : [];
    const wantCopies = Math.min(2, Math.max(1, reqN));
    if (evos2.length > 0) {
      const e2Key = evos2[Math.floor(rng() * Math.min(evos2.length, 2))];
      for (let c = 0; c < wantCopies; c++) {
        if (canAddCopy(deckList, e2Key, 3)) {
          addCount(deckList, e2Key, 1);
          trackedLineKeys.add(e2Key);
        }
      }
      if (canAddCopy(deckList, e1Key, 2)) {
        addCount(deckList, e1Key, 1);
        trackedLineKeys.add(e1Key);
      }
      if (STAGE2_SKIP_ITEM_KEYS.length > 0) {
        const skipKey = STAGE2_SKIP_ITEM_KEYS[0];
        while ((deckList[skipKey] || 0) < 2 && canAddCopy(deckList, skipKey, 4)) {
          addCount(deckList, skipKey, 1);
        }
      }
    } else {
      for (let c = 0; c < wantCopies; c++) {
        if (canAddCopy(deckList, e1Key, 3)) {
          addCount(deckList, e1Key, 1);
          trackedLineKeys.add(e1Key);
        }
      }
    }
  }

  const neededEnergyKeys = new Set();
  for (const pk of trackedLineKeys) {
    const pDef = CARDS[pk];
    if (!pDef || pDef.kind !== 'pokemon') continue;
    for (const atk of (pDef.attacks || [])) {
      for (const ch of String(atk?.cost || '')) {
        if (ch !== 'C' && BASIC_ENERGY_BY_SYMBOL.has(ch)) {
          neededEnergyKeys.add(BASIC_ENERGY_BY_SYMBOL.get(ch));
        }
      }
    }
  }
  for (const bKey of neededEnergyKeys) {
    if ((deckList[bKey] || 0) === 0) {
      addCount(deckList, bKey, useHomebrewFallback ? 4 : 2);
    }
  }

  // Enforce ACE SPEC <= 1 (never drop a required ACE SPEC)
  const aceKeys = Object.keys(deckList).filter(k => deckList[k] > 0 && CARDS[k]?.ace);
  if (aceKeys.length > 1) {
    const reqAce = aceKeys.find(k => (required[k] || 0) > 0 || (CARDS[k]?.name && (reqByName[CARDS[k].name] || 0) > 0)) || aceKeys[0];
    for (const k of aceKeys) {
      if (k !== reqAce && !(required[k] > 0) && !(CARDS[k]?.name && (reqByName[CARDS[k].name] || 0) > 0)) delete deckList[k];
    }
  }

  // Enforce printed card name <= 4 across alternate printings (e.g. two versions of 愿增猿)
  // Floor at oppPublic (ground-truth public board+discard), never stale knownOppHand!
  enforcePrintedNameLimits(deckList, oppPublic || {});

  const canRemoveOne = k => {
    const def = CARDS[k];
    if (!def || (deckList[k] || 0) <= (oppPublic?.[k] || 0)) return false;
    if (def.kind === 'energy' && def.basic) {
      return (deckList[k] || 0) > (required[k] || 0);
    }
    return printedNameCount(deckList, def.name) > (reqByName[def.name] || 0);
  };

  // Step B: Closed-decklist count jitter (prevents assuming rigid preset counts!)
  // Randomly swap up to `jitterSlots` flexible (non-required) slots with meta staples
  const actualJitter = Math.floor(rng() * (Math.max(0, jitterSlots) + 1));
  const stapleWeightTotal = META_JITTER_STAPLES.reduce((a, s) => a + s.weight, 0);
  for (let step = 0; step < actualJitter; step++) {
    const basicsNow = basicPokemonCount(deckList);
    const removable = Object.keys(deckList).filter(k =>
      canRemoveOne(k)
      && !CARDS[k]?.ace
      && !(basicsNow <= 1 && isBasicPok(CARDS[k]))
    );
    if (!removable.length) break;
    const dropKey = removable[Math.floor(rng() * removable.length)];
    // Pick a meta staple to potentially add
    let pickR = rng() * stapleWeightTotal;
    let staple = META_JITTER_STAPLES[0];
    for (const s of META_JITTER_STAPLES) {
      pickR -= s.weight;
      if (pickR <= 0) {
        staple = s;
        break;
      }
    }
    if (staple.key !== dropKey && CARDS[staple.key]?.name !== CARDS[dropKey]?.name && canAddCopy(deckList, staple.key, staple.max)) {
      addCount(deckList, dropKey, -1);
      addCount(deckList, staple.key, 1);
    }
  }

  // Rebalance to exact `totalCards` (normally 60)
  let total = sumCounts(deckList);
  // Trim excess from non-required cards first (never dropping the last Basic Pokemon)
  while (total > totalCards) {
    const basicsNow = basicPokemonCount(deckList);
    const candidates = Object.keys(deckList).filter(k =>
      canRemoveOne(k)
      && !(basicsNow <= 1 && isBasicPok(CARDS[k]))
    );
    if (!candidates.length) break;
    const k = candidates[Math.floor(rng() * candidates.length)];
    addCount(deckList, k, -1);
    total--;
  }
  // Ensure at least 1 Basic Pokemon if deficit allows
  if (basicPokemonCount(deckList) === 0 && total < totalCards && CARDS.fez) {
    addCount(deckList, 'fez', 1);
    total++;
  }
  // Fill deficit (e.g. homebrew fallback) using observed/inferred basic energy types + meta staples
  const observedBasicEnergies = [
    ...new Set([
      ...Object.keys(required).filter(k => isBasicEnergy(CARDS[k])),
      ...neededEnergyKeys,
    ]),
  ];
  const fallbackFillers = [
    ...META_JITTER_STAPLES.map(s => s.key),
    ...(observedBasicEnergies.length ? observedBasicEnergies : ['fire', 'psychic', 'lightning']),
  ].filter(k => Boolean(CARDS[k]));
  let guard = 0;
  while (total < totalCards && guard++ < 500) {
    const k = fallbackFillers[Math.floor(rng() * fallbackFillers.length)];
    if (canAddCopy(deckList, k, maxCopiesAllowed(k))) {
      addCount(deckList, k, 1);
      total++;
    }
  }
  // Final safety check against full engine deck rules when constructing a 60-card deck
  if (totalCards === 60) {
    const check = validateDeck({name: 'sim', list: deckList});
    if (!check.valid) {
      throw new Error(`Determinized opponent deck failed validateDeck: ${check.errors.join(' ')}`);
    }
  }

  return {
    deckList,
    sampledArchetype: useHomebrewFallback ? 'homebrew_fallback' : (chosen.deck.id || chosen.deck.name || 'unknown'),
  };
}

/**
 * Constructs a strictly cheat-free, fully legal determinized `Game` world from `seat`'s
 * perspective.
 *
 * SECURITY INVARIANT: `rawOrVisibleState` is immediately sanitized via
 * `visibleBattleState(rawOrVisibleState, seat)`, wiping ALL hidden cards and opponent's
 * `deckList`/`deckId` before any determinization logic executes.
 */
export function determinizeState(rawOrVisibleState, seat, {
  seed = 1,
  knownDeckTop = null,
  belief = null,
  minOwnDeckCounts = null,
  archetypeCatalog = DECKS,
  jitterSlots = 4,
  posteriorTemp = 1.0,
} = {}) {
  if (seat !== 0 && seat !== 1) {
    throw new Error(`Invalid seat: ${seat}`);
  }
  // Defensively strip ALL hidden info and opponent deckList/deckId FIRST!
  const simState = visibleBattleState({...rawOrVisibleState, logs: []}, seat);
  if (simState.phase !== 'play') {
    throw new Error(`determinizeState requires phase === "play" (got "${simState.phase}")`);
  }
  const rng = seededRng(seed);
  const own = simState.players[seat];
  const opp = simState.players[1 - seat];
  // Sanitize opponent's deck display name as well so closed-decklist isolation has zero metadata leak
  opp.name = '对手';
  opp.deckId = null;

  const beliefData = belief instanceof BeliefTracker ? belief.export() : (belief || {});
  const ownDeckList = own.deckList || beliefData.ownDeckList;
  if (!ownDeckList) {
    throw new Error(`Own deckList missing for seat ${seat}; cannot determinize own hidden zones`);
  }

  let synthId = 0;
  const makeCard = (ownerSeat, key) => ({id: `det_${ownerSeat}_${seed}_${synthId++}`, key});

  // =========================================================================
  // 1. Reconstruct OWN hidden zones (own.deck + own.prizes) using exact own
  //    deckList, knownDeckTop, and legal Prize Checking (`ownPrizeExact`).
  // =========================================================================
  const ownPublic = countPublicCards(simState, seat);
  const ownRemaining = {};
  for (const [k, n] of Object.entries(ownDeckList)) {
    const rem = Math.max(0, n - (ownPublic[k] || 0));
    if (rem > 0) ownRemaining[k] = rem;
  }

  const targetOwnPrizesLen = (own.prizes || []).length;
  const targetOwnDeckLen = (own.deck || []).length;

  // 1a. Place legally known deck-top cards first (`knownDeckTop.cards`)
  const needInDeck = {};
  if (minOwnDeckCounts && typeof minOwnDeckCounts === 'object') {
    for (const [k, n] of Object.entries(minOwnDeckCounts)) {
      const cnt = Math.floor(Number(n) || 0);
      if (cnt > 0 && CARDS[k]) needInDeck[k] = cnt;
    }
  }
  const topCards = [];
  const knownTopList = Array.isArray(knownDeckTop?.cards) ? [...knownDeckTop.cards] : [];
  knownTopList.sort((a, b) => (a.position || 1) - (b.position || 1));
  for (const entry of knownTopList) {
    const k = entry?.key;
    if (topCards.length < targetOwnDeckLen && k && (ownRemaining[k] || 0) > 0) {
      topCards.push(k);
      addCount(ownRemaining, k, -1);
      if ((needInDeck[k] || 0) > 0) addCount(needInDeck, k, -1);
    }
  }

  // 1b. Apply legal Prize Checking (`ownPrizeExact`) and legally visible own-deck
  //     search options (`minOwnDeckCounts` -> guaranteed in `own.deck`, never prized):
  //     - keys with ownPrizeExact[k] > 0 MUST go to own.prizes (bounded by rem - minDeck)
  //     - keys with ownPrizeExact[k] === 0 MUST NOT go to own.prizes (go to own.deck)
  const ownPrizeExact = beliefData.ownPrizeExact || {};
  const ownPrizeKeys = [];
  const forcedDeckKeys = [];
  const freePool = [];

  for (const k of Object.keys(ownRemaining).sort()) {
    let rem = ownRemaining[k] || 0;
    const minDeck = Math.min(rem, needInDeck[k] || 0);
    if (k in ownPrizeExact) {
      const maxPrizeable = Math.max(0, rem - minDeck);
      const wantPrize = Math.min(maxPrizeable, Math.max(0, ownPrizeExact[k]), Math.max(0, targetOwnPrizesLen - ownPrizeKeys.length));
      for (let i = 0; i < wantPrize; i++) ownPrizeKeys.push(k);
      rem -= wantPrize;
      // Since we know the EXACT count prized for `k`, all remaining copies of `k` are in deck!
      for (let i = 0; i < rem; i++) forcedDeckKeys.push(k);
    } else {
      for (let i = 0; i < minDeck; i++) forcedDeckKeys.push(k);
      rem -= minDeck;
      for (let i = 0; i < rem; i++) freePool.push(k);
    }
  }

  shuffleInPlace(freePool, rng);
  while (ownPrizeKeys.length < targetOwnPrizesLen && freePool.length > 0) {
    ownPrizeKeys.push(freePool.pop());
  }
  // Safety fallback if rounding/clamping left a prize slot open
  shuffleInPlace(forcedDeckKeys, rng);
  while (ownPrizeKeys.length < targetOwnPrizesLen && forcedDeckKeys.length > 0) {
    ownPrizeKeys.push(forcedDeckKeys.pop());
  }
  shuffleInPlace(ownPrizeKeys, rng);

  const tailNeeded = Math.max(0, targetOwnDeckLen - topCards.length);
  const deckTailKeys = (forcedDeckKeys.length + freePool.length > tailNeeded)
    ? [...forcedDeckKeys, ...freePool].slice(0, tailNeeded)
    : [...forcedDeckKeys, ...freePool];
  shuffleInPlace(deckTailKeys, rng);
  const ownDeckKeys = [...topCards, ...deckTailKeys].slice(0, targetOwnDeckLen);

  own.prizes = ownPrizeKeys.map(k => makeCard(seat, k));
  own.deck = ownDeckKeys.map(k => makeCard(seat, k));

  // =========================================================================
  // 2. Reconstruct OPPONENT hidden zones (opp.hand + opp.prizes + opp.deck)
  //    STRICTLY via closed-decklist Bayesian posterior + jitter!
  // =========================================================================
  const oppPublic = countPublicCards(simState, 1 - seat);
  const knownOppHand = beliefData.knownOppHand || {};
  const targetOppHandLen = (opp.hand || []).length;
  const targetOppPrizesLen = (opp.prizes || []).length;
  const targetOppDeckLen = (opp.deck || []).length;
  const oppTotalCards = sumCounts(oppPublic) + targetOppHandLen + targetOppPrizesLen + targetOppDeckLen;

  const {deckList: sampledOppDeckList, sampledArchetype} = sampleClosedOpponentDeck(
    oppPublic,
    knownOppHand,
    oppTotalCards,
    archetypeCatalog,
    rng,
    {jitterSlots, posteriorTemp},
  );

  const oppRemaining = {};
  for (const [k, n] of Object.entries(sampledOppDeckList)) {
    const rem = Math.max(0, n - (oppPublic[k] || 0));
    if (rem > 0) oppRemaining[k] = rem;
  }

  // Place legally revealed opponent hand cards (e.g. from Eri or public logs) into opp.hand first.
  // Match exact printing key first, then fall back to any alternate printing sharing the same printed card name!
  const oppHandKeys = [];
  for (const k of Object.keys(knownOppHand).sort()) {
    let want = Math.min(knownOppHand[k] || 0, Math.max(0, targetOppHandLen - oppHandKeys.length));
    const exactTake = Math.min(want, oppRemaining[k] || 0);
    for (let i = 0; i < exactTake; i++) {
      oppHandKeys.push(k);
      addCount(oppRemaining, k, -1);
      want--;
    }
    if (want > 0 && CARDS[k]?.name) {
      const altName = CARDS[k].name;
      for (const rk of Object.keys(oppRemaining).sort()) {
        if (want <= 0) break;
        if (CARDS[rk]?.name !== altName) continue;
        const altTake = Math.min(want, oppRemaining[rk] || 0);
        for (let i = 0; i < altTake; i++) {
          oppHandKeys.push(rk);
          addCount(oppRemaining, rk, -1);
          want--;
        }
      }
    }
  }

  const oppFree = multisetToArray(oppRemaining);
  shuffleInPlace(oppFree, rng);
  while (oppHandKeys.length < targetOppHandLen && oppFree.length > 0) {
    oppHandKeys.push(oppFree.pop());
  }
  const oppPrizeKeys = oppFree.splice(0, targetOppPrizesLen);
  const oppDeckKeys = oppFree.splice(0, targetOppDeckLen);

  opp.deckList = sampledOppDeckList;
  opp.deckId = null;
  opp.hand = oppHandKeys.map(k => makeCard(1 - seat, k));
  opp.prizes = oppPrizeKeys.map(k => makeCard(1 - seat, k));
  opp.deck = oppDeckKeys.map(k => makeCard(1 - seat, k));

  const game = new Game(simState, rng);
  if (topCards.length > 0) {
    game.deckKnowledge.remember(seat, own.deck.slice(0, topCards.length), 'determinize_known_top', simState.turn);
  }

  return {
    game,
    state: simState,
    meta: {
      seat,
      seed,
      sampledArchetype,
      ownPrizeKeys: [...ownPrizeKeys],
      oppHandLen: opp.hand.length,
      oppPrizeLen: opp.prizes.length,
      oppDeckLen: opp.deck.length,
    },
  };
}
