import {Game, def, inPlay, top} from '../dist/engine.js';
import {CARDS} from '../dist/data.js';
import {attackEnergyCosts} from '../server/ai-energy-costs.mjs';

// Special Energy cards can omit the marker entirely. Always return a boolean
// because the attachment preview also uses the result in count arithmetic.
const isBasicEnergy = card => def(card)?.kind === 'energy' && def(card).basic === true;
const countBasic = cards => cards.filter(isBasicEnergy).length;
function interval(min, max = min) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    throw new Error(`Non-finite resource preview interval [${min}, ${max}]`);
  }
  return {min, max};
}

// Use the player-visible packet, even when the caller is the rules process.
// An upper bound from the initial list permits hidden prizes and unknown order.
function visibleEnergySupply(player) {
  const outside = [
    ...player.hand, ...player.discard,
    ...inPlay(player).flatMap(mon => [...mon.stack, ...mon.energies]),
  ];
  const remaining = new Map();
  for (const [key, count] of Object.entries(player.deckList || {})) {
    const card = CARDS[key];
    if (!card?.basic || card.kind !== 'energy') continue;
    remaining.set(card.energy, (remaining.get(card.energy) || 0) + count);
  }
  for (const card of outside.filter(isBasicEnergy)) {
    const type = def(card).energy;
    remaining.set(type, Math.max(0, (remaining.get(type) || 0) - 1));
  }
  return remaining;
}

function drawBounds(knownTop, slots, supply, addedBasic = 0) {
  const known = knownTop.filter(card => card.position <= slots);
  const knownBasic = known.filter(isBasicEnergy).length;
  const allKnownBasic = knownTop.filter(isBasicEnergy).length;
  return interval(knownBasic, knownBasic + Math.min(
    slots - known.length, Math.max(0, supply - allKnownBasic + addedBasic),
  ));
}

function emptyDelta(handCount, handBasic) {
  return {handCards: interval(handCount), basicInHand: interval(handBasic),
    drawn: 0, recoverableBasic: 0, discardedBasic: interval(0), attachedCards: 0, targetCount: 0};
}

function drawAction(player, cardKey, ability, active, knownTop, supply) {
  const handSize = player.hand.length - Number(!!cardKey);
  const handBasic = countBasic(player.hand);
  const deckSize = player.deck.length;
  const abilityDraws = {
    coinBonus: active ? 2 : 1, flip: 3, restart: Math.max(0, 3 - handSize),
  };
  const shuffledDraws = {lillie: player.prizes.length === 6 ? 8 : 6, stamp: 5, judge: 4};
  let drawn, energy, removedBasic = 0, retained = handSize;
  if (ability && Object.hasOwn(abilityDraws, ability)) {
    drawn = Math.min(deckSize, abilityDraws[ability]);
    energy = drawBounds(knownTop, drawn, supply);
  } else if (cardKey && Object.hasOwn(shuffledDraws, cardKey)) {
    drawn = Math.min(deckSize + handSize, shuffledDraws[cardKey]);
    energy = drawBounds([], drawn, supply, handBasic);
    retained = 0;
  } else if (cardKey === 'research') {
    drawn = Math.min(deckSize, 7);
    energy = drawBounds(knownTop, drawn, supply);
    removedBasic = handBasic;
    retained = 0;
  } else if (cardKey === 'iono') {
    drawn = Math.min(deckSize + handSize, player.prizes.length);
    const fromDeck = drawBounds(knownTop, Math.min(deckSize, drawn), supply);
    const fromBottom = drawn - Math.min(deckSize, drawn);
    energy = interval(
      fromDeck.min + Math.max(0, fromBottom - (handSize - handBasic)),
      fromDeck.max + Math.min(fromBottom, handBasic),
    );
    retained = 0;
  } else {
    return null;
  }
  const base = retained ? handBasic : 0;
  return {...emptyDelta(retained + drawn, base), kind: 'draw', drawn,
    discardedBasic: interval(removedBasic),
    basicInHand: interval(base + energy.min, base + energy.max)};
}

function recoveryAction(game, cardKey, stadium) {
  const player = game.p();
  const basic = countBasic(player.hand);
  const hand = player.hand.length - Number(!!cardKey);
  let rule;
  if (stadium === 'levincia') {
    rule = {min: 0, max: 2, eligible: c => isBasicEnergy(c) && def(c).energy === 'L'};
  } else if (cardKey === 'energyRetrieval' || cardKey === 'superretrieval') {
    rule = {min: Number(cardKey === 'energyRetrieval'), max: cardKey === 'superretrieval' ? 4 : 2,
      eligible: isBasicEnergy, cost: cardKey === 'superretrieval' ? 2 : 0};
  } else if (cardKey === 'stretcher' || cardKey === 'lana') {
    rule = {min: 1, max: cardKey === 'stretcher' ? 1 : 3,
      eligible: c => game.recoverable(c, cardKey === 'lana')};
  } else {
    return null;
  }
  // The engine snapshots eligibility before paying Super Energy Retrieval's cost.
  const eligible = player.discard.filter(rule.eligible);
  const max = Math.min(rule.max, eligible.length);
  const available = countBasic(eligible);
  const cost = rule.cost || 0;
  const discard = interval(Math.max(0, cost - (hand - basic)), Math.min(cost, basic));
  const recovered = interval(Math.max(0, rule.min - (eligible.length - available)), Math.min(max, available));
  return {...emptyDelta(hand - cost, basic), kind: 'recover', recoverableBasic: available,
    handCards: interval(hand - cost + rule.min, hand - cost + max), discardedBasic: discard,
    basicInHand: interval(basic - discard.max + recovered.min, basic - discard.min + recovered.max)};
}

function searchAction(player, cardKey, ability, knownTop, remaining) {
  const supply = [...remaining.values()].reduce((a, b) => a + b, 0);
  const deckSize = player.deck.length;
  const hand = player.hand.length - Number(!!cardKey);
  const basic = countBasic(player.hand);
  let gain, gainCards, cost = 0;
  if (cardKey === 'vessel' || cardKey === 'energysearch' || cardKey === 'energypro') {
    cost = Number(cardKey === 'vessel');
    const limit = cardKey === 'vessel' ? 2 : cardKey === 'energysearch' ? 1 :
      Math.min(8, [...remaining.values()].filter(n => n > 0).length);
    gain = gainCards = interval(0, Math.min(deckSize, supply, limit));
  } else if (cardKey === 'bug') {
    const seen = knownTop.filter(card => card.position <= Math.min(7, deckSize));
    const knownGrass = seen.filter(c => c.key === 'grass').length;
    const unknown = Math.min(7, deckSize) - seen.length;
    gain = interval(0, Math.min(2, remaining.get('G') || 0, knownGrass + unknown));
    gainCards = interval(0, Math.min(2, unknown + seen.filter(c =>
      c.key === 'grass' || (def(c).kind === 'pokemon' && def(c).type === 'G')).length));
  } else if (ability === 'groove' || ability === 'quick') {
    gainCards = interval(Number(deckSize > 0));
    gain = interval(0, Math.min(deckSize, supply, 1));
  } else if (ability === 'recon') {
    const possible = drawBounds(knownTop, Math.min(2, deckSize), supply);
    gainCards = interval(Number(deckSize > 0));
    gain = interval(Number(possible.min > 0 && possible.min === Math.min(2, deckSize)), Math.min(1, possible.max));
  } else {
    return null;
  }
  const discard = interval(Math.max(0, cost - (hand - basic)), Math.min(cost, basic));
  return {...emptyDelta(hand - cost, basic), kind: 'search', discardedBasic: discard,
    handCards: interval(hand - cost + gainCards.min, hand - cost + gainCards.max),
    basicInHand: interval(basic - discard.max + gain.min, basic - discard.min + gain.max)};
}

function canAttack(game, action) {
  try { game.check(action); return true; }
  catch { return false; }
}

function resourceThreshold(hit) {
  const limit = 60;
  if (!hit(limit).knockOut) return null;
  let low = 0, high = limit;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (hit(mid).knockOut) high = mid;
    else low = mid + 1;
  }
  return low;
}

function attackOutcomes(game, resources, action = null) {
  const attacker = game.p().active, target = game.opp().active;
  if (!attacker || !target) return [];
  const indices = action ? [action.index] : top(attacker).attacks.map((_, index) => index);
  if (!action && game.toolAttack(attacker)) indices.push(99);
  return indices.flatMap(index => {
    const move = game.attackFor(index, action?.copyIndex ?? null, action?.nightId ?? null);
    if (!move || ['copy', 'nightJoker'].includes(move.effect)) return [];
    const ready = canAttack(game, action || {type: 'attack', index});
    const missing = Math.min(...attackEnergyCosts(game, attacker, move).map(cost => cost.missing.length));
    const uncertainty = attacker.status === 'confused' || move.effect === 'tripleStab';
    const count = move.effect === 'makeRain' ? resources.basicInHand :
      move.effect === 'bellowingThunder' ? interval(game.fieldBasicEnergies().length) : null;
    const hitAt = (value, lower = false) => {
      if (count || move.effect === 'handRush' || move.effect === 'tripleStab') {
        const base = move.effect === 'handRush' ? value * 10 :
          game.attackBase(attacker, move, move.effect === 'tripleStab' ? (lower ? 0 : 30) : value).damage;
        return game.calculateDamage(attacker, target, base);
      }
      return game.previewAttack(index, null, action?.copyIndex ?? null, action?.nightId ?? null)
        ?.targets.find(row => row.targetId === target.id);
    };
    const range = count || resources.handCards;
    const upper = hitAt(range.max), lower = hitAt(range.min, true);
    if (!upper || !lower) return [];
    const required = count ? resourceThreshold(hitAt) : null;
    return [{ready, missing, damage: interval(ready && !uncertainty ? lower.damage : 0, ready ? upper.damage : 0),
      hpLoss: interval(ready && !uncertainty ? lower.hpLoss : 0, ready ? upper.hpLoss : 0),
      hpGap: Math.max(0, upper.hpBefore - (ready ? upper.hpLoss : 0)),
      requiredDamageEnergy: required, damageEnergyGap: required === null ? null : Math.max(0, required - count.max),
      uncertain: uncertainty}];
  });
}

function summarizeOutcomes(variants, hp) {
  const moves = variants.flat();
  const knownGaps = moves.filter(move => move.damageEnergyGap !== null);
  const max = (key, end, list = moves) => Math.max(0, ...list.map(move => move[key][end]));
  return {
    moveKnown: moves.length > 0, attackReady: moves.some(move => move.ready),
    minAttackCostMissing: moves.length ? Math.min(...moves.map(move => move.missing)) : null,
    damage: interval(Math.min(...variants.map(list => max('damage', 'min', list))), max('damage', 'max')),
    hpLoss: interval(Math.min(...variants.map(list => max('hpLoss', 'min', list))), max('hpLoss', 'max')),
    hpGap: moves.length ? Math.min(...moves.map(move => move.hpGap)) : hp,
    requiredDamageEnergy: knownGaps.length ? Math.min(...knownGaps.map(move => move.requiredDamageEnergy)) : null,
    damageEnergyGap: knownGaps.length ? Math.min(...knownGaps.map(move => move.damageEnergyGap)) : null,
    conditional: moves.some(move => move.uncertain),
  };
}

function afterAttachment(game, source, target) {
  const projected = new Game(structuredClone(game.s), game.rng);
  const player = projected.p(), mon = projected.mon(target.id);
  player.hand = player.hand.filter(card => card.id !== source.id);
  mon.energies.push(source);
  player.flags.energy = true;
  if (source.key === 'jet' && mon !== player.active) projected.switchTo(player, mon.id);
  return projected;
}

export function addRootResourceFacts(packet) {
  const state = packet.observation?.state;
  if (state?.phase !== 'play' || packet.decision?.kind !== 'action' || state.current !== packet.player) return packet;
  // Remove even accidental hidden identifiers from preview state. The only
  // ordered knowledge comes from the explicit knownDeckTop observation.
  const visible = structuredClone(state);
  for (const [seat, player] of visible.players.entries()) {
    player.deck = Array.from({length: player.deck.length}, () => ({hidden: true}));
    player.prizes = Array.from({length: player.prizes.length}, () => ({hidden: true}));
    if (seat !== packet.player) player.hand = Array.from({length: player.hand.length}, () => ({hidden: true}));
  }
  const game = new Game(visible, () => { throw Error('Resource previews cannot use RNG'); });
  const player = game.p(), target = game.opp().active;
  if (!player.active || !target) return packet;
  const basic = countBasic(player.hand), beforeResources = emptyDelta(player.hand.length, basic);
  const hp = Math.max(0, game.maxHP(target) - target.damage);
  const before = summarizeOutcomes([attackOutcomes(game, beforeResources)], hp);
  const knownTop = (packet.observation.knownDeckTop?.cards || []).filter(c => c.position <= player.deck.length);
  const remaining = visibleEnergySupply(player);
  const supply = [...remaining.values()].reduce((a, b) => a + b, 0);
  const cache = new Map();
  for (const candidate of packet.decision.candidates) {
    const action = candidate.action;
    const card = action.type === 'play' ? player.hand.find(c => c.id === action.id) : null;
    const ability = action.type === 'ability' ? game.abilityEffect(game.mon(action.id)) : null;
    const stadium = action.type === 'stadium' ? visible.stadium?.card.key : null;
    const key = card ? `play:${card.key}` : JSON.stringify(action);
    if (!cache.has(key)) {
      let resource, variants;
      if (action.type === 'attack') {
        resource = {...beforeResources, kind: 'attack'};
        variants = [attackOutcomes(game, resource, action)];
      } else if (card && def(card).kind === 'energy') {
        const targets = inPlay(player);
        resource = {...emptyDelta(player.hand.length - 1, basic - Number(isBasicEnergy(card))),
          kind: 'attach', attachedCards: 1, targetCount: targets.length};
        variants = targets.map(mon => attackOutcomes(afterAttachment(game, card, mon), resource));
      } else {
        resource = drawAction(player, card?.key, ability, action.id === player.active.id, knownTop, supply) ||
          recoveryAction(game, card?.key, stadium) ||
          searchAction(player, card?.key, ability, knownTop, remaining);
        if (resource) variants = [attackOutcomes(game, resource)];
      }
      cache.set(key, resource ? {...resource, before: {handCards: player.hand.length, basicInHand: basic, ...before},
        after: summarizeOutcomes(variants, hp)} : null);
    }
    const facts = cache.get(key);
    if (facts) candidate.features.rootResourceFacts = facts;
  }
  return packet;
}
