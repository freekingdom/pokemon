import test from 'node:test';
import assert from 'node:assert/strict';
import {Game} from '../dist/engine.js';
import {legalBattleActions, visibleBattleState} from '../dist/battle-records.js';
import {addRootResourceFacts} from '../training/root-resource-facts.mjs';

function scene() {
  const game = new Game(null, () => .2);
  const deck = {name: 'Fixture', list: {gimmighoul: 4, gholdengo: 4, grass: 52}};
  game.newGame(0, [deck, deck]);
  let id = 0;
  const card = key => ({key, id: `fixture-${id++}`});
  const own = game.p(0), other = game.p(1);
  game.s.phase = 'play';
  game.s.turn = 5;
  for (const player of [own, other]) {
    player.turns = 3;
    player.prizes = Array.from({length: 6}, () => card('grass'));
    player.bench = [];
    player.discard = [];
    player.flags = {};
  }
  own.active = game.makeMon(card('gholdengo'));
  own.active.energies = [card('metal')];
  other.active = game.makeMon(card('genesect'));
  other.active.damage = game.maxHP(other.active) - 120;
  own.deck = ['fire', 'grass', 'iono', 'boss', 'grass', 'metal'].map(card);
  own.deckList = {gholdengo: 2, metal: 4, fire: 2, grass: 6, water: 2, boss: 3};
  own.hand = ['superretrieval', 'vessel', 'boss', 'lillie'].map(card);
  own.discard = ['grass', 'fire'].map(card);
  function view(knownTop = [], raw = false) {
    const actions = legalBattleActions(game, 0);
    return {player: 0, observation: {state: raw ? structuredClone(game.s) : visibleBattleState(game.s, 0),
      knownDeckTop: {cards: knownTop}}, decision: {kind: 'action',
      candidates: actions.map((action, i) => ({id: `a${i}`, action, features: {}}))}};
  }
  return {game, card, own, other, view};
}

function factFor(packet, type, key = null) {
  const hand = packet.observation.state.players[packet.player].hand;
  return packet.decision.candidates.find(c =>
    c.action.type === type && (!key || hand.some(card => card.id === c.action.id && card.key === key)))
    ?.features.rootResourceFacts;
}

test('recovery projects the public discard pool, net cost, and remaining KO gap before playing', () => {
  const {view, own, card} = scene();
  const packet = addRootResourceFacts(view());
  const attack = factFor(packet, 'attack'), recovery = factFor(packet, 'play', 'superretrieval');
  assert.equal(attack.after.hpGap, 120);
  assert.equal(attack.after.requiredDamageEnergy, 3);
  assert.equal(attack.after.damageEnergyGap, 3);
  assert.deepEqual(recovery.handCards, {min: 1, max: 3});
  assert.deepEqual(recovery.basicInHand, {min: 0, max: 2});
  assert.deepEqual(recovery.after.hpLoss, {min: 0, max: 100});
  assert.equal(recovery.after.hpGap, 20);
  assert.equal(recovery.after.damageEnergyGap, 1);
  own.discard.push(card('water'));
  const enough = factFor(addRootResourceFacts(view()), 'play', 'superretrieval');
  assert.equal(enough.after.damage.max, 150);
  assert.equal(enough.after.hpLoss.max, 120);
  assert.equal(enough.after.damageEnergyGap, 0);

  // Neither of the two energies discarded as a required cost is eligible
  // for this same play's recovery.
  own.hand = ['superretrieval', 'metal', 'water'].map(card);
  own.discard = [card('grass')];
  const paid = factFor(addRootResourceFacts(view()), 'play', 'superretrieval');
  assert.deepEqual(paid.discardedBasic, {min: 2, max: 2});
  assert.deepEqual(paid.basicInHand, {min: 0, max: 1});
  assert.equal(paid.after.damage.max, 50);
});

test('draw projections use explicit known cards, retain uncertainty, and never read private order', () => {
  const {view, own, other, card} = scene();
  const prefix = [{key: 'fire', position: 1}, {key: 'boss', position: 2}];
  const bare = factFor(addRootResourceFacts(view()), 'ability');
  assert.deepEqual(bare.basicInHand, {min: 0, max: 2});
  assert.equal(bare.drawn, 2);
  const raw = addRootResourceFacts(view(prefix, true));
  const coin = factFor(raw, 'ability');
  assert.deepEqual(coin.basicInHand, {min: 1, max: 1});
  assert.equal(coin.after.hpLoss.min, 50);
  assert.equal(coin.after.hpLoss.max, 50);
  own.deck.reverse();
  own.prizes = own.prizes.map(() => card('fire'));
  other.hand = other.hand.map(() => card('boss'));
  assert.deepEqual(addRootResourceFacts(view(prefix, true)).decision, raw.decision);
  const shuffle = factFor(raw, 'play', 'lillie');
  assert.deepEqual(shuffle.basicInHand, factFor(addRootResourceFacts(view()), 'play', 'lillie').basicInHand);
  assert.equal(shuffle.handCards.min, 8);
});

test('attaching to available targets updates same-turn attack readiness without spending or moving anything', () => {
  const {game, card, own, view} = scene();
  own.active.energies = [];
  own.bench = [game.makeMon(card('gimmighoul'))];
  own.hand = ['metal', 'fire', 'grass', 'water'].map(card);
  const original = structuredClone(game.s);
  const projected = factFor(addRootResourceFacts(view()), 'play', 'metal');
  assert.deepEqual(projected.basicInHand, {min: 3, max: 3});
  assert.equal(projected.attachedCards, 1);
  assert.equal(projected.targetCount, 2);
  assert.equal(projected.before.attackReady, false);
  assert.equal(projected.before.minAttackCostMissing, 1);
  assert.equal(projected.after.attackReady, true);
  assert.deepEqual(projected.after.hpLoss, {min: 0, max: 120});
  assert.equal(projected.after.damageEnergyGap, 0);
  assert.deepEqual(game.s, original);
  const paid = factFor(addRootResourceFacts(view()), 'play', 'fire');
  assert.equal(paid.after.attackReady, false);
  assert.equal(paid.after.hpLoss.max, 0);
});

test('special Energy without a basic marker preserves the hand basic count through JSON', () => {
  const {game, card, own, view} = scene();
  own.hand = ['jet', 'grass'].map(card);
  own.bench = [game.makeMon(card('gimmighoul'))];
  const packet = JSON.parse(JSON.stringify(addRootResourceFacts(view())));
  const jet = factFor(packet, 'play', 'jet');
  assert.deepEqual(jet.handCards, {min: 1, max: 1});
  assert.deepEqual(jet.basicInHand, {min: 1, max: 1});
  assert.equal(jet.targetCount, 2);
  assert.deepEqual(jet.after.hpLoss, {min: 0, max: 50});
});

test('the experiment adds only root facts, with no changes to legal actions or effect choices', () => {
  const {view} = scene();
  const packet = view(), original = structuredClone(packet);
  addRootResourceFacts(packet);
  assert.ok(factFor(packet, 'play', 'vessel'));
  assert.equal(factFor(packet, 'end'), undefined);
  for (const candidate of packet.decision.candidates) delete candidate.features.rootResourceFacts;
  assert.deepEqual(packet, original);
  packet.decision = {kind: 'choice', options: []};
  assert.equal(addRootResourceFacts(packet), packet);
  assert.deepEqual(packet.decision, {kind: 'choice', options: []});
});
