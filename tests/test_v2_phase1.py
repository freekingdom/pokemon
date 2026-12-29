"""Phase 1 Comprehensive Verification Suite for PTCG AI v2 (Encoder v9 + Models v2 + Timed Search).

Covers:
  1. All 4 mandatory Anti-Cheat invariants (hidden-zone swap invariance, partial Poffin scope
     boundary + confirmed-zero prize activation, Iono/ambiguous-prize invalidation, MCTS branch
     isolation + cancel/back rollback).
  2. JS `BeliefTracker` <-> Python `PublicMemoryTracker` 1:1 parity on real engine games.
  3. Exact trainable param counts (`tier_b_224` & `tier_a_192`), lossless `uint8` pack/unpack,
     and small-batch training convergence (Policy v2 + 10-aux ValueNet v2 + anti-saturation fusion).
  4. Lossless additive +150 new-card migration (`<= 1e-5` max abs diff on policy, value, and all 10 aux).
  5. Fail-loud `V2CheckpointLoadError` on missing/corrupted/mismatched ValueNet v2 checkpoints.
  6. Two-stage timed IS-MCTS safety (valid legal action, 0 failed branches, 0 leaked JS slots).
"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.choices import ChoiceController
from training.rl.history import PolicyHistory
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
)
from training.stage10_tactical_probes import (
    _build_eevee_trap_state,
    _build_ultra_bloodmoon_lethal_state,
)
from training.v2.architectures_v2 import (
    AUX_V2_TARGET_DIM,
    V2CheckpointLoadError,
    build_v2_policy,
    build_v2_value_net,
    compute_value_v2_loss,
    count_trainable_params,
    fuse_anti_saturation_value,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
    save_v2_policy_checkpoint,
    save_v2_value_checkpoint,
)
from training.v2.encoding_v9 import (
    EncoderV9,
    collate_v9,
    pack_encoded_v9,
    unpack_encoded_v9,
)
from training.v2.migrate_v2 import migrate_v2_state_dict
from training.v2.public_memory import PublicMemoryTracker


def _advance_to_play_action(env: PokemonEnv, seed: int = 12345, deck0: str = 'preset-dragapult', deck1: str = 'preset-fire'):
    pkt = env.reset(decks=[deck0, deck1], seed=seed)
    for _ in range(40):
        state = pkt['observation']['state']
        if state.get('phase') == 'play' and (pkt.get('decision') or {}).get('kind') == 'action':
            return pkt
        ctrl = ChoiceController(pkt, allow_concede=False)
        _, mask = ctrl.menu()
        idx = mask.index(True)
        sel = ctrl.advance(idx)
        while sel is None:
            _, mask = ctrl.menu()
            idx = mask.index(True)
            sel = ctrl.advance(idx)
        pkt = env.step(sel)
    raise AssertionError('Failed to reach play action phase')


def _assert_encoded_v9_identical(tc: unittest.TestCase, a, b, msg: str = ''):
    fields = (
        'board_cards', 'board_tools', 'board_energy', 'board',
        'bags', 'own_deck_struct', 'global_features',
        'candidate_cards', 'candidates', 'mask', 'candidate_modes',
        'recent_cards', 'recent_features', 'pending_cards', 'pending_features',
        'hand_cards', 'hand_features',
        'opp_revealed_archetype', 'own_prize_known_mask', 'own_prize_exact_counts',
    )
    tc.assertEqual(a.context, b.context, f'{msg} context differed')
    for f in fields:
        va = getattr(a, f)
        vb = getattr(b, f)
        tc.assertTrue(
            np.array_equal(va, vb),
            f'{msg} field {f} differed (max abs diff={np.max(np.abs(va.astype(np.float64) - vb.astype(np.float64))) if va.size else 0})',
        )


class V2Phase1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PokemonEnv(max_steps=300, max_turns=60)
        cls.catalog = cls.env.catalog()
        cls.encoder = EncoderV9(cls.catalog)
        cls.base_pkt = _advance_to_play_action(cls.env, seed=202601)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    # ------------------------------------------------------------------
    # Anti-Cheat Test 1: Unsearched hidden-zone swap invariance
    # ------------------------------------------------------------------
    def test_anti_cheat_1_unsearched_hidden_zone_swap_invariance(self):
        pkt_a = copy.deepcopy(self.base_pkt)
        pkt_b = copy.deepcopy(self.base_pkt)
        seat = int(pkt_a['player'])
        opp_seat = 1 - seat

        # Swap / perturb hidden own deck & prizes (and hidden opp hand/deck/prizes) while keeping lengths & deckList
        st_b = pkt_b['observation']['state']
        own_b = st_b['players'][seat]
        opp_b = st_b['players'][opp_seat]
        # Inject decoy hidden card keys that an illegal encoder might accidentally read
        for i in range(len(own_b['deck'])):
            own_b['deck'][i] = {'id': f'fake_d_{i}', 'key': 'bloodmoon', 'hidden': True}
        for i in range(len(own_b['prizes'])):
            own_b['prizes'][i] = {'id': f'fake_p_{i}', 'key': 'dragapult', 'hidden': True}
        for i in range(len(opp_b['hand'])):
            if opp_b['hand'][i].get('hidden'):
                opp_b['hand'][i] = {'id': f'fake_oh_{i}', 'key': 'boss', 'hidden': True}
        for i in range(len(opp_b['deck'])):
            opp_b['deck'][i] = {'id': f'fake_od_{i}', 'key': 'iono', 'hidden': True}
        for i in range(len(opp_b['prizes'])):
            opp_b['prizes'][i] = {'id': f'fake_op_{i}', 'key': 'flareon', 'hidden': True}

        mem_a = PublicMemoryTracker(seat, self.catalog)
        mem_b = PublicMemoryTracker(seat, self.catalog)
        mem_a.observe(pkt_a)
        mem_b.observe(pkt_b)

        enc_a = self.encoder.encode(pkt_a, ChoiceController(pkt_a, allow_concede=False), PolicyHistory({}), memory=mem_a)
        enc_b = self.encoder.encode(pkt_b, ChoiceController(pkt_b, allow_concede=False), PolicyHistory({}), memory=mem_b)

        self.assertEqual(float(enc_a.own_prize_known_mask.sum()), 0.0, 'Unsearched board must have M == 0 everywhere')
        self.assertEqual(float(enc_a.own_prize_exact_counts.sum()), 0.0)
        _assert_encoded_v9_identical(self, enc_a, enc_b, 'Hidden-zone swap leaked into EncoderV9:')

    # ------------------------------------------------------------------
    # Anti-Cheat Test 2: Partial search scope boundary & confirmed-zero activation
    # ------------------------------------------------------------------
    def test_anti_cheat_2_partial_search_scope_and_confirmed_zero_activation(self):
        # Construct a clean Buddy-Buddy Poffin choice (scope: Basic Pokemon HP <= 70 ONLY)
        deck_list = {
            'dreepyM2b': 4,   # in-scope (Basic HP 70): 2 in hand + 2 in deck options -> 0 prized!
            'duskull': 4,     # in-scope (Basic HP 60): 2 in hand + 1 in deck options -> 1 prized!
            'dragapult': 2,   # OUT of scope (Stage 2)
            'bloodmoon': 1,   # OUT of scope (Basic HP 260)
            'fireE': 49,      # OUT of scope (Energy)
        }
        mem = PublicMemoryTracker(0, self.catalog, own_deck_list=deck_list)
        poffin_pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 1,
                    'current': 0,
                    'first': 0,
                    'logs': [],
                    'players': [
                        {
                            'name': 'P0',
                            'deckList': deck_list,
                            'active': None,
                            'bench': [],
                            'hand': [
                                {'id': 'h1', 'key': 'dreepyM2b'},
                                {'id': 'h2', 'key': 'dreepyM2b'},
                                {'id': 'h3', 'key': 'duskull'},
                                {'id': 'h4', 'key': 'duskull'},
                            ],
                            'discard': [],
                            'deck': [{'hidden': True}] * 50,
                            'prizes': [{'hidden': True}] * 6,
                        },
                        {
                            'name': 'P1',
                            'active': None,
                            'bench': [],
                            'hand': [{'hidden': True}] * 7,
                            'discard': [],
                            'deck': [{'hidden': True}] * 47,
                            'prizes': [{'hidden': True}] * 6,
                        },
                    ],
                }
            },
            'info': {'actionContext': {'cardKey': 'poffin'}},
            'decision': {
                'kind': 'choice',
                'choice': {
                    'title': '伙伴宝芬：选择最多2张HP≤70的基础宝可梦',
                    'view': None,
                    'min': 0,
                    'max': 2,
                    'options': [
                        {'id': 'opt1', 'card': {'id': 'd1', 'key': 'dreepyM2b'}},
                        {'id': 'opt2', 'card': {'id': 'd2', 'key': 'dreepyM2b'}},
                        {'id': 'opt3', 'card': {'id': 'd3', 'key': 'duskull'}},
                    ],
                },
            },
        }
        mem.observe(poffin_pkt)
        # In-scope keys: exact 0 preserved, exact 1 deduced
        self.assertIn('dreepyM2b', mem.own_prize_exact)
        self.assertEqual(mem.own_prize_exact['dreepyM2b'], 0, 'Confirmed 0 prized MUST be retained!')
        self.assertEqual(mem.own_prize_exact['duskull'], 1)
        # Out-of-scope keys: MUST remain completely unknown (absent from own_prize_exact!)
        self.assertNotIn('dragapult', mem.own_prize_exact)
        self.assertNotIn('bloodmoon', mem.own_prize_exact)
        self.assertNotIn('fireE', mem.own_prize_exact)

        # Verify StateEncoderV2 activates the 56th entity (`prize_check`) even when ALL confirmed prizes are 0!
        model_val = build_v2_value_net(self.encoder, tier='tier_a_192')
        model_val.eval()
        seat = int(self.base_pkt['player'])
        mem_zero = PublicMemoryTracker(seat, self.catalog)
        mem_zero.observe(self.base_pkt)
        # Unsearched: entity 55 valid mask MUST be False
        enc_unsearched = self.encoder.encode(
            self.base_pkt, ChoiceController(self.base_pkt, allow_concede=False), PolicyHistory({}), memory=mem_zero
        )
        b_un = collate_v9([enc_unsearched], 'cpu')
        _, _, valid_un, _ = model_val.trunk.encode_entities(b_un)
        self.assertEqual(valid_un.shape[1], 56)
        self.assertFalse(bool(valid_un[0, 55].item()), 'Unsearched prize-check entity must be masked out')

        # Confirmed 0 only (`M.sum() > 0`, `C.sum() == 0`): entity 55 valid mask MUST be True!
        mem_zero.own_prize_exact['dreepyM2b'] = 0
        enc_zero = self.encoder.encode(
            self.base_pkt, ChoiceController(self.base_pkt, allow_concede=False), PolicyHistory({}), memory=mem_zero
        )
        self.assertEqual(float(enc_zero.own_prize_known_mask.sum()), 1.0)
        self.assertEqual(float(enc_zero.own_prize_exact_counts.sum()), 0.0)
        b_z = collate_v9([enc_zero], 'cpu')
        _, _, valid_z, _ = model_val.trunk.encode_entities(b_z)
        self.assertTrue(bool(valid_z[0, 55].item()), 'Confirmed-zero prize-check entity MUST stay active!')

    # ------------------------------------------------------------------
    # Anti-Cheat Test 3: Iono / pure deck shuffle / ambiguous prize-take invalidation
    # ------------------------------------------------------------------
    def test_anti_cheat_3_iono_and_ambiguous_prize_invalidation(self):
        mem = PublicMemoryTracker(0, self.catalog, own_deck_list={'dreepyM2b': 4, 'duskull': 4, 'bloodmoon': 1, 'fireE': 51})
        base_state = {
            'phase': 'play', 'turn': 2, 'current': 1, 'first': 0, 'logs': [],
            'players': [
                {
                    'name': 'P0', 'active': None, 'bench': [],
                    'hand': [{'id': 'h1', 'key': 'fireE'}], 'discard': [],
                    'deck': [{'hidden': True}] * 40, 'prizes': [{'hidden': True}] * 6,
                },
                {
                    'name': 'P1', 'active': None, 'bench': [],
                    'hand': [{'hidden': True}] * 5, 'discard': [],
                    'deck': [{'hidden': True}] * 40, 'prizes': [{'hidden': True}] * 6,
                },
            ],
        }
        mem.observe({'player': 0, 'observation': {'state': copy.deepcopy(base_state)}, 'decision': {'kind': 'action'}})
        # Seed legally acquired knowledge
        mem.known_opp_hand['boss'] = 1
        mem.revealed_opp_keys.update({'boss', 'dreepyM2b'})
        mem.own_prize_exact = {'dreepyM2b': 0, 'duskull': 1, 'bloodmoon': 1}

        # Event A: Pure opponent deck shuffle (e.g. Nest Ball) MUST NOT clear known_opp_hand
        st_a = copy.deepcopy(base_state)
        st_a['logs'] = [{'turn': 2, 'text': 'P1使用嵌套球，重洗牌库'}]
        mem.observe({'player': 0, 'observation': {'state': st_a}, 'decision': {'kind': 'action'}})
        self.assertEqual(mem.known_opp_hand.get('boss', 0), 1, 'Pure deck shuffle must NOT wipe known_opp_hand')

        # Event B: Iono hand reset MUST clear known_opp_hand while keeping revealed_opp_keys!
        st_b = copy.deepcopy(st_a)
        st_b['logs'].append({'turn': 2, 'text': 'P1使用奇树：双方将手牌放回牌库底并抽牌'})
        st_b['players'][1]['discard'].append({'id': 'od1', 'key': 'iono'})
        mem.observe({'player': 0, 'observation': {'state': st_b}, 'decision': {'kind': 'action'}})
        self.assertEqual(mem.known_opp_hand, {}, 'Iono must clear known_opp_hand')
        self.assertIn('boss', mem.revealed_opp_keys, 'revealed_opp_keys must persist across Iono')
        self.assertIn('iono', mem.revealed_opp_keys)

        # Event C: Unambiguous single prize take (deck unchanged, 1 new card 'duskull' enters hand)
        st_c = copy.deepcopy(st_b)
        st_c['players'][0]['prizes'].pop()
        st_c['players'][0]['hand'].append({'id': 'p_taken_1', 'key': 'duskull'})
        mem.observe({'player': 0, 'observation': {'state': st_c}, 'decision': {'kind': 'action'}})
        self.assertEqual(mem.own_prize_exact.get('duskull'), 0, 'Unambiguous prize take must decrement duskull 1->0')
        self.assertEqual(mem.own_prize_exact.get('bloodmoon'), 1)

        # Event D: Ambiguous simultaneous prize take + deck draw (prizes -1 AND deck -1)
        st_d = copy.deepcopy(st_c)
        st_d['players'][0]['prizes'].pop()
        st_d['players'][0]['deck'].pop()
        st_d['players'][0]['hand'].extend([{'id': 'x1', 'key': 'fireE'}, {'id': 'x2', 'key': 'fireE'}])
        mem.observe({'player': 0, 'observation': {'state': st_d}, 'decision': {'kind': 'action'}})
        self.assertEqual(mem.own_prize_exact.get('dreepyM2b'), 0, 'Confirmed 0 must survive ambiguous prize take')
        self.assertEqual(mem.own_prize_exact.get('duskull'), 0, 'Confirmed 0 must survive ambiguous prize take')
        self.assertNotIn('bloodmoon', mem.own_prize_exact, 'Uncertain positive prize count must be revoked on ambiguous take')

    # ------------------------------------------------------------------
    # Anti-Cheat Test 4: Cancel/back rollback & MCTS branch isolation
    # ------------------------------------------------------------------
    def test_anti_cheat_4_cancel_rollback_and_mcts_branch_isolation(self):
        # Part 4A: Cancel/back rollback keeps instance-level gained_this_turn exact
        seat = int(self.base_pkt['player'])
        mem = PublicMemoryTracker(seat, self.catalog)
        pkt0 = copy.deepcopy(self.base_pkt)
        mem.observe(pkt0)
        self.assertEqual(mem.own_gained_this_turn_ids, {}, 'Turn-start hand cards are NOT gained-this-turn')

        # Simulate tutoring a brand-new card instance mid-turn
        pkt1 = copy.deepcopy(pkt0)
        pkt1['observation']['state']['players'][seat]['hand'].append({'id': 'tutored_fire_99', 'key': 'fireE'})
        mem.observe(pkt1)
        self.assertIn('tutored_fire_99', mem.own_gained_this_turn_ids)

        # Simulate playing & cancelling a turn-start card: returns to hand -> still NOT gained-this-turn!
        # And the tutored card remains gained-this-turn!
        pkt2 = copy.deepcopy(pkt1)
        removed_start = pkt2['observation']['state']['players'][seat]['hand'].pop(0)
        mem.observe(pkt2)
        pkt3 = copy.deepcopy(pkt2)
        pkt3['observation']['state']['players'][seat]['hand'].insert(0, removed_start)
        mem.observe(pkt3)
        self.assertNotIn(removed_start['id'], mem.own_gained_this_turn_ids)
        self.assertIn('tutored_fire_99', mem.own_gained_this_turn_ids)

        # Part 4B: MCTS search_batch NEVER mutates req.public_memory across determinized worlds
        mem.own_prize_exact['dreepyM2b'] = 0
        mem.known_opp_hand['boss'] = 1
        snap_before = (
            dict(mem.own_prize_exact),
            dict(mem.known_opp_hand),
            set(mem.revealed_opp_keys),
            dict(mem.own_gained_this_turn_ids),
            list(mem._seen_log_tail),
        )
        policy = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val_net = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        ctrl = ChoiceController(pkt0, allow_concede=False)
        enc = self.encoder.encode(pkt0, ctrl, PolicyHistory({}), memory=mem)
        with torch.no_grad():
            dist, root_v = policy(collate_v9([enc], 'cpu'))
            prior = dist.probs[0].cpu().numpy()
        cfg = SearchConfig(worlds=2, top_k=2, search_depth=1, turn_horizon=1, max_sim_steps=10, skip_prior_threshold=1.01)
        searcher = GumbelISSearcher(
            self.encoder, policy, 'cpu', cfg,
            value_eval_fn=lambda batch: val_net.predict_value(batch),
        )
        with SearchEnv(max_steps=200, max_turns=40) as senv:
            senv.belief_create('t_iso', seat, pkt0['observation']['state']['players'][seat].get('deckList'))
            senv.belief_observe('t_iso', pkt0)
            res = searcher.search_one(SearchRequest(
                game_id='iso', packet=pkt0, encoded=enc, prior_probs=prior,
                root_value=float(root_v.item()), search_env=senv, seed=77,
                tracker_id='t_iso', public_memory=mem,
            ))
            self.assertTrue(bool(enc.mask[res.action_index]))
            self.assertEqual(senv.release_slots([])['activeSlots'], 0)

        snap_after = (
            dict(mem.own_prize_exact),
            dict(mem.known_opp_hand),
            set(mem.revealed_opp_keys),
            dict(mem.own_gained_this_turn_ids),
            list(mem._seen_log_tail),
        )
        self.assertEqual(snap_before, snap_after, 'MCTS simulation mutated real-game PublicMemoryTracker!')

    # ------------------------------------------------------------------
    # JS BeliefTracker <-> Python PublicMemoryTracker 1:1 Parity
    # ------------------------------------------------------------------
    def test_js_belief_tracker_python_public_memory_parity(self):
        env = PokemonEnv(max_steps=200, max_turns=40)
        try:
            with SearchEnv(max_steps=200, max_turns=40) as senv:
                pkt = env.reset(decks=['preset-dragapult', 'preset-eevee-box'], seed=55555)
                own_dl = pkt['observation']['state']['players'][0].get('deckList')
                senv.belief_create('parity0', 0, own_dl)
                py_mem = PublicMemoryTracker(0, self.catalog, own_deck_list=own_dl)

                observed_steps = 0
                for _ in range(50):
                    if pkt.get('terminated') or pkt.get('truncated'):
                        break
                    if int(pkt['player']) == 0:
                        js_rep = senv.belief_observe('parity0', pkt)
                        py_mem.observe(pkt)
                        observed_steps += 1
                        self.assertEqual(
                            py_mem.own_prize_exact,
                            js_rep.get('ownPrizeExact', {}),
                            f'ownPrizeExact mismatch at step {observed_steps}',
                        )
                        self.assertEqual(
                            py_mem.known_opp_hand,
                            js_rep.get('knownOppHand', {}),
                            f'knownOppHand mismatch at step {observed_steps}',
                        )
                        self.assertEqual(
                            sorted(py_mem.revealed_opp_keys),
                            sorted(js_rep.get('revealedOppKeys', [])),
                            f'revealedOppKeys mismatch at step {observed_steps}',
                        )
                    ctrl = ChoiceController(pkt, allow_concede=False)
                    _, mask = ctrl.menu()
                    sel = ctrl.advance(mask.index(True))
                    while sel is None:
                        _, mask = ctrl.menu()
                        sel = ctrl.advance(mask.index(True))
                    pkt = env.step(sel)
                self.assertGreater(observed_steps, 5)
        finally:
            env.close()

    # ------------------------------------------------------------------
    # Exact Param Counts, uint8 Pack/Unpack, and Small-Batch Training Sanity
    # ------------------------------------------------------------------
    def test_v2_tiers_param_counts_pack_unpack_and_training(self):
        p224 = build_v2_policy(self.encoder, tier='tier_b_224')
        v224 = build_v2_value_net(self.encoder, tier='tier_b_224')
        p192 = build_v2_policy(self.encoder, tier='tier_a_192')
        v192 = build_v2_value_net(self.encoder, tier='tier_a_192')

        n_p224, n_v224 = count_trainable_params(p224), count_trainable_params(v224)
        n_p192, n_v192 = count_trainable_params(p192), count_trainable_params(v192)
        self.assertTrue(2_600_000 <= n_p224 <= 3_400_000, f'Unexpected tier_b_224 policy params: {n_p224}')
        self.assertTrue(1_900_000 <= n_v224 <= 2_600_000, f'Unexpected tier_b_224 value params: {n_v224}')
        self.assertTrue(1_900_000 <= n_p192 <= 2_650_000, f'Unexpected tier_a_192 policy params: {n_p192}')
        self.assertTrue(1_400_000 <= n_v192 <= 2_050_000, f'Unexpected tier_a_192 value params: {n_v192}')

        # Pack/unpack round-trip accuracy
        seat = int(self.base_pkt['player'])
        mem = PublicMemoryTracker(seat, self.catalog)
        mem.observe(self.base_pkt)
        mem.own_prize_exact['dreepyM2b'] = 0
        mem.own_prize_exact['duskull'] = 2
        enc = self.encoder.encode(self.base_pkt, ChoiceController(self.base_pkt, allow_concede=False), PolicyHistory({}), memory=mem)
        packed = pack_encoded_v9(enc)
        unpacked = unpack_encoded_v9(packed)
        self.assertTrue(np.array_equal(enc.board_cards, unpacked.board_cards))
        self.assertTrue(np.array_equal(enc.hand_cards, unpacked.hand_cards))
        self.assertTrue(np.array_equal(enc.own_prize_known_mask, unpacked.own_prize_known_mask))
        self.assertLessEqual(float(np.max(np.abs(enc.own_prize_exact_counts - unpacked.own_prize_exact_counts))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(enc.board_energy - unpacked.board_energy))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(enc.bags - unpacked.bags))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(enc.global_features - unpacked.global_features))), 1e-6)

        # Small-batch backward/overfit sanity for Policy v2 + ValueNet v2 (10-aux masked)
        # Use two genuinely distinct games/boards so ValueNet v2 separates win=1 vs win=0 cleanly
        pkt_alt = _advance_to_play_action(self.env, seed=999991, deck0='preset-raging-bolt', deck1='preset-gardevoir')
        seat_alt = int(pkt_alt['player'])
        mem_alt = PublicMemoryTracker(seat_alt, self.catalog)
        mem_alt.observe(pkt_alt)
        enc_alt = self.encoder.encode(pkt_alt, ChoiceController(pkt_alt, allow_concede=False), PolicyHistory({}), memory=mem_alt)
        batch = collate_v9([enc, enc_alt], 'cpu')
        opt_p = torch.optim.AdamW(p192.parameters(), lr=3e-4)
        legal_idx0 = int(np.flatnonzero(enc.mask)[0])
        legal_idx1 = int(np.flatnonzero(enc_alt.mask)[0])
        target_act = torch.tensor([legal_idx0, legal_idx1], dtype=torch.long)
        p192.train()
        loss_p0 = None
        for step in range(15):
            opt_p.zero_grad()
            dist, v = p192(batch)
            lp = -dist.log_prob(target_act).mean() + 0.25 * ((v - 0.5) ** 2).mean()
            if step == 0:
                loss_p0 = float(lp.item())
            lp.backward()
            opt_p.step()
        self.assertLess(float(lp.item()), loss_p0 * 0.6, 'Policy v2 failed to overfit 2-sample batch')

        opt_v = torch.optim.AdamW(v192.parameters(), lr=1e-3)
        win_t = torch.tensor([1.0, 0.0], dtype=torch.float32)
        aux_t = torch.zeros((2, AUX_V2_TARGET_DIM), dtype=torch.float32)
        aux_t[0, 0] = 2.0 / 6.0
        aux_t[0, 8] = 0.5
        aux_t[1, 8] = -0.5
        aux_m = torch.ones((2, AUX_V2_TARGET_DIM), dtype=torch.float32)
        aux_m[1, 2] = 0.0  # verify per-item masking works cleanly
        v192.train()
        loss_v0 = None
        stats_v = {}
        for step in range(30):
            opt_v.zero_grad()
            w_logit, a_raw = v192.forward_heads(batch)
            lv, stats_v = compute_value_v2_loss(w_logit, a_raw, win_t, aux_targets=aux_t, aux_masks=aux_m)
            if step == 0:
                loss_v0 = float(lv.item())
            lv.backward()
            opt_v.step()
        self.assertLess(stats_v['win_loss'], 0.25, f'ValueNet v2 win_loss failed to converge: {stats_v}')
        self.assertLess(float(lv.item()), loss_v0 * 0.45, f'ValueNet v2 total loss failed to drop: {loss_v0} -> {lv.item()}')

        # Anti-saturation fusion monotonicity & safety (never clips to +-1.0)
        win_v_t = torch.tensor([-0.96, -0.96], dtype=torch.float32)
        aux_fight = torch.zeros((2, AUX_V2_TARGET_DIM), dtype=torch.float32)
        aux_fight[0, 0] = 2.0 / 6.0  # fighting line takes 2 prizes next turn
        aux_fight[0, 8] = -0.2       # closer final margin
        aux_fight[1, 8] = -0.9       # passive throw
        fused = fuse_anti_saturation_value(win_v_t, aux_fight, beta_normal=0.04, beta_behind=0.12)
        self.assertGreater(float(fused[0].item()), float(fused[1].item()) + 0.02)
        self.assertTrue(bool(((fused > -0.999) & (fused < 0.999)).all().item()))

    # ------------------------------------------------------------------
    # Additive +150 New-Card Migration Test (<= 1e-5 max abs diff)
    # ------------------------------------------------------------------
    def test_additive_150_new_cards_migration_lossless(self):
        new_catalog = copy.deepcopy(self.catalog)
        for i in range(150):
            kind = ('pokemon', 'item', 'supporter', 'tool', 'energy')[i % 5]
            ck = f'futureSetCard_{i:03d}'
            if kind == 'pokemon':
                new_catalog['cards'][ck] = {
                    'name': f'未来宝可梦{i}',
                    'kind': 'pokemon',
                    'stage': i % 3,
                    'hp': 70 + (i % 6) * 40,
                    'type': ['R', 'P', 'W', 'L', 'D', 'M', 'G', 'F', 'C'][i % 9],
                    'retreat': i % 3,
                    'ex': (i % 4 == 0),
                    'attacks': [{'name': f'未来招式{i}', 'cost': 'CC', 'damage': 60 + (i % 4) * 30, 'effect': f'newAtkEff_{i % 7}'}],
                    'ability': {'name': f'未来特性{i}', 'effect': f'newAbEff_{i % 5}', 'text': '每回合1次'} if i % 3 == 0 else None,
                }
            elif kind == 'energy':
                new_catalog['cards'][ck] = {'name': f'未来能量{i}', 'kind': 'energy', 'basic': False, 'energyType': 'C', 'text': '特殊能量'}
            else:
                new_catalog['cards'][ck] = {'name': f'未来训练家{i}', 'kind': kind, 'effect': f'newTrEff_{i % 6}', 'text': '从牌库选择1张牌'}

        new_enc = EncoderV9(new_catalog)
        self.assertEqual(new_enc.num_cards, self.encoder.num_cards + 150)

        old_pol = build_v2_policy(self.encoder, tier='tier_b_224').eval()
        old_val = build_v2_value_net(self.encoder, tier='tier_b_224').eval()
        new_pol = build_v2_policy(new_enc, tier='tier_b_224').eval()
        new_val = build_v2_value_net(new_enc, tier='tier_b_224').eval()

        migrate_v2_state_dict(old_pol.state_dict(), self.encoder, new_enc, new_pol)
        migrate_v2_state_dict(old_val.state_dict(), self.encoder, new_enc, new_val)

        seat = int(self.base_pkt['player'])
        mem_old = PublicMemoryTracker(seat, self.catalog)
        mem_new = PublicMemoryTracker(seat, new_catalog)
        mem_old.observe(self.base_pkt)
        mem_new.observe(self.base_pkt)
        e_old = self.encoder.encode(self.base_pkt, ChoiceController(self.base_pkt, allow_concede=False), PolicyHistory({}), memory=mem_old)
        e_new = new_enc.encode(self.base_pkt, ChoiceController(self.base_pkt, allow_concede=False), PolicyHistory({}), memory=mem_new)

        b_old = collate_v9([e_old], 'cpu')
        b_new = collate_v9([e_new], 'cpu')
        with torch.no_grad():
            d_old, vp_old = old_pol(b_old)
            d_new, vp_new = new_pol(b_new)
            wl_old, ar_old = old_val.forward_heads(b_old)
            wl_new, ar_new = new_val.forward_heads(b_new)
            aux_old = old_val.decode_aux(ar_old)
            aux_new = new_val.decode_aux(ar_new)

        prob_diff = float((d_old.probs - d_new.probs).abs().max().item())
        vp_diff = float((vp_old - vp_new).abs().max().item())
        wl_diff = float((wl_old - wl_new).abs().max().item())
        aux_diff = float((aux_old - aux_new).abs().max().item())
        self.assertLessEqual(prob_diff, 1e-5, f'Migrated policy probs drifted: {prob_diff}')
        self.assertLessEqual(vp_diff, 1e-5, f'Migrated policy value drifted: {vp_diff}')
        self.assertLessEqual(wl_diff, 1e-5, f'Migrated ValueNet win logit drifted: {wl_diff}')
        self.assertLessEqual(aux_diff, 1e-5, f'Migrated ValueNet 10-dim aux drifted: {aux_diff}')

        # Verify migrated models also handle newly added cards cleanly
        pkt_new_card = copy.deepcopy(self.base_pkt)
        pkt_new_card['observation']['state']['players'][seat]['hand'].append({'id': 'fc0', 'key': 'futureSetCard_000'})
        e_fc = new_enc.encode(pkt_new_card, ChoiceController(pkt_new_card, allow_concede=False), PolicyHistory({}), memory=mem_new)
        b_fc = collate_v9([e_fc], 'cpu')
        with torch.no_grad():
            d_fc, vp_fc = new_pol(b_fc)
            v_fc = new_val.predict_value(b_fc)
        self.assertTrue(torch.isfinite(d_fc.probs).all())
        self.assertTrue(torch.isfinite(vp_fc).all())
        self.assertTrue(torch.isfinite(v_fc).all())

    # ------------------------------------------------------------------
    # Fail-Loud Checkpoint Loader Test
    # ------------------------------------------------------------------
    def test_fail_loud_v2_checkpoint_loaders(self):
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'pol.pt'
            v_path = Path(td) / 'val.pt'
            bad_path = Path(td) / 'corrupt.pt'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')
            save_v2_value_checkpoint(v_path, val, self.encoder, tier='tier_a_192')
            bad_path.write_bytes(b'not a valid torch checkpoint')

            # Valid loads succeed
            pol2, _ = load_v2_policy_checkpoint(p_path, self.encoder, device='cpu')
            val2, _ = load_v2_value_checkpoint(v_path, self.encoder, device='cpu')
            self.assertEqual(count_trainable_params(pol), count_trainable_params(pol2))
            self.assertEqual(count_trainable_params(val), count_trainable_params(val2))

            # Missing / corrupted / mismatched ValueNet MUST raise V2CheckpointLoadError!
            with self.assertRaises(V2CheckpointLoadError):
                load_v2_value_checkpoint(Path(td) / 'missing.pt', self.encoder)
            with self.assertRaises(V2CheckpointLoadError):
                load_v2_value_checkpoint(bad_path, self.encoder)
            with self.assertRaises(V2CheckpointLoadError):
                load_v2_value_checkpoint(p_path, self.encoder)  # wrong kind!
            with self.assertRaises(V2CheckpointLoadError):
                load_v2_policy_checkpoint(v_path, self.encoder)  # wrong kind!

    # ------------------------------------------------------------------
    # Two-Stage Timed IS-MCTS Safety Test
    # ------------------------------------------------------------------
    def test_two_stage_timed_search_safety_and_zero_slot_leak(self):
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            seat = int(self.base_pkt['player'])
            mem = PublicMemoryTracker(seat, self.catalog)
            mem.observe(self.base_pkt)
            ctrl = ChoiceController(self.base_pkt, allow_concede=False)
            enc = self.encoder.encode(self.base_pkt, ctrl, PolicyHistory({}), memory=mem)
            with torch.no_grad():
                dist, rv = pol(collate_v9([enc], 'cpu'))
                prior = dist.probs[0].cpu().numpy()

            # Very tight budget forces anytime early-stop -> MUST still return legal action with 0 failed branches & 0 slot leaks
            tight_cfg = SearchConfig(
                worlds=3, top_k=3, search_depth=3, turn_horizon=2, max_sim_steps=64,
                skip_prior_threshold=1.01,
                step_time_budget_ms=80.0,
                endgame_time_budget_ms=80.0,
                time_safety_margin_ms=25.0,
            )
            searcher = GumbelISSearcher(
                self.encoder, pol, 'cpu', tight_cfg,
                value_eval_fn=lambda b: val.predict_value(b),
            )
            senv.belief_create('timed_t', seat, self.base_pkt['observation']['state']['players'][seat].get('deckList'))
            senv.belief_observe('timed_t', self.base_pkt)
            res = searcher.search_one(SearchRequest(
                game_id='timed', packet=self.base_pkt, encoded=enc, prior_probs=prior,
                root_value=float(rv.item()), search_env=senv, seed=42,
                tracker_id='timed_t', public_memory=mem,
            ))
            self.assertTrue(bool(enc.mask[res.action_index]), 'Timed search must return a legal action')
            self.assertAlmostEqual(float(res.improved_probs.sum()), 1.0, places=4)
            self.assertEqual(res.failed_branches, 0, 'Timed early-stop must NEVER mark unfinished branches as failed!')
            self.assertGreater(res.elapsed_ms, 0.0)
            self.assertEqual(senv.release_slots([])['activeSlots'], 0, 'All SearchEnv slots must be released after timeout!')


if __name__ == '__main__':
    unittest.main()
