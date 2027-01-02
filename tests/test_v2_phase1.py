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

    # ------------------------------------------------------------------
    # Variable-Count Choice Search (Damage Amount `plans` + Public Recovery)
    # ------------------------------------------------------------------
    def test_variable_count_damage_amount_and_recovery_search(self):
        from training.rl.is_mcts import canonical_action_signature
        from training.stage10_tactical_probes import _advance_setup

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        cfg = SearchConfig(
            worlds=2, top_k=4, search_depth=1, turn_horizon=1, max_sim_steps=18,
            choice_scope='board_hand_deck', search_choices=True,
        )
        searcher = GumbelISSearcher(
            self.encoder, pol, 'cpu', cfg,
            value_eval_fn=lambda b: val.predict_value(b),
        )

        def _mk_mon(mid, keys, energies=None):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(energies or [])],
                'damage': 0, 'tool': None, 'status': None, 'turnPlayed': 1,
            }

        # 1. Damage-scaling hand-energy discard (`Token('amount', k)`): 2 prizes, 210 HP Fez, 5 energies in hand.
        # Even with adversarial 99.5% prior on amount=0, search MUST run (fb=0), find lethal amount=5 (Q=1.0),
        # flip to amount=5, and keep planned_choice_option_sigs=None!
        base_g = _advance_setup(self.env, ['preset-gholdengo', 'preset-selfdestruct-dragapult'], seed=42, first=0)
        vis_g = copy.deepcopy(base_g['observation']['state'])
        vis_g['turn'] = 10; vis_g['current'] = 0; vis_g['stadium'] = None
        p0, p1 = vis_g['players'][0], vis_g['players'][1]
        p0['turns'] = 5; p1['turns'] = 5
        p0['active'] = _mk_mon('m_ghold', ['gimmighoul', 'gholdengo'], ['metal'])
        p0['bench'] = [_mk_mon('m_ghold2', ['gimmighoul', 'gholdengo'], [])]
        p0['hand'] = [{'id': f'he_{i}', 'key': k} for i, k in enumerate(['metal', 'metal', 'fire', 'fire', 'grass', 'water'])]
        p0['discard'] = [{'id': f'dis0_{i}', 'key': 'nest'} for i in range(2)]
        p0['prizes'] = [{'hidden': True} for _ in range(2)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - len(p0['hand']) - 2 - 2 - 5)]
        p0['energyAttached'] = True; p0['supporterUsed'] = True; p0['retreated'] = False
        p1['active'] = _mk_mon('o_fez', ['fezCSV8'], ['fire'])
        p1['bench'] = [_mk_mon('o_b1', ['dreepyM2b', 'drakloakM2b'], ['fire'])]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(2)]
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 2 - 5)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'g0', 'visibleState': vis_g, 'seat': 0, 'seed': 701}])[0]['packet']
            atk_c = next(c for c in pkt0['decision']['candidates'] if c['action']['type'] == 'attack' and c['action']['index'] == 0)
            tx_root = {
                'visibleState': pkt0['observation']['state'],
                'knownDeckTop': pkt0['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(atk_c['action']),
                'prefixSelections': [],
            }
            pkt1 = senv.batch_step([{'slotId': 'g0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': atk_c['id']}}])[0]['transition']
            ctrl = ChoiceController(pkt1, allow_concede=False)
            mem = PublicMemoryTracker(0, self.catalog, own_deck_list=vis_g['players'][0]['deckList'])
            mem.observe(pkt0); mem.observe(pkt1)
            enc = self.encoder.encode(pkt1, ctrl, PolicyHistory({}), memory=mem)
            toks, _ = ctrl.menu()
            bad_prior = np.full(len(enc.mask), 0.001, dtype=np.float32)
            bad_prior[0] = 0.995
            bad_prior *= enc.mask
            bad_prior /= bad_prior.sum()
            senv.belief_create('tg', 0, vis_g['players'][0]['deckList'])
            senv.belief_observe('tg', pkt0); senv.belief_observe('tg', pkt1)
            res = searcher.search_one(SearchRequest(
                game_id='ghold_amt', packet=pkt1, encoded=enc, prior_probs=bad_prior,
                root_value=0.0, search_env=senv, seed=88, tracker_id='tg',
                controller=ctrl, tx_root=tx_root, public_memory=mem,
            ))
            self.assertTrue(res.searched, 'Damage-amount menu must NEVER skip search!')
            self.assertTrue(res.flipped_top1, 'Search must flip away from 99.5% amount=0 to lethal KO!')
            self.assertEqual(res.failed_branches, 0)
            self.assertEqual(toks[res.action_index].kind, 'amount')
            self.assertEqual(toks[res.action_index].index, 5, 'Minimum exact KO count for 210 HP Fez is 5 (250 dmg)!')
            self.assertIsNone(res.planned_choice_option_sigs, 'Amount token must NOT populate planned_choice_option_sigs!')
            self.assertEqual(senv.release_slots(['g0'])['activeSlots'], 0)

        # 2. Variable-count public recovery (`min=1, max=3` Super Rod): must search distinct 3-card subsets with 0 failed branches.
        base_r = _advance_setup(self.env, ['preset-fire', 'preset-selfdestruct-dragapult'], seed=44, first=0)
        vis_r = copy.deepcopy(base_r['observation']['state'])
        vis_r['turn'] = 8; vis_r['current'] = 0; vis_r['stadium'] = None
        r0, r1 = vis_r['players'][0], vis_r['players'][1]
        r0['turns'] = 4; r1['turns'] = 4
        r0['active'] = _mk_mon('m_zard', ['charmander', 'charmeleon', 'charizard'], ['fire', 'fire'])
        r0['bench'] = []
        r0['hand'] = [{'id': 'h_rod', 'key': 'rod'}]
        r0['discard'] = [
            {'id': 'dis_e1', 'key': 'fire'}, {'id': 'dis_e2', 'key': 'fire'},
            {'id': 'dis_z', 'key': 'charizard'}, {'id': 'dis_p', 'key': 'pidgeot'},
        ]
        r0['prizes'] = [{'hidden': True} for _ in range(3)]
        r0['deck'] = [{'hidden': True} for _ in range(60 - 1 - 4 - 3 - 5)]
        r0['energyAttached'] = True; r0['supporterUsed'] = True; r0['retreated'] = False
        r1['active'] = _mk_mon('o_fez', ['fezCSV8'], ['fire'])
        r1['bench'] = [_mk_mon('o_b1', ['dreepyM2b'], [])]
        r1['hand'] = [{'hidden': True} for _ in range(4)]; r1['discard'] = []
        r1['prizes'] = [{'hidden': True} for _ in range(3)]
        r1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 3 - 3)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt_r0 = senv.determinize_many([{'slotId': 'r0', 'visibleState': vis_r, 'seat': 0, 'seed': 702}])[0]['packet']
            rod_c = next(c for c in pkt_r0['decision']['candidates'] if c['action']['type'] == 'play')
            tx_r = {
                'visibleState': pkt_r0['observation']['state'],
                'knownDeckTop': pkt_r0['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(rod_c['action']),
                'prefixSelections': [],
            }
            pkt_r1 = senv.batch_step([{'slotId': 'r0', 'selection': {'decisionId': pkt_r0['decision']['id'], 'actionId': rod_c['id']}}])[0]['transition']
            ctrl_r = ChoiceController(pkt_r1, allow_concede=False)
            mem_r = PublicMemoryTracker(0, self.catalog, own_deck_list=vis_r['players'][0]['deckList'])
            mem_r.observe(pkt_r0); mem_r.observe(pkt_r1)
            enc_r = self.encoder.encode(pkt_r1, ctrl_r, PolicyHistory({}), memory=mem_r)
            unif_p = np.where(enc_r.mask, 1.0, 0.0).astype(np.float32)
            unif_p /= unif_p.sum()
            senv.belief_create('tr', 0, vis_r['players'][0]['deckList'])
            senv.belief_observe('tr', pkt_r0); senv.belief_observe('tr', pkt_r1)
            res_r = searcher.search_one(SearchRequest(
                game_id='rod_rec', packet=pkt_r1, encoded=enc_r, prior_probs=unif_p,
                root_value=0.0, search_env=senv, seed=89, tracker_id='tr',
                controller=ctrl_r, tx_root=tx_r, public_memory=mem_r,
            ))
            self.assertTrue(res_r.searched, 'Multi-pick public recovery (Super Rod min=1 max=3) must search!')
            self.assertEqual(res_r.failed_branches, 0)
            self.assertEqual(len(res_r.planned_choice_option_sigs or []), 2)
            self.assertEqual(senv.release_slots(['r0'])['activeSlots'], 0)

    # ------------------------------------------------------------------
    # Endgame Retreat / Switch-In Prize-Liability Guard Test
    # ------------------------------------------------------------------
    def test_endgame_retreat_switch_in_never_skips_mixed_prize_bench(self):
        from training.rl.is_mcts import _select_choice_candidates
        from training.stage10_tactical_probes import _advance_setup

        cfg = SearchConfig(
            worlds=2, top_k=2, search_depth=1, turn_horizon=1, max_sim_steps=12,
            choice_scope='board_hand_deck', search_choices=True,
            choice_skip_prior_threshold=0.90,
        )
        base = _advance_setup(self.env, ['preset-gardevoir', 'preset-fire'], seed=45, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 10; vis['current'] = 0; vis['stadium'] = None
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 5; p1['turns'] = 5
        p0['active'] = {
            'id': 'm_kirlia',
            'stack': [{'id': 'k0', 'key': 'ralts'}, {'id': 'k1', 'key': 'kirlia'}],
            'energies': [{'id': 'ke0', 'key': 'psychic'}],
            'damage': 0, 'tool': None, 'status': None, 'turnPlayed': 1,
        }
        p0['bench'] = [
            {
                'id': 'm_gard',
                'stack': [{'id': 'g0', 'key': 'ralts'}, {'id': 'g1', 'key': 'gardevoir'}],
                'energies': [{'id': 'ge0', 'key': 'psychic'}],
                'damage': 240, 'tool': None, 'status': None, 'turnPlayed': 1,
            },
            {
                'id': 'm_frill',
                'stack': [{'id': 'f0', 'key': 'frillish'}],
                'energies': [], 'damage': 0, 'tool': None, 'status': None, 'turnPlayed': 1,
            },
        ]
        p0['hand'] = []; p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(4)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 4 - 7)]
        p0['energyAttached'] = True; p0['supporterUsed'] = True; p0['retreated'] = False
        p1['active'] = {
            'id': 'o_zard',
            'stack': [{'id': 'oz0', 'key': 'charmander'}, {'id': 'oz1', 'key': 'charizard'}],
            'energies': [{'id': 'oe0', 'key': 'fire'}, {'id': 'oe1', 'key': 'fire'}],
            'damage': 0, 'tool': None, 'status': None, 'turnPlayed': 1,
        }
        p1['bench'] = []
        p1['hand'] = [{'hidden': True} for _ in range(3)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(2)]  # opp has <=2 prizes left!
        p1['deck'] = [{'hidden': True} for _ in range(60 - 3 - 2 - 4)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'sw0', 'visibleState': vis, 'seat': 0, 'seed': 705}])[0]['packet']
            ret_c = next(c for c in pkt0['decision']['candidates'] if c['action']['type'] == 'retreat')
            pkt1 = senv.batch_step([{'slotId': 'sw0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': ret_c['id']}}])[0]['transition']
            # Pay 1-energy retreat cost first if prompted
            if pkt1['decision']['kind'] == 'choice' and 'mon' not in pkt1['decision']['choice']['options'][0]:
                o0 = pkt1['decision']['choice']['options'][0]['id']
                pkt1 = senv.batch_step([{'slotId': 'sw0', 'selection': {'decisionId': pkt1['decision']['id'], 'operation': 'select', 'ids': [o0]}}])[0]['transition']
            ctrl = ChoiceController(pkt1, allow_concede=False)
            enc = self.encoder.encode(pkt1, ctrl, PolicyHistory({}))
            toks, _ = ctrl.menu()
            # Force 95% raw prior on damaged 2-prize gardevoir (> 0.90 base skip threshold)
            gard_i = next(
                i for i, t in enumerate(toks)
                if t.kind == 'option' and ((pkt1['decision']['choice']['options'][t.index].get('mon') or {}).get('id') == 'm_gard')
            )
            fake_p = np.full(len(enc.mask), 0.01, dtype=np.float32)
            fake_p[gard_i] = 0.95
            fake_p *= enc.mask
            fake_p /= fake_p.sum()
            entries = _select_choice_candidates(pkt1, ctrl, enc, fake_p, cfg, catalog=self.catalog)
            self.assertEqual(len(entries), 2, 'Endgame mixed-prize retreat target must NOT skip at 95% prior!')
            entry_mids = {(sem.get('optionSigs') or [{}])[-1].get('monId') for _, sem in entries}
            self.assertEqual(entry_mids, {'m_gard', 'm_frill'})
            self.assertEqual(senv.release_slots(['sw0'])['activeSlots'], 0)

    # ------------------------------------------------------------------
    # Endgame / Attack-Unlock Energy-Transfer Guard Test
    # ------------------------------------------------------------------
    def test_energy_dest_unlock_attacker_never_skips_high_prior(self):
        from training.rl.is_mcts import _select_choice_candidates
        from training.stage10_tactical_probes import _advance_setup

        cfg = SearchConfig(
            worlds=2, top_k=2, search_depth=1, turn_horizon=1, max_sim_steps=12,
            choice_scope='board_hand_deck', search_choices=True,
            choice_top_k=2, choice_skip_prior_threshold=0.85,
        )
        base = _advance_setup(self.env, ['preset-raging-bolt', 'preset-joltik'], seed=42, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 9; vis['current'] = 0; vis['stadium'] = None
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 5; p1['turns'] = 4

        def _mk(mid, keys, ens=None, dmg=0):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(ens or [])],
                'damage': dmg, 'tool': None, 'status': None, 'turnPlayed': 1,
            }

        p0['active'] = _mk('m_oger', ['ogerpon'], ['grass', 'grass'], dmg=160)
        p0['bench'] = [
            _mk('m_slither', ['slitherWing'], ['fighting']),
            _mk('m_blood', ['bloodmoon95'], []),
            _mk('m_latias', ['latias'], []),
            _mk('m_noct', ['hoothoot', 'noctowl'], []),
        ]
        p0['hand'] = [{'id': 'h_esw', 'key': 'energySwitch'}]
        p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(2)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 1 - 2 - 9)]
        p0['energyAttached'] = True; p0['supporterUsed'] = True; p0['retreated'] = False
        p1['active'] = _mk('o_mir', ['miraidon'], ['lightning', 'lightning'])
        p1['bench'] = [_mk('o_hands', ['ironHands'], ['lightning', 'lightning'])]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(2)]  # opp took 4 -> Blood Moon costs 1!
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 2 - 6)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'es0', 'visibleState': vis, 'seat': 0, 'seed': 706}])[0]['packet']
            esw_c = next(c for c in pkt0['decision']['candidates'] if c['action']['type'] == 'play')
            pkt1 = senv.batch_step([{'slotId': 'es0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': esw_c['id']}}])[0]['transition']
            pkt2 = senv.batch_step([{'slotId': 'es0', 'selection': {'decisionId': pkt1['decision']['id'], 'operation': 'select', 'ids': ['o0']}}])[0]['transition']
            ctrl = ChoiceController(pkt2, allow_concede=False)
            enc = self.encoder.encode(pkt2, ctrl, PolicyHistory({}))
            toks, _ = ctrl.menu()
            opts = pkt2['decision']['choice']['options']
            oger_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'm_oger')
            latias_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'm_latias')
            blood_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'm_blood')
            # Force 88% on ogerpon (> 0.85 skip), 8% on latias, and only 1% on bloodmoon (outside top-2!)
            fake_p = np.full(len(enc.mask), 0.005, dtype=np.float32)
            fake_p[oger_i] = 0.88
            fake_p[latias_i] = 0.08
            fake_p[blood_i] = 0.01
            fake_p *= enc.mask
            fake_p /= fake_p.sum()
            entries = _select_choice_candidates(pkt2, ctrl, enc, fake_p, cfg, catalog=self.catalog)
            entry_mids = {(sem.get('optionSigs') or [{}])[-1].get('monId') for _, sem in entries}
            self.assertIn('m_oger', entry_mids)
            self.assertIn('m_blood', entry_mids, '0->1 high-damage attacker (Bloodmoon) must bypass 0.85 skip & be included!')
            self.assertEqual(senv.release_slots(['es0'])['activeSlots'], 0)

    # ------------------------------------------------------------------
    # V2.2 Pipeline Upgrades: Weighted Sampling, Full ExIt Config, Parallel ValueNet
    # ------------------------------------------------------------------
    def test_v22_weighted_sampling_full_exit_config_and_parallel_value_collect(self):
        import random
        from training.v2.common import compute_calibration_metrics, parse_deck_weights, sample_deck_pair
        from training.v2.exit_v2 import build_default_exit_search_config
        from training.v2.value_v2 import collect_value_v2_dataset_parallel

        # 1. Weighted deck sampling favors higher weights while respecting mirror_prob
        decks = ['preset-gholdengo', 'preset-froslass', 'preset-joltik']
        w = parse_deck_weights('preset-gholdengo=5.0,preset-froslass=1.0,preset-joltik=1.0', decks)
        self.assertEqual(w['preset-gholdengo'], 5.0)
        rng = random.Random(123)
        draws = [sample_deck_pair(rng, decks, mirror_prob=0.20, deck_weights=w) for _ in range(1000)]
        g_first = sum(1 for d0, _ in draws if d0 == 'preset-gholdengo')
        self.assertGreater(g_first, 600, f'Expected weighted preset-gholdengo >600/1000, got {g_first}')
        mirrors = sum(1 for d0, d1 in draws if d0 == d1)
        self.assertGreater(mirrors, 140)
        self.assertLess(mirrors, 270)

        # 2. Timed ExIt search config MUST NEVER downgrade to worlds=2 / depth=1!
        scfg_timed = build_default_exit_search_config(step_time_budget_ms=1800.0, endgame_time_budget_ms=4500.0)
        self.assertEqual(scfg_timed.worlds, 3)
        self.assertEqual(scfg_timed.top_k, 3)
        self.assertEqual(scfg_timed.search_depth, 3)
        self.assertEqual(scfg_timed.turn_horizon, 2)
        self.assertEqual(scfg_timed.max_sim_steps, 64)
        self.assertEqual(scfg_timed.step_time_budget_ms, 1800.0)
        self.assertEqual(scfg_timed.endgame_time_budget_ms, 4500.0)

        # 3. Calibration metrics report extreme overconfidence rate
        cal = compute_calibration_metrics(np.array([0.01, 0.99, 0.50, 0.60]), np.array([0.0, 1.0, 1.0, 1.0]))
        self.assertAlmostEqual(cal['extreme_rate'], 0.5, places=4)

        # 4. Multiprocess ValueNet collection merges shards with unique non-overlapping episodes
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'pol.pt'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')
            ds = collect_value_v2_dataset_parallel(
                policy_checkpoint=p_path,
                games=4,
                workers=2,
                envs_per_worker=1,
                deck_spec='preset-fire,preset-joltik',
                deck_weights='preset-fire=2.0,preset-joltik=1.0',
                v1_opponent_path=None,
                v1_mix_ratio=0.0,
                max_steps=80,
                max_turns=25,
                device='cpu',
                seed=777,
                work_dir=Path(td) / 'val_work',
            )
            self.assertEqual(ds['stats']['games'], 4)
            self.assertEqual(ds['stats']['workers'], 2)
            tr_eps = {s.episode_id for s in ds['train']}
            va_eps = {s.episode_id for s in ds['val']}
            self.assertEqual(len(tr_eps & va_eps), 0, 'Train and val episodes must never overlap!')

    # ------------------------------------------------------------------
    # V2.3 Upgrades: Symmetric Cross-Matchup Eval + Long-Horizon Unleashed League PPO
    # ------------------------------------------------------------------
    def test_v23_symmetric_cross_matchup_eval(self):
        from training.v2.common import PRESET_11_DECKS, load_deck_pool
        from training.v2.eval_v2 import CORE_CROSS_MATCHUPS, resolve_cross_matchups, run_paired_duel

        deck_ids, deck_specs = load_deck_pool('all19')
        core = resolve_cross_matchups('core', deck_ids, deck_specs)
        self.assertEqual(len(core), len(CORE_CROSS_MATCHUPS))
        covered = {d for pair in core for d in pair}
        self.assertEqual(covered, set(PRESET_11_DECKS), 'CORE_CROSS_MATCHUPS must cover all 11 preset decks!')
        self.assertEqual(
            resolve_cross_matchups('preset-fire:preset-dragapult,preset-fire:preset-dragapult', deck_ids, deck_specs),
            [('preset-fire', 'preset-dragapult')],
        )
        with self.assertRaises(ValueError):
            resolve_cross_matchups('preset-fire:preset-fire', deck_ids, deck_specs)

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'pol.pt'
            out_json = Path(td) / 'eval_both.json'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')
            rep = run_paired_duel(
                cand_policy=p_path,
                cand_version='v2',
                opp_policy=p_path,
                opp_version='v2',
                eval_mode='both',
                decks='preset-fire,preset-dragapult',
                cross_matchups='preset-fire:preset-dragapult',
                pairs_per_deck=1,
                workers=2,
                max_steps=30,
                max_turns=10,
                use_search=False,
                out_path=out_json,
                device='cpu',
                seed=901,
            )
            self.assertEqual(rep['evalMode'], 'both')
            # 2 mirrors * 2 games + 1 cross * 4 symmetric games = 8 total games
            self.assertEqual(rep['games'], 8)
            self.assertEqual(set(rep['byDeck'].keys()), {'preset-fire', 'preset-dragapult'})
            self.assertIn('preset-fire__vs__preset-dragapult', rep['byMatchup'])
            m_rep = rep['byMatchup']['preset-fire__vs__preset-dragapult']
            self.assertEqual(m_rep['games'], 4)
            self.assertEqual(m_rep['candAsA']['games'], 2)
            self.assertEqual(m_rep['candAsB']['games'], 2)
            self.assertEqual(rep['byDeckPlayed']['preset-fire']['games'], 4)
            self.assertEqual(rep['byDeckPlayed']['preset-dragapult']['games'], 4)
            self.assertTrue(out_json.is_file())

    def test_v23_long_horizon_unleashed_ppo(self):
        from training.v2.ppo_v2 import _compute_gae, run_ppo_v2

        # 1. Verify long-horizon credit retention over 60 steps
        rews = [0.0] * 60 + [1.0]
        vals = [0.0] * 61
        dones = [False] * 60 + [True]
        adv_old, _ = _compute_gae(rews, vals, dones, 0.0, gamma=0.99, gae_lambda=0.95)
        adv_new, _ = _compute_gae(rews, vals, dones, 0.0, gamma=0.999, gae_lambda=0.985)
        self.assertLess(float(adv_old[0]), 0.03)
        self.assertGreater(float(adv_new[0]), 0.35)

        # 2. Verify critic_warmup strictly freezes ALL shared trunk + actor params bit-for-bit!
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        orig_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'init.pt'
            out_dir = Path(td) / 'ppo_v23'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')
            summary = run_ppo_v2(
                init_checkpoint=p_path,
                ref_v2_opponent_path=p_path,
                v1_anchor_path=None,
                output_dir=out_dir,
                tier='tier_a_192',
                decks='preset-fire,preset-dragapult',
                deck_weights='preset-fire=3.0,preset-dragapult=2.0',
                mirror_prob=0.10,
                envs=2,
                total_steps=256,
                rollout_steps=128,
                epochs=1,
                minibatch_size=64,
                critic_warmup_steps=128,
                gamma=0.999,
                gae_lambda=0.985,
                anchor_kl_coef=0.0,
                self_play_ratio=0.50,
                snapshot_ratio=0.25,
                ref_v2_ratio=0.25,
                v1_ratio=0.0,
                checkpoint_every=1,
                max_steps=30,
                max_turns=10,
                device='cpu',
                seed=902,
            )
            self.assertEqual(summary['config']['gamma'], 0.999)
            self.assertEqual(summary['config']['gaeLambda'], 0.985)
            self.assertEqual(summary['config']['mirrorProb'], 0.10)
            self.assertEqual(summary['config']['anchorKlCoef'], 0.0)
            self.assertTrue(summary['config']['weighted'])
            self.assertGreater(summary['config']['refV2Ratio'], 0.0)
            self.assertTrue((out_dir / 'best.pt').is_file())
            self.assertTrue((out_dir / 'latest.pt').is_file())
            self.assertTrue((out_dir / 'summary.json').is_file())
            # Update 1 was critic_only: ALL non-critic params must be bit-for-bit unchanged!
            u1_sd = torch.load(out_dir / 'updates' / 'u0001.pt', map_location='cpu', weights_only=False)['model']
            for k, orig_t in orig_sd.items():
                if not (k == 'critic' or k.startswith('critic.')):
                    self.assertTrue(torch.equal(u1_sd[k], orig_t), f'Non-critic param {k} drifted during critic warmup!')
            for row in summary['historyTail']:
                self.assertEqual(row['anchorKl'], 0.0)

    def test_v23_balanced_minibatches_and_atomic_interrupt_resume(self):
        from training.v2.ppo_v2 import _split_minibatches, run_ppo_v2

        # 1. Balanced minibatch splitting eliminates tiny 1..23 sample tail batches
        chunks = _split_minibatches(np.arange(8197), 256)
        self.assertEqual(len(chunks), 32)
        self.assertGreaterEqual(min(len(c) for c in chunks), 256)
        self.assertLessEqual(max(len(c) for c in chunks), 257)
        self.assertEqual(int(sum(len(c) for c in chunks)), 8197)
        self.assertEqual(len(set(np.concatenate(chunks).tolist())), 8197)
        small_chunks = _split_minibatches(np.arange(100), 256)
        self.assertEqual(len(small_chunks), 1)
        self.assertEqual(len(small_chunks[0]), 100)

        # 2. Interrupt + atomic resume preserves update_idx, steps, AdamW state, snap_pool, and pre-batch warmup boundary
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        orig_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'init.pt'
            out_dir = Path(td) / 'ppo_resume'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')

            common_kw = dict(
                init_checkpoint=p_path,
                ref_v2_opponent_path=p_path,
                v1_anchor_path=None,
                output_dir=out_dir,
                tier='tier_a_192',
                decks='preset-fire,preset-dragapult',
                deck_weights='preset-fire=3.0,preset-dragapult=2.0',
                mirror_prob=0.10,
                envs=3,
                rollout_steps=128,
                epochs=1,
                minibatch_size=64,
                critic_warmup_steps=128,
                gamma=0.999,
                gae_lambda=0.985,
                anchor_kl_coef=0.005,
                self_play_ratio=0.50,
                snapshot_ratio=0.25,
                ref_v2_ratio=0.25,
                v1_ratio=0.0,
                snapshot_every=1,
                checkpoint_every=1,
                state_save_every=1,
                resume_if_exists=True,
                max_steps=30,
                max_turns=10,
                device='cpu',
                seed=903,
            )

            # Part 1: stop after update 1 (even if batchSteps > 128, steps_before_batch=0 < 128 => criticOnly=True!)
            s1 = run_ppo_v2(total_steps=128, **common_kw)
            self.assertFalse(s1['config']['resumed'])
            self.assertEqual(s1['updates'], 1)
            self.assertTrue(s1['historyTail'][-1]['criticOnly'], 'Batch starting at step 0 < 128 must be criticOnly!')
            self.assertTrue((out_dir / 'train_state.pt').is_file())
            st1 = torch.load(out_dir / 'train_state.pt', map_location='cpu', weights_only=False)
            self.assertEqual(st1['updateIdx'], 1)
            self.assertEqual(st1['totalCollected'], s1['totalSteps'])
            self.assertGreaterEqual(len(st1['snapPool']), 2)
            self.assertTrue(isinstance(st1['optimizer'], dict) and len(st1['optimizer'].get('state', {})) > 0)

            u1_sd = torch.load(out_dir / 'updates' / 'u0001.pt', map_location='cpu', weights_only=False)['model']
            for k, orig_t in orig_sd.items():
                if not (k == 'critic' or k.startswith('critic.')):
                    self.assertTrue(torch.equal(u1_sd[k], orig_t), f'Non-critic param {k} drifted in update 1!')

            # Simulate crash mid-run: remove summary.json, keep train_state.pt, extend target to 256 steps
            (out_dir / 'summary.json').unlink()
            s2 = run_ppo_v2(total_steps=256, **common_kw)
            self.assertTrue(s2['config']['resumed'])
            self.assertEqual(s2['updates'], 2)
            self.assertGreaterEqual(s2['totalSteps'], 256)
            self.assertEqual([r['update'] for r in s2['historyTail']], [1, 2])
            self.assertTrue(s2['historyTail'][0]['criticOnly'])
            self.assertFalse(s2['historyTail'][1]['criticOnly'])
            self.assertTrue((out_dir / 'updates' / 'u0002.pt').is_file())
            st2 = torch.load(out_dir / 'train_state.pt', map_location='cpu', weights_only=False)
            self.assertEqual(st2['updateIdx'], 2)
            self.assertGreaterEqual(len(st2['snapPool']), 3)

    def test_v23_policy_loop_penalty_real_engine_packet_and_eval_detection(self):
        from collections import deque
        from training.v2.ppo_v2 import _settle_slot_if_done

        # Use the REAL Node.js env.truncate('policy_loop') packet to guard against field-name drift!
        self.env.reset(seed=904, decks=['preset-fire', 'preset-dragapult'], first=0)
        trunc_pkt = self.env.truncate('policy_loop')
        self.assertTrue(trunc_pkt['truncated'])
        self.assertFalse(trunc_pkt['terminated'])
        self.assertEqual((trunc_pkt.get('info') or {}).get('reason'), 'policy_loop')

        # Case 1: learner (seat 0) is the explicit loop offender -> -1.25 penalty & loss recorded; seat 1 gets 0.0
        segs, w_all, w_v1, w_ref = [], deque(maxlen=10), deque(maxlen=10), deque(maxlen=10)
        sl = {
            'pkt': trunc_pkt,
            'learner_seat': 0,
            'opp_kind': 'ref_v2',
            'loop_offender_seat': 0,
            'ep_steps': [[{'reward': 0.0, 'done': False}], [{'reward': 0.0, 'done': False}]],
        }
        self.assertTrue(_settle_slot_if_done(sl, segs, w_all, w_v1, w_ref))
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][0][-1]['reward'], -1.25, places=6)
        self.assertTrue(segs[0][0][-1]['done'])
        self.assertAlmostEqual(segs[1][0][-1]['reward'], 0.0, places=6)
        self.assertEqual(list(w_all), [0.0])
        self.assertEqual(list(w_ref), [0.0])

        # Case 2: fallback via info['reason'] == 'policy_loop' even if loop_offender_seat is None
        offender_seat = int(trunc_pkt['player'])
        segs2, w_all2, w_v12, w_ref2 = [], deque(maxlen=10), deque(maxlen=10), deque(maxlen=10)
        sl2 = {
            'pkt': trunc_pkt,
            'learner_seat': offender_seat,
            'opp_kind': 'v1',
            'ep_steps': [[{'reward': 0.0, 'done': False}], [{'reward': 0.0, 'done': False}]],
        }
        self.assertTrue(_settle_slot_if_done(sl2, segs2, w_all2, w_v12, w_ref2))
        self.assertAlmostEqual(segs2[offender_seat][0][-1]['reward'], -1.25, places=6)
        self.assertAlmostEqual(segs2[1 - offender_seat][0][-1]['reward'], 0.0, places=6)
        self.assertEqual(list(w_v12), [0.0])

        # Case 3: opponent (seat 1) looped -> learner (seat 0) gets 0.0 and is NOT charged a loss
        segs3, w_all3, w_v13, w_ref3 = [], deque(maxlen=10), deque(maxlen=10), deque(maxlen=10)
        sl3 = {
            'pkt': trunc_pkt,
            'learner_seat': 0,
            'opp_kind': 'ref_v2',
            'loop_offender_seat': 1,
            'ep_steps': [[{'reward': 0.0, 'done': False}], [{'reward': 0.0, 'done': False}]],
        }
        self.assertTrue(_settle_slot_if_done(sl3, segs3, w_all3, w_v13, w_ref3))
        self.assertAlmostEqual(segs3[0][0][-1]['reward'], 0.0, places=6)
        self.assertAlmostEqual(segs3[1][0][-1]['reward'], -1.25, places=6)
        self.assertEqual(list(w_ref3), [])

    def test_v23_transaction_joint_path_ppo_cancel_isolation_and_no_centering(self):
        from collections import deque
        from itertools import groupby
        from training.rl.ppo import Transition, scale_advantages
        from training.v2.common import SIM_SESSION_DEFAULTS, V2Session
        from training.v2.ppo_v2 import (
            _finish_tx_records,
            _merge_tiny_tail_tx_batch,
            _settle_slot_if_done_tx,
            run_ppo_v2,
        )

        # 1. Uncentered RMS scaling NEVER shifts bad/neutral moves positive in an all-losing batch
        losing_adv = torch.tensor([-0.80, -0.40, -0.15, 0.0], dtype=torch.float32)
        scaled = scale_advantages(losing_adv)
        self.assertTrue(bool((scaled[:3] < 0.0).all().item()), f'Losing moves became positive: {scaled}')
        self.assertEqual(float(scaled[3].item()), 0.0, 'Neutral 0.0 cancel advantage must stay exact 0.0!')

        # 2. Transaction-level GAE + repeat_joint cancel credit isolation
        #    tx1 (3-step completed) -> tx2 (1st cancel, 0.0) -> tx3 (repeat cancel, -0.06) -> tx4 (1-step completed, lose -1.0)
        r1a = Transition(None, 0, -0.5, 0.10, '1:0'); r1a.token_kind = 'action'; r1a.outcome = 'completed'
        r1b = Transition(None, 1, -0.4, 0.45, '1:0'); r1b.token_kind = 'option'; r1b.outcome = 'completed'
        r1c = Transition(None, 2, -0.3, 0.80, '1:0'); r1c.token_kind = 'option'; r1c.outcome = 'completed'

        r2a = Transition(None, 3, -0.6, 0.20, '1:1'); r2a.token_kind = 'action'; r2a.outcome = 'cancelled'
        r2b = Transition(None, 4, -0.2, 0.20, '1:1'); r2b.token_kind = 'cancel'; r2b.outcome = 'cancelled'

        r3a = Transition(None, 3, -0.6, 0.20, '1:2'); r3a.token_kind = 'action'; r3a.outcome = 'cancelled'
        r3b = Transition(None, 4, -0.2, 0.20, '1:2'); r3b.token_kind = 'cancel'; r3b.outcome = 'cancelled'
        r3b.reward = -0.06

        r4 = Transition(None, 5, -0.1, 0.30, '1:3'); r4.token_kind = 'action'; r4.outcome = 'completed'

        traj = [r1a, r1b, r1c, r2a, r2b, r3a, r3b, r4]
        _finish_tx_records(
            traj,
            terminal_reward=-1.0,
            bootstrap=0.0,
            gamma=0.995,
            gae_lambda=0.95,
            policy_loop=False,
            cancel_credit='repeat_joint',
        )
        groups = [list(g) for _, g in groupby(traj, key=lambda r: r.credit_group)]
        self.assertEqual([len(g) for g in groups], [3, 2, 2, 1])

        # tx1: all 3 substeps share ONE credit_group and ONE advantage computed from root value 0.10 (NOT 0.45/0.80!)
        self.assertTrue(r1a.actor_active and r1b.actor_active and r1c.actor_active)
        self.assertAlmostEqual(r1a.advantage, r1b.advantage, places=6)
        self.assertAlmostEqual(r1a.advantage, r1c.advantage, places=6)
        self.assertAlmostEqual(r1a.advantage, r1a.returns - 0.10, places=6)

        # tx2 (1st reasonable cancel): isolated from -1.0 game loss -> 0.0 advantage on both prefix & cancel!
        self.assertFalse(r2a.actor_active)
        self.assertTrue(r2b.actor_active)
        self.assertAlmostEqual(r2a.advantage, 0.0, places=6)
        self.assertAlmostEqual(r2b.advantage, 0.0, places=6)

        # tx3 (repeat cancel, -0.06): repeat_joint activates BOTH root pos 0 AND cancel step with -0.06 (still isolated from -1.0!)
        self.assertTrue(r3a.actor_active)
        self.assertTrue(r3b.actor_active)
        self.assertAlmostEqual(r3a.advantage, -0.06, places=6)
        self.assertAlmostEqual(r3b.advantage, -0.06, places=6)

        # Tiny tail batch merge keeps whole transactions intact and eliminates < minibatch_size//2 tails
        dummy_groups = [[r1a, r1b, r1c] for _ in range(22)] + [[r4]]  # 66 + 1 = 67 rows, budget=64 -> [63 rows, 4 rows]
        merged = _merge_tiny_tail_tx_batch([[i for i in range(21)], [21, 22]], dummy_groups, 64)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0]), 23)

        # 3. Real engine policy_loop settlement in transaction mode (offender gets -1.25; bystander gets final_view bootstrap)
        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        pkt0 = self.env.reset(seed=905, decks=['preset-fire', 'preset-dragapult'], first=0)
        dl0 = pkt0['observation']['state']['players'][0].get('deckList')
        dl1 = pkt0['observation']['state']['players'][1].get('deckList')
        s0 = V2Session(self.encoder, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0)
        s1 = V2Session(self.encoder, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1)
        enc0, _ = s0.prepare(pkt0)
        trunc_pkt = self.env.truncate('policy_loop')
        tx_off = Transition(enc0, 0, -0.5, 0.15, '99:0'); tx_off.token_kind = 'action'; tx_off.outcome = 'completed'
        tx_bys = Transition(enc0, 0, -0.5, 0.10, '99:1'); tx_bys.token_kind = 'action'; tx_bys.outcome = 'completed'
        settled_loop = []
        w_all, w_v1, w_ref = deque(maxlen=10), deque(maxlen=10), deque(maxlen=10)
        sl_tx = {
            'pkt': trunc_pkt,
            'learner_seat': 0,
            'opp_kind': 'self',
            'loop_offender_seat': 0,
            'sessions': [s0, s1],
            'ep_steps': [[tx_off], [tx_bys]],
            'settled_result_ids': set(),
        }
        self.assertTrue(_settle_slot_if_done_tx(
            0, sl_tx, settled_loop, w_all, w_v1, w_ref,
            env=self.env, model=pol, dev='cpu', amp_dtype=None,
            gamma=0.995, gae_lambda=0.95, cancel_credit='repeat_joint',
        ))
        self.assertEqual(len(settled_loop), 2)
        self.assertAlmostEqual(settled_loop[0].returns, -1.25, places=5)
        # Bystander seat 1 is NOT given -1.25; it bootstraps cleanly from final_view(1) in [-1, 1]
        self.assertGreater(settled_loop[1].returns, -1.01)
        self.assertLess(settled_loop[1].returns, 1.01)
        self.assertEqual(list(w_all), [0.0])

        # 4. End-to-end Transaction-Level Joint-Path PPO run: warmup LR + bit-for-bit actor freeze + multi-step grouping
        orig_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / 'init_tx.pt'
            out_dir = Path(td) / 'ppo_tx'
            save_v2_policy_checkpoint(p_path, pol, self.encoder, tier='tier_a_192')
            summary = run_ppo_v2(
                init_checkpoint=p_path,
                ref_v2_opponent_path=p_path,
                v1_anchor_path=None,
                output_dir=out_dir,
                tier='tier_a_192',
                ppo_mode='transaction',
                cancel_credit='repeat_joint',
                cancel_zero_entropy=True,
                decks='preset-fire,preset-dragapult',
                mirror_prob=0.25,
                envs=2,
                total_steps=256,
                rollout_steps=128,
                epochs=2,
                minibatch_size=64,
                lr=8e-6,
                lr_end=2e-6,
                critic_warmup_steps=128,
                critic_warmup_lr=1.5e-4,
                gamma=0.995,
                gae_lambda=0.95,
                clip_ratio=0.18,
                anchor_kl_coef=0.025,
                target_kl=0.025,
                self_play_ratio=0.50,
                snapshot_ratio=0.25,
                ref_v2_ratio=0.25,
                v1_ratio=0.0,
                checkpoint_every=1,
                state_save_every=1,
                max_steps=60,
                max_turns=15,
                device='cpu',
                seed=906,
            )
            self.assertEqual(summary['config']['ppoMode'], 'transaction')
            self.assertEqual(summary['config']['cancelCredit'], 'repeat_joint')
            self.assertTrue(summary['config']['cancelZeroEntropy'])
            self.assertEqual(summary['updates'], 2)
            r_u1, r_u2 = summary['historyTail'][0], summary['historyTail'][1]
            self.assertTrue(r_u1['criticOnly'])
            self.assertAlmostEqual(r_u1['lr'], 1.5e-4, places=7)
            self.assertFalse(r_u2['criticOnly'])
            self.assertLessEqual(r_u2['lr'], 8e-6)
            self.assertLess(r_u2['transactions'], r_u2['batchSteps'], 'Multi-step choices must group into fewer transactions!')
            self.assertGreater(r_u2['multiStepShare'], 0.0)
            self.assertGreaterEqual(r_u2['approxKl'], 0.0)
            self.assertGreaterEqual(r_u2['anchorKl'], 0.0)

            # Verify Update 1 trained critic.* at 1.5e-4 while keeping ALL non-critic weights bit-for-bit identical!
            u1_sd = torch.load(out_dir / 'updates' / 'u0001.pt', map_location='cpu', weights_only=False)['model']
            critic_changed = False
            for k, orig_t in orig_sd.items():
                if k == 'critic' or k.startswith('critic.'):
                    if not torch.equal(u1_sd[k], orig_t):
                        critic_changed = True
                else:
                    self.assertTrue(torch.equal(u1_sd[k], orig_t), f'Non-critic param {k} drifted during tx critic warmup!')
            self.assertTrue(critic_changed, 'Critic weights must update during critic warmup!')

    def test_opponent_bench_gust_never_skips_high_prior_and_finds_double_ko_lethal(self):
        from training.rl.is_mcts import canonical_action_signature
        from training.stage10_tactical_probes import _advance_setup

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        cfg = SearchConfig(
            worlds=2, top_k=3, search_depth=2, turn_horizon=1, max_sim_steps=24,
            choice_scope='board_hand_deck', search_choices=True,
            choice_top_k=2, choice_skip_prior_threshold=0.85,
        )
        searcher = GumbelISSearcher(
            self.encoder, pol, 'cpu', cfg,
            value_eval_fn=lambda b: val.predict_value(b),
        )

        def _mk(mid, keys, ens=None, dmg=0):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(ens or [])],
                'damage': dmg, 'tool': None, 'status': None, 'turnPlayed': 1,
            }

        # Endgame Counter Catcher (2 prizes vs 1 prize): AI Active Bloodmoon Ursaluna ex (240 dmg, 0-cost at 5 opp prizes taken)
        # vs Opp Active Dragapult ex (320 HP) and Bench [Dragapult ex (320 HP), Munkidori (110 HP, 1 prize), Fezandipiti ex (210 HP, 2 prizes)].
        # Even with 94% adversarial prior on pulling 320-HP Dragapult ex, choice search MUST NOT skip, MUST evaluate all 3 bench
        # targets (even with choice_top_k=2!), and MUST flip to pulling 210-HP 2-prize Fezandipiti ex for immediate +1.00 lethal!
        base = _advance_setup(self.env, ['preset-selfdestruct-dragapult', 'preset-selfdestruct-dragapult'], seed=49, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 13; vis['current'] = 0; vis['stadium'] = None
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 7; p1['turns'] = 6
        draga_key = next(k for k, c in self.catalog['cards'].items() if c.get('name') == '多龙巴鲁托ex')
        cc_key = next(k for k, c in self.catalog['cards'].items() if c.get('name') == '反击捕捉器')
        munk_key = next(k for k, c in self.catalog['cards'].items() if c.get('name') == '愿增猿')
        p0['active'] = _mk('a_blood', ['bloodmoon'], ['psychic'], dmg=60)
        p0['bench'] = [_mk('a_draga', ['dreepyM2b', 'drakloakM2b', draga_key], ['fire', 'psychic'], dmg=50)]
        p0['hand'] = [{'id': 'h_cc', 'key': cc_key}]
        p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(2)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 1 - 2 - 7)]
        p0['energyAttached'] = True; p0['supporterUsed'] = True; p0['retreated'] = False

        p1['active'] = _mk('o_draga1', ['dreepyM2b', 'drakloakM2b', draga_key], ['fire', 'psychic'], dmg=0)
        p1['bench'] = [
            _mk('o_draga2', ['dreepyM2b', 'drakloakM2b', draga_key], ['fire', 'psychic'], dmg=0),
            _mk('o_munk', [munk_key], [], dmg=0),
            _mk('o_fez', ['fezCSV8'], [], dmg=0),
        ]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(1)]
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 1 - 12)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'cc0', 'visibleState': vis, 'seat': 0, 'seed': 713}])[0]['packet']
            cc_c = next(c for c in pkt0['decision']['candidates'] if c['action']['type'] == 'play')
            tx_root = {
                'visibleState': pkt0['observation']['state'],
                'knownDeckTop': pkt0['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(cc_c['action']),
                'prefixSelections': [],
            }
            pkt1 = senv.batch_step([{'slotId': 'cc0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': cc_c['id']}}])[0]['transition']
            ctrl = ChoiceController(pkt1, allow_concede=False)
            mem = PublicMemoryTracker(0, self.catalog, own_deck_list=vis['players'][0]['deckList'])
            mem.observe(pkt0); mem.observe(pkt1)
            enc = self.encoder.encode(pkt1, ctrl, PolicyHistory({}), memory=mem)
            toks, _ = ctrl.menu()
            opts = pkt1['decision']['choice']['options']
            draga2_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'o_draga2')
            munk_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'o_munk')
            fez_i = next(i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['mon']['id'] == 'o_fez')

            # Force 94% raw prior on 320-HP Dragapult ex, 4% on 1-prize Munkidori, and only 2% (3rd place, outside choice_top_k=2!)
            # on 2-prize Fezandipiti ex: verifies BOTH eff_skip=1.01 AND eff_top_k=len(options)!
            bad_p = np.full(len(enc.mask), 0.001, dtype=np.float32)
            bad_p[draga2_i] = 0.94
            bad_p[munk_i] = 0.04
            bad_p[fez_i] = 0.02
            bad_p *= enc.mask
            bad_p /= bad_p.sum()

            senv.belief_create('t_cc', 0, vis['players'][0]['deckList'])
            senv.belief_observe('t_cc', pkt0); senv.belief_observe('t_cc', pkt1)
            res = searcher.search_one(SearchRequest(
                game_id='cc_lethal', packet=pkt1, encoded=enc, prior_probs=bad_p,
                root_value=-0.50, search_env=senv, seed=91, tracker_id='t_cc',
                controller=ctrl, tx_root=tx_root, public_memory=mem,
            ))
            self.assertTrue(res.searched, 'Opponent-bench gust target menu must NEVER skip at 94% raw prior!')
            self.assertEqual(res.failed_branches, 0)
            self.assertTrue(res.flipped_top1, 'Search must flip away from 320-HP Dragapult ex to 1-turn lethal!')
            self.assertEqual(res.action_index, fez_i, 'Must include 3rd-ranked bench option & pull 210-HP 2-prize Fezandipiti ex for +1.00 win!')
            self.assertGreaterEqual(res.chosen_q, 0.99, f'Expected +1.00 lethal Q, got {res.chosen_q}')
            self.assertEqual(senv.release_slots(['cc0'])['activeSlots'], 0)

    def test_active_can_attack_self_switch_never_skips_high_prior_and_finds_lethal(self):
        from training.rl.is_mcts import _cand_displaces_own_active
        from training.stage10_tactical_probes import _advance_setup

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        cfg = SearchConfig(
            worlds=2, top_k=4, search_depth=2, turn_horizon=1, max_sim_steps=24,
            skip_prior_threshold=0.85, choice_scope='board_hand_deck', search_choices=True,
        )
        searcher = GumbelISSearcher(
            self.encoder, pol, 'cpu', cfg,
            value_eval_fn=lambda b: val.predict_value(b),
        )

        def _mk(mid, keys, ens=None, dmg=0, tool=None, born=1, evolved=-1, used=-1):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(ens or [])],
                'damage': dmg,
                'tool': ({'id': f'{mid}_t', 'key': tool} if tool else None),
                'status': None, 'born': born, 'evolved': evolved, 'used': used,
            }

        # Customized Festival Lead deck with Switch added: Active Dipplin has Grass + Brave Bangle +
        # Festival Grounds + 5 bench Pokemon -> double-attack Do the Wave deals (5*20+30)*2 = 260
        # to KO 230-HP Iron Hands ex for the final 2 prizes! Even at 98.5% raw prior on Switch,
        # root search MUST NOT skip and MUST flip to Attack!
        base = _advance_setup(self.env, ['preset-festival', 'preset-joltik'], seed=21, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 5; vis['current'] = 0
        vis['stadium'] = {'card': {'id': 'st_grounds', 'key': 'grounds'}, 'owner': 0, 'usedTurn': 0}
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 3; p1['turns'] = 2
        p0['deckList'] = dict(p0['deckList'])
        p0['deckList']['grounds'] -= 1
        p0['deckList']['switch'] = 1
        p0['active'] = _mk('a_dip', ['applinGrass', 'dipplin'], ['grass'], tool='brave', born=3, evolved=5)
        p0['bench'] = [
            _mk('b_gold1', ['goldeen'], ['grass'], tool='brave'),
            _mk('b_gold2', ['goldeen'], []),
            _mk('b_thw', ['grookey', 'thwackey'], [], born=3, evolved=5, used=5),
            _mk('b_grk1', ['grookey'], [], born=3),
            _mk('b_grk2', ['grookey'], [], born=5),
        ]
        p0['hand'] = [{'id': 'h_sw', 'key': 'switch'}, {'id': 'h_boss', 'key': 'boss'}]
        p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(2)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 2 - 2 - 11)]
        p0['energyAttached'] = True; p0['supporterUsed'] = False; p0['retreated'] = False

        p1['active'] = _mk('o_ih', ['ironHands'], ['lightning', 'lightning', 'grass', 'metal'], dmg=0)
        p1['bench'] = [_mk('o_mir', ['miraidon'], [], dmg=0)]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(4)]
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 4 - 6)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'fest0', 'visibleState': vis, 'seat': 0, 'seed': 511}])[0]['packet']
            cands = pkt0['decision']['candidates']
            sw_i = next(i for i, c in enumerate(cands) if c['features'].get('cardKey') == 'switch')
            boss_i = next(i for i, c in enumerate(cands) if c['features'].get('cardKey') == 'boss')
            atk_i = next(i for i, c in enumerate(cands) if c['action']['type'] == 'attack')

            # Pure opponent-only gust (Boss's Orders) must NOT be misclassified as displacing own Active!
            self.assertTrue(_cand_displaces_own_active(cands[sw_i], p0, self.catalog['cards']))
            self.assertFalse(_cand_displaces_own_active(cands[boss_i], p0, self.catalog['cards']))

            ctrl = ChoiceController(pkt0, allow_concede=False)
            mem = PublicMemoryTracker(0, self.catalog, own_deck_list=p0['deckList'])
            mem.observe(pkt0)
            enc = self.encoder.encode(pkt0, ctrl, PolicyHistory({}), memory=mem)

            bad_p = np.full(len(enc.mask), 0.001, dtype=np.float32)
            bad_p[sw_i] = 0.985
            bad_p[atk_i] = 0.010
            bad_p *= enc.mask
            bad_p /= bad_p.sum()

            senv.belief_create('t_fest', 0, p0['deckList'])
            senv.belief_observe('t_fest', pkt0)
            res = searcher.search_one(SearchRequest(
                game_id='fest_sw', packet=pkt0, encoded=enc, prior_probs=bad_p,
                root_value=0.0, search_env=senv, seed=88, tracker_id='t_fest', public_memory=mem,
            ))
            self.assertTrue(res.searched, '98.5% own-switch must NEVER skip root search when Active can attack!')
            self.assertEqual(res.failed_branches, 0)
            self.assertTrue(res.flipped_top1, 'Search must flip away from 98.5% Switch to double-attack KO!')
            self.assertEqual(res.action_index, atk_i)
            self.assertGreaterEqual(res.chosen_q, 0.99)
            self.assertEqual(senv.release_slots(['fest0'])['activeSlots'], 0)

    def test_variable_count_deck_energy_acceleration_evaluates_partial_counts_and_plans_finish(self):
        from training.rl.is_mcts import (
            _select_choice_candidates,
            canonical_action_signature,
            match_planned_choice_token,
        )
        from training.stage10_tactical_probes import _advance_setup

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        val = build_v2_value_net(self.encoder, tier='tier_a_192').eval()
        cfg = SearchConfig(
            worlds=2, top_k=3, search_depth=1, turn_horizon=1, max_sim_steps=24,
            choice_scope='board_hand_deck', search_choices=True,
            choice_top_k=3, choice_skip_prior_threshold=0.85,
            deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
        )
        searcher = GumbelISSearcher(
            self.encoder, pol, 'cpu', cfg,
            value_eval_fn=lambda b: val.predict_value(b),
        )

        def _mk(mid, keys, ens=None, dmg=0, born=1, evolved=-1):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(ens or [])],
                'damage': dmg, 'tool': None, 'status': None, 'born': born, 'evolved': evolved, 'used': -1,
            }

        base = _advance_setup(self.env, ['preset-froslass', 'preset-selfdestruct-dragapult'], seed=31, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 5; vis['current'] = 0; vis['stadium'] = None
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 3; p1['turns'] = 2
        p0['active'] = _mk('a_morg', ['marnieImpidimp', 'marnieMorgrem'], ['dark'], born=1, evolved=3)
        p0['bench'] = [_mk('b_munk', ['munkidoriCSV8'], []), _mk('b_sno', ['snorunt'], [])]
        p0['hand'] = [{'id': 'h_grim', 'key': 'marnieGrimmsnarl'}]
        p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(6)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 1 - 6 - 5)]
        p0['energyAttached'] = False; p0['supporterUsed'] = False; p0['retreated'] = False

        p1['active'] = _mk('o_drk', ['dreepyM2b', 'drakloakM2b'], ['psychic'])
        p1['bench'] = [_mk('o_dusk', ['duskull'], [])]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(6)]
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 6 - 4)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'punk0', 'visibleState': vis, 'seat': 0, 'seed': 612}])[0]['packet']
            grim_c = next(c for c in pkt0['decision']['candidates'] if c['features'].get('cardKey') == 'marnieGrimmsnarl')
            pkt1 = senv.batch_step([{'slotId': 'punk0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': grim_c['id']}}])[0]['transition']
            morg_o = next(o for o in pkt1['decision']['choice']['options'] if o['mon']['id'] == 'a_morg')
            pkt2 = senv.batch_step([{'slotId': 'punk0', 'selection': {'decisionId': pkt1['decision']['id'], 'operation': 'select', 'ids': [morg_o['id']]}}])[0]['transition']

            ctrl = ChoiceController(pkt2, allow_concede=False)
            mem = PublicMemoryTracker(0, self.catalog, own_deck_list=p0['deckList'])
            mem.observe(pkt0); mem.observe(pkt1); mem.observe(pkt2)
            enc = self.encoder.encode(pkt2, ctrl, PolicyHistory({}), memory=mem)
            toks, _ = ctrl.menu()
            opt_toks = [i for i, t in enumerate(toks) if t.kind == 'option' and enc.mask[i]]
            self.assertGreaterEqual(len(opt_toks), 4)

            # Even if copy #0 has 0.92 raw prior (>= eff_skip=0.85), 0..5 deck-energy menu MUST NOT skip!
            unif_p = np.zeros(len(enc.mask), dtype=np.float32)
            unif_p[opt_toks[0]] = 0.92
            for ti in opt_toks[1:]:
                unif_p[ti] = 0.08 / max(1, len(opt_toks) - 1)
            entries = _select_choice_candidates(pkt2, ctrl, enc, unif_p, cfg, catalog=self.catalog)
            counts = {len(sem.get('optionSigs') or []) for _, sem in entries}
            avail = min(5, len(opt_toks))
            self.assertEqual(counts, {avail, 3, 2, 1}, f'Expected distinct counts {{1,2,3,{avail}}}, got {counts}')
            self.assertEqual(len({ti for ti, _ in entries}), len(entries), 'Every count branch must have a unique lead token!')
            for _ti, sem in entries:
                cnt = len(sem.get('optionSigs') or [])
                if cnt < avail:
                    self.assertTrue(sem.get('finishAfter'), f'Partial count {cnt} < {avail} must set finishAfter=True!')

            tx_root = {
                'visibleState': pkt0['observation']['state'],
                'knownDeckTop': pkt0['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(grim_c['action']),
                'prefixSelections': [{'operation': 'select', 'optionSigs': [{'monId': 'a_morg'}]}],
            }
            senv.belief_create('t_punk', 0, p0['deckList'])
            senv.belief_observe('t_punk', pkt0); senv.belief_observe('t_punk', pkt1); senv.belief_observe('t_punk', pkt2)
            res = searcher.search_one(SearchRequest(
                game_id='punk_cnt', packet=pkt2, encoded=enc, prior_probs=unif_p,
                root_value=0.0, search_env=senv, seed=93, tracker_id='t_punk',
                controller=ctrl, tx_root=tx_root, public_memory=mem,
            ))
            self.assertTrue(res.searched, '0..5 deck-energy acceleration choice must NEVER skip search!')
            self.assertEqual(res.failed_branches, 0)

            # Verify sequential ChoiceController + match_planned_choice_token execution for partial count (e.g. cnt=2)
            entry_2 = next((ti, sem) for ti, sem in entries if len(sem['optionSigs']) == 2)
            planned_2 = [*entry_2[1]['optionSigs'][1:], {'kind': 'finish'}]
            ctrl_step = ChoiceController(pkt2, allow_concede=False)
            sel = ctrl_step.advance(entry_2[0])
            rem = list(planned_2)
            while sel is None:
                enc_s = self.encoder.encode(pkt2, ctrl_step, PolicyHistory({}), memory=mem)
                ntok, rem = match_planned_choice_token(pkt2, ctrl_step, enc_s, rem)
                self.assertIsNotNone(ntok)
                sel = ctrl_step.advance(ntok)
            self.assertEqual(len(sel['ids']), 2)
            self.assertEqual(len(set(sel['ids'])), 2)
            self.assertEqual(senv.release_slots(['punk0'])['activeSlots'], 0)

    def test_duplicate_non_evolving_basic_bench_tutor_never_skips_and_injects_evolving_basics(self):
        from training.rl.is_mcts import _select_choice_candidates, canonical_action_signature
        from training.stage10_tactical_probes import _advance_setup

        pol = build_v2_policy(self.encoder, tier='tier_a_192').eval()
        cfg = SearchConfig(
            worlds=2, top_k=3, search_depth=1, turn_horizon=1, max_sim_steps=18,
            choice_scope='board_hand_deck', search_choices=True,
            choice_top_k=2, choice_skip_prior_threshold=0.85,
            deck_search_choice_top_k=2, deck_search_skip_prior_threshold=0.85,
        )

        def _val_prefer_evo_bench(batch):
            # Value from current leaf actor's perspective: reward seat 0 having >=2 evolving-line Pokemon
            B = batch['board'].shape[0]
            out = torch.zeros(B, dtype=torch.float32)
            evo_ids = {
                self.encoder.v8.ids.get(k, -1)
                for k in ('ralts', 'kirlia', 'gardevoir', 'gardevoirL1', 'frillish', 'jellicent')
            }
            opp_fez_id = self.encoder.v8.ids.get('fezM2c', -1)
            for bi in range(B):
                side0 = batch['board_cards'][bi, :9].tolist()
                side1 = batch['board_cards'][bi, 9:18].tolist()
                leaf_is_opp = opp_fez_id in side0
                s0_cards = side1 if leaf_is_opp else side0
                evo_cnt = sum(1 for cid in s0_cards if cid in evo_ids)
                s0_val = 0.65 if evo_cnt >= 2 else -0.35
                out[bi] = -s0_val if leaf_is_opp else s0_val
            return out

        searcher = GumbelISSearcher(self.encoder, pol, 'cpu', cfg, value_eval_fn=_val_prefer_evo_bench)

        def _mk(mid, keys, ens=None):
            return {
                'id': mid,
                'stack': [{'id': f'{mid}_s{i}', 'key': k} for i, k in enumerate(keys)],
                'energies': [{'id': f'{mid}_e{i}', 'key': k} for i, k in enumerate(ens or [])],
                'damage': 0, 'tool': None, 'status': None, 'born': 1, 'evolved': -1, 'used': -1,
            }

        base = _advance_setup(self.env, ['preset-gardevoir', 'preset-gholdengo'], seed=41, first=0)
        vis = copy.deepcopy(base['observation']['state'])
        vis['turn'] = 3; vis['current'] = 0; vis['stadium'] = None
        p0, p1 = vis['players'][0], vis['players'][1]
        p0['turns'] = 2; p1['turns'] = 1
        p0['active'] = _mk('a_ralts', ['ralts'])
        p0['bench'] = [_mk('b_munk1', ['munkidoriCBB6'], ['dark'])]
        p0['hand'] = [{'id': 'h_nest', 'key': 'nest'}]
        p0['discard'] = []
        p0['prizes'] = [{'hidden': True} for _ in range(6)]
        p0['deck'] = [{'hidden': True} for _ in range(60 - 1 - 6 - 3)]
        p0['energyAttached'] = True; p0['supporterUsed'] = True; p0['retreated'] = False

        p1['active'] = _mk('o_fez', ['fezM2c'])
        p1['bench'] = [_mk('o_gim', ['gimmighoul'], ['metal'])]
        p1['hand'] = [{'hidden': True} for _ in range(4)]; p1['discard'] = []
        p1['prizes'] = [{'hidden': True} for _ in range(6)]
        p1['deck'] = [{'hidden': True} for _ in range(60 - 4 - 6 - 3)]

        with SearchEnv(max_steps=200, max_turns=40) as senv:
            pkt0 = senv.determinize_many([{'slotId': 'nb0', 'visibleState': vis, 'seat': 0, 'seed': 714}])[0]['packet']
            nest_c = next(c for c in pkt0['decision']['candidates'] if c['features'].get('cardKey') == 'nest')
            pkt1 = senv.batch_step([{'slotId': 'nb0', 'selection': {'decisionId': pkt0['decision']['id'], 'actionId': nest_c['id']}}])[0]['transition']
            ctrl = ChoiceController(pkt1, allow_concede=False)
            mem = PublicMemoryTracker(0, self.catalog, own_deck_list=p0['deckList'])
            mem.observe(pkt0); mem.observe(pkt1)
            enc = self.encoder.encode(pkt1, ctrl, PolicyHistory({}), memory=mem)
            toks, _ = ctrl.menu()
            opts = pkt1['decision']['choice']['options']

            munk_toks = [i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['card']['key'] == 'munkidoriCBB6']
            fez_toks = [i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['card']['key'] == 'fezCSV8']
            ralts_toks = [i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['card']['key'] == 'ralts']
            frill_toks = [i for i, t in enumerate(toks) if t.kind == 'option' and opts[t.index]['card']['key'] == 'frillish']
            self.assertTrue(munk_toks and ralts_toks and frill_toks)

            # Force 96% combined prior split across 2 copies of Munkidori (48% each < 0.50!), 3.8% on Fez,
            # and <0.1% on Ralts & Frillish (outside deck_search_choice_top_k=2!).
            bad_p = np.full(len(enc.mask), 1e-5, dtype=np.float32)
            for ti in munk_toks:
                bad_p[ti] = 0.96 / len(munk_toks)
            for ti in fez_toks:
                bad_p[ti] = 0.038 / len(fez_toks)
            for ti in ralts_toks:
                bad_p[ti] = 0.0008 / len(ralts_toks)
            for ti in frill_toks:
                bad_p[ti] = 0.0002 / len(frill_toks)
            bad_p *= enc.mask
            bad_p /= bad_p.sum()

            entries = _select_choice_candidates(pkt1, ctrl, enc, bad_p, cfg, catalog=self.catalog)
            picked_cks = {sem['optionSigs'][-1]['cardKey'] for _, sem in entries}
            self.assertIn('ralts', picked_cks, 'Must inject under-represented Stage-2 Basic Ralts!')
            self.assertIn('frillish', picked_cks, 'Must inject 0-in-play Stage-1 Basic Frillish!')

            # Conversely, when NO Munkidori is on board yet (first copy of a non-evolving Basic), 96% prior skips cleanly!
            pkt1_no_dup = copy.deepcopy(pkt1)
            pkt1_no_dup['observation']['state']['players'][0]['bench'] = []
            entries_first_copy = _select_choice_candidates(pkt1_no_dup, ctrl, enc, bad_p, cfg, catalog=self.catalog)
            self.assertEqual(entries_first_copy, [], 'First copy of a non-evolving Basic at 96% prior must still skip cleanly!')

            tx_root = {
                'visibleState': pkt0['observation']['state'],
                'knownDeckTop': pkt0['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(nest_c['action']),
                'prefixSelections': [],
            }
            senv.belief_create('t_nb', 0, p0['deckList'])
            senv.belief_observe('t_nb', pkt0); senv.belief_observe('t_nb', pkt1)
            res = searcher.search_one(SearchRequest(
                game_id='nb_dup', packet=pkt1, encoded=enc, prior_probs=bad_p,
                root_value=-0.35, search_env=senv, seed=97, tracker_id='t_nb',
                controller=ctrl, tx_root=tx_root, public_memory=mem,
            ))
            self.assertTrue(res.searched, 'Duplicate non-evolving support Basic at 96% sum_p must NEVER skip search!')
            self.assertEqual(res.failed_branches, 0)
            self.assertTrue(res.flipped_top1, 'Search must flip away from stacking duplicate Munkidori to an evolving Basic!')
            chosen_ck = opts[toks[res.action_index].index]['card']['key']
            self.assertIn(chosen_ck, ('ralts', 'frillish'))
            self.assertEqual(senv.release_slots(['nb0'])['activeSlots'], 0)

    def test_eval_v2_global_seed_invariance_across_worker_counts(self):
        from training.v2.eval_v2 import run_paired_duel

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            torch.manual_seed(101)
            p_cand = build_v2_policy(self.encoder, tier='tier_a_192').eval()
            torch.manual_seed(202)
            p_opp = build_v2_policy(self.encoder, tier='tier_a_192').eval()
            cand_ckpt = td_p / 'cand.pt'
            opp_ckpt = td_p / 'opp.pt'
            save_v2_policy_checkpoint(cand_ckpt, p_cand, self.encoder, tier='tier_a_192')
            save_v2_policy_checkpoint(opp_ckpt, p_opp, self.encoder, tier='tier_a_192')

            common = dict(
                cand_policy=cand_ckpt, cand_version='v2',
                opp_policy=opp_ckpt, opp_version='v2',
                eval_mode='both',
                decks='preset-fire,preset-dragapult',
                cross_matchups='preset-fire:preset-dragapult',
                pairs_per_deck=1,
                max_steps=40, max_turns=12,
                device='cpu', seed=202688,
            )
            r1 = run_paired_duel(**common, workers=1)
            r2 = run_paired_duel(**common, workers=2)
            r3 = run_paired_duel(**common, workers=3)

            self.assertTrue(r1.get('scheduleFingerprint'))
            for key in ('seed', 'scheduleFingerprint', 'games', 'terminated', 'wins', 'losses',
                        'draws', 'truncated', 'loopTruncs', 'winRate', 'mirrorWinRate',
                        'crossWinRate', 'paired', 'byDeck', 'byMatchup', 'byDeckPlayed'):
                self.assertEqual(r1[key], r2[key], f'workers=1 vs workers=2 diverged on {key}!')
                self.assertEqual(r1[key], r3[key], f'workers=1 vs workers=3 diverged on {key}!')


if __name__ == '__main__':
    unittest.main()
