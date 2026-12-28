import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl import stage7
from training.rl.architectures import architecture_fingerprint, build_policy_network
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    _damage_counter_target_penalties,
    _extract_choice_replay_deck_constraints,
    _is_damage_counter_target_choice,
    _is_ko_promotion_choice,
    _is_pure_numeric_choice,
    _numeric_overkill_penalties,
    _select_choice_candidates,
    _select_root_candidates,
    _select_root_decision_from_q,
    canonical_action_signature,
    match_planned_choice_token,
    semantic_choice_selection,
)
from training.rl.network import collate
from training.rl.stage8 import load_checkpoint_network
from training.stage9_exit import collect_exit_episodes
from training.stage9_value_net import (
    AUX_TARGET_DIM,
    AUX_TARGET_NAMES,
    EpisodeAuxTracker,
    StandaloneValueNet,
    VALUE_DATASET_VERSION,
    VALUE_NET_KIND,
    ValueSample,
    collect_value_episodes,
    compute_aux_loss,
    evaluate_value_net,
    load_value_network,
    sample_has_aux,
    train_value_net,
)


ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
V3_CKPT = ROOT / 'models' / 'stage9-value-v3.pt'
CFG_PATH = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'


def _make_choice_packet(options, *, min_pick=1, max_pick=1, hand=None, discard=None, active=None, bench=None, turn=3, player=0):
    return {
        'player': player,
        'observation': {
            'state': {
                'phase': 'play',
                'turn': turn,
                'current': player,
                'players': [
                    {
                        'active': active,
                        'bench': bench if bench is not None else [],
                        'hand': hand if hand is not None else [{'id': 'h_nest', 'key': 'nest'}],
                        'discard': discard if discard is not None else [],
                        'prizes': [{'hidden': True}] * 6,
                        'deck': [{'hidden': True}] * 30,
                    },
                    {
                        'active': {'id': 'opp_a', 'stack': [{'id': 'oc1', 'key': 'dreepy'}], 'damage': 0, 'energies': []},
                        'bench': [],
                        'hand': [{'hidden': True}] * 4,
                        'discard': [],
                        'prizes': [{'hidden': True}] * 6,
                        'deck': [{'hidden': True}] * 30,
                    },
                ],
            },
        },
        'decision': {
            'id': 'dec_test_1',
            'kind': 'choice',
            'allowedOperations': ['select'],
            'choice': {
                'title': '测试牌库检索',
                'min': min_pick,
                'max': max_pick,
                'options': options,
            },
        },
    }


class Stage10Step1ChoiceAndHorizonTests(unittest.TestCase):
    def test_board_hand_deck_selects_single_pick_deck_tutor_while_board_hand_skips(self):
        options = [
            {'id': 'o0', 'card': {'id': 'd1', 'key': 'ogerpon'}},
            {'id': 'o1', 'card': {'id': 'd2', 'key': 'bloodmoon'}},
            {'id': 'o2', 'card': {'id': 'd3', 'key': 'fez'}},
            {'id': 'o3', 'card': {'id': 'd4', 'key': 'ogerpon'}},
        ]
        pkt = _make_choice_packet(options, min_pick=0, max_pick=1)
        ctrl = ChoiceController(pkt)
        tokens, ctrl_mask = ctrl.menu()
        encoded = SimpleNamespace(mask=np.array(ctrl_mask, dtype=bool))
        # Put prior mass across distinct deck Pokemon (< 0.85 skip threshold)
        priors = np.zeros(len(tokens), dtype=np.float32)
        priors[0] = 0.25  # ogerpon #1
        priors[1] = 0.30  # bloodmoon
        priors[2] = 0.20  # fez
        priors[3] = 0.20  # ogerpon #2 (dedups with o0 -> sum_p 0.45)
        priors[4] = 0.05  # finish

        catalog = {
            'cards': {
                'ogerpon': {'kind': 'pokemon'},
                'bloodmoon': {'kind': 'pokemon'},
                'fez': {'kind': 'pokemon'},
            }
        }

        cfg_bh = SearchConfig(choice_scope='board_hand', choice_top_k=3, choice_skip_prior_threshold=0.85)
        self.assertEqual(
            _select_choice_candidates(pkt, ctrl, encoded, priors, cfg_bh, catalog=catalog),
            [],
            'Single-category deck tutor must stay skipped under board_hand',
        )

        cfg_bhd = SearchConfig(
            choice_scope='board_hand_deck',
            deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85,
        )
        cands = _select_choice_candidates(pkt, ctrl, encoded, priors, cfg_bhd, catalog=catalog)
        self.assertEqual(len(cands), 3, 'board_hand_deck must select top-3 distinct deck targets')
        keys = [sem['optionSigs'][-1]['cardKey'] for _, sem in cands]
        self.assertEqual(keys, ['ogerpon', 'bloodmoon', 'fez'])

        # Respects deck_search_skip_prior_threshold when top-1 grouped prior >= threshold
        cfg_strict = SearchConfig(
            choice_scope='board_hand_deck',
            deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.40,
        )
        self.assertEqual(
            _select_choice_candidates(pkt, ctrl, encoded, priors, cfg_strict, catalog=catalog),
            [],
            'Must skip deck search choice when grouped top-1 prior >= deck_search_skip_prior_threshold',
        )

    def test_board_hand_deck_two_card_pair_lookahead_and_4of_duplicate_cap(self):
        # Buddy-Buddy Poffin style: min=0, max=2 with 4x dreepy + 2x duskull + 1x budew
        options = [
            {'id': 'o0', 'card': {'id': 'd0', 'key': 'dreepy'}},
            {'id': 'o1', 'card': {'id': 'd1', 'key': 'dreepy'}},
            {'id': 'o2', 'card': {'id': 'd2', 'key': 'dreepy'}},
            {'id': 'o3', 'card': {'id': 'd3', 'key': 'dreepy'}},
            {'id': 'o4', 'card': {'id': 'd4', 'key': 'duskull'}},
            {'id': 'o5', 'card': {'id': 'd5', 'key': 'duskull'}},
            {'id': 'o6', 'card': {'id': 'd6', 'key': 'budew'}},
        ]
        pkt = _make_choice_packet(options, min_pick=0, max_pick=2)
        ctrl = ChoiceController(pkt)
        tokens, ctrl_mask = ctrl.menu()
        encoded = SimpleNamespace(mask=np.array(ctrl_mask, dtype=bool))
        priors = np.array([0.20, 0.19, 0.18, 0.17, 0.12, 0.08, 0.05, 0.01], dtype=np.float32)

        cfg = SearchConfig(
            choice_scope='board_hand_deck',
            deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85,
        )
        cands = _select_choice_candidates(pkt, ctrl, encoded, priors, cfg)
        self.assertEqual(len(cands), 5, 'Must return 3 distinct 2-card pairs + 1-card pick + 0-card finish')
        lead_toks = [tok for tok, _ in cands]
        self.assertEqual(len(set(lead_toks)), 5, 'Each branch must have a unique lead token')
        pair_multisets = [
            tuple(sorted(sig['cardKey'] for sig in sem['optionSigs']))
            for _, sem in cands if len(sem['optionSigs']) == 2
        ]
        self.assertEqual(len(set(pair_multisets)), 3, 'Must include 3 distinct 2-card multisets')
        self.assertIn(('dreepy', 'dreepy'), pair_multisets)
        self.assertIn(('dreepy', 'duskull'), pair_multisets)
        # Because 4-of dreepy is capped to 2 copies in pool, budew stays eligible!
        self.assertIn(('budew', 'dreepy'), pair_multisets)
        self.assertTrue(any(len(sem['optionSigs']) == 1 and sem.get('finishAfter') for _, sem in cands))
        self.assertTrue(any(len(sem['optionSigs']) == 0 for _, sem in cands))

        # High finish prior (>= eff_skip) skips search cleanly
        priors_finish = np.array([0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91], dtype=np.float32)
        self.assertEqual(_select_choice_candidates(pkt, ctrl, encoded, priors_finish, cfg), [])

    def test_optional_deck_search_preserves_finish_1card_2card_and_two_remaining_options(self):
        # Case A: min=0, max=2 with finish prior = 0.80 (< eff_skip=0.85)
        # MUST keep finish as candidate #0, include 2-card pairs AND 1-card (`finishAfter=True`)!
        options = [
            {'id': 'o0', 'card': {'id': 'd0', 'key': 'dreepy'}},
            {'id': 'o1', 'card': {'id': 'd1', 'key': 'dreepy'}},
            {'id': 'o2', 'card': {'id': 'd2', 'key': 'duskull'}},
            {'id': 'o3', 'card': {'id': 'd3', 'key': 'budew'}},
        ]
        pkt = _make_choice_packet(options, min_pick=0, max_pick=2)
        ctrl = ChoiceController(pkt)
        tokens, ctrl_mask = ctrl.menu()
        encoded = SimpleNamespace(mask=np.array(ctrl_mask, dtype=bool))
        # Token 4 is `finish` with 80% prior
        priors = np.array([0.07, 0.06, 0.04, 0.03, 0.80], dtype=np.float32)
        cfg = SearchConfig(
            choice_scope='board_hand_deck',
            deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85,
        )
        cands = _select_choice_candidates(pkt, ctrl, encoded, priors, cfg)
        tok_ids = [t for t, _ in cands]
        self.assertEqual(tok_ids[0], 4, 'Raw top-1 `finish` (80%) MUST be candidate #0')
        self.assertEqual(len(set(tok_ids)), len(tok_ids), 'All branches must have unique lead tokens')
        self.assertTrue(any(len(sem['optionSigs']) == 0 for _, sem in cands), 'Must include 0-card finish branch')
        self.assertTrue(
            any(len(sem['optionSigs']) == 1 and sem.get('finishAfter') for _, sem in cands),
            'Must include 1-card branch with finishAfter=True',
        )
        self.assertTrue(any(len(sem['optionSigs']) == 2 for _, sem in cands), 'Must include 2-card pair branches')

        # Verify 1-card branch (`finishAfter=True`) cleanly executes via ChoiceController + match_planned_choice_token!
        one_tok, one_sem = next((t, s) for t, s in cands if len(s['optionSigs']) == 1 and s.get('finishAfter'))
        sub1 = ctrl.advance(int(one_tok))
        self.assertIsNone(sub1, 'Selecting 1st card of min=0, max=2 moves to substep 2')
        toks2, mask2 = ctrl.menu()
        enc2 = SimpleNamespace(mask=np.array(mask2, dtype=bool))
        fin_tok, rem = match_planned_choice_token(pkt, ctrl, enc2, [{'kind': 'finish'}])
        self.assertIsNotNone(fin_tok, 'match_planned_choice_token must match `{"kind": "finish"}` on substep 2')
        self.assertEqual(rem, [])
        sub2 = ctrl.advance(int(fin_tok))
        self.assertIsNotNone(sub2)
        self.assertEqual(len(sub2['ids']), 1, 'Submitting finish on substep 2 must submit exactly 1 card')

        # Case B: Only 2 legal options remaining (both identical OR distinct) -> MUST still search 0/1/2!
        for opts_2 in (
            [{'id': 'o0', 'card': {'id': 'd0', 'key': 'dreepy'}}, {'id': 'o1', 'card': {'id': 'd1', 'key': 'dreepy'}}],
            [{'id': 'o0', 'card': {'id': 'd0', 'key': 'dreepy'}}, {'id': 'o1', 'card': {'id': 'd1', 'key': 'duskull'}}],
        ):
            pkt2 = _make_choice_packet(opts_2, min_pick=0, max_pick=2)
            ctrl2 = ChoiceController(pkt2)
            toks_b, mask_b = ctrl2.menu()
            enc_b = SimpleNamespace(mask=np.array(mask_b, dtype=bool))
            priors_b = np.array([0.45, 0.35, 0.20], dtype=np.float32)
            cands_b = _select_choice_candidates(pkt2, ctrl2, enc_b, priors_b, cfg)
            self.assertEqual(len(cands_b), 3, '2-option min=0,max=2 must search all 3 cardinalities (2, 1, 0)')
            sizes = sorted(len(sem['optionSigs']) for _, sem in cands_b)
            self.assertEqual(sizes, [0, 1, 2])
            self.assertEqual(len({t for t, _ in cands_b}), 3)

    def test_three_distinct_targets_reserves_one_card_option_and_enforces_argmax_over_unsearched(self):
        # Problem 1 regression: 3 distinct targets (budew, dreepy, hawlucha), min=0, max=2, eff_top_k=3
        # Pairs must reserve 1 option token so a legal 1-card (`finishAfter=True`) option is STILL generated!
        opts_3 = [
            {'id': 'o0', 'card': {'id': 'd0', 'key': 'budew'}},
            {'id': 'o1', 'card': {'id': 'd1', 'key': 'dreepy'}},
            {'id': 'o2', 'card': {'id': 'd2', 'key': 'hawlucha'}},
        ]
        cfg = SearchConfig(
            choice_scope='board_hand_deck',
            deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85,
        )
        for priors_3, label in (
            (np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float32), 'option_top1'),
            (np.array([0.15, 0.12, 0.08, 0.65], dtype=np.float32), 'finish_top1'),
        ):
            pkt3 = _make_choice_packet(opts_3, min_pick=0, max_pick=2)
            ctrl3 = ChoiceController(pkt3)
            _, mask3 = ctrl3.menu()
            enc3 = SimpleNamespace(mask=np.array(mask3, dtype=bool))
            cands3 = _select_choice_candidates(pkt3, ctrl3, enc3, priors_3, cfg)
            self.assertEqual(len(cands3), 4, f'{label}: must return 2 pairs + 1 single + 1 finish')
            self.assertEqual(len({t for t, _ in cands3}), 4, f'{label}: unique lead tokens required')
            sizes3 = sorted(len(sem['optionSigs']) for _, sem in cands3)
            self.assertEqual(sizes3, [0, 1, 2, 2], f'{label}: must cover 0, 1, and two 2-card pairs')
            self.assertTrue(
                any(len(sem['optionSigs']) == 1 and sem.get('finishAfter') for _, sem in cands3),
                f'{label}: 1-card candidate must set finishAfter=True',
            )

        # Problem 2 regression: when searched mass splits across near-tied branches while an unsearched
        # token retains higher raw prior (22.8% > 19.3%), `_select_root_decision_from_q` MUST strictly
        # guarantee `argmax(improved_probs) == best_cand` without EVER boosting any unsearched action!
        prior = np.array([0.18, 0.19, 0.18, 0.228, 0.222], dtype=np.float32)  # 0,1,2 searched; 3,4 unsearched
        mask = np.ones(5, dtype=bool)
        cand_q = {0: 0.10, 1: 0.11, 2: 0.10}
        cand_tb = {0: 0.0, 1: 0.0, 2: 0.0}
        node_vals = {(0, w, c): cand_q[c] for w in range(3) for c in cand_q}
        best_c, imp, _, _, _ = _select_root_decision_from_q(
            prior, mask, cand_q, cand_tb, top1_idx=1,
            node_values=node_vals, req_idx=0, worlds=3, q_scale=3.0,
        )
        self.assertEqual(int(best_c), 1)
        self.assertEqual(
            int(np.argmax(imp)), int(best_c),
            'argmax(improved_probs) MUST equal best_cand even when an unsearched token had higher prior',
        )
        self.assertLessEqual(float(imp[3]), float(prior[3]) + 1e-6, 'Unsearched action 3 must never be boosted')
        self.assertLessEqual(float(imp[4]), float(prior[4]) + 1e-6, 'Unsearched action 4 must never be boosted')
        self.assertAlmostEqual(float(imp.sum()), 1.0, places=5)

        # Same invariant under Tier 2 survival (1 confirmed-loss searched candidate excluded)
        node_vals_t2 = {
            (0, 0, 0): -1.0, (0, 1, 0): -1.0, (0, 2, 0): -1.0,
            (0, 0, 1): 0.05, (0, 1, 1): 0.05, (0, 2, 1): 0.05,
            (0, 0, 2): 0.04, (0, 1, 2): 0.04, (0, 2, 2): 0.04,
        }
        best_t2, imp_t2, _, _, _ = _select_root_decision_from_q(
            prior, mask, {0: -1.0, 1: 0.05, 2: 0.04}, cand_tb, top1_idx=0,
            node_values=node_vals_t2, req_idx=0, worlds=3, q_scale=3.0,
            term_loss_cands={0},
        )
        self.assertEqual(int(best_t2), 1)
        self.assertEqual(int(np.argmax(imp_t2)), int(best_t2))
        self.assertLessEqual(float(imp_t2[3]), float(prior[3]) + 1e-6)
        self.assertLessEqual(float(imp_t2[4]), float(prior[4]) + 1e-6)
        self.assertAlmostEqual(float(imp_t2.sum()), 1.0, places=5)

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_optional_poffin_finish_80pct_exIt_consistency(self):
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')

            found = False
            for seed in range(100, 180):
                pkt = env.reset(seed=seed, decks=['preset-dragapult', 'preset-fire'], first=0)
                while pkt.get('decision') is not None and pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    cands = d.get('candidates') or []
                    act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                    pkt = env.step({'decisionId': d['id'], 'actionId': act['id']})
                if pkt.get('decision') is None or pkt['player'] != 0:
                    continue
                poffin = next(
                    (c for c in (pkt['decision'].get('candidates') or [])
                     if c['action']['type'] == 'play' and (c.get('features') or {}).get('cardKey') == 'poffin'),
                    None,
                )
                if poffin is None:
                    continue
                tx_root = {
                    'visibleState': pkt['observation']['state'],
                    'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(poffin['action']),
                    'prefixSelections': [],
                }
                after = env.step({'decisionId': pkt['decision']['id'], 'actionId': poffin['id']})
                if (after.get('decision') or {}).get('kind') != 'choice':
                    continue
                opts = (after['decision'].get('choice') or {}).get('options') or []
                if len(opts) < 2:
                    continue

                with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                    senv.belief_create('tr_pof80', 0)
                    senv.belief_observe('tr_pof80', pkt)
                    senv.belief_observe('tr_pof80', after)

                    ctrl = ChoiceController(after, allow_concede=False)
                    enc = encoder.encode(after, controller=ctrl)
                    tokens, ctrl_mask = ctrl.menu()
                    fin_tok = next(i for i, t in enumerate(tokens) if t.kind == 'finish')
                    opt_toks = [i for i, t in enumerate(tokens) if t.kind == 'option' and enc.mask[i] and ctrl_mask[i]]
                    priors = np.zeros(len(enc.mask), dtype=np.float32)
                    priors[fin_tok] = 0.80
                    rem_p = 0.20 / len(opt_toks)
                    for i in opt_toks:
                        priors[i] = rem_p

                    scfg = SearchConfig(
                        worlds=2, top_k=2, turn_horizon=2, max_sim_steps=36,
                        choice_scope='board_hand_deck',
                        deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
                        search_depth=1,
                    )
                    searcher = GumbelISSearcher(encoder, model, 'cpu', scfg)
                    res = searcher.search_batch([
                        SearchRequest(
                            game_id='pof80', packet=after, encoded=enc,
                            prior_probs=priors, root_value=0.0,
                            search_env=senv, seed=4242, tracker_id='tr_pof80',
                            controller=ctrl, tx_root=tx_root,
                        )
                    ])[0]
                    self.assertTrue(res.searched)
                    self.assertEqual(res.failed_branches, 0)
                    self.assertIn(fin_tok, res.candidate_q, 'finish (80% prior) MUST be evaluated in candidate_q')
                    self.assertEqual(
                        int(np.argmax(res.improved_probs)), int(res.action_index),
                        'ExIt supervision argmax(improved_probs) MUST strictly match executed action_index',
                    )
                    found = True
                    break
            self.assertTrue(found, 'Expected at least one opening hand with Buddy-Buddy Poffin in seeds 100..179')

    def test_ko_promotion_detector_supports_board_hand_deck(self):
        bench = [
            {'id': 'b1', 'stack': [{'id': 'c1', 'key': 'dreepy'}], 'damage': 0, 'energies': []},
            {'id': 'b2', 'stack': [{'id': 'c2', 'key': 'fez'}], 'damage': 0, 'energies': []},
        ]
        options = [{'id': 'o0', 'mon': bench[0]}, {'id': 'o1', 'mon': bench[1]}]
        pkt = _make_choice_packet(options, min_pick=1, max_pick=1, active=None, bench=bench)
        cfg = SearchConfig(choice_scope='board_hand_deck', search_opponent_turn_promotions=True)
        self.assertTrue(_is_ko_promotion_choice(pkt, cfg))

    def test_turn_horizon_exact_even_and_odd_stopping(self):
        def _run_check(horizon, root_turn, root_seat, cur_turn, cur_actor):
            searcher = GumbelISSearcher.__new__(GumbelISSearcher)
            searcher.config = SearchConfig(turn_horizon=horizon, max_sim_steps=100)
            bm = {
                'root_turn': root_turn,
                'root_seat': root_seat,
                'steps': 5,
                'done': False,
                'packet': {
                    'player': cur_actor,
                    'terminated': False,
                    'truncated': False,
                    'observation': {'state': {'phase': 'play', 'turn': cur_turn}},
                    'decision': {'kind': 'action'},
                },
            }
            searcher._check_branch_terminal_or_horizon(bm)
            return bm['done']

        # Even horizon=2: own root T3 -> runs T3(0), T4(1), stops at T5(0)
        self.assertFalse(_run_check(2, 3, 0, 4, 1))
        self.assertTrue(_run_check(2, 3, 0, 5, 0))
        # Even horizon=2: opp-KO root T4 (seat 0) -> runs T5(0), T6(1), stops at T7(0)
        self.assertFalse(_run_check(2, 4, 0, 6, 1))
        self.assertTrue(_run_check(2, 4, 0, 7, 0))

        # Odd horizon=3: own root T3 -> runs T3(0), T4(1), T5(0), stops at T6(1) (NOT T7!)
        self.assertFalse(_run_check(3, 3, 0, 5, 0))
        self.assertTrue(_run_check(3, 3, 0, 6, 1))
        # Odd horizon=3: opp-KO root T4 (seat 0) -> runs T5(0), T6(1), T7(0), stops at T8(1)
        self.assertFalse(_run_check(3, 4, 0, 6, 1))
        self.assertFalse(_run_check(3, 4, 0, 7, 0))
        self.assertTrue(_run_check(3, 4, 0, 8, 1))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_deck_search_choice_replay_and_horizon3(self):
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')

            # Find a real game opening with a deck-search item (nest / poffin / ultra / pad) in hand
            found = False
            for seed in range(100, 140):
                pkt = env.reset(seed=seed, decks=['preset-dragapult', 'preset-fire'], first=0)
                while pkt.get('decision') is not None and pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    cands = d.get('candidates') or []
                    # Place first basic if available else ready
                    act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                    pkt = env.step({'decisionId': d['id'], 'actionId': act['id']})
                if pkt.get('decision') is None or pkt['player'] != 0:
                    continue
                cands = pkt['decision'].get('candidates') or []
                tutor = next(
                    (c for c in cands if c['action']['type'] == 'play' and (c.get('features') or {}).get('cardKey') in ('poffin', 'nest', 'pad')),
                    None,
                )
                if tutor is None:
                    continue

                tx_root = {
                    'visibleState': pkt['observation']['state'],
                    'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(tutor['action']),
                    'prefixSelections': [],
                }
                after = env.step({'decisionId': pkt['decision']['id'], 'actionId': tutor['id']})
                if (after.get('decision') or {}).get('kind') != 'choice':
                    continue
                opts = (after['decision'].get('choice') or {}).get('options') or []
                distinct_keys = {(o.get('card') or {}).get('key') for o in opts}
                if len(distinct_keys) < 2:
                    continue

                with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                    senv.belief_create('tr_s10', 0)
                    senv.belief_observe('tr_s10', pkt)
                    senv.belief_observe('tr_s10', after)

                    ctrl = ChoiceController(after, allow_concede=False)
                    enc = encoder.encode(after, controller=ctrl)
                    tokens, ctrl_mask = ctrl.menu()
                    # Uniform legal priors so deck-search choice search triggers deterministically
                    legal_n = max(1, int(enc.mask.sum()))
                    priors = np.where(enc.mask, 1.0 / legal_n, 0.0).astype(np.float32)

                    scfg = SearchConfig(
                        worlds=2,
                        top_k=2,
                        turn_horizon=3,
                        max_sim_steps=64,
                        choice_scope='board_hand_deck',
                        deck_search_choice_top_k=2,
                        deck_search_skip_prior_threshold=0.95,
                        search_depth=1,
                    )
                    searcher = GumbelISSearcher(encoder, model, 'cpu', scfg)
                    res = searcher.search_batch([
                        SearchRequest(
                            game_id='s10_deck',
                            packet=after,
                            encoded=enc,
                            prior_probs=priors,
                            root_value=0.0,
                            search_env=senv,
                            seed=9911,
                            tracker_id='tr_s10',
                            controller=ctrl,
                            tx_root=tx_root,
                        )
                    ])[0]
                    self.assertTrue(res.searched, f'Deck tutor {tutor["features"]["cardKey"]} must be searched under board_hand_deck')
                    self.assertEqual(res.failed_branches, 0, 'Real-engine deck search replay must have 0 failed branches')
                    self.assertGreater(res.sim_steps, 0)
                    if res.planned_choice_option_sigs:
                        # Advance substep 1 and verify substep 2 matches planned_choice_option_sigs cleanly!
                        sub1 = ctrl.advance(int(res.action_index))
                        self.assertIsNone(sub1, 'First pick of 2-card deck tutor should stay on choice substep 2')
                        enc2 = encoder.encode(after, controller=ctrl)
                        tok2, rem = match_planned_choice_token(after, ctrl, enc2, res.planned_choice_option_sigs)
                        self.assertIsNotNone(tok2, 'Substep 2 must match persisted 2nd card of planned deck pair')
                        self.assertEqual(rem, [])
                        sub2 = ctrl.advance(int(tok2))
                        self.assertIsNotNone(sub2, 'Substep 2 must submit complete 2-card selection')
                    found = True
                    break
            self.assertTrue(found, 'Expected at least one opening hand with poffin/nest/pad in seeds 100..139')


class Stage10Step2ValueNetV4Tests(unittest.TestCase):
    def test_episode_aux_tracker_exact_targets_turn1_rule_and_turo_non_ko(self):
        tr = EpisodeAuxTracker()

        def _mon(mid, cid, *, damage=0, energies=0):
            return {
                'id': mid,
                'stack': [{'id': cid, 'key': 'dreepy'}],
                'damage': damage,
                'energies': [{'id': f'{mid}_e{i}', 'key': 'fire'} for i in range(energies)],
            }

        def _pkt(turn, actor, p0_prizes, p1_prizes, a0, a1, *, phase='play', kind='action',
                 ko0=None, ko1=None, d0=None, d1=None, h0=4, h1=4):
            return {
                'player': actor,
                'terminated': (phase == 'finished'),
                'observation': {
                    'state': {
                        'phase': phase,
                        'turn': turn,
                        'current': actor,
                        'players': [
                            {
                                'active': a0,
                                'bench': [],
                                'hand': [{'id': f'h0_{i}'} for i in range(h0)],
                                'deck': [{'hidden': True}] * 20,
                                'discard': [{'id': cid} for cid in (d0 or [])],
                                'prizes': [{'hidden': True}] * p0_prizes,
                                'koTurn': ko0,
                            },
                            {
                                'active': a1,
                                'bench': [],
                                'hand': [{'id': f'h1_{i}'} for i in range(h1)],
                                'deck': [{'hidden': True}] * 20,
                                'discard': [{'id': cid} for cid in (d1 or [])],
                                'prizes': [{'hidden': True}] * p1_prizes,
                                'koTurn': ko1,
                            },
                        ],
                    }
                },
                'decision': (
                    None if phase == 'finished' else (
                        {'kind': 'action', 'candidates': [{'id': 'a_atk', 'action': {'type': 'attack'}}]}
                        if kind == 'action'
                        else {'kind': 'choice', 'choice': {'min': 1, 'max': 1, 'options': []}}
                    )
                ),
            }

        # Setup
        tr.observe_packet(_pkt(0, 0, 6, 6, None, None, phase='setup'))
        # T1 (seat 0, going first -> rule prohibits attacking on T1!)
        p_t1 = _pkt(1, 0, 6, 6, _mon('m0_1', 'c0_1'), _mon('m1_1', 'c1_1'))
        tr.observe_packet(p_t1)
        meta_t1 = tr.snapshot_meta(p_t1, 0)

        # T2 (seat 1): attacks and KO's seat 0's active for 2 prizes (6 -> 4)
        p_t2 = _pkt(2, 1, 6, 6, _mon('m0_1', 'c0_1'), _mon('m1_1', 'c1_1'))
        tr.observe_packet(p_t2)
        tr.observe_selection(p_t2, {'actionId': 'a_atk'})
        p_t2_promo = _pkt(2, 0, 6, 4, None, _mon('m1_1', 'c1_1'), kind='choice', ko0=2, d0=['c0_1'])
        tr.observe_packet(p_t2_promo)
        meta_t2_promo = tr.snapshot_meta(p_t2_promo, 0)

        # T3 (seat 0): promotes m0_2, attacks effectively (deals 100 damage & takes 2 prizes 6 -> 4)
        p_t3 = _pkt(3, 0, 6, 4, _mon('m0_2', 'c0_2'), _mon('m1_1', 'c1_1'))
        tr.observe_packet(p_t3)
        meta_t3 = tr.snapshot_meta(p_t3, 0)
        tr.observe_selection(p_t3, {'actionId': 'a_atk'})
        tr.observe_packet(_pkt(3, 0, 4, 4, _mon('m0_2', 'c0_2'), None, kind='choice', ko1=3, d1=['c1_1']))

        # T4 (seat 1): does not KO seat 0's active
        tr.observe_packet(_pkt(4, 1, 4, 4, _mon('m0_2', 'c0_2'), _mon('m1_2', 'c1_2'), d0=['c0_1'], d1=['c1_1']))

        # T5 (seat 0): uses Turo pickup on Active (m0_2 goes to hand h0 4->5, NOT discard, no opp prize!)
        p_t5 = _pkt(5, 0, 4, 4, _mon('m0_2', 'c0_2'), _mon('m1_2', 'c1_2'), d0=['c0_1'], d1=['c1_1'], h0=4)
        tr.observe_packet(p_t5)
        meta_t5 = tr.snapshot_meta(p_t5, 0)
        tr.observe_packet(_pkt(5, 0, 4, 4, None, _mon('m1_2', 'c1_2'), kind='choice', ko0=2, d0=['c0_1'], d1=['c1_1'], h0=5))
        # Then attacks effectively and wins the game on T5 taking final 4 prizes (4 -> 0)
        p_t5_atk = _pkt(5, 0, 4, 4, _mon('m0_3', 'c0_3'), _mon('m1_2', 'c1_2'), d0=['c0_1'], d1=['c1_1'], h0=5)
        tr.observe_packet(p_t5_atk)
        tr.observe_selection(p_t5_atk, {'actionId': 'a_atk'})
        tr.observe_packet(_pkt(5, 0, 0, 4, _mon('m0_3', 'c0_3'), None, phase='finished', ko1=5, d0=['c0_1'], d1=['c1_1', 'c1_2']))

        # Check T1 (seat 0 going first):
        # Turn 1 is excluded from attack denominator -> atk_eligible_turns = [3, 5], both effective -> 2/2 = 1.0!
        # own_turns = [1, 3] -> prizes through T3 = 2/6; opp_turns = [2, 4] -> opp prizes = 2/6;
        # active KO on T2 = 1.0; final prize margin = 4/6; remaining turns = 4/16 = 0.25
        aux_t1 = tr.compute_aux_targets(0, meta_t1)
        self.assertAlmostEqual(aux_t1[0], 2.0 / 6.0, places=5)
        self.assertAlmostEqual(aux_t1[1], 2.0 / 6.0, places=5)
        self.assertAlmostEqual(aux_t1[2], 1.0, places=5, msg='Going-first T1 must be excluded from attack denominator')
        self.assertAlmostEqual(aux_t1[3], 1.0, places=5)
        self.assertAlmostEqual(aux_t1[4], 4.0 / 6.0, places=5)
        self.assertAlmostEqual(aux_t1[5], 4.0 / 16.0, places=5)

        # Check T2 opp-turn promotion: survived T4, T5 Turo was NOT a KO -> next_opp_active_ko == 0.0
        aux_t2 = tr.compute_aux_targets(0, meta_t2_promo)
        self.assertAlmostEqual(aux_t2[0], 6.0 / 6.0, places=5)
        self.assertAlmostEqual(aux_t2[1], 0.0, places=5)
        self.assertAlmostEqual(aux_t2[2], 1.0, places=5)
        self.assertAlmostEqual(aux_t2[3], 0.0, places=5)

        # Check T5: Turo pickup must NOT count as active KO, and winning on T5 gives 1/1 = 1.0 attack continuity!
        aux_t5 = tr.compute_aux_targets(0, meta_t5)
        self.assertAlmostEqual(aux_t5[2], 1.0, places=5)
        self.assertAlmostEqual(aux_t5[3], 0.0, places=5)
        self.assertAlmostEqual(aux_t5[5], 0.0, places=5)

    def test_real_engine_checkup_poison_froslass_terminal_and_simultaneous_ko(self):
        """Real-engine regression for Problem 2: Checkup KOs (poison, Froslass, terminal, simultaneous tie)
        do NOT update `koTurn` and award prizes on a later packet, yet MUST be labeled next_opp_active_ko=1.0!"""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            pkt0 = env.reset(seed=501, decks=['preset-dragapult', 'preset-froslass'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                def _run_checkup_case(case_name, mutator_fn):
                    vis = _copy.deepcopy(pkt0['observation']['state'])
                    vis['turn'] = 3
                    vis['current'] = 0
                    mutator_fn(vis)
                    senv.recv(senv.send_determinize_many([{
                        'slotId': f'ck_{case_name}',
                        'visibleState': vis,
                        'knownDeckTop': {'cards': []},
                        'seat': 0,
                        'seed': 707,
                    }]))
                    # Step 1: end turn 3 -> triggers real engine checkup()!
                    st1 = senv.recv(senv.send_clone_and_step_many([{
                        'fromSlotId': f'ck_{case_name}',
                        'toSlotId': f'ck_{case_name}_run',
                        'actionSignature': canonical_action_signature({'type': 'end'}),
                        'rngSeed': 708,
                    }]))
                    tr = EpisodeAuxTracker()
                    # Feed pre-end-turn packet (turn 3 action)
                    pre_pkt = {
                        'player': 0,
                        'terminated': False,
                        'observation': {'state': vis},
                        'decision': {'kind': 'action', 'candidates': [{'id': 'end', 'action': {'type': 'end'}}]},
                    }
                    tr.observe_packet(pre_pkt)
                    meta = tr.snapshot_meta(pre_pkt, 0)
                    cur = st1[0]['transition']
                    tr.observe_packet(cur)
                    # Advance through any prize pick / promotion choices so multi-packet prize timing is exercised!
                    for _ in range(4):
                        dec = cur.get('decision')
                        if dec is None or dec.get('kind') != 'choice':
                            break
                        ch = dec['choice']
                        n_pick = max(int(ch.get('min', 0)), min(int(ch.get('max', 1)), len(ch.get('options') or [])))
                        sel_ids = [o['id'] for o in (ch.get('options') or [])[:n_pick]]
                        cur = senv.recv(senv.send_batch_step([{
                            'slotId': f'ck_{case_name}_run',
                            'selection': {'decisionId': dec['id'], 'operation': 'select', 'ids': sel_ids},
                        }]))[0]['transition']
                        tr.observe_packet(cur)
                    senv.recv(senv.send_release_slots([f'ck_{case_name}', f'ck_{case_name}_run']))
                    return tr.compute_aux_targets(0, meta), cur

                # Case 1: Mid-game poison Checkup KO (2 bench mons, 6 prizes each -> prize pick is on next packet!)
                def _mut_poison_mid(vis):
                    p0 = vis['players'][0]
                    p0['active'] = {'id': 'm_p0_act', 'stack': [{'id': 'c_p0_act', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 60, 'poisoned': True, 'turn': 1}
                    p0['bench'] = [{'id': 'm_p0_b1', 'stack': [{'id': 'c_p0_b1', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1}]
                aux_mid, _ = _run_checkup_case('poison_mid', _mut_poison_mid)
                self.assertEqual(aux_mid[3], 1.0, 'Mid-game poison checkup KO must set next_opp_active_ko=1.0')

                # Case 2: Game-ending poison Checkup KO (opponent has 1 prize left -> ends game during checkup!)
                def _mut_poison_term(vis):
                    p0, p1 = vis['players'][0], vis['players'][1]
                    p0['active'] = {'id': 'm_p0_act', 'stack': [{'id': 'c_p0_act', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 60, 'poisoned': True, 'turn': 1}
                    p0['bench'] = [{'id': 'm_p0_b1', 'stack': [{'id': 'c_p0_b1', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1}]
                    p1['prizes'] = [{'hidden': True}]
                aux_term, end_term = _run_checkup_case('poison_term', _mut_poison_term)
                self.assertTrue(end_term.get('terminated'))
                self.assertEqual(aux_term[3], 1.0, 'Terminal poison checkup KO must set next_opp_active_ko=1.0')

                # Case 3: Froslass Freezing Shroud Checkup KO (active has ability 'fez', 200 dmg on 210 HP)
                def _mut_froslass(vis):
                    p0, p1 = vis['players'][0], vis['players'][1]
                    p0['active'] = {'id': 'm_p0_fez', 'stack': [{'id': 'c_p0_fez', 'key': 'fez'}], 'energies': [], 'tool': None, 'damage': 200, 'turn': 1}
                    p0['bench'] = [{'id': 'm_p0_b1', 'stack': [{'id': 'c_p0_b1', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1}]
                    p1['bench'] = [{'id': 'm_p1_fros', 'stack': [{'id': 'c_p1_fros', 'key': 'froslass'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1}]
                aux_fros, _ = _run_checkup_case('froslass', _mut_froslass)
                self.assertEqual(aux_fros[3], 1.0, 'Froslass Freezing Shroud checkup KO must set next_opp_active_ko=1.0')

                # Case 4: Simultaneous Checkup KO tie (both actives poisoned at 10 HP left, 1 prize each -> finishes immediately without prize pick!)
                def _mut_simul_tie(vis):
                    p0, p1 = vis['players'][0], vis['players'][1]
                    p0['active'] = {'id': 'm_p0_act', 'stack': [{'id': 'c_p0_act', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 60, 'poisoned': True, 'turn': 1}
                    p1['active'] = {'id': 'm_p1_act', 'stack': [{'id': 'c_p1_act', 'key': 'snorunt'}], 'energies': [], 'tool': None, 'damage': 50, 'poisoned': True, 'turn': 1}
                    p0['prizes'] = [{'hidden': True}]
                    p1['prizes'] = [{'hidden': True}]
                aux_tie, end_tie = _run_checkup_case('simul_tie', _mut_simul_tie)
                self.assertTrue(end_tie.get('terminated'))
                self.assertEqual(aux_tie[3], 1.0, 'Simultaneous checkup KO tie must set next_opp_active_ko=1.0')

    def test_real_engine_joltik_zero_vs_nonzero_charge_effectiveness(self):
        """Real-engine regression for Problem 3: Joltik Charge finding 0 energies scores 0.0 effective attack,
        while Joltik Charge attaching >=1 energy from deck scores 1.0!"""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            pkt0 = env.reset(seed=601, decks=['preset-joltik', 'preset-fire'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                def _run_joltik_charge(case_name, *, pick_energy: bool):
                    vis = _copy.deepcopy(pkt0['observation']['state'])
                    vis['turn'] = 3
                    vis['current'] = 0
                    p0 = vis['players'][0]
                    p0['turns'] = 2
                    p0['active'] = {
                        'id': 'm_jolt', 'stack': [{'id': 'c_jolt', 'key': 'joltik'}],
                        'energies': [{'id': 'e_jolt_0', 'key': 'grass'}],
                        'tool': None, 'damage': 0, 'turn': 1,
                    }
                    p0['bench'] = [{
                        'id': 'm_hands', 'stack': [{'id': 'c_hands', 'key': 'ironHands'}],
                        'energies': [], 'tool': None, 'damage': 0, 'turn': 1,
                    }]
                    p0['hand'] = [{'id': 'h_boss_0', 'key': 'boss'}]
                    p0['discard'] = []
                    if not pick_energy:
                        # Put ALL remaining grass/lightning energies in discard so deck has 0 valid Joltik Charge energies!
                        dlist = p0.get('deckList') or {}
                        for ek in ('grass', 'lightning'):
                            n_e = int(dlist.get(ek, 0))
                            if ek == 'grass':
                                n_e = max(0, n_e - 1)  # 1 grass already on joltik
                            for k_i in range(n_e):
                                p0['discard'].append({'id': f'disc_{ek}_{k_i}', 'key': ek})
                    board_cards = 3  # joltik + 1 grass + ironHands
                    p0['deck'] = [{'hidden': True}] * (60 - len(p0['prizes']) - len(p0['hand']) - len(p0['discard']) - board_cards)

                    senv.recv(senv.send_determinize_many([{
                        'slotId': f'jc_{case_name}',
                        'visibleState': vis,
                        'knownDeckTop': {'cards': []},
                        'seat': 0,
                        'seed': 808,
                    }]))
                    atk_action = {'type': 'attack', 'id': 'm_jolt', 'index': 0}
                    st1 = senv.recv(senv.send_clone_and_step_many([{
                        'fromSlotId': f'jc_{case_name}',
                        'toSlotId': f'jc_{case_name}_run',
                        'actionSignature': canonical_action_signature(atk_action),
                        'rngSeed': 809,
                    }]))
                    self.assertIn('transition', st1[0], f'Joltik Charge step failed: {st1[0]}')
                    tr = EpisodeAuxTracker()
                    pre_pkt = {
                        'player': 0,
                        'terminated': False,
                        'observation': {'state': vis},
                        'decision': {'kind': 'action', 'candidates': [{'id': 'a_jc', 'action': atk_action}]},
                    }
                    tr.observe_packet(pre_pkt)
                    meta = tr.snapshot_meta(pre_pkt, 0)
                    tr.observe_selection(pre_pkt, {'actionId': 'a_jc'})
                    cur = st1[0]['transition']
                    tr.observe_packet(cur)
                    for _ in range(6):
                        dec = cur.get('decision')
                        if dec is None or dec.get('kind') != 'choice':
                            break
                        ch = dec['choice']
                        opts = ch.get('options') or []
                        if pick_energy:
                            n_pick = min(int(ch.get('max', 1)), len(opts))
                            sel_ids = [o['id'] for o in opts[:max(int(ch.get('min', 0)), n_pick)]]
                        else:
                            sel_ids = [o['id'] for o in opts[:int(ch.get('min', 0))]]
                        cur = senv.recv(senv.send_batch_step([{
                            'slotId': f'jc_{case_name}_run',
                            'selection': {'decisionId': dec['id'], 'operation': 'select', 'ids': sel_ids},
                        }]))[0]['transition']
                        tr.observe_packet(cur)
                    senv.recv(senv.send_release_slots([f'jc_{case_name}', f'jc_{case_name}_run']))
                    return tr, tr.compute_aux_targets(0, meta)

                tr_zero, aux_zero = _run_joltik_charge('zero', pick_energy=False)
                self.assertIn(3, tr_zero.attack_turns[0], 'Raw declared attack turn must still be recorded')
                self.assertNotIn(3, tr_zero.effective_attack_turns[0], '0-energy Joltik Charge must NOT count as effective attack')
                self.assertAlmostEqual(aux_zero[2], 0.0, places=5)

                tr_pos, aux_pos = _run_joltik_charge('pos', pick_energy=True)
                self.assertIn(3, tr_pos.effective_attack_turns[0], 'Energy-attaching Joltik Charge MUST count as effective attack')
                self.assertAlmostEqual(aux_pos[2], 1.0, places=5)

    def test_stage7_sh_fail_fast_on_missing_stage10_value_weights(self):
        """Regression for Problem 4: stage10-ablate & stage10-value-v4 must fail fast if ValueNet path is missing."""
        env_ablate = {
            **dict(os.environ),
            'PYTHON': sys.executable,
            'CKPT': str(CKPT),
            'STAGE10_VALUE': '/nonexistent/missing-v3.pt',
        }
        p1 = subprocess.run(
            ['bash', str(ROOT / 'stage7.sh'), 'stage10-ablate'],
            cwd=str(ROOT), env=env_ablate, capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(p1.returncode, 0, 'stage10-ablate must fail fast when STAGE10_VALUE does not exist')
        self.assertIn('STAGE10_VALUE=none', p1.stderr)

        env_v4 = {
            **dict(os.environ),
            'PYTHON': sys.executable,
            'STAGE10_VALUE_POLICY': str(CKPT),
            'STAGE10_VALUE_WARM': '/nonexistent/missing-warm-v3.pt',
        }
        p2 = subprocess.run(
            ['bash', str(ROOT / 'stage7.sh'), 'stage10-value-v4'],
            cwd=str(ROOT), env=env_v4, capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(p2.returncode, 0, 'stage10-value-v4 must fail fast when STAGE10_VALUE_WARM does not exist')
        self.assertIn('STAGE10_VALUE_WARM=none', p2.stderr)

    def test_compute_aux_loss_masking_and_legacy_compat(self):
        logits = torch.randn(4, AUX_TARGET_DIM, requires_grad=True)
        targets = torch.tensor([
            [0.5, 0.2, 1.0, 0.0, 0.33, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.33, 0.66, 0.5, 1.0, -0.5, 0.25],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype=torch.float32)

        # All-legacy batch (mask all False) -> 0 loss, 0 valid
        loss_zero, n0 = compute_aux_loss(logits, targets, torch.zeros(4, dtype=torch.bool))
        self.assertEqual(n0, 0)
        self.assertEqual(float(loss_zero.item()), 0.0)

        # Mixed V4 + legacy batch -> computes loss strictly on masked True rows
        mask = torch.tensor([True, False, True, False], dtype=torch.bool)
        loss_mix, n2 = compute_aux_loss(logits, targets, mask)
        self.assertEqual(n2, 2)
        self.assertTrue(bool(torch.isfinite(loss_mix)))
        loss_mix.backward()
        # Masked-out rows must receive EXACTLY zero gradient!
        self.assertEqual(float(logits.grad[1].abs().sum().item()), 0.0)
        self.assertEqual(float(logits.grad[3].abs().sum().item()), 0.0)
        self.assertGreater(float(logits.grad[0].abs().sum().item()), 0.0)

        # Legacy ValueSample without aux_targets attribute
        legacy = ValueSample(None, 1.0, 0, 'preset-fire', 'preset-joltik', 3, 'early', False)
        self.assertFalse(sample_has_aux(legacy))
        v4_s = ValueSample(None, 1.0, 0, 'preset-fire', 'preset-joltik', 3, 'early', False, aux_targets=(0.0,) * AUX_TARGET_DIM, has_aux=True)
        self.assertTrue(sample_has_aux(v4_s))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_value_v4_end_to_end_warmstart_merge_and_inference(self):
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            curriculum = stage7.Curriculum(cfg, catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')

            # 1. Collect real ValueNet episodes and verify every sample carries 6 valid auxiliary targets
            episodes = collect_value_episodes(
                env, encoder, {'primary': model}, cfg, curriculum, 2,
                seed=77711, num_envs=1, device='cpu', explore_ratio=0.5, samples_per_game=6,
            )
            all_samples = [s for ep in episodes for s in ep['samples']]
            self.assertGreater(len(all_samples), 0)
            for s in all_samples:
                self.assertTrue(sample_has_aux(s), 'Freshly collected samples must carry Stage 10 auxiliary targets')
                self.assertEqual(len(s.aux_targets), AUX_TARGET_DIM)
                for col, v in enumerate(s.aux_targets):
                    self.assertTrue(np.isfinite(v))
                    if col == 4:
                        self.assertTrue(-1.0 <= v <= 1.0)
                    else:
                        self.assertTrue(0.0 <= v <= 1.0)

            # 2. Verify ExIt episode collection ALSO exports ValueSamples with 6 valid auxiliary targets
            exit_scfg = SearchConfig(
                worlds=2, top_k=2, turn_horizon=2, max_sim_steps=24,
                choice_scope='board_hand_deck', search_depth=1, skip_prior_threshold=0.50,
            )
            exit_eps, _ = collect_exit_episodes(
                env, encoder, model, {'self': model}, curriculum, cfg,
                [{
                    'index': 0, 'seed': 88101, 'decks': ['preset-fire', 'preset-joltik'],
                    'learnerDeck': 'preset-fire', 'opponentDeck': 'preset-joltik',
                    'learnerSeat': 0, 'first': 0, 'opponentName': 'self',
                }],
                device='cpu', search_cfg=exit_scfg, custom_deck_file=cfg['stage7']['deck_file'],
                seed=88101, progress_every=0,
            )
            ex_vs = exit_eps[0].get('valueSamples') or []
            if exit_eps[0].get('terminated') and not exit_eps[0].get('truncated'):
                self.assertGreater(len(ex_vs), 0)
                for vs in ex_vs:
                    self.assertTrue(sample_has_aux(vs))

        # 3. End-to-end CLI smoke: train V4 (--aux-weight 0.25) warm-starting from V3 (if present)
        #    while merging a legacy dataset (has_aux=False) to verify mixed-batch masked multi-task training!
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Split collected samples into a V4 dataset + a legacy (has_aux=False) merge dataset
            half = max(1, len(all_samples) // 2)
            tr_v4 = [
                ValueSample(
                    encoded=s.encoded, target_prob=s.target_prob, episode_index=100 + i,
                    deck_id=s.deck_id, opponent_deck_id=s.opponent_deck_id,
                    turn=s.turn, phase_bucket=s.phase_bucket, exploratory=s.exploratory,
                    aux_targets=s.aux_targets, has_aux=True,
                )
                for i, s in enumerate(all_samples[:half])
            ]
            va_v4 = [
                ValueSample(
                    encoded=s.encoded, target_prob=s.target_prob, episode_index=200 + i,
                    deck_id=s.deck_id, opponent_deck_id=s.opponent_deck_id,
                    turn=s.turn, phase_bucket=s.phase_bucket, exploratory=s.exploratory,
                    aux_targets=s.aux_targets, has_aux=True,
                )
                for i, s in enumerate(all_samples[half:])
            ] or tr_v4[:1]
            # Legacy dataset: no aux_targets, shifted turn so fingerprint differs cleanly
            legacy_tr = [
                ValueSample(
                    encoded=s.encoded, target_prob=s.target_prob, episode_index=300 + i,
                    deck_id=s.deck_id, opponent_deck_id=s.opponent_deck_id,
                    turn=s.turn + 1, phase_bucket=s.phase_bucket, exploratory=s.exploratory,
                )
                for i, s in enumerate(tr_v4)
            ]

            v4_ds_path = td_path / 'v4_ds.pt'
            legacy_ds_path = td_path / 'legacy_ds.pt'
            out_dir = td_path / 'v4_out'
            torch.save({
                'version': VALUE_DATASET_VERSION, 'encoder': encoder.metadata,
                'dataset': {'games': 2}, 'train': tr_v4, 'val': va_v4,
            }, v4_ds_path)
            torch.save({
                'version': VALUE_DATASET_VERSION, 'encoder': encoder.metadata,
                'dataset': {'games': 1}, 'train': legacy_tr, 'val': [],
            }, legacy_ds_path)

            cmd = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--load-dataset', str(v4_ds_path),
                '--merge-datasets', str(legacy_ds_path),
                '--aux-weight', '0.25',
                '--epochs', '2',
                '--batch-size', '4',
                '--device', 'cpu',
                '--output', str(out_dir),
            ]
            if V3_CKPT.exists():
                cmd.extend(['--warm-start-value', str(V3_CKPT)])
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'V4 CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')

            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['auxDim'], AUX_TARGET_DIM)
            self.assertEqual(manifest['auxTargets'], list(AUX_TARGET_NAMES))
            self.assertAlmostEqual(manifest['auxWeight'], 0.25)
            self.assertIn('aux_loss', manifest['valDetailed'])
            self.assertEqual(set(manifest['valDetailed']['auxHeads'].keys()), set(AUX_TARGET_NAMES))

            # 4. Load trained V4 checkpoint via standard load_value_network() and verify zero-overhead inference!
            eval_fn, ck, kind = load_value_network(out_dir / 'best.pt', encoder, 'cpu')
            self.assertEqual(kind, VALUE_NET_KIND)
            self.assertEqual(ck['auxDim'], AUX_TARGET_DIM)
            batch = collate([s.encoded for s in va_v4[:2]], 'cpu')
            vals = eval_fn(batch)
            self.assertEqual(tuple(vals.shape), (min(2, len(va_v4)),))
            self.assertTrue(bool(torch.all(torch.isfinite(vals))))
            self.assertTrue(bool(torch.all((vals > -1.0) & (vals < 1.0))))

    def test_no_premature_end_override_on_high_prior_constructive_play(self):
        """P1 regression: index-0 `end` must never steal top-K slots on tiny (<5e-6) priors,
        and a stale `planned_action_sig` must not force search on a >=99%-prior constructive `play`."""
        pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'turn': 20, 'phase': 'play', 'current': 0,
                    'players': [
                        {'prizes': [{}] * 6, 'deck': [{}] * 25, 'hand': [{'id': '1-2', 'key': 'flareon'}],
                         'active': {'id': 'm0', 'stack': [{'id': 'c0', 'key': 'flareon'}], 'damage': 0, 'maxHP': 270}, 'bench': []},
                        {'prizes': [{}] * 6, 'deck': [{}] * 30, 'hand': [], 'active': None, 'bench': []},
                    ],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'id': 'a0', 'action': {'type': 'end'}},
                    {'id': 'a1', 'action': {'type': 'retreat'}},
                    {'id': 'a2', 'action': {'type': 'play', 'id': '1-57'}, 'features': {'cardKey': 'water'}},
                    {'id': 'a3', 'action': {'type': 'play', 'id': '1-45'}, 'features': {'cardKey': 'poffin'}},
                    {'id': 'a4', 'action': {'type': 'play', 'id': '1-2'}, 'features': {'cardKey': 'flareon'}},
                    {'id': 'a5', 'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                ],
            },
        }
        encoded = SimpleNamespace(mask=np.ones(6, dtype=bool))
        cfg = SearchConfig(top_k=3, skip_prior_threshold=0.85)
        # Case 1: top0 is `play 1-2` with prior=0.99999, stale planned_action_sig is `attack` -> must skip search!
        probs_hi = np.array([1e-9, 1e-9, 3e-6, 2e-6, 0.999994, 1e-6], dtype=np.float32)
        cands_hi = _select_root_candidates(
            pkt, encoded, probs_hi, cfg,
            planned_action_sig=canonical_action_signature({'type': 'attack', 'id': 'm0', 'index': 0}),
        )
        self.assertEqual(cands_hi, [4], 'Stale planned_action_sig must NOT force search over 99.999%-prior constructive play')

        # Case 2: prior=0.90 constructive play with stale planned_action_sig -> searches, and real plays beat index-0 `end`!
        probs_mid = np.array([1e-9, 1e-9, 4e-6, 3e-6, 0.90, 0.09999], dtype=np.float32)
        cands_mid = _select_root_candidates(
            pkt, encoded, probs_mid, cfg,
            planned_action_sig=canonical_action_signature({'type': 'attack', 'id': 'm0', 'index': 0}),
        )
        self.assertIn(4, cands_mid)
        self.assertIn(5, cands_mid)
        self.assertIn(2, cands_mid, 'Real playable card (prior=4e-6) must beat index-0 `end` (prior=1e-9) for top-K slot')
        self.assertNotIn(0, cands_mid, 'Near-zero prior `end` (<1e-4) must NOT steal top-K slot via index-0 tie-breaking')

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_phantom_dive_numeric_count_choice_search(self):
        """P0 #1 real-engine regression: Dragapult Phantom Dive `向 XX 分配几个？` pure numeric menu
        must be searched across all 6 counts (1..6) under `board`/`board_hand`/`board_hand_deck`
        with 0 failed branches even when raw prior puts 98% on `6个伤害指示物`."""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            pkt0 = env.reset(seed=611, decks=['preset-selfdestruct-dragapult', 'preset-fire'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            vis = _copy.deepcopy(pkt0['observation']['state'])
            vis['turn'] = 6
            vis['current'] = 0
            p0, p1 = vis['players'][0], vis['players'][1]
            p0['turns'] = 3
            p0['active'] = {
                'id': 'm_dpult', 'stack': [{'id': 'c_dpult', 'key': 'dragapult'}],
                'energies': [{'id': 'e_f0', 'key': 'fire'}, {'id': 'e_p0', 'key': 'psychic'}],
                'tool': None, 'damage': 0, 'turn': 2,
            }
            p0['bench'] = []
            p0['hand'] = []
            p0['discard'] = []
            p0['deck'] = [{'hidden': True}] * (60 - len(p0['prizes']) - 3)

            p1['active'] = {
                'id': 'm_opp_act', 'stack': [{'id': 'c_opp_act', 'key': 'charizard'}],
                'energies': [], 'tool': None, 'damage': 0, 'turn': 2,
            }
            p1['bench'] = [
                {'id': 'm_opp_b1', 'stack': [{'id': 'c_opp_b1', 'key': 'charmander'}], 'energies': [], 'tool': None, 'damage': 60, 'turn': 1},
                {'id': 'm_opp_b2', 'stack': [{'id': 'c_opp_b2', 'key': 'pidgey'}], 'energies': [], 'tool': None, 'damage': 10, 'turn': 1},
            ]

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'pd_base', 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 701,
                }]))
                atk_action = {'type': 'attack', 'id': 'm_dpult', 'index': 1}
                st1 = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'pd_base', 'toSlotId': 'pd_step1',
                    'actionSignature': canonical_action_signature(atk_action), 'rngSeed': 702,
                }]))
                self.assertIn('transition', st1[0], f'Phantom Dive failed: {st1[0]}')
                pkt_target = st1[0]['transition']
                self.assertEqual(pkt_target['decision']['kind'], 'choice')
                opts_t = pkt_target['decision']['choice']['options']
                b1_opt = next(o for o in opts_t if (o.get('mon') or {}).get('id') == 'm_opp_b1')
                sel_target = {'decisionId': pkt_target['decision']['id'], 'operation': 'select', 'ids': [b1_opt['id']]}
                pref_sel = semantic_choice_selection(pkt_target, sel_target)
                pkt_count = senv.recv(senv.send_batch_step([{'slotId': 'pd_step1', 'selection': sel_target}]))[0]['transition']
                self.assertEqual(pkt_count['decision']['kind'], 'choice')
                self.assertIn('分配几个', pkt_count['decision']['choice']['title'])

                ctrl = ChoiceController(pkt_count, allow_concede=False)
                enc = encoder.encode(pkt_count, ctrl, None)
                toks, _ = ctrl.menu()
                # Simulate raw PPO putting 98% prior on `6` (wasting 5 counters on 10-HP Charmander!)
                fake_prior = np.full(len(enc.mask), 1e-4, dtype=np.float32)
                for ti, t in enumerate(toks):
                    if t.kind == 'option':
                        val = pkt_count['decision']['choice']['options'][t.index].get('value')
                        fake_prior[ti] = 0.98 if val == 6 else 0.004
                fake_prior[~enc.mask] = 0.0
                fake_prior /= fake_prior.sum()

                for scope in ('board', 'board_hand', 'board_hand_deck'):
                    sc = SearchConfig(worlds=2, top_k=2, turn_horizon=1, max_sim_steps=20, choice_scope=scope, search_depth=1)
                    picked = _select_choice_candidates(pkt_count, ctrl, enc, fake_prior, sc, catalog=catalog)
                    self.assertEqual(len(picked), 6, f'scope={scope} must evaluate all 6 numeric counts (1..6), got {len(picked)}')

                tx_root = {
                    'visibleState': vis,
                    'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(atk_action),
                    'prefixSelections': [pref_sel],
                }
                searcher = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=2, top_k=2, turn_horizon=1, max_sim_steps=20, choice_scope='board_hand_deck', search_depth=1),
                )
                res = searcher.search_one(SearchRequest(
                    game_id='pd_num_test', packet=pkt_count, encoded=enc, prior_probs=fake_prior,
                    root_value=0.0, search_env=senv, seed=703, controller=ctrl, tx_root=tx_root,
                ))
                self.assertTrue(res.searched, 'Numeric count choice must be searched')
                self.assertEqual(res.failed_branches, 0, 'Numeric count choice replay must have 0 failed branches')
                self.assertEqual(len(res.candidate_q), 6, 'All 6 numeric counts (1..6) must produce valid Q estimates')
                senv.recv(senv.send_release_slots(['pd_base', 'pd_step1']))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_recon_directive_and_own_deck_choice_replay_zero_failed_branches(self):
        """P0 #2 real-engine regression:
        1) Drakloak Recon Directive (`侦察指令`) uses current packet's legally revealed `knownDeckTop`
           during `choice_replay` so BOTH top-2 choices succeed across all worlds with 0 failed branches!
        2) Own-deck search for 1-of cards WITHOUT BeliefTracker pins visible `choice.options` via
           `minOwnDeckCounts` so choice replay has 0 failed branches across 6 worlds!"""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            pkt0 = env.reset(seed=613, decks=['preset-selfdestruct-dragapult', 'preset-fire'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            vis = _copy.deepcopy(pkt0['observation']['state'])
            vis['turn'] = 4
            vis['current'] = 0
            p0 = vis['players'][0]
            p0['turns'] = 2
            p0['active'] = {
                'id': 'm_drak', 'stack': [{'id': 'c_drak', 'key': 'drakloak'}],
                'energies': [], 'tool': None, 'damage': 0, 'turn': 1,
            }
            p0['bench'] = []
            p0['hand'] = [{'id': 'h_pad_0', 'key': 'pad'}]
            p0['discard'] = []
            p0['deck'] = [{'hidden': True}] * (60 - len(p0['prizes']) - 2)

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                # --- Case A: Drakloak Recon Directive (2 distinct top cards, pre-action knownDeckTop EMPTY!) ---
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'rc_world', 'visibleState': vis,
                    'knownDeckTop': {'cards': [{'position': 1, 'key': 'boss'}, {'position': 2, 'key': 'hawlucha95'}]},
                    'seat': 0, 'seed': 811,
                }]))
                recon_action = {'type': 'ability', 'id': 'm_drak'}
                st_rc = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'rc_world', 'toSlotId': 'rc_choice',
                    'actionSignature': canonical_action_signature(recon_action), 'rngSeed': 812,
                }]))
                pkt_rc = st_rc[0]['transition']
                self.assertEqual(pkt_rc['decision']['kind'], 'choice')
                self.assertIn('侦察指令', pkt_rc['decision']['choice']['title'])
                self.assertEqual(len((pkt_rc['observation'].get('knownDeckTop') or {}).get('cards') or []), 2)

                # Pre-action tx_root had EMPTY knownDeckTop (real-game scenario before Recon peeks!)
                tx_root_rc = {
                    'visibleState': vis,
                    'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(recon_action),
                    'prefixSelections': [],
                }
                kt_out, min_counts = _extract_choice_replay_deck_constraints(pkt_rc, tx_root_rc)
                self.assertEqual([c['key'] for c in (kt_out or {}).get('cards', [])], ['boss', 'hawlucha95'])
                self.assertEqual(min_counts, {'boss': 1, 'hawlucha95': 1})

                ctrl_rc = ChoiceController(pkt_rc, allow_concede=False)
                enc_rc = encoder.encode(pkt_rc, ctrl_rc, None)
                probs_rc = np.zeros(len(enc_rc.mask), dtype=np.float32)
                probs_rc[enc_rc.mask] = 1.0 / max(1, int(enc_rc.mask.sum()))
                searcher_rc = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=4, top_k=2, turn_horizon=1, max_sim_steps=16, choice_scope='board_hand_deck', search_depth=1),
                )
                res_rc = searcher_rc.search_one(SearchRequest(
                    game_id='recon_test', packet=pkt_rc, encoded=enc_rc, prior_probs=probs_rc,
                    root_value=0.0, search_env=senv, seed=813, tracker_id=None,
                    controller=ctrl_rc, tx_root=tx_root_rc,
                ))
                self.assertTrue(res_rc.searched, 'Recon Directive must be searched under board_hand_deck')
                self.assertEqual(res_rc.failed_branches, 0, 'Recon Directive replay must have 0 failed branches across all 4 worlds')
                self.assertEqual(len(res_rc.candidate_q), 2, 'Both Recon Directive top-2 cards must be evaluated')

                # --- Case B: Own-deck search (`pad` = Poke Pad) with 1-of cards & NO BeliefTracker across 6 worlds ---
                pad_action = {'type': 'play', 'id': 'h_pad_0'}
                st_pad = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'rc_world', 'toSlotId': 'pad_choice',
                    'actionSignature': canonical_action_signature(pad_action), 'rngSeed': 814,
                }]))
                pkt_pad = st_pad[0]['transition']
                self.assertEqual(pkt_pad['decision']['kind'], 'choice')
                tx_root_pad = {
                    'visibleState': vis,
                    'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(pad_action),
                    'prefixSelections': [],
                }
                ctrl_pad = ChoiceController(pkt_pad, allow_concede=False)
                enc_pad = encoder.encode(pkt_pad, ctrl_pad, None)
                toks_pad, _ = ctrl_pad.menu()
                # Put high uniform prior on distinct options including 1-of `hawlucha95` so it is guaranteed selected!
                probs_pad = np.full(len(enc_pad.mask), 1e-4, dtype=np.float32)
                for ti, t in enumerate(toks_pad):
                    if t.kind == 'option':
                        ck = (pkt_pad['decision']['choice']['options'][t.index].get('card') or {}).get('key')
                        if ck in ('hawlucha95', 'dusknoir', 'dusclops'):
                            probs_pad[ti] = 0.30
                probs_pad[~enc_pad.mask] = 0.0
                probs_pad /= probs_pad.sum()
                searcher_pad = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=6, top_k=2, turn_horizon=1, max_sim_steps=16, choice_scope='board_hand_deck', deck_search_choice_top_k=3, search_depth=1),
                )
                res_pad = searcher_pad.search_one(SearchRequest(
                    game_id='pad_oneof_test', packet=pkt_pad, encoded=enc_pad, prior_probs=probs_pad,
                    root_value=0.0, search_env=senv, seed=815, tracker_id=None,
                    controller=ctrl_pad, tx_root=tx_root_pad,
                ))
                self.assertTrue(res_pad.searched, 'Poke Pad search must run')
                self.assertEqual(res_pad.failed_branches, 0, 'minOwnDeckCounts must prevent prizing visible 1-of options across all 6 worlds')
                self.assertGreaterEqual(len(res_pad.candidate_q), 2)
                senv.recv(senv.send_release_slots(['rc_world', 'rc_choice', 'pad_choice']))

    def test_numeric_overkill_penalties_generic_rules_and_protection_and_deferred_prefix(self):
        """Generic avoidable-overkill penalty:
        - Penalizes avoidable excess counters on 30-HP Budew when another unprotected bench target exists.
        - Returns 0 penalty (necessary overkill) when no other bench target exists or other target is protected
          by Rabsca (`sphere`), Jirachi (`veil`), or Mist Energy (`mist`).
        - Accurately accounts for deferred `prefixSelections` counter assignments and `back` resets."""
        catalog = {
            'cards': {
                'budew': {'kind': 'pokemon', 'hp': 30},
                'pidgey': {'kind': 'pokemon', 'hp': 60},
                'rabsca': {'kind': 'pokemon', 'hp': 70, 'ability': {'effect': 'sphere'}},
                'jirachi': {'kind': 'pokemon', 'hp': 70, 'ability': {'effect': 'veil'}},
                'mist': {'kind': 'energy', 'effect': 'mist'},
            }
        }
        options = [
            {'id': str(i), 'label': f'{i}个伤害指示物（{i * 10}HP）', 'value': i}
            for i in range(1, 7)
        ]
        entries = [(i - 1, {'optionSigs': [{'value': i}]}) for i in range(1, 7)]

        def _make_pkt(opp_bench, *, ff_max_hp=None, rem_opts=None):
            opts = rem_opts if rem_opts is not None else options
            ff = {'monsters': {m['id']: {'maxHP': (ff_max_hp or {}).get(m['id'], catalog['cards'][m['stack'][-1]['key']]['hp'])} for m in opp_bench}}
            return {
                'player': 0,
                'observation': {
                    'state': {
                        'phase': 'play', 'turn': 6, 'current': 0,
                        'players': [
                            {'active': {'id': 'own_a', 'stack': [{'id': 'c0', 'key': 'budew'}], 'energies': [], 'damage': 0}, 'bench': []},
                            {'active': {'id': 'opp_a', 'stack': [{'id': 'oc0', 'key': 'pidgey'}], 'energies': [], 'damage': 0}, 'bench': opp_bench},
                        ],
                    },
                    'fieldFacts': ff,
                },
                'decision': {'id': 'd1', 'kind': 'choice', 'choice': {'title': '幻影潜袭：向含羞苞分配几个？', 'min': 1, 'max': 1, 'options': opts}},
            }

        tx_budew = {'prefixSelections': [{'operation': 'select', 'optionSigs': [{'monId': 'm_budew'}]}]}

        # 1. Budew (30 HP) + unprotected Pidgey (60 HP): 1..3 -> 0, 4 -> 0.08, 5 -> 0.16, 6 -> 0.24
        pkt_open = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
            {'id': 'm_pidgey', 'stack': [{'id': 'c2', 'key': 'pidgey'}], 'energies': [], 'damage': 0},
        ])
        self.assertTrue(_is_pure_numeric_choice(pkt_open))
        pens = _numeric_overkill_penalties(pkt_open, tx_budew, entries, catalog=catalog)
        self.assertNotIn(0, pens)
        self.assertNotIn(1, pens)
        self.assertNotIn(2, pens)
        self.assertAlmostEqual(pens[3], 0.08, places=6)
        self.assertAlmostEqual(pens[4], 0.16, places=6)
        self.assertAlmostEqual(pens[5], 0.24, places=6)

        # 2. Necessary overkill: lone Budew OR other bench protected by Mist / Veil / Rabsca Sphere -> 0 penalty!
        pkt_lone = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
        ])
        self.assertEqual(_numeric_overkill_penalties(pkt_lone, tx_budew, entries, catalog=catalog), {})

        pkt_mist = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
            {'id': 'm_pidgey', 'stack': [{'id': 'c2', 'key': 'pidgey'}], 'energies': [{'id': 'em', 'key': 'mist'}], 'damage': 0},
        ])
        self.assertEqual(_numeric_overkill_penalties(pkt_mist, tx_budew, entries, catalog=catalog), {})

        pkt_veil = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
            {'id': 'm_jirachi', 'stack': [{'id': 'c2', 'key': 'jirachi'}], 'energies': [], 'damage': 0},
        ])
        self.assertEqual(_numeric_overkill_penalties(pkt_veil, tx_budew, entries, catalog=catalog), {})

        pkt_sphere = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
            {'id': 'm_rabsca', 'stack': [{'id': 'c2', 'key': 'rabsca'}], 'energies': [], 'damage': 0},
        ])
        self.assertEqual(_numeric_overkill_penalties(pkt_sphere, tx_budew, entries, catalog=catalog), {})

        # 3. Deferred prefixSelections: 2 counters already assigned to Budew, 4 remaining -> target_cap=1!
        opts4 = options[:4]
        entries4 = entries[:4]
        pkt_step2 = _make_pkt([
            {'id': 'm_budew', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0},
            {'id': 'm_pidgey', 'stack': [{'id': 'c2', 'key': 'pidgey'}], 'energies': [], 'damage': 0},
        ], rem_opts=opts4)
        tx_step2 = {
            'prefixSelections': [
                {'operation': 'select', 'optionSigs': [{'monId': 'm_budew'}]},
                {'operation': 'select', 'optionSigs': [{'value': 2}]},
                {'operation': 'select', 'optionSigs': [{'monId': 'm_budew'}]},
            ]
        }
        pens2 = _numeric_overkill_penalties(pkt_step2, tx_step2, entries4, catalog=catalog)
        self.assertNotIn(0, pens2, '1 remaining counter finishes Budew cleanly (0 penalty)')
        self.assertAlmostEqual(pens2[1], 0.08, places=6)
        self.assertAlmostEqual(pens2[2], 0.16, places=6)
        self.assertAlmostEqual(pens2[3], 0.24, places=6)

        # After `back` on target selection (clears deferred assigned), target_cap returns to 3!
        tx_after_back = {
            'prefixSelections': [
                {'operation': 'select', 'optionSigs': [{'monId': 'm_budew'}]},
                {'operation': 'select', 'optionSigs': [{'value': 2}]},
                {'operation': 'back', 'optionSigs': []},
                {'operation': 'select', 'optionSigs': [{'monId': 'm_budew'}]},
            ]
        }
        pens_back = _numeric_overkill_penalties(pkt_open, tx_after_back, entries, catalog=catalog)
        self.assertNotIn(2, pens_back, 'After full back reset, 3 counters on 30-HP Budew has 0 penalty')
        self.assertAlmostEqual(pens_back[5], 0.24, places=6)

    def test_single_remaining_damage_counter_never_falls_back_to_back_loop(self):
        """Regression for seed=928073 policy_loop: when only 1 counter remains (`options=[1个]` + `back`),
        or only 1 bench target remains (`options=[mon]` + `back`), `_select_choice_candidates` must
        return the sole legal option even if raw PPO puts 99% prior on `back`."""
        sc = SearchConfig(choice_scope='board_hand_deck')

        # 1. Numeric count menu with remaining=1 (`options=[1个]` + `backLabel`)
        pkt_num1 = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play', 'turn': 5, 'current': 0,
                    'players': [
                        {'active': None, 'bench': [], 'hand': [], 'discard': [], 'prizes': [{}] * 6, 'deck': [{}] * 30},
                        {'active': None, 'bench': [{'id': 'm_b', 'stack': [{'id': 'c1', 'key': 'budew'}], 'energies': [], 'damage': 0}],
                         'hand': [], 'discard': [], 'prizes': [{}] * 6, 'deck': [{}] * 30},
                    ],
                },
            },
            'decision': {
                'id': 'd_num1', 'kind': 'choice',
                'allowedOperations': ['select', 'back'],
                'choice': {
                    'title': '幻影潜袭：向含羞苞分配几个？', 'min': 1, 'max': 1,
                    'backLabel': '重新选择宝可梦',
                    'options': [{'id': '1', 'label': '1个伤害指示物（10HP）', 'value': 1}],
                },
            },
        }
        ctrl1 = ChoiceController(pkt_num1, allow_concede=False)
        toks1, mask1 = ctrl1.menu()
        opt_i = next(i for i, t in enumerate(toks1) if t.kind == 'option')
        back_i = next(i for i, t in enumerate(toks1) if t.kind == 'back')
        priors1 = np.zeros(len(toks1), dtype=np.float32)
        priors1[back_i] = 0.99
        priors1[opt_i] = 0.01
        picked1 = _select_choice_candidates(pkt_num1, ctrl1, SimpleNamespace(mask=np.array(mask1, dtype=bool)), priors1, sc)
        self.assertEqual(len(picked1), 1, 'Must return sole numeric option `1个` instead of empty list falling back to `back`')
        self.assertEqual(picked1[0][0], opt_i)

        # 2. Damage-counter target menu with only 1 bench target + `backLabel`
        pkt_tgt1 = {
            'player': 0,
            'observation': pkt_num1['observation'],
            'decision': {
                'id': 'd_tgt1', 'kind': 'choice',
                'allowedOperations': ['select', 'back'],
                'choice': {
                    'title': '幻影潜袭：选择放置伤害指示物的备战目标（还剩1个）', 'min': 1, 'max': 1,
                    'backLabel': '重新分配全部',
                    'options': [{'id': 'm_b', 'mon': pkt_num1['observation']['state']['players'][1]['bench'][0],
                                 'hint': '已分配2个；每个指示物扣除10HP'}],
                },
            },
        }
        ctrl2 = ChoiceController(pkt_tgt1, allow_concede=False)
        toks2, mask2 = ctrl2.menu()
        opt2_i = next(i for i, t in enumerate(toks2) if t.kind == 'option')
        back2_i = next(i for i, t in enumerate(toks2) if t.kind == 'back')
        priors2 = np.zeros(len(toks2), dtype=np.float32)
        priors2[back2_i] = 0.99
        priors2[opt2_i] = 0.01
        picked2 = _select_choice_candidates(pkt_tgt1, ctrl2, SimpleNamespace(mask=np.array(mask2, dtype=bool)), priors2, sc)
        self.assertEqual(len(picked2), 1, 'Must return sole bench target instead of empty list falling back to `back`')
        self.assertEqual(picked2[0][0], opt2_i)

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_real_engine_budew_30hp_phantom_dive_allocates_three_not_six(self):
        """P0 real-engine regression: Dragapult Phantom Dive targeting 30-HP Budew (`含羞苞`) with
        another unprotected bench Pokemon and 99.9995% raw PPO prior on `6个` must NOT skip search,
        must evaluate all 6 counts with 0 failed branches, and must allocate 3 (not overkill 6)!"""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            val_fn = None
            if V3_CKPT.exists():
                val_fn, _, _ = load_value_network(V3_CKPT, encoder, 'cpu')
            pkt0 = env.reset(seed=619, decks=['preset-selfdestruct-dragapult', 'preset-dragapult'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            vis = _copy.deepcopy(pkt0['observation']['state'])
            vis['turn'] = 6
            vis['current'] = 0
            p0, p1 = vis['players'][0], vis['players'][1]
            p0['turns'] = 3
            p0['active'] = {
                'id': 'm_dpult', 'stack': [{'id': 'c_dpult', 'key': 'dragapult'}],
                'energies': [{'id': 'e_f0', 'key': 'fire'}, {'id': 'e_p0', 'key': 'psychic'}],
                'tool': None, 'damage': 0, 'turn': 2,
            }
            p0['bench'] = [
                {'id': 'm_drak0', 'stack': [{'id': 'c_drak0', 'key': 'drakloakM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
            ]
            p0['hand'] = []
            p0['discard'] = []
            p0['deck'] = [{'hidden': True}] * (60 - len(p0['prizes']) - 4)

            p1['active'] = {
                'id': 'm_opp_act', 'stack': [{'id': 'c_opp_act', 'key': 'dragapult'}],
                'energies': [{'id': 'oe1', 'key': 'fire'}], 'tool': None, 'damage': 0, 'turn': 2,
            }
            p1['bench'] = [
                {'id': 'm_opp_budew', 'stack': [{'id': 'c_opp_budew', 'key': 'budew'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
                {'id': 'm_opp_dreepy', 'stack': [{'id': 'c_opp_dreepy', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
            ]

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'bd_base', 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 919001,
                }]))
                atk_action = {'type': 'attack', 'id': 'm_dpult', 'index': 1}
                st1 = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'bd_base', 'toSlotId': 'bd_step1',
                    'actionSignature': canonical_action_signature(atk_action), 'rngSeed': 919002,
                }]))
                self.assertIn('transition', st1[0])
                pkt_target = st1[0]['transition']
                opts_t = pkt_target['decision']['choice']['options']
                budew_opt = next(o for o in opts_t if (o.get('mon') or {}).get('id') == 'm_opp_budew')
                sel_target = {'decisionId': pkt_target['decision']['id'], 'operation': 'select', 'ids': [budew_opt['id']]}
                pref_sel = semantic_choice_selection(pkt_target, sel_target)
                pkt_count = senv.recv(senv.send_batch_step([{'slotId': 'bd_step1', 'selection': sel_target}]))[0]['transition']
                self.assertEqual(pkt_count['decision']['kind'], 'choice')
                self.assertIn('含羞苞', pkt_count['decision']['choice']['title'])

                ctrl = ChoiceController(pkt_count, allow_concede=False)
                enc = encoder.encode(pkt_count, ctrl, None)
                toks, _ = ctrl.menu()
                tok_to_val = {}
                # Reproduce exact extreme 99.9995% raw PPO prior on `6个` (overkill!)
                extreme_prior = np.zeros(len(enc.mask), dtype=np.float32)
                for ti, t in enumerate(toks):
                    if t.kind == 'option':
                        val = int(pkt_count['decision']['choice']['options'][t.index]['value'])
                        tok_to_val[ti] = val
                        extreme_prior[ti] = 0.999995 if val == 6 else 1e-6
                extreme_prior[~enc.mask] = 0.0
                extreme_prior /= extreme_prior.sum()

                sc = SearchConfig(
                    worlds=3, top_k=3, turn_horizon=2, max_sim_steps=32,
                    choice_scope='board_hand_deck', search_depth=1,
                )
                picked = _select_choice_candidates(pkt_count, ctrl, enc, extreme_prior, sc, catalog=catalog)
                self.assertEqual(len(picked), 6, '99.9995% raw prior on numeric count menu must NEVER skip search')

                tx_root = {
                    'visibleState': vis,
                    'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(atk_action),
                    'prefixSelections': [pref_sel],
                }
                searcher = GumbelISSearcher(encoder, model, 'cpu', sc, value_eval_fn=val_fn)
                res = searcher.search_one(SearchRequest(
                    game_id='budew_30hp_test', packet=pkt_count, encoded=enc, prior_probs=extreme_prior,
                    root_value=0.0, search_env=senv, seed=919003, controller=ctrl, tx_root=tx_root,
                ))
                self.assertTrue(res.searched, 'Budew 30-HP count choice must enter search')
                self.assertEqual(res.failed_branches, 0, 'Budew 30-HP count choice must have 0 failed branches')
                self.assertEqual(len(res.candidate_q), 6, 'All 6 counts must be evaluated')
                chosen_val = tok_to_val[int(res.action_index)]
                val_to_tok = {v: ti for ti, v in tok_to_val.items()}
                self.assertLessEqual(chosen_val, 3, f'Expected non-overkill allocation <=3 on 30-HP Budew, got {chosen_val} (Q={res.candidate_q})')
                self.assertEqual(int(np.argmax(res.improved_probs)), int(res.action_index))
                self.assertAlmostEqual(float(res.improved_probs[val_to_tok[6]]), 0.0, places=5, msg='Pruned overkill 6 must receive 0 improved policy mass')

                # Case B: 2 own prizes remaining, bench has 30-HP Budew + 30-HP-left Dreepy (40/70 dmg):
                # ONLY exact `3` on Budew (+ `3` on Dreepy) scores a double-KO win! `1`/`2` miss Budew KO,
                # and `4`/`5`/`6` are both avoidable overkill and miss Dreepy KO -> must allocate exact `3`!
                vis_win = _copy.deepcopy(vis)
                vis_win['players'][0]['prizes'] = [{'hidden': True}, {'hidden': True}]
                vis_win['players'][0]['deck'] = [{'hidden': True}] * (60 - 2 - 4)
                vis_win['players'][1]['bench'][1]['damage'] = 40  # Dreepy 70 HP - 40 dmg = 30 HP left
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'bd_win_base', 'visibleState': vis_win, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 919011,
                }]))
                st_win = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'bd_win_base', 'toSlotId': 'bd_win_step1',
                    'actionSignature': canonical_action_signature(atk_action), 'rngSeed': 919012,
                }]))
                pkt_wt = st_win[0]['transition']
                bw_opt = next(o for o in pkt_wt['decision']['choice']['options'] if (o.get('mon') or {}).get('id') == 'm_opp_budew')
                sel_wt = {'decisionId': pkt_wt['decision']['id'], 'operation': 'select', 'ids': [bw_opt['id']]}
                pref_wt = semantic_choice_selection(pkt_wt, sel_wt)
                pkt_wc = senv.recv(senv.send_batch_step([{'slotId': 'bd_win_step1', 'selection': sel_wt}]))[0]['transition']
                ctrl_w = ChoiceController(pkt_wc, allow_concede=False)
                enc_w = encoder.encode(pkt_wc, ctrl_w, None)
                toks_w, _ = ctrl_w.menu()
                tok_to_val_w = {}
                extreme_w = np.zeros(len(enc_w.mask), dtype=np.float32)
                for ti, t in enumerate(toks_w):
                    if t.kind == 'option':
                        val = int(pkt_wc['decision']['choice']['options'][t.index]['value'])
                        tok_to_val_w[ti] = val
                        extreme_w[ti] = 0.999995 if val == 6 else 1e-6
                extreme_w[~enc_w.mask] = 0.0
                extreme_w /= extreme_w.sum()
                res_w = searcher.search_one(SearchRequest(
                    game_id='budew_30hp_win_test', packet=pkt_wc, encoded=enc_w, prior_probs=extreme_w,
                    root_value=0.0, search_env=senv, seed=919013, controller=ctrl_w,
                    tx_root={
                        'visibleState': vis_win, 'knownDeckTop': {'cards': []},
                        'rootActionSig': canonical_action_signature(atk_action), 'prefixSelections': [pref_wt],
                    },
                ))
                self.assertTrue(res_w.searched)
                self.assertEqual(res_w.failed_branches, 0)
                self.assertEqual(tok_to_val_w[int(res_w.action_index)], 3, f'2-prize double-KO (30-HP Budew + 30-HP Dreepy) must allocate exact 3, got {tok_to_val_w[int(res_w.action_index)]} (Q={res_w.candidate_q})')

                # Case C: FULL end-to-end multi-step Phantom Dive execution with REAL policy + REAL ValueNet V3
                # + GuardedSession (CancelGuard) on the exact 2-prize double-KO board (30-HP Budew + 30-HP Dreepy):
                # Must execute ALL target + count decisions cleanly (3 on Budew + 3 on Dreepy -> 2 prizes WIN!)
                # with 0 overkill, 0 policy_loop, 0 back clicks, and 0 failed branches!
                from training.rl.cancel_guard import GuardedSession
                sc_full = SearchConfig(
                    worlds=3, top_k=3, turn_horizon=2, max_sim_steps=48,
                    choice_scope='board_hand_deck', search_depth=2,
                )
                searcher_full = GumbelISSearcher(encoder, model, 'cpu', sc_full, value_eval_fn=val_fn)
                sess = GuardedSession(encoder, {'allow_concede': False, 'cancel_guard': True})
                pkt_cur = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'bd_win_base', 'toSlotId': 'bd_full_run',
                    'actionSignature': canonical_action_signature(atk_action), 'rngSeed': 919020,
                }]))[0]['transition']
                tx_full = {
                    'visibleState': vis_win,
                    'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(atk_action),
                    'prefixSelections': [],
                }
                step_trace = []
                dmg_steps = []
                for step_n in range(12):
                    st_now = pkt_cur['observation']['state']
                    if st_now.get('phase') == 'finished' or pkt_cur.get('decision') is None:
                        break
                    self.assertEqual(pkt_cur['decision']['kind'], 'choice', f'Expected choice during Phantom Dive, got {pkt_cur["decision"]["kind"]}')
                    enc_c, fb_c = sess.prepare(pkt_cur)
                    self.assertFalse(fb_c['stop'], f'CancelGuard/policy_loop triggered at step {step_n}: trace={step_trace}')
                    with torch.no_grad():
                        dist_c, val_c = model(collate([enc_c], 'cpu'))
                        probs_c = dist_c.probs[0].detach().cpu().numpy()
                        rv_c = float(val_c[0].item())
                    ctrl_c = ChoiceController(pkt_cur, allow_concede=False)
                    title_c = pkt_cur['decision']['choice']['title']
                    is_dmg_step = _is_damage_counter_target_choice(pkt_cur) or _is_pure_numeric_choice(pkt_cur)
                    res_c = searcher_full.search_one(SearchRequest(
                        game_id=f'budew_full_{step_n}', packet=pkt_cur, encoded=enc_c, prior_probs=probs_c,
                        root_value=rv_c, search_env=senv, seed=919030 + step_n * 17,
                        controller=ctrl_c, tx_root=tx_full, session_history=sess.history,
                    ))
                    if is_dmg_step:
                        self.assertTrue(res_c.searched, f'Damage-counter step {step_n} ({title_c}) must enter search')
                        self.assertEqual(res_c.failed_branches, 0, f'Damage-counter step {step_n} must have 0 failed branches')
                    ctrl_s, tok_s, sel_s, tr_s = sess.begin_step(pkt_cur, int(res_c.action_index), {}, rv_c, capture_trace=False)
                    if sel_s is None:
                        pkt_cur, _ = sess.finish_step(pkt_cur, ctrl_s, tok_s, None, pkt_cur, tr_s)
                        continue
                    self.assertNotEqual(sel_s.get('operation'), 'back', f'Must never click back during 3+3 double KO: trace={step_trace}')
                    sem_s = semantic_choice_selection(pkt_cur, sel_s)
                    step_trace.append((title_c, sem_s))
                    if is_dmg_step:
                        dmg_steps.append((title_c, sem_s))
                    tx_full['prefixSelections'].append(sem_s)
                    after_c = senv.recv(senv.send_batch_step([{'slotId': 'bd_full_run', 'selection': sel_s}]))[0]['transition']
                    pkt_cur, _ = sess.finish_step(pkt_cur, ctrl_s, tok_s, sel_s, after_c, tr_s)

                final_state = pkt_cur['observation']['state']
                self.assertEqual(final_state['phase'], 'finished', f'3+3 double KO must win immediately! trace={step_trace}, logs={final_state.get("logs", [])[-6:]}')
                self.assertEqual(final_state['winner'], 0, f'Seat 0 must win via 3+3 double KO! trace={step_trace}')
                self.assertEqual(len(final_state['players'][0]['prizes']), 0, 'Seat 0 must take all 2 remaining prizes')
                self.assertEqual(len(dmg_steps), 4, f'Clean 3+3 split takes exactly 4 damage-counter steps (target->3->target->3), got {len(dmg_steps)}: {dmg_steps}')
                log_texts = [str(l.get('text', l) if isinstance(l, dict) else l) for l in (final_state.get('logs') or [])]
                self.assertTrue(any('含羞苞放置3个伤害指示物' in t for t in log_texts), f'Expected 3 counters on Budew in logs: {log_texts[-8:]}')
                self.assertTrue(any('多龙梅西亚放置3个伤害指示物' in t for t in log_texts), f'Expected 3 counters on Dreepy in logs: {log_texts[-8:]}')
                # Also verify target-menu penalty helper directly on saturated Budew + unprotected Dreepy
                pkt_sat = {
                    'player': 0,
                    'observation': {
                        'state': vis_win,
                        'fieldFacts': {'monsters': {'m_opp_budew': {'maxHP': 30}, 'm_opp_dreepy': {'maxHP': 70}}},
                    },
                    'decision': {
                        'id': 'd_sat', 'kind': 'choice',
                        'choice': {
                            'title': '幻影潜袭：选择放置伤害指示物的备战目标（还剩3个）',
                            'min': 1, 'max': 1,
                            'options': [
                                {'id': 'o0', 'mon': vis_win['players'][1]['bench'][0], 'hint': '已分配3个；每个指示物扣除10HP'},
                                {'id': 'o1', 'mon': vis_win['players'][1]['bench'][1], 'hint': '已分配0个；每个指示物扣除10HP'},
                            ],
                        },
                    },
                }
                self.assertTrue(_is_damage_counter_target_choice(pkt_sat))
                t_pens = _damage_counter_target_penalties(
                    pkt_sat, None,
                    [(0, {'optionSigs': [{'monId': 'm_opp_budew'}]}), (1, {'optionSigs': [{'monId': 'm_opp_dreepy'}]})],
                    catalog=catalog,
                )
                self.assertIn(0, t_pens, 'Already-lethal-assigned Budew (3/3) must be penalized on target menu')
                self.assertNotIn(1, t_pens, 'Unsaturated Dreepy (0/3) must have 0 penalty on target menu')
                senv.recv(senv.send_release_slots(['bd_base', 'bd_step1', 'bd_win_base', 'bd_win_step1', 'bd_full_run']))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_ability_and_attack_guarded_against_stale_planned_end_override(self):
        """P1 regression:
        1) 99.999%-prior `ability` and `attack` skip forced search from a stale `planned_action_sig` (`end`).
        2) When `ability` or `attack` (prior=0.95) DOES enter search ONLY via stale `planned_action_sig = end`
           (`plan_only_force=True`), `forced_prior_mix` is disabled (`eff_prior_mix=1.0`), so `0%`-prior `end`
           cannot flip high-confidence `ability`/`attack` on ordinary non-terminal Q gains.
        3) Tier-1 confirmed lethal win and Tier-2 forced-loss avoidance STILL override unconditionally!"""
        import copy as _copy
        # --- Part 1: Unit checks on `_select_root_candidates(..., return_meta=True)` ---
        pkt_unit = {
            'player': 0,
            'observation': {
                'state': {
                    'turn': 8, 'phase': 'play', 'current': 0,
                    'players': [
                        {'prizes': [{}] * 6, 'deck': [{}] * 25, 'hand': [{'id': 'h1', 'key': 'nest'}],
                         'active': {'id': 'm0', 'stack': [{'id': 'c0', 'key': 'dragapult'}], 'damage': 0, 'maxHP': 320},
                         'bench': [{'id': 'm1', 'stack': [{'id': 'c1', 'key': 'drakloak'}], 'damage': 0, 'maxHP': 90}]},
                        {'prizes': [{}] * 6, 'deck': [{}] * 25, 'hand': [], 'active': None, 'bench': []},
                    ],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'id': 'a0', 'action': {'type': 'end'}},
                    {'id': 'a1', 'action': {'type': 'ability', 'id': 'm1'}},
                    {'id': 'a2', 'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                    {'id': 'a3', 'action': {'type': 'play', 'id': 'h1'}, 'features': {'cardKey': 'nest'}},
                ],
            },
        }
        enc_unit = SimpleNamespace(mask=np.ones(4, dtype=bool))
        sc_unit = SearchConfig(top_k=3, skip_prior_threshold=0.85)
        stale_end_sig = canonical_action_signature({'type': 'end'})

        for top_idx, label in [(1, 'ability'), (2, 'attack'), (3, 'play')]:
            # 99.999% prior -> must skip search despite stale planned_action_sig = end!
            p_999 = np.full(4, 1e-7, dtype=np.float32)
            p_999[top_idx] = 0.99999
            p_999 /= p_999.sum()
            cands_hi, meta_hi = _select_root_candidates(
                pkt_unit, enc_unit, p_999, sc_unit, planned_action_sig=stale_end_sig, return_meta=True,
            )
            self.assertEqual(cands_hi, [top_idx], f'99.999% {label} must skip stale planned_action_sig=end')
            self.assertFalse(meta_hi['plan_only_force'])
            self.assertFalse(meta_hi['tactical_force'])

            # 95% prior (< 0.99, >= 0.85) -> enters search with plan_only_force=True, tactical_force=False
            p_95 = np.array([1e-9, 0.015, 0.015, 0.02], dtype=np.float32)
            p_95[top_idx] = 0.95
            p_95 /= p_95.sum()
            cands_mid, meta_mid = _select_root_candidates(
                pkt_unit, enc_unit, p_95, sc_unit, planned_action_sig=stale_end_sig, return_meta=True,
            )
            self.assertIn(top_idx, cands_mid)
            self.assertIn(0, cands_mid)
            self.assertTrue(meta_mid['plan_only_force'], f'95% {label} with stale end must set plan_only_force=True')
            self.assertFalse(meta_mid['tactical_force'])

        # --- Part 2: Controlled `GumbelISSearcher.search_one` end-to-end check on real SearchEnv ---
        # Verify that under `plan_only_force=True`, `0%`-prior `end` CANNOT flip 95%-prior `ability` or `attack`
        # even when controlled ValueNet favors `end` by +0.40 on non-terminal leaves!
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            pkt0 = env.reset(seed=623, decks=['preset-selfdestruct-dragapult', 'preset-fire'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            vis = _copy.deepcopy(pkt0['observation']['state'])
            vis['turn'] = 6
            vis['current'] = 0
            p0, p1 = vis['players'][0], vis['players'][1]
            p0['turns'] = 3
            p0['active'] = {
                'id': 'm_dpult', 'stack': [{'id': 'c_dpult', 'key': 'dragapult'}],
                'energies': [{'id': 'e_f0', 'key': 'fire'}, {'id': 'e_p0', 'key': 'psychic'}],
                'tool': None, 'damage': 0, 'turn': 2,
            }
            p0['bench'] = [
                {'id': 'm_drak0', 'stack': [{'id': 'c_drak0', 'key': 'drakloakM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
            ]
            p0['hand'] = []
            p0['discard'] = []
            p0['deck'] = [{'hidden': True}] * (60 - len(p0['prizes']) - 4)
            p1['active'] = {
                'id': 'm_opp_act', 'stack': [{'id': 'c_opp_act', 'key': 'charizard'}],
                'energies': [], 'tool': None, 'damage': 0, 'turn': 2,
            }
            p1['bench'] = [
                {'id': 'm_opp_b1', 'stack': [{'id': 'c_opp_b1', 'key': 'pidgey'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
            ]

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                pkt_real = senv.recv(senv.send_determinize_many([{
                    'slotId': 'pf_base', 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 923,
                }]))[0]['packet']
                cands_real = pkt_real['decision']['candidates']
                end_i = next(i for i, c in enumerate(cands_real) if c['action']['type'] == 'end')
                ab_i = next(i for i, c in enumerate(cands_real) if c['action']['type'] == 'ability')
                atk_i = next(i for i, c in enumerate(cands_real) if c['action']['type'] == 'attack')
                enc_real = encoder.encode(pkt_real, ChoiceController(pkt_real, allow_concede=False), None)

                # Controlled ValueNet that genuinely favors passive `end` by +0.45 Q on non-terminal leaves
                # (enough to flip under `forced_prior_mix=0.35`, since 3.0*0.45=1.35 > ln(0.675/0.325)=0.73,
                #  but MUST NOT flip when `plan_only_force=True` disables `forced_prior_mix` -> eff_prior_mix=1.0!)
                leaf_pkts = []
                orig_encode = encoder.encode

                class _LeafTrackingEncoder:
                    def __getattr__(self, name):
                        return getattr(encoder, name)

                    def encode(self, pkt, ctrl=None, hist=None):
                        leaf_pkts.append(pkt)
                        return orig_encode(pkt, ctrl, hist)

                def _pro_end_value_fn(batch):
                    n = int(batch['mask'].shape[0])
                    recent = leaf_pkts[-n:]
                    vals = []
                    for lp in recent:
                        st = (lp.get('observation') or {}).get('state') or {}
                        pls = st.get('players') or []
                        p0_l = pls[0] if len(pls) > 0 else {}
                        p1_l = pls[1] if len(pls) > 1 else {}
                        opp_dmg = int((p1_l.get('active') or {}).get('damage') or 0)
                        own_hand_n = len(p0_l.get('hand') or [])
                        own_drak_used = 'm_drak0' in (p0_l.get('usedAbilities') or [])
                        # Passive `end` leaves opp active undamaged and Drakloak unused (and hand empty on turn start)
                        is_passive_end = (opp_dmg == 0 and not own_drak_used and own_hand_n <= 1)
                        seat_l = int(lp.get('player', 0))
                        sign_l = 1.0 if seat_l == 0 else -1.0
                        target_root_v = 0.55 if is_passive_end else 0.10
                        vals.append(sign_l * target_root_v)
                    return torch.tensor(vals, dtype=torch.float32)

                sc_real = SearchConfig(
                    worlds=2, top_k=2, turn_horizon=1, max_sim_steps=10,
                    skip_prior_threshold=0.85, search_depth=1, forced_prior_mix=0.35,
                )
                searcher = GumbelISSearcher(_LeafTrackingEncoder(), model, 'cpu', sc_real, value_eval_fn=_pro_end_value_fn)

                for top_i, other_i, label in [(ab_i, atk_i, 'ability'), (atk_i, ab_i, 'attack')]:
                    leaf_pkts.clear()
                    p_ctrl = np.zeros(len(enc_real.mask), dtype=np.float32)
                    p_ctrl[enc_real.mask] = 1e-5
                    p_ctrl[end_i] = 1e-9
                    p_ctrl[other_i] = 0.05
                    p_ctrl[top_i] = 0.95
                    p_ctrl /= p_ctrl.sum()
                    self.assertAlmostEqual(float(p_ctrl[top_i]), 0.95, places=2)
                    res = searcher.search_one(SearchRequest(
                        game_id=f'plan_only_{label}', packet=pkt_real, encoded=enc_real,
                        prior_probs=p_ctrl, root_value=0.0, search_env=senv, seed=924,
                        planned_action_sig=stale_end_sig,
                    ))
                    self.assertTrue(res.searched, f'95% {label} with stale end must enter plan_only_force search')
                    self.assertIn(end_i, res.candidate_q)
                    self.assertIn(top_i, res.candidate_q)
                    self.assertGreater(
                        res.candidate_q[end_i], res.candidate_q[top_i] + 0.30,
                        f'Controlled ValueNet must give end +0.45 Q edge over {label} (got Q={res.candidate_q})',
                    )
                    self.assertEqual(res.action_index, top_i, f'0%-prior stale end must NOT override 95%-prior {label} under plan_only_force')
                    self.assertFalse(res.flipped_top1)
                senv.recv(senv.send_release_slots(['pf_base']))

        # --- Part 3: Verify Tier-1 lethal & Tier-2 survival STILL override 95%-prior action when forced_prior_mix=1.0 ---
        mask3 = np.array([True, True, True], dtype=bool)
        p3 = np.array([1e-9, 0.95, 0.05], dtype=np.float32)  # 0=end, 1=attack/ability, 2=other
        # Ordinary non-terminal Q (+0.40 on 0%-prior `end`) MUST NOT flip when forced_prior_mix=1.0
        best_norm, _, _, _, _ = _select_root_decision_from_q(
            p3, mask3, {0: 0.50, 1: 0.10}, {0: 0.0, 1: 0.0}, 1,
            {(0, 0, 0): 0.50, (0, 1, 0): 0.50, (0, 0, 1): 0.10, (0, 1, 1): 0.10},
            0, 2, 3.0, forced_prior_mix=1.0,
        )
        self.assertEqual(best_norm, 1, 'Ordinary +0.40 non-terminal Q must NOT let 0%-prior end beat 95%-prior action when forced_prior_mix=1.0')

        # Tier-1 confirmed all-worlds win on index 0 STILL flips unconditionally!
        best_t1, _, _, _, _ = _select_root_decision_from_q(
            p3, mask3, {0: 1.0, 1: 0.10}, {0: 0.5, 1: 0.0}, 1,
            {(0, 0, 0): 1.0, (0, 1, 0): 1.0, (0, 0, 1): 0.10, (0, 1, 1): 0.10},
            0, 2, 3.0, term_win_cands={0}, term_loss_cands=set(), forced_prior_mix=1.0,
        )
        self.assertEqual(best_t1, 0, 'Tier-1 confirmed win must STILL override unconditionally even with forced_prior_mix=1.0')

        # Tier-2 forced-loss avoidance (index 1 is confirmed all-worlds loss, index 0 survives) STILL flips unconditionally!
        best_t2, _, _, _, _ = _select_root_decision_from_q(
            p3, mask3, {0: -0.20, 1: -1.0}, {0: 0.0, 1: 0.0}, 1,
            {(0, 0, 0): -0.20, (0, 1, 0): -0.20, (0, 0, 1): -1.0, (0, 1, 1): -1.0},
            0, 2, 3.0, term_win_cands=set(), term_loss_cands={1}, forced_prior_mix=1.0,
        )
        self.assertEqual(best_t2, 0, 'Tier-2 forced-loss avoidance must STILL override unconditionally even with forced_prior_mix=1.0')

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_max2_deck_search_finish_after_does_not_steal_duplicate_copy_prior(self):
        """Real-engine regression (Earthen Vessel): an injected 1-card `finishAfter=True` branch must NOT
        steal the duplicate copy's full prior (e.g. 25.5%) and beat a 2-card energy pair on minor Q noise."""
        import copy as _copy
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            pkt0 = env.reset(seed=961, decks=['preset-raging-bolt', 'preset-festival'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                cands = d.get('candidates') or []
                act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                vis = _copy.deepcopy(pkt0['observation']['state'])
                vis['turn'] = 1
                vis['current'] = 0
                p0 = vis['players'][0]
                p0['turns'] = 1
                p0['active'] = {'id': 'm_bolt', 'stack': [{'id': 'c_bolt', 'key': 'ragingBolt'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0}
                p0['bench'] = [{'id': 'm_og', 'stack': [{'id': 'c_og', 'key': 'ogerpon'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0}]
                p0['hand'] = [
                    {'id': 'h_ves', 'key': 'vessel'},
                    {'id': 'h_disc', 'key': 'nest'},
                ]
                p0['discard'] = []
                p0['prizes'] = [{'hidden': True}] * 6
                p0['deck'] = [{'hidden': True}] * (60 - 6 - 4)

                senv.recv(senv.send_determinize_many([{
                    'slotId': 'ves_base', 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 962,
                }]))
                play_ves = {'type': 'play', 'id': 'h_ves'}
                pkt_disc = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'ves_base', 'toSlotId': 'ves_run',
                    'actionSignature': canonical_action_signature(play_ves), 'rngSeed': 963,
                }]))[0]['transition']
                # Discard `h_disc` (Nest Ball) for Earthen Vessel cost -> opens max=2 basic energy deck search!
                disc_dec = pkt_disc['decision']
                disc_opt = disc_dec['choice']['options'][0]
                sel_disc = {'decisionId': disc_dec['id'], 'operation': 'select', 'ids': [disc_opt['id']]}
                sem_disc = semantic_choice_selection(pkt_disc, sel_disc)
                pkt_search = senv.recv(senv.send_batch_step([{'slotId': 'ves_run', 'selection': sel_disc}]))[0]['transition']

                ctrl = ChoiceController(pkt_search, allow_concede=False)
                enc = encoder.encode(pkt_search, ctrl, None)
                tokens, ctrl_mask = ctrl.menu()
                opts = pkt_search['decision']['choice']['options']
                # Give two copies of `grass` 0.255 each, `lightning` 0.24, `fighting` 0.24, `finish` 0.001
                priors = np.zeros(len(enc.mask), dtype=np.float32)
                priors[enc.mask] = 1e-4
                grass_toks = [ti for ti, tk in enumerate(tokens) if tk.kind == 'option' and opts[tk.index]['card']['key'] == 'grass']
                lit_toks = [ti for ti, tk in enumerate(tokens) if tk.kind == 'option' and opts[tk.index]['card']['key'] == 'lightning']
                fit_toks = [ti for ti, tk in enumerate(tokens) if tk.kind == 'option' and opts[tk.index]['card']['key'] == 'fighting']
                fin_tok = next(ti for ti, tk in enumerate(tokens) if tk.kind == 'finish')
                self.assertGreaterEqual(len(grass_toks), 2)
                self.assertTrue(lit_toks and fit_toks)
                priors[grass_toks[0]] = 0.255
                priors[grass_toks[1]] = 0.255
                priors[lit_toks[0]] = 0.240
                priors[fit_toks[0]] = 0.240
                priors[fin_tok] = 0.001
                priors /= priors.sum()

                # Controlled ValueNet gives the 1-card branch (hand size 1) a small noisy +0.15 edge over 2-card (hand size 2)
                leaf_pkts = []
                class _TrackEnc:
                    def __getattr__(self, name):
                        return getattr(encoder, name)
                    def encode(self, pkt, *a, **kw):
                        leaf_pkts.append(pkt)
                        return encoder.encode(pkt, *a, **kw)

                def _noisy_1card_val(batch):
                    vals = []
                    pkts = leaf_pkts[-int(batch['mask'].shape[0]):]
                    for lp in pkts:
                        st = lp['observation']['state']
                        hand_n = len(st['players'][0]['hand'])
                        sign_l = 1.0 if int(lp['player']) == 0 else -1.0
                        # Small +0.15 Monte Carlo noise favoring 1-card over 2-card
                        v = 0.35 if hand_n <= 1 else 0.20
                        vals.append(sign_l * v)
                    return torch.tensor(vals, dtype=torch.float32)

                sc = SearchConfig(
                    worlds=2, top_k=3, turn_horizon=1, max_sim_steps=6,
                    choice_scope='board_hand_deck', deck_search_choice_top_k=3,
                    deck_search_skip_prior_threshold=0.85, search_depth=1, q_scale=3.0,
                )
                searcher = GumbelISSearcher(_TrackEnc(), model, 'cpu', sc, value_eval_fn=_noisy_1card_val)
                tx_root = {
                    'visibleState': vis, 'knownDeckTop': {'cards': []},
                    'rootActionSig': canonical_action_signature(play_ves),
                    'prefixSelections': [sem_disc],
                }
                res = searcher.search_one(SearchRequest(
                    game_id='ves_1card_fix', packet=pkt_search, encoded=enc,
                    prior_probs=priors, root_value=0.0, search_env=senv, seed=964,
                    controller=ctrl, tx_root=tx_root,
                ))
                self.assertTrue(res.searched)
                self.assertEqual(res.failed_branches, 0)
                self.assertNotEqual(res.action_index, fin_tok)
                # Must NOT pick the `finishAfter=True` 1-card branch (`planned_choice_option_sigs == [{'kind': 'finish'}]`)!
                self.assertIsNotNone(res.planned_choice_option_sigs)
                self.assertNotEqual(
                    res.planned_choice_option_sigs, [{'kind': 'finish'}],
                    f'1-card finishAfter must NOT beat 2-card pair on small +0.15 Q noise! res={res}',
                )
                senv.recv(senv.send_release_slots(['ves_base', 'ves_run']))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_opponent_turn_area_zero_bench_discard_and_bench_switch_searched(self):
        """Real-engine regression (Eevee Box T8 Area Zero replacement + Iron Bundle Hyper Blower):
        opponent-turn forced own-board choices MUST be detected and searched with 0 failed branches,
        preserving multi-pick planned_choice_option_sigs so search keeps energized attackers over 0-energy support!"""
        import copy as _copy
        from training.rl.is_mcts import _detect_opponent_turn_board_choice
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            model.eval()
            pkt0 = env.reset(seed=971, decks=['preset-fire', 'preset-eevee-box'], first=0)
            while pkt0.get('decision') is not None and pkt0['observation']['state']['phase'] == 'setup':
                d = pkt0['decision']
                if d['kind'] == 'choice':
                    ch = d['choice']
                    opts = ch.get('options') or []
                    sel_ids = [o['id'] for o in opts[:int(ch.get('min', 0))]]
                    pkt0 = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': sel_ids})
                else:
                    cands = d.get('candidates') or []
                    act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
                    pkt0 = env.step({'decisionId': d['id'], 'actionId': act['id']})

            with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
                vis = _copy.deepcopy(pkt0['observation']['state'])
                vis['turn'] = 7
                vis['current'] = 0  # Opponent (Charizard, seat 0) is acting!
                vis['stadium'] = {'card': {'id': 'st_az', 'key': 'areaZero'}, 'owner': 1}
                p0, p1 = vis['players'][0], vis['players'][1]
                p0['turns'] = 4
                p1['turns'] = 3
                p0['active'] = {'id': 'm_p0_zard', 'stack': [{'id': 'c_p0_zard', 'key': 'charizard'}], 'energies': [{'id': 'e_p0_1', 'key': 'fire'}, {'id': 'e_p0_2', 'key': 'fire'}], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 3}
                p0['bench'] = [{'id': 'm_p0_pid', 'stack': [{'id': 'c_p0_pid', 'key': 'pidgeot'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 3}]
                p0['hand'] = [{'id': 'h_artazon', 'key': 'artazon'}]
                p0['discard'] = []
                p0['prizes'] = [{'hidden': True}] * 4
                p0['deck'] = [{'hidden': True}] * (60 - 4 - 5)

                # Seat 1 (Eevee Box) has Tera Leafeon ex + 7 bench Pokemon (2 over normal limit of 5!)
                p1['active'] = {'id': 'm_p1_rotom', 'stack': [{'id': 'c_p1_rotom', 'key': 'fanRotom'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0}
                p1['bench'] = [
                    {'id': 'm_p1_flareon', 'stack': [{'id': 'c_p1_fl', 'key': 'flareon'}], 'energies': [{'id': 'e_p1_r', 'key': 'fire'}, {'id': 'e_p1_w', 'key': 'water'}], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 3},
                    {'id': 'm_p1_blood', 'stack': [{'id': 'c_p1_bl', 'key': 'bloodmoon'}], 'energies': [{'id': 'e_p1_l', 'key': 'lightning'}], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
                    {'id': 'm_p1_leaf', 'stack': [{'id': 'c_p1_lf', 'key': 'leafeon'}], 'energies': [{'id': 'e_p1_g', 'key': 'grass'}], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 3},
                    {'id': 'm_p1_fez', 'stack': [{'id': 'c_p1_fz', 'key': 'fez'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
                    {'id': 'm_p1_owl1', 'stack': [{'id': 'c_p1_o1', 'key': 'noctowl'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 2},
                    {'id': 'm_p1_owl2', 'stack': [{'id': 'c_p1_o2', 'key': 'noctowl'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 2},
                    {'id': 'm_p1_eevee', 'stack': [{'id': 'c_p1_ev', 'key': 'eevee'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
                ]
                p1['hand'] = [{'hidden': True}] * 4
                p1['discard'] = []
                p1['prizes'] = [{'hidden': True}] * 5
                p1['deck'] = [{'hidden': True}] * (60 - 5 - 4 - 13)

                senv.recv(senv.send_determinize_many([{
                    'slotId': 'az_base', 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 972,
                }]))
                # Seat 0 plays Artazon replacing Area Zero -> triggers seat 1 opponent-turn min=2, max=2 bench discard!
                play_art = {'type': 'play', 'id': 'h_artazon'}
                pkt_az = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'az_base', 'toSlotId': 'az_run',
                    'actionSignature': canonical_action_signature(play_art), 'rngSeed': 973,
                }]))[0]['transition']
                self.assertEqual(pkt_az['player'], 1)
                self.assertEqual(pkt_az['decision']['kind'], 'choice')
                self.assertEqual(pkt_az['decision']['choice']['min'], 2)
                self.assertEqual(pkt_az['decision']['choice']['max'], 2)

                sc = SearchConfig(
                    worlds=2, top_k=3, turn_horizon=2, max_sim_steps=16,
                    choice_scope='board_hand_deck', choice_top_k=3,
                    search_depth=1, q_scale=3.0,
                )
                self.assertEqual(_detect_opponent_turn_board_choice(pkt_az, sc, catalog=catalog), 'bench_discard')

                ctrl = ChoiceController(pkt_az, allow_concede=False)
                enc = encoder.encode(pkt_az, ctrl, None)
                tokens, _ = ctrl.menu()
                opts = pkt_az['decision']['choice']['options']
                # Adversarial raw PPO prior wants to discard Flareon ex + Bloodmoon ex (like the live bug!)
                priors = np.zeros(len(enc.mask), dtype=np.float32)
                priors[enc.mask] = 0.02
                fl_tok = next(ti for ti, tk in enumerate(tokens) if tk.kind == 'option' and opts[tk.index]['mon']['id'] == 'm_p1_flareon')
                bl_tok = next(ti for ti, tk in enumerate(tokens) if tk.kind == 'option' and opts[tk.index]['mon']['id'] == 'm_p1_blood')
                priors[fl_tok] = 0.45
                priors[bl_tok] = 0.43
                priors /= priors.sum()

                # ValueNet rewards keeping energized Pokemon (total own in-play energies)
                leaf_pkts = []
                class _TrackEnc2:
                    def __getattr__(self, name):
                        return getattr(encoder, name)
                    def encode(self, pkt, *a, **kw):
                        leaf_pkts.append(pkt)
                        return encoder.encode(pkt, *a, **kw)

                def _energy_keep_val(batch):
                    vals = []
                    pkts = leaf_pkts[-int(batch['mask'].shape[0]):]
                    for lp in pkts:
                        st = lp['observation']['state']
                        p1_now = st['players'][1]
                        in_p = [m for m in ([p1_now.get('active')] + list(p1_now.get('bench') or [])) if m]
                        en_cnt = sum(len(m.get('energies') or []) for m in in_p)
                        sign_l = 1.0 if int(lp['player']) == 1 else -1.0
                        vals.append(sign_l * (0.20 * en_cnt - 0.50))
                    return torch.tensor(vals, dtype=torch.float32)

                searcher = GumbelISSearcher(_TrackEnc2(), model, 'cpu', sc, value_eval_fn=_energy_keep_val)
                res = searcher.search_one(SearchRequest(
                    game_id='az_opp_turn', packet=pkt_az, encoded=enc,
                    prior_probs=priors, root_value=-0.5, search_env=senv, seed=974,
                    controller=ctrl,
                ))
                self.assertTrue(res.searched, 'Opponent-turn Area Zero bench discard MUST be searched!')
                self.assertEqual(res.failed_branches, 0)
                self.assertTrue(res.flipped_top1, 'Search must flip away from discarding energized Flareon ex + Bloodmoon ex')
                self.assertIsNotNone(res.planned_choice_option_sigs, 'Must persist 2nd bench discard pick in planned_choice_option_sigs')
                chosen_mon1 = opts[tokens[res.action_index].index]['mon']['id']
                chosen_mon2 = res.planned_choice_option_sigs[0]['monId']
                self.assertNotIn('m_p1_flareon', {chosen_mon1, chosen_mon2})
                self.assertNotIn('m_p1_blood', {chosen_mon1, chosen_mon2})
                senv.recv(senv.send_release_slots(['az_base', 'az_run']))


if __name__ == '__main__':
    unittest.main()
