"""Unit & Integration Tests for V2.4 Stage 1:
1. Sequential Halving Dynamic Search (`GumbelISSearcher` Phase 1 -> Phase 2 pruning & fair-round clock fallback)
2. Low-Prior Exploration Floor (`low_prior_explore_slots` on root actions, deck searches, and hand discards)
3. Dual-Value Leaf Fusion (`blend_online_critic_weight`)
4. `SearchEnv` clean mid-game `reset_slot -> export_slot -> load_slot` snapshot continuity & zero-leak invariance
"""
from __future__ import annotations

import copy
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from training.rl.choices import ChoiceController
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    _select_choice_candidates,
    _select_ply2_candidates,
    _select_root_candidates,
    make_v24_halving_search_config,
)


class _MockTwoPhaseSearchEnv:
    """Deterministic in-memory SearchEnv mock tracking exact Phase-1 and Phase-2 world/candidate calls."""

    def __init__(self, winning_cand: int = 5, delay_per_call_s: float = 0.0, fail_phase2: bool = False):
        self.winning_cand = int(winning_cand)
        self.delay_per_call_s = float(delay_per_call_s)
        self.fail_phase2 = bool(fail_phase2)
        self._req_id = 0
        self._pending = {}
        self.phase_clone_counts: list[int] = []
        self.active_slots: set[str] = set()
        self.phase_calls = 0

    def _next(self, payload):
        if self.delay_per_call_s > 0.0:
            time.sleep(self.delay_per_call_s)
        self._req_id += 1
        self._pending[self._req_id] = payload
        return self._req_id

    def send_determinize_many(self, items):
        for it in items:
            self.active_slots.add(it['slotId'])
        return self._next([{'slotId': it['slotId'], 'packet': {}} for it in items])

    def send_clone_and_step_many(self, items):
        self.phase_calls += 1
        self.phase_clone_counts.append(len(items))
        out = []
        for it in items:
            sid = it['toSlotId']
            self.active_slots.add(sid)
            if self.fail_phase2 and self.phase_calls >= 2:
                out.append({'slotId': sid, 'error': {'message': 'simulated phase2 timeout/abort'}})
                continue
            # Parse candidate index from `r0_w{w}_c{cand}`
            c_idx = int(sid.split('_c')[-1])
            is_win = (c_idx == self.winning_cand)
            pkt = {
                'player': 0,
                'terminated': True,
                'truncated': False,
                'rewards': [1.0, -1.0] if is_win else [-1.0, 1.0],
                'observation': {
                    'state': {
                        'phase': 'finished',
                        'turn': 4,
                        'current': 0,
                        'players': [
                            {'prizes': [] if is_win else [{}] * 4, 'hand': [], 'discard': []},
                            {'prizes': [{}] * 4 if is_win else [], 'hand': [], 'discard': []},
                        ],
                        'logs': [],
                    },
                    'knownDeckTop': {'cards': []},
                },
                'decision': None,
                'info': {'engineActionId': '1:0'},
            }
            out.append({'slotId': sid, 'transition': pkt})
        return self._next(out)

    def send_release_slots(self, slot_ids):
        for sid in slot_ids:
            self.active_slots.discard(sid)
        return self._next({'activeSlots': len(self.active_slots)})

    def recv(self, rid):
        return self._pending.pop(rid)


class V24Stage1Tests(unittest.TestCase):
    def test_low_prior_explore_slots_on_deck_and_discard_menus(self):
        catalog = {
            'cards': {
                'miraidon': {'kind': 'pokemon', 'name': '密勒顿ex', 'stage': 0, 'hp': 220, 'attacks': [{'damage': 220}]},
                'ironHands': {'kind': 'pokemon', 'name': '铁臂膀ex', 'stage': 0, 'hp': 230, 'attacks': [{'damage': 120}]},
                'bloodmoon': {'kind': 'pokemon', 'name': '月月熊', 'stage': 0, 'hp': 260, 'attacks': [{'damage': 240}]},
                'joltik': {'kind': 'pokemon', 'name': '电电虫', 'stage': 0, 'hp': 30, 'attacks': [{'damage': 10}]},
                'ironLeaves': {
                    'kind': 'pokemon', 'name': '铁斑叶ex', 'stage': 0, 'hp': 220,
                    'ability': {'name': '快速游标', 'text': '从手牌放置到备战区时互换'},
                    'attacks': [{'damage': 180}],
                },
                'screamTail': {'kind': 'pokemon', 'name': '吼叫尾', 'stage': 0, 'hp': 90, 'attacks': [{'damage': 20}]},
                'psychic': {'kind': 'energy', 'name': '基本超能量', 'basic': True},
            }
        }
        # 1) Deck search: Miraidon & Joltik already in play, Bloodmoon has 89% prior, Iron Leaves only 0.4% at rank 5
        deck_pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 5,
                    'players': [
                        {
                            'active': {'id': 'm1', 'stack': [{'key': 'miraidon'}], 'born': 1},
                            'bench': [{'id': 'm2', 'stack': [{'key': 'joltik'}], 'born': 1}],
                            'hand': [],
                            'discard': [],
                            'prizes': [{}] * 4,
                        },
                        {'active': {'id': 'o1', 'stack': []}, 'bench': [], 'prizes': [{}] * 4},
                    ],
                }
            },
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '高级球：选择1张宝可梦加入手牌',
                    'min': 0,
                    'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'd0', 'key': 'bloodmoon'}},
                        {'id': 'o1', 'card': {'id': 'd1', 'key': 'ironHands'}},
                        {'id': 'o2', 'card': {'id': 'd2', 'key': 'miraidon'}},
                        {'id': 'o3', 'card': {'id': 'd3', 'key': 'joltik'}},
                        {'id': 'o4', 'card': {'id': 'd4', 'key': 'ironLeaves'}},
                    ],
                },
            },
        }
        ctrl = ChoiceController(deck_pkt, allow_concede=False)
        enc = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
        # tokens: o0..o4, finish
        prior = np.array([0.89, 0.06, 0.03, 0.015, 0.004, 0.001], dtype=np.float32)

        # Legacy config skips at 0.85!
        legacy_cands = _select_choice_candidates(deck_pkt, ctrl, enc, prior, SearchConfig(), catalog=catalog)
        self.assertEqual(legacy_cands, [], 'Legacy config with 0.85 skip should remain unchanged')

        # V2.4 Sequential Halving config (even with deck_search_choice_top_k=3 + 1 explore slot) pulls in unfielded Iron Leaves!
        v24_cfg = make_v24_halving_search_config()
        v24_cfg.deck_search_choice_top_k = 3
        v24_cfg.low_prior_explore_slots = 1
        v24_cands = _select_choice_candidates(deck_pkt, ctrl, enc, prior, v24_cfg, catalog=catalog)
        picked_toks = [t for t, _ in v24_cands]
        self.assertIn(4, picked_toks, 'Unfielded playable Basic with ability/attack (ironLeaves) must earn exploration slot')

        # 2) Hand 1-card discard (Earthen Vessel): Scream Tail has 88% discard prior, Psychic Energy has 2%
        disc_pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 5,
                    'players': [
                        {
                            'active': {'id': 'a1', 'stack': []},
                            'bench': [],
                            'hand': [
                                {'id': 'h0', 'key': 'screamTail'},
                                {'id': 'h1', 'key': 'ironHands'},
                                {'id': 'h2', 'key': 'miraidon'},
                                {'id': 'h3', 'key': 'psychic'},
                            ],
                            'discard': [],
                            'prizes': [{}] * 5,
                        },
                        {'active': {'id': 'o1', 'stack': []}, 'bench': [], 'prizes': [{}] * 4},
                    ],
                }
            },
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '大地容器：弃掉1张手牌',
                    'min': 1,
                    'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'h0', 'key': 'screamTail'}},
                        {'id': 'o1', 'card': {'id': 'h1', 'key': 'ironHands'}},
                        {'id': 'o2', 'card': {'id': 'h2', 'key': 'miraidon'}},
                        {'id': 'o3', 'card': {'id': 'h3', 'key': 'psychic'}},
                    ],
                },
            },
        }
        ctrl_d = ChoiceController(disc_pkt, allow_concede=False)
        enc_d = SimpleNamespace(mask=np.array([True] * 4, dtype=bool))
        prior_d = np.array([0.88, 0.06, 0.04, 0.02], dtype=np.float32)
        v24_cfg_d = make_v24_halving_search_config()
        v24_cfg_d.choice_top_k = 2
        v24_cfg_d.low_prior_explore_slots = 1
        d_cands = _select_choice_candidates(disc_pkt, ctrl_d, enc_d, prior_d, v24_cfg_d, catalog=catalog)
        self.assertIn(3, [t for t, _ in d_cands], 'Energy discard option must be explored against high-prior Pokemon discard')

    def test_sequential_halving_prunes_and_promotes_low_prior_winner_and_cleans_slots(self):
        # 7 legal root candidates; candidate #5 has only 1% prior (rank 6) but wins in Phase 1 & Phase 2!
        pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 4,
                    'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': f'c{i}'}, 'features': {'cardKey': f'k{i}'}}
                    for i in range(6)
                ] + [{'action': {'type': 'end'}, 'features': {}}],
            },
        }
        enc = SimpleNamespace(mask=np.array([True] * 7, dtype=bool))
        prior = np.array([0.45, 0.22, 0.14, 0.10, 0.06, 0.01, 0.02], dtype=np.float32)

        cfg = make_v24_halving_search_config(step_time_budget_ms=5000.0)
        cfg.top_k = 5
        cfg.low_prior_explore_slots = 2
        cfg.halving_keep_top_m = 3
        cfg.worlds = 3

        senv = _MockTwoPhaseSearchEnv(winning_cand=5)
        searcher = GumbelISSearcher(None, None, 'cpu', cfg)
        res = searcher.search_one(SearchRequest(
            game_id='hv0', packet=pkt, encoded=enc, prior_probs=prior,
            root_value=-0.2, search_env=senv, seed=101,
        ))
        self.assertTrue(res.searched)
        self.assertEqual(res.action_index, 5, 'Rank-6 1% prior winning candidate must be promoted by Phase 1 and win Phase 2')
        self.assertEqual(res.halving_rounds, 2)
        self.assertEqual(res.phase1_candidates, 7)
        self.assertLessEqual(res.phase2_candidates, 4)
        # Phase 1 cloned 7 candidates x 1 world = 7; Phase 2 cloned <=4 finalists x 3 worlds <= 12 (vs 7x3=21 uniform!)
        self.assertEqual(senv.phase_clone_counts[0], 7)
        self.assertLessEqual(senv.phase_clone_counts[1], 12)
        self.assertEqual(len(senv.active_slots), 0, 'All Phase-1 and Phase-2 SearchEnv slots must be released')

    def test_sequential_halving_fair_round_fallback_when_phase2_aborts_or_budget_exhausted(self):
        pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 4,
                    'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': f'c{i}'}, 'features': {'cardKey': f'k{i}'}}
                    for i in range(5)
                ] + [{'action': {'type': 'end'}, 'features': {}}],
            },
        }
        enc = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
        prior = np.array([0.50, 0.20, 0.12, 0.10, 0.05, 0.03], dtype=np.float32)

        cfg = make_v24_halving_search_config(step_time_budget_ms=2000.0)
        cfg.halving_keep_top_m = 2
        senv_fail_p2 = _MockTwoPhaseSearchEnv(winning_cand=4, fail_phase2=True)
        searcher = GumbelISSearcher(None, None, 'cpu', cfg)
        res = searcher.search_one(SearchRequest(
            game_id='hv_fb', packet=pkt, encoded=enc, prior_probs=prior,
            root_value=-0.2, search_env=senv_fail_p2, seed=202,
        ))
        self.assertTrue(res.searched, 'Must fall back cleanly to completed fair Phase-1 evaluation instead of losing result')
        self.assertEqual(res.action_index, 4)
        self.assertEqual(res.halving_rounds, 1)
        self.assertEqual(len(senv_fail_p2.active_slots), 0)

    def test_monotonic_clock_skips_unfair_phase2_when_remaining_time_too_small(self):
        pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 4,
                    'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': f'c{i}'}, 'features': {'cardKey': f'k{i}'}}
                    for i in range(5)
                ] + [{'action': {'type': 'end'}, 'features': {}}],
            },
        }
        enc = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
        prior = np.array([0.50, 0.20, 0.12, 0.10, 0.05, 0.03], dtype=np.float32)

        # Budget 320ms, safety margin 100ms -> soft limit 220ms; Phase 1 takes ~120ms -> <180ms left -> must NOT start Phase 2!
        cfg = make_v24_halving_search_config(step_time_budget_ms=320.0)
        cfg.time_safety_margin_ms = 100.0
        cfg.halving_min_phase2_ms = 180.0
        cfg.halving_keep_top_m = 2
        senv_slow = _MockTwoPhaseSearchEnv(winning_cand=3, delay_per_call_s=0.05)
        searcher = GumbelISSearcher(None, None, 'cpu', cfg)
        res = searcher.search_one(SearchRequest(
            game_id='hv_clk', packet=pkt, encoded=enc, prior_probs=prior,
            root_value=0.0, search_env=senv_slow, seed=303,
        ))
        self.assertTrue(res.searched)
        self.assertEqual(senv_slow.phase_calls, 1, 'Must NOT launch Phase 2 when remaining budget < halving_min_phase2_ms')
        self.assertEqual(res.halving_rounds, 1)
        self.assertEqual(res.phase2_candidates, 0)
        self.assertEqual(res.action_index, 3)
        self.assertEqual(len(senv_slow.active_slots), 0)

    def test_dual_value_leaf_fusion_blends_external_valuenet_and_online_critic(self):
        class _NonTerminalHorizonEnv:
            def __init__(self):
                self._rid = 0
                self._p = {}

            def _put(self, v):
                self._rid += 1
                self._p[self._rid] = v
                return self._rid

            def send_determinize_many(self, items):
                return self._put([{'slotId': it['slotId'], 'packet': {}} for it in items])

            def send_clone_and_step_many(self, items):
                out = []
                for it in items:
                    c_idx = int(it['toSlotId'].split('_c')[-1])
                    # Turn advanced to opponent turn (horizon=1 reached immediately at action node!)
                    pkt = {
                        'player': 1,
                        'terminated': False,
                        'truncated': False,
                        'rewards': [0.0, 0.0],
                        'observation': {
                            'state': {
                                'phase': 'play',
                                'turn': 5,
                                'current': 1,
                                'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}],
                                'logs': [],
                            },
                            'knownDeckTop': {'cards': []},
                        },
                        'decision': {
                            'id': f'leaf_{c_idx}',
                            'kind': 'action',
                            'candidates': [{'id': 'a0', 'action': {'type': 'end'}, 'features': {}}],
                        },
                        'info': {'engineActionId': '1:0'},
                    }
                    out.append({'slotId': it['toSlotId'], 'transition': pkt})
                return self._put(out)

            def send_release_slots(self, slot_ids):
                return self._put({'activeSlots': 0})

            def recv(self, rid):
                return self._p.pop(rid)

        class _DummyEncoder:
            encoder_version = 8
            legacy = False
            catalog = {'cards': {}}

            def encode(self, pkt, ctrl=None, hist=None):
                tag = 0 if pkt['decision']['id'] == 'leaf_0' else 1
                return SimpleNamespace(tag=tag, mask=np.array([True], dtype=bool))

        # Note: at opponent turn (`seat=1 != root_seat=0`), leaf sign is `-1.0`!
        # So lower opponent value = higher root Q!
        # Cand 0: R2_val(opp) = -0.10 (root +0.10), Online_Critic(opp) = +0.60 (root -0.60)
        # Cand 1: R2_val(opp) = -0.05 (root +0.05), Online_Critic(opp) = -0.80 (root +0.80)
        class _DummyModel:
            def __call__(self, batch):
                vals = torch.tensor([0.60 if t == 0 else -0.80 for t in batch['tags']], dtype=torch.float32)
                probs = torch.ones((len(batch['tags']), 1), dtype=torch.float32)
                return SimpleNamespace(probs=probs), vals

        def _ext_val_fn(batch):
            return torch.tensor([-0.10 if t == 0 else -0.05 for t in batch['tags']], dtype=torch.float32)

        import training.rl.is_mcts as mcts_mod
        orig_collate = mcts_mod._collate_for_encoder
        mcts_mod._collate_for_encoder = lambda enc, lst, dev: {'tags': [x.tag for x in lst]}
        try:
            root_pkt = {
                'player': 0,
                'observation': {'state': {'phase': 'play', 'turn': 4, 'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}]}},
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'play', 'id': 'c0'}, 'features': {}},
                        {'action': {'type': 'play', 'id': 'c1'}, 'features': {}},
                    ],
                },
            }
            root_enc = SimpleNamespace(mask=np.array([True, True], dtype=bool))
            prior = np.array([0.50, 0.50], dtype=np.float32)

            # Pure R2 ValueNet (blend=0.0): Q(0)=+0.10 > Q(1)=+0.05 -> chooses 0
            cfg_r2 = SearchConfig(worlds=2, top_k=2, turn_horizon=1, blend_online_critic_weight=0.0)
            res_r2 = GumbelISSearcher(_DummyEncoder(), _DummyModel(), 'cpu', cfg_r2, value_eval_fn=_ext_val_fn).search_one(
                SearchRequest('dv0', root_pkt, root_enc, prior, 0.0, _NonTerminalHorizonEnv(), 11)
            )
            self.assertEqual(res_r2.action_index, 0)
            self.assertAlmostEqual(res_r2.candidate_q[0], 0.10, places=4)
            self.assertAlmostEqual(res_r2.candidate_q[1], 0.05, places=4)

            # Dual-value blend (blend=0.25):
            # Q(0) = -(0.75 * -0.10 + 0.25 * +0.60) = -0.075
            # Q(1) = -(0.75 * -0.05 + 0.25 * -0.80) = +0.2375 -> flips cleanly to 1!
            cfg_blend = SearchConfig(worlds=2, top_k=2, turn_horizon=1, blend_online_critic_weight=0.25)
            res_blend = GumbelISSearcher(_DummyEncoder(), _DummyModel(), 'cpu', cfg_blend, value_eval_fn=_ext_val_fn).search_one(
                SearchRequest('dv1', root_pkt, root_enc, prior, 0.0, _NonTerminalHorizonEnv(), 11)
            )
            self.assertEqual(res_blend.action_index, 1)
            self.assertAlmostEqual(res_blend.candidate_q[0], -0.075, places=4)
            self.assertAlmostEqual(res_blend.candidate_q[1], 0.2375, places=4)
        finally:
            mcts_mod._collate_for_encoder = orig_collate

    def test_world0_terminal_reuse_skips_redundant_phase2_w0_clones(self):
        pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'turn': 4,
                    'players': [{'prizes': [{}] * 4}, {'prizes': [{}] * 4}],
                },
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': f'c{i}'}, 'features': {'cardKey': f'k{i}'}}
                    for i in range(6)
                ] + [{'action': {'type': 'end'}, 'features': {}}],
            },
        }
        enc = SimpleNamespace(mask=np.array([True] * 7, dtype=bool))
        prior = np.array([0.45, 0.22, 0.14, 0.10, 0.06, 0.01, 0.02], dtype=np.float32)

        cfg = make_v24_halving_search_config(step_time_budget_ms=5000.0)
        cfg.top_k = 5
        cfg.low_prior_explore_slots = 2
        cfg.halving_keep_top_m = 3
        cfg.worlds = 3

        senv = _MockTwoPhaseSearchEnv(winning_cand=5)
        searcher = GumbelISSearcher(None, None, 'cpu', cfg)
        res = searcher.search_one(SearchRequest(
            game_id='hv_w0_reuse', packet=pkt, encoded=enc, prior_probs=prior,
            root_value=-0.2, search_env=senv, seed=404,
        ))
        self.assertTrue(res.searched)
        self.assertEqual(res.action_index, 5)
        self.assertEqual(res.halving_rounds, 2)
        # All 4 finalists hit terminal outcomes on World 0 in Phase 1 -> Phase 2 must ONLY clone Worlds 1 & 2 (4 * 2 = 8)!
        self.assertEqual(senv.phase_clone_counts[0], 7)
        self.assertEqual(senv.phase_clone_counts[1], res.phase2_candidates * (cfg.worlds - 1))
        self.assertAlmostEqual(res.candidate_q[5], 1.0, places=4)
        self.assertEqual(len(senv.active_slots), 0)

    def test_tutored_etb_2opt_split_and_post_etb_attack_survive_phase2_split_budget_and_sibling_splits(self):
        """End-to-end simulation of the exact 4-step midgame Iron Leaves failure mode:
        1) Deck search menu (`choice_replay`) with 4 finalists (`bloodmoon`, `pikachu`, `miraidon`, `ironLeaves` at 0.5% prior)
           and midgame `prizes = 4` (`> 2`).
        2) After tutoring `ironLeaves`, raw policy prefers `end` (92%) over `play ironLeaves` (8%).
        3) After playing `ironLeaves`, engine opens 2-option ETB binary choice (`yes` vs `no`), where raw policy gives
           99% to `no` (decline Rapid Vernier) and 1% to `yes`!
        4) Meanwhile, Phase-2 `split_budget` (`75%` of budget) has ALREADY expired AND all 3 sibling finalists also split
           at depth 1 (`world_split_counts >= 4 == max_deep_splits_per_world`)!
        5) After choosing `yes` on ETB, engine returns to `action` (`depth = 3`, `used_choice_split = True`), where raw
           policy gives 95% to `end` and only 5% to `attack` (`+1.0` lethal / winning swing)!
        Verify Sequential Halving promotes `ironLeaves` in Phase 1 AND preserves `+1.0` in Phase 2!
        """
        catalog = {
            'cards': {
                'bloodmoon': {'kind': 'pokemon', 'name': '月月熊', 'stage': 0, 'hp': 260, 'attacks': [{'damage': 240}]},
                'pikachu': {'kind': 'pokemon', 'name': '皮卡丘ex', 'stage': 0, 'hp': 200, 'attacks': [{'damage': 300}]},
                'miraidon': {'kind': 'pokemon', 'name': '密勒顿ex', 'stage': 0, 'hp': 220, 'attacks': [{'damage': 220}]},
                'ironHands': {'kind': 'pokemon', 'name': '铁臂膀ex', 'stage': 0, 'hp': 230, 'attacks': [{'damage': 120}]},
                'ironLeaves': {
                    'kind': 'pokemon', 'name': '铁斑叶ex', 'stage': 0, 'hp': 220,
                    'ability': {'name': '快速游标', 'text': '从手牌放置到备战区时与战斗宝可梦互换'},
                    'attacks': [{'damage': 180}],
                },
            }
        }

        def _make_state(cur_seat: int = 0, turn: int = 4, phase: str = 'play', p0_prizes: int = 4, p1_prizes: int = 4):
            return {
                'phase': phase,
                'turn': turn,
                'first': 0,
                'current': cur_seat,
                'players': [
                    {
                        'active': {'id': 'm_act', 'stack': [{'key': 'miraidon'}], 'energies': [], 'damage': 0, 'born': 1},
                        'bench': [],
                        'hand': [],
                        'discard': [],
                        'deck': [{'hidden': True}] * 30,
                        'prizes': [{}] * p0_prizes,
                        'turns': 2,
                    },
                    {
                        'active': {'id': 'o_act', 'stack': [{'key': 'bloodmoon'}], 'energies': [], 'damage': 0, 'born': 1},
                        'bench': [],
                        'hand': [],
                        'discard': [],
                        'deck': [{'hidden': True}] * 30,
                        'prizes': [{}] * p1_prizes,
                        'turns': 2,
                    },
                ],
                'logs': [],
            }

        class _MockTutoredEtbEnv:
            def __init__(self):
                self._rid = 0
                self._p = {}
                self.slots: dict[str, dict] = {}
                self.phase_calls = 0

            def _put(self, v):
                self._rid += 1
                self._p[self._rid] = v
                return self._rid

            def _pkt_for_slot(self, st: dict) -> dict:
                stage = st['stage']
                ck = st.get('card_key', 'bloodmoon')
                if stage == 'root_pre_ub':
                    return {
                        'player': 0, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                        'observation': {'state': _make_state(0, 4), 'knownDeckTop': {'cards': []}},
                        'decision': {
                            'id': 'd_root', 'kind': 'action',
                            'candidates': [{'id': 'ub0', 'action': {'type': 'play', 'cardId': 'ub'}, 'features': {'cardKey': 'ultraBall'}}],
                        },
                        'info': {'engineActionId': '1:0'},
                    }
                if stage == 'post_tutor_action':
                    return {
                        'player': 0, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                        'observation': {'state': _make_state(0, 4), 'knownDeckTop': {'cards': []}},
                        'decision': {
                            'id': f'd_pta_{ck}', 'kind': 'action',
                            'candidates': [
                                {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
                                {'id': f'a_play_{ck}', 'action': {'type': 'play', 'cardId': f'c_{ck}'}, 'features': {'cardKey': ck}},
                            ],
                        },
                        'info': {'engineActionId': '2:0'},
                    }
                if stage == 'etb_binary_choice':
                    return {
                        'player': 0, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                        'observation': {'state': _make_state(0, 4), 'knownDeckTop': {'cards': []}},
                        'decision': {
                            'id': 'd_etb_yn', 'kind': 'choice',
                            'allowedOperations': ['select'],
                            'choice': {
                                'title': '快速游标：是否将铁斑叶ex换入战斗场？',
                                'min': 1, 'max': 1,
                                'options': [
                                    {'id': 'no', 'label': '不使用'},
                                    {'id': 'yes', 'label': '使用快速游标'},
                                ],
                            },
                        },
                        'info': {'engineActionId': '3:0'},
                    }
                if stage == 'post_etb_action':
                    return {
                        'player': 0, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                        'observation': {'state': _make_state(0, 4), 'knownDeckTop': {'cards': []}},
                        'decision': {
                            'id': 'd_post_etb_atk', 'kind': 'action',
                            'candidates': [
                                {'id': 'a_end2', 'action': {'type': 'end'}, 'features': {}},
                                {'id': 'a_atk', 'action': {'type': 'attack', 'index': 0}, 'features': {}},
                            ],
                        },
                        'info': {'engineActionId': '4:0'},
                    }
                if stage == 'win_terminal':
                    return {
                        'player': 0, 'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0],
                        'observation': {'state': _make_state(0, 4, 'finished', 0, 4), 'knownDeckTop': {'cards': []}},
                        'decision': None,
                        'info': {'engineActionId': '5:0'},
                    }
                # Default non-terminal opponent-turn leaf (`-0.60` for root)
                return {
                    'player': 1, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                    'observation': {'state': _make_state(1, 5), 'knownDeckTop': {'cards': []}},
                    'decision': {
                        'id': 'd_opp_leaf', 'kind': 'action',
                        'candidates': [{'id': 'o_end', 'action': {'type': 'end'}, 'features': {}}],
                    },
                    'info': {'engineActionId': '6:0'},
                }

            def send_determinize_many(self, items):
                out = []
                for it in items:
                    self.slots[it['slotId']] = {'stage': 'root_pre_ub'}
                    out.append({'slotId': it['slotId'], 'packet': self._pkt_for_slot(self.slots[it['slotId']])})
                return self._put(out)

            def send_clone_and_replay_choice_many(self, items):
                out = []
                if items and '_c' not in items[0]['fromSlotId']:
                    self.phase_calls += 1
                    if self.phase_calls == 2:
                        # Simulate Phase 2 crossing the 75% split-budget threshold (300ms of 400ms) right before deep ETB splits!
                        time.sleep(0.29)
                for it in items:
                    src = self.slots[it['fromSlotId']]
                    b_sem = it['branchSelection']
                    osigs = (b_sem.get('optionSigs') or [{}])
                    sig0 = osigs[0] if osigs else {}
                    if src['stage'] == 'root_pre_ub':
                        ck = sig0.get('cardKey', 'bloodmoon')
                        new_st = {'stage': 'post_tutor_action', 'card_key': ck}
                    else:
                        # ETB replay from `_pre2` snapshot (`play ironLeaves` -> choose `yes` or `no`)
                        picked_yes = (sig0.get('label') == '使用快速游标')
                        new_st = {'stage': 'post_etb_action' if picked_yes else 'opp_leaf', 'card_key': 'ironLeaves'}
                    self.slots[it['toSlotId']] = new_st
                    out.append({'slotId': it['toSlotId'], 'transition': self._pkt_for_slot(new_st)})
                return self._put(out)

            def send_clone_and_step_many(self, items):
                out = []
                for it in items:
                    src = copy.deepcopy(self.slots[it['fromSlotId']])
                    act_sig = it.get('actionSignature')
                    if not act_sig:
                        # Pre-action snapshot (`_pre2`)
                        self.slots[it['toSlotId']] = src
                        out.append({'slotId': it['toSlotId'], 'transition': self._pkt_for_slot(src)})
                        continue
                    new_st = self._apply_action_sig(src, act_sig)
                    self.slots[it['toSlotId']] = new_st
                    out.append({'slotId': it['toSlotId'], 'transition': self._pkt_for_slot(new_st)})
                return self._put(out)

            def _apply_action_sig(self, st: dict, act_sig: str) -> dict:
                if st['stage'] == 'post_tutor_action':
                    if '"type":"play"' in act_sig and st.get('card_key') == 'ironLeaves':
                        return {'stage': 'etb_binary_choice', 'card_key': 'ironLeaves'}
                    return {'stage': 'opp_leaf', 'card_key': st.get('card_key')}
                if st['stage'] == 'post_etb_action':
                    if '"type":"attack"' in act_sig:
                        return {'stage': 'win_terminal', 'card_key': 'ironLeaves'}
                    return {'stage': 'opp_leaf', 'card_key': 'ironLeaves'}
                return {'stage': 'opp_leaf'}

            def send_batch_step(self, commands):
                out = []
                for cmd in commands:
                    sid = cmd['slotId']
                    st = self.slots[sid]
                    sel = cmd['selection']
                    if st['stage'] == 'post_tutor_action':
                        act_id = sel.get('actionId', '')
                        new_st = (
                            {'stage': 'etb_binary_choice', 'card_key': 'ironLeaves'}
                            if (act_id == 'a_play_ironLeaves')
                            else {'stage': 'opp_leaf', 'card_key': st.get('card_key')}
                        )
                    elif st['stage'] == 'etb_binary_choice':
                        ids = sel.get('ids') or []
                        new_st = {'stage': 'post_etb_action' if ('yes' in ids) else 'opp_leaf', 'card_key': 'ironLeaves'}
                    elif st['stage'] == 'post_etb_action':
                        act_id = sel.get('actionId', '')
                        new_st = {'stage': 'win_terminal' if act_id == 'a_atk' else 'opp_leaf', 'card_key': 'ironLeaves'}
                    else:
                        new_st = {'stage': 'opp_leaf'}
                    self.slots[sid] = new_st
                    out.append({'slotId': sid, 'transition': self._pkt_for_slot(new_st)})
                return self._put(out)

            def send_release_slots(self, slot_ids):
                for sid in slot_ids:
                    self.slots.pop(sid, None)
                return self._put({'activeSlots': len(self.slots)})

            def recv(self, rid):
                return self._p.pop(rid)

        class _MockEtbEncoder:
            encoder_version = 8
            legacy = False

            def __init__(self, cat):
                self.catalog = cat

            def encode(self, pkt, ctrl=None, hist=None):
                did = (pkt.get('decision') or {}).get('id', '')
                if did == 'd_etb_yn':
                    # choice tokens: option 0 ('no'), option 1 ('yes')
                    return SimpleNamespace(did=did, mask=np.array([True, True], dtype=bool))
                if did.startswith('d_pta_') or did == 'd_post_etb_atk':
                    return SimpleNamespace(did=did, mask=np.array([True, True], dtype=bool))
                return SimpleNamespace(did=did, mask=np.array([True], dtype=bool))

        class _MockEtbModel:
            def __call__(self, batch):
                probs_rows = []
                vals = []
                for did in batch['dids']:
                    if did == 'd_etb_yn':
                        # Raw policy is 99% biased toward 'no' (decline Rapid Vernier)!
                        probs_rows.append([0.99, 0.01])
                    elif did.startswith('d_pta_'):
                        # Raw policy prefers 'end' (92%) over playing the tutored Basic (8%)!
                        probs_rows.append([0.92, 0.08])
                    elif did == 'd_post_etb_atk':
                        # Raw policy prefers 'end' (95%) over clicking the newly unlocked attack (5%)!
                        probs_rows.append([0.95, 0.05])
                    else:
                        probs_rows.append([1.0, 0.0])
                    # Opponent turn value = +0.60 -> root value = -0.60
                    vals.append(0.60 if did == 'd_opp_leaf' else -0.20)
                return SimpleNamespace(probs=torch.tensor(probs_rows, dtype=torch.float32)), torch.tensor(vals, dtype=torch.float32)

        import training.rl.is_mcts as mcts_mod
        orig_collate = mcts_mod._collate_for_encoder
        mcts_mod._collate_for_encoder = lambda enc, lst, dev: {'dids': [x.did for x in lst]}
        try:
            root_choice_pkt = {
                'player': 0,
                'observation': {'state': _make_state(0, 4, 'play', 4, 4), 'knownDeckTop': {'cards': []}},
                'info': {'engineActionId': '1:0', 'actionContext': {'seat': 0}},
                'decision': {
                    'id': 'd_ub_choice',
                    'kind': 'choice',
                    'allowedOperations': ['select'],
                    'choice': {
                        'title': '高级球：选择1张宝可梦加入手牌',
                        'min': 0, 'max': 1,
                        'options': [
                            {'id': 'o0', 'card': {'id': 'd0', 'key': 'bloodmoon'}},
                            {'id': 'o1', 'card': {'id': 'd1', 'key': 'pikachu'}},
                            {'id': 'o2', 'card': {'id': 'd2', 'key': 'miraidon'}},
                            {'id': 'o3', 'card': {'id': 'd3', 'key': 'ironHands'}},
                            {'id': 'o4', 'card': {'id': 'd4', 'key': 'ironLeaves'}},
                        ],
                    },
                },
            }
            ctrl_root = ChoiceController(root_choice_pkt, allow_concede=False)
            root_enc = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
            # `ironLeaves` is rank 5 with 0.5% prior; `bloodmoon` dominates at 88%!
            root_prior = np.array([0.88, 0.06, 0.035, 0.019, 0.005, 0.001], dtype=np.float32)
            tx_root = {
                'visibleState': _make_state(0, 4, 'play', 4, 4),
                'knownDeckTop': {'cards': []},
                'rootActionSig': '{"cardId":"ub","type":"play"}',
                'prefixSelections': [],
            }

            # Budget 400ms (`req_split_ms = 300ms`), while Phase 2 sleeps 290ms on root entry (total > 305ms > 300ms) ->
            # `_split_budget_exceeded` is TRUE during Phase 2's ETB binary split and post-ETB attack split!
            cfg = make_v24_halving_search_config(step_time_budget_ms=400.0, endgame_time_budget_ms=400.0)
            cfg.time_safety_margin_ms = 30.0
            cfg.halving_min_phase2_ms = 100.0
            cfg.deck_search_choice_top_k = 3
            cfg.low_prior_explore_slots = 2
            cfg.halving_keep_top_m = 3
            cfg.worlds = 3
            cfg.turn_horizon = 1

            senv_etb = _MockTutoredEtbEnv()
            searcher = GumbelISSearcher(_MockEtbEncoder(catalog), _MockEtbModel(), 'cpu', cfg)
            res = searcher.search_one(SearchRequest(
                game_id='hv_etb_chain',
                packet=root_choice_pkt,
                encoded=root_enc,
                prior_probs=root_prior,
                root_value=-0.3,
                search_env=senv_etb,
                seed=505,
                controller=ctrl_root,
                tx_root=tx_root,
            ))
            self.assertTrue(res.searched)
            self.assertEqual(res.halving_rounds, 2)
            self.assertEqual(res.action_index, 4, 'Must choose token 4 (ironLeaves) despite 0.5% root prior, 99% ETB-No prior, 95% post-ETB End prior, and expired Phase-2 split budget!')
            self.assertAlmostEqual(res.candidate_q[4], 1.0, places=4)
            self.assertEqual(len(senv_etb.slots), 0, 'All SearchEnv slots including _pre2 ETB snapshots must be released')

            # Also verify NON-TERMINAL midgame 4-prize KO swing (`+0.80` ValueNet leaf instead of `+1.0` terminal win)
            # backs up cleanly through 3 internal `tactical_split` levels without being crushed by 99% ETB-No prior!
            orig_pkt_for_slot = _MockTutoredEtbEnv._pkt_for_slot

            def _non_term_pkt_for_slot(self_e, st: dict) -> dict:
                if st['stage'] == 'win_terminal':
                    return {
                        'player': 1, 'terminated': False, 'truncated': False, 'rewards': [0.0, 0.0],
                        'observation': {'state': _make_state(1, 5, 'play', 2, 4), 'knownDeckTop': {'cards': []}},
                        'decision': {
                            'id': 'd_opp_crushed_leaf', 'kind': 'action',
                            'candidates': [{'id': 'o_end', 'action': {'type': 'end'}, 'features': {}}],
                        },
                        'info': {'engineActionId': '5:0'},
                    }
                return orig_pkt_for_slot(self_e, st)

            class _NonTermEtbModel(_MockEtbModel):
                def __call__(self, batch):
                    dist, vals = super().__call__(batch)
                    new_vals = torch.tensor(
                        [-0.82 if did == 'd_opp_crushed_leaf' else float(v) for did, v in zip(batch['dids'], vals.tolist())],
                        dtype=torch.float32,
                    )
                    return dist, new_vals

            _MockTutoredEtbEnv._pkt_for_slot = _non_term_pkt_for_slot
            senv_nt = _MockTutoredEtbEnv()
            searcher_nt = GumbelISSearcher(_MockEtbEncoder(catalog), _NonTermEtbModel(), 'cpu', cfg)
            res_nt = searcher_nt.search_one(SearchRequest(
                game_id='hv_etb_nonterm',
                packet=root_choice_pkt,
                encoded=root_enc,
                prior_probs=root_prior,
                root_value=-0.4,
                search_env=senv_nt,
                seed=606,
                controller=ctrl_root,
                tx_root=tx_root,
            ))
            self.assertTrue(res_nt.searched)
            self.assertEqual(res_nt.halving_rounds, 2)
            self.assertEqual(res_nt.action_index, 4, 'Non-terminal midgame +0.82 KO swing must back up > +0.75 and win!')
            self.assertGreater(res_nt.candidate_q[4], 0.75)
            self.assertEqual(len(senv_nt.slots), 0)
        finally:
            mcts_mod._collate_for_encoder = orig_collate

    def test_legacy_default_config_preserves_exact_single_phase_behavior(self):
        cfg = SearchConfig()
        self.assertFalse(cfg.sequential_halving)
        self.assertEqual(cfg.low_prior_explore_slots, 0)
        self.assertEqual(cfg.blend_online_critic_weight, 0.0)

    def test_decklist_jitter_preserves_rules_legality_and_core_lines(self):
        import random
        from training.v2.common import (
            build_deck_jitter_pool,
            mutate_deck_spec,
            validate_deck_list_py,
        )

        catalog = {
            'cards': {
                'dreepy': {'kind': 'pokemon', 'name': '多龙梅西亚', 'stage': 0, 'hp': 70},
                'drakloak': {'kind': 'pokemon', 'name': '多龙奇', 'stage': 1, 'from': '多龙梅西亚', 'hp': 90},
                'dragapult': {'kind': 'pokemon', 'name': '多龙巴鲁托ex', 'stage': 2, 'from': '多龙奇', 'hp': 320, 'ex': True, 'attacks': [{'cost': 'FP', 'damage': 200}]},
                'fez': {'kind': 'pokemon', 'name': '吉雉鸡ex', 'stage': 0, 'hp': 210, 'ex': True, 'ability': {'name': '逆转运势', 'text': '抽3张'}},
                'munkidori1': {'kind': 'pokemon', 'name': '愿增猿', 'stage': 0, 'hp': 110, 'ability': {'name': '肾上腺脑', 'text': '转移指示物'}},
                'munkidori2': {'kind': 'pokemon', 'name': '愿增猿', 'stage': 0, 'hp': 110, 'ability': {'name': '肾上腺脑', 'text': '转移指示物'}},
                'candy': {'kind': 'item', 'name': '神奇糖果', 'text': '从手牌使1只2阶进化宝可梦跳过1阶进化'},
                'ultra': {'kind': 'item', 'name': '高级球', 'text': '弃2张牌检索宝可梦'},
                'nest': {'kind': 'item', 'name': '巢穴球', 'text': '检索基础宝可梦'},
                'poffin': {'kind': 'item', 'name': '友好宝芬', 'text': '检索HP70以下基础宝可梦'},
                'iono': {'kind': 'supporter', 'name': '奇树', 'text': '双方洗回手牌按奖赏卡抽牌'},
                'boss': {'kind': 'supporter', 'name': '老大的指令', 'text': '交换对手备战宝可梦'},
                'arven': {'kind': 'supporter', 'name': '派帕', 'text': '检索物品与道具'},
                'turo': {'kind': 'supporter', 'name': '图罗博士的剧本', 'text': '放回手牌'},
                'jamming': {'kind': 'stadium', 'name': '妨碍之塔', 'text': '双方道具无效'},
                'fireOnlyItem': {'kind': 'item', 'name': '火之结晶', 'text': '从弃牌区拿3张基本火能量'},
                'spikemuth': {'kind': 'stadium', 'name': '尖钉镇道馆', 'text': '检索多龙梅西亚'},
                'prime': {'kind': 'item', 'name': '顶尖捕捉器', 'ace': True, 'text': '双方互换'},
                'psychic': {'kind': 'energy', 'name': '基本超能量', 'basic': True, 'energy': 'P'},
                'fighting': {'kind': 'energy', 'name': '基本斗能量', 'basic': True, 'energy': 'F'},
            },
            'decks': [],
        }
        base_deck = {
            'id': 'preset-dragapult',
            'name': '多龙',
            'list': {
                'dreepy': 4, 'drakloak': 4, 'dragapult': 3, 'fez': 1, 'munkidori1': 3,
                'candy': 4, 'ultra': 4, 'nest': 4, 'poffin': 4,
                'iono': 4, 'boss': 3, 'arven': 4, 'prime': 1,
                'psychic': 9, 'fighting': 8,
            },
        }
        other_decks = [
            {'id': 'd2', 'name': 'D2', 'list': {'fez': 1, 'munkidori2': 2, 'ultra': 4, 'nest': 4, 'turo': 2, 'jamming': 2, 'fireOnlyItem': 2, 'spikemuth': 2, 'iono': 4, 'boss': 4, 'arven': 4, 'psychic': 29}},
            {'id': 'd3', 'name': 'D3', 'list': {'fez': 1, 'munkidori2': 2, 'turo': 2, 'jamming': 2, 'fireOnlyItem': 2, 'spikemuth': 2, 'ultra': 4, 'nest': 4, 'iono': 4, 'boss': 4, 'psychic': 33}},
        ]
        catalog['decks'] = [base_deck, *other_decks]
        pool = build_deck_jitter_pool(catalog)
        pool_keys = {k for k, _ in pool}
        self.assertIn('turo', pool_keys)
        self.assertIn('jamming', pool_keys)
        self.assertNotIn('spikemuth', pool_keys, 'Pokemon-name-locked trainers must be excluded automatically')
        self.assertNotIn('prime', pool_keys, 'ACE SPEC cards must never enter generic jitter pool')

        rng = random.Random(202705)
        saw_diff = False
        for _ in range(200):
            mut = mutate_deck_spec(base_deck, catalog, rng, max_slots=3, jitter_pool=pool)
            ok, errs = validate_deck_list_py(mut['list'], catalog['cards'])
            self.assertTrue(ok, f'Mutated deck failed legality check: {errs}')
            # Core evolution line + Rare Candy + ACE SPEC must remain 100% intact
            self.assertEqual(mut['list']['dreepy'], 4)
            self.assertEqual(mut['list']['drakloak'], 4)
            self.assertEqual(mut['list']['dragapult'], 3)
            self.assertEqual(mut['list']['candy'], 4)
            self.assertEqual(mut['list']['prime'], 1)
            # Off-color `fireOnlyItem` must never be injected into Psychic/Fighting Dragapult
            self.assertNotIn('fireOnlyItem', mut['list'])
            # Printed-name cap across `munkidori1` + `munkidori2` must never exceed 4
            self.assertLessEqual(mut['list'].get('munkidori1', 0) + mut['list'].get('munkidori2', 0), 4)
            if mut['list'] != base_deck['list']:
                saw_diff = True
        self.assertTrue(saw_diff, 'Jitter must produce distinct valid 60-card variations')


if __name__ == '__main__':
    unittest.main()
