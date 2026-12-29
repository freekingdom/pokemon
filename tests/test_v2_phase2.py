"""Phase 2 End-to-End Pipeline Verification Suite (B1 -> B2 -> B3 -> B4 -> eval_v2).

Runs EVERY v2 training & evaluation stage locally on CPU (0 RMB) with real engine rollouts
and locked `tier_b_224` models (`EntityAttentionPolicyV2` 3.19M + `StandaloneValueNetV2` 2.44M)
to guarantee zero shape/API/masking/checkpoint/slot-leak bugs before renting any cloud GPU!
"""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.pokemon_env import PokemonEnv
from training.rl.is_mcts import SearchConfig, SearchEnv, canonical_action_signature
from training.stage10_tactical_probes import _build_eevee_trap_state
from training.v2.architectures_v2 import (
    AUX_V2_IDX,
    AUX_V2_TARGET_DIM,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
)
from training.v2.common import (
    DEFAULT_V1_TEACHER,
    DEFAULT_V1_VALUE,
    split_train_val_non_overlapping,
)
from training.v2.distill_v2 import (
    DistillSample,
    _distill_value_target,
    collect_dual_encoding_dataset,
    train_distill_v2,
)
from training.v2.encoding_v9 import EncoderV9
from training.v2.eval_v2 import run_paired_duel
from training.v2.exit_v2 import (
    ExItV2Sample,
    _is_clean_flip,
    _masked_value_mse,
    _sample_value_target,
    collect_exit_v2_dataset,
    collect_exit_v2_dataset_parallel,
    train_exit_v2,
)
from training.v2.ppo_v2 import (
    _settle_slot_if_done,
    _should_update_best_checkpoint,
    run_ppo_v2,
)
from training.v2.value_v2 import (
    EpisodePrizeMapRecorder,
    collect_value_v2_dataset,
    merge_value_v2_datasets,
    train_value_v2,
)


def _mk_pkt(turn: int, current: int, p0_prizes: int, p1_prizes: int, *, terminated: bool = False, rewards=None):
    return {
        'terminated': terminated,
        'truncated': False,
        'rewards': rewards or [0.0, 0.0],
        'observation': {
            'state': {
                'phase': 'play',
                'turn': turn,
                'current': current,
                'players': [
                    {'prizes': [{}] * p0_prizes, 'active': {'id': 'a0'}, 'bench': [], 'discard': []},
                    {'prizes': [{}] * p1_prizes, 'active': {'id': 'a1'}, 'bench': [], 'discard': []},
                ],
            }
        },
    }


class V2Phase2PipelineTests(unittest.TestCase):
    def test_episode_prize_map_recorder_decision_time_alignment_and_masking(self):
        rec = EpisodePrizeMapRecorder()
        # Turn 1 (seat 0): takes 0 prizes (6 -> 6)
        p_t1_start = _mk_pkt(1, 0, 6, 6)
        rec.record_decision(p_t1_start, 0, 'preset-dragapult', {'dummy': 1})
        # Turn 2 (seat 1): takes 2 prizes (6 -> 4)
        p_t2_start = _mk_pkt(2, 1, 6, 6)
        rec.record_decision(p_t2_start, 1, 'preset-fire', {'dummy': 2})
        p_t2_end = _mk_pkt(2, 1, 6, 4)
        rec._observe_board_state(p_t2_end)
        # Turn 3 (seat 0): mid-turn takes 2 prizes (6->4), then takes 4 more prizes (4->0, wins on Turn 3!)
        p_t3_pre = _mk_pkt(3, 0, 6, 4)
        rec.record_decision(p_t3_pre, 0, 'preset-dragapult', {'dummy': 3})
        p_t3_mid = _mk_pkt(3, 0, 4, 4)
        rec.record_decision(p_t3_mid, 0, 'preset-dragapult', {'dummy': 4})
        p_t3_win = _mk_pkt(3, 0, 0, 4, terminated=True, rewards=[1.0, -1.0])

        samples = rec.finalize_samples(episode_id=1, final_pkt=p_t3_win, max_per_phase=20)
        self.assertEqual(len(samples), 4)
        by_dummy = {s.packed_v9['dummy']: s for s in samples}

        # Decision 1 (Turn 1, seat 0):
        #   own_turns = [1, 3] -> t1=0/6 (mask 1), t2=6/6 (mask 1), t3=unoccurred (mask 0!)
        #   opp_turns = [2]    -> opp_t1=2/6 (mask 1), opp_t2=mask 0, opp_t3=mask 0
        #   final_prize_margin = (4 - 0) / 6 = +4/6, remaining_turns = (3 - 1) / 20
        s1 = by_dummy[1]
        self.assertEqual(s1.win_target, 1.0)
        self.assertAlmostEqual(float(s1.aux_targets[0]), 0.0, places=5)
        self.assertAlmostEqual(float(s1.aux_targets[1]), 1.0, places=5)
        self.assertEqual(float(s1.aux_masks[0]), 1.0)
        self.assertEqual(float(s1.aux_masks[1]), 1.0)
        self.assertEqual(float(s1.aux_masks[2]), 0.0, 'Non-existent own turn 3 MUST be masked out!')
        self.assertAlmostEqual(float(s1.aux_targets[3]), 2.0 / 6.0, places=5)
        self.assertEqual(float(s1.aux_masks[3]), 1.0)
        self.assertEqual(float(s1.aux_masks[4]), 0.0)
        self.assertAlmostEqual(float(s1.aux_targets[AUX_V2_IDX['final_prize_margin']]), 4.0 / 6.0, places=5)
        self.assertAlmostEqual(float(s1.aux_targets[AUX_V2_IDX['remaining_turns_norm']]), 2.0 / 20.0, places=5)

        # Decision 4 (MID Turn 3, seat 0, already down to 4 prizes):
        #   remaining prizes in Turn 3 = 4 - 0 = 4 (NOT 6! Strict decision-time alignment!)
        s4 = by_dummy[4]
        self.assertAlmostEqual(float(s4.aux_targets[0]), 4.0 / 6.0, places=5)
        self.assertEqual(float(s4.aux_masks[0]), 1.0)
        self.assertEqual(float(s4.aux_masks[1]), 0.0)
        self.assertEqual(float(s4.aux_masks[3]), 0.0, 'No future opp turn after Turn 3 win!')

    def test_p0_real_engine_terminal_win_prizes_and_split_step_ko(self):
        # Real-engine reproduction of the Flareon 2-prize winning KO -> phase='finished'!
        with PokemonEnv(max_steps=80, max_turns=20) as penv, SearchEnv(max_steps=80, max_turns=20) as senv:
            base = penv.reset(decks=['preset-eevee-box', 'preset-dragapult'], seed=101)
            st_play = dict(base['observation']['state'], phase='play', turn=4, current=0)
            vis = _build_eevee_trap_state(st_play, own_prizes=2, hand_flareon=False)
            vis['phase'] = 'play'
            vis['turn'] = 4
            vis['current'] = 0
            vis['players'][0]['deckList'] = {'fire': 60}
            # Construct exact 60-card deckList matching vis so determinize succeeds cleanly
            from collections import Counter
            def _dl_from_player(pl):
                c = Counter()
                for z in ('hand', 'discard'):
                    for card in (pl.get(z) or []):
                        if isinstance(card, dict) and card.get('key'):
                            c[card['key']] += 1
                for m in ([pl.get('active')] if pl.get('active') else []) + list(pl.get('bench') or []):
                    for card in (m.get('stack') or []) + (m.get('energies') or []):
                        if isinstance(card, dict) and card.get('key'):
                            c[card['key']] += 1
                    if isinstance(m.get('tool'), dict) and m['tool'].get('key'):
                        c[m['tool']['key']] += 1
                rem = 60 - sum(c.values())
                if rem > 0:
                    c['fire'] += rem
                return dict(c)

            vis['players'][0]['deckList'] = _dl_from_player(vis['players'][0])
            senv.determinize_many([{'slotId': 'win_base', 'visibleState': vis, 'seat': 0, 'seed': 1}])
            # Observe pre-attack packet via a 0-step? Execute attack directly on a clone after inspecting candidates
            # Build exact attack signature for Flareon ex attack index 0 (`m_own_flareon` Burning Charge 130 -> 2-prize KO!)
            sig = canonical_action_signature({'type': 'attack', 'id': 'm_own_flareon', 'index': 0})
            res = senv.clone_and_step_many([{
                'fromSlotId': 'win_base', 'toSlotId': 'win_after', 'actionSignature': sig, 'rngSeed': 7,
            }])[0]
            self.assertNotIn('error', res)
            after_pkt = res['transition']
            # Finish any prize-pick choice if engine asks for prize selection
            rec = EpisodePrizeMapRecorder()
            pre_pkt = {'player': 0, 'terminated': False, 'observation': {'state': vis}, 'decision': {'kind': 'action'}}
            rec.record_decision(pre_pkt, 0, 'preset-eevee-box', {'dummy': 'pre'})
            rec.record_transition(pre_pkt, after_pkt, 0, 'attack')
            cur_pkt = after_pkt
            for _ in range(6):
                if cur_pkt.get('terminated'):
                    break
                dec = cur_pkt.get('decision') or {}
                if dec.get('kind') == 'choice':
                    ch = dec.get('choice') or {}
                    opts = ch.get('options') or []
                    sel = {'decisionId': dec['id'], 'operation': 'select', 'ids': [o['id'] for o in opts[:int(ch.get('min', 1))]]}
                    nxt = senv.batch_step([{'slotId': 'win_after', 'selection': sel}])[0]['transition']
                    rec.record_transition(cur_pkt, nxt, int(cur_pkt['player']), None)
                    cur_pkt = nxt
                else:
                    break
            senv.release_slots(['win_base', 'win_after'])

            self.assertTrue(cur_pkt.get('terminated'), 'Flareon attack must terminate with 2-prize win')
            self.assertEqual(cur_pkt['observation']['state'].get('phase'), 'finished')
            samples = rec.finalize_samples(episode_id=99, final_pkt=cur_pkt, max_per_phase=10)
            self.assertEqual(len(samples), 1)
            s = samples[0]
            self.assertEqual(s.win_target, 1.0)
            self.assertAlmostEqual(float(s.aux_targets[0]), 2.0 / 6.0, places=5, msg='Winning turn MUST record 2 prizes taken, NOT 0!')
            self.assertAlmostEqual(float(s.aux_targets[AUX_V2_IDX['next_2_own_attacks']]), 0.5, places=5)
            self.assertTrue(any(vic == 1 for _, _, vic in rec.active_ko_steps), 'Opponent active KO MUST be recorded!')

        # Split-step KO test: step 1 active moves to discard (prizes still 6); step 2 prizes drop to 4
        rec2 = EpisodePrizeMapRecorder()
        p_a = _mk_pkt(2, 0, 6, 6)
        p_a['observation']['state']['players'][1]['active'] = {'id': 'opp_ex', 'stack': [{'id': 'c_ex', 'key': 'fez'}]}
        p_b = _mk_pkt(2, 0, 6, 6)
        p_b['observation']['state']['players'][1]['active'] = None
        p_b['observation']['state']['players'][1]['discard'] = [{'id': 'c_ex', 'key': 'fez'}]
        p_c = _mk_pkt(2, 0, 4, 6)
        p_c['observation']['state']['players'][1]['active'] = None
        p_c['observation']['state']['players'][1]['discard'] = [{'id': 'c_ex', 'key': 'fez'}]
        rec2.record_decision(p_a, 1, 'preset-dragapult', {'k': 1})
        rec2.record_transition(p_a, p_b, 0, 'attack')
        rec2.record_transition(p_b, p_c, 0, None)
        self.assertTrue(any(vic == 1 for _, _, vic in rec2.active_ko_steps), 'Split-step KO must be detected')

    def test_p1_val_split_zero_overlap_and_exit_quality_filters(self):
        # 1. Zero train/val overlap even when only 1 episode exists!
        class _Dummy:
            def __init__(self, ep, idx):
                self.episode_id = ep
                self.idx = idx
        one_ep = [_Dummy(0, i) for i in range(10)]
        tr, va, meta = split_train_val_non_overlapping(one_ep, val_ratio=0.2, seed=1)
        self.assertEqual(meta['valSplitMode'], 'intra_episode_non_overlapping')
        self.assertEqual(meta['valIndependentEpisodes'], 0)
        self.assertEqual({x.idx for x in tr} & {x.idx for x in va}, set(), 'Train & val MUST NOT overlap!')
        self.assertEqual(len(tr) + len(va), 10)

        # 2. ExIt v2 quality filters: reject failed_branches > 0, reject single-world lucky flips,
        #    and never blend outcome_z=0 into truncated games!
        base_kw = dict(
            episode_id=1, seat=0, deck_id='preset-fire', packed_v9={},
            target_probs=np.array([0.8, 0.2], dtype=np.float16),
            prior_probs=np.array([0.4, 0.6], dtype=np.float16),
            search_value=0.75, outcome_z=0.0, searched=True, flipped=True,
            world_agreement=1.0, q_margin=0.20, tiebreak_flip=False,
        )
        s_ok = ExItV2Sample(**base_kw, failed_branches=0, terminated=True)
        s_fb = ExItV2Sample(**base_kw, failed_branches=1, terminated=True)
        s_lucky = ExItV2Sample(**{**base_kw, 'world_agreement': 0.33, 'q_margin': 0.55}, failed_branches=0, terminated=True)
        s_high_half = ExItV2Sample(**{**base_kw, 'world_agreement': 0.50, 'q_margin': 0.35}, failed_branches=0, terminated=True)
        s_trunc = ExItV2Sample(**base_kw, failed_branches=0, terminated=False)

        self.assertTrue(_is_clean_flip(s_ok, 0.66, 0.05, 0.30))
        self.assertFalse(_is_clean_flip(s_fb, 0.66, 0.05, 0.30), 'Failed branches must reject flip')
        self.assertFalse(_is_clean_flip(s_lucky, 0.66, 0.05, 0.30), 'Single-world lucky flip (<0.5 agree) must be rejected')
        self.assertTrue(_is_clean_flip(s_high_half, 0.66, 0.05, 0.30))
        self.assertAlmostEqual(_sample_value_target(s_trunc, 0.25), 0.75, places=6, msg='Truncated game must NOT blend outcome_z=0')
        self.assertAlmostEqual(_sample_value_target(s_ok, 0.25), 0.75 * 0.75, places=6)

        # 3. Planned multi-pick choice continuation step must NOT be killed by parent q_margin=0!
        s_plan_ok = ExItV2Sample(**{**base_kw, 'q_margin': 0.0, 'world_agreement': 1.0}, failed_branches=0, planned_choice_step=True)
        s_plan_fb = ExItV2Sample(**{**base_kw, 'q_margin': 0.0, 'world_agreement': 1.0}, failed_branches=1, planned_choice_step=True)
        s_plan_low_agree = ExItV2Sample(**{**base_kw, 'q_margin': 0.0, 'world_agreement': 0.33}, failed_branches=0, planned_choice_step=True)
        self.assertTrue(_is_clean_flip(s_plan_ok, 0.66, 0.05, 0.30), 'Clean planned combo step must survive parent q_margin=0')
        self.assertFalse(_is_clean_flip(s_plan_fb, 0.66, 0.05, 0.30))
        self.assertFalse(_is_clean_flip(s_plan_low_agree, 0.66, 0.05, 0.30))

        # 4. Failed-branch samples MUST be masked out of ExIt value MSE & B1 truncated samples must not blend 0!
        import torch
        vals_t = torch.tensor([0.1, 0.1], dtype=torch.float32)
        tgts_t = torch.tensor([0.5, 0.9], dtype=torch.float32)  # item 1 has huge error but failed_branches > 0
        mask_t = torch.tensor([1.0, 0.0], dtype=torch.float32)
        self.assertAlmostEqual(float(_masked_value_mse(vals_t, tgts_t, mask_t).item()), (0.1 - 0.5) ** 2, places=6)
        self.assertAlmostEqual(float(_masked_value_mse(vals_t, tgts_t, torch.zeros(2)).item()), 0.0, places=6)

        d_trunc = DistillSample(0, 0, 'preset-fire', {}, np.array([1.0], dtype=np.float16), 0.8, 0.0, terminated=False)
        d_term = DistillSample(0, 0, 'preset-fire', {}, np.array([1.0], dtype=np.float16), 0.8, 1.0, terminated=True)
        self.assertAlmostEqual(_distill_value_target(d_trunc, 0.25), 0.8, places=6)
        self.assertAlmostEqual(_distill_value_target(d_term, 0.25), 0.85, places=6)

        # 5. PPO best.pt selection must NEVER lock on Update 1 with a synthetic 0.50 baseline!
        upd1, b1 = _should_update_best_checkpoint(0, None, -1.0, min_games=20)
        self.assertTrue(upd1); self.assertEqual(b1, -1.0)
        upd2, b2 = _should_update_best_checkpoint(5, 0.20, b1, min_games=20)
        self.assertTrue(upd2); self.assertEqual(b2, -1.0)
        upd10, b10 = _should_update_best_checkpoint(20, 0.42, b2, min_games=20)
        self.assertTrue(upd10); self.assertAlmostEqual(b10, 0.42, places=6)
        upd11, b11 = _should_update_best_checkpoint(25, 0.40, b10, min_games=20)
        self.assertFalse(upd11); self.assertAlmostEqual(b11, 0.42, places=6)
        upd12, b12 = _should_update_best_checkpoint(30, 0.48, b11, min_games=20)
        self.assertTrue(upd12); self.assertAlmostEqual(b12, 0.48, places=6)

    @unittest.skipUnless(DEFAULT_V1_TEACHER.exists(), 'Requires v1 teacher models/ppo-stage7-latest.pt')
    def test_p1_eval_v2_truncated_games_never_fake_50_percent_winrate(self):
        rep = run_paired_duel(
            cand_policy=DEFAULT_V1_TEACHER,
            cand_version='v1',
            opp_policy=DEFAULT_V1_TEACHER,
            opp_version='v1',
            decks='preset-fire',
            pairs_per_deck=1,
            use_search=False,
            max_steps=2,
            max_turns=2,
            device='cpu',
            seed=808,
        )
        self.assertEqual(rep['games'], 2)
        self.assertEqual(rep['terminated'], 0)
        self.assertEqual(rep['truncated'], 2)
        self.assertEqual(rep['truncationRate'], 1.0)
        self.assertIsNone(rep['decisiveWinRate'], 'All-truncated duel MUST report None, NEVER fake 0.5 winRate!')
        self.assertEqual(rep['paired']['incomplete'], 1)

    def test_p1_ppo_v2_rollout_boundary_terminal_reward_preserved(self):
        # Simulate exact rollout-boundary condition: game wins on the final step of rollout
        sl = {
            'learner_seat': 0,
            'opp_kind': 'v1',
            'pkt': {'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0], 'decision': None},
            'ep_steps': [{'reward': 0.0, 'done': False, 'value': 0.2, 'action': 0, 'logp': -0.5, 'packed': {}}],
        }
        finished_segs = []
        wins_all, wins_v1 = [], []
        settled = _settle_slot_if_done(sl, finished_segs, wins_all, wins_v1)
        self.assertTrue(settled)
        self.assertEqual(len(finished_segs), 1)
        seg, next_v = finished_segs[0]
        self.assertAlmostEqual(seg[-1]['reward'], 1.0, places=6, msg='Terminal +1 reward MUST be preserved at rollout boundary!')
        self.assertTrue(seg[-1]['done'], 'Terminal done=True MUST be set at rollout boundary!')
        self.assertEqual(next_v, 0.0)
        self.assertEqual(wins_all, [1.0])
        self.assertEqual(wins_v1, [1.0])
        self.assertEqual(sl['ep_steps'], [])

        # Also test dual-seat self-play settlement: Seat 0 gets +1.0, Seat 1 gets -1.0, win counter updates ONCE!
        sl_dual = {
            'learner_seat': 0,
            'opp_kind': 'self',
            'pkt': {'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0], 'decision': None},
            'ep_steps': [
                [{'reward': 0.0, 'done': False, 'value': 0.1, 'action': 0, 'logp': -0.3, 'packed': {}}],
                [{'reward': 0.0, 'done': False, 'value': -0.1, 'action': 1, 'logp': -0.4, 'packed': {}}],
            ],
        }
        segs2, w_all2, w_v12 = [], [], []
        self.assertTrue(_settle_slot_if_done(sl_dual, segs2, w_all2, w_v12))
        self.assertEqual(len(segs2), 2)
        self.assertAlmostEqual(segs2[0][0][-1]['reward'], 1.0, places=6)
        self.assertAlmostEqual(segs2[1][0][-1]['reward'], -1.0, places=6)
        self.assertTrue(segs2[0][0][-1]['done'] and segs2[1][0][-1]['done'])
        self.assertEqual(w_all2, [1.0])
        self.assertEqual(w_v12, [])
        self.assertEqual(sl_dual['ep_steps'], [[], []])

    @unittest.skipUnless(DEFAULT_V1_TEACHER.exists(), 'Requires v1 teacher models/ppo-stage7-latest.pt')
    def test_eval_v2_multi_worker_deck_parallelism(self):
        rep = run_paired_duel(
            cand_policy=DEFAULT_V1_TEACHER,
            cand_version='v1',
            opp_policy=DEFAULT_V1_TEACHER,
            opp_version='v1',
            decks='preset-fire,preset-dragapult',
            pairs_per_deck=1,
            workers=2,
            use_search=False,
            max_steps=80,
            max_turns=15,
            device='cpu',
            seed=909,
        )
        self.assertEqual(rep['workers'], 2)
        self.assertEqual(rep['games'], 4)
        self.assertEqual(set(rep['byDeck'].keys()), {'preset-fire', 'preset-dragapult'})
        self.assertEqual(rep['candFailedBranches'], 0)

    @unittest.skipUnless(DEFAULT_V1_TEACHER.exists(), 'Requires v1 teacher models/ppo-stage7-latest.pt')
    def test_full_b1_b2_b3_b4_eval_pipeline_e2e_tier_b_224(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Stage B1: Dual-Encoding Warm-Start Distillation (tier_b_224)
            ds_b1 = collect_dual_encoding_dataset(
                teacher_path=DEFAULT_V1_TEACHER,
                games=5,
                envs=2,
                deck_spec='preset-dragapult,preset-fire',
                device='cpu',
                seed=701,
                max_steps=180,
                max_turns=30,
            )
            self.assertGreater(len(ds_b1['train']), 10)
            self.assertGreater(len(ds_b1['val']), 0)
            train_eps = {s.episode_id for s in ds_b1['train']}
            val_eps = {s.episode_id for s in ds_b1['val']}
            if len(train_eps | val_eps) >= 2:
                self.assertEqual(train_eps & val_eps, set(), 'Train/val must split strictly by episode_id')

            sum_b1 = train_distill_v2(
                ds_b1,
                output_dir=root / 'b1',
                tier='tier_b_224',
                epochs=5,
                batch_size=32,
                lr=8e-4,
                device='cpu',
                seed=701,
            )
            b1_ckpt = Path(sum_b1['bestCheckpoint'])
            self.assertTrue(b1_ckpt.exists())
            self.assertLess(sum_b1['bestVal']['kl'], sum_b1['epoch0Val']['kl'], 'B1 distillation must reduce val KL')

            # 2. Stage B2: Pure Self-Play PPO v2 (league with self + snapshot + v1 R2 dual-encoder!)
            sum_b2 = run_ppo_v2(
                init_checkpoint=b1_ckpt,
                output_dir=root / 'b2',
                tier='tier_b_224',
                v1_anchor_path=DEFAULT_V1_TEACHER,
                decks='preset-dragapult,preset-fire',
                envs=2,
                total_steps=96,
                rollout_steps=48,
                epochs=2,
                minibatch_size=24,
                critic_warmup_steps=0,
                max_steps=160,
                max_turns=30,
                device='cpu',
                seed=702,
            )
            b2_ckpt = Path(sum_b2['bestCheckpoint'])
            self.assertTrue(b2_ckpt.exists())
            self.assertGreaterEqual(sum_b2['totalSteps'], 96)

            # 3. Stage B3: 100% From-Scratch Standalone ValueNet v2 (10-dim Prize-Map Aux)
            ds_b3 = collect_value_v2_dataset(
                policy_checkpoint=b2_ckpt,
                games=4,
                envs=2,
                deck_spec='preset-dragapult,preset-fire',
                v1_opponent_path=DEFAULT_V1_TEACHER,
                max_steps=220,
                max_turns=45,
                device='cpu',
                seed=703,
            )
            self.assertGreater(len(ds_b3['train']), 0)
            self.assertEqual(ds_b3['train'][0].aux_targets.shape, (AUX_V2_TARGET_DIM,))
            self.assertEqual(ds_b3['train'][0].aux_masks.shape, (AUX_V2_TARGET_DIM,))

            sum_b3 = train_value_v2(
                ds_b3,
                output_dir=root / 'b3',
                tier='tier_b_224',
                epochs=2,
                batch_size=32,
                device='cpu',
                seed=703,
            )
            b3_ckpt = Path(sum_b3['bestCheckpoint'])
            self.assertTrue(b3_ckpt.exists())
            enc_v9 = EncoderV9(ds_b3['catalog'])
            val_loaded, _ = load_v2_value_checkpoint(b3_ckpt, enc_v9, device='cpu')
            self.assertEqual(val_loaded.aux_dim, AUX_V2_TARGET_DIM)

            # 4. Stage B4: Both-Sides Timed Search ExIt v2 + Value Export
            fast_scfg = SearchConfig(
                worlds=2, top_k=2, search_depth=1, turn_horizon=1, max_sim_steps=8,
                skip_prior_threshold=1.01,
                step_time_budget_ms=250.0,
                endgame_time_budget_ms=350.0,
                time_safety_margin_ms=40.0,
            )
            ds_b4 = collect_exit_v2_dataset(
                policy_checkpoint=b2_ckpt,
                value_checkpoint=b3_ckpt,
                games=2,
                envs=2,
                deck_spec='preset-dragapult,preset-fire',
                search_cfg=fast_scfg,
                max_steps=80,
                max_turns=20,
                device='cpu',
                seed=704,
            )
            self.assertGreater(len(ds_b4['train']), 0)
            self.assertGreater(ds_b4['stats']['searched'], 0, 'B4 smoke test must actually execute live v2 searches!')
            self.assertEqual(ds_b4['stats']['failedBranches'], 0)
            sum_b4 = train_exit_v2(
                ds_b4,
                init_checkpoint=b2_ckpt,
                output_dir=root / 'b4',
                epochs=2,
                batch_size=32,
                device='cpu',
                seed=704,
            )
            b4_ckpt = Path(sum_b4['bestCheckpoint'])
            self.assertTrue(b4_ckpt.exists())
            pol_loaded, _ = load_v2_policy_checkpoint(b4_ckpt, enc_v9, device='cpu')
            self.assertEqual(pol_loaded.attn_dim, 224)

            # 4b. Verify multi-worker shard parallel collection (`workers=2, envs=1`) merges cleanly!
            ds_b4_par = collect_exit_v2_dataset_parallel(
                policy_checkpoint=b2_ckpt,
                value_checkpoint=b3_ckpt,
                games=2,
                workers=2,
                envs_per_worker=1,
                deck_spec='preset-fire',
                max_steps=60,
                max_turns=15,
                step_time_budget_ms=150.0,
                device='cpu',
                seed=714,
                work_dir=root / 'b4_par',
            )
            self.assertEqual(ds_b4_par['stats']['workers'], 2)
            self.assertEqual(ds_b4_par['stats']['games'], 2)
            self.assertGreater(ds_b4_par['stats']['trainSamples'] + ds_b4_par['stats']['valSamples'], 0)
            tr_e = {s.episode_id for s in ds_b4_par['train']}
            va_e = {s.episode_id for s in ds_b4_par['val']}
            self.assertEqual(tr_e & va_e, set(), 'Parallel shard merge must preserve zero-overlap episode split')

            # 4c. Stage B4.5: Strong-Search ValueNet v2 Refinement (zero train/val leak + Epoch-0 non-regression guard!)
            merged_val_ds = merge_value_v2_datasets(ds_b3, ds_b4['valueDataset'], extra_weight=2.0)
            m_tr_e = {s.episode_id for s in merged_val_ds['train']}
            m_va_e = {s.episode_id for s in merged_val_ds['val']}
            self.assertEqual(m_tr_e & m_va_e, set(), 'Merged B3+B4 value dataset must have zero train/val episode overlap')
            sum_b45 = train_value_v2(
                merged_val_ds,
                output_dir=root / 'b45_val',
                tier='tier_b_224',
                init_checkpoint=b3_ckpt,
                epochs=2,
                batch_size=32,
                lr=1e-4,
                lr_end=1e-5,
                device='cpu',
                seed=715,
            )
            b45_ckpt = Path(sum_b45['bestCheckpoint'])
            self.assertTrue(b45_ckpt.exists())
            self.assertIsNotNone(sum_b45['epoch0Val'])
            self.assertLessEqual(
                sum_b45['bestVal']['overall']['bce'],
                sum_b45['epoch0Val']['overall']['bce'] + 1e-6,
                'B4.5 refinement must guarantee non-regression against Epoch-0 B3 checkpoint',
            )

            # 5. Unified Paired-Seat Duel (v2 B4+B4.5 vs v1 R2+V3, BOTH raw and timed-search!)
            duel_raw = run_paired_duel(
                cand_policy=b4_ckpt,
                cand_value=b3_ckpt,
                cand_version='v2',
                opp_policy=DEFAULT_V1_TEACHER,
                opp_value=(DEFAULT_V1_VALUE if DEFAULT_V1_VALUE.exists() else None),
                opp_version='v1',
                decks='preset-fire',
                pairs_per_deck=1,
                use_search=False,
                max_steps=160,
                max_turns=30,
                device='cpu',
                seed=705,
            )
            self.assertEqual(duel_raw['games'], 2)
            self.assertEqual(duel_raw['candFailedBranches'], 0)

            duel_search = run_paired_duel(
                cand_policy=b4_ckpt,
                cand_value=b3_ckpt,
                cand_version='v2',
                opp_policy=DEFAULT_V1_TEACHER,
                opp_value=(DEFAULT_V1_VALUE if DEFAULT_V1_VALUE.exists() else None),
                opp_version='v1',
                decks='preset-dragapult',
                pairs_per_deck=1,
                use_search=True,
                step_time_budget_ms=150.0,
                endgame_time_budget_ms=200.0,
                max_steps=40,
                max_turns=12,
                device='cpu',
                seed=706,
            )
            self.assertEqual(duel_search['games'], 2)
            self.assertEqual(duel_search['candFailedBranches'], 0)


if __name__ == '__main__':
    unittest.main()
