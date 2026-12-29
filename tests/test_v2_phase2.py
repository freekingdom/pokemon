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

from training.rl.is_mcts import SearchConfig
from training.v2.architectures_v2 import (
    AUX_V2_IDX,
    AUX_V2_TARGET_DIM,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
)
from training.v2.common import DEFAULT_V1_TEACHER, DEFAULT_V1_VALUE
from training.v2.distill_v2 import collect_dual_encoding_dataset, train_distill_v2
from training.v2.encoding_v9 import EncoderV9
from training.v2.eval_v2 import run_paired_duel
from training.v2.exit_v2 import collect_exit_v2_dataset, train_exit_v2
from training.v2.ppo_v2 import run_ppo_v2
from training.v2.value_v2 import (
    EpisodePrizeMapRecorder,
    collect_value_v2_dataset,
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

            # 5. Unified Paired-Seat Duel (v2 B4+B3 vs v1 R2+V3, BOTH raw and timed-search!)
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
