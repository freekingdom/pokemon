"""Strict mathematical equivalence & zero-regression tests for Tier-1 v2 fast inference."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

import numpy as np
import torch

from training.rl.choices import ChoiceController
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchEnv,
    SearchRequest,
    canonical_action_signature,
    deterministic_argmax_probs,
    make_v24_halving_search_config,
)
from training.v2.architectures_v2 import (
    build_v2_policy,
    build_v2_value_net,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
)
from training.v2.common import SIM_SESSION_DEFAULTS
from training.v2.encoding_v9 import EncodedV9, EncoderV9, collate_v9
from training.v2.fast_infer_v2 import FastEncoderV9, enable_fast_v2_inference
from training.v2.public_memory import PublicMemoryTracker
from training.ppo_inference import GuardedV2Session

ROOT = Path(__file__).resolve().parents[1]
POLICY_CKPT = ROOT / 'models' / 'v2-full-r3' / 'ppo-v23' / 'selected_best.pt'
VALUE_CKPT = ROOT / 'models' / 'v2-full-r2' / 'value-selected' / 'best.pt'
CUSTOM_DECKS = ROOT / 'training' / 'configs' / 'stage7-decks-phase3.json'


def _assert_encoded_v9_equal(tc: unittest.TestCase, a: EncodedV9, b: EncodedV9, ctx: str = ''):
    tc.assertEqual(int(a.context), int(b.context), f'{ctx}: context mismatch')
    for int_field in (
        'board_cards', 'board_tools', 'candidate_cards', 'mask',
        'recent_cards', 'pending_cards', 'candidate_modes', 'hand_cards',
    ):
        arr_a = getattr(a, int_field)
        arr_b = getattr(b, int_field)
        tc.assertEqual(arr_a.shape, arr_b.shape, f'{ctx}: {int_field} shape mismatch')
        tc.assertTrue(np.array_equal(arr_a, arr_b), f'{ctx}: {int_field} values differ')

    for flt_field in (
        'board_energy', 'board', 'bags', 'own_deck_struct', 'global_features',
        'candidates', 'recent_features', 'pending_features', 'hand_features',
        'opp_revealed_archetype', 'own_prize_known_mask', 'own_prize_exact_counts',
    ):
        arr_a = getattr(a, flt_field)
        arr_b = getattr(b, flt_field)
        tc.assertEqual(arr_a.shape, arr_b.shape, f'{ctx}: {flt_field} shape mismatch')
        diff = float(np.max(np.abs(arr_a - arr_b))) if arr_a.size else 0.0
        tc.assertLessEqual(diff, 1e-6, f'{ctx}: {flt_field} max_abs_diff={diff}')


class TestFastInferV2Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.senv = SearchEnv(custom_deck_file=CUSTOM_DECKS, max_steps=320, max_turns=80)
        cls.catalog = cls.senv._call('catalog')
        cls.raw_enc = EncoderV9(cls.catalog)
        cls.fast_enc = FastEncoderV9(cls.raw_enc)

    @classmethod
    def tearDownClass(cls):
        cls.senv.close()

    def test_01_fast_encoder_v9_bit_identical_across_diverse_games(self):
        """FastEncoderV9 must match EncoderV9 across setup, actions, multi-picks, history & prize memory."""
        matchups = [
            (['preset-selfdestruct-dragapult', 'preset-eevee-box'], 202711),
            (['preset-joltik', 'preset-gardevoir'], 202719),
        ]
        checked = 0
        for decks, seed in matchups:
            pkt = self.senv.reset_slot('enc_parity', seed=seed, decks=decks, first=0)['packet']
            sessions_raw = [
                GuardedV2Session(self.raw_enc, 0, SIM_SESSION_DEFAULTS),
                GuardedV2Session(self.raw_enc, 1, SIM_SESSION_DEFAULTS),
            ]
            for step_i in range(65):
                if pkt.get('terminated') or pkt.get('truncated') or not pkt.get('decision'):
                    break
                seat = int(pkt['player'])
                sess = sessions_raw[seat]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    pkt = self.senv.step_slot('enc_parity', forced)
                    for s in sessions_raw:
                        s.result(pkt)
                    continue
                enc_ref, fb = sess.prepare(pkt)
                self.assertFalse(fb['stop'])
                # Inject synthetic prize check & known opp hand on some steps to exercise slots 54 & 55 + bag 9
                mem_copy = sess.memory.snapshot()
                if step_i % 7 == 0:
                    some_key = self.raw_enc.keys[10 + (step_i % 20)]
                    mem_copy.own_prize_exact[some_key] = step_i % 3
                    mem_copy.known_opp_hand[some_key] = 1
                enc_ref_2 = self.raw_enc.encode(pkt, sess.controller, sess.history, memory=mem_copy)
                enc_fast_2 = self.fast_enc.encode(pkt, sess.controller, sess.history, memory=mem_copy)
                _assert_encoded_v9_equal(self, enc_ref_2, enc_fast_2, ctx=f'seed={seed} step={step_i}')
                checked += 1

                legal = np.flatnonzero(enc_ref.mask)
                act_idx = int(legal[step_i % len(legal)])
                ctrl, tok, sel, tr = sess.begin_step(pkt, act_idx, {}, 0.0, capture_trace=False)
                if sel is None:
                    pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                else:
                    after = self.senv.step_slot('enc_parity', sel)
                    pkt, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
                    sessions_raw[1 - seat].result(pkt)
        self.assertGreater(checked, 40)

    def test_02_fast_model_and_valuenet_numerical_parity_and_train_fallback(self):
        """Patched Policy & ValueNet must match unpatched outputs (< 1e-5) on heterogeneous batches."""
        torch.manual_seed(12345)
        if POLICY_CKPT.is_file() and VALUE_CKPT.is_file():
            pol_ref, ckpt = load_v2_policy_checkpoint(POLICY_CKPT, self.raw_enc, device='cpu')
            pol_fast, _ = load_v2_policy_checkpoint(POLICY_CKPT, self.raw_enc, device='cpu')
            val_ref, _ = load_v2_value_checkpoint(VALUE_CKPT, self.raw_enc, device='cpu')
            val_fast, _ = load_v2_value_checkpoint(VALUE_CKPT, self.raw_enc, device='cpu')
            self.assertEqual(ckpt['encoder']['layoutFingerprint'], self.raw_enc.metadata['layoutFingerprint'])
        else:
            pol_ref = build_v2_policy(self.raw_enc, 'tier_a_192').eval()
            pol_fast = copy.deepcopy(pol_ref).eval()
            val_ref = build_v2_value_net(self.raw_enc, 'tier_a_192').eval()
            val_fast = copy.deepcopy(val_ref).eval()

        ref_sd_keys = list(pol_ref.state_dict().keys())
        enable_fast_v2_inference(pol_fast, val_fast)
        self.assertEqual(list(pol_fast.state_dict().keys()), ref_sd_keys)

        # Collect heterogeneous samples (varying entity counts, candidate counts, prize_check active/inactive)
        samples: list[EncodedV9] = []
        pkt = self.senv.reset_slot('mdl_parity', seed=202733, decks=['preset-eevee-box', 'preset-dragapult'], first=0)['packet']
        sessions = [
            GuardedV2Session(self.fast_enc, 0, SIM_SESSION_DEFAULTS),
            GuardedV2Session(self.fast_enc, 1, SIM_SESSION_DEFAULTS),
        ]
        for step_i in range(45):
            if pkt.get('terminated') or pkt.get('truncated') or not pkt.get('decision'):
                break
            seat = int(pkt['player'])
            sess = sessions[seat]
            forced = sess.forced_request(pkt)
            if forced is not None:
                pkt = self.senv.step_slot('mdl_parity', forced)
                for s in sessions:
                    s.result(pkt)
                continue
            enc, _ = sess.prepare(pkt)
            if step_i % 5 == 0:
                mem_p = sess.memory.snapshot()
                mem_p.own_prize_exact[self.raw_enc.keys[15]] = 1
                mem_p.own_prize_exact[self.raw_enc.keys[16]] = 0
                enc = self.fast_enc.encode(pkt, sess.controller, sess.history, memory=mem_p)
            samples.append(enc)
            act_idx = int(np.flatnonzero(enc.mask)[0])
            ctrl, tok, sel, tr = sess.begin_step(pkt, act_idx, {}, 0.0, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                after = self.senv.step_slot('mdl_parity', sel)
                pkt, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)

        self.assertGreaterEqual(len(samples), 12)
        for subset in ([samples[0]], samples[:6], samples):
            batch = collate_v9(subset, 'cpu')
            with torch.no_grad():
                dist_ref, v_ref = pol_ref(batch)
                vn_ref = val_ref.predict_value(batch, beta_normal=0.03, beta_behind=0.18)
            with torch.inference_mode():
                dist_fast, v_fast = pol_fast(batch)
                probs_pv, v_pv = pol_fast.forward_probs_and_value(batch)
                v_only = pol_fast.forward_value_only(batch)
                vn_fast = val_fast.predict_value(batch, beta_normal=0.03, beta_behind=0.18)

            self.assertLessEqual(float((dist_ref.probs - dist_fast.probs).abs().max().item()), 1e-5)
            self.assertLessEqual(float((dist_ref.probs - probs_pv).abs().max().item()), 1e-5)
            self.assertLessEqual(float((v_ref - v_fast).abs().max().item()), 1e-5)
            self.assertLessEqual(float((v_ref - v_pv).abs().max().item()), 1e-5)
            self.assertLessEqual(float((v_ref - v_only).abs().max().item()), 1e-5)
            self.assertLessEqual(float((vn_ref - vn_fast).abs().max().item()), 1e-5)

        # Verify train() mode fallback still supports autograd cleanly
        pol_fast.train()
        batch_tr = collate_v9(samples[:3], 'cpu')
        dist_tr, v_tr = pol_fast(batch_tr)
        loss = dist_tr.entropy().mean() + v_tr.mean()
        loss.backward()
        pol_fast.eval()

    @unittest.skipUnless(POLICY_CKPT.is_file() and VALUE_CKPT.is_file(), 'Requires v2 checkpoints')
    def test_03_unlimited_budget_search_decision_equivalence(self):
        """Unlimited-budget V2.4 search must pick identical actions & Q values before vs after acceleration."""
        pol_ref, _ = load_v2_policy_checkpoint(POLICY_CKPT, self.raw_enc, device='cpu')
        val_ref, _ = load_v2_value_checkpoint(VALUE_CKPT, self.raw_enc, device='cpu')
        pol_fast, _ = load_v2_policy_checkpoint(POLICY_CKPT, self.raw_enc, device='cpu')
        val_fast, _ = load_v2_value_checkpoint(VALUE_CKPT, self.raw_enc, device='cpu')
        enable_fast_v2_inference(pol_fast, val_fast)

        cfg_unlimited = make_v24_halving_search_config(
            step_time_budget_ms=0.0,
            endgame_time_budget_ms=0.0,
            blend_online_critic_weight=0.25,
        )
        searcher_ref = GumbelISSearcher(
            self.raw_enc, pol_ref, 'cpu', cfg_unlimited,
            sim_session_config=SIM_SESSION_DEFAULTS,
            value_eval_fn=lambda b: val_ref.predict_value(b, beta_normal=0.03, beta_behind=0.18),
        )
        searcher_fast = GumbelISSearcher(
            self.fast_enc, pol_fast, 'cpu', cfg_unlimited,
            sim_session_config=SIM_SESSION_DEFAULTS,
            value_eval_fn=lambda b: val_fast.predict_value(b, beta_normal=0.03, beta_behind=0.18),
        )

        # Advance to a complex Turn-3 multi-candidate play state
        pkt = self.senv.reset_slot('srch_eq', seed=202701, decks=['preset-selfdestruct-dragapult', 'preset-dragapult'], first=0)['packet']
        sessions = [
            GuardedV2Session(self.raw_enc, 0, SIM_SESSION_DEFAULTS),
            GuardedV2Session(self.raw_enc, 1, SIM_SESSION_DEFAULTS),
        ]
        self.senv.belief_create('trk_eq', 0)
        target_pkt = None
        for _ in range(35):
            if pkt.get('terminated') or pkt.get('truncated') or not pkt.get('decision'):
                break
            self.senv.belief_observe('trk_eq', pkt)
            seat = int(pkt['player'])
            st = pkt['observation']['state']
            if (st.get('phase') == 'play'
                    and int(st.get('turn', 0)) >= 3
                    and seat == 0
                    and pkt['decision']['kind'] == 'action'
                    and len(pkt['decision'].get('candidates') or []) >= 5):
                target_pkt = pkt
                break
            sess = sessions[seat]
            forced = sess.forced_request(pkt)
            if forced is not None:
                pkt = self.senv.step_slot('srch_eq', forced)
                for s in sessions:
                    s.result(pkt)
                continue
            enc, _ = sess.prepare(pkt)
            with torch.no_grad():
                dist, _ = pol_ref(collate_v9([enc], 'cpu'))
                p_np = dist.probs[0].numpy()
            act_i = deterministic_argmax_probs(p_np, enc.mask)
            ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, 0.0, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                after = self.senv.step_slot('srch_eq', sel)
                pkt, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)

        self.assertIsNotNone(target_pkt)
        sess0_a = copy.deepcopy(sessions[0])
        sess0_b = copy.deepcopy(sessions[0])
        sess0_b.v9_encoder = self.fast_enc
        sess0_b._mem_proxy._encoder = self.fast_enc
        enc_a, _ = sess0_a.prepare(target_pkt)
        enc_b, _ = sess0_b.prepare(target_pkt)
        _assert_encoded_v9_equal(self, enc_a, enc_b, ctx='search_root')
        with torch.no_grad():
            b_a = collate_v9([enc_a], 'cpu')
            prior_a = pol_ref(b_a)[0].probs[0].numpy()
            rval_a = float(val_ref.predict_value(b_a, beta_normal=0.03, beta_behind=0.18)[0].item())
        with torch.inference_mode():
            b_b = collate_v9([enc_b], 'cpu')
            prior_b = pol_fast.forward_probs_and_value(b_b)[0][0].numpy()
            rval_b = float(val_fast.predict_value(b_b, beta_normal=0.03, beta_behind=0.18)[0].item())

        res_ref = searcher_ref.search_one(SearchRequest(
            game_id='eq_ref',
            packet=target_pkt,
            encoded=enc_a,
            prior_probs=prior_a,
            root_value=rval_a,
            search_env=self.senv,
            seed=998877,
            tracker_id='trk_eq',
            session_history=sess0_a.history,
            public_memory=sess0_a.memory,
        ))
        res_fast = searcher_fast.search_one(SearchRequest(
            game_id='eq_fast',
            packet=target_pkt,
            encoded=enc_b,
            prior_probs=prior_b,
            root_value=rval_b,
            search_env=self.senv,
            seed=998877,
            tracker_id='trk_eq',
            session_history=sess0_b.history,
            public_memory=sess0_b.memory,
        ))
        self.senv.belief_release(['trk_eq'])

        self.assertTrue(res_ref.searched)
        self.assertTrue(res_fast.searched)
        self.assertEqual(res_ref.action_index, res_fast.action_index)
        self.assertEqual(res_ref.sim_steps, res_fast.sim_steps)
        self.assertEqual(res_ref.halving_rounds, res_fast.halving_rounds)
        self.assertEqual(res_ref.phase1_candidates, res_fast.phase1_candidates)
        self.assertEqual(res_ref.phase2_candidates, res_fast.phase2_candidates)
        self.assertAlmostEqual(res_ref.chosen_q, res_fast.chosen_q, places=5)
        self.assertAlmostEqual(res_ref.search_value, res_fast.search_value, places=5)
        for k_cand, q_val in res_ref.candidate_q.items():
            self.assertAlmostEqual(q_val, res_fast.candidate_q[k_cand], places=5)


if __name__ == '__main__':
    unittest.main()
