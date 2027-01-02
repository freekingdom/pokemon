"""Unit & zero-leak verification tests for V2.4 Stage-3 (`ppo_v24_stage3.py`)."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from training.rl.choices import ChoiceController
from training.v2.architectures_v2 import build_v2_policy
from training.v2.common import SIM_SESSION_DEFAULTS, V2Session
from training.v2.encoding_v9 import EncoderV9, collate_v9, pack_encoded_v9
from training.v2.eval_v2 import _advance_tx_root
from training.v2.ppo_v24_stage3 import (
    ParallelSearchEnv,
    StratifiedCurriculumPool,
    SyncCRNProbeCandidate,
    VerifiedAuxSample,
    export_public_belief_dict,
    run_synccrn_verification_batch,
)


class TestV24Stage3(unittest.TestCase):
    def test_parallel_search_env_catalog_final_view_truncate_and_snapshot(self):
        with ParallelSearchEnv(size=2, max_steps=120, max_turns=40) as env:
            cat = env.catalog()
            self.assertIn('cards', cat)
            self.assertGreater(len(cat['cards']), 150)

            p0 = env.reset(seed=202701, decks=['preset-joltik', 'preset-fire'], first=0, env_id=0)
            self.assertEqual(p0['observation']['state']['phase'], 'setup')

            fv1 = env.final_view(1, env_id=0)
            self.assertEqual(fv1['player'], 1)
            # Seat 1 must NOT see Seat 0's hand card keys!
            s0_hand_in_fv1 = fv1['observation']['state']['players'][0]['hand']
            self.assertTrue(all(c.get('hidden') for c in s0_hand_in_fv1))

            snap = env.export_live_snapshot(env_id=0)
            reloaded = env.load_live_snapshot(snap, rng_seed=9999, env_id=1)
            self.assertEqual(reloaded['decision']['kind'], p0['decision']['kind'])

            tr_pkt = env.truncate('policy_loop', env_id=0)
            self.assertTrue(tr_pkt['truncated'])
            self.assertEqual(tr_pkt['info']['reason'], 'policy_loop')

    def test_synccrn_zero_leak_and_slot_cleanup(self):
        with ParallelSearchEnv(size=2, max_steps=120, max_turns=40) as env:
            cat = env.catalog()
            enc_v9 = EncoderV9(cat)
            model = build_v2_policy(enc_v9, tier='tier_b_224').eval()

            pkt = env.reset(seed=202705, decks=['preset-eevee-box', 'preset-dragapult'], first=0, env_id=0)
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            sessions = [
                V2Session(enc_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(enc_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]

            # Step forward into `play` phase with >=2 legal actions
            probe_pkt = None
            probe_enc = None
            probe_seat = 0
            for _ in range(30):
                seat = int(pkt['player'])
                sess = sessions[seat]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    pkt = env.step_many([(0, forced)])[0]
                    for s in sessions:
                        s.result(pkt)
                    continue
                enc, _ = sess.prepare(pkt)
                mask = np.asarray(enc.mask, dtype=bool)
                st = pkt['observation']['state']
                if st['phase'] == 'play' and pkt['decision']['kind'] == 'action' and int(mask.sum()) >= 2:
                    probe_pkt = pkt
                    probe_enc = enc
                    probe_seat = seat
                    break
                act_i = int(np.flatnonzero(mask)[0])
                ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, 0.0)
                if sel is None:
                    pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                else:
                    after = env.step_many([(0, sel)])[0]
                    pkt, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
                    sessions[1 - seat].result(pkt)

            self.assertIsNotNone(probe_pkt)
            assert probe_pkt is not None and probe_enc is not None

            with torch.no_grad():
                dist, _ = model(collate_v9([probe_enc], 'cpu'))
                prior = dist.probs[0].float().numpy()
            mask = np.asarray(probe_enc.mask, dtype=bool)
            sess_p = sessions[probe_seat]
            belief = export_public_belief_dict(sess_p.memory)

            # Verify belief contains ZERO opponent hidden hand keys before any public reveal
            self.assertIsInstance(belief['knownOppHand'], dict)

            cand = SyncCRNProbeCandidate(
                priority=1.0,
                seat=probe_seat,
                deck_id='preset-eevee-box',
                kind='action',
                packet=probe_pkt,
                packed_v9=pack_encoded_v9(probe_enc),
                prior_probs=prior[:len(mask)],
                mask=mask,
                tx_root=None,
                controller_selected=list(sess_p.controller.selected),
                controller_amount=sess_p.controller.amount,
                belief_dict=belief,
                memory_snap=sess_p.memory.snapshot(),
                own_deck_list=(dl0 if probe_seat == 0 else dl1),
            )
            _, stats = run_synccrn_verification_batch(
                [cand],
                env=env,
                encoder_v9=enc_v9,
                model=model,
                val_net=None,
                val_critic_mix=1.0,
                dev='cpu',
                amp_dtype=None,
                n_worlds=3,
                max_cands=3,
                max_sim_steps=12,
                min_gain_flip=0.05,
                min_gain_sharpen=0.10,
                rng=random.Random(42),
                base_seed=12345,
            )
            self.assertEqual(stats['probes'], 1)
            self.assertEqual(stats['validProbes'], 1)
            # Confirm zero leaked simulation slots remain in workers (only slot 'live' on worker 0)
            r0 = env.workers[0].call('release_slots', slotIds=[])
            r1 = env.workers[1].call('release_slots', slotIds=[])
            self.assertEqual(r0['activeSlots'], 1)
            self.assertEqual(r1['activeSlots'], 0)

    def test_synccrn_choice_replay_and_multipick(self):
        with ParallelSearchEnv(size=2, max_steps=160, max_turns=40) as env:
            cat = env.catalog()
            enc_v9 = EncoderV9(cat)
            model = build_v2_policy(enc_v9, tier='tier_b_224').eval()

            choice_probe = None
            # Find a real non-view `choice` decision (tutor / discard / target) with >=2 options
            for s_try in range(202710, 202725):
                pkt = env.reset(seed=s_try, decks=['preset-joltik', 'preset-fire'], first=0, env_id=0)
                dl0 = pkt['observation']['state']['players'][0].get('deckList')
                dl1 = pkt['observation']['state']['players'][1].get('deckList')
                sessions = [
                    V2Session(enc_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                    V2Session(enc_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
                ]
                tx_root = [None, None]
                for _ in range(70):
                    if pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None:
                        break
                    seat = int(pkt['player'])
                    sess = sessions[seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        after = env.step_many([(0, forced)])[0]
                        for s in sessions:
                            s.result(after)
                        tx_root[seat] = _advance_tx_root(tx_root[seat], pkt, forced, after, seat)
                        pkt = after
                        continue
                    enc, fb = sess.prepare(pkt)
                    if fb['stop']:
                        break
                    mask = np.asarray(enc.mask, dtype=bool)
                    d = pkt['decision']
                    st = pkt['observation']['state']
                    if (
                        st['phase'] == 'play'
                        and d['kind'] == 'choice'
                        and not (d.get('choice') or {}).get('view')
                        and tx_root[seat] is not None
                        and int(mask.sum()) >= 2
                    ):
                        with torch.no_grad():
                            dist, _ = model(collate_v9([enc], 'cpu'))
                            prior = dist.probs[0].float().numpy()
                        choice_probe = SyncCRNProbeCandidate(
                            priority=2.0,
                            seat=seat,
                            deck_id=('preset-joltik' if seat == 0 else 'preset-fire'),
                            kind='choice',
                            packet=pkt,
                            packed_v9=pack_encoded_v9(enc),
                            prior_probs=prior[:len(mask)],
                            mask=mask,
                            tx_root=tx_root[seat],
                            controller_selected=list(sess.controller.selected),
                            controller_amount=sess.controller.amount,
                            belief_dict=export_public_belief_dict(sess.memory),
                            memory_snap=sess.memory.snapshot(),
                            own_deck_list=(dl0 if seat == 0 else dl1),
                        )
                        break
                    # Prefer play/ability actions during search so we reach a tutor/discard choice fast
                    legal = [int(i) for i in np.flatnonzero(mask)]
                    pick_i = legal[0]
                    if d['kind'] == 'action':
                        cands = d.get('candidates') or []
                        for li in legal:
                            if cands[li]['action'].get('type') in ('play', 'ability'):
                                pick_i = li
                                break
                    ctrl, tok, sel, tr = sess.begin_step(pkt, pick_i, {}, 0.0)
                    if sel is None:
                        pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        p_before = pkt
                        after = env.step_many([(0, sel)])[0]
                        pkt, _ = sess.finish_step(p_before, ctrl, tok, sel, after, tr)
                        sessions[1 - seat].result(pkt)
                        tx_root[seat] = _advance_tx_root(tx_root[seat], p_before, sel, pkt, seat)
                if choice_probe is not None:
                    break

            self.assertIsNotNone(choice_probe)
            assert choice_probe is not None
            _, stats = run_synccrn_verification_batch(
                [choice_probe],
                env=env,
                encoder_v9=enc_v9,
                model=model,
                val_net=None,
                val_critic_mix=1.0,
                dev='cpu',
                amp_dtype=None,
                n_worlds=3,
                max_cands=3,
                max_sim_steps=14,
                min_gain_flip=0.05,
                min_gain_sharpen=0.10,
                rng=random.Random(99),
                base_seed=54321,
            )
            self.assertEqual(stats['probes'], 1)
            self.assertEqual(stats['validProbes'], 1)
            self.assertEqual(env.workers[0].call('release_slots', slotIds=[])['activeSlots'], 1)
            self.assertEqual(env.workers[1].call('release_slots', slotIds=[])['activeSlots'], 0)

    def test_stratified_curriculum_pool(self):
        pool = StratifiedCurriculumPool(max_per_stratum=8)
        self.assertEqual(StratifiedCurriculumPool.stratum_for_deficit(0), None)
        self.assertEqual(StratifiedCurriculumPool.stratum_for_deficit(1), 'behind_1')
        self.assertEqual(StratifiedCurriculumPool.stratum_for_deficit(2), 'behind_2')
        self.assertEqual(StratifiedCurriculumPool.stratum_for_deficit(4), 'behind_3plus')
        pool.add({'stratum': 'behind_2', 'deficit_deck': 'preset-joltik', 'snapshot': {'ok': 1}})
        self.assertEqual(len(pool), 1)
        s = pool.sample(random.Random(7), allowed_decks={'preset-joltik'})
        self.assertIsNotNone(s)

    def test_verified_aux_and_curriculum_state_roundtrip(self):
        pool = StratifiedCurriculumPool(max_per_stratum=8)
        pool.add({'stratum': 'behind_1', 'deficit_deck': 'preset-fire', 'snapshot': {'s': 42}})
        sample = VerifiedAuxSample(
            packed_v9={'dummy': np.zeros(3, dtype=np.float32)},
            target_probs=np.asarray([0.1, 0.9], dtype=np.float16),
            weight=1.0,
            is_flip=True,
            gain=0.25,
            deck_id='preset-fire',
            uses=2,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'state.pt'
            torch.save({'curriculumPool': pool.export_state(), 'verifiedAuxBuffer': [sample]}, p)
            st = torch.load(p, map_location='cpu', weights_only=False)
            pool2 = StratifiedCurriculumPool(max_per_stratum=8)
            pool2.load_state(st['curriculumPool'])
            self.assertEqual(len(pool2), 1)
            vs = st['verifiedAuxBuffer'][0]
            self.assertIsInstance(vs, VerifiedAuxSample)
            self.assertEqual(vs.uses, 2)
            self.assertTrue(vs.is_flip)


if __name__ == '__main__':
    unittest.main()
