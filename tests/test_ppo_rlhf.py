"""Unit and end-to-end tests for RLHF-style AnchoredPPO (Critic Warmup, Anchor-KL, Cancel Zero-Entropy)."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from training.pokemon_env import PokemonEnv
from training.rl.architectures import build_policy_network
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.network import collate
from training.rl.ppo import Transition, finish_trajectory
from training.rl.ppo_rlhf import AnchoredPPO
from training.train_ppo import scheduled_learning_rate

ROOT = Path(__file__).resolve().parents[1]
INIT_WEIGHTS = ROOT / 'models/stage7-u1361.pt'
RLHF_CFG = ROOT / 'training/configs/stage7-rlhf.json'


class PPORLHFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with PokemonEnv(size=1, max_steps=120, max_turns=20) as env:
            cls.catalog = env.catalog()
            cls.enc = Encoder(cls.catalog)
            cls.samples = []
            pkt = env.reset(seed=74101, decks=['preset-festival', 'preset-gholdengo'], first=0)
            for _ in range(10):
                if pkt['decision'] is None:
                    break
                ctrl = ChoiceController(pkt, allow_concede=False)
                enc_obs = cls.enc.encode(pkt, ctrl)
                if sum(enc_obs.mask) >= 2:
                    cls.samples.append(enc_obs)
                pkt = env.step(env.baseline('fallback'))
        cls.base_cfg = load_config(RLHF_CFG)
        cls.small_cfg = dict(cls.base_cfg, hidden=64, embedding=16, attn_dim=32, attn_heads=2, attn_layers=1,
                             epochs=2, minibatch_size=8, critic_warmup_steps=100, critic_warmup_lr=1e-2,
                             learning_rate=1e-3, anchor_kl_coef=0.1, anchor_kl_mode='reverse',
                             cancel_zero_entropy=True, entropy_coef=0.05)

    def _make_transitions(self, model, *, outcome='completed', reward=1.0, local_pen=0.0):
        records = []
        with torch.no_grad():
            for i, enc_obs in enumerate(self.samples[:6]):
                batch = collate([enc_obs])
                dist, val = model(batch)
                act = int(dist.probs[0].argmax())
                lp = float(dist.log_prob(torch.tensor([act]))[0])
                v = float(val[0])
                t = Transition(
                    enc_obs, act, lp, v, f'tx:{i}',
                    reward=local_pen if outcome == 'cancelled' else 0.0,
                    outcome=outcome,
                    token_kind='cancel' if outcome == 'cancelled' else 'action',
                )
                records.append(t)
        finish_trajectory(records, reward, cancel_credit='cancel_only')
        return records

    def test_critic_warmup_keeps_actor_bit_for_bit_frozen_while_updating_critic(self):
        torch.manual_seed(7)
        model = build_policy_network(self.enc, self.small_cfg)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt = AnchoredPPO(model, self.small_cfg, device='cpu')
        records = self._make_transitions(model, outcome='completed', reward=1.0)

        # During warmup (current_steps=0 < 100): ONLY critic.* changes!
        m_warm = opt.update(records, current_steps=0)
        self.assertTrue(m_warm['criticWarmup'])
        self.assertEqual(m_warm['policy_loss'], 0.0)
        self.assertEqual(m_warm['anchor_kl'], 0.0)
        critic_moved = False
        for k, v in model.state_dict().items():
            diff = float((v - before[k]).abs().max())
            if k.startswith('critic.'):
                if diff > 0.0:
                    critic_moved = True
            else:
                self.assertEqual(diff, 0.0, f'Non-critic parameter {k} drifted during critic warmup!')
        self.assertTrue(critic_moved, 'Critic parameters did not update during critic warmup')

        # After warmup (current_steps=100 >= 100): actor parameters DO update!
        mid = {k: v.detach().clone() for k, v in model.state_dict().items()}
        m_act = opt.update(records, current_steps=100)
        self.assertFalse(m_act['criticWarmup'])
        actor_moved = any(
            float((v - mid[k]).abs().max()) > 0.0
            for k, v in model.state_dict().items()
            if not k.startswith('critic.')
        )
        self.assertTrue(actor_moved, 'Actor parameters did not update after critic warmup ended')

    def test_reverse_and_forward_anchor_kl_penalize_drift_and_pull_back_policy(self):
        for mode in ('reverse', 'forward'):
            torch.manual_seed(11)
            cfg = dict(self.small_cfg, critic_warmup_steps=0, anchor_kl_coef=0.5, anchor_kl_mode=mode,
                       value_coef=0.0, entropy_coef=0.0, learning_rate=5e-3, epochs=3)
            anchor = build_policy_network(self.enc, cfg).eval()
            for p in anchor.parameters():
                p.requires_grad_(False)
            model = copy.deepcopy(anchor)
            for p in model.parameters():
                p.requires_grad_(True)
            opt = AnchoredPPO(model, cfg, device='cpu', anchor_model=anchor)

            batch = collate(self.samples[:6])
            with torch.no_grad():
                d0, _ = model(batch)
                kl0 = float(opt._compute_step_anchor_kl(d0, batch).mean())
            self.assertAlmostEqual(kl0, 0.0, places=6)

            # Perturb actor head strongly away from anchor
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if not name.startswith('critic.'):
                        p.add_(0.25 * torch.randn_like(p))
                d_before, _ = model(batch)
                kl_before = float(opt._compute_step_anchor_kl(d_before, batch).mean())
            self.assertGreater(kl_before, 0.01)

            # Zero-advantage neutral transitions: pure Anchor-KL must pull policy back toward anchor!
            records = self._make_transitions(model, outcome='cancelled', reward=0.0, local_pen=0.0)
            m = opt.update(records, current_steps=0)
            self.assertGreater(m['anchor_kl'], 0.0)
            with torch.no_grad():
                d_after, _ = model(batch)
                kl_after = float(opt._compute_step_anchor_kl(d_after, batch).mean())
            self.assertLess(kl_after, kl_before, f'{mode} anchor KL failed to pull drifted policy back')

    def test_cancel_zero_entropy_eliminates_entropy_farming_on_cancelled_paths(self):
        torch.manual_seed(19)
        cfg_zero = dict(self.small_cfg, critic_warmup_steps=0, anchor_kl_coef=0.0,
                        value_coef=0.0, entropy_coef=0.1, cancel_zero_entropy=True)
        m1 = build_policy_network(self.enc, cfg_zero)
        before1 = {k: v.detach().clone() for k, v in m1.state_dict().items()}
        opt1 = AnchoredPPO(m1, cfg_zero, device='cpu')
        rec1 = self._make_transitions(m1, outcome='cancelled', reward=0.0, local_pen=0.0)
        out1 = opt1.update(rec1, current_steps=0)
        self.assertEqual(out1['entropy'], 0.0)
        self.assertEqual(out1['grad_norm'], 0.0)
        for k, v in m1.state_dict().items():
            self.assertEqual(float((v - before1[k]).abs().max()), 0.0)

        # Contrast: with cancel_zero_entropy=False, cancelled paths DO farm entropy gradient!
        cfg_old = dict(cfg_zero, cancel_zero_entropy=False)
        m2 = build_policy_network(self.enc, cfg_old)
        m2.load_state_dict(before1, strict=True)
        opt2 = AnchoredPPO(m2, cfg_old, device='cpu')
        rec2 = self._make_transitions(m2, outcome='cancelled', reward=0.0, local_pen=0.0)
        out2 = opt2.update(rec2, current_steps=0)
        self.assertGreater(out2['entropy'], 0.0)
        self.assertGreater(out2['grad_norm'], 0.0)

    def test_scheduled_lr_respects_critic_warmup_and_end_to_end_cli_train_and_resume(self):
        # LR schedule: warmup uses critic_warmup_lr, post-warmup decays smoothly from learning_rate -> learning_rate_end
        self.assertAlmostEqual(scheduled_learning_rate(self.base_cfg, 0), 3e-4)
        self.assertAlmostEqual(scheduled_learning_rate(self.base_cfg, 79999), 3e-4)
        self.assertAlmostEqual(scheduled_learning_rate(self.base_cfg, 80000), 8e-6)
        self.assertAlmostEqual(scheduled_learning_rate(self.base_cfg, 80000 + 750000), 5e-6)
        self.assertAlmostEqual(scheduled_learning_rate(self.base_cfg, 80000 + 1500000), 2e-6)

        if not INIT_WEIGHTS.exists():
            self.skipTest('models/stage7-u1361.pt missing')

        # Confirm layoutFingerprint is 100% unchanged!
        ck = torch.load(INIT_WEIGHTS, map_location='cpu', weights_only=False)
        self.assertEqual(self.enc.metadata['layoutFingerprint'], ck['encoder']['layoutFingerprint'])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tiny_cfg_path = tmp_path / 'rlhf-tiny.json'
            tiny_cfg = copy.deepcopy(self.base_cfg)
            tiny_cfg.update(
                device='cpu', envs=1, threads=1, rollout_steps=32, minibatch_size=16,
                critic_warmup_steps=10, critic_warmup_lr=1e-3,
                anchor_kl_coef=0.03, anchor_kl_mode='reverse', cancel_zero_entropy=True,
                eval_every=0, checkpoint_every=1, total_steps=300,
            )
            tiny_cfg_path.write_text(json.dumps(tiny_cfg), encoding='utf8')
            out_dir = tmp_path / 'rlhf-run'

            # 1) --check validates all new RLHF fields
            chk = subprocess.run(
                [sys.executable, '-m', 'training.train_ppo', '--check',
                 '--config', str(tiny_cfg_path), '--init-weights', str(INIT_WEIGHTS)],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            chk_data = json.loads(chk.stdout.strip().splitlines()[-1])
            self.assertEqual(chk_data['criticWarmupSteps'], 10)
            self.assertAlmostEqual(chk_data['anchorKlCoef'], 0.03)
            self.assertEqual(chk_data['anchorKlMode'], 'reverse')
            self.assertTrue(chk_data['cancelZeroEntropy'])

            # 2) --train runs update 1 in criticWarmup=True and update 2 in criticWarmup=False
            subprocess.run(
                [sys.executable, '-m', 'training.train_ppo', '--train',
                 '--config', str(tiny_cfg_path), '--init-weights', str(INIT_WEIGHTS),
                 '--output', str(out_dir)],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            rows = [json.loads(l) for l in (out_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            self.assertGreaterEqual(len(rows), 2)
            self.assertTrue(rows[0]['criticWarmup'])
            self.assertFalse(rows[1]['criticWarmup'])
            self.assertIn('anchor_kl', rows[1])

            # 3) --resume reloads anchor.pt seamlessly and runs a 3rd update
            res_steps = rows[-1]['progress']['steps'] + 32
            subprocess.run(
                [sys.executable, '-m', 'training.train_ppo', '--train',
                 '--resume', str(out_dir / 'latest.pt'), '--device', 'cpu', '--envs', '1',
                 '--total-steps', str(res_steps)],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            rows2 = [json.loads(l) for l in (out_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            self.assertGreater(len(rows2), len(rows))
            self.assertFalse(rows2[-1]['criticWarmup'])
            self.assertIn('anchor_kl', rows2[-1])


if __name__ == '__main__':
    unittest.main()
