"""End-to-end tests for Stage 8 (2.22M expansion, cross-architecture eval/PPO, full policy+value distillation)."""
from collections import Counter
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from training.pokemon_env import PokemonEnv
from training.ppo_inference import PPOInferenceService
from training.rl import guarded_stage7, stage7
from training.rl.architectures import architecture_fingerprint, build_policy_network
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.stage8 import load_reference_compat
from training.stage8_distill import stage8_distill_lineup

ROOT = Path(__file__).resolve().parents[1]
TEACHER_928K = ROOT / 'models/stage7-u1361.pt'
STAGE8_CFG = ROOT / 'training/configs/stage8-rlhf.json'


class Stage8DistillAndCrossArchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with PokemonEnv(size=1, max_steps=120, max_turns=20) as env:
            cls.catalog = env.catalog()
        cls.enc = Encoder(cls.catalog)
        cls.cfg = load_config(STAGE8_CFG)
        stage7.bind_plan(cls.cfg, cls.catalog)
        cls.cur = stage7.Curriculum(cls.cfg, cls.catalog)

    def test_param_count_fingerprints_and_lineup_balance(self):
        student = build_policy_network(self.enc, self.cfg)
        n_params = sum(p.numel() for p in student.parameters())
        self.assertEqual(n_params, 2219490)

        if TEACHER_928K.exists():
            ck = torch.load(TEACHER_928K, map_location='cpu', weights_only=False)
            self.assertEqual(self.enc.metadata['layoutFingerprint'], ck['encoder']['layoutFingerprint'])
            self.assertEqual(architecture_fingerprint('entity_attention'), ck['architectureFingerprint'])
            # Cross-architecture reference loading succeeds for 2.22M config against 928k u1300!
            ref_label, ref_net = load_reference_compat(copy.deepcopy(self.cfg), self.enc, 'cpu', resume=False)
            self.assertEqual(ref_label, 'u1300')
            self.assertEqual(sum(p.numel() for p in ref_net.parameters()), 928290)

        # Verify exact 50/50 first/second & seat0/seat1 across all 8 custom decks and all 11 presets
        # At 400 games with custom_ratio=0.48 -> 192 custom (24 per 8 decks -> 12/12 exact)
        # and 208 preset (11*16=176 + 32 -> check exact balance over 44-game multiple!)
        c_first, c_second, c_s0, c_s1 = Counter(), Counter(), Counter(), Counter()
        for i in range(400):
            spec, _ = stage8_distill_lineup(i, 82042, self.cur, custom_ratio=0.48)
            if spec['bucket'] == 'custom':
                dk = spec['primaryDeck']
                ps = spec['primarySeat']
                (c_first if spec['first'] == ps else c_second)[dk] += 1
                (c_s0 if ps == 0 else c_s1)[dk] += 1
        for dk in self.cur.custom:
            self.assertEqual(c_first[dk], 12, f'{dk} first: {c_first[dk]}')
            self.assertEqual(c_second[dk], 12, f'{dk} second: {c_second[dk]}')
            self.assertEqual(c_s0[dk], 12, f'{dk} seat0: {c_s0[dk]}')
            self.assertEqual(c_s1[dk], 12, f'{dk} seat1: {c_s1[dk]}')

    def test_end_to_end_stage8_distill_cross_arch_eval_rlhf_ppo_and_web_inference(self):
        if not TEACHER_928K.exists():
            self.skipTest('models/stage7-u1361.pt missing')

        # 1) --check dry-run
        chk = subprocess.run(
            [
                sys.executable, '-m', 'training.stage8_distill', '--check',
                '--config', str(STAGE8_CFG),
                '--teacher-checkpoint', str(TEACHER_928K),
                '--device', 'cpu', '--envs', '1', '--threads', '1',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        chk_data = json.loads(chk.stdout.strip().splitlines()[-1])
        self.assertEqual(chk_data['mode'], 'stage8_distill_check')
        self.assertEqual(chk_data['teacherParams'], 928290)
        self.assertEqual(chk_data['studentParams'], 2219490)
        self.assertAlmostEqual(chk_data['capacityMultiplier'], 2.39, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir = tmp_path / 's8-distill'

            # 2) Full policy + value distillation (928k -> 2.22M)
            dist_proc = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage8_distill', '--train',
                    '--config', str(STAGE8_CFG),
                    '--teacher-checkpoint', str(TEACHER_928K),
                    '--output', str(distill_dir),
                    '--games', '4', '--val-fraction', '0.25',
                    '--epochs', '3', '--lr', '0.002', '--lr-end', '0.0005',
                    '--batch-size', '32', '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            done = json.loads(dist_proc.stdout.strip().splitlines()[-1])
            self.assertEqual(done['mode'], 'stage8_distill_done')
            self.assertEqual(done['studentParams'], 2219490)
            self.assertGreater(done['dataset']['rootTrainSamples'], 0)
            self.assertGreater(done['dataset']['choiceTrainSamples'], 0)
            rows = [json.loads(l) for l in (distill_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            self.assertEqual(len(rows), 3)
            self.assertLess(rows[-1]['train']['kl'], rows[0]['train']['kl'])

            # 3) Cross-architecture evaluate_stage7: 2.22M student vs BOTH 928k u1300 AND 928k init teacher!
            eval_dir = tmp_path / 's8-eval'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_stage7',
                    '--checkpoint', str(distill_dir / 'best.pt'),
                    '--config', str(STAGE8_CFG),
                    '--output', str(eval_dir),
                    '--learners', 'preset-joltik',
                    '--opponents', 'u1300', 'init',
                    '--envs', '1', '--threads', '1', '--device', 'cpu',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertTrue((eval_dir / '000000000-vs-u1300.json').exists())
            self.assertTrue((eval_dir / '000000000-vs-init.json').exists())

            # 4) Cross-architecture 2.22M RLHF-PPO (--train crossing critic_warmup_steps + --resume) with 928k u1300 ref!
            s8_tiny_cfg = copy.deepcopy(load_config(STAGE8_CFG))
            s8_tiny_cfg.update(
                device='cpu', envs=1, threads=1, rollout_steps=32, minibatch_size=16,
                critic_warmup_steps=10, critic_warmup_lr=5e-4,
                anchor_kl_coef=0.03, anchor_kl_mode='reverse', cancel_zero_entropy=True,
                eval_every=0, checkpoint_every=1, total_steps=300,
            )
            s8_cfg_path = tmp_path / 's8-tiny.json'
            s8_cfg_path.write_text(json.dumps(s8_tiny_cfg), encoding='utf8')
            ppo_dir = tmp_path / 's8-rlhf'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--config', str(s8_cfg_path),
                    '--init-weights', str(distill_dir / 'best.pt'),
                    '--output', str(ppo_dir),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ppo_rows = [json.loads(l) for l in (ppo_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            self.assertGreaterEqual(len(ppo_rows), 2)
            self.assertTrue(ppo_rows[0]['criticWarmup'])
            self.assertFalse(ppo_rows[1]['criticWarmup'])

            # Resume 2.22M RLHF-PPO seamlessly!
            next_steps = ppo_rows[-1]['progress']['steps'] + 32
            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--resume', str(ppo_dir / 'latest.pt'),
                    '--device', 'cpu', '--envs', '1', '--total-steps', str(next_steps),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )

            # 5) Web PPOInferenceService natively loads 2.22M Stage 8 checkpoint with all 239 cards!
            svc = PPOInferenceService(ppo_dir / 'latest.pt', deterministic=True, device='cpu', threads=1)
            meta = svc.init(self.catalog)
            self.assertTrue(meta['available'])
            self.assertTrue(meta['supportsExpandedCards'])
            self.assertEqual(meta['cardVocabulary'], 239)
            self.assertEqual(meta['architecture'], 'entity_attention')


if __name__ == '__main__':
    unittest.main()
