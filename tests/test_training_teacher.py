"""Tests for the universal PTCG teacher RPC bridge, BC, Self-Play pool, eval, lr-end, and gamma."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import torch

from training.evaluate_ppo import parse_eval_opponents
from training.pokemon_env import PokemonEnv
from training.rl.bc import collect_demos
from training.rl.config import load_config, validate_config
from training.rl.encoding import Encoder
from training.rl.network import PolicyNetwork
from training.rl.self_play import OpponentPool, SelfPlayCollector, parse_opponent_mix, scheduled_opponent
from training.rl.teacher import TeacherClient, teacher_fingerprint
from training.train_ppo import scheduled_learning_rate

ROOT = Path(__file__).resolve().parents[1]


class TrainingTeacherTests(unittest.TestCase):
    def test_teacher_client_and_bc_collection_preserve_fingerprints(self):
        cfg = load_config()
        cfg['max_steps'] = 400
        cfg['max_turns'] = 80
        with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            self.assertTrue(
                catalog['rulesFingerprint'].startswith('d8742a1e'),
                f"rulesFingerprint changed unexpectedly: {catalog['rulesFingerprint']}",
            )
            encoder = Encoder(catalog)
            self.assertTrue(
                encoder.metadata['layoutFingerprint'].startswith('5f6db241'),
                f"layoutFingerprint changed unexpectedly: {encoder.metadata['layoutFingerprint']}",
            )
            with TeacherClient() as teacher:
                # Single decide & batch decide smoke test
                pkt = env.reset(seed=8801, decks=['preset-festival', 'preset-gholdengo'], first=0)
                sel = teacher.decide(pkt)
                self.assertEqual(sel['decisionId'], pkt['decision']['id'])
                batch = teacher.decide_many([(0, pkt)])
                self.assertEqual(batch[0], sel)

                # Full BC demo collection through PolicySession / ChoiceController
                episodes = collect_demos(
                    env, encoder, cfg, games=2, seed=8802, num_envs=1, source='teacher', teacher=teacher,
                )
        self.assertEqual(len(episodes), 2)
        for ep in episodes:
            self.assertGreater(ep['sampleCount'], 10)
            self.assertTrue(ep['terminated'] or ep['truncated'])

    def test_bc_ppo_check_accepts_teacher_source(self):
        proc = subprocess.run(
            [sys.executable, '-m', 'training.bc_ppo', '--check', '--source', 'teacher'],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload['mode'], 'bc_check_only')
        self.assertEqual(payload['sourcePolicy'], 'teacher')
        self.assertFalse(payload['trainingStarted'])
        self.assertTrue(payload['rulesFingerprint'].startswith('d8742a1e'))

    def test_opponent_mix_schedule_and_lr_decay_validation(self):
        mix = parse_opponent_mix('self_play=0.45,teacher=0.25,fallback=0.2,random=0.1')
        self.assertAlmostEqual(mix['self_play'], 0.45)
        self.assertAlmostEqual(mix['teacher'], 0.25)
        self.assertAlmostEqual(mix['fallback'], 0.20)
        self.assertAlmostEqual(mix['random'], 0.10)
        seq = [scheduled_opponent(i, mix) for i in range(20)]
        self.assertEqual(seq.count('self_play'), 9)
        self.assertEqual(seq.count('teacher'), 5)
        self.assertEqual(seq.count('fallback'), 4)
        self.assertEqual(seq.count('random'), 2)

        # Config validation for learning_rate_end, learning_rate_decay_steps & gamma
        cfg = load_config()
        cfg['learning_rate'] = 1e-4
        cfg['learning_rate_end'] = 2e-5
        cfg['learning_rate_decay_steps'] = 300000
        cfg['total_steps'] = 300000
        cfg['gamma'] = 0.985
        validate_config(cfg)
        self.assertAlmostEqual(scheduled_learning_rate(cfg, 0), 1e-4)
        self.assertAlmostEqual(scheduled_learning_rate(cfg, 150000), 6e-5)
        self.assertAlmostEqual(scheduled_learning_rate(cfg, 300000), 2e-5)
        # Extending total_steps on resume must NOT cause LR to jump upward!
        extended = dict(cfg, total_steps=600000)
        self.assertAlmostEqual(scheduled_learning_rate(extended, 150000), 6e-5)
        self.assertAlmostEqual(scheduled_learning_rate(extended, 450000), 2e-5)

        bad_lr_end = dict(cfg, learning_rate_end=5e-4)
        with self.assertRaises(ValueError):
            validate_config(bad_lr_end)
        bad_lr_zero = dict(cfg, learning_rate_end=0.0)
        with self.assertRaises(ValueError):
            validate_config(bad_lr_zero)

        # Eval opponents parser
        self.assertEqual(parse_eval_opponents(None), ('random', 'fallback'))
        self.assertEqual(parse_eval_opponents('teacher'), ('teacher',))
        self.assertEqual(parse_eval_opponents('fallback,teacher'), ('fallback', 'teacher'))
        with self.assertRaises(ValueError):
            parse_eval_opponents('teacher,teacher')
        with self.assertRaises(ValueError):
            parse_eval_opponents('unknown')

    def test_self_play_collector_requires_teacher_when_configured(self):
        cfg = load_config()
        cfg['opponent_mix'] = parse_opponent_mix('self_play=0.5,teacher=0.5')
        with PokemonEnv(size=1, max_steps=100, max_turns=20) as env:
            enc = Encoder(env.catalog())
            model = PolicyNetwork(enc, cfg['hidden'], cfg['embedding'])
            pool = OpponentPool(enc, cfg)
            pool.set_anchor(model.state_dict(), label='start')
            with self.assertRaises(ValueError):
                SelfPlayCollector(env, enc, model, cfg, pool, teacher=None)

    def test_train_ppo_teacher_pool_lr_end_gamma_resume_and_teacher_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config()
            cfg.update(
                envs=1,
                max_steps=80,
                max_turns=12,
                rollout_steps=20,
                minibatch_size=8,
                epochs=1,
                total_steps=40,
                eval_every=0,
                checkpoint_every=1,
                self_play_snapshot_every=1,
            )
            cfg_file = tmp_path / 'tiny.json'
            cfg_file.write_text(json.dumps(cfg), encoding='utf8')
            run_dir = tmp_path / 'run'

            # 1) --check validates all new flags cleanly
            chk = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--check',
                    '--config', str(cfg_file),
                    '--opponent-mix', 'teacher=0.6,self_play=0.4',
                    '--lr', '0.0001', '--lr-end', '0.00002', '--gamma', '0.985',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            chk_data = json.loads(chk.stdout.strip().splitlines()[-1])
            self.assertAlmostEqual(chk_data['learningRate'], 0.0001)
            self.assertAlmostEqual(chk_data['learningRateEnd'], 0.00002)
            self.assertAlmostEqual(chk_data['gamma'], 0.985)
            self.assertAlmostEqual(chk_data['opponentMix']['teacher'], 0.6)

            # 2) Train first half (total_steps=40 -> 2 updates) with teacher opponent + LR decay + gamma=0.985
            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--config', str(cfg_file),
                    '--output', str(run_dir),
                    '--opponent-mix', 'teacher=0.6,self_play=0.4',
                    '--lr', '0.0001', '--lr-end', '0.00002', '--gamma', '0.985',
                    '--total-steps', '40',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf8'))
            expected_tfp = teacher_fingerprint()
            self.assertAlmostEqual(manifest['config']['gamma'], 0.985)
            self.assertAlmostEqual(manifest['config']['learning_rate_end'], 0.00002)
            self.assertEqual(manifest['config']['learning_rate_decay_steps'], 40)
            self.assertEqual(manifest['teacherFingerprint'], expected_tfp)
            ckpt_saved = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            self.assertEqual(ckpt_saved['progress']['teacherFingerprint'], expected_tfp)
            metrics_1 = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreaterEqual(len(metrics_1), 1)
            self.assertAlmostEqual(metrics_1[0]['learningRate'], 0.0001)

            # 3) --resume rejects overriding --lr-end or --gamma
            bad_resume = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--resume', str(run_dir / 'latest.pt'),
                    '--total-steps', '60', '--lr-end', '0.00001',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_resume.returncode, 0)

            # 4) Clean --resume extends total_steps beyond completed steps while keeping original decay horizon
            done_steps = metrics_1[-1]['progress']['steps']
            resume_target = done_steps + 40
            resumed = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--resume', str(run_dir / 'latest.pt'),
                    '--total-steps', str(resume_target),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(resumed.returncode, 0, f'Resume failed:\nstdout={resumed.stdout}\nstderr={resumed.stderr}')
            manifest_after = json.loads((run_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest_after['config']['learning_rate_decay_steps'], 40)
            metrics_all = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreater(len(metrics_all), len(metrics_1))
            # Original decay_steps=40 was already reached after run 1, so extended resume holds at lr_end (never jumps back up!)
            self.assertAlmostEqual(metrics_all[-1]['learningRate'], 0.00002)
            self.assertTrue(any('teacher' in (m.get('byOpponent') or {}) for m in metrics_all))

            # 4b) Tampering bound teacherFingerprint must fail closed on BOTH --check and --train --resume!
            tampered_ckpt = tmp_path / 'tampered.pt'
            bad_payload = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            bad_payload['progress']['teacherFingerprint'] = '0' * 64
            torch.save(bad_payload, tampered_ckpt)
            tampered_check = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--check',
                    '--resume', str(tampered_ckpt),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(tampered_check.returncode, 0)
            self.assertIn('Teacher fingerprint mismatch', tampered_check.stderr + tampered_check.stdout)
            tampered_resume = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--resume', str(tampered_ckpt),
                    '--output', str(run_dir),
                    '--total-steps', str(resume_target + 40),
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(tampered_resume.returncode, 0)
            self.assertIn('Teacher fingerprint mismatch', tampered_resume.stderr + tampered_resume.stdout)

            # 4c) Legacy checkpoint with learning_rate_end but missing learning_rate_decay_steps
            # must preserve its original total_steps as decay horizon when --total-steps is extended!
            legacy_decay_ckpt = tmp_path / 'legacy_decay.pt'
            legacy_payload = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            legacy_payload['config'].pop('learning_rate_decay_steps', None)
            legacy_payload['config']['total_steps'] = 300000
            torch.save(legacy_payload, legacy_decay_ckpt)
            legacy_check = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--check',
                    '--resume', str(legacy_decay_ckpt),
                    '--total-steps', '600000',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            legacy_data = json.loads(legacy_check.stdout.strip().splitlines()[-1])
            self.assertEqual(legacy_data['learningRateDecaySteps'], 300000)

            # 5) evaluate_ppo --opponents teacher works read-only, records teacherFingerprint, and rejects --opponent-checkpoint combo
            eval_out = tmp_path / 'eval-teacher.json'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(run_dir / 'latest.pt'),
                    '--opponents', 'teacher',
                    '--games-per-case', '1',
                    '--deterministic', '--no-trace', '--seed', '1234',
                    '--output', str(eval_out),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            eval_data = json.loads(eval_out.read_text(encoding='utf8'))
            self.assertEqual(list(eval_data['byOpponent'].keys()), ['teacher'])
            self.assertEqual(eval_data['byOpponent']['teacher']['games'], 8)
            self.assertEqual(eval_data['teacherFingerprint'], expected_tfp)

            bad_eval = subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(run_dir / 'latest.pt'),
                    '--opponent-checkpoint', str(run_dir / 'latest.pt'),
                    '--opponents', 'teacher',
                    '--games-per-case', '1', '--no-trace',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_eval.returncode, 0)


if __name__ == '__main__':
    unittest.main()

