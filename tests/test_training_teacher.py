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
from training.rl.bc import bc_lineup, collect_demos
from training.rl.checkpoint import save_checkpoint
from training.rl.config import load_config, validate_config
from training.rl.encoding import Encoder
from training.rl.network import PolicyNetwork
from training.rl.self_play import (
    OpponentPool,
    SelfPlayCollector,
    eval_lineup,
    mixed_lineup,
    parse_learner_decks,
    parse_opponent_mix,
    scheduled_opponent,
)
from training.rl.teacher import TeacherClient, teacher_fingerprint
from training.train_ppo import scheduled_learning_rate

ROOT = Path(__file__).resolve().parents[1]


class TrainingTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # CLI training needs a current-schema checkpoint. The deployed Stage1
        # model is evaluation-only and is covered by the legacy inference suite.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.init_path = Path(tmp.name) / 'v8-fixture.pt'
        with PokemonEnv() as env, torch.random.fork_rng(devices=[]):
            torch.manual_seed(2718)
            enc = Encoder(env.catalog())
            cfg = load_config()
            model = PolicyNetwork(enc, cfg['hidden'], cfg['embedding'])
            save_checkpoint(cls.init_path, model, torch.optim.Adam(model.parameters()),
                            enc, cfg, {'steps': 0, 'updates': 0})

    def test_teacher_client_and_bc_collection_preserve_fingerprints(self):
        cfg = load_config()
        cfg['max_steps'] = 400
        cfg['max_turns'] = 80
        with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            self.assertTrue(
                catalog['rulesFingerprint'].startswith('3148609a'),
                f"rulesFingerprint changed unexpectedly: {catalog['rulesFingerprint']}",
            )
            encoder = Encoder(catalog)
            self.assertTrue(
                encoder.metadata['layoutFingerprint'].startswith('9dffc9ba'),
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
        self.assertTrue(payload['rulesFingerprint'].startswith('3148609a'))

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

    def test_include_mirrors_lineups_cli_and_eval(self):
        # 1) mixed_lineup with include_mirrors=True produces balanced 16-case cycle (50% cross, 50% mirror)
        mix = parse_opponent_mix('self_play=0.5,teacher=0.5')
        specs = [mixed_lineup(i, 777, mix, include_mirrors=True) for i in range(32)]
        self.assertEqual(sum(s['isMirror'] for s in specs), 16)
        matchups = {}
        for s in specs:
            k = (s['decks'][s['learner']], s['decks'][1 - s['learner']])
            matchups[k] = matchups.get(k, 0) + 1
        self.assertEqual(len(matchups), 4)
        self.assertTrue(all(v == 8 for v in matchups.values()), f'Unbalanced matchups: {matchups}')

        # 2) bc_lineup with include_mirrors=True produces balanced 8-case cycle (50% cross, 50% mirror)
        bc_specs = [bc_lineup(i, 777, include_mirrors=True) for i in range(8)]
        self.assertEqual(sum(s['decks'][0] == s['decks'][1] for s in bc_specs), 4)

        # 3) train_ppo --check --include-mirrors requires --opponent-mix, and accepts with --opponent-mix
        bad_chk = subprocess.run(
            [sys.executable, '-m', 'training.train_ppo', '--check', '--include-mirrors'],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(bad_chk.returncode, 0)
        good_chk = subprocess.run(
            [
                sys.executable, '-m', 'training.train_ppo', '--check',
                '--init-weights', str(self.init_path),
                '--opponent-mix', 'self_play=0.45,teacher=0.30,fallback=0.15,random=0.10',
                '--lr', '0.00006', '--lr-end', '0.000015', '--include-mirrors',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        payload = json.loads(good_chk.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['includeMirrors'])
        self.assertTrue(payload['initWeightsValidated'])
        self.assertTrue(payload['rulesFingerprint'].startswith('3148609a'))
        self.assertTrue(payload['layoutFingerprint'].startswith('9dffc9ba'))

        # 4) evaluate_ppo --opponents fallback --include-mirrors runs 16 games across all 4 matchups
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'mirror-eval.json'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(self.init_path),
                    '--opponents', 'fallback',
                    '--include-mirrors',
                    '--games-per-case', '1', '--deterministic', '--no-trace', '--seed', '2026',
                    '--output', str(out_path),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            data = json.loads(out_path.read_text(encoding='utf8'))
            self.assertTrue(data['includeMirrors'])
            self.assertEqual(data['byOpponent']['fallback']['games'], 16)
            self.assertEqual(len(data['byMatchup']), 4)
            self.assertTrue(all(v['games'] == 4 for v in data['byMatchup'].values()))

    def test_configurable_mirror_ratio_schedule_and_validation(self):
        # 1) mixed_lineup with mirror_ratio=0.2 produces exact 80/20 cross/mirror AND exact opponent mix in BOTH buckets
        mix = parse_opponent_mix('self_play=0.45,teacher=0.30,fallback=0.15,random=0.10')
        # 100 blocks x 8 cases = 800 episodes -> 80 cross blocks (640 eps) + 20 mirror blocks (160 eps)
        specs = [mixed_lineup(i, 999, mix, mirror_ratio=0.2) for i in range(800)]
        cross = [s for s in specs if not s['isMirror']]
        mirrors = [s for s in specs if s['isMirror']]
        self.assertEqual(len(cross), 640)
        self.assertEqual(len(mirrors), 160)
        for bucket in (cross, mirrors):
            opp_counts = {}
            for s in bucket:
                opp_counts[s['opponent']] = opp_counts.get(s['opponent'], 0) + 1
            n = len(bucket)
            self.assertAlmostEqual(opp_counts['self_play'] / n, 0.45, places=6)
            self.assertAlmostEqual(opp_counts['teacher'] / n, 0.30, places=6)
            self.assertAlmostEqual(opp_counts['fallback'] / n, 0.15, places=6)
            self.assertAlmostEqual(opp_counts['random'] / n, 0.10, places=6)

        # 2) Backward compatibility: include_mirrors=True without mirror_ratio == mirror_ratio=0.5 bit-for-bit
        for i in range(64):
            self.assertEqual(
                mixed_lineup(i, 777, mix, include_mirrors=True),
                mixed_lineup(i, 777, mix, mirror_ratio=0.5),
            )

        # 3) bc_lineup with mirror_ratio=0.2 produces exact 80/20 cross/mirror across 20 games (5 blocks x 4)
        bc_specs = [bc_lineup(i, 777, mirror_ratio=0.2) for i in range(20)]
        self.assertEqual(sum(s['isMirror'] for s in bc_specs), 4)
        self.assertEqual(sum(s['decks'][0] == s['decks'][1] for s in bc_specs), 4)

        # 4) CLI --check validates --mirror-ratio 0.2 and rejects contradictory --include-mirrors --mirror-ratio 0
        bc_chk = subprocess.run(
            [sys.executable, '-m', 'training.bc_ppo', '--check', '--source', 'teacher', '--mirror-ratio', '0.2'],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        bc_payload = json.loads(bc_chk.stdout.strip().splitlines()[-1])
        self.assertTrue(bc_payload['includeMirrors'])
        self.assertAlmostEqual(bc_payload['mirrorRatio'], 0.2)

        ppo_chk = subprocess.run(
            [
                sys.executable, '-m', 'training.train_ppo', '--check',
                '--init-weights', str(self.init_path),
                '--opponent-mix', 'self_play=0.45,teacher=0.30,fallback=0.15,random=0.10',
                '--mirror-ratio', '0.2',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        ppo_payload = json.loads(ppo_chk.stdout.strip().splitlines()[-1])
        self.assertTrue(ppo_payload['includeMirrors'])
        self.assertAlmostEqual(ppo_payload['mirrorRatio'], 0.2)

        for mod in ('training.bc_ppo', 'training.train_ppo'):
            bad = subprocess.run(
                [sys.executable, '-m', mod, '--check', '--include-mirrors', '--mirror-ratio', '0'],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

        cfg = load_config()
        cfg['mirror_ratio'] = 1.5
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg['mirror_ratio'] = 0.2
        cfg['include_mirrors'] = False
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_multi_deck_four_decks_lineup_bc_ppo_and_eval(self):
        decks4 = ('preset-festival', 'preset-gholdengo', 'preset-fire', 'preset-joltik')
        decks4_arg = ','.join(decks4)

        # 1) 4-deck BC lineup over 360 games with mirror_ratio=0.2: exact 288 cross + 72 mirror, perfectly balanced
        bc_specs = [bc_lineup(i, 20261216, mirror_ratio=0.2, decks=decks4) for i in range(360)]
        self.assertEqual(sum(not s['isMirror'] for s in bc_specs), 288)
        self.assertEqual(sum(s['isMirror'] for s in bc_specs), 72)
        pair_turn = {}
        for s in bc_specs:
            k = (s['decks'][0], s['decks'][1], s['first'])
            pair_turn[k] = pair_turn.get(k, 0) + 1
        for d0 in decks4:
            for d1 in decks4:
                expected = 9 if d0 == d1 else 12
                for first in (0, 1):
                    self.assertEqual(pair_turn.get((d0, d1, first), 0), expected, f'Imbalanced {(d0, d1, first)}')

        # 2) 4-deck PPO mixed_lineup over 4800 episodes (300 blocks x 16): exact 80/20 + exact opponent mix in both buckets
        mix = parse_opponent_mix('self_play=0.45,teacher=0.30,fallback=0.15,random=0.10')
        ppo_specs = [mixed_lineup(i, 123, mix, mirror_ratio=0.2, decks=decks4) for i in range(4800)]
        cross = [s for s in ppo_specs if not s['isMirror']]
        mirrors = [s for s in ppo_specs if s['isMirror']]
        self.assertEqual(len(cross), 3840)
        self.assertEqual(len(mirrors), 960)
        for bucket in (cross, mirrors):
            opp_counts = {}
            for s in bucket:
                opp_counts[s['opponent']] = opp_counts.get(s['opponent'], 0) + 1
            n = len(bucket)
            self.assertAlmostEqual(opp_counts['self_play'] / n, 0.45, places=6)
            self.assertAlmostEqual(opp_counts['teacher'] / n, 0.30, places=6)
            self.assertAlmostEqual(opp_counts['fallback'] / n, 0.15, places=6)
            self.assertAlmostEqual(opp_counts['random'] / n, 0.10, places=6)

        # 3) CLI --check for bc_ppo & train_ppo with 4 decks preserves exact rules/layout fingerprints
        bc_chk = subprocess.run(
            [
                sys.executable, '-m', 'training.bc_ppo', '--check',
                '--source', 'teacher', '--decks', decks4_arg, '--mirror-ratio', '0.2',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        bc_payload = json.loads(bc_chk.stdout.strip().splitlines()[-1])
        self.assertEqual(bc_payload['decks'], list(decks4))
        self.assertAlmostEqual(bc_payload['mirrorRatio'], 0.2)
        self.assertTrue(bc_payload['rulesFingerprint'].startswith('3148609a'))
        self.assertTrue(bc_payload['layoutFingerprint'].startswith('9dffc9ba'))

        bad_deck = subprocess.run(
            [sys.executable, '-m', 'training.bc_ppo', '--check', '--decks', 'preset-festival,no-such-deck'],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(bad_deck.returncode, 0)

        ppo_chk = subprocess.run(
            [
                sys.executable, '-m', 'training.train_ppo', '--check',
                '--init-weights', str(self.init_path),
                '--decks', decks4_arg,
                '--opponent-mix', 'self_play=0.45,teacher=0.30,fallback=0.15,random=0.10',
                '--mirror-ratio', '0.2', '--eval-games-per-case', '1',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        ppo_payload = json.loads(ppo_chk.stdout.strip().splitlines()[-1])
        self.assertEqual(ppo_payload['decks'], list(decks4))
        self.assertTrue(ppo_payload['initWeightsValidated'])
        self.assertTrue(ppo_payload['rulesFingerprint'].startswith('3148609a'))
        self.assertTrue(ppo_payload['layoutFingerprint'].startswith('9dffc9ba'))

        bad_ppo_no_mix = subprocess.run(
            [sys.executable, '-m', 'training.train_ppo', '--check', '--decks', decks4_arg],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(bad_ppo_no_mix.returncode, 0)

        # 4) Real 4-deck teacher BC demo collection smoke test (covers Charizard + Joltik through PolicySession)
        cfg = load_config()
        cfg['max_steps'] = 500
        cfg['max_turns'] = 80
        with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            enc = Encoder(env.catalog())
            with TeacherClient() as teacher:
                episodes = collect_demos(
                    env, enc, cfg, games=4, seed=9901, num_envs=1, source='teacher',
                    teacher=teacher, decks=decks4,
                )
        self.assertEqual(len(episodes), 4)
        seen_decks = {d for ep in episodes for d in ep['decks']}
        self.assertIn('preset-fire', seen_decks)
        self.assertIn('preset-joltik', seen_decks)
        for ep in episodes:
            self.assertGreater(ep['sampleCount'], 10)

    def test_learner_decks_specialization_schedule_anchor_routing_cli_and_eval(self):
        decks4 = ('preset-festival', 'preset-gholdengo', 'preset-fire', 'preset-joltik')
        decks4_arg = ','.join(decks4)
        ld = ('preset-gholdengo',)

        # 1) parse_learner_decks & validate_config validation
        self.assertEqual(parse_learner_decks(None, decks4), decks4)
        self.assertEqual(parse_learner_decks('preset-gholdengo', decks4), ld)
        with self.assertRaises(ValueError):
            parse_learner_decks('', decks4)
        with self.assertRaises(ValueError):
            parse_learner_decks('preset-gholdengo,preset-gholdengo', decks4)
        with self.assertRaises(ValueError):
            parse_learner_decks('preset-dragapult', decks4)

        cfg_val = load_config()
        cfg_val['decks'] = list(decks4)
        cfg_val['multi_deck'] = True
        cfg_val['learner_decks'] = ['preset-gholdengo']
        validate_config(cfg_val)
        cfg_bad = dict(cfg_val, learner_decks=['preset-dragapult'])
        with self.assertRaises(ValueError):
            validate_config(cfg_bad)

        # 2) mixed_lineup with learner_decks=('preset-gholdengo',) & mirror_ratio=0.2 over 1200 episodes (300 blocks x 4):
        #    - 100% learnerDeck == preset-gholdengo
        #    - exact 80% cross (960 eps: 320 each vs festival/fire/joltik -> 80 blocks each) + 20% mirror (240 eps -> 60 blocks)
        #    - exact 45/30/15/10 opponent mix for EVERY opponent deck and every (seat, first) combination!
        mix = parse_opponent_mix('self_play=0.45,teacher=0.30,fallback=0.15,random=0.10')
        specs = [mixed_lineup(i, 42, mix, mirror_ratio=0.2, decks=decks4, learner_decks=ld) for i in range(1200)]
        self.assertTrue(all(s['decks'][s['learner']] == 'preset-gholdengo' for s in specs))
        by_opp_deck = {}
        for s in specs:
            od = s['decks'][1 - s['learner']]
            by_opp_deck.setdefault(od, []).append(s)
        self.assertEqual(set(by_opp_deck.keys()), set(decks4))
        self.assertEqual(len(by_opp_deck['preset-gholdengo']), 240)
        for cross_d in ('preset-festival', 'preset-fire', 'preset-joltik'):
            self.assertEqual(len(by_opp_deck[cross_d]), 320)
        for od, rows in by_opp_deck.items():
            self.assertTrue(all(r['isMirror'] == (od == 'preset-gholdengo') for r in rows))
            n = len(rows)
            for kind, expected in [('self_play', 0.45), ('teacher', 0.30), ('fallback', 0.15), ('random', 0.10)]:
                actual = sum(1 for r in rows if r['opponent'] == kind) / n
                self.assertAlmostEqual(actual, expected, places=6, msg=f'{od} {kind}: {actual}')
            for seat in (0, 1):
                for first in (0, 1):
                    sub = [r for r in rows if r['learner'] == seat and r['first'] == first]
                    self.assertEqual(len(sub), n // 4)

        # 3) eval_lineup with learner_decks=('preset-gholdengo',) covers 12 cross cases or 16 with mirrors
        cross_eval = [eval_lineup(i, 20261231, opponent='bc', include_mirrors=False, decks=decks4, learner_decks=ld) for i in range(12)]
        self.assertTrue(all(s['decks'][s['learner']] == 'preset-gholdengo' for s in cross_eval))
        self.assertEqual({s['decks'][1 - s['learner']] for s in cross_eval}, {'preset-festival', 'preset-fire', 'preset-joltik'})
        full_eval = [eval_lineup(i, 20261231, opponent='bc', include_mirrors=True, decks=decks4, learner_decks=ld) for i in range(16)]
        self.assertTrue(all(s['decks'][s['learner']] == 'preset-gholdengo' for s in full_eval))
        self.assertEqual({s['decks'][1 - s['learner']] for s in full_eval}, set(decks4))

        # 4) SelfPlayCollector routes non-learner cross-deck self_play strictly to anchor,
        #    while allowing mirror self_play to sample newer learner snapshots.
        cfg_sp = load_config()
        cfg_sp.update(
            envs=1, max_steps=16, max_turns=6, rollout_steps=16,
            decks=list(decks4), multi_deck=True, learner_decks=['preset-gholdengo'],
            opponent_mix={'self_play': 1.0, 'teacher': 0.0, 'fallback': 0.0, 'random': 0.0},
            mirror_ratio=0.2, include_mirrors=True, self_play_latest_prob=1.0,
        )
        validate_config(cfg_sp)
        with PokemonEnv(size=1, max_steps=16, max_turns=6) as env:
            enc = Encoder(env.catalog())
            model = PolicyNetwork(enc, cfg_sp['hidden'], cfg_sp['embedding'])
            pool = OpponentPool(enc, cfg_sp, max_size=4, latest_prob=1.0)
            pool.set_anchor(model.state_dict(), label='init')
            pool.add_snapshot(model.state_dict(), label='u10')
            collector = SelfPlayCollector(env, enc, model, cfg_sp, pool, episode_index=0)
            seen_cross_labels = set()
            seen_mirror_labels = set()
            for _ in range(20):
                slot = collector.new_slot(0)
                spec = slot['spec']
                self.assertEqual(spec['decks'][spec['learner']], 'preset-gholdengo')
                if spec['isMirror']:
                    seen_mirror_labels.add(slot['opponent_label'])
                else:
                    seen_cross_labels.add(slot['opponent_label'])
            self.assertEqual(seen_cross_labels, {'self_play:init'})
            self.assertEqual(seen_mirror_labels, {'self_play:u10'})

        # 5) End-to-end CLI --check, tiny --train + periodic eval + --resume + evaluate_ppo (read-only)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config()
            cfg.update(
                envs=1, max_steps=24, max_turns=6, rollout_steps=8, minibatch_size=4,
                epochs=1, total_steps=16, eval_every=1, eval_games_per_case=1, eval_trace=False,
                checkpoint_every=1, self_play_snapshot_every=1,
            )
            cfg_file = tmp_path / 'tiny_gh.json'
            cfg_file.write_text(json.dumps(cfg), encoding='utf8')
            run_dir = tmp_path / 'gh_run'

            # --check rejects --learner-decks without --opponent-mix
            bad_no_mix = subprocess.run(
                [sys.executable, '-m', 'training.train_ppo', '--check', '--learner-decks', 'preset-gholdengo'],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_no_mix.returncode, 0)

            # --check succeeds with 4 decks + --learner-decks preset-gholdengo + --mirror-ratio 0.2
            chk = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--check',
                    '--config', str(cfg_file),
                    '--init-weights', str(self.init_path),
                    '--decks', decks4_arg,
                    '--learner-decks', 'preset-gholdengo',
                    '--opponent-mix', 'self_play=0.45,teacher=0.30,fallback=0.15,random=0.10',
                    '--mirror-ratio', '0.2',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            chk_data = json.loads(chk.stdout.strip().splitlines()[-1])
            self.assertEqual(chk_data['decks'], list(decks4))
            self.assertEqual(chk_data['learnerDecks'], ['preset-gholdengo'])
            self.assertTrue(chk_data['rulesFingerprint'].startswith('3148609a'))
            self.assertTrue(chk_data['layoutFingerprint'].startswith('9dffc9ba'))

            # Tiny --train (1 update = 8 steps, triggers periodic eval + vs-anchor)
            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--config', str(cfg_file),
                    '--init-weights', str(self.init_path),
                    '--output', str(run_dir),
                    '--decks', decks4_arg,
                    '--learner-decks', 'preset-gholdengo',
                    '--opponent-mix', 'self_play=0.45,teacher=0.30,fallback=0.15,random=0.10',
                    '--mirror-ratio', '0.2',
                    '--total-steps', '8',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            eps = [json.loads(line) for line in (run_dir / 'episodes.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreater(len(eps), 0)
            self.assertTrue(all(e['learnerDeck'] == 'preset-gholdengo' for e in eps))

            # Verify periodic evaluation + vs-anchor evaluated ONLY preset-gholdengo against all 4 opponent decks (16 games)
            eval_det_files = list((run_dir / 'evaluations').glob('*-deterministic.json'))
            self.assertEqual(len(eval_det_files), 1)
            eval_det = json.loads(eval_det_files[0].read_text(encoding='utf8'))
            self.assertEqual(eval_det['learnerDecks'], ['preset-gholdengo'])
            self.assertEqual(list(eval_det['byDeck'].keys()), ['preset-gholdengo'])
            self.assertEqual(eval_det['byOpponent']['fallback']['games'], 16)
            self.assertEqual(len(eval_det['byMatchup']), 4)

            vs_anchor_files = list((run_dir / 'evaluations').glob('*-vs-anchor.json'))
            self.assertEqual(len(vs_anchor_files), 1)
            vs_anchor = json.loads(vs_anchor_files[0].read_text(encoding='utf8'))
            self.assertEqual(vs_anchor['learnerDecks'], ['preset-gholdengo'])
            self.assertEqual(vs_anchor['summary']['games'], 16)
            self.assertEqual(len(vs_anchor['byMatchup']), 4)

            # --resume rejects overriding --learner-decks
            bad_res = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--resume', str(run_dir / 'latest.pt'),
                    '--learner-decks', 'preset-festival',
                    '--total-steps', '24',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_res.returncode, 0)

            # Clean --resume preserves learner_decks=['preset-gholdengo']
            ckpt_steps = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)['progress']['steps']
            res_chk = subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--check',
                    '--resume', str(run_dir / 'latest.pt'),
                    '--total-steps', str(ckpt_steps + 8),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            res_chk_data = json.loads(res_chk.stdout.strip().splitlines()[-1])
            self.assertEqual(res_chk_data['learnerDecks'], ['preset-gholdengo'])

            # Standalone evaluate_ppo defaults to checkpoint learner_decks (both 4-deck and 2-deck vs v6)
            ev4_out = tmp_path / 'ev4.json'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(run_dir / 'latest.pt'),
                    '--opponents', 'fallback', '--include-mirrors',
                    '--games-per-case', '1', '--deterministic', '--no-trace', '--seed', '2026',
                    '--output', str(ev4_out),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ev4 = json.loads(ev4_out.read_text(encoding='utf8'))
            self.assertEqual(ev4['learnerDecks'], ['preset-gholdengo'])
            self.assertEqual(ev4['byOpponent']['fallback']['games'], 16)

            # Explicit --learner-decks on a general checkpoint (v6) evaluates only that learner deck
            ev_override_out = tmp_path / 'ev-override.json'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(self.init_path),
                    '--decks', 'preset-festival,preset-gholdengo',
                    '--learner-decks', 'preset-gholdengo',
                    '--opponents', 'fallback', '--include-mirrors',
                    '--games-per-case', '1', '--deterministic', '--no-trace', '--seed', '2026',
                    '--output', str(ev_override_out),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ev_override = json.loads(ev_override_out.read_text(encoding='utf8'))
            self.assertEqual(ev_override['learnerDecks'], ['preset-gholdengo'])
            self.assertEqual(ev_override['byOpponent']['fallback']['games'], 8)

            ev2_out = tmp_path / 'ev2-vs-v6.json'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_ppo',
                    '--checkpoint', str(run_dir / 'latest.pt'),
                    '--opponent-checkpoint', str(self.init_path),
                    '--decks', 'preset-festival,preset-gholdengo', '--include-mirrors',
                    '--games-per-case', '1', '--deterministic', '--no-trace', '--seed', '2026',
                    '--output', str(ev2_out),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ev2 = json.loads(ev2_out.read_text(encoding='utf8'))
            self.assertEqual(ev2['learnerDecks'], ['preset-gholdengo'])
            self.assertEqual(ev2['summary']['games'], 8)
            self.assertEqual(set(ev2['byMatchup'].keys()), {'preset-gholdengo_vs_preset-festival', 'preset-gholdengo_vs_preset-gholdengo'})


if __name__ == '__main__':
    unittest.main()

