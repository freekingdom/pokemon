"""Tests for Stage 7 frozen-backbone + partial/full unfreeze Teacher BC warmup, eval, pack, and resume."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import torch

from training.pokemon_env import PokemonEnv
from training.rl import stage7
from training.rl.architectures import build_policy_network
from training.rl.checkpoint import load_checkpoint
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.network import collate
from training.replay_failures import select_failure_episodes
from training.stage7_bc_warmup import (
    DEFAULT_NUDGE_FOCUS_DECKS,
    KL_ONLY_PREFIX,
    _train_phase,
    compute_new_parameter_masks,
    parse_focus_decks,
    stage7_bc_lineup,
)
from training.rl.bc import BCSample
from training.stage7_migrate import STAGE6

ROOT = Path(__file__).resolve().parents[1]
INIT_WEIGHTS = ROOT / 'models/stage7-u1361.pt'


class Stage7BCWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with PokemonEnv() as env:
            cls.catalog = env.catalog()
        cls.old_enc = Encoder(json.loads(STAGE6.read_text(encoding='utf8')))
        cls.new_enc = Encoder(cls.catalog)
        cls.cfg = load_config(ROOT / 'training/configs/stage7.json')
        stage7.bind_plan(cls.cfg, cls.catalog)
        cls.curriculum = stage7.Curriculum(cls.cfg, cls.catalog)

    def test_masks_and_exact_first_second_seat_balance(self):
        masks = compute_new_parameter_masks(self.old_enc, self.new_enc)
        self.assertEqual(len(masks['old_rows']), 184)  # padding 0 + 183 Stage-6 cards
        self.assertEqual(len(masks['new_rows']), 56)
        self.assertEqual(len(set(masks['old_rows']) & set(masks['new_rows'])), 0)
        self.assertEqual(len(masks['old_rows']) + len(masks['new_rows']), len(self.new_enc.keys))
        self.assertGreater(len(masks['new_cols']), 0)
        self.assertEqual(len(set(masks['old_cols']) & set(masks['new_cols'])), 0)
        self.assertEqual(len(masks['old_cols']) + len(masks['new_cols']), self.new_enc.static.shape[1])

        # Exact 50/50 first/second AND 50/50 seat 0/seat 1 for every custom deck at 320 and 640 games (#2)
        for total_games, expected_half in ((320, 12), (640, 24)):
            counts = {cid: {'first': 0, 'second': 0, 'seat0': 0, 'seat1': 0} for cid in self.curriculum.custom}
            for i in range(total_games):
                spec, _ = stage7_bc_lineup(i, 72042, self.curriculum)
                if spec['bucket'] == 'custom':
                    d = spec['primaryDeck']
                    ps = spec['primarySeat']
                    counts[d]['seat0' if ps == 0 else 'seat1'] += 1
                    counts[d]['first' if spec['first'] == ps else 'second'] += 1
            for cid, c in counts.items():
                self.assertEqual(c['first'], expected_half, f'{cid} @ {total_games}: {c}')
                self.assertEqual(c['second'], expected_half, f'{cid} @ {total_games}: {c}')
                self.assertEqual(c['seat0'], expected_half, f'{cid} @ {total_games}: {c}')
                self.assertEqual(c['seat1'], expected_half, f'{cid} @ {total_games}: {c}')

        # Verify targeted nudge focus_decks balance at 400 games (focus_ratio=0.70 -> 280 focus = 40 per 7 decks -> 20/20 exact!)
        focus = parse_focus_decks(','.join(DEFAULT_NUDGE_FOCUS_DECKS), self.curriculum)
        self.assertEqual(len(focus), 7)
        f_first, f_second, f_s0, f_s1 = Counter(), Counter(), Counter(), Counter()
        buckets = Counter()
        for idx in range(400):
            spec, _ = stage7_bc_lineup(idx, 72042, self.curriculum, focus_decks=focus, focus_ratio=0.70, mirror_ratio=0.15)
            buckets[spec['bucket']] += 1
            if spec['bucket'] == 'focus':
                dk = spec['primaryDeck']
                if spec['first'] == spec['primarySeat']:
                    f_first[dk] += 1
                else:
                    f_second[dk] += 1
                if spec['primarySeat'] == 0:
                    f_s0[dk] += 1
                else:
                    f_s1[dk] += 1
        self.assertEqual(buckets['focus'], 280)
        self.assertEqual(buckets['replay'], 120)
        for dk in focus:
            self.assertEqual(f_first[dk], 20, f'focus {dk} first imbalance: {f_first[dk]}')
            self.assertEqual(f_second[dk], 20, f'focus {dk} second imbalance: {f_second[dk]}')
            self.assertEqual(f_s0[dk], 20, f'focus {dk} seat0 imbalance: {f_s0[dk]}')
            self.assertEqual(f_s1[dk], 20, f'focus {dk} seat1 imbalance: {f_s1[dk]}')

        # Strict reproducibility
        self.assertEqual(stage7_bc_lineup(17, 72042, self.curriculum)[0], stage7_bc_lineup(17, 72042, self.curriculum)[0])

    def test_end_to_end_warmup_invariance_partial_unfreeze_resume_eval_and_pack(self):
        if not INIT_WEIGHTS.exists():
            self.skipTest('models/stage7-u1361.pt missing')

        # 1) --check validates conservative defaults (#6) without creating optimizer or training
        chk = subprocess.run(
            [
                sys.executable, '-m', 'training.stage7_bc_warmup', '--check',
                '--init-weights', str(INIT_WEIGHTS),
                '--device', 'cpu', '--envs', '1', '--threads', '1',
            ],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        chk_data = json.loads(chk.stdout.strip().splitlines()[-1])
        self.assertEqual(chk_data['mode'], 'stage7_bc_warmup_check')
        self.assertFalse(chk_data['trainingStarted'])
        self.assertEqual(chk_data['oldCardRows'], 184)
        self.assertEqual(chk_data['newCardRows'], 56)
        self.assertEqual(chk_data['plannedGames'], 640)
        self.assertEqual(chk_data['freezeEpochs'], 4)
        self.assertAlmostEqual(chk_data['freezeLr'], 1e-3)
        self.assertEqual(chk_data['unfreezeEpochs'], 1)
        self.assertEqual(chk_data['unfreezeScope'], 'partial')
        self.assertAlmostEqual(chk_data['anchorKlCoef'], 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            warmup_dir = tmp_path / 'warmup'
            ppo_dir = tmp_path / 'ppo-run'

            # 2) Run Phase 1 (2 epochs frozen) + Phase 2 (1 epoch partial unfreeze with KL anchor)
            train_proc = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--init-weights', str(INIT_WEIGHTS),
                    '--output', str(warmup_dir),
                    '--games', '2', '--val-fraction', '0.25',
                    '--freeze-epochs', '2', '--freeze-lr', '0.002', '--freeze-lr-end', '0.0005',
                    '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--unfreeze-lr', '0.00002', '--unfreeze-lr-end', '0.000005',
                    '--anchor-kl-coef', '0.25',
                    '--batch-size', '32', '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            done_payload = json.loads(train_proc.stdout.strip().splitlines()[-1])
            self.assertEqual(done_payload['mode'], 'stage7_bc_done')
            inv = done_payload['phase1Invariance']
            self.assertEqual(inv['maxBackboneDrift'], 0.0)
            self.assertEqual(inv['maxOldEmbeddingDrift'], 0.0)
            self.assertEqual(inv['maxOldRuleColDrift'], 0.0)
            self.assertGreater(inv['newEmbeddingNorm'], 0.0)
            self.assertTrue((warmup_dir / 'dataset.pt').exists())
            self.assertTrue((warmup_dir / 'resume_state.pt').exists())

            # 3) Verify Phase-1 bit-for-bit invariance on old-deck probes, AND Phase-2 partial unfreeze keeps state encoder & critic frozen!
            orig_ckpt = load_checkpoint(INIT_WEIGHTS, self.new_enc, evaluation_only=True)
            p1_ckpt = load_checkpoint(warmup_dir / 'phase1-frozen-best.pt', self.new_enc, evaluation_only=True)
            p2_ckpt = load_checkpoint(warmup_dir / 'best.pt', self.new_enc, evaluation_only=True)
            orig_net = build_policy_network(self.new_enc, orig_ckpt['config']).eval()
            p1_net = build_policy_network(self.new_enc, p1_ckpt['config']).eval()
            orig_net.load_state_dict(orig_ckpt['model'], strict=True)
            p1_net.load_state_dict(p1_ckpt['model'], strict=True)

            probes = []
            with PokemonEnv(size=1, max_steps=100, max_turns=20) as env:
                for i, pair in enumerate([('preset-festival', 'preset-gholdengo'), ('preset-fire', 'preset-dragapult')]):
                    pkt = env.reset(seed=79901 + i, decks=list(pair), first=i % 2)
                    for _ in range(6):
                        if not pkt['decision']:
                            break
                        probes.append(self.new_enc.encode(pkt, ChoiceController(pkt, allow_concede=False)))
                        pkt = env.step(env.baseline('fallback'))
            with torch.no_grad():
                batch = collate(probes)
                (d0, v0), (d1, v1) = orig_net(batch), p1_net(batch)
            self.assertEqual((d0.probs - d1.probs).abs().max().item(), 0.0)
            self.assertEqual((v0 - v1).abs().max().item(), 0.0)

            # In partial unfreeze, critic and entity_blocks must stay bit-for-bit equal to Stage 6 anchor!
            for k in ('critic.weight', 'critic.bias', 'entity_blocks.0.attn.q_proj.weight'):
                self.assertEqual((p2_ckpt['model'][k] - orig_ckpt['model'][k]).abs().max().item(), 0.0, f'{k} drifted under partial unfreeze')

            # 4) Verify BC --resume (#5): rewind resume_state to Phase 1 epoch 1, remove best.pt, resume without re-collecting!
            rstate = torch.load(warmup_dir / 'resume_state.pt', map_location='cpu', weights_only=False)
            rstate['phase'] = 'phase1_frozen_new_cards'
            rstate['completedEpoch'] = 1
            rstate['phase1Done'] = False
            rstate['phase1BestState'] = None
            rstate['bestMetric'] = float('inf')
            rstate['bestState'] = p1_ckpt['model']
            rstate['optimizer'] = None
            rstate['model'] = p1_ckpt['model']
            torch.save(rstate, warmup_dir / 'resume_state.pt')
            (warmup_dir / 'best.pt').unlink()
            res_bc = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--resume', str(warmup_dir),
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            res_lines = [json.loads(line) for line in res_bc.stdout.strip().splitlines() if line.strip().startswith('{')]
            self.assertEqual(res_lines[0]['mode'], 'stage7_bc_resuming')
            self.assertEqual(res_lines[-1]['mode'], 'stage7_bc_done')
            self.assertTrue((warmup_dir / 'best.pt').exists())

            # 5) Verify evaluate_stage7 natively evaluates BC warmup best.pt (#3)!
            bc_eval_dir = tmp_path / 'bc-eval'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_stage7',
                    '--checkpoint', str(warmup_dir / 'best.pt'),
                    '--output', str(bc_eval_dir),
                    '--learners', 'preset-joltik',
                    '--opponents', 'u1300', 'init',
                    '--envs', '1', '--threads', '1', '--device', 'cpu',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertTrue((bc_eval_dir / '000000000-vs-u1300.json').exists())
            self.assertTrue((bc_eval_dir / '000000000-vs-init.json').exists())

            # 6) Verify guarded Stage 7 PPO handoff + stage7.sh pack includes self_play_pool/anchor.pt (#4)
            #    and downloaded report can be independently re-evaluated!
            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--config', str(ROOT / 'training/configs/stage7.json'),
                    '--init-weights', str(warmup_dir / 'best.pt'),
                    '--output', str(ppo_dir),
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                    '--lr', '0.000015', '--lr-end', '0.000005',
                    '--rollout-steps', '32', '--minibatch-size', '16',
                    '--eval-every', '0', '--total-steps', '32',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            pack_proc = subprocess.run(
                ['bash', str(ROOT / 'stage7.sh'), 'pack'],
                cwd=str(ROOT),
                env={**dict(subprocess.os.environ), 'RUN_DIR': str(ppo_dir)},
                capture_output=True, text=True, check=True,
            )
            archive = Path(pack_proc.stdout.strip().splitlines()[-1])
            self.assertTrue(archive.exists())
            extracted = tmp_path / 'extracted-report'
            extracted.mkdir()
            with tarfile.open(archive, 'r:gz') as tf:
                names = tf.getnames()
                self.assertIn('self_play_pool/anchor.pt', names, f'pack missing anchor.pt: {names}')
                tf.extractall(extracted, filter='data')
            # Re-evaluate extracted latest.pt (whose anchor is warmup best.pt, NOT models/stage7-u1361.pt!)
            packed_eval_dir = tmp_path / 'packed-eval'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_stage7',
                    '--checkpoint', str(extracted / 'latest.pt'),
                    '--output', str(packed_eval_dir),
                    '--learners', 'preset-joltik',
                    '--opponents', 'init',
                    '--envs', '1', '--threads', '1', '--device', 'cpu',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            init_reports = list(packed_eval_dir.glob('*-vs-init.json'))
            self.assertEqual(len(init_reports), 1, f'expected 1 vs-init report, got: {list(packed_eval_dir.iterdir())}')
            report_data = json.loads(init_reports[0].read_text(encoding='utf8'))
            self.assertEqual(report_data['opponent'], 'init')

            # 7) Verify Stage 7.2 targeted BC nudge (--focus-decks + --replay-kl-only) starting from a full PPO checkpoint,
            #    plus stage7-phase2.json PPO handoff & BC nudge evaluation!
            nudge_dir = tmp_path / 'nudge'
            phase2_ppo_dir = tmp_path / 'phase2-ppo'
            phase2_cfg = ROOT / 'training/configs/stage7-phase2.json'
            nudge_check = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--check',
                    '--config', str(phase2_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--focus-decks', 'preset-joltik,s7-generator,s7-alakazam',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            nchk = json.loads(nudge_check.stdout.strip().splitlines()[-1])
            self.assertEqual(nchk['focusDecks'], ['preset-joltik', 's7-generator', 's7-alakazam'])
            self.assertTrue(nchk['replayKlOnly'])
            self.assertEqual(nchk['replayKlCoef'], 1.0)

            nudge_train = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--config', str(phase2_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--output', str(nudge_dir),
                    '--games', '6', '--val-fraction', '0.2',
                    '--focus-decks', 'preset-joltik,s7-generator,s7-alakazam',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--unfreeze-lr', '0.00003', '--unfreeze-lr-end', '0.00001',
                    '--anchor-kl-coef', '0.25', '--batch-size', '32',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ndone = json.loads(nudge_train.stdout.strip().splitlines()[-1])
            self.assertEqual(ndone['mode'], 'stage7_bc_done')
            self.assertIsNone(ndone['phase1Checkpoint'])
            nudge_rows = [json.loads(l) for l in (nudge_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            self.assertEqual(len(nudge_rows), 1)
            self.assertGreater(nudge_rows[0]['train']['focus_samples'], 0)
            self.assertGreater(nudge_rows[0]['train']['replay_samples'], 0)
            self.assertIsNotNone(nudge_rows[0]['train']['replay_kl'])

            # Partial unfreeze during targeted nudge keeps PPO critic & entity_blocks & old card rows bit-for-bit identical!
            ppo_base = load_checkpoint(ppo_dir / 'latest.pt', self.new_enc, evaluation_only=True)
            nudge_best = load_checkpoint(nudge_dir / 'best.pt', self.new_enc, evaluation_only=True)
            self.assertEqual(nudge_best['migration']['warmupMode'], 'stage7_targeted_bc_nudge')
            for k in ('critic.weight', 'critic.bias', 'entity_blocks.0.attn.q_proj.weight'):
                self.assertEqual((nudge_best['model'][k] - ppo_base['model'][k]).abs().max().item(), 0.0, f'nudge drifted {k}')
            masks = compute_new_parameter_masks(self.old_enc, self.new_enc)
            old_rows = masks['old_rows']
            self.assertEqual(
                (nudge_best['model']['card_embedding.weight'][old_rows] - ppo_base['model']['card_embedding.weight'][old_rows]).abs().max().item(),
                0.0,
            )

            # Evaluate nudged best.pt directly against its PPO parent (init) & u1300, and verify Phase 2 PPO handoff!
            nudge_eval_dir = tmp_path / 'nudge-eval'
            subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_stage7',
                    '--checkpoint', str(nudge_dir / 'best.pt'),
                    '--config', str(phase2_cfg),
                    '--output', str(nudge_eval_dir),
                    '--learners', 'preset-joltik',
                    '--opponents', 'init',
                    '--envs', '1', '--threads', '1', '--device', 'cpu',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertTrue((nudge_eval_dir / '000000000-vs-init.json').exists())

            subprocess.run(
                [
                    sys.executable, '-m', 'training.train_ppo', '--train',
                    '--config', str(phase2_cfg),
                    '--init-weights', str(nudge_dir / 'best.pt'),
                    '--output', str(phase2_ppo_dir),
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                    '--rollout-steps', '32', '--minibatch-size', '16',
                    '--eval-every', '0', '--total-steps', '32',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertTrue((phase2_ppo_dir / 'latest.pt').exists())

            # 8) Codex review #1: reject mismatched --load-dataset (old non-focus dataset or different focusDecks) & resume SHA mismatch!
            bad_old_ds = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--config', str(phase2_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--load-dataset', str(warmup_dir / 'dataset.pt'),
                    '--output', str(tmp_path / 'bad-old-ds'),
                    '--focus-decks', 'preset-joltik', '--replay-kl-only',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_old_ds.returncode, 0)
            self.assertIn('Dataset supervision mode mismatch', bad_old_ds.stderr)

            bad_focus_ds = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--config', str(phase2_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--load-dataset', str(nudge_dir / 'dataset.pt'),
                    '--output', str(tmp_path / 'bad-focus-ds'),
                    '--focus-decks', 'preset-joltik', '--replay-kl-only',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_focus_ds.returncode, 0)
            self.assertIn('Dataset focusDecks mismatch', bad_focus_ds.stderr)

            # Tamper resume_state datasetSha256 and confirm --resume refuses!
            nudge_rs_path = nudge_dir / 'resume_state.pt'
            nudge_rs = torch.load(nudge_rs_path, map_location='cpu', weights_only=False)
            orig_sha = nudge_rs['datasetSha256']
            nudge_rs['datasetSha256'] = '0' * 64
            torch.save(nudge_rs, nudge_rs_path)
            bad_resume_sha = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--resume', str(nudge_dir),
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_resume_sha.returncode, 0)
            self.assertIn('Resume dataset SHA-256 mismatch', bad_resume_sha.stderr)
            nudge_rs['datasetSha256'] = orig_sha
            torch.save(nudge_rs, nudge_rs_path)

            # 9) Codex review #2: --verify-reuse accepts matching best.pt, rejects changed focusDecks/initWeights/games,
            #    and stage7.sh phase2 detects completed PPO & resumes incomplete PPO!
            ok_reuse = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--verify-reuse', str(nudge_dir),
                    '--config', str(phase2_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--games', '6',
                    '--focus-decks', 'preset-joltik,s7-generator,s7-alakazam',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--anchor-kl-coef', '0.25',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(ok_reuse.stdout.strip().splitlines()[-1])['mode'], 'stage7_bc_reuse_verified')

            bad_reuse = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--verify-reuse', str(nudge_dir),
                    '--config', str(phase2_cfg),
                    '--init-weights', str(INIT_WEIGHTS),
                    '--focus-decks', 'preset-joltik',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--anchor-kl-coef', '0.25',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_reuse.returncode, 0)
            self.assertIn('Refusing to reuse stale BC checkpoint', bad_reuse.stderr)

            # stage7.sh phase2 reports DONE when PHASE2_DIR/latest.pt already reached PHASE2_STEPS,
            # and resumes PPO cleanly when PHASE2_STEPS is raised above current steps!
            initial_steps = int(torch.load(phase2_ppo_dir / 'latest.pt', map_location='cpu', weights_only=False)['progress']['steps'])
            next_target = initial_steps + 32
            base_env = {
                **dict(subprocess.os.environ),
                'PYTHON': sys.executable,
                'DEVICE': 'cpu',
                'ENVS': '1',
                'NUDGE_INIT': str(ppo_dir / 'latest.pt'),
                'NUDGE_DIR': str(nudge_dir),
                'PHASE2_DIR': str(phase2_ppo_dir),
            }
            done_p2 = subprocess.run(
                ['bash', str(ROOT / 'stage7.sh'), 'phase2'],
                cwd=str(ROOT), env={**base_env, 'PHASE2_STEPS': str(initial_steps)},
                capture_output=True, text=True, check=True,
            )
            self.assertIn('DONE:', done_p2.stdout)

            res_p2 = subprocess.run(
                ['bash', str(ROOT / 'stage7.sh'), 'phase2'],
                cwd=str(ROOT), env={**base_env, 'PHASE2_STEPS': str(next_target)},
                capture_output=True, text=True, check=True,
            )
            self.assertIn('RESUME:', res_p2.stdout)
            resumed_steps = int(torch.load(phase2_ppo_dir / 'latest.pt', map_location='cpu', weights_only=False)['progress']['steps'])
            self.assertGreaterEqual(resumed_steps, next_target)

            # 10) Codex review #3: _train_phase handles all 4 validation set shapes (focus-only, replay-only, mixed, empty)
            anchor_net = build_policy_network(self.new_enc, ppo_base['config']).eval()
            anchor_net.load_state_dict(ppo_base['model'], strict=True)
            focus_probes = [BCSample(enc, int(enc.mask.argmax()), 0.0, True, f'f{i}', False) for i, enc in enumerate(probes[:4])]
            replay_probes = [BCSample(enc, int(enc.mask.argmax()), 0.0, True, f'{KL_ONLY_PREFIX}r{i}', False) for i, enc in enumerate(probes[4:8])]
            train_mix = focus_probes + replay_probes
            for label, vset in (
                ('focus_only', focus_probes),
                ('replay_only', replay_probes),
                ('mixed', train_mix),
                ('empty', []),
            ):
                m_net = build_policy_network(self.new_enc, ppo_base['config'])
                m_net.load_state_dict(ppo_base['model'], strict=True)
                hist, bstate = _train_phase(
                    m_net, train_mix, vset, phase_name=f'val_{label}', epochs=1, batch_size=4,
                    learning_rate=1e-5, lr_end=1e-5, value_coef=0.0, weight_decay=0.0,
                    entropy_coef=0.0, max_grad_norm=0.5, device='cpu', shuffle_seed=1,
                    freeze_masks=masks, unfreeze_scope='partial',
                    anchor_model=anchor_net, anchor_kl_coef=0.25, replay_kl_coef=1.0,
                )
                self.assertEqual(len(hist), 1, f'failed val shape {label}')
                self.assertIsNotNone(bstate, f'missing best_state for val shape {label}')
                if label == 'replay_only':
                    self.assertIsNone(hist[0]['val']['ce_loss'])
                    self.assertIn('selection_score', hist[0]['val'])

            # 11) Stage 7.3 Five-Point Verification:
            #     (a) stage7-phase3.json validates with repeat_joint & weighted stage7-decks-phase3.json
            #     (b) evaluate_stage7 --compare-guard writes guard-ab-summary.json comparing Guard ON vs OFF
            #     (c) replay_failures.py replays failing episodes with Guard ON vs OFF
            #     (d) stage7_bc_warmup --failure-reports performs real on-policy failure-state Teacher correction + non-focus KL replay!
            phase3_cfg = ROOT / 'training/configs/stage7-phase3.json'
            p3_loaded = load_config(phase3_cfg)
            self.assertEqual(p3_loaded['cancel_credit_mode'], 'repeat_joint')
            stage7.bind_plan(p3_loaded, self.catalog)
            p3_cur = stage7.Curriculum(p3_loaded, self.catalog)
            self.assertEqual(p3_cur.missing, [])

            ab_eval_dir = tmp_path / 'guard-ab-eval'
            ab_proc = subprocess.run(
                [
                    sys.executable, '-m', 'training.evaluate_stage7',
                    '--checkpoint', str(nudge_dir / 'best.pt'),
                    '--config', str(phase3_cfg),
                    '--output', str(ab_eval_dir),
                    '--learners', 'preset-joltik',
                    '--opponents', 'u1300',
                    '--compare-guard',
                    '--envs', '1', '--threads', '1', '--device', 'cpu',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            ab_summary = json.loads((ab_eval_dir / 'guard-ab-summary.json').read_text(encoding='utf8'))
            self.assertEqual(ab_summary['mode'], 'stage7_guard_ab')
            self.assertIn('guardOn', ab_summary['comparison']['u1300'])
            self.assertIn('guardOff', ab_summary['comparison']['u1300'])

            u1300_rep = ab_eval_dir / 'guard-on' / '000000000-vs-u1300.json'
            self.assertTrue(u1300_rep.exists())

            replay_out = tmp_path / 'replay.json'
            rep_proc = subprocess.run(
                [
                    sys.executable, '-m', 'training.replay_failures',
                    '--checkpoint', str(nudge_dir / 'best.pt'),
                    '--reports', str(u1300_rep),
                    '--config', str(phase3_cfg),
                    '--mode', 'all', '--max-games', '2',
                    '--compare-guard', '--with-teacher',
                    '--output', str(replay_out),
                    '--device', 'cpu', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(rep_proc.stdout.strip().splitlines()[-1])['mode'], 'replay_failures')
            self.assertTrue(replay_out.exists())

            dagger_dir = tmp_path / 'failure-dagger'
            dag_proc = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--config', str(phase3_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--output', str(dagger_dir),
                    '--games', '4', '--val-fraction', '0.2',
                    '--focus-decks', 'preset-joltik,s7-generator',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--failure-reports', str(u1300_rep), '--failure-max-games', '2', '--failure-mode', 'all',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--unfreeze-lr', '0.00003', '--unfreeze-lr-end', '0.00001',
                    '--anchor-kl-coef', '0.25', '--batch-size', '32',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(dag_proc.stdout.strip().splitlines()[-1])['mode'], 'stage7_bc_done')
            dag_manifest = json.loads((dagger_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertGreaterEqual(dag_manifest['dataset']['failureCorrectionGames'], 1)
            self.assertGreater(dag_manifest['dataset']['failureCorrectionSamples'], 0)
            self.assertGreater(dag_manifest['dataset']['failureCorrectionChoiceSamples'], 0)

            # 12) Stage 7.3 Codex Review Regression Checks (#1, #2, #3):
            # (#3a) Exact Codex negative test: 4-game + 2-failure model MUST FAIL --verify-reuse for 400 games or missing report!
            bad_reuse_games = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--verify-reuse', str(dagger_dir),
                    '--config', str(phase3_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--games', '400',
                    '--focus-decks', 'preset-joltik,s7-generator',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--failure-reports', str(u1300_rep), '--failure-max-games', '2', '--failure-mode', 'all',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--anchor-kl-coef', '0.25',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_reuse_games.returncode, 0)
            self.assertIn('plannedGames mismatch', bad_reuse_games.stderr)

            bad_reuse_missing_rep = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--verify-reuse', str(dagger_dir),
                    '--config', str(phase3_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--games', '4',
                    '--focus-decks', 'preset-joltik,s7-generator',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--failure-reports', str(tmp_path / 'does-not-exist.json'),
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--anchor-kl-coef', '0.25',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_reuse_missing_rep.returncode, 0)
            self.assertIn('Failure report not found', bad_reuse_missing_rep.stderr)

            # Matching --verify-reuse with identical games + failure report passes!
            ok_reuse_dag = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--verify-reuse', str(dagger_dir),
                    '--config', str(phase3_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--games', '4',
                    '--focus-decks', 'preset-joltik,s7-generator',
                    '--focus-ratio', '0.70', '--replay-kl-only', '--replay-kl-coef', '1.0',
                    '--failure-reports', str(u1300_rep), '--failure-max-games', '2', '--failure-mode', 'all',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--anchor-kl-coef', '0.25',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(ok_reuse_dag.stdout.strip().splitlines()[-1])['mode'], 'stage7_bc_reuse_verified')

            # (#1) Opponent='init' report MUST NOT silently fall back to u1300; requires --failure-init-checkpoint!
            init_rep = tmp_path / 'fake-vs-init.json'
            init_payload = json.loads(u1300_rep.read_text(encoding='utf8'))
            init_payload['opponent'] = 'init'
            for ep in init_payload.get('episodes', []):
                ep['opponent'] = 'init'
                ep['winner'] = 1 - ep['learnerSeat']
            init_rep.write_text(json.dumps(init_payload), encoding='utf8')
            bad_init_opp = subprocess.run(
                [
                    sys.executable, '-m', 'training.stage7_bc_warmup', '--train',
                    '--config', str(phase3_cfg),
                    '--init-weights', str(ppo_dir / 'latest.pt'),
                    '--output', str(tmp_path / 'bad-init-opp'),
                    '--games', '2', '--val-fraction', '0.0',
                    '--focus-decks', 'preset-joltik', '--focus-ratio', '0.70', '--replay-kl-only',
                    '--failure-reports', str(init_rep), '--failure-max-games', '1', '--failure-mode', 'all',
                    '--freeze-epochs', '0', '--unfreeze-epochs', '1', '--unfreeze-scope', 'partial',
                    '--device', 'cpu', '--envs', '1', '--threads', '1',
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(bad_init_opp.returncode, 0)
            self.assertIn('--failure-init-checkpoint', bad_init_opp.stderr)

            # (#2) Failure stratification balances BOTH learner decks AND distinct opponent decks (no dragapult bias!)
            synth_rep = tmp_path / 'synth-failures.json'
            focus_8 = ['preset-joltik', 'preset-eevee-box', 'preset-gardevoir', 's7-generator', 's7-alakazam', 's7-poison', 's7-blissey', 's7-thorns']
            opps_10 = ['preset-dragapult', 'preset-fire', 'preset-gholdengo', 'preset-festival', 'preset-froslass', 'preset-raging-bolt', 's7-prism', 's7-embrace', 's7-ancient', 'preset-n-zoroark']
            synth_eps = []
            s_seed = 1000
            for dk in focus_8:
                for opp in opps_10:
                    for k in range(2):
                        s_seed += 1
                        synth_eps.append({
                            'seed': s_seed, 'learnerDeck': dk, 'opponentDeck': opp,
                            'learnerSeat': k % 2, 'first': k % 2, 'winner': 1 - (k % 2),
                            'repeatCancellations': 2 if (opp == 'preset-dragapult' and k == 0 and dk in ('s7-alakazam', 's7-poison')) else 0,
                            'cancelGuard': {'decisions': 1} if (opp == 'preset-dragapult' and k == 0 and dk in ('s7-alakazam', 's7-poison')) else {},
                        })
            synth_rep.write_text(json.dumps({'opponent': 'u1300', 'episodes': synth_eps}), encoding='utf8')
            picked = select_failure_episodes([synth_rep], mode='all', decks=focus_8, max_games=64)
            self.assertEqual(len(picked), 64)
            by_learner = Counter(r['learnerDeck'] for r in picked)
            for dk in focus_8:
                self.assertEqual(by_learner[dk], 8, f'imbalanced learner deck {dk}: {by_learner}')
            ord_picked = [r for r in picked if not r['hadRepeatCancel']]
            by_opp = Counter(r['opponentDeck'] for r in ord_picked)
            self.assertGreaterEqual(len(by_opp), 8, f'opponent diversity too low: {by_opp}')
            self.assertLessEqual(by_opp['preset-dragapult'], 10, f'dragapult dominated: {by_opp}')

            # (#3b) stage7.sh phase3 rejects unmatched FAILURE_REPORTS fast!
            bad_glob = subprocess.run(
                ['bash', str(ROOT / 'stage7.sh'), 'phase3'],
                cwd=str(ROOT),
                env={
                    **base_env,
                    'PHASE3_INIT': str(ppo_dir / 'latest.pt'),
                    'PHASE3_NUDGE_DIR': str(tmp_path / 'p3-nudge-empty'),
                    'PHASE3_DIR': str(tmp_path / 'p3-run-empty'),
                    'FAILURE_REPORTS': str(tmp_path / 'nonexistent-*.json'),
                },
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_glob.returncode, 0)
            self.assertIn('FAILURE_REPORTS', bad_glob.stderr)


if __name__ == '__main__':
    unittest.main()
