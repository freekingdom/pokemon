"""Tests for Stage 7 frozen-backbone + partial/full unfreeze Teacher BC warmup, eval, pack, and resume."""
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
from training.stage7_bc_warmup import compute_new_parameter_masks, stage7_bc_lineup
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


if __name__ == '__main__':
    unittest.main()
