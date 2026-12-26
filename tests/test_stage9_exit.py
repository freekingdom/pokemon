"""Unit & end-to-end tests for Stage 9.2 Expert Iteration (`training/stage9_exit.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.network import collate
from training.rl.stage8 import load_checkpoint_network
from training.stage9_exit import (
    EXIT_DATASET_VERSION,
    ExitSample,
    _exit_batch_loss,
    _is_decisive_flip,
    evaluate_exit,
    split_exit_episodes,
    validate_exit_dataset,
)
from training.stage9_value_net import VALUE_DATASET_VERSION, ValueSample

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'
CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'


def _dummy_sample(
    ep_id: int,
    enc,
    *,
    is_searched: bool,
    flipped: bool = False,
    search_val: float = 0.25,
    world_agreement: float = 1.0,
    q_margin: float = 0.25,
) -> ExitSample:
    n = len(enc.mask)
    legal = np.flatnonzero(enc.mask)
    a0 = int(legal[0])
    a1 = int(legal[min(1, len(legal) - 1)])
    anchor = np.zeros(n, dtype=np.float32)
    anchor[a0] = 0.8
    if a1 != a0:
        anchor[a1] = 0.2
    else:
        anchor[a0] = 1.0
    target = anchor.copy()
    if is_searched and flipped and a1 != a0:
        target[:] = 0.0
        target[a0] = 0.2
        target[a1] = 0.8
    return ExitSample(
        encoded=enc,
        target_probs=target,
        anchor_probs=anchor,
        target_action=int(np.argmax(target)),
        anchor_action=a0,
        search_value=float(search_val),
        terminal_value=1.0,
        has_terminal=True,
        is_searched=is_searched,
        is_root=True,
        flipped_top1=bool(is_searched and flipped and a1 != a0),
        episode_id=ep_id,
        deck_id='preset-joltik',
        is_custom=False,
        world_agreement=float(world_agreement),
        q_margin=float(q_margin),
    )


class Stage9ExitTests(unittest.TestCase):
    def test_split_and_validation_zero_leak(self):
        # Empty episode + 2 populated episodes must never leak across train/val
        def mk(ep_id):
            return ExitSample(
                encoded=None,
                target_probs=np.array([1.0], dtype=np.float32),
                anchor_probs=np.array([1.0], dtype=np.float32),
                target_action=0,
                anchor_action=0,
                search_value=0.1,
                terminal_value=1.0,
                has_terminal=True,
                is_searched=True,
                is_root=True,
                flipped_top1=False,
                episode_id=ep_id,
                deck_id='preset-fire',
                is_custom=False,
            )

        episodes = [
            {'index': 0, 'samples': []},
            {'index': 1, 'samples': [mk(1), mk(1)]},
            {'index': 2, 'samples': [mk(2), mk(2)]},
        ]
        tr, va = split_exit_episodes(episodes, val_fraction=0.10, seed=42)
        self.assertTrue(len(tr) > 0 and len(va) > 0)
        self.assertEqual({s.episode_id for s in tr} & {s.episode_id for s in va}, set())

        # Validation rejects bad version, bad encoder metadata, overlap, and NaN
        fake_enc = type('E', (), {'metadata': {'encoderVersion': 1, 'rulesFingerprint': 'abc'}})()
        good_blob = {
            'version': EXIT_DATASET_VERSION,
            'encoder': fake_enc.metadata,
            'train': tr,
            'val': va,
            'dataset': {'games': 3},
        }
        tr2, va2, _ = validate_exit_dataset(good_blob, fake_enc)
        self.assertEqual(len(tr2), len(tr))
        self.assertEqual(len(va2), len(va))

        with self.assertRaises(ValueError):
            validate_exit_dataset({**good_blob, 'version': -99}, fake_enc)
        with self.assertRaises(ValueError):
            validate_exit_dataset({**good_blob, 'encoder': {'encoderVersion': 999}}, fake_enc)
        with self.assertRaises(ValueError):
            validate_exit_dataset({**good_blob, 'val': tr}, fake_enc)

    def test_loss_ignores_replay_value_and_applies_anchor_kl(self):
        with PokemonEnv(size=1, max_steps=80, max_turns=20) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            pkt = env.reset(seed=101, decks=['preset-joltik', 'preset-fire'], first=0)
            while pkt['observation']['state']['phase'] == 'setup':
                d = pkt['decision']
                if d['kind'] == 'action':
                    play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                    ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                    pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                    pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                else:
                    ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                    pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})
            ctrl = ChoiceController(pkt, allow_concede=False)
            enc = encoder.encode(pkt, ctrl)

        s_searched = _dummy_sample(1, enc, is_searched=True, flipped=True, search_val=0.4)
        s_replay_a = _dummy_sample(2, enc, is_searched=False, flipped=False, search_val=-0.9)
        s_replay_b = _dummy_sample(2, enc, is_searched=False, flipped=False, search_val=+0.9)

        with torch.no_grad():
            loss_a, _, vloss_a, _, _, _, _ = _exit_batch_loss(model, [s_searched, s_replay_a], 'cpu')
            loss_b, _, vloss_b, _, _, _, _ = _exit_batch_loss(model, [s_searched, s_replay_b], 'cpu')
            # Replay sample's old critic value must have ZERO effect on value_loss or total_loss!
            self.assertAlmostEqual(float(vloss_a), float(vloss_b), places=6)
            self.assertAlmostEqual(float(loss_a), float(loss_b), places=6)

            # Pure replay batch has exactly 0.0 value_loss
            _, _, vloss_rep, _, _, _, _ = _exit_batch_loss(model, [s_replay_a], 'cpu')
            self.assertEqual(float(vloss_rep), 0.0)

            # Multi-world consistency filter + drop_noisy_flips:
            # Using the model's real prior as anchor_probs, dropping a 1/3-world noisy flip must yield ~0 KL
            # (exact match to pure anchor), whereas keeping it yields strictly positive KL to the flipped target!
            dist0, _ = model(collate([enc], 'cpu'))
            real_anchor = dist0.probs[0].cpu().numpy().astype(np.float32)
            a_top = int(np.argmax(real_anchor))
            legal_other = [int(i) for i in np.flatnonzero(enc.mask) if int(i) != a_top]
            a_alt = legal_other[0]
            flipped_target = np.zeros_like(real_anchor)
            flipped_target[a_alt] = 0.85
            flipped_target[a_top] = 0.15

            s_noisy = ExitSample(
                encoded=enc, target_probs=flipped_target, anchor_probs=real_anchor,
                target_action=a_alt, anchor_action=a_top, search_value=0.2, terminal_value=1.0,
                has_terminal=True, is_searched=True, is_root=True, flipped_top1=True,
                episode_id=3, deck_id='preset-joltik', is_custom=False,
                world_agreement=1.0 / 3.0, q_margin=0.02,
            )
            s_clean = ExitSample(
                encoded=enc, target_probs=flipped_target, anchor_probs=real_anchor,
                target_action=a_alt, anchor_action=a_top, search_value=0.2, terminal_value=1.0,
                has_terminal=True, is_searched=True, is_root=True, flipped_top1=True,
                episode_id=4, deck_id='preset-joltik', is_custom=False,
                world_agreement=1.0, q_margin=0.25,
            )
            s_real_replay = ExitSample(
                encoded=enc, target_probs=real_anchor, anchor_probs=real_anchor,
                target_action=a_top, anchor_action=a_top, search_value=0.2, terminal_value=1.0,
                has_terminal=True, is_searched=False, is_root=True, flipped_top1=False,
                episode_id=5, deck_id='preset-joltik', is_custom=False,
            )
            self.assertFalse(_is_decisive_flip(s_noisy, min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05))
            self.assertTrue(_is_decisive_flip(s_clean, min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05))

            # Legacy ExitSample missing world_agreement/q_margin must NOT default to 100% reliable!
            s_legacy = ExitSample(
                encoded=enc, target_probs=flipped_target, anchor_probs=real_anchor,
                target_action=a_alt, anchor_action=a_top, search_value=0.2, terminal_value=1.0,
                has_terminal=True, is_searched=True, is_root=True, flipped_top1=True,
                episode_id=6, deck_id='preset-joltik', is_custom=False,
            )
            s_legacy.__dict__.pop('world_agreement', None)
            s_legacy.__dict__.pop('q_margin', None)
            self.assertFalse(_is_decisive_flip(s_legacy, min_world_agreement=0.66))
            self.assertFalse(_is_decisive_flip(s_legacy, min_q_margin=0.05))

            tot_kept, pkl_noisy_kept, vl_noisy_kept, _, _, _, _ = _exit_batch_loss(
                model, [s_noisy], 'cpu',
                min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05, drop_noisy_flips=False,
            )
            tot_drop, pkl_noisy_dropped, vl_noisy_dropped, _, _, _, _ = _exit_batch_loss(
                model, [s_noisy], 'cpu',
                min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05, drop_noisy_flips=True,
            )
            tot_anc, pkl_anchor_only, vl_anchor_only, _, _, _, _ = _exit_batch_loss(
                model, [s_real_replay], 'cpu',
                min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05, drop_noisy_flips=True,
            )
            # Dropped noisy flip must match normal Anchor Replay on policy_loss, value_loss (=0), AND total_loss!
            self.assertAlmostEqual(float(pkl_noisy_dropped), float(pkl_anchor_only), places=6)
            self.assertEqual(float(vl_noisy_dropped), 0.0)
            self.assertEqual(float(vl_anchor_only), 0.0)
            self.assertAlmostEqual(float(tot_drop), float(tot_anc), places=6)
            self.assertLess(float(pkl_noisy_dropped), 1e-5)
            self.assertGreater(float(pkl_noisy_kept), 0.1)
            self.assertGreater(float(vl_noisy_kept), 0.0)

            # Validation stats must also classify dropped noisy flips uniformly as Anchor Replay
            ev_drop = evaluate_exit(
                model, [s_noisy], device='cpu',
                min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05, drop_noisy_flips=True,
            )
            self.assertEqual(ev_drop['searched_samples'], 0)
            self.assertEqual(ev_drop['replay_samples'], 1)
            self.assertEqual(ev_drop['dropped_noisy_flips'], 1)
            self.assertEqual(ev_drop['value_loss'], 0.0)

    def test_multiprocess_e2e_collect_train_reload_and_reuse_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'exit-run'
            cmd = [
                sys.executable, '-m', 'training.stage9_exit',
                '--config', str(CFG_PATH),
                '--init-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--decks', 'preset-joltik,preset-fire',
                '--games', '4',
                '--workers', '2',
                '--envs-per-worker', '2',
                '--self-play-only',
                '--worlds', '2',
                '--top-k', '2',
                '--turn-horizon', '1',
                '--max-sim-steps', '10',
                '--skip-prior', '0.99',
                '--choice-scope', 'board_hand',
                '--search-depth', '2',
                '--max-deep-splits', '4',
                '--min-world-agreement', '0.66',
                '--min-q-margin', '0.05',
                '--drop-noisy-flips',
                '--epochs', '2',
                '--batch-size', '32',
                '--seed', '921777',
                '--output', str(out_dir),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'stage9_exit failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')

            for fname in ('dataset.pt', 'value_dataset.pt', 'best.pt', 'latest.pt', 'metrics.jsonl', 'manifest.json'):
                self.assertTrue((out_dir / fname).exists(), f'Missing expected artifact {fname}')
            self.assertFalse((out_dir / '.shards').exists(), 'Temporary shard directory should be cleaned up')

            # Verify exported value_dataset.pt schema & zero train/val episode overlap
            vblob = torch.load(out_dir / 'value_dataset.pt', map_location='cpu', weights_only=False)
            self.assertEqual(vblob['version'], VALUE_DATASET_VERSION)
            self.assertGreater(len(vblob['train']), 0)
            self.assertGreater(len(vblob['val']), 0)
            self.assertIsInstance(vblob['train'][0], ValueSample)
            self.assertEqual(
                {s.episode_index for s in vblob['train']} & {s.episode_index for s in vblob['val']},
                set(),
                'Exported value_dataset.pt must have zero train/val episode overlap',
            )

            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['mode'], 'stage9_expert_iteration')
            self.assertEqual(manifest['dataset']['games'], 4)
            self.assertGreater(manifest['dataset']['trainSearched'], 0)
            self.assertIsNotNone(manifest['epoch0Val'])
            self.assertIsNotNone(manifest['bestVal'])

            # Verify best.pt loads cleanly via standard cross-arch Stage 7/8 loader
            with PokemonEnv(size=1, max_steps=80, max_turns=20) as env:
                encoder = Encoder(env.catalog())
                model, ck = load_checkpoint_network(str(out_dir / 'best.pt'), encoder, 'cpu')
                self.assertEqual(ck['formatVersion'], 5)
                self.assertEqual(ck['migration']['warmupMode'], 'stage9_expert_iteration')
                pkt = env.reset(seed=77, decks=['preset-joltik', 'preset-fire'], first=0)
                ctrl = ChoiceController(pkt, allow_concede=False)
                enc = encoder.encode(pkt, ctrl)
                with torch.no_grad():
                    dist, val = model(collate([enc], 'cpu'))
                self.assertAlmostEqual(float(dist.probs[0].sum()), 1.0, places=5)
                self.assertTrue(bool(torch.isfinite(val[0])))

            # Verify --load-dataset reuse works cleanly without re-collecting
            out_dir2 = Path(tmp) / 'exit-reuse'
            cmd2 = [
                sys.executable, '-m', 'training.stage9_exit',
                '--config', str(CFG_PATH),
                '--init-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--load-dataset', str(out_dir / 'dataset.pt'),
                '--epochs', '1',
                '--batch-size', '32',
                '--lr', '1e-5',
                '--output', str(out_dir2),
            ]
            proc2 = subprocess.run(cmd2, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc2.returncode, 0, f'reuse failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}')
            self.assertTrue((out_dir2 / 'best.pt').exists())


if __name__ == '__main__':
    unittest.main()
