import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import torch
from training.bc_ppo import main as bc_ppo_main
from training.pokemon_env import PokemonEnv
from training.rl.checkpoint import load_checkpoint
from training.rl.config import load_config, validate_config
from training.rl.deck_variants import DECK_SPLITS, variant_generator_fingerprint
from training.rl.encoding import Encoder
from training.train_ppo import main as train_ppo_main

ROOT = Path(__file__).resolve().parents[1]


class TestPPOVariantsAndEvalEvery(unittest.TestCase):
    def test_config_validation_for_variants_and_deck_split(self):
        cfg = load_config()
        valid = dict(
            cfg,
            multi_deck=True,
            decks=list(DECK_SPLITS['train8']),
            deck_split='train8',
            variant_ratio=0.4,
            variant_edits=6,
            eval_every=40,
        )
        validate_config(valid)

        with self.assertRaises(ValueError):
            validate_config(dict(valid, variant_ratio=-0.1))
        with self.assertRaises(ValueError):
            validate_config(dict(valid, variant_ratio=1.2))
        with self.assertRaises(ValueError):
            validate_config(dict(valid, variant_ratio=True))
        with self.assertRaises(ValueError):
            validate_config(dict(valid, variant_edits=0))
        with self.assertRaises(ValueError):
            validate_config(dict(valid, variant_edits=13))
        with self.assertRaises(ValueError):
            validate_config(dict(valid, deck_split='heldout3'))  # conflicts with train8 decks

    def test_check_mode_generates_variants_and_excludes_heldout3(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = train_ppo_main([
                '--check',
                '--deck-split', 'train8',
                '--opponent-mix', 'self_play=0.5,fallback=0.5',
                '--variant-ratio', '0.5',
                '--variant-edits', '4',
                '--eval-every', '50',
            ])
        self.assertEqual(rc, 0)
        info = json.loads(buf.getvalue().strip())
        self.assertEqual(info['deckSplit'], 'train8')
        self.assertEqual(set(info['decks']), set(DECK_SPLITS['train8']))
        self.assertTrue(set(info['decks']).isdisjoint(set(DECK_SPLITS['heldout3'])))
        self.assertEqual(info['variantRatio'], 0.5)
        self.assertEqual(info['variantEdits'], 4)
        self.assertEqual(info['evalEvery'], 50)
        self.assertGreater(info['checkVariantsGenerated'], 0)

    def test_live_variant_rollout_checkpoint_and_resume_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config()
            cfg.update(
                envs=1,
                threads=1,
                rollout_steps=8,
                epochs=1,
                minibatch_size=8,
                hidden=32,
                embedding=16,
                max_steps=60,
                max_turns=20,
                checkpoint_every=1,
                eval_every=0,
            )
            cfg_path = tmp_path / 'tiny.json'
            cfg_path.write_text(json.dumps(cfg), encoding='utf8')
            out_dir = tmp_path / 'run'

            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = train_ppo_main([
                    '--train',
                    '--config', str(cfg_path),
                    '--output', str(out_dir),
                    '--deck-split', 'train8',
                    '--opponent-mix', 'self_play=0.5,fallback=0.5',
                    '--variant-ratio', '1.0',
                    '--variant-edits', '4',
                    '--eval-every', '0',
                    '--total-steps', '12',
                ])
            self.assertEqual(rc1, 0)

            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['config']['deck_split'], 'train8')
            self.assertEqual(manifest['config']['variant_ratio'], 1.0)
            self.assertEqual(manifest['config']['variant_edits'], 4)
            self.assertEqual(manifest['config']['eval_every'], 0)
            self.assertEqual(manifest['variantGeneratorFingerprint'], variant_generator_fingerprint())
            self.assertTrue(set(manifest['config']['decks']).isdisjoint(set(DECK_SPLITS['heldout3'])))

            episodes = [json.loads(line) for line in (out_dir / 'episodes.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreater(len(episodes), 0)
            for ep in episodes:
                self.assertIn(ep['learnerDeck'], DECK_SPLITS['train8'])
                self.assertIn(ep['opponentDeck'], DECK_SPLITS['train8'])
                self.assertTrue(ep['learnerVariant'])
                self.assertTrue(ep['opponentVariant'])
                self.assertTrue(ep['learnerDeckFingerprint'])

            metrics = [json.loads(line) for line in (out_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreater(sum(m.get('rolloutVariantSeats', 0) for m in metrics), 0)

            # Resume MUST reject overriding variant-ratio, eval-every, or deck-split.
            for bad_flag in (
                ['--variant-ratio', '0.5'],
                ['--variant-edits', '6'],
                ['--eval-every', '10'],
                ['--deck-split', 'train8'],
            ):
                with self.assertRaises(SystemExit):
                    train_ppo_main(['--train', '--resume', str(out_dir / 'latest.pt'), *bad_flag])

            # Clean resume restores saved variant config and continues sampling legal variants.
            next_total = metrics[-1]['progress']['steps'] + 12
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = train_ppo_main([
                    '--train',
                    '--resume', str(out_dir / 'latest.pt'),
                    '--total-steps', str(next_total),
                ])
            self.assertEqual(rc2, 0)
            episodes_after = [json.loads(line) for line in (out_dir / 'episodes.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertGreater(len(episodes_after), len(episodes))
            self.assertTrue(all(ep['learnerVariant'] and ep['opponentVariant'] for ep in episodes_after))

            # Tampered variantGeneratorFingerprint MUST block --resume while still allowing evaluation_only=True.
            ckpt_path = out_dir / 'latest.pt'
            raw = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            self.assertEqual(raw.get('variantGeneratorFingerprint'), variant_generator_fingerprint())
            raw['variantGeneratorFingerprint'] = '0' * 64
            tampered_path = tmp_path / 'tampered.pt'
            torch.save(raw, tampered_path)
            with PokemonEnv(size=1, max_steps=40, max_turns=20) as env:
                enc = Encoder(env.catalog())
            self.assertEqual(load_checkpoint(tampered_path, enc, evaluation_only=True)['formatVersion'], 5)
            with self.assertRaisesRegex(ValueError, 'variantGeneratorFingerprint'):
                load_checkpoint(tampered_path, enc, evaluation_only=False)

    def test_bc_dataset_cache_rejects_variant_generator_fingerprint_mismatch(self):
        from training.rl.bc import load_bc_dataset, save_bc_dataset
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_path = tmp_path / 'ds.pt'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bc_ppo_main([
                    '--collect-only', '--deck-split', 'train8', '--source', 'fallback',
                    '--games', '2', '--variant-ratio', '0.5', '--variant-edits', '4',
                    '--seed', '20261218', '--save-dataset', str(ds_path),
                ])
            self.assertEqual(rc, 0)
            with PokemonEnv(size=1, max_steps=40, max_turns=20) as env:
                enc = Encoder(env.catalog())
            train_s, val_s, ds_meta = load_bc_dataset(ds_path, enc)
            self.assertEqual(ds_meta.get('variantGeneratorFingerprint'), variant_generator_fingerprint())
            # Tamper variantGeneratorFingerprint in a re-saved dataset cache and verify --check --load-dataset rejects it!
            bad_meta = dict(ds_meta)
            bad_meta['variantGeneratorFingerprint'] = 'f' * 64
            bad_ds = tmp_path / 'bad_ds.pt'
            save_bc_dataset(bad_ds, train_s, val_s, bad_meta)
            with self.assertRaisesRegex(ValueError, 'variantGeneratorFingerprint'):
                bc_ppo_main(['--check', '--load-dataset', str(bad_ds)])

    def test_init_weights_rejects_v5_checkpoint_into_v7_run(self):
        stage1 = ROOT / 'models' / 'ppo-stage1-best.pt'
        if not stage1.is_file():
            self.skipTest('Legacy stage1 v5 checkpoint not present')
        with self.assertRaises(ValueError):
            train_ppo_main(['--check', '--init-weights', str(stage1)])


if __name__ == '__main__':
    unittest.main()
