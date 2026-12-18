"""Behavior cloning tests. Real engine checks never update weights; optimizer tests use synthetic samples."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from test_training_ppo import catalog, packet
from training.bc_ppo import main as bc_main
from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl.bc import (
    BCSample, bc_episode_seed, bc_lineup, collect_fallback_demos,
    evaluate_bc_dataset, load_bc_dataset, save_bc_dataset, split_episodes, train_bc,
)
from training.rl.checkpoint import load_checkpoint, save_checkpoint
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import DECK_IDS, Encoder
from training.rl.network import PolicyNetwork


class BCTests(unittest.TestCase):
    def test_bc_seeds_are_disjoint_from_eval_range_and_lineup_balances_decks_and_first(self):
        for i in range(100):
            self.assertLess(bc_episode_seed(10042, i), 2**31)
        cases = {(s['decks'][0], s['decks'][1], s['first']) for s in (bc_lineup(i, 10042) for i in range(4))}
        self.assertEqual(len(cases), 4)
        self.assertTrue(all(set(s['decks']) == set(DECK_IDS) for s in (bc_lineup(i, 10042) for i in range(4))))

    def test_episode_split_is_stratified_across_all_four_configs_and_never_leaks(self):
        episodes = [{'index': i, 'samples': [f'ep{i}-s{j}' for j in range(3)]} for i in range(10)]
        train_s, val_s = split_episodes(episodes, val_fraction=0.2)
        self.assertEqual(len(val_s), 6)
        self.assertEqual(len(train_s), 24)
        self.assertTrue(set(train_s).isdisjoint(set(val_s)))

        # 300 games with 10% validation must cover all 4 (decks, first) configs evenly.
        full = [{**bc_lineup(i, 10042), 'index': i, 'samples': [(i, i % 4)]} for i in range(300)]
        tr300, va300 = split_episodes(full, val_fraction=0.1)
        self.assertEqual(len(va300), 30)
        self.assertEqual(len(tr300), 270)
        self.assertTrue({x[0] for x in tr300}.isdisjoint({x[0] for x in va300}))
        val_by_cfg = [sum(1 for _, cfg_id in va300 if cfg_id == c) for c in range(4)]
        self.assertEqual(sorted(val_by_cfg), [7, 7, 8, 8])

    def test_truncated_episodes_keep_action_demos_but_skip_value_loss(self):
        torch.set_num_threads(1)
        cfg = load_config()
        cfg.update(max_steps=8, max_turns=2)
        with PokemonEnv(size=1, max_steps=8, max_turns=2) as env:
            enc = Encoder(env.catalog())
            eps = collect_fallback_demos(env, enc, cfg, games=2, seed=10042, num_envs=1)
        self.assertTrue(all(ep['truncated'] and not ep['terminated'] for ep in eps))
        trunc_samples = [s for ep in eps for s in ep['samples']]
        self.assertTrue(trunc_samples)
        self.assertTrue(all(not s.has_value for s in trunc_samples))

        # Synthetic verification: truncated samples never update critic head or contribute to value_loss.
        syn_enc = Encoder(catalog())
        p = packet()
        e = syn_enc.encode(p, ChoiceController(p, allow_concede=False))
        torch.manual_seed(3)
        model = PolicyNetwork(syn_enc, 32, 8)
        critic_before = model.critic.weight.detach().clone()
        critic_bias_before = model.critic.bias.detach().clone()
        only_trunc = [BCSample(e, 0, 0.0, True, 't0', has_value=False)] * 8
        _, hist, _ = train_bc(model, only_trunc, only_trunc[:2], epochs=2, batch_size=8,
                              learning_rate=1e-2, value_coef=1.0, weight_decay=0.0)
        self.assertIsNone(hist[0]['train']['value_loss'])
        self.assertIsNone(hist[0]['val']['value_loss'])
        self.assertEqual(hist[0]['train']['value_samples'], 0)
        torch.testing.assert_close(model.critic.weight, critic_before)
        torch.testing.assert_close(model.critic.bias, critic_bias_before)

        # Mixed batch value_loss matches the terminated-only subset exactly.
        term_sample = BCSample(e, 0, 1.0, True, 't1', has_value=True)
        mixed = [term_sample, BCSample(e, 1, 0.0, True, 't2', has_value=False)]
        eval_mixed = evaluate_bc_dataset(model, mixed, batch_size=8)
        eval_term = evaluate_bc_dataset(model, [term_sample], batch_size=8)
        self.assertEqual(eval_mixed['value_samples'], 1)
        self.assertAlmostEqual(eval_mixed['value_loss'], eval_term['value_loss'], places=6)

    def test_synthetic_bc_training_improves_accuracy_and_checkpoint_loads_for_eval_and_init_weights(self):
        torch.set_num_threads(1)
        enc = Encoder(catalog())
        cfg = load_config()
        cfg.update(hidden=32, embedding=8)
        torch.manual_seed(5)
        model = PolicyNetwork(enc, 32, 8)

        # Build two clearly distinct synthetic states with different target actions.
        p0 = packet()
        p1 = copy.deepcopy(p0)
        p1['observation']['state']['players'][0]['active']['damage'] = 300
        p1['observation']['state']['players'][0]['active']['energies'] = [{'id': 'e0', 'key': 'fire'}] * 4
        p1['observation']['state']['players'][0]['flags'] = {'energy': True, 'supporter': True, 'retreated': True}
        p1['observation']['state']['turn'] = 80
        e0 = enc.encode(p0, ChoiceController(p0, allow_concede=False))
        e1 = enc.encode(p1, ChoiceController(p1, allow_concede=False))
        samples = [
            BCSample(e0, 0, 1.0, True, 'tx0'),
            BCSample(e1, 1, -1.0, True, 'tx1'),
        ] * 16

        before = evaluate_bc_dataset(model, samples, batch_size=16)
        opt, history, best_state = train_bc(
            model, samples, samples[:4], epochs=40, batch_size=16, learning_rate=5e-3, value_coef=0.5
        )
        after = evaluate_bc_dataset(model, samples, batch_size=16)
        self.assertLess(after['ce_loss'], before['ce_loss'] * 0.25)
        self.assertLess(after['value_loss'], 0.05)
        self.assertEqual(after['accuracy'], 1.0)
        self.assertTrue(all(np.isfinite(v) for v in after.values() if v is not None))
        self.assertEqual(len(history), 40)
        self.assertIsNotNone(best_state)

        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / 'best.pt'
            model.load_state_dict(best_state, strict=True)
            save_checkpoint(ckpt, model, opt, enc, cfg, {'steps': 0, 'updates': 0, 'episodes': 0, 'nextEpisode': 0, 'runId': 'bc1'})
            loaded = load_checkpoint(ckpt, enc, evaluation_only=True)
            self.assertEqual(loaded['formatVersion'], 5)
            fresh = PolicyNetwork(enc, 32, 8)
            fresh.load_state_dict(loaded['model'], strict=True)
            for k, v in model.state_dict().items():
                torch.testing.assert_close(v, fresh.state_dict()[k])

    def test_bc_check_mode_never_creates_optimizer_and_init_weights_check_validates(self):
        from training.bc_ppo import main as bc_main
        from training.train_ppo import main as ppo_main
        out = io.StringIO()
        with patch('training.bc_ppo.train_bc', side_effect=AssertionError('BC training started in --check')), \
                contextlib.redirect_stdout(out):
            self.assertEqual(bc_main(['--check']), 0)
        info = json.loads(out.getvalue())
        self.assertEqual(info['mode'], 'bc_check_only')
        self.assertFalse(info['optimizerCreated'])
        self.assertFalse(info['trainingStarted'])

        # Save a valid untrained checkpoint and validate train_ppo --check --init-weights
        with PokemonEnv(size=1) as env:
            enc = Encoder(env.catalog())
            cfg = load_config()
            model = PolicyNetwork(enc, cfg['hidden'], cfg['embedding'])
            opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
            with tempfile.TemporaryDirectory() as directory:
                ckpt = Path(directory) / 'bc.pt'
                save_checkpoint(ckpt, model, opt, enc, cfg, {'steps': 0, 'updates': 0, 'episodes': 0, 'nextEpisode': 0, 'runId': 'bc-check'})
                out2 = io.StringIO()
                with patch('training.train_ppo.PPO', side_effect=AssertionError('PPO optimizer created in --check')), \
                        contextlib.redirect_stdout(out2):
                    self.assertEqual(ppo_main(['--check', '--init-weights', str(ckpt)]), 0)
                info2 = json.loads(out2.getvalue())
                self.assertTrue(info2['initWeightsValidated'])
                self.assertFalse(info2['optimizerCreated'])

    def test_real_fallback_collection_matches_serial_and_parallel_without_training(self):
        cfg = load_config()
        cfg.update(max_steps=300, max_turns=50)
        with PokemonEnv(size=2, max_steps=300, max_turns=50) as serial, \
                ParallelPokemonEnv(size=2, max_steps=300, max_turns=50) as parallel:
            enc = Encoder(serial.catalog())
            ep_serial = collect_fallback_demos(serial, enc, cfg, games=4, seed=10042, num_envs=2)
            ep_parallel = collect_fallback_demos(parallel, enc, cfg, games=4, seed=10042, num_envs=2)
            self.assertEqual(len(ep_serial), 4)
            self.assertEqual(len(ep_parallel), 4)
            for a, b in zip(ep_serial, ep_parallel):
                self.assertEqual(a['seed'], b['seed'])
                self.assertEqual(a['winner'], b['winner'])
                self.assertEqual(a['sampleCount'], b['sampleCount'])
                self.assertEqual([s.action for s in a['samples']], [s.action for s in b['samples']])
                self.assertEqual([s.value_target for s in a['samples']], [s.value_target for s in b['samples']])
                self.assertGreater(a['sampleCount'], 10)
                for s in a['samples']:
                    self.assertTrue(bool(s.encoded.mask[s.action]))
                    self.assertTrue(np.isfinite(s.encoded.candidates).all())

    def test_dataset_save_load_is_lossless_and_verifies_checksum_and_fingerprints(self):
        cfg = load_config()
        cfg.update(max_steps=300, max_turns=50)
        with PokemonEnv(size=1, max_steps=300, max_turns=50) as env:
            enc = Encoder(env.catalog())
            episodes = collect_fallback_demos(env, enc, cfg, games=3, seed=202612, num_envs=1)
        train_s, val_s = split_episodes(episodes, val_fraction=0.34)
        self.assertGreater(len(train_s), 5)
        self.assertGreater(len(val_s), 5)

        with tempfile.TemporaryDirectory() as directory:
            ds_path = Path(directory) / 'bc-demo.pt'
            meta = save_bc_dataset(ds_path, train_s, val_s, {
                'sourcePolicy': 'fallback',
                'decks': ['preset-festival', 'preset-gholdengo'],
                'seed': 202612,
                'encoder': enc.metadata,
            })
            self.assertTrue(ds_path.exists())
            sidecar = json.loads((Path(directory) / 'bc-demo.pt.json').read_text(encoding='utf8'))
            self.assertEqual(sidecar['datasetSha256'], meta['datasetSha256'])

            # Refuses to overwrite existing dataset
            with self.assertRaises(ValueError):
                save_bc_dataset(ds_path, train_s, val_s, {'encoder': enc.metadata})

            # Exact lossless round-trip check on every single Encoded + BCSample field
            rt_train, rt_val, rt_meta = load_bc_dataset(ds_path, enc)
            self.assertEqual(rt_meta['datasetSha256'], meta['datasetSha256'])
            for orig_list, loaded_list in ((train_s, rt_train), (val_s, rt_val)):
                self.assertEqual(len(orig_list), len(loaded_list))
                for a, b in zip(orig_list, loaded_list):
                    self.assertEqual(a.action, b.action)
                    self.assertAlmostEqual(a.value_target, b.value_target, places=6)
                    self.assertEqual(a.is_root, b.is_root)
                    self.assertEqual(a.has_value, b.has_value)
                    self.assertEqual(a.transaction_id, b.transaction_id)
                    self.assertEqual(a.encoded.context, b.encoded.context)
                    for field in (
                        'board_cards', 'board_tools', 'board_energy', 'board', 'bags',
                        'global_features', 'candidate_cards', 'candidates', 'mask',
                        'recent_cards', 'recent_features', 'pending_cards', 'pending_features',
                        'candidate_modes',
                    ):
                        np.testing.assert_array_equal(getattr(a.encoded, field), getattr(b.encoded, field))

            # Tampered checksum must fail load
            import zipfile
            bad_path = Path(directory) / 'tampered.pt'
            with zipfile.ZipFile(ds_path, 'r') as zin:
                with zin.open('payload.pt', 'r') as s:
                    payload = torch.load(s, map_location='cpu', weights_only=False)
            payload['metadata']['datasetSha256'] = '0' * 64
            with zipfile.ZipFile(bad_path, 'w') as zout:
                with zout.open('payload.pt', 'w') as s:
                    torch.save(payload, s)
            with self.assertRaises(ValueError):
                load_bc_dataset(bad_path, enc)

    def test_cli_collect_only_and_paired_zero_init_keeps_unseen_card_embeddings_exact_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            ds_path = Path(directory) / 'frozen-demos.pt'
            out_a = Path(directory) / 'arm-random'
            out_b = Path(directory) / 'arm-zero'
            # 1) --collect-only saves dataset with no model training
            out_c = io.StringIO()
            with contextlib.redirect_stdout(out_c):
                rc = bc_main([
                    '--collect-only', '--source', 'fallback', '--games', '4',
                    '--seed', '777', '--val-fraction', '0.25',
                    '--save-dataset', str(ds_path),
                ])
            self.assertEqual(rc, 0)
            saved_info = json.loads(out_c.getvalue().strip().splitlines()[-1])
            self.assertEqual(saved_info['mode'], 'bc_dataset_saved')
            sha = saved_info['datasetSha256']

            # 2) Train paired Group A (random) and Group B (zero) on the EXACT SAME dataset & train-seed
            for out_dir, init_mode in ((out_a, 'random'), (out_b, 'zero')):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bc_main([
                        '--train', '--load-dataset', str(ds_path),
                        '--card-embedding-init', init_mode, '--train-seed', '101',
                        '--epochs', '2', '--batch-size', '32', '--output', str(out_dir),
                    ])
                self.assertEqual(rc, 0)
                manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
                self.assertEqual(manifest['cardEmbeddingInit'], init_mode)
                self.assertEqual(manifest['trainSeed'], 101)
                self.assertEqual(manifest['datasetSha256'], sha)
                self.assertEqual(manifest['encoder']['encoderVersion'], 8)
                self.assertEqual(manifest['encoder']['candidateDim'], 720)

            # 3) Verify unseen card embeddings in Group B remain EXACTLY 0.0 while seen cards moved from 0!
            with PokemonEnv(size=1) as env:
                enc = Encoder(env.catalog())
            ckpt_a = load_checkpoint(out_a / 'best.pt', enc, evaluation_only=True)
            ckpt_b = load_checkpoint(out_b / 'best.pt', enc, evaluation_only=True)
            emb_a = ckpt_a['model']['card_embedding.weight']
            emb_b = ckpt_b['model']['card_embedding.weight']
            for unseen_key in ('gardevoir', 'ragingBolt', 'eeveeEx', 'sada'):
                idx = enc.ids[unseen_key]
                self.assertTrue(bool(torch.all(emb_b[idx] == 0.0)), f'Unseen card {unseen_key} must stay exactly 0.0 in zero-init')
                self.assertFalse(bool(torch.all(emb_a[idx] == 0.0)), f'Unseen card {unseen_key} is non-zero noise in random-init')
            # Seen card (e.g. grass or metal or dipplin or gholdengo) MUST have learned non-zero residual in Group B!
            seen_norm = max(float(emb_b[enc.ids[k]].abs().max()) for k in ('grass', 'metal', 'dipplin', 'gholdengo'))
            self.assertGreater(seen_norm, 0.0, 'Seen card embeddings must remain trainable in zero-init mode')

    def test_load_dataset_rejects_missing_corrupt_or_conflicting_scope_flags_in_check_and_train(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / 'does-not-exist.pt'
            # 1) --check --load-dataset must fail on missing dataset
            with self.assertRaises(ValueError):
                bc_main(['--check', '--load-dataset', str(missing_path)])

            # Collect an all11/fallback dataset (contains heldout3 decks!)
            ds_all11 = Path(directory) / 'all11-fallback.pt'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bc_main([
                    '--collect-only', '--source', 'fallback', '--deck-split', 'all11',
                    '--games', '2', '--seed', '888', '--val-fraction', '0.0',
                    '--save-dataset', str(ds_all11),
                ])
            self.assertEqual(rc, 0)
            saved_sha = json.loads(buf.getvalue().strip().splitlines()[-1])['datasetSha256']

            # 2) --check --load-dataset with matching/omitted flags validates SHA-256 and never creates optimizer
            out_ok = io.StringIO()
            with patch('training.rl.bc.torch.optim.AdamW', side_effect=AssertionError('optimizer created in --check')), \
                    contextlib.redirect_stdout(out_ok):
                self.assertEqual(bc_main(['--check', '--load-dataset', str(ds_all11)]), 0)
            check_info = json.loads(out_ok.getvalue())
            self.assertTrue(check_info['datasetValidated'])
            self.assertEqual(check_info['datasetSha256'], saved_sha)
            self.assertEqual(check_info['deckSplit'], 'all11')
            self.assertEqual(check_info['sourcePolicy'], 'fallback')

            # 3) Explicit --deck-split train8 or --source teacher MUST fail in BOTH --check and --train!
            for mode_flag in ('--check', '--train'):
                out_dir = Path(directory) / f'conflict-{mode_flag.lstrip("-")}'
                extra = ['--output', str(out_dir)] if mode_flag == '--train' else []
                with self.assertRaises(ValueError, msg=f'{mode_flag} must reject train8 vs all11 dataset'):
                    bc_main([mode_flag, '--load-dataset', str(ds_all11), '--deck-split', 'train8', *extra])
                with self.assertRaises(ValueError, msg=f'{mode_flag} must reject teacher vs fallback dataset'):
                    bc_main([mode_flag, '--load-dataset', str(ds_all11), '--source', 'teacher', *extra])
                with self.assertRaises(ValueError, msg=f'{mode_flag} must reject conflicting variant-ratio'):
                    bc_main([mode_flag, '--load-dataset', str(ds_all11), '--variant-ratio', '0.6', *extra])
                with self.assertRaises(ValueError, msg=f'{mode_flag} must reject conflicting mirror-ratio'):
                    bc_main([mode_flag, '--load-dataset', str(ds_all11), '--mirror-ratio', '0.2', *extra])
                self.assertFalse(out_dir.exists(), 'Conflicting --train must fail before creating output directory')

            # 4) Conflicting sample-semantic --config (allow_concede / merge_zero_cost_retreat / gamma) MUST fail!
            base_cfg = load_config()
            bad_cfg = dict(base_cfg, allow_concede=True, merge_zero_cost_retreat=False, gamma=0.99)
            bad_cfg_path = Path(directory) / 'bad-config.json'
            bad_cfg_path.write_text(json.dumps(bad_cfg), encoding='utf8')
            for mode_flag in ('--check', '--train'):
                out_dir = Path(directory) / f'badcfg-{mode_flag.lstrip("-")}'
                extra = ['--output', str(out_dir)] if mode_flag == '--train' else []
                with self.assertRaises(ValueError, msg=f'{mode_flag} must reject mismatched collectionConfig'):
                    bc_main([mode_flag, '--load-dataset', str(ds_all11), '--config', str(bad_cfg_path), *extra])
                self.assertFalse(out_dir.exists())

            # 5) Changing model capacity (hidden/embedding) with matching semantic config MUST still succeed!
            wide_cfg = dict(base_cfg, hidden=384, embedding=48)
            wide_cfg_path = Path(directory) / 'wide-config.json'
            wide_cfg_path.write_text(json.dumps(wide_cfg), encoding='utf8')
            out_wide = io.StringIO()
            with contextlib.redirect_stdout(out_wide):
                self.assertEqual(bc_main(['--check', '--load-dataset', str(ds_all11), '--config', str(wide_cfg_path)]), 0)
            self.assertTrue(json.loads(out_wide.getvalue())['datasetValidated'])

    def test_collection_config_writes_defaults_and_rejects_missing_or_incomplete_metadata(self):
        import zipfile
        from training.bc_ppo import DATASET_SEMANTIC_CONFIG_KEYS

        with tempfile.TemporaryDirectory() as directory:
            # 1) Save dataset using a config that omits optional allow_concede & merge_zero_cost_retreat
            base_cfg = load_config()
            omitted_cfg = {k: v for k, v in base_cfg.items() if k not in ('allow_concede', 'merge_zero_cost_retreat')}
            omitted_cfg_path = Path(directory) / 'omitted-optional.json'
            omitted_cfg_path.write_text(json.dumps(omitted_cfg), encoding='utf8')

            ds_path = Path(directory) / 'default-semantics.pt'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bc_main([
                    '--collect-only', '--config', str(omitted_cfg_path),
                    '--source', 'fallback', '--games', '2', '--seed', '901', '--val-fraction', '0.0',
                    '--save-dataset', str(ds_path),
                ])
            self.assertEqual(rc, 0)
            sidecar = json.loads(ds_path.with_suffix('.pt.json').read_text(encoding='utf8'))
            col_cfg = sidecar['collectionConfig']
            self.assertEqual(set(col_cfg.keys()), set(DATASET_SEMANTIC_CONFIG_KEYS))
            self.assertIs(col_cfg['allow_concede'], True)
            self.assertIs(col_cfg['merge_zero_cost_retreat'], False)

            # Loading with default stage1.json (allow_concede=False, merge_zero_cost_retreat=True) MUST fail
            with self.assertRaises(ValueError):
                bc_main(['--check', '--load-dataset', str(ds_path)])
            # Loading with the same omitted-optional config (or explicit effective defaults) MUST pass
            out_ok = io.StringIO()
            with contextlib.redirect_stdout(out_ok):
                self.assertEqual(bc_main(['--check', '--load-dataset', str(ds_path), '--config', str(omitted_cfg_path)]), 0)
            self.assertTrue(json.loads(out_ok.getvalue())['datasetValidated'])

            # 2) Tamper archive metadata: (a) missing allow_concede key, (b) missing collectionConfig altogether
            with zipfile.ZipFile(ds_path, 'r') as zf:
                with zf.open('payload.pt', 'r') as stream:
                    orig_payload = torch.load(stream, map_location='cpu', weights_only=False)

            for case_name, mutator in (
                ('missing_key', lambda m: m['collectionConfig'].pop('allow_concede', None)),
                ('missing_block', lambda m: m.pop('collectionConfig', None)),
            ):
                bad_ds = Path(directory) / f'legacy-{case_name}.pt'
                payload_copy = {
                    'metadata': json.loads(json.dumps(orig_payload['metadata'])),
                    'train': orig_payload['train'],
                    'val': orig_payload['val'],
                }
                mutator(payload_copy['metadata'])
                with zipfile.ZipFile(bad_ds, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
                    with zf.open('payload.pt', 'w') as stream:
                        torch.save(payload_copy, stream)
                for mode_flag in ('--check', '--train'):
                    out_dir = Path(directory) / f'reject-{case_name}-{mode_flag.lstrip("-")}'
                    extra = ['--output', str(out_dir)] if mode_flag == '--train' else []
                    with self.assertRaises(ValueError, msg=f'{mode_flag} must reject {case_name}'):
                        bc_main([mode_flag, '--load-dataset', str(bad_ds), '--config', str(omitted_cfg_path), *extra])
                    self.assertFalse(out_dir.exists())

    def test_bc_cosine_lr_end_anneals_smoothly_and_validates_bounds(self):
        with self.assertRaises(SystemExit):
            bc_main(['--check', '--lr', '0.001', '--lr-end', '0.002'])
        with self.assertRaises(SystemExit):
            bc_main(['--check', '--lr', '0.001', '--lr-end', '0'])
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / 'bc-cosine'
            with contextlib.redirect_stdout(io.StringIO()):
                rc = bc_main([
                    '--train', '--games', '2', '--epochs', '4', '--batch-size', '32',
                    '--lr', '0.001', '--lr-end', '0.0001',
                    '--seed', '1234', '--output', str(out_dir),
                ])
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertAlmostEqual(manifest['bcConfig']['lr'], 0.001, places=8)
            self.assertAlmostEqual(manifest['bcConfig']['lr_end'], 0.0001, places=8)
            rows = [json.loads(line) for line in (out_dir / 'metrics.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
            self.assertEqual(len(rows), 4)
            lrs = [r['lr'] for r in rows]
            self.assertTrue(all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1)), f'Expected monotonic LR decay, got {lrs}')
            self.assertAlmostEqual(lrs[-1], 0.0001, places=6)


if __name__ == '__main__':
    unittest.main()
