"""Tests for lightweight Entity/Set Attention architecture and full pipeline compatibility."""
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

from training.bc_ppo import main as bc_main
from training.evaluate_ppo import main as eval_main
from training.pokemon_env import PokemonEnv
from training.ppo_inference import PPOInferenceService
from training.rl.architectures import (
    EntityAttentionPolicyNetwork,
    architecture_summary,
    benchmark_inference_speed,
    build_policy_network,
)
from training.rl.checkpoint import load_checkpoint
from training.rl.choices import ChoiceController
from training.rl.config import load_config, validate_config
from training.rl.encoding import Encoder
from training.rl.network import PolicyNetwork, collate
from training.rl.self_play import OpponentPool
from training.train_ppo import main as ppo_main


class EntityAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with PokemonEnv(size=1) as env:
            cls.catalog = env.catalog()
            cls.encoder = Encoder(cls.catalog)
            p = env.reset(seed=20261216, decks=['preset-gholdengo', 'preset-dragapult'], first=0)
            cls.sample = cls.encoder.encode(p, ChoiceController(p, allow_concede=False))

    def test_fingerprints_unchanged_and_config_validation(self):
        self.assertTrue(self.catalog['coreFingerprint'].startswith('6e7d0a1e'))
        self.assertEqual(self.encoder.metadata['encoderVersion'], 8)
        self.assertEqual(Encoder(self.catalog, encoder_version=5).candidate_dim, 698)
        self.assertEqual(Encoder(self.catalog, encoder_version=7).candidate_dim, 717)
        cfg = load_config()
        self.assertEqual(architecture_summary(cfg)['architecture'], 'mlp')
        self.assertIsInstance(build_policy_network(self.encoder, cfg), PolicyNetwork)

        attn_cfg = dict(cfg, architecture='entity_attention', attn_dim=128, attn_heads=4, attn_layers=2)
        validate_config(attn_cfg)
        model = build_policy_network(self.encoder, attn_cfg)
        self.assertIsInstance(model, EntityAttentionPolicyNetwork)

        with self.assertRaises(ValueError):
            validate_config(dict(cfg, architecture='unknown_arch'))
        with self.assertRaises(ValueError):
            validate_config(dict(cfg, architecture='entity_attention', attn_dim=130, attn_heads=4))

    def test_empty_slot_masking_invariance_and_all_empty_finite_gradients(self):
        torch.manual_seed(7)
        model = EntityAttentionPolicyNetwork(self.encoder, hidden=64, embedding=16, attn_dim=64, attn_heads=4, attn_layers=2)
        model.eval()

        base_batch = collate([self.sample], 'cpu')
        with torch.no_grad():
            dist0, val0 = model(base_batch)

        # Mutate ONLY features inside strictly empty slots (board_valid=False, recent_valid=False, pending_valid=False)
        perturbed = {k: v.clone() for k, v in base_batch.items()}
        empty_board = (perturbed['board'][0, :, 0] < 0.5) & (perturbed['board_cards'][0] == 0)
        self.assertTrue(bool(empty_board.any()), 'Expected empty bench slots in initial state')
        perturbed['board'][0, empty_board, 1:] = 999.0
        perturbed['board_tools'][0, empty_board] = 1
        perturbed['board_energy'][0, empty_board, 1] = 5.0

        empty_recent = perturbed['recent_features'][0, :, 0] < 0.5
        self.assertTrue(bool(empty_recent.any()), 'Expected empty recent slots in initial state')
        perturbed['recent_features'][0, empty_recent, 1:] = -123.0
        perturbed['recent_cards'][0, empty_recent] = 2

        # Root decision has pending_valid == False
        self.assertLess(float(perturbed['pending_features'][0, 13]), 0.5)
        perturbed['pending_features'][0, :13] = 77.0

        with torch.no_grad():
            dist1, val1 = model(perturbed)

        self.assertTrue(torch.allclose(dist0.probs, dist1.probs, atol=1e-6), 'Empty slots must not affect policy probs')
        self.assertTrue(torch.allclose(val0, val1, atol=1e-6), 'Empty slots must not affect critic value')

        # Extreme synthetic case: EVERY board/bag/pending/recent slot empty -> still finite forward & backward!
        model.train()
        all_empty = {k: v.clone() for k, v in base_batch.items()}
        all_empty['board_cards'].zero_()
        all_empty['board_tools'].zero_()
        all_empty['board_energy'].zero_()
        all_empty['board'].zero_()
        all_empty['bags'].zero_()
        all_empty['pending_cards'].zero_()
        all_empty['pending_features'].zero_()
        all_empty['recent_cards'].zero_()
        all_empty['recent_features'].zero_()
        dist_e, val_e = model(all_empty)
        self.assertTrue(bool(torch.isfinite(dist_e.probs).all()))
        self.assertTrue(bool(torch.isfinite(val_e).all()))
        loss = -dist_e.log_prob(torch.zeros(1, dtype=torch.long)).mean() + val_e.pow(2).mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(bool(torch.isfinite(param.grad).all()), f'Non-finite grad in {name}')

    def test_preserves_recent_pending_and_own_opp_zone_identity(self):
        torch.manual_seed(11)
        model = EntityAttentionPolicyNetwork(self.encoder, hidden=64, embedding=16, attn_dim=64, attn_heads=4, attn_layers=2)
        model.eval()
        base = collate([self.sample], 'cpu')
        with torch.no_grad():
            d0, v0 = model(base)

        # 1) Adding a valid recent event MUST affect representation
        with_recent = {k: v.clone() for k, v in base.items()}
        with_recent['recent_features'][0, -1, 0] = 1.0
        with_recent['recent_features'][0, -1, 1] = 1.0
        with_recent['recent_cards'][0, -1, 0] = 3
        with torch.no_grad():
            d_rec, v_rec = model(with_recent)
        self.assertFalse(torch.allclose(d0.probs, d_rec.probs, atol=1e-5) and torch.allclose(v0, v_rec, atol=1e-5))

        # 2) Adding a valid pending choice MUST affect representation
        with_pending = {k: v.clone() for k, v in base.items()}
        with_pending['pending_features'][0, 13] = 1.0
        with_pending['pending_features'][0, 0] = 1.0
        with_pending['pending_cards'][0, 0] = 5
        with torch.no_grad():
            d_pen, v_pen = model(with_pending)
        self.assertFalse(torch.allclose(d0.probs, d_pen.probs, atol=1e-5) and torch.allclose(v0, v_pen, atol=1e-5))

        # 3) Moving an identical board token from own bench (slot 2) to opp bench (slot 11) MUST change output
        own_bench = {k: v.clone() for k, v in base.items()}
        opp_bench = {k: v.clone() for k, v in base.items()}
        # Clear all board slots first, then place identical features at slot 2 vs slot 11
        for b in (own_bench, opp_bench):
            b['board_cards'].zero_()
            b['board_tools'].zero_()
            b['board_energy'].zero_()
            b['board'].zero_()
        own_bench['board_cards'][0, 2] = 7
        own_bench['board'][0, 2, 0] = 1.0
        opp_bench['board_cards'][0, 11] = 7
        opp_bench['board'][0, 11, 0] = 1.0
        with torch.no_grad():
            d_own, v_own = model(own_bench)
            d_opp, v_opp = model(opp_bench)
        self.assertFalse(torch.allclose(d_own.probs, d_opp.probs, atol=1e-5) and torch.allclose(v_own, v_opp, atol=1e-5))

    def test_end_to_end_bc_eval_ppo_inference_and_self_play_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            ds_path = Path(directory) / 'frozen-4g.pt'
            out_attn = Path(directory) / 'attn-zero'
            out_mlp = Path(directory) / 'mlp-zero'

            # 1) Collect frozen dataset once
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bc_main([
                    '--collect-only', '--source', 'fallback', '--games', '4',
                    '--seed', '505', '--val-fraction', '0.25',
                    '--save-dataset', str(ds_path),
                ])
            self.assertEqual(rc, 0)
            sha = json.loads(buf.getvalue().strip().splitlines()[-1])['datasetSha256']

            # 2) --check with --arch entity_attention validates dataset, creates no optimizer, reports latency & params
            chk_out = io.StringIO()
            with patch('training.rl.bc.torch.optim.AdamW', side_effect=AssertionError('optimizer in --check')), \
                    contextlib.redirect_stdout(chk_out):
                rc = bc_main([
                    '--check', '--load-dataset', str(ds_path),
                    '--arch', 'entity_attention', '--attn-dim', '64', '--attn-heads', '4', '--attn-layers', '2',
                    '--card-embedding-init', 'zero', '--train-seed', '101',
                ])
            self.assertEqual(rc, 0)
            chk = json.loads(chk_out.getvalue())
            self.assertTrue(chk['datasetValidated'])
            self.assertEqual(chk['architecture'], 'entity_attention')
            self.assertEqual(chk['architectureConfig']['attnDim'], 64)
            self.assertGreater(chk['inferenceLatencyMs']['singleSampleMs'], 0.0)

            # 3) Train paired entity_attention (zero-init) and mlp (zero-init) on the SAME dataset
            for out_dir, extra_flags in (
                (out_attn, ['--arch', 'entity_attention', '--attn-dim', '64', '--attn-heads', '4', '--attn-layers', '2', '--hidden', '128']),
                (out_mlp, ['--arch', 'mlp', '--hidden', '64']),
            ):
                t_out = io.StringIO()
                with contextlib.redirect_stdout(t_out):
                    rc = bc_main([
                        '--train', '--load-dataset', str(ds_path),
                        '--card-embedding-init', 'zero', '--train-seed', '101',
                        '--epochs', '2', '--batch-size', '32', '--output', str(out_dir),
                        *extra_flags,
                    ])
                self.assertEqual(rc, 0)

            manifest = json.loads((out_attn / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['architecture'], 'entity_attention')
            self.assertEqual(manifest['datasetSha256'], sha)
            self.assertGreater(manifest['networkParameters'], 0)
            self.assertGreater(manifest['inferenceLatencyMs']['singleSampleMs'], 0.0)

            # Verify unseen card embeddings remain strictly 0.0 in zero-init entity_attention
            loaded_attn = load_checkpoint(out_attn / 'best.pt', self.encoder, evaluation_only=True)
            emb = loaded_attn['model']['card_embedding.weight']
            for unseen_key in ('gardevoir', 'ragingBolt', 'eeveeEx', 'sada'):
                self.assertTrue(bool(torch.all(emb[self.encoder.ids[unseen_key]] == 0.0)))
            seen_norm = max(float(emb[self.encoder.ids[k]].abs().max()) for k in ('grass', 'metal', 'dipplin', 'gholdengo'))
            self.assertGreater(seen_norm, 0.0)

            # 4) Read-only evaluate_ppo against fallback AND head-to-head vs MLP checkpoint!
            eval_out = Path(directory) / 'eval-attn-vs-mlp.json'
            e_buf = io.StringIO()
            with contextlib.redirect_stdout(e_buf):
                rc = eval_main([
                    '--checkpoint', str(out_attn / 'best.pt'),
                    '--opponent-checkpoint', str(out_mlp / 'best.pt'),
                    '--games-per-case', '1', '--seed', '2026', '--deterministic', '--no-trace',
                    '--output', str(eval_out),
                ])
            self.assertEqual(rc, 0)
            report = json.loads(eval_out.read_text(encoding='utf8'))
            self.assertEqual(report['architecture'], 'entity_attention')

            # 5) train_ppo --check --init-weights inherits entity_attention cleanly, rejects conflicting config
            p_buf = io.StringIO()
            with contextlib.redirect_stdout(p_buf):
                rc = ppo_main(['--check', '--init-weights', str(out_attn / 'best.pt')])
            self.assertEqual(rc, 0)
            p_info = json.loads(p_buf.getvalue())
            self.assertEqual(p_info['architecture'], 'entity_attention')
            self.assertTrue(p_info['initWeightsValidated'])

            bad_cfg_path = Path(directory) / 'mlp-only.json'
            bad_cfg_path.write_text(json.dumps(dict(load_config(), architecture='mlp')), encoding='utf8')
            with self.assertRaises(ValueError):
                ppo_main(['--check', '--config', str(bad_cfg_path), '--init-weights', str(out_attn / 'best.pt')])

            # 6) PPOInferenceService & OpponentPool load entity_attention cleanly
            engine = PPOInferenceService(out_attn / 'best.pt', deterministic=True)
            status = engine.init(self.catalog)
            self.assertTrue(status['available'])
            self.assertEqual(status['architecture'], 'entity_attention')

            pool = OpponentPool(self.encoder, loaded_attn['config'], device='cpu', max_size=2)
            pool.set_anchor(loaded_attn['model'])
            self.assertIsInstance(pool.anchor[1], EntityAttentionPolicyNetwork)

    def test_config_attn_precedence_independent_shuffle_and_architecture_fingerprint(self):
        from training.rl.architectures import architecture_fingerprint
        from training.rl.bc import BCSample, train_bc
        from training.rl.checkpoint import save_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            # 1) Config precedence: explicit CLI > --config > defaults
            cfg = dict(load_config(), architecture='entity_attention', attn_dim=64, attn_heads=2, attn_layers=1)
            cfg_path = Path(directory) / 'attn64.json'
            cfg_path.write_text(json.dumps(cfg), encoding='utf8')

            out_cfg = io.StringIO()
            with contextlib.redirect_stdout(out_cfg):
                self.assertEqual(bc_main(['--check', '--config', str(cfg_path)]), 0)
            info_cfg = json.loads(out_cfg.getvalue())
            self.assertEqual(info_cfg['architecture'], 'entity_attention')
            self.assertEqual(info_cfg['architectureConfig']['attnDim'], 64)
            self.assertEqual(info_cfg['architectureConfig']['attnHeads'], 2)
            self.assertEqual(info_cfg['architectureConfig']['attnLayers'], 1)
            self.assertEqual(info_cfg['architectureConfig']['architectureFingerprint'], architecture_fingerprint('entity_attention'))

            # Explicit CLI flag overrides ONLY that field while keeping remaining --config values
            out_cli = io.StringIO()
            with contextlib.redirect_stdout(out_cli):
                self.assertEqual(bc_main(['--check', '--config', str(cfg_path), '--attn-layers', '3']), 0)
            info_cli = json.loads(out_cli.getvalue())
            self.assertEqual(info_cli['architectureConfig']['attnDim'], 64)
            self.assertEqual(info_cli['architectureConfig']['attnHeads'], 2)
            self.assertEqual(info_cli['architectureConfig']['attnLayers'], 3)

            # 2) Same train_seed / shuffle_seed produces IDENTICAL minibatch order for MLP and EntityAttention
            samples = [
                BCSample(encoded=self.sample, action=0, value_target=float(i) / 10.0, is_root=True, transaction_id=f'tx-{i}', has_value=True)
                for i in range(12)
            ]
            orders = {}
            for arch_name, ctor in (
                ('mlp', lambda: PolicyNetwork(self.encoder, 64, 16)),
                ('entity_attention', lambda: EntityAttentionPolicyNetwork(self.encoder, hidden=64, embedding=16, attn_dim=64, attn_heads=2, attn_layers=1)),
            ):
                torch.manual_seed(101)
                model = ctor()  # Consumes different numbers of global RNG draws!
                recorded = []
                orig_randperm = torch.randperm

                def spy_randperm(n, *args, **kwargs):
                    perm = orig_randperm(n, *args, **kwargs)
                    recorded.append(perm.tolist())
                    return perm

                with patch('training.rl.bc.torch.randperm', side_effect=spy_randperm):
                    train_bc(model, samples, epochs=3, batch_size=4, learning_rate=1e-3, shuffle_seed=101)
                orders[arch_name] = recorded
            self.assertEqual(len(orders['mlp']), 3)
            self.assertEqual(orders['mlp'], orders['entity_attention'], 'MLP and EntityAttention must share identical shuffle order under same shuffle_seed')

            # 3) architectureFingerprint is saved for entity_attention and enforced on load (missing or mismatched rejected)
            attn_model = build_policy_network(self.encoder, cfg)
            opt = torch.optim.AdamW(attn_model.parameters(), lr=1e-3)
            ckpt_path = Path(directory) / 'attn.pt'
            save_checkpoint(ckpt_path, attn_model, opt, self.encoder, cfg, {'steps': 0, 'update': 0})

            raw = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            self.assertEqual(raw['architectureFingerprint'], architecture_fingerprint('entity_attention'))
            # Normal load passes
            load_checkpoint(ckpt_path, self.encoder, evaluation_only=True)
            load_checkpoint(ckpt_path, self.encoder, evaluation_only=False)

            # Missing or mismatched architectureFingerprint MUST fail in both eval and resume modes
            for bad_name, bad_val in (('missing', None), ('mismatch', 'deadbeef' * 8)):
                tampered = dict(raw)
                if bad_val is None:
                    tampered.pop('architectureFingerprint', None)
                else:
                    tampered['architectureFingerprint'] = bad_val
                bad_path = Path(directory) / f'attn-{bad_name}.pt'
                torch.save(tampered, bad_path)
                for eval_only in (True, False):
                    with self.assertRaises(ValueError, msg=f'load_checkpoint(evaluation_only={eval_only}) must reject {bad_name} architectureFingerprint'):
                        load_checkpoint(bad_path, self.encoder, evaluation_only=eval_only)

            # MLP checkpoint omits architectureFingerprint and continues loading cleanly
            mlp_cfg = load_config()
            mlp_model = build_policy_network(self.encoder, mlp_cfg)
            mlp_opt = torch.optim.AdamW(mlp_model.parameters(), lr=1e-3)
            mlp_path = Path(directory) / 'mlp.pt'
            save_checkpoint(mlp_path, mlp_model, mlp_opt, self.encoder, mlp_cfg, {'steps': 0, 'update': 0})
            mlp_raw = torch.load(mlp_path, map_location='cpu', weights_only=True)
            self.assertNotIn('architectureFingerprint', mlp_raw)
            load_checkpoint(mlp_path, self.encoder, evaluation_only=True)

    def test_cuda_device_resolution_high_env_limits_and_checkpoint_portability(self):
        from training.rl.checkpoint import move_optimizer_state, save_checkpoint
        from training.rl.config import resolve_device, validate_config
        from training.train_ppo import main as ppo_main

        # 1) resolve_device selects cuda first on 'auto' when CUDA is available, and raises when explicitly unavailable.
        with patch('torch.cuda.is_available', return_value=True):
            self.assertEqual(resolve_device('cuda'), 'cuda')
            self.assertEqual(resolve_device('auto'), 'cuda')
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(ValueError, 'CUDA is not available'):
                resolve_device('cuda')
            with patch('torch.backends.mps.is_available', return_value=False):
                self.assertEqual(resolve_device('auto'), 'cpu')

        # 2) Config accepts device='cuda', envs up to 64, and threads up to 32.
        cfg = dict(load_config(), device='cuda', envs=16, threads=16)
        validate_config(cfg)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg, envs=65))
        with self.assertRaises(ValueError):
            validate_config(dict(cfg, threads=33))

        # 3) train_ppo --check accepts --envs / --threads / --rollout-steps / --minibatch-size and reports cudaAvailable.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ppo_main(['--check', '--device', 'cpu', '--envs', '16', '--threads', '4', '--rollout-steps', '1024', '--minibatch-size', '256'])
        self.assertEqual(rc, 0)
        info = json.loads(out.getvalue())
        self.assertIn('cudaAvailable', info)
        self.assertEqual(info['device'], 'cpu')

        # 4) save_checkpoint writes portable CPU tensors and move_optimizer_state transfers state cleanly.
        model = build_policy_network(self.encoder, load_config())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        x = next(model.parameters())
        (x.sum()).backward()
        opt.step()
        with tempfile.TemporaryDirectory() as directory:
            ckpt_path = Path(directory) / 'portable.pt'
            save_checkpoint(ckpt_path, model, opt, self.encoder, load_config(), {'steps': 1, 'updates': 1})
            raw = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            for tensor in raw['model'].values():
                self.assertEqual(tensor.device.type, 'cpu')
            move_optimizer_state(opt, 'cpu')


if __name__ == '__main__':
    unittest.main()
