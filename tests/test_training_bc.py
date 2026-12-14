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
from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl.bc import (
    BCSample, bc_episode_seed, bc_lineup, collect_fallback_demos,
    evaluate_bc_dataset, split_episodes, train_bc,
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


if __name__ == '__main__':
    unittest.main()
