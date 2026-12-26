import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl import stage7
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.guarded_stage7 import guard_fingerprint
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    _select_root_candidates,
)
from training.rl.stage8 import load_checkpoint_network
from training.stage9_search_eval import build_match_schedule, run_benchmark_arm
from training.stage9_value_net import (
    VALUE_DATASET_VERSION,
    VALUE_NET_KIND,
    ValueSample,
    _compute_metrics_from_arrays,
    _stratified_subsample,
    load_value_network,
    split_value_episodes,
    validate_loaded_dataset,
)
import random


ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
CFG_PATH = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'


class Stage9ValueNetTests(unittest.TestCase):
    def test_episode_split_zero_leak_and_stratified_phases(self):
        episodes = []
        for ep in range(20):
            recs = [
                ValueSample(None, 1.0 if ep % 2 == 0 else 0.0, ep, 'preset-gardevoir', 'preset-fire', t,
                            'early' if t <= 3 else ('mid' if t <= 8 else 'late'), False)
                for t in range(1, 13)
            ]
            sub = _stratified_subsample(recs, 6, random.Random(ep))
            phases = {r.phase_bucket for r in sub}
            self.assertEqual(phases, {'early', 'mid', 'late'}, 'Stratified subsample must cover early/mid/late')
            episodes.append({'index': ep, 'samples': sub})

        tr, va = split_value_episodes(episodes, val_fraction=0.15)
        tr_eps = {s.episode_index for s in tr}
        va_eps = {s.episode_index for s in va}
        self.assertTrue(len(tr_eps) > 0 and len(va_eps) > 0)
        self.assertEqual(tr_eps & va_eps, set(), 'Train and val MUST NOT share any episode_index')

        # Codex Regression #1: truncated empty ep 0 + valid ep 1 must NEVER duplicate ep 1 into both train and val!
        tr_edge, va_edge = split_value_episodes([
            {'index': 0, 'samples': []},
            {'index': 1, 'samples': [ValueSample(None, 1.0, 1, 'preset-fire', 'preset-joltik', 4, 'mid', False)]},
        ], val_fraction=0.10)
        self.assertEqual({s.episode_index for s in tr_edge} & {s.episode_index for s in va_edge}, set())

        # Codex Regression #2: validate_loaded_dataset rejects corrupt version & encoder metadata & overlapping splits!
        dummy_enc = SimpleNamespace(metadata={'layoutFingerprint': 'good_fp'})
        sample0 = ValueSample(None, 1.0, 0, 'preset-fire', 'preset-joltik', 4, 'mid', False)
        sample1 = ValueSample(None, 0.0, 1, 'preset-fire', 'preset-joltik', 4, 'mid', False)
        with self.assertRaises(ValueError):
            validate_loaded_dataset({'version': -123, 'encoder': dummy_enc.metadata, 'train': [sample0], 'val': [sample1]}, dummy_enc)
        with self.assertRaises(ValueError):
            validate_loaded_dataset({'version': VALUE_DATASET_VERSION, 'encoder': {'layoutFingerprint': 'bad'}, 'train': [sample0], 'val': [sample1]}, dummy_enc)
        with self.assertRaises(ValueError):
            validate_loaded_dataset({'version': VALUE_DATASET_VERSION, 'encoder': dummy_enc.metadata, 'train': [sample0], 'val': [sample0]}, dummy_enc)

    def test_metrics_calibration_and_retreat_candidate_selection(self):
        probs = np.array([0.9, 0.8, 0.2, 0.1, 0.5], dtype=np.float64)
        targets = np.array([1.0, 1.0, 0.0, 0.0, 0.5], dtype=np.float64)
        m = _compute_metrics_from_arrays(probs, targets)
        self.assertAlmostEqual(m['sign_acc'], 1.0)
        self.assertGreater(m['corr'], 0.95)
        self.assertLess(m['mse_v'], 0.1)
        self.assertGreaterEqual(m['ece'], 0.0)

        # Codex ⑤: generic `always_include_retreat=True` adds low-prior legal retreat alongside attack & end
        pkt = {
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}},
                    {'action': {'type': 'play', 'id': 'c1'}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                    {'action': {'type': 'end'}},
                    {'action': {'type': 'retreat'}},
                ],
            }
        }
        enc = SimpleNamespace(mask=np.array([True] * 5, dtype=bool))
        prior = np.array([0.45, 0.40, 0.10, 0.049, 0.001], dtype=np.float32)
        chosen = _select_root_candidates(
            pkt, enc, prior,
            SearchConfig(top_k=2, always_include_attack_and_end=True, always_include_retreat=True),
        )
        self.assertIn(2, chosen)
        self.assertIn(3, chosen)
        self.assertIn(4, chosen, 'always_include_retreat must include low-prior legal retreat')

        # Codex Regression #4: 99.7% attack prior on damaged Active with legal retreat must NOT skip when always_include_retreat=True!
        pkt_damaged = {
            'player': 0,
            'observation': {'state': {'players': [{'active': {'damage': 120}}, {'active': {'damage': 0}}]}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                    {'action': {'type': 'retreat'}},
                    {'action': {'type': 'end'}},
                ],
            },
        }
        chosen_dmg = _select_root_candidates(
            pkt_damaged,
            SimpleNamespace(mask=np.array([True, True, True], dtype=bool)),
            np.array([0.997, 0.002, 0.001], dtype=np.float32),
            SearchConfig(top_k=2, skip_prior_threshold=0.85, always_include_retreat=True),
        )
        self.assertIn(0, chosen_dmg)
        self.assertIn(1, chosen_dmg, 'Damaged active with legal retreat must bypass high-confidence skip when always_include_retreat=True')

    def test_leaf_evaluation_passes_live_history_to_encoder(self):
        # Codex ③ regression: leaf evaluation MUST pass non-None live session history into encoder.encode!
        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=160, max_turns=30) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=160, max_turns=30) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            pkt = env.reset(seed=202619, decks=['preset-joltik', 'preset-fire'], first=0)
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

            seen_histories = []
            orig_encode = encoder.encode
            def spy_encode(p, controller=None, history=None):
                seen_histories.append(history)
                return orig_encode(p, controller, history)
            encoder.encode = spy_encode

            from training.rl.choices import ChoiceController
            enc = orig_encode(pkt, ChoiceController(pkt, allow_concede=False))
            with torch.no_grad():
                from training.rl.network import collate
                dist, val = model(collate([enc], 'cpu'))
                probs = dist.probs[0].cpu().numpy()
                rv = float(val[0].item())

            searcher = GumbelISSearcher(
                encoder, model, 'cpu',
                SearchConfig(worlds=1, top_k=2, turn_horizon=1, max_sim_steps=6, skip_prior_threshold=0.999),
            )
            res = searcher.search_one(SearchRequest(
                game_id='h0', packet=pkt, encoded=enc, prior_probs=probs,
                root_value=rv, search_env=senv, seed=77,
            ))
            self.assertTrue(res.searched)
            self.assertTrue(len(seen_histories) > 0)
            self.assertTrue(all(h is not None for h in seen_histories), 'Every leaf & rollout encode MUST pass live session history')

    def test_end_to_end_value_net_train_load_and_decoupled_search(self):
        self.assertTrue(CKPT.exists(), f'Missing checkpoint {CKPT}')
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'val_run'
            cmd = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--games', '4',
                '--envs', '1',
                '--epochs', '2',
                '--batch-size', '16',
                '--samples-per-game', '6',
                '--explore-ratio', '0.5',
                '--device', 'cpu',
                '--output', str(out_dir),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
            self.assertTrue((out_dir / 'best.pt').exists())
            self.assertTrue((out_dir / 'dataset.pt').exists())
            self.assertTrue((out_dir / 'manifest.json').exists())
            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['mode'], VALUE_NET_KIND)
            self.assertIn('byPhase', manifest['valDetailed'])
            self.assertIn('byDeck', manifest['valDetailed'])

            # Load standalone ValueNet & run decoupled search with envs=1 vs envs=2 exact reproducibility!
            cfg = load_config(str(CFG_PATH))
            search_cfg = SearchConfig(
                worlds=2, top_k=2, turn_horizon=1, max_sim_steps=10,
                skip_prior_threshold=0.90, search_choices=True, choice_top_k=2, choice_skip_prior_threshold=0.95,
            )

            def run_decoupled(n_envs):
                env_cls = ParallelPokemonEnv if n_envs > 1 else PokemonEnv
                with env_cls(size=n_envs, max_steps=100, max_turns=20) as env:
                    catalog = env.catalog()
                    encoder = Encoder(catalog)
                    self.assertEqual(
                        encoder.metadata['layoutFingerprint'],
                        '9dffc9baeeba7cd0a69d4a9f66dcfc2c45fd93d875807419a7116bbe4ca3c1e3',
                    )
                    self.assertTrue(bool(guard_fingerprint()))
                    stage7.bind_plan(cfg, catalog)
                    curriculum = stage7.Curriculum(cfg, catalog)
                    policy_model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
                    val_fn, _, val_kind = load_value_network(str(out_dir / 'best.pt'), encoder, 'cpu')
                    self.assertEqual(val_kind, VALUE_NET_KIND)
                    specs = build_match_schedule(
                        curriculum, learner_decks=['preset-joltik'], opponent_decks=['preset-fire'],
                        games_per_deck=2, seed=919501,
                    )
                    return run_benchmark_arm(
                        env=env, encoder=encoder, learner_model=policy_model, opp_model=policy_model,
                        curriculum=curriculum, cfg=cfg, specs=specs, device='cpu',
                        use_search=True, search_cfg=search_cfg, use_cancel_guard=False,
                        custom_deck_file=cfg['stage7']['deck_file'], value_eval_fn=val_fn,
                        progress_every=0, label='decoupled',
                    )

            r1 = run_decoupled(1)
            r2 = run_decoupled(2)
            sig = lambda rep: [(e['index'], e['winner'], e['steps'], e['reason']) for e in rep['episodes']]
            self.assertEqual(sig(r1), sig(r2), 'Decoupled ValueNet search MUST be identical across envs=1 vs envs=2')
            self.assertEqual(r1['summary']['searchStats']['failedBranches'], 0)
            self.assertGreater(r1['summary']['searchStats']['searchedDecisions'], 0)

    def test_multiprocess_value_collection_zero_overlap(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'val-mp'
            cmd = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--games', '6',
                '--workers', '2',
                '--envs-per-worker', '2',
                '--epochs', '1',
                '--batch-size', '32',
                '--seed', '919777',
                '--output', str(out_dir),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'mp value_net failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
            self.assertTrue((out_dir / 'best.pt').exists())
            self.assertTrue((out_dir / 'dataset.pt').exists())
            self.assertFalse((out_dir / '.shards').exists())
            manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(manifest['dataset']['games'], 6)
            self.assertEqual(manifest['dataset']['workers'], 2)
            # Also verify --load-dataset validates & reuses the multiprocess dataset with zero overlap!
            out_dir2 = Path(tmp) / 'val-mp-reuse'
            cmd2 = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--load-dataset', str(out_dir / 'dataset.pt'),
                '--epochs', '1',
                '--batch-size', '32',
                '--output', str(out_dir2),
            ]
            proc2 = subprocess.run(cmd2, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc2.returncode, 0, f'mp reuse failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}')
            self.assertTrue((out_dir2 / 'best.pt').exists())

            # Verify --merge-datasets without --load-dataset validates paths upfront (NEVER silently ignored!)
            bad_proc = subprocess.run([
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--games', '2',
                '--workers', '1',
                '--envs', '1',
                '--merge-datasets', str(Path(tmp) / 'does-not-exist.pt'),
                '--epochs', '1',
                '--output', str(Path(tmp) / 'val-bad-merge'),
            ], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertNotEqual(bad_proc.returncode, 0, 'Nonexistent --merge-datasets must fail even without --load-dataset')

            # Collect a second distinct dataset (different seed) so we can verify real cross-dataset merge + duplicate dedup!
            out_dir_b = Path(tmp) / 'val-mp-b'
            proc_b = subprocess.run([
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--device', 'cpu',
                '--games', '4',
                '--workers', '1',
                '--envs', '2',
                '--epochs', '1',
                '--batch-size', '32',
                '--seed', '919888',
                '--output', str(out_dir_b),
            ], cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc_b.returncode, 0, f'second dataset collect failed:\n{proc_b.stderr}')

            # Verify Stage 9.3b ValueNet V3 pipeline: --load-dataset + --merge-datasets (distinct + duplicate) + --primary-repeat + --warm-start-value
            out_dir3 = Path(tmp) / 'val-v3-merged'
            cmd3 = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(CFG_PATH),
                '--policy-checkpoint', str(CKPT),
                '--warm-start-value', str(out_dir / 'best.pt'),
                '--device', 'cpu',
                '--load-dataset', str(out_dir / 'dataset.pt'),
                '--merge-datasets', str(out_dir_b / 'dataset.pt'), str(out_dir / 'dataset.pt'),
                '--merge-max-samples', '16',
                '--primary-repeat', '2',
                '--epochs', '1',
                '--batch-size', '32',
                '--lr', '1e-4',
                '--output', str(out_dir3),
            ]
            proc3 = subprocess.run(cmd3, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc3.returncode, 0, f'v3 merge failed:\nSTDOUT:\n{proc3.stdout}\nSTDERR:\n{proc3.stderr}')
            self.assertTrue((out_dir3 / 'best.pt').exists())
            m3 = json.loads((out_dir3 / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(m3['warmStartValue'], str((out_dir / 'best.pt').resolve()))
            self.assertEqual(m3['dataset']['primaryRepeat'], 2)
            self.assertGreater(m3['dataset']['dedupDroppedMergedTrain'], 0, 'Duplicate merged samples must be deduplicated')
            self.assertIn('extraValMetrics', m3)
            self.assertGreater(len(m3['extraValMetrics']), 0)
            first_ev = next(iter(m3['extraValMetrics'].values()))
            self.assertGreater(first_ev['samples'], 0)
            self.assertGreater(m3['dataset']['totalMergedTrainSamples'], m3['dataset']['trainSamples'])


if __name__ == '__main__':
    unittest.main()
