from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from contextlib import redirect_stdout
import torch
from training import evaluate_ppo, train_ppo
from training.diagnose_human_game import diagnose_checkpoint, load_reconstructed
from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl.checkpoint import save_checkpoint
from training.rl.config import load_config, validate_config
from training.rl.encoding import Encoder
from training.rl.network import PolicyNetwork
from training.rl.ppo import PPO
from training.rl.self_play import (
    OpponentPool,
    SelfPlayCollector,
    evaluate_head_to_head,
    mixed_lineup,
    parse_opponent_mix,
    scheduled_opponent,
    summarize_by_opponent,
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestSelfPlayAndDiagnostics(unittest.TestCase):
    def test_opponent_mix_parsing_and_balanced_schedule(self):
        mix = parse_opponent_mix('self_play=0.5,fallback=0.4,random=0.1')
        self.assertAlmostEqual(mix['self_play'], 0.5)
        self.assertAlmostEqual(mix['fallback'], 0.4)
        self.assertAlmostEqual(mix['random'], 0.1)
        counts = Counter(scheduled_opponent(k, mix) for k in range(10))
        self.assertEqual(counts, {'self_play': 5, 'fallback': 4, 'random': 1})

        # Across 80 episodes (10 cycles x 8 cases), every (deck, seat, first) case has exact 5:4:1 mix.
        per_case = {}
        for idx in range(80):
            spec = mixed_lineup(idx, seed=42, mix=mix)
            key = (spec['decks'][spec['learner']], spec['learner'], spec['first'])
            per_case.setdefault(key, Counter())[spec['opponent']] += 1
        self.assertEqual(len(per_case), 8)
        for key, dist in per_case.items():
            self.assertEqual(dist, {'self_play': 5, 'fallback': 4, 'random': 1}, key)

        with self.assertRaises(ValueError):
            parse_opponent_mix('unknown=1.0')
        with self.assertRaises(ValueError):
            parse_opponent_mix('self_play=0,fallback=0,random=0')

    def test_opponent_pool_anchor_eviction_and_sampling(self):
        with PokemonEnv(size=1, max_steps=20, max_turns=10) as env:
            encoder = Encoder(env.catalog())
        cfg = load_config()
        model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
        pool = OpponentPool(encoder, cfg, max_size=3, latest_prob=1.0)
        pool.set_anchor(model.state_dict(), label='init')
        pool.add_snapshot(model.state_dict(), label='u10')
        pool.add_snapshot(model.state_dict(), label='u20')
        pool.add_snapshot(model.state_dict(), label='u30')
        labels = [label for label, _ in pool.entries()]
        # Anchor is always preserved; oldest non-anchor snapshot u10 is evicted.
        self.assertEqual(labels, ['init', 'u20', 'u30'])
        for _, net in pool.entries():
            self.assertFalse(net.training)
            self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        label, _ = pool.sample(random.Random(1))
        self.assertEqual(label, 'u30')

    def test_self_play_collector_and_head_to_head_eval(self):
        cfg = load_config()
        cfg.update(
            envs=2,
            max_steps=40,
            max_turns=12,
            rollout_steps=32,
            minibatch_size=8,
            epochs=2,
            learning_rate=1e-4,
            opponent_mix={'self_play': 0.5, 'fallback': 0.4, 'random': 0.1},
            self_play_pool_size=4,
            self_play_snapshot_every=1,
        )
        validate_config(cfg)
        with ParallelPokemonEnv(size=2, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            encoder = Encoder(env.catalog())
            model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
            pool = OpponentPool(encoder, cfg, max_size=cfg['self_play_pool_size'])
            pool.set_anchor(model.state_dict(), label='init')
            collector = SelfPlayCollector(env, encoder, model, cfg, pool, episode_index=0)
            records, episodes = collector.collect(target_steps=32)
            self.assertGreaterEqual(len(records), 32)
            self.assertGreater(len(episodes), 0)
            opps = {e['opponent'] for e in episodes}
            self.assertIn('self_play', opps)
            by_opp = summarize_by_opponent(episodes)
            self.assertIn('self_play', by_opp)

            # Verify PPO update works cleanly on mixed self-play transitions.
            ppo = PPO(model, cfg)
            metrics = ppo.update(records)
            self.assertIn('policy_loss', metrics)

        with PokemonEnv(size=1, max_steps=30, max_turns=10) as eval_env:
            h2h = evaluate_head_to_head(
                eval_env, encoder, model, cfg, encoder, pool.anchor[1], cfg,
                games_per_case=1, seed=99, deterministic=True, opponent_label='anchor:init',
            )
            self.assertEqual(h2h['summary']['games'], 8)
            self.assertEqual(set(h2h['byDeck'].keys()), {'preset-festival', 'preset-gholdengo'})

    def test_cli_check_and_head_to_head_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_a = Path(tmp) / 'a.pt'
            ckpt_b = Path(tmp) / 'b.pt'
            out_json = Path(tmp) / 'h2h.json'
            cfg = load_config()
            cfg['max_steps'] = 24
            cfg['max_turns'] = 8
            with PokemonEnv(size=1, max_steps=24, max_turns=8) as env:
                encoder = Encoder(env.catalog())
                model_a = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                model_b = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(model_a.parameters(), lr=1e-4)
                save_checkpoint(ckpt_a, model_a, opt, encoder, cfg, {'steps': 100, 'updates': 1})
                save_checkpoint(ckpt_b, model_b, opt, encoder, cfg, {'steps': 50, 'updates': 1})
            hash_a = sha256_file(ckpt_a)
            hash_b = sha256_file(ckpt_b)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = train_ppo.main([
                    '--check',
                    '--init-weights', str(ckpt_a),
                    '--lr', '0.0001',
                    '--opponent-mix', 'self_play=0.5,fallback=0.4,random=0.1',
                ])
            self.assertEqual(rc, 0)
            check_out = json.loads(buf.getvalue().strip())
            self.assertEqual(check_out['mode'], 'check_only')
            self.assertFalse(check_out['optimizerCreated'])
            self.assertFalse(check_out['trainingStarted'])
            self.assertTrue(check_out['selfPlayEnabled'])
            self.assertAlmostEqual(check_out['learningRate'], 1e-4)
            self.assertEqual(check_out['layoutFingerprint'], encoder.metadata['layoutFingerprint'])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = evaluate_ppo.main([
                    '--checkpoint', str(ckpt_a),
                    '--opponent-checkpoint', str(ckpt_b),
                    '--games-per-case', '1',
                    '--deterministic',
                    '--no-trace',
                    '--output', str(out_json),
                ])
            self.assertEqual(rc2, 0)
            self.assertTrue(out_json.is_file())
            report = json.loads(out_json.read_text(encoding='utf8'))
            self.assertEqual(report['summary']['games'], 8)
            self.assertEqual(sha256_file(ckpt_a), hash_a)
            self.assertEqual(sha256_file(ckpt_b), hash_b)

    def test_self_play_resume_preserves_anchor_pool_and_rng_and_checks_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_ckpt = tmp_path / 'init.pt'
            cfg_file = tmp_path / 'cfg.json'
            run_dir = tmp_path / 'sp-run'

            cfg = load_config()
            cfg.update(
                envs=1,
                max_steps=20,
                max_turns=8,
                rollout_steps=8,
                minibatch_size=4,
                epochs=1,
                eval_every=0,
                checkpoint_every=25,
                total_steps=16,
                learning_rate=1e-4,
                opponent_mix={'self_play': 0.5, 'fallback': 0.4, 'random': 0.1},
                self_play_pool_size=4,
                self_play_snapshot_every=1,
            )
            cfg_file.write_text(json.dumps(cfg), encoding='utf8')
            with PokemonEnv(size=1, max_steps=20, max_turns=8) as env:
                encoder = Encoder(env.catalog())
                base_model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(base_model.parameters(), lr=1e-4)
                save_checkpoint(init_ckpt, base_model, opt, encoder, cfg, {'steps': 100, 'updates': 1})

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = train_ppo.main([
                    '--train',
                    '--config', str(cfg_file),
                    '--init-weights', str(init_ckpt),
                    '--output', str(run_dir),
                    '--total-steps', '12',
                ])
            self.assertEqual(rc1, 0)
            manifest1 = json.loads((run_dir / 'manifest.json').read_text(encoding='utf8'))
            pool_state1 = json.loads((run_dir / 'self_play_pool' / 'pool_state.json').read_text(encoding='utf8'))
            self.assertEqual(manifest1['initWeights'], str(init_ckpt.resolve()))
            self.assertTrue(manifest1['selfPlayAnchorSha256'])
            self.assertEqual(pool_state1['anchor']['sha256'], manifest1['selfPlayAnchorSha256'])
            self.assertGreaterEqual(len(pool_state1['snapshots']), 1)
            self.assertIsNotNone(pool_state1['collectorRngState'])
            # Verify pool snapshots persisted even though checkpoint_every=25 didn't write checkpoints/ yet.
            snap_count_before = len(pool_state1['snapshots'])

            # Resume the exact run and verify initWeights, anchor sha256, and pool snapshots are preserved.
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = train_ppo.main([
                    '--train',
                    '--resume', str(run_dir / 'latest.pt'),
                    '--total-steps', '24',
                ])
            self.assertEqual(rc2, 0)
            manifest2 = json.loads((run_dir / 'manifest.json').read_text(encoding='utf8'))
            pool_state2 = json.loads((run_dir / 'self_play_pool' / 'pool_state.json').read_text(encoding='utf8'))
            self.assertEqual(manifest2['initWeights'], str(init_ckpt.resolve()))
            self.assertEqual(manifest2['selfPlayAnchorSha256'], manifest1['selfPlayAnchorSha256'])
            self.assertEqual(pool_state2['anchor']['sha256'], manifest1['selfPlayAnchorSha256'])
            self.assertGreater(len(pool_state2['snapshots']), snap_count_before)

            # Tampering with anchor.pt must fail closed on resume.
            other_model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
            torch.save({'model': other_model.state_dict(), 'sha256': 'forged'}, run_dir / 'self_play_pool' / 'anchor.pt')
            with self.assertRaisesRegex(ValueError, 'checksum|mismatch'):
                train_ppo.main(['--train', '--resume', str(run_dir / 'latest.pt'), '--total-steps', '32'])

    def test_resume_from_earlier_historical_checkpoint_uses_its_bound_pool_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_ckpt = tmp_path / 'init.pt'
            cfg_file = tmp_path / 'cfg.json'
            run_dir = tmp_path / 'sp-hist'

            cfg = load_config()
            cfg.update(
                envs=1,
                max_steps=16,
                max_turns=6,
                rollout_steps=6,
                minibatch_size=4,
                epochs=1,
                eval_every=0,
                checkpoint_every=1,
                total_steps=24,
                learning_rate=1e-4,
                opponent_mix={'self_play': 0.5, 'fallback': 0.4, 'random': 0.1},
                self_play_pool_size=2,  # anchor + 1 newest snapshot -> forces eviction across updates
                self_play_snapshot_every=1,
            )
            cfg_file.write_text(json.dumps(cfg), encoding='utf8')
            with PokemonEnv(size=1, max_steps=16, max_turns=6) as env:
                encoder = Encoder(env.catalog())
                base_model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(base_model.parameters(), lr=1e-4)
                save_checkpoint(init_ckpt, base_model, opt, encoder, cfg, {'steps': 50, 'updates': 1})

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = train_ppo.main([
                    '--train',
                    '--config', str(cfg_file),
                    '--init-weights', str(init_ckpt),
                    '--output', str(run_dir),
                    '--total-steps', '24',
                ])
            self.assertEqual(rc1, 0)

            ckpts = sorted((run_dir / 'checkpoints').glob('*.pt'))
            self.assertGreaterEqual(len(ckpts), 3, ckpts)
            earliest = ckpts[0]
            earliest_data = torch.load(earliest, map_location='cpu', weights_only=True)
            latest_data = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            earliest_pool = earliest_data['progress']['selfPlayPool']
            latest_pool = latest_data['progress']['selfPlayPool']
            self.assertNotEqual(earliest_pool['snapshots'][0]['file'], latest_pool['snapshots'][0]['file'])
            # Earliest snapshot file must still exist on disk because earliest checkpoint references it!
            self.assertTrue((run_dir / 'self_play_pool' / earliest_pool['snapshots'][0]['file']).is_file())

            # Even if shared pool_state.json is at latest (or stale/corrupted), resuming earliest checkpoint
            # binds strictly to earliest checkpoint's own progress['selfPlayPool']!
            (run_dir / 'self_play_pool' / 'pool_state.json').write_text('{"corrupt": true}', encoding='utf8')
            target_after = earliest_data['progress']['steps'] + 6
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = train_ppo.main([
                    '--train',
                    '--resume', str(earliest),
                    '--total-steps', str(target_after),
                ])
            self.assertEqual(rc2, 0)
            resumed_latest = torch.load(run_dir / 'latest.pt', map_location='cpu', weights_only=True)
            resumed_pool = resumed_latest['progress']['selfPlayPool']
            self.assertEqual(resumed_pool['anchor']['sha256'], earliest_pool['anchor']['sha256'])
            self.assertEqual(resumed_pool['steps'], resumed_latest['progress']['steps'])
            self.assertEqual(resumed_pool['updates'], earliest_data['progress']['updates'] + 1)

            # Mismatched steps inside selfPlayPool must fail closed.
            bad_ckpt = run_dir / 'checkpoints' / '000000001.pt'
            bad_data = torch.load(earliest, map_location='cpu', weights_only=True)
            bad_data['progress']['selfPlayPool']['steps'] = 999999
            torch.save(bad_data, bad_ckpt)
            with self.assertRaisesRegex(ValueError, 'steps.*do not match'):
                train_ppo.main(['--train', '--resume', str(bad_ckpt), '--total-steps', '100'])

    def test_human_game_diagnostic_read_only_if_present(self):
        repo_root = Path(__file__).resolve().parents[1]
        jsonl = repo_root / 'battles-training-2026-12-14.jsonl'
        ckpt = repo_root.parent / 'pokemon-training' / 'stage1-v5-bc-to-ppo-a3' / 'latest.pt'
        if not jsonl.is_file() or not ckpt.is_file():
            self.skipTest('Human battle JSONL or trained Stage-1 checkpoint not present')
        before = sha256_file(ckpt)
        catalog, events = load_reconstructed(jsonl, seat=1)
        report = diagnose_checkpoint(ckpt, catalog, events, deterministic=True, return_history=True)
        self.assertEqual(report['summary']['decisions'], 67)
        self.assertGreater(report['summary']['agreementWithRecorded'], 0.94)
        # Verify ready and all settled events transitioned to completed (no stuck pending/submitted events).
        final_events = report['finalHistory']['events']
        self.assertTrue(all(ev['status'] in ('completed', 'internal') for ev in final_events), final_events)
        self.assertEqual(report['finalHistory']['pendingTransactions'], [])
        # Verify seq=14 (mulligan) matches live 57.4% probability closely.
        seq14 = next(d for d in report['decisions'] if d['seq'] == 14)
        self.assertAlmostEqual(seq14['chosenProbability'], 0.574, delta=0.01)
        tags = {km['tag'] for km in report['keyMoments']}
        self.assertTrue({'mulligan_extra_draw', 'arven_energypro', 'attach_attacker_vs_damaged', 'keep_balloon_endgame'}.issubset(tags))

        # Verify seat=0 prize orientation: seat 0 won and was never behind in prizes.
        _, events_s0 = load_reconstructed(jsonl, seat=0)
        report_s0 = diagnose_checkpoint(ckpt, catalog, events_s0, deterministic=True)
        self.assertGreater(report_s0['summary']['decisions'], 0)
        self.assertIsNone(report_s0['summary']['meanValueWhenBehind'])
        self.assertIsNotNone(report_s0['summary']['meanValueEvenOrAhead'])
        self.assertEqual(sha256_file(ckpt), before)


if __name__ == '__main__':
    unittest.main()
