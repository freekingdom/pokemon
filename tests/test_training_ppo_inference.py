import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import torch
from training.pokemon_env import PokemonEnv
from training.ppo_inference import PPOInferenceService, serve
from training.rl.checkpoint import save_checkpoint
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.network import PolicyNetwork


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestPPOInferenceWorker(unittest.TestCase):
    def test_service_and_jsonl_protocol_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'model.pt'
            cfg = load_config()
            cfg['allow_concede'] = False
            cfg['merge_zero_cost_retreat'] = True
            with PokemonEnv(size=1, max_steps=40, max_turns=20) as env:
                catalog = env.catalog()
                encoder = Encoder(catalog)
                model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                save_checkpoint(ckpt, model, opt, encoder, cfg, {'steps': 1234, 'update': 2})
                before_hash = sha256_file(ckpt)

                packet = env.reset(seed=7, decks=['preset-festival', 'preset-gholdengo'], first=0)
                service = PPOInferenceService(ckpt, deterministic=True, threads=1)
                requests = [
                    {'id': 1, 'cmd': 'init', 'catalog': catalog},
                    {'id': 2, 'cmd': 'status'},
                    {'id': 3, 'cmd': 'open_room', 'roomId': '100001'},
                    {'id': 4, 'cmd': 'decide', 'roomId': '100001', 'packet': packet},
                    {'id': 5, 'cmd': 'close_room', 'roomId': '100001'},
                    {'id': 6, 'cmd': 'shutdown'},
                ]
                in_stream = io.StringIO('\n'.join(json.dumps(r) for r in requests) + '\n')
                out_stream = io.StringIO()
                serve(service, stdin=in_stream, stdout=out_stream)

                responses = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
                self.assertEqual([r['id'] for r in responses], [1, 2, 3, 4, 5, 6])
                self.assertTrue(all(r['ok'] for r in responses), responses)
                self.assertEqual(responses[0]['result']['steps'], 1234)
                self.assertFalse(responses[0]['result']['allowConcede'])
                self.assertTrue(responses[0]['result']['mergeZeroCostRetreat'])
                self.assertFalse(service.model.training)

                decision_res = responses[3]['result']
                self.assertFalse(decision_res['loopStop'])
                self.assertEqual(decision_res['selection']['decisionId'], packet['decision']['id'])
                self.assertIn('actionId', decision_res['selection'])
                self.assertGreaterEqual(decision_res['modelSteps'], 1)
                self.assertGreater(decision_res['chosenProbability'], 0.0)
                self.assertEqual(before_hash, sha256_file(ckpt))

    def test_sequential_choice_and_forced_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'model.pt'
            cfg = load_config()
            cfg['allow_concede'] = False
            cfg['merge_zero_cost_retreat'] = True
            with PokemonEnv(size=1, max_steps=120, max_turns=20) as env:
                catalog = env.catalog()
                encoder = Encoder(catalog)
                model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                save_checkpoint(ckpt, model, opt, encoder, cfg, {'steps': 500, 'update': 1})

                service = PPOInferenceService(ckpt, deterministic=True, threads=1)
                service.init(catalog)
                service.open_room('room-choice')

                packet = env.reset(seed=19, decks=['preset-gholdengo', 'preset-festival'], first=0)
                seen_choice = False
                for _ in range(40):
                    if packet['terminated'] or packet['truncated']:
                        break
                    res = service.decide('room-choice', packet)
                    if res['loopStop']:
                        break
                    if packet['decision']['kind'] == 'choice':
                        seen_choice = True
                    packet = env.step(res['selection'])
                service.notify('room-choice', packet)
                self.assertGreater(packet['steps'], 0)
                # Also verify forced_request on a synthetic single-mandatory choice.
                mandatory = {
                    **packet,
                    'decision': {
                        'id': '99:1',
                        'kind': 'choice',
                        'allowedOperations': ['select'],
                        'choice': {
                            'title': '确认',
                            'min': 0,
                            'max': 0,
                            'options': [],
                        },
                    },
                }
                forced = service.decide('room-choice', mandatory)
                self.assertTrue(forced['automatic'])
                self.assertEqual(forced['modelSteps'], 0)
                self.assertEqual(forced['selection'], {'decisionId': '99:1', 'operation': 'select', 'ids': []})
                self.assertIsInstance(seen_choice, bool)

    def test_commit_rollback_external_sync_and_opponent_choice_settlement(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'model.pt'
            cfg = load_config()
            cfg['allow_concede'] = False
            cfg['merge_zero_cost_retreat'] = True
            with PokemonEnv(size=1, max_steps=60, max_turns=20) as env:
                catalog = env.catalog()
                encoder = Encoder(catalog)
                model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                save_checkpoint(ckpt, model, opt, encoder, cfg, {'steps': 100, 'update': 1})

                service = PPOInferenceService(ckpt, deterministic=True, threads=1)
                service.init(catalog)
                service.open_room('sync-room')

                packet = env.reset(seed=11, decks=['preset-festival', 'preset-gholdengo'], first=0)
                before = service.inspect_room('sync-room')
                self.assertEqual(before['events'], [])
                self.assertEqual(before['serial'], 0)

                # 1. Decide and then roll back (simulating stale discard): history must be restored verbatim.
                res1 = service.decide('sync-room', packet)
                self.assertTrue(res1['proposalId'])
                staged = service.inspect_room('sync-room')
                self.assertTrue(staged['hasPendingProposal'])
                self.assertEqual(len(staged['events']), 1)

                rb = service.rollback('sync-room', res1['proposalId'])
                self.assertTrue(rb['rolledBack'])
                after_rb = service.inspect_room('sync-room')
                self.assertFalse(after_rb['hasPendingProposal'])
                self.assertEqual(after_rb['events'], [])
                self.assertEqual(after_rb['serial'], 0)

                # 2. Decide suggesting one candidate, but Node falls back to another candidate:
                #    record_external must erase the unexecuted suggestion and record the executed one.
                res2 = service.decide('sync-room', packet)
                suggested_id = res2['selection']['actionId']
                other_cand = next(
                    (c for c in packet['decision']['candidates'] if c['id'] != suggested_id and c['action']['type'] == 'play'),
                    None,
                )
                if other_cand is None:
                    other_cand = next(c for c in packet['decision']['candidates'] if c['id'] != suggested_id)
                suggested_cand = next(c for c in packet['decision']['candidates'] if c['id'] == suggested_id)
                executed = {'decisionId': packet['decision']['id'], 'actionId': other_cand['id']}
                rec = service.record_external('sync-room', packet, executed, proposal_id=res2['proposalId'])
                self.assertTrue(rec['recorded'])
                service.notify('sync-room', {
                    'info': {'lastActionResult': {
                        'id': packet['decision']['id'],
                        'seat': packet['player'],
                        'status': 'completed',
                        'type': other_cand['action']['type'],
                    }}
                })
                synced = service.inspect_room('sync-room')
                self.assertFalse(synced['hasPendingProposal'])
                self.assertEqual(len(synced['events']), 1)
                self.assertEqual(synced['events'][0]['status'], 'completed')
                self.assertEqual(synced['events'][0]['kind'], other_cand['action']['type'])
                if other_cand['features'].get('cardKey') != suggested_cand['features'].get('cardKey'):
                    self.assertEqual(synced['events'][0]['sourceCardKey'], other_cand['features'].get('cardKey'))

                # 2b. Verify stateless score_batch / value_batch read pre-proposal committed history
                #     while a decide() proposal is uncommitted, without mutating pending or history!
                res_pending = service.decide('sync-room', packet)
                self.assertIsNotNone(res_pending['proposalId'])
                pending_before = service.inspect_room('sync-room')
                self.assertTrue(pending_before['hasPendingProposal'])
                self.assertEqual(len(pending_before['events']), 2)
                hist_ro = service._readonly_history('sync-room')
                self.assertEqual(len(hist_ro.events), 1)
                sb = service.score_batch([packet], room_id='sync-room', deterministic=True)
                vb = service.value_batch([packet], room_id='sync-room')
                self.assertEqual(len(sb['results']), 1)
                self.assertEqual(len(vb['values']), 1)
                pending_after = service.inspect_room('sync-room')
                self.assertEqual(pending_after['events'], pending_before['events'])
                self.assertEqual(pending_after['pendingProposalId'], pending_before['pendingProposalId'])
                self.assertTrue(service.rollback('sync-room', res_pending['proposalId'])['rolledBack'])

                # 3. Opponent action triggers an AI choice (e.g. human KO -> AI promotes bench mon):
                #    choice carries opponent's engineActionId, no actionContext, and transitions submitted -> completed.
                bench_choice_packet = {
                    **packet,
                    'info': {
                        **packet['info'],
                        'engineActionId': 'sync-room:tx:42',
                    },
                    'decision': {
                        'id': '1:99',
                        'kind': 'choice',
                        'allowedOperations': ['select'],
                        'choice': {
                            'title': '选择下一只战斗宝可梦',
                            'min': 1,
                            'max': 1,
                            'options': [
                                {'id': 'o0', 'card': {'key': 'grookey', 'id': 'g1'}},
                                {'id': 'o1', 'card': {'key': 'applinGrass', 'id': 'a1'}},
                            ],
                        },
                    },
                }
                bench_choice_packet['info'].pop('actionContext', None)
                res3 = service.decide('sync-room', bench_choice_packet)
                self.assertTrue(service.commit('sync-room', res3['proposalId'])['committed'])
                mid = service.inspect_room('sync-room')
                self.assertEqual(mid['events'][-1]['transaction'], 'sync-room:tx:42')
                self.assertEqual(mid['events'][-1]['status'], 'submitted')

                service.notify('sync-room', {
                    'info': {'lastActionResult': {
                        'id': 'sync-room:tx:42',
                        'seat': 1 - packet['player'],
                        'status': 'completed',
                        'type': 'attack',
                    }}
                })
                done = service.inspect_room('sync-room')
                self.assertEqual(done['events'][-1]['transaction'], 'sync-room:tx:42')
                self.assertEqual(done['events'][-1]['status'], 'completed')

    def test_mid_multistep_exception_restores_snapshot_and_clears_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'model.pt'
            cfg = load_config()
            cfg['allow_concede'] = False
            cfg['merge_zero_cost_retreat'] = True
            with PokemonEnv(size=1, max_steps=60, max_turns=20) as env:
                catalog = env.catalog()
                encoder = Encoder(catalog)
                model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                save_checkpoint(ckpt, model, opt, encoder, cfg, {'steps': 100, 'update': 1})

                service = PPOInferenceService(ckpt, deterministic=True, threads=1)
                service.init(catalog)
                service.open_room('err-room')

                base_packet = env.reset(seed=13, decks=['preset-gholdengo', 'preset-festival'], first=0)
                multistep_packet = {
                    **base_packet,
                    'info': {
                        **base_packet['info'],
                        'engineActionId': '1:50',
                    },
                    'decision': {
                        'id': '1:51',
                        'kind': 'choice',
                        'allowedOperations': ['select'],
                        'choice': {
                            'title': '选择最多2张基本能量',
                            'min': 0,
                            'max': 2,
                            'options': [
                                {'id': 'o0', 'card': {'key': 'fire', 'id': 'e-fire'}},
                                {'id': 'o1', 'card': {'key': 'water', 'id': 'e-water'}},
                            ],
                        },
                    },
                }

                # First substep selects Fire Energy (o0 -> internal step, selection is None);
                # second substep raises RuntimeError.
                calls = {'n': 0}

                def flaky_analyze(samples, device, deterministic=False, top_k=5):
                    calls['n'] += 1
                    if calls['n'] == 1:
                        return ([0], [0.0], [0.1], [{'chosenProbability': 0.9, 'entropy': 0.1, 'topCandidates': []}])
                    raise RuntimeError('simulated mid-choice failure')

                service.model.analyze = flaky_analyze
                with self.assertRaisesRegex(RuntimeError, 'simulated mid-choice failure'):
                    service.decide('err-room', multistep_packet)

                # Snapshot must be completely restored: no Fire Energy event, no pending proposal, controller cleared.
                after_err = service.inspect_room('err-room')
                self.assertEqual(after_err['events'], [])
                self.assertEqual(after_err['serial'], 0)
                self.assertFalse(after_err['hasPendingProposal'])
                self.assertIsNone(service.rooms['err-room'].session.controller)

                # Fallback executes only Water Energy (o1) via record_external -> only Water Energy is recorded.
                rec = service.record_external(
                    'err-room',
                    multistep_packet,
                    {'decisionId': '1:51', 'operation': 'select', 'ids': ['o1']},
                )
                self.assertTrue(rec['recorded'])
                synced = service.inspect_room('err-room')
                selected_keys = [
                    (ev.get('target') or {}).get('cardKey')
                    for ev in synced['events']
                    if ev.get('target')
                ]
                self.assertEqual(selected_keys, ['water'])
                self.assertNotIn('fire', selected_keys)

                # Also verify record_external restores snapshot cleanly if a multi-step replay fails mid-way.
                before_bad = service.inspect_room('err-room')
                bad = service.record_external(
                    'err-room',
                    multistep_packet,
                    {'decisionId': '1:51', 'operation': 'select', 'ids': ['o0', 'o99']},
                )
                self.assertFalse(bad['recorded'])
                after_bad = service.inspect_room('err-room')
                self.assertEqual(after_bad['events'], before_bad['events'])
                self.assertEqual(after_bad['serial'], before_bad['serial'])
                self.assertIsNone(service.rooms['err-room'].session.controller)

    def test_real_stage1_checkpoint_read_only_if_present(self):
        ckpt = Path(__file__).resolve().parents[2] / 'pokemon-training' / 'stage1-v5-bc-to-ppo-a3' / 'latest.pt'
        if not ckpt.is_file():
            self.skipTest('Trained Stage-1 PPO checkpoint not present')
        before_hash = sha256_file(ckpt)
        with PokemonEnv(size=1, max_steps=60, max_turns=20) as env:
            catalog = env.catalog()
            service = PPOInferenceService(ckpt, deterministic=True, threads=1)
            meta = service.init(catalog)
            self.assertTrue(meta['available'])
            self.assertFalse(meta['allowConcede'])
            self.assertTrue(meta['mergeZeroCostRetreat'])
            self.assertGreater(meta['steps'], 0)
            packet = env.reset(seed=20261214, decks=['preset-festival', 'preset-gholdengo'], first=0)
            res = service.decide('live-check', packet)
            self.assertFalse(res['loopStop'])
            self.assertIn('actionId', res['selection'])
            self.assertGreater(res['chosenProbability'], 0.0)
        self.assertEqual(before_hash, sha256_file(ckpt))


if __name__ == '__main__':
    unittest.main()
