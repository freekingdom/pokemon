"""Regression tests for semantic cancellations on both sides of the RPC boundary."""
from copy import deepcopy
import unittest

from test_training_loops import CancelEnv
from test_training_ppo import catalog
from training.ppo_inference import PPOInferenceService
from training.rl.cancel_guard import GuardedSession
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.guarded_stage7 import GuardedAuditSession
from training.rl.network import PolicyNetwork


def root(env, *, retreat=True, other=True):
    p = env.view()
    if retreat:
        if not other:
            p['decision']['candidates'].pop(0)
        p['decision']['candidates'].insert(0, {'id': 'r', 'features': {},
                                               'action': {'type': 'retreat'}})
    return p


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.env = CancelEnv()
        self.env.reset()
        self.encoder = Encoder(catalog())
        self.cfg = load_config()
        self.session = GuardedSession(self.encoder, self.cfg)

    def cancel(self, i=0, **opts):
        p = root(self.env, **opts)
        enc, _ = self.session.prepare(p)
        self.assertTrue(enc.mask[i])
        choice, _ = self.session.step(p, i, {}, 0, self.env)
        enc, _ = self.session.prepare(choice)
        menu, legal = self.session.controller.menu()
        cancel = next(i for i,t in enumerate(menu) if t.kind == 'cancel')
        self.assertTrue(enc.mask[cancel] and legal[cancel])
        self.assertTrue(enc.mask[next(i for i,t in enumerate(menu) if t.kind == 'back')])
        after, _ = self.session.step(choice, cancel, {}, 0, self.env)
        self.session.result(after)  # a second notification must not count twice

    def test_retreat_mask_only_on_unchanged_root_and_reset_on_completion(self):
        for _ in range(3):
            self.cancel()
        p = root(self.env)
        encoded, feedback = self.session.prepare(p)
        self.assertEqual(feedback['cancelStreak'], 3)
        self.assertEqual(encoded.mask.tolist(), [False, True, True, False])
        self.assertTrue(self.session.controller.menu()[1][0])
        self.assertEqual(self.session.prepare(p)[1]['repeatCount'], 4)
        self.assertEqual(self.session.summary()['cancelGuard'], {})
        q, trace = self.session.step(p, 1, {}, 0, self.env)
        self.assertEqual(trace['cancelGuardIds'], ['r'])
        self.assertEqual(self.session.summary()['cancelGuard'], {'decisions':1,'retreat':1})
        self.session.prepare(q)
        self.session.step(q, 0, {}, 0, self.env)
        self.assertTrue(self.session.prepare(root(self.env))[0].mask[0])
        self.assertFalse(self.session.history.cancelled_here)

    def test_semantic_card_not_index_including_copies_and_changed_state(self):
        self.session = GuardedAuditSession(self.encoder, dict(self.cfg, stage7={"new_keys": []}))
        for _ in range(3):
            self.cancel(1)
        p = root(self.env)
        p['decision']['candidates'].reverse()
        p['decision']['candidates'][2]['action']['id'] = 'different-id'
        p['observation']['state']['players'][0]['hand'][0]['id'] = 'different-id'
        self.assertEqual(self.session.prepare(p)[0].mask.tolist(), [False, True, False, True])
        for changed in ('turn','damage','hand'):
            q = deepcopy(p)
            state = q['observation']['state']
            if changed == 'turn':
                state['turn'] += 2
            elif changed == 'damage':
                state['players'][0]['active']['damage'] = 10
            else:
                state['players'][0]['hand'] = []
            self.assertEqual(self.session.history.exclusions(q, [False, True, True, True]), [])
        p['decision']['id'] = '1:next'
        p['observation']['state']['turn'] += 2
        self.session.controller = None
        self.assertTrue(self.session.prepare(p)[0].mask[2])

    def test_alternating_rollbacks_cannot_ping_pong(self):
        for i in [0,1,0,1,0]:
            self.cancel(i)
        self.assertEqual(self.session.prepare(root(self.env))[0].mask.tolist(), [False,False,True,False])

    def test_never_leave_only_concession_or_empty_mask(self):
        for _ in range(3):
            self.cancel()
        p = root(self.env)
        for mask in ([True,False,False,True],[True,False,False,False]):
            self.assertEqual(self.session.history.exclusions(p, mask), [])

    def test_web_search_snapshot_and_rollback_do_not_publish_uncommitted_guard(self):
        worker = PPOInferenceService("unused.pt")
        worker.config = self.cfg
        worker.encoder = self.encoder
        worker.model = PolicyNetwork(self.encoder, self.cfg['hidden'], self.cfg['embedding']).eval()
        worker.open_room('x')
        for i in range(3):
            p = root(self.env)
            worker.record_external('x',p,{'actionId':'r'})
            self.env.step({'actionId':'r'})
            after = self.env.step({'operation':'cancel'})
            worker.notify('x', after)
            worker.notify('x', after)
        p = root(self.env)
        before = worker.inspect_room('x')
        response = worker.decide('x', p)
        self.assertEqual(response['cancelGuardIds'], ['r'])
        self.assertNotEqual(response['selection']['actionId'], 'r')
        for _ in range(2):
            scored = worker.score_batch([p], room_id='x', top_k=10)['results'][0]
            self.assertNotIn('r', [c['id'] for c in scored['candidates']])
        self.assertTrue(worker.rollback('x', response['proposalId'])['rolledBack'])
        self.assertEqual(worker.inspect_room('x'), before)
        self.assertEqual(worker.decide('another', p)['cancelGuardIds'], [])
        retry = worker.decide('x', p)
        self.assertEqual(retry['selection'], response['selection'])
        worker.commit('x', retry['proposalId'])
        self.assertEqual(worker.inspect_room('x')['summary']['cancelGuard']['retreat'], 1)
