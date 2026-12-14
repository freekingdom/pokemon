"""Verify the retreat intervention at the policy/engine choice boundary."""
import copy
import unittest
from unittest.mock import Mock

import numpy as np

from test_training_ppo import catalog, packet
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.retreat_ablation import RetreatAblationSession, summarize_retreats


def retreat_packets(cost):
    root = packet()
    own = root["observation"]["state"]["players"][0]
    active = own["active"]
    bench = copy.deepcopy(active)
    bench["id"] = bench["stack"][0]["id"] = "benched"
    own["bench"] = [bench]
    active["energies"] = [{"id": "attached", "key": "fire"}]
    root["observation"]["fieldFacts"]["monsters"][active["id"]] = {"retreatCost": cost}
    root["decision"]["candidates"][0] = {"id":"a0","action":{"type":"retreat"},"features":{}}
    target = copy.deepcopy(root)
    target["steps"] = 1
    target["info"]["actionContext"] = {
        "action":{"type":"retreat"},"seat":0,"selections":[],
    }
    target["decision"] = {
        "id":"1:1","kind":"choice","allowedOperations":["select","cancel"],
        "choice":{"min":1,"max":1,"options":[{"id":"o0","mon":bench}]},
    }
    payment = copy.deepcopy(target)
    payment["steps"] = 2
    payment["decision"]["id"] = "1:2"
    payment["decision"]["choice"] = {
        "min":cost,"max":cost,"energyCost":cost,
        "options":[{"id":"o0","card":active["energies"][0],"energyUnits":1}],
    }
    payment["info"]["actionContext"]["selections"].append({"targets":[{"id":bench["id"],"cardKey":"charmander"}]})
    return root, target, payment


class RetreatAblationTests(unittest.TestCase):
    def session(self, merge):
        return RetreatAblationSession(Encoder(catalog()), load_config(), merge_zero_cost=merge)

    def start(self, session, root, target):
        env = Mock()
        env.step.return_value = target
        session.prepare(root)
        got, _ = session.step(root, 0, {}, 0., env, capture_trace=False)
        self.assertIs(got, target)
        return env

    def test_zero_cost_reuses_target_encoding_and_preserves_target_cancel(self):
        root, target, _ = retreat_packets(cost=0)
        models = [self.session(False), self.session(True)]
        samples = []
        for session in models:
            env = self.start(session, root, target)
            self.assertIsNone(session.forced_request(target))
            sample, _ = session.prepare(target)
            samples.append(sample)
            tokens, mask = session.controller.menu()
            cancel_index = next(i for i, token in enumerate(tokens) if token.kind == "cancel")
            self.assertTrue(mask[cancel_index])
            reply = copy.deepcopy(root)
            reply["info"]["lastActionResult"] = {"id":"1:0","status":"cancelled"}
            env.step.return_value = reply
            session.step(target, cancel_index, {}, 0., env, capture_trace=False)
            env.step.assert_called_with({"decisionId":"1:1","operation":"cancel","ids":[]},env_id=0)
            self.assertEqual(session.summary()["retreat"]["zeroCostTargetCancelled"], 1)
            self.assertEqual(session.behavior.automatic, 0)
        for key in ("candidates", "global_features", "mask"):
            np.testing.assert_array_equal(getattr(samples[0],key), getattr(samples[1],key))

    def test_zero_cost_submits_empty_payment_only_after_model_selected_target(self):
        for merge in (False, True):
            with self.subTest(merge=merge):
                session = self.session(merge)
                root, target, payment = retreat_packets(cost=0)
                env = self.start(session, root, target)
                env.step.return_value = payment
                session.prepare(target)
                session.step(target, 0, {}, 0., env, capture_trace=False)
                env.step.assert_called_with({"decisionId":"1:1","operation":"select","ids":["o0"]},env_id=0)
                forced = session.forced_request(payment)
                if merge:
                    self.assertEqual(forced, {"decisionId":"1:2","operation":"select","ids":[]})
                    reply = copy.deepcopy(root)
                    reply["info"]["lastActionResult"] = {"id":"1:0","status":"completed"}
                    session.result(reply)
                    session.result(reply)
                    self.assertEqual(session.behavior.automatic, 1)
                    self.assertEqual(session.retreat["mergedPayments"], 1)
                    self.assertEqual(session.retreat["zeroCostCompleted"], 1)
                else:
                    self.assertIsNone(forced)
                    session.prepare(payment)
                    tokens, mask = session.controller.menu()
                    self.assertEqual([t.kind for i,t in enumerate(tokens) if mask[i]], ["finish","cancel"])
                    cancel = next(i for i,t in enumerate(tokens) if t.kind=="cancel")
                    reply = copy.deepcopy(root)
                    reply["info"]["lastActionResult"] = {"id":"1:0","status":"cancelled"}
                    env.step.return_value = reply
                    session.step(payment,cancel,{},0.,env,capture_trace=False)
                    self.assertEqual(session.retreat["zeroCostPaymentCancelled"], 1)

    def test_paid_and_non_retreat_choices_are_not_merged(self):
        for cost in (0, 1):
            root, target, payment = retreat_packets(cost)
            session = self.session(True)
            env = self.start(session,root,target)
            env.step.return_value = payment
            session.prepare(target)
            session.step(target,0,{},0.,env,capture_trace=False)
            if cost == 0:
                payment["info"]["actionContext"]["action"]["type"] = "play"
            self.assertIsNone(session.forced_request(payment))
            self.assertEqual(session.behavior.automatic, 0)
        totals = summarize_retreats([{"retreat":{"attempts":2,"cancelled":1,"zeroCostAttempts":1,
                                              "zeroCostTargetCancelled":1}}])
        self.assertEqual(totals["cancellationRate"], .5)
        self.assertEqual(totals["zeroCostCancellationRate"], 1.)

    def test_default_stage1_session_enables_zero_cost_merge_and_disables_concede(self):
        from training.rl.session import PolicySession
        cfg = load_config()
        self.assertFalse(cfg["allow_concede"])
        self.assertTrue(cfg["merge_zero_cost_retreat"])
        session = PolicySession(Encoder(catalog()), cfg)
        root, target, payment = retreat_packets(cost=0)
        env = self.start(session, root, target)
        env.step.return_value = payment
        session.prepare(target)
        session.step(target, 0, {}, 0., env, capture_trace=False)
        self.assertEqual(session.forced_request(payment), {"decisionId":"1:2","operation":"select","ids":[]})
        self.assertEqual(session.retreat["mergedPayments"], 1)
