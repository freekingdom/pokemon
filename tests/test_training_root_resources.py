"""Root-only feature ablation and its read-only measurement."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from test_training_ppo import catalog, packet
from test_training_effects import payment
from training.pokemon_env import PokemonEnv
from training.rl.choices import ChoiceController
from training.rl.checkpoint import _ZERO_CONTROL_PROJECTIONS, load_checkpoint
from training.rl.encoding import DECK_IDS, Encoder
from training.rl.network import PolicyNetwork
from training.rl.root_resources import (
    RESOURCE_DIM, RootResourceBehavior, RootResourceEncoder, summarize_root_resources,
)


def facts(kind, hp):
    def range_(low, high=None):
        return {"min":low,"max":low if high is None else high}
    return {
        "kind":kind,"drawn":1 if kind=="draw" else 0,"recoverableBasic":0,"attachedCards":0,"targetCount":0,
        "handCards":range_(1,2),"basicInHand":range_(0,1),"discardedBasic":range_(0),
        "before":{"handCards":1,"basicInHand":0,"hpLoss":range_(0)},
        "after":{"hpLoss":range_(0,hp),"damage":range_(0,hp),"hpGap":70-hp,"moveKnown":True,"attackReady":True,
                 "minAttackCostMissing":0,"requiredDamageEnergy":2,"damageEnergyGap":1 if hp else 2,"conditional":False},
    }


def attack_packet(available):
    root = packet()
    candidates = root["decision"]["candidates"]
    candidates[0] = {"id":"a0","action":{"type":"attack","index":0},
                     "features":{"rootResourceFacts":facts("attack",0)}}
    if available:
        candidates.append({"id":"a3","action":{"type":"ability","id":"m0"},
                           "features":{"rootResourceFacts":facts("draw",50)}})
    return root


class RootResourceTests(unittest.TestCase):
    def test_pre_fix_control_checkpoint_is_evaluation_only_and_arm_specific(self):
        current, previous = next(iter(_ZERO_CONTROL_PROJECTIONS.items()))
        now = dict(catalog(), rootResourceFingerprint=current)
        then = dict(catalog(), rootResourceFingerprint=previous)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "control.pt"
            torch.save({"formatVersion":5, "encoder":RootResourceEncoder(then,"control").metadata},path)
            load_checkpoint(path,RootResourceEncoder(now,"control"),evaluation_only=True)
            with self.assertRaises(ValueError):
                load_checkpoint(path,RootResourceEncoder(now,"control"))
            with self.assertRaises(ValueError):
                load_checkpoint(path,RootResourceEncoder(now,"features"),evaluation_only=True)
            unrelated = dict(now, rulesFingerprint="different rules")
            with self.assertRaises(ValueError):
                load_checkpoint(path,RootResourceEncoder(unrelated,"control"),evaluation_only=True)

    def test_matched_width_initialization_and_root_only_columns(self):
        cat = dict(catalog(), rootResourceFingerprint="fixed-projection-fixture")
        vanilla = Encoder(cat)
        control = RootResourceEncoder(cat,"control")
        features = RootResourceEncoder(cat,"features")
        self.assertEqual(control.candidate_dim, vanilla.candidate_dim + RESOURCE_DIM)
        self.assertEqual(control.candidate_dim, features.candidate_dim)
        self.assertNotEqual(control.metadata["layoutFingerprint"], features.metadata["layoutFingerprint"])
        torch.manual_seed(42)
        left = PolicyNetwork(control,32,8)
        torch.manual_seed(42)
        right = PolicyNetwork(features,32,8)
        for key,weights in left.state_dict().items():
            torch.testing.assert_close(weights,right.state_dict()[key],rtol=0,atol=0)

        p = attack_packet(True)
        self.assertTrue(np.isfinite(right.analyze([features.encode(p,ChoiceController(p))],top_k=0)[1]).all())
        for current in (p, payment(1)):
            choice = ChoiceController(current)
            original = vanilla.encode(current,choice)
            for enc in (control, features):
                encoded = enc.encode(current,choice)
                np.testing.assert_array_equal(encoded.candidates[:,:vanilla.candidate_dim],original.candidates)
                np.testing.assert_array_equal(encoded.mask,original.mask)
                np.testing.assert_array_equal(encoded.global_features,original.global_features)
                extra = encoded.candidates[:,vanilla.candidate_dim:]
                if enc is features and current is p:
                    self.assertTrue(extra[0].any())
                    self.assertTrue(extra[3].any())
                    self.assertFalse(extra[1:3].any())
                else:
                    self.assertFalse(extra.any())

    def test_empty_attack_rate_denominator_requires_a_legal_improving_resource_action(self):
        behavior = RootResourceBehavior()
        samples = [(True,0,0,"completed"), (True,1,50,"completed"),
                   (False,0,0,"completed"), (True,0,0,"interrupted")]
        for available,spent,loss,status in samples:
            root = attack_packet(available)
            behavior.start(root,0)
            p = payment(spent)
            behavior.payment_selected(p,{"operation":"select","ids":["o0"] if spent else []})
            result = {"info":{"lastActionResult":{"id":"1:0","status":status,"attack":{
                "hpLoss":loss,"knockOuts":0,"activeKO":False,
            }}}}
            behavior.settle(result)
            behavior.settle(result)
        self.assertEqual(summarize_root_resources([{"rootResources":behavior.resource_attack_counts}]), {
            "resourceAttacksWithOption":2,"emptyAttacksWithOption":1,"noEnergyAttacksWithOption":1,
            "resourceAttacksWithLegalOption":2,"emptyAttacksWithLegalOption":1,"emptyAttackRateWithLegalOption":.5,
            "emptyAttacks":2,"emptyAttackRateWithOption":.5,"resourceOptionShareOfEmptyAttacks":.5,
        })
        self.assertIsNone(summarize_root_resources([])["emptyAttackRateWithOption"])

    def test_rpc_projection_preserves_legal_actions_and_baseline_trajectory(self):
        with PokemonEnv(max_steps=130) as original, PokemonEnv(max_steps=130, root_resources=True) as experiment:
            base_catalog, root_catalog = original.catalog(), experiment.catalog()
            self.assertEqual({k:v for k,v in root_catalog.items() if k!="rootResourceFingerprint"},base_catalog)
            p0 = original.reset(seed=3407281129,decks=list(DECK_IDS),first=0)
            p1 = experiment.reset(seed=3407281129,decks=list(DECK_IDS),first=0)
            kinds=set()
            while True:
                stripped=copy.deepcopy(p1)
                if stripped["decision"] and stripped["decision"]["kind"]=="action":
                    for candidate in stripped["decision"]["candidates"]:
                        projected=candidate["features"].pop("rootResourceFacts",None)
                        if projected:
                            kinds.add(projected["kind"])
                self.assertEqual(p0,stripped)
                if p0["decision"] is None:
                    break
                request=original.baseline("fallback")
                self.assertEqual(experiment.baseline("fallback"),request)
                p0,p1=original.step(request),experiment.step(request)
            self.assertIn("attach", kinds)
            self.assertIn("attack", kinds)
            self.assertGreater(len(kinds), 2)
