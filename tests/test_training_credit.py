"""Information and credit-assignment regressions; never train a game policy."""
import copy
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from test_training_ppo import packet,catalog
from training.rl.choices import ChoiceController
from training.rl.encoding import Encoder,OPERATIONS,TYPES
from training.rl.facts import mode_id,projection_vector,profile_vector
from training.rl.network import PolicyNetwork,collate
from training.rl.ppo import Transition,finish_trajectory
from training.rl.checkpoint import load_checkpoint
from training.pokemon_env import PokemonEnv


class CreditTests(unittest.TestCase):
    def test_cancel_round_trip_cannot_manufacture_advantage_from_a_higher_pending_value(self):
        # Before -> staged -> cancelled restores exactly the same game state.
        # Primitive-step lambda=.95 used to produce .4 + .95*(-.4) = +.02
        # for opening a choice even though nothing happened.
        rows=[Transition(None,0,0,.3,'play',outcome='cancelled'),
              Transition(None,0,0,.7,'play',outcome='cancelled')]
        finish_trajectory(rows,0,bootstrap=.3,gamma=1,lam=.95)
        self.assertAlmostEqual(rows[0].advantage,0)
        self.assertAlmostEqual(rows[1].advantage,-.4)

    def test_more_resource_choices_do_not_dilute_a_completed_actions_credit(self):
        for choices in (1,2,8,30):
            rows=[Transition(None,0,0,0,'one-action',outcome='completed') for _ in range(choices)]
            finish_trajectory(rows,1,gamma=1,lam=.95)
            self.assertTrue(all(abs(r.advantage-1)<1e-6 for r in rows))

    def test_lambda_still_decays_across_distinct_completed_actions(self):
        rows=[Transition(None,0,0,0,'first',outcome='completed'),
              Transition(None,0,0,0,'second',outcome='completed')]
        finish_trajectory(rows,1,gamma=1,lam=.8)
        self.assertAlmostEqual(rows[0].returns,.8)
        self.assertAlmostEqual(rows[1].returns,1)

    def test_configured_gamma_is_per_resolved_action_and_loop_feedback_is_not_lost(self):
        rows=[Transition(None,0,0,0,'first',outcome='completed'),
              Transition(None,0,0,0,'first',outcome='completed'),
              Transition(None,0,0,0,'second',outcome='completed')]
        finish_trajectory(rows,1,gamma=.9,lam=.8)
        self.assertAlmostEqual(rows[0].returns,.72)
        self.assertAlmostEqual(rows[1].returns,.72)
        rows=[Transition(None,0,0,0,'cancelled',outcome='cancelled'),
              Transition(None,0,0,0,'cancelled',outcome='cancelled'),
              Transition(None,0,0,0,'loop',reward=-.02,outcome='loop_interrupted')]
        finish_trajectory(rows,-1,gamma=1,lam=.95)
        self.assertTrue(all(abs(r.returns+1.02)<1e-6 for r in rows))


class InformationTests(unittest.TestCase):
    def test_old_checkpoint_is_refused_without_overwriting_or_silently_reinitializing_it(self):
        enc=Encoder(catalog())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'old.pt'
            torch.save({'formatVersion':2,'encoder':enc.metadata},path)
            before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'schema v3'):
                load_checkpoint(path,enc)
            self.assertEqual(path.read_bytes(),before)

    def choice(self):
        p=packet()
        p['decision']={'id':'1:1','kind':'choice','allowedOperations':['select','cancel'],
                       'choice':{'title':'选择效果','min':1,'max':1,
                                 'options':[{'id':'o0','label':'与备战宝可梦交换'},
                                            {'id':'o1','label':'本回合对战斗宝可梦ex／V的招式伤害＋30'}]}}
        p['info']['actionContext'].update(action={'type':'play','id':'irrelevant'})
        return p

    def test_noncard_modes_have_distinct_features_and_permute_with_the_options(self):
        p=self.choice();enc=Encoder(catalog());c=ChoiceController(p);sample=enc.encode(p,c)
        self.assertNotEqual(sample.candidate_modes[0],sample.candidate_modes[1])
        changed=copy.deepcopy(p);changed['decision']['choice']['options'].reverse()
        other=enc.encode(changed,ChoiceController(changed));model=PolicyNetwork(enc,32,8)
        with torch.no_grad():
            a,va=model(collate([sample]));b,vb=model(collate([other]))
        torch.testing.assert_close(a.probs[:,[1,0,2,3]],b.probs)
        torch.testing.assert_close(va,vb)
        self.assertEqual(mode_id({'id':'SECRET','card':{'hidden':True},'label':'SECRET'}),0)

    def test_critic_sees_pending_source_and_prior_resources_but_root_ignores_stale_context(self):
        a=self.choice();b=copy.deepcopy(a);enc=Encoder(catalog())
        b['info']['actionContext'].update(cardKey='charmander',selections=[{'title':'资源','cards':['fire'],'targets':[]}])
        aa=enc.encode(a,ChoiceController(a));bb=enc.encode(b,ChoiceController(b))
        self.assertFalse(np.array_equal(aa.pending_cards,bb.pending_cards))
        self.assertFalse(np.array_equal(aa.pending_features,bb.pending_features))
        for p in (a,b):p['decision']=packet()['decision']
        aa=enc.encode(a,ChoiceController(a));bb=enc.encode(b,ChoiceController(b))
        np.testing.assert_array_equal(aa.pending_cards,bb.pending_cards)
        self.assertEqual(aa.pending_cards.sum(),0)

    def test_projection_pooling_keeps_all_targets_and_exact_single_target_facts(self):
        def profile(hp):
            return {'cardKey':'charmander','maxHP':hp,'remainingHP':hp-20,'damage':20,'retreatCost':1,
                    'energyCount':1,'active':True,'ability':None,'attacks':[]}
        a={'targetId':'a','before':profile(70),'after':profile(120)}
        b={'targetId':'b','before':profile(90),'after':profile(160)}
        facts={'kind':'evolution','options':[a,b]}
        v=projection_vector(facts,2,TYPES)
        np.testing.assert_array_equal(v,projection_vector(dict(facts,options=[b,a]),2,TYPES))
        self.assertAlmostEqual(float(v[4]),2/60)
        one=projection_vector(dict(facts,options=[a]),2,TYPES)
        pair=np.concatenate([profile_vector(a['before'],2,TYPES),profile_vector(a['after'],2,TYPES)])
        np.testing.assert_allclose(one[5:5+len(pair)],pair)
        np.testing.assert_allclose(one[5+len(pair):5+2*len(pair)],pair)
        np.testing.assert_allclose(one[5+2*len(pair):],pair)

    def test_real_rule_facts_reach_root_and_target_features_without_tactical_masks(self):
        # Seeded scripted rules only; no optimizer, no model-directed training.
        with PokemonEnv(max_steps=250,max_turns=40) as env:
            enc=Encoder(env.catalog());p=env.reset(seed=800,decks=['preset-festival','preset-gholdengo'])
            seen=0
            while p['decision']:
                c=ChoiceController(p);encoded=enc.encode(p,c)
                if p['decision']['kind']=='action':
                    self.assertTrue(all(c.menu()[1]))
                    for i,row in enumerate(p['decision']['candidates']):
                        if row.get('features',{}).get('ruleFacts'):
                            self.assertGreater(float(encoded.candidates[i,enc.projection_offset:].sum()),0);seen+=1
                else:
                    for i,o in enumerate(p['decision']['choice']['options']):
                        if o.get('ruleFacts'):
                            self.assertGreater(float(encoded.candidates[i,enc.projection_offset:].sum()),0);seen+=1
                p=env.step(env.baseline('fallback'))
            self.assertGreater(seen,5)


if __name__=='__main__':
    unittest.main()
