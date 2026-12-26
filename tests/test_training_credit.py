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
from training.rl.ppo import PPO,Transition,finish_trajectory,scale_advantages,transaction_batches
from training.rl.config import load_config
from training.rl.checkpoint import (
    load_checkpoint, _legacy_metadata, _HISTORICAL_V5_CODES, _with_layout,
)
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
        self.assertAlmostEqual(rows[1].advantage,0)
        self.assertAlmostEqual(rows[1].returns,.3)

    def test_root_and_resource_share_signal_even_with_opposite_value_errors(self):
        rows=[Transition(None,0,0,v,'play',outcome='completed') for v in (.2,.9,-.6)]
        finish_trajectory(rows,0,bootstrap=.5)
        for r in rows:
            self.assertAlmostEqual(r.advantage,.3)
            self.assertAlmostEqual(r.returns,.5)
            self.assertIs(r.credit_group,rows[0].credit_group)

    def test_cancel_has_only_local_actor_cost_but_critic_and_previous_action_see_future(self):
        for outcome in (1,-1):
            rows=[Transition(None,0,0,.2,'before',outcome='completed'),
                  Transition(None,0,0,.7,'x',outcome='cancelled'),
                  Transition(None,0,0,-.7,'x',outcome='cancelled',reward=-.02),
                  Transition(None,0,0,.3,'after',outcome='completed')]
            finish_trajectory(rows,outcome,lam=1.)
            for r in rows[1:3]:
                self.assertAlmostEqual(r.advantage,-.02)
                self.assertAlmostEqual(r.returns,outcome-.02)
            self.assertAlmostEqual(rows[0].returns,outcome-.02)
            self.assertAlmostEqual(rows[-1].returns,outcome)
            finish_trajectory(rows,outcome,lam=0.)
            self.assertAlmostEqual(rows[0].returns,.3-.02)
            rows[2].reward=0.
            finish_trajectory(rows,outcome)
            self.assertEqual([r.advantage for r in rows[1:3]],[0.,0.])

    def test_sign_and_episode_boundaries_survive_batching(self):
        scaled=scale_advantages(torch.tensor([-1.,-.02,0.,.2]))
        self.assertLess(scaled[1],0)
        self.assertEqual(scaled[2],0)
        self.assertGreater(scaled[3],0)
        groups=[finish_trajectory([Transition(None,0,0,0,'1:1') for _ in range(n)],1) for n in (1,2,9)]
        self.assertEqual(len({g[0].credit_group for g in groups}),3)
        batches=list(transaction_batches(groups,3))
        self.assertIn([2],batches)
        self.assertEqual(sorted(i for b in batches for i in b),[0,1,2])

    def test_ppo_clips_joint_path_once_even_when_it_exceeds_minibatch_size(self):
        # All inputs and log ratios are synthetic. Three individual 1.1 ratios
        # would evade clipping, but their product exceeds the 1.2 path limit.
        cfg=dict(load_config(),epochs=1,minibatch_size=2,target_kl=1.,entropy_coef=0.,value_coef=0.)
        enc=Encoder(catalog());p=packet();sample=enc.encode(p,ChoiceController(p))
        model=PolicyNetwork(enc,32,8)
        with torch.no_grad():
            dist,_=model(collate([sample]))
            old=float(dist.logits[0,0])-np.log(1.1)
        rows=finish_trajectory([Transition(sample,0,old,0.,'a') for _ in range(3)],1)
        metrics=PPO(model,cfg).update(rows)
        self.assertEqual(metrics['transactions'],1)
        self.assertEqual(metrics['minibatches'],1)
        self.assertAlmostEqual(metrics['policy_loss'],-1.2,places=5)
        self.assertAlmostEqual(metrics['approx_kl'],1.1**3-1-3*np.log(1.1),places=5)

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

    def test_a3_cancel_only_preserves_transaction_group_and_equal_loss_weights(self):
        rows=[Transition(None,0,0,.2,'before',outcome='completed',token_kind='action'),
              Transition(None,0,0,.4,'evo',outcome='cancelled',token_kind='action'),
              Transition(None,0,0,.5,'evo',outcome='cancelled',token_kind='option'),
              Transition(None,0,0,.3,'evo',outcome='cancelled',reward=-.02,token_kind='cancel'),
              Transition(None,0,0,.1,'after',outcome='completed',token_kind='action')]
        finish_trajectory(rows,1.0,lam=1.0,cancel_credit='cancel_only')
        self.assertAlmostEqual(rows[1].advantage,0.0)
        self.assertAlmostEqual(rows[2].advantage,0.0)
        self.assertAlmostEqual(rows[3].advantage,-.02)
        self.assertIs(rows[1].credit_group,rows[2].credit_group)
        self.assertIs(rows[2].credit_group,rows[3].credit_group)
        self.assertFalse(rows[1].actor_active)
        self.assertFalse(rows[2].actor_active)
        self.assertTrue(rows[3].actor_active)
        for r in rows[1:4]:
            self.assertAlmostEqual(r.returns,0.98)
        self.assertAlmostEqual(rows[0].returns,0.98)
        self.assertAlmostEqual(rows[4].returns,1.0)

        # Identical transaction weights (policy_loss, value_loss, entropy,
        # advantage RMS scaling) between joint and cancel_only at ratio=1.
        cfg=dict(load_config(),epochs=1,minibatch_size=16,target_kl=1.,entropy_coef=.01,value_coef=.5)
        enc=Encoder(catalog());p=packet();sample=enc.encode(p,ChoiceController(p))
        torch.manual_seed(7);m_joint=PolicyNetwork(enc,32,8)
        torch.manual_seed(7);m_a3=PolicyNetwork(enc,32,8)
        with torch.no_grad():
            dist,val=m_joint(collate([sample]))
            lp=float(dist.log_prob(torch.tensor([0]))[0]);v=float(val[0])
        def make_rows(mode):
            return finish_trajectory([
                Transition(sample,0,lp,v,'tx1',outcome='cancelled',token_kind='action'),
                Transition(sample,0,lp,v,'tx1',outcome='cancelled',reward=-.02,token_kind='cancel'),
                Transition(sample,0,lp,v,'tx2',outcome='completed',token_kind='action'),
            ],1.0,cancel_credit=mode)
        torch.manual_seed(11);met_joint=PPO(m_joint,cfg).update(make_rows('joint'))
        torch.manual_seed(11);met_a3=PPO(m_a3,cfg).update(make_rows('cancel_only'))
        for key in ('transactions','cancelledTransactions','policy_loss','value_loss','entropy'):
            self.assertAlmostEqual(met_joint[key],met_a3[key],places=6)

    def test_kl_diagnostics_separate_prefix_cancel_and_completed_and_ignore_prefix_drift(self):
        cfg=dict(load_config(),epochs=1,minibatch_size=8,target_kl=0.01,entropy_coef=0.,value_coef=0.)
        enc=Encoder(catalog());p=packet();sample=enc.encode(p,ChoiceController(p))
        model=PolicyNetwork(enc,32,8)
        with torch.no_grad():
            dist,_=model(collate([sample]))
            exact_lp=float(dist.log_prob(torch.tensor([0]))[0])
            drifted_lp=exact_lp-1.0

        # 1) Drift ONLY on the zero-advantage cancel prefix must NOT trigger
        # false early stop, while still being reported in cancelPrefixKl.
        prefix_drift_rows=finish_trajectory([
            Transition(sample,0,drifted_lp,0.,'tx1',outcome='cancelled',token_kind='action'),
            Transition(sample,0,exact_lp,0.,'tx1',outcome='cancelled',reward=-.02,token_kind='cancel'),
            Transition(sample,0,exact_lp,0.,'tx2',outcome='completed',token_kind='action'),
        ],1.0,cancel_credit='cancel_only')
        ppo_ok=PPO(copy.deepcopy(model),cfg)
        m_ok=ppo_ok.update(prefix_drift_rows)
        self.assertTrue(all(np.isfinite(v) for v in m_ok.values()))
        self.assertEqual(m_ok['kl_early_stopped'],0)
        self.assertEqual(m_ok['minibatches'],1)
        self.assertEqual(m_ok['transactions'],2)
        self.assertEqual(m_ok['cancelledTransactions'],1)
        self.assertGreater(m_ok['kl_cancel_prefix'],0.5)
        self.assertAlmostEqual(m_ok['kl_cancel_step'],0.0,places=5)
        self.assertAlmostEqual(m_ok['kl_completed'],0.0,places=5)
        self.assertGreater(ppo_ok.last_kl_diagnostics['cancelPrefixKl'],0.5)

        # 2) Drift on the active cancel step triggers early stop cleanly with
        # separated completed/cancelStep/cancelPrefix KL diagnostics.
        cancel_drift_rows=finish_trajectory([
            Transition(sample,0,exact_lp,0.,'tx1',outcome='cancelled',token_kind='action'),
            Transition(sample,0,drifted_lp,0.,'tx1',outcome='cancelled',reward=-.02,token_kind='cancel'),
            Transition(sample,0,exact_lp,0.,'tx2',outcome='completed',token_kind='action'),
        ],1.0,cancel_credit='cancel_only')
        ppo_stop=PPO(copy.deepcopy(model),cfg)
        m_stop=ppo_stop.update(cancel_drift_rows)
        self.assertTrue(all(np.isfinite(v) for v in m_stop.values()))
        self.assertEqual(m_stop['kl_early_stopped'],1)
        self.assertEqual(m_stop['minibatches'],0)
        self.assertGreater(m_stop['kl_trigger'],cfg['target_kl']*1.5)
        diag=ppo_stop.last_kl_diagnostics
        self.assertTrue(diag['earlyStopped'])
        self.assertEqual(diag['stopEpoch'],1)
        self.assertEqual(diag['stopMinibatch'],1)
        self.assertAlmostEqual(diag['triggerCompletedKl'],0.0,places=5)
        self.assertAlmostEqual(diag['triggerCancelPrefixKl'],0.0,places=5)
        self.assertGreater(diag['triggerCancelStepKl'],0.5)
        self.assertEqual(diag['triggerMaxPathLength'],2)
        self.assertEqual(diag['triggerMaxPathActiveSteps'],1)
        self.assertEqual(diag['triggerMaxPathOutcome'],'cancelled')
        self.assertEqual(diag['triggerMaxPathToken'],'cancel')

    def test_repeat_joint_preserves_single_cancel_and_penalizes_root_on_repeat_cancel(self):
        from training.rl.cancel_guard import apply_repeat_joint_cancel_credit
        sample=None
        rows=finish_trajectory([
            Transition(sample,0,0.,0.1,'tx_first',outcome='cancelled',token_kind='action'),
            Transition(sample,0,0.,0.1,'tx_first',outcome='cancelled',token_kind='option'),
            Transition(sample,0,0.,0.1,'tx_first',outcome='cancelled',reward=0.0,token_kind='cancel'),
            Transition(sample,0,0.,0.1,'tx_repeat',outcome='cancelled',token_kind='action'),
            Transition(sample,0,0.,0.1,'tx_repeat',outcome='cancelled',token_kind='option'),
            Transition(sample,0,0.,0.1,'tx_repeat',outcome='cancelled',reward=-0.02,token_kind='cancel'),
            Transition(sample,0,0.,0.1,'tx_done',outcome='completed',token_kind='action'),
        ],1.0,cancel_credit='cancel_only')
        apply_repeat_joint_cancel_credit(rows)
        # First cancel: only cancel active, advantage 0.0
        self.assertEqual([r.actor_active for r in rows[:3]],[False,False,True])
        self.assertEqual([r.advantage for r in rows[:3]],[0.0,0.0,0.0])
        # Repeated cancel: root action (pos 0) AND cancel (pos 2) BOTH active with -0.02; middle option inactive!
        self.assertEqual([r.actor_active for r in rows[3:6]],[True,False,True])
        self.assertAlmostEqual(rows[3].advantage,-0.02)
        self.assertEqual(rows[4].advantage,0.0)
        self.assertAlmostEqual(rows[5].advantage,-0.02)
        # Completed action unaffected
        self.assertTrue(rows[6].actor_active)
        self.assertGreater(rows[6].advantage,0.0)


class InformationTests(unittest.TestCase):
    def test_old_checkpoint_is_refused_without_overwriting_or_silently_reinitializing_it(self):
        enc=Encoder(catalog())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'old.pt'
            torch.save({'formatVersion':2,'encoder':enc.metadata},path)
            before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'schema v8'):
                load_checkpoint(path,enc)
            self.assertEqual(path.read_bytes(),before)

    def test_known_v3_metadata_only_allows_read_only_evaluation(self):
        enc=Encoder(catalog())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'old.pt'
            torch.save({'formatVersion':3,'encoder':_legacy_metadata(enc,3)},path)
            self.assertEqual(load_checkpoint(path,enc,evaluation_only=True)['formatVersion'],3)
            with self.assertRaises(ValueError):
                load_checkpoint(path,enc)
            with self.assertRaises(ValueError):
                load_checkpoint(path,Encoder(dict(catalog(),rulesFingerprint='other')),evaluation_only=True)
            with self.assertRaises(ValueError):
                load_checkpoint(path,enc,restore_rng=True,evaluation_only=True)

    def test_historical_v5_metadata_only_allows_read_only_evaluation(self):
        enc=Encoder(catalog())
        enc_v5=Encoder(catalog(),encoder_version=5)
        historical=_with_layout(dict(enc_v5.metadata,encoderCode=_HISTORICAL_V5_CODES[0]))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'v5.pt'
            torch.save({'formatVersion':5,'encoder':historical},path)
            self.assertEqual(load_checkpoint(path,enc,evaluation_only=True)['formatVersion'],5)
            with self.assertRaises(ValueError):
                load_checkpoint(path,enc)
            with self.assertRaises(ValueError):
                load_checkpoint(path,Encoder(dict(catalog(),rulesFingerprint='other')),evaluation_only=True)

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
