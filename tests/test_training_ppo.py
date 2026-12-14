"""PPO code checks. Optimizer tests use synthetic arrays, never game rollouts."""
import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from training.pokemon_env import ParallelPokemonEnv,PokemonEnv
from training.rl.choices import ChoiceController,valid_subset,can_complete
from training.rl.encoding import Encoder,DECK_IDS
from training.rl.network import PolicyNetwork,collate
from training.rl.ppo import PPO,Transition,finish_trajectory
from training.rl.config import load_config,validate_config
from training.rl.checkpoint import save_checkpoint,load_checkpoint
from training.rl.rollout import Collector,lineup,episode_seed
from training.rl.evaluation import evaluate,summarize


def catalog():
    return {'rulesFingerprint':'synthetic-fixture-v1','decks':[], 'cards':{
        'charmander':{'kind':'pokemon','name':'小火龙','type':'R','hp':70,'retreat':1,'stage':0,
                      'attacks':[{'cost':'RR','damage':30,'effect':''}]},
        'fire':{'kind':'energy','name':'基本火能量','energy':'R','basic':True}}}


def packet(player=0,index=0):
    mon=lambda i:{'id':f'm{i}','stack':[{'id':f'm{i}','key':'charmander'}],'energies':[],
                  'tool':None,'damage':0,'born':-1,'evolved':-1,'used':-1,'status':None}
    players=[{'active':mon(i),'bench':[],'hand':[{'key':'fire','id':f'energy{i}'}],
              'deck':[{'hidden':True}]*20,'prizes':[{'hidden':True}]*6,'discard':[],
              'deckList':{'charmander':4,'fire':56},'turns':2,'flags':{}} for i in range(2)]
    players[1-player]['hand']=[{'hidden':True}]
    return {'player':player,'episode':1,'steps':index,'observation':{'state':{
        'phase':'play','current':player,'first':0,'turn':5,'players':players,'stadium':None,
        'setupDone':[True,True],'logs':[]},'knownDeckTop':{'cards':[]},'fieldFacts':{'monsters':{}}},
        'info':{'engineActionId':'1:0','actionContext':{'cardKey':'fire'}},'rewards':[0,0],
        'terminated':False,'truncated':False,'decision':{'id':f'1:{index}','kind':'action','candidates':[
            {'id':'a0','action':{'type':'play','id':f'energy{player}'},'features':{'cardKey':'fire'}},
            {'id':'a1','action':{'type':'end'},'features':{}},
            {'id':'a2','action':{'type':'concede'},'features':{}}]}}


class ChoiceTests(unittest.TestCase):
    def test_energy_continuation_mask_matches_exhaustive_legal_sets(self):
        for cost in range(5):
            for maximum in range(1,5):
                for minimum in range(maximum+1):
                    choice={'min':minimum,'max':maximum,'energyCost':cost,
                            'options':[{'id':f'o{i}','energyUnits':u} for i,u in enumerate([1,1,2,3])]}
                    subsets=[list(s) for n in range(5) for s in itertools.combinations(range(4),n)]
                    legal=[s for s in subsets if valid_subset(choice,s)]
                    for selected in subsets:
                        expected=any(set(selected).issubset(s) for s in legal)
                        self.assertEqual(can_complete(choice,selected),expected,(choice,selected))

    def test_optional_resources_can_finish_empty_and_exact_resources_commit_only_policy_choices(self):
        p=packet()
        p['decision']={'id':'1:3','kind':'choice','allowedOperations':['select','cancel','back'],
                       'choice':{'min':0,'max':2,'options':[{'id':f'o{i}','card':{'key':'fire','id':str(i)}} for i in range(3)]}}
        c=ChoiceController(p)
        tokens,mask=c.menu()
        self.assertTrue(mask[3])
        self.assertEqual(c.advance(3)['ids'],[])
        c=ChoiceController(p)
        self.assertIsNone(c.advance(2))
        self.assertFalse(c.menu()[1][2])
        self.assertEqual(c.advance(0)['ids'],['o2','o0'])
        for operation in ('cancel','back'):
            c=ChoiceController(p)
            tokens,_=c.menu()
            selection=c.advance(next(i for i,t in enumerate(tokens) if t.kind==operation))
            self.assertEqual(selection['operation'],operation)
        p['decision']['choice'].update(min=2,max=2)
        c=ChoiceController(p)
        self.assertFalse(c.menu()[1][3])
        with self.assertRaises(ValueError):
            c.advance(3)

    def test_tactical_choices_are_not_masked(self):
        p=packet()
        p['decision']['candidates'] += [{'id':'a3','action':{'type':'setupReturn','id':'m0'},'features':{}},
                                         {'id':'a4','action':{'type':'attack','id':'m0','index':0},'features':{}}]
        c=ChoiceController(p)
        self.assertTrue(all(c.menu()[1]))
        self.assertEqual(c.advance(2)['actionId'],'a2')  # surrender remains a model choice

    def test_disable_concede_masks_only_surrender_unless_sole_candidate(self):
        p=packet()
        c=ChoiceController(p,allow_concede=False)
        self.assertEqual(c.menu()[1],[True,True,False])
        with self.assertRaises(ValueError):
            c.advance(2)
        solo=copy.deepcopy(p)
        solo['decision']['candidates']=[solo['decision']['candidates'][2]]
        self.assertEqual(ChoiceController(solo,allow_concede=False).menu()[1],[True])


class EncodingTests(unittest.TestCase):
    def test_hidden_identity_ids_seed_names_and_logs_do_not_change_features(self):
        enc=Encoder(catalog())
        a=packet()
        b=copy.deepcopy(a)
        b['info'].update(seed=999)
        b['observation']['state']['logs']=[{'text':'untrusted arbitrary private text'}]
        for p in b['observation']['state']['players']:
            p['name']='different name'
            for c in p['deck']+p['prizes']:
                c.update(key='not-in-catalog',id='SECRET')
        b['observation']['state']['players'][1]['hand']=[{'hidden':True,'key':'not-in-catalog'}]
        b['observation']['state']['players'][1]['deckList']={'SECRET':60}
        aa,bb=enc.encode(a,ChoiceController(a)),enc.encode(b,ChoiceController(b))
        for name in ('board_cards','board_tools','board_energy','board','bags','global_features','candidate_cards','candidates','mask'):
            np.testing.assert_array_equal(getattr(aa,name),getattr(bb,name))
        for p,name in ((a,'before'),(b,'after')):
            p['observation']['state']['players'][0]['name']=name
            p['decision']={'id':'1:4','kind':'choice','allowedOperations':['select'],
                           'choice':{'title':name+'：请选择新的战斗宝可梦','min':1,'max':1,
                                     'options':[{'id':'o0','card':{'id':'energy0','key':'fire'}}]}}
        self.assertEqual(enc.encode(a,ChoiceController(a)).context,enc.encode(b,ChoiceController(b)).context)

    def test_candidate_permutation_equivariance_and_padding_masks(self):
        enc=Encoder(catalog())
        torch.manual_seed(4)
        model=PolicyNetwork(enc,hidden=32,embedding=8)
        a=packet()
        b=copy.deepcopy(a)
        order=[2,0,1]
        b['decision']['candidates']=[b['decision']['candidates'][i] for i in order]
        ea,eb=enc.encode(a,ChoiceController(a)),enc.encode(b,ChoiceController(b))
        da,va=model(collate([ea]))
        db,vb=model(collate([eb]))
        torch.testing.assert_close(da.probs[:,order],db.probs)
        torch.testing.assert_close(va,vb)
        b['decision']['candidates']=b['decision']['candidates'][:1]
        eb=enc.encode(b,ChoiceController(b))
        dist,_=model(collate([ea,eb]))
        self.assertEqual(float(dist.probs[1,1:].sum()),0)
        self.assertEqual(float(dist.probs[1,0]),1)

    def test_setup_opponent_arrangement_counts_are_hidden_and_oversized_boards_fail(self):
        enc=Encoder(catalog())
        a=packet()
        a['observation']['state']['phase']='setup'
        a['observation']['state']['players'][1].update(active=None,bench=[])
        b=copy.deepcopy(a)
        b['observation']['state']['players'][1]['hand']=[]
        np.testing.assert_array_equal(enc.encode(a).global_features,enc.encode(b).global_features)
        a['observation']['state']['players'][0]['bench']=[a['observation']['state']['players'][0]['active']]*9
        with self.assertRaises(ValueError):
            enc.encode(a)


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=load_config()
        self.cfg.update(hidden=32,embedding=8,epochs=2,minibatch_size=4)
        self.enc=Encoder(catalog())
        self.model=PolicyNetwork(self.enc,32,8)

    def test_terminal_signs_and_external_truncation_bootstrap(self):
        rows=[Transition(None,0,0,.2,'x'),Transition(None,0,0,.3,'y')]
        finish_trajectory(rows,1,0,gamma=1,lam=1)
        self.assertAlmostEqual(rows[0].returns,1)
        self.assertAlmostEqual(rows[1].returns,1)
        finish_trajectory(rows,-1,0,gamma=1,lam=1)
        self.assertAlmostEqual(rows[0].returns,-1)
        finish_trajectory(rows,0,.7,gamma=1,lam=1)
        self.assertAlmostEqual(rows[0].returns,.7)
        self.assertAlmostEqual(rows[1].returns,.7)

    def test_optimizer_updates_only_synthetic_samples_with_finite_metrics(self):
        # Artificial arrays, not a collected battle trajectory or training run.
        p=packet()
        sample=self.enc.encode(p,ChoiceController(p))
        sample.board.fill(0)
        sample.bags.fill(0)
        sample.global_features.fill(0)
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        dist,value=self.model(collate([sample]*8))
        rows=[]
        for i in range(8):
            action=i%3
            row=Transition(sample,action,float(dist.log_prob(torch.tensor([action]*8))[i].detach()),float(value[i].detach()),'synthetic')
            row.advantage=1.0 if i%2 else -1.0
            row.returns=row.advantage
            rows.append(row)
        optimizer=PPO(self.model,self.cfg)
        metrics=optimizer.update(rows)
        self.assertGreater(metrics['minibatches'],0)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(any(not torch.equal(v,self.model.state_dict()[k]) for k,v in before.items()))

    def test_checkpoint_roundtrip_rules_mismatch_and_rng_resume(self):
        optimizer=PPO(self.model,self.cfg)
        # Populate Adam state using an artificial regularization loss only.
        optimizer.optimizer.zero_grad()
        sum(p.square().sum() for p in self.model.parameters()).backward()
        optimizer.optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.pt'
            torch.manual_seed(45)
            save_checkpoint(path,self.model,optimizer.optimizer,self.enc,self.cfg,{'steps':10})
            expected=torch.rand(4)
            other=PolicyNetwork(self.enc,32,8)
            other_optimizer=PPO(other,self.cfg)
            loaded=load_checkpoint(path,self.enc,other,other_optimizer.optimizer,restore_rng=True)
            torch.testing.assert_close(torch.rand(4),expected)
            self.assertEqual(loaded['progress']['steps'],10)
            for k,v in self.model.state_dict().items():
                torch.testing.assert_close(v,other.state_dict()[k])
            self.assertEqual(len(optimizer.optimizer.state),len(other_optimizer.optimizer.state))
            a=next(iter(optimizer.optimizer.state.values()))['exp_avg']
            b=next(iter(other_optimizer.optimizer.state.values()))['exp_avg']
            torch.testing.assert_close(a,b)
            bad=Encoder({**catalog(),'rulesFingerprint':'different'})
            with self.assertRaises(ValueError):
                load_checkpoint(path,bad)

    def test_lineup_balances_decks_seats_initiative_and_disjoint_eval_seeds(self):
        specs=[lineup(i,42) for i in range(16)]
        for kind in ('random','fallback'):
            cases={(s['decks'][s['learner']],s['learner'],s['first']) for s in specs if s['opponent']==kind}
            self.assertEqual(len(cases),8)
        self.assertTrue(all(episode_seed(42,i)<2**31<=episode_seed(42,i,True) for i in range(100)))
        bad=self.cfg.copy()
        bad['decks']=list(reversed(DECK_IDS))
        with self.assertRaises(ValueError):
            validate_config(bad)


class FakeModel:
    training=False
    def eval(self):
        self.training=False
    def train(self,mode=True):
        self.training=mode
    def act(self,samples,*args,**kwargs):
        return [0]*len(samples),[0.0]*len(samples),[0.0]*len(samples)
    def values(self,samples,*args):
        return [.25]*len(samples)


class ScriptedEnv:
    """Known 4-step script tests ownership without training a game policy."""
    def __init__(self,truncated=False):
        self.truncated=truncated
        self.stage=0
        self.baseline_calls=0
    def reset(self,**kwargs):
        self.stage=0
        return packet(0,0)
    def baseline(self,*args,**kwargs):
        self.baseline_calls+=1
        return {'script':'opponent'}
    def step(self,selection,**kwargs):
        self.stage+=1
        p=packet(0 if self.stage!=2 else 1,self.stage)
        if self.stage==1:
            p['decision']={'id':'1:1','kind':'choice','allowedOperations':['select'],
                           'choice':{'min':1,'max':1,'options':[{'id':'o0','card':{'id':'energy0','key':'fire'}}]}}
        if self.stage==4:
            p.update(decision=None,terminated=not self.truncated,truncated=self.truncated,rewards=[0,0] if self.truncated else [1,-1])
            p['info'].update(winner=None if self.truncated else 0,reason='script',engineActionId='1:3',interruptedAction=self.truncated)
        return p
    def final_view(self,seat,**kwargs):
        p=packet(seat,4)
        p['decision']=None
        return p


class RolloutTests(unittest.TestCase):
    def test_only_learner_decisions_receive_terminal_reward(self):
        cfg=load_config()
        cfg.update(envs=1,gamma=1.,gae_lambda=1.)
        env=ScriptedEnv()
        rows,episodes=Collector(env,Encoder(catalog()),FakeModel(),cfg).collect(1)
        self.assertEqual(len(rows),2)
        self.assertEqual(episodes[0]['behavior']['automaticChoices'],1)
        self.assertEqual(env.baseline_calls,1)
        self.assertEqual(episodes[0]['reward'],1)
        self.assertTrue(all(abs(r.returns-1)<1e-6 for r in rows))

    def test_interrupted_transaction_is_removed_and_truncation_bootstraps(self):
        cfg=load_config()
        cfg.update(envs=1,gamma=1.,gae_lambda=1.)
        rows,episodes=Collector(ScriptedEnv(True),Encoder(catalog()),FakeModel(),cfg).collect(1)
        self.assertEqual(len(rows),1)
        self.assertEqual(episodes[0]['discardedInterruptedSteps'],1)
        self.assertTrue(all(abs(r.returns-.25)<1e-6 for r in rows))


class IntegrationTests(unittest.TestCase):
    def test_full_fixed_deck_rule_games_encode_all_action_and_resource_prefixes(self):
        encoded_steps=0
        with PokemonEnv(max_steps=350,max_turns=60) as env:
            enc=Encoder(env.catalog())
            for first in (0,1):
                p=env.reset(seed=800+first,decks=list(DECK_IDS),first=first)
                while p['decision'] is not None:
                    expected=env.baseline('fallback')
                    controller=ChoiceController(p)
                    enc.encode(p,controller)
                    encoded_steps+=1
                    if p['decision']['kind']=='action':
                        index=next(i for i,c in enumerate(p['decision']['candidates']) if c['id']==expected['actionId'])
                        selection=controller.advance(index)
                    else:
                        selection=None
                        if controller.plans:
                            selection=controller.advance(len(expected['ids']))
                        for option_id in (expected['ids'] if selection is None else []):
                            index=next(i for i,o in enumerate(p['decision']['choice']['options']) if o['id']==option_id)
                            selection=controller.advance(index)
                            if selection is None:
                                enc.encode(p,controller)
                                encoded_steps+=1
                        if selection is None:
                            tokens,mask=controller.menu()
                            index=next(i for i,t in enumerate(tokens) if t.kind=='finish')
                            self.assertTrue(mask[index])
                            selection=controller.advance(index)
                    self.assertEqual(selection,dict(operation='select',**expected) if 'ids' in expected and 'operation' not in expected else expected)
                    p=env.step(selection)
                self.assertTrue(p['terminated'] or p['truncated'])
        self.assertGreater(encoded_steps,50)

    def test_real_collection_is_read_only_for_weights_and_evaluation_preserves_sampler_rng(self):
        cfg=load_config()
        cfg.update(envs=2,max_steps=80,max_turns=12,gamma=1.)
        with PokemonEnv(size=2,max_steps=80,max_turns=12) as env:
            enc=Encoder(env.catalog())
            torch.manual_seed(123)
            model=PolicyNetwork(enc,32,8)
            before={k:v.clone() for k,v in model.state_dict().items()}
            with patch.object(PPO,'update',side_effect=AssertionError('real battle weights must not be updated in tests')):
                records,episodes=Collector(env,enc,model,cfg).collect(8)
            self.assertGreaterEqual(len(records),8)
            self.assertTrue(all(np.isfinite(r.advantage) and np.isfinite(r.returns) for r in records))
            self.assertTrue(episodes)
            state=torch.get_rng_state().clone()
            evaluate(env,enc,model,cfg,games_per_case=1,seed=345)
            torch.testing.assert_close(torch.get_rng_state(),state)
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v,before[k])

    def test_check_mode_never_constructs_optimizer_and_import_does_not_train(self):
        from training.train_ppo import main
        out=io.StringIO()
        with patch('training.train_ppo.PPO',side_effect=AssertionError('optimizer created')),contextlib.redirect_stdout(out):
            self.assertEqual(main(['--check']),0)
        result=json.loads(out.getvalue())
        self.assertFalse(result['trainingStarted'])
        self.assertFalse(result['optimizerCreated'])

    def test_actual_engine_policies_select_only_legal_commands_without_weight_updates(self):
        with PokemonEnv(max_steps=120,max_turns=20) as env:
            enc=Encoder(env.catalog())
            torch.manual_seed(17)
            model=PolicyNetwork(enc,32,8)
            before={k:v.clone() for k,v in model.state_dict().items()}
            report=evaluate(env,enc,model,load_config(),games_per_case=1,seed=912)
            self.assertEqual(report['summary']['games'],16)
            self.assertEqual(len(report['cases']),16)
            self.assertTrue(all(c['games']==1 for c in report['cases']))
            self.assertEqual(set(report['byOpponent']),{'random','fallback'})
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v,before[k])

    def test_parallel_env_matches_single_process_rollout_and_masks_concede(self):
        cfg=load_config()
        cfg.update(envs=2,max_steps=60,max_turns=10,allow_concede=False,merge_zero_cost_retreat=True)
        with PokemonEnv(size=2,max_steps=60,max_turns=10) as serial, ParallelPokemonEnv(size=2,max_steps=60,max_turns=10) as parallel:
            enc=Encoder(serial.catalog())
            torch.manual_seed(77)
            model=PolicyNetwork(enc,32,8)
            torch.manual_seed(99)
            r_serial,e_serial=Collector(serial,enc,model,cfg).collect(12)
            torch.manual_seed(99)
            r_parallel,e_parallel=Collector(parallel,enc,model,cfg).collect(12)
            self.assertEqual(len(r_serial),len(r_parallel))
            self.assertEqual([r.action for r in r_serial],[r.action for r in r_parallel])
            self.assertEqual([r.transaction_id for r in r_serial],[r.transaction_id for r in r_parallel])
            self.assertEqual(e_serial,e_parallel)
            self.assertTrue(all(not ep['learnerConceded'] for ep in e_parallel))

    def test_evaluation_summary_separates_truncations(self):
        rows=[{'terminated':True,'winner':0,'learnerSeat':0,'engineSteps':3,'learnerConceded':False},
              {'terminated':False,'winner':None,'learnerSeat':0,'engineSteps':10,'learnerConceded':False}]
        result=summarize(rows)
        self.assertEqual(result['winRateCompleted'],1)
        self.assertEqual(result['winRateAllAttempts'],.5)
        self.assertEqual(result['truncated'],1)


if __name__=='__main__':
    unittest.main()
