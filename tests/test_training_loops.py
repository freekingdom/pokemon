"""Loop/feedback regressions. No battle samples are used for optimizer updates."""
import copy
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from test_training_ppo import packet,catalog,FakeModel
from training.pokemon_env import PokemonEnv
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder,OPERATIONS
from training.rl.history import PolicyHistory,position_identity,digest
from training.rl.session import PolicySession
from training.rl.network import PolicyNetwork,collate
from training.rl.ppo import finish_trajectory,Transition
from training.rl.rollout import Collector
from training.rl.evaluation import evaluate,evaluate_modes
from training.rl.traces import TraceWriter


class CancelEnv:
    def reset(self,**kwargs):
        self.index=0;self.pending=False;self.root=None;self.result=None
        return self.view()
    def view(self):
        p=packet(0,self.index)
        if self.root is not None:
            p['info']['engineActionId']=self.root
        if self.result:
            p['info']['lastActionResult']=self.result.copy()
        if self.pending:
            p['decision']={'id':f'1:{self.index}','kind':'choice','allowedOperations':['select','cancel','back'],
                           'choice':{'title':'为哪只宝可梦附着能量？','min':1,'max':1,
                                     'options':[{'id':'o0','card':{'id':'m0','key':'charmander'},
                                                 'mon':p['observation']['state']['players'][0]['active']}]}}
        return p
    def step(self,selection,**kwargs):
        if not self.pending:
            self.root=f'1:{self.index}';self.pending=True
        elif selection.get('operation')=='cancel':
            self.pending=False;self.result={'id':self.root,'status':'cancelled','seat':0,'type':'play'}
        elif selection.get('operation')=='back':
            pass
        else:
            self.pending=False;self.result={'id':self.root,'status':'completed','seat':0,'type':'play'}
        self.index+=1
        return self.view()
    def truncate(self,reason='policy_loop',**kwargs):
        p=self.view();p.update(decision=None,truncated=True,terminated=False,rewards=[0,0])
        p['info'].update(reason=reason,winner=None,interruptedAction=self.pending)
        if self.pending:
            self.result={'id':self.root,'status':'interrupted','seat':0,'type':'play'}
            p['info']['lastActionResult']=self.result.copy()
        return p
    def final_view(self,seat,**kwargs):
        p=self.view();p['player']=seat;p['decision']=None
        return p


class CancelPolicy(FakeModel):
    def act(self,samples,*args,**kwargs):
        actions=[]
        for sample in samples:
            kinds=sample.candidates[:,:len(OPERATIONS)].argmax(-1)
            target=OPERATIONS.index('cancel') if OPERATIONS.index('cancel') in kinds else OPERATIONS.index('play')
            actions.append(next(i for i,k in enumerate(kinds) if k==target and sample.mask[i]))
        return actions,[0.]*len(actions),[.7]*len(actions)
    def values(self,*args):
        raise AssertionError('A policy-loop failure must not bootstrap its own value')


class BackPolicy(CancelPolicy):
    def act(self,samples,*args,**kwargs):
        actions=[]
        for sample in samples:
            kinds=sample.candidates[:,:len(OPERATIONS)].argmax(-1)
            target=OPERATIONS.index('back') if OPERATIONS.index('back') in kinds else OPERATIONS.index('play')
            actions.append(next(i for i,k in enumerate(kinds) if k==target and sample.mask[i]))
        return actions,[0.]*len(actions),[.7]*len(actions)


class HistoryTests(unittest.TestCase):
    def test_first_cancel_is_free_repetition_is_visible_and_menu_is_not_pruned(self):
        env=CancelEnv();p=env.reset();enc=Encoder(catalog());session=PolicySession(enc,load_config())
        original_mask=ChoiceController(p,allow_concede=session.allow_concede).menu()[1]
        encoded,f=session.prepare(p)
        self.assertEqual(f['repeatCount'],1)
        self.assertEqual(session.prepare(p)[1]['repeatCount'],1)  # reads cannot inflate visits
        p,_=session.step(p,0,{},.2,env)
        session.prepare(p)
        cancel=next(i for i,t in enumerate(session.controller.menu()[0]) if t.kind=='cancel')
        p,trace=session.step(p,cancel,{},.2,env)
        self.assertEqual(trace['outcome'],'cancelled')
        encoded,f=session.prepare(p)
        self.assertEqual(f['repeatCount'],2);self.assertEqual(f['penalty'],0)
        self.assertEqual(session.controller.menu()[1],original_mask)
        self.assertGreater(encoded.candidates[0,enc.action_stats_offset+1],0)  # cancellation count
        self.assertTrue(any(e['status']=='cancelled' for e in session.history.events))
        p,_=session.step(p,0,{},.2,env);session.prepare(p)
        p,trace=session.step(p,cancel,{},.2,env)
        self.assertEqual(trace['cancelStreak'],2)
        self.assertAlmostEqual(trace['cancelPenalty'],-.02)
        _,f=session.prepare(p)
        self.assertEqual(f['repeatCount'],3);self.assertEqual(f['penalty'],0)
        self.assertAlmostEqual(f['penaltyTotal'],-.02)
        self.assertAlmostEqual(session.prepare(p)[1]['penaltyTotal'],-.02)
        self.assertEqual(session.controller.menu()[1],original_mask)

    def test_cost_follows_repeated_origin_and_resets_after_visible_progress(self):
        env=CancelEnv();p=env.reset();session=PolicySession(Encoder(catalog()),load_config())
        for i,cost in enumerate((0.,-.02,-.04,0.)):
            if i==3:
                p['observation']['state']['players'][0]['active']['damage']=10
            session.prepare(p)
            p,_=session.step(p,0,{},.2,env)
            session.prepare(p)
            cancel=next(i for i,t in enumerate(session.controller.menu()[0]) if t.kind=='cancel')
            p,trace=session.step(p,cancel,{},.2,env)
            self.assertAlmostEqual(trace['cancelPenalty'],cost)
        self.assertEqual(session.summary()['repeatCancellations'],2)

    def test_semantic_repetition_ignores_hidden_cards_ids_order_names_logs_and_stale_context(self):
        a=packet();b=copy.deepcopy(a)
        b['decision']['id']='1:200'
        b['info']['actionContext']={'cardKey':'other-stale-context'}
        b['observation']['state']['logs']=[{'text':'SECRET LOG'}]
        b['observation']['state']['players'][1]['hand']=[{'hidden':True,'key':'SECRET'}]
        b['observation']['state']['players'][0]['hand'][0]['id']='new-instance'
        b['decision']['candidates'][0]['action']['id']='new-instance'
        b['decision']['candidates'].reverse()
        self.assertEqual(digest(position_identity(a,ChoiceController(a))),digest(position_identity(b,ChoiceController(b))))
        self.assertNotIn('SECRET',json.dumps(position_identity(b)))

    def test_meaningful_resource_or_turn_changes_clear_active_loop_and_history_is_bounded(self):
        env=CancelEnv();p=env.reset();h=PolicyHistory(load_config());c=ChoiceController(p)
        self.assertEqual(h.begin(p,c)['repeatCount'],1)
        p['decision']['id']='1:1';p['observation']['state']['players'][0]['active']['energies']=[{'key':'fire','id':'e'}]
        self.assertEqual(h.begin(p,ChoiceController(p))['repeatCount'],1)
        p['observation']['state']['turn']+=1;p['decision']['id']='1:2'
        self.assertEqual(h.begin(p,ChoiceController(p))['repeatCount'],1)
        for i in range(40):
            h.record(p,ChoiceController(p),ChoiceController(p).menu()[0][0],None,None)
        self.assertLessEqual(len(h.events),12)

    def test_action_features_do_not_inherit_last_played_card_and_history_changes_network_input(self):
        enc=Encoder(catalog());p=packet();p['info']['actionContext']={'cardKey':'fire'}
        c=ChoiceController(p);empty=enc.encode(p,c)
        self.assertEqual(empty.candidate_cards[1,0],0)
        h=PolicyHistory(load_config());h.begin(p,c)
        h.record(p,c,c.menu()[0][0],None,None)
        encoded=enc.encode(p,c,h)
        self.assertFalse(np.array_equal(empty.recent_features,encoded.recent_features))
        self.assertFalse(np.array_equal(empty.global_features,encoded.global_features))
        np.testing.assert_array_equal(empty.mask,encoded.mask)

    def test_setup_place_return_cycle_is_detected_without_removing_either_action(self):
        env=CancelEnv();p=env.reset();s=p['observation']['state'];s['phase']='setup'
        s['players'][0]['active']=None
        session=PolicySession(Encoder(catalog()),load_config())
        for cycle in range(8):
            p['decision']['id']=f'1:{cycle*2}'
            _,feedback=session.prepare(p)
            self.assertEqual(feedback['repeatCount'],cycle+1)
            self.assertEqual(feedback['stop'],cycle==7)
            if feedback['stop']:
                break
            controller=session.controller;token=controller.menu()[0][0]
            session.history.record(p,controller,token,{'actionId':'a0'},None);session.controller=None
            placed=copy.deepcopy(p);placed['decision']['id']=f'1:{cycle*2+1}'
            placed['observation']['state']['players'][0]['active']=packet()['observation']['state']['players'][0]['active']
            placed['decision']['candidates'][0]['action']={'type':'setupReturn','id':'m0'}
            session.prepare(placed)
            controller=session.controller;token=controller.menu()[0][0]
            self.assertTrue(controller.menu()[1][0])
            session.history.record(placed,controller,token,{'actionId':'a0'},None);session.controller=None


class FeedbackTests(unittest.TestCase):
    def test_cancel_loop_is_bounded_and_has_learning_failure_but_no_fake_game_winner(self):
        for mode in ('joint','cancel_only'):
            with self.subTest(cancel_credit_mode=mode):
                cfg=load_config();cfg.update(envs=1,gamma=1.,gae_lambda=1.,cancel_credit_mode=mode)
                rows,episodes=Collector(CancelEnv(),Encoder(catalog()),CancelPolicy(),cfg).collect(1)
                e=episodes[0]
                self.assertEqual(e['reason'],'policy_loop');self.assertTrue(e['truncated']);self.assertFalse(e['terminated'])
                self.assertIsNone(e['winner']);self.assertEqual(e['reward'],0)
                self.assertEqual(e['terminalLearningReward'],-1);self.assertEqual(e['bootstrapValue'],0)
                self.assertLessEqual(e['policySteps'],cfg['loop_stop_after']*2)
                self.assertLess(e['appliedLoopPenalty'],0)
                self.assertGreaterEqual(e['appliedLoopPenalty'],-cfg['loop_penalty_cap'])
                self.assertTrue(all(r.outcome=='cancelled' for r in rows))
                self.assertAlmostEqual(rows[0].returns,-1+e['appliedLoopPenalty'])
                self.assertAlmostEqual(e['appliedLoopPenalty'],e['loopPenalty'])
                self.assertEqual(rows[0].advantage,0.)
                self.assertEqual(rows[1].advantage,0.)
                self.assertAlmostEqual(rows[3].advantage,-.02)
                self.assertLessEqual(rows[-1].advantage,-1.)
                if mode=='joint':
                    self.assertAlmostEqual(rows[2].advantage,-.02)
                    self.assertEqual(rows[-2].advantage,rows[-1].advantage)
                    self.assertTrue(rows[2].actor_active and rows[-2].actor_active)
                else:
                    self.assertEqual(rows[2].advantage,0.)
                    self.assertEqual(rows[-2].advantage,0.)
                    self.assertFalse(rows[2].actor_active)
                    self.assertTrue(rows[3].actor_active)
                    self.assertFalse(rows[-2].actor_active)
                    self.assertTrue(rows[-1].actor_active)
                    self.assertIs(rows[2].credit_group,rows[3].credit_group)
                    self.assertIs(rows[-2].credit_group,rows[-1].credit_group)

    def test_cancel_cost_at_external_limit_is_not_lost_or_bootstrapped_into_actor(self):
        class LimitedEnv(CancelEnv):
            def step(self,selection,**kwargs):
                p=super().step(selection,**kwargs)
                if self.index==4:
                    p.update(decision=None,truncated=True,terminated=False,rewards=[0,0])
                    p['info'].update(reason='max_steps',winner=None)
                return p

        class LimitedPolicy(CancelPolicy):
            def values(self,*args):
                return [.7]

        for mode,expected in (('joint',[0.,0.,-.02,-.02]),('cancel_only',[0.,0.,0.,-.02])):
            with self.subTest(cancel_credit_mode=mode):
                cfg=dict(load_config(),envs=1,cancel_credit_mode=mode)
                rows,episodes=Collector(LimitedEnv(),Encoder(catalog()),LimitedPolicy(),cfg).collect(1)
                self.assertEqual(len(rows),4)
                self.assertAlmostEqual(episodes[0]['appliedLoopPenalty'],-.02)
                self.assertEqual(episodes[0]['repeatCancellations'],1)
                self.assertEqual([r.advantage for r in rows],expected)
                self.assertAlmostEqual(rows[-1].returns,.68)

    def test_back_loop_retains_culprit_steps_as_failure_instead_of_dropping_its_feedback(self):
        cfg=load_config();cfg.update(envs=1,gamma=1.,gae_lambda=1.)
        rows,episodes=Collector(CancelEnv(),Encoder(catalog()),BackPolicy(),cfg).collect(1)
        e=episodes[0]
        self.assertEqual(e['reason'],'policy_loop');self.assertEqual(e['discardedInterruptedSteps'],0)
        self.assertGreater(e['retainedLoopInterruptedSteps'],0)
        self.assertTrue(all(r.outcome=='loop_interrupted' for r in rows))
        self.assertLess(rows[0].returns,0)

    def test_legitimate_back_and_cancel_are_still_selectable(self):
        env=CancelEnv();p=env.reset();session=PolicySession(Encoder(catalog()),load_config())
        session.prepare(p);p,_=session.step(p,0,{},0,env);session.prepare(p)
        tokens,mask=session.controller.menu()
        self.assertTrue(mask[next(i for i,t in enumerate(tokens) if t.kind=='back')])
        back=next(i for i,t in enumerate(tokens) if t.kind=='back')
        p,_=session.step(p,back,{},0,env);_,f=session.prepare(p)
        self.assertEqual(f['penalty'],0);self.assertFalse(f['stop'])
        cancel=next(i for i,t in enumerate(session.controller.menu()[0]) if t.kind=='cancel')
        p,_=session.step(p,cancel,{},0,env);_,f=session.prepare(p)
        self.assertEqual(f['penalty'],0);self.assertFalse(f['stop'])

    def test_partial_external_action_restores_history_before_its_selections(self):
        env=CancelEnv();p=env.reset();session=PolicySession(Encoder(catalog()),load_config())
        session.prepare(p);p,_=session.step(p,0,{},0,env);session.prepare(p)
        snapshot=session.external_bootstrap(env.final_view(0),transaction='1:0')
        self.assertEqual(len(session.history.events),0)
        self.assertEqual(float(snapshot.recent_features.sum()),0)

    def test_bootstrap_in_a_new_turn_clears_old_repeat_counters_without_adding_a_visit(self):
        env=CancelEnv();p=env.reset();session=PolicySession(Encoder(catalog()),load_config())
        session.prepare(p)
        final=env.final_view(0);final['observation']['state']['turn']+=1
        session.external_bootstrap(final)
        self.assertEqual(session.history.facts,{})
        self.assertEqual(len(session.history.visits),0)

    def test_step_penalty_and_terminal_reward_are_combined_once(self):
        rows=[Transition(None,0,0,.2,'x'),Transition(None,0,0,.3,'y')]
        rows[-1].reward=-.02
        finish_trajectory(rows,1,0,1,1)
        self.assertAlmostEqual(rows[0].returns,.98);self.assertAlmostEqual(rows[-1].returns,.98)


class TraceTests(unittest.TestCase):
    def test_probabilities_match_distribution_and_padding_is_excluded(self):
        enc=Encoder(catalog());p=packet();sample=enc.encode(p,ChoiceController(p));model=PolicyNetwork(enc,32,8)
        with torch.no_grad():
            dist,_=model(collate([sample]))
        actions,logps,_,details=model.analyze([sample],deterministic=True,top_k=0)
        detail=details[0]
        self.assertAlmostEqual(detail['chosenProbability'],float(dist.probs[0,actions[0]]),places=6)
        self.assertAlmostEqual(detail['concedeProbability'],float(dist.probs[0,2]),places=6)
        self.assertAlmostEqual(sum(r['probability'] for r in detail['topCandidates']),1,places=5)

    def test_stream_writer_is_exclusive_and_probability_trace_excludes_hidden_opponent_cards(self):
        env=CancelEnv();p=env.reset();p['observation']['state']['players'][1]['hand']=[{'hidden':True,'key':'SECRET'}]
        enc=Encoder(catalog());session=PolicySession(enc,load_config());sample,_=session.prepare(p);model=PolicyNetwork(enc,32,8)
        actions,_,values,details=model.analyze([sample],deterministic=True,top_k=0)
        p,trace=session.step(p,actions[0],details[0],values[0],env)
        self.assertNotIn('SECRET',json.dumps(trace))
        self.assertIn('chosenProbability',trace);self.assertIn('visiblePosition',trace)
        selected=next(c for c in trace['topCandidates'] if c['selection']==trace['selection'])
        self.assertAlmostEqual(trace['chosenProbability'],selected['probability'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.jsonl'
            with TraceWriter(path) as writer:
                writer(trace)
            self.assertEqual(json.loads(path.read_text())['event'],'policy_step')
            with self.assertRaises(FileExistsError):
                TraceWriter(path)

    def test_paired_modes_match_seeds_and_do_not_overwrite_either_trace(self):
        cfg=load_config()
        with tempfile.TemporaryDirectory() as directory,PokemonEnv(max_steps=8,max_turns=3) as env:
            enc=Encoder(env.catalog());model=PolicyNetwork(enc,32,8)
            state=torch.get_rng_state().clone()
            output=Path(directory)/'eval.json';trace=Path(directory)/'eval.trace.jsonl'
            reports=evaluate_modes(env,enc,model,cfg,1,output=output,trace_path=trace)
            self.assertEqual(set(reports),{'sampled','deterministic'})
            self.assertEqual([r['seed'] for r in reports['sampled']['episodes']],
                             [r['seed'] for r in reports['deterministic']['episodes']])
            torch.testing.assert_close(torch.get_rng_state(),state)
            self.assertTrue(model.training)
            for mode,report in reports.items():
                self.assertEqual(report['deterministic'],mode=='deterministic')
                self.assertEqual(report['summary']['games'],16)
                self.assertTrue((Path(directory)/report['traceFile']).is_file())
                self.assertTrue((Path(directory)/f'eval-{mode}.json').is_file())
            with self.assertRaises(ValueError):
                evaluate_modes(env,enc,model,cfg,1,output=Path(directory)/'new.json',trace_path=trace)
            self.assertFalse((Path(directory)/'new-sampled.json').exists())
            no_trace=evaluate_modes(env,enc,model,cfg,1,output=Path(directory)/'quiet.json',trace_path=None)
            for mode,report in no_trace.items():
                self.assertFalse(report['traceRecorded'])
                self.assertIsNone(report['traceFile'])
                self.assertTrue((Path(directory)/f'quiet-{mode}.json').is_file())

    def test_real_evaluation_has_step_probabilities_results_and_unchanged_weights(self):
        events=[];cfg=load_config()
        with PokemonEnv(max_steps=80,max_turns=12) as env:
            enc=Encoder(env.catalog());torch.manual_seed(12);model=PolicyNetwork(enc,32,8)
            before={k:v.clone() for k,v in model.state_dict().items()}
            report=evaluate(env,enc,model,cfg,1,99,trace_sink=events.append)
            self.assertTrue(report['traceRecorded'])
            self.assertEqual(sum(e['event']=='episode_end' for e in events),16)
            policy=[e for e in events if e['event']=='policy_step']
            self.assertTrue(policy)
            self.assertTrue(all(0<=e['chosenProbability']<=1 for e in policy))
            self.assertTrue(any(e['event']=='engine_result' for e in events))
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v,before[k])


if __name__=='__main__':
    unittest.main()
