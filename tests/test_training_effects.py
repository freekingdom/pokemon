"""v5 tests use synthetic decisions, no optimizer or training jobs."""
import itertools
import unittest
import numpy as np
from test_training_ppo import packet,catalog
from training.rl.behavior import Behavior,summarize_behavior
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.history import position_identity
from training.rl.session import PolicySession


def payment(n=4):
    p=packet(index=1)
    options=[dict(id=f'o{i}',card=dict(key='fire',id=str(i))) for i in range(n)]
    plans=[dict(count=i,remaining=n-i,damage=50*i,hpLoss=min(120,i*50),
                hpAfter=max(0,120-i*50),knockOut=i>=3) for i in range(n+1)]
    p['decision']=dict(id='1:1',kind='choice',allowedOperations=['select','cancel','back'],
                       choice=dict(min=0,max=n,options=options,resource=dict(kind='damage',zone='hand',plans=plans)))
    return p


class EffectsTests(unittest.TestCase):
    def test_all_subsets_and_cancel_back_still_reachable(self):
        for n in range(6):
            for count in range(n+1):
                for subset in itertools.combinations(range(n),count):
                    c=ChoiceController(payment(n))
                    self.assertTrue(all(c.menu()[1]))
                    selection=c.advance(count)
                    if 0<count<n:
                        self.assertIsNone(selection)
                        for index in subset:
                            selection=c.advance(index)
                            self.assertFalse(c.menu()[1][index])
                    self.assertEqual(selection['ids'],[f'o{i}' for i in subset])
        for amount in (None,2):
            for operation in ('cancel','back'):
                c=ChoiceController(payment())
                if amount:
                    c.advance(amount)
                    c.advance(1)
                index=next(i for i,t in enumerate(c.menu()[0]) if t.kind==operation)
                self.assertEqual(c.advance(index),dict(decisionId='1:1',operation=operation,ids=[]))

    def test_amount_features_are_exact_and_history_knows_the_committed_quantity(self):
        p=payment()
        enc=Encoder(catalog())
        session=PolicySession(enc,load_config())
        encoded,_=session.prepare(p)
        rows=encoded.candidates[:,enc.effect_offset:]
        np.testing.assert_allclose(rows[:5,6],np.arange(5)*50/600)
        np.testing.assert_allclose(rows[:5,5],np.arange(4,-1,-1)/10)
        np.testing.assert_allclose(rows[:5,9],[0,0,0,1,1])
        np.testing.assert_allclose(rows[:5,11],.3)
        self.assertFalse(rows[5:].any())
        before=position_identity(p,session.controller)
        _,trace=session.step(p,3,{'topCandidates':[dict(index=2,probability=.2)]},0,None)
        self.assertEqual(trace['selection']['hpLoss'],120)
        self.assertEqual(trace['topCandidates'][0]['selection']['hpAfter'],20)
        self.assertIsNone(trace['request'])
        self.assertNotEqual(position_identity(p,session.controller),before)
        encoded,feedback=session.prepare(p)
        self.assertEqual(feedback['repeatCount'],1)
        self.assertAlmostEqual(encoded.global_features[-1],.3)
        self.assertNotIn('finish',[t.kind for t in session.controller.menu()[0]])
        self.assertEqual(encoded.candidates[0,enc.effect_offset+9],1)
        legacy=PolicySession(Encoder(catalog(),legacy=True),load_config())
        old,_=legacy.prepare(p)
        # V8 adds three attack-index features before the effect block.
        self.assertEqual(old.candidates.shape[1],legacy.encoder.effect_offset)
        self.assertEqual(enc.effect_offset,legacy.encoder.effect_offset+3)
        self.assertEqual(legacy.controller.menu()[0][0].kind,'option')

    def test_basic_hand_cost_includes_partial_selection_and_finish(self):
        p=payment()
        ch=p['decision']['choice']
        ch['resource']=dict(kind='hand',direction=-1,basicInHand=4,
             attackByDelta=[dict(damage=50*i,hpLoss=min(120,i*50),knockOut=i>=3) for i in range(4,-1,-1)])
        c=ChoiceController(p)
        c.advance(0)
        enc=Encoder(catalog())
        rows=enc.encode(p,c).candidates[:,enc.effect_offset:]
        np.testing.assert_allclose(rows[1,12:15],[-1,-.2,.2])
        np.testing.assert_allclose(rows[4,12:15],[-1,-.1,.3])
        np.testing.assert_allclose(rows[1,22:26],[1,100/600,100/600,0])
        np.testing.assert_allclose(rows[4,22:26],[1,150/600,120/600,1])

        # A masked, already selected energy must never count twice even if
        # it is the only basic Energy among mixed discard candidates.
        for item in ch['options'][1:]:
            item['card']['key']='charmander'
        ch['resource']['attackByDelta']=ch['resource']['attackByDelta'][:2]
        rows=enc.encode(p,c).candidates[:,enc.effect_offset:]
        np.testing.assert_allclose(rows[1,12:15],[-1,-.1,.3])

    def test_only_unique_mandatory_visible_choices_can_skip_the_policy(self):
        s=PolicySession(Encoder(catalog()),load_config())
        p=payment(1)
        d=p['decision']
        d['allowedOperations']=['select']
        self.assertIsNone(s.forced_request(p))
        ch=d['choice']
        del ch['resource']
        ch['min']=1
        for op in ('cancel','back'):
            d['allowedOperations']=['select',op]
            self.assertIsNone(s.forced_request(p))
        d['allowedOperations']=['select']
        ch['view']=[]
        self.assertIsNone(s.forced_request(p))
        del ch['view']
        ch['options'][0]['card']={'hidden':True}
        self.assertIsNone(s.forced_request(p))
        ch['options'][0]['card']={'key':'fire'}
        self.assertEqual(s.forced_request(p)['ids'],['o0'])
        self.assertEqual(s.behavior.automatic,1)

    def test_measurements_only_count_completed_learner_actions_once(self):
        b=Behavior()
        p=packet()
        p['observation']['state']['players'][0]['active']['stack'][-1]['key']='gholdengo'
        facts=dict(kind='attack',options=[{'before':dict(attacks=[
            dict(index=0,usable=True,knockOutPossible=True)])}])
        p['decision']['candidates'][0]=dict(action=dict(type='attack',index=0),features=dict(ruleFacts=facts))
        p['decision']['candidates'].append(dict(action=dict(type='play'),features=dict(cardKey='gholdengo',
             ruleFacts=dict(kind='evolution',options=[dict(after=dict(cardKey='gholdengo'))]))))
        for index,status,loss in [(3,'cancelled',0),(3,'completed',0),(0,'interrupted',0),
                                  (0,'completed',0),(0,'completed',120),(1,'completed',0)]:
            b.start(p,index)
            if index==0:
                b.payment_selected(payment(),dict(operation='select',ids=['o0','o1','o2'] if loss else []))
            b.settle({'info':{'lastActionResult':dict(id='other',status='completed')}})
            result=dict(id='1:0',status=status,attack=dict(hpLoss=loss,activeKO=bool(loss),knockOuts=int(bool(loss))))
            for _ in range(2):
                b.settle({'info':{'lastActionResult':result}})
        row=dict(learnerDeck='preset-gholdengo',terminated=True,winner=0,learnerSeat=0,reason='拿完全部奖赏卡',
                 cancellations=3,repeatCancellations=2,behavior=b.summary())
        stats=summarize_behavior([row])
        self.assertEqual(stats['mainEvolution']['gholdengo']['evolutions'],1)
        self.assertEqual(stats['mainEvolution']['gholdengo']['rate'],1)
        self.assertEqual(stats['attacks'],2)
        self.assertEqual(stats['hpLoss'],120)
        self.assertEqual(stats['damagingAttackRate'],.5)
        self.assertEqual(stats['zeroSpentWithEnergy'],1)
        self.assertEqual(stats['spentEnergy'],3)
        self.assertEqual(stats['noEnergyAttacks'],0)
        self.assertEqual(stats['knockoutOpportunities'],3)
        self.assertEqual(stats['missedKnockouts'],2)
        self.assertEqual(stats['prizeWinShare'],1)
        self.assertEqual(stats['repeatCancellationRate'],2/3)
        self.assertIsNone(summarize_behavior([])['damagingAttackRate'])
        self.assertEqual(load_config()['total_steps'],300000)

    def test_frozen_game_stats_equal_unique_engine_results(self):
        from training.pokemon_env import PokemonEnv
        from training.rl.encoding import DECK_IDS
        with PokemonEnv(max_steps=480,max_turns=75) as env:
            enc=Encoder(env.catalog())
            for seed in (22,23):
                self.compare_game(env,enc,DECK_IDS,seed)

    def compare_game(self,env,enc,decks,seed):
        sessions=[PolicySession(enc,load_config()) for _ in decks]
        p=env.reset(seed=seed,decks=list(decks),first=seed%2)
        resolved={}
        resources=0
        while p['decision']:
            session=sessions[p['player']]
            d=p['decision']
            resources+=int(d.get('choice',{}).get('resource',{}).get('kind')=='damage')
            expected=env.baseline('fallback')
            forced=session.forced_request(p)
            if forced is not None:
                self.assertEqual(forced['ids'],expected['ids'])
                p=env.step(forced)
            else:
                ids=list(expected.get('ids',[]))
                while True:
                    encoded,_=session.prepare(p)
                    self.assertTrue(np.isfinite(encoded.candidates).all())
                    tokens,_=session.controller.menu()
                    if d['kind']=='action':
                        index=next(i for i,c in enumerate(d['candidates']) if c['id']==expected['actionId'])
                    elif tokens[0].kind=='amount':
                        index=len(ids)
                    elif ids:
                        key=ids.pop(0)
                        index=next(i for i,o in enumerate(d['choice']['options']) if o['id']==key)
                    else:
                        index=next(i for i,t in enumerate(tokens) if t.kind=='finish')
                    p,trace=session.step(p,index,{},0,env,capture_trace=False)
                    if trace['request']:
                        break
            # A pending engine choice can still carry the previous result.
            result=p['info'].get('lastActionResult')
            if result and 'attack' in result:
                resolved[result['id']]=result['attack']
            for observer in sessions:
                observer.result(p)
        rows=[dict(learnerDeck=decks[i],learnerSeat=i,terminated=p['terminated'],winner=p['info']['winner'],
                   reason=p['info']['reason'],**s.summary()) for i,s in enumerate(sessions)]
        stats=summarize_behavior(rows)
        self.assertEqual(stats['attacks'],len(resolved))
        self.assertEqual(stats['hpLoss'],sum(h['hpLoss'] for h in resolved.values()))
        self.assertEqual(stats['resourceAttacks'],resources)
        return stats
