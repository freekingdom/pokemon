import copy
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import torch

from training.pokemon_env import PokemonEnv
from training.rl.checkpoint import load_checkpoint
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.self_play import parse_opponent_mix
from training.rl.stage7 import ROOT, Curriculum, bind_plan, fingerprint, summary
from training.rl.stage7_audit import AuditSession
from training.rl.stage7_eval import Panel
from training.stage7_migrate import STAGE6, migrate, remap


class Stage7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with PokemonEnv() as env:
            cls.catalog = env.catalog()
        cls.old = Encoder(json.loads(STAGE6.read_text()))
        cls.new = Encoder(cls.catalog)
        cls.cfg = load_config(ROOT/'training/configs/stage7.json')
        bind_plan(cls.cfg, cls.catalog)
        cls.plan = Curriculum(cls.cfg, cls.catalog)
        cls.mix = parse_opponent_mix(cls.cfg['opponent_mix'])

    def test_strict_migration_and_old_decisions(self):
        ckpt = ROOT/'models/ppo-stage6-all11-u1300-best.pt'
        if not ckpt.exists():
            self.skipTest('Original Stage6 weight missing')
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'init.pt'
            info = migrate(ckpt, path)
            self.assertEqual((info['oldCards'], info['newCards']), (183,239))
            self.assertGreater(info['probes'], 100)
            self.assertLess(info['maxTableError'], 1e-6)
            data = load_checkpoint(path, self.new, evaluation_only=True)
            self.assertTrue(data['initializationOnly'])
            self.assertNotIn('optimizer', data)
            self.assertEqual(data['model']['card_rules'].shape,(240,168))
            with self.assertRaises(FileExistsError):
                migrate(ckpt, path)
            with self.assertRaises(ValueError):
                load_checkpoint(ckpt, self.new)
            base = load_checkpoint(ckpt,self.old)
            bad = copy.deepcopy(self.catalog)
            bad['cards']['joltik']['hp'] += 10
            with self.assertRaisesRegex(ValueError, 'features changed'):
                remap(self.old,Encoder(bad),base['model'],base['config'])

    def test_balanced_schedule_and_reproducible_restarts(self):
        self.assertEqual(self.plan.missing, [])
        self.assertEqual(len(self.plan.custom), 8)
        self.assertEqual(len(self.cfg['stage7']['new_keys']), 56)
        draws = [self.plan.match(i,self.mix) for i in range(2000)]
        for i in range(0,2000,100):
            self.assertEqual(Counter(s['sampleGroup'] for s,_,_ in draws[i:i+100]),
                             self.cfg['stage7']['weights'])
        self.assertEqual(draws[129], Curriculum(self.cfg,self.catalog).match(129,self.mix))
        self.assertEqual({s['decks'][s['learner']] for s,_,_ in draws},set(self.plan.ids))
        self.assertTrue(all(s['seed']<2**31 for s,_,_ in draws))
        self.assertTrue(all(all(m['fingerprints']) for _,_,m in draws))
        self.assertLess(abs(sum(s['reference'] for s,_,_ in draws)/2000-.25),.04)
        self.assertLess(abs(sum(s['opponent']=='teacher' for s,_,_ in draws)/2000-.20),.04)
        for spec, decks, _ in draws:
            for name, d in zip(spec['decks'], decks):
                if name in self.plan.custom:
                    self.assertEqual(sum(d['list'].values()),60)
                    self.assertEqual(name,d['id'])

    def test_validation_and_plan_binding(self):
        for bad in ('weight','unknown','size','duplicate','coverage'):
            cfg = copy.deepcopy(self.cfg)
            p = cfg['stage7']
            if bad=='weight':
                p['weights']['balanced']=-1
            elif bad=='unknown':
                p['custom'][0]['list']['not-a-card']=1
            elif bad=='size':
                p['custom'][0]['list']['jet']=3
            elif bad=='coverage':
                p['custom'].pop()
            else:
                p['custom'][1]['id']=p['custom'][0]['id']
            self.assertNotEqual(fingerprint(p),fingerprint(self.cfg['stage7']))
            with self.assertRaises(ValueError):
                Curriculum(cfg,self.catalog)

    def test_panels_balanced_and_disjoint(self):
        panel = Panel(self.plan,71,'u1300',1)
        self.assertEqual(len(panel.cases),19*4)
        self.assertEqual(len(Panel(self.plan,71,'teacher',2,full=True).cases),2*4*19**2)
        for i in range(len(panel.cases)):
            spec, decks, meta = panel.match(i,self.mix)
            self.assertGreaterEqual(spec['seed'], 2**31)
            self.assertTrue(all(meta['fingerprints']))
            self.assertTrue(spec['reference'])
        for name in self.plan.ids:
            self.assertEqual({(s,f) for d,_,s,f in panel.cases if d==name},{(0,0),(0,1),(1,0),(1,1)})

    def test_charge_cancel_completion_and_no_double_count(self):
        a = AuditSession(self.new,self.cfg)
        player = {'active':None,'bench':[dict(id='x',stack=[dict(id='x',key='ironHands')],
                    energies=[dict(id='y',key='lightning')])]}
        def submit(status):
            a.transactions = dict(id='r',seat=0,turn=2,phase='play',kind='attack',key='joltik',
                                  energy={},tops={'x'},excess=0,options={'ironHands'})
            p = dict(info=dict(lastActionResult=dict(id='r',status=status)),
                     observation=dict(state=dict(players=[player])))
            a._settle(p)
            a._settle(p)
        submit('cancelled')
        self.assertEqual(a.stats, {})
        submit('completed')
        self.assertEqual(a.targets, {'ironHands':1})
        a.turns.update({4,6})
        a.attacked.add(4)
        audit=a.summary()['stage7']
        self.assertEqual(audit['stats']['afterCharge1Attacks'],1)
        self.assertEqual(audit['stats']['afterCharge2Attacks'],0)
        self.assertEqual(audit['stats']['chargesWithIronHandsOption'],1)
        self.assertEqual(summary([dict(stage7=audit,learnerDeck='test',opponent='teacher')])['joltikTargets'],
                         {'ironHands':1})

    def test_excess_energy_only_above_available_ko(self):
        a=AuditSession(self.new,self.cfg)
        a.transactions=dict(id='r',key='ragingBolt',kind='attack',excess=0)
        packet=dict(info=dict(engineActionId='r'),decision=dict(choice=dict(resource={
            'kind':'damage','plans':[dict(count=i,knockOut=(i>=2)) for i in range(5)]})))
        a._choice(packet,dict(operation='select', ids=['a','b','c','d']))
        self.assertEqual(a.transactions['excess'],2)
