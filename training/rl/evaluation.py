"""Frozen policy, held-out seeds, both decks/seats/initiative vs both baselines."""
import math
import torch
from .choices import ChoiceController
from .rollout import lineup


def summarize(rows):
    n=len(rows)
    completed=[r for r in rows if r['terminated']]
    wins=sum(r['winner']==r['learnerSeat'] for r in completed)
    draws=sum(r['winner']=='tie' for r in completed)
    total=len(completed)
    interval=None
    if total:
        z=1.96
        center=(wins/total+z*z/(2*total))/(1+z*z/total)
        margin=z*math.sqrt(wins/total*(1-wins/total)/total+z*z/(4*total*total))/(1+z*z/total)
        interval=[max(0,center-margin),min(1,center+margin)]
    return {'games':n,'completed':total,'wins':wins,'draws':draws,'losses':total-wins-draws,
            'truncated':n-total,'winRateCompleted':wins/total if total else None,
            'winRateAllAttempts':wins/n if n else None,'winRate95Wilson':interval,
            'meanEngineSteps':sum(r['engineSteps'] for r in rows)/n if n else 0,
            'learnerConcessions':sum(r['learnerConceded'] for r in rows)}


def evaluate(env,encoder,model,config,games_per_case=10,seed=2026,device='cpu',deterministic=False):
    if games_per_case<1:
        raise ValueError('games_per_case must be positive')
    episodes=[]
    was_training=model.training
    # Evaluation never consumes the training policy sampler's RNG tape.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.eval()
        try:
            for kind in ('random','fallback'):
                for case in range(8):
                    for repeat in range(games_per_case):
                        spec=lineup(case+repeat*8,seed,evaluation=True,opponent=kind)
                        p=env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'])
                        controller=None
                        conceded=False
                        while p['decision'] is not None:
                            if p['player']==spec['learner']:
                                controller=controller or ChoiceController(p)
                                action=model.act([encoder.encode(p,controller)],device,deterministic)[0][0]
                                if p['decision']['kind']=='action' and p['decision']['candidates'][action]['action']['type']=='concede':
                                    conceded=True
                                selection=controller.advance(action)
                                if selection is None:
                                    continue
                                controller=None
                            else:
                                selection=env.baseline(kind)
                            p=env.step(selection)
                        episodes.append({'opponent':kind,'learnerDeck':spec['decks'][spec['learner']],
                                         'learnerSeat':spec['learner'],'first':spec['first'],'seed':spec['seed'],
                                         'winner':p['info']['winner'],'terminated':p['terminated'],'truncated':p['truncated'],
                                         'engineSteps':p['steps'],'learnerConceded':conceded,'reason':p['info']['reason']})
        finally:
            model.train(was_training)
    groups={}
    for kind in ('random','fallback'):
        groups[kind]=summarize([r for r in episodes if r['opponent']==kind])
    cases=[]
    for kind in ('random','fallback'):
        for case in range(8):
            spec=lineup(case,seed,evaluation=True,opponent=kind)
            rows=[r for r in episodes if r['opponent']==kind and r['learnerDeck']==spec['decks'][spec['learner']]
                  and r['learnerSeat']==spec['learner'] and r['first']==spec['first']]
            cases.append(dict(opponent=kind,learnerDeck=spec['decks'][spec['learner']],learnerSeat=spec['learner'],first=spec['first'],**summarize(rows)))
    return {'evaluationSeed':seed,'gamesPerCase':games_per_case,'deterministic':deterministic,
            'rulesFingerprint':encoder.catalog['rulesFingerprint'],'summary':summarize(episodes),
            'byOpponent':groups,'cases':cases,'episodes':episodes}
