"""Frozen policy, held-out seeds, both decks/seats/initiative vs both baselines."""
import math
import torch
from .session import PolicySession,policy_decisions
from .traces import public_snapshot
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
            'learnerConcessions':sum(r['learnerConceded'] for r in rows),
            'policyLoops':sum(r.get('reason')=='policy_loop' for r in rows),
            'externalTruncations':sum(not r['terminated'] and r.get('reason')!='policy_loop' for r in rows),
            'cancellations':sum(r.get('cancellations',0) for r in rows)}


def evaluate(env,encoder,model,config,games_per_case=10,seed=2026,device='cpu',deterministic=False,trace_sink=None):
    if games_per_case<1:
        raise ValueError('games_per_case must be positive')
    episodes=[];was_training=model.training
    def emit(event):
        if trace_sink is not None:
            trace_sink(event)
    emit({'event':'evaluation_start','protocolVersion':3,'seed':seed,'deterministic':deterministic,
          'rulesFingerprint':encoder.catalog['rulesFingerprint'],'encoderVersion':encoder.metadata['encoderVersion'],
          'loopReviewAfter':config['loop_review_after'],'loopStopAfter':config['loop_stop_after'],
          'topK':config['trace_top_k'],'privacy':'learner-visible selections only; opponent hidden identities omitted'})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model.eval()
        try:
            for kind in ('random','fallback'):
                for case in range(8):
                    for repeat in range(games_per_case):
                        spec=lineup(case+repeat*8,seed,evaluation=True,opponent=kind)
                        p=env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'])
                        session=PolicySession(encoder,config);conceded=False;trace_steps=0;seen_results=set()
                        episode_id=f'{kind}:{case}:{repeat}'
                        def episode_event(event):
                            emit(dict(event,episodeId=episode_id))
                        def result_event(packet):
                            result=packet['info'].get('lastActionResult')
                            if result and (result['id'],result['status']) not in seen_results:
                                seen_results.add((result['id'],result['status']))
                                episode_event({'event':'engine_result',**result})
                        episode_event({'event':'episode_start','learnerSeat':spec['learner'],'learnerDeck':spec['decks'][spec['learner']],
                                       'first':spec['first'],'seed':spec['seed'],'opponent':kind,
                                       'publicPosition':public_snapshot(p,spec['learner'])})
                        while p['decision'] is not None:
                            if p['player']==spec['learner']:
                                encoded,feedback=session.prepare(p)
                                if feedback['stop']:
                                    episode_event({'event':'loop_stop','engineStep':p['steps'],'repetition':feedback,
                                                   'recentActions':list(session.history.events)})
                                    p=env.truncate('policy_loop');session.history.result(p);result_event(p)
                                    break
                                actions,_,values,details=policy_decisions(model,[encoded],device,deterministic,config['trace_top_k'])
                                action=actions[0]
                                if p['decision']['kind']=='action' and p['decision']['candidates'][action]['action']['type']=='concede':
                                    conceded=True
                                p,trace=session.step(p,action,details[0],values[0],env)
                                trace_steps+=1;episode_event(trace);result_event(p)
                            else:
                                # Baseline choices can inspect their own hand. Never
                                # copy those cards, search aliases or prize selections
                                # into learner traces or history features.
                                selection=env.baseline(kind)
                                action_type='effect_choice'
                                if p['decision']['kind']=='action':
                                    action_type=next(c['action']['type'] for c in p['decision']['candidates'] if c['id']==selection['actionId'])
                                p=env.step(selection);session.history.result(p)
                                episode_event({'event':'opponent_step','type':action_type,'engineStep':p['steps'],
                                               'publicPosition':public_snapshot(p,spec['learner'])})
                                result_event(p)
                        row={'opponent':kind,'learnerDeck':spec['decks'][spec['learner']],
                             'learnerSeat':spec['learner'],'first':spec['first'],'seed':spec['seed'],
                             'winner':p['info']['winner'],'terminated':p['terminated'],'truncated':p['truncated'],
                             'engineSteps':p['steps'],'learnerConceded':conceded,'reason':p['info']['reason'],
                             'episodeId':episode_id,'policyTraceSteps':trace_steps,**session.summary()}
                        episodes.append(row);episode_event({'event':'episode_end',**row,'gameReward':p['rewards'][spec['learner']]})
        finally:
            model.train(was_training)
    groups={kind:summarize([r for r in episodes if r['opponent']==kind]) for kind in ('random','fallback')}
    cases=[]
    for kind in ('random','fallback'):
        for case in range(8):
            spec=lineup(case,seed,evaluation=True,opponent=kind)
            rows=[r for r in episodes if r['opponent']==kind and r['learnerDeck']==spec['decks'][spec['learner']]
                  and r['learnerSeat']==spec['learner'] and r['first']==spec['first']]
            cases.append(dict(opponent=kind,learnerDeck=spec['decks'][spec['learner']],learnerSeat=spec['learner'],first=spec['first'],**summarize(rows)))
    report={'evaluationSeed':seed,'gamesPerCase':games_per_case,'deterministic':deterministic,'evaluationProtocol':3,
            'rulesFingerprint':encoder.catalog['rulesFingerprint'],'summary':summarize(episodes),
            'byOpponent':groups,'cases':cases,'episodes':episodes,'traceRecorded':trace_sink is not None}
    emit({'event':'evaluation_end','summary':report['summary']})
    return report
