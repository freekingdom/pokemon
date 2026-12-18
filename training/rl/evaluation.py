"""Frozen policy, held-out seeds, both decks/seats/initiative vs both baselines."""
import contextlib
import math
import torch
from .session import PolicySession,policy_decisions
from .traces import TraceWriter,public_snapshot
from .checkpoint import atomic_json
from .deck_variants import resolve_match_decks
from .encoding import DECK_IDS
from .rollout import episode_seed,lineup
from .behavior import summarize_behavior
from .retreat_ablation import summarize_retreats
from .root_resources import summarize_root_resources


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
    retreat={'retreat':summarize_retreats(rows)} if any('retreat' in row for row in rows) else {}
    resources={'rootResources':summarize_root_resources(rows)} if any('rootResources' in row for row in rows) else {}
    return {**retreat,**resources,'behavior':summarize_behavior(rows),'games':n,'completed':total,'wins':wins,'draws':draws,'losses':total-wins-draws,
            'truncated':n-total,'winRateCompleted':wins/total if total else None,
            'winRateAllAttempts':wins/n if n else None,'winRate95Wilson':interval,
            'meanEngineSteps':sum(r['engineSteps'] for r in rows)/n if n else 0,
            'learnerConcessions':sum(r['learnerConceded'] for r in rows),
            'policyLoops':sum(r.get('reason')=='policy_loop' for r in rows),
            'externalTruncations':sum(not r['terminated'] and r.get('reason')!='policy_loop' for r in rows),
            'cancellations':sum(r.get('cancellations',0) for r in rows),
            'repeatCancellations':sum(r.get('repeatCancellations',0) for r in rows)}


EVAL_OPPONENT_KINDS=('random','fallback','teacher')


def _resolve_eval_decks(decks,config):
    raw=decks if decks is not None else (config.get('decks') if config else None)
    deck_ids=tuple(raw) if raw is not None else DECK_IDS
    if len(deck_ids)<2 or len(set(deck_ids))!=len(deck_ids):
        raise ValueError(f'Evaluation decks must contain at least 2 unique deck IDs; got {deck_ids!r}')
    return deck_ids


def _resolve_learner_decks(learner_decks,deck_ids,config):
    raw=learner_decks if learner_decks is not None else (config.get('learner_decks') if config else None)
    if raw is None:
        return deck_ids
    ids=tuple(raw)
    if not ids or len(set(ids))!=len(ids) or any(d not in deck_ids for d in ids):
        raise ValueError(f'learner_decks must be a non-empty unique subset of {deck_ids!r}; got {ids!r}')
    return ids


def _eval_spec(index,seed,opponent,include_mirrors=False,decks=None,learner_decks=None):
    deck_ids=tuple(decks) if decks is not None else DECK_IDS
    ld_ids=tuple(learner_decks) if learner_decks is not None else deck_ids
    if deck_ids==DECK_IDS and ld_ids==deck_ids:
        if not include_mirrors:
            base=lineup(index,seed,evaluation=True,opponent=opponent)
            base['isMirror']=False
            return base
        learner_deck=index%2
        learner_seat=(index//2)%2
        first=(index//4)%2
        mirror=(index//8)%2
        opp_deck=learner_deck if mirror else (1-learner_deck)
        pair=[deck_ids[opp_deck],deck_ids[opp_deck]]
        pair[learner_seat]=deck_ids[learner_deck]
        return {'seed':episode_seed(seed,index,evaluation=True),'decks':pair,'first':first,
                'learner':learner_seat,'opponent':opponent,'isMirror':bool(mirror)}
    pairs=[(d0,d1) for d0 in ld_ids for d1 in deck_ids if d0!=d1]
    if include_mirrors:
        pairs.extend((d,d) for d in ld_ids)
    m=len(pairs)
    pair_idx=index%m
    learner_seat=(index//m)%2
    first=(index//(2*m))%2
    ld,od=pairs[pair_idx]
    pair=[od,od]
    pair[learner_seat]=ld
    return {'seed':episode_seed(seed,index,evaluation=True),'decks':pair,'first':first,
            'learner':learner_seat,'opponent':opponent,'isMirror':ld==od}


def evaluate(env,encoder,model,config,games_per_case=10,seed=2026,device='cpu',deterministic=False,trace_sink=None,
             *,session_factory=PolicySession,opponents=('random','fallback'),teacher=None,include_mirrors=False,
             decks=None,learner_decks=None,variant_ratio=0.0,variant_edits=6):
    if games_per_case<1:
        raise ValueError('games_per_case must be positive')
    if not 0.0<=float(variant_ratio)<=1.0:
        raise ValueError(f'variant_ratio must be in [0, 1]; got {variant_ratio}')
    opponents=tuple(opponents)
    if not opponents or len(set(opponents))!=len(opponents) or set(opponents)-set(EVAL_OPPONENT_KINDS):
        raise ValueError(f'Invalid evaluation opponents: {opponents}; expected non-empty unique subset of {EVAL_OPPONENT_KINDS}')
    if 'teacher' in opponents and teacher is None:
        raise ValueError('teacher client is required when evaluating against teacher')
    deck_ids=_resolve_eval_decks(decks,config)
    learner_deck_ids=_resolve_learner_decks(learner_decks,deck_ids,config)
    matchup_pairs=[(d0,d1) for d0 in learner_deck_ids for d1 in deck_ids if d0!=d1]
    if include_mirrors:
        matchup_pairs.extend((d,d) for d in learner_deck_ids)
    num_cases=4*len(matchup_pairs)
    episodes=[];was_training=model.training
    def emit(event):
        if trace_sink is not None:
            trace_sink(event)
    emit({'event':'evaluation_start','protocolVersion':5,'seed':seed,'deterministic':deterministic,
          'rulesFingerprint':encoder.catalog['rulesFingerprint'],'encoderVersion':encoder.metadata['encoderVersion'],
          'loopReviewAfter':config['loop_review_after'],'loopStopAfter':config['loop_stop_after'],
          'topK':config['trace_top_k'],'privacy':'learner-visible selections only; opponent hidden identities omitted'})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model.eval()
        try:
            for kind in opponents:
                for case in range(num_cases):
                    for repeat in range(games_per_case):
                        ep_idx=case+repeat*num_cases
                        spec=_eval_spec(ep_idx,seed,kind,include_mirrors=include_mirrors,
                                        decks=deck_ids,learner_decks=learner_deck_ids)
                        env_decks,var_meta=resolve_match_decks(
                            spec['decks'],encoder.catalog,seed=seed,episode_index=ep_idx,
                            variant_ratio=float(variant_ratio),max_edits=int(variant_edits),
                        )
                        p=env.reset(seed=spec['seed'],decks=env_decks,first=spec['first'])
                        session=session_factory(encoder,config);conceded=False;trace_steps=0;seen_results=set()
                        episode_id=f'{kind}:{case}:{repeat}'
                        def episode_event(event):
                            emit(dict(event,episodeId=episode_id))
                        def result_event(packet):
                            result=packet['info'].get('lastActionResult')
                            if result and (result['id'],result['status']) not in seen_results:
                                seen_results.add((result['id'],result['status']))
                                episode_event({'event':'engine_result',**result})
                        if trace_sink is not None:
                            episode_event({'event':'episode_start','learnerSeat':spec['learner'],'learnerDeck':spec['decks'][spec['learner']],
                                           'first':spec['first'],'seed':spec['seed'],'opponent':kind,
                                           'publicPosition':public_snapshot(p,spec['learner'])})
                        while p['decision'] is not None:
                            if p['player']==spec['learner']:
                                forced=session.forced_request(p)
                                if forced is not None:
                                    if trace_sink is not None:
                                        episode_event({'event':'automatic_choice','engineStep':p['steps'],
                                                       'engineActionId':p['info'].get('engineActionId'),'request':forced})
                                    p=env.step(forced);session.result(p);result_event(p)
                                    continue
                                encoded,feedback=session.prepare(p)
                                if feedback['stop']:
                                    if trace_sink is not None:
                                        episode_event({'event':'loop_stop','engineStep':p['steps'],'repetition':feedback,
                                                       'recentActions':list(session.history.events)})
                                    p=env.truncate('policy_loop');session.result(p);result_event(p)
                                    break
                                top_k=config['trace_top_k'] if trace_sink is not None else -1
                                actions,_,values,details=policy_decisions(model,[encoded],device,deterministic,top_k)
                                action=actions[0]
                                if p['decision']['kind']=='action' and p['decision']['candidates'][action]['action']['type']=='concede':
                                    conceded=True
                                p,trace=session.step(p,action,details[0],values[0],env,capture_trace=trace_sink is not None)
                                trace_steps+=1
                                if trace_sink is not None:
                                    episode_event(trace);result_event(p)
                            else:
                                # Baseline/teacher choices can inspect only their own masked view.
                                # Never copy those cards, search aliases or prize selections
                                # into learner traces or history features.
                                selection=teacher.decide(p) if kind=='teacher' else env.baseline(kind)
                                action_type='effect_choice'
                                if trace_sink is not None and p['decision']['kind']=='action':
                                    action_type=next(c['action']['type'] for c in p['decision']['candidates'] if c['id']==selection['actionId'])
                                p=env.step(selection);session.result(p)
                                if trace_sink is not None:
                                    episode_event({'event':'opponent_step','type':action_type,'engineStep':p['steps'],
                                                   'publicPosition':public_snapshot(p,spec['learner'])})
                                    result_event(p)
                        row={'opponent':kind,'learnerDeck':spec['decks'][spec['learner']],
                             'opponentDeck':spec['decks'][1-spec['learner']],
                             'isMirror':bool(spec.get('isMirror',False)),
                             'learnerSeat':spec['learner'],'first':spec['first'],'seed':spec['seed'],
                             'winner':p['info']['winner'],'terminated':p['terminated'],'truncated':p['truncated'],
                             'engineSteps':p['steps'],'learnerConceded':conceded,'reason':p['info']['reason'],
                             'episodeId':episode_id,'policyTraceSteps':trace_steps,**session.summary()}
                        episodes.append(row);episode_event({'event':'episode_end',**row,'gameReward':p['rewards'][spec['learner']]})
        finally:
            model.train(was_training)
    groups={kind:summarize([r for r in episodes if r['opponent']==kind]) for kind in opponents}
    cases=[]
    for kind in opponents:
        for case in range(num_cases):
            spec=_eval_spec(case,seed,kind,include_mirrors=include_mirrors,decks=deck_ids,learner_decks=learner_deck_ids)
            rows=[r for r in episodes if r['opponent']==kind and r['learnerDeck']==spec['decks'][spec['learner']]
                  and r['opponentDeck']==spec['decks'][1-spec['learner']]
                  and r['learnerSeat']==spec['learner'] and r['first']==spec['first']]
            cases.append(dict(opponent=kind,learnerDeck=spec['decks'][spec['learner']],
                              opponentDeck=spec['decks'][1-spec['learner']],isMirror=bool(spec.get('isMirror',False)),
                              learnerSeat=spec['learner'],first=spec['first'],**summarize(rows)))
    report={'evaluationSeed':seed,'gamesPerCase':games_per_case,'deterministic':deterministic,'evaluationProtocol':5,
            'rulesFingerprint':encoder.catalog['rulesFingerprint'],'decks':list(deck_ids),'summary':summarize(episodes),
            'byOpponent':groups,
            'byDeck':{d:summarize([r for r in episodes if r['learnerDeck']==d]) for d in learner_deck_ids},
            'cases':cases,'episodes':episodes,'traceRecorded':trace_sink is not None}
    if learner_deck_ids!=deck_ids:
        report['learnerDecks']=list(learner_deck_ids)
    if include_mirrors or len(deck_ids)>2 or learner_deck_ids!=deck_ids:
        if include_mirrors:
            report['includeMirrors']=True
        report['byMatchup']={
            f'{d0}_vs_{d1}':summarize([r for r in episodes if r['learnerDeck']==d0 and r['opponentDeck']==d1])
            for d0,d1 in matchup_pairs
        }
    if 'teacher' in opponents:
        report['teacherFingerprint']=getattr(teacher,'fingerprint',None)
    if float(variant_ratio)>0.0:
        report['variantRatio']=float(variant_ratio)
        report['variantEdits']=int(variant_edits)
    emit({'event':'evaluation_end','summary':report['summary']})
    return report


def evaluate_modes(env,encoder,model,config,games_per_case,*,output,trace_path,seed=2026,
                   device='cpu',modes=('sampled','deterministic'),metadata=None,session_factory=PolicySession,
                   opponents=('random','fallback'),teacher=None,include_mirrors=False,decks=None,learner_decks=None,
                   variant_ratio=0.0,variant_edits=6):
    """Use paired lineups and frozen weights. Check every destination up front."""
    if not modes or len(set(modes))!=len(modes) or set(modes)-{'sampled','deterministic'}:
        raise ValueError('Invalid evaluation modes')
    opponents=tuple(opponents)
    if not opponents or len(set(opponents))!=len(opponents) or set(opponents)-set(EVAL_OPPONENT_KINDS):
        raise ValueError(f'Invalid evaluation opponents: {opponents}; expected non-empty unique subset of {EVAL_OPPONENT_KINDS}')
    if 'teacher' in opponents and teacher is None:
        raise ValueError('teacher client is required when evaluating against teacher')

    def named(path,mode):
        if path is None or len(modes)==1:
            return path
        suffix='.trace.jsonl' if path.name.endswith('.trace.jsonl') else path.suffix
        return path.with_name(path.name.removesuffix(suffix)+'-'+mode+suffix)

    paths={mode:(named(output,mode),named(trace_path,mode)) for mode in modes}
    destinations=[p.resolve() for pair in paths.values() for p in pair if p is not None]
    if len(set(destinations))!=len(destinations) or any(p.exists() for p in destinations):
        raise ValueError('Evaluation output already exists or conflicts with another output')
    reports={}
    for mode,(report_file,trace_file) in paths.items():
        with (TraceWriter(trace_file) if trace_file is not None else contextlib.nullcontext(None)) as trace:
            report=evaluate(env,encoder,model,config,games_per_case,seed,device,mode=='deterministic',
                            trace_sink=trace,session_factory=session_factory,opponents=opponents,teacher=teacher,
                            include_mirrors=include_mirrors,decks=decks,learner_decks=learner_decks,
                            variant_ratio=variant_ratio,variant_edits=variant_edits)
        report.update(metadata or {})
        report['selectionMode']=mode
        report['traceFile']=(None if trace_file is None else
                             trace_file.name if report_file and trace_file.parent==report_file.parent else str(trace_file))
        if report_file:
            atomic_json(report_file,report)
        reports[mode]=report
    return reports
