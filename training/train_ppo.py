"""Explicit stage-one entry point. Nothing is trained at import or with --check."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import platform
import time
import uuid
import torch
from .pokemon_env import PokemonEnv
from .rl.encoding import Encoder
from .rl.choices import ChoiceController
from .rl.network import PolicyNetwork,choose_device
from .rl.ppo import PPO
from .rl.rollout import Collector,lineup
from .rl.config import load_config,validate_config
from .rl.checkpoint import atomic_json,save_checkpoint,load_checkpoint
from .rl.evaluation import evaluate
from .rl.traces import TraceWriter


def main(argv=None):
    parser=argparse.ArgumentParser(description='Stage-one PPO: fixed Festival/Gholdengo decks; requires --train to update weights')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='validate dependencies, encoding and checkpoint; no optimizer or training')
    mode.add_argument('--train',action='store_true',help='explicitly start rollout collection and PPO updates')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--output',type=Path,help='new run directory; default is ../pokemon-training/<unique run>')
    parser.add_argument('--total-steps',type=int,help='total settled learner decisions, including resumed progress')
    parser.add_argument('--device',choices=['cpu','mps','auto'])
    args=parser.parse_args(argv)
    if args.resume and args.config:
        parser.error('resume uses its saved configuration; only total-steps/device may be overridden')
    cfg=load_config(args.config)
    with PokemonEnv(size=1 if args.check else cfg['envs'],max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env:
        encoder=Encoder(env.catalog())
        loaded=load_checkpoint(args.resume,encoder) if args.resume else None
        if loaded:
            cfg=dict(loaded['config'])
        if args.total_steps is not None:
            cfg['total_steps']=args.total_steps
        if args.device:
            cfg['device']=args.device
        validate_config(cfg)
        device=choose_device(cfg['device'])
        torch.set_num_threads(cfg['threads'])
        torch.manual_seed(cfg['seed'])
        model=PolicyNetwork(encoder,cfg['hidden'],cfg['embedding']).to(device)
        if loaded:
            model.load_state_dict(loaded['model'],strict=True)
        if args.check:
            shapes=[]
            for index in range(8):
                spec=lineup(index,cfg['seed'])
                p=env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'])
                encoded=encoder.encode(p,ChoiceController(p))
                model.act([encoded],device,deterministic=True)
                shapes.append(len(encoded.mask))
            print(json.dumps({'mode':'check_only','optimizerCreated':False,'trainingStarted':False,
                              'pythonArchitecture':platform.machine(),'torch':str(torch.__version__),
                              'mpsAvailable':torch.backends.mps.is_available(),'device':device,
                              'parameters':sum(p.numel() for p in model.parameters()),'initialCandidateCounts':shapes,
                              'cardVocabulary':len(encoder.keys),'rulesFingerprint':encoder.metadata['rulesFingerprint'],
                              'layoutFingerprint':encoder.metadata['layoutFingerprint'],'checkpointValidated':bool(loaded)},ensure_ascii=False))
            return 0
    # Re-open after resume validation so saved env count/limits are respected.
    if args.output:
        output=args.output.expanduser().resolve()
    elif args.resume:
        source=args.resume.expanduser().resolve()
        output=source.parent.parent if source.parent.name=='checkpoints' else source.parent
    else:
        name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        output=Path(__file__).resolve().parents[2]/'pokemon-training'/name
    if output.exists() and not args.resume:
        raise ValueError('Output already exists; choose a new directory or explicitly resume')
    progress=dict(loaded['progress']) if loaded else {'steps':0,'updates':0,'episodes':0,'nextEpisode':0,'runId':uuid.uuid4().hex}
    if progress['steps']>=cfg['total_steps']:
        raise ValueError('Checkpoint already reached total_steps; specify a larger total')
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'manifest.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous.get('encoder')!=encoder.metadata or previous.get('runId')!=progress.get('runId'):
            raise ValueError('Output directory belongs to another training run or rules/encoder version')
    atomic_json(manifest,{'config':cfg,'encoder':encoder.metadata,'networkParameters':sum(p.numel() for p in model.parameters()),
                          'runId':progress.get('runId'),'reward':'game terminal +1/-1; repeated no-progress feedback and explicit policy-loop failure; no tactical bonuses','device':device})
    optimizer=PPO(model,cfg,device)
    if loaded:
        optimizer.optimizer.load_state_dict(loaded['optimizer'])
        torch.set_rng_state(loaded['torch_rng'])
    print(json.dumps({'mode':'training','output':str(output),'device':device,'startingProgress':progress}),flush=True)
    start=time.monotonic()
    try:
        with PokemonEnv(size=cfg['envs'],max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env:
            if env.catalog()['rulesFingerprint']!=encoder.catalog['rulesFingerprint']:
                raise ValueError('Rules changed before rollout; use a consistent checkout')
            collector=Collector(env,encoder,model,cfg,device,progress['nextEpisode'])
            while progress['steps']<cfg['total_steps']:
                records,episodes=collector.collect(min(cfg['rollout_steps'],cfg['total_steps']-progress['steps']))
                metrics=optimizer.update(records)
                progress.update(steps=progress['steps']+len(records),updates=progress['updates']+1,
                                episodes=progress['episodes']+len(episodes),nextEpisode=collector.episode_index)
                metrics.update(progress=progress.copy(),elapsedSeconds=time.monotonic()-start,
                               rolloutEpisodes=len(episodes),rolloutTruncated=sum(e['truncated'] for e in episodes),
                               rolloutPolicyLoops=sum(e['reason']=='policy_loop' for e in episodes),
                               loopPenalty=sum(e['appliedLoopPenalty'] for e in episodes))
                checkpoint=output/'checkpoints'/f"{progress['steps']:09d}.pt"
                save_checkpoint(checkpoint,model,optimizer.optimizer,encoder,cfg,progress)
                save_checkpoint(output/'latest.pt',model,optimizer.optimizer,encoder,cfg,progress)
                for filename,rows in [('metrics.jsonl',[metrics]),('episodes.jsonl',episodes)]:
                    with (output/filename).open('a',encoding='utf8') as stream:
                        for row in rows:
                            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                print(json.dumps(metrics,ensure_ascii=False,allow_nan=False),flush=True)
                if cfg['eval_every'] and progress['updates']%cfg['eval_every']==0:
                    with PokemonEnv(max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as evaluation_env:
                        if evaluation_env.catalog()['rulesFingerprint']!=encoder.catalog['rulesFingerprint']:
                            raise ValueError('Rules changed while training; stop and use a consistent checkout')
                        trace_path=output/'evaluations'/f"{progress['steps']:09d}.trace.jsonl"
                        with TraceWriter(trace_path) as trace:
                            report=evaluate(evaluation_env,encoder,model,cfg,cfg['eval_games_per_case'],device=device,trace_sink=trace)
                        report['traceFile']=trace_path.name
                    atomic_json(output/'evaluations'/f"{progress['steps']:09d}.json",report)
                    print(json.dumps({'evaluation':report['byOpponent'],'steps':progress['steps']}),flush=True)
    except KeyboardInterrupt:
        print(json.dumps({'stopped':True,'lastCheckpoint':str(output/'latest.pt') if (output/'latest.pt').exists() else None,
                          'note':'Incomplete rollout discarded; resume from the last completed update'}),flush=True)
        return 130
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError) as error:
        raise SystemExit(str(error))
