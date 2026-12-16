"""Read-only checkpoint evaluation. Never constructs an optimizer."""
import argparse
import contextlib
import json
from pathlib import Path
import torch
from datetime import datetime,timezone
from functools import partial
import uuid
from .pokemon_env import PokemonEnv
from .rl.encoding import Encoder
from .rl.network import PolicyNetwork,choose_device
from .rl.config import load_config,validate_config
from .rl.checkpoint import atomic_json,load_checkpoint
from .rl.evaluation import EVAL_OPPONENT_KINDS,evaluate_modes
from .rl.self_play import evaluate_head_to_head,parse_decks,parse_learner_decks
from .rl.session import PolicySession
from .rl.retreat_ablation import RetreatAblationSession
from .rl.root_resources import ARMS, RootResourceEncoder, RootResourceSession
from .rl.teacher import TeacherClient


def parse_eval_opponents(value):
    if value is None:
        return ('random','fallback')
    parts=[item.strip() for item in value.split(',') if item.strip()]
    if not parts or len(set(parts))!=len(parts) or set(parts)-set(EVAL_OPPONENT_KINDS):
        raise ValueError(f'Invalid --opponents {value!r}; expected comma-separated subset of {EVAL_OPPONENT_KINDS}')
    return tuple(parts)


def main(argv=None):
    parser=argparse.ArgumentParser(description='Evaluate a frozen stage-one policy against random and rule baselines')
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint',type=Path)
    source.add_argument('--untrained',action='store_true',help='explicitly evaluate random initialized weights; not training')
    parser.add_argument('--games-per-case',type=int,default=10,help='16 cases: 2 decks x 2 seats x 2 initiative x 2 opponents')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--device',choices=['cpu','mps','auto'],default='cpu')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--both-modes',action='store_true',help='paired sampled and deterministic evaluations with separate file suffixes')
    mode.add_argument('--deterministic',action='store_true',help='use argmax instead of sampling; report this protocol')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--trace-output',type=Path,help='JSONL trajectory; default is next to output or a new external evaluation directory')
    parser.add_argument('--no-trace',action='store_true',help='skip writing per-step trace JSONL files to save disk and time')
    parser.add_argument('--trace-top-k',type=int,help='candidate probabilities per step; 0 records all legal candidates')
    parser.add_argument('--retreat-ablation',choices=['control','merge-zero-cost'],
                        help='measure retreat cancellations with the original or merged zero-cost target menu')
    parser.add_argument('--root-resource-ablation',choices=ARMS,
                        help='use the matching root resource ablation checkpoint layout')
    parser.add_argument('--opponent-checkpoint',type=Path,
                        help='evaluate head-to-head against another frozen PPO checkpoint instead of random/fallback')
    parser.add_argument('--opponent-deterministic',action='store_true',
                        help='force deterministic argmax for --opponent-checkpoint even in sampled mode')
    parser.add_argument('--opponents',type=str,
                        help='comma-separated baseline opponents to evaluate against: subset of random,fallback,teacher (default: random,fallback)')
    parser.add_argument('--include-mirrors',action='store_true',
                        help='include mirror matches across all configured decks')
    parser.add_argument('--decks',type=str,
                        help='comma-separated preset deck IDs to evaluate (default: checkpoint decks)')
    parser.add_argument('--learner-decks',type=str,
                        help='optional comma-separated subset of --decks for learner seat (default: checkpoint learner_decks or all --decks)')
    args=parser.parse_args(argv)
    if not 1<=args.games_per_case<=10000 or not 0<=args.seed<2**31:
        parser.error('invalid games-per-case or seed')
    if args.no_trace and args.trace_output:
        parser.error('cannot combine --no-trace with --trace-output')
    if args.opponent_checkpoint and args.opponents:
        parser.error('cannot combine --opponents with --opponent-checkpoint')
    try:
        eval_opponents=parse_eval_opponents(args.opponents)
    except ValueError as error:
        parser.error(str(error))
    trace_path=None if args.no_trace else args.trace_output
    if not args.no_trace and trace_path is None:
        if args.output:
            trace_path=args.output.with_suffix('.trace.jsonl')
        else:
            name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
            trace_path=Path(__file__).resolve().parents[2]/'pokemon-training'/'evaluations'/(name+'.trace.jsonl')
    cfg=load_config()
    device=choose_device(args.device)
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(args.seed)
    arm=args.root_resource_ablation
    make_env=partial(PokemonEnv,root_resources=bool(arm))
    with make_env() as metadata_env:
        catalog=metadata_env.catalog()
        encoder=RootResourceEncoder(catalog,arm) if arm else Encoder(catalog)
    loaded=load_checkpoint(args.checkpoint,encoder,evaluation_only=True) if args.checkpoint else None
    if loaded:
        cfg=loaded['config']
        validate_config(cfg)
    valid_deck_ids=[d['id'] for d in catalog.get('decks',[])]
    eval_decks=parse_decks(args.decks if args.decks is not None else cfg.get('decks'),valid_decks=valid_deck_ids)
    eval_learner_decks=parse_learner_decks(
        args.learner_decks if args.learner_decks is not None else cfg.get('learner_decks'),
        eval_decks,
    )
    if args.trace_top_k is not None:
        if not 0<=args.trace_top_k<=256:
            parser.error('trace-top-k must be 0..256')
        cfg=dict(cfg,trace_top_k=args.trace_top_k)
    if loaded and loaded['formatVersion'] in (3,4):
        encoder=Encoder(encoder.catalog,legacy=True)
    model=PolicyNetwork(encoder,cfg['hidden'],cfg['embedding']).to(device)
    if loaded:
        model.load_state_dict(loaded['model'],strict=True)
    modes=('sampled','deterministic') if args.both_modes else ('deterministic' if args.deterministic else 'sampled',)
    metadata={'policy':'checkpoint' if loaded else 'untrained','checkpointSteps':loaded['progress']['steps'] if loaded else 0,
              'checkpointFormat':loaded['formatVersion'] if loaded else None,
              'allowConcede':cfg.get('allow_concede',True),
              'mergeZeroCostRetreat':cfg.get('merge_zero_cost_retreat',False)}
    session_factory=PolicySession
    if arm:
        metadata['rootResourceArm']=arm
        metadata['rootResourceFingerprint']=encoder.metadata['rootResourceFingerprint']
        metadata['retreatAblation']=args.retreat_ablation or ('merge-zero-cost' if cfg.get('merge_zero_cost_retreat',False) else 'control')
        session_factory=RootResourceSession
    if args.retreat_ablation:
        if encoder.legacy:
            parser.error('--retreat-ablation requires the current v5 encoder')
        metadata['retreatAblation']=args.retreat_ablation
        metadata['mergeZeroCostRetreat']=args.retreat_ablation=='merge-zero-cost'
        session_factory=partial(RootResourceSession if arm else RetreatAblationSession,
                                merge_zero_cost=args.retreat_ablation=='merge-zero-cost')
    with make_env(max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env:
        if arm and env.catalog().get('rootResourceFingerprint')!=encoder.metadata['rootResourceFingerprint']:
            raise ValueError('Root resource projection changed before evaluation')
        if args.opponent_checkpoint:
            opp_encoder=RootResourceEncoder(catalog,arm) if arm else Encoder(catalog)
            opp_loaded=load_checkpoint(args.opponent_checkpoint,opp_encoder,evaluation_only=True)
            opp_cfg=opp_loaded['config']
            validate_config(opp_cfg)
            if opp_loaded['formatVersion'] in (3,4):
                opp_encoder=Encoder(opp_encoder.catalog,legacy=True)
            opp_model=PolicyNetwork(opp_encoder,opp_cfg['hidden'],opp_cfg['embedding']).to(device)
            opp_model.load_state_dict(opp_loaded['model'],strict=True)
            opp_label=f'{args.opponent_checkpoint.parent.name}/{args.opponent_checkpoint.name}'
            out_paths={mode:(None if not args.output else args.output if len(modes)==1 else args.output.with_name(args.output.stem+'-'+mode+args.output.suffix)) for mode in modes}
            if any(p is not None and p.exists() for p in out_paths.values()):
                raise ValueError('Evaluation output already exists')
            reports={}
            for mode in modes:
                det=mode=='deterministic'
                report=evaluate_head_to_head(
                    env,encoder,model,cfg,opp_encoder,opp_model,opp_cfg,
                    games_per_case=args.games_per_case,seed=args.seed,device=device,
                    deterministic=det,
                    opponent_deterministic=True if args.opponent_deterministic else det,
                    opponent_label=opp_label,
                    session_factory=session_factory,
                    opponent_session_factory=PolicySession,
                    include_mirrors=args.include_mirrors,
                    decks=eval_decks,
                    learner_decks=eval_learner_decks,
                )
                report.update(metadata)
                report['selectionMode']=mode
                report['opponentCheckpointSteps']=opp_loaded['progress']['steps']
                if out_paths[mode] is not None:
                    atomic_json(out_paths[mode],report)
                reports[mode]=report
        else:
            with (TeacherClient() if 'teacher' in eval_opponents else contextlib.nullcontext(None)) as teacher:
                reports=evaluate_modes(env,encoder,model,cfg,args.games_per_case,output=args.output,trace_path=trace_path,
                                       seed=args.seed,device=device,modes=modes,metadata=metadata,session_factory=session_factory,
                                       opponents=eval_opponents,teacher=teacher,include_mirrors=args.include_mirrors,
                                       decks=eval_decks,learner_decks=eval_learner_decks)
    for report in reports.values():
        print(json.dumps({k:v for k,v in report.items() if k!='episodes'},ensure_ascii=False,allow_nan=False))
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError) as error:
        raise SystemExit(str(error))
