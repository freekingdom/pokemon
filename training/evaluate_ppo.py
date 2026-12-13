"""Read-only checkpoint evaluation. Never constructs an optimizer."""
import argparse
import json
from pathlib import Path
import torch
from .pokemon_env import PokemonEnv
from .rl.encoding import Encoder
from .rl.network import PolicyNetwork,choose_device
from .rl.config import load_config,validate_config
from .rl.checkpoint import load_checkpoint,atomic_json
from .rl.evaluation import evaluate


def main(argv=None):
    parser=argparse.ArgumentParser(description='Evaluate a frozen stage-one policy against random and rule baselines')
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint',type=Path)
    source.add_argument('--untrained',action='store_true',help='explicitly evaluate random initialized weights; not training')
    parser.add_argument('--games-per-case',type=int,default=10,help='16 cases: 2 decks x 2 seats x 2 initiative x 2 opponents')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--device',choices=['cpu','mps','auto'],default='cpu')
    parser.add_argument('--deterministic',action='store_true',help='use argmax instead of sampling; report this protocol')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if not 1<=args.games_per_case<=10000 or not 0<=args.seed<2**31:
        parser.error('invalid games-per-case or seed')
    if args.output and args.output.exists():
        raise ValueError('Evaluation output already exists')
    cfg=load_config()
    device=choose_device(args.device)
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(args.seed)
    with PokemonEnv() as metadata_env:
        encoder=Encoder(metadata_env.catalog())
    loaded=load_checkpoint(args.checkpoint,encoder) if args.checkpoint else None
    if loaded:
        cfg=loaded['config']
        validate_config(cfg)
    model=PolicyNetwork(encoder,cfg['hidden'],cfg['embedding']).to(device)
    if loaded:
        model.load_state_dict(loaded['model'],strict=True)
    with PokemonEnv(max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env:
        report=evaluate(env,encoder,model,cfg,args.games_per_case,args.seed,device,args.deterministic)
    report['policy']='checkpoint' if loaded else 'untrained'
    report['checkpointSteps']=loaded['progress']['steps'] if loaded else 0
    if args.output:
        atomic_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'},ensure_ascii=False,allow_nan=False))
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError) as error:
        raise SystemExit(str(error))
