"""Explicit Fallback Behavior Cloning entry point. Nothing trains at import or with --check."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
import uuid
import torch
from .pokemon_env import ParallelPokemonEnv, PokemonEnv
from .rl.bc import bc_lineup, collect_demos, split_episodes, train_bc
from .rl.checkpoint import atomic_json, save_checkpoint
from .rl.choices import ChoiceController
from .rl.config import load_config, validate_config
from .rl.encoding import DECK_IDS, Encoder
from .rl.network import PolicyNetwork, choose_device
from .rl.self_play import parse_decks, resolve_mirror_ratio
from .rl.teacher import TeacherClient


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Fallback Behavior Cloning pretraining into the stage-one PolicyNetwork; requires --train'
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='validate dependencies and encoding; no optimizer or training')
    mode.add_argument('--train', action='store_true', help='collect fallback demonstrations and train BC weights')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, help='new run directory; default is ../pokemon-training/bc-<unique>')
    parser.add_argument('--games', type=int, default=300, help='demonstration games to collect')
    parser.add_argument('--source', choices=['fallback', 'teacher'], default='fallback', help='demonstration teacher policy')
    parser.add_argument('--decks', type=str, help='comma-separated preset deck IDs (default: preset-festival,preset-gholdengo)')
    parser.add_argument('--include-mirrors', action='store_true', help='include mirror matches in BC demonstrations (default 0.5 ratio)')
    parser.add_argument('--mirror-ratio', type=float, help='fraction of mirror matches in [0, 1] (e.g. 0.2 for 20%% mirrors)')
    parser.add_argument('--epochs', type=int, default=12, help='supervised training epochs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--value-coef', type=float, default=0.5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--entropy-coef', type=float, default=0.0)
    parser.add_argument('--val-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=10042)
    parser.add_argument('--device', choices=['cpu', 'mps', 'auto'])
    args = parser.parse_args(argv)

    if args.games < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error('games, epochs and batch-size must be positive integers')
    if not 0 <= args.val_fraction < 0.5:
        parser.error('val-fraction must be in [0, 0.5)')
    if not 0 < args.lr <= 1 or args.value_coef < 0 or args.weight_decay < 0 or args.entropy_coef < 0:
        parser.error('invalid optimizer or loss hyperparameter')
    if args.include_mirrors and args.mirror_ratio is not None and args.mirror_ratio == 0.0:
        parser.error('cannot combine --include-mirrors with --mirror-ratio 0')
    try:
        mirror_ratio = resolve_mirror_ratio(args.include_mirrors, args.mirror_ratio)
    except ValueError as error:
        parser.error(str(error))

    cfg = load_config(args.config)
    if args.decks:
        parsed_decks = list(parse_decks(args.decks))
        cfg['decks'] = parsed_decks
        cfg['multi_deck'] = parsed_decks != list(DECK_IDS)
    if args.device:
        cfg['device'] = args.device
    validate_config(cfg)
    device = choose_device(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(args.seed)

    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        valid_deck_ids = [d['id'] for d in catalog.get('decks', [])]
        decks = parse_decks(cfg['decks'], valid_decks=valid_deck_ids)
        encoder = Encoder(catalog)
        model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding']).to(device)
        if args.check:
            shapes = []
            for index in range(4):
                spec = bc_lineup(index, args.seed, mirror_ratio=mirror_ratio, decks=decks)
                p = env.reset(seed=spec['seed'], decks=spec['decks'], first=spec['first'])
                encoded = encoder.encode(p, ChoiceController(p, allow_concede=cfg.get('allow_concede', True)))
                model.act([encoded], device, deterministic=True)
                shapes.append(len(encoded.mask))
            print(json.dumps({
                'mode': 'bc_check_only', 'optimizerCreated': False, 'trainingStarted': False,
                'pythonArchitecture': platform.machine(), 'torch': str(torch.__version__),
                'device': device, 'parameters': sum(p.numel() for p in model.parameters()),
                'initialCandidateCounts': shapes,
                'rulesFingerprint': encoder.metadata['rulesFingerprint'],
                'layoutFingerprint': encoder.metadata['layoutFingerprint'],
                'allowConcede': cfg.get('allow_concede', True),
                'mergeZeroCostRetreat': cfg.get('merge_zero_cost_retreat', False),
                'plannedGames': args.games, 'plannedEpochs': args.epochs, 'sourcePolicy': args.source,
                'decks': list(decks),
                'includeMirrors': mirror_ratio > 0.0, 'mirrorRatio': mirror_ratio,
            }, ensure_ascii=False))
            return 0

    if args.output:
        output = args.output.expanduser().resolve()
    else:
        name = 'bc-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        output = Path(__file__).resolve().parents[2] / 'pokemon-training' / name
    if output.exists():
        raise ValueError('Output already exists; choose a new directory')

    run_id = uuid.uuid4().hex
    num_envs = min(cfg['envs'], args.games)
    make_env = ParallelPokemonEnv if num_envs > 1 else PokemonEnv
    print(json.dumps({
        'mode': 'bc_collecting', 'output': str(output), 'device': device,
        'games': args.games, 'envs': num_envs, 'seed': args.seed, 'source': args.source,
    }), flush=True)
    t0 = time.monotonic()
    teacher_fp = None
    with make_env(size=num_envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        if env.catalog().get('rulesFingerprint') != encoder.catalog.get('rulesFingerprint'):
            raise ValueError('Rules fingerprint changed; use a consistent checkout')
        if args.source == 'teacher':
            with TeacherClient() as teacher:
                teacher_fp = teacher.fingerprint
                episodes = collect_demos(
                    env, encoder, cfg, args.games,
                    seed=args.seed, num_envs=num_envs, source='teacher', teacher=teacher,
                    mirror_ratio=mirror_ratio, decks=decks,
                )
        else:
            episodes = collect_demos(
                env, encoder, cfg, args.games,
                seed=args.seed, num_envs=num_envs, source='fallback',
                mirror_ratio=mirror_ratio, decks=decks,
            )
    collect_seconds = time.monotonic() - t0
    train_samples, val_samples = split_episodes(episodes, val_fraction=args.val_fraction)
    if not train_samples:
        raise RuntimeError('No fallback demonstration samples collected')

    num_games = len(episodes)
    dataset_stats = {
        'games': num_games,
        'terminated': sum(e['terminated'] for e in episodes),
        'truncated': sum(e['truncated'] for e in episodes),
        'meanEngineSteps': sum(e['engineSteps'] for e in episodes) / num_games,
        'totalSamples': len(train_samples) + len(val_samples),
        'trainSamples': len(train_samples),
        'valSamples': len(val_samples),
        'trainValueSamples': sum(s.has_value for s in train_samples),
        'valValueSamples': sum(s.has_value for s in val_samples),
        'rootShare': sum(s.is_root for s in train_samples) / len(train_samples),
        'collectionSeconds': collect_seconds,
    }
    del episodes
    bc_config = {
        'games': args.games, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'lr': args.lr, 'value_coef': args.value_coef, 'weight_decay': args.weight_decay,
        'entropy_coef': args.entropy_coef, 'val_fraction': args.val_fraction, 'seed': args.seed,
        'decks': list(decks), 'mirror_ratio': mirror_ratio,
    }

    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'manifest.json', {
        'mode': 'behavior_cloning', 'sourcePolicy': args.source,
        'decks': list(decks),
        'includeMirrors': mirror_ratio > 0.0, 'mirrorRatio': mirror_ratio,
        **({'teacherFingerprint': teacher_fp} if teacher_fp is not None else {}),
        'config': cfg, 'bcConfig': bc_config, 'dataset': dataset_stats,
        'encoder': encoder.metadata,
        'networkParameters': sum(p.numel() for p in model.parameters()),
        'runId': run_id, 'device': device,
    })
    print(json.dumps({'mode': 'bc_training', 'dataset': dataset_stats}), flush=True)

    best_epoch = 0

    def on_epoch(row, optimizer):
        nonlocal best_epoch
        progress = {
            'steps': 0, 'updates': 0, 'episodes': 0, 'nextEpisode': 0, 'runId': run_id,
            'bcGames': num_games, 'bcEpochs': row['epoch'], 'bcTrainSamples': len(train_samples),
        }
        save_checkpoint(output / 'latest.pt', model, optimizer, encoder, cfg, progress)
        if row['isBest']:
            best_epoch = row['epoch']
            save_checkpoint(output / 'best.pt', model, optimizer, encoder, cfg, progress)
        with (output / 'metrics.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

    train_bc(
        model, train_samples, val_samples,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, value_coef=args.value_coef,
        weight_decay=args.weight_decay, entropy_coef=args.entropy_coef,
        device=device, on_epoch=on_epoch,
    )
    print(json.dumps({
        'mode': 'bc_done', 'output': str(output), 'bestEpoch': best_epoch,
        'bestCheckpoint': str(output / 'best.pt'), 'latestCheckpoint': str(output / 'latest.pt'),
    }), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
