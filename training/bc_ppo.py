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
from .rl.bc import bc_lineup, collect_demos, load_bc_dataset, save_bc_dataset, split_episodes, train_bc, verify_bc_dataset
from .rl.checkpoint import atomic_json, save_checkpoint
from .rl.choices import ChoiceController
from .rl.config import load_config, resolve_device, validate_config
from .rl.deck_variants import (
    DECK_SPLITS, HELDOUT_DECK_IDS, resolve_deck_split, resolve_match_decks, variant_generator_fingerprint,
)
from .rl.encoding import DECK_IDS, Encoder
from .rl.architectures import ARCHITECTURES, architecture_summary, benchmark_inference_speed, build_policy_network
from .rl.self_play import parse_decks, resolve_mirror_ratio
from .rl.teacher import TeacherClient


def _apply_card_embedding_init(model, mode):
    if mode == 'zero':
        with torch.no_grad():
            model.card_embedding.weight.zero_()
    elif mode != 'random':
        raise ValueError(f'Unsupported card_embedding_init: {mode!r}')


DATASET_SEMANTIC_CONFIG_KEYS = (
    'allow_concede',
    'merge_zero_cost_retreat',
    'gamma',
    'max_steps',
    'max_turns',
    'loop_review_after',
    'loop_stop_after',
)

DATASET_SEMANTIC_CONFIG_DEFAULTS = {
    'allow_concede': True,
    'merge_zero_cost_retreat': False,
}


def _dataset_semantic_config(cfg):
    resolved = {}
    for key in DATASET_SEMANTIC_CONFIG_KEYS:
        if key in cfg:
            resolved[key] = cfg[key]
        elif key in DATASET_SEMANTIC_CONFIG_DEFAULTS:
            resolved[key] = DATASET_SEMANTIC_CONFIG_DEFAULTS[key]
        else:
            raise ValueError(f'Missing required semantic config key: {key}')
    return resolved


def _validate_dataset_compatibility(args, ds_meta, valid_deck_ids, cfg):
    """Reject any explicit CLI dataset scope or sample-semantic config that conflicts with a loaded BC dataset."""
    mismatches = []
    ds_decks = list(ds_meta.get('decks') or [])
    ds_split = ds_meta.get('deckSplit')
    ds_source = ds_meta.get('sourcePolicy')
    ds_mirror = float(ds_meta.get('mirrorRatio', 0.0))
    ds_var_ratio = float(ds_meta.get('variantRatio', 0.0))
    ds_var_edits = int(ds_meta.get('variantEdits', 6))
    ds_games = int((ds_meta.get('dataset') or {}).get('games', 0))
    ds_seed = ds_meta.get('seed')
    ds_val_frac = ds_meta.get('valFraction')

    cur_sem_cfg = _dataset_semantic_config(cfg)
    ds_sem_cfg = ds_meta.get('collectionConfig')
    if not isinstance(ds_sem_cfg, dict):
        mismatches.append('dataset is missing required collectionConfig metadata')
    else:
        missing_sem_keys = [key for key in DATASET_SEMANTIC_CONFIG_KEYS if key not in ds_sem_cfg]
        if missing_sem_keys:
            mismatches.append(f'dataset collectionConfig is missing required keys: {", ".join(missing_sem_keys)}')
        for key in DATASET_SEMANTIC_CONFIG_KEYS:
            if key not in ds_sem_cfg:
                continue
            ds_val = ds_sem_cfg[key]
            cur_val = cur_sem_cfg[key]
            if isinstance(ds_val, bool) or isinstance(cur_val, bool):
                if type(cur_val) is not type(ds_val) or cur_val != ds_val:
                    mismatches.append(f'config.{key}={cur_val!r} != dataset collectionConfig.{key}={ds_val!r}')
            elif isinstance(ds_val, (int, float)) and isinstance(cur_val, (int, float)):
                if abs(float(cur_val) - float(ds_val)) > 1e-9:
                    mismatches.append(f'config.{key}={cur_val} != dataset collectionConfig.{key}={ds_val}')
            elif cur_val != ds_val:
                mismatches.append(f'config.{key}={cur_val!r} != dataset collectionConfig.{key}={ds_val!r}')

    if args.source is not None and args.source != ds_source:
        mismatches.append(f'--source={args.source!r} != dataset sourcePolicy={ds_source!r}')
    if args.deck_split is not None:
        expected_decks = list(resolve_deck_split(args.deck_split, valid_decks=valid_deck_ids))
        if ds_decks != expected_decks or (ds_split is not None and ds_split != args.deck_split):
            mismatches.append(
                f'--deck-split={args.deck_split!r} ({expected_decks}) != dataset deckSplit={ds_split!r} ({ds_decks})'
            )
    if args.decks is not None:
        expected_decks = list(parse_decks(args.decks, valid_decks=valid_deck_ids))
        if ds_decks != expected_decks:
            mismatches.append(f'--decks={expected_decks} != dataset decks={ds_decks}')
    if args.mirror_ratio is not None and abs(args.mirror_ratio - ds_mirror) > 1e-9:
        mismatches.append(f'--mirror-ratio={args.mirror_ratio} != dataset mirrorRatio={ds_mirror}')
    if args.include_mirrors and ds_mirror <= 0.0:
        mismatches.append(f'--include-mirrors requested, but dataset mirrorRatio={ds_mirror}')
    if args.variant_ratio is not None and abs(args.variant_ratio - ds_var_ratio) > 1e-9:
        mismatches.append(f'--variant-ratio={args.variant_ratio} != dataset variantRatio={ds_var_ratio}')
    if args.variant_edits is not None and args.variant_edits != ds_var_edits:
        mismatches.append(f'--variant-edits={args.variant_edits} != dataset variantEdits={ds_var_edits}')
    if ds_var_ratio > 0.0:
        cur_var_fp = variant_generator_fingerprint()
        ds_var_fp = ds_meta.get('variantGeneratorFingerprint')
        if ds_var_fp != cur_var_fp:
            mismatches.append(
                f'dataset variantGeneratorFingerprint={ds_var_fp!r} != current {cur_var_fp!r}'
            )
    if args.games is not None and args.games != ds_games:
        mismatches.append(f'--games={args.games} != dataset games={ds_games}')
    if args.seed is not None and ds_seed is not None and args.seed != int(ds_seed):
        mismatches.append(f'--seed={args.seed} != dataset seed={ds_seed}')
    if args.val_fraction is not None and ds_val_frac is not None and abs(args.val_fraction - float(ds_val_frac)) > 1e-9:
        mismatches.append(f'--val-fraction={args.val_fraction} != dataset valFraction={ds_val_frac}')

    if mismatches:
        raise ValueError('Loaded BC dataset conflicts with explicit CLI flags: ' + '; '.join(mismatches))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Fallback/Teacher Behavior Cloning pretraining into PolicyNetwork; requires --check, --collect-only, or --train'
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='validate dependencies and encoding; no optimizer or training')
    mode.add_argument('--collect-only', action='store_true', help='collect demonstrations and save reusable BC dataset only')
    mode.add_argument('--train', action='store_true', help='collect or load demonstrations and train BC weights')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, help='new run directory; default is ../pokemon-training/bc-<unique>')
    parser.add_argument('--save-dataset', type=Path, help='save collected train/val dataset archive (with SHA-256 sidecar)')
    parser.add_argument('--load-dataset', type=Path, help='load frozen BC dataset archive instead of collecting new games')
    parser.add_argument('--games', type=int, default=None, help='demonstration games to collect (default: 300)')
    parser.add_argument('--source', choices=['fallback', 'teacher'], default=None, help='demonstration teacher policy (default: fallback)')
    parser.add_argument('--decks', type=str, help='comma-separated preset deck IDs (default: preset-festival,preset-gholdengo)')
    parser.add_argument('--deck-split', choices=tuple(DECK_SPLITS), help='frozen preset deck split (train8, heldout3, all11)')
    parser.add_argument('--variant-ratio', type=float, default=None, help='fraction of seats using legal 60-card deck variants in [0, 1] (default: 0.0)')
    parser.add_argument('--variant-edits', type=int, default=None, help='max single-card edits per generated 60-card variant (1..12, default: 6)')
    parser.add_argument('--include-mirrors', action='store_true', help='include mirror matches in BC demonstrations (default 0.5 ratio)')
    parser.add_argument('--mirror-ratio', type=float, default=None, help='fraction of mirror matches in [0, 1] (e.g. 0.2 for 20%% mirrors)')
    parser.add_argument('--card-embedding-init', choices=['random', 'zero'], default='random',
                        help='card ID residual embedding initialization: random (default) or zero (trainable from 0)')
    parser.add_argument('--arch', choices=ARCHITECTURES, default=None,
                        help='policy network architecture: mlp (default) or entity_attention')
    parser.add_argument('--hidden', type=int, default=None, help='optional hidden width override (e.g. for parameter-matched MLP)')
    parser.add_argument('--attn-dim', type=int, default=None, help='entity attention model dimension (default: 128)')
    parser.add_argument('--attn-heads', type=int, default=None, help='entity attention heads (default: 4)')
    parser.add_argument('--attn-layers', type=int, default=None, help='entity self-attention layers (default: 2)')
    parser.add_argument('--epochs', type=int, default=12, help='supervised training epochs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr-end', type=float, default=None,
                        help='optional cosine-annealing final learning rate (0 < lr-end <= lr); default constant --lr')
    parser.add_argument('--value-coef', type=float, default=0.5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--entropy-coef', type=float, default=0.0)
    parser.add_argument('--val-fraction', type=float, default=None, help='validation episode split fraction in [0, 0.5) (default: 0.1)')
    parser.add_argument('--seed', type=int, default=None, help='demonstration collection seed (and default training seed; default: 10042)')
    parser.add_argument('--train-seed', type=int, help='optional separate PyTorch seed for model init & minibatch shuffling')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'])
    parser.add_argument('--envs', type=int, help='number of parallel PokemonEnv workers for demonstration collection (1..64)')
    parser.add_argument('--threads', type=int, help='PyTorch CPU thread count (1..32)')
    args = parser.parse_args(argv)

    games_eff = 300 if args.games is None else args.games
    source_eff = 'fallback' if args.source is None else args.source
    variant_ratio_eff = 0.0 if args.variant_ratio is None else args.variant_ratio
    variant_edits_eff = 6 if args.variant_edits is None else args.variant_edits
    val_fraction_eff = 0.1 if args.val_fraction is None else args.val_fraction
    seed_eff = 10042 if args.seed is None else args.seed

    if games_eff < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error('games, epochs and batch-size must be positive integers')
    if not 0 <= val_fraction_eff < 0.5:
        parser.error('val-fraction must be in [0, 0.5)')
    if not 0 < args.lr <= 1 or args.value_coef < 0 or args.weight_decay < 0 or args.entropy_coef < 0:
        parser.error('invalid optimizer or loss hyperparameter')
    if args.lr_end is not None and not (0 < args.lr_end <= args.lr):
        parser.error('lr-end must satisfy 0 < lr-end <= lr')
    if args.include_mirrors and args.mirror_ratio is not None and args.mirror_ratio == 0.0:
        parser.error('cannot combine --include-mirrors with --mirror-ratio 0')
    if args.decks and args.deck_split:
        parser.error('cannot combine --decks with --deck-split')
    if not 0.0 <= variant_ratio_eff <= 1.0:
        parser.error('variant-ratio must be in [0, 1]')
    if not 1 <= variant_edits_eff <= 12:
        parser.error('variant-edits must be in [1, 12]')
    if args.collect_only and not args.save_dataset:
        parser.error('--collect-only requires --save-dataset')
    if args.load_dataset and (args.collect_only or args.save_dataset):
        parser.error('cannot combine --load-dataset with --collect-only or --save-dataset')
    if args.collect_only and args.output:
        parser.error('cannot combine --collect-only with --output; use --save-dataset')
    try:
        mirror_ratio = resolve_mirror_ratio(args.include_mirrors, args.mirror_ratio)
    except ValueError as error:
        parser.error(str(error))

    train_seed = args.train_seed if args.train_seed is not None else seed_eff
    cfg = load_config(args.config)
    if args.deck_split:
        parsed_decks = list(resolve_deck_split(args.deck_split))
        cfg['decks'] = parsed_decks
        cfg['multi_deck'] = parsed_decks != list(DECK_IDS)
    elif args.decks:
        parsed_decks = list(parse_decks(args.decks))
        cfg['decks'] = parsed_decks
        cfg['multi_deck'] = parsed_decks != list(DECK_IDS)
    if args.device:
        cfg['device'] = args.device
    if args.envs is not None:
        cfg['envs'] = args.envs
    if args.threads is not None:
        cfg['threads'] = args.threads
    if args.hidden is not None:
        cfg['hidden'] = args.hidden
    if args.arch is not None:
        cfg['architecture'] = args.arch
    effective_arch = cfg.get('architecture', 'mlp')
    if effective_arch != 'entity_attention' and (args.attn_dim is not None or args.attn_heads is not None or args.attn_layers is not None):
        parser.error('--attn-dim/--attn-heads/--attn-layers require --arch entity_attention')
    if effective_arch == 'entity_attention':
        cfg['architecture'] = 'entity_attention'
        cfg['attn_dim'] = args.attn_dim if args.attn_dim is not None else (128 if cfg.get('attn_dim') is None else cfg['attn_dim'])
        cfg['attn_heads'] = args.attn_heads if args.attn_heads is not None else (4 if cfg.get('attn_heads') is None else cfg['attn_heads'])
        cfg['attn_layers'] = args.attn_layers if args.attn_layers is not None else (2 if cfg.get('attn_layers') is None else cfg['attn_layers'])
    validate_config(cfg)
    device = resolve_device(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(train_seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(train_seed)

    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        valid_deck_ids = [d['id'] for d in catalog.get('decks', [])]
        decks = parse_decks(cfg['decks'], valid_decks=valid_deck_ids)
        encoder = Encoder(catalog)
        model = build_policy_network(encoder, cfg).to(device)
        _apply_card_embedding_init(model, args.card_embedding_init)
        arch_info = architecture_summary(cfg)
        if args.check:
            ds_check_meta = None
            check_decks = decks
            check_split = args.deck_split
            check_source = source_eff
            check_mirror = mirror_ratio
            check_var_ratio = variant_ratio_eff
            check_var_edits = variant_edits_eff
            check_games = games_eff
            check_seed = seed_eff
            if args.save_dataset:
                save_candidate = args.save_dataset.expanduser().resolve()
                if save_candidate.exists():
                    raise ValueError(f'Dataset path already exists; choose a new path: {save_candidate}')
            if args.load_dataset:
                ds_check_meta = verify_bc_dataset(args.load_dataset, encoder)
                _validate_dataset_compatibility(args, ds_check_meta, valid_deck_ids, cfg)
                check_decks = parse_decks(ds_check_meta.get('decks', list(decks)), valid_decks=valid_deck_ids)
                check_split = ds_check_meta.get('deckSplit', check_split)
                check_source = ds_check_meta.get('sourcePolicy', check_source)
                check_mirror = float(ds_check_meta.get('mirrorRatio', check_mirror))
                check_var_ratio = float(ds_check_meta.get('variantRatio', check_var_ratio))
                check_var_edits = int(ds_check_meta.get('variantEdits', check_var_edits))
                check_games = int((ds_check_meta.get('dataset') or {}).get('games', check_games))
                check_seed = int(ds_check_meta.get('seed', check_seed))
            shapes = []
            check_samples = []
            for index in range(4):
                spec = bc_lineup(index, check_seed, mirror_ratio=check_mirror, decks=check_decks)
                env_decks, _ = resolve_match_decks(
                    spec['decks'], catalog, seed=check_seed, episode_index=index,
                    variant_ratio=check_var_ratio, max_edits=check_var_edits,
                )
                p = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'])
                encoded = encoder.encode(p, ChoiceController(p, allow_concede=cfg.get('allow_concede', True)))
                model.act([encoded], device, deterministic=True)
                shapes.append(len(encoded.mask))
                check_samples.append(encoded)
            latency_ms = benchmark_inference_speed(model, check_samples, device, repeats=10)
            print(json.dumps({
                'mode': 'bc_check_only', 'optimizerCreated': False, 'trainingStarted': False,
                'pythonArchitecture': platform.machine(), 'torch': str(torch.__version__),
                'device': device, 'parameters': sum(p.numel() for p in model.parameters()),
                'architecture': arch_info['architecture'],
                'architectureConfig': arch_info,
                'inferenceLatencyMs': latency_ms,
                'initialCandidateCounts': shapes,
                'rulesFingerprint': encoder.metadata['rulesFingerprint'],
                'layoutFingerprint': encoder.metadata['layoutFingerprint'],
                'allowConcede': cfg.get('allow_concede', True),
                'mergeZeroCostRetreat': cfg.get('merge_zero_cost_retreat', False),
                'cardEmbeddingInit': args.card_embedding_init,
                'seed': check_seed, 'trainSeed': train_seed,
                'plannedGames': check_games, 'plannedEpochs': args.epochs, 'sourcePolicy': check_source,
                'lr': args.lr, 'lrEnd': args.lr_end if args.lr_end is not None else args.lr,
                'deckSplit': check_split,
                'decks': list(check_decks),
                'heldoutDecks': list(HELDOUT_DECK_IDS),
                'variantRatio': check_var_ratio, 'variantEdits': check_var_edits,
                'includeMirrors': check_mirror > 0.0, 'mirrorRatio': check_mirror,
                'loadDataset': str(args.load_dataset.expanduser().resolve()) if args.load_dataset else None,
                'datasetValidated': ds_check_meta is not None,
                'datasetSha256': ds_check_meta['datasetSha256'] if ds_check_meta else None,
                'saveDataset': str(args.save_dataset.expanduser().resolve()) if args.save_dataset else None,
            }, ensure_ascii=False))
            return 0

    if args.save_dataset:
        save_ds_path = args.save_dataset.expanduser().resolve()
        if save_ds_path.exists():
            raise ValueError(f'Dataset path already exists; choose a new path: {save_ds_path}')
    else:
        save_ds_path = None

    output = None
    if not args.collect_only:
        if args.output:
            output = args.output.expanduser().resolve()
        else:
            name = 'bc-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
            output = Path(__file__).resolve().parents[2] / 'pokemon-training' / name
        if output.exists():
            raise ValueError('Output already exists; choose a new directory')

    run_id = uuid.uuid4().hex
    dataset_sha = None
    dataset_source_path = None
    source_policy = source_eff
    deck_split = args.deck_split
    variant_ratio = variant_ratio_eff
    variant_edits = variant_edits_eff
    data_seed = seed_eff
    val_fraction = val_fraction_eff
    teacher_fp = None

    if args.load_dataset:
        dataset_source_path = str(args.load_dataset.expanduser().resolve())
        t0 = time.monotonic()
        train_samples, val_samples, ds_meta = load_bc_dataset(args.load_dataset, encoder)
        _validate_dataset_compatibility(args, ds_meta, valid_deck_ids, cfg)
        load_seconds = time.monotonic() - t0
        dataset_sha = ds_meta['datasetSha256']
        source_policy = ds_meta.get('sourcePolicy', source_policy)
        deck_split = ds_meta.get('deckSplit', deck_split)
        decks = parse_decks(ds_meta.get('decks', list(decks)), valid_decks=valid_deck_ids)
        cfg['decks'] = list(decks)
        cfg['multi_deck'] = list(decks) != list(DECK_IDS)
        mirror_ratio = float(ds_meta.get('mirrorRatio', mirror_ratio))
        variant_ratio = float(ds_meta.get('variantRatio', variant_ratio))
        variant_edits = int(ds_meta.get('variantEdits', variant_edits))
        data_seed = int(ds_meta.get('seed', data_seed))
        val_fraction = float(ds_meta.get('valFraction', val_fraction))
        teacher_fp = ds_meta.get('teacherFingerprint')
        dataset_stats = dict(ds_meta.get('dataset') or {})
        dataset_stats['loadedFrom'] = dataset_source_path
        dataset_stats['loadSeconds'] = load_seconds
        num_games = int(dataset_stats.get('games', 0))
    else:
        num_envs = min(cfg['envs'], games_eff)
        make_env = ParallelPokemonEnv if num_envs > 1 else PokemonEnv
        print(json.dumps({
            'mode': 'bc_collecting', 'output': str(output) if output else str(save_ds_path), 'device': device,
            'games': games_eff, 'envs': num_envs, 'seed': data_seed, 'source': source_policy,
        }), flush=True)
        t0 = time.monotonic()
        with make_env(size=num_envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            if env.catalog().get('rulesFingerprint') != encoder.catalog.get('rulesFingerprint'):
                raise ValueError('Rules fingerprint changed; use a consistent checkout')
            if source_policy == 'teacher':
                teacher_workers = min(num_envs, 12)
                def _on_collect_progress(done, total):
                    print(json.dumps({
                        'mode': 'bc_collecting_progress', 'completed': done, 'total': total,
                        'elapsedSeconds': round(time.monotonic() - t0, 1),
                    }), flush=True)
                with TeacherClient(workers=teacher_workers) as teacher:
                    teacher_fp = teacher.fingerprint
                    episodes = collect_demos(
                        env, encoder, cfg, games_eff,
                        seed=data_seed, num_envs=num_envs, source='teacher', teacher=teacher,
                        mirror_ratio=mirror_ratio, decks=decks,
                        variant_ratio=variant_ratio, variant_edits=variant_edits,
                        on_progress=_on_collect_progress,
                        progress_every=max(100, games_eff // 10) if games_eff >= 100 else 0,
                    )
            else:
                episodes = collect_demos(
                    env, encoder, cfg, games_eff,
                    seed=data_seed, num_envs=num_envs, source='fallback',
                    mirror_ratio=mirror_ratio, decks=decks,
                    variant_ratio=variant_ratio, variant_edits=variant_edits,
                )
        collect_seconds = time.monotonic() - t0
        train_samples, val_samples = split_episodes(episodes, val_fraction=val_fraction)
        if not train_samples:
            raise RuntimeError('No demonstration samples collected')

        num_games = len(episodes)
        variant_seats = sum(sum(1 for flag in e.get('variantsUsed', []) if flag) for e in episodes)
        unique_variant_fps = len({
            fp for e in episodes for flag, fp in zip(e.get('variantsUsed', []), e.get('deckFingerprints', [])) if flag and fp
        })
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
            'variantSeats': variant_seats,
            'variantSeatShare': variant_seats / (2 * num_games),
            'uniqueVariantLists': unique_variant_fps,
            'collectionSeconds': collect_seconds,
        }
        del episodes

        if save_ds_path is not None:
            saved_meta = save_bc_dataset(save_ds_path, train_samples, val_samples, {
                'sourcePolicy': source_policy,
                'deckSplit': deck_split,
                'decks': list(decks),
                'heldoutDecks': list(HELDOUT_DECK_IDS),
                'seed': data_seed,
                'valFraction': val_fraction,
                'mirrorRatio': mirror_ratio,
                'variantRatio': variant_ratio,
                'variantEdits': variant_edits,
                **({'variantGeneratorFingerprint': variant_generator_fingerprint()} if variant_ratio > 0.0 else {}),
                'collectionConfig': _dataset_semantic_config(cfg),
                **({'teacherFingerprint': teacher_fp} if teacher_fp is not None else {}),
                'dataset': dataset_stats,
                'encoder': encoder.metadata,
            })
            dataset_sha = saved_meta['datasetSha256']
            dataset_source_path = str(save_ds_path)
            if args.collect_only:
                print(json.dumps({
                    'mode': 'bc_dataset_saved',
                    'datasetPath': str(save_ds_path),
                    'datasetSha256': dataset_sha,
                    'dataset': dataset_stats,
                }, ensure_ascii=False), flush=True)
                return 0

    bc_config = {
        'games': num_games, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'lr': args.lr, 'lr_end': args.lr_end if args.lr_end is not None else args.lr,
        'value_coef': args.value_coef, 'weight_decay': args.weight_decay,
        'entropy_coef': args.entropy_coef, 'val_fraction': val_fraction,
        'seed': data_seed, 'train_seed': train_seed,
        'card_embedding_init': args.card_embedding_init,
        'architecture': arch_info['architecture'],
        'architectureConfig': arch_info,
        'deck_split': deck_split, 'decks': list(decks), 'mirror_ratio': mirror_ratio,
        'variant_ratio': variant_ratio, 'variant_edits': variant_edits,
        **({'datasetPath': dataset_source_path} if dataset_source_path else {}),
        **({'datasetSha256': dataset_sha} if dataset_sha else {}),
    }

    bench_samples = [s.encoded for s in train_samples[:32]]
    inference_latency = benchmark_inference_speed(model, bench_samples, device, repeats=15)
    network_params = sum(p.numel() for p in model.parameters())

    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'manifest.json', {
        'mode': 'behavior_cloning', 'sourcePolicy': source_policy,
        'deckSplit': deck_split,
        'decks': list(decks),
        'heldoutDecks': list(HELDOUT_DECK_IDS),
        'variantRatio': variant_ratio, 'variantEdits': variant_edits,
        **({'variantGeneratorFingerprint': variant_generator_fingerprint()} if variant_ratio > 0.0 else {}),
        'includeMirrors': mirror_ratio > 0.0, 'mirrorRatio': mirror_ratio,
        'cardEmbeddingInit': args.card_embedding_init,
        'architecture': arch_info['architecture'],
        'architectureConfig': arch_info,
        'trainSeed': train_seed,
        **({'datasetPath': dataset_source_path} if dataset_source_path else {}),
        **({'datasetSha256': dataset_sha} if dataset_sha else {}),
        **({'teacherFingerprint': teacher_fp} if teacher_fp is not None else {}),
        'config': cfg, 'bcConfig': bc_config, 'dataset': dataset_stats,
        'encoder': encoder.metadata,
        'networkParameters': network_params,
        'inferenceLatencyMs': inference_latency,
        'runId': run_id, 'device': device,
    })
    print(json.dumps({
        'mode': 'bc_training', 'architecture': arch_info['architecture'],
        'networkParameters': network_params, 'inferenceLatencyMs': inference_latency,
        'cardEmbeddingInit': args.card_embedding_init,
        'trainSeed': train_seed, 'datasetSha256': dataset_sha, 'dataset': dataset_stats,
    }), flush=True)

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
        learning_rate=args.lr, lr_end=args.lr_end, value_coef=args.value_coef,
        weight_decay=args.weight_decay, entropy_coef=args.entropy_coef,
        device=device, on_epoch=on_epoch, shuffle_seed=train_seed,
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
