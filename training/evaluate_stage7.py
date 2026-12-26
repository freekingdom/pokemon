"""Run an independent deterministic panel, or every ordered deck matchup."""
import argparse
import json
from pathlib import Path

import torch

from .pokemon_env import ParallelPokemonEnv, PokemonEnv
from .rl.architectures import build_policy_network
from .rl.checkpoint import atomic_json, load_checkpoint
from .rl.config import load_config, resolve_device, validate_config
from .rl.encoding import Encoder
from .rl.self_play import _state_dict_sha256
from .rl.stage7 import Curriculum, bind_plan, fingerprint
from .rl.stage7_eval import run_panel
from .rl.stage8 import load_reference_compat
from .rl.guarded_stage7 import run_guarded_panel
from .rl.teacher import TeacherClient

DEFAULT_STAGE7_CONFIG = Path(__file__).parent / 'configs' / 'stage7.json'
DEFAULT_STAGE7_ANCHOR = Path(__file__).resolve().parents[1] / 'models' / 'stage7-u1361.pt'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=DEFAULT_STAGE7_CONFIG,
                    help='Stage 7 config used when evaluating initializationOnly / BC warmup weights')
    ap.add_argument('--anchor', type=Path, default=None,
                    help='optional anchor checkpoint for "init" opponent when evaluating initializationOnly / BC warmup weights')
    ap.add_argument('--device', choices=['auto','cpu','cuda','mps'], default='auto')
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=9170521)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--no-cancel-guard', action='store_true', help='reproduce original decisions without the cancellation guard')
    ap.add_argument('--compare-guard', action='store_true', help='run A/B evaluation with CancelGuard ON and OFF on identical seeds')
    ap.add_argument('--allow-updated-teacher', action='store_true', help='allow evaluating an older checkpoint even if teacher.mjs was upgraded')
    ap.add_argument('--full', action='store_true', help='all 19 x 19 pairings, including mirrors')
    ap.add_argument('--opponents', nargs='+', choices=['u1300','init','teacher'], default=['u1300','init','teacher'])
    ap.add_argument('--learners', nargs='+', help='optional subset of learner deck IDs')
    args = ap.parse_args()
    if not 1 <= args.envs <= 64 or not 1 <= args.threads <= 32:
        ap.error('Invalid envs or threads')
    if args.output.exists():
        ap.error('Choose a new output directory')
    if len(set(args.opponents)) != len(args.opponents):
        ap.error('Duplicate opponent')
    if args.no_cancel_guard and args.compare_guard:
        ap.error('Cannot combine --no-cancel-guard with --compare-guard')
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    with PokemonEnv() as metadata:
        enc = Encoder(metadata.catalog())
    ck = load_checkpoint(args.checkpoint, enc, evaluation_only=True)
    is_init_only = bool(ck.get('initializationOnly')) or ('stage7' not in (ck.get('config') or {}))
    if is_init_only:
        cfg = dict(load_config(args.config), envs=args.envs, threads=args.threads, eval_games_per_case=args.repeats)
        bind_plan(cfg, enc.catalog)
        init_meta = dict(ck.get('migration') or {})
        cfg['stage7']['initialization'] = init_meta
        validate_config(cfg)
        progress = {
            'steps': int((ck.get('progress') or {}).get('steps', 0)),
            'updates': int((ck.get('progress') or {}).get('updates', 0)),
            'runId': init_meta.get('warmupRunId') or 'init-eval',
        }
    else:
        cfg = dict(ck['config'], envs=args.envs, threads=args.threads, eval_games_per_case=args.repeats)
        validate_config(cfg)
        progress = ck['progress']
        if progress.get('stage7Fingerprint') != fingerprint(cfg['stage7']):
            ap.error('Use Stage7 training weights and matching code')
    with ParallelPokemonEnv(args.envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env, \
            TeacherClient(workers=min(args.envs, 8)) as teacher:
        if (not is_init_only and 'teacher' in args.opponents and not args.allow_updated_teacher
                and teacher.fingerprint != progress['teacherFingerprint']):
            ap.error('Teacher fingerprint changed (pass --allow-updated-teacher to evaluate against upgraded Teacher)')
        curriculum = Curriculum(cfg, enc.catalog)
        if args.learners and not set(args.learners).issubset(curriculum.ids):
            ap.error(f'Unknown deck, choices are {curriculum.ids}')
        model_cfg = ck['config'] if is_init_only else cfg
        model = build_policy_network(enc, model_cfg).to(device)
        model.load_state_dict(ck['model'], strict=True)
        ref = load_reference_compat(cfg, enc, device, resume=not is_init_only)
        if is_init_only:
            anchor_candidates = []
            if args.anchor is not None:
                anchor_candidates.append(args.anchor)
            warmup_init = (ck.get('migration') or {}).get('warmupInitWeights')
            if warmup_init:
                anchor_candidates.append(Path(warmup_init))
            anchor_candidates.append(DEFAULT_STAGE7_ANCHOR)
            anchor_path = next((p for p in anchor_candidates if p.exists()), None)
            if anchor_path is None:
                ap.error('Could not find anchor checkpoint; pass --anchor explicitly')
            anchor_ck = load_checkpoint(anchor_path, enc, evaluation_only=True)
            anchor = build_policy_network(enc, anchor_ck['config']).to(device)
            anchor.load_state_dict(anchor_ck['model'], strict=True)
        else:
            folder = args.checkpoint.resolve().parent
            if folder.name == 'checkpoints':
                folder = folder.parent
            anchor_path = folder/'self_play_pool'/'anchor.pt'
            if not anchor_path.exists():
                # Downloaded reports omit the pool. Require the exact stored anchor digest below.
                anchor_path = DEFAULT_STAGE7_ANCHOR
            old_ck = torch.load(anchor_path, map_location='cpu', weights_only=True)
            old = old_ck['model']
            if _state_dict_sha256(old) != progress['selfPlayPool']['anchor']['sha256']:
                ap.error('Initialization weights do not match checkpoint')
            anchor_cfg = dict(old_ck.get('config') or cfg)
            anchor = build_policy_network(enc, anchor_cfg).to(device)
            anchor.load_state_dict(old, strict=True)
        args.output.mkdir(parents=True, exist_ok=False)
        if args.compare_guard:
            on_dir = args.output / 'guard-on'
            off_dir = args.output / 'guard-off'
            on_dir.mkdir(parents=True, exist_ok=False)
            off_dir.mkdir(parents=True, exist_ok=False)
            run_guarded_panel(
                env, enc, model, cfg, curriculum, anchor.eval(), ref[1], teacher, device,
                progress, on_dir, seed=args.seed, full=args.full, opponents=args.opponents,
                learners=args.learners,
            )
            run_panel(
                env, enc, model, cfg, curriculum, anchor.eval(), ref[1], teacher, device,
                progress, off_dir, seed=args.seed, full=args.full, opponents=args.opponents,
                learners=args.learners,
            )
            steps = progress['steps']
            comparison = {}
            for label in args.opponents:
                on_rep = json.loads((on_dir / f'{steps:09d}-vs-{label}.json').read_text(encoding='utf8'))
                off_rep = json.loads((off_dir / f'{steps:09d}-vs-{label}.json').read_text(encoding='utf8'))
                def _pack(rep):
                    s = rep['summary']
                    return {
                        'winRate': s['winRateAllAttempts'],
                        'presetWinRate': (rep['byPool'].get('preset') or {}).get('winRateAllAttempts'),
                        'customWinRate': (rep['byPool'].get('custom') or {}).get('winRateAllAttempts'),
                        'policyLoops': s['policyLoops'],
                        'cancellations': s['cancellations'],
                        'repeatCancellations': s['repeatCancellations'],
                        'cancelGuard': rep.get('cancelGuard'),
                    }
                comparison[label] = {'guardOn': _pack(on_rep), 'guardOff': _pack(off_rep)}
            ab_payload = {
                'mode': 'stage7_guard_ab',
                'checkpoint': str(args.checkpoint),
                'steps': steps,
                'seed': args.seed,
                'full': bool(args.full),
                'comparison': comparison,
            }
            atomic_json(args.output / 'guard-ab-summary.json', ab_payload)
            print(json.dumps(ab_payload, ensure_ascii=False), flush=True)
        else:
            panel = run_panel if args.no_cancel_guard else run_guarded_panel
            panel(env, enc, model, cfg, curriculum, anchor.eval(), ref[1], teacher, device,
                  progress, args.output, seed=args.seed, full=args.full, opponents=args.opponents,
                  learners=args.learners)


if __name__ == '__main__':
    main()
