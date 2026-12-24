"""Run an independent deterministic panel, or every ordered deck matchup."""
import argparse
from pathlib import Path

import torch

from .pokemon_env import ParallelPokemonEnv, PokemonEnv
from .rl.architectures import build_policy_network
from .rl.checkpoint import load_checkpoint
from .rl.config import resolve_device, validate_config
from .rl.encoding import Encoder
from .rl.self_play import _state_dict_sha256
from .rl.stage7 import Curriculum, fingerprint
from .rl.stage7_eval import load_reference, run_panel
from .rl.guarded_stage7 import run_guarded_panel
from .rl.teacher import TeacherClient


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', choices=['auto','cpu','cuda','mps'], default='auto')
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=9170521)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--no-cancel-guard', action='store_true', help='reproduce original decisions without the cancellation guard')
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
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    with PokemonEnv() as metadata:
        enc = Encoder(metadata.catalog())
    ck = load_checkpoint(args.checkpoint, enc)
    cfg = dict(ck['config'], envs=args.envs, threads=args.threads, eval_games_per_case=args.repeats)
    validate_config(cfg)
    progress = ck['progress']
    if 'stage7' not in cfg or progress.get('stage7Fingerprint') != fingerprint(cfg['stage7']):
        ap.error('Use Stage7 training weights and matching code')
    with ParallelPokemonEnv(args.envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env, \
            TeacherClient(workers=min(args.envs, 8)) as teacher:
        if teacher.fingerprint != progress['teacherFingerprint']:
            ap.error('Teacher fingerprint changed')
        curriculum = Curriculum(cfg, enc.catalog)
        if args.learners and not set(args.learners).issubset(curriculum.ids):
            ap.error(f'Unknown deck, choices are {curriculum.ids}')
        model = build_policy_network(enc, cfg).to(device)
        model.load_state_dict(ck['model'], strict=True)
        ref = load_reference(cfg, enc, device, resume=True)
        folder = args.checkpoint.resolve().parent
        if folder.name == 'checkpoints':
            folder = folder.parent
        anchor_path = folder/'self_play_pool'/'anchor.pt'
        if not anchor_path.exists():
            # Downloaded reports omit the pool. Require the exact stored anchor digest below.
            anchor_path = Path(__file__).resolve().parents[1]/'models'/'stage7-u1361.pt'
        old = torch.load(anchor_path, map_location='cpu', weights_only=True)['model']
        if _state_dict_sha256(old) != progress['selfPlayPool']['anchor']['sha256']:
            ap.error('Initialization weights do not match checkpoint')
        anchor = build_policy_network(enc, cfg).to(device)
        anchor.load_state_dict(old, strict=True)
        args.output.mkdir(parents=True, exist_ok=False)
        panel = run_panel if args.no_cancel_guard else run_guarded_panel
        panel(env, enc, model, cfg, curriculum, anchor.eval(), ref[1], teacher, device,
                  progress, args.output, seed=args.seed, full=args.full, opponents=args.opponents,
                  learners=args.learners)


if __name__ == '__main__':
    main()
