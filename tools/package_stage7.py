"""Build a portable training-only archive. No databases, accounts or user replays."""
import argparse
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'package.json', 'stage7.sh', 'training/STAGE7.md', 'training/requirements.txt',
    'training/compat/stage6-catalog.json', 'training/configs/*.json', 'training/rl/*.py',
    'training/*.py', 'training/*.mjs', 'tools/training-env.mjs', 'tools/training-root-resource-env.mjs',
    'tools/teacher-worker.mjs', 'tests/test_stage7.py', 'tests/test_cancel_guard.py',
    'tests/test_training_loops.py', 'tests/test_training_ppo.py', 'server/rooms.mjs',
    'server/ai-tactics.mjs', 'server/ai-policy.mjs', 'server/ai-energy-costs.mjs',
    'server/ai-attachments.mjs', 'server/ai-opponent-threats.mjs', 'server/ai-facts.mjs',
    'server/ai-evolution.mjs', 'server/ai-observation.mjs',
    'dist/battle-records.js', 'dist/card-prints.js', 'dist/catalog-rules.js',
    'dist/data.js', 'dist/new-cards.js', 'dist/decks.js', 'dist/engine.js', 'dist/deck-knowledge.js',
    'models/stage7-u1361.pt', 'models/stage7-u1300.pt',
    'models/stage7-u1361.pt.json', 'models/stage7-u1300.pt.json',
]


def build(output, folder='pokemon-stage7'):
    if folder not in ('pokemon-stage7', 'pokemon-stage7-guard'):
        raise ValueError('Unknown Stage7 archive folder')
    paths = []
    for pat in FILES:
        matches = sorted(ROOT.glob(pat))
        if not matches:
            raise FileNotFoundError(pat)
        paths.extend(matches)
    with tarfile.open(output, 'x:gz') as tar:
        for path in paths:
            if path.name == 'stage7-recover.py':
                continue  # Standalone installer for the original package only.
            if not path.is_file() or path.is_symlink():
                raise ValueError(f'Invalid archive entry: {path}')
            tar.add(path, arcname=folder+'/'+path.relative_to(ROOT).as_posix(), recursive=False)
    print(f'{output} ({len(paths)} files)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--separate', action='store_true', help='extract beside the original Stage7 code')
    args = parser.parse_args()
    build(args.output, 'pokemon-stage7-guard' if args.separate else 'pokemon-stage7')
