"""Stage 7 scheduling. Only learner episodes are weighted; validation stays separate."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random

from .deck_variants import deck_list_fingerprint, validate_deck_list, resolve_match_decks
from .rollout import episode_seed

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def base_cards():
    path = ROOT / 'training/compat/stage6-catalog.json'
    return frozenset(json.loads(path.read_text(encoding='utf8'))['cards'])


def bind_plan(config, catalog):
    """Called on a fresh run only. Resume reads the resolved lists in the checkpoint."""
    plan = config['stage7']
    raw = json.loads((ROOT / plan['deck_file']).read_text(encoding='utf8'))
    plan['custom'] = raw if isinstance(raw, list) else raw.get('decks', [raw])
    plan['new_keys'] = sorted(set(catalog['cards']) - base_cards())


def fingerprint(plan):
    h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode())
    for name in ('dist/catalog-rules.js', 'dist/card-prints.js'):
        h.update((ROOT / name).read_bytes())
    for name in ('stage7.py', 'stage7_audit.py', 'stage7_eval.py', 'self_play.py'):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=64)
def shuffled_block(seed, block, weights):
    # Repeatable even if several workers finish their games in a different order.
    items = [label for label, count in weights for _ in range(count)]
    random.Random(f's7:batch:{seed}:{block}').shuffle(items)
    return tuple(items)


class Curriculum:
    def __init__(self, cfg, catalog):
        self.cfg = cfg
        self.catalog = catalog
        self.lists = {d['id']: d for d in catalog['decks']}
        plan = cfg['stage7']
        self.presets = list(cfg['decks'])
        if cfg.get('learner_decks') or not cfg.get('opponent_mix'):
            raise ValueError('Stage7 requires the full learner pool and opponent_mix')
        self.custom = {}
        self.weights = []
        if not isinstance(plan['custom'], list) or not plan['custom']:
            raise ValueError('Expected a nonempty array of custom decks')
        for d in plan['custom']:
            key = d.get('id')
            if (not isinstance(key, str) or not key.strip() or key in self.custom or
                    key in {p['id'] for p in catalog['decks']} or not isinstance(d.get('name'), str)
                    or not d['name'].strip()):
                raise ValueError(f'Invalid, duplicate or reserved deck ID/name: {key}')
            ok, errors = validate_deck_list(d.get('list'), catalog['cards'])
            if not ok:
                raise ValueError(f'{key}: {errors}')
            w = d.get('weight', 1)
            if type(w) not in (float, int) or not math.isfinite(w) or w <= 0:
                raise ValueError(f'Invalid weight for {key}')
            self.weights.append(w)
            self.custom[key] = {k: d[k] for k in ('id', 'name', 'list')}
        extras = set(catalog['cards']) - base_cards()
        if set(plan['new_keys']) != extras:
            raise ValueError('Stage7 new-card set changed')
        self.missing = sorted(extras - set().union(*(d['list'] for d in self.custom.values())))
        if plan.get('require_all_new', True) and self.missing:
            raise ValueError(f'New cards not in custom pool: {self.missing}')
        self.groups = tuple(sorted(plan['weights'].items()))
        if (any(k not in ['balanced', 'custom', *self.presets] or type(v) is not int or v < 0
                for k, v in self.groups) or sum(v for _, v in self.groups) != 100):
            raise ValueError('Stage7 weights must be integer percentages totaling 100')
        if plan.get('require_all_new', True) and not plan['weights'].get('custom'):
            raise ValueError('Custom pool has zero training weight')
        self.p_custom = plan['custom_opponent_ratio']
        self.p_ref = plan['reference_within_self_play']
        for p in (self.p_custom, self.p_ref):
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError('Stage7 opponent fractions must be in [0,1]')
        if plan.get('require_all_new') not in (True, False):
            raise ValueError('require_all_new must be boolean')
        if type(plan.get('eval_seed')) is not int or not 0 <= plan['eval_seed'] < 2**31:
            raise ValueError('Invalid Stage7 eval_seed')
        if not cfg['opponent_mix'].get('teacher', 0) > 0:
            raise ValueError('Stage7 periodic evaluation requires teacher')
        self.ids = self.presets + list(self.custom)

    def match(self, index, mix):
        cfg = self.cfg
        seed = cfg['seed']
        rng = random.Random(f's7:episode:{seed}:{index}')
        group = shuffled_block(seed, index // 100, self.groups)[index % 100]
        if group == 'balanced':
            learner = rng.choice(self.presets)
        elif group == 'custom':
            learner = rng.choices(list(self.custom), self.weights)[0]
        else:
            learner = group
        if rng.random() < cfg.get('mirror_ratio', 0):
            opponent = learner
        elif rng.random() < self.p_custom and len(self.custom) > int(learner in self.custom):
            opponent = rng.choice([d for d in self.custom if d != learner])
        else:
            opponent = rng.choice([d for d in self.presets if d != learner])
        seat = rng.randrange(2)
        pair = [learner, opponent] if seat == 0 else [opponent, learner]
        kind = rng.choices(list(mix), list(mix.values()))[0]
        spec = dict(seed=episode_seed(seed, index), decks=pair, learner=seat,
                    opponent=kind, first=rng.randrange(2), isMirror=learner == opponent,
                    sampleGroup=group, reference=kind == 'self_play' and rng.random() < self.p_ref)
        # Only mutate preset lists. A hand-built evolution line must stay intact.
        env_decks, meta = resolve_match_decks(
            [d if d not in self.custom else self.presets[0] for d in pair],
            self.catalog, seed=seed, episode_index=index,
            variant_ratio=cfg.get('variant_ratio', 0), max_edits=cfg.get('variant_edits', 6))
        for i, key in enumerate(pair):
            if key in self.custom:
                env_decks[i] = self.custom[key]
                meta['variantsUsed'][i] = False
            if not meta['variantsUsed'][i]:
                original = self.custom.get(key) or self.lists[key]
                meta['fingerprints'][i] = deck_list_fingerprint(original['list'])
        return spec, env_decks, meta


def summary(rows):
    groups = Counter()
    decks = Counter()
    opponents = Counter()
    cards = {k: Counter() for k in ('inDeck', 'seenInHand', 'used')}
    totals = Counter()
    targets = Counter()
    for row in rows:
        audit = row['stage7']
        groups[row.get('sampleGroup', 'evaluation')] += 1
        decks[row['learnerDeck']] += 1
        opponents[row.get('opponentLabel', row['opponent'])] += 1
        for k in cards:
            cards[k].update(audit[k])
        totals.update(audit['stats'])
        targets.update(audit['joltikTargets'])
    return dict(groups=dict(groups), decks=dict(decks), opponents=dict(opponents),
                newCardGames={k: dict(v) for k, v in cards.items()},
                totals=dict(totals), joltikTargets=dict(targets))
