"""Frozen train/held-out deck splits and legal 60-card PTCG deck-variant generator.

Stage 1.3 + Stage 2 of the universal PTCG AI training roadmap:
- Strictly separates the 8 training preset decks from the 3 held-out preset decks
  (`preset-gardevoir`, `preset-raging-bolt`, `preset-eevee-box`).
- Generates deterministic, 100% PTCG-legal 60-card deck variants (mirroring
  `dist/decks.js:validateDeck`) using only universal/compatible tech cards and
  equivalent alternate prints, without leaking held-out archetype cards into
  training splits.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

# Frozen Stage 1.3 split (8 training decks, 3 strict held-out decks)
TRAIN_DECK_IDS = (
    'preset-fire',
    'preset-festival',
    'preset-dragapult',
    'preset-froslass',
    'preset-gholdengo',
    'preset-joltik',
    'preset-selfdestruct-dragapult',
    'preset-n-zoroark',
)
HELDOUT_DECK_IDS = (
    'preset-gardevoir',
    'preset-raging-bolt',
    'preset-eevee-box',
)
ALL_PRESET_DECK_IDS = TRAIN_DECK_IDS + HELDOUT_DECK_IDS

DECK_SPLITS = {
    'train8': TRAIN_DECK_IDS,
    'heldout3': HELDOUT_DECK_IDS,
    'all11': ALL_PRESET_DECK_IDS,
}

# Universal, archetype-neutral tech pools (strictly excluding held-out archetype cards
# such as sada, glassTrumpet, briar, areaZero, gardevoir, ragingBolt, noctowl, eeveeEx).
UNIVERSAL_SUPPORTERS = (
    'research',
    'iono',
    'lillie',
    'judge',
    'boss',
    'turo',
    'kieran',
    'blackbelt',
    'arven',
    'colressTenacity',
    'crispin',
    'lana',
    'hilda',
    'cilan',
    'cipher',
)
UNIVERSAL_ITEMS = (
    'nest',
    'ultra',
    'poffin',
    'switch',
    'pokegear',
    'stretcher',
    'rod',
    'palPad',
    'catcher',
    'pokemonCatcher',
    'picnic',
    'hammer',
    'enhancedHammer',
    'vessel',
    'energysearch',
    'energyRetrieval',
    'energySwitch',
    'pad',
    'bug',
    'candy',
)
UNIVERSAL_TOOLS = (
    'balloon',
    'rescueBoard',
    'braveryCharm',
    'vitality',
    'defiance',
    'hourglass',
    'brave',
    'expShare',
    'tm',
    'tmDevo',
    'tmTurbo',
)
UNIVERSAL_STADIUMS = (
    'artazon',
    'jamming',
    'gravityMountain',
)
UNIVERSAL_SPECIAL_ENERGIES = (
    'jet',
    'mist',
    'luminous',
)
UNIVERSAL_UTILITY_BASICS = (
    'budew',
    'shaymin',
    'psyduck',
    'fezCSV8',
    'bloodmoon',
    'ironBundle',
    'flutterMane',
    'mew',
    'tatsugiri',
    'maractus',
    'munkidoriCSV8',
)
UNIVERSAL_ACE_SPECS = (
    'prime',
    'stamp',
    'secretbox',
    'maxbelt',
    'energypro',
    'neoUpper',
)

# Archetype-essential stadiums whose minimum copy count must be preserved so the deck functions.
CORE_STADIUM_FLOORS = {
    'grounds': 3,    # Festival Lead requires Festival Grounds
    'spikemuth': 2,  # Marnie's Grimmsnarl setup
    'nCastle': 1,    # N's Zoroark free retreat
    'areaZero': 1,   # Tera expanded bench (for heldout3 variant eval)
}


def resolve_deck_split(name, *, valid_decks=None):
    """Resolve a named split ('train8', 'heldout3', 'all11') against catalog decks."""
    if name not in DECK_SPLITS:
        raise ValueError(f'Unknown deck split {name!r}; expected one of {tuple(DECK_SPLITS)}')
    decks = DECK_SPLITS[name]
    if valid_decks is not None:
        missing = [d for d in decks if d not in valid_decks]
        if missing:
            raise ValueError(f'Deck split {name!r} references missing catalog decks: {missing}')
    return decks


def deck_list_fingerprint(deck_list):
    """Canonical SHA-256 fingerprint of a 60-card deck list."""
    canonical = sorted((k, int(v)) for k, v in deck_list.items() if int(v) > 0)
    return hashlib.sha256(json.dumps(canonical, separators=(',', ':')).encode()).hexdigest()[:16]


def validate_deck_list(deck_list, cards):
    """Mirror `dist/decks.js:validateDeck` exactly, returning `(valid, errors)`."""
    errors = []
    if not isinstance(deck_list, dict):
        return False, ['卡表格式无效。']
    name_counts = Counter()
    total = 0
    basics = 0
    aces = 0
    for key, count in deck_list.items():
        if key not in cards:
            errors.append(f'存在未收录的卡牌：{key}。')
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 60:
            errors.append(f'{cards[key].get("name", key)}的数量须为1至60的整数。')
            continue
        c = cards[key]
        total += count
        if not (c.get('kind') == 'energy' and c.get('basic')):
            name_counts[c['name']] += count
        if c.get('kind') == 'pokemon' and c.get('stage') == 0:
            basics += count
        if c.get('ace'):
            aces += count
    if total != 60:
        errors.append(f'卡组须正好60张，当前{total}张。')
    for name, n in name_counts.items():
        if n > 4:
            errors.append(f'同名卡「{name}」合计{n}张，最多4张（不同版本合并计算）。')
    if aces > 1:
        errors.append('整副卡组最多只能有1张ACE SPEC。')
    if basics < 1:
        errors.append('至少需要1张基础宝可梦。')
    return len(errors) == 0, errors


def _name_count(deck_list, cards, card_name):
    return sum(n for k, n in deck_list.items() if k in cards and cards[k].get('name') == card_name)


def _deck_metrics(deck_list, cards):
    basic_mons = 0
    hp70_basics = 0
    non_ex_basics = 0
    non_ex_mons = 0
    stage1_plus = 0
    stage2_plus = 0
    basic_energy_total = 0
    basic_energy_types = set()
    all_energy_types = set()
    energy_total = 0
    grass_cards = 0
    tool_count = 0
    ex_count = 0
    ace_count = 0
    pre_evo_names = set()
    evo_target_names = set()
    stage2_candy_basics = set()
    needs_candy = False
    for k, n in deck_list.items():
        c = cards[k]
        kind = c.get('kind')
        if c.get('ace'):
            ace_count += n
        if kind == 'pokemon':
            if c.get('stage') == 0:
                basic_mons += n
                if (c.get('hp') or 0) <= 70:
                    hp70_basics += n
                if not c.get('ex'):
                    non_ex_basics += n
            if not c.get('ex'):
                non_ex_mons += n
            else:
                ex_count += n
            if (c.get('stage') or 0) >= 1:
                stage1_plus += n
                if c.get('from'):
                    pre_evo_names.add(c['from'])
                evo_target_names.add(c['name'])
            if (c.get('stage') or 0) >= 2:
                stage2_plus += n
                # Also protect Rare-Candy Basic ancestors (e.g. Togekiss basicFrom -> Togepi, Pidgeot -> Pidgey)!
                if c.get('basicFrom'):
                    stage2_candy_basics.add(c['basicFrom'])
                if c.get('from'):
                    s1_defs = [sc for sc in cards.values() if sc.get('kind') == 'pokemon' and sc.get('name') == c['from']]
                    for sc in s1_defs:
                        if sc.get('from'):
                            stage2_candy_basics.add(sc['from'])
                    if not any(cards[dk].get('name') == c['from'] for dk in deck_list):
                        needs_candy = True
            if c.get('type') == 'G':
                grass_cards += n
        elif kind == 'energy':
            energy_total += n
            if c.get('basic'):
                basic_energy_total += n
                if c.get('energy'):
                    basic_energy_types.add(c['energy'])
                    all_energy_types.add(c['energy'])
                if c.get('energy') == 'G':
                    grass_cards += n
            elif k in ('luminous', 'reversal', 'neoUpper'):
                all_energy_types.add('*')
        elif kind == 'tool':
            tool_count += n
    if needs_candy:
        pre_evo_names.update(stage2_candy_basics)
    return {
        'basic_mons': basic_mons,
        'hp70_basics': hp70_basics,
        'non_ex_basics': non_ex_basics,
        'non_ex_mons': non_ex_mons,
        'stage1_plus': stage1_plus,
        'stage2_plus': stage2_plus,
        'basic_energy_total': basic_energy_total,
        'basic_energy_types': basic_energy_types,
        'all_energy_types': all_energy_types,
        'energy_total': energy_total,
        'grass_cards': grass_cards,
        'tool_count': tool_count,
        'ex_count': ex_count,
        'ace_count': ace_count,
        'pre_evo_names': pre_evo_names,
        'evo_target_names': evo_target_names,
        'needs_candy': needs_candy,
    }


def _can_add_card(deck_list, cards, key, metrics, *, allow_ace_add=False):
    if key not in cards:
        return False
    c = cards[key]
    if c.get('ace') and not allow_ace_add and metrics['ace_count'] >= 1:
        return False
    if not (c.get('kind') == 'energy' and c.get('basic')):
        if _name_count(deck_list, cards, c['name']) >= 4:
            return False
    # Compatibility gates so generated decks stay genuinely playable.
    if key == 'poffin' and metrics['hp70_basics'] < 3:
        return False
    if key == 'crispin' and len(metrics['basic_energy_types']) < 2:
        return False
    if key == 'lana' and metrics['non_ex_mons'] < 2:
        return False
    if key == 'cilan' and metrics['ex_count'] < 2:
        return False
    if key in ('vessel', 'energyRetrieval', 'energySwitch', 'expShare', 'tmTurbo') and metrics['basic_energy_total'] < 4:
        return False
    if key in ('energysearch', 'hourglass') and metrics['basic_energy_total'] < 3:
        return False
    if key in ('pad', 'tm', 'hilda') and metrics['stage1_plus'] < 2:
        return False
    if key == 'candy' and metrics['stage2_plus'] < 1:
        return False
    if key == 'bug' and metrics['grass_cards'] < 6:
        return False
    if key == 'brave' and metrics['non_ex_mons'] < 3:
        return False
    if key == 'artazon' and metrics['non_ex_basics'] < 3:
        return False
    if key == 'jamming' and metrics['tool_count'] >= 2:
        return False
    if key == 'gravityMountain' and metrics['stage2_plus'] >= 1:
        return False
    if key == 'luminous' and len(metrics['basic_energy_types']) < 2:
        return False
    if key == 'munkidoriCSV8' and 'D' not in metrics['all_energy_types'] and '*' not in metrics['all_energy_types']:
        return False
    if key == 'energypro' and len(metrics['basic_energy_types']) < 3:
        return False
    if key == 'neoUpper' and metrics['stage2_plus'] < 1:
        return False
    if key in UNIVERSAL_UTILITY_BASICS and _name_count(deck_list, cards, c['name']) >= 2:
        return False
    return True


def _min_floor(key, base_list, cards, metrics, orig_basic_mons, orig_energy_total):
    """Minimum copies of `key` to preserve archetype identity and playability."""
    c = cards[key]
    kind = c.get('kind')
    base_n = base_list.get(key, 0)
    if key in CORE_STADIUM_FLOORS:
        return min(base_n, CORE_STADIUM_FLOORS[key])
    if kind == 'energy':
        if c.get('basic'):
            # Keep at least 1 copy of every original basic energy color, and keep total energy near base.
            if metrics['energy_total'] <= max(4, orig_energy_total - 2):
                return base_n
            return 1
        return 0
    if kind == 'pokemon':
        name = c['name']
        # Never break an evolution chain or remove the sole copy of a core evolution/attacker!
        if name in metrics['pre_evo_names']:
            same_name_total = _name_count(base_list, cards, name)
            # Keep total copies of pre-evo >= max(2, same_name_total - 1)
            return max(1, base_n - 1) if same_name_total >= 3 else base_n
        if (c.get('stage') or 0) >= 1:
            return max(1, base_n - 1) if base_n >= 3 else base_n
        if c.get('stage') == 0 and metrics['basic_mons'] <= max(4, orig_basic_mons - 2):
            return base_n
        # Core multi-copy ex/basic attackers (e.g. ironHands, pikachu, miraidon, nReshiram, ragingBolt) keep >= 1
        if base_n >= 2 and (c.get('ex') or c.get('n') or c.get('ancient')):
            return max(1, base_n - 1)
        # Single-copy utility basic can be swapped with another utility basic or trainer
        if key in UNIVERSAL_UTILITY_BASICS or (not c.get('ex') and c.get('stage') == 0 and name not in metrics['pre_evo_names']):
            return 0
        return base_n
    # Trainers (supporters/items/tools/stadiums): flexible unless it's a core archetype item like nPP / superretrieval / required candy
    if key == 'candy' and metrics.get('needs_candy'):
        return max(1, min(base_n, 1))
    if key in ('nPP', 'superretrieval'):
        return max(1, base_n - 1)
    return 0


def _removable_keys(deck_list, base_list, cards, metrics, orig_basic_mons, orig_energy_total, *, kinds=None, exclude=None):
    out = []
    exclude = exclude or set()
    for k, n in deck_list.items():
        if k in exclude or n <= 0:
            continue
        c = cards[k]
        if kinds and c.get('kind') not in kinds:
            continue
        if c.get('ace'):
            continue
        floor = _min_floor(k, base_list, cards, metrics, orig_basic_mons, orig_energy_total)
        # Double-check name-level evolution pre-evo floor across alternate prints
        if c.get('kind') == 'pokemon' and c['name'] in metrics['pre_evo_names']:
            if _name_count(deck_list, cards, c['name']) <= max(2, _name_count(base_list, cards, c['name']) - 1):
                continue
        if n > floor:
            out.append(k)
    return out


def _apply_swap(deck_list, remove_key, add_key):
    deck_list[remove_key] -= 1
    if deck_list[remove_key] <= 0:
        del deck_list[remove_key]
    deck_list[add_key] = deck_list.get(add_key, 0) + 1


def _equivalent_print_groups(cards):
    """Map card key -> list of alternative keys with identical rules (same name, HP, attacks, ability)."""
    by_sig = {}
    for k, c in cards.items():
        if c.get('kind') != 'pokemon':
            continue
        sig = (
            c.get('name'),
            c.get('type'),
            c.get('hp'),
            c.get('stage'),
            c.get('from'),
            c.get('retreat'),
            c.get('weak'),
            c.get('resist'),
            bool(c.get('ex')),
            bool(c.get('tera')),
            json.dumps(c.get('attacks', []), sort_keys=True, ensure_ascii=False),
            json.dumps(c.get('ability'), sort_keys=True, ensure_ascii=False),
        )
        by_sig.setdefault(sig, []).append(k)
    groups = {}
    for keys in by_sig.values():
        if len(keys) > 1:
            sorted_keys = sorted(keys)
            for k in sorted_keys:
                groups[k] = [other for other in sorted_keys if other != k]
    return groups


def generate_deck_variant(base_deck, cards, *, seed=1, variant_index=0, max_edits=6):
    """Generate a deterministic, legal 60-card variant of `base_deck`.

    Parameters
    ----------
    base_deck : dict
        Catalog deck entry containing `id`, `name`, `list`.
    cards : dict
        Catalog `cards` mapping `cardKey -> cardDef`.
    seed : int
        Master RNG seed.
    variant_index : int
        Variant counter for deterministic uniqueness.
    max_edits : int
        Target number of single-card edits in `[1, 12]` (default 6).

    Returns
    -------
    dict
        Legal deck dict `{id, name, baseDeckId, variantIndex, list, fingerprint, edits}`
        accepted directly by `TrainingEnv.reset(decks=[...])`.
    """
    if max_edits < 1 or max_edits > 12:
        raise ValueError(f'max_edits must be in [1, 12]; got {max_edits}')
    base_id = base_deck['id']
    base_name = base_deck.get('name', base_id)
    base_list = {k: int(v) for k, v in base_deck['list'].items() if int(v) > 0}
    valid_base, base_errors = validate_deck_list(base_list, cards)
    if not valid_base:
        raise ValueError(f'Base deck {base_id!r} is invalid: {base_errors}')

    digest = hashlib.sha256(f'deck_variant:{base_id}:{seed}:{variant_index}'.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], 'big'))

    current = dict(base_list)
    orig_metrics = _deck_metrics(base_list, cards)
    orig_basics = orig_metrics['basic_mons']
    orig_energy = orig_metrics['energy_total']
    print_groups = _equivalent_print_groups(cards)

    # Number of single-card edits: uniform in [max(2, max_edits // 2), max_edits]
    target_edits = rng.randint(max(1, min(2, max_edits)), max_edits)
    edits_applied = []

    # Optional Op E1: Swap 1–2 copies to an identical-rules alternate print (tests print invariance)
    swappable_prints = [k for k in sorted(current) if k in print_groups]
    if swappable_prints and rng.random() < 0.55:
        src = rng.choice(swappable_prints)
        dst = rng.choice(print_groups[src])
        _apply_swap(current, src, dst)
        edits_applied.append(f'print:{src}->{dst}')

    # Optional ACE SPEC swap (low probability, preserves <= 1 ACE SPEC)
    cur_aces = [k for k in sorted(current) if cards[k].get('ace')]
    if len(cur_aces) == 1 and rng.random() < 0.2:
        old_ace = cur_aces[0]
        metrics = _deck_metrics(current, cards)
        # Do not remove archetype-critical energypro (Gholdengo) or neoUpper when it's key
        if old_ace not in ('energypro',):
            cand_aces = [
                k for k in UNIVERSAL_ACE_SPECS
                if k != old_ace and k in cards and _can_add_card(current, cards, k, metrics, allow_ace_add=True)
            ]
            if cand_aces:
                new_ace = rng.choice(cand_aces)
                _apply_swap(current, old_ace, new_ace)
                edits_applied.append(f'ace:{old_ace}->{new_ace}')

    for _ in range(target_edits * 3):
        if len(edits_applied) >= target_edits:
            break
        metrics = _deck_metrics(current, cards)
        op = rng.choices(
            ('jitter', 'supporter', 'trainer_tech', 'energy', 'utility_basic'),
            weights=(0.30, 0.25, 0.25, 0.12, 0.08),
            k=1,
        )[0]

        if op == 'jitter':
            rems = _removable_keys(current, base_list, cards, metrics, orig_basics, orig_energy)
            if not rems:
                continue
            rem = rng.choice(sorted(rems))
            rem_kind = cards[rem]['kind']
            # Prefer shifting count within the same category (or trainer<->trainer) to keep deck balance
            same_pool = [
                k for k in sorted(current)
                if k != rem
                and (cards[k]['kind'] == rem_kind or (rem_kind in ('item', 'tool', 'stadium') and cards[k]['kind'] in ('item', 'tool', 'stadium')))
                and _can_add_card(current, cards, k, metrics)
            ]
            if not same_pool:
                continue
            add = rng.choice(same_pool)
            _apply_swap(current, rem, add)
            edits_applied.append(f'jitter:{rem}->{add}')

        elif op == 'supporter':
            rems = _removable_keys(current, base_list, cards, metrics, orig_basics, orig_energy, kinds={'supporter'})
            if not rems:
                continue
            rem = rng.choice(sorted(rems))
            adds = [k for k in UNIVERSAL_SUPPORTERS if k != rem and _can_add_card(current, cards, k, metrics)]
            if not adds:
                continue
            add = rng.choice(adds)
            _apply_swap(current, rem, add)
            edits_applied.append(f'supporter:{rem}->{add}')

        elif op == 'trainer_tech':
            rems = _removable_keys(current, base_list, cards, metrics, orig_basics, orig_energy, kinds={'item', 'tool', 'stadium'})
            if not rems:
                continue
            rem = rng.choice(sorted(rems))
            pool = list(UNIVERSAL_ITEMS) + list(UNIVERSAL_TOOLS) + list(UNIVERSAL_STADIUMS)
            adds = [k for k in pool if k != rem and _can_add_card(current, cards, k, metrics)]
            if not adds:
                continue
            add = rng.choice(adds)
            _apply_swap(current, rem, add)
            edits_applied.append(f'tech:{rem}->{add}')

        elif op == 'energy':
            rems = _removable_keys(current, base_list, cards, metrics, orig_basics, orig_energy, kinds={'energy'})
            if not rems:
                continue
            rem = rng.choice(sorted(rems))
            # Rebalance among deck's own basic energy colors or compatible universal special energies
            own_basics = [k for k, c in cards.items() if c.get('kind') == 'energy' and c.get('basic') and c.get('energy') in metrics['basic_energy_types']]
            adds = [
                k for k in sorted(set(own_basics) | set(UNIVERSAL_SPECIAL_ENERGIES))
                if k != rem and _can_add_card(current, cards, k, metrics)
            ]
            if not adds:
                continue
            add = rng.choice(adds)
            _apply_swap(current, rem, add)
            edits_applied.append(f'energy:{rem}->{add}')

        elif op == 'utility_basic':
            rems = _removable_keys(current, base_list, cards, metrics, orig_basics, orig_energy, kinds={'pokemon', 'item', 'tool'})
            if not rems:
                continue
            rem = rng.choice(sorted(rems))
            adds = [k for k in UNIVERSAL_UTILITY_BASICS if k != rem and _can_add_card(current, cards, k, metrics)]
            if not adds:
                continue
            add = rng.choice(adds)
            _apply_swap(current, rem, add)
            edits_applied.append(f'basic:{rem}->{add}')

    # Final hard legality guarantee (mirrors dist/decks.js:validateDeck)
    valid, errors = validate_deck_list(current, cards)
    if not valid:
        raise RuntimeError(f'Generated invalid deck variant for {base_id}: {errors}')

    fp = deck_list_fingerprint(current)
    return {
        'id': f'{base_id}__v{variant_index}_{fp[:6]}',
        'name': f'{base_name} (v{variant_index})',
        'baseDeckId': base_id,
        'variantIndex': variant_index,
        'fingerprint': fp,
        'edits': edits_applied,
        'list': dict(sorted(current.items())),
    }


def variant_generator_fingerprint():
    """SHA-256 of deck_variants.py so variant-enabled checkpoints and caches bind generator rules."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def resolve_match_decks(deck_ids, catalog, *, seed=1, episode_index=0, variant_ratio=0.0, max_edits=6):
    """Given `[d0_id, d1_id]`, optionally mutate each seat into a legal 60-card variant.

    Returns `(env_decks, meta)` where `env_decks` is a 2-element list of preset IDs or
    legal variant deck dicts accepted by `PokemonEnv.reset(decks=...)`.
    """
    if variant_ratio <= 0.0:
        return list(deck_ids), {'variantsUsed': [False, False], 'fingerprints': [None, None]}
    if variant_ratio > 1.0:
        raise ValueError(f'variant_ratio must be in [0, 1]; got {variant_ratio}')
    decks_by_id = {d['id']: d for d in catalog.get('decks', [])}
    cards = catalog['cards']
    env_decks = []
    used = []
    fps = []
    for seat, did in enumerate(deck_ids):
        digest = hashlib.sha256(f'variant_gate:{seed}:{episode_index}:{seat}:{did}'.encode()).digest()
        u = int.from_bytes(digest[:4], 'big') / 2**32
        if u < variant_ratio:
            variant = generate_deck_variant(
                decks_by_id[did],
                cards,
                seed=seed,
                variant_index=episode_index * 2 + seat,
                max_edits=max_edits,
            )
            env_decks.append(variant)
            used.append(True)
            fps.append(variant['fingerprint'])
        else:
            env_decks.append(did)
            used.append(False)
            fps.append(deck_list_fingerprint(decks_by_id[did]['list']))
    return env_decks, {'variantsUsed': used, 'fingerprints': fps}
