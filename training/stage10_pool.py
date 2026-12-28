"""Deck eligibility for search, ExIt and ValueNet without changing frozen Stage 7."""
from .rl import stage7


def bind_curriculum(cfg, catalog):
    """Keep every historical ID in Encoder. Validate decks and required cards separately."""
    stage7.bind_plan(cfg, catalog)
    plan = cfg['stage7']
    pool = cfg.get('stage10_pool', {})
    if not isinstance(pool, dict) or set(pool) - {'legal_cards', 'excluded_cards', 'required_cards'}:
        raise ValueError('Invalid stage10_pool settings')
    all_keys = set(catalog['cards'])

    def keys(field, default):
        if field not in pool:
            return default
        values = pool[field]
        if not isinstance(values, list) or any(not isinstance(k, str) for k in values):
            raise ValueError(f'{field} must be a list of card keys')
        unknown = set(values) - all_keys
        if unknown:
            raise ValueError(f'Unknown {field}: {sorted(unknown)}')
        return set(values)

    legal = keys('legal_cards', all_keys) - keys('excluded_cards', set())
    # Stage 7 required every post-stage6 card in a custom deck. Only this coverage
    # constraint changes here. Keep the original curriculum's structural validation.
    checked = dict(cfg, stage7=dict(plan, require_all_new=False))
    curriculum = stage7.Curriculum(checked, catalog)
    used = set()
    for deck_id in curriculum.ids:
        deck = curriculum.custom.get(deck_id) or curriculum.lists.get(deck_id)
        if deck is None:
            raise ValueError(f'Unknown preset deck: {deck_id}')
        cards = set(deck['list'])
        if cards - legal:
            raise ValueError(f'Illegal cards in {deck_id}: {sorted(cards - legal)}')
        used.update(cards)
    missing = keys('required_cards', set()) - used
    if missing:
        raise ValueError(f'Required cards absent from training decks: {sorted(missing)}')
    plan['new_keys'] = sorted(used - stage7.base_cards())
    curriculum.cfg = cfg
    curriculum.missing = []
    return curriculum


def parse_decks(raw):
    if raw is None or raw.strip().lower() == 'all19':
        return None
    ids = [part.strip() for part in raw.split(',')]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError('Expected unique, non-empty deck IDs')
    return ids
