"""11x11 Symmetric Self-Play Matchup Matrix & Behavioral Telemetry Evaluator (v2).

Evaluates a single checkpoint (default: `R3 u127`) playing against itself across all
C(11, 2) = 55 cross-deck pairs x `games_per_pair` (default 100 = 50 A-first + 50 B-first
= 5,500 games total; 1,000 cross-deck games per deck).

Records BOTH:
  1. Symmetric 11x11 decisive win-rate matrix (overall + first/second-player split + 95% CI).
  2. Zero-hardcoding, catalog-driven behavioral & conditional-opportunity telemetry across
     all 11 decks and all 110 directed (deck, opp_deck) pairs:
       - Pokemon fielding rate, bench presence, and conditional play-from-hand rate (chosen/avail)
       - Offensive vs utility attack share by Pokemon + per-opponent main-attacker matrix
       - Total energy allocation by Pokemon & energy color + multi-target conditional attach rate
       - Deck-search target distribution & conditional choice rate (chosen/avail when >=2 choices)
       - Voluntary hand-discard cost distribution & conditional discard rate (discarded/avail)
       - Active ability conditional activation rate (turn used/avail) + triggered on-play abilities
       - Tempo & damage curve: first attack turn, first damage turn, first prize turn, T1-2/T3-4/T5+ damage
       - Cross-opponent Tactical Adaptation JSD (Jensen-Shannon Divergence) with Monte Carlo
         permutation p-value (full-game & early Turn 1-2 setup) to test whether the policy adapts
         its gameplan to the opponent or plays a fixed rigid script.
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter, defaultdict
import concurrent.futures
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import time

import torch

from training.pokemon_env import PokemonEnv
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    PRESET_11_DECKS,
    atomic_write_json,
    load_deck_pool,
    resolve_device,
)
from training.v2.eval_v2 import _advance_tx_root, _build_side_agent

# Isolated 700,000+ seed range (disjoint from Seed A/B 202688/202777 and Seed C 902688/902777)
DEFAULT_MATRIX_BASE_SEED = 702688

SHORT_NAMES: dict[str, str] = {
    'preset-fire': '喷火龙',
    'preset-festival': '祭典乐舞',
    'preset-dragapult': '多龙',
    'preset-froslass': '雪妖女',
    'preset-gholdengo': '赛富豪',
    'preset-joltik': '电电虫',
    'preset-selfdestruct-dragapult': '自爆多龙',
    'preset-n-zoroark': '索罗亚克',
    'preset-gardevoir': '沙奈朵',
    'preset-raging-bolt': '猛雷鼓',
    'preset-eevee-box': '伊布Box',
}

UTILITY_MOVE_EFFECTS = frozenset({
    'joltCharge', 'family', 'friend', 'draw1', 'reviveDuskull',
    'millOne', 'discardDraw6', 'turbo', 'tm',
})


def _short_deck(did: str) -> str:
    return SHORT_NAMES.get(did, did.replace('preset-', ''))


def _build_catalog_helpers(catalog: dict) -> dict:
    cards = catalog.get('cards') or {}
    card_names: dict[str, str] = {}
    card_kinds: dict[str, str] = {}
    offensive_moves: dict[tuple[str, int], bool] = {}
    move_names: dict[tuple[str, int], str] = {}
    triggered_ability_titles: dict[str, str] = {}

    for k, c in cards.items():
        if not isinstance(c, dict):
            continue
        card_names[k] = str(c.get('name') or k)
        card_kinds[k] = str(c.get('kind') or '')
        if c.get('kind') == 'pokemon':
            ab = c.get('ability')
            if isinstance(ab, dict) and ab.get('name'):
                ab_name = str(ab['name']).strip()
                if ab_name:
                    # Map ability title prefix -> canonical pokemon key (group variants by Chinese name later if needed)
                    triggered_ability_titles.setdefault(ab_name, k)
            for idx, atk in enumerate(c.get('attacks') or []):
                if not isinstance(atk, dict):
                    continue
                m_name = str(atk.get('name') or f'atk{idx}')
                dmg = int(atk.get('damage') or 0)
                dmg_txt = str(atk.get('damageText') or '')
                eff = str(atk.get('effect') or '')
                is_off = (
                    dmg >= 30
                    or ('+' in dmg_txt)
                    or ('×' in dmg_txt)
                    or ('x' in dmg_txt.lower())
                    or (eff in ('phantom', 'copy', 'nightJoker', 'fullMoon', 'hexHurl', 'devo'))
                ) and (eff not in UTILITY_MOVE_EFFECTS)
                offensive_moves[(k, idx)] = bool(is_off)
                move_names[(k, idx)] = m_name

    return {
        'cards': cards,
        'card_names': card_names,
        'card_kinds': card_kinds,
        'offensive_moves': offensive_moves,
        'move_names': move_names,
        'triggered_ability_titles': triggered_ability_titles,
    }


def build_matchup_schedule(
    deck_ids: list[str],
    *,
    games_per_pair: int = 100,
    base_seed: int = DEFAULT_MATRIX_BASE_SEED,
) -> tuple[list[tuple[str, str]], list[dict]]:
    if games_per_pair < 2 or (games_per_pair % 2) != 0:
        raise ValueError(f'--games-per-pair must be an even integer >= 2, got {games_per_pair}')
    half = games_per_pair // 2
    pairs: list[tuple[str, str]] = []
    for i in range(len(deck_ids)):
        for j in range(i + 1, len(deck_ids)):
            pairs.append((deck_ids[i], deck_ids[j]))

    games: list[dict] = []
    for m_idx, (dA, dB) in enumerate(pairs):
        for p_idx in range(half):
            s_base = int((base_seed + m_idx * 10007 + p_idx * 193) & 0x7fffffff)
            games.append({
                'gid': f'M{m_idx:02d}_p{p_idx:03d}_Afirst',
                'pair_idx': m_idx,
                'deck0': dA,
                'deck1': dB,
                'game_seed': int((s_base + 0) & 0x7fffffff),
            })
            games.append({
                'gid': f'M{m_idx:02d}_p{p_idx:03d}_Bfirst',
                'pair_idx': m_idx,
                'deck0': dB,
                'deck1': dA,
                'game_seed': int((s_base + 53) & 0x7fffffff),
            })
    return pairs, games


def _own_turn_number(global_turn: int, seat: int, first_seat: int) -> int:
    if global_turn <= 0:
        return 1
    offset = 0 if seat == first_seat else 1
    return max(1, (int(global_turn) - offset + 1) // 2)


def _classify_card_choice(choice: dict, ctx: dict | None) -> str | None:
    """Classify a non-hidden card-option choice into 'discard_cost', 'recovery', 'hand_choice', or 'deck_search'."""
    if choice.get('view'):
        return None
    title = str(choice.get('title') or '')
    res = choice.get('resource') or {}
    direction = int(res.get('direction') or 0) if isinstance(res, dict) else 0
    ctx_type = str((ctx or {}).get('action', {}).get('type') or '') if isinstance(ctx, dict) else ''
    ctx_key = str((ctx or {}).get('cardKey') or '') if isinstance(ctx, dict) else ''

    # Attack energy-discard sub-choices (e.g., Gholdengo Make It Rain) are attack execution, not setup search/cost
    if ctx_type == 'attack' and '牌库' not in title:
        return None

    # 1. Voluntary hand discard cost (Ultra Ball, Earthen Vessel, Secret Box, Zoroark Trade, etc.)
    if direction == -1 or (
        any(tok in title for tok in ('丢弃', '弃置', '舍弃'))
        and '弃牌区' not in title
        and '牌库' not in title
    ):
        return 'discard_cost'

    # 2. Discard-pile recovery (Night Stretcher, Super Rod, Lana's Aid, Pal Pad, Energy Retrieval)
    if '弃牌区' in title or ctx_key in ('stretcher', 'rod', 'lana', 'energyRetrieval', 'palPad', 'superretrieval'):
        return 'recovery'

    # 3. Hand-only selection / top-of-deck reorder / prize selection
    if any(tok in title for tok in ('手牌', '手中', '放回牌库', '排列', '奖赏', '查看')):
        return 'hand_choice'
    if any(tok in title for tok in ('牌库上方', '牌库顶')) and not any(tok in title for tok in ('选择', '加入', '附着')):
        return None

    # 4. Deck search (Nest/Ultra/Poffin/Arven/Crispin/Vessel/Tandem Unit/Jolting Charge/Jewel Seeker/Quick Search/etc.)
    return 'deck_search'


def _empty_side_telemetry() -> dict:
    return {
        'fielded_keys': set(),
        'bench_keys': set(),
        'max_bench': 0,
        'mon_latest_key': {},          # mon_id -> latest cardKey in stack
        'seen_mon_energy': set(),      # (mon_id, energy_card_id)
        'energy_events': [],           # (mon_id, energy_key, own_turn)
        'first_attack_turn': None,
        'first_dmg_turn': None,
        'first_prize_turn': None,
        'dmg_by_phase': [0, 0, 0],     # [T1-2, T3-4, T5+]
        'all_attacks': Counter(),      # mon_key -> count
        'off_attacks': Counter(),      # mon_key -> count
        'util_attacks': Counter(),     # mon_key -> count
        'ability_uses': Counter(),     # mon_key -> completed active ability count
        'trig_ab_avail': Counter(),    # mon_key -> on-play/evolve ability prompt count
        'trig_ab_used': Counter(),     # mon_key -> on-play/evolve ability selected count
        'attach_avail': Counter(),     # mon_key -> multi-target attach prompt appearances
        'attach_chosen': Counter(),    # mon_key -> multi-target attach chosen count
        'early_attach_chosen': Counter(),
        'search_pulled': Counter(),    # card_key -> total pulled from deck (incl. 1-option)
        'search_avail': Counter(),     # card_key -> deck-search prompt appearances (>=2 distinct keys)
        'search_chosen': Counter(),    # card_key -> deck-search chosen when >=2 distinct keys
        'early_search_chosen': Counter(),
        'discard_avail': Counter(),    # card_key -> hand-discard prompt appearances (>=2 distinct keys)
        'discard_chosen': Counter(),   # card_key -> hand-discard chosen when >=2 distinct keys
        # Turn-deduplicated opportunity trackers: (own_turn) -> sets
        'turn_play_avail': defaultdict(set),
        'turn_play_used': defaultdict(set),
        'turn_ab_avail': defaultdict(set),
        'turn_ab_used': defaultdict(set),
        'turn_atk_avail': set(),
        'turn_atk_used': set(),
    }


def _observe_public_board(state: dict, seat: int, st: dict, first_seat: int) -> None:
    phase = state.get('phase')
    players = state.get('players') or []
    if not (0 <= seat < len(players)):
        return
    p = players[seat] or {}
    g_turn = int(state.get('turn') or 0)
    own_t = _own_turn_number(g_turn, seat, first_seat)

    if phase in ('play', 'finished'):
        prizes = p.get('prizes')
        if isinstance(prizes, list) and len(prizes) < 6 and st['first_prize_turn'] is None and g_turn > 0:
            st['first_prize_turn'] = own_t

    active = p.get('active') if isinstance(p.get('active'), dict) else None
    bench = [m for m in (p.get('bench') or []) if isinstance(m, dict)]
    if phase == 'play' and len(bench) > st['max_bench']:
        st['max_bench'] = len(bench)

    for is_bench, m in ([(False, active)] if active else []) + [(True, b) for b in bench]:
        mid = str(m.get('id') or '')
        stack = [c for c in (m.get('stack') or []) if isinstance(c, dict) and not c.get('hidden') and c.get('key')]
        if not stack:
            continue
        top_k = str(stack[-1]['key'])
        if mid:
            st['mon_latest_key'][mid] = top_k
        if phase in ('play', 'finished'):
            for c in stack:
                st['fielded_keys'].add(str(c['key']))
            if is_bench:
                st['bench_keys'].add(top_k)
            for e in (m.get('energies') or []):
                if isinstance(e, dict) and not e.get('hidden') and e.get('id') and e.get('key') and mid:
                    pair = (mid, str(e['id']))
                    if pair not in st['seen_mon_energy']:
                        st['seen_mon_energy'].add(pair)
                        st['energy_events'].append((mid, str(e['key']), own_t))


def _total_opp_damage_counters(state: dict, opp_seat: int) -> int:
    players = state.get('players') or []
    if not (0 <= opp_seat < len(players)):
        return 0
    p = players[opp_seat] or {}
    mons = ([p.get('active')] if isinstance(p.get('active'), dict) else []) + [
        b for b in (p.get('bench') or []) if isinstance(b, dict)
    ]
    return sum(int(m.get('damage') or 0) for m in mons)


# Persistent worker globals
_W_ENV: PokemonEnv | None = None
_W_AGENT = None
_W_DECK_SPECS: dict | None = None
_W_CAT_HELPERS: dict | None = None


def _init_matrix_worker(policy_path: str, version: str, deck_specs: dict, dev_str: str, max_steps: int, max_turns: int):
    global _W_ENV, _W_AGENT, _W_DECK_SPECS, _W_CAT_HELPERS
    torch.set_num_threads(1)
    dev = resolve_device(dev_str)
    _W_ENV = PokemonEnv(max_steps=max_steps, max_turns=max_turns)
    atexit.register(_W_ENV.close)
    catalog = _W_ENV.catalog()
    _W_CAT_HELPERS = _build_catalog_helpers(catalog)
    _W_DECK_SPECS = deck_specs
    _W_AGENT = _build_side_agent(
        policy_path=Path(policy_path),
        value_path=None,
        version=version,
        catalog=catalog,
        device=dev,
        use_search=False,
        search_cfg=None,
        search_env=None,
    )


def _finalize_side_telemetry(st: dict) -> dict:
    energy_by_mon: Counter = Counter()
    early_energy_by_mon: Counter = Counter()
    energy_color_by_mon: dict[str, Counter] = defaultdict(Counter)
    for mid, e_key, own_t in st['energy_events']:
        mk = st['mon_latest_key'].get(mid, 'unknown')
        energy_by_mon[mk] += 1
        energy_color_by_mon[mk][e_key] += 1
        if own_t <= 2:
            early_energy_by_mon[mk] += 1

    play_turn_avail: Counter = Counter()
    play_turn_used: Counter = Counter()
    for t_idx, keys in st['turn_play_avail'].items():
        used = st['turn_play_used'].get(t_idx, set())
        for k in keys:
            play_turn_avail[k] += 1
            if k in used:
                play_turn_used[k] += 1

    ab_turn_avail: Counter = Counter()
    ab_turn_used: Counter = Counter()
    for t_idx, keys in st['turn_ab_avail'].items():
        used = st['turn_ab_used'].get(t_idx, set())
        for k in keys:
            ab_turn_avail[k] += 1
            if k in used:
                ab_turn_used[k] += 1

    return {
        'fielded_keys': sorted(st['fielded_keys']),
        'bench_keys': sorted(st['bench_keys']),
        'max_bench': int(st['max_bench']),
        'first_attack_turn': st['first_attack_turn'],
        'first_dmg_turn': st['first_dmg_turn'],
        'first_prize_turn': st['first_prize_turn'],
        'dmg_by_phase': list(st['dmg_by_phase']),
        'atk_turns_avail': len(st['turn_atk_avail']),
        'atk_turns_used': len(st['turn_atk_used']),
        'all_attacks': dict(st['all_attacks']),
        'off_attacks': dict(st['off_attacks']),
        'util_attacks': dict(st['util_attacks']),
        'ability_uses': dict(st['ability_uses']),
        'ab_turn_avail': dict(ab_turn_avail),
        'ab_turn_used': dict(ab_turn_used),
        'trig_ab_avail': dict(st['trig_ab_avail']),
        'trig_ab_used': dict(st['trig_ab_used']),
        'play_turn_avail': dict(play_turn_avail),
        'play_turn_used': dict(play_turn_used),
        'energy_by_mon': dict(energy_by_mon),
        'early_energy_by_mon': dict(early_energy_by_mon),
        'energy_color_by_mon': {k: dict(v) for k, v in energy_color_by_mon.items()},
        'attach_avail': dict(st['attach_avail']),
        'attach_chosen': dict(st['attach_chosen']),
        'early_attach_chosen': dict(st['early_attach_chosen']),
        'search_pulled': dict(st['search_pulled']),
        'search_avail': dict(st['search_avail']),
        'search_chosen': dict(st['search_chosen']),
        'early_search_chosen': dict(st['early_search_chosen']),
        'discard_avail': dict(st['discard_avail']),
        'discard_chosen': dict(st['discard_chosen']),
    }


def _play_one_telemetry_game(g_spec: dict) -> dict:
    assert _W_ENV is not None and _W_AGENT is not None and _W_DECK_SPECS is not None and _W_CAT_HELPERS is not None
    env = _W_ENV
    ag = _W_AGENT
    ch = _W_CAT_HELPERS
    card_kinds = ch['card_kinds']
    off_moves = ch['offensive_moves']
    trig_titles = ch['triggered_ability_titles']

    d0_id, d1_id = g_spec['deck0'], g_spec['deck1']
    game_seed = int(g_spec['game_seed'])
    pkt = env.reset(seed=game_seed, decks=[_W_DECK_SPECS[d0_id], _W_DECK_SPECS[d1_id]], first=0)
    first_seat = 0
    dl0 = pkt['observation']['state']['players'][0].get('deckList')
    dl1 = pkt['observation']['state']['players'][1].get('deckList')
    sessions = [ag.new_session(0, dl0), ag.new_session(1, dl1)]
    tx_roots = [None, None]
    telem = [_empty_side_telemetry(), _empty_side_telemetry()]

    pending_tx: dict | None = None
    last_handled_res_id: str | None = None
    seen_trig_tx_ids: set[tuple[str, str]] = set()
    step_n = 0

    def _check_action_result(cur_pkt: dict):
        nonlocal pending_tx, last_handled_res_id
        st_obs = (cur_pkt.get('observation') or {}).get('state') or {}
        for s_i in (0, 1):
            _observe_public_board(st_obs, s_i, telem[s_i], first_seat)
        info = cur_pkt.get('info') or {}
        lar = info.get('lastActionResult')
        if not isinstance(lar, dict) or not lar.get('id') or lar['id'] == last_handled_res_id:
            return
        last_handled_res_id = str(lar['id'])
        if pending_tx is None or pending_tx.get('tx_id') != last_handled_res_id:
            return
        if lar.get('status') == 'completed':
            p_seat = int(pending_tx['seat'])
            p_turn = int(pending_tx['own_turn'])
            p_type = str(pending_tx['type'])
            p_key = str(pending_tx.get('card_key') or '')
            st_s = telem[p_seat]
            if p_type == 'play' and p_key and card_kinds.get(p_key) == 'pokemon':
                st_s['turn_play_used'][p_turn].add(p_key)
            elif p_type == 'ability' and p_key:
                st_s['ability_uses'][p_key] += 1
                st_s['turn_ab_used'][p_turn].add(p_key)
            elif p_type == 'attack' and p_key:
                st_s['all_attacks'][p_key] += 1
                st_s['turn_atk_used'].add(p_turn)
                if st_s['first_attack_turn'] is None:
                    st_s['first_attack_turn'] = p_turn
                atk_idx = int(pending_tx.get('atk_index') or 0)
                att_res = lar.get('attack') or {}
                hp_loss = int(att_res.get('hpLoss') or 0)
                # Include phantom/bench counter damage placed during the attack
                after_opp_counters = _total_opp_damage_counters(st_obs, 1 - p_seat)
                counter_add = max(0, after_opp_counters - int(pending_tx.get('opp_counters_before') or 0) - hp_loss)
                # Note: hp_loss already changed damage counters on active/sniped targets; avoid double counting!
                # Specifically, MeasuredGame.damage increases m.damage by hp_loss (unless KO removed m from board).
                # For Dragapult Phantom Dive (`phantom`), active takes hp_loss and bench takes up to 60 counters.
                extra_phantom = 60 if (p_key == 'dragapult' and atk_idx == 1) else 0
                tot_dmg = hp_loss + (min(60, max(0, counter_add)) if extra_phantom else 0)
                is_off = bool(off_moves.get((p_key, atk_idx), hp_loss > 0))
                if is_off or tot_dmg > 0:
                    st_s['off_attacks'][p_key] += 1
                else:
                    st_s['util_attacks'][p_key] += 1
                if tot_dmg > 0:
                    if st_s['first_dmg_turn'] is None:
                        st_s['first_dmg_turn'] = p_turn
                    ph_i = 0 if p_turn <= 2 else (1 if p_turn <= 4 else 2)
                    st_s['dmg_by_phase'][ph_i] += tot_dmg
        pending_tx = None

    def _record_pre_step_decision(cur_pkt: dict, seat: int, sel: dict | None, is_forced: bool):
        nonlocal pending_tx
        if sel is None:
            return
        st_obs = (cur_pkt.get('observation') or {}).get('state') or {}
        phase = st_obs.get('phase')
        if phase != 'play':
            return
        g_turn = int(st_obs.get('turn') or 1)
        own_t = _own_turn_number(g_turn, seat, first_seat)
        dec = cur_pkt.get('decision') or {}
        d_kind = dec.get('kind')
        st_s = telem[seat]

        if d_kind == 'action':
            cands = dec.get('candidates') or []
            for c in cands:
                act = c.get('action') or {}
                feat = c.get('features') or {}
                at = act.get('type')
                ck = str(feat.get('cardKey') or '')
                if at == 'play' and ck and card_kinds.get(ck) == 'pokemon':
                    st_s['turn_play_avail'][own_t].add(ck)
                elif at == 'ability' and ck:
                    st_s['turn_ab_avail'][own_t].add(ck)
                elif at == 'attack':
                    st_s['turn_atk_avail'].add(own_t)

            chosen_c = next((c for c in cands if c.get('id') == sel.get('actionId')), None)
            if chosen_c is not None:
                act = chosen_c.get('action') or {}
                feat = chosen_c.get('features') or {}
                pending_tx = {
                    'tx_id': str(dec.get('id') or ''),
                    'seat': seat,
                    'own_turn': own_t,
                    'type': str(act.get('type') or ''),
                    'card_key': str(feat.get('cardKey') or ''),
                    'atk_index': act.get('index', 0),
                    'opp_counters_before': _total_opp_damage_counters(st_obs, 1 - seat),
                }

        elif d_kind == 'choice':
            choice = dec.get('choice') or {}
            if choice.get('view'):
                return
            title = str(choice.get('title') or '')
            opts = choice.get('options') or []
            op = str(sel.get('operation') or 'select')
            sel_ids = set(sel.get('ids') or []) if op == 'select' else set()
            info = cur_pkt.get('info') or {}
            ctx = info.get('actionContext') if isinstance(info.get('actionContext'), dict) else None
            eng_tx_id = str(info.get('engineActionId') or dec.get('id') or '')

            # Check triggered on-play / on-evolve ability prompt (once per engine transaction)
            for ab_title, ab_mon_key in trig_titles.items():
                if title.startswith(ab_title):
                    sig = (eng_tx_id, ab_mon_key)
                    if sig not in seen_trig_tx_ids:
                        seen_trig_tx_ids.add(sig)
                        if not is_forced:
                            st_s['trig_ab_avail'][ab_mon_key] += 1
                            if op == 'select' and len(sel_ids) > 0:
                                st_s['trig_ab_used'][ab_mon_key] += 1
                    break

            # A. Board Pokemon target selection (e.g., energy attachment/transfer target)
            if opts and any(isinstance(o, dict) and isinstance(o.get('mon'), dict) for o in opts):
                ctx_key = str((ctx or {}).get('cardKey') or '')
                ctx_type = str((ctx or {}).get('action', {}).get('type') or '') if ctx else ''
                is_attach = (
                    '附着' in title
                    or '转附' in title
                    or (ctx_type == 'play' and card_kinds.get(ctx_key) == 'energy')
                )
                if is_attach:
                    avail_mons: set[str] = set()
                    chosen_mons: set[str] = set()
                    for o in opts:
                        mon = o.get('mon') if isinstance(o, dict) else None
                        stack = (mon or {}).get('stack') or []
                        if stack and isinstance(stack[-1], dict) and stack[-1].get('key'):
                            mk = str(stack[-1]['key'])
                            avail_mons.add(mk)
                            if o.get('id') in sel_ids:
                                chosen_mons.add(mk)
                    if len(avail_mons) >= 2 and not is_forced:
                        for mk in avail_mons:
                            st_s['attach_avail'][mk] += 1
                        for mk in chosen_mons:
                            st_s['attach_chosen'][mk] += 1
                            if own_t <= 2:
                                st_s['early_attach_chosen'][mk] += 1
                return

            # B. Non-hidden card options (deck search vs voluntary hand-discard cost)
            card_opts = [
                o for o in opts
                if isinstance(o, dict) and isinstance(o.get('card'), dict) and not o['card'].get('hidden') and o['card'].get('key')
            ]
            if not card_opts:
                return
            c_cat = _classify_card_choice(choice, ctx)
            if c_cat not in ('deck_search', 'discard_cost'):
                return

            distinct_cks = {str(o['card']['key']) for o in card_opts}
            chosen_cks = [str(o['card']['key']) for o in card_opts if o.get('id') in sel_ids]

            if c_cat == 'deck_search':
                for ck in chosen_cks:
                    st_s['search_pulled'][ck] += 1
                if len(distinct_cks) >= 2 and not is_forced:
                    for ck in distinct_cks:
                        st_s['search_avail'][ck] += 1
                    for ck in set(chosen_cks):
                        st_s['search_chosen'][ck] += 1
                        if own_t <= 2:
                            st_s['early_search_chosen'][ck] += 1
            elif c_cat == 'discard_cost':
                if len(distinct_cks) >= 2 and not is_forced:
                    for ck in distinct_cks:
                        st_s['discard_avail'][ck] += 1
                    for ck in set(chosen_cks):
                        st_s['discard_chosen'][ck] += 1

    # Initial board check
    st0 = (pkt.get('observation') or {}).get('state') or {}
    for s_i in (0, 1):
        _observe_public_board(st0, s_i, telem[s_i], first_seat)

    while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
        seat = int(pkt['player'])
        sess = sessions[seat]
        forced = sess.forced_request(pkt)
        if forced is not None:
            _record_pre_step_decision(pkt, seat, forced, is_forced=True)
            prev_p = pkt
            pkt = env.step(forced)
            for s in sessions:
                s.result(pkt)
            tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, forced, pkt, seat)
            _check_action_result(pkt)
            continue

        enc, fb = sess.prepare(pkt)
        if fb['stop']:
            pkt = env.truncate('policy_loop')
            break
        step_n += 1
        act_i, val_f, _, _ = ag.select_action(
            pkt=pkt, enc=enc, sess=sess, tracker_id=None,
            tx_root=tx_roots[seat], planned_next_sig=None, planned_choice_sigs=None,
            seed=int((game_seed + step_n * 131 + seat * 17) & 0xffffffff),
        )
        ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
        if sel is None:
            pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
        else:
            _record_pre_step_decision(pkt, seat, sel, is_forced=False)
            prev_p = pkt
            after = env.step(sel)
            pkt, _ = sess.finish_step(prev_p, ctrl, tok, sel, after, tr)
            sessions[1 - seat].result(pkt)
            tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, sel, pkt, seat)
            _check_action_result(pkt)

    # Final view board observation for both seats
    for s_i in (0, 1):
        try:
            fv = env.final_view(s_i)
            _observe_public_board((fv.get('observation') or {}).get('state') or {}, s_i, telem[s_i], first_seat)
        except Exception:
            pass

    final_state = (pkt.get('observation') or {}).get('state') or {}
    final_turn = int(final_state.get('turn') or 0)
    term = bool(pkt.get('terminated'))
    rewards = pkt.get('rewards') or [0.0, 0.0]
    info = pkt.get('info') or {}
    loop_trunc = (not term) and ((info.get('reason') or info.get('truncationReason')) == 'policy_loop')

    return {
        'gid': g_spec['gid'],
        'deck0': d0_id,
        'deck1': d1_id,
        'game_seed': game_seed,
        'terminated': term,
        'loop': bool(loop_trunc),
        'final_ply': final_turn,
        'r0': float(rewards[0]) if term else 0.0,
        'r1': float(rewards[1]) if term else 0.0,
        't0': _finalize_side_telemetry(telem[0]),
        't1': _finalize_side_telemetry(telem[1]),
    }


def _run_chunk_task(args: tuple[int, list[dict]]) -> tuple[int, float, list[dict]]:
    chunk_idx, chunk_games = args
    t0 = time.perf_counter()
    res = [_play_one_telemetry_game(g) for g in chunk_games]
    return chunk_idx, time.perf_counter() - t0, res


def _js_divergence_across_opponents(by_opp_counts: dict[str, Counter]) -> tuple[float, float]:
    """Compute weighted multi-distribution Jensen-Shannon Divergence (in bits, [0, log2(M)]) and max TV."""
    valid_opps = {o: c for o, c in by_opp_counts.items() if sum(c.values()) > 0}
    if len(valid_opps) < 2:
        return 0.0, 0.0
    keys = sorted({k for c in valid_opps.values() for k in c})
    if len(keys) <= 1:
        return 0.0, 0.0
    totals = {o: float(sum(c.values())) for o, c in valid_opps.items()}
    grand = sum(totals.values())
    if grand <= 0:
        return 0.0, 0.0

    probs = {o: {k: valid_opps[o].get(k, 0) / totals[o] for k in keys} for o in valid_opps}
    mean_p = {k: sum((totals[o] / grand) * probs[o][k] for o in valid_opps) for k in keys}

    jsd = 0.0
    max_tv = 0.0
    for o in valid_opps:
        w = totals[o] / grand
        kl = 0.0
        tv = 0.0
        for k in keys:
            p = probs[o][k]
            m = mean_p[k]
            if p > 1e-12 and m > 1e-12:
                kl += p * math.log2(p / m)
            tv += 0.5 * abs(p - m)
        jsd += w * kl
        if tv > max_tv:
            max_tv = tv
    return jsd, max_tv


def _permutation_jsd_test(
    per_game_items: list[tuple[str, dict[str, int]]],
    *,
    n_perm: int = 500,
    seed: int = 20270102,
) -> tuple[float, float, float, float]:
    """Test H0: per-game behavior counts are exchangeable across opponent decks.

    Returns `(obs_jsd, null_mean_jsd, max_tv_from_mean, p_value)`.
    """
    non_empty = [(opp, cnt) for opp, cnt in per_game_items if cnt]
    if len(non_empty) < 20:
        return 0.0, 0.0, 0.0, 1.0
    by_opp: dict[str, Counter] = defaultdict(Counter)
    for opp, cnt in per_game_items:
        if cnt:
            by_opp[opp].update(cnt)
    obs_jsd, max_tv = _js_divergence_across_opponents(by_opp)
    if obs_jsd <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0

    opps = [opp for opp, _ in per_game_items]
    cnts = [cnt for _, cnt in per_game_items]
    rng = random.Random(seed)
    ge = 0
    null_sum = 0.0
    shuf_opps = list(opps)
    for _ in range(n_perm):
        rng.shuffle(shuf_opps)
        perm_by_opp: dict[str, Counter] = defaultdict(Counter)
        for o, c in zip(shuf_opps, cnts):
            if c:
                perm_by_opp[o].update(c)
        p_jsd, _ = _js_divergence_across_opponents(perm_by_opp)
        null_sum += p_jsd
        if p_jsd >= obs_jsd - 1e-12:
            ge += 1
    return obs_jsd, null_sum / n_perm, max_tv, (ge + 1.0) / (n_perm + 1.0)


def _wilson_ci95(wins: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959964
    p = wins / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return (max(0.0, cen - half), min(1.0, cen + half))


def _new_cell_agg() -> dict:
    return {
        'games': 0,
        'terminated': 0,
        'wins': 0.0,
        'first_term': 0,
        'first_wins': 0.0,
        'second_term': 0,
        'second_wins': 0.0,
        'truncated': 0,
        'loops': 0,
        'ply_sum': 0,
        'max_bench_sum': 0,
        'first_atk_turns': [],
        'first_dmg_turns': [],
        'first_prize_turns': [],
        'dmg_by_phase': [0, 0, 0],
        'atk_turns_avail': 0,
        'atk_turns_used': 0,
        'fielded_games': Counter(),
        'bench_games': Counter(),
        'play_turn_avail': Counter(),
        'play_turn_used': Counter(),
        'all_attacks': Counter(),
        'off_attacks': Counter(),
        'util_attacks': Counter(),
        'ability_uses': Counter(),
        'ab_turn_avail': Counter(),
        'ab_turn_used': Counter(),
        'trig_ab_avail': Counter(),
        'trig_ab_used': Counter(),
        'energy_by_mon': Counter(),
        'early_energy_by_mon': Counter(),
        'energy_color_by_mon': defaultdict(Counter),
        'attach_avail': Counter(),
        'attach_chosen': Counter(),
        'early_attach_chosen': Counter(),
        'search_pulled': Counter(),
        'search_avail': Counter(),
        'search_chosen': Counter(),
        'early_search_chosen': Counter(),
        'discard_avail': Counter(),
        'discard_chosen': Counter(),
    }


def _accumulate_side(agg: dict, *, went_first: bool, terminated: bool, loop: bool, rew: float, ply: int, t: dict):
    agg['games'] += 1
    if not terminated:
        agg['truncated'] += 1
        if loop:
            agg['loops'] += 1
    else:
        agg['terminated'] += 1
        w = 1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)
        agg['wins'] += w
        agg['ply_sum'] += int(ply)
        if went_first:
            agg['first_term'] += 1
            agg['first_wins'] += w
        else:
            agg['second_term'] += 1
            agg['second_wins'] += w

    agg['max_bench_sum'] += int(t['max_bench'])
    if t['first_attack_turn'] is not None:
        agg['first_atk_turns'].append(int(t['first_attack_turn']))
    if t['first_dmg_turn'] is not None:
        agg['first_dmg_turns'].append(int(t['first_dmg_turn']))
    if t['first_prize_turn'] is not None:
        agg['first_prize_turns'].append(int(t['first_prize_turn']))
    for i in range(3):
        agg['dmg_by_phase'][i] += int(t['dmg_by_phase'][i])
    agg['atk_turns_avail'] += int(t['atk_turns_avail'])
    agg['atk_turns_used'] += int(t['atk_turns_used'])

    for k in t['fielded_keys']:
        agg['fielded_games'][k] += 1
    for k in t['bench_keys']:
        agg['bench_games'][k] += 1
    for cname in (
        'play_turn_avail', 'play_turn_used', 'all_attacks', 'off_attacks', 'util_attacks',
        'ability_uses', 'ab_turn_avail', 'ab_turn_used', 'trig_ab_avail', 'trig_ab_used',
        'energy_by_mon', 'early_energy_by_mon', 'attach_avail', 'attach_chosen', 'early_attach_chosen',
        'search_pulled', 'search_avail', 'search_chosen', 'early_search_chosen',
        'discard_avail', 'discard_chosen',
    ):
        agg[cname].update(t[cname])
    for mk, ec in t['energy_color_by_mon'].items():
        agg['energy_color_by_mon'][mk].update(ec)


def _serialize_agg(agg: dict) -> dict:
    n = agg['games']
    t = agg['terminated']
    ft = agg['first_term']
    st = agg['second_term']
    wr = (agg['wins'] / t) if t > 0 else None
    ci = _wilson_ci95(agg['wins'], t) if t > 0 else (0.0, 0.0)
    f_wr = (agg['first_wins'] / ft) if ft > 0 else None
    s_wr = (agg['second_wins'] / st) if st > 0 else None
    mean_or_none = lambda arr: round(sum(arr) / len(arr), 3) if arr else None
    return {
        'games': n,
        'terminated': t,
        'wins': agg['wins'],
        'winRate': round(wr, 4) if wr is not None else None,
        'ci95': [round(ci[0], 4), round(ci[1], 4)],
        'firstWinRate': round(f_wr, 4) if f_wr is not None else None,
        'firstTerm': ft,
        'secondWinRate': round(s_wr, 4) if s_wr is not None else None,
        'secondTerm': st,
        'truncated': agg['truncated'],
        'loops': agg['loops'],
        'avgFinalPly': round(agg['ply_sum'] / max(1, t), 2),
        'avgPeakBench': round(agg['max_bench_sum'] / max(1, n), 2),
        'avgFirstAttackOwnTurn': mean_or_none(agg['first_atk_turns']),
        'avgFirstDamageOwnTurn': mean_or_none(agg['first_dmg_turns']),
        'avgFirstPrizeOwnTurn': mean_or_none(agg['first_prize_turns']),
        'avgDamageByPhase': [round(x / max(1, n), 1) for x in agg['dmg_by_phase']],
        'attackTurnUseRate': round(agg['atk_turns_used'] / max(1, agg['atk_turns_avail']), 4),
        'fieldedGames': dict(agg['fielded_games']),
        'benchGames': dict(agg['bench_games']),
        'playTurnAvail': dict(agg['play_turn_avail']),
        'playTurnUsed': dict(agg['play_turn_used']),
        'allAttacks': dict(agg['all_attacks']),
        'offAttacks': dict(agg['off_attacks']),
        'utilAttacks': dict(agg['util_attacks']),
        'abilityUses': dict(agg['ability_uses']),
        'abTurnAvail': dict(agg['ab_turn_avail']),
        'abTurnUsed': dict(agg['ab_turn_used']),
        'trigAbAvail': dict(agg['trig_ab_avail']),
        'trigAbUsed': dict(agg['trig_ab_used']),
        'energyByMon': dict(agg['energy_by_mon']),
        'earlyEnergyByMon': dict(agg['early_energy_by_mon']),
        'energyColorByMon': {k: dict(v) for k, v in agg['energy_color_by_mon'].items()},
        'attachAvail': dict(agg['attach_avail']),
        'attachChosen': dict(agg['attach_chosen']),
        'earlyAttachChosen': dict(agg['early_attach_chosen']),
        'searchPulled': dict(agg['search_pulled']),
        'searchAvail': dict(agg['search_avail']),
        'searchChosen': dict(agg['search_chosen']),
        'earlySearchChosen': dict(agg['early_search_chosen']),
        'discardAvail': dict(agg['discard_avail']),
        'discardChosen': dict(agg['discard_chosen']),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='11x11 Symmetric Matchup Matrix & Behavioral Telemetry Evaluator')
    ap.add_argument('--policy', required=True, help='Policy checkpoint path (e.g., backup_u127_56pct.pt)')
    ap.add_argument('--version', choices=('v2', 'v1'), default='v2')
    ap.add_argument('--decks', default='all11')
    ap.add_argument('--games-per-pair', type=int, default=100, help='Even integer >= 2 (default 100 = 50 A-first + 50 B-first)')
    ap.add_argument('--chunk-size', type=int, default=50, help='Games per dynamic worker task')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--seed', type=int, default=DEFAULT_MATRIX_BASE_SEED)
    ap.add_argument('--detail-decks', default='all',
                    help='Comma-separated decks (or "all") for full cross-opponent attacker/energy/search breakdown printouts')
    ap.add_argument('--out', required=True, help='Output JSON report path')
    args = ap.parse_args()

    deck_ids, deck_specs = load_deck_pool(args.decks, custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    if len(deck_ids) < 2:
        raise ValueError('Need at least 2 decks for cross-deck matrix')

    # Read catalog once in main process for deckLists & card Chinese names
    with PokemonEnv(max_steps=args.max_steps, max_turns=args.max_turns) as env0:
        cat = env0.catalog()
    ch = _build_catalog_helpers(cat)
    cname = ch['card_names']
    ckind = ch['card_kinds']
    cat_decks = {d['id']: d for d in (cat.get('decks') or []) if isinstance(d, dict) and d.get('id')}

    pairs, games = build_matchup_schedule(deck_ids, games_per_pair=args.games_per_pair, base_seed=args.seed)
    total_games = len(games)
    csize = max(1, int(args.chunk_size))
    chunks = [(idx, games[i:i + csize]) for idx, i in enumerate(range(0, total_games, csize))]
    n_workers = max(1, min(int(args.workers), len(chunks)))

    print(
        f'=== 11x11 对称自博弈克制矩阵 + 全量行为诊断评测 ===\n'
        f'  参评模型: {args.policy} (version={args.version})\n'
        f'  卡组数={len(deck_ids)} | 跨卡组组合={len(pairs)}组 x {args.games_per_pair}局 (严格50:50先后手) = {total_games}局 '
        f'(每套牌 {((len(deck_ids)-1)*args.games_per_pair)} 局外战)\n'
        f'  并行配置: workers={n_workers} | 动态分片={len(chunks)}x{csize}局 | device={args.device} | base_seed={args.seed}',
        flush=True,
    )

    t_start = time.perf_counter()
    all_results: list[dict] = []
    ctx = mp.get_context('spawn')
    done_games = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_matrix_worker,
        initargs=(args.policy, args.version, deck_specs, args.device, args.max_steps, args.max_turns),
    ) as ex:
        futs = [ex.submit(_run_chunk_task, ch_item) for ch_item in chunks]
        for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            ch_id, dt_s, ch_res = fut.result()
            all_results.extend(ch_res)
            done_games += len(ch_res)
            elapsed = time.perf_counter() - t_start
            rate = done_games / max(1e-6, elapsed)
            rem_s = (total_games - done_games) / max(1e-6, rate)
            if idx_done == 1 or idx_done % 5 == 0 or idx_done == len(chunks):
                print(
                    f'  进度 [{idx_done:3d}/{len(chunks):3d}] 已完成 {done_games:4d}/{total_games} 局 '
                    f'({done_games/total_games*100:5.1f}%) | 速度={rate:4.2f}局/s | 预计剩余={rem_s/60.0:4.1f}m',
                    flush=True,
                )

    total_sec = time.perf_counter() - t_start
    all_results.sort(key=lambda r: r['gid'])

    # Aggregate overall per-deck & per-(deck, opp) cell
    deck_agg = {d: _new_cell_agg() for d in deck_ids}
    cell_agg = {d: {o: _new_cell_agg() for o in deck_ids if o != d} for d in deck_ids}

    # Per-game vectors for permutation JSD testing
    per_game_off_atk: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)
    per_game_energy: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)
    per_game_early_energy: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)
    per_game_search: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)
    per_game_early_search: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)

    for r in all_results:
        d0, d1 = r['deck0'], r['deck1']
        term, loop, ply = r['terminated'], r['loop'], r['final_ply']
        _accumulate_side(deck_agg[d0], went_first=True, terminated=term, loop=loop, rew=r['r0'], ply=ply, t=r['t0'])
        _accumulate_side(deck_agg[d1], went_first=False, terminated=term, loop=loop, rew=r['r1'], ply=ply, t=r['t1'])
        _accumulate_side(cell_agg[d0][d1], went_first=True, terminated=term, loop=loop, rew=r['r0'], ply=ply, t=r['t0'])
        _accumulate_side(cell_agg[d1][d0], went_first=False, terminated=term, loop=loop, rew=r['r1'], ply=ply, t=r['t1'])

        for dk, op, tt in ((d0, d1, r['t0']), (d1, d0, r['t1'])):
            per_game_off_atk[dk].append((op, tt['off_attacks']))
            per_game_energy[dk].append((op, tt['energy_by_mon']))
            per_game_early_energy[dk].append((op, tt['early_energy_by_mon']))
            per_game_search[dk].append((op, tt['search_chosen']))
            per_game_early_search[dk].append((op, tt['early_search_chosen']))

    ranked_decks = sorted(
        deck_ids,
        key=lambda d: (deck_agg[d]['wins'] / max(1, deck_agg[d]['terminated'])),
        reverse=True,
    )

    # ==================== 表 1：11 套卡组综合实力与节奏总榜 ====================
    print(f'\n==================== 表 1：11 套卡组对称自博弈实力与节奏总榜 (总耗时 {total_sec/60.0:.1f} 分钟) ====================')
    print(
        f"  {'排名 & 卡组':28s} | {'外战总胜率 [95% CI]':25s} | {'先手胜率':9s} | {'后手胜率':9s} | "
        f"{'先-后差':7s} | {'首伤T':5s} | {'首奖T':5s} | {'前/中/后期均伤':16s} | {'截断/死循环'}"
    )
    print('  ' + '-' * 128)
    for rk, d in enumerate(ranked_decks, 1):
        ag = deck_agg[d]
        t = max(1, ag['terminated'])
        wr = ag['wins'] / t
        ci = _wilson_ci95(ag['wins'], t)
        fwr = ag['first_wins'] / max(1, ag['first_term'])
        swr = ag['second_wins'] / max(1, ag['second_term'])
        avg_fd = (sum(ag['first_dmg_turns']) / len(ag['first_dmg_turns'])) if ag['first_dmg_turns'] else 0.0
        avg_fp = (sum(ag['first_prize_turns']) / len(ag['first_prize_turns'])) if ag['first_prize_turns'] else 0.0
        dph = [x / max(1, ag['games']) for x in ag['dmg_by_phase']]
        label = f"#{rk:2d} {_short_deck(d)} ({d.replace('preset-','')})"
        print(
            f"  {label:28s} | {wr*100:5.1f}% [{ci[0]*100:4.1f}%,{ci[1]*100:4.1f}%] ({int(ag['wins']):3d}/{t:4d}) | "
            f"{fwr*100:6.1f}%   | {swr*100:6.1f}%   | {(fwr-swr)*100:+5.1f}% | "
            f"T{avg_fd:4.2f} | T{avg_fp:4.2f} | {dph[0]:4.0f}/{dph[1]:4.0f}/{dph[2]:4.0f}   | "
            f"tr={ag['truncated']} lp={ag['loops']}"
        )

    # ==================== 表 2：11x11 对称克制胜率矩阵 (按实力榜排序) ====================
    print('\n==================== 表 2：11x11 对称自博弈克制胜率矩阵 W[行 打 列] (%) ====================')
    rc_lbl = '行\\列'
    hdr = '  ' + f'{rc_lbl:10s}' + ''.join(f'{_short_deck(c):>8s}' for c in ranked_decks) + f"{'总胜率':>9s}"
    print(hdr)
    print('  ' + '-' * (10 + 8 * len(ranked_decks) + 9))
    for r_dk in ranked_decks:
        row_cells = []
        for c_dk in ranked_decks:
            if r_dk == c_dk:
                row_cells.append(f"{'--':>8s}")
            else:
                ca = cell_agg[r_dk][c_dk]
                c_wr = (ca['wins'] / ca['terminated'] * 100.0) if ca['terminated'] > 0 else 0.0
                row_cells.append(f'{c_wr:7.1f}%')
        tot_wr = deck_agg[r_dk]['wins'] / max(1, deck_agg[r_dk]['terminated']) * 100.0
        print('  ' + f'{_short_deck(r_dk):10s}' + ''.join(row_cells) + f'{tot_wr:8.1f}%')

    # ==================== 表 3：跨对手战术适应度 (JSD + 置换 p 值) & 闲置宝可梦体检 ====================
    print('\n==================== 表 3：跨对手战术适应度检验 (JSD 置换检验) & 低登场/低使用卡牌体检 ====================')
    print(
        f"  {'卡组':12s} | {'主攻手JSD (置换基线, p)':26s} | {'全场充能JSD (基线, p)':24s} | "
        f"{'T1-2充能JSD (p)':17s} | {'T1-2检索JSD (p)':17s} | {'牌组内登场率<15%的宝可梦 (可拍时选中率)'}"
    )
    print('  ' + '-' * 135)
    adaptation_stats: dict[str, dict] = {}
    for d in ranked_decks:
        atk_obs, atk_null, atk_tv, atk_p = _permutation_jsd_test(per_game_off_atk[d])
        en_obs, en_null, en_tv, en_p = _permutation_jsd_test(per_game_energy[d])
        een_obs, een_null, een_tv, een_p = _permutation_jsd_test(per_game_early_energy[d])
        sr_obs, sr_null, sr_tv, sr_p = _permutation_jsd_test(per_game_search[d])
        esr_obs, esr_null, esr_tv, esr_p = _permutation_jsd_test(per_game_early_search[d])

        adaptation_stats[d] = {
            'offAttackerJSD': {'obs': round(atk_obs, 5), 'nullMean': round(atk_null, 5), 'maxTV': round(atk_tv, 4), 'p': round(atk_p, 4)},
            'fullEnergyJSD': {'obs': round(en_obs, 5), 'nullMean': round(en_null, 5), 'maxTV': round(en_tv, 4), 'p': round(en_p, 4)},
            'earlyT12EnergyJSD': {'obs': round(een_obs, 5), 'nullMean': round(een_null, 5), 'maxTV': round(een_tv, 4), 'p': round(een_p, 4)},
            'fullSearchJSD': {'obs': round(sr_obs, 5), 'nullMean': round(sr_null, 5), 'maxTV': round(sr_tv, 4), 'p': round(sr_p, 4)},
            'earlyT12SearchJSD': {'obs': round(esr_obs, 5), 'nullMean': round(esr_null, 5), 'maxTV': round(esr_tv, 4), 'p': round(esr_p, 4)},
        }

        # Check low-fielded Pokemon in deckList
        d_list = (cat_decks.get(d) or {}).get('list') or {}
        ag = deck_agg[d]
        n_g = max(1, ag['games'])
        low_mons = []
        for ck, copies in d_list.items():
            if ckind.get(ck) != 'pokemon':
                continue
            f_rate = ag['fielded_games'].get(ck, 0) / n_g
            if f_rate < 0.15:
                av = ag['play_turn_avail'].get(ck, 0)
                us = ag['play_turn_used'].get(ck, 0)
                sav = ag['search_avail'].get(ck, 0)
                sch = ag['search_chosen'].get(ck, 0)
                low_mons.append(
                    f"{cname.get(ck,ck)}({f_rate*100:.1f}%,手拍={us}/{av},检选={sch}/{sav})"
                )
        low_str = ', '.join(low_mons) if low_mons else '无 (全员登场>=15%)'
        print(
            f"  {_short_deck(d):10s} | {atk_obs:.4f} ({atk_null:.4f}, p={atk_p:.3f}) | "
            f"{en_obs:.4f} ({en_null:.4f}, p={en_p:.3f}) | "
            f"{een_obs:.4f} (p={een_p:.3f})  | {esr_obs:.4f} (p={esr_p:.3f})  | {low_str}"
        )

    # ==================== 表 4：全卡组深层行为 X 光剖面 ====================
    if str(args.detail_decks).strip().lower() in ('all', 'all11'):
        detail_list = list(ranked_decks)
    else:
        detail_list = [x.strip() for x in str(args.detail_decks).split(',') if x.strip() in deck_agg]

    def _elen(ek: str) -> str:
        nm = cname.get(ek, ek).replace('基本', '').replace('能量', '').replace('【', '').replace('】', '').strip()
        return nm[:2] if nm else ek[:2]

    for fd in detail_list:
        ag = deck_agg[fd]
        n_g = max(1, ag['games'])
        print(f'\n==================== 表 4 [{_short_deck(fd)} / {fd}] 跨对手行为与条件选择率 X 光剖面 (均峰值备战={ag["max_bench_sum"]/n_g:.2f}, 有招出招率={ag["atk_turns_used"]/max(1,ag["atk_turns_avail"])*100:.1f}%) ====================')

        # 4.1 Deck Pokemon summary: fielding, attacks, energy share, conditional hand-play, conditional search, conditional discard, abilities
        d_list = (cat_decks.get(fd) or {}).get('list') or {}
        mon_keys = [k for k in d_list if ckind.get(k) == 'pokemon']
        for k in list(ag['fielded_games']) + list(ag['off_attacks']) + list(ag['energy_by_mon']):
            if k not in mon_keys and k != 'unknown':
                mon_keys.append(k)
        tot_off_atk = max(1, sum(ag['off_attacks'].values()))
        tot_en = max(1, sum(ag['energy_by_mon'].values()))

        print('  [A. 牌组宝可梦全生命周期：登场 / 主攻占比 / 获能占比(颜色) / 可拍选中率 / 检索选中率 / 手牌被弃率 / 特性发动率]')
        for mk in sorted(mon_keys, key=lambda k: (ag['off_attacks'].get(k, 0), ag['fielded_games'].get(k, 0)), reverse=True):
            cnt_in_deck = d_list.get(mk, 0)
            f_pct = ag['fielded_games'].get(mk, 0) / n_g * 100.0
            atk_c = ag['off_attacks'].get(mk, 0)
            uatk_c = ag['util_attacks'].get(mk, 0)
            en_c = ag['energy_by_mon'].get(mk, 0)
            ec_top = ','.join(f"{_elen(ek)}:{ev}" for ek, ev in ag['energy_color_by_mon'].get(mk, Counter()).most_common(4))
            pav, pus = ag['play_turn_avail'].get(mk, 0), ag['play_turn_used'].get(mk, 0)
            sav, sch = ag['search_avail'].get(mk, 0), ag['search_chosen'].get(mk, 0)
            dav, dch = ag['discard_avail'].get(mk, 0), ag['discard_chosen'].get(mk, 0)
            aav, aus = ag['ab_turn_avail'].get(mk, 0), ag['ab_turn_used'].get(mk, 0)
            tav, tus = ag['trig_ab_avail'].get(mk, 0), ag['trig_ab_used'].get(mk, 0)
            ab_str = '-'
            if aav > 0:
                ab_str = f'主{aus}/{aav}({aus/aav*100:.0f}%)'
            elif tav > 0:
                ab_str = f'触{tus}/{tav}({tus/tav*100:.0f}%)'
            print(
                f"    {cname.get(mk,mk):12s}(x{cnt_in_deck}) | 登场={f_pct:5.1f}% | "
                f"进攻={atk_c:4d}({atk_c/tot_off_atk*100:4.1f}%)[辅{uatk_c:3d}] | "
                f"获能={en_c:4d}({en_c/tot_en*100:4.1f}%)[{ec_top or '-'}] | "
                f"手拍={pus:3d}/{pav:3d}({(pus/pav*100 if pav else 0):4.0f}%) | "
                f"检选={sch:3d}/{sav:3d}({(sch/sav*100 if sav else 0):4.0f}%) | "
                f"被弃={dch:3d}/{dav:3d}({(dch/dav*100 if dav else 0):4.0f}%) | 特性={ab_str}"
            )

        # 4.2 Top non-Pokemon cards: conditional discard rates
        non_mon_discard = sorted(
            [k for k in ag['discard_avail'] if ckind.get(k) != 'pokemon' and ag['discard_avail'][k] >= 10],
            key=lambda k: ag['discard_chosen'][k] / max(1, ag['discard_avail'][k]),
            reverse=True,
        )[:7]
        if non_mon_discard:
            d_items = ' | '.join(
                f"{cname.get(k,k)}={ag['discard_chosen'][k]}/{ag['discard_avail'][k]}({ag['discard_chosen'][k]/ag['discard_avail'][k]*100:.0f}%)"
                for k in non_mon_discard
            )
            print(f'  [B. 非宝可梦资源手牌主动弃置偏好 Top7 (被弃/在手可选)] {d_items}')

        # 4.3 Cross-opponent Main Attacker Share
        top_atks = [k for k, _ in ag['off_attacks'].most_common(5)]
        if top_atks:
            cols_hdr = ''.join(f'{cname.get(k,k)[:6]:>10s}' for k in top_atks)
            print(f"  [C. 面对 10 个不同对手时的【主力攻击手出招占比】 (附对局胜率 & 先/后手胜率 & 备战数)]")
            print(f"    {'对手':10s} | {'胜率 (先/后)':18s} |{cols_hdr} | {'首伤/首奖 | 备战'}")
            for opp in ranked_decks:
                if opp == fd:
                    continue
                ca = cell_agg[fd][opp]
                c_wr = ca['wins'] / max(1, ca['terminated']) * 100.0
                f_wr = ca['first_wins'] / max(1, ca['first_term']) * 100.0
                s_wr = ca['second_wins'] / max(1, ca['second_term']) * 100.0
                c_tot_atk = max(1, sum(ca['off_attacks'].values()))
                shares = ''.join(f"{ca['off_attacks'].get(k,0)/c_tot_atk*100:9.1f}%" for k in top_atks)
                fd_t = (sum(ca['first_dmg_turns']) / len(ca['first_dmg_turns'])) if ca['first_dmg_turns'] else 0.0
                fp_t = (sum(ca['first_prize_turns']) / len(ca['first_prize_turns'])) if ca['first_prize_turns'] else 0.0
                b_avg = ca['max_bench_sum'] / max(1, ca['games'])
                print(
                    f"    vs {_short_deck(opp):7s} | {c_wr:5.1f}% ({f_wr:4.0f}/{s_wr:4.0f}%) |{shares} | T{fd_t:.1f}/T{fp_t:.1f} | {b_avg:.2f}"
                )

        top_ens = [k for k, _ in ag['energy_by_mon'].most_common(5)]
        if top_ens:
            cols_hdr = ''.join(f'{cname.get(k,k)[:6]:>10s}' for k in top_ens)
            print(f"  [D. 面对 10 个不同对手时的【总能量分配对象占比】]")
            print(f"    {'对手':10s} |{cols_hdr}")
            for opp in ranked_decks:
                if opp == fd:
                    continue
                ca = cell_agg[fd][opp]
                c_tot_en = max(1, sum(ca['energy_by_mon'].values()))
                shares = ''.join(f"{ca['energy_by_mon'].get(k,0)/c_tot_en*100:9.1f}%" for k in top_ens)
                print(f"    vs {_short_deck(opp):7s} |{shares}")

        top_sr = [k for k, _ in ag['search_chosen'].most_common(6)]
        if top_sr:
            cols_hdr = ''.join(f'{cname.get(k,k)[:6]:>10s}' for k in top_sr)
            print(f"  [E. 面对 10 个不同对手时的【非强制牌库检索目标占比 Top6】]")
            print(f"    {'对手':10s} |{cols_hdr}")
            for opp in ranked_decks:
                if opp == fd:
                    continue
                ca = cell_agg[fd][opp]
                c_tot_sr = max(1, sum(ca['search_chosen'].values()))
                shares = ''.join(f"{ca['search_chosen'].get(k,0)/c_tot_sr*100:9.1f}%" for k in top_sr)
                print(f"    vs {_short_deck(opp):7s} |{shares}")

        deck_ec: Counter = Counter()
        for ec_sub in ag['energy_color_by_mon'].values():
            deck_ec.update(ec_sub)
        top_ecs = [ek for ek, _ in deck_ec.most_common(5)]
        if len(top_ecs) >= 2:
            cols_hdr = ''.join(f'{_elen(ek):>8s}' for ek in top_ecs)
            print(f"  [F. 面对 10 个不同对手时的【能量种类/颜色分配占比】]")
            print(f"    {'对手':10s} |{cols_hdr}")
            for opp in ranked_decks:
                if opp == fd:
                    continue
                ca = cell_agg[fd][opp]
                c_ec: Counter = Counter()
                for ec_sub in ca['energy_color_by_mon'].values():
                    c_ec.update(ec_sub)
                c_tot_ec = max(1, sum(c_ec.values()))
                shares = ''.join(f"{c_ec.get(ek,0)/c_tot_ec*100:7.1f}%" for ek in top_ecs)
                print(f"    vs {_short_deck(opp):7s} |{shares}")

    payload = {
        'mode': 'v2_11x11_symmetric_matrix_and_behavior_report',
        'elapsedSeconds': round(total_sec, 2),
        'policy': args.policy,
        'version': args.version,
        'baseSeed': args.seed,
        'gamesPerPair': args.games_per_pair,
        'totalGames': total_games,
        'rankedDecks': ranked_decks,
        'cardNames': cname,
        'deckSummaries': {d: _serialize_agg(deck_agg[d]) for d in deck_ids},
        'matchupCells': {
            d: {o: _serialize_agg(cell_agg[d][o]) for o in deck_ids if o != d}
            for d in deck_ids
        },
        'tacticalAdaptationJSD': adaptation_stats,
        'perGameOutcomes': [
            {
                'gid': r['gid'],
                'deck0': r['deck0'],
                'deck1': r['deck1'],
                'game_seed': r['game_seed'],
                'terminated': r['terminated'],
                'loop': r['loop'],
                'final_ply': r['final_ply'],
                'r0': r['r0'],
                'r1': r['r1'],
            }
            for r in all_results
        ],
    }
    atomic_write_json(Path(args.out), payload)
    print(f'\n[已保存完整 11x11 胜率矩阵与全量行为遥测 JSON 报告至 {args.out}]', flush=True)


if __name__ == '__main__':
    main()
