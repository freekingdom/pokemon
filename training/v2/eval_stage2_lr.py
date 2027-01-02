"""V2.4 Stage-2 Multi-Candidate Learning-Rate Calibration & Stability Evaluator.

Evaluates `u127_base` and parallel Stage-2 LR candidate arms (e.g. `8e-6`, `1.5e-5`, `2.5e-5`,
plus optional midpoint `@u10` checkpoints) across three complementary, zero-leak benchmarks:

  0. Training Optimization & Stability Audit (parsed from `train.log` / `summary.json`):
     Tracks `approxKl`, `clipFrac`, `earlyStop` count, `entropy` drift (`u1..5 -> u16..20`),
     `vLoss`, `cancelledTx`, and `loopTruncs`.
  1. Isolated `Seed C` All-19 Full-Game Paired Benchmark (`vs u127_base` AND `vs R1 B2`):
     Covers all 19 decks (11 presets + 8 custom `s7-*` decks, 19 mirrors + 20 cross matchups =
     236 paired games per opponent = 472 full paired games/model), verified 0-overlap against
     historical Seed A & Seed B. Reports overall, 11-preset, 8-custom, and weak/toolbox splits,
     plus exact 2x2 `(a, b, c, d)` transition tables, McNemar p-values, and cluster-bootstrap 95% CIs.
  2. 200-Position Stratified Mid-Game Comeback Takeover (`comeback_200.json.gz`, Raw Policy):
     Tests `u127_base`, midpoint `@u10` checkpoints, and final `@u20` checkpoints from identical
     mid-game `-1 / -2 / -3+` prize-deficit snapshots against frozen `u127_base` to expose both
     net comeback gain and `u127 -> u10 -> u20` early-rise vs late-drift dynamics.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.is_mcts import SearchEnv, deterministic_argmax_probs
from training.v2.architectures_v2 import load_v2_policy_checkpoint
from training.v2.comeback_takeover import _bootstrap_ci95, _load_dataset
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    PRESET_11_DECKS,
    SIM_SESSION_DEFAULTS,
    V2Session,
    atomic_write_json,
    load_deck_pool,
    resolve_device,
)
from training.v2.encoding_v9 import EncoderV9, collate_v9
from training.v2.eval_c0_transfer import (
    SEED_C_TOP_SEEDS,
    _collect_seed_ab_seeds,
    exact_mcnemar_p,
)
from training.v2.eval_v2 import (
    CORE_CROSS_MATCHUPS,
    _build_side_agent,
    _play_one_duel_game,
    resolve_cross_matchups,
)


CUSTOM_VS_PRESET_CROSS_MATCHUPS: tuple[tuple[str, str], ...] = (
    ('s7-prism', 'preset-dragapult'),
    ('s7-generator', 'preset-fire'),
    ('s7-blissey', 'preset-gholdengo'),
    ('s7-poison', 'preset-gardevoir'),
    ('s7-alakazam', 'preset-selfdestruct-dragapult'),
    ('s7-embrace', 'preset-joltik'),
    ('s7-ancient', 'preset-froslass'),
    ('s7-thorns', 'preset-eevee-box'),
)

STAGE2_ALL19_CROSS_MATCHUPS: tuple[tuple[str, str], ...] = (
    *CORE_CROSS_MATCHUPS,
    *CUSTOM_VS_PRESET_CROSS_MATCHUPS,
)

WEAK_AND_TOOLBOX_FOCUS_DECKS: frozenset[str] = frozenset({
    'preset-raging-bolt',
    'preset-eevee-box',
    'preset-gardevoir',
    'preset-joltik',
    'preset-n-zoroark',
    's7-prism',
    's7-embrace',
    's7-ancient',
    's7-thorns',
})


def build_stage2_seed_c_schedule(
    *,
    decks: str = 'all19',
    cross_spec: str = 'stage2_all19',
    pairs_per_seed: int = 1,
    opp_tags: list[str],
    top_seeds: tuple[int, ...] = SEED_C_TOP_SEEDS,
) -> tuple[list[dict], dict[str, object], list[str]]:
    """Build isolated Seed-C paired full-game schedule across all 19 decks & reference opponents."""
    deck_ids, deck_specs = load_deck_pool(decks, custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    _, all_specs = load_deck_pool('all19', custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    deck_specs = {**all_specs, **deck_specs}

    if cross_spec == 'stage2_all19':
        valid_pairs = [(a, b) for a, b in STAGE2_ALL19_CROSS_MATCHUPS if a in deck_specs and b in deck_specs]
        cross_pairs = resolve_cross_matchups(valid_pairs, deck_ids, deck_specs) if len(deck_ids) >= 2 else []
    else:
        cross_pairs = resolve_cross_matchups(cross_spec, deck_ids, deck_specs) if len(deck_ids) >= 2 else []

    ab_seeds = _collect_seed_ab_seeds(
        list(PRESET_11_DECKS),
        resolve_cross_matchups('core', list(PRESET_11_DECKS), deck_specs),
    )

    games: list[dict] = []
    for opp_tag in opp_tags:
        for top_seed in top_seeds:
            for d_idx, did in enumerate(deck_ids):
                for p_idx in range(pairs_per_seed):
                    pair_seed = int((top_seed + d_idx * 1009 + p_idx * 97) & 0x7fffffff)
                    if pair_seed in ab_seeds:
                        raise AssertionError(f'Seed-C mirror seed {pair_seed} collided with Seed A/B!')
                    cluster_id = f'S2_{opp_tag}_SC{top_seed}_M_{did}_p{p_idx}'
                    for cand_seat in (0, 1):
                        games.append({
                            'gid': f'{cluster_id}_cs{cand_seat}',
                            'cluster': cluster_id,
                            'opp_tag': opp_tag,
                            'kind': 'mirror',
                            'deck0': did,
                            'deck1': did,
                            'cand_deck': did,
                            'opp_deck': did,
                            'cand_seat': cand_seat,
                            'game_seed': pair_seed,
                        })
            for m_idx, (dA, dB) in enumerate(cross_pairs):
                for p_idx in range(pairs_per_seed):
                    base_seed = int((top_seed + 50021 + m_idx * 1009 + p_idx * 193) & 0x7fffffff)
                    cluster_id = f'S2_{opp_tag}_SC{top_seed}_C_{dA}__{dB}_p{p_idx}'
                    for ord_idx, (dk0, dk1, s_off) in enumerate(((dA, dB, 0), (dB, dA, 53))):
                        sub_seed = int((base_seed + s_off) & 0x7fffffff)
                        if sub_seed in ab_seeds:
                            raise AssertionError(f'Seed-C cross seed {sub_seed} collided with Seed A/B!')
                        for cand_seat in (0, 1):
                            cand_dk = dk0 if cand_seat == 0 else dk1
                            opp_dk = dk1 if cand_seat == 0 else dk0
                            games.append({
                                'gid': f'{cluster_id}_o{ord_idx}_cs{cand_seat}',
                                'cluster': cluster_id,
                                'opp_tag': opp_tag,
                                'kind': 'cross',
                                'deck0': dk0,
                                'deck1': dk1,
                                'cand_deck': cand_dk,
                                'opp_deck': opp_dk,
                                'cand_seat': cand_seat,
                                'game_seed': sub_seed,
                            })
    return games, deck_specs, deck_ids


# ---------------------------------------------------------------------------
# Multiprocessing Worker Pool (Full Games + Raw Comeback Takeover)
# ---------------------------------------------------------------------------

_W_ENV: PokemonEnv | None = None
_W_SENV: SearchEnv | None = None
_W_ENC: EncoderV9 | None = None
_W_DEV: str = 'cpu'
_W_AGENTS: dict[str, object] = {}
_W_POLICIES: dict[str, torch.nn.Module] = {}
_W_OPP_AGENTS: dict[str, object] = {}
_W_DECK_SPECS: dict[str, object] = {}


def _init_stage2_worker(
    cand_items: list[tuple[str, str]],
    comeback_only_items: list[tuple[str, str]],
    opp_items: list[tuple[str, str, str]],
    deck_specs: dict[str, object],
    dev_str: str,
    max_steps: int,
    max_turns: int,
    need_comeback: bool,
) -> None:
    global _W_ENV, _W_SENV, _W_ENC, _W_DEV, _W_AGENTS, _W_POLICIES, _W_OPP_AGENTS, _W_DECK_SPECS
    torch.set_num_threads(1)
    _W_DEV = resolve_device(dev_str)
    _W_DECK_SPECS = deck_specs

    _W_ENV = PokemonEnv(max_steps=max_steps, max_turns=max_turns)
    atexit.register(_W_ENV.close)
    catalog = _W_ENV.catalog()
    _W_ENC = EncoderV9(catalog)

    if need_comeback:
        _W_SENV = SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=max_steps, max_turns=max_turns)
        atexit.register(_W_SENV.close)

    _W_AGENTS = {}
    _W_POLICIES = {}
    for key, path in cand_items:
        ag = _build_side_agent(
            policy_path=Path(path),
            value_path=None,
            version='v2',
            catalog=catalog,
            device=_W_DEV,
            use_search=False,
            search_cfg=None,
            search_env=None,
        )
        _W_AGENTS[key] = ag
        _W_POLICIES[key] = ag.policy

    for key, path in comeback_only_items:
        if key not in _W_POLICIES:
            pol, _ = load_v2_policy_checkpoint(Path(path), _W_ENC, device=_W_DEV)
            pol.eval()
            _W_POLICIES[key] = pol

    _W_OPP_AGENTS = {}
    for opp_tag, opp_path, opp_ver in opp_items:
        _W_OPP_AGENTS[opp_tag] = _build_side_agent(
            policy_path=Path(opp_path),
            value_path=None,
            version=opp_ver,
            catalog=catalog,
            device=_W_DEV,
            use_search=False,
            search_cfg=None,
            search_env=None,
        )


def _run_fullgame_chunk(args: tuple[int, list[str], list[dict]]) -> tuple[int, dict[str, dict[str, dict]]]:
    c_idx, cand_keys, chunk_games = args
    assert _W_ENV is not None
    out: dict[str, dict[str, dict]] = {k: {} for k in cand_keys}
    for g in chunk_games:
        gid = g['gid']
        d0 = _W_DECK_SPECS[g['deck0']]
        d1 = _W_DECK_SPECS[g['deck1']]
        opp_ag = _W_OPP_AGENTS[g['opp_tag']]
        for k in cand_keys:
            term, rew, lp = _play_one_duel_game(
                env=_W_ENV,
                cand=_W_AGENTS[k],
                opp=opp_ag,
                deck0=d0,
                deck1=d1,
                cand_seat=int(g['cand_seat']),
                game_seed=int(g['game_seed']),
                use_search=False,
                tag=f'{k}_{gid}',
            )
            win_val = (1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)) if term else None
            out[k][gid] = {'term': bool(term), 'win': win_val, 'loop': bool(lp)}
    return c_idx, out


def _play_one_raw_comeback(pol_key: str, pos: dict) -> dict:
    assert _W_SENV is not None and _W_ENC is not None
    senv = _W_SENV
    enc_v9 = _W_ENC
    pol = _W_POLICIES[pol_key]
    opp_pol = _W_POLICIES['u127_base']

    cand_seat = int(pos['actorSeat'])
    init_own_prizes = int(pos['ownPrizesLeft'])
    slot_id = f"s2cb_{pos['positionId']}_{pol_key}"
    takeover_rng_seed = int((int(pos['sourceGameSeed']) ^ 0x5A5AA5A5) & 0xffffffff)
    pkt = senv.load_slot(slot_id, pos['snapshot'], rng_seed=takeover_rng_seed)['packet']

    snap_players = ((pos.get('snapshot') or {}).get('gameState') or {}).get('players') or [{}, {}]
    dl0 = pkt['observation']['state']['players'][0].get('deckList') or (snap_players[0].get('deckList') if len(snap_players) > 0 else None)
    dl1 = pkt['observation']['state']['players'][1].get('deckList') or (snap_players[1].get('deckList') if len(snap_players) > 1 else None)
    beliefs = pos.get('beliefBySeat') or [{}, {}]

    sessions = [
        V2Session(enc_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
        V2Session(enc_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
    ]
    sessions[0].memory.sync_from_belief(beliefs[0])
    sessions[1].memory.sync_from_belief(beliefs[1])

    try:
        while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
            seat = int(pkt['player'])
            sess = sessions[seat]
            forced = sess.forced_request(pkt)
            if forced is not None:
                pkt = senv.step_slot(slot_id, forced)
                for s in sessions:
                    s.result(pkt)
                continue
            enc, fb = sess.prepare(pkt)
            if fb['stop']:
                pkt = {**pkt, 'truncated': True, 'info': {**(pkt.get('info') or {}), 'reason': 'policy_loop'}}
                break
            mask = np.asarray(enc.mask, dtype=bool)
            cur_model = pol if (seat == cand_seat) else opp_pol
            if int(mask.sum()) <= 1:
                act_i = int(np.flatnonzero(mask)[0]) if int(mask.sum()) == 1 else 0
                val_f = 0.0
            else:
                batch = collate_v9([enc], _W_DEV)
                with torch.no_grad():
                    dist, rv = cur_model(batch)
                    prior = dist.probs[0].float().cpu().numpy()
                    val_f = float(rv[0].float().item())
                act_i = deterministic_argmax_probs(prior, mask)

            ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                prev_p = pkt
                after = senv.step_slot(slot_id, sel)
                pkt, _ = sess.finish_step(prev_p, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)
    finally:
        senv.release_slots([slot_id])

    term = bool(pkt.get('terminated'))
    rew = float((pkt.get('rewards') or [0.0, 0.0])[cand_seat]) if term else 0.0
    win_val = (1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)) if term else None
    end_players = ((pkt.get('observation') or {}).get('state') or {}).get('players') or []
    end_own_pr = len(end_players[cand_seat].get('prizes') or []) if cand_seat < len(end_players) else init_own_prizes
    prizes_taken = max(0, init_own_prizes - end_own_pr)
    zero_prize_loss = bool(win_val == 0.0 and prizes_taken == 0)
    return {'term': term, 'win': win_val, 'zeroPrizeLoss': zero_prize_loss}


def _run_comeback_raw_chunk(args: tuple[int, list[str], list[dict]]) -> tuple[int, dict[str, dict[str, dict]]]:
    c_idx, pol_keys, chunk_pos = args
    out: dict[str, dict[str, dict]] = {k: {} for k in pol_keys}
    for pos in chunk_pos:
        pid = pos['positionId']
        for k in pol_keys:
            out[k][pid] = _play_one_raw_comeback(k, pos)
    return c_idx, out


# ---------------------------------------------------------------------------
# Training Log Parser & Paired Aggregation Helpers
# ---------------------------------------------------------------------------

def _parse_train_health(ckpt_path: str) -> dict:
    p = Path(ckpt_path)
    run_dir = p.parent.parent if p.parent.name == 'updates' else p.parent
    log_p = run_dir / 'train.log'
    updates = []
    if log_p.is_file():
        for ln in log_p.read_text(encoding='utf-8', errors='replace').splitlines():
            s = ln.strip()
            if s.startswith('{') and '"b2_ppo_update"' in s:
                try:
                    obj = json.loads(s)
                    if obj.get('mode') == 'b2_ppo_update':
                        updates.append(obj)
                except Exception:
                    continue
    if not updates and (run_dir / 'summary.json').is_file():
        try:
            sm = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
            updates = list(sm.get('historyTail') or [])
        except Exception:
            updates = []
    if not updates:
        return {'found': False}

    head = updates[: min(5, len(updates))]
    tail = updates[-min(5, len(updates)):]
    return {
        'found': True,
        'updates': len(updates),
        'steps': int(updates[-1].get('steps') or 0),
        'lrStart': updates[0].get('lr'),
        'lrEnd': updates[-1].get('lr'),
        'entHead': round(float(np.mean([u.get('entropy', 0.0) for u in head])), 4),
        'entTail': round(float(np.mean([u.get('entropy', 0.0) for u in tail])), 4),
        'meanKl': round(float(np.mean([u.get('approxKl', 0.0) for u in updates])), 5),
        'maxKl': round(float(max(u.get('approxKl', 0.0) for u in updates)), 5),
        'meanClip': round(float(np.mean([u.get('clipFrac', 0.0) for u in updates])), 4),
        'earlyStops': sum(1 for u in updates if u.get('earlyStop')),
        'loopTruncs': sum(int(u.get('loopTruncs') or 0) for u in updates),
        'vLossTail': round(float(np.mean([u.get('vLoss', 0.0) for u in tail])), 4),
        'wrRefTail': updates[-1].get('wrVsRefV2'),
        'wrV1Tail': updates[-1].get('wrVsV1'),
    }


def _summarize_subset(games: list[dict], outcomes: dict[str, dict]) -> dict:
    wins = 0.0
    term = 0
    trunc = 0
    loops = 0
    for g in games:
        r = outcomes[g['gid']]
        if r['term'] and r['win'] is not None:
            term += 1
            wins += float(r['win'])
        else:
            trunc += 1
            if r.get('loop'):
                loops += 1
    return {
        'games': len(games),
        'terminated': term,
        'wins': round(wins, 1),
        'winRate': round(wins / term, 4) if term > 0 else 0.0,
        'truncated': trunc,
        'loops': loops,
    }


def _paired_transition(games: list[dict], base_out: dict[str, dict], cand_out: dict[str, dict]) -> dict:
    a = b = c = d = 0
    cluster_Map: dict[str, list[float]] = {}
    for g in games:
        gid = g['gid']
        rb = base_out[gid]
        rc = cand_out[gid]
        if rb['win'] is None or rc['win'] is None:
            continue
        wb = rb['win'] >= 0.5
        wc = rc['win'] >= 0.5
        if wb and wc:
            a += 1
        elif wb and not wc:
            b += 1
        elif not wb and wc:
            c += 1
        else:
            d += 1
        cluster_Map.setdefault(g['cluster'], []).append(float(rc['win']) - float(rb['win']))
    n = a + b + c + d
    c_means = [float(np.mean(v)) for v in cluster_Map.values() if v]
    _, (ci_lo, ci_hi) = _bootstrap_ci95(c_means) if c_means else (0.0, (0.0, 0.0))
    return {
        'N': n,
        'a': a,
        'b': b,
        'c': c,
        'd': d,
        'netWins': c - b,
        'deltaJ': round((c - b) / max(1, n), 4),
        'retainRate': round(a / (a + b), 4) if (a + b) > 0 else None,
        'flipRate': round(c / (c + d), 4) if (c + d) > 0 else None,
        'mcnemarP': round(exact_mcnemar_p(b, c), 4),
        'ci95': [round(ci_lo, 4), round(ci_hi, 4)],
    }


def _parse_kv_specs(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for raw in items:
        s = raw.strip()
        if not s:
            continue
        if '=' not in s:
            raise ValueError(f'Expected name=checkpoint_path, got {s!r}')
        k, v = s.split('=', 1)
        out.append((k.strip(), v.strip()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='V2.4 Stage-2 Multi-Candidate LR Calibration Evaluator')
    ap.add_argument('--base-policy', required=True, help='Starting baseline checkpoint (R3 u127)')
    ap.add_argument('--r1-opp-policy', default='', help='Optional frozen R1 B2 checkpoint for dual-reference guard')
    ap.add_argument('--candidate', action='append', default=[], help='Candidate arm name=ckpt_path (repeatable)')
    ap.add_argument('--mid-candidate', action='append', default=[], help='Optional midpoint arm name=ckpt_path for comeback trend')
    ap.add_argument('--decks', default='all19')
    ap.add_argument('--cross-matchups', default='stage2_all19')
    ap.add_argument('--pairs-per-seed', type=int, default=1)
    ap.add_argument('--comeback-dataset', default='training/v2/data/comeback_200.json.gz')
    ap.add_argument('--comeback-limit', type=int, default=0, help='0 = all 200 positions; >0 = subset for smoke test')
    ap.add_argument('--skip-comeback', action='store_true')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cands = _parse_kv_specs(args.candidate)
    if not cands:
        raise ValueError('At least one --candidate name=path is required')
    mid_cands = _parse_kv_specs(args.mid_candidate)

    all_full_models = [('u127_base', args.base_policy), *cands]
    cand_names = [k for k, _ in cands]
    full_keys = [k for k, _ in all_full_models]

    opp_items = [('vs_u127', args.base_policy, 'v2')]
    if args.r1_opp_policy and Path(args.r1_opp_policy).is_file():
        opp_items.append(('vs_r1b2', args.r1_opp_policy, 'v2'))
    opp_tags = [t for t, _, _ in opp_items]

    games, deck_specs, deck_ids = build_stage2_seed_c_schedule(
        decks=args.decks,
        cross_spec=args.cross_matchups,
        pairs_per_seed=args.pairs_per_seed,
        opp_tags=opp_tags,
    )

    comeback_positions = []
    cb_ds_path = Path(args.comeback_dataset)
    if (not args.skip_comeback) and cb_ds_path.is_file():
        ds = _load_dataset(cb_ds_path)
        comeback_positions = list(ds.get('positions') or [])
        if args.comeback_limit and int(args.comeback_limit) > 0:
            comeback_positions = comeback_positions[: int(args.comeback_limit)]

    print(
        f'=== V2.4 阶段二 3 路学习率校准综合评测 '
        f'(All-{len(deck_ids)} 整局配对={len(games)}局/模型 + 逆风中盘接管={len(comeback_positions)}局/模型) ===',
        flush=True,
    )
    for k, p in all_full_models:
        print(f'  - {k:16s} : {p}', flush=True)
    for k, p in mid_cands:
        print(f'  - {k:16s} : {p} [中程趋势抽检]', flush=True)

    # Table 0: Optimization & Stability Health from train.log
    health_map: dict[str, dict] = {}
    print('\n==================== 表 0：训练过程稳定性与熵/KL 体检 ====================')
    print(f"  {'实验组':16s} | {'步数(轮)':12s} | {'LR区间':17s} | {'熵(前5->末5)':15s} | {'均KL / 峰KL':15s} | {'Clip%':7s} | {'早停/死循环':11s} | {'末轮vLoss':9s}")
    print('  ' + '-' * 118)
    for k, p in cands:
        hm = _parse_train_health(p)
        health_map[k] = hm
        if not hm.get('found'):
            print(f'  {k:16s} | (未找到 train.log / summary.json)')
            continue
        print(
            f"  {k:16s} | {hm['steps']:7d}({hm['updates']:2d}u) | "
            f"{hm['lrStart']:.2e}->{hm['lrEnd']:.2e} | "
            f"{hm['entHead']:.4f}->{hm['entTail']:.4f} | "
            f"{hm['meanKl']:.5f}/{hm['maxKl']:.5f} | "
            f"{hm['meanClip']*100:6.2f}% | "
            f"es={hm['earlyStops']:2d} lp={hm['loopTruncs']:2d} | "
            f"{hm['vLossTail']:8.4f}"
        )

    # Launch unified multiprocessing worker pool
    t0 = time.perf_counter()
    n_workers = max(1, min(int(args.workers), max(len(games) // 4, 1)))
    game_chunks: list[list[dict]] = [[] for _ in range(n_workers * 2)]
    for idx, g in enumerate(games):
        game_chunks[idx % len(game_chunks)].append(g)
    non_empty_gchunks = [(i, full_keys, ch) for i, ch in enumerate(game_chunks) if ch]

    cb_keys = [*full_keys, *[k for k, _ in mid_cands]]
    cb_chunks = []
    if comeback_positions:
        csize = max(1, (len(comeback_positions) + n_workers * 2 - 1) // (n_workers * 2))
        cb_chunks = [
            (idx, cb_keys, comeback_positions[i:i + csize])
            for idx, i in enumerate(range(0, len(comeback_positions), csize))
        ]

    merged_full: dict[str, dict[str, dict]] = {k: {} for k in full_keys}
    merged_cb: dict[str, dict[str, dict]] = {k: {} for k in cb_keys}

    ctx = mp.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_stage2_worker,
        initargs=(
            all_full_models,
            mid_cands,
            opp_items,
            deck_specs,
            args.device,
            args.max_steps,
            args.max_turns,
            bool(comeback_positions),
        ),
    ) as pool:
        futs_g = [pool.submit(_run_fullgame_chunk, item) for item in non_empty_gchunks]
        done_g = 0
        for fut in concurrent.futures.as_completed(futs_g):
            c_idx, part = fut.result()
            done_g += 1
            for k in full_keys:
                merged_full[k].update(part[k])
            if done_g % max(1, len(futs_g) // 6) == 0 or done_g == len(futs_g):
                print(f'  [整局配对进度 {done_g:2d}/{len(futs_g):2d}] 已耗时 {time.perf_counter() - t0:.1f}s', flush=True)

        if cb_chunks:
            futs_cb = [pool.submit(_run_comeback_raw_chunk, item) for item in cb_chunks]
            for fut in concurrent.futures.as_completed(futs_cb):
                _, part_cb = fut.result()
                for k in cb_keys:
                    merged_cb[k].update(part_cb[k])
            print(f'  [逆风接管 {len(comeback_positions)} 局裸策略评测完成] 总耗时 {time.perf_counter() - t0:.1f}s', flush=True)

    tot_sec = time.perf_counter() - t0

    # -----------------------------------------------------------------------
    # Table 1: Full-Game Summaries (vs u127_base & vs R1 B2 & Subgroups)
    # -----------------------------------------------------------------------
    games_vs_u127 = [g for g in games if g['opp_tag'] == 'vs_u127']
    games_vs_r1 = [g for g in games if g['opp_tag'] == 'vs_r1b2']
    games_preset = [g for g in games_vs_u127 if g['cand_deck'] in PRESET_11_DECKS]
    games_custom = [g for g in games_vs_u127 if g['cand_deck'] not in PRESET_11_DECKS]
    games_focus = [g for g in games_vs_u127 if g['cand_deck'] in WEAK_AND_TOOLBOX_FOCUS_DECKS]

    print(f'\n==================== 表 1：发牌集 C 全 {len(deck_ids)} 卡组整局配对总览 [耗时 {tot_sec:.1f}s] ====================')
    print(f"  {'模型':16s} | {'直面 u127 胜率':19s} | {'11预设卡组':14s} | {'8扩展s7卡组':14s} | {'弱势/工具箱重点':16s} | {'对比 R1 B2':16s} | {'截断/死循环'}")
    print('  ' + '-' * 124)

    full_summaries: dict[str, dict] = {}
    for k in full_keys:
        s_all = _summarize_subset(games, merged_full[k])
        s_u127 = _summarize_subset(games_vs_u127, merged_full[k])
        s_pre = _summarize_subset(games_preset, merged_full[k])
        s_cus = _summarize_subset(games_custom, merged_full[k]) if games_custom else None
        s_foc = _summarize_subset(games_focus, merged_full[k]) if games_focus else None
        s_r1 = _summarize_subset(games_vs_r1, merged_full[k]) if games_vs_r1 else None
        full_summaries[k] = {
            'all': s_all, 'vs_u127': s_u127, 'preset11_vs_u127': s_pre,
            'custom8_vs_u127': s_cus, 'focus_vs_u127': s_foc, 'vs_r1b2': s_r1,
        }
        cus_str = f"{s_cus['wins']:.0f}/{s_cus['terminated']}({s_cus['winRate']*100:5.1f}%)" if (s_cus and s_cus['terminated']) else '      -       '
        foc_str = f"{s_foc['wins']:.0f}/{s_foc['terminated']}({s_foc['winRate']*100:5.1f}%)" if (s_foc and s_foc['terminated']) else '       -        '
        r1_str = f"{s_r1['wins']:.0f}/{s_r1['terminated']}({s_r1['winRate']*100:5.1f}%)" if (s_r1 and s_r1['terminated']) else '       -        '
        print(
            f"  {k:16s} | {s_u127['wins']:5.1f}/{s_u127['terminated']:3d} ({s_u127['winRate']*100:5.2f}%) | "
            f"{s_pre['wins']:4.0f}/{s_pre['terminated']:3d}({s_pre['winRate']*100:5.1f}%) | "
            f"{cus_str:14s} | {foc_str:16s} | {r1_str:16s} | "
            f"tr={s_all['truncated']} lp={s_all['loops']}"
        )

    # -----------------------------------------------------------------------
    # Table 2: Paired 2x2 Transition Tables vs u127_base
    # -----------------------------------------------------------------------
    print('\n==================== 表 2：整局相对底座 [u127_base] 逐局 2x2 胜负转移与显著性 ====================')
    transitions_u127: dict[str, dict] = {}
    transitions_all: dict[str, dict] = {}
    for k in cand_names:
        tr_u = _paired_transition(games_vs_u127, merged_full['u127_base'], merged_full[k])
        tr_a = _paired_transition(games, merged_full['u127_base'], merged_full[k])
        transitions_u127[k] = tr_u
        transitions_all[k] = tr_a
        print(
            f"  [直面u127 | u127_base -> {k:12s}] N={tr_u['N']:3d} | a={tr_u['a']:3d} b(丢胜)={tr_u['b']:2d} c(新赢)={tr_u['c']:2d} d={tr_u['d']:3d} | "
            f"留胜={((tr_u['retainRate'] or 0)*100):5.1f}% | ΔJ={tr_u['netWins']:+3d}/{tr_u['N']:3d} ({tr_u['deltaJ']*100:+5.2f}%) | "
            f"McNemar p={tr_u['mcnemarP']:.4f} | 95%CI=[{tr_u['ci95'][0]*100:+5.2f}%, {tr_u['ci95'][1]*100:+5.2f}%]"
        )
        if games_vs_r1:
            print(
                f"  [合并双对手| u127_base -> {k:12s}] N={tr_a['N']:3d} | a={tr_a['a']:3d} b(丢胜)={tr_a['b']:2d} c(新赢)={tr_a['c']:2d} d={tr_a['d']:3d} | "
                f"留胜={((tr_a['retainRate'] or 0)*100):5.1f}% | ΔJ={tr_a['netWins']:+3d}/{tr_a['N']:3d} ({tr_a['deltaJ']*100:+5.2f}%) | "
                f"McNemar p={tr_a['mcnemarP']:.4f} | 95%CI=[{tr_a['ci95'][0]*100:+5.2f}%, {tr_a['ci95'][1]*100:+5.2f}%]"
            )

    # -----------------------------------------------------------------------
    # Table 3: Per-Deck Delta J across All 19 Decks (vs u127_base)
    # -----------------------------------------------------------------------
    print('\n==================== 表 3：全卡组相对底座 ΔJ 明细 (* 代表弱势/工具箱加权重点卡组) ====================')
    hdr = f"  {'被测卡组':30s} | " + ' | '.join(f'{k:>16s}' for k in cand_names)
    print(hdr)
    print('  ' + '-' * len(hdr))
    per_deck_deltas: dict[str, dict[str, dict]] = {}
    for did in deck_ids:
        sub = [g for g in games if g['cand_deck'] == did]
        if not sub:
            continue
        per_deck_deltas[did] = {}
        mark = '* ' if did in WEAK_AND_TOOLBOX_FOCUS_DECKS else '  '
        cols = []
        for k in cand_names:
            tr_d = _paired_transition(sub, merged_full['u127_base'], merged_full[k])
            per_deck_deltas[did][k] = tr_d
            cols.append(f"{tr_d['netWins']:+3d}/{tr_d['N']:2d}({tr_d['deltaJ']*100:+5.1f}%)")
        print(f"  {mark}{did:28s} | " + ' | '.join(f'{c:>16s}' for c in cols))

    # -----------------------------------------------------------------------
    # Table 4: 200-Position Mid-Game Comeback Takeover (Raw Policy + u10->u20 Trend)
    # -----------------------------------------------------------------------
    cb_summaries: dict[str, dict] = {}
    cb_transitions: dict[str, dict] = {}
    if comeback_positions:
        print(f'\n==================== 表 4：{len(comeback_positions)} 局逆风中盘裸策略接管与中程趋势 (u127 -> u10 -> u20) ====================')
        print(f"  {'模型(节点)':20s} | {'逆风翻盘胜率':16s} | {'零拿奖溃败率':14s} | {'相对 u127 ΔJ':16s} | {'McNemar p':10s} | {'工具箱逆风':12s}")
        print('  ' + '-' * 104)
        for k in cb_keys:
            wins = sum(1 for p in comeback_positions if merged_cb[k][p['positionId']]['win'] == 1.0)
            term = sum(1 for p in comeback_positions if merged_cb[k][p['positionId']]['win'] is not None)
            zloss = sum(1 for p in comeback_positions if merged_cb[k][p['positionId']]['zeroPrizeLoss'])
            tb_pos = [p for p in comeback_positions if p.get('isToolboxDeck')]
            tb_w = sum(1 for p in tb_pos if merged_cb[k][p['positionId']]['win'] == 1.0)
            tb_t = sum(1 for p in tb_pos if merged_cb[k][p['positionId']]['win'] is not None)
            cb_summaries[k] = {
                'wins': wins, 'terminated': term, 'winRate': round(wins / max(1, term), 4),
                'zeroPrizeLosses': zloss, 'zeroPrizeRate': round(zloss / max(1, term), 4),
                'toolboxWins': tb_w, 'toolboxTotal': tb_t, 'toolboxWinRate': round(tb_w / max(1, tb_t), 4),
            }
            if k == 'u127_base':
                print(
                    f"  {k:20s} | {wins:3d}/{term:3d} ({wins/max(1,term)*100:5.2f}%) | "
                    f"{zloss:3d}/{term:3d}({zloss/max(1,term)*100:5.1f}%) | "
                    f"{'基准':>16s} | {'-':>10s} | {tb_w:2d}/{tb_t:2d}({tb_w/max(1,tb_t)*100:4.1f}%)"
                )
            else:
                a = b = c = d = 0
                diffs = []
                for p in comeback_positions:
                    pid = p['positionId']
                    wb = merged_cb['u127_base'][pid]['win']
                    wc = merged_cb[k][pid]['win']
                    if wb is None or wc is None:
                        continue
                    diffs.append(float(wc) - float(wb))
                    if wb >= 0.5 and wc >= 0.5:
                        a += 1
                    elif wb >= 0.5 and wc < 0.5:
                        b += 1
                    elif wb < 0.5 and wc >= 0.5:
                        c += 1
                    else:
                        d += 1
                n = a + b + c + d
                _, ci95 = _bootstrap_ci95(diffs)
                pval = exact_mcnemar_p(b, c)
                cb_transitions[k] = {
                    'N': n, 'a': a, 'b': b, 'c': c, 'd': d,
                    'netWins': c - b, 'deltaJ': round((c - b) / max(1, n), 4),
                    'mcnemarP': round(pval, 4), 'ci95': [round(ci95[0], 4), round(ci95[1], 4)],
                }
                print(
                    f"  {k:20s} | {wins:3d}/{term:3d} ({wins/max(1,term)*100:5.2f}%) | "
                    f"{zloss:3d}/{term:3d}({zloss/max(1,term)*100:5.1f}%) | "
                    f"{c-b:+3d}/{n:3d} ({(c-b)/max(1,n)*100:+5.2f}%) | "
                    f"p={pval:7.4f}  | {tb_w:2d}/{tb_t:2d}({tb_w/max(1,tb_t)*100:4.1f}%)"
                )

    # -----------------------------------------------------------------------
    # Objective Stage-2 Diagnostic Summary (Strictly Separating Signal vs Noise)
    # -----------------------------------------------------------------------
    print('\n==================== 表 5：阶段二学习率校准客观汇总 ====================')
    ranked = []
    for k in cand_names:
        hm = health_map.get(k) or {}
        tr_all = transitions_all[k]
        tr_u = transitions_u127[k]
        cb_tr = cb_transitions.get(k) or {'deltaJ': 0.0, 'netWins': 0, 'N': 0}
        loops_bad = int(hm.get('loopTruncs') or 0) > 5 or full_summaries[k]['all']['loops'] > 2
        kl_bad = int(hm.get('earlyStops') or 0) >= 4
        comp_delta = 0.65 * tr_all['deltaJ'] + 0.35 * cb_tr['deltaJ']
        ranked.append({
            'arm': k,
            'compositeDelta': round(comp_delta, 4),
            'fullDeltaJ': tr_all['deltaJ'],
            'vsU127WinRate': full_summaries[k]['vs_u127']['winRate'],
            'comebackDeltaJ': cb_tr['deltaJ'],
            'loopsFlag': loops_bad,
            'klEarlyStopFlag': kl_bad,
        })
        flags = []
        if loops_bad:
            flags.append('WARN:死循环偏高')
        if kl_bad:
            flags.append('WARN:KL频繁早停')
        flag_str = ','.join(flags) if flags else '健康'
        print(
            f"  {k:16s} | 综合净增益={comp_delta*100:+5.2f}% "
            f"(整局ΔJ={tr_all['deltaJ']*100:+5.2f}% [p={tr_all['mcnemarP']:.3f}], "
            f"直面u127={full_summaries[k]['vs_u127']['winRate']*100:5.2f}%, "
            f"逆风ΔJ={cb_tr['deltaJ']*100:+5.2f}%) | 状态={flag_str}"
        )

    healthy = [r for r in ranked if not r['loopsFlag'] and not r['klEarlyStopFlag']]
    pool_rank = healthy if healthy else ranked
    pool_rank.sort(key=lambda x: x['compositeDelta'], reverse=True)
    top1 = pool_rank[0]
    note = (
        f"当前综合表现最高为 {top1['arm']} (综合ΔJ={top1['compositeDelta']*100:+.2f}%)；"
        "请结合表 2/表 4 的 95% CI 与 u10->u20 趋势判断是否与次优组处于同一统计置信区间。"
    )
    print(f'  [参考结论] {note}', flush=True)

    payload = {
        'mode': 'v24_stage2_lr_calibration_report',
        'elapsedSeconds': round(tot_sec, 2),
        'seedCTopSeeds': list(SEED_C_TOP_SEEDS),
        'disjointFromSeedABVerified': True,
        'decks': deck_ids,
        'fullGameCountPerModel': len(games),
        'comebackCountPerModel': len(comeback_positions),
        'trainHealth': health_map,
        'fullSummaries': full_summaries,
        'transitionsVsU127Only': transitions_u127,
        'transitionsVsAllOpps': transitions_all,
        'perDeckDeltas': per_deck_deltas,
        'comebackSummaries': cb_summaries,
        'comebackTransitions': cb_transitions,
        'ranking': pool_rank,
        'note': note,
    }
    atomic_write_json(Path(args.out), payload)
    print(f'\n[已保存阶段二校准完整 JSON 报告至 {args.out}]', flush=True)


if __name__ == '__main__':
    main()
