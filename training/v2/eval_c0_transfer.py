"""Route C-0 Paired Transfer & Task-Interference Evaluator on Isolated Deal Set `Seed C`.

Evaluates:
  - `base`      : Starting baseline checkpoint (`R3 u127`)
  - `mix11`     : 11-deck mixed-training control under identical step budget & hyperparameters
  - Single-deck fine-tuned checkpoints (e.g. `dragapult`, `froslass`, `joltik`)

on an isolated paired deal schedule (`Seed C`, default 280 games = 88 mirror + 192 core cross,
verified 0-overlap against both `Seed A` and `Seed B`), plus optional Stage-2 focal-deck encrypted
paired games (`--extra-focus-pairs`).

Outputs:
  1. Per-model overall / mirror / cross decisive win rates & truncation/loop counts vs fixed `R1 B2`
  2. 4 x 11 raw transfer matrix `Delta J_{g -> j} = J_j(theta^(g)) - J_j(theta_0)` (vs `R3 u127`)
  3. 3 x 11 net specialization transfer matrix `Delta^rel J_{k -> j} = J_j(theta^(k)) - J_j(theta^(mix))`
     (stripping baseline training drift) + highlighted 3 x 3 focal archetype triangle
  4. Per-game 2x2 transition tables `(a, b, c, d)`, exact two-sided McNemar p-values, and
     cluster-robust symmetric deal bootstrap SE & 95% CIs, saved to JSON.
"""
from __future__ import annotations

import argparse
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
from training.v2.eval_v2 import (
    _build_side_agent,
    _play_one_duel_game,
    resolve_cross_matchups,
)

# Isolated Seed-C top seeds (900,000+ range; verified zero overlap with Seed A/B 202688 & 202777 ranges)
SEED_C_TOP_SEEDS: tuple[int, int] = (902688, 902777)
DEFAULT_FOCAL_DECKS: tuple[str, ...] = (
    'preset-dragapult',
    'preset-froslass',
    'preset-joltik',
)


def _collect_seed_ab_seeds(deck_ids: list[str], cross_pairs: list[tuple[str, str]]) -> set[int]:
    """Collect every game_seed used by historical Seed A and Seed B (202688 & 202777) to assert 0 overlap."""
    used: set[int] = set()
    # Seed A: global matchup indices
    for top_seed in (202688, 202777):
        for d_idx in range(len(deck_ids)):
            for p_idx in range(2):
                used.add(int((top_seed + d_idx * 1009 + p_idx * 97) & 0x7fffffff))
        for m_idx in range(len(cross_pairs)):
            for p_idx in range(2):
                base_s = int((top_seed + 50021 + m_idx * 1009 + p_idx * 193) & 0x7fffffff)
                used.add(int((base_s + 0) & 0x7fffffff))
                used.add(int((base_s + 53) & 0x7fffffff))
    # Seed B: legacy 4-worker bucket indices
    tasks = [('mirror', did) for did in deck_ids] + [('cross', f'{a}:{b}') for a, b in cross_pairs]
    buckets = [[] for _ in range(4)]
    for i, t in enumerate(tasks):
        buckets[i % 4].append(t)
    for top_seed in (202688, 202777):
        for wi, b_tasks in enumerate(buckets):
            seed_w = top_seed + wi * 10007
            b_m = [v for k, v in b_tasks if k == 'mirror']
            b_c = [v for k, v in b_tasks if k == 'cross']
            for d_idx in range(len(b_m)):
                for p_idx in range(2):
                    used.add(int((seed_w + d_idx * 1009 + p_idx * 97) & 0x7fffffff))
            for m_idx in range(len(b_c)):
                for p_idx in range(2):
                    base_s = int((seed_w + 50021 + m_idx * 1009 + p_idx * 193) & 0x7fffffff)
                    used.add(int((base_s + 0) & 0x7fffffff))
                    used.add(int((base_s + 53) & 0x7fffffff))
    return used


def build_seed_set_c_schedule(
    *,
    decks: str = 'all11',
    cross_spec: str = 'core',
    pairs_per_seed: int = 2,
    top_seeds: tuple[int, ...] = SEED_C_TOP_SEEDS,
    extra_focus_pairs: int = 0,
    focus_mirror_mult: int = 2,
    focal_decks: list[str] | None = None,
) -> tuple[list[dict], list[dict], dict[str, dict], list[str]]:
    """Build isolated `Seed C` paired schedule `(core_games, extra_focus_games, deck_specs, deck_ids)`."""
    deck_ids, deck_specs = load_deck_pool(decks, custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    _, all_specs = load_deck_pool('all19', custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    deck_specs = {**all_specs, **deck_specs}
    cross_pairs = resolve_cross_matchups(cross_spec, deck_ids, deck_specs) if len(deck_ids) >= 2 else []

    ab_seeds = _collect_seed_ab_seeds(
        list(PRESET_11_DECKS),
        resolve_cross_matchups('core', list(PRESET_11_DECKS), deck_specs),
    )

    core_games: list[dict] = []
    for top_seed in top_seeds:
        for d_idx, did in enumerate(deck_ids):
            for p_idx in range(pairs_per_seed):
                pair_seed = int((top_seed + d_idx * 1009 + p_idx * 97) & 0x7fffffff)
                cluster_id = f'SC{top_seed}_M_{did}_p{p_idx}'
                for cand_seat in (0, 1):
                    core_games.append({
                        'gid': f'{cluster_id}_cs{cand_seat}',
                        'cluster': cluster_id,
                        'subset': 'core',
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
                cluster_id = f'SC{top_seed}_C_{dA}__{dB}_p{p_idx}'
                for ord_idx, (dk0, dk1, s_off) in enumerate(((dA, dB, 0), (dB, dA, 53))):
                    sub_seed = int((base_seed + s_off) & 0x7fffffff)
                    for cand_seat in (0, 1):
                        cand_dk = dk0 if cand_seat == 0 else dk1
                        opp_dk = dk1 if cand_seat == 0 else dk0
                        core_games.append({
                            'gid': f'{cluster_id}_o{ord_idx}_cs{cand_seat}',
                            'cluster': cluster_id,
                            'subset': 'core',
                            'kind': 'cross',
                            'deck0': dk0,
                            'deck1': dk1,
                            'cand_deck': cand_dk,
                            'opp_deck': opp_dk,
                            'cand_seat': cand_seat,
                            'game_seed': sub_seed,
                        })

    extra_games: list[dict] = []
    if int(extra_focus_pairs) > 0:
        raw_flist = focal_decks or list(DEFAULT_FOCAL_DECKS)
        f_list: list[str] = []
        for d in raw_flist:
            if d in deck_specs and d not in f_list:
                f_list.append(d)
        f_set = set(f_list)
        f_rank = {d: idx for idx, d in enumerate(f_list)}
        m_pairs = max(1, int(extra_focus_pairs) * max(1, int(focus_mirror_mult)))

        # 1) Mirror holdout games for each focal deck (`2 * m_pairs` games per focal deck)
        for f_idx, f_dk in enumerate(f_list):
            for p_idx in range(m_pairs):
                base_seed = int((1_402_688 + f_idx * 100_003 + p_idx * 193) & 0x7fffffff)
                cluster_id = f'SCFOC_M_{f_dk}_p{p_idx}'
                for cand_seat in (0, 1):
                    extra_games.append({
                        'gid': f'{cluster_id}_cs{cand_seat}',
                        'cluster': cluster_id,
                        'subset': 'focus_extra',
                        'kind': 'mirror',
                        'deck0': f_dk,
                        'deck1': f_dk,
                        'cand_deck': f_dk,
                        'opp_deck': f_dk,
                        'cand_seat': cand_seat,
                        'game_seed': base_seed,
                    })

        # 2) Focal vs Focal symmetric 4-game seat-swapped cross clusters (both seats belong to focal decks!)
        for i_a in range(len(f_list)):
            for i_b in range(i_a + 1, len(f_list)):
                dA, dB = f_list[i_a], f_list[i_b]
                pair_code = i_a * 17 + i_b
                for p_idx in range(int(extra_focus_pairs)):
                    base_seed = int((1_802_688 + pair_code * 19_997 + p_idx * 257) & 0x7fffffff)
                    cluster_id = f'SCFOC_FF_{dA}__{dB}_p{p_idx}'
                    for ord_idx, (dk0, dk1, s_off) in enumerate(((dA, dB, 0), (dB, dA, 53))):
                        sub_seed = int((base_seed + s_off) & 0x7fffffff)
                        for cand_seat in (0, 1):
                            cand_dk = dk0 if cand_seat == 0 else dk1
                            opp_dk = dk1 if cand_seat == 0 else dk0
                            extra_games.append({
                                'gid': f'{cluster_id}_o{ord_idx}_cs{cand_seat}',
                                'cluster': cluster_id,
                                'subset': 'focus_extra',
                                'kind': 'cross',
                                'deck0': dk0,
                                'deck1': dk1,
                                'cand_deck': cand_dk,
                                'opp_deck': opp_dk,
                                'cand_seat': cand_seat,
                                'game_seed': sub_seed,
                            })

        # 3) Focal vs Non-Focal cross games (`2 * extra_focus_pairs` games per pair: 50% focal first, 50% focal second)
        non_focal_opps = [d for d in deck_ids if d not in f_set]
        for f_dk in f_list:
            f_idx = f_rank[f_dk]
            for o_idx, o_dk in enumerate(non_focal_opps):
                for p_idx in range(int(extra_focus_pairs)):
                    base_seed = int((2_202_688 + f_idx * 100_003 + o_idx * 4001 + p_idx * 193) & 0x7fffffff)
                    cluster_id = f'SCFOC_FN_{f_dk}__vs__{o_dk}_p{p_idx}'
                    for ord_idx, (dk0, dk1, cand_seat, s_off) in enumerate((
                        (f_dk, o_dk, 0, 0),
                        (o_dk, f_dk, 1, 53),
                    )):
                        sub_seed = int((base_seed + s_off) & 0x7fffffff)
                        extra_games.append({
                            'gid': f'{cluster_id}_o{ord_idx}_cs{cand_seat}',
                            'cluster': cluster_id,
                            'subset': 'focus_extra',
                            'kind': 'cross',
                            'deck0': dk0,
                            'deck1': dk1,
                            'cand_deck': f_dk,
                            'opp_deck': o_dk,
                            'cand_seat': cand_seat,
                            'game_seed': sub_seed,
                        })

    core_seed_set = {g['game_seed'] for g in core_games}
    extra_seed_set = {g['game_seed'] for g in extra_games}
    if core_seed_set & extra_seed_set:
        raise AssertionError('Seed C core_games and extra_focus_games collided on game_seed!')
    c_seeds = core_seed_set | extra_seed_set
    overlap = c_seeds & ab_seeds
    if overlap:
        raise AssertionError(f'Seed C collided with historical Seed A/B on {len(overlap)} seeds: {sorted(overlap)[:5]}')
    return core_games, extra_games, deck_specs, deck_ids


def _eval_shard_worker(args: tuple) -> tuple[int, float, dict[str, dict[str, dict]]]:
    shard_idx, model_items, opp_path, opp_version, shard_games, deck_specs, dev_str, max_steps, max_turns = args
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    dev = resolve_device(dev_str)
    out: dict[str, dict[str, dict]] = {m_key: {} for m_key, _ in model_items}
    with PokemonEnv(max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        opp = _build_side_agent(
            policy_path=Path(opp_path), value_path=None, version=opp_version,
            catalog=catalog, device=dev, use_search=False, search_cfg=None, search_env=None,
        )
        cands = {
            m_key: _build_side_agent(
                policy_path=Path(m_path), value_path=None, version='v2',
                catalog=catalog, device=dev, use_search=False, search_cfg=None, search_env=None,
            )
            for m_key, m_path in model_items
        }
        for g in shard_games:
            for m_key, cand in cands.items():
                term, rew, loop_t = _play_one_duel_game(
                    env=env, cand=cand, opp=opp,
                    deck0=deck_specs[g['deck0']], deck1=deck_specs[g['deck1']],
                    cand_seat=g['cand_seat'], game_seed=g['game_seed'],
                    use_search=False, tag=f"{m_key}_{g['gid']}",
                )
                win_val = (1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)) if term else None
                out[m_key][g['gid']] = {'term': bool(term), 'win': win_val, 'loop': bool(loop_t)}
    return shard_idx, time.perf_counter() - t0, out


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    log2_n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def cluster_bootstrap_delta(
    games: list[dict],
    old_res: dict[str, dict],
    new_res: dict[str, dict],
    *,
    n_boot: int = 10000,
    seed: int = 20270101,
) -> tuple[float, tuple[float, float], float, int]:
    by_cluster: dict[str, list[float]] = {}
    for g in games:
        gid = g['gid']
        ro, rn = old_res[gid], new_res[gid]
        if ro['win'] not in (0.0, 1.0) or rn['win'] not in (0.0, 1.0):
            continue
        by_cluster.setdefault(g['cluster'], []).append(float(rn['win']) - float(ro['win']))
    clusters = list(by_cluster.values())
    if not clusters:
        return 0.0, (0.0, 0.0), 1.0, 0
    rng = random.Random(seed)
    m = len(clusters)
    diffs = []
    for _ in range(n_boot):
        num = 0.0
        cnt = 0
        for _ in range(m):
            cl = clusters[rng.randrange(m)]
            num += sum(cl)
            cnt += len(cl)
        diffs.append(num / max(1, cnt))
    diffs.sort()
    mean_d = sum(diffs) / n_boot
    se = (sum((x - mean_d) ** 2 for x in diffs) / max(1, n_boot - 1)) ** 0.5
    ci_lo = diffs[int(0.025 * n_boot)]
    ci_hi = diffs[int(0.975 * n_boot)]
    p_le0 = sum(1 for x in diffs if x <= 0.0) / n_boot
    p_ge0 = sum(1 for x in diffs if x >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return se, (ci_lo, ci_hi), p_two, m


def compute_single_summary(games: list[dict], res: dict[str, dict]) -> dict:
    tw = tl = td = tr = lp = 0
    mw = mt = cw = ct = 0
    by_deck: dict[str, dict[str, int]] = {}
    for g in games:
        r = res[g['gid']]
        dk = g['cand_deck']
        ds = by_deck.setdefault(dk, {'wins': 0, 'losses': 0, 'draws': 0, 'terminated': 0, 'truncated': 0, 'loops': 0})
        if not r['term']:
            tr += 1
            ds['truncated'] += 1
            if r['loop']:
                lp += 1
                ds['loops'] += 1
            continue
        ds['terminated'] += 1
        if r['win'] == 1.0:
            tw += 1
            ds['wins'] += 1
            if g['kind'] == 'mirror':
                mw += 1
            else:
                cw += 1
        elif r['win'] == 0.0:
            tl += 1
            ds['losses'] += 1
        else:
            td += 1
            ds['draws'] += 1
        if g['kind'] == 'mirror':
            mt += 1
        else:
            ct += 1
    term_n = tw + tl + td
    return {
        'games': len(games),
        'terminated': term_n,
        'wins': tw,
        'losses': tl,
        'draws': td,
        'truncated': tr,
        'loops': lp,
        'winRate': round((tw + 0.5 * td) / max(1, term_n), 5) if term_n > 0 else None,
        'mirrorWins': mw,
        'mirrorTerminated': mt,
        'mirrorWinRate': round(mw / max(1, mt), 5) if mt > 0 else None,
        'crossWins': cw,
        'crossTerminated': ct,
        'crossWinRate': round(cw / max(1, ct), 5) if ct > 0 else None,
        'byDeck': {
            dk: {
                **ds,
                'winRate': round((ds['wins'] + 0.5 * ds['draws']) / max(1, ds['terminated']), 5)
                if ds['terminated'] > 0 else None,
            }
            for dk, ds in sorted(by_deck.items())
        },
    }


def compute_pair_transition(
    games: list[dict],
    old_res: dict[str, dict],
    new_res: dict[str, dict],
) -> dict:
    a = b = c = d = skipped = 0
    by_deck: dict[str, list[int]] = {}
    for g in games:
        ro, rn = old_res[g['gid']], new_res[g['gid']]
        if ro['win'] not in (0.0, 1.0) or rn['win'] not in (0.0, 1.0):
            skipped += 1
            continue
        ow, nw = int(ro['win'] == 1.0), int(rn['win'] == 1.0)
        st = by_deck.setdefault(g['cand_deck'], [0, 0, 0, 0])
        if ow == 1 and nw == 1:
            a += 1; st[0] += 1
        elif ow == 1 and nw == 0:
            b += 1; st[1] += 1
        elif ow == 0 and nw == 1:
            c += 1; st[2] += 1
        else:
            d += 1; st[3] += 1
    n = a + b + c + d
    se_cl, (ci_lo, ci_hi), p_cl, n_clusters = cluster_bootstrap_delta(games, old_res, new_res)
    per_deck_out = {}
    for dk, (da, db, dc, dd) in sorted(by_deck.items()):
        dn = da + db + dc + dd
        per_deck_out[dk] = {
            'n': dn,
            'a': da,
            'b': db,
            'c': dc,
            'd': dd,
            'netWins': dc - db,
            'deltaJ': round((dc - db) / max(1, dn), 5),
            'retainRate': round(da / max(1, da + db), 5) if (da + db) > 0 else None,
            'flipRate': round(dc / max(1, dc + dd), 5) if (dc + dd) > 0 else None,
            'mcnemarP': round(exact_mcnemar_p(db, dc), 5),
        }
    return {
        'pairedTerminated': n,
        'unpairedSkipped': skipped,
        'a': a,
        'b': b,
        'c': c,
        'd': d,
        'netWins': c - b,
        'deltaJ': round((c - b) / max(1, n), 5),
        'retainRate': round(a / max(1, a + b), 5) if (a + b) > 0 else None,
        'flipRate': round(c / max(1, c + d), 5) if (c + d) > 0 else None,
        'mcnemarP': round(exact_mcnemar_p(b, c), 5),
        'clusters': n_clusters,
        'clusterBootSE': round(se_cl, 5),
        'clusterBootCI95': [round(ci_lo, 5), round(ci_hi, 5)],
        'clusterBootP': round(p_cl, 5),
        'byDeck': per_deck_out,
    }


def _read_ckpt_tag(path_str: str) -> str:
    try:
        ck = torch.load(path_str, map_location='cpu', weights_only=False)
        meta = ck.get('meta') or {}
        u = meta.get('update')
        st = meta.get('steps')
        ld = meta.get('learnerDecks')
        extra = f', learner={ld}' if ld else ''
        return f'update={u}, steps={st}{extra}'
    except Exception as exc:
        return f'meta_unavailable ({exc})'


def _short_deck(did: str) -> str:
    return did.replace('preset-', '').replace('selfdestruct-dragapult', 'sd-draga')[:12]


def _print_transfer_matrix(
    title: str,
    ref_label: str,
    group_keys: list[str],
    transitions_vs_ref: dict[str, dict],
    deck_ids: list[str],
) -> None:
    print(f'\n=== {title} (基准: {ref_label}) ===')
    hdr = f"  {'被测卡组 j':28s}" + ''.join(f' | {gk:>18s}' for gk in group_keys)
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))
    for dk in deck_ids:
        cells = []
        for gk in group_keys:
            d_info = transitions_vs_ref[gk]['byDeck'].get(dk)
            if not d_info or d_info['n'] == 0:
                cells.append(f"{'N/A':>18s}")
            else:
                nw = d_info['netWins']
                dn = d_info['n']
                pct = d_info['deltaJ'] * 100.0
                cells.append(f'{nw:+3d}/{dn:<2d} ({pct:+5.1f}%)'.rjust(18))
        print(f'  {dk:28s}' + ''.join(f' | {c}' for c in cells))
    tot_cells = []
    for gk in group_keys:
        tr = transitions_vs_ref[gk]
        nw, dn, pct, p_mc = tr['netWins'], tr['pairedTerminated'], tr['deltaJ'] * 100.0, tr['mcnemarP']
        tot_cells.append(f'{nw:+3d}/{dn:<3d}({pct:+5.1f}%,p={p_mc:.2f})'.rjust(18))
    print('  ' + '-' * (len(hdr) - 2))
    print(f"  {'总计 (All Decks)':28s}" + ''.join(f' | {c}' for c in tot_cells))


def compute_focal_deck_breakdown(
    games: list[dict],
    focal_decks: list[str],
    ref_res: dict[str, dict],
    cand_res_map: dict[str, dict[str, dict]],
) -> dict:
    """Break down each focal deck's transition vs `ref_res` into `all`, `mirror`, `cross`, and `byOpponent`."""
    out: dict[str, dict] = {}
    for f_dk in focal_decks:
        f_games = [g for g in games if g['cand_deck'] == f_dk]
        m_games = [g for g in f_games if g['kind'] == 'mirror']
        c_games = [g for g in f_games if g['kind'] == 'cross']
        opp_decks = sorted({g['opp_deck'] for g in c_games})
        f_entry: dict[str, dict] = {}
        for gk, c_res in cand_res_map.items():
            t_all = compute_pair_transition(f_games, ref_res, c_res)
            t_mir = compute_pair_transition(m_games, ref_res, c_res)
            t_crs = compute_pair_transition(c_games, ref_res, c_res)
            by_opp = {}
            for o_dk in opp_decks:
                og = [g for g in c_games if g['opp_deck'] == o_dk]
                ot = compute_pair_transition(og, ref_res, c_res)
                by_opp[o_dk] = {
                    'n': ot['pairedTerminated'],
                    'a': ot['a'], 'b': ot['b'], 'c': ot['c'], 'd': ot['d'],
                    'netWins': ot['netWins'],
                    'deltaJ': ot['deltaJ'],
                }
            f_entry[gk] = {
                'all': {k: v for k, v in t_all.items() if k != 'byDeck'},
                'mirror': {k: v for k, v in t_mir.items() if k != 'byDeck'},
                'cross': {k: v for k, v in t_crs.items() if k != 'byDeck'},
                'byOpponent': by_opp,
            }
        out[f_dk] = f_entry
    return out


def _print_focal_matrix_with_mc_split(
    title: str,
    ref_label: str,
    focal_decks: list[str],
    group_keys: list[str],
    single_groups: list[tuple[str, str | None, str]],
    breakdown: dict,
) -> None:
    print(f'\n=== {title} (基准: {ref_label}) ===')
    hdr = f"  {'重点卡组 j [范围]':32s}" + ''.join(f' | {gk:>24s}' for gk in group_keys)
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))
    for dk in focal_decks:
        for scope_key, scope_lbl in (('all', '合计'), ('mirror', '内战'), ('cross', '外战')):
            cells = []
            for gk in group_keys:
                st = breakdown[dk][gk][scope_key]
                dn = st['pairedTerminated']
                if dn == 0:
                    cells.append(f"{'N/A':>24s}")
                else:
                    is_diag = (scope_key == 'all') and any(gn == gk and fd == dk for gn, fd, _ in single_groups)
                    tag = '*' if is_diag else ' '
                    cells.append(
                        f"{tag}{st['netWins']:+3d}/{dn:<3d}({st['deltaJ']*100:+5.1f}%,p={st['mcnemarP']:.2f})".rjust(24)
                    )
            lbl = f'{dk} [{scope_lbl}]' if scope_key == 'all' else f'  └─ {scope_lbl} ({scope_key})'
            print(f'  {lbl:32s}' + ''.join(f' | {c}' for c in cells))
        print('  ' + '.' * (len(hdr) - 2))


def _print_focal_opponent_details(
    title: str,
    ref_label: str,
    focal_decks: list[str],
    group_keys: list[str],
    breakdown: dict,
) -> None:
    print(f'\n=== {title} (基准: {ref_label}, 外战逐对手净胜场 c-b/N) ===')
    for dk in focal_decks:
        print(f'  [{dk} 外战逐对手明细]')
        opps = sorted({o for gk in group_keys for o in breakdown[dk][gk]['byOpponent'].keys()})
        hdr = f"    {'对手卡组 opp':28s}" + ''.join(f' | {gk:>16s}' for gk in group_keys)
        print(hdr)
        for o_dk in opps:
            cells = []
            for gk in group_keys:
                oi = breakdown[dk][gk]['byOpponent'].get(o_dk)
                if not oi or oi['n'] == 0:
                    cells.append(f"{'N/A':>16s}")
                else:
                    cells.append(f"{oi['netWins']:+2d}/{oi['n']:<2d}({oi['deltaJ']*100:+5.1f}%)".rjust(16))
            print(f'    vs {o_dk:25s}' + ''.join(f' | {c}' for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate Route C-0 Task-Interference & Transfer Matrix on Seed C')
    ap.add_argument('--base-policy', type=str, required=True, help='Starting R3 u127 checkpoint')
    ap.add_argument('--mix-policy', type=str, default='', help='Optional 11-deck mixed-training control checkpoint')
    ap.add_argument(
        '--group',
        action='append',
        default=[],
        help='Single-deck group spec `name=checkpoint_path` or `name:focal_deck=checkpoint_path` (repeatable)',
    )
    ap.add_argument('--focus-decks', type=str, default='',
                    help='Optional comma-separated focal decks to encrypt (e.g. include preset-selfdestruct-dragapult)')
    ap.add_argument('--reuse-core-report', type=str, default='',
                    help='Optional path to existing c0_seedC_transfer_report.json to reuse the 280 core game outcomes')
    ap.add_argument('--opp-policy', type=str, required=True, help='Fixed benchmark opponent (e.g. R1 B2 best.pt)')
    ap.add_argument('--opp-version', type=str, default='v2', choices=('v2', 'v1'))
    ap.add_argument('--decks', type=str, default='all11')
    ap.add_argument('--cross-matchups', type=str, default='core')
    ap.add_argument('--pairs-per-seed', type=int, default=2, help='Default 2 -> 280 core Seed-C games across 2 top seeds')
    ap.add_argument('--extra-focus-pairs', type=int, default=0,
                    help='Optional Stage-2 encrypted pairs per (focal_deck, opp_deck) (e.g. 6 -> +144 new games/focal deck)')
    ap.add_argument('--focus-mirror-mult', type=int, default=2,
                    help='Mirror pair multiplier in encrypted focus schedule (default 2 -> 24 new mirror games at pairs=6)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    model_items: list[tuple[str, str]] = [('u127_base', args.base_policy)]
    if args.mix_policy:
        model_items.append(('c0_mix11', args.mix_policy))

    single_groups: list[tuple[str, str | None, str]] = []
    focal_decks: list[str] = []
    for raw_g in args.group:
        if '=' not in raw_g:
            raise ValueError(f'Invalid --group {raw_g!r}; expected name=path or name:preset-deck=path')
        lhs, ck_path = raw_g.split('=', 1)
        if ':' in lhs:
            g_name, f_dk = [x.strip() for x in lhs.split(':', 1)]
        else:
            g_name = lhs.strip()
            f_dk = f'preset-{g_name.replace("c0_", "")}'
        single_groups.append((g_name, f_dk, ck_path.strip()))
        model_items.append((g_name, ck_path.strip()))
        if f_dk not in focal_decks:
            focal_decks.append(f_dk)

    if args.focus_decks and args.focus_decks.strip():
        explicit_f, _ = load_deck_pool(args.focus_decks.strip(), custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
        for d in explicit_f:
            if d not in focal_decks:
                focal_decks.append(d)

    for m_key, m_path in model_items:
        if not Path(m_path).is_file():
            raise FileNotFoundError(f'Missing checkpoint for {m_key}: {m_path}')
    if not Path(args.opp_policy).is_file():
        raise FileNotFoundError(f'Missing opponent checkpoint: {args.opp_policy}')

    core_games, extra_games, deck_specs, deck_ids = build_seed_set_c_schedule(
        decks=args.decks,
        cross_spec=args.cross_matchups,
        pairs_per_seed=args.pairs_per_seed,
        extra_focus_pairs=args.extra_focus_pairs,
        focus_mirror_mult=args.focus_mirror_mult,
        focal_decks=focal_decks or None,
    )
    all_games = core_games + extra_games
    merged: dict[str, dict[str, dict]] = {k: {} for k, _ in model_items}

    reused_count = 0
    if args.reuse_core_report and Path(args.reuse_core_report).is_file():
        prior_data = json.loads(Path(args.reuse_core_report).read_text(encoding='utf-8'))
        raw_prior = prior_data.get('rawPerGameOutcomes') or {}
        model_keys = [k for k, _ in model_items]
        for g in all_games:
            rec = raw_prior.get(g['gid'])
            if not rec:
                continue
            oc = rec.get('outcomes') or {}
            if all(k in oc for k in model_keys):
                for k in model_keys:
                    merged[k][g['gid']] = oc[k]
                reused_count += 1

    games_to_run = [g for g in all_games if g['gid'] not in merged[model_items[0][0]]]

    print(
        f'=== C-0 跨卡组干扰与迁移评测 (发牌集 C: 核心={len(core_games)}局 + 纯新增重点加密={len(extra_games)}局 '
        f'[已复用缓存={reused_count}局, 本次待跑={len(games_to_run)}局], 与 Seed A/B 及核间零重叠校验通过) ===',
        flush=True,
    )
    print(f'  固定评测对手: {args.opp_policy} (version={args.opp_version})', flush=True)
    if focal_decks:
        per_f_new = {d: sum(1 for g in extra_games if g['cand_deck'] == d) for d in focal_decks}
        per_f_all = {d: sum(1 for g in all_games if g['cand_deck'] == d) for d in focal_decks}
        print(f'  重点评测卡组: {focal_decks} | 纯新增局数={per_f_new} | 合并总局数={per_f_all}', flush=True)
    for m_key, m_path in model_items:
        print(f'  - {m_key:20s}: {m_path} ({_read_ckpt_tag(m_path)})', flush=True)

    t0 = time.perf_counter()
    if games_to_run:
        n_workers = max(1, min(int(args.workers), len(games_to_run)))
        shards = [games_to_run[i::n_workers] for i in range(n_workers)]
        if n_workers == 1:
            _, dt, part = _eval_shard_worker((
                0, model_items, args.opp_policy, args.opp_version, games_to_run, deck_specs,
                args.device, args.max_steps, args.max_turns,
            ))
            print(f'  进度 [1/1] 单进程完成 ({dt:.1f}s)', flush=True)
            for k, d in part.items():
                merged[k].update(d)
        else:
            ctx = mp.get_context('spawn')
            done_cnt = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [
                    ex.submit(
                        _eval_shard_worker,
                        (wi, model_items, args.opp_policy, args.opp_version, sh, deck_specs,
                         args.device, args.max_steps, args.max_turns),
                    )
                    for wi, sh in enumerate(shards) if sh
                ]
                for f in concurrent.futures.as_completed(futs):
                    wi, dt, part = f.result()
                    done_cnt += 1
                    for k, d in part.items():
                        merged[k].update(d)
                    print(f'  进度 [{done_cnt}/{len(futs)}] 分片 #{wi} 完成 ({dt:.1f}s)', flush=True)

    total_sec = time.perf_counter() - t0
    core_summaries = {k: compute_single_summary(core_games, merged[k]) for k, _ in model_items}
    all_summaries = {k: compute_single_summary(all_games, merged[k]) for k, _ in model_items}

    print(f'\n=== 表 1：发牌集 C ({len(core_games)} 局全局配对) 胜率总览 [总耗时 {total_sec:.1f}s] ===')
    for k, _ in model_items:
        s = core_summaries[k]
        wr = (s['winRate'] or 0.0) * 100.0
        mwr = (s['mirrorWinRate'] or 0.0) * 100.0
        cwr = (s['crossWinRate'] or 0.0) * 100.0
        print(
            f"  {k:20s} | 总胜率={s['wins']:3d}/{s['terminated']:3d} ({wr:6.2f}%) "
            f"| 镜像={s['mirrorWins']:2d}/{s['mirrorTerminated']:2d} ({mwr:6.2f}%) "
            f"| 跨卡组={s['crossWins']:3d}/{s['crossTerminated']:3d} ({cwr:6.2f}%) "
            f"| trunc={s['truncated']} loop={s['loops']}"
        )

    non_base_keys = [k for k, _ in model_items if k != 'u127_base']
    vs_base_core = {
        gk: compute_pair_transition(core_games, merged['u127_base'], merged[gk])
        for gk in non_base_keys
    }
    vs_base_all = {
        gk: compute_pair_transition(all_games, merged['u127_base'], merged[gk])
        for gk in non_base_keys
    }

    if non_base_keys:
        _print_transfer_matrix(
            f'表 2：相对底座 ΔJ_{{g->j}} = J_j(θ^(g)) - J_j(u127_base) [核心 {len(core_games)} 局]',
            'u127_base',
            non_base_keys,
            vs_base_core,
            deck_ids,
        )

    vs_mix_core: dict[str, dict] = {}
    vs_mix_all: dict[str, dict] = {}
    single_keys = [g_name for g_name, _, _ in single_groups]
    if args.mix_policy and single_keys:
        vs_mix_core = {
            gk: compute_pair_transition(core_games, merged['c0_mix11'], merged[gk])
            for gk in single_keys
        }
        vs_mix_all = {
            gk: compute_pair_transition(all_games, merged['c0_mix11'], merged[gk])
            for gk in single_keys
        }
        _print_transfer_matrix(
            '表 3：剥离基准训练波动后净专门化效应 Δ^rel J_{k->j} = J_j(θ^(k)) - J_j(c0_mix11)',
            'c0_mix11',
            single_keys,
            vs_mix_core,
            deck_ids,
        )

    # Focused archetype transfer + mirror/cross/opponent decomposition!
    eval_focal_decks = [d for d in focal_decks if d in deck_ids]
    focal_extra_vs_base: dict = {}
    focal_extra_vs_mix: dict = {}
    focal_all_vs_base: dict = {}
    focal_all_vs_mix: dict = {}

    if eval_focal_decks and non_base_keys:
        cand_map_non_base = {gk: merged[gk] for gk in non_base_keys}
        cand_map_single = {gk: merged[gk] for gk in single_keys}

        if extra_games:
            focal_extra_vs_base = compute_focal_deck_breakdown(
                extra_games, eval_focal_decks, merged['u127_base'], cand_map_non_base,
            )
            _print_focal_matrix_with_mc_split(
                f'表 4A [纯新增独立发牌集 N_new={len(extra_games)}局, 零筛选偏置] 重点卡组内战/外战拆分 ΔJ',
                'u127_base',
                eval_focal_decks,
                non_base_keys,
                single_groups,
                focal_extra_vs_base,
            )
            if args.mix_policy and single_keys:
                focal_extra_vs_mix = compute_focal_deck_breakdown(
                    extra_games, eval_focal_decks, merged['c0_mix11'], cand_map_single,
                )
                _print_focal_matrix_with_mc_split(
                    f'表 4B [纯新增独立发牌集 N_new={len(extra_games)}局, 剥离混训波动] 重点卡组内战/外战拆分 Δ^rel J',
                    'c0_mix11',
                    eval_focal_decks,
                    single_keys,
                    single_groups,
                    focal_extra_vs_mix,
                )

        focal_all_vs_base = compute_focal_deck_breakdown(
            all_games, eval_focal_decks, merged['u127_base'], cand_map_non_base,
        )
        _print_focal_matrix_with_mc_split(
            f'表 4C [Core+新增合并全集] 重点卡组内战/外战拆分 ΔJ',
            'u127_base',
            eval_focal_decks,
            non_base_keys,
            single_groups,
            focal_all_vs_base,
        )
        if args.mix_policy and single_keys:
            focal_all_vs_mix = compute_focal_deck_breakdown(
                all_games, eval_focal_decks, merged['c0_mix11'], cand_map_single,
            )
            _print_focal_matrix_with_mc_split(
                f'表 4D [Core+新增合并全集, 剥离混训波动] 重点卡组内战/外战拆分 Δ^rel J',
                'c0_mix11',
                eval_focal_decks,
                single_keys,
                single_groups,
                focal_all_vs_mix,
            )

        _print_focal_opponent_details(
            '表 6：重点卡组外战逐对手胜负迁移明细 [Core+新增合并全集]',
            'u127_base',
            eval_focal_decks,
            non_base_keys,
            focal_all_vs_base,
        )

    print('\n=== 表 5：全局逐局 2x2 胜负转移汇总 ===')
    for gk in non_base_keys:
        tr = vs_base_core[gk]
        ci_lo, ci_hi = tr['clusterBootCI95']
        print(
            f"  [u127_base -> {gk:14s}] N={tr['pairedTerminated']:3d} | "
            f"a={tr['a']:3d} b={tr['b']:2d} c={tr['c']:2d} d={tr['d']:3d} | "
            f"留胜={((tr['retainRate'] or 0)*100):5.1f}% 翻败={((tr['flipRate'] or 0)*100):5.1f}% | "
            f"ΔJ={tr['netWins']:+3d}/{tr['pairedTerminated']:3d} ({tr['deltaJ']*100:+5.2f}%) | "
            f"McNemar p={tr['mcnemarP']:.4f} | 95%CI=[{ci_lo*100:+5.2f}%, {ci_hi*100:+5.2f}%]"
        )
    if args.mix_policy:
        for gk in single_keys:
            tr = vs_mix_core[gk]
            ci_lo, ci_hi = tr['clusterBootCI95']
            print(
                f"  [c0_mix11  -> {gk:14s}] N={tr['pairedTerminated']:3d} | "
                f"a={tr['a']:3d} b={tr['b']:2d} c={tr['c']:2d} d={tr['d']:3d} | "
                f"留胜={((tr['retainRate'] or 0)*100):5.1f}% 翻败={((tr['flipRate'] or 0)*100):5.1f}% | "
                f"Δ^rel={tr['netWins']:+3d}/{tr['pairedTerminated']:3d} ({tr['deltaJ']*100:+5.2f}%) | "
                f"McNemar p={tr['mcnemarP']:.4f} | 95%CI=[{ci_lo*100:+5.2f}%, {ci_hi*100:+5.2f}%]"
            )

    payload = {
        'mode': 'c0_seedC_transfer_report',
        'elapsedSeconds': round(total_sec, 2),
        'seedCTopSeeds': list(SEED_C_TOP_SEEDS),
        'coreGameCount': len(core_games),
        'extraFocusGameCount': len(extra_games),
        'disjointFromSeedABVerified': True,
        'opponent': {'policy': args.opp_policy, 'version': args.opp_version},
        'models': [
            {'key': k, 'policy': p, 'metaTag': _read_ckpt_tag(p)}
            for k, p in model_items
        ],
        'coreSummaries': core_summaries,
        'allSummaries': all_summaries,
        'transitionsVsBaseCore': vs_base_core,
        'transitionsVsBaseAll': vs_base_all,
        'transitionsVsMixCore': vs_mix_core,
        'transitionsVsMixAll': vs_mix_all,
        'focalBreakdownExtraVsBase': focal_extra_vs_base,
        'focalBreakdownExtraVsMix': focal_extra_vs_mix,
        'focalBreakdownAllVsBase': focal_all_vs_base,
        'focalBreakdownAllVsMix': focal_all_vs_mix,
        'rawPerGameOutcomes': {
            g['gid']: {
                'meta': g,
                'outcomes': {k: merged[k][g['gid']] for k, _ in model_items},
            }
            for g in all_games
        },
    }
    atomic_write_json(Path(args.out), payload)
    print(f'\n[已保存完整逐局与迁移矩阵 JSON 报告至 {args.out}]', flush=True)


if __name__ == '__main__':
    main()
