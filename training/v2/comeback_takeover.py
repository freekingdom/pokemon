"""Automatic Mid-Game Comeback Position Extractor, Zero-Leak Verifier & Paired Takeover Evaluator.

Eliminates manual puzzle authoring while directly measuring mid-game comeback ability
("从同一已落后盘面接管并打到终局"):
  1. `extract`: Plays frozen `u127` self-play games across all 11 (or 19) decks on an isolated
     seed range (`2027800000+`), sampling at most 1 clean `action`-boundary mid-game state per
     source game (stratified across prize deficits `-1`, `-2`, `-3+` and decks, WITHOUT filtering
     on final game outcome so survivorship bias is strictly zero, split 40% `dev` / 60% `holdout`).
  2. `verify` : Asserts (a) bit-for-bit trajectory continuity across `export_slot -> load_slot`
     and (b) strict zero-leak hidden-information permutation invariance (`max_TV == 0.0` when
     opponent's unrevealed hand, deck, and prizes are randomly permuted).
  3. `eval`   : Parallel paired takeover evaluation comparing bare policies and search configs
     (`A_raw`, `B_cur_search`, `C_wide_search`, `F_v24_halving`, `G_v24_halving_dual`, plus
     optional `--candidate-policy` for V2.4 trained checkpoints) from the EXACT SAME mid-game
     board & RNG seed against frozen `u127` opponent.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import copy
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import time

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchEnv,
    SearchRequest,
    deterministic_argmax_probs,
    match_planned_choice_token,
)
from training.v2.architectures_v2 import load_v2_policy_checkpoint, load_v2_value_checkpoint
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    SIM_SESSION_DEFAULTS,
    V2Session,
    atomic_write_json,
    load_deck_pool,
    resolve_device,
)
from training.v2.encoding_v9 import EncoderV9, collate_v9
from training.v2.eval_c0_transfer import exact_mcnemar_p
from training.v2.eval_search_vs_raw import make_search_configs
from training.v2.eval_v2 import _advance_tx_root


COMEBACK_SEED_BASE = 2_027_800_000
TOOLBOX_DECKS = frozenset({
    'preset-joltik',
    'preset-gardevoir',
    'preset-eevee-box',
    'preset-raging-bolt',
})


def _save_dataset(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    tmp = path.with_suffix(path.suffix + '.tmp')
    if path.name.endswith('.gz'):
        with gzip.open(tmp, 'wb', compresslevel=6) as f:
            f.write(raw)
    else:
        tmp.write_bytes(raw)
    tmp.replace(path)


def _load_dataset(path: Path) -> dict:
    if path.name.endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return json.loads(f.read().decode('utf-8'))
    return json.loads(path.read_text(encoding='utf-8'))


def _stratum_for_deficit(deficit: int) -> str | None:
    if deficit == 1:
        return 'behind_1'
    if deficit == 2:
        return 'behind_2'
    if deficit >= 3:
        return 'behind_3plus'
    return None


def _target_strata_quotas(total: int) -> dict[str, int]:
    """Stratified quotas matching 40% (-1 prize) / 36% (-2 prizes) / 24% (-3+ prizes)."""
    n1 = int(round(total * 0.40))
    n2 = int(round(total * 0.36))
    n3 = max(1, total - n1 - n2)
    if n1 + n2 + n3 != total:
        n1 = total - n2 - n3
    return {'behind_1': max(1, n1), 'behind_2': max(1, n2), 'behind_3plus': max(1, n3)}


def _bootstrap_ci95(diffs: list[float], n_boot: int = 4000, seed: int = 202701) -> tuple[float, tuple[float, float]]:
    if not diffs:
        return 0.0, (0.0, 0.0)
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    means.sort()
    se = float(means.std(ddof=1))
    lo = float(means[int(0.025 * n_boot)])
    hi = float(means[min(n_boot - 1, int(0.975 * n_boot))])
    return se, (lo, hi)


def _greedy_step_senv(
    senv: SearchEnv,
    slot_id: str,
    pkt: dict,
    sessions: list[V2Session],
    tracker_ids: list[str],
    encoder: EncoderV9,
    model,
    device: str,
) -> tuple[dict, dict | None]:
    """Advance `slot_id` by 1 engine step using bare `model` argmax while syncing cheat-free beliefs."""
    seat = int(pkt['player'])
    sess = sessions[seat]
    js_b = senv.belief_observe(tracker_ids[seat], pkt)
    sess.memory.sync_from_belief(js_b)

    forced = sess.forced_request(pkt)
    if forced is not None:
        after = senv.step_slot(slot_id, forced)
        for s in sessions:
            s.result(after)
        return after, {'seat': seat, 'forced': True, 'selection': forced}

    enc, fb = sess.prepare(pkt)
    if fb['stop']:
        return {**pkt, 'truncated': True, 'info': {**(pkt.get('info') or {}), 'reason': 'policy_loop'}}, None

    mask = np.asarray(enc.mask, dtype=bool)
    batch = collate_v9([enc], device)
    with torch.no_grad():
        dist, rv = model(batch)
        prior = dist.probs[0].float().cpu().numpy()
        val_f = float(rv[0].float().item())
    act_i = deterministic_argmax_probs(prior, mask)

    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
    if sel is None:
        pkt_next, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
        return pkt_next, {'seat': seat, 'forced': False, 'act_i': act_i, 'selection': None}
    after = senv.step_slot(slot_id, sel)
    pkt_next, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
    sessions[1 - seat].result(pkt_next)
    return pkt_next, {'seat': seat, 'forced': False, 'act_i': act_i, 'selection': sel, 'root_v': val_f}


def cmd_extract(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    dev = resolve_device(args.device)
    torch.set_num_threads(max(1, int(args.threads)))

    deck_ids, deck_specs = load_deck_pool(args.decks, custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    quotas = _target_strata_quotas(int(args.target_total))
    total_want = sum(quotas.values())
    per_deck_stratum_cap = {
        st: max(2, math.ceil(q / max(1, len(deck_ids))) + 2)
        for st, q in quotas.items()
    }

    with PokemonEnv(max_steps=550, max_turns=100) as cat_env:
        catalog = cat_env.catalog()
    encoder = EncoderV9(catalog)
    model, ckpt = load_v2_policy_checkpoint(Path(args.policy), encoder, device=dev)
    model.eval()

    cross_pairs = [(a, b) for i, a in enumerate(deck_ids) for b in deck_ids if i != deck_ids.index(b)]
    rng = random.Random(int(args.seed))
    rng.shuffle(cross_pairs)

    collected_by_stratum: dict[str, list[dict]] = {k: [] for k in quotas}
    deck_stratum_counts: dict[tuple[str, str], int] = {}
    games_played = 0
    max_games = max(total_want * 6, int(args.max_source_games))

    print(
        f'=== 自动抽取真实对局逆风接管盘面 ===\n'
        f'  来源策略底座: {args.policy} (update={(ckpt.get("meta") or {}).get("update")})\n'
        f'  卡组范围    : {args.decks} ({len(deck_ids)} 套) | 目标总量={total_want} 局分层={quotas}\n'
        f'  抽样约束    : 仅限完整事务起点(action边界) | 每局最多取 1 个盘面 | 不按终局胜负筛选(零幸存者偏差)',
        flush=True,
    )

    with SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=550, max_turns=100) as senv:
        while sum(len(v) for v in collected_by_stratum.values()) < total_want and games_played < max_games:
            d0, d1 = cross_pairs[games_played % len(cross_pairs)]
            game_seed = int((COMEBACK_SEED_BASE + games_played * 104729 + 17) & 0x7fffffff)
            first_seat = games_played % 2
            games_played += 1

            res_init = senv.reset_slot('extract_src', seed=game_seed, decks=[deck_specs[d0], deck_specs[d1]], first=first_seat)
            pkt = res_init['packet']
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            tids = ['ext_t0', 'ext_t1']
            senv.belief_create(tids[0], 0, own_deck_list=dl0)
            senv.belief_create(tids[1], 1, own_deck_list=dl1)
            sessions = [
                V2Session(encoder, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(encoder, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]

            candidates_in_game: list[dict] = []
            seen_turn_seat: set[tuple[int, int]] = set()
            prev_total_mons = [0, 0]

            try:
                while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
                    st = pkt['observation']['state']
                    dec = pkt['decision']
                    seat = int(pkt['player'])
                    cur_turn = int(st.get('turn', 0) or 0)
                    if st.get('phase') == 'play' and dec.get('kind') == 'action':
                        p_own = st['players'][seat]
                        p_opp = st['players'][1 - seat]
                        own_pr = len(p_own.get('prizes') or [])
                        opp_pr = len(p_opp.get('prizes') or [])
                        cur_mons = (1 if p_own.get('active') else 0) + len(p_own.get('bench') or [])
                        just_lost_mon = (prev_total_mons[seat] > cur_mons)
                        prev_total_mons[seat] = cur_mons

                        deficit = own_pr - opp_pr
                        stratum = _stratum_for_deficit(deficit)
                        n_legal_non_concede = sum(
                            1 for c in (dec.get('candidates') or [])
                            if c['action'].get('type') != 'concede'
                        )
                        learner_dk = d0 if seat == 0 else d1
                        opp_dk = d1 if seat == 0 else d0
                        if (
                            stratum is not None
                            and cur_turn >= 3
                            and n_legal_non_concede >= 2
                            and (cur_turn, seat) not in seen_turn_seat
                            and len(collected_by_stratum[stratum]) < quotas[stratum]
                            and deck_stratum_counts.get((learner_dk, stratum), 0) < per_deck_stratum_cap[stratum]
                        ):
                            seen_turn_seat.add((cur_turn, seat))
                            b0 = senv.belief_observe(tids[0], pkt) if seat == 0 else {
                                'ownPrizeExact': dict(sessions[0].memory.own_prize_exact),
                                'knownOppHand': dict(sessions[0].memory.known_opp_hand),
                                'revealedOppKeys': sorted(sessions[0].memory.revealed_opp_keys),
                            }
                            b1 = senv.belief_observe(tids[1], pkt) if seat == 1 else {
                                'ownPrizeExact': dict(sessions[1].memory.own_prize_exact),
                                'knownOppHand': dict(sessions[1].memory.known_opp_hand),
                                'revealedOppKeys': sorted(sessions[1].memory.revealed_opp_keys),
                            }
                            snap = senv.export_slot('extract_src')['snapshot']
                            candidates_in_game.append({
                                'stratum': stratum,
                                'actorSeat': seat,
                                'learnerDeck': learner_dk,
                                'opponentDeck': opp_dk,
                                'decks': [d0, d1],
                                'sourceGameSeed': game_seed,
                                'firstSeat': first_seat,
                                'turn': cur_turn,
                                'stepsElapsed': int(snap.get('steps', 0)),
                                'ownPrizesLeft': own_pr,
                                'oppPrizesLeft': opp_pr,
                                'prizeDeficit': deficit,
                                'legalActionCount': n_legal_non_concede,
                                'justLostMon': bool(just_lost_mon),
                                'oppEndgameThreat': bool(opp_pr <= 2),
                                'isToolboxDeck': bool(learner_dk in TOOLBOX_DECKS),
                                'beliefBySeat': [
                                    {
                                        'ownPrizeExact': b0.get('ownPrizeExact') or {},
                                        'knownOppHand': b0.get('knownOppHand') or {},
                                        'revealedOppKeys': list(b0.get('revealedOppKeys') or []),
                                    },
                                    {
                                        'ownPrizeExact': b1.get('ownPrizeExact') or {},
                                        'knownOppHand': b1.get('knownOppHand') or {},
                                        'revealedOppKeys': list(b1.get('revealedOppKeys') or []),
                                    },
                                ],
                                'snapshot': snap,
                            })

                    pkt, _ = _greedy_step_senv(senv, 'extract_src', pkt, sessions, tids, encoder, model, dev)
            finally:
                senv.belief_release(tids)
                senv.release_slots(['extract_src'])

            if not pkt.get('terminated') or not candidates_in_game:
                continue

            # Select at most ONE candidate from this game PRIOR to inspecting winner!
            # Prefer rarer unfilled strata (`behind_3plus` > `behind_2` > `behind_1`).
            eligible = [
                c for c in candidates_in_game
                if len(collected_by_stratum[c['stratum']]) < quotas[c['stratum']]
                and deck_stratum_counts.get((c['learnerDeck'], c['stratum']), 0) < per_deck_stratum_cap[c['stratum']]
            ]
            if not eligible:
                continue
            stratum_prio = {'behind_3plus': 3, 'behind_2': 2, 'behind_1': 1}
            max_p = max(stratum_prio[c['stratum']] for c in eligible)
            top_elig = [c for c in eligible if stratum_prio[c['stratum']] == max_p]
            picked = rng.choice(top_elig)

            # Attach original u127 outcome solely as reference metadata (not used for filtering!)
            orig_rew = float((pkt.get('rewards') or [0.0, 0.0])[picked['actorSeat']])
            picked['origU127Win'] = (1.0 if orig_rew > 0.5 else (0.0 if orig_rew < -0.5 else 0.5))

            st_k = picked['stratum']
            collected_by_stratum[st_k].append(picked)
            dk_key = (picked['learnerDeck'], st_k)
            deck_stratum_counts[dk_key] = deck_stratum_counts.get(dk_key, 0) + 1

            cur_tot = sum(len(v) for v in collected_by_stratum.values())
            if cur_tot % 25 == 0 or cur_tot == total_want:
                counts_now = {k: len(v) for k, v in collected_by_stratum.items()}
                print(
                    f'  进度 [{cur_tot:3d}/{total_want}] 已跑源对局={games_played:3d} | 分层进度={counts_now}',
                    flush=True,
                )

    # Assign stable IDs and stratified 40% dev / 60% holdout splits within each (stratum, learnerDeck)
    positions: list[dict] = []
    bucket_idx: dict[tuple[str, str], int] = {}
    for st_k in ('behind_1', 'behind_2', 'behind_3plus'):
        items = sorted(
            collected_by_stratum[st_k],
            key=lambda x: (x['learnerDeck'], x['sourceGameSeed']),
        )
        for item in items:
            bkey = (st_k, item['learnerDeck'])
            bi = bucket_idx.get(bkey, 0)
            bucket_idx[bkey] = bi + 1
            split = 'dev' if (bi % 5) in (0, 2) else 'holdout'
            pos_id = f"cb_{len(positions)+1:04d}_{st_k}_{item['learnerDeck'].replace('preset-', '')}_t{item['turn']}"
            positions.append({
                'positionId': pos_id,
                'split': split,
                **item,
            })

    orig_wins = sum(1 for p in positions if p.get('origU127Win') == 1.0)
    dev_cnt = sum(1 for p in positions if p['split'] == 'dev')
    hold_cnt = len(positions) - dev_cnt
    summary = {
        'totalPositions': len(positions),
        'devPositions': dev_cnt,
        'holdoutPositions': hold_cnt,
        'sourceGamesPlayed': games_played,
        'byStratum': {
            st_k: {
                'count': sum(1 for p in positions if p['stratum'] == st_k),
                'origU127WinRate': round(
                    sum(1 for p in positions if p['stratum'] == st_k and p.get('origU127Win') == 1.0)
                    / max(1, sum(1 for p in positions if p['stratum'] == st_k)),
                    4,
                ),
            }
            for st_k in ('behind_1', 'behind_2', 'behind_3plus')
        },
        'overallOrigU127WinRate': round(orig_wins / max(1, len(positions)), 4),
        'oppEndgameThreatCount': sum(1 for p in positions if p['oppEndgameThreat']),
        'toolboxDeckCount': sum(1 for p in positions if p['isToolboxDeck']),
    }

    out_path = Path(args.out)
    _save_dataset(out_path, {
        'mode': 'v24_comeback_positions_v1',
        'sourcePolicy': str(args.policy),
        'rulesFingerprint': catalog.get('rulesFingerprint'),
        'createdAtEpoch': int(time.time()),
        'summary': summary,
        'positions': positions,
    })
    dt = time.perf_counter() - t0
    print(
        f'\n=== 逆风盘面集抽取完成 ({dt:.1f}s) ===\n'
        f'  总盘面数: {len(positions)} (dev={dev_cnt}, holdout={hold_cnt}) | 源对局数={games_played}\n'
        f'  原 u127 自然续打基线翻盘率: {orig_wins}/{len(positions)} ({summary["overallOrigU127WinRate"]*100:.2f}%)\n'
        f'  分层明细: {summary["byStratum"]}\n'
        f'  已保存至: {out_path}',
        flush=True,
    )


def cmd_verify(args: argparse.Namespace) -> None:
    """Verify (1) exact export->load trajectory continuity and (2) strict zero-leak hidden-card permutation invariance."""
    dev = resolve_device(args.device)
    torch.set_num_threads(1)
    with PokemonEnv(max_steps=550, max_turns=100) as cat_env:
        catalog = cat_env.catalog()
    encoder = EncoderV9(catalog)
    model, _ = load_v2_policy_checkpoint(Path(args.policy), encoder, device=dev)
    model.eval()

    print('=== [1/2] 验证 SearchEnv export_slot -> load_slot 跨中盘逐动作零漂移连续性 ===', flush=True)
    with SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=550, max_turns=100) as senv:
        for t_idx, pair in enumerate([('preset-joltik', 'preset-fire'), ('preset-gardevoir', 'preset-froslass')]):
            seed = 20279001 + t_idx * 97
            pkt = senv.reset_slot('orig', seed=seed, decks=list(pair), first=t_idx % 2)['packet']
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            t_orig = ['vo0', 'vo1']
            senv.belief_create(t_orig[0], 0, own_deck_list=dl0)
            senv.belief_create(t_orig[1], 1, own_deck_list=dl1)
            sess_orig = [
                V2Session(encoder, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(encoder, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]
            mid_snap = None
            sess_clone_at_snap = None
            belief_at_snap = None

            while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
                st = pkt['observation']['state']
                if (
                    mid_snap is None
                    and st.get('phase') == 'play'
                    and pkt['decision'].get('kind') == 'action'
                    and int(st.get('turn', 0)) >= 5
                ):
                    mid_snap = senv.export_slot('orig')['snapshot']
                    sess_clone_at_snap = copy.deepcopy(sess_orig)
                    belief_at_snap = [senv.belief_export(t_orig[0]), senv.belief_export(t_orig[1])]
                    break
                pkt, _ = _greedy_step_senv(senv, 'orig', pkt, sess_orig, t_orig, encoder, model, dev)

            assert mid_snap is not None and sess_clone_at_snap is not None and belief_at_snap is not None
            # Finish original slot AND loaded snapshot slot side-by-side
            t_load = ['vl0', 'vl1']
            senv.belief_create(t_load[0], 0, own_deck_list=dl0, initial_belief=belief_at_snap[0])
            senv.belief_create(t_load[1], 1, own_deck_list=dl1, initial_belief=belief_at_snap[1])
            pkt_l = senv.load_slot('loaded', mid_snap)['packet']

            trace_orig = []
            while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
                pkt, meta = _greedy_step_senv(senv, 'orig', pkt, sess_orig, t_orig, encoder, model, dev)
                if meta and meta.get('selection') is not None:
                    trace_orig.append(meta['selection'])

            trace_load = []
            while not pkt_l.get('terminated') and not pkt_l.get('truncated') and pkt_l.get('decision') is not None:
                pkt_l, meta_l = _greedy_step_senv(senv, 'loaded', pkt_l, sess_clone_at_snap, t_load, encoder, model, dev)
                if meta_l and meta_l.get('selection') is not None:
                    trace_load.append(meta_l['selection'])

            assert trace_orig == trace_load, f'Trajectory mismatch on {pair}: {len(trace_orig)} vs {len(trace_load)}'
            assert pkt.get('rewards') == pkt_l.get('rewards'), f'Reward mismatch: {pkt.get("rewards")} vs {pkt_l.get("rewards")}'
            print(f'  ✓ 对局 #{t_idx+1} ({pair[0]} vs {pair[1]}) 中途导出->恢复后续 {len(trace_orig)} 步动作序列与终局胜负 100% 逐字一致!')
            senv.belief_release([*t_orig, *t_load])
            senv.release_slots(['orig', 'loaded'])

        print('\n=== [2/2] 验证对手未公开暗牌置换零泄露不变性 (Hidden-Info Permutation Invariance) ===', flush=True)
        positions = []
        if args.dataset and Path(args.dataset).is_file():
            positions = (_load_dataset(Path(args.dataset)).get('positions') or [])[:8]
        assert positions, 'Please pass --dataset <extracted_file> to run permutation invariance check on extracted positions'

        rng = random.Random(202799)
        max_tv_seen = 0.0
        max_feat_diff = 0.0
        for pos in positions:
            seat = int(pos['actorSeat'])
            opp = 1 - seat
            snap_a = copy.deepcopy(pos['snapshot'])
            snap_b = copy.deepcopy(pos['snapshot'])

            # Randomly permute all hidden zones of opponent (hand + deck + prizes) when knownOppHand is empty,
            # or permute opponent deck + prizes unconditionally!
            p_opp_b = snap_b['gameState']['players'][opp]
            known_opp_h = (pos['beliefBySeat'][seat].get('knownOppHand') or {})
            if not known_opp_h:
                pool = list(p_opp_b['hand']) + list(p_opp_b['deck']) + list(p_opp_b['prizes'])
                rng.shuffle(pool)
                nh, nd = len(p_opp_b['hand']), len(p_opp_b['deck'])
                p_opp_b['hand'] = pool[:nh]
                p_opp_b['deck'] = pool[nh:nh + nd]
                p_opp_b['prizes'] = pool[nh + nd:]
            else:
                pool = list(p_opp_b['deck']) + list(p_opp_b['prizes'])
                rng.shuffle(pool)
                nd = len(p_opp_b['deck'])
                p_opp_b['deck'] = pool[:nd]
                p_opp_b['prizes'] = pool[nd:]

            pkt_a = senv.load_slot('perm_a', snap_a)['packet']
            pkt_b = senv.load_slot('perm_b', snap_b)['packet']
            dl_own = pkt_a['observation']['state']['players'][seat].get('deckList')

            sa = V2Session(encoder, seat, SIM_SESSION_DEFAULTS, own_deck_list=dl_own)
            sb = V2Session(encoder, seat, SIM_SESSION_DEFAULTS, own_deck_list=dl_own)
            sa.memory.sync_from_belief(pos['beliefBySeat'][seat])
            sb.memory.sync_from_belief(pos['beliefBySeat'][seat])

            enc_a, _ = sa.prepare(pkt_a)
            enc_b, _ = sb.prepare(pkt_b)
            ba = collate_v9([enc_a], dev)
            bb = collate_v9([enc_b], dev)
            for k in ba:
                if torch.is_tensor(ba[k]):
                    diff = float((ba[k].float() - bb[k].float()).abs().max().item())
                    max_feat_diff = max(max_feat_diff, diff)
                    assert diff == 0.0, f'Hidden leak in tensor {k} on {pos["positionId"]}: diff={diff}'
            with torch.no_grad():
                pa = model(ba)[0].probs[0].float().cpu().numpy()
                pb = model(bb)[0].probs[0].float().cpu().numpy()
            tv = 0.5 * float(np.abs(pa - pb).sum())
            max_tv_seen = max(max_tv_seen, tv)
            assert tv == 0.0, f'Policy probability leak on {pos["positionId"]}: TV={tv}'
            senv.release_slots(['perm_a', 'perm_b'])

        print(f'  ✓ 已核验 {len(positions)} 个逆风盘面：置换对手暗牌后张量最大误差={max_feat_diff:.1e} | 策略概率 TV={max_tv_seen:.1e} (严格零泄露!)')


_CW_SENV: SearchEnv | None = None
_CW_OPP_POL = None
_CW_ENC: EncoderV9 | None = None
_CW_DEV: str = 'cpu'
_CW_ARMS: dict = {}


def _init_comeback_worker(
    base_policy_path: str,
    cand_policy_path: str | None,
    value_path: str,
    arm_keys: list[str],
    dev_str: str,
    step_budget_ms: float,
    endgame_budget_ms: float,
    max_steps: int,
    max_turns: int,
):
    global _CW_SENV, _CW_OPP_POL, _CW_ENC, _CW_DEV, _CW_ARMS
    torch.set_num_threads(1)
    _CW_DEV = resolve_device(dev_str)
    with PokemonEnv(max_steps=max_steps, max_turns=max_turns) as cat_env:
        catalog = cat_env.catalog()
    _CW_ENC = EncoderV9(catalog)

    base_pol, _ = load_v2_policy_checkpoint(Path(base_policy_path), _CW_ENC, device=_CW_DEV)
    base_pol.eval()
    _CW_OPP_POL = base_pol

    cand_pol = base_pol
    if cand_policy_path:
        cand_pol, _ = load_v2_policy_checkpoint(Path(cand_policy_path), _CW_ENC, device=_CW_DEV)
        cand_pol.eval()

    val_net, _ = load_v2_value_checkpoint(Path(value_path), _CW_ENC, device=_CW_DEV)
    val_net.eval()
    r2_val_fn = lambda b: val_net.predict_value(b, beta_normal=0.03, beta_behind=0.18)

    _CW_SENV = SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=max_steps, max_turns=max_turns)
    atexit.register(_CW_SENV.close)

    cfg_map = make_search_configs(step_budget_ms, endgame_budget_ms)
    _CW_ARMS = {}
    for ak in arm_keys:
        use_pol = base_pol
        cfg_key = ak
        if ak == 'cand_raw':
            use_pol = cand_pol
            cfg_key = 'A_raw'
        elif ak == 'cand_v24_halving':
            use_pol = cand_pol
            cfg_key = 'F_v24_halving'
        scfg, vmode = cfg_map[cfg_key]
        if scfg is None:
            _CW_ARMS[ak] = (use_pol, None)
        else:
            vfn = r2_val_fn if vmode == 'r2_val' else None
            _CW_ARMS[ak] = (use_pol, GumbelISSearcher(_CW_ENC, use_pol, _CW_DEV, scfg, value_eval_fn=vfn))


def _play_one_comeback_arm(arm_key: str, pos: dict) -> dict:
    assert _CW_SENV is not None and _CW_ENC is not None and _CW_OPP_POL is not None
    senv = _CW_SENV
    enc_v9 = _CW_ENC
    pol, searcher = _CW_ARMS[arm_key]
    opp_pol = _CW_OPP_POL

    cand_seat = int(pos['actorSeat'])
    init_own_prizes = int(pos['ownPrizesLeft'])
    slot_id = f"cb_{pos['positionId']}_{arm_key}"
    # Use deterministic per-position RNG seed so ALL arms share identical future deck draws!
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

    cand_tid = None
    if searcher is not None:
        cand_tid = f"trk_{slot_id}"
        senv.belief_create(
            cand_tid,
            cand_seat,
            own_deck_list=(dl0 if cand_seat == 0 else dl1),
            initial_belief=beliefs[cand_seat],
        )

    tx_roots = [None, None]
    plan_next = [None, None]
    plan_ch = [None, None]
    step_n = 0
    ms_list: list[float] = []
    n_multi = n_searched = n_flipped = n_timeouts = 0

    try:
        while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
            seat = int(pkt['player'])
            sess = sessions[seat]
            is_cand = (seat == cand_seat)
            if is_cand and searcher is not None and cand_tid:
                js_b = senv.belief_observe(cand_tid, pkt)
                sess.memory.sync_from_belief(js_b)

            forced = sess.forced_request(pkt)
            if forced is not None:
                prev_p = pkt
                pkt = senv.step_slot(slot_id, forced)
                for s in sessions:
                    s.result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, forced, pkt, seat)
                continue

            enc, fb = sess.prepare(pkt)
            if fb['stop']:
                pkt = {**pkt, 'truncated': True, 'info': {**(pkt.get('info') or {}), 'reason': 'policy_loop'}}
                break

            step_n += 1
            t_step = time.perf_counter()
            mask = np.asarray(enc.mask, dtype=bool)
            batch = collate_v9([enc], _CW_DEV)
            cur_model = pol if is_cand else opp_pol
            with torch.no_grad():
                dist, rv = cur_model(batch)
                prior = dist.probs[0].float().cpu().numpy()
                root_v = float(rv[0].float().item())

            d_kind = (pkt.get('decision') or {}).get('kind')
            act_i = None
            val_f = root_v
            if is_cand and d_kind == 'choice' and plan_ch[seat]:
                m_tok, rem = match_planned_choice_token(pkt, sess.controller, enc, plan_ch[seat])
                if m_tok is not None:
                    act_i = int(m_tok)
                    plan_ch[seat] = rem

            searched_this = False
            flipped_this = False
            to_this = False
            if act_i is None:
                if (not is_cand) or searcher is None or int(mask.sum()) <= 1:
                    act_i = deterministic_argmax_probs(prior, mask)
                    plan_next[seat] = None
                    plan_ch[seat] = None
                else:
                    sres = searcher.search_one(SearchRequest(
                        game_id=pos['positionId'],
                        packet=pkt,
                        encoded=enc,
                        prior_probs=prior,
                        root_value=root_v,
                        search_env=senv,
                        seed=int((takeover_rng_seed + step_n * 131 + seat * 17) & 0xffffffff),
                        tracker_id=cand_tid,
                        session_history=sess.history,
                        controller=sess.controller,
                        tx_root=tx_roots[seat],
                        planned_action_sig=plan_next[seat],
                        public_memory=sess.memory,
                    ))
                    act_i = int(sres.action_index)
                    val_f = float(sres.search_value)
                    plan_next[seat] = sres.planned_next_action_sig
                    plan_ch[seat] = list(sres.planned_choice_option_sigs) if sres.planned_choice_option_sigs else None
                    searched_this = bool(sres.searched)
                    flipped_this = bool(sres.searched and sres.flipped_top1)
                    to_this = bool(sres.timed_out)

            dt_ms = (time.perf_counter() - t_step) * 1000.0
            if is_cand:
                ms_list.append(dt_ms)
                if int(mask.sum()) > 1:
                    n_multi += 1
                if searched_this:
                    n_searched += 1
                if flipped_this:
                    n_flipped += 1
                if to_this:
                    n_timeouts += 1

            ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                prev_p = pkt
                after = senv.step_slot(slot_id, sel)
                pkt, _ = sess.finish_step(prev_p, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, sel, pkt, seat)
    finally:
        if cand_tid is not None:
            senv.belief_release([cand_tid])
        senv.release_slots([slot_id])

    term = bool(pkt.get('terminated'))
    rew = float((pkt.get('rewards') or [0.0, 0.0])[cand_seat]) if term else 0.0
    win_val = (1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)) if term else None
    end_players = ((pkt.get('observation') or {}).get('state') or {}).get('players') or []
    end_own_pr = len(end_players[cand_seat].get('prizes') or []) if cand_seat < len(end_players) else init_own_prizes
    prizes_taken_after = max(0, init_own_prizes - end_own_pr)
    zero_prize_loss = bool(win_val == 0.0 and prizes_taken_after == 0)

    return {
        'term': term,
        'win': win_val,
        'prizesTakenAfter': prizes_taken_after,
        'zeroPrizeLoss': zero_prize_loss,
        'decisions': len(ms_list),
        'multi_legal': n_multi,
        'searched': n_searched,
        'flipped': n_flipped,
        'timeouts': n_timeouts,
        'ms_samples': ms_list,
    }


def _run_comeback_chunk(args: tuple[int, list[str], list[dict]]) -> tuple[int, dict[str, dict[str, dict]]]:
    c_idx, arm_keys, chunk_pos = args
    out: dict[str, dict[str, dict]] = {ak: {} for ak in arm_keys}
    for pos in chunk_pos:
        pid = pos['positionId']
        for ak in arm_keys:
            out[ak][pid] = _play_one_comeback_arm(ak, pos)
    return c_idx, out


def cmd_eval(args: argparse.Namespace) -> None:
    ds = _load_dataset(Path(args.dataset))
    all_pos = ds.get('positions') or []
    if args.split in ('dev', 'holdout'):
        positions = [p for p in all_pos if p.get('split') == args.split]
    else:
        positions = list(all_pos)
    if args.limit and int(args.limit) > 0:
        positions = positions[: int(args.limit)]
    assert positions, f'No positions matched split={args.split!r}'

    arm_keys = [x.strip() for x in args.arms.split(',') if x.strip()]
    csize = max(1, int(args.chunk_size))
    chunks = [(idx, arm_keys, positions[i:i + csize]) for idx, i in enumerate(range(0, len(positions), csize))]
    n_workers = max(1, min(int(args.workers), len(chunks)))

    print(
        f'=== 真实逆风中盘接管严格配对评测 ===\n'
        f'  盘面数据集: {args.dataset} (split={args.split}, N={len(positions)} 独立逆风盘面)\n'
        f'  基线与对手: {args.policy} (候选策略={args.candidate_policy or "同基线"})\n'
        f'  评测实验组: {arm_keys} | 单步预算={args.step_budget_ms:.0f}ms / 残局={args.endgame_budget_ms:.0f}ms | workers={n_workers}',
        flush=True,
    )

    t0 = time.perf_counter()
    merged: dict[str, dict[str, dict]] = {ak: {} for ak in arm_keys}
    done_n = 0
    ctx = mp.get_context('spawn')

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_comeback_worker,
        initargs=(
            args.policy, args.candidate_policy, args.value, arm_keys,
            args.device, args.step_budget_ms, args.endgame_budget_ms, 550, 100,
        ),
    ) as ex:
        futs = [ex.submit(_run_comeback_chunk, ch) for ch in chunks]
        for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, part = fut.result()
            k0 = arm_keys[0]
            for ak in arm_keys:
                merged[ak].update(part[ak])
            done_n += len(part[k0])
            elapsed = time.perf_counter() - t0
            rem = (len(positions) - done_n) / max(1e-6, done_n / max(1e-6, elapsed))
            print(
                f'  进度 [{idx_done:2d}/{len(chunks):2d}] 已完成逆风盘面 {done_n:3d}/{len(positions)} '
                f'({done_n/len(positions)*100:5.1f}%) | 预计剩余={rem/60.0:4.1f}m',
                flush=True,
            )

    tot_sec = time.perf_counter() - t0
    print(f'\n==================== 表 1：逆风中盘接管总翻盘率与延迟统计 (总耗时 {tot_sec:.1f}s) ====================')
    print(
        f"  {'实验组':20s} | {'逆风翻盘胜率':17s} | {'零拿奖溃败率':13s} | "
        f"{'触发搜索':9s} | {'超时率(次数)':15s} | {'均时/P50/P95'}"
    )
    print('  ' + '-' * 108)

    arm_summaries: dict[str, dict] = {}
    for ak in arm_keys:
        wins = tot = zloss = tot_multi = tot_srch = tot_flip = tot_to = 0
        all_ms = []
        for pos in positions:
            r = merged[ak][pos['positionId']]
            if r['win'] is not None:
                tot += 1
                wins += (1 if r['win'] == 1.0 else 0)
                zloss += (1 if r['zeroPrizeLoss'] else 0)
            tot_multi += r['multi_legal']
            tot_srch += r['searched']
            tot_flip += r['flipped']
            tot_to += r['timeouts']
            all_ms.extend(r['ms_samples'])
        ms_arr = np.asarray(all_ms, dtype=np.float64) if all_ms else np.zeros(1)
        wr = wins / max(1, tot)
        zr = zloss / max(1, tot)
        sr_rate = tot_srch / max(1, tot_multi)
        to_rate = tot_to / max(1, tot_srch)
        mean_ms = float(ms_arr.mean())
        p50_ms = float(np.percentile(ms_arr, 50))
        p95_ms = float(np.percentile(ms_arr, 95))
        arm_summaries[ak] = {
            'wins': wins, 'terminated': tot, 'comebackWinRate': round(wr, 4),
            'zeroPrizeLossRate': round(zr, 4), 'searchedDecisions': tot_srch,
            'flippedDecisions': tot_flip, 'timeouts': tot_to,
            'timeoutRate': round(to_rate, 4), 'meanMs': round(mean_ms, 1),
            'p50Ms': round(p50_ms, 1), 'p95Ms': round(p95_ms, 1),
        }
        print(
            f"  {ak:20s} | {wins:3d}/{tot:3d} ({wr*100:5.2f}%) | {zloss:3d}/{tot:3d}({zr*100:4.1f}%) | "
            f"{sr_rate*100:7.1f}% | {to_rate*100:5.1f}% (to={tot_to:3d}) | {mean_ms:5.0f}/{p50_ms:4.0f}/{p95_ms:5.0f}ms"
        )

    base_arm = 'A_raw' if 'A_raw' in merged else arm_keys[0]
    transitions: dict[str, dict] = {}
    if len(arm_keys) >= 2:
        print(f'\n==================== 表 2：相对基准 [{base_arm}] 逆风翻盘配对转移表 ====================')
        for ak in arm_keys:
            if ak == base_arm:
                continue
            a = b = c = d = 0
            diffs = []
            for pos in positions:
                pid = pos['positionId']
                ro, rn = merged[base_arm][pid], merged[ak][pid]
                if ro['win'] not in (0.0, 1.0) or rn['win'] not in (0.0, 1.0):
                    continue
                ow, nw = (ro['win'] == 1.0), (rn['win'] == 1.0)
                diffs.append(float(rn['win']) - float(ro['win']))
                if ow and nw:
                    a += 1
                elif ow and not nw:
                    b += 1
                elif not ow and nw:
                    c += 1
                else:
                    d += 1
            n = a + b + c + d
            _, ci95 = _bootstrap_ci95(diffs)
            mp_val = exact_mcnemar_p(b, c)
            transitions[f'{base_arm}_to_{ak}'] = {
                'N': n, 'a': a, 'b': b, 'c': c, 'd': d,
                'netWins': c - b, 'deltaJ': round((c - b) / max(1, n), 4),
                'mcnemarP': round(mp_val, 4), 'ci95': [round(ci95[0], 4), round(ci95[1], 4)],
            }
            print(
                f"  [{base_arm} -> {ak:18s}] N={n:3d} | a(稳翻)={a:2d} b(丢翻盘)={b:2d} c(新逆转)={c:2d} d(仍败)={d:3d} | "
                f"ΔJ={c-b:+3d}/{n:3d} ({(c-b)/max(1,n)*100:+5.2f}%) | McNemar p={mp_val:.4f} | 95%CI=[{ci95[0]*100:+5.2f}%, {ci95[1]*100:+5.2f}%]"
            )

    cmp_pairs = [
        ('B_cur_search', 'C_wide_search', '加宽搜索 vs 旧默认窄搜 (C_wide vs B_cur)'),
        ('B_cur_search', 'F_v24_halving', 'V2.4逐次减半 vs 旧默认窄搜 (F_halving vs B_cur)'),
        ('C_wide_search', 'F_v24_halving', 'V2.4逐次减半 vs 均匀宽搜 (F_halving vs C_wide)'),
        ('F_v24_halving', 'G_v24_halving_dual', '双估值融合 vs 单一R2估值 (G_dual vs F_halving)'),
    ]
    printed_ab = False
    for k_old, k_new, desc in cmp_pairs:
        if k_old in merged and k_new in merged:
            if not printed_ab:
                print('\n==================== 表 2B：逆风接管搜索组件单变量配对消融 ====================')
                printed_ab = True
            a = b = c = d = 0
            diffs = []
            for pos in positions:
                pid = pos['positionId']
                ro, rn = merged[k_old][pid], merged[k_new][pid]
                if ro['win'] not in (0.0, 1.0) or rn['win'] not in (0.0, 1.0):
                    continue
                ow, nw = (ro['win'] == 1.0), (rn['win'] == 1.0)
                diffs.append(float(rn['win']) - float(ro['win']))
                if ow and nw:
                    a += 1
                elif ow and not nw:
                    b += 1
                elif not ow and nw:
                    c += 1
                else:
                    d += 1
            n = a + b + c + d
            _, ci95 = _bootstrap_ci95(diffs)
            mp_val = exact_mcnemar_p(b, c)
            transitions[f'{k_old}_to_{k_new}'] = {
                'N': n, 'a': a, 'b': b, 'c': c, 'd': d,
                'netWins': c - b, 'deltaJ': round((c - b) / max(1, n), 4),
                'mcnemarP': round(mp_val, 4), 'ci95': [round(ci95[0], 4), round(ci95[1], 4)],
            }
            print(
                f"  {desc:46s} | ΔJ={c-b:+3d}/{n:3d} ({(c-b)/max(1,n)*100:+5.2f}%) | "
                f"b={b:2d} c={c:2d} | McNemar p={mp_val:.4f} | 95%CI=[{ci95[0]*100:+5.2f}%, {ci95[1]*100:+5.2f}%]"
            )

    print('\n==================== 表 3：按奖赏卡落后幅度分层翻盘率 ====================')
    hdr = f"  {'落后分层':24s} | " + ' | '.join(f'{ak:>18s}' for ak in arm_keys)
    print(hdr)
    print('  ' + '-' * len(hdr))
    strata_defs = [
        ('落后 1 奖 (behind_1)', lambda p: p['stratum'] == 'behind_1'),
        ('落后 2 奖 (behind_2)', lambda p: p['stratum'] == 'behind_2'),
        ('落后 >=3 奖 (behind_3+)', lambda p: p['stratum'] == 'behind_3plus'),
        ('对手剩1-2奖生死局', lambda p: bool(p.get('oppEndgameThreat'))),
        ('四套工具箱/组合卡组', lambda p: bool(p.get('isToolboxDeck'))),
    ]
    for s_lbl, pred in strata_defs:
        sub = [p for p in positions if pred(p)]
        if not sub:
            continue
        cols = []
        for ak in arm_keys:
            w = sum(1 for p in sub if merged[ak][p['positionId']]['win'] == 1.0)
            t = sum(1 for p in sub if merged[ak][p['positionId']]['win'] is not None)
            cols.append(f"{w:2d}/{t:3d}({w/max(1,t)*100:5.1f}%)")
        print(f"  {s_lbl:24s} | " + ' | '.join(f'{c:>18s}' for c in cols))

    if args.out:
        atomic_write_json(Path(args.out), {
            'mode': 'v24_comeback_takeover_eval_report',
            'dataset': str(args.dataset),
            'split': args.split,
            'numPositions': len(positions),
            'elapsedSeconds': round(tot_sec, 2),
            'armSummaries': arm_summaries,
            'transitions': transitions,
        })
        print(f'\n[已保存逆风接管配对评测报告至 {args.out}]', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='Automatic Mid-Game Comeback Position Extractor & Takeover Evaluator')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_ext = sub.add_parser('extract', help='Extract stratified mid-game comeback positions from frozen self-play')
    p_ext.add_argument('--policy', default='models/v2-full-r3/ppo-v23/selected_best.pt')
    p_ext.add_argument('--decks', default='all11')
    p_ext.add_argument('--target-total', type=int, default=200)
    p_ext.add_argument('--max-source-games', type=int, default=1600)
    p_ext.add_argument('--seed', type=int, default=202701)
    p_ext.add_argument('--device', default='cpu')
    p_ext.add_argument('--threads', type=int, default=2)
    p_ext.add_argument('--out', default='training/v2/data/comeback_200.json.gz')

    p_ver = sub.add_parser('verify', help='Verify exact snapshot continuity and zero-leak hidden-card permutation invariance')
    p_ver.add_argument('--policy', default='models/v2-full-r3/ppo-v23/selected_best.pt')
    p_ver.add_argument('--dataset', default='training/v2/data/comeback_200.json.gz')
    p_ver.add_argument('--device', default='cpu')

    p_ev = sub.add_parser('eval', help='Run paired mid-game comeback takeover benchmark across arms')
    p_ev.add_argument('--dataset', default='training/v2/data/comeback_200.json.gz')
    p_ev.add_argument('--split', default='all', choices=['all', 'dev', 'holdout'])
    p_ev.add_argument('--limit', type=int, default=0)
    p_ev.add_argument('--policy', default='models/v2-full-r3/ppo-v23/selected_best.pt')
    p_ev.add_argument('--candidate-policy', default=None)
    p_ev.add_argument('--value', default='models/v2-full-r2/value-selected/best.pt')
    p_ev.add_argument('--arms', default='A_raw,B_cur_search,C_wide_search,F_v24_halving,G_v24_halving_dual')
    p_ev.add_argument('--step-budget-ms', type=float, default=1600.0)
    p_ev.add_argument('--endgame-budget-ms', type=float, default=3600.0)
    p_ev.add_argument('--workers', type=int, default=4)
    p_ev.add_argument('--chunk-size', type=int, default=4)
    p_ev.add_argument('--device', default='auto')
    p_ev.add_argument('--out', default='')

    args = ap.parse_args()
    if args.cmd == 'extract':
        cmd_extract(args)
    elif args.cmd == 'verify':
        cmd_verify(args)
    elif args.cmd == 'eval':
        cmd_eval(args)


if __name__ == '__main__':
    main()
