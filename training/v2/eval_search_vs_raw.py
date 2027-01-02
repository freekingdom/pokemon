"""Paired Full-Game Evaluation: `u127` Bare Policy vs IS-MCTS Search Configurations.

Fixes the opponent as `u127` Bare Policy (no search) on the symmetric paired deal schedule
(`Seed C` core: default 280 games = 88 mirror + 192 cross across all 11 preset decks,
seat-swapped on every deal so inherent deck matchups cancel out to 50.0%).

Evaluates 5 experimental arms on the EXACT SAME deals:
  - `A_raw`           : `u127` bare policy (search OFF, no ValueNet)
  - `B_cur_search`    : `u127` + current production IS-MCTS (`top_k=3, choice_top_k=3, deck_top_k=3, h=2, w=3`) + `R2 StandaloneValueNetV2`
  - `C_wide_search`   : `u127` + widened candidate search (`top_k=5, choice_top_k=6, deck_top_k=8, skip=0.96..0.98`) + `R2 StandaloneValueNetV2`
  - `D_deep_search`   : `u127` + deeper/more-world search (`worlds=5, turn_horizon=3, max_sim_steps=84`) + `R2 StandaloneValueNetV2`
  - `E_online_critic` : `u127` + current production IS-MCTS + `u127` online `model.critic` (ablating `R2 StandaloneValueNetV2`)

Reports:
  1. Overall / mirror / cross win rates, per-decision latency (mean / P50 / P95 ms), search trigger rate, and top-1 flip rate.
  2. Per-game 2x2 transition tables `(a=kept win, b=search broke a raw win!, c=search rescued a raw loss!, d=still lost)`
     with exact two-sided McNemar p-values and cluster-bootstrap 95% CIs.
  3. Head-to-head paired ablation diffs (`C_wide - B_cur`, `D_deep - B_cur`, `B_cur - E_online_critic`).
  4. Per-deck search gain breakdown across all 11 preset decks.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    deterministic_argmax_probs,
    make_v24_halving_search_config,
    match_planned_choice_token,
)
from training.v2.architectures_v2 import load_v2_policy_checkpoint, load_v2_value_checkpoint
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    SIM_SESSION_DEFAULTS,
    V2Session,
    atomic_write_json,
    resolve_device,
)
from training.v2.encoding_v9 import EncoderV9, collate_v9
from training.v2.eval_c0_transfer import (
    SEED_C_TOP_SEEDS,
    build_seed_set_c_schedule,
    cluster_bootstrap_delta,
    compute_single_summary,
    exact_mcnemar_p,
)
from training.v2.eval_v2 import _advance_tx_root


def make_search_configs(step_budget_ms: float, endgame_budget_ms: float) -> dict[str, tuple[SearchConfig | None, str]]:
    """Return `{arm_key: (SearchConfig | None, value_mode)}` where `value_mode in ('none', 'r2_val', 'online_critic')`."""
    base_cur = SearchConfig(
        worlds=3, top_k=3, turn_horizon=2, max_sim_steps=64,
        skip_prior_threshold=0.85, always_include_attack_and_end=True,
        search_choices=True, choice_scope='board_hand_deck',
        choice_top_k=3, choice_skip_prior_threshold=0.85,
        deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
        search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70,
        ply3_skip_prior_threshold=0.65, ply2_include_attack=True, ply2_on_choices=True,
        max_deep_splits_per_world=4, q_scale=3.0,
        step_time_budget_ms=step_budget_ms,
        endgame_time_budget_ms=endgame_budget_ms,
    )

    wide_cfg = copy.deepcopy(base_cur)
    wide_cfg.top_k = 5
    wide_cfg.choice_top_k = 6
    wide_cfg.deck_search_choice_top_k = 8
    wide_cfg.skip_prior_threshold = 0.96
    wide_cfg.choice_skip_prior_threshold = 0.97
    wide_cfg.deck_search_skip_prior_threshold = 0.98
    wide_cfg.hand_discard_skip_prior_threshold = 0.99

    deep_cfg = copy.deepcopy(base_cur)
    deep_cfg.worlds = 5
    deep_cfg.turn_horizon = 3
    deep_cfg.max_sim_steps = 84
    deep_cfg.max_deep_splits_per_world = 6

    v24_halving_cfg = make_v24_halving_search_config(
        step_time_budget_ms=step_budget_ms,
        endgame_time_budget_ms=endgame_budget_ms,
        blend_online_critic_weight=0.0,
    )
    v24_halving_dual_cfg = make_v24_halving_search_config(
        step_time_budget_ms=step_budget_ms,
        endgame_time_budget_ms=endgame_budget_ms,
        blend_online_critic_weight=0.25,
    )

    return {
        'A_raw': (None, 'none'),
        'B_cur_search': (base_cur, 'r2_val'),
        'C_wide_search': (wide_cfg, 'r2_val'),
        'D_deep_search': (deep_cfg, 'r2_val'),
        'E_online_critic': (copy.deepcopy(base_cur), 'online_critic'),
        'F_v24_halving': (v24_halving_cfg, 'r2_val'),
        'G_v24_halving_dual': (v24_halving_dual_cfg, 'r2_val'),
    }


class _SharedV2ArmAgent:
    """Lightweight agent sharing one `EncoderV9` + `Policy` + `SearchEnv` across experimental arms."""

    def __init__(self, encoder: EncoderV9, policy, device: str, searcher: GumbelISSearcher | None, search_env: SearchEnv | None):
        self.version = 'v2'
        self.encoder = encoder
        self.policy = policy
        self.device = device
        self.searcher = searcher
        self.search_env = search_env

    def new_session(self, seat: int, own_deck_list: dict | None):
        return V2Session(self.encoder, seat, SIM_SESSION_DEFAULTS, own_deck_list=own_deck_list)

    def select_action(self, *, pkt: dict, enc, sess, tracker_id: str | None, tx_root: dict | None,
                      planned_next_sig: str | None, planned_choice_sigs: list | None, seed: int) -> tuple[int, float, str | None, list | None, dict]:
        t0 = time.perf_counter()
        mask = np.asarray(enc.mask, dtype=bool)
        batch = collate_v9([enc], self.device)
        with torch.no_grad():
            dist, rv = self.policy(batch)
            prior = dist.probs[0].float().cpu().numpy()
            root_v = float(rv.float().item())

        d_kind = (pkt.get('decision') or {}).get('kind')
        if d_kind == 'choice' and planned_choice_sigs:
            m_tok, rem = match_planned_choice_token(pkt, sess.controller, enc, planned_choice_sigs)
            if m_tok is not None:
                dt = (time.perf_counter() - t0) * 1000.0
                return int(m_tok), root_v, planned_next_sig, rem, {'ms': dt, 'multi_legal': int(mask.sum()) > 1, 'searched': False, 'flipped': False, 'timeout': False}

        if self.searcher is None or self.search_env is None or int(mask.sum()) <= 1:
            act_i = deterministic_argmax_probs(prior, mask)
            dt = (time.perf_counter() - t0) * 1000.0
            return act_i, root_v, None, None, {'ms': dt, 'multi_legal': int(mask.sum()) > 1, 'searched': False, 'flipped': False, 'timeout': False}

        res = self.searcher.search_one(SearchRequest(
            game_id='s_eval',
            packet=pkt,
            encoded=enc,
            prior_probs=prior,
            root_value=root_v,
            search_env=self.search_env,
            seed=seed,
            tracker_id=tracker_id,
            session_history=sess.history,
            controller=sess.controller,
            tx_root=tx_root,
            planned_action_sig=planned_next_sig,
            public_memory=sess.memory,
        ))
        dt = (time.perf_counter() - t0) * 1000.0
        return (
            int(res.action_index),
            float(res.search_value),
            res.planned_next_action_sig,
            list(res.planned_choice_option_sigs) if res.planned_choice_option_sigs else None,
            {
                'ms': dt,
                'multi_legal': True,
                'searched': bool(res.searched),
                'flipped': bool(res.searched and res.flipped_top1),
                'timeout': bool(res.timed_out),
            },
        )


_W_ENV: PokemonEnv | None = None
_W_SENV: SearchEnv | None = None
_W_OPP: _SharedV2ArmAgent | None = None
_W_ARMS: dict[str, _SharedV2ArmAgent] = {}
_W_DECK_SPECS: dict = {}


def _init_worker(
    policy_path: str,
    value_path: str,
    arm_keys: list[str],
    deck_specs: dict,
    dev_str: str,
    step_budget_ms: float,
    endgame_budget_ms: float,
    max_steps: int,
    max_turns: int,
):
    global _W_ENV, _W_SENV, _W_OPP, _W_ARMS, _W_DECK_SPECS
    torch.set_num_threads(1)
    dev = resolve_device(dev_str)
    _W_ENV = PokemonEnv(max_steps=max_steps, max_turns=max_turns)
    atexit.register(_W_ENV.close)
    catalog = _W_ENV.catalog()
    enc = EncoderV9(catalog)
    pol, _ = load_v2_policy_checkpoint(Path(policy_path), enc, device=dev)
    pol.eval()

    val_net, _ = load_v2_value_checkpoint(Path(value_path), enc, device=dev)
    val_net.eval()
    r2_val_fn = lambda b: val_net.predict_value(b, beta_normal=0.03, beta_behind=0.18)

    _W_SENV = SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=max_steps, max_turns=max_turns)
    atexit.register(_W_SENV.close)

    _W_DECK_SPECS = deck_specs
    _W_OPP = _SharedV2ArmAgent(enc, pol, dev, searcher=None, search_env=None)

    cfg_map = make_search_configs(step_budget_ms, endgame_budget_ms)
    _W_ARMS = {}
    for ak in arm_keys:
        scfg, vmode = cfg_map[ak]
        if scfg is None:
            _W_ARMS[ak] = _SharedV2ArmAgent(enc, pol, dev, searcher=None, search_env=None)
        else:
            vfn = r2_val_fn if vmode == 'r2_val' else None
            srch = GumbelISSearcher(enc, pol, dev, scfg, value_eval_fn=vfn)
            _W_ARMS[ak] = _SharedV2ArmAgent(enc, pol, dev, searcher=srch, search_env=_W_SENV)


def _play_one_arm_game(arm_key: str, g: dict) -> dict:
    assert _W_ENV is not None and _W_OPP is not None
    env = _W_ENV
    cand = _W_ARMS[arm_key]
    opp = _W_OPP
    use_cand_search = cand.searcher is not None and cand.search_env is not None

    cand_seat = int(g['cand_seat'])
    game_seed = int(g['game_seed'])
    pkt = env.reset(seed=game_seed, decks=[_W_DECK_SPECS[g['deck0']], _W_DECK_SPECS[g['deck1']]], first=0)
    agents = [opp, opp]
    agents[cand_seat] = cand
    agents[1 - cand_seat] = opp
    dl0 = pkt['observation']['state']['players'][0].get('deckList')
    dl1 = pkt['observation']['state']['players'][1].get('deckList')
    sessions = [agents[0].new_session(0, dl0), agents[1].new_session(1, dl1)]

    cand_tid = None
    if use_cand_search:
        cand_tid = f"{arm_key}_{g['gid']}_cs{cand_seat}"
        cand.search_env.belief_create(cand_tid, cand_seat, dl0 if cand_seat == 0 else dl1)

    tx_roots = [None, None]
    plan_next = [None, None]
    plan_ch = [None, None]
    step_n = 0

    cand_ms_list: list[float] = []
    n_multi = 0
    n_searched = 0
    n_flipped = 0
    n_timeouts = 0

    try:
        while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
            seat = int(pkt['player'])
            ag = agents[seat]
            sess = sessions[seat]
            if seat == cand_seat and use_cand_search and cand_tid:
                js_b = cand.search_env.belief_observe(cand_tid, pkt)
                sess.memory.sync_from_belief(js_b)

            forced = sess.forced_request(pkt)
            if forced is not None:
                prev_p = pkt
                pkt = env.step(forced)
                for s in sessions:
                    s.result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, forced, pkt, seat)
                continue

            enc, fb = sess.prepare(pkt)
            if fb['stop']:
                pkt = env.truncate('policy_loop')
                break
            step_n += 1
            act_i, val_f, p_next, p_ch, st_meta = ag.select_action(
                pkt=pkt,
                enc=enc,
                sess=sess,
                tracker_id=(cand_tid if seat == cand_seat else None),
                tx_root=tx_roots[seat],
                planned_next_sig=plan_next[seat],
                planned_choice_sigs=plan_ch[seat],
                seed=int((game_seed + step_n * 131 + seat * 17) & 0xffffffff),
            )
            if seat == cand_seat:
                cand_ms_list.append(float(st_meta['ms']))
                if st_meta['multi_legal']:
                    n_multi += 1
                if st_meta['searched']:
                    n_searched += 1
                if st_meta['flipped']:
                    n_flipped += 1
                if st_meta['timeout']:
                    n_timeouts += 1

            plan_next[seat] = p_next
            plan_ch[seat] = p_ch
            ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                prev_p = pkt
                after = env.step(sel)
                pkt, _ = sess.finish_step(prev_p, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, sel, pkt, seat)
    finally:
        if use_cand_search and cand_tid is not None:
            cand.search_env.belief_release([cand_tid])

    term = bool(pkt.get('terminated'))
    rew = float((pkt.get('rewards') or [0.0, 0.0])[cand_seat]) if term else 0.0
    info = pkt.get('info') or {}
    loop_t = (not term) and ((info.get('reason') or info.get('truncationReason')) == 'policy_loop')
    win_val = (1.0 if rew > 0.5 else (0.0 if rew < -0.5 else 0.5)) if term else None

    return {
        'term': term,
        'win': win_val,
        'loop': bool(loop_t),
        'decisions': len(cand_ms_list),
        'multi_legal': n_multi,
        'searched': n_searched,
        'flipped': n_flipped,
        'timeouts': n_timeouts,
        'total_ms': sum(cand_ms_list),
        'ms_samples': cand_ms_list,
    }


def _run_chunk(args: tuple[int, list[str], list[dict]]) -> tuple[int, float, dict[str, dict[str, dict]]]:
    chunk_idx, arm_keys, chunk_games = args
    t0 = time.perf_counter()
    out: dict[str, dict[str, dict]] = {ak: {} for ak in arm_keys}
    for g in chunk_games:
        gid = g['gid']
        for ak in arm_keys:
            out[ak][gid] = _play_one_arm_game(ak, g)
    return chunk_idx, time.perf_counter() - t0, out


def _compute_transition(games: list[dict], old_res: dict[str, dict], new_res: dict[str, dict]) -> dict:
    a = b = c = d = 0
    for g in games:
        gid = g['gid']
        ro, rn = old_res[gid], new_res[gid]
        if ro['win'] not in (0.0, 1.0) or rn['win'] not in (0.0, 1.0):
            continue
        ow, nw = (ro['win'] == 1.0), (rn['win'] == 1.0)
        if ow and nw:
            a += 1
        elif ow and not nw:
            b += 1
        elif not ow and nw:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    se, ci95, boot_p, n_cl = cluster_bootstrap_delta(games, old_res, new_res)
    return {
        'N': n, 'a': a, 'b': b, 'c': c, 'd': d,
        'netWins': c - b,
        'deltaJ': (c - b) / max(1, n),
        'retainRate': a / max(1, a + b),
        'flipRate': c / max(1, c + d),
        'mcnemarP': exact_mcnemar_p(b, c),
        'ci95': ci95,
        'bootSE': se,
        'bootP': boot_p,
        'clusters': n_cl,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Paired Full-Game Evaluation: u127 Bare Policy vs IS-MCTS Search')
    ap.add_argument('--policy', required=True, help='u127 policy checkpoint path')
    ap.add_argument('--value', required=True, help='StandaloneValueNetV2 checkpoint path')
    ap.add_argument('--arms', default='A_raw,B_cur_search,C_wide_search,D_deep_search,E_online_critic')
    ap.add_argument('--decks', default='all11')
    ap.add_argument('--cross-matchups', default='core', help='"core" (280 games at pairs=2) or "all_pairs"')
    ap.add_argument('--pairs-per-seed', type=int, default=2, help='2 => 280 games; 1 => 140 games')
    ap.add_argument('--step-budget-ms', type=float, default=1600.0)
    ap.add_argument('--endgame-budget-ms', type=float, default=3600.0)
    ap.add_argument('--chunk-size', type=int, default=7)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--reuse-json', default='', help='Optional previous JSON report to reuse already-computed arms on identical Seed-C deals')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    arm_keys = [x.strip() for x in args.arms.split(',') if x.strip()]
    games, _, deck_specs, deck_ids = build_seed_set_c_schedule(
        decks=args.decks,
        cross_spec=args.cross_matchups,
        pairs_per_seed=args.pairs_per_seed,
        top_seeds=SEED_C_TOP_SEEDS,
    )
    total_games = len(games)

    merged: dict[str, dict[str, dict]] = {ak: {} for ak in arm_keys}
    cached_arm_lat: dict[str, dict] = {}
    reused_arms: list[str] = []
    if args.reuse_json and Path(args.reuse_json).is_file():
        try:
            prev_blob = json.loads(Path(args.reuse_json).read_text(encoding='utf-8'))
            prev_pgo = prev_blob.get('perGameOutcomes') or {}
            prev_lat = prev_blob.get('latencyAndFlipStats') or {}
            for ak in arm_keys:
                if all(ak in ((prev_pgo.get(g['gid']) or {}).get('outcomes') or {}) for g in games):
                    for g in games:
                        row = dict(prev_pgo[g['gid']]['outcomes'][ak])
                        row.setdefault('ms_samples', [])
                        merged[ak][g['gid']] = row
                    if isinstance(prev_lat.get(ak), dict):
                        cached_arm_lat[ak] = dict(prev_lat[ak])
                    reused_arms.append(ak)
        except Exception as exc:
            print(f'  [WARN] Failed reading --reuse-json {args.reuse_json}: {exc} (running all arms)', flush=True)

    arms_to_run = [ak for ak in arm_keys if ak not in reused_arms]
    csize = max(1, int(args.chunk_size))
    chunks = [(idx, arms_to_run, games[i:i + csize]) for idx, i in enumerate(range(0, total_games, csize))] if arms_to_run else []
    n_workers = max(1, min(int(args.workers), max(1, len(chunks))))

    print(
        f'=== u127 裸策略 vs IS-MCTS 搜索多组严格配对实测 ===\n'
        f'  策略底座 & 固定对手(无搜索): {args.policy}\n'
        f'  独立价值网络 (R2 ValueNet) : {args.value}\n'
        f'  汇报实验组 ({len(arm_keys)}组): {arm_keys} (已复用缓存={reused_arms}, 本次实跑={arms_to_run})\n'
        f'  配对发牌集: Seed C ({total_games}局/组 x 本次{len(arms_to_run)}组 = {total_games*len(arms_to_run)}局待跑对弈, 严格对称换座)\n'
        f'  并行配置  : workers={n_workers} | 动态分片={len(chunks)}x{csize}局 | 单步预算={args.step_budget_ms:.0f}ms | device={args.device}',
        flush=True,
    )

    t_start = time.perf_counter()
    done_games = 0
    ctx = mp.get_context('spawn')

    if arms_to_run:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(
                args.policy, args.value, arms_to_run, deck_specs, args.device,
                args.step_budget_ms, args.endgame_budget_ms, args.max_steps, args.max_turns,
            ),
        ) as ex:
            futs = [ex.submit(_run_chunk, ch_item) for ch_item in chunks]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                ch_id, dt_s, part = fut.result()
                n_g_chunk = 0
                for ak in arms_to_run:
                    merged[ak].update(part[ak])
                    n_g_chunk = len(part[ak])
                done_games += n_g_chunk
                elapsed = time.perf_counter() - t_start
                rate = done_games / max(1e-6, elapsed)
                rem_s = (total_games - done_games) / max(1e-6, rate)
                print(
                    f'  进度 [{idx_done:2d}/{len(chunks):2d}] 已完成配对局 {done_games:3d}/{total_games} '
                    f'({done_games/total_games*100:5.1f}%) | 预计剩余={rem_s/60.0:4.1f}m',
                    flush=True,
                )

    total_sec = time.perf_counter() - t_start

    # ==================== 表 1：5 组实验总胜率、搜索触发率、单步改选率与耗时总览 ====================
    print(f'\n==================== 表 1：u127 裸策略 vs 搜索各组配对总览 (对手=u127裸策略, 总耗时 {total_sec/60.0:.1f}m) ====================')
    print(
        f"  {'实验组':17s} | {'总胜率':17s} | {'镜像内战':15s} | {'跨卡组外战':16s} | "
        f"{'触发搜索率':10s} | {'搜索改选率':10s} | {'每步均时/P50/P95':20s} | {'超时/死循环'}"
    )
    print('  ' + '-' * 132)
    summaries: dict[str, dict] = {}
    latency_stats: dict[str, dict] = {}
    for ak in arm_keys:
        s = compute_single_summary(games, merged[ak])
        summaries[ak] = s
        all_ms = []
        tot_dec = tot_multi = tot_srch = tot_flip = tot_to = 0
        tot_ms_sum = 0.0
        for r in merged[ak].values():
            all_ms.extend(r.get('ms_samples') or [])
            tot_dec += r['decisions']
            tot_multi += r['multi_legal']
            tot_srch += r['searched']
            tot_flip += r['flipped']
            tot_to += r['timeouts']
            tot_ms_sum += float(r.get('total_ms', 0.0) or 0.0)
        if all_ms:
            ms_arr = np.asarray(all_ms, dtype=np.float64)
            mean_ms = float(ms_arr.mean())
            p50_ms = float(np.percentile(ms_arr, 50))
            p95_ms = float(np.percentile(ms_arr, 95))
        elif ak in cached_arm_lat:
            mean_ms = float(cached_arm_lat[ak].get('meanMs', 0.0))
            p50_ms = float(cached_arm_lat[ak].get('p50Ms', 0.0))
            p95_ms = float(cached_arm_lat[ak].get('p95Ms', 0.0))
        else:
            mean_ms = tot_ms_sum / max(1, tot_dec)
            p50_ms = 0.0
            p95_ms = 0.0
        srch_rate = tot_srch / max(1, tot_multi)
        flip_rate = tot_flip / max(1, tot_srch)
        latency_stats[ak] = {
            'totalDecisions': tot_dec,
            'multiLegalDecisions': tot_multi,
            'searchedDecisions': tot_srch,
            'flippedDecisions': tot_flip,
            'timeouts': tot_to,
            'searchTriggerRate': round(srch_rate, 4),
            'searchTop1FlipRate': round(flip_rate, 4),
            'meanMs': round(mean_ms, 1),
            'p50Ms': round(p50_ms, 1),
            'p95Ms': round(p95_ms, 1),
        }
        print(
            f"  {ak:17s} | {int(s['wins']):3d}/{s['terminated']:3d} ({(s['winRate'] or 0)*100:5.2f}%) | "
            f"{int(s['mirrorWins']):2d}/{s['mirrorTerminated']:2d} ({(s['mirrorWinRate'] or 0)*100:5.2f}%) | "
            f"{int(s['crossWins']):3d}/{s['crossTerminated']:3d} ({(s['crossWinRate'] or 0)*100:5.2f}%) | "
            f"{srch_rate*100:8.1f}%  | {flip_rate*100:8.1f}%  | "
            f"{mean_ms:5.0f}/{p50_ms:4.0f}/{p95_ms:5.0f}ms   | to={tot_to} lp={s['loops']}"
        )

    # ==================== 表 2：相对裸策略 A_raw 的逐局 2x2 转移表 ====================
    transitions: dict[str, dict] = {}
    if 'A_raw' in merged:
        print('\n==================== 表 2：搜索相对裸策略 [A_raw] 逐局胜负转移表 (b=把原本胜局改输!, c=把原本败局翻盘!) ====================')
        for ak in arm_keys:
            if ak == 'A_raw':
                continue
            tr = _compute_transition(games, merged['A_raw'], merged[ak])
            transitions[f'A_raw_to_{ak}'] = tr
            print(
                f"  [A_raw -> {ak:15s}] N={tr['N']:3d} | a(留胜)={tr['a']:3d} b(改错丢胜)={tr['b']:2d} "
                f"c(翻败为胜)={tr['c']:2d} d(仍败)={tr['d']:3d} | 留胜={tr['retainRate']*100:5.1f}% 翻败={tr['flipRate']*100:5.1f}% | "
                f"ΔJ={tr['netWins']:+3d}/{tr['N']:3d} ({tr['deltaJ']*100:+5.2f}%) | McNemar p={tr['mcnemarP']:.4f} | "
                f"95%CI=[{tr['ci95'][0]*100:+5.2f}%, {tr['ci95'][1]*100:+5.2f}%]"
            )

    # ==================== 表 3：关键单变量对照 (加宽 vs 默认 / 加深 vs 默认 / 独立R2 Value vs 在线Critic) ====================
    pairs_to_cmp = [
        ('B_cur_search', 'C_wide_search', '加宽搜索宽度 & 检索视野 (C_wide vs B_cur)'),
        ('B_cur_search', 'F_v24_halving', 'V2.4 逐次减半动态搜索 vs 默认搜索 (F_halving vs B_cur)'),
        ('C_wide_search', 'F_v24_halving', 'V2.4 逐次减半动态搜索 vs 均匀宽搜 (F_halving vs C_wide)'),
        ('F_v24_halving', 'G_v24_halving_dual', '双估值融合 vs 单一 R2 ValueNet (G_dual vs F_halving)'),
        ('B_cur_search', 'D_deep_search', '加深回合深度 & 采样世界 (D_deep vs B_cur)'),
        ('E_online_critic', 'B_cur_search', '独立 R2 ValueNet vs 在线 Critic (B_cur vs E_critic)'),
    ]
    printed_cmp = False
    for k_old, k_new, desc in pairs_to_cmp:
        if k_old in merged and k_new in merged:
            if not printed_cmp:
                print('\n==================== 表 3：搜索关键组件单变量配对消融 ====================')
                printed_cmp = True
            tr = _compute_transition(games, merged[k_old], merged[k_new])
            transitions[f'{k_old}_to_{k_new}'] = tr
            print(
                f"  {desc:48s} | ΔJ={tr['netWins']:+3d}/{tr['N']:3d} ({tr['deltaJ']*100:+5.2f}%) | "
                f"b={tr['b']:2d} c={tr['c']:2d} | McNemar p={tr['mcnemarP']:.4f} | 95%CI=[{tr['ci95'][0]*100:+5.2f}%, {tr['ci95'][1]*100:+5.2f}%]"
            )

    # ==================== 表 4：11 套卡组逐卡组搜索收益明细 ====================
    if 'A_raw' in summaries:
        other_arms = [ak for ak in arm_keys if ak != 'A_raw']
        print('\n==================== 表 4：逐卡组搜索净胜率提升明细 (相对 A_raw 净增胜场 Δ) ====================')
        hdr = f"  {'卡组':30s} | {'A_raw 裸策略':14s} | " + ' | '.join(f'{ak:>18s}' for ak in other_arms)
        print(hdr)
        print('  ' + '-' * len(hdr))
        for dk in deck_ids:
            sb = summaries['A_raw']['byDeck'].get(dk, {'wins': 0, 'terminated': 0})
            nb = max(1, sb['terminated'])
            base_col = f"{sb['wins']:2d}/{sb['terminated']:2d}({sb['wins']/nb*100:5.1f}%)"
            cols = []
            for ak in other_arms:
                sa = summaries[ak]['byDeck'].get(dk, {'wins': 0, 'terminated': 0})
                diff = sa['wins'] - sb['wins']
                na = max(1, sa['terminated'])
                cols.append(f"{diff:+3d}/{sa['terminated']:2d}({(sa['wins']/na - sb['wins']/nb)*100:+5.1f}%)")
            print(f"  {dk:30s} | {base_col:14s} | " + ' | '.join(f'{c:>18s}' for c in cols))

    # Strip per-step ms arrays from raw outcomes to keep JSON compact
    compact_outcomes = {
        g['gid']: {
            'meta': g,
            'outcomes': {
                ak: {k: v for k, v in merged[ak][g['gid']].items() if k != 'ms_samples'}
                for ak in arm_keys
            },
        }
        for g in games
    }
    payload = {
        'mode': 'v2_u127_search_vs_raw_paired_report',
        'elapsedSeconds': round(total_sec, 2),
        'policy': args.policy,
        'value': args.value,
        'arms': arm_keys,
        'totalPairedGames': total_games,
        'summaries': summaries,
        'latencyAndFlipStats': latency_stats,
        'transitions': {
            k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
            for k, v in transitions.items()
        },
        'perGameOutcomes': compact_outcomes,
    }
    atomic_write_json(Path(args.out), payload)
    print(f'\n[已保存完整搜索 vs 裸策略配对实测 JSON 报告至 {args.out}]', flush=True)


if __name__ == '__main__':
    main()
