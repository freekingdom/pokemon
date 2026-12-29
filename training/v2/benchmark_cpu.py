"""Phase 1 Real End-to-End CPU Timed IS-MCTS Benchmark (`tier_b_224` vs `tier_a_192`).

Measures TRUE online serving latency on CPU (1-thread and 2-thread) using:
  - Real `EncoderV9` + `PublicMemoryTracker`
  - Real `SearchEnv` JS engine (`tools/search-env.mjs`, full IPC + determinization + simulation)
  - Real `EntityAttentionPolicyV2` + `StandaloneValueNetV2` (untrained random weights -> conservative
    worst-case because flat priors trigger maximum search branching!)
  - Online search config (`worlds=3, top_k=3, search_depth=3, max_sim_steps=64, turn_horizon=2`)
  - Two-stage anytime budgets: `step_time_budget_ms=1800` (normal), `endgame_time_budget_ms=4500` (endgame)

Outputs P50 / P95 / P99, max latency, timeout rate, average sim steps, and average ply2 splits
across 10 real normal midgame positions + 10 real complex endgame positions so we can pick ONLY ONE
model tier (`tier_b_224` vs `tier_a_192`) locally at 0 RMB before spending a penny on cloud GPUs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.choices import ChoiceController
from training.rl.history import PolicyHistory
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
)
from training.v2.architectures_v2 import (
    build_v2_policy,
    build_v2_value_net,
    count_trainable_params,
)
from training.v2.encoding_v9 import EncoderV9, collate_v9
from training.v2.public_memory import PublicMemoryTracker


DECK_PAIRS = [
    ('preset-dragapult', 'preset-eevee-box'),
    ('preset-selfdestruct-dragapult', 'preset-gardevoir'),
    ('preset-raging-bolt', 'preset-fire'),
    ('preset-n-zoroark', 'preset-gholdengo'),
    ('preset-joltik', 'preset-dragapult'),
]


def _collect_real_positions(n_normal: int = 10, n_endgame: int = 10, seed_base: int = 9001):
    """Harvest real legal play action positions (normal & endgame) directly from PokemonEnv."""
    env = PokemonEnv(max_steps=360, max_turns=70)
    normal_pos = []
    endgame_pos = []
    try:
        catalog = env.catalog()
        game_idx = 0
        while len(normal_pos) < n_normal or len(endgame_pos) < n_endgame:
            d0, d1 = DECK_PAIRS[game_idx % len(DECK_PAIRS)]
            pkt = env.reset(decks=[d0, d1], seed=seed_base + game_idx * 131)
            game_idx += 1
            mems = [
                PublicMemoryTracker(0, catalog, own_deck_list=pkt['observation']['state']['players'][0].get('deckList')),
                PublicMemoryTracker(1, catalog, own_deck_list=pkt['observation']['state']['players'][1].get('deckList')),
            ]
            step_n = 0
            rng = np.random.default_rng(seed_base + game_idx * 37)
            collected_this_game_normal = 0
            collected_this_game_end = 0
            while not pkt.get('terminated') and not pkt.get('truncated') and step_n < 280:
                seat = int(pkt['player'])
                mems[seat].observe(pkt)
                st = pkt['observation']['state']
                dec = pkt.get('decision') or {}
                if st.get('phase') == 'play' and dec.get('kind') == 'action':
                    cands = dec.get('candidates') or []
                    non_concede = [c for c in cands if c['action'].get('type') != 'concede']
                    if len(non_concede) >= 3:
                        own_p = len(st['players'][seat].get('prizes') or [])
                        opp_p = len(st['players'][1 - seat].get('prizes') or [])
                        if own_p > 2 and opp_p > 2 and len(normal_pos) < n_normal and collected_this_game_normal < 2 and step_n >= 10:
                            normal_pos.append((pkt, mems[seat].snapshot(), f'{d0}_vs_{d1}_t{st["turn"]}'))
                            collected_this_game_normal += 1
                        elif (own_p <= 2 or opp_p <= 2) and len(endgame_pos) < n_endgame and collected_this_game_end < 2:
                            endgame_pos.append((pkt, mems[seat].snapshot(), f'{d0}_vs_{d1}_end_t{st["turn"]}'))
                            collected_this_game_end += 1
                if len(normal_pos) >= n_normal and len(endgame_pos) >= n_endgame:
                    break
                ctrl = ChoiceController(pkt, allow_concede=False)
                _, mask = ctrl.menu()
                legal = [i for i, m in enumerate(mask) if m]
                # Prefer non-end actions slightly so games progress to endgame naturally
                if dec.get('kind') == 'action' and len(legal) > 1:
                    cands = dec.get('candidates') or []
                    non_end = [i for i in legal if i < len(cands) and cands[i]['action'].get('type') != 'end']
                    if non_end:
                        legal = non_end
                pick = int(legal[int(rng.integers(0, len(legal)))])
                sel = ctrl.advance(pick)
                while sel is None:
                    _, mask = ctrl.menu()
                    legal = [i for i, m in enumerate(mask) if m]
                    sel = ctrl.advance(int(legal[int(rng.integers(0, len(legal)))]))
                pkt = env.step(sel)
                step_n += 1
            if game_idx > 40:
                break
        return catalog, normal_pos, endgame_pos
    finally:
        env.close()


def _summarize(latencies_ms: list[float], timeouts: list[bool], sim_steps: list[int], splits: list[int], aborted: list[int]):
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        'n': len(latencies_ms),
        'p50_ms': round(float(np.percentile(arr, 50)), 1) if len(arr) else 0.0,
        'p95_ms': round(float(np.percentile(arr, 95)), 1) if len(arr) else 0.0,
        'p99_ms': round(float(np.percentile(arr, 99)), 1) if len(arr) else 0.0,
        'max_ms': round(float(arr.max()), 1) if len(arr) else 0.0,
        'mean_ms': round(float(arr.mean()), 1) if len(arr) else 0.0,
        'timeout_rate': round(float(sum(timeouts)) / max(1, len(timeouts)), 3),
        'avg_sim_steps': round(float(np.mean(sim_steps)), 1) if sim_steps else 0.0,
        'avg_ply2_splits': round(float(np.mean(splits)), 2) if splits else 0.0,
        'avg_aborted_splits': round(float(np.mean(aborted)), 2) if aborted else 0.0,
    }


def run_benchmark(
    *,
    tiers: tuple[str, ...] = ('tier_b_224', 'tier_a_192'),
    threads_list: tuple[int, ...] = (1, 2),
    n_normal: int = 10,
    n_endgame: int = 10,
    normal_budget_ms: float = 1800.0,
    endgame_budget_ms: float = 4500.0,
    margin_ms: float = 120.0,
):
    print(f'Harvesting {n_normal} normal + {n_endgame} endgame real positions from PokemonEnv...', flush=True)
    catalog, normal_pos, endgame_pos = _collect_real_positions(n_normal=n_normal, n_endgame=n_endgame)
    print(f'Collected {len(normal_pos)} normal + {len(endgame_pos)} endgame positions.', flush=True)
    encoder = EncoderV9(catalog)

    report = {
        'positions': {'normal': len(normal_pos), 'endgame': len(endgame_pos)},
        'budgets_ms': {'normal': normal_budget_ms, 'endgame': endgame_budget_ms, 'margin': margin_ms},
        'runs': [],
    }

    for tier in tiers:
        torch.manual_seed(2026)
        policy = build_v2_policy(encoder, tier=tier).eval()
        val_net = build_v2_value_net(encoder, tier=tier).eval()
        pol_params = count_trainable_params(policy)
        val_params = count_trainable_params(val_net)

        for n_threads in threads_list:
            torch.set_num_threads(int(n_threads))

            # Single-forward micro-benchmark (batch=1 and batch=12)
            sample_pkt, sample_mem, _ = normal_pos[0]
            s_enc = encoder.encode(sample_pkt, ChoiceController(sample_pkt, allow_concede=False), PolicyHistory({}), memory=sample_mem)
            b1 = collate_v9([s_enc], 'cpu')
            b12 = collate_v9([s_enc] * 12, 'cpu')
            with torch.no_grad():
                for _ in range(3):
                    policy(b1); val_net.predict_value(b1)
                t0 = time.perf_counter()
                for _ in range(15):
                    policy(b1)
                pol_b1_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
                t0 = time.perf_counter()
                for _ in range(10):
                    policy(b12)
                pol_b12_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
                t0 = time.perf_counter()
                for _ in range(10):
                    val_net.predict_value(b12)
                val_b12_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

            cfg = SearchConfig(
                worlds=3,
                top_k=3,
                turn_horizon=2,
                max_sim_steps=64,
                skip_prior_threshold=0.85,
                always_include_attack_and_end=True,
                search_choices=True,
                choice_scope='board_hand_deck',
                choice_top_k=3,
                choice_skip_prior_threshold=0.85,
                deck_search_choice_top_k=3,
                deck_search_skip_prior_threshold=0.85,
                search_depth=3,
                ply2_top_k=2,
                ply2_skip_prior_threshold=0.70,
                ply3_skip_prior_threshold=0.65,
                ply2_include_attack=True,
                ply2_on_choices=True,
                max_deep_splits_per_world=4,
                q_scale=3.0,
                step_time_budget_ms=normal_budget_ms,
                endgame_time_budget_ms=endgame_budget_ms,
                time_safety_margin_ms=margin_ms,
            )
            searcher = GumbelISSearcher(
                encoder, policy, 'cpu', cfg,
                value_eval_fn=lambda batch: val_net.predict_value(batch),
            )

            def _eval_bucket(bucket, tag):
                lats, tos, sims, spls, aborts = [], [], [], [], []
                with SearchEnv(max_steps=300, max_turns=60) as senv:
                    for idx, (pkt, mem, label) in enumerate(bucket):
                        seat = int(pkt['player'])
                        tid = f'{tag}_{idx}'
                        senv.belief_create(tid, seat, pkt['observation']['state']['players'][seat].get('deckList'))
                        senv.belief_observe(tid, pkt)
                        ctrl = ChoiceController(pkt, allow_concede=False)
                        t_all = time.perf_counter()
                        enc = encoder.encode(pkt, ctrl, PolicyHistory({}), memory=mem)
                        with torch.no_grad():
                            dist, rv = policy(collate_v9([enc], 'cpu'))
                            prior = dist.probs[0].cpu().numpy()
                        res = searcher.search_one(SearchRequest(
                            game_id=label, packet=pkt, encoded=enc, prior_probs=prior,
                            root_value=float(rv.item()), search_env=senv, seed=1000 + idx * 17,
                            tracker_id=tid, public_memory=mem,
                        ))
                        total_ms = (time.perf_counter() - t_all) * 1000.0
                        lats.append(total_ms)
                        tos.append(bool(res.timed_out))
                        sims.append(int(res.sim_steps))
                        spls.append(int(res.ply2_splits))
                        aborts.append(int(res.aborted_splits))
                        senv.belief_release([tid])
                return _summarize(lats, tos, sims, spls, aborts)

            norm_stats = _eval_bucket(normal_pos, 'norm')
            end_stats = _eval_bucket(endgame_pos, 'end')
            entry = {
                'tier': tier,
                'threads': n_threads,
                'policy_params': pol_params,
                'value_params': val_params,
                'total_params': pol_params + val_params,
                'micro_ms': {
                    'policy_b1': round(pol_b1_ms, 2),
                    'policy_b12': round(pol_b12_ms, 2),
                    'value_b12': round(val_b12_ms, 2),
                },
                'normal': norm_stats,
                'endgame': end_stats,
            }
            report['runs'].append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-normal', type=int, default=10)
    ap.add_argument('--n-endgame', type=int, default=10)
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--tiers', type=str, nargs='+', default=['tier_b_224', 'tier_a_192'])
    ap.add_argument('--normal-budget-ms', type=float, default=1800.0)
    ap.add_argument('--endgame-budget-ms', type=float, default=4500.0)
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    rep = run_benchmark(
        tiers=tuple(args.tiers),
        threads_list=tuple(args.threads),
        n_normal=args.n_normal,
        n_endgame=args.n_endgame,
        normal_budget_ms=args.normal_budget_ms,
        endgame_budget_ms=args.endgame_budget_ms,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
