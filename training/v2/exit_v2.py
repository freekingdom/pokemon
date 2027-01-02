"""Stage B4: Both-Sides Search Expert Iteration (ExIt v2) for `EntityAttentionPolicyV2` + `StandaloneValueNetV2`.

Key design guarantees:
  1. Both seats run `GumbelISSearcher` with `EncoderV9` + `PublicMemoryTracker` (strictly isolated
     per-branch snapshots) + `StandaloneValueNetV2` (optional anti-saturation leaf fusion in Tier-3).
  2. Simultaneously exports 10-dim Prize-Map `ValueV2Sample`s from the strong search trajectories
     (shared `EpisodePrizeMapRecorder`) so ValueNet v2 can be refined on strong-play distribution!
  3. Conservative distillation hygiene:
       - `drop_noisy_flips=True`: only decisive multi-world consensus flips (`world_agreement >= 0.66`,
         `q_margin >= 0.05` or `tiebreak_flip`) receive `flipped_weight=2.5` supervision;
       - Unsearched decisions stay anchored (`replay_kl_coef=1.0`) + frozen B2 policy KL anchor
         (`anchor_kl_coef=0.10`) so ExIt never degrades card mechanics or unsearched priors.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.pokemon_env import ParallelPokemonEnv
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    canonical_action_signature,
    deterministic_argmax_probs,
    match_planned_choice_token,
    semantic_choice_selection,
)
from training.v2.architectures_v2 import (
    count_trainable_params,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
    save_v2_policy_checkpoint,
)
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    DEFAULT_TIER,
    ExItV2Sample,
    SIM_SESSION_DEFAULTS,
    V2Session,
    amp_autocast,
    atomic_write_json,
    load_deck_pool,
    make_grad_scaler,
    parse_deck_weights,
    resolve_amp_dtype,
    resolve_device,
    sample_deck_pair,
    split_train_val_non_overlapping,
)
from training.v2.encoding_v9 import (
    EncoderV9,
    collate_v9,
    pack_encoded_v9,
    unpack_encoded_v9,
)
from training.v2.value_v2 import EpisodePrizeMapRecorder


def _legal_kl(target_p: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = target_p.float().clamp(min=0.0) * mask.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_p = torch.where(p > 1e-12, torch.log(p.clamp(min=1e-12)), torch.zeros_like(p))
    log_q = F.log_softmax(student_logits.float().masked_fill(~mask, -1e9), dim=-1)
    return torch.where(p > 1e-12, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)


def build_default_exit_search_config(
    *,
    step_time_budget_ms: float = 0.0,
    endgame_time_budget_ms: float = 0.0,
) -> SearchConfig:
    """Canonical full-strength ExIt v2 search config (NEVER silently downgraded when timed!)."""
    end_b = float(endgame_time_budget_ms) if endgame_time_budget_ms > 0.0 else float(step_time_budget_ms)
    margin = min(120.0, 0.25 * float(step_time_budget_ms)) if step_time_budget_ms > 0.0 else 120.0
    return SearchConfig(
        worlds=3, top_k=3, turn_horizon=2, max_sim_steps=64,
        skip_prior_threshold=0.85, always_include_attack_and_end=True,
        search_choices=True, choice_scope='board_hand_deck',
        choice_top_k=3, choice_skip_prior_threshold=0.85,
        deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
        search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70,
        ply3_skip_prior_threshold=0.65, ply2_include_attack=True, ply2_on_choices=True,
        max_deep_splits_per_world=4, q_scale=3.0,
        step_time_budget_ms=float(step_time_budget_ms),
        endgame_time_budget_ms=end_b,
        time_safety_margin_ms=margin,
    )


def collect_exit_v2_dataset(
    *,
    policy_checkpoint: Path | str,
    value_checkpoint: Path | str,
    games: int = 800,
    envs: int = 8,
    deck_spec: str = 'all11',
    deck_weights: str | dict | None = None,
    mirror_prob: float = 0.20,
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
    search_cfg: SearchConfig | None = None,
    beta_normal: float = 0.03,
    beta_behind: float = 0.18,
    max_steps: int = 550,
    max_turns: int = 100,
    val_ratio: float = 0.10,
    export_value_max_per_phase: int = 8,
    device: str = 'auto',
    seed: int = 202604,
    shard_label: str = '',
    raw_return: bool = False,
) -> dict:
    """Collect both-sides v2 IS-MCTS ExIt policy targets + 10-dim Prize-Map ValueNet targets."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    n_envs = max(1, min(int(envs), int(games)))
    deck_ids, deck_specs = load_deck_pool(deck_spec, custom_deck_file=custom_deck_file)
    parsed_weights = parse_deck_weights(deck_weights, deck_ids)
    rng_py = random.Random(seed)

    scfg = search_cfg or build_default_exit_search_config()
    print(json.dumps({
        'mode': 'b4_exit_worker_config',
        'shard': shard_label or '1/1',
        'games': int(games),
        'envs': n_envs,
        'decks': len(deck_ids),
        'weighted': bool(parsed_weights),
        'mirrorProb': float(mirror_prob),
        'worlds': scfg.worlds,
        'topK': scfg.top_k,
        'searchDepth': scfg.search_depth,
        'turnHorizon': scfg.turn_horizon,
        'maxSimSteps': scfg.max_sim_steps,
        'stepTimeBudgetMs': scfg.step_time_budget_ms,
        'endgameTimeBudgetMs': scfg.endgame_time_budget_ms,
    }, ensure_ascii=False), flush=True)

    t0 = time.perf_counter()
    exit_samples: list[ExItV2Sample] = []
    value_samples = []
    completed = 0
    terminated_cnt = 0
    truncated_cnt = 0
    total_searched = 0
    total_flipped = 0
    total_failed_branches = 0
    started_games = 0
    next_ep_id = 0

    with ParallelPokemonEnv(size=n_envs, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        encoder_v9 = EncoderV9(catalog)
        policy, pol_meta = load_v2_policy_checkpoint(Path(policy_checkpoint), encoder_v9, device=dev)
        val_net, _ = load_v2_value_checkpoint(Path(value_checkpoint), encoder_v9, device=dev)

        def _val_fn(batch):
            with amp_autocast(dev, amp_dtype):
                return val_net.predict_value(batch, beta_normal=beta_normal, beta_behind=beta_behind).float()

        searcher = GumbelISSearcher(encoder_v9, policy, dev, scfg, value_eval_fn=_val_fn)
        senvs = [SearchEnv(custom_deck_file=custom_deck_file, max_steps=max_steps, max_turns=max_turns) for _ in range(n_envs)]
        try:
            slots = [None] * n_envs

            def _start_slot(slot_i: int):
                nonlocal started_games, next_ep_id
                if slots[slot_i] is not None:
                    senvs[slot_i].belief_release([f'g{slots[slot_i]["ep_id"]}_s0', f'g{slots[slot_i]["ep_id"]}_s1'])
                if started_games >= games:
                    slots[slot_i] = None
                    return
                ep_id = next_ep_id
                next_ep_id += 1
                started_games += 1
                d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=mirror_prob, deck_weights=parsed_weights)
                ep_seed = int((seed * 1013 + ep_id * 7919 + 53) & 0x7fffffff)
                pkt = env.reset(seed=ep_seed, decks=[deck_specs[d0], deck_specs[d1]], first=rng_py.randrange(2), env_id=slot_i)
                dl0 = pkt['observation']['state']['players'][0].get('deckList')
                dl1 = pkt['observation']['state']['players'][1].get('deckList')
                senvs[slot_i].belief_create(f'g{ep_id}_s0', 0, dl0)
                senvs[slot_i].belief_create(f'g{ep_id}_s1', 1, dl1)
                sessions = [
                    V2Session(encoder_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                    V2Session(encoder_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
                ]
                slots[slot_i] = {
                    'ep_id': ep_id,
                    'decks': (d0, d1),
                    'pkt': pkt,
                    'sessions': sessions,
                    'tx_root': [None, None],
                    'planned_next_sig': [None, None],
                    'planned_choice_sigs': [None, None],
                    'buf': [],
                    'recorder': EpisodePrizeMapRecorder(),
                    'dec_step': 0,
                }

            for i in range(n_envs):
                _start_slot(i)

            while any(s is not None for s in slots):
                step_cmds = []
                pending_meta = {}
                need_prior = []  # (slot_i, seat, pkt, enc_v9)

                for i, sl in enumerate(slots):
                    if sl is None:
                        continue
                    pkt = sl['pkt']
                    if pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None:
                        rewards = pkt.get('rewards') or [0.0, 0.0]
                        if pkt.get('terminated'):
                            terminated_cnt += 1
                            value_samples.extend(sl['recorder'].finalize_samples(
                                episode_id=sl['ep_id'], final_pkt=pkt,
                                max_per_phase=export_value_max_per_phase, rng=rng_py,
                            ))
                        else:
                            truncated_cnt += 1
                        is_term_ep = bool(pkt.get('terminated'))
                        for row in sl['buf']:
                            z = float(rewards[row['seat']]) if is_term_ep else 0.0
                            exit_samples.append(ExItV2Sample(
                                episode_id=sl['ep_id'],
                                seat=row['seat'],
                                deck_id=row['deck_id'],
                                packed_v9=row['packed_v9'],
                                target_probs=row['target_probs'],
                                prior_probs=row['prior_probs'],
                                search_value=row['search_value'],
                                outcome_z=z,
                                searched=row['searched'],
                                flipped=row['flipped'],
                                world_agreement=row['world_agreement'],
                                q_margin=row['q_margin'],
                                tiebreak_flip=row['tiebreak_flip'],
                                failed_branches=int(row.get('failed_branches', 0)),
                                terminated=is_term_ep,
                                planned_choice_step=bool(row.get('planned_choice_step', False)),
                            ))
                        completed += 1
                        if completed % max(1, min(20, games // 10 or 1)) == 0 or completed == games:
                            el = time.perf_counter() - t0
                            prog_msg = {
                                'mode': 'b4_exit_collect_progress',
                                'completed': completed,
                                'total': games,
                                'exitSamples': len(exit_samples),
                                'searched': total_searched,
                                'flipped': total_flipped,
                                'valueSamples': len(value_samples),
                                'failedBranches': total_failed_branches,
                                'elapsedSeconds': round(el, 1),
                                'searchedPerHour': round(total_searched * 3600.0 / max(el, 1e-3), 1),
                            }
                            if shard_label:
                                prog_msg['shard'] = shard_label
                            print(json.dumps(prog_msg, ensure_ascii=False), flush=True)
                        _start_slot(i)
                        continue

                    seat = int(pkt['player'])
                    tid = f'g{sl["ep_id"]}_s{seat}'
                    js_bel = senvs[i].belief_observe(tid, pkt)
                    sess = sl['sessions'][seat]
                    sess.memory.sync_from_belief(js_bel)
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        step_cmds.append((i, forced))
                        pending_meta[i] = ('forced', seat, pkt, None, forced)
                        continue

                    enc_v9, fb = sess.prepare(pkt)
                    if fb['stop']:
                        sl['pkt'] = env.truncate('policy_loop', env_id=i)
                        continue
                    need_prior.append((i, seat, pkt, enc_v9))

                if need_prior:
                    b_v9 = collate_v9([r[3] for r in need_prior], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist, root_vs = policy(b_v9)
                        probs_np = dist.probs.float().cpu().numpy()
                        vals_l = root_vs.float().cpu().tolist()

                    search_reqs = []
                    req_slots = []
                    direct_rows = []
                    for row_i, (slot_i, seat, pkt, enc_v9) in enumerate(need_prior):
                        sl = slots[slot_i]
                        sl['dec_step'] += 1
                        mask = np.asarray(enc_v9.mask, dtype=bool)
                        prior = np.asarray(probs_np[row_i, :len(mask)], dtype=np.float32)
                        rv = float(vals_l[row_i])
                        sess = sl['sessions'][seat]
                        d_kind = (pkt.get('decision') or {}).get('kind')
                        if d_kind == 'action':
                            sl['recorder'].record_decision(pkt, seat, sl['decks'][seat], pack_encoded_v9(enc_v9))
                            sl['planned_choice_sigs'][seat] = None

                        # Execute remaining planned multi-pick choice token directly AND record supervision sample!
                        if d_kind == 'choice' and sl['planned_choice_sigs'][seat]:
                            m_tok, rem_sigs = match_planned_choice_token(pkt, sess.controller, enc_v9, sl['planned_choice_sigs'][seat])
                            if m_tok is not None:
                                sl['planned_choice_sigs'][seat] = rem_sigs
                                p_meta = sl.get('planned_choice_meta', [None, None])[seat] or {}
                                if int(mask.sum()) >= 2:
                                    # Build clean peaked target on the searched combo continuation token
                                    # (preserves 5% prior smoothing over legal tokens for stable KL)
                                    t_p = np.where(mask, np.maximum(prior, 0.0), 0.0).astype(np.float64)
                                    t_s = float(t_p.sum())
                                    if t_s > 0.0:
                                        t_p /= t_s
                                    else:
                                        t_p[mask] = 1.0 / max(1, int(mask.sum()))
                                    t_p *= 0.05
                                    t_p[int(m_tok)] += 0.95
                                    t_p /= max(float(t_p.sum()), 1e-12)
                                    prior_top1 = deterministic_argmax_probs(prior, mask)
                                    sl['buf'].append({
                                        'seat': seat,
                                        'deck_id': sl['decks'][seat],
                                        'packed_v9': pack_encoded_v9(enc_v9),
                                        'target_probs': t_p.astype(np.float16),
                                        'prior_probs': np.asarray(prior, dtype=np.float16),
                                        'search_value': float(p_meta.get('search_value', rv)),
                                        'searched': True,
                                        'flipped': (int(m_tok) != int(prior_top1)),
                                        'world_agreement': float(p_meta.get('world_agreement', 1.0)),
                                        'q_margin': float(p_meta.get('q_margin', 0.10)),
                                        'tiebreak_flip': bool(p_meta.get('tiebreak_flip', False)),
                                        'failed_branches': int(p_meta.get('failed_branches', 0)),
                                        'planned_choice_step': True,
                                    })
                                direct_rows.append((slot_i, seat, pkt, enc_v9, prior, rv, m_tok))
                                continue
                            sl['planned_choice_sigs'][seat] = None

                        if int(mask.sum()) <= 1:
                            direct_rows.append((slot_i, seat, pkt, enc_v9, prior, rv, deterministic_argmax_probs(prior, mask)))
                            continue

                        req_seed = int((seed * 31 + sl['ep_id'] * 10007 + sl['dec_step'] * 257 + seat * 17) & 0xffffffff)
                        search_reqs.append(SearchRequest(
                            game_id=f'g{sl["ep_id"]}',
                            packet=pkt,
                            encoded=enc_v9,
                            prior_probs=prior,
                            root_value=rv,
                            search_env=senvs[slot_i],
                            seed=req_seed,
                            tracker_id=f'g{sl["ep_id"]}_s{seat}',
                            session_history=sess.history,
                            controller=sess.controller,
                            tx_root=sl['tx_root'][seat],
                            planned_action_sig=sl['planned_next_sig'][seat],
                            public_memory=sess.memory,
                        ))
                        req_slots.append((slot_i, seat, pkt, enc_v9, prior))

                    # Execute direct non-searched rows
                    for slot_i, seat, pkt, enc_v9, prior, rv, act_i in direct_rows:
                        sl = slots[slot_i]
                        _apply_exit_step(sl, slot_i, seat, pkt, enc_v9, act_i, rv, step_cmds, pending_meta)

                    # Execute batched search rows
                    if search_reqs:
                        s_results = searcher.search_batch(search_reqs)
                        for (slot_i, seat, pkt, enc_v9, prior), res in zip(req_slots, s_results):
                            sl = slots[slot_i]
                            total_failed_branches += int(res.failed_branches)
                            if res.searched:
                                total_searched += 1
                                if res.flipped_top1:
                                    total_flipped += 1
                            if res.planned_next_action_sig is not None:
                                sl['planned_next_sig'][seat] = res.planned_next_action_sig
                            elif (pkt.get('decision') or {}).get('kind') == 'action':
                                sl['planned_next_sig'][seat] = None
                            if res.planned_choice_option_sigs:
                                sl['planned_choice_sigs'][seat] = list(res.planned_choice_option_sigs)
                                sl.setdefault('planned_choice_meta', [None, None])[seat] = {
                                    'search_value': float(res.search_value),
                                    'world_agreement': float(res.world_agreement),
                                    'q_margin': float(res.q_margin),
                                    'tiebreak_flip': bool(res.tiebreak_flip),
                                    'failed_branches': int(res.failed_branches),
                                }

                            sl['buf'].append({
                                'seat': seat,
                                'deck_id': sl['decks'][seat],
                                'packed_v9': pack_encoded_v9(enc_v9),
                                'target_probs': np.asarray(res.improved_probs, dtype=np.float16),
                                'prior_probs': np.asarray(prior, dtype=np.float16),
                                'search_value': float(res.search_value),
                                'searched': bool(res.searched),
                                'flipped': bool(res.flipped_top1),
                                'world_agreement': float(res.world_agreement),
                                'q_margin': float(res.q_margin),
                                'tiebreak_flip': bool(res.tiebreak_flip),
                                'failed_branches': int(res.failed_branches),
                                'planned_choice_step': False,
                            })
                            _apply_exit_step(sl, slot_i, seat, pkt, enc_v9, int(res.action_index), float(res.search_value), step_cmds, pending_meta)

                if step_cmds:
                    after_map = env.step_many(step_cmds)
                    for slot_i, after in after_map.items():
                        sl = slots[slot_i]
                        meta = pending_meta[slot_i]
                        if meta[0] == 'forced':
                            _, seat, p_before, a_type, forced_sel = meta
                            sl['recorder'].record_transition(p_before, after, seat, a_type)
                            sl['pkt'] = after
                            for s in sl['sessions']:
                                s.result(after)
                            # Keep tx_root synchronized across forced choice/action steps too!
                            after_d = (after.get('decision') or {})
                            if after_d.get('kind') != 'choice' or after.get('player') != seat:
                                sl['tx_root'][seat] = None
                            else:
                                prev_d = (p_before.get('decision') or {})
                                if prev_d.get('kind') == 'action':
                                    phase_b = ((p_before.get('observation') or {}).get('state') or {}).get('phase')
                                    cand_f = next((c for c in (prev_d.get('candidates') or []) if c['id'] == forced_sel.get('actionId')), None) if isinstance(forced_sel, dict) else None
                                    sl['tx_root'][seat] = (
                                        {
                                            'visibleState': p_before['observation']['state'],
                                            'knownDeckTop': p_before['observation'].get('knownDeckTop'),
                                            'rootActionSig': canonical_action_signature(cand_f['action']),
                                            'prefixSelections': [],
                                        }
                                        if (phase_b == 'play' and cand_f is not None) else None
                                    )
                                elif sl['tx_root'][seat] is not None and prev_d.get('kind') == 'choice':
                                    if (prev_d.get('choice') or {}).get('view'):
                                        sl['tx_root'][seat] = None
                                    else:
                                        sem_f = semantic_choice_selection(p_before, forced_sel)
                                        if sem_f is None:
                                            sl['tx_root'][seat] = None
                                        else:
                                            sl['tx_root'][seat]['prefixSelections'].append(sem_f)
                        else:
                            _, seat, p_before, a_type, ctrl, tok, sel, tr = meta
                            sl['recorder'].record_transition(p_before, after, seat, a_type)
                            sl['pkt'], _ = sl['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                            sl['sessions'][1 - seat].result(sl['pkt'])
                            # Update tx_root for choice replay
                            after_d = (sl['pkt'].get('decision') or {})
                            if after_d.get('kind') != 'choice' or sl['pkt'].get('player') != seat:
                                sl['tx_root'][seat] = None
                            elif sl['tx_root'][seat] is not None and (p_before.get('decision') or {}).get('kind') == 'choice':
                                if ((p_before.get('decision') or {}).get('choice') or {}).get('view'):
                                    sl['tx_root'][seat] = None
                                else:
                                    sem_s = semantic_choice_selection(p_before, sel)
                                    if sem_s is None:
                                        sl['tx_root'][seat] = None
                                    else:
                                        sl['tx_root'][seat]['prefixSelections'].append(sem_s)
        finally:
            for se in senvs:
                se.close()

        if raw_return:
            return {
                'catalog': catalog,
                'encoderMeta': encoder_v9.metadata,
                'tier': str(pol_meta.get('tier') or DEFAULT_TIER),
                'exitSamples': exit_samples,
                'valueSamples': value_samples,
                'stats': {
                    'games': completed,
                    'terminated': terminated_cnt,
                    'truncated': truncated_cnt,
                    'searched': total_searched,
                    'flipped': total_flipped,
                    'failedBranches': total_failed_branches,
                    'exportedValueSamples': len(value_samples),
                    'collectionSeconds': round(time.perf_counter() - t0, 2),
                    'seed': seed,
                },
            }

        tr_exit, va_exit, split_meta = split_train_val_non_overlapping(
            exit_samples, val_ratio=val_ratio, seed=seed + 888
        )
        tr_val, va_val, val_split_meta = split_train_val_non_overlapping(
            value_samples, val_ratio=val_ratio, seed=seed + 888
        )

        return {
            'catalog': catalog,
            'encoderMeta': encoder_v9.metadata,
            'tier': str(pol_meta.get('tier') or DEFAULT_TIER),
            'train': tr_exit,
            'val': va_exit,
            'valueDataset': {
                'catalog': catalog,
                'encoderMeta': encoder_v9.metadata,
                'train': tr_val,
                'val': va_val,
                'stats': {
                    'games': completed, 'trainSamples': len(tr_val), 'valSamples': len(va_val),
                    **val_split_meta, 'source': 'exit_v2',
                },
            },
            'stats': {
                'games': completed,
                'terminated': terminated_cnt,
                'truncated': truncated_cnt,
                'trainSamples': len(tr_exit),
                'valSamples': len(va_exit),
                **split_meta,
                'searched': total_searched,
                'flipped': total_flipped,
                'failedBranches': total_failed_branches,
                'exportedValueSamples': len(value_samples),
                'collectionSeconds': round(time.perf_counter() - t0, 2),
                'seed': seed,
            },
        }


def _apply_exit_step(sl, slot_i, seat, pkt, enc_v9, act_i, val_f, step_cmds, pending_meta):
    d = pkt.get('decision') or {}
    a_type = None
    if d.get('kind') == 'action':
        cands = d.get('candidates') or []
        if act_i < len(cands):
            a_type = cands[act_i]['action'].get('type')
            sl['tx_root'][seat] = {
                'visibleState': pkt['observation']['state'],
                'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(cands[act_i]['action']),
                'prefixSelections': [],
            }
    sess = sl['sessions'][seat]
    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
    if sel is None:
        sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
    else:
        step_cmds.append((slot_i, sel))
        pending_meta[slot_i] = ('step', seat, pkt, a_type, ctrl, tok, sel, tr)


def _is_clean_flip(s: ExItV2Sample, min_agree: float, min_q_margin: float, high_q_margin: float) -> bool:
    if not s.searched or not s.flipped:
        return False
    if int(getattr(s, 'failed_branches', 0) or 0) > 0:
        return False
    # Planned multi-pick combo continuation steps (e.g. pick #2 of a searched 2-card discard)
    # were chosen by a clean root choice search even when pick #1 agreed with prior (q_margin == 0)!
    if bool(getattr(s, 'planned_choice_step', False)):
        return float(s.world_agreement) >= float(min_agree)
    if s.tiebreak_flip and s.world_agreement >= min_agree:
        return True
    if s.world_agreement >= min_agree and s.q_margin >= min_q_margin:
        return True
    # Never let single-world lucky gambles (< 50% world agreement) bypass consensus!
    if s.q_margin >= high_q_margin and s.world_agreement >= 0.50:
        return True
    return False


def _sample_value_target(s: ExItV2Sample, mc_blend: float) -> float:
    """Only blend terminal MC outcome on terminated games; truncated games use pure search_value!"""
    if not getattr(s, 'terminated', True):
        return float(s.search_value)
    return float((1.0 - mc_blend) * s.search_value + mc_blend * s.outcome_z)


def _masked_value_mse(vals: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute value MSE strictly over samples without failed search branches."""
    vm = valid_mask.float()
    denom = vm.sum()
    if float(denom.item()) <= 0.0:
        return vals.new_tensor(0.0)
    return (((vals.float() - targets.float()) ** 2) * vm).sum() / denom


def train_exit_v2(
    dataset: dict,
    *,
    init_checkpoint: Path | str,
    output_dir: Path | str,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 4e-5,
    lr_end: float = 5e-6,
    anchor_kl_coef: float = 0.10,
    replay_kl_coef: float = 1.0,
    flipped_weight: float = 2.5,
    min_world_agreement: float = 0.66,
    min_q_margin: float = 0.05,
    high_value_q_margin: float = 0.30,
    drop_noisy_flips: bool = True,
    value_coef: float = 0.25,
    mc_blend: float = 0.25,
    max_grad_norm: float = 1.0,
    device: str = 'auto',
    seed: int = 202604,
) -> dict:
    """Distill searched v2 ExIt targets back into `EntityAttentionPolicyV2` with conservative anchor KL."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder_v9 = EncoderV9(dataset['catalog'])
    model, init_meta = load_v2_policy_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
    tier = str(init_meta.get('tier') or dataset.get('tier') or DEFAULT_TIER)
    anchor_model = copy.deepcopy(model).eval().requires_grad_(False)

    train_samples: list[ExItV2Sample] = dataset['train']
    val_samples: list[ExItV2Sample] = dataset['val']

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = make_grad_scaler(amp_dtype)
    steps_per_epoch = max(1, math.ceil(len(train_samples) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    global_step = 0

    def _eval_split(samples: list[ExItV2Sample]) -> dict:
        model.eval()
        kl_s_sum, kl_f_sum, kl_r_sum, v_sum = 0.0, 0.0, 0.0, 0.0
        n_s, n_f, n_r, n_all, n_v = 0, 0, 0, 0, 0
        agree_f = 0
        with torch.no_grad():
            for start in range(0, len(samples), batch_size):
                chunk = samples[start:start + batch_size]
                batch = collate_v9([unpack_encoded_v9(s.packed_v9) for s in chunk], dev)
                max_k = batch['mask'].shape[1]
                t_probs = torch.zeros((len(chunk), max_k), dtype=torch.float32, device=dev)
                v_t = torch.tensor([_sample_value_target(s, mc_blend) for s in chunk], dtype=torch.float32, device=dev)
                v_valid = torch.tensor(
                    [0.0 if int(getattr(s, 'failed_branches', 0) or 0) > 0 else 1.0 for s in chunk],
                    dtype=torch.float32, device=dev,
                )
                flags = []
                for i, s in enumerate(chunk):
                    has_fb = int(getattr(s, 'failed_branches', 0) or 0) > 0
                    clean_f = _is_clean_flip(s, min_world_agreement, min_q_margin, high_value_q_margin)
                    use_prior = (not s.searched) or has_fb or (s.flipped and drop_noisy_flips and not clean_f)
                    src = s.prior_probs if use_prior else s.target_probs
                    t_probs[i, :len(src)] = torch.from_numpy(src.astype(np.float32)).to(dev)
                    flags.append((not use_prior, clean_f))
                dist, vals = model(batch)
                kls = _legal_kl(t_probs, dist.logits, batch['mask']).cpu().tolist()
                preds = dist.logits.argmax(dim=-1).cpu().tolist()
                tgts = t_probs.argmax(dim=-1).cpu().tolist()
                v_sum += float((((vals.float() - v_t) ** 2) * v_valid).sum().item())
                n_v += int(v_valid.sum().item())
                n_all += len(chunk)
                for (is_s, is_f), kv, pr, tg in zip(flags, kls, preds, tgts):
                    if is_s:
                        kl_s_sum += kv; n_s += 1
                        if is_f:
                            kl_f_sum += kv; n_f += 1
                            if pr == tg:
                                agree_f += 1
                    else:
                        kl_r_sum += kv; n_r += 1
        sel_loss = (kl_s_sum / max(1, n_s)) + (kl_r_sum / max(1, n_r)) * 0.5 + (v_sum / max(1, n_v)) * 0.1
        return {
            'samples': n_all,
            'searched_samples': n_s,
            'clean_flips': n_f,
            'searched_kl': round(kl_s_sum / max(1, n_s), 5),
            'flipped_kl': round(kl_f_sum / max(1, n_f), 5) if n_f else 0.0,
            'flipped_agree': round(agree_f / max(1, n_f), 5) if n_f else 0.0,
            'replay_kl': round(kl_r_sum / max(1, n_r), 5),
            'value_mse': round(v_sum / max(1, n_v), 5),
            'selection_loss': round(sel_loss, 5),
        }

    epoch0_val = _eval_split(val_samples)
    best_sel = float('inf')
    best_val = epoch0_val
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_samples)))
        random.shuffle(order)
        t_ep = time.perf_counter()
        loss_sum, n_seen = 0.0, 0

        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            chunk = [train_samples[j] for j in idxs]
            batch = collate_v9([unpack_encoded_v9(s.packed_v9) for s in chunk], dev)
            max_k = batch['mask'].shape[1]
            t_probs = torch.zeros((len(chunk), max_k), dtype=torch.float32, device=dev)
            w_vec = torch.ones(len(chunk), dtype=torch.float32, device=dev)
            v_t = torch.tensor([_sample_value_target(s, mc_blend) for s in chunk], dtype=torch.float32, device=dev)
            v_valid = torch.tensor(
                [0.0 if int(getattr(s, 'failed_branches', 0) or 0) > 0 else 1.0 for s in chunk],
                dtype=torch.float32, device=dev,
            )
            for i, s in enumerate(chunk):
                has_fb = int(getattr(s, 'failed_branches', 0) or 0) > 0
                clean_f = _is_clean_flip(s, min_world_agreement, min_q_margin, high_value_q_margin)
                use_prior = (not s.searched) or has_fb or (s.flipped and drop_noisy_flips and not clean_f)
                src = s.prior_probs if use_prior else s.target_probs
                t_probs[i, :len(src)] = torch.from_numpy(src.astype(np.float32)).to(dev)
                if clean_f:
                    w_vec[i] = float(flipped_weight)
                elif use_prior:
                    w_vec[i] = float(replay_kl_coef)

            global_step += 1
            prog = min(1.0, global_step / max(1, total_steps))
            cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg['lr'] = cur_lr

            with torch.no_grad():
                ref_dist, _ = anchor_model(batch)
                ref_p = ref_dist.probs.float()

            opt.zero_grad(set_to_none=True)
            with amp_autocast(dev, amp_dtype):
                dist, vals = model(batch)
                kl_vec = _legal_kl(t_probs, dist.logits, batch['mask'])
                anc_vec = _legal_kl(ref_p, dist.logits, batch['mask'])
                pol_loss = (kl_vec * w_vec).sum() / w_vec.sum().clamp(min=1e-6)
                v_loss = _masked_value_mse(vals.float(), v_t, v_valid)
                loss = pol_loss + anchor_kl_coef * anc_vec.mean() + value_coef * v_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            loss_sum += float(loss.item()) * len(chunk)
            n_seen += len(chunk)

        val_m = _eval_split(val_samples)
        row = {
            'epoch': ep,
            'train_loss': round(loss_sum / max(1, n_seen), 5),
            'val': val_m,
            'lr': round(cur_lr, 7),
            'seconds': round(time.perf_counter() - t_ep, 1),
        }
        history.append(row)
        print(json.dumps({'mode': 'b4_exit_epoch', **row}, ensure_ascii=False), flush=True)

        save_v2_policy_checkpoint(out / 'latest.pt', model, encoder_v9, tier=tier, meta={'stage': 'b4_exit', 'epoch': ep, 'val': val_m})
        if val_m['selection_loss'] < best_sel:
            best_sel = val_m['selection_loss']
            best_val = val_m
            save_v2_policy_checkpoint(out / 'best.pt', model, encoder_v9, tier=tier, meta={'stage': 'b4_exit', 'epoch': ep, 'val': val_m})

    summary = {
        'mode': 'b4_exit_done',
        'tier': tier,
        'studentParams': count_trainable_params(model),
        'output': str(out),
        'bestCheckpoint': str(out / 'best.pt'),
        'datasetStats': dataset['stats'],
        'epoch0Val': epoch0_val,
        'bestVal': best_val,
        'history': history,
    }
    atomic_write_json(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def collect_exit_v2_dataset_parallel(
    *,
    policy_checkpoint: Path | str,
    value_checkpoint: Path | str,
    games: int = 800,
    workers: int = 4,
    envs_per_worker: int = 2,
    deck_spec: str = 'all11',
    deck_weights: str | dict | None = None,
    mirror_prob: float = 0.20,
    val_ratio: float = 0.10,
    device: str = 'auto',
    seed: int = 202604,
    max_steps: int = 550,
    max_turns: int = 100,
    step_time_budget_ms: float = 0.0,
    endgame_time_budget_ms: float = 0.0,
    work_dir: Path | str | None = None,
) -> dict:
    """Break the 1-core Python GIL `EncoderV9.encode` bottleneck via `workers` independent shard processes.

    On a 10-vCPU + 32GB GPU host, `workers=4, envs_per_worker=2` runs 4 parallel Python encoders +
    8 Node `SearchEnv` workers sharing the GPU (~3x higher searched-samples/hour than 1 process!).
    """
    n_workers = max(1, min(int(workers), int(games)))
    if n_workers <= 1:
        scfg_single = build_default_exit_search_config(
            step_time_budget_ms=step_time_budget_ms,
            endgame_time_budget_ms=endgame_time_budget_ms,
        )
        return collect_exit_v2_dataset(
            policy_checkpoint=policy_checkpoint,
            value_checkpoint=value_checkpoint,
            games=games,
            envs=envs_per_worker,
            deck_spec=deck_spec,
            deck_weights=deck_weights,
            mirror_prob=mirror_prob,
            search_cfg=scfg_single,
            max_steps=max_steps,
            max_turns=max_turns,
            val_ratio=val_ratio,
            device=device,
            seed=seed,
        )

    t0 = time.perf_counter()
    tmp_ctx = tempfile.TemporaryDirectory(prefix='exit_v2_shards_') if work_dir is None else None
    shard_dir = Path(tmp_ctx.name) if tmp_ctx is not None else (Path(work_dir) / '_shards')
    shard_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_paths = []
    reused_games = 0
    env_vars = dict(os.environ)
    env_vars.setdefault('OMP_NUM_THREADS', '1')
    env_vars.setdefault('MKL_NUM_THREADS', '1')

    try:
        # Auto-resume from any intact completed shard_*.pt files in `shard_dir` (atomic `.pt.tmp -> .pt` writes)
        used_seeds: set[int] = set()
        if work_dir is not None:
            for existing in sorted(shard_dir.glob('shard_*.pt')):
                if existing.stat().st_size <= 0:
                    continue
                try:
                    sh_chk = torch.load(existing, map_location='cpu', weights_only=False)
                    st_chk = sh_chk.get('stats') or {}
                    g_done = int(st_chk.get('games', 0))
                    if g_done > 0:
                        shard_paths.append(existing)
                        reused_games += g_done
                        if 'seed' in st_chk:
                            used_seeds.add(int(st_chk['seed']))
                except Exception:
                    continue
            if reused_games > 0:
                print(json.dumps({
                    'mode': 'b4_exit_resume_shards',
                    'reusedShards': [p.name for p in shard_paths],
                    'reusedGames': reused_games,
                    'remainingGames': max(0, int(games) - reused_games),
                }, ensure_ascii=False), flush=True)

        remaining_games = max(0, int(games) - reused_games)
        if remaining_games > 0:
            active_workers = max(1, min(n_workers, remaining_games))
            base_g = remaining_games // active_workers
            rem_g = remaining_games % active_workers
            next_seed = (max(used_seeds) + 100_003) if used_seeds else int(seed)
            name_prefix = 'shard_r' if reused_games > 0 else 'shard_'
            dw_arg = json.dumps(deck_weights, ensure_ascii=False) if isinstance(deck_weights, dict) else (str(deck_weights) if deck_weights else '')
            for wi in range(active_workers):
                g_i = base_g + (1 if wi < rem_g else 0)
                suffix = wi
                s_path = shard_dir / f'{name_prefix}{suffix}.pt'
                while s_path.exists() or s_path in shard_paths:
                    suffix += 1
                    s_path = shard_dir / f'{name_prefix}{suffix}.pt'
                while next_seed in used_seeds:
                    next_seed += 100_003
                worker_seed = next_seed
                used_seeds.add(worker_seed)
                next_seed += 100_003
                shard_paths.append(s_path)
                cmd = [
                    sys.executable, '-m', 'training.v2.exit_v2',
                    '--policy', str(policy_checkpoint),
                    '--value', str(value_checkpoint),
                    '--output', str(shard_dir),
                    '--decks', str(deck_spec),
                    '--mirror-prob', str(mirror_prob),
                    '--games', str(g_i),
                    '--envs', str(envs_per_worker),
                    '--max-steps', str(max_steps),
                    '--max-turns', str(max_turns),
                    '--step-time-budget-ms', str(step_time_budget_ms),
                    '--endgame-time-budget-ms', str(endgame_time_budget_ms),
                    '--device', str(device),
                    '--seed', str(worker_seed),
                    '--shard-only',
                    '--shard-label', f'{wi + 1}/{active_workers}',
                    '--shard-out', str(s_path),
                ]
                if dw_arg:
                    cmd.extend(['--deck-weights', dw_arg])
                procs.append((wi, subprocess.Popen(cmd, env=env_vars)))

            for wi, p in procs:
                rc = p.wait()
                if rc != 0:
                    for _, op in procs:
                        if op.poll() is None:
                            op.terminate()
                    raise RuntimeError(f'ExIt v2 shard worker {wi + 1}/{active_workers} failed with exit code {rc}')

        # Merge shards with globally unique episode_ids for strict zero-leak episode train/val split
        all_exit = []
        all_val = []
        catalog = None
        encoder_meta = None
        tier = DEFAULT_TIER
        tot_games = tot_term = tot_trunc = tot_searched = tot_flipped = tot_fb = 0
        for wi, s_path in enumerate(shard_paths):
            sh = torch.load(s_path, map_location='cpu', weights_only=False)
            if catalog is None:
                catalog = sh['catalog']
                encoder_meta = sh['encoderMeta']
                tier = sh.get('tier', DEFAULT_TIER)
            ep_offset = wi * 100_000
            for s in sh['exitSamples']:
                s.episode_id += ep_offset
                all_exit.append(s)
            for vs in sh['valueSamples']:
                vs.episode_id += ep_offset
                all_val.append(vs)
            st = sh['stats']
            tot_games += int(st['games'])
            tot_term += int(st['terminated'])
            tot_trunc += int(st['truncated'])
            tot_searched += int(st['searched'])
            tot_flipped += int(st['flipped'])
            tot_fb += int(st['failedBranches'])
            # Keep shard files intact until merged `dataset.pt` is safely persisted on disk!

        tr_exit, va_exit, split_meta = split_train_val_non_overlapping(
            all_exit, val_ratio=val_ratio, seed=seed + 888
        )
        tr_val, va_val, val_split_meta = split_train_val_non_overlapping(
            all_val, val_ratio=val_ratio, seed=seed + 888
        )
        wall = time.perf_counter() - t0
        return {
            'catalog': catalog,
            'encoderMeta': encoder_meta,
            'tier': tier,
            'train': tr_exit,
            'val': va_exit,
            'valueDataset': {
                'catalog': catalog,
                'encoderMeta': encoder_meta,
                'train': tr_val,
                'val': va_val,
                'stats': {
                    'games': tot_games, 'trainSamples': len(tr_val), 'valSamples': len(va_val),
                    **val_split_meta, 'source': 'exit_v2',
                },
            },
            'stats': {
                'games': tot_games,
                'terminated': tot_term,
                'truncated': tot_trunc,
                'trainSamples': len(tr_exit),
                'valSamples': len(va_exit),
                **split_meta,
                'searched': tot_searched,
                'flipped': tot_flipped,
                'failedBranches': tot_fb,
                'exportedValueSamples': len(all_val),
                'workers': n_workers,
                'envsPerWorker': int(envs_per_worker),
                'collectionSeconds': round(wall, 2),
                'searchedPerHour': round(tot_searched * 3600.0 / max(wall, 1e-3), 1),
                'seed': seed,
            },
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    ap = argparse.ArgumentParser(description='Stage B4: Both-Sides Search ExIt v2 (Encoder v9)')
    ap.add_argument('--policy', type=str, required=True)
    ap.add_argument('--value', type=str, required=True)
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--decks', type=str, default='all11')
    ap.add_argument('--deck-weights', type=str, default='', help='Optional deck sampling weights (e.g. preset-gholdengo=2.0,preset-froslass=2.0)')
    ap.add_argument('--mirror-prob', type=float, default=0.20)
    ap.add_argument('--games', type=int, default=800)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--envs', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--step-time-budget-ms', type=float, default=0.0)
    ap.add_argument('--endgame-time-budget-ms', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=4e-5)
    ap.add_argument('--lr-end', type=float, default=5e-6)
    ap.add_argument('--dataset-cache', type=str, default='')
    ap.add_argument('--force-collect', action='store_true', help='Ignore existing --dataset-cache and collect fresh shards')
    ap.add_argument('--export-value-dataset', type=str, default='')
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202604)
    ap.add_argument('--shard-only', action='store_true')
    ap.add_argument('--shard-label', type=str, default='')
    ap.add_argument('--shard-out', type=str, default='')
    args = ap.parse_args()

    if args.shard_only:
        # Always use the canonical full-strength ExIt search config (NEVER downgrade to depth=1/worlds=2!)
        scfg_sh = build_default_exit_search_config(
            step_time_budget_ms=args.step_time_budget_ms,
            endgame_time_budget_ms=args.endgame_time_budget_ms,
        )
        sh = collect_exit_v2_dataset(
            policy_checkpoint=args.policy,
            value_checkpoint=args.value,
            games=args.games,
            envs=args.envs,
            deck_spec=args.decks,
            deck_weights=(args.deck_weights or None),
            mirror_prob=args.mirror_prob,
            search_cfg=scfg_sh,
            max_steps=args.max_steps,
            max_turns=args.max_turns,
            device=args.device,
            seed=args.seed,
            shard_label=args.shard_label,
            raw_return=True,
        )
        out_p = Path(args.shard_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix('.pt.tmp')
        torch.save(sh, tmp_p)
        tmp_p.replace(out_p)
        return

    cache_p = Path(args.dataset_cache) if args.dataset_cache else None
    dataset = None
    if cache_p and cache_p.exists() and not args.force_collect:
        loaded_ds = torch.load(cache_p, map_location='cpu', weights_only=False)
        cached_g = int((loaded_ds.get('stats') or {}).get('games', 0))
        if cached_g >= int(args.games):
            dataset = loaded_ds
            print(json.dumps({'mode': 'b4_exit_cache_hit', 'cache': str(cache_p), 'cachedGames': cached_g}, ensure_ascii=False), flush=True)
        else:
            print(json.dumps({'mode': 'b4_exit_cache_too_small', 'cache': str(cache_p), 'cachedGames': cached_g, 'requestedGames': int(args.games)}, ensure_ascii=False), flush=True)
    if dataset is None:
        dataset = collect_exit_v2_dataset_parallel(
            policy_checkpoint=args.policy,
            value_checkpoint=args.value,
            games=args.games,
            workers=args.workers,
            envs_per_worker=args.envs,
            deck_spec=args.decks,
            deck_weights=(args.deck_weights or None),
            mirror_prob=args.mirror_prob,
            max_steps=args.max_steps,
            max_turns=args.max_turns,
            step_time_budget_ms=args.step_time_budget_ms,
            endgame_time_budget_ms=args.endgame_time_budget_ms,
            device=args.device,
            seed=args.seed,
            work_dir=args.output,
        )
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_p.with_suffix('.pt.tmp')
            torch.save(dataset, tmp_cache)
            tmp_cache.replace(cache_p)
            # Only delete completed shard files AFTER `dataset.pt` is atomically persisted on disk!
            shard_dir = Path(args.output) / '_shards'
            if shard_dir.exists():
                for sp in shard_dir.glob('shard_*.pt'):
                    sp.unlink(missing_ok=True)

    if args.export_value_dataset and dataset.get('valueDataset'):
        vp = Path(args.export_value_dataset)
        vp.parent.mkdir(parents=True, exist_ok=True)
        tmp_vp = vp.with_suffix('.pt.tmp')
        torch.save(dataset['valueDataset'], tmp_vp)
        tmp_vp.replace(vp)

    train_exit_v2(
        dataset,
        init_checkpoint=args.policy,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
