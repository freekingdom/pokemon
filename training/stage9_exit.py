"""Stage 9.2 Expert Iteration: Multi-Process Closed-Decklist Search Distillation.

Collects search-improved action distributions `(improved_probs, search_value)` using the
Stage 9.1 closed-decklist Gumbel searcher (`Root + Board-Choice` + decoupled `ValueNet`)
across all 19 decks, and gently distills them back into the fast neural policy with
anti-forgetting Anchor-KL replay so the raw neural network improves without search at
inference time.

Key safety invariants:
- ZERO hardcoded card-specific tactics; all search improvements come from closed-decklist
  multi-turn lookahead + calibrated `ValueNet`.
- ZERO fingerprint drift: never modifies any frozen Stage 6/7/8 layout or rules files.
- Native multi-process sharding (`--workers W --envs-per-worker E`) saturates multi-core
  CPUs (e.g. 12-core AutoDL + RTX 4090) safely without `fork()` + CUDA hazards.
- Strict episode-level train/val split (empty episodes filtered first, zero overlap verified).
- Value loss trains strictly on calibrated `is_searched` samples (never polluting Critic
  with old uncalibrated policy-critic values from replay states).
- Output checkpoints (`best.pt`, `latest.pt`) use standard `formatVersion: 5` so
  `stage7.sh eval-ab --full` and local web inference load them directly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.stage10_pool import bind_curriculum, parse_decks
from training.rl.architectures import architecture_fingerprint
from training.rl.config import load_config, resolve_device
from training.rl.encoding import Encoder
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
from training.rl.network import collate
from training.rl.session import PolicySession
from training.rl.stage7_audit import AuditSession
from training.rl.stage8 import (
    build_policy_network,
    load_checkpoint_network,
    load_reference_compat,
)
from training.rl.checkpoint import atomic_json
from training.stage8_distill import save_distilled_checkpoint
from training.stage9_value_net import (
    EpisodeAuxTracker,
    VALUE_DATASET_VERSION,
    ValueSample,
    _phase_bucket,
    load_value_network,
)


EXIT_DATASET_VERSION = 1


@dataclass
class ExitSample:
    encoded: object
    target_probs: np.ndarray     # float32 [n_legal_tokens], sums to 1.0 on legal mask
    anchor_probs: np.ndarray     # float32 [n_legal_tokens], frozen init policy prior
    target_action: int           # argmax of target_probs on legal mask
    anchor_action: int           # argmax of anchor_probs on legal mask
    search_value: float          # calibrated search_value in [-1, 1]
    terminal_value: float        # +1 / -1 / 0 from learner seat if terminated
    has_terminal: bool           # True iff episode terminated cleanly (not truncated)
    is_searched: bool            # True iff GumbelISSearcher actually expanded & succeeded
    is_root: bool                # True iff decision.kind == 'action'
    flipped_top1: bool           # True iff searched top-1 != anchor top-1
    episode_id: int
    deck_id: str
    is_custom: bool
    world_agreement: float | None = None
    q_margin: float | None = None
    tiebreak_flip: bool = False
    failed_branches: int = 0
    turn: int = 0
    opponent_deck_id: str = ''


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}')
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _norm_legal_probs(probs, mask) -> np.ndarray:
    legal = np.asarray(mask, dtype=bool)
    p = np.asarray(probs[:len(legal)], dtype=np.float64).copy()
    p = np.where(legal, np.maximum(p, 0.0), 0.0)
    s = float(p.sum())
    if s > 0.0 and math.isfinite(s):
        p /= s
    else:
        p[legal] = 1.0 / max(1, int(legal.sum()))
    return p.astype(np.float32)


def build_exit_schedule(
    curriculum,
    *,
    games: int,
    opponent_names: list[str],
    seed: int = 921001,
    learner_decks: list[str] | None = None,
    opponent_decks: list[str] | None = None,
) -> list[dict]:
    """Build a balanced, deterministic episode schedule across all 19 decks & opponents."""
    all_decks = list(curriculum.presets) + list(curriculum.custom)
    l_decks = list(learner_decks) if learner_decks else list(all_decks)
    o_decks = list(opponent_decks) if opponent_decks else list(all_decks)
    for d in l_decks + o_decks:
        if d not in all_decks:
            raise ValueError(f'Unknown deck id: {d}')
    if not opponent_names:
        raise ValueError('opponent_names must not be empty')

    rng = random.Random(int(seed))
    specs = []
    # Cycle learner decks evenly (shuffled per cycle) and randomize opponent decks + pool
    deck_cycle = []
    while len(deck_cycle) < games:
        block = list(l_decks)
        rng.shuffle(block)
        deck_cycle.extend(block)
    deck_cycle = deck_cycle[:games]

    opp_deck_cycle = []
    while len(opp_deck_cycle) < games:
        block = list(o_decks)
        rng.shuffle(block)
        opp_deck_cycle.extend(block)
    opp_deck_cycle = opp_deck_cycle[:games]

    for idx in range(games):
        ld = deck_cycle[idx]
        od = opp_deck_cycle[idx]
        opp_name = opponent_names[idx % len(opponent_names)]
        first = idx % 2
        l_seat = (idx // 2) % 2
        decks = [ld, od] if l_seat == 0 else [od, ld]
        specs.append({
            'index': idx,
            'seed': int((seed + idx * 1009) & 0xffffffff),
            'learnerDeck': ld,
            'opponentDeck': od,
            'opponentName': opp_name,
            'learnerSeat': l_seat,
            'first': first,
            'decks': decks,
        })
    return specs


def _resolve_deck_arg(curriculum, deck_id: str):
    return curriculum.custom[deck_id] if deck_id in curriculum.custom else deck_id


def collect_exit_episodes(
    env,
    encoder: Encoder,
    learner_model,
    opp_models_by_name: dict,
    curriculum,
    cfg: dict,
    specs: list[dict],
    *,
    device: str,
    search_cfg: SearchConfig,
    custom_deck_file: str | None = None,
    value_eval_fn=None,
    replay_keep_prob: float = 0.45,
    explore_temp: float = 0.0,
    both_sides_search: bool = False,
    seed: int = 921001,
    progress_every: int = 20,
    on_progress=None,
) -> tuple[list[dict], dict]:
    """Run closed-decklist Gumbel search episodes and collect searched + anchor-replay samples.

    When `both_sides_search=True`, BOTH seats run closed-decklist search with isolated per-seat
    `BeliefTracker`s and export both ExIt policy targets and stratified V4 `ValueSample`s
    (2x samples per game on 100% real high-strength search trajectories!).
    """
    session_cfg = {
        **cfg,
        'allow_concede': False,
        'merge_zero_cost_retreat': cfg.get('merge_zero_cost_retreat', True),
        'loop_review_after': cfg.get('loop_review_after', 3),
        'loop_stop_after': cfg.get('loop_stop_after', 8),
    }
    num_envs = len(env._workers) if hasattr(env, '_workers') else 1
    num_slots = min(num_envs, len(specs))
    search_envs = [
        SearchEnv(custom_deck_file=custom_deck_file, max_steps=cfg['max_steps'], max_turns=cfg['max_turns'])
        for _ in range(num_slots)
    ]
    searcher = GumbelISSearcher(
        encoder, learner_model, device, search_cfg,
        sim_session_config=session_cfg,
        value_eval_fn=value_eval_fn,
    )
    rng = random.Random(int(seed) + 31337)

    t0 = time.monotonic()
    episodes = []
    stats = {
        'games': 0,
        'terminated': 0,
        'truncated': 0,
        'wins': 0,
        'rootDecisions': 0,
        'rootSearched': 0,
        'rootFlipped': 0,
        'choiceDecisions': 0,
        'choiceSearched': 0,
        'choiceFlipped': 0,
        'koPromotionsSearched': 0,
        'koPromotionsFlipped': 0,
        'ply2Splits': 0,
        'unanimousFlips': 0,
        'majorityFlips': 0,
        'searchedSamples': 0,
        'replaySamples': 0,
        'totalSimSteps': 0,
        'failedBranches': 0,
        'policyLoops': 0,
    }
    next_spec = 0

    def _make_side_state(tracker_id: str | None):
        return {
            'tracker_id': tracker_id,
            'step_counter': 0,
            'tx_root': None,
            'planned_sig': None,
            'planned_turn': None,
            'planned_choice_id': None,
            'planned_choice_sigs': None,
            'planned_choice_meta': None,
            'raw_records': [],
            'value_candidates': [],
        }

    def open_slot(env_id: int):
        nonlocal next_spec
        if next_spec >= len(specs):
            return None
        spec = specs[next_spec]
        next_spec += 1
        env_decks = [_resolve_deck_arg(curriculum, d) for d in spec['decks']]
        pkt = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        l_seat = spec['learnerSeat']
        o_seat = 1 - l_seat
        tracker_id = f"ex_{spec['index']}"
        search_envs[env_id].belief_create(tracker_id, l_seat)
        if pkt['player'] == l_seat:
            search_envs[env_id].belief_observe(tracker_id, pkt)
        opp_tracker_id = None
        if both_sides_search:
            opp_tracker_id = f"ex_o_{spec['index']}"
            search_envs[env_id].belief_create(opp_tracker_id, o_seat)
            if pkt['player'] == o_seat:
                search_envs[env_id].belief_observe(opp_tracker_id, pkt)
        aux_tracker = EpisodeAuxTracker()
        aux_tracker.observe_packet(pkt)
        return {
            'spec': spec,
            'packet': pkt,
            'sessions': [
                AuditSession(encoder, session_cfg),
                AuditSession(encoder, session_cfg) if both_sides_search else PolicySession(encoder, session_cfg),
            ],
            'search_env': search_envs[env_id],
            'sides': [_make_side_state(tracker_id), _make_side_state(opp_tracker_id)],
            'aux_tracker': aux_tracker,
        }

    def record_submitted(side_state, pkt_before, selection):
        if selection is None:
            return
        d = pkt_before.get('decision') or {}
        if d.get('kind') == 'action':
            cand = next((c for c in (d.get('candidates') or []) if c['id'] == selection.get('actionId')), None)
            if cand is not None and pkt_before['observation']['state']['phase'] == 'play':
                side_state['tx_root'] = {
                    'visibleState': pkt_before['observation']['state'],
                    'knownDeckTop': pkt_before['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(cand['action']),
                    'prefixSelections': [],
                }
            else:
                side_state['tx_root'] = None
        elif d.get('kind') == 'choice' and side_state.get('tx_root') is not None:
            if (d.get('choice') or {}).get('view'):
                side_state['tx_root'] = None
                return
            sem = semantic_choice_selection(pkt_before, selection)
            if sem is None:
                side_state['tx_root'] = None
            else:
                side_state['tx_root']['prefixSelections'].append(sem)

    try:
        slots = {}
        for i in range(num_slots):
            s = open_slot(i)
            if s is not None:
                slots[i] = s

        while slots:
            forced_steps = []
            searched_rows = []  # (env_id, seat, enc, side_idx)
            opp_rows_by_name = {}

            for env_id in sorted(slots):
                slot = slots[env_id]
                pkt = slot['packet']
                l_seat = slot['spec']['learnerSeat']
                seat = int(pkt['player'])
                side_idx = 0 if seat == l_seat else 1
                sess = slot['sessions'][side_idx]

                forced = sess.forced_request(pkt)
                if forced is not None:
                    forced_steps.append((env_id, seat, forced, None))
                    continue

                enc, fb = sess.prepare(pkt)
                if fb['stop']:
                    after = env.truncate('policy_loop', env_id=env_id)
                    slot['packet'] = after
                    for s in slot['sessions']:
                        s.result(after)
                    continue
                if side_idx == 0 or both_sides_search:
                    searched_rows.append((env_id, seat, enc, side_idx))
                else:
                    oname = slot['spec']['opponentName']
                    opp_rows_by_name.setdefault(oname, []).append((env_id, seat, enc))

            pending_actions = []  # (env_id, seat, pkt_before, ctrl, tok, sel, tr, side_idx)

            # 1. Batched prior + closed-decklist search (learner only, OR both seats when both_sides_search=True!)
            if searched_rows:
                l_batch = collate([r[2] for r in searched_rows], device)
                with torch.no_grad():
                    dist, vals = learner_model(l_batch)
                    probs_np = dist.probs.detach().cpu().numpy()
                    if value_eval_fn is not None:
                        vals_list = value_eval_fn(l_batch).detach().cpu().tolist()
                    else:
                        vals_list = vals.detach().cpu().tolist()

                search_reqs = []
                search_row_map = []
                planned_choice_steps = []  # (row_i, env_id, seat, enc, side_idx, val_f, ptok, pmeta)
                for row_i, ((env_id, seat, enc, side_idx), val_f) in enumerate(zip(searched_rows, vals_list)):
                    slot = slots[env_id]
                    s_state = slot['sides'][side_idx]
                    pkt = slot['packet']
                    kind = (pkt.get('decision') or {}).get('kind')
                    state_cur = (pkt.get('observation') or {}).get('state') or {}
                    cur_turn = int(state_cur.get('turn') or 0)
                    plan_sig = None
                    if kind == 'action':
                        s_state['planned_choice_id'] = None
                        s_state['planned_choice_sigs'] = None
                        s_state['planned_choice_meta'] = None
                        stats['rootDecisions'] += 1
                        if state_cur.get('phase') == 'play':
                            s_state['value_candidates'].append((enc, slot['aux_tracker'].snapshot_meta(pkt, seat)))
                            plan_sig = s_state['planned_sig'] if s_state['planned_turn'] == cur_turn else None
                        s_state['planned_sig'] = None
                        s_state['planned_turn'] = None
                    elif kind == 'choice':
                        dec_id = (pkt.get('decision') or {}).get('id')
                        if s_state.get('planned_choice_id') != dec_id:
                            s_state['planned_choice_id'] = None
                            s_state['planned_choice_sigs'] = None
                            s_state['planned_choice_meta'] = None
                        if s_state.get('planned_choice_sigs'):
                            ptok, prem = match_planned_choice_token(
                                pkt, slot['sessions'][side_idx].controller, enc, s_state['planned_choice_sigs']
                            )
                            if ptok is not None:
                                s_state['planned_choice_sigs'] = prem
                                planned_choice_steps.append((row_i, env_id, seat, enc, side_idx, float(val_f), int(ptok), s_state.get('planned_choice_meta')))
                                continue
                            s_state['planned_choice_id'] = None
                            s_state['planned_choice_sigs'] = None
                            s_state['planned_choice_meta'] = None
                        stats['choiceDecisions'] += 1

                    # Pass active ChoiceController for board/hand/deck-choice search when in choice menu
                    ctrl_peek = slot['sessions'][side_idx].controller if kind == 'choice' else None
                    seed_salt = 0 if side_idx == 0 else 104729
                    req_seed = int((slot['spec']['seed'] + s_state['step_counter'] * 4099 + seed_salt) & 0xffffffff)
                    search_reqs.append(SearchRequest(
                        game_id=f"ex_{slot['spec']['index']}_s{side_idx}",
                        packet=pkt,
                        encoded=enc,
                        prior_probs=probs_np[row_i],
                        root_value=float(val_f),
                        search_env=slot['search_env'],
                        seed=req_seed,
                        tracker_id=s_state['tracker_id'],
                        session_history=slot['sessions'][side_idx].history,
                        controller=ctrl_peek,
                        tx_root=s_state.get('tx_root'),
                        planned_action_sig=plan_sig,
                    ))
                    search_row_map.append((row_i, env_id, seat, enc, side_idx, float(val_f)))

                for row_i, env_id, seat, enc, side_idx, val_f, ptok, pmeta in planned_choice_steps:
                    slot = slots[env_id]
                    s_state = slot['sides'][side_idx]
                    pkt = slot['packet']
                    cur_turn = int(((pkt.get('observation') or {}).get('state') or {}).get('turn') or 0)
                    # Record supervised ExIt sample for follow-up picks of a searched multi-pick combo
                    if isinstance(pmeta, dict):
                        anchor_p = _norm_legal_probs(probs_np[row_i], enc.mask)
                        anchor_act = deterministic_argmax_probs(anchor_p, enc.mask)
                        one_hot = np.zeros_like(anchor_p, dtype=np.float32)
                        one_hot[int(ptok)] = 1.0
                        target_p = _norm_legal_probs(0.90 * one_hot + 0.10 * anchor_p, enc.mask)
                        s_state['raw_records'].append({
                            'encoded': enc,
                            'target_probs': target_p,
                            'anchor_probs': anchor_p,
                            'target_action': int(ptok),
                            'anchor_action': int(anchor_act),
                            'search_value': float(max(-1.0, min(1.0, pmeta.get('search_value', val_f)))),
                            'is_searched': True,
                            'is_root': False,
                            'flipped_top1': bool(int(ptok) != int(anchor_act)),
                            'world_agreement': float(pmeta.get('world_agreement', 1.0)),
                            'q_margin': float(pmeta.get('q_margin', 0.0)),
                            'tiebreak_flip': bool(pmeta.get('tiebreak_flip', False)),
                            'turn': cur_turn,
                        })
                        stats['searchedSamples'] += 1
                    ctrl, tok, sel, tr = slot['sessions'][side_idx].begin_step(
                        pkt, int(ptok), {}, float(pmeta.get('search_value', val_f) if isinstance(pmeta, dict) else val_f), capture_trace=False,
                    )
                    if sel is None:
                        slot['packet'], _ = slot['sessions'][side_idx].finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        s_state['planned_choice_id'] = None
                        s_state['planned_choice_sigs'] = None
                        s_state['planned_choice_meta'] = None
                        pending_actions.append((env_id, seat, pkt, ctrl, tok, sel, tr, side_idx))

                s_results = searcher.search_batch(search_reqs) if search_reqs else []
                for (row_i, env_id, seat, enc, side_idx, val_f), res in zip(search_row_map, s_results):
                    slot = slots[env_id]
                    s_state = slot['sides'][side_idx]
                    pkt = slot['packet']
                    kind = (pkt.get('decision') or {}).get('kind')
                    cur_turn = int(((pkt.get('observation') or {}).get('state') or {}).get('turn') or 0)
                    is_root = (kind == 'action')
                    anchor_p = _norm_legal_probs(probs_np[row_i], enc.mask)
                    anchor_act = deterministic_argmax_probs(anchor_p, enc.mask)

                    stats['totalSimSteps'] += int(res.sim_steps)
                    stats['failedBranches'] += int(res.failed_branches)
                    stats['ply2Splits'] += int(getattr(res, 'ply2_splits', 0))

                    if res.searched:
                        if res.planned_next_action_sig:
                            s_state['planned_sig'] = res.planned_next_action_sig
                            s_state['planned_turn'] = cur_turn
                        if res.planned_choice_option_sigs:
                            s_state['planned_choice_id'] = (pkt.get('decision') or {}).get('id')
                            s_state['planned_choice_sigs'] = list(res.planned_choice_option_sigs)
                            s_state['planned_choice_meta'] = {
                                'search_value': float(max(-1.0, min(1.0, res.search_value))),
                                'world_agreement': float(getattr(res, 'world_agreement', 1.0)),
                                'q_margin': float(getattr(res, 'q_margin', 0.0)),
                                'tiebreak_flip': bool(getattr(res, 'tiebreak_flip', False)),
                            }
                        if is_root:
                            stats['rootSearched'] += 1
                            if res.flipped_top1:
                                stats['rootFlipped'] += 1
                        else:
                            stats['choiceSearched'] += 1
                            if res.flipped_top1:
                                stats['choiceFlipped'] += 1
                            if getattr(res, 'ko_promotion', False):
                                stats['koPromotionsSearched'] += 1
                                if res.flipped_top1:
                                    stats['koPromotionsFlipped'] += 1
                        wa = float(getattr(res, 'world_agreement', 1.0))
                        qm = float(getattr(res, 'q_margin', 0.0))
                        if res.flipped_top1:
                            if wa >= 0.99:
                                stats['unanimousFlips'] += 1
                            if wa >= 0.66:
                                stats['majorityFlips'] += 1
                        target_p = _norm_legal_probs(res.improved_probs, enc.mask)
                        target_act = int(res.action_index)
                        s_state['raw_records'].append({
                            'encoded': enc,
                            'target_probs': target_p,
                            'anchor_probs': anchor_p,
                            'target_action': target_act,
                            'anchor_action': int(anchor_act),
                            'search_value': float(max(-1.0, min(1.0, res.search_value))),
                            'is_searched': True,
                            'is_root': bool(is_root),
                            'flipped_top1': bool(res.flipped_top1),
                            'world_agreement': wa,
                            'q_margin': qm,
                            'tiebreak_flip': bool(getattr(res, 'tiebreak_flip', False)),
                            'failed_branches': int(getattr(res, 'failed_branches', 0) or 0),
                            'turn': cur_turn,
                        })
                        stats['searchedSamples'] += 1
                        # Play from improved distribution (greedy by default, or mild temp exploration)
                        if explore_temp > 0.0 and is_root:
                            logits = np.log(np.maximum(target_p, 1e-8)) / float(explore_temp)
                            logits = np.where(enc.mask, logits, -1e9)
                            logits -= float(logits.max())
                            exps = np.where(enc.mask, np.exp(np.clip(logits, -60.0, 60.0)), 0.0)
                            sp = exps / max(float(exps.sum()), 1e-12)
                            chosen_act = int(rng.choices(range(len(sp)), weights=sp.tolist(), k=1)[0])
                        else:
                            chosen_act = int(res.action_index)
                    else:
                        # Subsample unsearched decisions as frozen-anchor replay to prevent forgetting
                        if replay_keep_prob > 0.0 and rng.random() < replay_keep_prob:
                            s_state['raw_records'].append({
                                'encoded': enc,
                                'target_probs': anchor_p,
                                'anchor_probs': anchor_p,
                                'target_action': int(anchor_act),
                                'anchor_action': int(anchor_act),
                                'search_value': float(max(-1.0, min(1.0, val_f))),
                                'is_searched': False,
                                'is_root': bool(is_root),
                                'flipped_top1': False,
                                'world_agreement': 1.0,
                                'q_margin': 0.0,
                                'turn': cur_turn,
                            })
                            stats['replaySamples'] += 1
                        chosen_act = int(anchor_act)

                    ctrl, tok, sel, tr = slot['sessions'][side_idx].begin_step(
                        pkt, int(chosen_act), {}, float(res.search_value if res.searched else val_f), capture_trace=False,
                    )
                    if sel is None:
                        slot['packet'], _ = slot['sessions'][side_idx].finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        s_state['planned_choice_id'] = None
                        s_state['planned_choice_sigs'] = None
                        s_state['planned_choice_meta'] = None
                        pending_actions.append((env_id, seat, pkt, ctrl, tok, sel, tr, side_idx))

            # 2. Batched opponent inference (fast raw neural policy, only when both_sides_search=False)
            for oname, rows in opp_rows_by_name.items():
                omodel = opp_models_by_name[oname]
                obatch = collate([r[2] for r in rows], device)
                with torch.no_grad():
                    odist, ovals = omodel(obatch)
                    oprobs = odist.probs.detach().cpu().numpy()
                    ovals_list = ovals.detach().cpu().tolist()
                for row_i, ((env_id, seat, enc), oval_f) in enumerate(zip(rows, ovals_list)):
                    slot = slots[env_id]
                    pkt = slot['packet']
                    act_i = deterministic_argmax_probs(oprobs[row_i], enc.mask)
                    ctrl, tok, sel, tr = slot['sessions'][1].begin_step(pkt, int(act_i), {}, float(oval_f), capture_trace=False)
                    if sel is None:
                        slot['packet'], _ = slot['sessions'][1].finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        pending_actions.append((env_id, seat, pkt, ctrl, tok, sel, tr, 1))

            # 3. Step real environments
            step_cmds = {}
            step_meta = {}
            loop_done = []

            for env_id, seat, forced, reason in forced_steps:
                if reason == 'loop':
                    loop_done.append(env_id)
                else:
                    step_cmds[env_id] = forced
                    step_meta[env_id] = ('forced', seat, slots[env_id]['packet'], None)

            for env_id, seat, pkt_before, ctrl, tok, sel, tr, side_idx in pending_actions:
                step_cmds[env_id] = sel
                step_meta[env_id] = ('model', seat, pkt_before, (ctrl, tok, sel, tr, side_idx))

            if step_cmds:
                step_pairs = list(step_cmds.items())
                if hasattr(env, 'step_many') and len(step_pairs) > 1:
                    after_map = env.step_many(step_pairs)
                else:
                    after_map = {eid: env.step(sel, env_id=eid) for eid, sel in step_pairs}
                for env_id, after in after_map.items():
                    slot = slots[env_id]
                    kind_m, seat, pkt_before, payload = step_meta[env_id]
                    l_seat = slot['spec']['learnerSeat']
                    act_side = 0 if seat == l_seat else 1
                    slot['sides'][act_side]['step_counter'] += 1
                    if kind_m == 'model':
                        ctrl, tok, sel, tr, side_idx = payload
                        slot['aux_tracker'].observe_selection(pkt_before, sel)
                        if side_idx == 0 or both_sides_search:
                            record_submitted(slot['sides'][side_idx], pkt_before, sel)
                        slot['packet'], _ = slot['sessions'][side_idx].finish_step(
                            pkt_before, ctrl, tok, sel, after, tr,
                        )
                        slot['sessions'][1 - side_idx].result(slot['packet'])
                    else:
                        slot['aux_tracker'].observe_selection(pkt_before, step_cmds[env_id])
                        if act_side == 0 or both_sides_search:
                            record_submitted(slot['sides'][act_side], pkt_before, step_cmds[env_id])
                        slot['packet'] = after
                        slot['sessions'][0].result(after)
                        slot['sessions'][1].result(after)
                    slot['aux_tracker'].observe_packet(slot['packet'])

                    # Keep each seat's isolated BeliefTracker strictly synchronized with ONLY its own legal packets!
                    nxt_pkt = slot['packet']
                    nxt_dec = nxt_pkt.get('decision')
                    if nxt_dec is not None:
                        nxt_seat = int(nxt_pkt['player'])
                        nxt_side = 0 if nxt_seat == l_seat else 1
                        if nxt_side == 0 or both_sides_search:
                            tid_nxt = slot['sides'][nxt_side]['tracker_id']
                            if tid_nxt:
                                slot['search_env'].belief_observe(tid_nxt, nxt_pkt)
                            if nxt_dec.get('kind') == 'action':
                                slot['sides'][nxt_side]['tx_root'] = None
                        slot['sides'][1 - nxt_side]['tx_root'] = None

            # 4. Finalize completed or loop-stopped episodes
            finished_ids = list(loop_done)
            for env_id, slot in slots.items():
                if env_id not in finished_ids and slot['packet'].get('decision') is None:
                    finished_ids.append(env_id)

            for env_id in finished_ids:
                slot = slots[env_id]
                spec = slot['spec']
                pkt = slot['packet']
                is_loop = (env_id in loop_done)
                rel_tids = [s['tracker_id'] for s in slot['sides'] if s['tracker_id']]
                if rel_tids:
                    slot['search_env'].belief_release(rel_tids)

                terminated = (not is_loop) and bool(pkt.get('terminated'))
                truncated = is_loop or bool(pkt.get('truncated'))
                winner = None if is_loop else (pkt.get('info') or {}).get('winner')
                l_seat = spec['learnerSeat']
                won = (winner == l_seat)
                has_term = bool(terminated and not truncated)

                def _seat_terminal_z(s_seat: int) -> float:
                    if not has_term:
                        return 0.0
                    if winner == s_seat:
                        return 1.0
                    if winner == (1 - s_seat):
                        return -1.0
                    return 0.0

                stats['games'] += 1
                stats['terminated'] += int(terminated)
                stats['truncated'] += int(truncated)
                stats['wins'] += int(won)
                stats['policyLoops'] += int(is_loop or ((pkt.get('info') or {}).get('reason') == 'policy_loop'))

                deck_id = spec['learnerDeck']
                opp_deck_id = spec['opponentDeck']
                active_sides = [(0, l_seat, deck_id, opp_deck_id)]
                if both_sides_search:
                    active_sides.append((1, 1 - l_seat, opp_deck_id, deck_id))

                ep_samples = []
                ep_value_samples = []
                aux_tracker = slot['aux_tracker']
                for s_idx, s_seat, s_deck, s_opp_deck in active_sides:
                    s_state = slot['sides'][s_idx]
                    z_s = _seat_terminal_z(s_seat)
                    s_is_custom = s_deck in curriculum.custom
                    for rec in s_state['raw_records']:
                        ep_samples.append(ExitSample(
                            encoded=rec['encoded'],
                            target_probs=rec['target_probs'],
                            anchor_probs=rec['anchor_probs'],
                            target_action=rec['target_action'],
                            anchor_action=rec['anchor_action'],
                            search_value=rec['search_value'],
                            terminal_value=float(z_s),
                            has_terminal=bool(has_term),
                            is_searched=rec['is_searched'],
                            is_root=rec['is_root'],
                            flipped_top1=rec['flipped_top1'],
                            episode_id=int(spec['index']),
                            deck_id=s_deck,
                            is_custom=s_is_custom,
                            world_agreement=float(rec.get('world_agreement', 1.0)),
                            q_margin=float(rec.get('q_margin', 0.0)),
                            tiebreak_flip=bool(rec.get('tiebreak_flip', False)),
                            failed_branches=int(rec.get('failed_branches', 0) or 0),
                            turn=int(rec.get('turn', 0)),
                            opponent_deck_id=s_opp_deck,
                        ))
                    # Stratified ValueSample export for ValueNet V3/V4 flywheel (0 extra sim cost!)
                    if has_term and s_state['value_candidates']:
                        target_prob = 1.0 if z_s > 0.0 else (0.0 if z_s < 0.0 else 0.5)
                        by_phase = {'early': [], 'mid': [], 'late': []}
                        for enc_v, meta_v in s_state['value_candidates']:
                            by_phase[_phase_bucket(int(meta_v['turn']))].append((enc_v, meta_v))
                        chosen_v = []
                        per_bucket = max(1, 8 // 3)
                        ep_rng = random.Random(int(spec['seed']) + 77771 + s_idx * 1009)
                        for bname in ('early', 'mid', 'late'):
                            pool = by_phase[bname]
                            if pool:
                                k_take = min(len(pool), per_bucket)
                                chosen_v.extend(ep_rng.sample(pool, k_take))
                        if len(chosen_v) < 8:
                            used_ids = {id(x[0]) for x in chosen_v}
                            rem = [x for x in s_state['value_candidates'] if id(x[0]) not in used_ids]
                            if rem:
                                chosen_v.extend(ep_rng.sample(rem, min(len(rem), 8 - len(chosen_v))))
                        for enc_v, meta_v in chosen_v:
                            turn_v = int(meta_v['turn'])
                            ep_value_samples.append(ValueSample(
                                encoded=enc_v,
                                target_prob=float(target_prob),
                                episode_index=int(spec['index']),
                                deck_id=s_deck,
                                opponent_deck_id=s_opp_deck,
                                turn=turn_v,
                                phase_bucket=_phase_bucket(turn_v),
                                exploratory=True,
                                aux_targets=aux_tracker.compute_aux_targets(s_seat, meta_v),
                                has_aux=True,
                            ))

                episodes.append({
                    'index': int(spec['index']),
                    'learnerDeck': deck_id,
                    'opponentDeck': opp_deck_id,
                    'opponentName': spec['opponentName'],
                    'terminated': bool(terminated),
                    'truncated': bool(truncated),
                    'learnerWon': bool(won),
                    'samples': ep_samples,
                    'valueSamples': ep_value_samples,
                })

                if on_progress is not None and progress_every > 0 and (
                    len(episodes) % progress_every == 0 or len(episodes) == len(specs)
                ):
                    on_progress(len(episodes), len(specs), time.monotonic() - t0, stats)

                nxt = open_slot(env_id)
                if nxt is None:
                    del slots[env_id]
                else:
                    slots[env_id] = nxt
    finally:
        for senv in search_envs:
            senv.close()

    episodes.sort(key=lambda e: e['index'])
    stats['collectionSeconds'] = round(time.monotonic() - t0, 2)
    return episodes, stats


def split_exit_episodes(
    episodes: list[dict],
    *,
    val_fraction: float = 0.10,
    seed: int = 921001,
) -> tuple[list[ExitSample], list[ExitSample]]:
    """Leak-proof episode-level train/val split.

    Filters empty episodes FIRST, shuffles valid episode IDs deterministically, and
    asserts zero episode overlap between train and validation sets.
    """
    valid_eps = [ep for ep in episodes if ep.get('samples')]
    if not valid_eps:
        return [], []
    if val_fraction <= 0.0 or len(valid_eps) < 2:
        return [s for ep in valid_eps for s in ep['samples']], []

    order = list(valid_eps)
    random.Random(int(seed) + 7919).shuffle(order)
    val_count = max(1, min(len(order) - 1, int(round(len(order) * val_fraction))))
    val_eps = order[:val_count]
    train_eps = order[val_count:]

    train_samples = [s for ep in train_eps for s in ep['samples']]
    val_samples = [s for ep in val_eps for s in ep['samples']]
    train_ids = {s.episode_id for s in train_samples}
    val_ids = {s.episode_id for s in val_samples}
    if train_ids & val_ids:
        raise RuntimeError(f'Episode leakage detected between train and val: {train_ids & val_ids}')
    return train_samples, val_samples


def validate_exit_dataset(blob: dict, encoder: Encoder) -> tuple[list[ExitSample], list[ExitSample], dict]:
    """Strictly validate a loaded Stage 9.2 dataset before reusing it for training."""
    if not isinstance(blob, dict):
        raise ValueError('Stage 9.2 dataset must be a dict')
    if blob.get('version') != EXIT_DATASET_VERSION:
        raise ValueError(f"Unsupported Stage 9.2 dataset version: {blob.get('version')} != {EXIT_DATASET_VERSION}")
    if blob.get('encoder') != encoder.metadata:
        raise ValueError('Stage 9.2 dataset encoder metadata mismatch')
    train_samples = blob.get('train')
    val_samples = blob.get('val')
    if not isinstance(train_samples, list) or not isinstance(val_samples, list) or not train_samples:
        raise ValueError('Stage 9.2 dataset must have non-empty train list and val list')
    for s in train_samples[:64] + val_samples[:64]:
        if not isinstance(s, ExitSample):
            raise ValueError(f'Invalid sample type: {type(s)}')
        if not (np.all(np.isfinite(s.target_probs)) and np.all(np.isfinite(s.anchor_probs))):
            raise ValueError('Non-finite probability target in dataset')
        if not (-1.0001 <= float(s.search_value) <= 1.0001):
            raise ValueError(f'Out-of-range search_value: {s.search_value}')
    train_ids = {s.episode_id for s in train_samples}
    val_ids = {s.episode_id for s in val_samples}
    if train_ids & val_ids:
        raise ValueError(f'Loaded Stage 9.2 dataset has train/val episode overlap ({len(train_ids & val_ids)} ids)')
    return train_samples, val_samples, dict(blob.get('dataset') or {})


def _flip_margin(s: ExitSample) -> float:
    if not s.flipped_top1:
        return 0.0
    if s.target_action >= len(s.target_probs) or s.anchor_action >= len(s.target_probs):
        return 0.0
    return float(s.target_probs[s.target_action] - s.target_probs[s.anchor_action])


def _is_low_prior_flip(s: ExitSample, *, prior_threshold: float = 0.05) -> bool:
    if not (s.is_searched and s.flipped_top1):
        return False
    if not (0 <= s.target_action < len(s.anchor_probs)):
        return False
    return float(s.anchor_probs[s.target_action]) < float(prior_threshold)


def _is_high_value_flip_exception(s: ExitSample, *, high_value_q_margin: float = 0.30) -> bool:
    """Rescue unanimous (3/3), zero-failure, large-Q-advantage flips even when a strongly wrong
    raw prior (e.g. 95%) compresses posterior `flip_margin` below `min_flip_margin`."""
    hv_qm = float(high_value_q_margin)
    if hv_qm <= 0.0 or not (s.is_searched and s.flipped_top1):
        return False
    if int(s.__dict__.get('failed_branches', 0) or 0) != 0:
        return False
    if _flip_margin(s) <= 0.0:
        return False
    wa = s.__dict__.get('world_agreement', None)
    qm = s.__dict__.get('q_margin', None)
    if wa is None or float(wa) < 1.0 - 1e-6:
        return False
    if qm is None or float(qm) < hv_qm:
        return False
    return True


def _is_decisive_flip(
    s: ExitSample,
    *,
    min_flip_margin: float = 0.0,
    min_world_agreement: float = 0.0,
    min_q_margin: float = 0.0,
    high_value_q_margin: float = 0.30,
) -> bool:
    if not (s.is_searched and s.flipped_top1):
        return False
    if _flip_margin(s) < float(min_flip_margin):
        return _is_high_value_flip_exception(s, high_value_q_margin=high_value_q_margin)
    # Never treat legacy datasets missing `world_agreement` / `q_margin` as 100% reliable!
    if float(min_world_agreement) > 0.0:
        wa = s.__dict__.get('world_agreement', None)
        if wa is None or float(wa) < float(min_world_agreement):
            return False
    if float(min_q_margin) > 0.0:
        qm = s.__dict__.get('q_margin', None)
        if bool(s.__dict__.get('tiebreak_flip', False)):
            # Confirmed equal-outcome terminal tiebreaks (tier1_win / tier3_all_loss) have q_margin == 0.0;
            # strictly reject any negative q_margin even if tiebreak_flip was set!
            if qm is None or float(qm) < -1e-6:
                return False
        elif qm is None or float(qm) < float(min_q_margin):
            return False
    return True


def _exit_batch_loss(
    model,
    chunk: list[ExitSample],
    device: str,
    *,
    anchor_kl_coef: float = 0.15,
    replay_kl_coef: float = 1.0,
    flipped_weight: float = 1.5,
    nonflipped_weight: float = 1.0,
    flipped_one_hot_blend: float = 0.0,
    min_flip_margin: float = 0.0,
    min_world_agreement: float = 0.0,
    min_q_margin: float = 0.0,
    high_value_q_margin: float = 0.30,
    drop_noisy_flips: bool = False,
    value_coef: float = 0.25,
    value_mc_blend: float = 0.25,
):
    batch = collate([s.encoded for s in chunk], device)
    dist, value = model(batch)
    bsz, max_c = batch['mask'].shape

    t_probs = torch.zeros((bsz, max_c), dtype=torch.float32, device=device)
    a_probs = torch.zeros((bsz, max_c), dtype=torch.float32, device=device)
    decisive_flags = []
    noisy_drop_flags = []
    alpha = max(0.0, min(1.0, float(flipped_one_hot_blend)))
    min_m = max(0.0, float(min_flip_margin))
    min_wa = max(0.0, float(min_world_agreement))
    min_qm = max(0.0, float(min_q_margin))
    hv_qm = max(0.0, float(high_value_q_margin))
    for i, s in enumerate(chunk):
        nt = len(s.target_probs)
        na = len(s.anchor_probs)
        is_dec = _is_decisive_flip(
            s, min_flip_margin=min_m, min_world_agreement=min_wa,
            min_q_margin=min_qm, high_value_q_margin=hv_qm,
        )
        is_noisy = bool(drop_noisy_flips and s.is_searched and s.flipped_top1 and not is_dec)
        decisive_flags.append(is_dec)
        noisy_drop_flags.append(is_noisy)
        tp = s.anchor_probs if is_noisy else s.target_probs
        if is_dec and alpha > 0.0 and 0 <= s.target_action < nt:
            tp = (1.0 - alpha) * tp
            tp = tp.copy()
            tp[s.target_action] += alpha
        t_probs[i, :nt] = torch.from_numpy(tp)
        a_probs[i, :na] = torch.from_numpy(s.anchor_probs)

    mask = batch['mask']
    # Use Categorical's normalized log-probabilities (`dist.logits`) directly on legal actions
    # so ultra-low-prior legal actions (< 1e-8) keep full O(1) cross-entropy gradients without
    # `clamp_min(1e-8)` gradient truncation, while masking illegal `-inf` entries safely to 0.
    log_s = torch.where(mask, dist.logits, torch.zeros_like(dist.logits))

    p_t_masked = torch.where(mask, t_probs, torch.zeros_like(t_probs))
    p_a_masked = torch.where(mask, a_probs, torch.zeros_like(a_probs))

    per_target_kl = (p_t_masked * (p_t_masked.clamp_min(1e-8).log() - log_s)).sum(dim=-1).clamp_min(0.0)
    per_anchor_kl = (p_a_masked * (p_a_masked.clamp_min(1e-8).log() - log_s)).sum(dim=-1).clamp_min(0.0)

    is_searched = torch.tensor([s.is_searched for s in chunk], dtype=torch.bool, device=device)
    is_decisive = torch.tensor(decisive_flags, dtype=torch.bool, device=device)
    is_noisy_drop = torch.tensor(noisy_drop_flags, dtype=torch.bool, device=device)
    effective_searched = is_searched & (~is_noisy_drop)

    search_w = torch.where(
        is_decisive,
        torch.full((bsz,), float(flipped_weight), dtype=torch.float32, device=device),
        torch.full((bsz,), float(nonflipped_weight), dtype=torch.float32, device=device),
    )
    weights = torch.where(
        effective_searched,
        search_w,
        torch.full((bsz,), float(replay_kl_coef), dtype=torch.float32, device=device),
    )
    per_policy = torch.where(
        effective_searched,
        per_target_kl + float(anchor_kl_coef) * per_anchor_kl,
        per_anchor_kl,
    )
    policy_loss = (weights * per_policy).sum() / weights.sum().clamp_min(1e-8)

    # Value loss ONLY on effective searched samples (excludes dropped noisy flips AND replay!)
    if bool(effective_searched.any()) and value_coef > 0.0:
        s_val = torch.tensor([s.search_value for s in chunk], dtype=torch.float32, device=device)
        t_val = torch.tensor([s.terminal_value for s in chunk], dtype=torch.float32, device=device)
        has_t = torch.tensor([s.has_terminal for s in chunk], dtype=torch.bool, device=device)
        blend = float(value_mc_blend)
        v_target = torch.where(has_t, (1.0 - blend) * s_val + blend * t_val, s_val)
        v_diff = value[effective_searched] - v_target[effective_searched]
        value_loss = 0.5 * v_diff.square().mean()
    else:
        value_loss = torch.zeros((), dtype=torch.float32, device=device)

    total_loss = policy_loss + float(value_coef) * value_loss
    return (
        total_loss,
        policy_loss.detach(),
        value_loss.detach(),
        per_target_kl.detach(),
        per_anchor_kl.detach(),
        dist.probs.detach(),
        dist.entropy().detach(),
    )


@torch.no_grad()
def evaluate_exit(
    model,
    samples: list[ExitSample],
    *,
    batch_size: int = 256,
    device: str = 'cpu',
    anchor_kl_coef: float = 0.15,
    replay_kl_coef: float = 1.0,
    flipped_weight: float = 1.5,
    nonflipped_weight: float = 1.0,
    flipped_one_hot_blend: float = 0.0,
    min_flip_margin: float = 0.0,
    min_world_agreement: float = 0.0,
    min_q_margin: float = 0.0,
    high_value_q_margin: float = 0.30,
    drop_noisy_flips: bool = False,
    select_by: str = 'all',
    value_coef: float = 0.25,
    value_mc_blend: float = 0.25,
) -> dict:
    if not samples:
        return {}
    was_training = model.training
    model.eval()
    total = searched_n = replay_n = flipped_n = decisive_n = dropped_noisy_n = preset_s_n = custom_s_n = 0
    low_prior_flips_n = hv_exception_flips_n = 0
    agree_all = agree_searched = agree_flipped = agree_decisive = agree_replay = 0
    s_kl_sum = f_kl_sum = d_kl_sum = r_kl_sum = a_kl_sum = ent_sum = 0.0
    preset_s_kl = custom_s_kl = 0.0
    v_loss_weighted = 0.0
    min_m = max(0.0, float(min_flip_margin))
    min_wa = max(0.0, float(min_world_agreement))
    min_qm = max(0.0, float(min_q_margin))
    hv_qm = max(0.0, float(high_value_q_margin))
    try:
        for offset in range(0, len(samples), batch_size):
            chunk = samples[offset:offset + batch_size]
            _, _, vloss, per_tkl, per_akl, probs, ent = _exit_batch_loss(
                model, chunk, device,
                anchor_kl_coef=anchor_kl_coef,
                replay_kl_coef=replay_kl_coef,
                flipped_weight=flipped_weight,
                nonflipped_weight=nonflipped_weight,
                flipped_one_hot_blend=flipped_one_hot_blend,
                min_flip_margin=min_flip_margin,
                min_world_agreement=min_world_agreement,
                min_q_margin=min_q_margin,
                high_value_q_margin=high_value_q_margin,
                drop_noisy_flips=drop_noisy_flips,
                value_coef=value_coef,
                value_mc_blend=value_mc_blend,
            )
            preds = probs.argmax(dim=-1).cpu().tolist()
            tkl_list = per_tkl.cpu().tolist()
            akl_list = per_akl.cpu().tolist()
            ent_list = ent.cpu().tolist()
            s_in_chunk = sum(
                1 for s in chunk
                if s.is_searched and not (
                    drop_noisy_flips and s.flipped_top1
                    and not _is_decisive_flip(
                        s, min_flip_margin=min_m, min_world_agreement=min_wa,
                        min_q_margin=min_qm, high_value_q_margin=hv_qm,
                    )
                )
            )
            if s_in_chunk:
                v_loss_weighted += float(vloss) * s_in_chunk

            for s, pred, tkl_i, akl_i, ent_i in zip(chunk, preds, tkl_list, akl_list, ent_list):
                total += 1
                a_kl_sum += akl_i
                ent_sum += ent_i
                is_dec = _is_decisive_flip(
                    s, min_flip_margin=min_m, min_world_agreement=min_wa,
                    min_q_margin=min_qm, high_value_q_margin=hv_qm,
                )
                is_noisy_drop = bool(drop_noisy_flips and s.is_searched and s.flipped_top1 and not is_dec)
                if s.is_searched and not is_noisy_drop:
                    ok = int(pred == s.target_action)
                    agree_all += ok
                    searched_n += 1
                    s_kl_sum += tkl_i
                    agree_searched += ok
                    if s.is_custom:
                        custom_s_n += 1
                        custom_s_kl += tkl_i
                    else:
                        preset_s_n += 1
                        preset_s_kl += tkl_i
                    if s.flipped_top1:
                        flipped_n += 1
                        f_kl_sum += tkl_i
                        agree_flipped += ok
                        if _is_low_prior_flip(s):
                            low_prior_flips_n += 1
                        if is_dec:
                            decisive_n += 1
                            d_kl_sum += tkl_i
                            agree_decisive += ok
                            if _flip_margin(s) < min_m and _is_high_value_flip_exception(s, high_value_q_margin=hv_qm):
                                hv_exception_flips_n += 1
                else:
                    ok_anchor = int(pred == s.anchor_action)
                    agree_all += ok_anchor
                    replay_n += 1
                    r_kl_sum += akl_i
                    agree_replay += ok_anchor
                    if is_noisy_drop:
                        dropped_noisy_n += 1
    finally:
        model.train(was_training)

    searched_kl = (s_kl_sum / searched_n) if searched_n else 0.0
    flipped_kl = (f_kl_sum / flipped_n) if flipped_n else None
    decisive_kl = (d_kl_sum / decisive_n) if decisive_n else flipped_kl
    replay_kl = (r_kl_sum / replay_n) if replay_n else 0.0
    val_loss = (v_loss_weighted / searched_n) if searched_n else 0.0
    if select_by == 'flipped' and decisive_kl is not None:
        selection_loss = decisive_kl + 2.0 * replay_kl + 0.1 * val_loss
    else:
        selection_loss = searched_kl + 0.5 * replay_kl + 0.1 * val_loss
    return {
        'samples': total,
        'searched_samples': searched_n,
        'flipped_samples': flipped_n,
        'decisive_flipped_samples': decisive_n,
        'low_prior_flips': low_prior_flips_n,
        'high_value_exception_flips': hv_exception_flips_n,
        'dropped_noisy_flips': dropped_noisy_n,
        'replay_samples': replay_n,
        'searched_kl': searched_kl,
        'preset_searched_kl': (preset_s_kl / preset_s_n) if preset_s_n else None,
        'custom_searched_kl': (custom_s_kl / custom_s_n) if custom_s_n else None,
        'flipped_kl': flipped_kl,
        'decisive_flipped_kl': decisive_kl,
        'replay_kl': replay_kl,
        'anchor_kl': a_kl_sum / max(1, total),
        'value_loss': val_loss,
        'entropy': ent_sum / max(1, total),
        'top1_agree': agree_all / max(1, total),
        'searched_agree': (agree_searched / searched_n) if searched_n else None,
        'flipped_agree': (agree_flipped / flipped_n) if flipped_n else None,
        'decisive_flipped_agree': (agree_decisive / decisive_n) if decisive_n else None,
        'replay_agree': (agree_replay / replay_n) if replay_n else None,
        'selection_loss': selection_loss,
    }


def train_exit(
    model,
    train_samples: list[ExitSample],
    val_samples: list[ExitSample],
    *,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 3e-5,
    lr_end: float = 5e-6,
    anchor_kl_coef: float = 0.15,
    replay_kl_coef: float = 1.0,
    flipped_weight: float = 1.5,
    nonflipped_weight: float = 1.0,
    flipped_one_hot_blend: float = 0.0,
    min_flip_margin: float = 0.0,
    min_world_agreement: float = 0.0,
    min_q_margin: float = 0.0,
    high_value_q_margin: float = 0.30,
    drop_noisy_flips: bool = False,
    select_by: str = 'all',
    value_coef: float = 0.25,
    value_mc_blend: float = 0.25,
    weight_decay: float = 1e-2,
    max_grad_norm: float = 1.0,
    device: str = 'cpu',
    seed: int = 921001,
    on_epoch=None,
) -> tuple[list[dict], dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batches_per_epoch = max(1, (len(train_samples) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * batches_per_epoch)
    step_idx = 0
    best_sel = float('inf')
    best_state = None
    history = []
    t0 = time.monotonic()

    eval_kw = dict(
        batch_size=batch_size, device=device,
        anchor_kl_coef=anchor_kl_coef, replay_kl_coef=replay_kl_coef,
        flipped_weight=flipped_weight, nonflipped_weight=nonflipped_weight,
        flipped_one_hot_blend=flipped_one_hot_blend, min_flip_margin=min_flip_margin,
        min_world_agreement=min_world_agreement, min_q_margin=min_q_margin,
        high_value_q_margin=high_value_q_margin,
        drop_noisy_flips=drop_noisy_flips,
        select_by=select_by, value_coef=value_coef, value_mc_blend=value_mc_blend,
    )
    # Log epoch 0 (init baseline before any gradient update) so improvement is directly measurable
    if val_samples:
        v0 = evaluate_exit(model, val_samples, **eval_kw)
        row0 = {'epoch': 0, 'lr': 0.0, 'elapsedSeconds': 0.0, 'train': None, 'val': v0, 'isBest': False}
        history.append(row0)
        if on_epoch is not None:
            on_epoch(row0)

    for epoch in range(1, epochs + 1):
        model.train()
        gen = torch.Generator()
        gen.manual_seed(int(seed) + epoch * 9973)
        order = torch.randperm(len(train_samples), generator=gen).tolist()
        total = searched_n = replay_n = flipped_n = 0
        s_kl_sum = r_kl_sum = a_kl_sum = ent_sum = grad_sum = 0.0
        v_loss_sum = 0.0
        agree_s = agree_f = 0
        n_batches = 0
        cur_lr = lr

        for offset in range(0, len(order), batch_size):
            if lr_end < lr:
                prog = step_idx / max(1, total_steps - 1)
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
                for group in optimizer.param_groups:
                    group['lr'] = cur_lr
            step_idx += 1
            chunk = [train_samples[i] for i in order[offset:offset + batch_size]]
            loss, _, vloss, per_tkl, per_akl, probs, ent = _exit_batch_loss(
                model, chunk, device,
                anchor_kl_coef=anchor_kl_coef,
                replay_kl_coef=replay_kl_coef,
                flipped_weight=flipped_weight,
                nonflipped_weight=nonflipped_weight,
                flipped_one_hot_blend=flipped_one_hot_blend,
                min_flip_margin=min_flip_margin,
                min_world_agreement=min_world_agreement,
                min_q_margin=min_q_margin,
                high_value_q_margin=high_value_q_margin,
                drop_noisy_flips=drop_noisy_flips,
                value_coef=value_coef,
                value_mc_blend=value_mc_blend,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite Stage 9.2 Expert Iteration loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True))
            optimizer.step()

            n_batches += 1
            grad_sum += gnorm
            preds = probs.argmax(dim=-1).cpu().tolist()
            tkl_l = per_tkl.cpu().tolist()
            akl_l = per_akl.cpu().tolist()
            ent_l = ent.cpu().tolist()
            s_in_c = sum(
                1 for s in chunk
                if s.is_searched and not (
                    drop_noisy_flips and s.flipped_top1
                    and not _is_decisive_flip(
                        s, min_flip_margin=min_flip_margin, min_world_agreement=min_world_agreement,
                        min_q_margin=min_q_margin, high_value_q_margin=high_value_q_margin,
                    )
                )
            )
            if s_in_c:
                v_loss_sum += float(vloss) * s_in_c
            for s, pred, tkl_i, akl_i, ent_i in zip(chunk, preds, tkl_l, akl_l, ent_l):
                total += 1
                a_kl_sum += akl_i
                ent_sum += ent_i
                is_dec = _is_decisive_flip(
                    s, min_flip_margin=min_flip_margin, min_world_agreement=min_world_agreement,
                    min_q_margin=min_q_margin, high_value_q_margin=high_value_q_margin,
                )
                is_noisy_drop = bool(drop_noisy_flips and s.is_searched and s.flipped_top1 and not is_dec)
                if s.is_searched and not is_noisy_drop:
                    searched_n += 1
                    s_kl_sum += tkl_i
                    ok = int(pred == s.target_action)
                    agree_s += ok
                    if s.flipped_top1:
                        flipped_n += 1
                        agree_f += ok
                else:
                    replay_n += 1
                    r_kl_sum += akl_i

        val_metrics = evaluate_exit(model, val_samples, **eval_kw)
        sel_metric = float(val_metrics.get('selection_loss', s_kl_sum / max(1, searched_n)))
        is_best = sel_metric < best_sel
        if is_best:
            best_sel = sel_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row = {
            'epoch': epoch,
            'lr': cur_lr,
            'elapsedSeconds': round(time.monotonic() - t0, 2),
            'train': {
                'samples': total,
                'searched_samples': searched_n,
                'flipped_samples': flipped_n,
                'replay_samples': replay_n,
                'searched_kl': s_kl_sum / max(1, searched_n),
                'replay_kl': r_kl_sum / max(1, replay_n),
                'anchor_kl': a_kl_sum / max(1, total),
                'value_loss': v_loss_sum / max(1, searched_n),
                'entropy': ent_sum / max(1, total),
                'searched_agree': agree_s / max(1, searched_n),
                'flipped_agree': (agree_f / flipped_n) if flipped_n else None,
                'grad_norm': grad_sum / max(1, n_batches),
            },
            'val': val_metrics,
            'isBest': is_best,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return history, best_state


def _run_multiprocess_collection(args, out_dir: Path, num_workers: int) -> tuple[list[dict], dict]:
    """Spawn W isolated child Python workers to saturate multi-core CPU + single GPU."""
    shard_dir = out_dir / '.shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_paths = []
    t0 = time.monotonic()

    try:
        for w in range(num_workers):
            sp = shard_dir / f'shard_{w}.pt'
            shard_paths.append(sp)
            cmd = [
                sys.executable, '-m', 'training.stage9_exit',
                '--config', str(args.config),
                '--init-checkpoint', str(args.init_checkpoint),
                '--output', str(out_dir),
                '--games', str(args.games),
                '--workers', '1',
                '--envs-per-worker', str(args.envs_per_worker),
                '--device', str(args.device),
                '--seed', str(args.seed),
                '--worlds', str(args.worlds),
                '--top-k', str(args.top_k),
                '--turn-horizon', str(args.turn_horizon),
                '--max-sim-steps', str(args.max_sim_steps),
                '--q-scale', str(args.q_scale),
                '--skip-prior', str(args.skip_prior),
                '--choice-scope', str(args.choice_scope),
                '--choice-top-k', str(args.choice_top_k),
                '--choice-skip-prior', str(args.choice_skip_prior),
                '--deck-search-top-k', str(args.deck_search_top_k),
                '--deck-search-skip-prior', str(args.deck_search_skip_prior),
                '--search-depth', str(args.search_depth),
                '--ply2-top-k', str(args.ply2_top_k),
                '--ply2-skip-prior', str(args.ply2_skip_prior),
                '--ply3-skip-prior', str(args.ply3_skip_prior),
                '--deep-q-scale', str(args.deep_q_scale),
                '--max-deep-splits', str(args.max_deep_splits),
                '--terminal-progress-tiebreak', str(args.terminal_progress_tiebreak),
                '--jitter-slots', str(args.jitter_slots),
                '--replay-keep-prob', str(args.replay_keep_prob),
                '--explore-temp', str(args.explore_temp),
                '--_worker-shard', f'{w}/{num_workers}',
                '--_shard-output', str(sp),
            ]
            if args.no_ply2_on_choices:
                cmd.append('--no-ply2-on-choices')
            if args.no_opp_turn_promotions:
                cmd.append('--no-opp-turn-promotions')
            if args.value_checkpoint:
                cmd.extend(['--value-checkpoint', str(args.value_checkpoint)])
            if args.extra_checkpoints:
                cmd.append('--extra-checkpoints')
                cmd.extend(str(p) for p in args.extra_checkpoints)
            if args.decks:
                cmd.extend(['--decks', str(args.decks)])
            if args.restrict_both_sides:
                cmd.append('--restrict-both-sides')
            if args.opponent_decks:
                cmd.extend(['--opponent-decks', args.opponent_decks])
            if args.include_retreat:
                cmd.append('--include-retreat')
            if args.self_play_only:
                cmd.append('--self-play-only')
            if args.both_sides_search:
                cmd.append('--both-sides-search')
            procs.append((w, subprocess.Popen(cmd)))

        failed = []
        for w, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((w, rc))
        if failed:
            raise RuntimeError(f'Stage 9.2 collection worker shards failed: {failed}')
    except BaseException:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        for _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        raise

    episodes = []
    agg_stats = Counter()
    for sp in shard_paths:
        blob = torch.load(sp, map_location='cpu', weights_only=False)
        episodes.extend(blob['episodes'])
        for k, v in (blob.get('stats') or {}).items():
            if isinstance(v, (int, float)) and k != 'collectionSeconds':
                agg_stats[k] += v
        try:
            sp.unlink()
        except OSError:
            pass
    try:
        shard_dir.rmdir()
    except OSError:
        pass

    episodes.sort(key=lambda e: e['index'])
    stats = dict(agg_stats)
    stats['collectionSeconds'] = round(time.monotonic() - t0, 2)
    stats['workers'] = num_workers
    return episodes, stats


def main():
    parser = argparse.ArgumentParser(description='Stage 9.2 Expert Iteration: Multi-Process Closed-Decklist Search Distillation')
    parser.add_argument('--config', default='training/configs/stage7-rlhf.json', help='Student architecture & Stage 7 deck config')
    parser.add_argument('--init-checkpoint', required=True, help='Search teacher & default student init checkpoint (e.g. BC_r2 best.pt)')
    parser.add_argument('--student-init-checkpoint', default=None, help='Optional separate student init checkpoint (e.g. 2.22M Stage 8 ckpt)')
    parser.add_argument('--value-checkpoint', default=None, help='Decoupled Stage 9 ValueNet checkpoint (e.g. stage9-value-v2/best.pt)')
    parser.add_argument('--extra-checkpoints', nargs='*', default=[], help='Optional extra opponent policy checkpoints')
    parser.add_argument('--self-play-only', action='store_true', help='Only play against init policy (skip u1300 reference)')
    parser.add_argument('--both-sides-search', action='store_true',
                        help='Stage 10 two-sided high-strength search self-play: BOTH seats run closed-decklist search and export ExIt + V4b ValueSamples (implies self-play-only, no weak u1300)')
    parser.add_argument('--decks', default=None, help='Optional comma-separated learner deck IDs (default: all 19)')
    pool_args = parser.add_mutually_exclusive_group()
    pool_args.add_argument('--opponent-decks', help='Independent comma-separated opponent deck IDs')
    pool_args.add_argument('--restrict-both-sides', action='store_true',
                           help='Limit both seats to --decks, including exported samples')
    parser.add_argument('--games', type=int, default=800, help='Total searched games to collect')
    parser.add_argument('--workers', type=int, default=4, help='Parallel Python collection worker processes')
    parser.add_argument('--envs-per-worker', type=int, default=6, help='Parallel game envs per Python worker')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=921001)
    # Search config (supports full Stage 9.3b 3-ply coherent plan tree + board_hand!)
    parser.add_argument('--worlds', type=int, default=3)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--turn-horizon', type=int, default=2)
    parser.add_argument('--max-sim-steps', type=int, default=48)
    parser.add_argument('--q-scale', type=float, default=3.0)
    parser.add_argument('--skip-prior', type=float, default=0.85)
    parser.add_argument('--include-retreat', action='store_true')
    parser.add_argument('--choice-scope', choices=('all', 'board', 'board_hand', 'board_hand_deck', 'none'), default='board_hand')
    parser.add_argument('--choice-top-k', type=int, default=3)
    parser.add_argument('--choice-skip-prior', type=float, default=0.85)
    parser.add_argument('--deck-search-top-k', type=int, default=3)
    parser.add_argument('--deck-search-skip-prior', type=float, default=0.85)
    parser.add_argument('--search-depth', type=int, default=1, help='1=flat, 2/3=Stage 9.3 within-turn combo tree')
    parser.add_argument('--ply2-top-k', type=int, default=2)
    parser.add_argument('--ply2-skip-prior', type=float, default=0.70)
    parser.add_argument('--ply3-skip-prior', type=float, default=0.65)
    parser.add_argument('--deep-q-scale', type=float, default=1.0)
    parser.add_argument('--max-deep-splits', type=int, default=4)
    parser.add_argument('--no-ply2-on-choices', action='store_true')
    parser.add_argument('--no-opp-turn-promotions', action='store_true')
    parser.add_argument('--terminal-progress-tiebreak', type=float, default=0.12)
    parser.add_argument('--jitter-slots', type=int, default=4)
    parser.add_argument('--replay-keep-prob', type=float, default=0.45, help='Subsample ratio for unsearched anchor-replay states')
    parser.add_argument('--explore-temp', type=float, default=0.0, help='Optional root sampling temperature on improved_probs (0=greedy)')
    # Distillation training & multi-world consistency filtering hyperparameters
    parser.add_argument('--val-fraction', type=float, default=0.10)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--lr-end', type=float, default=5e-6)
    parser.add_argument('--anchor-kl-coef', type=float, default=0.15)
    parser.add_argument('--replay-kl-coef', type=float, default=1.0)
    parser.add_argument('--flipped-weight', type=float, default=1.5)
    parser.add_argument('--nonflipped-weight', type=float, default=1.0)
    parser.add_argument('--flipped-one-hot-blend', type=float, default=0.0,
                        help='Blend ratio toward one-hot search winner on decisive flipped samples (0..1)')
    parser.add_argument('--min-flip-margin', type=float, default=0.0,
                        help='Minimum (p_new - p_old) margin for a flip to count as decisive')
    parser.add_argument('--min-world-agreement', type=float, default=0.0,
                        help='Minimum fraction of worlds agreeing on the flip (e.g. 0.66 for >=2/3, 0.99 for 3/3 unanimous)')
    parser.add_argument('--min-q-margin', type=float, default=0.0,
                        help='Minimum Q(new) - Q(old) advantage for a flip to count as decisive')
    parser.add_argument('--high-value-q-margin', type=float, default=0.30,
                        help='Unanimous (3/3), 0-failedBranches Q-advantage threshold that rescues decisive flips below --min-flip-margin (0 disables)')
    parser.add_argument('--drop-noisy-flips', action='store_true',
                        help='Treat non-decisive noisy flips as anchor-replay instead of distilling them')
    parser.add_argument('--select-by', choices=('all', 'flipped'), default='all',
                        help='Validation criterion for best.pt selection')
    parser.add_argument('--value-coef', type=float, default=0.25)
    parser.add_argument('--value-mc-blend', type=float, default=0.25)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--no-export-value-dataset', action='store_true',
                        help='Skip exporting searched-trajectory ValueNet V3 dataset (`value_dataset.pt`)')
    parser.add_argument('--load-dataset', default=None, help='Reuse an existing dataset.pt without re-collecting')
    parser.add_argument('--output', required=True)
    # Internal worker-shard flags
    parser.add_argument('--_worker-shard', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--_shard-output', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    random.seed(int(args.seed))
    np.random.seed(int(args.seed) & 0xffffffff)
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    init_path = Path(args.init_checkpoint).expanduser().resolve()
    if args.both_sides_search:
        inputs = (init_path, args.student_init_checkpoint, args.value_checkpoint)
        for item in inputs:
            if item and Path(item).expanduser().resolve() in {out_dir / 'best.pt', out_dir / 'latest.pt'}:
                parser.error('Use a separate --output directory to preserve the input checkpoints')
        if args.extra_checkpoints:
            parser.error('--extra-checkpoints cannot be combined with --both-sides-search')
    init_sha = _sha256_file(init_path)
    value_path = Path(args.value_checkpoint).expanduser().resolve() if args.value_checkpoint else None
    value_sha = _sha256_file(value_path) if value_path else None

    learner_decks = parse_decks(args.decks)
    if args.restrict_both_sides and not learner_decks:
        parser.error('--restrict-both-sides requires explicit --decks')
    if args.load_dataset and (args.restrict_both_sides or args.opponent_decks):
        parser.error('Deck selection applies to collection only, not --load-dataset')
    opponent_decks = learner_decks if args.restrict_both_sides else parse_decks(args.opponent_decks)
    search_cfg = SearchConfig(
        worlds=args.worlds,
        top_k=args.top_k,
        turn_horizon=args.turn_horizon,
        max_sim_steps=args.max_sim_steps,
        skip_prior_threshold=args.skip_prior,
        always_include_retreat=bool(args.include_retreat),
        search_choices=(args.choice_scope != 'none'),
        choice_scope=args.choice_scope,
        choice_top_k=args.choice_top_k,
        choice_skip_prior_threshold=args.choice_skip_prior,
        deck_search_choice_top_k=args.deck_search_top_k,
        deck_search_skip_prior_threshold=args.deck_search_skip_prior,
        search_depth=args.search_depth,
        ply2_top_k=args.ply2_top_k,
        ply2_skip_prior_threshold=args.ply2_skip_prior,
        ply3_skip_prior_threshold=args.ply3_skip_prior,
        deep_q_scale=args.deep_q_scale,
        max_deep_splits_per_world=args.max_deep_splits,
        ply2_on_choices=(not args.no_ply2_on_choices),
        search_opponent_turn_promotions=(not args.no_opp_turn_promotions),
        terminal_progress_tiebreak=args.terminal_progress_tiebreak,
        q_scale=args.q_scale,
        jitter_slots=args.jitter_slots,
    )

    # Worker-shard child process path: collect assigned slice, save atomically, and exit!
    if args._worker_shard:
        w_str, total_w_str = args._worker_shard.split('/')
        w_idx, total_w = int(w_str), int(total_w_str)
        shard_out = Path(args._shard_output)
        env_size = max(1, min(int(args.envs_per_worker), max(1, (args.games + total_w - 1) // total_w)))
        env_cls = ParallelPokemonEnv if env_size > 1 else PokemonEnv
        with env_cls(size=env_size, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            curriculum = bind_curriculum(cfg, catalog)
            learner_model, _ = load_checkpoint_network(init_path, encoder, device)
            value_eval_fn = None
            if value_path:
                value_eval_fn, _, _ = load_value_network(value_path, encoder, device)
            opp_models = {'self': learner_model}
            if not args.self_play_only and not args.both_sides_search and Path(cfg['stage7']['reference']).exists():
                ref_label, ref_model = load_reference_compat(cfg, encoder, device, resume=False)
                opp_models[ref_label] = ref_model
            if not args.both_sides_search:
                for ei, ep in enumerate(args.extra_checkpoints or []):
                    em, _ = load_checkpoint_network(ep, encoder, device)
                    opp_models[f'extra_{ei}'] = em
            all_specs = build_exit_schedule(
                curriculum, games=args.games, opponent_names=list(opp_models.keys()),
                seed=args.seed, learner_decks=learner_decks, opponent_decks=opponent_decks,
            )
            my_specs = all_specs[w_idx::total_w]
            def _on_prog(done, total, elapsed, st):
                print(json.dumps({
                    'mode': 'stage9_exit_shard_progress',
                    'shard': f'{w_idx + 1}/{total_w}',
                    'completed': done,
                    'total': total,
                    'winRate': round(st['wins'] / max(1, st['games']), 3),
                    'searchedSamples': st['searchedSamples'],
                    'flipped': st['rootFlipped'] + st['choiceFlipped'],
                    'failedBranches': st['failedBranches'],
                    'elapsedSeconds': round(elapsed, 1),
                }), flush=True)
            episodes, stats = collect_exit_episodes(
                env, encoder, learner_model, opp_models, curriculum, cfg, my_specs,
                device=device, search_cfg=search_cfg,
                custom_deck_file=cfg['stage7']['deck_file'],
                value_eval_fn=value_eval_fn,
                replay_keep_prob=args.replay_keep_prob,
                explore_temp=args.explore_temp,
                both_sides_search=bool(args.both_sides_search),
                seed=args.seed + w_idx * 10007,
                progress_every=max(10, len(my_specs) // 5) if len(my_specs) >= 10 else 0,
                on_progress=_on_prog,
            )
        _atomic_torch_save(shard_out, {'episodes': episodes, 'stats': stats})
        return 0

    # Parent coordinator path: collect (single or multi-process) OR load dataset, then distill!
    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as meta_env:
        catalog = meta_env.catalog()
        encoder = Encoder(catalog)
        curriculum = bind_curriculum(cfg, catalog)

    dataset_source = None
    if args.load_dataset:
        ds_path = Path(args.load_dataset).expanduser().resolve()
        blob = torch.load(ds_path, map_location='cpu', weights_only=False)
        train_samples, val_samples, ds_stats = validate_exit_dataset(blob, encoder)
        dataset_source = {'reusedFrom': str(ds_path), 'initSha256': blob.get('initSha256')}
    else:
        num_workers = max(1, min(int(args.workers), int(args.games)))
        print(json.dumps({
            'mode': 'stage9_exit_collecting',
            'output': str(out_dir),
            'device': device,
            'games': args.games,
            'workers': num_workers,
            'envsPerWorker': args.envs_per_worker,
            'initCheckpoint': str(init_path),
            'valueCheckpoint': str(value_path) if value_path else None,
            'bothSidesSearch': bool(args.both_sides_search),
            'searchConfig': search_cfg.__dict__,
        }), flush=True)

        if num_workers > 1:
            episodes, collect_stats = _run_multiprocess_collection(args, out_dir, num_workers)
        else:
            env_size = max(1, min(int(args.envs_per_worker), int(args.games)))
            env_cls = ParallelPokemonEnv if env_size > 1 else PokemonEnv
            with env_cls(size=env_size, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
                learner_model, _ = load_checkpoint_network(init_path, encoder, device)
                value_eval_fn = None
                if value_path:
                    value_eval_fn, _, _ = load_value_network(value_path, encoder, device)
                opp_models = {'self': learner_model}
                if not args.self_play_only and not args.both_sides_search and Path(cfg['stage7']['reference']).exists():
                    ref_label, ref_model = load_reference_compat(cfg, encoder, device, resume=False)
                    opp_models[ref_label] = ref_model
                if not args.both_sides_search:
                    for ei, ep in enumerate(args.extra_checkpoints or []):
                        em, _ = load_checkpoint_network(ep, encoder, device)
                        opp_models[f'extra_{ei}'] = em
                specs = build_exit_schedule(
                    curriculum, games=args.games, opponent_names=list(opp_models.keys()),
                    seed=args.seed, learner_decks=learner_decks, opponent_decks=opponent_decks,
                )
                def _on_prog(done, total, elapsed, st):
                    print(json.dumps({
                        'mode': 'stage9_exit_progress',
                        'completed': done,
                        'total': total,
                        'winRate': round(st['wins'] / max(1, st['games']), 3),
                        'searchedSamples': st['searchedSamples'],
                        'flipped': st['rootFlipped'] + st['choiceFlipped'],
                        'failedBranches': st['failedBranches'],
                        'elapsedSeconds': round(elapsed, 1),
                    }), flush=True)
                episodes, collect_stats = collect_exit_episodes(
                    env, encoder, learner_model, opp_models, curriculum, cfg, specs,
                    device=device, search_cfg=search_cfg,
                    custom_deck_file=cfg['stage7']['deck_file'],
                    value_eval_fn=value_eval_fn,
                    replay_keep_prob=args.replay_keep_prob,
                    explore_temp=args.explore_temp,
                    both_sides_search=bool(args.both_sides_search),
                    seed=args.seed,
                    progress_every=max(20, args.games // 10) if args.games >= 20 else 0,
                    on_progress=_on_prog,
                )

        collect_stats.update(
            bothSidesSearch=bool(args.both_sides_search), seed=args.seed,
            learnerDecks=learner_decks or curriculum.ids, opponentDecks=opponent_decks or curriculum.ids,
            searchedSamplesPerHour=round(3600 * collect_stats['searchedSamples'] /
                                         max(1e-6, collect_stats['collectionSeconds']), 2),
        )
        train_samples, val_samples = split_exit_episodes(episodes, val_fraction=args.val_fraction, seed=args.seed)
        train_ep_ids = {s.episode_id for s in train_samples}
        val_ep_ids = {s.episode_id for s in val_samples}

        # Export matched-split searched-trajectory ValueSample dataset (`value_dataset.pt`) for ValueNet V3!
        value_ds_path = None
        value_ds_stats = None
        if not args.no_export_value_dataset:
            v_train = [vs for ep in episodes if ep['index'] in train_ep_ids for vs in (ep.get('valueSamples') or [])]
            v_val = [vs for ep in episodes if ep['index'] in val_ep_ids for vs in (ep.get('valueSamples') or [])]
            if v_train and v_val:
                value_ds_stats = {
                    'games': len(episodes),
                    'bothSidesSearch': bool(args.both_sides_search),
                    'learnerDecks': collect_stats['learnerDecks'],
                    'opponentDecks': collect_stats['opponentDecks'],
                    'terminated': sum(1 for ep in episodes if ep.get('terminated')),
                    'truncated': sum(1 for ep in episodes if ep.get('truncated')),
                    'exploratoryGames': len(episodes),
                    'trainSamples': len(v_train),
                    'valSamples': len(v_val),
                    'decksCovered': len({vs.deck_id for vs in v_train}),
                    'phaseCounts': dict(Counter(vs.phase_bucket for vs in v_train)),
                    'source': 'stage10_both_sides_search_trajectories' if args.both_sides_search else 'stage9_exit_searched_trajectories',
                }
                value_ds_path = out_dir / 'value_dataset.pt'
                _atomic_torch_save(value_ds_path, {
                    'version': VALUE_DATASET_VERSION,
                    'encoder': encoder.metadata,
                    'policySha256': init_sha,
                    'dataset': value_ds_stats,
                    'train': v_train,
                    'val': v_val,
                })

        ds_stats = {
            **collect_stats,
            'trainSamples': len(train_samples),
            'valSamples': len(val_samples),
            'trainSearched': sum(1 for s in train_samples if s.is_searched),
            'trainFlipped': sum(1 for s in train_samples if s.flipped_top1),
            'trainReplay': sum(1 for s in train_samples if not s.is_searched),
            'valSearched': sum(1 for s in val_samples if s.is_searched),
            'valFlipped': sum(1 for s in val_samples if s.flipped_top1),
            'valReplay': sum(1 for s in val_samples if not s.is_searched),
            'lowPriorFlips': sum(1 for s in train_samples + val_samples if _is_low_prior_flip(s)),
            'highValueExceptionFlips': sum(
                1 for s in train_samples + val_samples
                if _flip_margin(s) < float(args.min_flip_margin)
                and _is_high_value_flip_exception(s, high_value_q_margin=args.high_value_q_margin)
            ),
            'decksCovered': len({s.deck_id for s in train_samples}),
            'exportedValueDataset': str(value_ds_path) if value_ds_path else None,
            'exportedValueStats': value_ds_stats,
        }
        del episodes
        _atomic_torch_save(out_dir / 'dataset.pt', {
            'version': EXIT_DATASET_VERSION,
            'encoder': encoder.metadata,
            'initSha256': init_sha,
            'valueSha256': value_sha,
            'searchConfig': search_cfg.__dict__,
            'dataset': ds_stats,
            'train': train_samples,
            'val': val_samples,
        })

    # Initialize student from student_init_checkpoint (or init_checkpoint; supports both 928k and 2.22M seamlessly!)
    student_init_path = Path(args.student_init_checkpoint).expanduser().resolve() if args.student_init_checkpoint else init_path
    student, init_ck = load_checkpoint_network(student_init_path, encoder, device)
    for param in student.parameters():
        param.requires_grad_(True)
    student_cfg = dict(init_ck.get('config') or cfg)
    student_cfg['stage7'] = dict(cfg['stage7'])
    arch_fp = architecture_fingerprint(student_cfg.get('architecture', 'mlp'))
    student_params = sum(p.numel() for p in student.parameters())

    print(json.dumps({
        'mode': 'stage9_exit_training',
        'studentInitCheckpoint': str(student_init_path),
        'studentParams': student_params,
        'epochs': args.epochs,
        'lr': args.lr,
        'lrEnd': args.lr_end,
        'anchorKlCoef': args.anchor_kl_coef,
        'replayKlCoef': args.replay_kl_coef,
        'flippedWeight': args.flipped_weight,
        'minWorldAgreement': args.min_world_agreement,
        'minQMargin': args.min_q_margin,
        'highValueQMargin': args.high_value_q_margin,
        'dropNoisyFlips': bool(args.drop_noisy_flips),
        'valueCoef': args.value_coef,
        'valueMcBlend': args.value_mc_blend,
        'dataset': ds_stats,
    }), flush=True)

    metrics_path = out_dir / 'metrics.jsonl'
    def _on_epoch(row):
        with metrics_path.open('a', encoding='utf8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)

    history, best_state = train_exit(
        student, train_samples, val_samples,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, lr_end=args.lr_end,
        anchor_kl_coef=args.anchor_kl_coef,
        replay_kl_coef=args.replay_kl_coef,
        flipped_weight=args.flipped_weight,
        nonflipped_weight=args.nonflipped_weight,
        flipped_one_hot_blend=args.flipped_one_hot_blend,
        min_flip_margin=args.min_flip_margin,
        min_world_agreement=args.min_world_agreement,
        min_q_margin=args.min_q_margin,
        high_value_q_margin=args.high_value_q_margin,
        drop_noisy_flips=bool(args.drop_noisy_flips),
        select_by=args.select_by,
        value_coef=args.value_coef,
        value_mc_blend=args.value_mc_blend,
        weight_decay=args.weight_decay,
        device=device, seed=args.seed,
        on_epoch=_on_epoch,
    )

    run_id = uuid.uuid4().hex
    exit_meta = {
        'warmupMode': 'stage9_expert_iteration',
        'warmupRunId': run_id,
        'warmupInitWeights': str(student_init_path),
        'exitTeacherCheckpoint': str(init_path),
        'exitInitSha256': init_sha,
        'exitValueCheckpoint': str(value_path) if value_path else None,
        'exitValueSha256': value_sha,
        'exitGames': ds_stats.get('games', args.games),
        'exitEpochs': args.epochs,
        'exitAnchorKlCoef': args.anchor_kl_coef,
        'exitReplayKlCoef': args.replay_kl_coef,
        'exitFlippedWeight': args.flipped_weight,
        'exitValueMcBlend': args.value_mc_blend,
    }
    save_distilled_checkpoint(out_dir / 'best.pt', best_state, encoder, student_cfg, arch_fp, exit_meta)
    final_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    save_distilled_checkpoint(out_dir / 'latest.pt', final_state, encoder, student_cfg, arch_fp, exit_meta)

    best_row = min((r for r in history if r.get('epoch', 0) > 0 and r.get('val')), key=lambda r: r['val']['selection_loss'], default=None)
    epoch0_val = next((r['val'] for r in history if r.get('epoch') == 0), None)
    atomic_json(out_dir / 'manifest.json', {
        'mode': 'stage9_expert_iteration',
        'runId': run_id,
        'createdAt': datetime.now(timezone.utc).isoformat(),
        'initCheckpoint': str(init_path),
        'initSha256': init_sha,
        'valueCheckpoint': str(value_path) if value_path else None,
        'valueSha256': value_sha,
        'studentParams': student_params,
        'datasetSource': dataset_source,
        'searchConfig': search_cfg.__dict__,
        'dataset': ds_stats,
        'epoch0Val': epoch0_val,
        'bestEpoch': best_row['epoch'] if best_row else None,
        'bestVal': best_row['val'] if best_row else None,
        'encoder': encoder.metadata,
    })
    print(json.dumps({
        'mode': 'stage9_exit_done',
        'output': str(out_dir),
        'bestCheckpoint': str(out_dir / 'best.pt'),
        'studentParams': student_params,
        'dataset': ds_stats,
        'epoch0Val': epoch0_val,
        'bestVal': best_row['val'] if best_row else None,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
