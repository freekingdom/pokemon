"""Stage 9.1: Zero-Training-Cost Matched-Seed Benchmark (Raw Neural Net vs Closed-Decklist Gumbel Search).

Runs identical `(seed, learnerDeck, opponentDeck, first)` games twice:
  1. `raw`: pure neural network (zero search)
  2. `search`: identical neural network + Cross-Turn Closed-Decklist Gumbel Search (`is_mcts.py`)

Uses `training/rl/stage8.py` for full cross-architecture compatibility (e.g. 2.22M Stage 8
student vs 928k `u1300` reference, or `self` mirror benchmark).
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.stage10_pool import bind_curriculum, parse_decks
from training.rl.config import load_config, resolve_device
from training.rl.encoding import Encoder
from training.rl.guarded_stage7 import GuardedAuditSession
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    canonical_action_signature,
    deterministic_argmax_probs,
    semantic_choice_selection,
)
from training.rl.network import collate
from training.rl import is_mcts
from training.rl.stage7_audit import AuditSession
from training.rl.stage8 import load_checkpoint_network, load_reference_compat
from training.stage9_human_audit import HumanBlunderAuditor, aggregate_human_audits
from training.stage9_value_net import load_value_network


def build_match_schedule(curriculum, *, learner_decks=None, opponent_decks=None, games_per_deck=19, seed=919001, mirror=False, paired_seats=False):
    all_decks = list(curriculum.presets) + list(curriculum.custom)
    l_decks = list(learner_decks) if learner_decks else list(all_decks)
    o_decks = list(opponent_decks) if opponent_decks else list(all_decks)
    for d in l_decks + o_decks:
        if d not in all_decks:
            raise ValueError(f'Unknown deck id: {d}')

    if games_per_deck <= 0:
        raise ValueError('games_per_deck must be positive')
    specs = []
    for ld in l_decks:
        # Cycle evenly across all opponent decks (or mirror same deck when `mirror=True`) and alternate first/second!
        for k in range(int(games_per_deck)):
            od = ld if mirror else o_decks[k % len(o_decks)]
            first = k % 2
            l_seat = (k // 2) % 2
            decks = [ld, od] if l_seat == 0 else [od, ld]
            idx = len(specs)
            specs.append({
                'index': idx,
                'seed': int((seed + (idx // 2 if paired_seats else idx) * 1009) & 0xffffffff),
                'learnerDeck': ld,
                'opponentDeck': od,
                'learnerSeat': l_seat,
                'first': first,
                'decks': decks,
            })
            if paired_seats:
                # Same physical setup, swap policies (not the decks, deal or starting seat).
                specs[-1]['pairId'] = idx // 2
                specs.append(dict(specs[-1], index=idx + 1, learnerSeat=1 - l_seat,
                                  learnerDeck=od, opponentDeck=ld))
    return specs


def resolve_deck_arg(curriculum, deck_id):
    return curriculum.custom[deck_id] if deck_id in curriculum.custom else deck_id


def _empty_search_stats():
    return {
        'rootDecisions': 0,
        'rootSearched': 0,
        'rootFlipped': 0,
        'choiceDecisions': 0,
        'choiceSearched': 0,
        'choiceFlipped': 0,
        'koPromotionsSearched': 0,
        'koPromotionsFlipped': 0,
        'ply2Splits': 0,
        'searchedDecisions': 0,
        'flippedTop1': 0,
        'totalSimSteps': 0,
        'failedBranches': 0,
        'searchWallSeconds': 0.0,
    }


def _update_tx_root(side_state, pkt_before, selection):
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
        # Any choice with `view` (e.g. electricGenerator top-5 peek) depends on real deck order;
        # invalidate tx_root so later steps in that transaction do not replay a mismatched top-N!
        if (d.get('choice') or {}).get('view'):
            side_state['tx_root'] = None
            return
        sem = semantic_choice_selection(pkt_before, selection)
        if sem is None:
            side_state['tx_root'] = None
        else:
            side_state['tx_root']['prefixSelections'].append(sem)


def run_benchmark_arm(
    *,
    env,
    encoder,
    learner_model,
    opp_model,
    curriculum,
    cfg,
    specs,
    device,
    use_search: bool,
    search_cfg: SearchConfig,
    use_cancel_guard: bool,
    custom_deck_file: str,
    value_eval_fn=None,
    opp_use_search: bool = False,
    opp_search_cfg: SearchConfig = None,
    opp_value_eval_fn=None,
    opp_engine=is_mcts,
    progress_every: int = 20,
    label: str = 'raw',
):
    session_cls = GuardedAuditSession if use_cancel_guard else AuditSession
    session_cfg = {
        **cfg,
        'allow_concede': False,
        'merge_zero_cost_retreat': cfg.get('merge_zero_cost_retreat', True),
        'loop_review_after': cfg.get('loop_review_after', 3),
        'loop_stop_after': cfg.get('loop_stop_after', 8),
    }

    eff_opp_search_cfg = opp_search_cfg if opp_search_cfg is not None else search_cfg
    need_search_envs = bool(use_search or opp_use_search)
    num_envs = len(env._workers) if hasattr(env, '_workers') else 1
    num_slots = min(num_envs, len(specs))
    search_envs = (
        [SearchEnv(custom_deck_file=custom_deck_file, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) for _ in range(num_slots)]
        if need_search_envs else []
    )
    searcher = (
        GumbelISSearcher(encoder, learner_model, device, search_cfg, sim_session_config=session_cfg, value_eval_fn=value_eval_fn)
        if use_search else None
    )
    opp_searcher = (
        opp_engine.GumbelISSearcher(encoder, opp_model, device, eff_opp_search_cfg, sim_session_config=session_cfg, value_eval_fn=opp_value_eval_fn)
        if opp_use_search else None
    )

    t0 = time.monotonic()
    episodes = []
    search_stats = _empty_search_stats()
    opp_search_stats = _empty_search_stats()
    next_spec = 0

    def open_slot(env_id):
        nonlocal next_spec
        if next_spec >= len(specs):
            return None
        spec = specs[next_spec]
        next_spec += 1
        env_decks = [resolve_deck_arg(curriculum, d) for d in spec['decks']]
        pkt = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        l_seat = spec['learnerSeat']
        o_seat = 1 - l_seat
        tracker_id = None
        opp_tracker_id = None
        if use_search:
            tracker_id = f"tr_{spec['index']}"
            search_envs[env_id].belief_create(tracker_id, l_seat)
            if pkt['player'] == l_seat:
                search_envs[env_id].belief_observe(tracker_id, pkt)
        if opp_use_search:
            opp_tracker_id = f"tr_opp_{spec['index']}"
            search_envs[env_id].belief_create(opp_tracker_id, o_seat)
            if pkt['player'] == o_seat:
                search_envs[env_id].belief_observe(opp_tracker_id, pkt)
        return {
            'spec': spec,
            'packet': pkt,
            'sessions': [session_cls(encoder, session_cfg), session_cls(encoder, session_cfg)],
            'auditor': HumanBlunderAuditor(l_seat, getattr(encoder, 'catalog', None)),
            'tracker_id': tracker_id,
            'opp_tracker_id': opp_tracker_id,
            'search_env': search_envs[env_id] if need_search_envs else None,
            'sides': [
                {'step_counter': 0, 'tx_root': None, 'planned_sig': None, 'planned_turn': None, 'planned_choice_id': None, 'planned_choice_sigs': None},
                {'step_counter': 0, 'tx_root': None, 'planned_sig': None, 'planned_turn': None, 'planned_choice_id': None, 'planned_choice_sigs': None},
            ],
        }

    def record_submitted_selection(slot, sess_idx, pkt_before, selection):
        if selection is None:
            return
        if sess_idx == 0:
            slot['auditor'].observe_before_decision(pkt_before, selection)
            if use_search:
                _update_tx_root(slot['sides'][0], pkt_before, selection)
        elif opp_use_search:
            _update_tx_root(slot['sides'][1], pkt_before, selection)

    def run_side_batch(rows, sess_idx, model, side_use_search, side_searcher, side_search_cfg, side_value_fn, side_stats):
        batch = collate([row[2] for row in rows], device)
        with torch.no_grad():
            dist, values = model(batch)
            probs_all = dist.probs.detach().cpu().numpy()
            if side_use_search and side_value_fn is not None:
                vals_all = side_value_fn(batch).detach().cpu().tolist()
            else:
                vals_all = values.detach().cpu().tolist()

        chosen_acts = [
            deterministic_argmax_probs(probs_all[i_r], enc.mask)
            for i_r, (_, _, enc) in enumerate(rows)
        ]
        if side_use_search:
            engine = opp_engine if sess_idx else is_mcts
            s_reqs = []
            s_map = []
            for i_r, (env_id, seat, enc) in enumerate(rows):
                slot = slots[env_id]
                s_state = slot['sides'][sess_idx]
                pkt = slot['packet']
                if pkt['observation']['state']['phase'] != 'play':
                    continue
                kind = pkt['decision']['kind']
                # Tie randomness to the seat, so reversing the policies does not change it.
                seed_salt = seat * 104729 if 'pairId' in slot['spec'] else sess_idx * 104729
                tr_id = slot['tracker_id'] if sess_idx == 0 else slot['opp_tracker_id']
                if kind == 'action':
                    s_state['planned_choice_id'] = None
                    s_state['planned_choice_sigs'] = None
                    side_stats['rootDecisions'] += 1
                    cur_turn = int(pkt['observation']['state']['turn'])
                    plan_sig = s_state['planned_sig'] if s_state['planned_turn'] == cur_turn else None
                    s_state['planned_sig'] = None
                    s_state['planned_turn'] = None
                    s_map.append(i_r)
                    s_reqs.append(engine.SearchRequest(
                        game_id=f"g{slot['spec']['index']}_s{sess_idx}",
                        packet=pkt,
                        encoded=enc,
                        prior_probs=probs_all[i_r],
                        root_value=float(vals_all[i_r]),
                        search_env=slot['search_env'],
                        seed=int((slot['spec']['seed'] + s_state['step_counter'] * 4099 + seed_salt) & 0xffffffff),
                        tracker_id=tr_id,
                        session_history=getattr(slot['sessions'][sess_idx], 'history', None),
                        planned_action_sig=plan_sig,
                    ))
                elif kind == 'choice' and side_search_cfg.search_choices:
                    dec_id = pkt['decision'].get('id')
                    if s_state.get('planned_choice_id') != dec_id:
                        s_state['planned_choice_id'] = None
                        s_state['planned_choice_sigs'] = None
                    if s_state.get('planned_choice_sigs'):
                        ptok, prem = engine.match_planned_choice_token(
                            pkt, slot['sessions'][sess_idx].controller, enc, s_state['planned_choice_sigs']
                        )
                        if ptok is not None:
                            chosen_acts[i_r] = int(ptok)
                            s_state['planned_choice_sigs'] = prem
                            continue
                        s_state['planned_choice_id'] = None
                        s_state['planned_choice_sigs'] = None
                    side_stats['choiceDecisions'] += 1
                    s_map.append(i_r)
                    s_reqs.append(engine.SearchRequest(
                        game_id=f"g{slot['spec']['index']}_s{sess_idx}",
                        packet=pkt,
                        encoded=enc,
                        prior_probs=probs_all[i_r],
                        root_value=float(vals_all[i_r]),
                        search_env=slot['search_env'],
                        seed=int((slot['spec']['seed'] + s_state['step_counter'] * 4099 + seed_salt) & 0xffffffff),
                        tracker_id=tr_id,
                        session_history=getattr(slot['sessions'][sess_idx], 'history', None),
                        controller=slot['sessions'][sess_idx].controller,
                        tx_root=s_state['tx_root'],
                    ))
            if s_reqs:
                ts = time.monotonic()
                s_results = side_searcher.search_batch(s_reqs)
                side_stats['searchWallSeconds'] += time.monotonic() - ts
                for i_r, res in zip(s_map, s_results):
                    chosen_acts[i_r] = int(res.action_index)
                    side_stats['failedBranches'] += int(res.failed_branches)
                    if res.searched:
                        env_id_r = rows[i_r][0]
                        slot_r = slots[env_id_r]
                        s_state_r = slot_r['sides'][sess_idx]
                        if res.planned_next_action_sig:
                            s_state_r['planned_sig'] = res.planned_next_action_sig
                            s_state_r['planned_turn'] = int(slot_r['packet']['observation']['state']['turn'])
                        if res.planned_choice_option_sigs:
                            s_state_r['planned_choice_id'] = slot_r['packet']['decision'].get('id')
                            s_state_r['planned_choice_sigs'] = list(res.planned_choice_option_sigs)
                        side_stats['searchedDecisions'] += 1
                        side_stats['totalSimSteps'] += res.sim_steps
                        side_stats['ply2Splits'] += int(getattr(res, 'ply2_splits', 0))
                        if res.decision_kind == 'choice':
                            side_stats['choiceSearched'] += 1
                            if res.flipped_top1:
                                side_stats['choiceFlipped'] += 1
                            if getattr(res, 'ko_promotion', False):
                                side_stats['koPromotionsSearched'] += 1
                                if res.flipped_top1:
                                    side_stats['koPromotionsFlipped'] += 1
                        else:
                            side_stats['rootSearched'] += 1
                            if res.flipped_top1:
                                side_stats['rootFlipped'] += 1
                        if res.flipped_top1:
                            side_stats['flippedTop1'] += 1

        for i_r, (env_id, seat, _) in enumerate(rows):
            slot = slots[env_id]
            s_state = slot['sides'][sess_idx]
            pkt = slot['packet']
            sess = slot['sessions'][sess_idx]
            s_state['step_counter'] += 1
            ctrl, tok, sel, tr = sess.begin_step(pkt, int(chosen_acts[i_r]), {}, float(vals_all[i_r]), capture_trace=False)
            if sel is None:
                slot['packet'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                s_state['planned_choice_id'] = None
                s_state['planned_choice_sigs'] = None
                record_submitted_selection(slot, sess_idx, pkt, sel)
                forced_steps.append((env_id, sel, (sess_idx, pkt, ctrl, tok, tr)))

    try:
        slots = {}
        for i in range(num_slots):
            s = open_slot(i)
            if s is not None:
                slots[i] = s

        while slots:
            forced_steps = []
            learner_rows = []  # (env_id, seat, encoded)
            opp_rows = []      # (env_id, seat, encoded)

            for env_id, slot in list(slots.items()):
                pkt = slot['packet']
                seat = int(pkt['player'])
                is_learner = (seat == slot['spec']['learnerSeat'])
                sess_idx = 0 if is_learner else 1
                sess = slot['sessions'][sess_idx]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    record_submitted_selection(slot, sess_idx, pkt, forced)
                    forced_steps.append((env_id, forced, None))
                    continue
                enc, fb = sess.prepare(pkt)
                if fb['stop']:
                    after = env.truncate('policy_loop', env_id=env_id)
                    slot['packet'] = after
                    for s in slot['sessions']:
                        s.result(after)
                    continue
                if is_learner:
                    learner_rows.append((env_id, seat, enc))
                else:
                    opp_rows.append((env_id, seat, enc))

            # Learner batched pass (optionally refined by Closed-Decklist Gumbel Search!)
            if learner_rows:
                run_side_batch(
                    learner_rows, 0, learner_model, use_search, searcher, search_cfg,
                    value_eval_fn, search_stats,
                )

            # Opponent batched pass (raw neural net OR symmetric closed-decklist search!)
            if opp_rows:
                run_side_batch(
                    opp_rows, 1, opp_model, opp_use_search, opp_searcher, eff_opp_search_cfg,
                    opp_value_eval_fn, opp_search_stats,
                )

            if forced_steps:
                step_pairs = [(eid, sel) for eid, sel, _ in forced_steps]
                if hasattr(env, 'step_many') and len(step_pairs) > 1:
                    packets = env.step_many(step_pairs)
                else:
                    packets = {eid: env.step(sel, env_id=eid) for eid, sel in step_pairs}
                for eid, sel, pending in forced_steps:
                    slot = slots[eid]
                    after = packets[eid]
                    if pending is not None:
                        sess_idx, p_before, ctrl, tok, tr = pending
                        slot['packet'], _ = slot['sessions'][sess_idx].finish_step(p_before, ctrl, tok, sel, after, tr)
                        slot['sessions'][1 - sess_idx].result(slot['packet'])
                    else:
                        slot['packet'] = after
                        for s in slot['sessions']:
                            s.result(after)
                    slot['auditor'].observe_after_packet(slot['packet'])
                    # Feed ONLY each seat's own legal packets into its isolated BeliefTracker!
                    cur = slot['packet']
                    is_action_or_done = (cur.get('decision') is None or (cur.get('decision', {}).get('kind') == 'action'))
                    if use_search and slot['tracker_id']:
                        if is_action_or_done:
                            slot['sides'][0]['tx_root'] = None
                        if cur.get('player') == slot['spec']['learnerSeat'] and cur.get('decision') is not None:
                            slot['search_env'].belief_observe(slot['tracker_id'], cur)
                    if opp_use_search and slot['opp_tracker_id']:
                        if is_action_or_done:
                            slot['sides'][1]['tx_root'] = None
                        if cur.get('player') == (1 - slot['spec']['learnerSeat']) and cur.get('decision') is not None:
                            slot['search_env'].belief_observe(slot['opp_tracker_id'], cur)

            for env_id, slot in list(slots.items()):
                pkt = slot['packet']
                if pkt.get('decision') is not None:
                    continue
                rel_trackers = [tid for tid in (slot['tracker_id'], slot['opp_tracker_id']) if tid]
                if rel_trackers and slot['search_env'] is not None:
                    slot['search_env'].belief_release(rel_trackers)
                spec = slot['spec']
                l_sum = slot['sessions'][0].summary()
                o_sum = slot['sessions'][1].summary()
                episodes.append({
                    'index': spec['index'],
                    'seed': spec['seed'],
                    'pairId': spec.get('pairId'),
                    'learnerDeck': spec['learnerDeck'],
                    'opponentDeck': spec['opponentDeck'],
                    'learnerSeat': spec['learnerSeat'],
                    'first': spec['first'],
                    'terminated': bool(pkt['terminated']),
                    'truncated': bool(pkt['truncated']),
                    'winner': pkt['info']['winner'],
                    'reason': pkt['info']['reason'],
                    'steps': int(pkt['steps']),
                    'learnerWon': pkt['info']['winner'] == spec['learnerSeat'],
                    'policyLoop': pkt['info']['reason'] == 'policy_loop',
                    'cancellations': int(l_sum.get('cancellations', 0)),
                    'repeatCancellations': int(l_sum.get('repeatCancellations', 0)),
                    'cancelGuard': l_sum.get('cancelGuard'),
                    'opponentCancelGuard': o_sum.get('cancelGuard'),
                    'opponentRepeatCancellations': int(o_sum.get('repeatCancellations', 0)),
                    'stage7Audit': l_sum.get('stage7'),
                    'humanAudit': slot['auditor'].summary(),
                })
                if progress_every and (len(episodes) % progress_every == 0 or len(episodes) == len(specs)):
                    wins = sum(e['learnerWon'] for e in episodes)
                    elapsed = time.monotonic() - t0
                    print(json.dumps({
                        'arm': label,
                        'completed': len(episodes),
                        'total': len(specs),
                        'winRate': wins / len(episodes),
                        'elapsedSeconds': round(elapsed, 1),
                        'secPerGame': round(elapsed / len(episodes), 2),
                    }), flush=True)
                nxt = open_slot(env_id)
                if nxt is None:
                    del slots[env_id]
                else:
                    slots[env_id] = nxt
    finally:
        for senv in search_envs:
            senv.close()

    elapsed = time.monotonic() - t0
    episodes.sort(key=lambda e: e['index'])
    by_deck = {}
    for dk in sorted({e['learnerDeck'] for e in episodes}):
        sub = [e for e in episodes if e['learnerDeck'] == dk]
        by_deck[dk] = {
            'games': len(sub),
            'wins': sum(e['learnerWon'] for e in sub),
            'winRate': sum(e['learnerWon'] for e in sub) / len(sub),
            'policyLoops': sum(e['policyLoop'] for e in sub),
            'repeatCancellations': sum(e['repeatCancellations'] for e in sub),
        }

    joltik_targets = {}
    for e in episodes:
        for k, v in ((e.get('stage7Audit') or {}).get('joltikTargets') or {}).items():
            joltik_targets[k] = joltik_targets.get(k, 0) + v

    preset_eps = [e for e in episodes if e['learnerDeck'] not in curriculum.custom]
    custom_eps = [e for e in episodes if e['learnerDeck'] in curriculum.custom]
    summary = {
        'arm': label,
        'games': len(episodes),
        'wins': sum(e['learnerWon'] for e in episodes),
        'winRate': sum(e['learnerWon'] for e in episodes) / max(1, len(episodes)),
        'presetWinRate': (sum(e['learnerWon'] for e in preset_eps) / len(preset_eps)) if preset_eps else None,
        'customWinRate': (sum(e['learnerWon'] for e in custom_eps) / len(custom_eps)) if custom_eps else None,
        'policyLoops': sum(e['policyLoop'] for e in episodes),
        'cancellations': sum(e['cancellations'] for e in episodes),
        'repeatCancellations': sum(e['repeatCancellations'] for e in episodes),
        'elapsedSeconds': round(elapsed, 2),
        'secPerGame': round(elapsed / max(1, len(episodes)), 3),
        'joltikTargets': joltik_targets,
        'humanAudit': aggregate_human_audits(episodes),
        'searchStats': search_stats if use_search else None,
        'oppSearchStats': opp_search_stats if opp_use_search else None,
    }
    if episodes and episodes[0]['pairId'] is not None:
        pairs = [episodes[i:i+2] for i in range(0, len(episodes), 2)]
        complete = [pair for pair in pairs if len(pair) == 2
                    and pair[0]['pairId'] == pair[1]['pairId']
                    and all(e['winner'] in (0, 1) and not e['truncated'] for e in pair)]
        summary['paired'] = {
            'pairs': len(pairs), 'incomplete': len(pairs) - len(complete),
            'swept': sum(all(e['learnerWon'] for e in pair) for pair in complete),
            'split': sum(sum(e['learnerWon'] for e in pair) == 1 for pair in complete),
            'lostBoth': sum(not any(e['learnerWon'] for e in pair) for pair in complete),
        }
    return {'summary': summary, 'byDeck': by_deck, 'episodes': episodes}


def main():
    parser = argparse.ArgumentParser(description='Stage 9.1 matched-seed Raw vs Closed-Decklist Gumbel Search benchmark')
    parser.add_argument('--checkpoint', required=True, help='Learner policy checkpoint path (928k or 2.22M)')
    parser.add_argument('--value-checkpoint', default=None, help='Optional decoupled Stage 9 ValueNet checkpoint')
    parser.add_argument('--config', default='training/configs/stage8-rlhf.json', help='Stage 7/8 config JSON')
    parser.add_argument('--opponent', choices=('u1300', 'self'), default='u1300')
    parser.add_argument('--opponent-checkpoint', default=None, help='Optional custom opponent policy checkpoint (overrides --opponent)')
    parser.add_argument('--opponent-value-checkpoint', default=None, help='Optional opponent ValueNet checkpoint for --opponent-search (defaults to --value-checkpoint; pass "none" for policy critic)')
    parser.add_argument('--opponent-search', action='store_true', help='Enable closed-decklist Gumbel search for the opponent (search-vs-search acceptance benchmark)')
    parser.add_argument('--opponent-search-module', help='Trusted API-compatible Python module under training.rl')
    parser.add_argument('--paired-seats', action='store_true',
                        help='Play each scheduled seed twice with policies swapped (doubles games)')
    parser.add_argument('--opponent-decks', help='Comma-separated opponent deck IDs (without --mirror)')
    parser.add_argument('--opp-skip-prior', type=float)
    parser.add_argument('--opp-q-scale', type=float)
    parser.add_argument('--opp-worlds', type=int, default=None)
    parser.add_argument('--opp-top-k', type=int, default=None)
    parser.add_argument('--opp-turn-horizon', type=int, default=None)
    parser.add_argument('--opp-max-sim-steps', type=int, default=None)
    parser.add_argument('--opp-choice-scope', choices=('all', 'board', 'board_hand', 'board_hand_deck', 'none'), default=None)
    parser.add_argument('--opp-search-depth', type=int, default=None)
    parser.add_argument('--skip-raw', action='store_true', help='Skip running the raw-policy baseline arm (useful in search-vs-search benchmarks)')
    parser.add_argument('--mirror', action='store_true', help='Mirror-match mode: each deck plays strictly against itself (eliminates type-matchup noise)')
    parser.add_argument('--decks', default='preset-joltik,preset-eevee-box,preset-gardevoir,s7-generator,s7-alakazam,s7-poison,s7-thorns',
                        help='Comma-separated learner deck IDs, or "all19"')
    parser.add_argument('--games-per-deck', type=int, default=19, help='Games per learner deck (76 = full 19-opp x 4)')
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=919001)
    parser.add_argument('--cancel-guard', action='store_true', help='Enable CancelGuard (default OFF to measure true policy)')
    parser.add_argument('--worlds', type=int, default=4, help='Number of closed-decklist parallel worlds K')
    parser.add_argument('--top-k', type=int, default=4, help='Max root candidate actions B')
    parser.add_argument('--turn-horizon', type=int, default=2, help='1=end of own turn, 2=end of opp reply turn')
    parser.add_argument('--max-sim-steps', type=int, default=48)
    parser.add_argument('--q-scale', type=float, default=3.0)
    parser.add_argument('--skip-prior', type=float, default=0.85)
    parser.add_argument('--include-retreat', action='store_true', help='Always include legal retreat candidate in root search')
    parser.add_argument('--choice-scope', choices=('all', 'board', 'board_hand', 'board_hand_deck', 'none'), default='all',
                        help='Which choice menus to search: all, board, board_hand, board_hand_deck (+ full-deck 1/2-card tutors), or none')
    parser.add_argument('--no-search-choices', action='store_true', help='Disable Stage 9.1b choice-level search (alias for --choice-scope none)')
    parser.add_argument('--choice-top-k', type=int, default=3, help='Max semantically distinct choice candidates')
    parser.add_argument('--choice-skip-prior', type=float, default=0.85, help='Skip choice search when top-1 prob >= threshold')
    parser.add_argument('--deck-search-top-k', type=int, default=3, help='Max distinct candidates for targeted full-deck search choices')
    parser.add_argument('--deck-search-skip-prior', type=float, default=0.85, help='Skip targeted full-deck search choice when top-1 prob >= threshold')
    parser.add_argument('--search-depth', type=int, default=1, help='1=flat rollout (Stage 9.1), 2/3=within-turn multi-ply combo tree (Stage 9.3)')
    parser.add_argument('--ply2-top-k', type=int, default=2, help='Max deep candidates at post-root same-turn action nodes')
    parser.add_argument('--ply2-skip-prior', type=float, default=0.70, help='Skip ply-2 split when ply-2 top-1 prior >= threshold')
    parser.add_argument('--ply3-skip-prior', type=float, default=0.65, help='Skip ply-3 split when ply-3 top-1 prior >= threshold')
    parser.add_argument('--deep-q-scale', type=float, default=1.0, help='Conservative internal-node backup q_scale (reduces single-world overestimation bias)')
    parser.add_argument('--max-deep-splits', type=int, default=8, help='Max deep splits per (decision, world) to bound latency')
    parser.add_argument('--no-ply2-on-choices', action='store_true', help='Disable deep combo expansion after searched choices')
    parser.add_argument('--no-opp-turn-promotions', action='store_true', help='Disable opponent-turn post-KO promotion search')
    parser.add_argument('--terminal-progress-tiebreak', type=float, default=0.12,
                        help='Anti-resignation terminal tie-break amplitude (0 disables)')
    parser.add_argument('--jitter-slots', type=int, default=4)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    if args.mirror and args.opponent_decks:
        parser.error('--opponent-decks cannot be combined with --mirror')
    if not args.opponent_search and (args.opponent_search_module or args.opponent_value_checkpoint or
                                     any(k.startswith('opp_') and v is not None for k, v in vars(args).items())):
        parser.error('Opponent search settings require --opponent-search')
    opp_engine = is_mcts
    if args.opponent_search_module:
        if not args.opponent_search_module.isidentifier():
            parser.error('Specify only the module name under training/rl/')
        opp_engine = importlib.import_module('training.rl.' + args.opponent_search_module)
    cfg = load_config(args.config)
    device = resolve_device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cls = ParallelPokemonEnv if args.envs > 1 else PokemonEnv
    with env_cls(size=args.envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        curriculum = bind_curriculum(cfg, catalog)
        custom_deck_file = cfg['stage7']['deck_file']

        learner_model, learner_ck = load_checkpoint_network(args.checkpoint, encoder, device)
        value_eval_fn, value_kind = None, 'policy_critic'
        if args.value_checkpoint:
            value_eval_fn, _, value_kind = load_value_network(args.value_checkpoint, encoder, device)
        if args.opponent_checkpoint:
            opp_model, _ = load_checkpoint_network(args.opponent_checkpoint, encoder, device)
            opp_label = str(Path(args.opponent_checkpoint).name)
        elif args.opponent == 'self':
            opp_model = learner_model
            opp_label = 'self'
        else:
            opp_label, opp_model = load_reference_compat(cfg, encoder, device, resume=False)

        opp_value_eval_fn, opp_value_kind = None, 'policy_critic'
        if args.opponent_search:
            if args.opponent_value_checkpoint is None:
                opp_value_eval_fn, opp_value_kind = value_eval_fn, value_kind
            elif args.opponent_value_checkpoint.strip().lower() != 'none':
                opp_value_eval_fn, _, opp_value_kind = load_value_network(args.opponent_value_checkpoint, encoder, device)

        learner_decks = parse_decks(args.decks)
        specs = build_match_schedule(
            curriculum, learner_decks=learner_decks, games_per_deck=args.games_per_deck,
            seed=args.seed, mirror=bool(args.mirror), paired_seats=args.paired_seats,
            opponent_decks=parse_decks(args.opponent_decks),
        )
        choice_scope = 'none' if args.no_search_choices else args.choice_scope
        search_cfg = SearchConfig(
            worlds=args.worlds,
            top_k=args.top_k,
            turn_horizon=args.turn_horizon,
            max_sim_steps=args.max_sim_steps,
            skip_prior_threshold=args.skip_prior,
            always_include_retreat=bool(args.include_retreat),
            search_choices=(choice_scope != 'none'),
            choice_scope=choice_scope,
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
        opp_search_cfg = None
        if args.opponent_search:
            opp_scope = args.opp_choice_scope if args.opp_choice_scope is not None else choice_scope
            opp_search_cfg = opp_engine.SearchConfig(
                **{
                    **search_cfg.__dict__,
                    'skip_prior_threshold': args.opp_skip_prior if args.opp_skip_prior is not None else search_cfg.skip_prior_threshold,
                    'q_scale': args.opp_q_scale if args.opp_q_scale is not None else search_cfg.q_scale,
                    'worlds': args.opp_worlds if args.opp_worlds is not None else search_cfg.worlds,
                    'top_k': args.opp_top_k if args.opp_top_k is not None else search_cfg.top_k,
                    'turn_horizon': args.opp_turn_horizon if args.opp_turn_horizon is not None else search_cfg.turn_horizon,
                    'max_sim_steps': args.opp_max_sim_steps if args.opp_max_sim_steps is not None else search_cfg.max_sim_steps,
                    'choice_scope': opp_scope,
                    'search_choices': (opp_scope != 'none'),
                    'search_depth': args.opp_search_depth if args.opp_search_depth is not None else search_cfg.search_depth,
                }
            )

        print(json.dumps({
            'mode': 'stage9_search_eval_start',
            'checkpoint': str(args.checkpoint),
            'valueCheckpoint': str(args.value_checkpoint) if args.value_checkpoint else None,
            'valueKind': value_kind,
            'learnerParams': sum(p.numel() for p in learner_model.parameters()),
            'opponent': opp_label,
            'opponentSearch': bool(args.opponent_search),
            'opponentValueKind': opp_value_kind if args.opponent_search else None,
            'mirror': bool(args.mirror),
            'games': len(specs),
            'envs': args.envs,
            'device': device,
            'cancelGuard': bool(args.cancel_guard),
            'searchConfig': search_cfg.__dict__,
            'oppSearchConfig': opp_search_cfg.__dict__ if opp_search_cfg is not None else None,
        }), flush=True)

        def identity(path):
            if not path:
                return None
            path = Path(path).resolve()
            return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

        opp_path = args.opponent_checkpoint or (args.checkpoint if args.opponent == 'self'
                    else Path(__file__).resolve().parents[1] / cfg['stage7']['reference'])
        opp_val_path = args.opponent_value_checkpoint or args.value_checkpoint
        provenance = {
            'seed': args.seed, 'pairedSeats': args.paired_seats, 'mirror': args.mirror,
            'policy': identity(args.checkpoint), 'opponentPolicy': identity(opp_path),
            'value': identity(args.value_checkpoint),
            'opponentValue': identity(opp_val_path) if opp_value_eval_fn is not None else None,
            'searchEngine': identity(is_mcts.__file__),
            'searchWorker': identity(Path(__file__).resolve().parents[1] / 'tools/search-env.mjs'),
            'determinizer': identity(Path(__file__).with_name('determinize.mjs')),
            'opponentEngine': identity(opp_engine.__file__) if args.opponent_search else None,
            'configFile': identity(args.config), 'deckFile': identity(custom_deck_file),
            'layoutFingerprint': encoder.metadata['layoutFingerprint'],
        }
        # Freeze the opponent across both arms so the delta isolates learner search.
        opponent_options = dict(opp_use_search=bool(args.opponent_search), opp_search_cfg=opp_search_cfg,
                                opp_value_eval_fn=opp_value_eval_fn, opp_engine=opp_engine)
        raw_rep = None
        if not args.skip_raw:
            raw_rep = run_benchmark_arm(
                env=env, encoder=encoder, learner_model=learner_model, opp_model=opp_model,
                curriculum=curriculum, cfg=cfg, specs=specs, device=device,
                use_search=False, search_cfg=search_cfg, use_cancel_guard=bool(args.cancel_guard),
                custom_deck_file=custom_deck_file, value_eval_fn=None, **opponent_options,
                label='raw_vs_search' if args.opponent_search else 'raw',
            )
        search_rep = run_benchmark_arm(
            env=env, encoder=encoder, learner_model=learner_model, opp_model=opp_model,
            curriculum=curriculum, cfg=cfg, specs=specs, device=device,
            use_search=True, search_cfg=search_cfg, use_cancel_guard=bool(args.cancel_guard),
            custom_deck_file=custom_deck_file, value_eval_fn=value_eval_fn,
            **opponent_options,
            label='search_vs_search' if args.opponent_search else 'search',
        )

    diff = (search_rep['summary']['winRate'] - raw_rep['summary']['winRate']) if raw_rep is not None else None
    by_deck_cmp = {}
    for dk in sorted(search_rep['byDeck']):
        sw = search_rep['byDeck'][dk]['winRate']
        rw = raw_rep['byDeck'][dk]['winRate'] if raw_rep is not None else None
        by_deck_cmp[dk] = {
            'raw': rw,
            'search': sw,
            'diff': (sw - rw) if rw is not None else None,
            'games': search_rep['byDeck'][dk]['games'],
        }

    final_summary = {
        'mode': 'stage9_search_eval_done',
        **provenance,
        'checkpoint': str(args.checkpoint),
        'opponent': opp_label,
        'opponentSearch': bool(args.opponent_search),
        'games': len(specs),
        'cancelGuard': bool(args.cancel_guard),
        'searchConfig': search_cfg.__dict__,
        'oppSearchConfig': opp_search_cfg.__dict__ if opp_search_cfg is not None else None,
        'raw': raw_rep['summary'] if raw_rep is not None else None,
        'search': search_rep['summary'],
        'winRateDiff': diff,
        'byDeckComparison': by_deck_cmp,
    }
    if raw_rep is not None:
        (out_dir / 'raw-report.json').write_text(json.dumps(raw_rep, ensure_ascii=False, indent=2), encoding='utf8')
    (out_dir / 'search-report.json').write_text(json.dumps(search_rep, ensure_ascii=False, indent=2), encoding='utf8')
    (out_dir / 'summary.json').write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(final_summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
