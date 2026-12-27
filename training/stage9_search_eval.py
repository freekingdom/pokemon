"""Stage 9.1: Zero-Training-Cost Matched-Seed Benchmark (Raw Neural Net vs Closed-Decklist Gumbel Search).

Runs identical `(seed, learnerDeck, opponentDeck, first)` games twice:
  1. `raw`: pure neural network (zero search)
  2. `search`: identical neural network + Cross-Turn Closed-Decklist Gumbel Search (`is_mcts.py`)

Uses `training/rl/stage8.py` for full cross-architecture compatibility (e.g. 2.22M Stage 8
student vs 928k `u1300` reference, or `self` mirror benchmark).
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl import stage7
from training.rl.config import load_config, resolve_device
from training.rl.encoding import Encoder
from training.rl.guarded_stage7 import GuardedAuditSession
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
from training.rl.stage8 import load_checkpoint_network, load_reference_compat
from training.stage9_human_audit import HumanBlunderAuditor, aggregate_human_audits
from training.stage9_value_net import load_value_network


def build_match_schedule(curriculum, *, learner_decks=None, opponent_decks=None, games_per_deck=19, seed=919001, mirror=False):
    all_decks = list(curriculum.presets) + list(curriculum.custom)
    l_decks = list(learner_decks) if learner_decks else list(all_decks)
    o_decks = list(opponent_decks) if opponent_decks else list(all_decks)
    for d in l_decks + o_decks:
        if d not in all_decks:
            raise ValueError(f'Unknown deck id: {d}')

    specs = []
    idx = 0
    for ld in l_decks:
        # Cycle evenly across all opponent decks (or mirror same deck when `mirror=True`) and alternate first/second!
        for k in range(int(games_per_deck)):
            od = ld if mirror else o_decks[k % len(o_decks)]
            first = k % 2
            l_seat = (k // 2) % 2
            decks = [ld, od] if l_seat == 0 else [od, ld]
            specs.append({
                'index': idx,
                'seed': int((seed + idx * 1009) & 0xffffffff),
                'learnerDeck': ld,
                'opponentDeck': od,
                'learnerSeat': l_seat,
                'first': first,
                'decks': decks,
            })
            idx += 1
    return specs


def resolve_deck_arg(curriculum, deck_id):
    return curriculum.custom[deck_id] if deck_id in curriculum.custom else deck_id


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

    num_envs = len(env._workers) if hasattr(env, '_workers') else 1
    num_slots = min(num_envs, len(specs))
    search_envs = (
        [SearchEnv(custom_deck_file=custom_deck_file, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) for _ in range(num_slots)]
        if use_search else []
    )
    searcher = (
        GumbelISSearcher(encoder, learner_model, device, search_cfg, sim_session_config=session_cfg, value_eval_fn=value_eval_fn)
        if use_search else None
    )

    t0 = time.monotonic()
    episodes = []
    search_stats = {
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
    next_spec = 0

    def open_slot(env_id):
        nonlocal next_spec
        if next_spec >= len(specs):
            return None
        spec = specs[next_spec]
        next_spec += 1
        env_decks = [resolve_deck_arg(curriculum, d) for d in spec['decks']]
        pkt = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        tracker_id = None
        if use_search:
            tracker_id = f"tr_{spec['index']}"
            l_seat = spec['learnerSeat']
            search_envs[env_id].belief_create(tracker_id, l_seat)
            if pkt['player'] == l_seat:
                search_envs[env_id].belief_observe(tracker_id, pkt)
        return {
            'spec': spec,
            'packet': pkt,
            'sessions': [session_cls(encoder, session_cfg), PolicySession(encoder, session_cfg)],
            'auditor': HumanBlunderAuditor(spec['learnerSeat'], getattr(encoder, 'catalog', None)),
            'tracker_id': tracker_id,
            'search_env': search_envs[env_id] if use_search else None,
            'step_counter': 0,
            'tx_root': None,
            'planned_sig': None,
            'planned_turn': None,
            'planned_choice_id': None,
            'planned_choice_sigs': None,
        }

    def record_learner_submitted_selection(slot, pkt_before, selection):
        if selection is None:
            return
        slot['auditor'].observe_before_decision(pkt_before, selection)
        if not use_search:
            return
        d = pkt_before.get('decision') or {}
        if d.get('kind') == 'action':
            cand = next((c for c in (d.get('candidates') or []) if c['id'] == selection.get('actionId')), None)
            card_key = (cand.get('features') or {}).get('cardKey') if cand is not None else None
            # Skip prefix replay for pre-choice coin-flip actions (e.g. pokemonCatcher)
            if cand is not None and pkt_before['observation']['state']['phase'] == 'play' and card_key != 'pokemonCatcher':
                slot['tx_root'] = {
                    'visibleState': pkt_before['observation']['state'],
                    'knownDeckTop': pkt_before['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(cand['action']),
                    'prefixSelections': [],
                }
            else:
                slot['tx_root'] = None
        elif d.get('kind') == 'choice' and slot.get('tx_root') is not None:
            # Any choice with `view` (e.g. electricGenerator top-5 peek) depends on real deck order;
            # invalidate tx_root so later steps in that transaction do not replay a mismatched top-N!
            if (d.get('choice') or {}).get('view'):
                slot['tx_root'] = None
                return
            sem = semantic_choice_selection(pkt_before, selection)
            if sem is None:
                slot['tx_root'] = None
            else:
                slot['tx_root']['prefixSelections'].append(sem)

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
                sess = slot['sessions'][0 if is_learner else 1]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    if is_learner:
                        record_learner_submitted_selection(slot, pkt, forced)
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

            # Learner batched pass (optionally refined by Stage 9.1 Cross-Turn Gumbel Search!)
            if learner_rows:
                batch = collate([row[2] for row in learner_rows], device)
                with torch.no_grad():
                    dist, values = learner_model(batch)
                    probs_all = dist.probs.detach().cpu().numpy()
                    if use_search and value_eval_fn is not None:
                        vals_all = value_eval_fn(batch).detach().cpu().tolist()
                    else:
                        vals_all = values.detach().cpu().tolist()

                chosen_acts = [
                    deterministic_argmax_probs(probs_all[i_r], enc.mask)
                    for i_r, (_, _, enc) in enumerate(learner_rows)
                ]
                if use_search:
                    s_reqs = []
                    s_map = []
                    for i_r, (env_id, seat, enc) in enumerate(learner_rows):
                        slot = slots[env_id]
                        pkt = slot['packet']
                        if pkt['observation']['state']['phase'] != 'play':
                            continue
                        kind = pkt['decision']['kind']
                        if kind == 'action':
                            slot['planned_choice_id'] = None
                            slot['planned_choice_sigs'] = None
                            search_stats['rootDecisions'] += 1
                            cur_turn = int(pkt['observation']['state']['turn'])
                            plan_sig = slot['planned_sig'] if slot['planned_turn'] == cur_turn else None
                            slot['planned_sig'] = None
                            slot['planned_turn'] = None
                            s_map.append(i_r)
                            s_reqs.append(SearchRequest(
                                game_id=f"g{slot['spec']['index']}",
                                packet=pkt,
                                encoded=enc,
                                prior_probs=probs_all[i_r],
                                root_value=float(vals_all[i_r]),
                                search_env=slot['search_env'],
                                seed=int((slot['spec']['seed'] + slot['step_counter'] * 4099) & 0xffffffff),
                                tracker_id=slot['tracker_id'],
                                session_history=getattr(slot['sessions'][0], 'history', None),
                                planned_action_sig=plan_sig,
                            ))
                        elif kind == 'choice' and search_cfg.search_choices:
                            dec_id = pkt['decision'].get('id')
                            if slot.get('planned_choice_id') != dec_id:
                                slot['planned_choice_id'] = None
                                slot['planned_choice_sigs'] = None
                            if slot.get('planned_choice_sigs'):
                                ptok, prem = match_planned_choice_token(
                                    pkt, slot['sessions'][0].controller, enc, slot['planned_choice_sigs']
                                )
                                if ptok is not None:
                                    chosen_acts[i_r] = int(ptok)
                                    slot['planned_choice_sigs'] = prem
                                    continue
                                slot['planned_choice_id'] = None
                                slot['planned_choice_sigs'] = None
                            search_stats['choiceDecisions'] += 1
                            s_map.append(i_r)
                            s_reqs.append(SearchRequest(
                                game_id=f"g{slot['spec']['index']}",
                                packet=pkt,
                                encoded=enc,
                                prior_probs=probs_all[i_r],
                                root_value=float(vals_all[i_r]),
                                search_env=slot['search_env'],
                                seed=int((slot['spec']['seed'] + slot['step_counter'] * 4099) & 0xffffffff),
                                tracker_id=slot['tracker_id'],
                                session_history=getattr(slot['sessions'][0], 'history', None),
                                controller=slot['sessions'][0].controller,
                                tx_root=slot['tx_root'],
                            ))
                    if s_reqs:
                        ts = time.monotonic()
                        s_results = searcher.search_batch(s_reqs)
                        search_stats['searchWallSeconds'] += time.monotonic() - ts
                        for i_r, res in zip(s_map, s_results):
                            chosen_acts[i_r] = int(res.action_index)
                            search_stats['failedBranches'] += int(res.failed_branches)
                            if res.searched:
                                env_id_r = learner_rows[i_r][0]
                                slot_r = slots[env_id_r]
                                if res.planned_next_action_sig:
                                    slot_r['planned_sig'] = res.planned_next_action_sig
                                    slot_r['planned_turn'] = int(slot_r['packet']['observation']['state']['turn'])
                                if res.planned_choice_option_sigs:
                                    slot_r['planned_choice_id'] = slot_r['packet']['decision'].get('id')
                                    slot_r['planned_choice_sigs'] = list(res.planned_choice_option_sigs)
                                search_stats['searchedDecisions'] += 1
                                search_stats['totalSimSteps'] += res.sim_steps
                                search_stats['ply2Splits'] += int(getattr(res, 'ply2_splits', 0))
                                if res.decision_kind == 'choice':
                                    search_stats['choiceSearched'] += 1
                                    if res.flipped_top1:
                                        search_stats['choiceFlipped'] += 1
                                    if getattr(res, 'ko_promotion', False):
                                        search_stats['koPromotionsSearched'] += 1
                                        if res.flipped_top1:
                                            search_stats['koPromotionsFlipped'] += 1
                                else:
                                    search_stats['rootSearched'] += 1
                                    if res.flipped_top1:
                                        search_stats['rootFlipped'] += 1
                                if res.flipped_top1:
                                    search_stats['flippedTop1'] += 1

                for i_r, (env_id, seat, _) in enumerate(learner_rows):
                    slot = slots[env_id]
                    pkt = slot['packet']
                    sess = slot['sessions'][0]
                    slot['step_counter'] += 1
                    ctrl, tok, sel, tr = sess.begin_step(pkt, int(chosen_acts[i_r]), {}, float(vals_all[i_r]), capture_trace=False)
                    if sel is None:
                        slot['packet'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        slot['planned_choice_id'] = None
                        slot['planned_choice_sigs'] = None
                        record_learner_submitted_selection(slot, pkt, sel)
                        forced_steps.append((env_id, sel, (0, pkt, ctrl, tok, tr)))

            # Opponent batched pass (always pure neural network with deterministic tie-breaking)
            if opp_rows:
                batch = collate([row[2] for row in opp_rows], device)
                with torch.no_grad():
                    dist, values = opp_model(batch)
                    opp_probs = dist.probs.detach().cpu().numpy()
                    vals_all = values.detach().cpu().tolist()
                for i_r, (env_id, seat, enc) in enumerate(opp_rows):
                    act_i = deterministic_argmax_probs(opp_probs[i_r], enc.mask)
                    slot = slots[env_id]
                    pkt = slot['packet']
                    sess = slot['sessions'][1]
                    ctrl, tok, sel, tr = sess.begin_step(pkt, int(act_i), {}, float(vals_all[i_r]), capture_trace=False)
                    if sel is None:
                        slot['packet'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        forced_steps.append((env_id, sel, (1, pkt, ctrl, tok, tr)))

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
                    # Feed ONLY legal learner-visible packets into BeliefTracker!
                    if use_search and slot['tracker_id']:
                        cur = slot['packet']
                        if cur.get('decision') is None or (cur.get('decision', {}).get('kind') == 'action'):
                            slot['tx_root'] = None
                        if cur.get('player') == slot['spec']['learnerSeat'] and cur.get('decision') is not None:
                            slot['search_env'].belief_observe(slot['tracker_id'], cur)

            for env_id, slot in list(slots.items()):
                pkt = slot['packet']
                if pkt.get('decision') is not None:
                    continue
                if use_search and slot['tracker_id']:
                    slot['search_env'].belief_release([slot['tracker_id']])
                spec = slot['spec']
                l_sum = slot['sessions'][0].summary()
                episodes.append({
                    'index': spec['index'],
                    'seed': spec['seed'],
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

    preset_eps = [e for e in episodes if not e['learnerDeck'].startswith('s7-')]
    custom_eps = [e for e in episodes if e['learnerDeck'].startswith('s7-')]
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
    }
    return {'summary': summary, 'byDeck': by_deck, 'episodes': episodes}


def main():
    parser = argparse.ArgumentParser(description='Stage 9.1 matched-seed Raw vs Closed-Decklist Gumbel Search benchmark')
    parser.add_argument('--checkpoint', required=True, help='Learner policy checkpoint path (928k or 2.22M)')
    parser.add_argument('--value-checkpoint', default=None, help='Optional decoupled Stage 9 ValueNet checkpoint')
    parser.add_argument('--config', default='training/configs/stage8-rlhf.json', help='Stage 7/8 config JSON')
    parser.add_argument('--opponent', choices=('u1300', 'self'), default='u1300')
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
    parser.add_argument('--choice-scope', choices=('all', 'board', 'board_hand', 'none'), default='all',
                        help='Which choice menus to search: all, board (in-play Pokemon + recovery), board_hand (+ own-hand discard costs), or none')
    parser.add_argument('--no-search-choices', action='store_true', help='Disable Stage 9.1b choice-level search (alias for --choice-scope none)')
    parser.add_argument('--choice-top-k', type=int, default=3, help='Max semantically distinct choice candidates')
    parser.add_argument('--choice-skip-prior', type=float, default=0.85, help='Skip choice search when top-1 prob >= threshold')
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

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cls = ParallelPokemonEnv if args.envs > 1 else PokemonEnv
    with env_cls(size=args.envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        stage7.bind_plan(cfg, catalog)
        curriculum = stage7.Curriculum(cfg, catalog)
        custom_deck_file = cfg['stage7']['deck_file']

        learner_model, learner_ck = load_checkpoint_network(args.checkpoint, encoder, device)
        value_eval_fn, value_kind = None, 'policy_critic'
        if args.value_checkpoint:
            value_eval_fn, _, value_kind = load_value_network(args.value_checkpoint, encoder, device)
        if args.opponent == 'self':
            opp_model = learner_model
            opp_label = 'self'
        else:
            opp_label, opp_model = load_reference_compat(cfg, encoder, device, resume=False)

        learner_decks = None if args.decks.strip().lower() == 'all19' else [d.strip() for d in args.decks.split(',') if d.strip()]
        specs = build_match_schedule(
            curriculum, learner_decks=learner_decks, games_per_deck=args.games_per_deck,
            seed=args.seed, mirror=bool(args.mirror),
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

        print(json.dumps({
            'mode': 'stage9_search_eval_start',
            'checkpoint': str(args.checkpoint),
            'valueCheckpoint': str(args.value_checkpoint) if args.value_checkpoint else None,
            'valueKind': value_kind,
            'learnerParams': sum(p.numel() for p in learner_model.parameters()),
            'opponent': opp_label,
            'mirror': bool(args.mirror),
            'games': len(specs),
            'envs': args.envs,
            'device': device,
            'cancelGuard': bool(args.cancel_guard),
            'searchConfig': search_cfg.__dict__,
        }), flush=True)

        raw_rep = run_benchmark_arm(
            env=env, encoder=encoder, learner_model=learner_model, opp_model=opp_model,
            curriculum=curriculum, cfg=cfg, specs=specs, device=device,
            use_search=False, search_cfg=search_cfg, use_cancel_guard=bool(args.cancel_guard),
            custom_deck_file=custom_deck_file, value_eval_fn=None, label='raw',
        )
        search_rep = run_benchmark_arm(
            env=env, encoder=encoder, learner_model=learner_model, opp_model=opp_model,
            curriculum=curriculum, cfg=cfg, specs=specs, device=device,
            use_search=True, search_cfg=search_cfg, use_cancel_guard=bool(args.cancel_guard),
            custom_deck_file=custom_deck_file, value_eval_fn=value_eval_fn, label='search',
        )

    diff = search_rep['summary']['winRate'] - raw_rep['summary']['winRate']
    by_deck_cmp = {}
    for dk in sorted(raw_rep['byDeck']):
        rw = raw_rep['byDeck'][dk]['winRate']
        sw = search_rep['byDeck'][dk]['winRate']
        by_deck_cmp[dk] = {'raw': rw, 'search': sw, 'diff': sw - rw, 'games': raw_rep['byDeck'][dk]['games']}

    final_summary = {
        'mode': 'stage9_search_eval_done',
        'checkpoint': str(args.checkpoint),
        'opponent': opp_label,
        'games': len(specs),
        'cancelGuard': bool(args.cancel_guard),
        'searchConfig': search_cfg.__dict__,
        'raw': raw_rep['summary'],
        'search': search_rep['summary'],
        'winRateDiff': diff,
        'byDeckComparison': by_deck_cmp,
    }
    (out_dir / 'raw-report.json').write_text(json.dumps(raw_rep, ensure_ascii=False, indent=2), encoding='utf8')
    (out_dir / 'search-report.json').write_text(json.dumps(search_rep, ensure_ascii=False, indent=2), encoding='utf8')
    (out_dir / 'summary.json').write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(final_summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
