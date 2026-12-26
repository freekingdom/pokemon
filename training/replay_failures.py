"""Replay repeat-cancel / losing evaluation episodes with Guard ON vs OFF and Teacher divergence diagnostics.

Also provides `collect_failure_state_corrections(...)` so Stage 7 BC correction can collect
true on-policy Teacher labels (DAgger) directly on states visited during real model failures.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .pokemon_env import PokemonEnv
from .rl import guarded_stage7, stage7
from .rl.architectures import build_policy_network
from .rl.bc import BCSample, _finish_seat_samples
from .rl.checkpoint import atomic_json, load_checkpoint
from .rl.choices import ChoiceController
from .rl.config import load_config, resolve_device
from .rl.encoding import Encoder
from .rl.session import PolicySession, policy_decisions
from .rl.teacher import TeacherClient

DEFAULT_U1300_REF = Path('models/stage7-u1300.pt')


def _stable_rank_key(seed, deck, opp):
    return hashlib.sha256(f'fail:{deck}:{opp}:{seed}'.encode()).hexdigest()


def select_failure_episodes(report_paths, *, mode='all', decks=None, max_games=48):
    """Select failing / repeat-cancel episodes stratified evenly across BOTH learner decks AND opponent decks."""
    deck_set = set(decks or ())
    repeat_by_deck = {}
    loss_by_deck_opp = {}
    seen = set()

    for path in report_paths:
        p = Path(path)
        if not p.exists():
            raise ValueError(f'Failure report not found: {p}')
        data = json.loads(p.read_text(encoding='utf8'))
        opponent = data.get('opponent', 'u1300')
        for ep in data.get('episodes', []):
            dk = ep.get('learnerDeck')
            if deck_set and dk not in deck_set:
                continue
            key = (ep.get('seed'), dk, ep.get('opponentDeck'), ep.get('learnerSeat'), ep.get('first'), opponent)
            if key in seen:
                continue
            seen.add(key)
            has_rc = ((ep.get('cancelGuard') or {}).get('decisions', 0) > 0
                      or ep.get('repeatCancellations', 0) > 0
                      or ep.get('reason') == 'policy_loop')
            is_loss = ep.get('winner') != ep.get('learnerSeat')
            row = {
                'seed': int(ep['seed']),
                'learnerDeck': dk,
                'opponentDeck': ep['opponentDeck'],
                'learnerSeat': int(ep['learnerSeat']),
                'first': int(ep['first']),
                'opponent': opponent,
                'origWinner': ep.get('winner'),
                'sourceReport': str(p),
                'hadRepeatCancel': has_rc,
                'wasLoss': is_loss,
                'repeatCancellations': int(ep.get('repeatCancellations', 0)),
                'cancelGuardDecisions': int((ep.get('cancelGuard') or {}).get('decisions', 0)),
            }
            if has_rc and mode in ('repeat_cancel', 'all'):
                repeat_by_deck.setdefault(dk, []).append(row)
            elif is_loss and mode in ('losses', 'all'):
                loss_by_deck_opp.setdefault(dk, {}).setdefault(ep['opponentDeck'], []).append(row)

    # Sort each learner deck's repeat-cancel episodes by severity, preferring exact checkpoint opponents over drifted teacher,
    # with deterministic tie-break across opponents.
    for dk, rows in repeat_by_deck.items():
        rows.sort(key=lambda r: (
            -(r['cancelGuardDecisions'] + r['repeatCancellations']),
            1 if r['opponent'] == 'teacher' else 0,
            _stable_rank_key(r['seed'], dk, r['opponentDeck']),
        ))

    # For each learner deck, interleave ordinary losses round-robin across ALL distinct opponent decks
    # (deterministic hash order of opponents per learner deck so no single opponent like preset-dragapult dominates!).
    loss_interleaved = {}
    for dk, opp_map in loss_by_deck_opp.items():
        opp_keys = sorted(opp_map, key=lambda o: _stable_rank_key(0, dk, o))
        for o in opp_keys:
            opp_map[o].sort(key=lambda r: (
                1 if r['opponent'] == 'teacher' else 0,
                _stable_rank_key(r['seed'], dk, o),
            ))
        merged = []
        pos = {o: 0 for o in opp_keys}
        while True:
            progressed = False
            for o in opp_keys:
                if pos[o] < len(opp_map[o]):
                    merged.append(opp_map[o][pos[o]])
                    pos[o] += 1
                    progressed = True
            if not progressed:
                break
        loss_interleaved[dk] = merged

    selected = []
    # 1) Round-robin repeat-cancel selection across learner decks (capped at 1/3 of budget in 'all' mode
    #    so ordinary losses across all target focus decks get the majority of slots!).
    rc_total_avail = sum(len(v) for v in repeat_by_deck.values())
    rc_cap = max_games if mode == 'repeat_cancel' else min(rc_total_avail, max(1, max_games // 3))
    rc_decks = sorted(repeat_by_deck)
    rc_pos = {dk: 0 for dk in rc_decks}
    while len(selected) < rc_cap and rc_decks:
        progressed = False
        for dk in rc_decks:
            if len(selected) >= rc_cap:
                break
            if rc_pos[dk] < len(repeat_by_deck[dk]):
                selected.append(repeat_by_deck[dk][rc_pos[dk]])
                rc_pos[dk] += 1
                progressed = True
        if not progressed:
            break

    # 2) Fill remaining slots round-robin across ALL focus learner decks, prioritizing decks with fewer total
    #    selected episodes so every target deck gets balanced representation AND diverse opponents!
    deck_counts = Counter(r['learnerDeck'] for r in selected)
    loss_decks = list(decks) if decks else sorted(loss_interleaved)
    loss_decks = [dk for dk in loss_decks if dk in loss_interleaved]
    # Add any remaining decks not in `decks` order
    for dk in sorted(loss_interleaved):
        if dk not in loss_decks:
            loss_decks.append(dk)
    l_pos = {dk: 0 for dk in loss_decks}
    while len(selected) < max_games and loss_decks:
        candidates = [dk for dk in loss_decks if l_pos[dk] < len(loss_interleaved[dk])]
        if not candidates:
            break
        # Pick the deck with the lowest total count so far (tie-broken by decks list order)
        dk = min(candidates, key=lambda d: (deck_counts[d], loss_decks.index(d)))
        selected.append(loss_interleaved[dk][l_pos[dk]])
        l_pos[dk] += 1
        deck_counts[dk] += 1

    return selected


def _resolve_deck(curriculum, deck_id):
    return curriculum.custom.get(deck_id, deck_id)


def _describe_selection(trace):
    sel = trace.get('selection') or {}
    return f"{sel.get('kind')}:{sel.get('type') or sel.get('cardKey') or (sel.get('field') or {}).get('cardKey')}"


@torch.no_grad()
def replay_episode(
    env, encoder, model, opp_model, cfg, curriculum, ep_spec, *,
    device='cpu', guarded=True, teacher=None, opponent_is_teacher=False,
):
    """Replay one episode deterministically, returning full outcome, Guard counts, and cancel/divergence trace."""
    lseat = ep_spec['learnerSeat']
    pair = [ep_spec['learnerDeck'], ep_spec['opponentDeck']] if lseat == 0 else [ep_spec['opponentDeck'], ep_spec['learnerDeck']]
    env_decks = [_resolve_deck(curriculum, d) for d in pair]
    pkt = env.reset(seed=ep_spec['seed'], decks=env_decks, first=ep_spec['first'])
    lsess = guarded_stage7.GuardedAuditSession(encoder, cfg) if guarded else PolicySession(encoder, cfg)
    osess = PolicySession(encoder, cfg) if not opponent_is_teacher else None

    cancel_events = []
    divergences = 0
    learner_steps = 0

    while pkt['decision'] is not None:
        seat = pkt['player']
        if seat != lseat:
            if opponent_is_teacher:
                if teacher is None:
                    raise ValueError('TeacherClient required when opponent_is_teacher=True')
                sel = teacher.decide(pkt)
                pkt = env.step(sel)
                lsess.result(pkt)
            else:
                forced = osess.forced_request(pkt)
                if forced is not None:
                    pkt = env.step(forced)
                    lsess.result(pkt)
                    osess.result(pkt)
                    continue
                e_obs, fb = osess.prepare(pkt)
                if fb['stop']:
                    pkt = env.truncate('policy_loop')
                    lsess.result(pkt)
                    osess.result(pkt)
                    break
                acts, _, vals, diags = policy_decisions(opp_model, [e_obs], device, deterministic=True, top_k=-1)
                ctrl, tok, sel, tr = osess.begin_step(pkt, acts[0], diags[0], vals[0], capture_trace=False)
                after = env.step(sel) if sel is not None else pkt
                pkt, _ = osess.finish_step(pkt, ctrl, tok, sel, after, tr)
                lsess.result(pkt)
            continue

        forced = lsess.forced_request(pkt)
        if forced is not None:
            pkt = env.step(forced)
            lsess.result(pkt)
            if osess is not None:
                osess.result(pkt)
            continue
        e_obs, fb = lsess.prepare(pkt)
        if fb['stop']:
            pkt = env.truncate('policy_loop')
            lsess.result(pkt)
            if osess is not None:
                osess.result(pkt)
            break

        teacher_rec = None
        if teacher is not None and pkt['decision']['kind'] == 'action':
            teacher_rec = teacher.decide(pkt).get('actionId')

        acts, _, vals, diags = policy_decisions(model, [e_obs], device, deterministic=True, top_k=3)
        chosen_action_id = (
            pkt['decision']['candidates'][acts[0]]['id']
            if pkt['decision']['kind'] == 'action' else None
        )
        ctrl, tok, sel, tr = lsess.begin_step(pkt, acts[0], diags[0], vals[0], capture_trace=True)
        after = env.step(sel) if sel is not None else pkt
        pkt, tr = lsess.finish_step(pkt, ctrl, tok, sel, after, tr)
        if osess is not None:
            osess.result(pkt)
        learner_steps += 1

        if teacher_rec is not None and chosen_action_id != teacher_rec:
            divergences += 1
        if (tr.get('outcome') == 'cancelled' or tr.get('cancelGuardIds')
                or tr.get('selection', {}).get('kind') == 'cancel'
                or tr.get('repetition', {}).get('cancelStreak', 0) > 0):
            cancel_events.append({
                'engineStep': tr.get('engineStep'),
                'turn': tr.get('turn'),
                'selection': _describe_selection(tr),
                'outcome': tr.get('outcome'),
                'cancelStreak': tr.get('repetition', {}).get('cancelStreak', 0),
                'cancelGuardIds': tr.get('cancelGuardIds'),
                'teacherActionId': teacher_rec,
                'top3': [
                    {
                        'selection': f"{x['selection'].get('kind')}:{x['selection'].get('type') or x['selection'].get('cardKey') or (x['selection'].get('field') or {}).get('cardKey')}",
                        'prob': round(float(x['probability']), 4),
                    }
                    for x in tr.get('topCandidates', [])
                ],
            })

    summary = lsess.summary()
    return {
        'seed': ep_spec['seed'],
        'learnerDeck': ep_spec['learnerDeck'],
        'opponentDeck': ep_spec['opponentDeck'],
        'learnerSeat': lseat,
        'first': ep_spec['first'],
        'guarded': guarded,
        'won': pkt['info']['winner'] == lseat,
        'winner': pkt['info']['winner'],
        'reason': pkt['info']['reason'],
        'policyLoop': pkt['info']['reason'] == 'policy_loop',
        'learnerSteps': learner_steps,
        'cancellations': summary['cancellations'],
        'repeatCancellations': summary['repeatCancellations'],
        'cancelGuard': summary.get('cancelGuard', {}),
        'teacherDivergences': divergences if teacher is not None else None,
        'cancelEvents': cancel_events[:24],
    }


@torch.no_grad()
def collect_failure_state_corrections(
    env, encoder, model, opp_model, cfg, curriculum, ep_specs, *,
    teacher, device='cpu', repeat_cancel_weight=2, opp_models_by_label=None, on_progress=None,
):
    """On-policy DAgger failure-state Teacher correction!

    Replays each real failing / repeat-cancel episode using `model` (with CancelGuard) against the
    exact matching opponent model so we visit the real failure states, and labels EVERY learner root
    decision AND complete multi-step/amount choice sequence (including 2-card Jewel Search, Ultra Ball,
    Poffin, Crispin, Retreat payment, Make It Rain, etc.) via a shadow ChoiceController!
    """
    if teacher is None:
        raise ValueError('TeacherClient is required for failure-state correction')
    new_key_set = set(cfg['stage7']['new_keys'])
    episodes = []
    opp_map = dict(opp_models_by_label or {})
    if opp_model is not None:
        opp_map.setdefault('u1300', opp_model)

    for idx, ep_spec in enumerate(ep_specs):
        lseat = ep_spec['learnerSeat']
        pair = [ep_spec['learnerDeck'], ep_spec['opponentDeck']] if lseat == 0 else [ep_spec['opponentDeck'], ep_spec['learnerDeck']]
        env_decks = [_resolve_deck(curriculum, d) for d in pair]
        pkt = env.reset(seed=ep_spec['seed'], decks=env_decks, first=ep_spec['first'])
        lsess = guarded_stage7.GuardedAuditSession(encoder, cfg)
        opp_label = ep_spec.get('opponent', 'u1300')
        opp_is_teacher = opp_label == 'teacher'
        ep_opp_model = None if opp_is_teacher else opp_map.get(opp_label)
        if not opp_is_teacher and ep_opp_model is None:
            raise ValueError(
                f'Failure report opponent {opp_label!r} has no matching opponent checkpoint; '
                f'pass matching opponent checkpoint or use a vs-u1300 report'
            )
        osess = PolicySession(encoder, cfg) if not opp_is_teacher else None

        records = []
        root_labeled = 0
        choice_labeled = 0
        repeat_cancel_labeled = 0
        seen_choice_ids = set()

        while pkt['decision'] is not None:
            seat = pkt['player']
            if seat != lseat:
                if opp_is_teacher:
                    sel = teacher.decide(pkt)
                    pkt = env.step(sel)
                    lsess.result(pkt)
                else:
                    forced = osess.forced_request(pkt)
                    if forced is not None:
                        pkt = env.step(forced)
                        lsess.result(pkt)
                        osess.result(pkt)
                        continue
                    e_obs, fb = osess.prepare(pkt)
                    if fb['stop']:
                        pkt = env.truncate('policy_loop')
                        lsess.result(pkt)
                        osess.result(pkt)
                        break
                    acts, _, vals, diags = policy_decisions(ep_opp_model, [e_obs], device, deterministic=True, top_k=-1)
                    ctrl, tok, sel, tr = osess.begin_step(pkt, acts[0], diags[0], vals[0], capture_trace=False)
                    after = env.step(sel) if sel is not None else pkt
                    pkt, _ = osess.finish_step(pkt, ctrl, tok, sel, after, tr)
                    lsess.result(pkt)
                continue

            forced = lsess.forced_request(pkt)
            if forced is not None:
                pkt = env.step(forced)
                lsess.result(pkt)
                if osess is not None:
                    osess.result(pkt)
                continue
            e_obs, fb = lsess.prepare(pkt)
            if fb['stop']:
                pkt = env.truncate('policy_loop')
                lsess.result(pkt)
                if osess is not None:
                    osess.result(pkt)
                break

            d = pkt['decision']
            tx = d['id'] if d['kind'] == 'action' else pkt['info'].get('engineActionId', d['id'])
            # Query upgraded Teacher on this exact real visited state!
            if d['kind'] == 'action':
                expected = teacher.decide(pkt)
                t_idx = next((i for i, c in enumerate(d['candidates']) if c['id'] == expected.get('actionId')), None)
                if t_idx is not None and bool(e_obs.mask[t_idx]):
                    # Weight repeat-cancel / cancel-guard root states extra so policy learns the clean root escape!
                    reps = repeat_cancel_weight if (fb.get('cancelStreak', 0) > 0 or fb.get('cancelGuard')) else 1
                    for r_i in range(reps):
                        records.append(BCSample(e_obs, t_idx, 0.0, True, f'fail:{tx}:{r_i}'))
                    root_labeled += 1
                    if reps > 1:
                        repeat_cancel_labeled += 1
            elif (d['kind'] == 'choice' and d['id'] not in seen_choice_ids
                  and lsess.controller is not None
                  and len(lsess.controller.selected) == 0 and lsess.controller.amount is None):
                # Label the COMPLETE multi-step / amount choice sequence via a shadow ChoiceController
                # (captures 2-card Jewel Search, Ultra Ball, Poffin, Crispin, Retreat payment, etc.)
                # without mutating the live model trajectory!
                seen_choice_ids.add(d['id'])
                try:
                    expected = teacher.decide(pkt)
                    op = expected.get('operation', 'select')
                    if op in ('cancel', 'back'):
                        shadow = ChoiceController(
                            pkt, plan_resources=not encoder.legacy, allow_concede=lsess.allow_concede,
                        )
                        s_enc = encoder.encode(pkt, shadow, lsess.history)
                        tokens, mask = shadow.menu()
                        t_idx = next((i for i, t in enumerate(tokens) if t.kind == op), None)
                        if t_idx is not None and bool(mask[t_idx]):
                            records.append(BCSample(s_enc, t_idx, 0.0, False, f'fail:{tx}'))
                            choice_labeled += 1
                    elif op == 'select':
                        remaining = list(expected.get('ids', []))
                        shadow = ChoiceController(
                            pkt, plan_resources=not encoder.legacy, allow_concede=lsess.allow_concede,
                        )
                        shadow_samples = []
                        valid_seq = True
                        while True:
                            s_enc = encoder.encode(pkt, shadow, lsess.history)
                            tokens, mask = shadow.menu()
                            if tokens[0].kind == 'amount':
                                t_idx = len(remaining)
                                if t_idx >= len(tokens):
                                    valid_seq = False
                                    break
                            elif remaining:
                                opt_id = remaining.pop(0)
                                t_idx = next(
                                    (i for i, o in enumerate(d['choice']['options']) if o['id'] == opt_id),
                                    None,
                                )
                                if t_idx is None:
                                    valid_seq = False
                                    break
                            else:
                                t_idx = next((i for i, t in enumerate(tokens) if t.kind == 'finish'), None)
                                if t_idx is None:
                                    valid_seq = False
                                    break
                            if not bool(mask[t_idx]):
                                valid_seq = False
                                break
                            shadow_samples.append(BCSample(s_enc, t_idx, 0.0, False, f'fail:{tx}'))
                            sel_out = shadow.advance(t_idx)
                            if sel_out is not None:
                                if set(sel_out.get('ids', [])) != set(expected.get('ids', [])):
                                    valid_seq = False
                                break
                        if valid_seq and shadow_samples:
                            records.extend(shadow_samples)
                            choice_labeled += len(shadow_samples)
                except Exception:
                    pass

            # Advance the environment along the MODEL'S real on-policy trajectory (true DAgger!).
            acts, _, vals, diags = policy_decisions(model, [e_obs], device, deterministic=True, top_k=-1)
            ctrl, tok, sel, tr = lsess.begin_step(pkt, acts[0], diags[0], vals[0], capture_trace=False)
            after = env.step(sel) if sel is not None else pkt
            pkt, _ = lsess.finish_step(pkt, ctrl, tok, sel, after, tr)
            if osess is not None:
                osess.result(pkt)

        reward = pkt['rewards'][lseat] if pkt['terminated'] else 0.0
        finished = _finish_seat_samples(records, reward, gamma=cfg['gamma'], terminated=pkt['terminated'])
        ep_new_cards = set()
        for deck_id in pair:
            if deck_id in curriculum.custom:
                ep_new_cards.update(k for k in curriculum.custom[deck_id]['list'] if k in new_key_set)
        episodes.append({
            'index': -(idx + 1),
            'seed': ep_spec['seed'],
            'decks': pair,
            'bucket': 'failure_correction',
            'first': ep_spec['first'],
            'terminated': pkt['terminated'],
            'truncated': pkt['truncated'],
            'winner': pkt['info']['winner'],
            'origWinner': ep_spec.get('origWinner'),
            'outcomeMatched': ep_spec.get('origWinner') is None or pkt['info']['winner'] == ep_spec.get('origWinner'),
            'reason': pkt['info']['reason'],
            'engineSteps': pkt['steps'],
            'sampleCount': len(finished),
            'rootLabeled': root_labeled,
            'choiceLabeled': choice_labeled,
            'repeatCancelLabeled': repeat_cancel_labeled,
            'newCards': sorted(ep_new_cards),
            'samples': finished,
        })
        if on_progress is not None:
            on_progress(idx + 1, len(ep_specs))

    return episodes


def main(argv=None):
    ap = argparse.ArgumentParser(description='Replay failure/repeat-cancel episodes with Guard ON vs OFF & Teacher diagnostics')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--reports', type=Path, nargs='+', required=True, help='evaluation JSON report(s) to mine failures from')
    ap.add_argument('--config', type=Path, default=Path('training/configs/stage7-phase2.json'))
    ap.add_argument('--opponent-checkpoint', type=Path, default=DEFAULT_U1300_REF)
    ap.add_argument('--mode', choices=['repeat_cancel', 'losses', 'all'], default='repeat_cancel')
    ap.add_argument('--decks', nargs='+', help='optional deck filter')
    ap.add_argument('--max-games', type=int, default=12)
    ap.add_argument('--compare-guard', action='store_true', help='replay each episode with Guard ON and Guard OFF')
    ap.add_argument('--with-teacher', action='store_true', help='record Teacher divergence at every learner root step')
    ap.add_argument('--output', type=Path, help='optional JSON file to save full replay diagnostics')
    ap.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'], default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)

    ep_specs = select_failure_episodes(args.reports, mode=args.mode, decks=args.decks, max_games=args.max_games)
    if not ep_specs:
        print(json.dumps({'mode': 'replay_failures', 'selected': 0, 'results': []}))
        return 0

    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        cat = env.catalog()
        enc = Encoder(cat)
        stage7.bind_plan(cfg, cat)
        cur = stage7.Curriculum(cfg, cat)
        ck = load_checkpoint(args.checkpoint, enc, evaluation_only=True)
        model = build_policy_network(enc, ck['config']).to(device).eval()
        model.load_state_dict(ck['model'], strict=True)
        opp_ck = load_checkpoint(args.opponent_checkpoint, enc, evaluation_only=True)
        opp_model = build_policy_network(enc, opp_ck['config']).to(device).eval()
        opp_model.load_state_dict(opp_ck['model'], strict=True)

        teacher_ctx = TeacherClient(workers=1) if (args.with_teacher or any(e['opponent'] == 'teacher' for e in ep_specs)) else None
        try:
            teacher = teacher_ctx.__enter__() if teacher_ctx is not None else None
            results = []
            agg = {
                'guardOn': Counter(),
                'guardOff': Counter(),
            }
            for spec in ep_specs:
                opp_is_t = spec['opponent'] == 'teacher'
                on_res = replay_episode(
                    env, enc, model, opp_model, cfg, cur, spec,
                    device=device, guarded=True, teacher=teacher if (args.with_teacher or opp_is_t) else None,
                    opponent_is_teacher=opp_is_t,
                )
                agg['guardOn']['games'] += 1
                agg['guardOn']['wins'] += int(on_res['won'])
                agg['guardOn']['policyLoops'] += int(on_res['policyLoop'])
                agg['guardOn']['repeatCancellations'] += int(on_res['repeatCancellations'])
                agg['guardOn']['guardDecisions'] += int(on_res['cancelGuard'].get('decisions', 0))
                entry = {'spec': spec, 'guardOn': on_res}
                if args.compare_guard:
                    off_res = replay_episode(
                        env, enc, model, opp_model, cfg, cur, spec,
                        device=device, guarded=False, teacher=teacher if (args.with_teacher or opp_is_t) else None,
                        opponent_is_teacher=opp_is_t,
                    )
                    agg['guardOff']['games'] += 1
                    agg['guardOff']['wins'] += int(off_res['won'])
                    agg['guardOff']['policyLoops'] += int(off_res['policyLoop'])
                    agg['guardOff']['repeatCancellations'] += int(off_res['repeatCancellations'])
                    entry['guardOff'] = off_res
                results.append(entry)
        finally:
            if teacher_ctx is not None:
                teacher_ctx.__exit__(None, None, None)

    payload = {
        'mode': 'replay_failures',
        'checkpoint': str(args.checkpoint),
        'selected': len(ep_specs),
        'compareGuard': bool(args.compare_guard),
        'summary': {k: dict(v) for k, v in agg.items() if v},
        'results': results,
    }
    if args.output:
        atomic_json(args.output, payload)
    print(json.dumps({
        'mode': 'replay_failures',
        'selected': len(ep_specs),
        'summary': payload['summary'],
        'output': str(args.output) if args.output else None,
    }, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
