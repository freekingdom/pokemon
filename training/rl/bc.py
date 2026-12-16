"""Behavior cloning from the rule fallback policy into the PPO PolicyNetwork."""
from dataclasses import dataclass
import hashlib
import math
import time
import numpy as np
import torch
from .encoding import DECK_IDS
from .network import collate
from .self_play import mirror_block_slot, parse_decks, resolve_mirror_ratio
from .session import PolicySession


@dataclass
class BCSample:
    encoded: object
    action: int
    value_target: float
    is_root: bool
    transaction_id: str
    has_value: bool = True


def bc_episode_seed(seed, index):
    """Deterministic 31-bit seed disjoint from eval seeds (>= 2^31) and default PPO seeds."""
    digest = hashlib.sha256(f'bc:{seed}:{index}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big') & 0x7fffffff


def bc_lineup(index, seed, *, include_mirrors=False, mirror_ratio=None, decks=None):
    """Balanced multi-deck lineup with configurable mirror ratio; both seats use the demo policy."""
    deck_ids = parse_decks(decks) if decks is not None else DECK_IDS
    ratio = resolve_mirror_ratio(include_mirrors, mirror_ratio)
    n = len(deck_ids)
    cross_pairs = [(deck_ids[i], deck_ids[j]) for i in range(n) for j in range(n) if i != j]
    if ratio <= 0.0:
        pair_idx = index % len(cross_pairs)
        first = (index // len(cross_pairs)) % 2
        d0, d1 = cross_pairs[pair_idx]
        return {'seed': bc_episode_seed(seed, index), 'decks': [d0, d1], 'first': first, 'isMirror': False}
    unit = 2 * n
    block = index // unit
    rem = index % unit
    d_idx = rem % n
    first = (rem // n) % 2
    is_mirror, sub_block = mirror_block_slot(block, ratio)
    if is_mirror:
        d0 = d1 = deck_ids[d_idx]
    else:
        d0, d1 = cross_pairs[(sub_block * n + d_idx) % len(cross_pairs)]
    return {
        'seed': bc_episode_seed(seed, index),
        'decks': [d0, d1],
        'first': first,
        'isMirror': is_mirror,
    }


def _finish_seat_samples(records, reward, gamma=1.0, *, terminated=True):
    """Assign discounted terminal returns per resolved transaction for critic calibration.

    Truncated games have unknown outcomes; keep their action demos but mask value loss.
    """
    if not records:
        return []
    if not terminated:
        for row in records:
            row.value_target = 0.0
            row.has_value = False
        return records
    # Walk backwards by unique transaction_id so multi-step choices share one discount step.
    running = float(reward)
    prev_tx = None
    for row in reversed(records):
        if prev_tx is not None and row.transaction_id != prev_tx:
            running *= gamma
        row.value_target = running
        row.has_value = True
        prev_tx = row.transaction_id
    return records


def collect_demos(
    env, encoder, config, games, *, seed=10042, num_envs=1, source='fallback', teacher=None,
    include_mirrors=False, mirror_ratio=None, decks=None,
):
    """Collect exact rule-teacher or fallback demonstrations mapped through PolicySession/ChoiceController."""
    if games < 1:
        raise ValueError('games must be at least 1')
    if source not in ('fallback', 'teacher'):
        raise ValueError(f'Unknown BC source policy: {source}')
    if source == 'teacher' and teacher is None:
        raise ValueError('teacher client is required when source="teacher"')
    deck_ids = parse_decks(decks if decks is not None else config.get('decks'))
    resolved_mirror_ratio = resolve_mirror_ratio(include_mirrors, mirror_ratio)
    num_slots = max(1, min(num_envs, games))
    next_index = 0

    def open_slot(env_id):
        nonlocal next_index
        spec = bc_lineup(next_index, seed, mirror_ratio=resolved_mirror_ratio, decks=deck_ids)
        ep_index = next_index
        next_index += 1
        packet = env.reset(seed=spec['seed'], decks=spec['decks'], first=spec['first'], env_id=env_id)
        return {
            'index': ep_index,
            'spec': spec,
            'packet': packet,
            'sessions': [PolicySession(encoder, config), PolicySession(encoder, config)],
            'records': [[], []],
        }

    slots = {i: open_slot(i) for i in range(num_slots)}
    episodes = []

    while slots:
        # 1) Dispatch forced requests (unique mandatory choices & merged zero-cost retreats)
        forced_steps = []
        policy_reqs = []
        for env_id, slot in list(slots.items()):
            p = slot['packet']
            seat = p['player']
            session = slot['sessions'][seat]
            forced = session.forced_request(p)
            if forced is not None:
                forced_steps.append((env_id, forced))
            else:
                policy_reqs.append((env_id, p))

        if forced_steps:
            if hasattr(env, 'step_many') and len(forced_steps) > 1:
                packets = env.step_many(forced_steps)
            else:
                packets = {eid: env.step(sel, env_id=eid) for eid, sel in forced_steps}
            for eid, _ in forced_steps:
                slot = slots[eid]
                slot['packet'] = packets[eid]
                for obs in slot['sessions']:
                    obs.result(slot['packet'])

        # 2) Query demonstration policy decisions in parallel for all non-forced slots
        if policy_reqs:
            if source == 'teacher':
                if hasattr(teacher, 'decide_many') and len(policy_reqs) > 1:
                    expected_map = teacher.decide_many(policy_reqs)
                else:
                    expected_map = {eid: teacher.decide(pkt) for eid, pkt in policy_reqs}
            else:
                baseline_reqs = [(eid, 'fallback') for eid, _ in policy_reqs]
                if hasattr(env, 'baseline_many') and len(baseline_reqs) > 1:
                    expected_map = env.baseline_many(baseline_reqs)
                else:
                    expected_map = {eid: env.baseline(kind, env_id=eid) for eid, kind in baseline_reqs}

            staged = []
            step_reqs = []
            for eid, _ in policy_reqs:
                slot = slots[eid]
                p = slot['packet']
                seat = p['player']
                session = slot['sessions'][seat]
                expected = expected_map[eid]
                d = p['decision']
                tx = d['id'] if d['kind'] == 'action' else p['info'].get('engineActionId', d['id'])

                if d['kind'] == 'action':
                    encoded, feedback = session.prepare(p)
                    if feedback['stop']:
                        slot['packet'] = env.truncate('policy_loop', env_id=eid)
                        for obs in slot['sessions']:
                            obs.result(slot['packet'])
                        continue
                    index = next(i for i, c in enumerate(d['candidates']) if c['id'] == expected['actionId'])
                    _, mask = session.controller.menu()
                    if not mask[index]:
                        raise ValueError(f'Fallback action {expected["actionId"]} was masked by ChoiceController')
                    slot['records'][seat].append(BCSample(encoded, index, 0.0, True, tx))
                    controller, token, selection, trace = session.begin_step(p, index, {}, 0.0, capture_trace=False)
                    staged.append((eid, seat, p, controller, token, selection, trace, expected))
                    if selection is not None:
                        step_reqs.append((eid, selection))
                else:
                    # Unroll all local subset/amount sub-steps until a single engine submission is produced.
                    remaining = list(expected.get('ids', []))
                    while True:
                        encoded, feedback = session.prepare(p)
                        if feedback['stop']:
                            slot['packet'] = env.truncate('policy_loop', env_id=eid)
                            for obs in slot['sessions']:
                                obs.result(slot['packet'])
                            break
                        tokens, mask = session.controller.menu()
                        if tokens[0].kind == 'amount':
                            index = len(remaining)
                        elif remaining:
                            option_id = remaining.pop(0)
                            index = next(i for i, o in enumerate(d['choice']['options']) if o['id'] == option_id)
                        else:
                            index = next(i for i, t in enumerate(tokens) if t.kind == 'finish')
                        if not mask[index]:
                            raise ValueError(f'Fallback choice token {tokens[index]} was masked')
                        slot['records'][seat].append(BCSample(encoded, index, 0.0, False, tx))
                        controller, token, selection, trace = session.begin_step(p, index, {}, 0.0, capture_trace=False)
                        if selection is None:
                            p, _ = session.finish_step(p, controller, token, None, p, trace)
                            continue
                        if set(selection.get('ids', [])) != set(expected.get('ids', [])):
                            raise ValueError('BC adapter submission diverged from fallback choice')
                        staged.append((eid, seat, p, controller, token, selection, trace, expected))
                        step_reqs.append((eid, selection))
                        break

            if step_reqs:
                if hasattr(env, 'step_many') and len(step_reqs) > 1:
                    packets = env.step_many(step_reqs)
                else:
                    packets = {eid: env.step(sel, env_id=eid) for eid, sel in step_reqs}
            else:
                packets = {}

            for eid, seat, p, controller, token, selection, trace, _ in staged:
                slot = slots[eid]
                after = packets[eid] if selection is not None else p
                slot['packet'], _ = slot['sessions'][seat].finish_step(p, controller, token, selection, after, trace)
                slot['sessions'][1 - seat].result(slot['packet'])

        # 3) Harvest finished episodes and refill slots
        for eid, slot in list(slots.items()):
            p = slot['packet']
            if p['decision'] is not None:
                continue
            interrupted_tx = p['info'].get('engineActionId') if p['info'].get('interruptedAction') else None
            ep_samples = []
            for seat in (0, 1):
                rows = slot['records'][seat]
                if interrupted_tx is not None:
                    rows = [r for r in rows if r.transaction_id != interrupted_tx]
                reward = p['rewards'][seat] if p['terminated'] else 0.0
                ep_samples.extend(_finish_seat_samples(rows, reward, gamma=config['gamma'], terminated=p['terminated']))
            episodes.append({
                'index': slot['index'],
                'seed': slot['spec']['seed'],
                'decks': slot['spec']['decks'],
                'first': slot['spec']['first'],
                'terminated': p['terminated'],
                'truncated': p['truncated'],
                'winner': p['info']['winner'],
                'reason': p['info']['reason'],
                'engineSteps': p['steps'],
                'sampleCount': len(ep_samples),
                'samples': ep_samples,
            })
            if next_index < games:
                slots[eid] = open_slot(eid)
            else:
                del slots[eid]

    episodes.sort(key=lambda e: e['index'])
    return episodes


def collect_fallback_demos(env, encoder, config, games, *, seed=10042, num_envs=1):
    """Backward-compatible wrapper collecting demonstrations from the built-in fallback baseline."""
    return collect_demos(env, encoder, config, games, seed=seed, num_envs=num_envs, source='fallback')


def split_episodes(episodes, val_fraction=0.1):
    """Stratified episode-level train/val split balanced across lineup configs."""
    if len(episodes) < 2 or val_fraction <= 0:
        return [s for ep in episodes for s in ep['samples']], []
    buckets = {}
    for ep in episodes:
        key = (tuple(ep['decks']), ep['first']) if 'decks' in ep and 'first' in ep else ep['index'] % 4
        buckets.setdefault(key, []).append(ep)
    total_val = min(len(episodes) - 1, max(1, int(round(len(episodes) * val_fraction))))
    keys = sorted(buckets)
    quotas = {k: len(buckets[k]) * total_val / len(episodes) for k in keys}
    counts = {k: min(len(buckets[k]) - (1 if len(buckets[k]) > 1 else 0), int(quotas[k])) for k in keys}
    remaining = total_val - sum(counts.values())
    for k in sorted(keys, key=lambda key: (quotas[key] - counts[key], len(buckets[key])), reverse=True):
        if remaining <= 0:
            break
        if counts[k] < len(buckets[k]):
            counts[k] += 1
            remaining -= 1
    val_indices = set()
    for k in keys:
        group = buckets[k]
        take = counts[k]
        if take <= 0:
            continue
        step = len(group) / take
        for j in range(take):
            val_indices.add(group[int(j * step)]['index'])
    train_samples = [s for ep in episodes if ep['index'] not in val_indices for s in ep['samples']]
    val_samples = [s for ep in episodes if ep['index'] in val_indices for s in ep['samples']]
    return train_samples, val_samples


@torch.no_grad()
def evaluate_bc_dataset(model, samples, batch_size=128, device='cpu', value_coef=0.5):
    if not samples:
        return {}
    was_training = model.training
    model.eval()
    total = root_total = choice_total = val_count = 0
    correct = root_correct = choice_correct = 0
    ce_sum = val_sum = ent_sum = 0.0
    try:
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            batch = collate([s.encoded for s in chunk], device)
            dist, value = model(batch)
            target = torch.tensor([s.action for s in chunk], dtype=torch.long, device=device)
            vtarget = torch.tensor([s.value_target for s in chunk], dtype=torch.float32, device=device)
            vmask = torch.tensor([s.has_value for s in chunk], dtype=torch.bool, device=device)
            ce = -dist.log_prob(target)
            ent = dist.entropy()
            preds = dist.probs.argmax(-1)
            hit = (preds == target).cpu().tolist()
            n = len(chunk)
            total += n
            ce_sum += float(ce.sum())
            ent_sum += float(ent.sum())
            if bool(vmask.any()):
                vloss = 0.5 * (value[vmask] - vtarget[vmask]).square()
                val_sum += float(vloss.sum())
                val_count += int(vmask.sum())
            for s, ok in zip(chunk, hit):
                correct += int(ok)
                if s.is_root:
                    root_total += 1
                    root_correct += int(ok)
                else:
                    choice_total += 1
                    choice_correct += int(ok)
    finally:
        model.train(was_training)
    ce_mean = ce_sum / total
    val_mean = val_sum / val_count if val_count else None
    return {
        'samples': total,
        'value_samples': val_count,
        'loss': ce_mean + (value_coef * val_mean if val_mean is not None else 0.0),
        'ce_loss': ce_mean,
        'value_loss': val_mean,
        'entropy': ent_sum / total,
        'accuracy': correct / total,
        'root_accuracy': root_correct / root_total if root_total else None,
        'choice_accuracy': choice_correct / choice_total if choice_total else None,
    }


def train_bc(model, train_samples, val_samples=None, *, epochs=12, batch_size=128,
             learning_rate=1e-3, value_coef=0.5, weight_decay=1e-4,
             entropy_coef=0.0, max_grad_norm=1.0, device='cpu', on_epoch=None):
    """Supervised cross-entropy (+ critic MSE) training over collected fallback demonstrations."""
    if not train_samples:
        raise ValueError('No training samples for behavior cloning')
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    best_state = None
    best_metric = float('inf')
    start_time = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_samples)).tolist()
        total = root_total = choice_total = val_count = 0
        correct = root_correct = choice_correct = 0
        ce_sum = val_sum = ent_sum = grad_sum = 0.0
        batches = 0
        for offset in range(0, len(order), batch_size):
            chunk = [train_samples[i] for i in order[offset:offset + batch_size]]
            batch = collate([s.encoded for s in chunk], device)
            dist, value = model(batch)
            target = torch.tensor([s.action for s in chunk], dtype=torch.long, device=device)
            vtarget = torch.tensor([s.value_target for s in chunk], dtype=torch.float32, device=device)
            vmask = torch.tensor([s.has_value for s in chunk], dtype=torch.bool, device=device)
            ce = -dist.log_prob(target).mean()
            ent = dist.entropy().mean()
            if bool(vmask.any()):
                vloss = 0.5 * (value[vmask] - vtarget[vmask]).square().mean()
                vn = int(vmask.sum())
                val_sum += float(vloss.detach()) * vn
                val_count += vn
            else:
                vloss = value.new_tensor(0.0)
            loss = ce + value_coef * vloss - entropy_coef * ent
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite BC loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
            optimizer.step()

            n = len(chunk)
            batches += 1
            total += n
            ce_sum += float(ce.detach()) * n
            ent_sum += float(ent.detach()) * n
            grad_sum += float(gnorm)
            preds = dist.probs.detach().argmax(-1).cpu().tolist()
            for s, pred in zip(chunk, preds):
                ok = int(pred == s.action)
                correct += ok
                if s.is_root:
                    root_total += 1
                    root_correct += ok
                else:
                    choice_total += 1
                    choice_correct += ok

        train_metrics = {
            'samples': total,
            'value_samples': val_count,
            'ce_loss': ce_sum / total,
            'value_loss': val_sum / val_count if val_count else None,
            'entropy': ent_sum / total,
            'grad_norm': grad_sum / batches,
            'accuracy': correct / total,
            'root_accuracy': root_correct / root_total if root_total else None,
            'choice_accuracy': choice_correct / choice_total if choice_total else None,
        }
        val_metrics = evaluate_bc_dataset(model, val_samples, batch_size=batch_size,
                                          device=device, value_coef=value_coef) if val_samples else {}
        score = val_metrics['ce_loss'] if val_metrics else train_metrics['ce_loss']
        if not math.isfinite(score):
            raise FloatingPointError('Non-finite BC validation score')
        is_best = score < best_metric
        if is_best:
            best_metric = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = {
            'epoch': epoch,
            'elapsedSeconds': time.monotonic() - start_time,
            'train': train_metrics,
            'val': val_metrics,
            'isBest': is_best,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row, optimizer)

    return optimizer, history, best_state
