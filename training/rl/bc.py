"""Behavior cloning from the rule fallback policy into the PPO PolicyNetwork."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
import zipfile
import numpy as np
import torch
from .checkpoint import atomic_json
from .deck_variants import resolve_match_decks
from .encoding import DECK_IDS, Encoded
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
    include_mirrors=False, mirror_ratio=None, decks=None, variant_ratio=0.0, variant_edits=6,
    on_progress=None, progress_every=0,
):
    """Collect exact rule-teacher or fallback demonstrations mapped through PolicySession/ChoiceController."""
    if games < 1:
        raise ValueError('games must be at least 1')
    if source not in ('fallback', 'teacher'):
        raise ValueError(f'Unknown BC source policy: {source}')
    if source == 'teacher' and teacher is None:
        raise ValueError('teacher client is required when source="teacher"')
    if not 0.0 <= float(variant_ratio) <= 1.0:
        raise ValueError(f'variant_ratio must be in [0, 1]; got {variant_ratio}')
    deck_ids = parse_decks(decks if decks is not None else config.get('decks'))
    resolved_mirror_ratio = resolve_mirror_ratio(include_mirrors, mirror_ratio)
    num_slots = max(1, min(num_envs, games))
    next_index = 0

    def open_slot(env_id):
        nonlocal next_index
        spec = bc_lineup(next_index, seed, mirror_ratio=resolved_mirror_ratio, decks=deck_ids)
        ep_index = next_index
        next_index += 1
        env_decks, var_meta = resolve_match_decks(
            spec['decks'], encoder.catalog,
            seed=seed, episode_index=ep_index,
            variant_ratio=float(variant_ratio), max_edits=int(variant_edits),
        )
        packet = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        return {
            'index': ep_index,
            'spec': spec,
            'variantMeta': var_meta,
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
                'variantsUsed': slot['variantMeta']['variantsUsed'],
                'deckFingerprints': slot['variantMeta']['fingerprints'],
                'first': slot['spec']['first'],
                'terminated': p['terminated'],
                'truncated': p['truncated'],
                'winner': p['info']['winner'],
                'reason': p['info']['reason'],
                'engineSteps': p['steps'],
                'sampleCount': len(ep_samples),
                'samples': ep_samples,
            })
            if on_progress and progress_every > 0 and (len(episodes) % progress_every == 0 or len(episodes) == games):
                on_progress(len(episodes), games)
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
             learning_rate=1e-3, lr_end=None, value_coef=0.5, weight_decay=1e-4,
             entropy_coef=0.0, max_grad_norm=1.0, device='cpu', on_epoch=None, shuffle_seed=None):
    """Supervised cross-entropy (+ critic MSE) training over collected fallback demonstrations."""
    if not train_samples:
        raise ValueError('No training samples for behavior cloning')
    if lr_end is not None and not (0 < lr_end <= learning_rate):
        raise ValueError(f'lr_end must satisfy 0 < lr_end <= learning_rate; got lr_end={lr_end}, lr={learning_rate}')
    final_lr = learning_rate if lr_end is None else float(lr_end)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    batches_per_epoch = max(1, (len(train_samples) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * batches_per_epoch)
    step_index = 0
    shuffle_gen = None
    if shuffle_seed is not None:
        shuffle_gen = torch.Generator()
        shuffle_gen.manual_seed(int(shuffle_seed))
    history = []
    best_state = None
    best_metric = float('inf')
    start_time = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_samples), generator=shuffle_gen).tolist() if shuffle_gen is not None else torch.randperm(len(train_samples)).tolist()
        total = root_total = choice_total = val_count = 0
        correct = root_correct = choice_correct = 0
        ce_sum = val_sum = ent_sum = grad_sum = 0.0
        batches = 0
        current_lr = learning_rate
        for offset in range(0, len(order), batch_size):
            if final_lr < learning_rate:
                progress = step_index / max(1, total_steps - 1)
                current_lr = final_lr + 0.5 * (learning_rate - final_lr) * (1.0 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group['lr'] = current_lr
            step_index += 1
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
            'lr': current_lr,
            'elapsedSeconds': time.monotonic() - start_time,
            'train': train_metrics,
            'val': val_metrics,
            'isBest': is_best,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row, optimizer)

    return optimizer, history, best_state


DATASET_FORMAT_VERSION = 1


def _pack_sparse_float32(arr):
    """Losslessly pack a sparse float32 array as COO (flat_idx, val) for compact fast storage."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    nz = np.flatnonzero(flat)
    idx_dtype = np.uint32 if flat.size < 2**32 else np.uint64
    return {
        'shape': tuple(int(d) for d in arr.shape),
        'idx': nz.astype(idx_dtype, copy=False),
        'val': flat[nz].astype(np.float32, copy=False),
    }


def _unpack_sparse_float32(blob):
    shape = tuple(int(d) for d in blob['shape'])
    total = 1
    for d in shape:
        total *= d
    out = np.zeros(total, dtype=np.float32)
    if len(blob['idx']):
        out[blob['idx']] = blob['val']
    return out.reshape(shape)


def _pack_samples(samples):
    n = len(samples)
    if n == 0:
        return {'count': 0}
    e0 = samples[0].encoded
    cand_offsets = np.zeros(n + 1, dtype=np.int64)
    for i, s in enumerate(samples):
        cand_offsets[i + 1] = cand_offsets[i] + len(s.encoded.mask)
    total_cands = int(cand_offsets[-1])
    cand_dim = int(e0.candidates.shape[-1])
    cand_cards = np.zeros((total_cands, 3), dtype=np.int32)
    cand_feats = np.zeros((total_cands, cand_dim), dtype=np.float32)
    cand_masks = np.zeros(total_cands, dtype=np.bool_)
    cand_modes = np.zeros(total_cands, dtype=np.int16)
    for i, s in enumerate(samples):
        a, b = int(cand_offsets[i]), int(cand_offsets[i + 1])
        if b > a:
            cand_cards[a:b] = s.encoded.candidate_cards
            cand_feats[a:b] = s.encoded.candidates
            cand_masks[a:b] = s.encoded.mask
            cand_modes[a:b] = s.encoded.candidate_modes

    # Pack sparse board_energy & bags per-sample without allocating dense (N, 18, V) peak RAM
    be_shape = (n,) + tuple(int(d) for d in e0.board_energy.shape)
    be_stride = int(e0.board_energy.size)
    be_idx_parts, be_val_parts = [], []
    bag_shape = (n,) + tuple(int(d) for d in e0.bags.shape)
    bag_stride = int(e0.bags.size)
    bag_idx_parts, bag_val_parts = [], []
    for i, s in enumerate(samples):
        be_flat = s.encoded.board_energy.reshape(-1)
        nz = np.flatnonzero(be_flat)
        if nz.size:
            be_idx_parts.append(nz.astype(np.uint64) + np.uint64(i * be_stride))
            be_val_parts.append(be_flat[nz].astype(np.float32, copy=False))
        bg_flat = s.encoded.bags.reshape(-1)
        nz2 = np.flatnonzero(bg_flat)
        if nz2.size:
            bag_idx_parts.append(nz2.astype(np.uint64) + np.uint64(i * bag_stride))
            bag_val_parts.append(bg_flat[nz2].astype(np.float32, copy=False))
    be_idx = np.concatenate(be_idx_parts) if be_idx_parts else np.zeros(0, dtype=np.uint64)
    be_val = np.concatenate(be_val_parts) if be_val_parts else np.zeros(0, dtype=np.float32)
    if n * be_stride < 2**32:
        be_idx = be_idx.astype(np.uint32)
    bag_idx = np.concatenate(bag_idx_parts) if bag_idx_parts else np.zeros(0, dtype=np.uint64)
    bag_val = np.concatenate(bag_val_parts) if bag_val_parts else np.zeros(0, dtype=np.float32)
    if n * bag_stride < 2**32:
        bag_idx = bag_idx.astype(np.uint32)

    board_dense = np.stack([s.encoded.board for s in samples]).astype(np.float32, copy=False)
    return {
        'count': n,
        'board_cards': np.stack([s.encoded.board_cards for s in samples]).astype(np.int32),
        'board_tools': np.stack([s.encoded.board_tools for s in samples]).astype(np.int32),
        'board_energy': {'shape': be_shape, 'idx': be_idx, 'val': be_val},
        'board': _pack_sparse_float32(board_dense),
        'bags': {'shape': bag_shape, 'idx': bag_idx, 'val': bag_val},
        'global_features': np.stack([s.encoded.global_features for s in samples]).astype(np.float32),
        'context': np.asarray([s.encoded.context for s in samples], dtype=np.int32),
        'cand_offsets': cand_offsets,
        'candidate_cards': cand_cards,
        'candidates': _pack_sparse_float32(cand_feats),
        'mask': cand_masks,
        'candidate_modes': cand_modes,
        'recent_cards': np.stack([s.encoded.recent_cards for s in samples]).astype(np.int32),
        'recent_features': np.stack([s.encoded.recent_features for s in samples]).astype(np.float32),
        'pending_cards': np.stack([s.encoded.pending_cards for s in samples]).astype(np.int32),
        'pending_features': np.stack([s.encoded.pending_features for s in samples]).astype(np.float32),
        'action': np.asarray([s.action for s in samples], dtype=np.int32),
        'value_target': np.asarray([s.value_target for s in samples], dtype=np.float32),
        'is_root': np.asarray([s.is_root for s in samples], dtype=np.bool_),
        'has_value': np.asarray([s.has_value for s in samples], dtype=np.bool_),
        'transaction_id': [s.transaction_id for s in samples],
    }


def _unpack_samples(packed):
    n = int(packed.get('count', 0))
    if n == 0:
        return []
    board_cards = packed['board_cards'].astype(np.int64, copy=False)
    board_tools = packed['board_tools'].astype(np.int64, copy=False)
    board_energy = _unpack_sparse_float32(packed['board_energy'])
    board = _unpack_sparse_float32(packed['board'])
    bags = _unpack_sparse_float32(packed['bags'])
    global_features = packed['global_features'].astype(np.float32, copy=False)
    context = packed['context']
    cand_offsets = packed['cand_offsets']
    cand_cards = packed['candidate_cards'].astype(np.int64, copy=False)
    cand_feats = _unpack_sparse_float32(packed['candidates'])
    cand_masks = packed['mask'].astype(np.bool_, copy=False)
    cand_modes = packed['candidate_modes'].astype(np.int64, copy=False)
    recent_cards = packed['recent_cards'].astype(np.int64, copy=False)
    recent_features = packed['recent_features'].astype(np.float32, copy=False)
    pending_cards = packed['pending_cards'].astype(np.int64, copy=False)
    pending_features = packed['pending_features'].astype(np.float32, copy=False)
    actions = packed['action']
    vtargets = packed['value_target']
    is_root = packed['is_root']
    has_value = packed['has_value']
    tx_ids = packed['transaction_id']

    samples = []
    for i in range(n):
        a, b = int(cand_offsets[i]), int(cand_offsets[i + 1])
        enc = Encoded(
            board_cards=board_cards[i],
            board_tools=board_tools[i],
            board_energy=board_energy[i],
            board=board[i],
            bags=bags[i],
            global_features=global_features[i],
            context=int(context[i]),
            candidate_cards=cand_cards[a:b],
            candidates=cand_feats[a:b],
            mask=cand_masks[a:b],
            recent_cards=recent_cards[i],
            recent_features=recent_features[i],
            pending_cards=pending_cards[i],
            pending_features=pending_features[i],
            candidate_modes=cand_modes[a:b],
        )
        samples.append(BCSample(
            encoded=enc,
            action=int(actions[i]),
            value_target=float(vtargets[i]),
            is_root=bool(is_root[i]),
            transaction_id=str(tx_ids[i]),
            has_value=bool(has_value[i]),
        ))
    return samples


def _hash_packed(hasher, packed):
    hasher.update(str(packed.get('count', 0)).encode())
    if packed.get('count', 0) == 0:
        return
    for key in sorted(packed):
        if key == 'count':
            continue
        val = packed[key]
        hasher.update(key.encode())
        if isinstance(val, np.ndarray):
            hasher.update(str(val.shape).encode())
            hasher.update(str(val.dtype).encode())
            hasher.update(np.ascontiguousarray(val).view(np.uint8))
        elif isinstance(val, dict):
            hasher.update(str(val['shape']).encode())
            hasher.update(np.ascontiguousarray(val['idx']).view(np.uint8))
            hasher.update(np.ascontiguousarray(val['val']).view(np.uint8))
        elif isinstance(val, list):
            hasher.update('\n'.join(val).encode('utf8'))


def save_bc_dataset(path, train_samples, val_samples, metadata):
    """Atomically save a checksummed, lossless, compressed BC train/val dataset."""
    dest = Path(path).expanduser().resolve()
    if dest.exists():
        raise ValueError(f'Dataset path already exists; refusing to overwrite: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    packed_train = _pack_samples(train_samples)
    packed_val = _pack_samples(val_samples)
    hasher = hashlib.sha256()
    hasher.update(b'train:')
    _hash_packed(hasher, packed_train)
    hasher.update(b'val:')
    _hash_packed(hasher, packed_val)
    checksum = hasher.hexdigest()

    meta = dict(metadata)
    meta['datasetFormatVersion'] = DATASET_FORMAT_VERSION
    meta['datasetSha256'] = checksum
    meta['trainSamples'] = len(train_samples)
    meta['valSamples'] = len(val_samples)

    tmp = dest.with_name(f'.{dest.name}.tmp.{os.getpid()}')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
            with zf.open('payload.pt', 'w', force_zip64=True) as stream:
                torch.save({'metadata': meta, 'train': packed_train, 'val': packed_val}, stream)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()

    sidecar = dest.with_suffix(dest.suffix + '.json')
    atomic_json(sidecar, meta)
    return meta


def _load_and_verify_payload(path, encoder):
    src = Path(path).expanduser().resolve()
    if not src.exists():
        raise ValueError(f'BC dataset not found: {src}')
    try:
        with zipfile.ZipFile(src, 'r') as zf:
            with zf.open('payload.pt', 'r') as stream:
                payload = torch.load(stream, map_location='cpu', weights_only=False)
    except (zipfile.BadZipFile, KeyError, RuntimeError, EOFError) as error:
        raise ValueError(f'Invalid or corrupted BC dataset {src}: {error}') from error
    meta = payload.get('metadata') or {}
    if meta.get('datasetFormatVersion') != DATASET_FORMAT_VERSION:
        raise ValueError(f'Unsupported BC dataset format version: {meta.get("datasetFormatVersion")}')
    enc_meta = meta.get('encoder') or {}
    if enc_meta.get('rulesFingerprint') != encoder.metadata['rulesFingerprint']:
        raise ValueError('BC dataset rulesFingerprint does not match current engine')
    if enc_meta.get('layoutFingerprint') != encoder.metadata['layoutFingerprint']:
        raise ValueError('BC dataset layoutFingerprint does not match current encoder')

    packed_train = payload['train']
    packed_val = payload['val']
    hasher = hashlib.sha256()
    hasher.update(b'train:')
    _hash_packed(hasher, packed_train)
    hasher.update(b'val:')
    _hash_packed(hasher, packed_val)
    actual_sha = hasher.hexdigest()
    expected_sha = meta.get('datasetSha256')
    if expected_sha != actual_sha:
        raise ValueError(f'BC dataset checksum mismatch: expected {expected_sha}, got {actual_sha}')
    return payload, meta


def verify_bc_dataset(path, encoder):
    """Verify file, fingerprints, and full SHA-256 of a frozen BC dataset without unpacking samples."""
    _, meta = _load_and_verify_payload(path, encoder)
    return meta


def load_bc_dataset(path, encoder):
    """Load and verify a frozen BC dataset against current rules/layout fingerprints and SHA-256."""
    payload, meta = _load_and_verify_payload(path, encoder)
    return _unpack_samples(payload['train']), _unpack_samples(payload['val']), meta
