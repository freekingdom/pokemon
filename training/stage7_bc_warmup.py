"""Two-phase Stage 7 Teacher BC warmup from migrated Stage 6 weights.

Phase 1 (Frozen Backbone + Old-Card Lock):
  Freezes every backbone parameter, every Stage-6 card embedding row (183 old cards + pad),
  and every Stage-6 card_rules_encoder column. Only the 56 new card embedding rows and new
  effect columns in card_rules_encoder update, guaranteeing 0.0 bit-for-bit drift on all 11
  legacy preset decks while calibrating all 56 new cards from the upgraded Teacher.

Phase 2 (Optional Gentle Low-LR Full Unfreeze with Anchor KL Regularization):
  Unfreezes the full network at low learning rate (e.g. 5e-5 -> 1e-5) for a few epochs with
  an anchor KL penalty toward the starting Stage-6 policy so the attention backbone adapts to
  new-card representations and upgraded weak-deck Teacher tactics without catastrophic forgetting.

Outputs formatVersion=5 initialization-only checkpoints directly consumable by
`python -m training.train_ppo --init-weights <warmup>/best.pt` (which automatically enables
Stage 7 CancelGuard).
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import tempfile
import time
import uuid

import torch

from .pokemon_env import ParallelPokemonEnv, PokemonEnv
from .replay_failures import collect_failure_state_corrections, select_failure_episodes
from .rl import stage7
from .rl.architectures import architecture_summary, build_policy_network
from .rl.bc import (
    BCSample,
    _finish_seat_samples,
    bc_episode_seed,
    evaluate_bc_dataset,
    load_bc_dataset,
    save_bc_dataset,
    split_episodes,
    verify_bc_dataset,
)
from .rl.checkpoint import atomic_json, load_checkpoint, move_optimizer_state
from .rl.choices import ChoiceController
from .rl.config import load_config, resolve_device, validate_config
from .rl.deck_variants import variant_generator_fingerprint
from .rl.encoding import Encoder
from .rl.network import collate
from .rl.self_play import _state_dict_sha256
from .rl.session import PolicySession
from .rl.teacher import TeacherClient
from .stage7_migrate import STAGE6, columns

WEAK_PRESET_DECKS = ('preset-eevee-box', 'preset-joltik', 'preset-gardevoir')
KL_ONLY_PREFIX = 'kl_only:'
DEFAULT_NUDGE_FOCUS_DECKS = (
    'preset-joltik',
    's7-generator',
    's7-alakazam',
    's7-poison',
    's7-blissey',
    's7-ancient',
    's7-thorns',
)


def parse_focus_decks(raw, curriculum):
    """Parse and validate optional --focus-decks list (comma-separated or repeated args)."""
    if not raw:
        return []
    valid = set(curriculum.presets) | set(curriculum.custom.keys())
    out = []
    seen = set()
    items = [raw] if isinstance(raw, str) else list(raw)
    for item in items:
        for tok in str(item).split(','):
            name = tok.strip()
            if not name:
                continue
            if name not in valid:
                raise ValueError(f'Unknown focus deck {name!r}; valid decks: {sorted(valid)}')
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


def compute_new_parameter_masks(old_encoder, new_encoder):
    """Return index lists separating frozen Stage-6 slices from trainable Stage-7 slices."""
    if not set(old_encoder.keys) < set(new_encoder.keys):
        raise ValueError('New catalog must be a strict superset of Stage-6 catalog')
    old_rows = sorted(new_encoder.ids[k] for k in old_encoder.keys)
    old_row_set = set(old_rows)
    new_rows = [i for i in range(len(new_encoder.keys)) if i not in old_row_set]

    new_col_labels = columns(new_encoder)
    old_col_labels = columns(old_encoder)
    old_cols = sorted(new_col_labels.index(c) for c in old_col_labels)
    old_col_set = set(old_cols)
    new_cols = [i for i in range(len(new_col_labels)) if i not in old_col_set]
    return {
        'old_rows': old_rows,
        'new_rows': new_rows,
        'old_cols': old_cols,
        'new_cols': new_cols,
    }


def stage7_bc_lineup(
    index, seed, curriculum, *,
    custom_ratio=0.60, weak_ratio=0.25, mirror_ratio=0.15,
    focus_decks=None, focus_ratio=0.70,
):
    """Balanced deterministic lineup across Stage-7 decks (warmup or targeted focus-deck nudge).

    Uses per-deck cycle counters so every deck gets an exact 50/50 split of first/second
    turn order and seat 0/seat 1 (eliminating any modulo phase-lock with block size).
    """
    rng = random.Random(f's7:bc:{seed}:{index}')
    custom_ids = list(curriculum.custom.keys())
    weak_ids = [d for d in WEAK_PRESET_DECKS if d in curriculum.presets]
    other_presets = [d for d in curriculum.presets if d not in weak_ids]
    all_presets = list(curriculum.presets)
    all_decks = all_presets + custom_ids

    slot = index % 20
    block = index // 20

    if focus_decks:
        focus_list = list(focus_decks)
        focus_set = set(focus_list)
        replay_list = [d for d in all_decks if d not in focus_set] or all_decks
        n_focus = int(round(20 * focus_ratio))
        n_replay = max(0, 20 - n_focus)
        if slot < n_focus:
            bucket = 'focus'
            occ = block * max(1, n_focus) + slot
            d0 = focus_list[occ % len(focus_list)]
            cycle = occ // len(focus_list)
            if rng.random() < mirror_ratio:
                d1 = d0
            elif rng.random() < 0.65:
                d1 = rng.choice([p for p in all_presets if p != d0] or all_presets)
            else:
                d1 = rng.choice([c for c in custom_ids if c != d0] or custom_ids or all_presets)
        else:
            bucket = 'replay'
            sub = slot - n_focus
            occ = block * max(1, n_replay) + sub
            d0 = replay_list[occ % len(replay_list)]
            cycle = occ // len(replay_list)
            if rng.random() < mirror_ratio:
                d1 = d0
            else:
                d1 = rng.choice([p for p in replay_list if p != d0] or replay_list)
    else:
        # Deterministic stratified bucket per block of 20 episodes.
        n_custom = int(round(20 * custom_ratio))
        n_weak = int(round(20 * weak_ratio))
        n_other = max(0, 20 - n_custom - n_weak)

        if slot < n_custom:
            bucket = 'custom'
            occ = block * n_custom + slot
            pool = custom_ids
            d0 = pool[occ % len(pool)]
            cycle = occ // len(pool)
            if rng.random() < mirror_ratio:
                d1 = d0
            elif rng.random() < 0.35 and len(custom_ids) > 1:
                d1 = rng.choice([c for c in custom_ids if c != d0])
            else:
                d1 = rng.choice(all_presets)
        elif slot < n_custom + n_weak and weak_ids:
            bucket = 'weak'
            sub = slot - n_custom
            occ = block * max(1, n_weak) + sub
            pool = weak_ids
            d0 = pool[occ % len(pool)]
            cycle = occ // len(pool)
            if rng.random() < mirror_ratio:
                d1 = d0
            elif rng.random() < 0.25 and custom_ids:
                d1 = rng.choice(custom_ids)
            else:
                d1 = rng.choice([p for p in all_presets if p != d0] or all_presets)
        else:
            bucket = 'balanced'
            sub = slot - n_custom - n_weak
            occ = block * max(1, n_other) + sub
            pool = other_presets or all_presets
            d0 = pool[occ % len(pool)]
            cycle = occ // len(pool)
            if rng.random() < mirror_ratio:
                d1 = d0
            elif rng.random() < 0.25 and custom_ids:
                d1 = rng.choice(custom_ids)
            else:
                d1 = rng.choice([p for p in all_presets if p != d0] or all_presets)

    # Rotate (primary_seat, primary_goes_first) across each deck's own cycle:
    # cycle % 4 -> (0, first), (1, first), (0, second), (1, second) -> exact 50/50 first/second & seat 0/1!
    primary_seat = cycle % 2
    primary_goes_first = ((cycle // 2) % 2) == 0
    decks_pair = [d0, d1] if primary_seat == 0 else [d1, d0]
    first = primary_seat if primary_goes_first else (1 - primary_seat)

    def resolve(deck_id):
        if deck_id in curriculum.custom:
            return curriculum.custom[deck_id]
        return deck_id

    spec = {
        'seed': bc_episode_seed(seed, index),
        'decks': decks_pair,
        'primaryDeck': d0,
        'primarySeat': primary_seat,
        'first': first,
        'isMirror': d0 == d1,
        'bucket': bucket,
    }
    return spec, [resolve(decks_pair[0]), resolve(decks_pair[1])]


def collect_stage7_demos(
    env, encoder, config, curriculum, games, *,
    seed=72042, num_envs=1, teacher=None,
    custom_ratio=0.60, weak_ratio=0.25, mirror_ratio=0.15,
    focus_decks=None, focus_ratio=0.70, replay_kl_only=False,
    on_progress=None, progress_every=0,
):
    """Collect Teacher demonstrations across Stage-7 decks (full warmup or targeted focus nudge)."""
    if games < 1:
        raise ValueError('games must be at least 1')
    if teacher is None:
        raise ValueError('TeacherClient is required for Stage 7 BC warmup')
    num_slots = max(1, min(num_envs, games))
    next_index = 0
    new_key_set = set(config['stage7']['new_keys'])
    focus_set = set(focus_decks or ())

    def open_slot(env_id):
        nonlocal next_index
        spec, env_decks = stage7_bc_lineup(
            next_index, seed, curriculum,
            custom_ratio=custom_ratio, weak_ratio=weak_ratio, mirror_ratio=mirror_ratio,
            focus_decks=focus_decks, focus_ratio=focus_ratio,
        )
        ep_index = next_index
        next_index += 1
        packet = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        return {
            'index': ep_index,
            'spec': spec,
            'envDecks': env_decks,
            'packet': packet,
            'sessions': [PolicySession(encoder, config), PolicySession(encoder, config)],
            'records': [[], []],
        }

    slots = {i: open_slot(i) for i in range(num_slots)}
    episodes = []

    while slots:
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

        if policy_reqs:
            if hasattr(teacher, 'decide_many') and len(policy_reqs) > 1:
                expected_map = teacher.decide_many(policy_reqs)
            else:
                expected_map = {eid: teacher.decide(pkt) for eid, pkt in policy_reqs}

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
                        raise ValueError(f'Teacher action {expected["actionId"]} was masked by ChoiceController')
                    slot['records'][seat].append(BCSample(encoded, index, 0.0, True, tx))
                    controller, token, selection, trace = session.begin_step(p, index, {}, 0.0, capture_trace=False)
                    staged.append((eid, seat, p, controller, token, selection, trace))
                    if selection is not None:
                        step_reqs.append((eid, selection))
                else:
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
                            raise ValueError(f'Teacher choice token {tokens[index]} was masked')
                        slot['records'][seat].append(BCSample(encoded, index, 0.0, False, tx))
                        controller, token, selection, trace = session.begin_step(p, index, {}, 0.0, capture_trace=False)
                        if selection is None:
                            p, _ = session.finish_step(p, controller, token, None, p, trace)
                            continue
                        if set(selection.get('ids', [])) != set(expected.get('ids', [])):
                            raise ValueError('BC adapter submission diverged from teacher choice')
                        staged.append((eid, seat, p, controller, token, selection, trace))
                        step_reqs.append((eid, selection))
                        break

            if step_reqs:
                if hasattr(env, 'step_many') and len(step_reqs) > 1:
                    packets = env.step_many(step_reqs)
                else:
                    packets = {eid: env.step(sel, env_id=eid) for eid, sel in step_reqs}
            else:
                packets = {}

            for eid, seat, p, controller, token, selection, trace in staged:
                slot = slots[eid]
                after = packets[eid] if selection is not None else p
                slot['packet'], _ = slot['sessions'][seat].finish_step(p, controller, token, selection, after, trace)
                slot['sessions'][1 - seat].result(slot['packet'])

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
                finished = _finish_seat_samples(rows, reward, gamma=config['gamma'], terminated=p['terminated'])
                if replay_kl_only and focus_set and slot['spec']['decks'][seat] not in focus_set:
                    for row in finished:
                        row.transaction_id = f'{KL_ONLY_PREFIX}{row.transaction_id}'
                ep_samples.extend(finished)
            # Record which new cards were in the decks of this episode.
            ep_new_cards = set()
            for deck_id in slot['spec']['decks']:
                if deck_id in curriculum.custom:
                    ep_new_cards.update(k for k in curriculum.custom[deck_id]['list'] if k in new_key_set)
            episodes.append({
                'index': slot['index'],
                'seed': slot['spec']['seed'],
                'decks': slot['spec']['decks'],
                'bucket': slot['spec']['bucket'],
                'first': slot['spec']['first'],
                'terminated': p['terminated'],
                'truncated': p['truncated'],
                'winner': p['info']['winner'],
                'reason': p['info']['reason'],
                'engineSteps': p['steps'],
                'sampleCount': len(ep_samples),
                'newCards': sorted(ep_new_cards),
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


@torch.no_grad()
def verify_frozen_invariance(model, anchor_state, masks):
    """Verify bit-for-bit invariance on Stage-6 backbone & old card slices after Phase 1."""
    old_rows = masks['old_rows']
    old_cols = masks['old_cols']
    new_rows = masks['new_rows']
    new_cols = masks['new_cols']
    cur = model.state_dict()
    max_backbone = 0.0
    for k, orig in anchor_state.items():
        if k in ('card_embedding.weight', 'card_rules_encoder.weight', 'card_rules'):
            continue
        diff = (cur[k].detach().cpu() - orig.detach().cpu()).abs().max().item()
        if diff > max_backbone:
            max_backbone = diff
    emb_cur = cur['card_embedding.weight'].detach().cpu()
    emb_orig = anchor_state['card_embedding.weight'].detach().cpu()
    max_old_emb = (emb_cur[old_rows] - emb_orig[old_rows]).abs().max().item()
    new_emb_norm = float(emb_cur[new_rows].norm().item()) if new_rows else 0.0

    rule_cur = cur['card_rules_encoder.weight'].detach().cpu()
    rule_orig = anchor_state['card_rules_encoder.weight'].detach().cpu()
    max_old_rule = (rule_cur[:, old_cols] - rule_orig[:, old_cols]).abs().max().item()
    new_rule_norm = float(rule_cur[:, new_cols].norm().item()) if new_cols else 0.0

    if max_backbone > 0.0 or max_old_emb > 0.0 or max_old_rule > 0.0:
        raise RuntimeError(
            f'Frozen-backbone invariance violated: backbone={max_backbone}, '
            f'old_emb={max_old_emb}, old_rule={max_old_rule}'
        )
    return {
        'maxBackboneDrift': max_backbone,
        'maxOldEmbeddingDrift': max_old_emb,
        'maxOldRuleColDrift': max_old_rule,
        'newEmbeddingNorm': round(new_emb_norm, 6),
        'newRuleColNorm': round(new_rule_norm, 6),
    }


PARTIAL_UNFREEZE_PREFIXES = ('cand_proj.', 'cand_cross.', 'actor.', 'mode_embedding.')


def _select_phase_parameters(model, *, freeze_masks=None, unfreeze_scope='full'):
    """Configure requires_grad and return (trainable_params, lock_old_card_slices)."""
    if freeze_masks is not None and unfreeze_scope == 'new_cards_only':
        for name, param in model.named_parameters():
            param.requires_grad = name in ('card_embedding.weight', 'card_rules_encoder.weight')
        return [model.card_embedding.weight, model.card_rules_encoder.weight], True
    if unfreeze_scope == 'partial':
        trainable = []
        for name, param in model.named_parameters():
            is_card = name in ('card_embedding.weight', 'card_rules_encoder.weight')
            is_head = any(name.startswith(pref) for pref in PARTIAL_UNFREEZE_PREFIXES)
            param.requires_grad = is_card or is_head
            if param.requires_grad:
                trainable.append(param)
        return trainable, freeze_masks is not None
    for param in model.parameters():
        param.requires_grad = True
    return list(model.parameters()), False


def _is_kl_only_sample(sample):
    return str(sample.transaction_id).startswith(KL_ONLY_PREFIX)


@torch.no_grad()
def _evaluate_stage7_val(
    model, samples, *, batch_size=128, device='cpu', value_coef=0.5,
    anchor_model=None, anchor_kl_coef=0.0, replay_kl_coef=1.0,
):
    """Evaluate BC validation set, reporting focus-CE and replay-KL separately when kl_only samples exist."""
    if not samples:
        return {}
    focus_samples = [s for s in samples if not _is_kl_only_sample(s)]
    replay_samples = [s for s in samples if _is_kl_only_sample(s)]
    if not replay_samples:
        return evaluate_bc_dataset(model, samples, batch_size=batch_size, device=device, value_coef=value_coef)

    was_training = model.training
    model.eval()
    try:
        focus_metrics = evaluate_bc_dataset(
            model, focus_samples, batch_size=batch_size, device=device, value_coef=value_coef,
        ) if focus_samples else {}

        def _mean_kl(sub):
            if not sub or anchor_model is None:
                return 0.0
            kl_sum = 0.0
            for start in range(0, len(sub), batch_size):
                chunk = sub[start:start + batch_size]
                batch = collate([s.encoded for s in chunk], device)
                dist, _ = model(batch)
                anchor_dist, _ = anchor_model(batch)
                p_a = anchor_dist.probs.clamp_min(1e-8)
                p_n = dist.probs.clamp_min(1e-8)
                p_a_masked = torch.where(batch['mask'], anchor_dist.probs, torch.zeros_like(p_a))
                kl_sum += float((p_a_masked * (p_a.log() - p_n.log())).sum(dim=-1).sum())
            return kl_sum / len(sub)

        focus_kl = _mean_kl(focus_samples)
        replay_kl = _mean_kl(replay_samples)
        ce_loss = focus_metrics.get('ce_loss')
        out = dict(focus_metrics)
        out.setdefault('ce_loss', None)
        out['samples'] = len(samples)
        out['focus_samples'] = len(focus_samples)
        out['replay_samples'] = len(replay_samples)
        out['focus_kl'] = focus_kl
        out['replay_kl'] = replay_kl
        out['selection_score'] = (ce_loss if ce_loss is not None else 0.0) + anchor_kl_coef * focus_kl + replay_kl_coef * replay_kl
        return out
    finally:
        model.train(was_training)


def _train_phase(
    model,
    train_samples,
    val_samples,
    *,
    phase_name,
    epochs,
    batch_size,
    learning_rate,
    lr_end,
    value_coef,
    weight_decay,
    entropy_coef,
    max_grad_norm,
    device,
    shuffle_seed,
    freeze_masks=None,
    unfreeze_scope='full',
    anchor_model=None,
    anchor_kl_coef=0.0,
    replay_kl_coef=1.0,
    start_epoch=1,
    resume_optimizer_state=None,
    resume_best_metric=None,
    resume_best_state=None,
    on_epoch=None,
):
    """Run one supervised BC phase (strict frozen-backbone, partial head unfreeze, or full unfreeze)."""
    if epochs < 1 or start_epoch > epochs:
        return [], resume_best_state
    if not train_samples:
        raise ValueError(f'No training samples for {phase_name}')
    final_lr = learning_rate if lr_end is None else float(lr_end)
    if not (0 < final_lr <= learning_rate):
        raise ValueError(f'{phase_name}: lr_end ({final_lr}) must satisfy 0 < lr_end <= lr ({learning_rate})')

    hooks = []
    frozen_emb_snap = None
    frozen_rule_snap = None
    old_rows_t = old_cols_t = None

    trainable_params, lock_old_slices = _select_phase_parameters(
        model, freeze_masks=freeze_masks, unfreeze_scope=unfreeze_scope,
    )
    if lock_old_slices:
        old_rows = freeze_masks['old_rows']
        old_cols = freeze_masks['old_cols']
        old_rows_t = torch.tensor(old_rows, dtype=torch.long, device=device)
        old_cols_t = torch.tensor(old_cols, dtype=torch.long, device=device)
        frozen_emb_snap = model.card_embedding.weight.detach()[old_rows_t].clone()
        frozen_rule_snap = model.card_rules_encoder.weight.detach()[:, old_cols_t].clone()

        def _mask_emb_grad(grad):
            masked = grad.clone()
            masked.index_fill_(0, old_rows_t, 0.0)
            return masked

        def _mask_rule_grad(grad):
            masked = grad.clone()
            masked.index_fill_(1, old_cols_t, 0.0)
            return masked

        hooks.append(model.card_embedding.weight.register_hook(_mask_emb_grad))
        hooks.append(model.card_rules_encoder.weight.register_hook(_mask_rule_grad))

    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    if resume_optimizer_state is not None:
        optimizer.load_state_dict(resume_optimizer_state)
        move_optimizer_state(optimizer, device)
    batches_per_epoch = max(1, (len(train_samples) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * batches_per_epoch)
    step_index = (start_epoch - 1) * batches_per_epoch

    history = []
    best_state = resume_best_state
    best_metric = float('inf') if resume_best_metric is None else float(resume_best_metric)
    start_time = time.monotonic()

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            # Deterministic per-epoch permutation so --resume reproduces the exact epoch sequence!
            epoch_gen = torch.Generator()
            epoch_gen.manual_seed(int(shuffle_seed) + epoch * 9973)
            order = torch.randperm(len(train_samples), generator=epoch_gen).tolist()
            total = focus_total = replay_total = root_total = choice_total = val_count = 0
            correct = root_correct = choice_correct = 0
            ce_sum = val_sum = ent_sum = kl_sum = replay_kl_sum = grad_sum = 0.0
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
                ce_mask = torch.tensor([not _is_kl_only_sample(s) for s in chunk], dtype=torch.bool, device=device)
                replay_mask = ~ce_mask

                per_ce = -dist.log_prob(target)
                ce_w = torch.where(ce_mask, torch.ones_like(per_ce), torch.zeros_like(per_ce))
                ent = dist.entropy().mean()
                if value_coef > 0.0 and bool((vmask & ce_mask).any()):
                    eff_vmask = vmask & ce_mask
                    vloss = 0.5 * (value[eff_vmask] - vtarget[eff_vmask]).square().mean()
                    vn = int(eff_vmask.sum())
                    val_sum += float(vloss.detach()) * vn
                    val_count += vn
                else:
                    vloss = value.new_tensor(0.0)

                if anchor_model is not None and (anchor_kl_coef > 0.0 or (replay_kl_coef > 0.0 and bool(replay_mask.any()))):
                    with torch.no_grad():
                        anchor_dist, _ = anchor_model(batch)
                    # Mask-safe, -inf-free KL(pi_anchor || pi_new) over valid legal candidates only.
                    p_a = anchor_dist.probs.clamp_min(1e-8)
                    p_n = dist.probs.clamp_min(1e-8)
                    p_a_masked = torch.where(batch['mask'], anchor_dist.probs, torch.zeros_like(p_a))
                    per_kl = (p_a_masked * (p_a.log() - p_n.log())).sum(dim=-1)
                    kl_w = torch.where(
                        ce_mask,
                        torch.full_like(per_kl, anchor_kl_coef),
                        torch.full_like(per_kl, replay_kl_coef),
                    )
                else:
                    per_kl = torch.zeros_like(per_ce)
                    kl_w = torch.zeros_like(per_ce)

                loss = (ce_w * per_ce + kl_w * per_kl).mean() + value_coef * vloss - entropy_coef * ent
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'Non-finite loss in {phase_name}')

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm, error_if_nonfinite=True)
                optimizer.step()

                # Strictly restore frozen slices after AdamW step so decoupled weight decay never drifts them!
                if lock_old_slices:
                    with torch.no_grad():
                        model.card_embedding.weight[old_rows_t] = frozen_emb_snap
                        model.card_rules_encoder.weight[:, old_cols_t] = frozen_rule_snap

                n = len(chunk)
                n_focus = int(ce_mask.sum())
                n_replay = int(replay_mask.sum())
                batches += 1
                total += n
                focus_total += n_focus
                replay_total += n_replay
                if n_focus:
                    ce_sum += float(per_ce[ce_mask].detach().sum())
                if n_replay:
                    replay_kl_sum += float(per_kl[replay_mask].detach().sum())
                ent_sum += float(ent.detach()) * n
                kl_sum += float(per_kl.detach().sum())
                grad_sum += float(gnorm)
                preds = dist.probs.detach().argmax(-1).cpu().tolist()
                for s, pred in zip(chunk, preds):
                    if _is_kl_only_sample(s):
                        continue
                    ok = int(pred == s.action)
                    correct += ok
                    if s.is_root:
                        root_total += 1
                        root_correct += ok
                    else:
                        choice_total += 1
                        choice_correct += ok

            if focus_total == 0:
                raise ValueError(f'{phase_name}: zero focus CE samples in training set; increase --games or --focus-ratio')
            train_metrics = {
                'samples': total,
                'focus_samples': focus_total,
                'replay_samples': replay_total,
                'value_samples': val_count,
                'ce_loss': ce_sum / max(1, focus_total),
                'value_loss': val_sum / val_count if val_count else None,
                'anchor_kl': kl_sum / total if (anchor_model is not None and (anchor_kl_coef > 0.0 or replay_total > 0)) else 0.0,
                'replay_kl': replay_kl_sum / replay_total if replay_total else None,
                'entropy': ent_sum / total,
                'grad_norm': grad_sum / batches,
                'accuracy': correct / max(1, focus_total),
                'root_accuracy': root_correct / root_total if root_total else None,
                'choice_accuracy': choice_correct / choice_total if choice_total else None,
            }
            val_metrics = _evaluate_stage7_val(
                model, val_samples, batch_size=batch_size, device=device, value_coef=value_coef,
                anchor_model=anchor_model, anchor_kl_coef=anchor_kl_coef, replay_kl_coef=replay_kl_coef,
            ) if val_samples else {}
            if val_metrics:
                if 'selection_score' in val_metrics:
                    score = val_metrics['selection_score']
                elif val_metrics.get('ce_loss') is not None:
                    score = val_metrics['ce_loss']
                else:
                    raise RuntimeError(f'{phase_name}: validation metrics missing selection_score and ce_loss')
            else:
                score = train_metrics['ce_loss'] + (replay_kl_coef * (train_metrics['replay_kl'] or 0.0))
            if not math.isfinite(score):
                raise FloatingPointError(f'Non-finite validation score in {phase_name}')
            is_best = score < best_metric
            if is_best:
                best_metric = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = {
                'phase': phase_name,
                'epoch': epoch,
                'lr': current_lr,
                'elapsedSeconds': round(time.monotonic() - start_time, 2),
                'train': train_metrics,
                'val': val_metrics,
                'isBest': is_best,
            }
            history.append(row)
            if on_epoch is not None:
                on_epoch(row, optimizer, best_metric, best_state)
    finally:
        for h in hooks:
            h.remove()
        for param in model.parameters():
            param.requires_grad = True

    return history, best_state


def _atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_init_checkpoint(path, state_dict, encoder, base_cfg, arch_fp, warmup_info):
    """Save a formatVersion=5 initialization-only checkpoint directly consumable by train_ppo --init-weights."""
    clean_cfg = dict(base_cfg)
    clean_cfg.pop('stage7', None)
    payload = {
        'formatVersion': 5,
        'encoder': encoder.metadata,
        'config': clean_cfg,
        'model': state_dict,
        'architectureFingerprint': arch_fp,
        'migration': warmup_info,
        'initializationOnly': True,
        'progress': {'steps': 0, 'updates': 0},
    }
    if float((clean_cfg or {}).get('variant_ratio', 0.0) or 0.0) > 0.0:
        payload['variantGeneratorFingerprint'] = variant_generator_fingerprint()
    _atomic_torch_save(path, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Stage 7 frozen-backbone + optional gentle unfreeze Teacher BC warmup from migrated Stage 6 weights'
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='validate checkpoint, masks, decks and encoding; no training')
    mode.add_argument('--verify-reuse', type=Path, help='verify an existing warmup/nudge output directory matches current init-weights, teacher, and focus settings')
    mode.add_argument('--collect-only', action='store_true', help='collect Stage 7 Teacher demos and save dataset only')
    mode.add_argument('--train', action='store_true', help='run frozen-backbone (+ optional unfreeze) Teacher BC warmup')
    mode.add_argument('--resume', type=Path, help='resume an interrupted BC warmup directory from saved dataset & resume_state.pt')

    parser.add_argument('--config', type=Path, default=Path('training/configs/stage7.json'))
    parser.add_argument('--init-weights', type=Path, default=Path('models/stage7-u1361.pt'))
    parser.add_argument('--source-catalog', type=Path, default=STAGE6)
    parser.add_argument('--output', type=Path, help='new output directory for warmup checkpoints and logs')
    parser.add_argument('--save-dataset', type=Path, help='optional path to save collected Stage 7 BC dataset')
    parser.add_argument('--load-dataset', type=Path, help='optional path to load previously saved Stage 7 BC dataset')

    parser.add_argument('--games', type=int, default=640, help='Teacher demonstration games to collect (default: 640)')
    parser.add_argument('--custom-ratio', type=float, default=0.60, help='fraction of BC games anchored on s7-* custom decks')
    parser.add_argument('--weak-ratio', type=float, default=0.25, help='fraction of BC games anchored on weak-3 presets')
    parser.add_argument('--focus-decks', nargs='+', help='optional targeted BC nudge deck list (comma or space separated)')
    parser.add_argument('--focus-ratio', type=float, default=0.70, help='fraction of targeted nudge games anchored on --focus-decks (default: 0.70)')
    parser.add_argument('--replay-kl-only', action='store_true',
                        help='when --focus-decks is set, apply pure anchor KL (zero Teacher CE) to non-focus seats to preserve strong decks')
    parser.add_argument('--replay-kl-coef', type=float, default=1.0,
                        help='anchor KL coefficient on non-focus replay seats when --replay-kl-only is enabled (default: 1.0)')
    parser.add_argument('--failure-reports', type=Path, nargs='+',
                        help='optional evaluation JSON report(s) to mine real losing/repeat-cancel trajectories for on-policy Teacher correction (DAgger)')
    parser.add_argument('--failure-max-games', type=int, default=64,
                        help='max real failure episodes to replay for Teacher correction (default: 64)')
    parser.add_argument('--failure-mode', choices=['repeat_cancel', 'losses', 'all'], default='all',
                        help='which failure episodes to mine from --failure-reports (default: all)')
    parser.add_argument('--failure-opponent-checkpoint', type=Path, default=Path('models/stage7-u1300.pt'),
                        help='u1300 opponent checkpoint used when replaying vs-u1300 failure trajectories')
    parser.add_argument('--failure-init-checkpoint', type=Path, default=None,
                        help='optional init anchor checkpoint when replaying vs-init failure trajectories')
    parser.add_argument('--mirror-ratio', type=float, default=0.15, help='fraction of mirror games in BC collection')
    parser.add_argument('--val-fraction', type=float, default=0.10, help='validation episode split fraction in [0, 0.5)')

    parser.add_argument('--freeze-epochs', type=int, default=4, help='Phase 1 epochs (frozen backbone & old cards; default: 4)')
    parser.add_argument('--freeze-lr', type=float, default=1e-3, help='Phase 1 peak learning rate (default: 1e-3)')
    parser.add_argument('--freeze-lr-end', type=float, default=2e-4, help='Phase 1 final cosine LR (default: 2e-4)')

    parser.add_argument('--unfreeze-epochs', type=int, default=1, help='Phase 2 epochs (gentle unfreeze; 0 disables; default: 1)')
    parser.add_argument('--unfreeze-scope', choices=['partial', 'full'], default='partial',
                        help='Phase 2 scope: partial (new cards + cand/actor head, state encoder & critic stay frozen) or full')
    parser.add_argument('--unfreeze-lr', type=float, default=2e-5, help='Phase 2 peak learning rate (default: 2e-5)')
    parser.add_argument('--unfreeze-lr-end', type=float, default=5e-6, help='Phase 2 final cosine LR (default: 5e-6)')
    parser.add_argument('--anchor-kl-coef', type=float, default=0.25, help='Phase 2 KL regularization toward Phase-1 anchor policy (default: 0.25)')

    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--value-coef', type=float, default=0.25, help='critic MSE weight during full Phase 2 unfreeze (0 when critic frozen)')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--entropy-coef', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=72042)
    parser.add_argument('--train-seed', type=int, default=None)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'])
    parser.add_argument('--envs', type=int)
    parser.add_argument('--threads', type=int)
    args = parser.parse_args(argv)

    resuming_dir = args.resume.expanduser().resolve() if args.resume else None
    resume_state = None
    if resuming_dir is not None:
        if not resuming_dir.is_dir():
            raise ValueError(f'Resume warmup directory not found: {resuming_dir}')
        resume_file = resuming_dir / 'resume_state.pt'
        manifest_file = resuming_dir / 'manifest.json'
        if not resume_file.exists():
            raise ValueError(f'No resume_state.pt found in {resuming_dir}; cannot resume')
        resume_state = torch.load(resume_file, map_location='cpu', weights_only=False)
        saved_hp = resume_state['hyperparameters']
        args.config = Path(resume_state['configPath'])
        args.init_weights = Path(resume_state['initWeights'])
        args.source_catalog = Path(resume_state['sourceCatalog'])
        args.freeze_epochs = int(saved_hp['freezeEpochs'])
        args.freeze_lr = float(saved_hp['freezeLr'])
        args.freeze_lr_end = float(saved_hp['freezeLrEnd'])
        args.unfreeze_epochs = int(saved_hp['unfreezeEpochs'])
        args.unfreeze_scope = str(saved_hp.get('unfreezeScope', 'partial'))
        args.unfreeze_lr = float(saved_hp['unfreezeLr'])
        args.unfreeze_lr_end = float(saved_hp['unfreezeLrEnd'])
        args.anchor_kl_coef = float(saved_hp['anchorKlCoef'])
        args.focus_decks = list(saved_hp.get('focusDecks') or []) or None
        args.focus_ratio = float(saved_hp.get('focusRatio', 0.70))
        args.replay_kl_only = bool(saved_hp.get('replayKlOnly', False))
        args.replay_kl_coef = float(saved_hp.get('replayKlCoef', 1.0))
        args.games = int(saved_hp.get('plannedGames', args.games))
        args.failure_reports = [Path(p) for p in (saved_hp.get('failureReportSources') or [])] or None
        args.failure_mode = str(saved_hp.get('failureMode', args.failure_mode))
        args.failure_max_games = int(saved_hp.get('failureMaxGames', args.failure_max_games))
        args.batch_size = int(saved_hp['batchSize'])
        args.value_coef = float(saved_hp['valueCoef'])
        args.weight_decay = float(saved_hp['weightDecay'])
        args.entropy_coef = float(saved_hp['entropyCoef'])
        args.seed = int(saved_hp['seed'])
        args.train_seed = int(saved_hp['trainSeed'])
        args.load_dataset = Path(resume_state['datasetPath'])
        args.output = resuming_dir
        if manifest_file.exists():
            _ = json.loads(manifest_file.read_text(encoding='utf8'))

    if args.games < 1 or args.batch_size < 1 or args.freeze_epochs < 0 or args.unfreeze_epochs < 0:
        parser.error('invalid games, batch-size, or epoch count')
    if args.freeze_epochs == 0 and args.unfreeze_epochs == 0 and (args.train or resuming_dir is not None):
        parser.error('at least one of --freeze-epochs or --unfreeze-epochs must be > 0')
    if not (0.0 <= args.custom_ratio <= 1.0 and 0.0 <= args.weak_ratio <= 1.0 and args.custom_ratio + args.weak_ratio <= 1.0 + 1e-9):
        parser.error('custom-ratio and weak-ratio must be in [0, 1] and sum to <= 1')
    if not (0.0 < args.focus_ratio <= 1.0):
        parser.error('focus-ratio must be in (0, 1]')
    if args.replay_kl_coef < 0.0:
        parser.error('replay-kl-coef must be >= 0')
    if args.replay_kl_only and not args.focus_decks:
        parser.error('--replay-kl-only requires --focus-decks')
    if args.replay_kl_only and args.freeze_epochs > 0:
        parser.error('--replay-kl-only is for targeted unfreeze nudge; set --freeze-epochs 0 --unfreeze-epochs >= 1')
    if args.replay_kl_only and args.unfreeze_epochs == 0 and (args.train or resuming_dir is not None):
        parser.error('--replay-kl-only requires --unfreeze-epochs >= 1')
    if not (0.0 <= args.val_fraction < 0.5):
        parser.error('val-fraction must be in [0, 0.5)')
    if args.collect_only and not args.save_dataset:
        parser.error('--collect-only requires --save-dataset')
    if resuming_dir is None and args.load_dataset and (args.collect_only or args.save_dataset):
        parser.error('cannot combine --load-dataset with --collect-only or --save-dataset')
    if args.collect_only and args.output:
        parser.error('cannot combine --collect-only with --output')

    train_seed = args.train_seed if args.train_seed is not None else args.seed
    cfg = load_config(args.config)
    if 'stage7' not in cfg:
        raise ValueError(f'Config {args.config} is missing stage7 section')
    if args.device:
        cfg['device'] = args.device
    if args.envs is not None:
        cfg['envs'] = args.envs
    if args.threads is not None:
        cfg['threads'] = args.threads
    validate_config(cfg)
    device = resolve_device(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(train_seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(train_seed)

    old_encoder = Encoder(json.loads(Path(args.source_catalog).read_text(encoding='utf8')))

    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        stage7.bind_plan(cfg, catalog)
        curriculum = stage7.Curriculum(cfg, catalog)
        focus_decks = parse_focus_decks(args.focus_decks, curriculum)
        masks = compute_new_parameter_masks(old_encoder, encoder)
        init_loaded = load_checkpoint(args.init_weights, encoder, evaluation_only=True)
        if init_loaded.get('formatVersion') != 5 or init_loaded.get('encoder') != encoder.metadata:
            raise ValueError('init-weights must match current Stage 7 v8 encoder schema')
        init_cfg = dict(init_loaded['config'])
        init_model_sha = _state_dict_sha256(init_loaded['model'])
        model = build_policy_network(encoder, init_cfg).to(device)
        model.load_state_dict(init_loaded['model'], strict=True)
        arch_info = architecture_summary(init_cfg)
        arch_fp = init_loaded.get('architectureFingerprint') or arch_info.get('architectureFingerprint')

        def _hash_failure_reports(paths):
            out = []
            for p in (paths or []):
                rp = Path(p).expanduser().resolve()
                if not rp.exists():
                    raise ValueError(f'Failure report not found: {rp}')
                out.append({'path': str(rp), 'sha256': hashlib.sha256(rp.read_bytes()).hexdigest()})
            return out

        failure_report_digests = _hash_failure_reports(args.failure_reports)

        if args.verify_reuse is not None:
            reuse_dir = args.verify_reuse.expanduser().resolve()
            best_path = reuse_dir / 'best.pt'
            if not best_path.exists():
                raise ValueError(f'Reuse checkpoint not found: {best_path}')
            reused = load_checkpoint(best_path, encoder, evaluation_only=True)
            mig = reused.get('migration') or {}
            mismatches = []
            saved_init_sha = mig.get('warmupInitModelSha256')
            if not saved_init_sha or saved_init_sha != init_model_sha:
                mismatches.append(f'initWeights sha256 mismatch (saved={saved_init_sha}, current={init_model_sha})')
            saved_planned_games = mig.get('warmupPlannedGames')
            if saved_planned_games is None or int(saved_planned_games) != int(args.games):
                mismatches.append(f'plannedGames mismatch (saved={saved_planned_games}, current={args.games})')
            saved_focus = list(mig.get('focusDecks') or [])
            if saved_focus != list(focus_decks):
                mismatches.append(f'focusDecks mismatch (saved={saved_focus}, current={list(focus_decks)})')
            if focus_decks and abs(float(mig.get('focusRatio', -1.0)) - float(args.focus_ratio)) > 1e-9:
                mismatches.append(f'focusRatio mismatch (saved={mig.get("focusRatio")}, current={args.focus_ratio})')
            saved_rko = bool(mig.get('replayKlOnly', False))
            if saved_rko != bool(args.replay_kl_only):
                mismatches.append(f'replayKlOnly mismatch (saved={saved_rko}, current={bool(args.replay_kl_only)})')
            if bool(args.replay_kl_only) and abs(float(mig.get('replayKlCoef', -1.0)) - float(args.replay_kl_coef)) > 1e-9:
                mismatches.append(f'replayKlCoef mismatch (saved={mig.get("replayKlCoef")}, current={args.replay_kl_coef})')
            if abs(float(mig.get('warmupAnchorKlCoef', -1.0)) - float(args.anchor_kl_coef)) > 1e-9:
                mismatches.append(f'anchorKlCoef mismatch (saved={mig.get("warmupAnchorKlCoef")}, current={args.anchor_kl_coef})')
            if str(mig.get('warmupUnfreezeScope', '')) != str(args.unfreeze_scope):
                mismatches.append(f'unfreezeScope mismatch (saved={mig.get("warmupUnfreezeScope")}, current={args.unfreeze_scope})')
            if int(mig.get('warmupFreezeEpochs', -1)) != int(args.freeze_epochs) or int(mig.get('warmupUnfreezeEpochs', -1)) != int(args.unfreeze_epochs):
                mismatches.append(
                    f'epochs mismatch (saved=({mig.get("warmupFreezeEpochs")},{mig.get("warmupUnfreezeEpochs")}), '
                    f'current=({args.freeze_epochs},{args.unfreeze_epochs}))'
                )
            saved_fail_digests = [d.get('sha256') for d in (mig.get('failureReportDigests') or [])]
            cur_fail_digests = [d['sha256'] for d in failure_report_digests]
            if saved_fail_digests != cur_fail_digests:
                mismatches.append(f'failureReports mismatch (saved={saved_fail_digests}, current={cur_fail_digests})')
            if cur_fail_digests:
                if str(mig.get('failureMode', '')) != str(args.failure_mode):
                    mismatches.append(f'failureMode mismatch (saved={mig.get("failureMode")}, current={args.failure_mode})')
                if int(mig.get('failureMaxGames', -1)) != int(args.failure_max_games):
                    mismatches.append(f'failureMaxGames mismatch (saved={mig.get("failureMaxGames")}, current={args.failure_max_games})')
            with TeacherClient(workers=1) as teacher:
                cur_teacher_fp = teacher.fingerprint
            if mig.get('teacherFingerprint') != cur_teacher_fp:
                mismatches.append(f'teacherFingerprint mismatch (saved={mig.get("teacherFingerprint")}, current={cur_teacher_fp})')
            if mismatches:
                raise ValueError('Refusing to reuse stale BC checkpoint ' + str(best_path) + ': ' + '; '.join(mismatches))
            print(json.dumps({
                'mode': 'stage7_bc_reuse_verified',
                'checkpoint': str(best_path),
                'initModelSha256': init_model_sha,
                'plannedGames': args.games,
                'focusDecks': focus_decks,
                'replayKlOnly': bool(args.replay_kl_only),
                'failureReports': len(cur_fail_digests),
            }, ensure_ascii=False))
            return 0

        if args.check:
            ds_meta = None
            if args.load_dataset:
                ds_meta = verify_bc_dataset(args.load_dataset, encoder)
            if args.save_dataset and args.save_dataset.expanduser().resolve().exists():
                raise ValueError(f'Dataset path already exists: {args.save_dataset}')
            first_custom = next(iter(curriculum.custom.values()))
            pkt = env.reset(seed=args.seed, decks=[first_custom, curriculum.presets[0]], first=0)
            enc_sample = encoder.encode(pkt, ChoiceController(pkt, allow_concede=cfg.get('allow_concede', False)))
            model.act([enc_sample], device, deterministic=True)
            print(json.dumps({
                'mode': 'stage7_bc_warmup_check',
                'optimizerCreated': False,
                'trainingStarted': False,
                'pythonArchitecture': platform.machine(),
                'torch': str(torch.__version__),
                'cudaAvailable': torch.cuda.is_available(),
                'device': device,
                'initWeights': str(args.init_weights.expanduser().resolve()),
                'architecture': arch_info['architecture'],
                'parameters': sum(p.numel() for p in model.parameters()),
                'oldCardRows': len(masks['old_rows']),
                'newCardRows': len(masks['new_rows']),
                'oldRuleCols': len(masks['old_cols']),
                'newRuleCols': len(masks['new_cols']),
                'phase1TrainableScalars': len(masks['new_rows']) * int(init_cfg['embedding']) + len(masks['new_cols']) * int(init_cfg['embedding']),
                'stage7CustomDecks': list(curriculum.custom.keys()),
                'missingNewCards': curriculum.missing,
                'plannedGames': args.games,
                'freezeEpochs': args.freeze_epochs,
                'freezeLr': args.freeze_lr,
                'freezeLrEnd': args.freeze_lr_end,
                'unfreezeEpochs': args.unfreeze_epochs,
                'unfreezeScope': args.unfreeze_scope,
                'unfreezeLr': args.unfreeze_lr,
                'unfreezeLrEnd': args.unfreeze_lr_end,
                'anchorKlCoef': args.anchor_kl_coef,
                'focusDecks': focus_decks,
                'focusRatio': args.focus_ratio if focus_decks else None,
                'replayKlOnly': bool(args.replay_kl_only),
                'replayKlCoef': args.replay_kl_coef if args.replay_kl_only else None,
                'datasetValidated': ds_meta is not None,
                'rulesFingerprint': encoder.metadata['rulesFingerprint'],
                'layoutFingerprint': encoder.metadata['layoutFingerprint'],
            }, ensure_ascii=False))
            return 0

    save_ds_path = args.save_dataset.expanduser().resolve() if args.save_dataset else None
    if resuming_dir is None and save_ds_path is not None and save_ds_path.exists():
        raise ValueError(f'Dataset path already exists: {save_ds_path}')

    output = None
    if not args.collect_only:
        if args.output:
            output = args.output.expanduser().resolve()
        else:
            name = 'stage7-bc-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
            output = Path(__file__).resolve().parents[2] / name
        if resuming_dir is None and output.exists():
            raise ValueError(f'Output directory already exists; choose a new directory or use --resume: {output}')

    run_id = resume_state['runId'] if resume_state else uuid.uuid4().hex
    teacher_fp = None
    dataset_sha = None
    dataset_source = None
    new_card_episodes = {}

    if args.load_dataset:
        dataset_source = str(args.load_dataset.expanduser().resolve())
        t0 = time.monotonic()
        train_samples, val_samples, ds_meta = load_bc_dataset(args.load_dataset, encoder)
        dataset_sha = ds_meta['datasetSha256']
        if resume_state is not None:
            expected_ds_sha = resume_state.get('datasetSha256')
            if expected_ds_sha and expected_ds_sha != dataset_sha:
                raise ValueError(
                    f'Resume dataset SHA-256 mismatch: resume_state expects {expected_ds_sha}, '
                    f'but {dataset_source} has {dataset_sha}'
                )
        has_kl_only = any(_is_kl_only_sample(s) for s in train_samples) or any(_is_kl_only_sample(s) for s in val_samples)
        ds_replay_kl_only = bool(ds_meta.get('replayKlOnly', False))
        ds_focus_decks = list(ds_meta.get('focusDecks') or [])
        if bool(args.replay_kl_only) != has_kl_only or bool(args.replay_kl_only) != ds_replay_kl_only:
            raise ValueError(
                f'Dataset supervision mode mismatch: dataset(has_kl_only={has_kl_only}, replayKlOnly={ds_replay_kl_only}), '
                f'requested --replay-kl-only={bool(args.replay_kl_only)}'
            )
        if ds_focus_decks != list(focus_decks):
            raise ValueError(
                f'Dataset focusDecks mismatch: dataset has {ds_focus_decks}, requested {list(focus_decks)}'
            )
        teacher_fp = ds_meta.get('teacherFingerprint')
        dataset_stats = dict(ds_meta.get('dataset') or {})
        dataset_stats['loadedFrom'] = dataset_source
        dataset_stats['loadSeconds'] = round(time.monotonic() - t0, 2)
        new_card_episodes = dict(ds_meta.get('newCardEpisodes') or {})
        num_games = int(dataset_stats.get('games', 0))
    else:
        num_envs = min(cfg['envs'], args.games)
        make_env = ParallelPokemonEnv if num_envs > 1 else PokemonEnv
        teacher_workers = min(num_envs, 12)
        print(json.dumps({
            'mode': 'stage7_bc_collecting',
            'output': str(output) if output else str(save_ds_path),
            'device': device,
            'games': args.games,
            'envs': num_envs,
            'teacherWorkers': teacher_workers,
            'seed': args.seed,
            'customRatio': args.custom_ratio,
            'weakRatio': args.weak_ratio,
            'focusDecks': focus_decks,
            'focusRatio': args.focus_ratio if focus_decks else None,
            'replayKlOnly': bool(args.replay_kl_only),
        }), flush=True)
        t0 = time.monotonic()
        with make_env(size=num_envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env, \
             TeacherClient(workers=teacher_workers) as teacher:
            if env.catalog().get('rulesFingerprint') != encoder.catalog.get('rulesFingerprint'):
                raise ValueError('Rules fingerprint mismatch in worker')
            teacher_fp = teacher.fingerprint

            def _on_progress(done, total):
                print(json.dumps({
                    'mode': 'stage7_bc_collecting_progress',
                    'completed': done,
                    'total': total,
                    'elapsedSeconds': round(time.monotonic() - t0, 1),
                }), flush=True)

            episodes = collect_stage7_demos(
                env, encoder, cfg, curriculum, args.games,
                seed=args.seed, num_envs=num_envs, teacher=teacher,
                custom_ratio=args.custom_ratio, weak_ratio=args.weak_ratio,
                mirror_ratio=args.mirror_ratio,
                focus_decks=focus_decks, focus_ratio=args.focus_ratio,
                replay_kl_only=bool(args.replay_kl_only),
                on_progress=_on_progress,
                progress_every=max(40, args.games // 8) if args.games >= 40 else 0,
            )
            failure_episodes = []
            if args.failure_reports:
                ep_specs = select_failure_episodes(
                    args.failure_reports,
                    mode=args.failure_mode,
                    decks=focus_decks or None,
                    max_games=args.failure_max_games,
                )
                if ep_specs:
                    opp_models = {}
                    needed_opps = {s.get('opponent', 'u1300') for s in ep_specs}
                    if 'u1300' in needed_opps:
                        opp_ck = load_checkpoint(args.failure_opponent_checkpoint, encoder, evaluation_only=True)
                        om = build_policy_network(encoder, opp_ck['config']).to(device).eval()
                        om.load_state_dict(opp_ck['model'], strict=True)
                        opp_models['u1300'] = om
                    if 'init' in needed_opps:
                        if args.failure_init_checkpoint is None:
                            raise ValueError('Failure report includes opponent="init"; pass --failure-init-checkpoint explicitly')
                        init_opp_ck = load_checkpoint(args.failure_init_checkpoint, encoder, evaluation_only=True)
                        im = build_policy_network(encoder, init_opp_ck['config']).to(device).eval()
                        im.load_state_dict(init_opp_ck['model'], strict=True)
                        opp_models['init'] = im
                    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as replay_env:
                        failure_episodes = collect_failure_state_corrections(
                            replay_env, encoder, model.eval(), opp_models.get('u1300'), cfg, curriculum, ep_specs,
                            teacher=teacher, device=device, opp_models_by_label=opp_models,
                        )
                    episodes.extend(failure_episodes)
        collect_seconds = round(time.monotonic() - t0, 2)
        card_counter = Counter()
        bucket_counter = Counter()
        for ep in episodes:
            bucket_counter[ep['bucket']] += 1
            for k in ep.get('newCards', []):
                card_counter[k] += 1
        new_card_episodes = {k: card_counter.get(k, 0) for k in cfg['stage7']['new_keys']}
        train_samples, val_samples = split_episodes(episodes, val_fraction=args.val_fraction)
        if not train_samples:
            raise RuntimeError('No demonstration samples collected')
        num_games = len(episodes)
        focus_train_count = sum(1 for s in train_samples if not _is_kl_only_sample(s))
        replay_train_count = len(train_samples) - focus_train_count
        dataset_stats = {
            'games': num_games,
            'failureCorrectionGames': len(failure_episodes),
            'failureCorrectionSamples': sum(e['sampleCount'] for e in failure_episodes),
            'failureCorrectionChoiceSamples': sum(e.get('choiceLabeled', 0) for e in failure_episodes),
            'failureCorrectionOutcomeMatched': sum(1 for e in failure_episodes if e.get('outcomeMatched')),
            'buckets': dict(bucket_counter),
            'terminated': sum(e['terminated'] for e in episodes),
            'truncated': sum(e['truncated'] for e in episodes),
            'meanEngineSteps': round(sum(e['engineSteps'] for e in episodes) / num_games, 1),
            'totalSamples': len(train_samples) + len(val_samples),
            'trainSamples': len(train_samples),
            'valSamples': len(val_samples),
            'focusTrainSamples': focus_train_count,
            'replayTrainSamples': replay_train_count,
            'newCardsCovered': sum(1 for v in new_card_episodes.values() if v > 0),
            'totalNewCards': len(new_card_episodes),
            'minNewCardEpisodes': min(new_card_episodes.values()) if new_card_episodes else 0,
            'collectionSeconds': collect_seconds,
        }
        del episodes

        # Always persist dataset atomically (to --save-dataset or <output>/dataset.pt) so interrupted BC runs can resume!
        effective_ds_path = save_ds_path if save_ds_path is not None else (output / 'dataset.pt')
        saved_meta = save_bc_dataset(effective_ds_path, train_samples, val_samples, {
            'mode': 'stage7_targeted_bc_nudge' if focus_decks else 'stage7_bc_warmup',
            'sourcePolicy': 'teacher',
            'seed': args.seed,
            'valFraction': args.val_fraction,
            'customRatio': args.custom_ratio,
            'weakRatio': args.weak_ratio,
            'mirrorRatio': args.mirror_ratio,
            'focusDecks': focus_decks,
            'focusRatio': args.focus_ratio if focus_decks else None,
            'replayKlOnly': bool(args.replay_kl_only),
            'failureReportSources': [str(p) for p in (args.failure_reports or [])],
            'failureCorrectionGames': len(failure_episodes),
            'teacherFingerprint': teacher_fp,
            'stage7Decks': list(curriculum.custom.keys()),
            'newCardEpisodes': new_card_episodes,
            'dataset': dataset_stats,
            'encoder': encoder.metadata,
        })
        dataset_sha = saved_meta['datasetSha256']
        dataset_source = str(effective_ds_path)
        if args.collect_only:
            print(json.dumps({
                'mode': 'stage7_bc_dataset_saved',
                'datasetPath': str(effective_ds_path),
                'datasetSha256': dataset_sha,
                'dataset': dataset_stats,
            }, ensure_ascii=False), flush=True)
            return 0

    output.mkdir(parents=True, exist_ok=True)
    anchor_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    anchor_model = build_policy_network(encoder, init_cfg).to(device).eval()
    anchor_model.load_state_dict(anchor_state, strict=True)
    for p in anchor_model.parameters():
        p.requires_grad = False

    hyperparameters = {
        'plannedGames': args.games,
        'freezeEpochs': args.freeze_epochs,
        'freezeLr': args.freeze_lr,
        'freezeLrEnd': args.freeze_lr_end,
        'unfreezeEpochs': args.unfreeze_epochs,
        'unfreezeScope': args.unfreeze_scope,
        'unfreezeLr': args.unfreeze_lr,
        'unfreezeLrEnd': args.unfreeze_lr_end,
        'anchorKlCoef': args.anchor_kl_coef,
        'focusDecks': focus_decks,
        'focusRatio': args.focus_ratio,
        'replayKlOnly': bool(args.replay_kl_only),
        'replayKlCoef': args.replay_kl_coef,
        'failureReportSources': [d['path'] for d in failure_report_digests],
        'failureMode': args.failure_mode,
        'failureMaxGames': args.failure_max_games,
        'batchSize': args.batch_size,
        'valueCoef': args.value_coef,
        'weightDecay': args.weight_decay,
        'entropyCoef': args.entropy_coef,
        'seed': args.seed,
        'trainSeed': train_seed,
    }

    base_migration = dict(init_loaded.get('migration') or {})
    warmup_meta = {
        **base_migration,
        'warmupMode': 'stage7_targeted_bc_nudge' if focus_decks else 'stage7_frozen_backbone_bc',
        'warmupRunId': run_id,
        'warmupInitWeights': str(args.init_weights.expanduser().resolve()),
        'warmupInitModelSha256': init_model_sha,
        'warmupPlannedGames': args.games,
        'warmupGames': num_games,
        'warmupFreezeEpochs': args.freeze_epochs,
        'warmupUnfreezeEpochs': args.unfreeze_epochs,
        'warmupUnfreezeScope': args.unfreeze_scope,
        'warmupAnchorKlCoef': args.anchor_kl_coef,
        **({'focusDecks': focus_decks, 'focusRatio': args.focus_ratio, 'replayKlOnly': bool(args.replay_kl_only), 'replayKlCoef': args.replay_kl_coef} if focus_decks else {}),
        **({'failureReportDigests': failure_report_digests, 'failureMode': args.failure_mode, 'failureMaxGames': args.failure_max_games} if failure_report_digests else {}),
        'teacherFingerprint': teacher_fp,
        **({'datasetSha256': dataset_sha} if dataset_sha else {}),
    }

    if resume_state is None:
        atomic_json(output / 'manifest.json', {
            'mode': 'stage7_bc_warmup',
            'runId': run_id,
            'device': device,
            'initWeights': str(args.init_weights.expanduser().resolve()),
            'sourceCatalog': str(args.source_catalog),
            'datasetPath': dataset_source,
            'architecture': arch_info['architecture'],
            'architectureConfig': arch_info,
            'masks': {k: len(v) for k, v in masks.items()},
            'teacherFingerprint': teacher_fp,
            'dataset': dataset_stats,
            'newCardEpisodes': new_card_episodes,
            'hyperparameters': hyperparameters,
            'encoder': encoder.metadata,
            'config': cfg,
        })
        pre_val = _evaluate_stage7_val(
            model, val_samples, batch_size=args.batch_size, device=device, value_coef=args.value_coef,
            anchor_model=anchor_model, anchor_kl_coef=args.anchor_kl_coef, replay_kl_coef=args.replay_kl_coef,
        ) if val_samples else {}
        print(json.dumps({
            'mode': 'stage7_bc_baseline',
            'dataset': dataset_stats,
            'val': pre_val,
        }, ensure_ascii=False), flush=True)
    else:
        print(json.dumps({
            'mode': 'stage7_bc_resuming',
            'output': str(output),
            'phase': resume_state['phase'],
            'completedEpoch': resume_state['completedEpoch'],
            'phase1Done': resume_state['phase1Done'],
        }, ensure_ascii=False), flush=True)

    invariance = resume_state.get('phase1Invariance') if resume_state else None
    phase1_done = bool(resume_state['phase1Done']) if resume_state else (args.freeze_epochs == 0)

    def _save_resume(phase_name, completed_epoch, optimizer, best_metric, best_state, p1_done, p1_inv, p1_state):
        _atomic_torch_save(output / 'resume_state.pt', {
            'runId': run_id,
            'configPath': str(args.config.expanduser().resolve()),
            'initWeights': str(args.init_weights.expanduser().resolve()),
            'sourceCatalog': str(args.source_catalog.expanduser().resolve()),
            'datasetPath': dataset_source,
            'datasetSha256': dataset_sha,
            'hyperparameters': hyperparameters,
            'phase': phase_name,
            'completedEpoch': completed_epoch,
            'phase1Done': p1_done,
            'phase1Invariance': p1_inv,
            'phase1BestState': p1_state,
            'bestMetric': best_metric,
            'bestState': best_state,
            'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            'optimizer': optimizer.state_dict() if optimizer is not None else None,
        })

    def _make_epoch_cb(phase_name, p1_done_flag, p1_state_ref):
        def _cb(row, optimizer, best_metric, best_state):
            with (output / 'metrics.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            _save_resume(
                phase_name, row['epoch'], optimizer, best_metric, best_state,
                p1_done_flag, invariance, p1_state_ref,
            )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        return _cb

    # Save initial post-collection resume_state so even an immediate crash before epoch 1 skips re-collecting!
    if resume_state is None:
        _save_resume('phase1_frozen_new_cards' if args.freeze_epochs > 0 else 'phase2_gentle_unfreeze',
                     0, None, float('inf'), None, phase1_done, invariance, None)

    # Phase 1: Frozen backbone + old Stage-6 cards locked (0.0 drift guaranteed!)
    phase1_best_state = resume_state.get('phase1BestState') if resume_state else None
    if args.freeze_epochs > 0 and not phase1_done:
        p1_start = 1
        p1_opt = None
        p1_best_metric = None
        p1_best_state_in = None
        if resume_state and resume_state['phase'] == 'phase1_frozen_new_cards':
            model.load_state_dict(resume_state['model'], strict=True)
            p1_start = int(resume_state['completedEpoch']) + 1
            p1_opt = resume_state.get('optimizer')
            p1_best_metric = resume_state.get('bestMetric')
            p1_best_state_in = resume_state.get('bestState')
        _, phase1_best_state = _train_phase(
            model, train_samples, val_samples,
            phase_name='phase1_frozen_new_cards',
            epochs=args.freeze_epochs,
            batch_size=args.batch_size,
            learning_rate=args.freeze_lr,
            lr_end=args.freeze_lr_end,
            value_coef=0.0,
            weight_decay=args.weight_decay,
            entropy_coef=args.entropy_coef,
            max_grad_norm=1.0,
            device=device,
            shuffle_seed=train_seed,
            freeze_masks=masks,
            unfreeze_scope='new_cards_only',
            start_epoch=p1_start,
            resume_optimizer_state=p1_opt,
            resume_best_metric=p1_best_metric,
            resume_best_state=p1_best_state_in,
            on_epoch=_make_epoch_cb('phase1_frozen_new_cards', False, None),
        )
        if phase1_best_state is not None:
            model.load_state_dict(phase1_best_state, strict=True)
        invariance = verify_frozen_invariance(model, anchor_state, masks)
        phase1_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        phase1_info = {**warmup_meta, 'phase': 'phase1_frozen_new_cards', 'invariance': invariance}
        save_init_checkpoint(
            output / 'phase1-frozen-best.pt', phase1_best_state, encoder, init_cfg, arch_fp, phase1_info,
        )
        phase1_done = True
        _save_resume('phase2_gentle_unfreeze', 0, None, float('inf'), None, True, invariance, phase1_best_state)
        print(json.dumps({
            'mode': 'stage7_bc_phase1_done',
            'checkpoint': str(output / 'phase1-frozen-best.pt'),
            'invariance': invariance,
        }, ensure_ascii=False), flush=True)
    elif phase1_best_state is not None:
        model.load_state_dict(phase1_best_state, strict=True)

    # Phase 2: Gentle low-LR unfreeze (partial head+new cards by default, or full) with KL anchor toward Phase-1 model
    final_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if args.unfreeze_epochs > 0:
        anchor_ref = phase1_best_state if phase1_best_state is not None else anchor_state
        anchor_model.load_state_dict(anchor_ref, strict=True)
        p2_start = 1
        p2_opt = None
        p2_best_metric = None
        p2_best_state_in = None
        if resume_state and resume_state['phase'] == 'phase2_gentle_unfreeze' and int(resume_state['completedEpoch']) > 0:
            model.load_state_dict(resume_state['model'], strict=True)
            p2_start = int(resume_state['completedEpoch']) + 1
            p2_opt = resume_state.get('optimizer')
            p2_best_metric = resume_state.get('bestMetric')
            p2_best_state_in = resume_state.get('bestState')
        p2_value_coef = args.value_coef if args.unfreeze_scope == 'full' else 0.0
        _, phase2_best_state = _train_phase(
            model, train_samples, val_samples,
            phase_name='phase2_gentle_unfreeze',
            epochs=args.unfreeze_epochs,
            batch_size=args.batch_size,
            learning_rate=args.unfreeze_lr,
            lr_end=args.unfreeze_lr_end,
            value_coef=p2_value_coef,
            weight_decay=args.weight_decay,
            entropy_coef=args.entropy_coef,
            max_grad_norm=0.5,
            device=device,
            shuffle_seed=train_seed + 1000,
            freeze_masks=masks if args.unfreeze_scope == 'partial' else None,
            unfreeze_scope=args.unfreeze_scope,
            anchor_model=anchor_model,
            anchor_kl_coef=args.anchor_kl_coef,
            replay_kl_coef=args.replay_kl_coef,
            start_epoch=p2_start,
            resume_optimizer_state=p2_opt,
            resume_best_metric=p2_best_metric,
            resume_best_state=p2_best_state_in,
            on_epoch=_make_epoch_cb('phase2_gentle_unfreeze', True, phase1_best_state),
        )
        if phase2_best_state is not None:
            final_best_state = phase2_best_state
            model.load_state_dict(final_best_state, strict=True)

    final_info = {
        **warmup_meta,
        'phase': f'phase2_{args.unfreeze_scope}_unfreeze' if args.unfreeze_epochs > 0 else 'phase1_frozen_new_cards',
        **({'phase1Invariance': invariance} if invariance is not None else {}),
    }
    latest_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save_init_checkpoint(output / 'best.pt', final_best_state, encoder, init_cfg, arch_fp, final_info)
    save_init_checkpoint(output / 'latest.pt', latest_state, encoder, init_cfg, arch_fp, final_info)
    atomic_json(output / 'best.pt.json', final_info)

    print(json.dumps({
        'mode': 'stage7_bc_done',
        'output': str(output),
        'phase1Checkpoint': str(output / 'phase1-frozen-best.pt') if args.freeze_epochs > 0 else None,
        'bestCheckpoint': str(output / 'best.pt'),
        'latestCheckpoint': str(output / 'latest.pt'),
        'phase1Invariance': invariance,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
