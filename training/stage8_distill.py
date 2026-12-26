"""Stage 8 Full Policy + Value Distillation from a 928k Stage 7 teacher into an expanded 2.22M student.

Distills:
- Complete masked legal action probability distributions KL(pi_teacher || pi_student)
  on BOTH root actions and multi-step choices across all 19 decks (11 presets + 8 custom);
- Hybrid value targets: (1 - value_mc_blend) * V_teacher + value_mc_blend * discounted_MC_return
  so the expanded student's critic starts well-calibrated across all 19 decks;
- Balanced first/second & seat0/seat1 sampling across all 19 decks, mixing deterministic and
  stochastic teacher self-play (plus optional u1300 / rule-teacher opponents for rich state coverage).
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time
import uuid

import numpy as np
import torch

from .pokemon_env import ParallelPokemonEnv, PokemonEnv
from .rl import guarded_stage7, stage7
from .rl.architectures import architecture_summary, build_policy_network
from .rl.checkpoint import atomic_json, load_checkpoint
from .rl.choices import ChoiceController
from .rl.config import load_config, resolve_device, validate_config
from .rl.deck_variants import variant_generator_fingerprint
from .rl.encoding import Encoded, Encoder
from .rl.network import collate
from .rl.self_play import _state_dict_sha256
from .rl.session import PolicySession
from .rl.stage8 import load_checkpoint_network
from .rl.teacher import TeacherClient

DISTILL_DATASET_VERSION = 1
DEFAULT_STAGE8_CONFIG = Path('training/configs/stage8-rlhf.json')
DEFAULT_U1300_REF = Path('models/stage7-u1300.pt')


@dataclass
class DistillSample:
    encoded: Encoded
    teacher_probs: np.ndarray  # float32 (num_candidates,) exact masked legal distribution
    teacher_action: int
    teacher_value: float
    mc_return: float
    has_mc: bool
    is_root: bool
    is_custom: bool
    deck_id: str
    transaction_id: str


def _distill_seed(seed, index):
    digest = hashlib.sha256(f's8-distill:{seed}:{index}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big') & 0x7fffffff


def stage8_distill_lineup(index, seed, curriculum, *, custom_ratio=0.45, mirror_ratio=0.15, stochastic_ratio=0.50):
    """Exact 50/50 first/second & seat0/seat1 balanced lineup across all 19 decks (11 presets + 8 custom)."""
    presets = list(curriculum.presets)
    customs = list(curriculum.custom.keys())
    all_ids = presets + customs

    is_custom_anchor = int(math.floor((index + 1) * custom_ratio + 1e-12)) > int(math.floor(index * custom_ratio + 1e-12))
    if is_custom_anchor:
        sub = int(math.floor(index * custom_ratio + 1e-12))
        primary = customs[sub % len(customs)]
        round_idx = sub // len(customs)
        bucket = 'custom'
    else:
        sub = index - int(math.floor(index * custom_ratio + 1e-12))
        primary = presets[sub % len(presets)]
        round_idx = sub // len(presets)
        bucket = 'preset'

    # Exact 50/50 seat0/seat1 and 50/50 first/second over every 4 rounds per deck!
    primary_seat = round_idx % 2
    primary_goes_first = ((round_idx // 2) % 2) == 0
    first = primary_seat if primary_goes_first else (1 - primary_seat)

    rng = random.Random(f's8-distill-opp:{seed}:{index}')
    is_mirror = rng.random() < mirror_ratio
    if is_mirror:
        opponent = primary
    else:
        others = [d for d in all_ids if d != primary]
        opponent = rng.choice(others)

    pair = [primary, opponent] if primary_seat == 0 else [opponent, primary]
    env_decks = [curriculum.custom.get(d, d) for d in pair]
    stochastic = rng.random() < stochastic_ratio
    opp_kind = 'u1300' if (rng.random() < 0.25) else 'teacher_model'
    spec = {
        'seed': _distill_seed(seed, index),
        'decks': pair,
        'primaryDeck': primary,
        'primarySeat': primary_seat,
        'first': first,
        'isMirror': is_mirror,
        'bucket': bucket,
        'stochastic': stochastic,
        'opponentKind': opp_kind,
    }
    return spec, env_decks


def _assign_mc_returns(records, reward, gamma, *, terminated):
    if not records:
        return records
    if not terminated:
        for r in records:
            r.mc_return = 0.0
            r.has_mc = False
        return records
    running = float(reward)
    prev_tx = None
    for r in reversed(records):
        if prev_tx is not None and r.transaction_id != prev_tx:
            running *= gamma
        r.mc_return = running
        r.has_mc = True
        prev_tx = r.transaction_id
    return records


@torch.no_grad()
def collect_distill_episodes(
    env, encoder, teacher_model, ref_model, cfg, curriculum, games, *,
    seed=82042, num_envs=1, device='cpu',
    custom_ratio=0.45, mirror_ratio=0.15, stochastic_ratio=0.50,
    on_progress=None, progress_every=0,
):
    """Collect parallel on-policy games labeled with the teacher model's full legal probability distributions & values."""
    if games < 1:
        raise ValueError('games must be >= 1')
    num_slots = max(1, min(num_envs, games))
    next_index = 0
    custom_set = set(curriculum.custom.keys())

    def open_slot(env_id):
        nonlocal next_index
        ep_index = next_index
        next_index += 1
        spec, env_decks = stage8_distill_lineup(
            ep_index, seed, curriculum,
            custom_ratio=custom_ratio, mirror_ratio=mirror_ratio, stochastic_ratio=stochastic_ratio,
        )
        if spec['opponentKind'] == 'u1300' and ref_model is None:
            spec['opponentKind'] = 'teacher_model'
        pkt = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        return {
            'index': ep_index,
            'spec': spec,
            'packet': pkt,
            'sessions': [
                guarded_stage7.GuardedAuditSession(encoder, cfg),
                guarded_stage7.GuardedAuditSession(encoder, cfg),
            ],
            'records': [[], []],
        }

    slots = {i: open_slot(i) for i in range(num_slots)}
    episodes = []

    while slots:
        forced_steps = []
        teacher_rows = []  # (env_id, seat, encoded, stochastic, label_seat)
        ref_rows = []      # (env_id, seat, encoded)

        for env_id, slot in list(slots.items()):
            p = slot['packet']
            seat = p['player']
            sess = slot['sessions'][seat]
            forced = sess.forced_request(p)
            if forced is not None:
                forced_steps.append((env_id, forced, None))
                continue
            enc_obs, fb = sess.prepare(p)
            if fb['stop']:
                pkt = env.truncate('policy_loop', env_id=env_id)
                slot['packet'] = pkt
                for s in slot['sessions']:
                    s.result(pkt)
                continue
            spec = slot['spec']
            is_ref_seat = (spec['opponentKind'] == 'u1300' and seat != spec['primarySeat'])
            if is_ref_seat:
                ref_rows.append((env_id, seat, enc_obs))
            else:
                teacher_rows.append((env_id, seat, enc_obs, spec['stochastic'], True))

        # Batched teacher forward pass: capture exact masked probs + critic value!
        if teacher_rows:
            batch = collate([row[2] for row in teacher_rows], device)
            dist, values = teacher_model(batch)
            probs_all = dist.probs.detach().cpu().numpy()
            vals_all = values.detach().cpu().tolist()
            # Sample or argmax per row
            det_acts = dist.probs.argmax(dim=-1).cpu().tolist()
            sto_acts = dist.sample().cpu().tolist()
            for idx_r, (env_id, seat, enc_obs, is_sto, label_seat) in enumerate(teacher_rows):
                slot = slots[env_id]
                p = slot['packet']
                sess = slot['sessions'][seat]
                n_cand = len(enc_obs.mask)
                p_vec = probs_all[idx_r, :n_cand].astype(np.float32, copy=True)
                # Renormalize strictly over legal mask to guarantee exact probability simplex
                legal = enc_obs.mask.astype(bool)
                p_vec[~legal] = 0.0
                s_sum = float(p_vec.sum())
                if s_sum > 0.0:
                    p_vec /= s_sum
                else:
                    p_vec[legal] = 1.0 / max(1, int(legal.sum()))
                t_act = int(det_acts[idx_r])
                play_act = int(sto_acts[idx_r]) if is_sto else t_act
                d = p['decision']
                tx = d['id'] if d['kind'] == 'action' else p['info'].get('engineActionId', d['id'])
                dk = slot['spec']['decks'][seat]
                if label_seat:
                    slot['records'][seat].append(DistillSample(
                        encoded=enc_obs,
                        teacher_probs=p_vec,
                        teacher_action=t_act,
                        teacher_value=float(vals_all[idx_r]),
                        mc_return=0.0,
                        has_mc=False,
                        is_root=(d['kind'] == 'action'),
                        is_custom=(dk in custom_set),
                        deck_id=dk,
                        transaction_id=str(tx),
                    ))
                ctrl, tok, sel, tr = sess.begin_step(p, play_act, {}, vals_all[idx_r], capture_trace=False)
                if sel is None:
                    slot['packet'], _ = sess.finish_step(p, ctrl, tok, None, p, tr)
                else:
                    forced_steps.append((env_id, sel, (seat, p, ctrl, tok, tr)))

        # Batched u1300 reference opponent pass (acts deterministically, not labeled)
        if ref_rows:
            batch = collate([row[2] for row in ref_rows], device)
            dist, values = ref_model(batch)
            det_acts = dist.probs.argmax(dim=-1).cpu().tolist()
            vals_all = values.detach().cpu().tolist()
            for idx_r, (env_id, seat, _) in enumerate(ref_rows):
                slot = slots[env_id]
                p = slot['packet']
                sess = slot['sessions'][seat]
                ctrl, tok, sel, tr = sess.begin_step(p, int(det_acts[idx_r]), {}, vals_all[idx_r], capture_trace=False)
                if sel is None:
                    slot['packet'], _ = sess.finish_step(p, ctrl, tok, None, p, tr)
                else:
                    forced_steps.append((env_id, sel, (seat, p, ctrl, tok, tr)))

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
                    seat, p_before, ctrl, tok, tr = pending
                    slot['packet'], _ = slot['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                    slot['sessions'][1 - seat].result(slot['packet'])
                else:
                    slot['packet'] = after
                    for s in slot['sessions']:
                        s.result(after)

        for env_id, slot in list(slots.items()):
            p = slot['packet']
            if p['decision'] is not None:
                continue
            ep_samples = []
            for seat in (0, 1):
                rew = p['rewards'][seat] if p['terminated'] else 0.0
                ep_samples.extend(_assign_mc_returns(
                    slot['records'][seat], rew, cfg['gamma'], terminated=p['terminated'],
                ))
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
                'samples': ep_samples,
            })
            if on_progress is not None and (
                len(episodes) == games or (progress_every > 0 and len(episodes) % progress_every == 0)
            ):
                on_progress(len(episodes), games)
            if next_index < games:
                slots[env_id] = open_slot(env_id)
            else:
                del slots[env_id]

    episodes.sort(key=lambda e: e['index'])
    return episodes


def _split_distill_episodes(episodes, val_fraction=0.10):
    if val_fraction <= 0.0 or len(episodes) < 2:
        train = [s for ep in episodes for s in ep['samples']]
        return train, []
    val_count = max(1, int(round(len(episodes) * val_fraction)))
    step = max(1, len(episodes) // val_count)
    val_idx = set(range(step - 1, len(episodes), step)[:val_count])
    train, val = [], []
    for i, ep in enumerate(episodes):
        (val if i in val_idx else train).extend(ep['samples'])
    return train, val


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


def _distill_batch_loss(model, chunk, device, *, value_coef=0.5, value_mc_blend=0.5):
    batch = collate([s.encoded for s in chunk], device)
    dist, value = model(batch)
    bsz, max_c = batch['mask'].shape
    t_probs = torch.zeros((bsz, max_c), dtype=torch.float32, device=device)
    for i, s in enumerate(chunk):
        n = len(s.teacher_probs)
        t_probs[i, :n] = torch.from_numpy(s.teacher_probs)
    p_t = t_probs.clamp_min(1e-8)
    p_s = dist.probs.clamp_min(1e-8)
    p_t_masked = torch.where(batch['mask'], t_probs, torch.zeros_like(p_t))
    # Exact KL(pi_teacher || pi_student) >= 0
    per_kl = (p_t_masked * (p_t.log() - p_s.log())).sum(dim=-1).clamp_min(0.0)
    kl_loss = per_kl.mean()

    t_val = torch.tensor([s.teacher_value for s in chunk], dtype=torch.float32, device=device)
    mc_val = torch.tensor([s.mc_return for s in chunk], dtype=torch.float32, device=device)
    has_mc = torch.tensor([s.has_mc for s in chunk], dtype=torch.bool, device=device)
    blend = float(value_mc_blend)
    v_target = torch.where(has_mc, (1.0 - blend) * t_val + blend * mc_val, t_val)
    value_loss = 0.5 * (value - v_target).square().mean()

    loss = kl_loss + value_coef * value_loss
    return loss, per_kl.detach(), value_loss.detach(), dist.probs.detach(), dist.entropy().detach()


@torch.no_grad()
def evaluate_distill(model, samples, *, batch_size=256, device='cpu', value_coef=0.5, value_mc_blend=0.5):
    if not samples:
        return {}
    was_training = model.training
    model.eval()
    total = root_n = choice_n = preset_n = custom_n = 0
    agree = root_agree = choice_agree = 0
    kl_sum = preset_kl_sum = custom_kl_sum = val_sum = ent_sum = 0.0
    try:
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            _, per_kl, vloss, probs, ent = _distill_batch_loss(
                model, chunk, device, value_coef=value_coef, value_mc_blend=value_mc_blend,
            )
            n = len(chunk)
            total += n
            kl_sum += float(per_kl.sum())
            val_sum += float(vloss) * n
            ent_sum += float(ent.sum())
            preds = probs.argmax(dim=-1).cpu().tolist()
            kl_list = per_kl.cpu().tolist()
            for s, pred, kl_i in zip(chunk, preds, kl_list):
                ok = int(pred == s.teacher_action)
                agree += ok
                if s.is_root:
                    root_n += 1
                    root_agree += ok
                else:
                    choice_n += 1
                    choice_agree += ok
                if s.is_custom:
                    custom_n += 1
                    custom_kl_sum += kl_i
                else:
                    preset_n += 1
                    preset_kl_sum += kl_i
    finally:
        model.train(was_training)
    return {
        'samples': total,
        'kl': kl_sum / total,
        'preset_kl': (preset_kl_sum / preset_n) if preset_n else None,
        'custom_kl': (custom_kl_sum / custom_n) if custom_n else None,
        'value_loss': val_sum / total,
        'loss': (kl_sum / total) + value_coef * (val_sum / total),
        'entropy': ent_sum / total,
        'top1_agree': agree / total,
        'root_agree': (root_agree / root_n) if root_n else None,
        'choice_agree': (choice_agree / choice_n) if choice_n else None,
    }


def train_distill(
    model, train_samples, val_samples, *,
    epochs=6, batch_size=256, lr=1e-3, lr_end=1e-4,
    value_coef=0.5, value_mc_blend=0.5, weight_decay=1e-4,
    max_grad_norm=1.0, device='cpu', seed=82042, on_epoch=None,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batches_per_epoch = max(1, (len(train_samples) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * batches_per_epoch)
    step_idx = 0
    best_metric = float('inf')
    best_state = None
    history = []
    t0 = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        gen = torch.Generator()
        gen.manual_seed(int(seed) + epoch * 9973)
        order = torch.randperm(len(train_samples), generator=gen).tolist()
        total = agree = root_n = root_agree = choice_n = choice_agree = 0
        kl_sum = val_sum = ent_sum = grad_sum = 0.0
        batches = 0
        current_lr = lr

        for offset in range(0, len(order), batch_size):
            if lr_end < lr:
                prog = step_idx / max(1, total_steps - 1)
                current_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
                for group in optimizer.param_groups:
                    group['lr'] = current_lr
            step_idx += 1
            chunk = [train_samples[i] for i in order[offset:offset + batch_size]]
            loss, per_kl, vloss, probs, ent = _distill_batch_loss(
                model, chunk, device, value_coef=value_coef, value_mc_blend=value_mc_blend,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite distillation loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True))
            optimizer.step()

            n = len(chunk)
            batches += 1
            total += n
            kl_sum += float(per_kl.sum())
            val_sum += float(vloss) * n
            ent_sum += float(ent.sum())
            grad_sum += gnorm
            preds = probs.argmax(dim=-1).cpu().tolist()
            for s, pred in zip(chunk, preds):
                ok = int(pred == s.teacher_action)
                agree += ok
                if s.is_root:
                    root_n += 1
                    root_agree += ok
                else:
                    choice_n += 1
                    choice_agree += ok

        train_metrics = {
            'samples': total,
            'kl': kl_sum / total,
            'value_loss': val_sum / total,
            'loss': (kl_sum / total) + value_coef * (val_sum / total),
            'entropy': ent_sum / total,
            'grad_norm': grad_sum / max(1, batches),
            'top1_agree': agree / total,
            'root_agree': (root_agree / root_n) if root_n else None,
            'choice_agree': (choice_agree / choice_n) if choice_n else None,
        }
        val_metrics = evaluate_distill(
            model, val_samples, batch_size=batch_size, device=device,
            value_coef=value_coef, value_mc_blend=value_mc_blend,
        ) if val_samples else {}
        metric = val_metrics['loss'] if val_metrics else train_metrics['loss']
        is_best = metric < best_metric
        if is_best:
            best_metric = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = {
            'epoch': epoch,
            'lr': current_lr,
            'elapsedSeconds': round(time.monotonic() - t0, 2),
            'train': train_metrics,
            'val': val_metrics,
            'isBest': is_best,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return history, best_state


def save_distilled_checkpoint(path, state_dict, encoder, cfg, arch_fp, distill_meta):
    clean_cfg = dict(cfg)
    clean_cfg.pop('stage7', None)
    payload = {
        'formatVersion': 5,
        'encoder': encoder.metadata,
        'config': clean_cfg,
        'model': state_dict,
        'architectureFingerprint': arch_fp,
        'migration': distill_meta,
        'initializationOnly': True,
        'progress': {'steps': 0, 'updates': 0},
    }
    if float((clean_cfg or {}).get('variant_ratio', 0.0) or 0.0) > 0.0:
        payload['variantGeneratorFingerprint'] = variant_generator_fingerprint()
    _atomic_torch_save(path, payload)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Stage 8 full policy+value distillation into expanded 2.22M student')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='validate teacher/student architectures, param counts, and encoding; no training')
    mode.add_argument('--train', action='store_true', help='collect teacher policy/value rollouts and distill into Stage 8 student')
    ap.add_argument('--config', type=Path, default=DEFAULT_STAGE8_CONFIG)
    ap.add_argument('--teacher-checkpoint', type=Path, required=True, help='928k Stage 7 teacher checkpoint (e.g. BC_r2/best.pt or latest.pt)')
    ap.add_argument('--ref-checkpoint', type=Path, default=DEFAULT_U1300_REF, help='optional u1300 opponent checkpoint for diverse rollout states')
    ap.add_argument('--output', type=Path, help='new output directory for distilled checkpoints and logs')
    ap.add_argument('--load-dataset', type=Path, help='optional pre-collected distillation dataset.pt')
    ap.add_argument('--games', type=int, default=800, help='distillation rollout games across all 19 decks (default: 800)')
    ap.add_argument('--custom-ratio', type=float, default=0.45)
    ap.add_argument('--mirror-ratio', type=float, default=0.15)
    ap.add_argument('--stochastic-ratio', type=float, default=0.50, help='fraction of games played with stochastic sampling for off-policy coverage')
    ap.add_argument('--val-fraction', type=float, default=0.10)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lr-end', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--value-mc-blend', type=float, default=0.5, help='blend between teacher value (0.0) and MC return (1.0)')
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=82042)
    ap.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'])
    ap.add_argument('--envs', type=int)
    ap.add_argument('--threads', type=int)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if 'stage7' not in cfg:
        raise ValueError(f'Config {args.config} is missing stage7 deck plan')
    if args.device:
        cfg['device'] = args.device
    if args.envs is not None:
        cfg['envs'] = args.envs
    if args.threads is not None:
        cfg['threads'] = args.threads
    validate_config(cfg)
    device = resolve_device(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        stage7.bind_plan(cfg, catalog)
        curriculum = stage7.Curriculum(cfg, catalog)

        teacher_model, teacher_ck = load_checkpoint_network(args.teacher_checkpoint, encoder, device)
        teacher_sha = _state_dict_sha256(teacher_ck['model'])
        teacher_params = sum(p.numel() for p in teacher_model.parameters())

        student = build_policy_network(encoder, cfg).to(device)
        student_params = sum(p.numel() for p in student.parameters())
        arch_info = architecture_summary(cfg)
        arch_fp = arch_info.get('architectureFingerprint')

        if args.check:
            pkt = env.reset(seed=args.seed, decks=[next(iter(curriculum.custom.values())), curriculum.presets[0]], first=0)
            enc_sample = encoder.encode(pkt, ChoiceController(pkt, allow_concede=False))
            teacher_model.act([enc_sample], device, deterministic=True)
            student.act([enc_sample], device, deterministic=True)
            print(json.dumps({
                'mode': 'stage8_distill_check',
                'optimizerCreated': False,
                'trainingStarted': False,
                'pythonArchitecture': platform.machine(),
                'torch': str(torch.__version__),
                'cudaAvailable': torch.cuda.is_available(),
                'device': device,
                'teacherCheckpoint': str(args.teacher_checkpoint.expanduser().resolve()),
                'teacherParams': teacher_params,
                'studentParams': student_params,
                'capacityMultiplier': round(student_params / max(1, teacher_params), 2),
                'studentArch': {k: cfg.get(k) for k in ('architecture', 'hidden', 'embedding', 'attn_dim', 'attn_heads', 'attn_layers')},
                'plannedGames': args.games,
                'epochs': args.epochs,
                'rulesFingerprint': encoder.metadata['rulesFingerprint'],
                'layoutFingerprint': encoder.metadata['layoutFingerprint'],
            }, ensure_ascii=False))
            return 0

    output = args.output.expanduser().resolve() if args.output else (
        Path(__file__).resolve().parents[2] / ('stage8-distill-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    )
    if output.exists():
        raise ValueError(f'Output directory already exists: {output}')

    ref_model = None
    if args.ref_checkpoint and args.ref_checkpoint.exists():
        ref_model, _ = load_checkpoint_network(args.ref_checkpoint, encoder, device)

    t0 = time.monotonic()
    if args.load_dataset:
        blob = torch.load(args.load_dataset, map_location='cpu', weights_only=False)
        if blob.get('version') != DISTILL_DATASET_VERSION or blob.get('encoder') != encoder.metadata:
            raise ValueError('Distillation dataset version or encoder mismatch')
        train_samples = blob['train']
        val_samples = blob['val']
        dataset_stats = dict(blob.get('dataset') or {})
        dataset_stats['loadedFrom'] = str(args.load_dataset.expanduser().resolve())
    else:
        num_envs = min(cfg['envs'], args.games)
        make_env = ParallelPokemonEnv if num_envs > 1 else PokemonEnv
        print(json.dumps({
            'mode': 'stage8_distill_collecting',
            'output': str(output),
            'device': device,
            'games': args.games,
            'envs': num_envs,
            'teacherParams': teacher_params,
            'studentParams': student_params,
        }), flush=True)
        with make_env(size=num_envs, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            def _on_prog(done, total):
                print(json.dumps({
                    'mode': 'stage8_distill_collecting_progress',
                    'completed': done,
                    'total': total,
                    'elapsedSeconds': round(time.monotonic() - t0, 1),
                }), flush=True)
            episodes = collect_distill_episodes(
                env, encoder, teacher_model, ref_model, cfg, curriculum, args.games,
                seed=args.seed, num_envs=num_envs, device=device,
                custom_ratio=args.custom_ratio, mirror_ratio=args.mirror_ratio,
                stochastic_ratio=args.stochastic_ratio,
                on_progress=_on_prog,
                progress_every=max(50, args.games // 8) if args.games >= 50 else 0,
            )
        train_samples, val_samples = _split_distill_episodes(episodes, val_fraction=args.val_fraction)
        deck_counts = Counter(s.deck_id for s in train_samples)
        dataset_stats = {
            'games': len(episodes),
            'terminated': sum(e['terminated'] for e in episodes),
            'truncated': sum(e['truncated'] for e in episodes),
            'totalSamples': len(train_samples) + len(val_samples),
            'trainSamples': len(train_samples),
            'valSamples': len(val_samples),
            'rootTrainSamples': sum(1 for s in train_samples if s.is_root),
            'choiceTrainSamples': sum(1 for s in train_samples if not s.is_root),
            'decksCovered': len(deck_counts),
            'collectionSeconds': round(time.monotonic() - t0, 2),
        }
        del episodes

    output.mkdir(parents=True, exist_ok=True)
    if not args.load_dataset:
        _atomic_torch_save(output / 'dataset.pt', {
            'version': DISTILL_DATASET_VERSION,
            'encoder': encoder.metadata,
            'teacherSha256': teacher_sha,
            'dataset': dataset_stats,
            'train': train_samples,
            'val': val_samples,
        })

    metrics_path = output / 'metrics.jsonl'
    def _log_epoch(row):
        with metrics_path.open('a', encoding='utf8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)

    history, best_state = train_distill(
        student, train_samples, val_samples,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lr_end=args.lr_end,
        value_coef=args.value_coef, value_mc_blend=args.value_mc_blend,
        weight_decay=args.weight_decay, device=device, seed=args.seed,
        on_epoch=_log_epoch,
    )

    run_id = uuid.uuid4().hex
    distill_meta = {
        'warmupMode': 'stage8_policy_value_distill',
        'warmupRunId': run_id,
        'warmupInitWeights': str(args.teacher_checkpoint.expanduser().resolve()),
        'distillTeacherWeights': str(args.teacher_checkpoint.expanduser().resolve()),
        'distillTeacherSha256': teacher_sha,
        'distillTeacherParams': teacher_params,
        'distillStudentParams': student_params,
        'distillGames': dataset_stats.get('games', args.games),
        'distillEpochs': args.epochs,
        'distillValueMcBlend': args.value_mc_blend,
    }
    save_distilled_checkpoint(output / 'best.pt', best_state, encoder, cfg, arch_fp, distill_meta)
    final_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    save_distilled_checkpoint(output / 'latest.pt', final_state, encoder, cfg, arch_fp, distill_meta)
    atomic_json(output / 'manifest.json', {
        'mode': 'stage8_policy_value_distill',
        'runId': run_id,
        'config': str(args.config),
        'teacherCheckpoint': str(args.teacher_checkpoint.expanduser().resolve()),
        'teacherSha256': teacher_sha,
        'teacherParams': teacher_params,
        'studentParams': student_params,
        'studentArch': {k: cfg.get(k) for k in ('architecture', 'hidden', 'embedding', 'attn_dim', 'attn_heads', 'attn_layers')},
        'dataset': dataset_stats,
        'bestVal': min((r['val'] for r in history if r.get('val')), key=lambda v: v['loss'], default=None),
        'encoder': encoder.metadata,
    })
    print(json.dumps({
        'mode': 'stage8_distill_done',
        'output': str(output),
        'bestCheckpoint': str(output / 'best.pt'),
        'studentParams': student_params,
        'dataset': dataset_stats,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
