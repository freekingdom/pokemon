"""Stage B1: Dual-Encoding Warm-Start Distillation (v1 R2 Teacher [v8] -> v2 Student [v9, tier_b_224]).

Zero-cheat, 100% pure engine self-play:
  1. Teacher (`models/ppo-stage7-latest.pt`, Encoder v8) plays parallel games across all 19 decks
     (11 presets + 8 custom decks) so EVERY card in the 239-card catalog gets rich warm-start coverage.
  2. At every decision step, the EXACT same live state + controller + GuardedSession history is encoded
     simultaneously by:
       - `Encoder(v8)` -> Teacher policy distribution `pi_T` + value `v_T`
       - `EncoderV9(memory=PublicMemoryTracker)` -> Student input (packed to `uint8` for low RAM/disk)
  3. Student (`EntityAttentionPolicyV2`, default `tier_b_224`) minimizes legal-masked
     `KL(pi_T || pi_S) + value_coef * MSE(v_S, (1 - mc_blend)*v_T + mc_blend*z_mc)` with cosine LR,
     AdamW, gradient clipping, and AMP bf16/fp16 on CUDA.
  4. Strict episode-level train/val split (zero state leakage across train & val).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.pokemon_env import ParallelPokemonEnv
from training.v2.architectures_v2 import (
    build_v2_policy,
    count_trainable_params,
    load_v2_policy_checkpoint,
    save_v2_policy_checkpoint,
)
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    DEFAULT_TIER,
    DEFAULT_V1_TEACHER,
    SIM_SESSION_DEFAULTS,
    V2Session,
    amp_autocast,
    atomic_write_json,
    load_deck_pool,
    load_v1_teacher,
    make_grad_scaler,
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
from training.rl.network import collate as collate_v8


@dataclass
class DistillSample:
    episode_id: int
    seat: int
    deck_id: str
    packed_v9: dict
    teacher_probs: np.ndarray     # float16 [K]
    teacher_value: float
    outcome_z: float              # +1 / -1 / 0
    terminated: bool = True


def _distill_value_target(s: DistillSample, mc_blend: float) -> float:
    """Only blend terminal MC outcome on terminated games; truncated games keep pure teacher_value!"""
    if not getattr(s, 'terminated', True):
        return float(s.teacher_value)
    return float((1.0 - mc_blend) * s.teacher_value + mc_blend * s.outcome_z)


def _sample_action_from_probs(probs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, temp: float) -> int:
    legal = np.flatnonzero(mask)
    if len(legal) <= 1:
        return int(legal[0]) if len(legal) == 1 else 0
    p = np.asarray(probs[legal], dtype=np.float64)
    p = np.maximum(p, 0.0)
    if temp <= 1e-4:
        return int(legal[int(np.argmax(p))])
    logits = np.log(np.maximum(p, 1e-12)) / float(temp)
    logits -= float(logits.max())
    w = np.exp(np.clip(logits, -40.0, 40.0))
    w_sum = float(w.sum())
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        return int(legal[int(np.argmax(p))])
    w /= w_sum
    return int(rng.choice(legal, p=w))


def collect_dual_encoding_dataset(
    *,
    teacher_path: Path | str,
    games: int = 1600,
    envs: int = 16,
    deck_spec: str = 'all19',
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
    device: str = 'auto',
    seed: int = 202601,
    explore_ratio: float = 0.30,
    explore_temp: float = 0.45,
    main_temp: float = 0.10,
    max_steps: int = 500,
    max_turns: int = 100,
    val_ratio: float = 0.10,
    keep_single_legal: bool = False,
) -> dict:
    """Collect packed dual-encoding (v8 Teacher -> v9 Student) samples from pure engine self-play."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    n_envs = max(1, min(int(envs), int(games)))
    deck_ids, deck_specs = load_deck_pool(deck_spec, custom_deck_file=custom_deck_file)
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed + 17)

    t0 = time.perf_counter()
    samples: list[DistillSample] = []
    completed = 0
    terminated_cnt = 0
    truncated_cnt = 0
    total_decisions = 0
    next_ep_id = 0
    started_games = 0

    with ParallelPokemonEnv(size=n_envs, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        teacher_net, v8_enc, _ = load_v1_teacher(teacher_path, catalog, dev)
        v9_enc = EncoderV9(catalog)

        slots = [None] * n_envs

        def _start_slot(slot_i: int):
            nonlocal next_ep_id, started_games
            if started_games >= games:
                slots[slot_i] = None
                return
            ep_id = next_ep_id
            next_ep_id += 1
            started_games += 1
            d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=0.25)
            ep_seed = int((seed * 1009 + ep_id * 7919 + 31) & 0x7fffffff)
            pkt = env.reset(seed=ep_seed, decks=[deck_specs[d0], deck_specs[d1]], first=rng_py.randrange(2), env_id=slot_i)
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            sessions = [
                V2Session(v9_enc, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(v9_enc, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]
            temp = explore_temp if rng_py.random() < explore_ratio else main_temp
            slots[slot_i] = {
                'ep_id': ep_id,
                'decks': (d0, d1),
                'pkt': pkt,
                'sessions': sessions,
                'temp': temp,
                'buf': [],  # (seat, deck_id, packed_v9, teacher_probs_f16, teacher_val)
            }

        for i in range(n_envs):
            _start_slot(i)

        while any(s is not None for s in slots):
            step_cmds: list[tuple[int, dict]] = []
            pending_meta: dict[int, tuple] = {}
            need_teacher = []  # (slot_i, seat, pkt, enc_v8, enc_v9)

            for i, sl in enumerate(slots):
                if sl is None:
                    continue
                pkt = sl['pkt']
                if pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None:
                    rewards = pkt.get('rewards') or [0.0, 0.0]
                    is_term_ep = bool(pkt.get('terminated'))
                    if is_term_ep:
                        terminated_cnt += 1
                    else:
                        truncated_cnt += 1
                    for seat_b, did_b, pv9_b, tp_b, tv_b in sl['buf']:
                        z = float(rewards[seat_b]) if is_term_ep else 0.0
                        samples.append(DistillSample(
                            episode_id=sl['ep_id'],
                            seat=seat_b,
                            deck_id=did_b,
                            packed_v9=pv9_b,
                            teacher_probs=tp_b,
                            teacher_value=tv_b,
                            outcome_z=z,
                            terminated=is_term_ep,
                        ))
                    completed += 1
                    if completed % max(1, min(100, games // 10 or 1)) == 0 or completed == games:
                        el = time.perf_counter() - t0
                        print(json.dumps({
                            'mode': 'b1_collect_progress',
                            'completed': completed,
                            'total': games,
                            'samples': len(samples),
                            'elapsedSeconds': round(el, 1),
                            'samplesPerSec': round(len(samples) / max(el, 1e-3), 1),
                        }, ensure_ascii=False), flush=True)
                    _start_slot(i)
                    continue

                seat = int(pkt['player'])
                sess = sl['sessions'][seat]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    step_cmds.append((i, forced))
                    pending_meta[i] = ('forced', seat, pkt)
                    continue

                enc_v9, fb = sess.prepare(pkt)
                if fb['stop']:
                    sl['pkt'] = env.truncate('policy_loop', env_id=i)
                    continue

                # Exact dual-encoding on identical packet + controller + history!
                enc_v8 = v8_enc.encode(pkt, sess.controller, sess.history)
                need_teacher.append((i, seat, pkt, enc_v8, enc_v9))

            if need_teacher:
                batch_v8 = collate_v8([row[3] for row in need_teacher], dev)
                with torch.no_grad():
                    with amp_autocast(dev, amp_dtype):
                        dist_t, val_t = teacher_net(batch_v8)
                    probs_np = dist_t.probs.float().detach().cpu().numpy()
                    vals_np = val_t.float().detach().cpu().tolist()

                for row_i, (slot_i, seat, pkt, enc_v8, enc_v9) in enumerate(need_teacher):
                    sl = slots[slot_i]
                    mask = np.asarray(enc_v9.mask, dtype=bool)
                    p = np.asarray(probs_np[row_i, :len(mask)], dtype=np.float64)
                    p[~mask] = 0.0
                    ps = float(p.sum())
                    if ps > 0.0:
                        p /= ps
                    else:
                        p[mask] = 1.0 / max(1, int(mask.sum()))
                    tv = float(vals_np[row_i])
                    total_decisions += 1
                    if keep_single_legal or int(mask.sum()) >= 2:
                        sl['buf'].append((
                            seat,
                            sl['decks'][seat],
                            pack_encoded_v9(enc_v9),
                            p.astype(np.float16),
                            tv,
                        ))
                    act_i = _sample_action_from_probs(p, mask, rng_np, sl['temp'])
                    sess = sl['sessions'][seat]
                    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, tv, capture_trace=False)
                    if sel is None:
                        sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        step_cmds.append((slot_i, sel))
                        pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr)

            if step_cmds:
                after_map = env.step_many(step_cmds)
                for slot_i, after in after_map.items():
                    sl = slots[slot_i]
                    meta = pending_meta[slot_i]
                    if meta[0] == 'forced':
                        sl['pkt'] = after
                        for s in sl['sessions']:
                            s.result(after)
                    else:
                        _, seat, p_before, ctrl, tok, sel, tr = meta
                        sl['pkt'], _ = sl['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                        sl['sessions'][1 - seat].result(sl['pkt'])

        # Strict non-overlapping train/val split (by episode_id whenever >=2 episodes)
        train_samples, val_samples, split_meta = split_train_val_non_overlapping(
            samples, val_ratio=val_ratio, seed=seed + 999
        )

        elapsed = time.perf_counter() - t0
        return {
            'catalog': catalog,
            'encoderMeta': v9_enc.metadata,
            'train': train_samples,
            'val': val_samples,
            'stats': {
                'games': completed,
                'terminated': terminated_cnt,
                'truncated': truncated_cnt,
                'totalDecisions': total_decisions,
                'trainSamples': len(train_samples),
                'valSamples': len(val_samples),
                **split_meta,
                'decksCovered': len({s.deck_id for s in samples}),
                'collectionSeconds': round(elapsed, 2),
                'seed': seed,
                'deckSpec': deck_spec,
            },
        }


def _evaluate_distill_split(model, samples: list[DistillSample], batch_size: int, device: str, amp_dtype) -> dict[str, float]:
    model.eval()
    total_kl = 0.0
    total_v_mse = 0.0
    total_ent = 0.0
    total_agree = 0
    total_n = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            encs = [unpack_encoded_v9(s.packed_v9) for s in chunk]
            batch = collate_v9(encs, device)
            max_k = batch['mask'].shape[1]
            t_probs = torch.zeros((len(chunk), max_k), dtype=torch.float32, device=device)
            t_vals = torch.tensor([s.teacher_value for s in chunk], dtype=torch.float32, device=device)
            for i, s in enumerate(chunk):
                k = len(s.teacher_probs)
                t_probs[i, :k] = torch.from_numpy(s.teacher_probs.astype(np.float32)).to(device)

            with amp_autocast(device, amp_dtype):
                dist, vals = model(batch)

            log_p_s = F.log_softmax(dist.logits.float(), dim=-1)
            p_t = t_probs.clamp(min=0.0)
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            log_p_t = torch.where(p_t > 1e-12, torch.log(p_t.clamp(min=1e-12)), torch.zeros_like(p_t))
            kl = torch.where(p_t > 1e-12, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t)).sum(dim=-1)
            v_mse = (vals.float() - t_vals) ** 2
            ent = dist.entropy().float()
            agree = (dist.logits.argmax(dim=-1) == p_t.argmax(dim=-1)).sum().item()

            n = len(chunk)
            total_kl += float(kl.sum().item())
            total_v_mse += float(v_mse.sum().item())
            total_ent += float(ent.sum().item())
            total_agree += int(agree)
            total_n += n

    denom = max(1, total_n)
    return {
        'samples': total_n,
        'kl': round(total_kl / denom, 5),
        'top1_agree': round(total_agree / denom, 5),
        'value_mse': round(total_v_mse / denom, 5),
        'entropy': round(total_ent / denom, 5),
    }


def train_distill_v2(
    dataset: dict,
    *,
    output_dir: Path | str,
    tier: str = DEFAULT_TIER,
    init_checkpoint: Path | str | None = None,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    weight_decay: float = 1e-4,
    value_coef: float = 0.25,
    mc_blend: float = 0.25,
    max_grad_norm: float = 1.0,
    device: str = 'auto',
    seed: int = 202601,
) -> dict:
    """Train `EntityAttentionPolicyV2` on dual-encoding dataset and save `best.pt`."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder_v9 = EncoderV9(dataset['catalog'])
    if init_checkpoint:
        model, _ = load_v2_policy_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
    else:
        model = build_v2_policy(encoder_v9, tier=tier).to(dev)

    train_samples: list[DistillSample] = dataset['train']
    val_samples: list[DistillSample] = dataset['val']
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = make_grad_scaler(amp_dtype)

    steps_per_epoch = max(1, math.ceil(len(train_samples) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))
    global_step = 0

    epoch0_val = _evaluate_distill_split(model, val_samples, batch_size, dev, amp_dtype)
    best_kl = float('inf')
    best_val = epoch0_val
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_samples)))
        random.shuffle(order)
        tr_kl_sum = 0.0
        tr_v_sum = 0.0
        tr_n = 0
        t_ep = time.perf_counter()

        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            chunk = [train_samples[j] for j in idxs]
            encs = [unpack_encoded_v9(s.packed_v9) for s in chunk]
            batch = collate_v9(encs, dev)
            max_k = batch['mask'].shape[1]
            t_probs = torch.zeros((len(chunk), max_k), dtype=torch.float32, device=dev)
            v_targets = torch.tensor(
                [_distill_value_target(s, mc_blend) for s in chunk],
                dtype=torch.float32, device=dev,
            )
            for i, s in enumerate(chunk):
                k = len(s.teacher_probs)
                t_probs[i, :k] = torch.from_numpy(s.teacher_probs.astype(np.float32)).to(dev)
            p_t = t_probs.clamp(min=0.0)
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            log_p_t = torch.where(p_t > 1e-12, torch.log(p_t.clamp(min=1e-12)), torch.zeros_like(p_t))

            # Cosine schedule with linear warmup
            global_step += 1
            if global_step <= warmup_steps:
                cur_lr = lr * (global_step / warmup_steps)
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg['lr'] = cur_lr

            opt.zero_grad(set_to_none=True)
            with amp_autocast(dev, amp_dtype):
                dist, vals = model(batch)
                log_p_s = F.log_softmax(dist.logits.float(), dim=-1)
                kl = torch.where(p_t > 1e-12, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t)).sum(dim=-1).mean()
                v_mse = F.mse_loss(vals.float(), v_targets)
                loss = kl + value_coef * v_mse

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

            n = len(chunk)
            tr_kl_sum += float(kl.item()) * n
            tr_v_sum += float(v_mse.item()) * n
            tr_n += n

        val_m = _evaluate_distill_split(model, val_samples, batch_size, dev, amp_dtype)
        row = {
            'epoch': ep,
            'train_kl': round(tr_kl_sum / max(1, tr_n), 5),
            'train_value_mse': round(tr_v_sum / max(1, tr_n), 5),
            'val': val_m,
            'lr': round(cur_lr, 7),
            'seconds': round(time.perf_counter() - t_ep, 1),
        }
        history.append(row)
        print(json.dumps({'mode': 'b1_distill_epoch', **row}, ensure_ascii=False), flush=True)

        save_v2_policy_checkpoint(
            out / 'latest.pt', model, encoder_v9, tier=tier,
            meta={'stage': 'b1_distill', 'epoch': ep, 'val': val_m},
        )
        if val_m['kl'] < best_kl:
            best_kl = val_m['kl']
            best_val = val_m
            save_v2_policy_checkpoint(
                out / 'best.pt', model, encoder_v9, tier=tier,
                meta={'stage': 'b1_distill', 'epoch': ep, 'val': val_m},
            )

    summary = {
        'mode': 'b1_distill_done',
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


def main():
    ap = argparse.ArgumentParser(description='Stage B1: Dual-Encoding Distillation (v8 R2 -> v9 Policy v2)')
    ap.add_argument('--teacher', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--tier', type=str, default=DEFAULT_TIER)
    ap.add_argument('--decks', type=str, default='all19')
    ap.add_argument('--games', type=int, default=1600)
    ap.add_argument('--envs', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-end', type=float, default=3e-5)
    ap.add_argument('--value-coef', type=float, default=0.25)
    ap.add_argument('--mc-blend', type=float, default=0.25)
    ap.add_argument('--explore-ratio', type=float, default=0.30)
    ap.add_argument('--explore-temp', type=float, default=0.45)
    ap.add_argument('--dataset-cache', type=str, default='')
    ap.add_argument('--init-checkpoint', type=str, default='')
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202601)
    args = ap.parse_args()

    cache_p = Path(args.dataset_cache) if args.dataset_cache else None
    if cache_p and cache_p.exists():
        dataset = torch.load(cache_p, map_location='cpu', weights_only=False)
    else:
        dataset = collect_dual_encoding_dataset(
            teacher_path=args.teacher,
            games=args.games,
            envs=args.envs,
            deck_spec=args.decks,
            device=args.device,
            seed=args.seed,
            explore_ratio=args.explore_ratio,
            explore_temp=args.explore_temp,
        )
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dataset, cache_p)

    train_distill_v2(
        dataset,
        output_dir=args.output,
        tier=args.tier,
        init_checkpoint=(args.init_checkpoint or None),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        value_coef=args.value_coef,
        mc_blend=args.mc_blend,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
