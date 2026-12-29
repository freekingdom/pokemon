"""Stage B2: Pure Self-Play PPO v2 for `EntityAttentionPolicyV2` (Encoder v9, `tier_b_224`).

Key design guarantees:
  1. 100% pure engine self-play across all 19 decks (11 presets + 8 custom) with zero human data
     and zero hardcoded card rewards (pure terminal win/loss + loop/repeat-cancel hygiene).
  2. Warm-starts from Stage B1 `best.pt` and maintains a frozen B1 KL anchor (`anchor_kl_coef`)
     to prevent catastrophic forgetting of choice/card fluency during RL exploration.
  3. Diverse league opponents: latest self-play + ring buffer of historical v2 snapshots +
     optional frozen v1 `R2` (`Encoder v8`) anchor so v2 continuously trains against & tracks
     win rate over v1 directly!
  4. Strict per-episode `V2Session` (`PublicMemoryTracker` + `GuardedSession`) isolation.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.pokemon_env import ParallelPokemonEnv
from training.rl.choices import ChoiceController
from training.rl.network import collate as collate_v8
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
)
from training.v2.encoding_v9 import (
    EncoderV9,
    collate_v9,
    pack_encoded_v9,
    unpack_encoded_v9,
)


def _settle_slot_if_done(sl: dict, finished_segments: list, recent_wins_all, recent_wins_v1) -> bool:
    """Settle a terminated/truncated slot's final reward & `done=True` onto its episode segment(s).

    Supports BOTH dual-seat self-play (`ep_steps = [[], []]`) and legacy single-list `ep_steps`.
    Called BOTH inside the rollout loop AND immediately before rollout-boundary bootstrap so a game
    terminating on the exact final step of a rollout NEVER loses its +1/-1 terminal reward!
    """
    pkt_s = sl['pkt']
    if not (pkt_s.get('terminated') or pkt_s.get('truncated') or pkt_s.get('decision') is None):
        return False
    ls = sl['learner_seat']
    rewards = pkt_s.get('rewards') or [0.0, 0.0]
    is_term = bool(pkt_s.get('terminated'))
    reason = (pkt_s.get('info') or {}).get('truncationReason', '')
    if is_term:
        r_ls = float(rewards[ls])
        won = 1.0 if r_ls > 0.5 else (0.5 if r_ls == 0.0 else 0.0)
        recent_wins_all.append(won)
        if sl['opp_kind'] == 'v1':
            recent_wins_v1.append(won)

    ep_steps = sl['ep_steps']
    if isinstance(ep_steps, list) and len(ep_steps) == 2 and isinstance(ep_steps[0], list) and isinstance(ep_steps[1], list):
        for s_idx in (0, 1):
            seg = ep_steps[s_idx]
            if not seg:
                continue
            final_r = float(rewards[s_idx]) if is_term else (
                -1.0 if (reason == 'policy_loop' and pkt_s.get('player') == s_idx) else 0.0
            )
            seg[-1]['reward'] += final_r
            seg[-1]['done'] = True
            finished_segments.append((seg, 0.0))
            ep_steps[s_idx] = []
    elif ep_steps:
        final_r = float(rewards[ls]) if is_term else (
            -1.0 if (reason == 'policy_loop' and pkt_s.get('player') == ls) else 0.0
        )
        ep_steps[-1]['reward'] += final_r
        ep_steps[-1]['done'] = True
        finished_segments.append((ep_steps, 0.0))
        sl['ep_steps'] = []
    return True


def _should_update_best_checkpoint(
    v1_games: int,
    wr_v1: float | None,
    best_v1_wr: float,
    *,
    min_games: int = 20,
) -> tuple[bool, float]:
    """Never lock `best.pt` on Update 1 with a synthetic 0.50 baseline!

    - Before `min_games` real v1 league games accumulate: keep `best.pt` synced with `latest.pt`
      and keep `best_v1_wr = -1.0` (uninitialized).
    - Once `v1_games >= min_games`: initialize `best_v1_wr` from the real measured win rate and
      update `best.pt` whenever `wr_v1 >= best_v1_wr`.
    """
    if v1_games < min_games or wr_v1 is None:
        return True, -1.0
    if best_v1_wr < 0.0 or float(wr_v1) >= float(best_v1_wr):
        return True, float(wr_v1)
    return False, float(best_v1_wr)


def _compute_gae(rewards, values, dones, next_value: float, gamma: float, gae_lambda: float):
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        if dones[t]:
            next_v = 0.0
            last_gae = 0.0
        else:
            next_v = next_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v - values[t]
        last_gae = delta + gamma * gae_lambda * last_gae
        adv[t] = last_gae
    returns = adv + np.asarray(values, dtype=np.float32)
    return adv, returns


def _legal_reverse_kl(cur_logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Analytical reverse KL `sum_{a in legal} pi(a) * (log pi(a) - log pi_ref(a))`."""
    cur_l = cur_logits.float().masked_fill(~mask, -1e9)
    ref_l = ref_logits.float().masked_fill(~mask, -1e9)
    log_p = F.log_softmax(cur_l, dim=-1)
    log_q = F.log_softmax(ref_l, dim=-1)
    p = torch.exp(log_p)
    kl = torch.where(mask, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)
    return kl.clamp(min=0.0)


def run_ppo_v2(
    *,
    init_checkpoint: Path | str,
    output_dir: Path | str,
    tier: str = DEFAULT_TIER,
    v1_anchor_path: Path | str | None = DEFAULT_V1_TEACHER,
    decks: str = 'all19',
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
    envs: int = 32,
    total_steps: int = 3_000_000,
    rollout_steps: int = 4096,
    epochs: int = 3,
    minibatch_size: int = 256,
    lr: float = 4e-5,
    lr_end: float = 8e-6,
    critic_warmup_steps: int = 50_000,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_ratio: float = 0.15,
    entropy_coef: float = 0.008,
    entropy_coef_end: float = 0.002,
    value_coef: float = 0.5,
    anchor_kl_coef: float = 0.025,
    target_kl: float = 0.025,
    max_grad_norm: float = 0.5,
    self_play_ratio: float = 0.55,
    snapshot_ratio: float = 0.25,
    v1_ratio: float = 0.20,
    snapshot_every: int = 15,
    checkpoint_every: int = 20,
    max_steps: int = 550,
    max_turns: int = 100,
    device: str = 'auto',
    seed: int = 202602,
) -> dict:
    """Run Stage B2 pure self-play PPO v2 with league opponents & frozen B1 KL anchor."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    rng_py = random.Random(seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'updates').mkdir(parents=True, exist_ok=True)

    deck_ids, deck_specs = load_deck_pool(decks, custom_deck_file=custom_deck_file)
    n_envs = max(1, int(envs))

    with ParallelPokemonEnv(size=n_envs, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        encoder_v9 = EncoderV9(catalog)
        model, init_meta = load_v2_policy_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
        tier_eff = str(init_meta.get('tier') or tier)
        model.train()

        # Frozen B1 anchor for KL regularization
        anchor_model = copy.deepcopy(model).eval().requires_grad_(False)

        # Optional frozen v1 R2 opponent (dual-encoder league!)
        v1_net, v8_enc = None, None
        if v1_anchor_path and Path(v1_anchor_path).exists() and v1_ratio > 0.0:
            v1_net, v8_enc, _ = load_v1_teacher(v1_anchor_path, catalog, dev)

        # Historical v2 snapshot ring buffer (CPU state_dicts, lazy-loaded onto `opp_snap_model`)
        snap_pool: deque[dict] = deque(maxlen=8)
        snap_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        opp_snap_model = copy.deepcopy(model).eval().requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scaler = make_grad_scaler(amp_dtype)

        slots = [None] * n_envs
        ep_counter = 0
        recent_wins_all: deque[float] = deque(maxlen=200)
        recent_wins_v1: deque[float] = deque(maxlen=100)
        best_v1_wr = -1.0

        def _pick_opp_kind() -> str:
            r = rng_py.random()
            w_self = self_play_ratio
            w_snap = snapshot_ratio if len(snap_pool) > 0 else 0.0
            w_v1 = v1_ratio if v1_net is not None else 0.0
            tot = max(1e-9, w_self + w_snap + w_v1)
            r *= tot
            if r < w_self:
                return 'self'
            if r < w_self + w_snap:
                return 'snapshot'
            return 'v1'

        def _reset_slot(slot_i: int):
            nonlocal ep_counter
            ep_counter += 1
            d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=0.25)
            learner_seat = rng_py.randrange(2)
            opp_kind = _pick_opp_kind()
            ep_seed = int((seed * 131 + ep_counter * 7919 + 17) & 0x7fffffff)
            pkt = env.reset(seed=ep_seed, decks=[deck_specs[d0], deck_specs[d1]], first=rng_py.randrange(2), env_id=slot_i)
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            sessions = [
                V2Session(encoder_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(encoder_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]
            slots[slot_i] = {
                'ep_id': ep_counter,
                'decks': (d0, d1),
                'learner_seat': learner_seat,
                'opp_kind': opp_kind,
                'pkt': pkt,
                'sessions': sessions,
                'ep_steps': [[], []],  # dual-seat buffers: self-play collects BOTH seats (1.55x faster, unbiased!)
                'last_cancel_count': 0,
            }

        for i in range(n_envs):
            _reset_slot(i)

        total_collected = 0
        update_idx = 0
        t_start = time.perf_counter()
        history = []

        while total_collected < total_steps:
            update_idx += 1
            t_upd = time.perf_counter()
            model.eval()
            # Refresh one snapshot model per rollout for fast batched opponent inference
            if snap_pool:
                snap_sd = rng_py.choice(list(snap_pool))
                opp_snap_model.load_state_dict(snap_sd, strict=True)
                opp_snap_model.eval()

            # Rollout buffers (per-slot segments flushed at episode end or rollout end)
            finished_segments = []  # list of (packed_encs, actions, logps, values, rewards, dones, next_v)
            steps_this_rollout = 0
            ep_completed_this_rollout = 0
            loop_truncs = 0

            def _settle_terminal_slot(slot_idx: int) -> bool:
                """Settle terminal/truncated episode reward & `done=True`, then reset slot."""
                nonlocal ep_completed_this_rollout
                if not _settle_slot_if_done(slots[slot_idx], finished_segments, recent_wins_all, recent_wins_v1):
                    return False
                ep_completed_this_rollout += 1
                _reset_slot(slot_idx)
                return True

            while steps_this_rollout < rollout_steps:
                step_cmds = []
                pending_meta = {}
                need_learner = []   # (slot_i, seat, pkt, enc_v9)
                need_snap = []      # (slot_i, seat, pkt, enc_v9)
                need_v1 = []        # (slot_i, seat, pkt, enc_v8)

                for i, sl in enumerate(slots):
                    if _settle_terminal_slot(i):
                        continue
                    pkt = sl['pkt']

                    seat = int(pkt['player'])
                    sess = sl['sessions'][seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        step_cmds.append((i, forced))
                        pending_meta[i] = ('forced', seat, pkt)
                        continue

                    enc_v9, fb = sess.prepare(pkt)
                    if fb['stop']:
                        loop_truncs += 1
                        sl['pkt'] = env.truncate('policy_loop', env_id=i)
                        continue

                    if seat == sl['learner_seat'] or sl['opp_kind'] == 'self':
                        need_learner.append((i, seat, pkt, enc_v9))
                    elif sl['opp_kind'] == 'snapshot':
                        need_snap.append((i, seat, pkt, enc_v9))
                    else:
                        enc_v8 = v8_enc.encode(pkt, sess.controller, sess.history)
                        need_v1.append((i, seat, pkt, enc_v8))

                # 1. Batched learner / self-play inference
                if need_learner:
                    b_v9 = collate_v9([r[3] for r in need_learner], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist, vals = model(b_v9)
                        acts = dist.sample()
                        logps = dist.log_prob(acts).float().cpu().tolist()
                        acts_l = acts.cpu().tolist()
                        vals_l = vals.float().cpu().tolist()

                    for row_i, (slot_i, seat, pkt, enc_v9) in enumerate(need_learner):
                        sl = slots[slot_i]
                        act_i = int(acts_l[row_i])
                        lp_f = float(logps[row_i])
                        val_f = float(vals_l[row_i])
                        sess = sl['sessions'][seat]
                        ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
                        # On self-play games, BOTH seats are 100% on-policy -> collect both seats for ~1.55x throughput!
                        if seat == sl['learner_seat'] or sl['opp_kind'] == 'self':
                            sl['ep_steps'][seat].append({
                                'packed': pack_encoded_v9(enc_v9),
                                'action': act_i,
                                'logp': lp_f,
                                'value': val_f,
                                'reward': 0.0,
                                'done': False,
                            })
                            steps_this_rollout += 1
                        if sel is None:
                            sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                        else:
                            step_cmds.append((slot_i, sel))
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr)

                # 2. Batched historical v2 snapshot opponent inference
                if need_snap:
                    b_s = collate_v9([r[3] for r in need_snap], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist_s, vals_s = opp_snap_model(b_s)
                        acts_s = dist_s.sample().cpu().tolist()
                        vals_sl = vals_s.float().cpu().tolist()
                    for row_i, (slot_i, seat, pkt, _enc) in enumerate(need_snap):
                        sl = slots[slot_i]
                        sess = sl['sessions'][seat]
                        ctrl, tok, sel, tr = sess.begin_step(pkt, int(acts_s[row_i]), {}, float(vals_sl[row_i]), capture_trace=False)
                        if sel is None:
                            sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                        else:
                            step_cmds.append((slot_i, sel))
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr)

                # 3. Batched frozen v1 (Encoder v8) opponent inference
                if need_v1 and v1_net is not None:
                    b_v8 = collate_v8([r[3] for r in need_v1], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist_1, vals_1 = v1_net(b_v8)
                        acts_1 = dist_1.sample().cpu().tolist()
                        vals_1l = vals_1.float().cpu().tolist()
                    for row_i, (slot_i, seat, pkt, _enc) in enumerate(need_v1):
                        sl = slots[slot_i]
                        sess = sl['sessions'][seat]
                        ctrl, tok, sel, tr = sess.begin_step(pkt, int(acts_1[row_i]), {}, float(vals_1l[row_i]), capture_trace=False)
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
                            # Gentle repeat-cancel hygiene penalty on collected seat(s)
                            if (seat == sl['learner_seat'] or sl['opp_kind'] == 'self') and sl['ep_steps'][seat]:
                                last_r = (sl['pkt'].get('info') or {}).get('lastActionResult') or {}
                                if last_r.get('status') == 'cancelled' and last_r.get('seat') == seat:
                                    sl['ep_steps'][seat][-1]['reward'] -= 0.04

            # First settle any episodes that terminated/truncated on the final step of this rollout
            # so their terminal +1/-1 reward and done=True are NEVER dropped at the rollout boundary!
            for i in range(len(slots)):
                _settle_terminal_slot(i)

            # Bootstrap genuinely unfinished learner segments at rollout boundary (supports dual-seat self-play!)
            for sl in slots:
                if not sl['ep_steps'][0] and not sl['ep_steps'][1]:
                    continue
                pkt = sl['pkt']
                v_val = 0.0
                act_seat = None
                if not (pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None):
                    act_seat = int(pkt['player'])
                    sess = sl['sessions'][act_seat]
                    # Read-only encode at rollout boundary so we NEVER mutate sess.history / loop counters!
                    enc_b = encoder_v9.encode(
                        pkt, ChoiceController(pkt, allow_concede=False), sess.history, memory=sess.memory
                    )
                    with torch.no_grad():
                        _, v_b = model(collate_v9([enc_b], dev))
                    v_val = float(v_b.float().item())
                for s_idx in (0, 1):
                    if not sl['ep_steps'][s_idx]:
                        continue
                    boot_v = (v_val if act_seat == s_idx else -v_val) if act_seat is not None else 0.0
                    finished_segments.append((sl['ep_steps'][s_idx], boot_v))
                    sl['ep_steps'][s_idx] = []

            # Flatten GAE targets
            flat_packed = []
            flat_actions = []
            flat_old_logps = []
            flat_adv = []
            flat_ret = []
            for seg, next_v in finished_segments:
                rews = [x['reward'] for x in seg]
                vals = [x['value'] for x in seg]
                dones = [x['done'] for x in seg]
                adv, ret = _compute_gae(rews, vals, dones, next_v, gamma, gae_lambda)
                for x, a, r in zip(seg, adv, ret):
                    flat_packed.append(x['packed'])
                    flat_actions.append(x['action'])
                    flat_old_logps.append(x['logp'])
                    flat_adv.append(float(a))
                    flat_ret.append(float(r))

            n_samples = len(flat_packed)
            total_collected += n_samples
            if n_samples == 0:
                continue

            adv_np = np.asarray(flat_adv, dtype=np.float32)
            adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
            ret_np = np.clip(np.asarray(flat_ret, dtype=np.float32), -1.5, 1.5)
            act_np = np.asarray(flat_actions, dtype=np.int64)
            old_lp_np = np.asarray(flat_old_logps, dtype=np.float32)

            # Schedule LR & entropy coef
            prog = min(1.0, total_collected / max(1, total_steps))
            cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
            cur_ent = entropy_coef_end + (entropy_coef - entropy_coef_end) * (1.0 - prog)
            critic_only = total_collected <= critic_warmup_steps
            for pg in opt.param_groups:
                pg['lr'] = cur_lr

            model.train()
            pg_losses, v_losses, ent_vals, kl_vals, anchor_kls = [], [], [], [], []
            early_stopped = False

            for _ep in range(epochs):
                order = np.random.permutation(n_samples)
                for start in range(0, n_samples, minibatch_size):
                    mb = order[start:start + minibatch_size]
                    encs = [unpack_encoded_v9(flat_packed[j]) for j in mb]
                    batch = collate_v9(encs, dev)
                    mb_act = torch.from_numpy(act_np[mb]).to(dev)
                    mb_old_lp = torch.from_numpy(old_lp_np[mb]).to(dev)
                    mb_adv = torch.from_numpy(adv_np[mb]).to(dev)
                    mb_ret = torch.from_numpy(ret_np[mb]).to(dev)

                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            ref_dist, _ = anchor_model(batch)

                    opt.zero_grad(set_to_none=True)
                    with amp_autocast(dev, amp_dtype):
                        dist, vals = model(batch)
                        new_lp = dist.log_prob(mb_act).float()
                        ratio = torch.exp((new_lp - mb_old_lp).clamp(-10.0, 10.0))
                        s1 = ratio * mb_adv
                        s2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
                        pg_loss = -torch.min(s1, s2).mean()
                        v_loss = F.mse_loss(vals.float(), mb_ret)
                        ent = dist.entropy().float().mean()
                        a_kl = _legal_reverse_kl(dist.logits, ref_dist.logits, batch['mask']).mean()
                        loss = (value_coef * v_loss) if critic_only else (
                            pg_loss + value_coef * v_loss - cur_ent * ent + anchor_kl_coef * a_kl
                        )

                    approx_kl = float((mb_old_lp - new_lp).mean().item())
                    if not critic_only and target_kl > 0 and approx_kl > 1.5 * target_kl:
                        early_stopped = True
                        break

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

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    ent_vals.append(float(ent.item()))
                    kl_vals.append(approx_kl)
                    anchor_kls.append(float(a_kl.item()))
                if early_stopped:
                    break

            wr_all = float(np.mean(recent_wins_all)) if recent_wins_all else None
            wr_v1 = float(np.mean(recent_wins_v1)) if recent_wins_v1 else None
            upd_sec = time.perf_counter() - t_upd
            row = {
                'mode': 'b2_ppo_update',
                'update': update_idx,
                'steps': total_collected,
                'totalSteps': total_steps,
                'batchSteps': n_samples,
                'episodes': ep_completed_this_rollout,
                'loopTruncs': loop_truncs,
                'criticOnly': critic_only,
                'pgLoss': round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
                'vLoss': round(float(np.mean(v_losses)) if v_losses else 0.0, 5),
                'entropy': round(float(np.mean(ent_vals)) if ent_vals else 0.0, 4),
                'approxKl': round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
                'anchorKl': round(float(np.mean(anchor_kls)) if anchor_kls else 0.0, 5),
                'wrAll': round(wr_all, 4) if wr_all is not None else None,
                'wrVsV1': round(wr_v1, 4) if wr_v1 is not None else None,
                'v1Games': len(recent_wins_v1),
                'lr': round(cur_lr, 7),
                'stepsPerSec': round(n_samples / max(upd_sec, 1e-3), 1),
            }
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            if update_idx % max(1, snapshot_every) == 0:
                snap_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            save_v2_policy_checkpoint(
                out / 'latest.pt', model, encoder_v9, tier=tier_eff,
                meta={'stage': 'b2_ppo', 'update': update_idx, 'steps': total_collected, 'wrVsV1': wr_v1, 'v1Games': len(recent_wins_v1)},
            )
            if update_idx % max(1, checkpoint_every) == 0 or total_collected >= total_steps:
                save_v2_policy_checkpoint(
                    out / 'updates' / f'u{update_idx:04d}.pt', model, encoder_v9, tier=tier_eff,
                    meta={'stage': 'b2_ppo', 'update': update_idx, 'steps': total_collected, 'wrVsV1': wr_v1, 'v1Games': len(recent_wins_v1)},
                )
            should_save_best, best_v1_wr = _should_update_best_checkpoint(
                len(recent_wins_v1), wr_v1, best_v1_wr, min_games=20,
            )
            if should_save_best:
                save_v2_policy_checkpoint(
                    out / 'best.pt', model, encoder_v9, tier=tier_eff,
                    meta={'stage': 'b2_ppo', 'update': update_idx, 'steps': total_collected, 'wrVsV1': wr_v1, 'v1Games': len(recent_wins_v1)},
                )

        summary = {
            'mode': 'b2_ppo_done',
            'tier': tier_eff,
            'policyParams': count_trainable_params(model),
            'totalSteps': total_collected,
            'updates': update_idx,
            'elapsedSeconds': round(time.perf_counter() - t_start, 1),
            'bestCheckpoint': str(out / 'best.pt'),
            'latestCheckpoint': str(out / 'latest.pt'),
            'finalWrAll': round(float(np.mean(recent_wins_all)), 4) if recent_wins_all else None,
            'finalWrVsV1': round(float(np.mean(recent_wins_v1)), 4) if recent_wins_v1 else None,
            'finalV1Games': len(recent_wins_v1),
            'bestMeasuredWrVsV1': round(best_v1_wr, 4) if best_v1_wr >= 0.0 else None,
            'historyTail': history[-20:],
        }
        atomic_write_json(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def main():
    ap = argparse.ArgumentParser(description='Stage B2: Pure Self-Play PPO v2 (Encoder v9)')
    ap.add_argument('--init-checkpoint', type=str, required=True)
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--tier', type=str, default=DEFAULT_TIER)
    ap.add_argument('--v1-anchor', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--decks', type=str, default='all19')
    ap.add_argument('--envs', type=int, default=32)
    ap.add_argument('--total-steps', type=int, default=3_000_000)
    ap.add_argument('--rollout-steps', type=int, default=4096)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--minibatch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=4e-5)
    ap.add_argument('--lr-end', type=float, default=8e-6)
    ap.add_argument('--critic-warmup-steps', type=int, default=50_000)
    ap.add_argument('--anchor-kl-coef', type=float, default=0.025)
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202602)
    args = ap.parse_args()

    run_ppo_v2(
        init_checkpoint=args.init_checkpoint,
        output_dir=args.output,
        tier=args.tier,
        v1_anchor_path=(args.v1_anchor or None),
        decks=args.decks,
        envs=args.envs,
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        critic_warmup_steps=args.critic_warmup_steps,
        anchor_kl_coef=args.anchor_kl_coef,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
