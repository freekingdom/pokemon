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
from itertools import groupby
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.pokemon_env import ParallelPokemonEnv
from training.rl.cancel_guard import apply_repeat_joint_cancel_credit
from training.rl.choices import ChoiceController
from training.rl.network import collate as collate_v8
from training.rl.ppo import (
    CANCEL_CREDIT_MODES,
    Transition,
    finish_trajectory,
    scale_advantages,
    transaction_batches,
)
from training.v2.architectures_v2 import (
    _atomic_save,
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
    build_deck_jitter_pool,
    load_deck_pool,
    load_v1_teacher,
    make_grad_scaler,
    mutate_deck_spec,
    parse_deck_weights,
    resolve_amp_dtype,
    resolve_deck_spec_dict,
    resolve_device,
    sample_deck_pair,
)
from training.v2.encoding_v9 import (
    EncoderV9,
    collate_v9,
    pack_encoded_v9,
    unpack_encoded_v9,
)


PPO_MODES = ('transaction', 'flat')
V2_CANCEL_CREDIT_MODES = (*CANCEL_CREDIT_MODES, 'repeat_joint')


def _value_only_v2(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    dev: str,
    amp_dtype,
) -> torch.Tensor:
    """Compute state values strictly via `trunk.encode_entities` + `critic` (safe when `decision is None`)."""
    with amp_autocast(dev, amp_dtype):
        state, _, _, _ = model.trunk.encode_entities(batch)
        return torch.tanh(model.critic(state)).squeeze(-1).float()


def _settle_last_action_result_tx(sl: dict) -> None:
    """Idempotently settle `info['lastActionResult']` onto trailing `Transition` rows of `sl['ep_steps']`."""
    res = (sl['pkt'].get('info') or {}).get('lastActionResult')
    if not isinstance(res, dict):
        return
    r_id = res.get('id')
    r_status = res.get('status')
    if not r_id or not r_status:
        return
    settled_key = (str(r_id), str(r_status))
    settled_ids = sl.setdefault('settled_result_ids', set())
    if settled_key in settled_ids:
        return
    settled_ids.add(settled_key)
    if len(settled_ids) > 256:
        sl['settled_result_ids'] = {settled_key}

    r_id_s = str(r_id)
    r_seat = res.get('seat')
    c_pen = 0.0
    if r_seat in (0, 1):
        c_pen = float(sl['sessions'][int(r_seat)].history.cancel_feedback.pop(r_id, 0.0))
    else:
        for s_idx in (0, 1):
            c_pen += float(sl['sessions'][s_idx].history.cancel_feedback.pop(r_id, 0.0))

    for s_idx in (0, 1):
        recs = sl['ep_steps'][s_idx]
        matched_trailing = []
        for row in reversed(recs):
            if row.transaction_id != r_id_s:
                break
            row.outcome = str(r_status)
            matched_trailing.append(row)
        if c_pen != 0.0 and matched_trailing and (r_seat is None or int(r_seat) == s_idx):
            # Charge progressive repeat-cancel penalty ONCE onto the trailing step of the cancelled transaction
            matched_trailing[0].reward += c_pen
            c_pen = 0.0


def _finish_tx_records(
    recs: list[Transition],
    terminal_reward: float,
    bootstrap: float,
    gamma: float,
    gae_lambda: float,
    *,
    policy_loop: bool,
    cancel_credit: str,
) -> list[Transition]:
    """Run transaction-level GAE (`finish_trajectory`) + optional `repeat_joint` root/cancel credit."""
    eff_cc = 'cancel_only' if cancel_credit == 'repeat_joint' else cancel_credit
    finish_trajectory(
        recs,
        float(terminal_reward),
        float(bootstrap),
        float(gamma),
        float(gae_lambda),
        policy_loop=bool(policy_loop),
        cancel_credit=eff_cc,
    )
    if cancel_credit == 'repeat_joint':
        apply_repeat_joint_cancel_credit(recs)
    return recs


def _settle_slot_if_done_tx(
    slot_idx: int,
    sl: dict,
    settled_records: list[Transition],
    recent_wins_all,
    recent_wins_v1,
    recent_wins_ref,
    *,
    env,
    model: torch.nn.Module,
    dev: str,
    amp_dtype,
    gamma: float,
    gae_lambda: float,
    cancel_credit: str,
) -> bool:
    """Settle a terminated/truncated slot's trajectories with transaction-level GAE & cancel isolation."""
    pkt_s = sl['pkt']
    if not (pkt_s.get('terminated') or pkt_s.get('truncated') or pkt_s.get('decision') is None):
        return False
    _settle_last_action_result_tx(sl)

    ls = sl['learner_seat']
    rewards = pkt_s.get('rewards') or [0.0, 0.0]
    is_term = bool(pkt_s.get('terminated'))
    info = pkt_s.get('info') or {}
    reason = str(info.get('reason') or info.get('truncationReason') or '')
    offender = sl.get('loop_offender_seat')
    if offender is None and (not is_term) and reason == 'policy_loop':
        offender = pkt_s.get('player')
    is_policy_loop = (not is_term) and (reason == 'policy_loop' or offender is not None)

    if is_term:
        r_ls = float(rewards[ls])
        won = 1.0 if r_ls > 0.5 else (0.5 if r_ls == 0.0 else 0.0)
        recent_wins_all.append(won)
        if sl['opp_kind'] == 'v1':
            recent_wins_v1.append(won)
        elif sl['opp_kind'] == 'ref_v2' and recent_wins_ref is not None:
            recent_wins_ref.append(won)
    elif is_policy_loop and offender == ls:
        recent_wins_all.append(0.0)
        if sl['opp_kind'] == 'v1':
            recent_wins_v1.append(0.0)
        elif sl['opp_kind'] == 'ref_v2' and recent_wins_ref is not None:
            recent_wins_ref.append(0.0)

    loop_failure_return = -1.25
    interrupted = bool(info.get('interruptedAction'))
    int_tx = str(info.get('engineActionId')) if (interrupted and info.get('engineActionId') is not None) else None

    ep_steps = sl['ep_steps']
    for s_idx in (0, 1):
        recs = list(ep_steps[s_idx])
        ep_steps[s_idx] = []
        if not recs:
            continue
        seat_looped = bool(is_policy_loop and offender == s_idx)
        if interrupted and int_tx is not None:
            if seat_looped:
                # Retain deliberate loop-causing choices, explicitly marked interrupted
                for row in recs:
                    if row.transaction_id == int_tx:
                        row.outcome = 'loop_interrupted'
            else:
                # Engine rolled back uncommitted choices on max_steps/max_turns or opponent loop
                recs = [row for row in recs if row.transaction_id != int_tx]
        if not recs:
            continue

        term_r = float(rewards[s_idx]) if is_term else (loop_failure_return if seat_looped else 0.0)
        if is_term or seat_looped:
            boot_v = 0.0
        else:
            final_pkt = env.final_view(s_idx, env_id=slot_idx)
            sess_s = sl['sessions'][s_idx]
            sess_s.observe(final_pkt)
            enc_boot = sess_s.session.external_bootstrap(final_pkt, int_tx if interrupted else None)
            with torch.no_grad():
                boot_v = float(_value_only_v2(model, collate_v9([enc_boot], dev), dev, amp_dtype)[0].item())

        _finish_tx_records(
            recs,
            term_r,
            boot_v,
            gamma,
            gae_lambda,
            policy_loop=seat_looped,
            cancel_credit=cancel_credit,
        )
        settled_records.extend(recs)

    sl['loop_offender_seat'] = None
    return True


def _merge_tiny_tail_tx_batch(batches: list[list[int]], groups: list[list[Transition]], minibatch_size: int) -> list[list[int]]:
    """Merge a tiny trailing transaction minibatch into the preceding batch to eliminate noisy KL spikes."""
    if len(batches) >= 2:
        tail_rows = sum(len(groups[i]) for i in batches[-1])
        if tail_rows < max(32, int(minibatch_size) // 2):
            batches[-2] = list(batches[-2]) + list(batches[-1])
            batches.pop()
    return batches


def _settle_slot_if_done(
    sl: dict,
    finished_segments: list,
    recent_wins_all,
    recent_wins_v1,
    recent_wins_ref=None,
) -> bool:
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
    info = pkt_s.get('info') or {}
    reason = str(info.get('reason') or info.get('truncationReason') or '')
    offender = sl.get('loop_offender_seat')
    if offender is None and (not is_term) and reason == 'policy_loop':
        offender = pkt_s.get('player')
    is_policy_loop = (not is_term) and (reason == 'policy_loop' or offender is not None)
    if is_term:
        r_ls = float(rewards[ls])
        won = 1.0 if r_ls > 0.5 else (0.5 if r_ls == 0.0 else 0.0)
        recent_wins_all.append(won)
        if sl['opp_kind'] == 'v1':
            recent_wins_v1.append(won)
        elif sl['opp_kind'] == 'ref_v2' and recent_wins_ref is not None:
            recent_wins_ref.append(won)
    elif is_policy_loop and offender == ls:
        # Never allow loop rage-quits to hide losses from rolling win-rate tracking!
        recent_wins_all.append(0.0)
        if sl['opp_kind'] == 'v1':
            recent_wins_v1.append(0.0)
        elif sl['opp_kind'] == 'ref_v2' and recent_wins_ref is not None:
            recent_wins_ref.append(0.0)

    # Penalty strictly worse than a normal -1.0 loss so looping can NEVER be a reward hack in losing positions!
    loop_penalty = -1.25
    ep_steps = sl['ep_steps']
    if isinstance(ep_steps, list) and len(ep_steps) == 2 and isinstance(ep_steps[0], list) and isinstance(ep_steps[1], list):
        for s_idx in (0, 1):
            seg = ep_steps[s_idx]
            if not seg:
                continue
            final_r = float(rewards[s_idx]) if is_term else (
                loop_penalty if (is_policy_loop and offender == s_idx) else 0.0
            )
            seg[-1]['reward'] += final_r
            seg[-1]['done'] = True
            finished_segments.append((seg, 0.0))
            ep_steps[s_idx] = []
    elif ep_steps:
        final_r = float(rewards[ls]) if is_term else (
            loop_penalty if (is_policy_loop and offender == ls) else 0.0
        )
        ep_steps[-1]['reward'] += final_r
        ep_steps[-1]['done'] = True
        finished_segments.append((ep_steps, 0.0))
        sl['ep_steps'] = []
    sl['loop_offender_seat'] = None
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


def _set_critic_only_mode(model: torch.nn.Module, critic_only: bool) -> list[torch.nn.Parameter]:
    """Strictly freeze all shared trunk + actor parameters during critic warmup so Actor has ZERO drift."""
    active: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        is_critic = name == 'critic' or name.startswith('critic.')
        req = is_critic if critic_only else True
        p.requires_grad_(req)
        if req:
            active.append(p)
    if critic_only:
        model.eval()
        if hasattr(model, 'critic') and isinstance(model.critic, torch.nn.Module):
            model.critic.train()
    else:
        model.train()
    return active


def _split_minibatches(order: np.ndarray, minibatch_size: int) -> list[np.ndarray]:
    """Split rollout indices into balanced minibatches (eliminates tiny 1..23 sample tail batches)."""
    n = int(len(order))
    if n <= 0:
        return []
    mb = max(1, int(minibatch_size))
    n_chunks = max(1, int(round(n / mb)))
    return [chunk for chunk in np.array_split(order, n_chunks) if len(chunk) > 0]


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
    ref_v2_opponent_path: Path | str | None = None,
    decks: str = 'all19',
    learner_decks: str | None = None,
    deck_weights: str | dict | None = None,
    mirror_prob: float = 0.25,
    deck_jitter_prob: float = 0.20,
    deck_jitter_slots: int = 3,
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
    envs: int = 32,
    total_steps: int = 3_000_000,
    max_updates: int = 0,
    rollout_steps: int = 4096,
    epochs: int = 3,
    minibatch_size: int = 256,
    lr: float = 4e-5,
    lr_end: float = 8e-6,
    weight_decay: float = 1e-4,
    critic_warmup_steps: int = 50_000,
    critic_warmup_lr: float = 1.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_ratio: float = 0.15,
    entropy_coef: float = 0.008,
    entropy_coef_end: float = 0.002,
    value_coef: float = 0.5,
    anchor_kl_coef: float = 0.025,
    target_kl: float = 0.025,
    max_grad_norm: float = 0.5,
    ppo_mode: str = 'transaction',
    cancel_credit: str = 'repeat_joint',
    cancel_zero_entropy: bool = True,
    loop_penalty: float = 0.06,
    loop_penalty_cap: float = 0.36,
    self_play_ratio: float = 0.55,
    snapshot_ratio: float = 0.25,
    v1_ratio: float = 0.20,
    ref_v2_ratio: float = 0.0,
    snapshot_every: int = 15,
    snapshot_pool_size: int = 12,
    checkpoint_every: int = 20,
    state_save_every: int = 10,
    resume_if_exists: bool = False,
    max_loop_rate: float = 0.15,
    loop_abort_patience: int = 5,
    max_steps: int = 550,
    max_turns: int = 100,
    device: str = 'auto',
    seed: int = 202602,
) -> dict:
    """Run pure self-play PPO v2 with transaction-level joint-path credit, weighted cross-matchups, & league opponents."""
    ppo_mode = str(ppo_mode or 'transaction').strip().lower()
    if ppo_mode not in PPO_MODES:
        raise ValueError(f'Unknown ppo_mode {ppo_mode!r}; expected one of {PPO_MODES}')
    cancel_credit = str(cancel_credit or 'repeat_joint').strip().lower()
    if cancel_credit not in V2_CANCEL_CREDIT_MODES:
        raise ValueError(f'Unknown cancel_credit {cancel_credit!r}; expected one of {V2_CANCEL_CREDIT_MODES}')
    use_tx_ppo = (ppo_mode == 'transaction')
    session_cfg = {
        **SIM_SESSION_DEFAULTS,
        'loop_penalty': float(loop_penalty),
        'loop_penalty_cap': float(loop_penalty_cap),
    }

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
    parsed_weights = parse_deck_weights(deck_weights, deck_ids)
    learner_deck_ids: list[str] | None = None
    learner_deck_set: set[str] | None = None
    parsed_learner_weights: dict[str, float] | None = None
    if learner_decks and str(learner_decks).strip():
        learner_deck_ids, learner_specs = load_deck_pool(str(learner_decks).strip(), custom_deck_file=custom_deck_file)
        deck_specs = {**deck_specs, **learner_specs}
        learner_deck_set = set(learner_deck_ids)
        parsed_learner_weights = parse_deck_weights(deck_weights, learner_deck_ids)
    n_envs = max(1, int(envs))

    with ParallelPokemonEnv(size=n_envs, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        encoder_v9 = EncoderV9(catalog)
        all_resolved_decks = [
            resolve_deck_spec_dict(did, deck_specs, catalog)
            for did in sorted(set(deck_specs.keys()))
        ]
        jitter_pool = build_deck_jitter_pool(catalog, all_resolved_decks)
        eff_jitter_prob = max(0.0, min(1.0, float(deck_jitter_prob)))
        eff_jitter_slots = max(0, int(deck_jitter_slots))
        model, init_meta = load_v2_policy_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
        tier_eff = str(init_meta.get('tier') or tier)
        model.train()

        # Optional frozen anchor for KL regularization (skip allocation/forward completely when anchor_kl_coef <= 0!)
        anchor_model = copy.deepcopy(model).eval().requires_grad_(False) if float(anchor_kl_coef) > 0.0 else None

        # Optional frozen v1 R2 opponent (dual-encoder league!)
        v1_net, v8_enc = None, None
        if v1_anchor_path and Path(v1_anchor_path).exists() and v1_ratio > 0.0:
            v1_net, v8_enc, _ = load_v1_teacher(v1_anchor_path, catalog, dev)

        # Optional frozen v2 reference opponent (e.g. V2.2 baseline for V2.3 league!)
        ref_v2_net = None
        if ref_v2_opponent_path and Path(ref_v2_opponent_path).exists() and ref_v2_ratio > 0.0:
            ref_v2_net, _ = load_v2_policy_checkpoint(Path(ref_v2_opponent_path), encoder_v9, device=dev)
            ref_v2_net.eval().requires_grad_(False)

        # Historical v2 snapshot ring buffer (CPU state_dicts, lazy-loaded onto `opp_snap_model`)
        snap_pool: deque[dict] = deque(maxlen=max(1, int(snapshot_pool_size)))
        snap_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        opp_snap_model = copy.deepcopy(model).eval().requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
        scaler = make_grad_scaler(amp_dtype)

        slots = [None] * n_envs
        ep_counter = 0
        recent_wins_all: deque[float] = deque(maxlen=200)
        recent_wins_v1: deque[float] = deque(maxlen=100)
        recent_wins_ref: deque[float] = deque(maxlen=100)
        best_metric_wr = -1.0
        total_collected = 0
        update_idx = 0
        prior_elapsed = 0.0
        consecutive_high_loop = 0
        history = []

        state_path = out / 'train_state.pt'
        resumed = False
        if resume_if_exists and state_path.is_file():
            st = torch.load(state_path, map_location='cpu', weights_only=False)
            st_tier = str(st.get('tier') or '')
            if st_tier and st_tier != tier_eff:
                raise ValueError(f'Resume state tier mismatch: {st_tier} != {tier_eff}')
            model.load_state_dict(st['model'], strict=True)
            if isinstance(st.get('optimizer'), dict):
                opt.load_state_dict(st['optimizer'])
            if scaler.is_enabled() and isinstance(st.get('scaler'), dict):
                scaler.load_state_dict(st['scaler'])
            total_collected = int(st.get('totalCollected') or 0)
            update_idx = int(st.get('updateIdx') or 0)
            ep_counter = int(st.get('epCounter') or 0)
            prior_elapsed = float(st.get('elapsedSeconds') or 0.0)
            best_metric_wr = float(st.get('bestMetricWr') if st.get('bestMetricWr') is not None else -1.0)
            consecutive_high_loop = int(st.get('consecutiveHighLoop') or 0)
            recent_wins_all = deque([float(x) for x in (st.get('recentWinsAll') or [])], maxlen=200)
            recent_wins_v1 = deque([float(x) for x in (st.get('recentWinsV1') or [])], maxlen=100)
            recent_wins_ref = deque([float(x) for x in (st.get('recentWinsRef') or [])], maxlen=100)
            saved_snaps = st.get('snapPool') or []
            if saved_snaps and int(snapshot_every) > 0:
                snap_pool = deque(
                    [{k: v.detach().cpu().clone() for k, v in sd.items()} for sd in saved_snaps],
                    maxlen=max(1, int(snapshot_pool_size)),
                )
            history = list(st.get('history') or [])
            if st.get('rngPy') is not None:
                rng_py.setstate(st['rngPy'])
            if st.get('rngNp') is not None:
                np.random.set_state(st['rngNp'])
            if st.get('rngTorch') is not None:
                torch.set_rng_state(st['rngTorch'])
            if torch.device(dev).type == 'cuda' and st.get('rngCuda') is not None:
                try:
                    if len(st['rngCuda']) == torch.cuda.device_count():
                        torch.cuda.set_rng_state_all(st['rngCuda'])
                except Exception:
                    pass
            resumed = True
            print(json.dumps({
                'mode': 'b2_ppo_resumed',
                'statePath': str(state_path),
                'update': update_idx,
                'steps': total_collected,
                'totalSteps': int(total_steps),
                'snapPoolSize': len(snap_pool),
                'priorElapsedSeconds': round(prior_elapsed, 1),
            }, ensure_ascii=False), flush=True)

        run_cfg = {
            'tier': tier_eff,
            'ppoMode': ppo_mode,
            'cancelCredit': cancel_credit if use_tx_ppo else 'flat',
            'cancelZeroEntropy': bool(cancel_zero_entropy) if use_tx_ppo else False,
            'decks': decks,
            'learnerDecks': str(learner_decks).strip() if (learner_decks and str(learner_decks).strip()) else None,
            'numDecks': len(deck_ids),
            'numLearnerDecks': len(learner_deck_ids) if learner_deck_ids is not None else len(deck_ids),
            'weighted': bool(parsed_weights),
            'mirrorProb': float(mirror_prob),
            'deckJitterProb': eff_jitter_prob,
            'deckJitterSlots': eff_jitter_slots,
            'jitterPoolCards': len(jitter_pool),
            'envs': n_envs,
            'totalSteps': int(total_steps),
            'maxUpdates': int(max_updates),
            'rolloutSteps': int(rollout_steps),
            'gamma': float(gamma),
            'gaeLambda': float(gae_lambda),
            'lr': float(lr),
            'lrEnd': float(lr_end),
            'weightDecay': float(weight_decay),
            'criticWarmupSteps': int(critic_warmup_steps),
            'criticWarmupLr': float(critic_warmup_lr),
            'anchorKlCoef': float(anchor_kl_coef),
            'entropyCoef': float(entropy_coef),
            'entropyCoefEnd': float(entropy_coef_end),
            'loopPenalty': float(loop_penalty),
            'loopPenaltyCap': float(loop_penalty_cap),
            'selfPlayRatio': float(self_play_ratio),
            'snapshotRatio': float(snapshot_ratio),
            'refV2Ratio': float(ref_v2_ratio) if ref_v2_net is not None else 0.0,
            'v1Ratio': float(v1_ratio) if v1_net is not None else 0.0,
            'snapshotPoolSize': max(1, int(snapshot_pool_size)),
            'snapshotEvery': int(snapshot_every),
            'stateSaveEvery': max(1, int(state_save_every)),
            'resumed': resumed,
        }
        print(json.dumps({'mode': 'b2_ppo_config', **run_cfg}, ensure_ascii=False), flush=True)

        def _should_collect_seat(sl: dict, seat: int) -> bool:
            if seat == sl['learner_seat']:
                return True
            if sl['opp_kind'] != 'self':
                return False
            if learner_deck_set is not None:
                return sl['decks'][seat] in learner_deck_set
            return True

        def _pick_opp_kind() -> str:
            r = rng_py.random()
            w_self = max(0.0, float(self_play_ratio))
            w_snap = max(0.0, float(snapshot_ratio)) if len(snap_pool) > 0 else 0.0
            w_ref = max(0.0, float(ref_v2_ratio)) if ref_v2_net is not None else 0.0
            w_v1 = max(0.0, float(v1_ratio)) if v1_net is not None else 0.0
            tot = max(1e-9, w_self + w_snap + w_ref + w_v1)
            r *= tot
            if r < w_self:
                return 'self'
            if r < w_self + w_snap:
                return 'snapshot'
            if r < w_self + w_snap + w_ref:
                return 'ref_v2'
            return 'v1'

        def _reset_slot(slot_i: int):
            nonlocal ep_counter
            ep_counter += 1
            if learner_deck_ids is None:
                d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=mirror_prob, deck_weights=parsed_weights)
                learner_seat = rng_py.randrange(2)
            else:
                learner_seat = rng_py.randrange(2)
                if parsed_learner_weights:
                    w_l = [max(0.0, float(parsed_learner_weights.get(d, 1.0))) for d in learner_deck_ids]
                    d_learn = rng_py.choices(learner_deck_ids, weights=w_l, k=1)[0] if sum(w_l) > 0.0 else rng_py.choice(learner_deck_ids)
                else:
                    d_learn = rng_py.choice(learner_deck_ids)
                others = [d for d in deck_ids if d != d_learn]
                if not others or (d_learn in deck_ids and rng_py.random() < mirror_prob):
                    d_opp = d_learn
                elif parsed_weights:
                    w_o = [max(0.0, float(parsed_weights.get(d, 1.0))) for d in others]
                    d_opp = rng_py.choices(others, weights=w_o, k=1)[0] if sum(w_o) > 0.0 else rng_py.choice(others)
                else:
                    d_opp = rng_py.choice(others)
                d0, d1 = (d_learn, d_opp) if learner_seat == 0 else (d_opp, d_learn)
            opp_kind = _pick_opp_kind()
            ep_seed = int((seed * 131 + ep_counter * 7919 + 17) & 0x7fffffff)
            spec0 = resolve_deck_spec_dict(d0, deck_specs, catalog)
            spec1 = resolve_deck_spec_dict(d1, deck_specs, catalog)
            if eff_jitter_prob > 0.0 and eff_jitter_slots > 0:
                if rng_py.random() < eff_jitter_prob:
                    spec0 = mutate_deck_spec(spec0, catalog, rng_py, max_slots=eff_jitter_slots, jitter_pool=jitter_pool)
                if rng_py.random() < eff_jitter_prob:
                    spec1 = mutate_deck_spec(spec1, catalog, rng_py, max_slots=eff_jitter_slots, jitter_pool=jitter_pool)
            pkt = env.reset(seed=ep_seed, decks=[spec0, spec1], first=rng_py.randrange(2), env_id=slot_i)
            dl0 = spec0['list']
            dl1 = spec1['list']
            sessions = [
                V2Session(encoder_v9, 0, session_cfg, own_deck_list=dl0),
                V2Session(encoder_v9, 1, session_cfg, own_deck_list=dl1),
            ]
            slots[slot_i] = {
                'ep_id': ep_counter,
                'decks': (d0, d1),
                'learner_seat': learner_seat,
                'opp_kind': opp_kind,
                'pkt': pkt,
                'sessions': sessions,
                'ep_steps': [[], []],  # dual-seat buffers: self-play collects BOTH seats (1.55x faster, unbiased!)
                'settled_result_ids': set(),
                'last_cancel_count': 0,
                'loop_offender_seat': None,
            }

        for i in range(n_envs):
            _reset_slot(i)

        t_start = time.perf_counter()

        def _save_train_state() -> None:
            _atomic_save(state_path, {
                'formatVersion': 1,
                'tier': tier_eff,
                'initCheckpoint': str(init_checkpoint),
                'totalCollected': int(total_collected),
                'updateIdx': int(update_idx),
                'epCounter': int(ep_counter),
                'elapsedSeconds': float(prior_elapsed + (time.perf_counter() - t_start)),
                'bestMetricWr': float(best_metric_wr),
                'consecutiveHighLoop': int(consecutive_high_loop),
                'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'optimizer': opt.state_dict(),
                'scaler': scaler.state_dict() if scaler.is_enabled() else None,
                'snapPool': list(snap_pool),
                'recentWinsAll': list(recent_wins_all),
                'recentWinsV1': list(recent_wins_v1),
                'recentWinsRef': list(recent_wins_ref),
                'history': history[-50:],
                'rngPy': rng_py.getstate(),
                'rngNp': np.random.get_state(),
                'rngTorch': torch.get_rng_state(),
                'rngCuda': torch.cuda.get_rng_state_all() if torch.device(dev).type == 'cuda' else None,
            })

        while total_collected < total_steps and (int(max_updates) <= 0 or update_idx < int(max_updates)):
            update_idx += 1
            t_upd = time.perf_counter()
            model.eval()
            # Refresh one snapshot model per rollout for fast batched opponent inference
            if snap_pool:
                snap_sd = rng_py.choice(list(snap_pool))
                opp_snap_model.load_state_dict(snap_sd, strict=True)
                opp_snap_model.eval()

            # Rollout buffers (transaction-grouped `Transition` records or legacy flat segments)
            settled_records: list[Transition] = []
            finished_segments = []  # list of (seg, next_v) in legacy flat mode
            steps_this_rollout = 0
            ep_completed_this_rollout = 0
            loop_truncs = 0
            drain_ticks = 0
            rollout_ticks = 0
            max_rollout_ticks = max(int(rollout_steps) * 50, n_envs * int(max_steps) * 20)

            def _settle_terminal_slot(slot_idx: int) -> bool:
                """Settle terminal/truncated episode reward, then reset slot."""
                nonlocal ep_completed_this_rollout
                if use_tx_ppo:
                    settled_ok = _settle_slot_if_done_tx(
                        slot_idx,
                        slots[slot_idx],
                        settled_records,
                        recent_wins_all,
                        recent_wins_v1,
                        recent_wins_ref,
                        env=env,
                        model=model,
                        dev=dev,
                        amp_dtype=amp_dtype,
                        gamma=gamma,
                        gae_lambda=gae_lambda,
                        cancel_credit=cancel_credit,
                    )
                else:
                    settled_ok = _settle_slot_if_done(
                        slots[slot_idx], finished_segments, recent_wins_all, recent_wins_v1, recent_wins_ref,
                    )
                if not settled_ok:
                    return False
                ep_completed_this_rollout += 1
                _reset_slot(slot_idx)
                return True

            while True:
                for i in range(len(slots)):
                    _settle_terminal_slot(i)

                if use_tx_ppo:
                    active_steps = sum(len(sl['ep_steps'][0]) + len(sl['ep_steps'][1]) for sl in slots)
                    need_more = (len(settled_records) + active_steps) < rollout_steps
                    if not need_more:
                        mid_choice_slots = [
                            i for i, sl in enumerate(slots)
                            if (sl['ep_steps'][0] or sl['ep_steps'][1])
                            and not (
                                sl['pkt'].get('terminated')
                                or sl['pkt'].get('truncated')
                                or sl['pkt'].get('decision') is None
                            )
                            and (sl['pkt'].get('decision') or {}).get('kind') == 'choice'
                        ]
                        if not mid_choice_slots or drain_ticks >= 64:
                            break
                        drain_ticks += 1
                        slot_indices = mid_choice_slots
                    else:
                        slot_indices = range(len(slots))
                else:
                    if steps_this_rollout >= rollout_steps:
                        break
                    slot_indices = range(len(slots))

                rollout_ticks += 1
                if rollout_ticks > max_rollout_ticks:
                    raise RuntimeError(f'Rollout sampling limit exceeded ({rollout_ticks} ticks) at update {update_idx}')

                step_cmds = []
                pending_meta = {}
                need_learner = []   # (slot_i, seat, pkt, enc_v9)
                need_snap = []      # (slot_i, seat, pkt, enc_v9)
                need_ref = []       # (slot_i, seat, pkt, enc_v9)
                need_v1 = []        # (slot_i, seat, pkt, enc_v8)

                for i in slot_indices:
                    sl = slots[i]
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
                    if fb.get('penalty') and _should_collect_seat(sl, seat) and sl['ep_steps'][seat]:
                        if use_tx_ppo:
                            sl['ep_steps'][seat][-1].reward += float(fb['penalty'])
                        else:
                            sl['ep_steps'][seat][-1]['reward'] += float(fb['penalty'])
                    if fb['stop']:
                        loop_truncs += 1
                        sl['loop_offender_seat'] = seat
                        sl['pkt'] = env.truncate('policy_loop', env_id=i)
                        for s_sess in sl['sessions']:
                            s_sess.result(sl['pkt'])
                        continue

                    if seat == sl['learner_seat'] or sl['opp_kind'] == 'self':
                        need_learner.append((i, seat, pkt, enc_v9))
                    elif sl['opp_kind'] == 'snapshot':
                        need_snap.append((i, seat, pkt, enc_v9))
                    elif sl['opp_kind'] == 'ref_v2' and ref_v2_net is not None:
                        need_ref.append((i, seat, pkt, enc_v9))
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
                        tx_row = None
                        # On self-play games, BOTH seats are 100% on-policy -> collect both seats unless restricted by learner_decks!
                        if _should_collect_seat(sl, seat):
                            if use_tx_ppo:
                                d_cur = pkt['decision']
                                tx_id = str(
                                    d_cur['id']
                                    if d_cur['kind'] == 'action'
                                    else (pkt.get('info') or {}).get('engineActionId', d_cur['id'])
                                )
                                tx_row = Transition(enc_v9, act_i, lp_f, val_f, tx_id)
                                tx_row.token_kind = tok.kind
                                sl['ep_steps'][seat].append(tx_row)
                            else:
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
                            sl['pkt'], tr_after = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                            if tx_row is not None:
                                tx_row.outcome = tr_after.get('outcome', tx_row.outcome)
                        else:
                            step_cmds.append((slot_i, sel))
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr, tx_row)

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
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr, None)

                # 2b. Batched frozen v2 reference opponent inference (e.g. V2.2 baseline)
                if need_ref and ref_v2_net is not None:
                    b_r = collate_v9([r[3] for r in need_ref], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist_r, vals_r = ref_v2_net(b_r)
                        acts_r = dist_r.sample().cpu().tolist()
                        vals_rl = vals_r.float().cpu().tolist()
                    for row_i, (slot_i, seat, pkt, _enc) in enumerate(need_ref):
                        sl = slots[slot_i]
                        sess = sl['sessions'][seat]
                        ctrl, tok, sel, tr = sess.begin_step(pkt, int(acts_r[row_i]), {}, float(vals_rl[row_i]), capture_trace=False)
                        if sel is None:
                            sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                        else:
                            step_cmds.append((slot_i, sel))
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr, None)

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
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr, None)

                if step_cmds:
                    after_map = env.step_many(step_cmds)
                    for slot_i, after in after_map.items():
                        sl = slots[slot_i]
                        meta = pending_meta[slot_i]
                        if meta[0] == 'forced':
                            sl['pkt'] = after
                            for s in sl['sessions']:
                                s.result(after)
                            if use_tx_ppo:
                                _settle_last_action_result_tx(sl)
                        else:
                            _, seat, p_before, ctrl, tok, sel, tr, tx_row = meta
                            sl['pkt'], tr_after = sl['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                            if tx_row is not None:
                                tx_row.outcome = tr_after.get('outcome', tx_row.outcome)
                            sl['sessions'][1 - seat].result(sl['pkt'])
                            if use_tx_ppo:
                                _settle_last_action_result_tx(sl)
                            elif _should_collect_seat(sl, seat) and sl['ep_steps'][seat]:
                                last_r = (sl['pkt'].get('info') or {}).get('lastActionResult') or {}
                                if last_r.get('status') == 'cancelled' and last_r.get('seat') == seat:
                                    sl['ep_steps'][seat][-1]['reward'] -= 0.04

            # Settle any episodes that terminated/truncated on the final tick of this rollout
            for i in range(len(slots)):
                _settle_terminal_slot(i)

            if use_tx_ppo:
                # Bootstrap unfinished learner trajectories cleanly at action boundaries
                for sl in slots:
                    if not sl['ep_steps'][0] and not sl['ep_steps'][1]:
                        continue
                    _settle_last_action_result_tx(sl)
                    pkt = sl['pkt']
                    v_val = 0.0
                    act_seat = None
                    uncommitted_tx = None
                    if not (pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None):
                        d_cur = pkt['decision']
                        if d_cur.get('kind') == 'choice':
                            raw_etx = (pkt.get('info') or {}).get('engineActionId')
                            uncommitted_tx = str(raw_etx) if raw_etx is not None else str(d_cur.get('id'))
                        act_seat = int(pkt['player'])
                        sess = sl['sessions'][act_seat]
                        enc_b = encoder_v9.encode(
                            pkt, ChoiceController(pkt, allow_concede=False), sess.history, memory=sess.memory,
                        )
                        with torch.no_grad():
                            v_val = float(_value_only_v2(model, collate_v9([enc_b], dev), dev, amp_dtype)[0].item())
                    for s_idx in (0, 1):
                        recs = list(sl['ep_steps'][s_idx])
                        if uncommitted_tx is not None:
                            keep_pending = [r for r in recs if r.transaction_id == uncommitted_tx]
                            recs = [r for r in recs if r.transaction_id != uncommitted_tx]
                            sl['ep_steps'][s_idx] = keep_pending
                            boot_v = (
                                float(keep_pending[0].value)
                                if keep_pending
                                else ((v_val if act_seat == s_idx else -v_val) if act_seat is not None else 0.0)
                            )
                        else:
                            sl['ep_steps'][s_idx] = []
                            boot_v = (v_val if act_seat == s_idx else -v_val) if act_seat is not None else 0.0
                        if not recs:
                            continue
                        _finish_tx_records(
                            recs,
                            0.0,
                            boot_v,
                            gamma,
                            gae_lambda,
                            policy_loop=False,
                            cancel_credit=cancel_credit,
                        )
                        settled_records.extend(recs)

                groups = [list(g) for _, g in groupby(settled_records, key=lambda r: r.credit_group)]
                n_samples = len(settled_records)
                n_tx = len(groups)
                if n_samples == 0 or n_tx == 0:
                    continue
                steps_before_batch = total_collected
                total_collected += n_samples
                multi_step_share = sum(1 for g in groups if len(g) > 1) / max(1, n_tx)
                cancelled_tx = sum(1 for g in groups if g[-1].outcome == 'cancelled')

                prog_steps = total_collected / max(1, total_steps)
                prog = min(1.0, max(prog_steps, update_idx / int(max_updates)) if int(max_updates) > 0 else prog_steps)
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
                cur_ent = entropy_coef_end + (entropy_coef - entropy_coef_end) * (1.0 - prog)
                critic_only = steps_before_batch < critic_warmup_steps
                eff_lr = float(critic_warmup_lr) if (critic_only and critic_warmup_lr > 0.0) else float(cur_lr)
                for pg in opt.param_groups:
                    pg['lr'] = eff_lr

                active_params = _set_critic_only_mode(model, critic_only)
                pg_losses, v_losses, ent_vals, kl_vals, anchor_kls, clip_fracs = [], [], [], [], [], []
                early_stopped = False

                # Uncentered RMS scaling (`scale_advantages`): NEVER shifts bad/neutral moves positive in losing decks!
                tx_adv_list = [float(next((r.advantage for r in g if r.actor_active), 0.0)) for g in groups]
                tx_adv_t = scale_advantages(torch.tensor(tx_adv_list, dtype=torch.float32, device=dev))

                for _ep in range(epochs):
                    tx_batches = _merge_tiny_tail_tx_batch(
                        list(transaction_batches(groups, minibatch_size)),
                        groups,
                        minibatch_size,
                    )
                    for ids in tx_batches:
                        rows = [row for gi in ids for row in groups[gi]]
                        lengths = [len(groups[gi]) for gi in ids]
                        owner = torch.tensor(
                            [j for j, ln in enumerate(lengths) for _ in range(ln)],
                            dtype=torch.long,
                            device=dev,
                        )
                        sizes_f = torch.tensor(lengths, dtype=torch.float32, device=dev)
                        encs = [
                            unpack_encoded_v9(r.encoded) if isinstance(r.encoded, dict) else r.encoded
                            for r in rows
                        ]
                        batch = collate_v9(encs, dev)
                        mb_ret = torch.tensor(
                            [max(-1.5, min(1.5, float(r.returns))) for r in rows],
                            dtype=torch.float32,
                            device=dev,
                        )

                        def _path_sum(vec: torch.Tensor) -> torch.Tensor:
                            return vec.new_zeros(len(ids)).index_add(0, owner, vec)

                        opt.zero_grad(set_to_none=True)
                        if critic_only:
                            with torch.no_grad():
                                with amp_autocast(dev, amp_dtype):
                                    st_feat, _, _, _ = model.trunk.encode_entities(batch)
                            with amp_autocast(dev, amp_dtype):
                                vals = torch.tanh(model.critic(st_feat)).squeeze(-1).float()
                                v_loss = (_path_sum((vals - mb_ret).square()) / sizes_f).mean()
                                loss = value_coef * v_loss
                            pg_loss_val = 0.0
                            ent_val = 0.0
                            approx_kl = 0.0
                            a_kl_val = 0.0
                            clip_frac = 0.0
                        else:
                            mb_act = torch.tensor([int(r.action) for r in rows], dtype=torch.long, device=dev)
                            mb_old_lp = torch.tensor([float(r.log_prob) for r in rows], dtype=torch.float32, device=dev)
                            actor_mask = torch.tensor(
                                [float(r.actor_active) for r in rows], dtype=torch.float32, device=dev,
                            )
                            mb_adv = tx_adv_t[ids]
                            cancel_mask = torch.tensor(
                                [groups[gi][-1].outcome in ('cancelled', 'loop_interrupted') for gi in ids],
                                dtype=torch.bool,
                                device=dev,
                            )
                            completed_mask = ~cancel_mask

                            ref_dist = None
                            if anchor_model is not None:
                                with torch.no_grad():
                                    with amp_autocast(dev, amp_dtype):
                                        ref_dist, _ = anchor_model(batch)

                            with amp_autocast(dev, amp_dtype):
                                dist, vals = model(batch)
                                new_lp = dist.log_prob(mb_act).float()
                                step_log_ratio = (new_lp - mb_old_lp) * actor_mask
                                log_ratio = _path_sum(step_log_ratio).clamp(-10.0, 10.0)
                                ratio = torch.exp(log_ratio)
                                s1 = ratio * mb_adv
                                s2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
                                pg_loss = -torch.minimum(s1, s2).mean()
                                v_loss = (_path_sum((vals.float() - mb_ret).square()) / sizes_f).mean()
                                per_path_ent = _path_sum(dist.entropy().float()) / sizes_f
                                if cancel_zero_entropy:
                                    ent = (
                                        per_path_ent[completed_mask].mean()
                                        if bool(completed_mask.any())
                                        else per_path_ent.new_tensor(0.0)
                                    )
                                else:
                                    ent = per_path_ent.mean()
                                if ref_dist is not None:
                                    step_a_kl = _legal_reverse_kl(dist.logits, ref_dist.logits, batch['mask'])
                                    a_kl = (_path_sum(step_a_kl) / sizes_f).mean()
                                else:
                                    a_kl = pg_loss.new_tensor(0.0)
                                loss = pg_loss + value_coef * v_loss - cur_ent * ent + float(anchor_kl_coef) * a_kl

                            path_kl = ((ratio - 1.0) - log_ratio).detach()
                            approx_kl = float(path_kl.mean().item())
                            if not math.isfinite(approx_kl) or not bool(torch.isfinite(loss)):
                                raise FloatingPointError(f'Non-finite Transaction PPO loss/KL at update {update_idx}')
                            if target_kl > 0 and approx_kl > 1.5 * target_kl:
                                early_stopped = True
                                break
                            pg_loss_val = float(pg_loss.item())
                            ent_val = float(ent.item())
                            a_kl_val = float(a_kl.item())
                            clip_frac = float(((ratio.detach() - 1.0).abs() > clip_ratio).float().mean().item())

                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
                            opt.step()

                        pg_losses.append(pg_loss_val)
                        v_losses.append(float(v_loss.item()))
                        ent_vals.append(ent_val)
                        kl_vals.append(approx_kl)
                        anchor_kls.append(a_kl_val)
                        clip_fracs.append(clip_frac)
                    if early_stopped:
                        break
                if critic_only:
                    _set_critic_only_mode(model, False)
            else:
                # Legacy flat per-substep GAE & PPO mode
                for sl in slots:
                    if not sl['ep_steps'][0] and not sl['ep_steps'][1]:
                        continue
                    pkt = sl['pkt']
                    v_val = 0.0
                    act_seat = None
                    if not (pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None):
                        act_seat = int(pkt['player'])
                        sess = sl['sessions'][act_seat]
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
                if n_samples == 0:
                    continue
                n_tx = n_samples
                multi_step_share = 0.0
                cancelled_tx = 0
                steps_before_batch = total_collected
                total_collected += n_samples

                adv_np = np.asarray(flat_adv, dtype=np.float32)
                adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
                ret_np = np.clip(np.asarray(flat_ret, dtype=np.float32), -1.5, 1.5)
                act_np = np.asarray(flat_actions, dtype=np.int64)
                old_lp_np = np.asarray(flat_old_logps, dtype=np.float32)

                prog_steps = total_collected / max(1, total_steps)
                prog = min(1.0, max(prog_steps, update_idx / int(max_updates)) if int(max_updates) > 0 else prog_steps)
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
                cur_ent = entropy_coef_end + (entropy_coef - entropy_coef_end) * (1.0 - prog)
                critic_only = steps_before_batch < critic_warmup_steps
                eff_lr = float(critic_warmup_lr) if (critic_only and critic_warmup_lr > 0.0) else float(cur_lr)
                for pg in opt.param_groups:
                    pg['lr'] = eff_lr

                active_params = _set_critic_only_mode(model, critic_only)
                pg_losses, v_losses, ent_vals, kl_vals, anchor_kls, clip_fracs = [], [], [], [], [], []
                early_stopped = False

                for _ep in range(epochs):
                    order = np.random.permutation(n_samples)
                    for mb in _split_minibatches(order, minibatch_size):
                        encs = [unpack_encoded_v9(flat_packed[j]) for j in mb]
                        batch = collate_v9(encs, dev)
                        mb_act = torch.from_numpy(act_np[mb]).to(dev)
                        mb_old_lp = torch.from_numpy(old_lp_np[mb]).to(dev)
                        mb_adv = torch.from_numpy(adv_np[mb]).to(dev)
                        mb_ret = torch.from_numpy(ret_np[mb]).to(dev)

                        ref_dist = None
                        if anchor_model is not None and not critic_only:
                            with torch.no_grad():
                                with amp_autocast(dev, amp_dtype):
                                    ref_dist, _ = anchor_model(batch)

                        opt.zero_grad(set_to_none=True)
                        with amp_autocast(dev, amp_dtype):
                            dist, vals = model(batch)
                            new_lp = dist.log_prob(mb_act).float()
                            log_ratio = (new_lp - mb_old_lp).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_ratio)
                            s1 = ratio * mb_adv
                            s2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
                            pg_loss = -torch.min(s1, s2).mean()
                            v_loss = F.mse_loss(vals.float(), mb_ret)
                            ent = dist.entropy().float().mean()
                            if ref_dist is not None:
                                a_kl = _legal_reverse_kl(dist.logits, ref_dist.logits, batch['mask']).mean()
                            else:
                                a_kl = pg_loss.new_tensor(0.0)
                            loss = (value_coef * v_loss) if critic_only else (
                                pg_loss + value_coef * v_loss - cur_ent * ent + float(anchor_kl_coef) * a_kl
                            )

                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        if not critic_only and target_kl > 0 and approx_kl > 1.5 * target_kl:
                            early_stopped = True
                            break

                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
                            opt.step()

                        pg_losses.append(float(pg_loss.item()))
                        v_losses.append(float(v_loss.item()))
                        ent_vals.append(float(ent.item()))
                        kl_vals.append(approx_kl)
                        anchor_kls.append(float(a_kl.item()))
                        clip_fracs.append(float(((ratio.detach() - 1.0).abs() > clip_ratio).float().mean().item()))
                    if early_stopped:
                        break
                if critic_only:
                    _set_critic_only_mode(model, False)

            wr_all = float(np.mean(recent_wins_all)) if recent_wins_all else None
            wr_v1 = float(np.mean(recent_wins_v1)) if recent_wins_v1 else None
            wr_ref = float(np.mean(recent_wins_ref)) if recent_wins_ref else None
            upd_sec = time.perf_counter() - t_upd
            row = {
                'mode': 'b2_ppo_update',
                'ppoMode': ppo_mode,
                'update': update_idx,
                'steps': total_collected,
                'totalSteps': total_steps,
                'batchSteps': n_samples,
                'transactions': n_tx,
                'multiStepShare': round(multi_step_share, 4),
                'cancelledTx': cancelled_tx,
                'episodes': ep_completed_this_rollout,
                'loopTruncs': loop_truncs,
                'criticOnly': critic_only,
                'earlyStop': bool(early_stopped),
                'pgLoss': round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
                'vLoss': round(float(np.mean(v_losses)) if v_losses else 0.0, 5),
                'entropy': round(float(np.mean(ent_vals)) if ent_vals else 0.0, 4),
                'approxKl': round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
                'anchorKl': round(float(np.mean(anchor_kls)) if anchor_kls else 0.0, 5),
                'clipFrac': round(float(np.mean(clip_fracs)) if clip_fracs else 0.0, 4),
                'wrAll': round(wr_all, 4) if wr_all is not None else None,
                'wrVsV1': round(wr_v1, 4) if wr_v1 is not None else None,
                'v1Games': len(recent_wins_v1),
                'wrVsRefV2': round(wr_ref, 4) if wr_ref is not None else None,
                'refV2Games': len(recent_wins_ref),
                'lr': round(eff_lr, 7),
                'stepsPerSec': round(n_samples / max(upd_sec, 1e-3), 1),
            }
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            if int(snapshot_every) > 0 and (update_idx % int(snapshot_every) == 0):
                snap_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            ckpt_meta = {
                'stage': 'b2_ppo',
                'update': update_idx,
                'steps': total_collected,
                'learnerDecks': run_cfg['learnerDecks'],
                'wrAll': wr_all,
                'wrVsV1': wr_v1,
                'v1Games': len(recent_wins_v1),
                'wrVsRefV2': wr_ref,
                'refV2Games': len(recent_wins_ref),
            }
            is_final_update = (total_collected >= total_steps) or (int(max_updates) > 0 and update_idx >= int(max_updates))
            save_v2_policy_checkpoint(out / 'latest.pt', model, encoder_v9, tier=tier_eff, meta=ckpt_meta)
            if update_idx % max(1, checkpoint_every) == 0 or is_final_update:
                save_v2_policy_checkpoint(out / 'updates' / f'u{update_idx:04d}.pt', model, encoder_v9, tier=tier_eff, meta=ckpt_meta)

            if critic_only:
                # Never lock best_metric_wr from warmup coin-flip variance while Actor is frozen
                should_save_best = True
            elif ref_v2_net is not None and ref_v2_ratio > 0.0:
                should_save_best, best_metric_wr = _should_update_best_checkpoint(
                    len(recent_wins_ref), wr_ref, best_metric_wr, min_games=30,
                )
            elif v1_net is not None and v1_ratio > 0.0:
                should_save_best, best_metric_wr = _should_update_best_checkpoint(
                    len(recent_wins_v1), wr_v1, best_metric_wr, min_games=20,
                )
            else:
                should_save_best, best_metric_wr = _should_update_best_checkpoint(
                    len(recent_wins_all), wr_all, best_metric_wr, min_games=40,
                )
            if should_save_best:
                save_v2_policy_checkpoint(out / 'best.pt', model, encoder_v9, tier=tier_eff, meta=ckpt_meta)

            # Circuit breaker tracking BEFORE saving train_state so counter persists across resumes
            trip_loop_abort = False
            cur_loop_rate = loop_truncs / max(1, ep_completed_this_rollout)
            if max_loop_rate > 0.0 and loop_abort_patience > 0 and ep_completed_this_rollout >= 20:
                if cur_loop_rate > max_loop_rate:
                    consecutive_high_loop += 1
                    trip_loop_abort = consecutive_high_loop >= loop_abort_patience
                else:
                    consecutive_high_loop = 0

            if (
                update_idx % max(1, state_save_every) == 0
                or update_idx % max(1, checkpoint_every) == 0
                or is_final_update
            ):
                _save_train_state()

            if trip_loop_abort:
                abort_msg = {
                    'mode': 'b2_ppo_abort_loop_explosion',
                    'update': update_idx,
                    'steps': total_collected,
                    'episodes': ep_completed_this_rollout,
                    'loopTruncs': loop_truncs,
                    'loopRate': round(cur_loop_rate, 4),
                    'consecutiveHighLoop': consecutive_high_loop,
                }
                print(json.dumps(abort_msg, ensure_ascii=False), flush=True)
                raise RuntimeError(
                    f'Loop explosion circuit breaker tripped at update {update_idx}: '
                    f'{loop_truncs}/{ep_completed_this_rollout} ({cur_loop_rate:.1%}) for '
                    f'{consecutive_high_loop} consecutive updates'
                )

        summary = {
            'mode': 'b2_ppo_done',
            'tier': tier_eff,
            'config': run_cfg,
            'policyParams': count_trainable_params(model),
            'totalSteps': total_collected,
            'updates': update_idx,
            'elapsedSeconds': round(prior_elapsed + (time.perf_counter() - t_start), 1),
            'bestCheckpoint': str(out / 'best.pt'),
            'latestCheckpoint': str(out / 'latest.pt'),
            'trainStateCheckpoint': str(state_path),
            'finalWrAll': round(float(np.mean(recent_wins_all)), 4) if recent_wins_all else None,
            'finalWrVsV1': round(float(np.mean(recent_wins_v1)), 4) if recent_wins_v1 else None,
            'finalV1Games': len(recent_wins_v1),
            'finalWrVsRefV2': round(float(np.mean(recent_wins_ref)), 4) if recent_wins_ref else None,
            'finalRefV2Games': len(recent_wins_ref),
            'bestMeasuredWrVsV1': round(best_metric_wr, 4) if (best_metric_wr >= 0.0 and ref_v2_net is None) else None,
            'bestMeasuredWr': round(best_metric_wr, 4) if best_metric_wr >= 0.0 else None,
            'historyTail': history[-20:],
        }
        atomic_write_json(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def main():
    ap = argparse.ArgumentParser(description='Stage B2 / V2.3: Pure Self-Play PPO v2 (Encoder v9)')
    ap.add_argument('--init-checkpoint', type=str, required=True)
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--tier', type=str, default=DEFAULT_TIER)
    ap.add_argument('--v1-anchor', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--ref-v2-opponent', type=str, default='',
                    help='Optional frozen v2 reference checkpoint (e.g. V2.2) for League training & live tracking')
    ap.add_argument('--decks', type=str, default='all19')
    ap.add_argument('--learner-decks', type=str, default='',
                    help='Optional subset of decks played/trained ONLY by learner_seat while opponent uses --decks')
    ap.add_argument('--deck-weights', type=str, default='',
                    help='Optional per-deck sampling weights (e.g. preset-dragapult=3.0,preset-gardevoir=3.0)')
    ap.add_argument('--mirror-prob', type=float, default=0.25)
    ap.add_argument('--deck-jitter-prob', type=float, default=0.20,
                    help='Per-seat probability of mutating 1..K flexible trainer/energy slots so RL generalizes beyond fixed 60-card lists')
    ap.add_argument('--deck-jitter-slots', type=int, default=3,
                    help='Maximum card slots swapped when decklist jitter triggers (default 3)')
    ap.add_argument('--envs', type=int, default=32)
    ap.add_argument('--total-steps', type=int, default=3_000_000)
    ap.add_argument('--max-updates', type=int, default=0,
                    help='Optional exact cap on PPO outer rollout updates (0 = unlimited, controlled by --total-steps)')
    ap.add_argument('--rollout-steps', type=int, default=4096)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--minibatch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=4e-5)
    ap.add_argument('--lr-end', type=float, default=8e-6)
    ap.add_argument('--weight-decay', type=float, default=1e-4,
                    help='AdamW weight decay (set 0.0 in single-deck C-0 probes to prevent unused card embedding decay)')
    ap.add_argument('--critic-warmup-steps', type=int, default=50_000)
    ap.add_argument('--critic-warmup-lr', type=float, default=1.5e-4)
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--clip-ratio', type=float, default=0.18)
    ap.add_argument('--entropy-coef', type=float, default=0.003)
    ap.add_argument('--entropy-coef-end', type=float, default=0.001)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--anchor-kl-coef', type=float, default=0.025)
    ap.add_argument('--target-kl', type=float, default=0.025)
    ap.add_argument('--ppo-mode', type=str, default='transaction', choices=PPO_MODES)
    ap.add_argument('--cancel-credit', type=str, default='repeat_joint', choices=V2_CANCEL_CREDIT_MODES)
    ap.add_argument('--cancel-zero-entropy', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--loop-penalty', type=float, default=0.06)
    ap.add_argument('--loop-penalty-cap', type=float, default=0.36)
    ap.add_argument('--self-play-ratio', type=float, default=0.55)
    ap.add_argument('--snapshot-ratio', type=float, default=0.25)
    ap.add_argument('--v1-ratio', type=float, default=0.20)
    ap.add_argument('--ref-v2-ratio', type=float, default=0.0)
    ap.add_argument('--snapshot-every', type=int, default=15)
    ap.add_argument('--snapshot-pool-size', type=int, default=12)
    ap.add_argument('--checkpoint-every', type=int, default=20)
    ap.add_argument('--state-save-every', type=int, default=10)
    ap.add_argument('--resume-if-exists', action='store_true')
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202602)
    args = ap.parse_args()

    run_ppo_v2(
        init_checkpoint=args.init_checkpoint,
        output_dir=args.output,
        tier=args.tier,
        v1_anchor_path=(args.v1_anchor or None),
        ref_v2_opponent_path=(args.ref_v2_opponent or None),
        decks=args.decks,
        learner_decks=(args.learner_decks or None),
        deck_weights=(args.deck_weights or None),
        mirror_prob=args.mirror_prob,
        deck_jitter_prob=args.deck_jitter_prob,
        deck_jitter_slots=args.deck_jitter_slots,
        envs=args.envs,
        total_steps=args.total_steps,
        max_updates=args.max_updates,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        weight_decay=args.weight_decay,
        critic_warmup_steps=args.critic_warmup_steps,
        critic_warmup_lr=args.critic_warmup_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_ratio=args.clip_ratio,
        entropy_coef=args.entropy_coef,
        entropy_coef_end=args.entropy_coef_end,
        value_coef=args.value_coef,
        anchor_kl_coef=args.anchor_kl_coef,
        target_kl=args.target_kl,
        ppo_mode=args.ppo_mode,
        cancel_credit=args.cancel_credit,
        cancel_zero_entropy=args.cancel_zero_entropy,
        loop_penalty=args.loop_penalty,
        loop_penalty_cap=args.loop_penalty_cap,
        self_play_ratio=args.self_play_ratio,
        snapshot_ratio=args.snapshot_ratio,
        v1_ratio=args.v1_ratio,
        ref_v2_ratio=args.ref_v2_ratio,
        snapshot_every=args.snapshot_every,
        snapshot_pool_size=args.snapshot_pool_size,
        checkpoint_every=args.checkpoint_every,
        state_save_every=args.state_save_every,
        resume_if_exists=args.resume_if_exists,
        max_steps=args.max_steps,
        max_turns=args.max_turns,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
