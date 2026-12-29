"""Stage B3: 100% From-Scratch Standalone ValueNet v2 with 10-Dim Prize-Map Aux Head (Innovation 2b).

Key design guarantees:
  1. 100% RETRAINED FROM SCRATCH (`StandaloneValueNetV2`, `tier_b_224` ~2.44M params, 0 inheritance from V3).
  2. Strict decision-time alignment + per-item masking for all 10 auxiliary targets:
       [0..2] own_prizes_t1/t2/t3 (/6, masked if turn never occurred)
       [3..5] opp_prizes_t1/t2/t3 (/6, masked if turn never occurred)
       [6]    next_2_own_attacks (/2, masked if no upcoming own turn)
       [7]    next_opp_active_ko ({0,1}, masked if no upcoming opp turn)
       [8]    final_prize_margin ((opp_p - own_p)/6 in [-1, 1], always unmasked on terminated)
       [9]    remaining_turns_norm (min(20, final_turn - cur_turn)/20, always unmasked on terminated)
  3. Diverse off-policy coverage (greedy + exploratory temperature + optional mixed opponent policy)
     with balanced early/mid/late sampling and strict episode-level train/val split.
  4. Full calibration reporting (`val_bce`, `val_brier`, `val_sign_acc`, `val_corr`, `val_ece`,
     phase breakdown, and aux loss) + fail-loud checkpoint format.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv
from training.rl.network import collate as collate_v8
from training.stage9_value_net import _attack_made_progress, _attack_progress_snapshot
from training.v2.architectures_v2 import (
    AUX_V2_IDX,
    AUX_V2_TARGET_DIM,
    AUX_V2_TARGET_NAMES,
    build_v2_value_net,
    compute_value_v2_loss,
    count_trainable_params,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
    save_v2_value_checkpoint,
)
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    DEFAULT_TIER,
    DEFAULT_V1_TEACHER,
    SIM_SESSION_DEFAULTS,
    V2Session,
    ValueV2Sample,
    amp_autocast,
    atomic_write_json,
    compute_calibration_metrics,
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


class EpisodePrizeMapRecorder:
    """Decision-time-aligned trajectory recorder for all 10 Prize-Map auxiliary targets (Innovation 2b).

    Can be shared identically across Stage B3 (policy self-play) and Stage B4 (ExIt search trajectories)!
    """

    def __init__(self):
        self.snapshots: list[dict] = []       # recorded decision states
        self.turn_owner: dict[int, int] = {}  # turn_num -> acting seat
        self.turn_start_prizes: dict[int, tuple[int, int]] = {}
        self.turn_end_prizes: dict[int, tuple[int, int]] = {}
        self.attack_steps: list[tuple[int, int, int]] = []    # (step_idx, turn, seat)
        self.active_ko_steps: list[tuple[int, int, int]] = [] # (step_idx, turn, victim_seat)
        self._step_counter = 0
        self._seen_play = False
        self._prev_active_id: list[str | None] = [None, None]
        self._prev_active_stack_ids: list[set[str]] = [set(), set()]
        self._prev_ko_turn: list[object] = [None, None]
        self._prev_prizes: list[int] = [6, 6]
        self._prev_hand_counts: list[int] = [0, 0]
        self._pending_active_vanish: list[tuple[int, int] | None] = [None, None]
        self._pending_attack: tuple[int, int, int, dict] | None = None  # (step_idx, turn, actor_seat, before_snap)

    def _observe_board_state(self, pkt: dict) -> tuple[int, int, tuple[int, int]]:
        st = (pkt.get('observation') or {}).get('state') or {}
        phase = st.get('phase')
        is_term = bool(pkt.get('terminated'))
        turn = int(st.get('turn', 0) or 0)
        cur = int(st.get('current', 0) or 0)
        players = st.get('players') or []
        p0 = len(players[0].get('prizes') or []) if len(players) > 0 else 6
        p1 = len(players[1].get('prizes') or []) if len(players) > 1 else 6
        is_live_or_end = (phase in ('play', 'finished', 'ended') or is_term) and turn >= 1

        if is_live_or_end:
            if turn not in self.turn_owner:
                self.turn_owner[turn] = cur
                # Anchor turn start prizes from the previous turn's end prizes if this is a direct terminal jump
                prev_turns = [t for t in self.turn_end_prizes if t < turn]
                if (phase in ('finished', 'ended') or is_term) and prev_turns:
                    self.turn_start_prizes[turn] = self.turn_end_prizes[max(prev_turns)]
                else:
                    self.turn_start_prizes[turn] = (p0, p1)
            self.turn_end_prizes[turn] = (p0, p1)

            # Resolve pending multi-step attack progress (e.g. Phantom Dive counter placement / terminal KO)
            if self._pending_attack is not None:
                a_step, a_turn, a_seat, b_snap = self._pending_attack
                a_snap = _attack_progress_snapshot(pkt, a_seat)
                if _attack_made_progress(b_snap, a_snap):
                    self.attack_steps.append((a_step, a_turn, a_seat))
                    self._pending_attack = None
                elif is_term or phase in ('finished', 'ended') or turn > a_turn:
                    self._pending_attack = None

            # Cross-step active Pokemon KO tracking (handles split-step KO -> prize pick -> promote AND terminal KO!)
            if len(players) >= 2:
                p_counts = [p0, p1]
                h_counts = [len(players[0].get('hand') or []), len(players[1].get('hand') or [])]
                if self._seen_play:
                    for victim in (0, 1):
                        cur_act = players[victim].get('active')
                        cur_act_id = cur_act.get('id') if isinstance(cur_act, dict) else None
                        cur_stack_ids = (
                            {c.get('id') for c in (cur_act.get('stack') or []) if isinstance(c, dict) and c.get('id')}
                            if isinstance(cur_act, dict) else set()
                        )
                        cur_disc_ids = {
                            c.get('id') for c in (players[victim].get('discard') or [])
                            if isinstance(c, dict) and c.get('id')
                        }
                        opp = 1 - victim
                        ko_turn = players[victim].get('koTurn')
                        opp_took_prize = p_counts[opp] < self._prev_prizes[opp]
                        ko_turn_adv = (
                            ko_turn is not None
                            and int(ko_turn) == turn
                            and ko_turn != self._prev_ko_turn[victim]
                        )
                        prev_id = self._prev_active_id[victim]
                        prev_stack = self._prev_active_stack_ids[victim]
                        stack_to_discard = bool(prev_stack and (prev_stack & cur_disc_ids))

                        if prev_id is not None and cur_act_id != prev_id:
                            if stack_to_discard or (cur_act_id is None and (opp_took_prize or ko_turn_adv)):
                                self.active_ko_steps.append((self._step_counter, turn, victim))
                                self._pending_active_vanish[victim] = None
                            elif cur_act_id is None and h_counts[victim] > self._prev_hand_counts[victim]:
                                # Pickup to hand (e.g. Turo/Penny) -> NOT a KO
                                self._pending_active_vanish[victim] = None
                            elif cur_act_id is None:
                                self._pending_active_vanish[victim] = (self._step_counter, turn)
                        elif cur_act_id is None and self._pending_active_vanish[victim] is not None:
                            if stack_to_discard or opp_took_prize or ko_turn_adv:
                                v_step, v_turn = self._pending_active_vanish[victim]
                                self.active_ko_steps.append((v_step, v_turn, victim))
                                self._pending_active_vanish[victim] = None
                        elif cur_act_id is not None:
                            self._pending_active_vanish[victim] = None

                        self._prev_active_id[victim] = cur_act_id
                        self._prev_active_stack_ids[victim] = cur_stack_ids
                        self._prev_ko_turn[victim] = ko_turn
                else:
                    for victim in (0, 1):
                        cur_act = players[victim].get('active')
                        self._prev_active_id[victim] = cur_act.get('id') if isinstance(cur_act, dict) else None
                        self._prev_active_stack_ids[victim] = (
                            {c.get('id') for c in (cur_act.get('stack') or []) if isinstance(c, dict) and c.get('id')}
                            if isinstance(cur_act, dict) else set()
                        )
                        self._prev_ko_turn[victim] = players[victim].get('koTurn')
                    self._seen_play = True
                self._prev_prizes = p_counts
                self._prev_hand_counts = h_counts

        return turn, cur, (p0, p1)

    def record_decision(self, pkt: dict, seat: int, deck_id: str, packed_v9: dict, *, keep_prob: float = 1.0, rng: random.Random | None = None) -> int:
        step_i = self._step_counter
        self._step_counter += 1
        turn, _cur, (p0, p1) = self._observe_board_state(pkt)
        st = (pkt.get('observation') or {}).get('state') or {}
        if st.get('phase') != 'play' or turn < 1:
            return step_i
        if keep_prob < 1.0 and rng is not None and rng.random() > keep_prob:
            return step_i
        own_p = p0 if seat == 0 else p1
        opp_p = p1 if seat == 0 else p0
        tot_p = own_p + opp_p
        phase = 'early' if tot_p >= 10 else ('mid' if tot_p >= 6 else 'late')
        self.snapshots.append({
            'step_idx': step_i,
            'turn': turn,
            'seat': int(seat),
            'deck_id': deck_id,
            'phase': phase,
            'own_prizes': own_p,
            'opp_prizes': opp_p,
            'packed_v9': packed_v9,
        })
        return step_i

    def record_transition(self, prev_pkt: dict, after_pkt: dict, actor_seat: int, action_type: str | None) -> None:
        step_i = self._step_counter
        turn_prev, _, _ = self._observe_board_state(prev_pkt)
        if action_type == 'attack':
            self._pending_attack = (step_i, turn_prev, int(actor_seat), _attack_progress_snapshot(prev_pkt, actor_seat))
        self._observe_board_state(after_pkt)

    def finalize_samples(
        self,
        *,
        episode_id: int,
        final_pkt: dict,
        max_per_phase: int = 8,
        rng: random.Random | None = None,
        weight: float = 1.0,
    ) -> list[ValueV2Sample]:
        if not final_pkt.get('terminated'):
            return []
        rewards = final_pkt.get('rewards') or [0.0, 0.0]
        if abs(float(rewards[0])) < 0.5 and abs(float(rewards[1])) < 0.5:
            return []  # skip draws
        final_turn, _, (fp0, fp1) = self._observe_board_state(final_pkt)
        all_turns = sorted(self.turn_owner.keys())

        # Optional phase-balanced subsampling per game so late-game states aren't drowned out
        by_phase: dict[str, list[dict]] = {'early': [], 'mid': [], 'late': []}
        for sn in self.snapshots:
            by_phase[sn['phase']].append(sn)
        selected: list[dict] = []
        for ph in ('early', 'mid', 'late'):
            items = by_phase[ph]
            if max_per_phase > 0 and len(items) > max_per_phase:
                if rng is not None:
                    items = rng.sample(items, max_per_phase)
                else:
                    idxs = np.linspace(0, len(items) - 1, max_per_phase, dtype=int)
                    items = [items[j] for j in idxs]
            selected.extend(items)

        out: list[ValueV2Sample] = []
        for sn in selected:
            seat = sn['seat']
            opp = 1 - seat
            turn_i = sn['turn']
            step_i = sn['step_idx']
            win_t = 1.0 if float(rewards[seat]) > 0.5 else 0.0

            aux = np.zeros(AUX_V2_TARGET_DIM, dtype=np.float32)
            mask = np.zeros(AUX_V2_TARGET_DIM, dtype=np.float32)

            own_turns = [t for t in all_turns if t >= turn_i and self.turn_owner[t] == seat]
            opp_turns = [t for t in all_turns if t >= turn_i and self.turn_owner[t] == opp]

            # [0..2] own_prizes_t1 / t2 / t3
            for k in range(3):
                if k < len(own_turns):
                    tk = own_turns[k]
                    start_p = sn['own_prizes'] if (k == 0 and tk == turn_i) else self.turn_start_prizes[tk][seat]
                    end_p = self.turn_end_prizes[tk][seat]
                    taken = max(0, min(6, start_p - end_p))
                    aux[k] = taken / 6.0
                    mask[k] = 1.0

            # [3..5] opp_prizes_t1 / t2 / t3
            for k in range(3):
                if k < len(opp_turns):
                    tk = opp_turns[k]
                    start_p = sn['opp_prizes'] if (k == 0 and tk == turn_i) else self.turn_start_prizes[tk][opp]
                    end_p = self.turn_end_prizes[tk][opp]
                    taken = max(0, min(6, start_p - end_p))
                    aux[3 + k] = taken / 6.0
                    mask[3 + k] = 1.0

            # [6] next_2_own_attacks (/2.0)
            if own_turns:
                t_set = set(own_turns[:2])
                atk_turns = {t for (s_idx, t, a_seat) in self.attack_steps if s_idx >= step_i and a_seat == seat and t in t_set}
                aux[AUX_V2_IDX['next_2_own_attacks']] = min(2, len(atk_turns)) / 2.0
                mask[AUX_V2_IDX['next_2_own_attacks']] = 1.0

            # [7] next_opp_active_ko ({0, 1})
            if opp_turns:
                t_next_opp = opp_turns[0]
                koed = any(s_idx >= step_i and t == t_next_opp and vic == seat for (s_idx, t, vic) in self.active_ko_steps)
                aux[AUX_V2_IDX['next_opp_active_ko']] = 1.0 if koed else 0.0
                mask[AUX_V2_IDX['next_opp_active_ko']] = 1.0

            # [8] final_prize_margin in [-1, 1]
            final_own = fp0 if seat == 0 else fp1
            final_opp = fp1 if seat == 0 else fp0
            aux[AUX_V2_IDX['final_prize_margin']] = float(max(-1.0, min(1.0, (final_opp - final_own) / 6.0)))
            mask[AUX_V2_IDX['final_prize_margin']] = 1.0

            # [9] remaining_turns_norm in [0, 1]
            aux[AUX_V2_IDX['remaining_turns_norm']] = float(min(20.0, max(0.0, final_turn - turn_i)) / 20.0)
            mask[AUX_V2_IDX['remaining_turns_norm']] = 1.0

            out.append(ValueV2Sample(
                episode_id=episode_id,
                seat=seat,
                deck_id=sn['deck_id'],
                phase=sn['phase'],
                packed_v9=sn['packed_v9'],
                win_target=win_t,
                aux_targets=aux,
                aux_masks=mask,
                weight=float(weight),
            ))
        return out


def _sample_action(probs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, temp: float) -> int:
    legal = np.flatnonzero(mask)
    if len(legal) <= 1:
        return int(legal[0]) if len(legal) == 1 else 0
    p = np.maximum(np.asarray(probs[legal], dtype=np.float64), 0.0)
    if temp <= 1e-4:
        return int(legal[int(np.argmax(p))])
    logits = np.log(np.maximum(p, 1e-12)) / float(temp)
    logits -= float(logits.max())
    w = np.exp(np.clip(logits, -40.0, 40.0))
    ws = float(w.sum())
    if ws <= 0.0 or not np.isfinite(ws):
        return int(legal[int(np.argmax(p))])
    w /= ws
    return int(rng.choice(legal, p=w))


def collect_value_v2_dataset(
    *,
    policy_checkpoint: Path | str,
    games: int = 2000,
    envs: int = 16,
    deck_spec: str = 'all19',
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
    v1_opponent_path: Path | str | None = DEFAULT_V1_TEACHER,
    v1_mix_ratio: float = 0.25,
    explore_ratio: float = 0.40,
    explore_temp: float = 0.55,
    main_temp: float = 0.12,
    max_per_phase: int = 8,
    max_steps: int = 550,
    max_turns: int = 100,
    val_ratio: float = 0.10,
    device: str = 'auto',
    seed: int = 202603,
) -> dict:
    """Collect 10-dim Prize-Map labeled ValueNet v2 dataset via diverse engine self-play."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    n_envs = max(1, min(int(envs), int(games)))
    deck_ids, deck_specs = load_deck_pool(deck_spec, custom_deck_file=custom_deck_file)
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed + 23)

    t0 = time.perf_counter()
    samples: list[ValueV2Sample] = []
    completed = 0
    terminated_cnt = 0
    truncated_cnt = 0
    started_games = 0
    next_ep_id = 0

    with ParallelPokemonEnv(size=n_envs, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        encoder_v9 = EncoderV9(catalog)
        pol_v2, _ = load_v2_policy_checkpoint(Path(policy_checkpoint), encoder_v9, device=dev)
        v1_net, v8_enc = None, None
        if v1_opponent_path and Path(v1_opponent_path).exists() and v1_mix_ratio > 0.0:
            v1_net, v8_enc, _ = load_v1_teacher(v1_opponent_path, catalog, dev)

        slots = [None] * n_envs

        def _start_slot(slot_i: int):
            nonlocal started_games, next_ep_id
            if started_games >= games:
                slots[slot_i] = None
                return
            ep_id = next_ep_id
            next_ep_id += 1
            started_games += 1
            d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=0.25)
            ep_seed = int((seed * 997 + ep_id * 7919 + 41) & 0x7fffffff)
            pkt = env.reset(seed=ep_seed, decks=[deck_specs[d0], deck_specs[d1]], first=rng_py.randrange(2), env_id=slot_i)
            dl0 = pkt['observation']['state']['players'][0].get('deckList')
            dl1 = pkt['observation']['state']['players'][1].get('deckList')
            sessions = [
                V2Session(encoder_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl0),
                V2Session(encoder_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=dl1),
            ]
            use_v1_seat = rng_py.randrange(2) if (v1_net is not None and rng_py.random() < v1_mix_ratio) else -1
            temp = explore_temp if rng_py.random() < explore_ratio else main_temp
            slots[slot_i] = {
                'ep_id': ep_id,
                'decks': (d0, d1),
                'pkt': pkt,
                'sessions': sessions,
                'v1_seat': use_v1_seat,
                'temp': temp,
                'recorder': EpisodePrizeMapRecorder(),
            }

        for i in range(n_envs):
            _start_slot(i)

        while any(s is not None for s in slots):
            step_cmds = []
            pending_meta = {}
            need_v2 = []
            need_v1 = []

            for i, sl in enumerate(slots):
                if sl is None:
                    continue
                pkt = sl['pkt']
                if pkt.get('terminated') or pkt.get('truncated') or pkt.get('decision') is None:
                    if pkt.get('terminated'):
                        terminated_cnt += 1
                        ep_samples = sl['recorder'].finalize_samples(
                            episode_id=sl['ep_id'], final_pkt=pkt,
                            max_per_phase=max_per_phase, rng=rng_py,
                        )
                        samples.extend(ep_samples)
                    else:
                        truncated_cnt += 1
                    completed += 1
                    if completed % max(1, min(100, games // 10 or 1)) == 0 or completed == games:
                        el = time.perf_counter() - t0
                        print(json.dumps({
                            'mode': 'b3_value_collect_progress',
                            'completed': completed,
                            'total': games,
                            'samples': len(samples),
                            'elapsedSeconds': round(el, 1),
                        }, ensure_ascii=False), flush=True)
                    _start_slot(i)
                    continue

                seat = int(pkt['player'])
                sess = sl['sessions'][seat]
                forced = sess.forced_request(pkt)
                if forced is not None:
                    step_cmds.append((i, forced))
                    pending_meta[i] = ('forced', seat, pkt, None)
                    continue

                enc_v9, fb = sess.prepare(pkt)
                if fb['stop']:
                    sl['pkt'] = env.truncate('policy_loop', env_id=i)
                    continue

                # Record action-node states (exact match to MCTS leaf evaluation!)
                if (pkt.get('decision') or {}).get('kind') == 'action':
                    sl['recorder'].record_decision(pkt, seat, sl['decks'][seat], pack_encoded_v9(enc_v9))

                if seat == sl['v1_seat'] and v1_net is not None:
                    enc_v8 = v8_enc.encode(pkt, sess.controller, sess.history)
                    need_v1.append((i, seat, pkt, enc_v8))
                else:
                    need_v2.append((i, seat, pkt, enc_v9))

            if need_v2:
                b2 = collate_v9([r[3] for r in need_v2], dev)
                with torch.no_grad():
                    with amp_autocast(dev, amp_dtype):
                        dist2, v2 = pol_v2(b2)
                    p2_np = dist2.probs.float().cpu().numpy()
                    v2_l = v2.float().cpu().tolist()
                for row_i, (slot_i, seat, pkt, enc_v9) in enumerate(need_v2):
                    sl = slots[slot_i]
                    act_i = _sample_action(p2_np[row_i], enc_v9.mask, rng_np, sl['temp'])
                    a_type = None
                    if (pkt.get('decision') or {}).get('kind') == 'action':
                        cands = pkt['decision'].get('candidates') or []
                        if act_i < len(cands):
                            a_type = cands[act_i]['action'].get('type')
                    sess = sl['sessions'][seat]
                    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, float(v2_l[row_i]), capture_trace=False)
                    if sel is None:
                        sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        step_cmds.append((slot_i, sel))
                        pending_meta[slot_i] = ('step', seat, pkt, a_type, ctrl, tok, sel, tr)

            if need_v1 and v1_net is not None:
                b1 = collate_v8([r[3] for r in need_v1], dev)
                with torch.no_grad():
                    with amp_autocast(dev, amp_dtype):
                        dist1, v1 = v1_net(b1)
                    p1_np = dist1.probs.float().cpu().numpy()
                    v1_l = v1.float().cpu().tolist()
                for row_i, (slot_i, seat, pkt, enc_v8) in enumerate(need_v1):
                    sl = slots[slot_i]
                    act_i = _sample_action(p1_np[row_i], enc_v8.mask, rng_np, sl['temp'])
                    a_type = None
                    if (pkt.get('decision') or {}).get('kind') == 'action':
                        cands = pkt['decision'].get('candidates') or []
                        if act_i < len(cands):
                            a_type = cands[act_i]['action'].get('type')
                    sess = sl['sessions'][seat]
                    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, float(v1_l[row_i]), capture_trace=False)
                    if sel is None:
                        sl['pkt'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        step_cmds.append((slot_i, sel))
                        pending_meta[slot_i] = ('step', seat, pkt, a_type, ctrl, tok, sel, tr)

            if step_cmds:
                after_map = env.step_many(step_cmds)
                for slot_i, after in after_map.items():
                    sl = slots[slot_i]
                    meta = pending_meta[slot_i]
                    if meta[0] == 'forced':
                        _, seat, p_before, a_type = meta
                        sl['recorder'].record_transition(p_before, after, seat, a_type)
                        sl['pkt'] = after
                        for s in sl['sessions']:
                            s.result(after)
                    else:
                        _, seat, p_before, a_type, ctrl, tok, sel, tr = meta
                        sl['recorder'].record_transition(p_before, after, seat, a_type)
                        sl['pkt'], _ = sl['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                        sl['sessions'][1 - seat].result(sl['pkt'])

        train_samples, val_samples, split_meta = split_train_val_non_overlapping(
            samples, val_ratio=val_ratio, seed=seed + 777
        )

        phase_counts = dict(Counter(s.phase for s in samples))
        return {
            'catalog': catalog,
            'encoderMeta': encoder_v9.metadata,
            'auxTargetNames': list(AUX_V2_TARGET_NAMES),
            'train': train_samples,
            'val': val_samples,
            'stats': {
                'games': completed,
                'terminated': terminated_cnt,
                'truncated': truncated_cnt,
                'trainSamples': len(train_samples),
                'valSamples': len(val_samples),
                **split_meta,
                'phaseCounts': phase_counts,
                'decksCovered': len({s.deck_id for s in samples}),
                'collectionSeconds': round(time.perf_counter() - t0, 2),
                'seed': seed,
            },
        }


def _evaluate_value_v2(model, samples: list[ValueV2Sample], batch_size: int, device: str, amp_dtype, aux_coef: float) -> dict:
    model.eval()
    all_probs, all_targets, all_phases = [], [], []
    aux_loss_sum = 0.0
    total_n = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            batch = collate_v9([unpack_encoded_v9(s.packed_v9) for s in chunk], device)
            win_t = torch.tensor([s.win_target for s in chunk], dtype=torch.float32, device=device)
            aux_t = torch.from_numpy(np.stack([s.aux_targets for s in chunk], axis=0)).to(device)
            aux_m = torch.from_numpy(np.stack([s.aux_masks for s in chunk], axis=0)).to(device)
            with amp_autocast(device, amp_dtype):
                w_logit, a_raw = model.forward_heads(batch)
                _, stats = compute_value_v2_loss(w_logit.float(), a_raw.float(), win_t, aux_targets=aux_t, aux_masks=aux_m, label_smoothing=0.0, aux_coef=aux_coef)

            probs = torch.sigmoid(w_logit.float()).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(np.asarray([s.win_target for s in chunk], dtype=np.float64))
            all_phases.extend([s.phase for s in chunk])
            aux_loss_sum += stats['aux_loss'] * len(chunk)
            total_n += len(chunk)

    p_cat = np.concatenate(all_probs) if all_probs else np.zeros(0)
    y_cat = np.concatenate(all_targets) if all_targets else np.zeros(0)
    overall = compute_calibration_metrics(p_cat, y_cat)
    overall['aux_loss'] = round(aux_loss_sum / max(1, total_n), 5)
    by_phase = {}
    for ph in ('early', 'mid', 'late'):
        idxs = [i for i, p in enumerate(all_phases) if p == ph]
        if idxs:
            by_phase[ph] = compute_calibration_metrics(p_cat[idxs], y_cat[idxs])
    return {'overall': overall, 'byPhase': by_phase}


def train_value_v2(
    dataset: dict,
    *,
    output_dir: Path | str,
    tier: str = DEFAULT_TIER,
    init_checkpoint: Path | str | None = None,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    weight_decay: float = 1e-3,
    dropout: float = 0.15,
    label_smoothing: float = 0.03,
    aux_coef: float = 0.35,
    max_grad_norm: float = 1.0,
    device: str = 'auto',
    seed: int = 202603,
) -> dict:
    """Train `StandaloneValueNetV2` (100% from scratch by default) with 10-dim Prize-Map aux loss."""
    dev = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder_v9 = EncoderV9(dataset['catalog'])
    if init_checkpoint:
        model, ckpt_m = load_v2_value_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
        tier = str(ckpt_m.get('tier') or tier)
    else:
        model = build_v2_value_net(encoder_v9, tier=tier, dropout=dropout).to(dev)

    train_samples: list[ValueV2Sample] = dataset['train']
    val_samples: list[ValueV2Sample] = dataset['val']
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = make_grad_scaler(amp_dtype)

    steps_per_epoch = max(1, math.ceil(len(train_samples) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))
    global_step = 0

    best_bce = float('inf')
    best_val = None
    epoch0_val = None
    promoted = False
    history = []

    if init_checkpoint:
        epoch0_val = _evaluate_value_v2(model, val_samples, batch_size, dev, amp_dtype, aux_coef)
        best_bce = float(epoch0_val['overall']['bce'])
        best_val = epoch0_val
        save_v2_value_checkpoint(
            out / 'best.pt', model, encoder_v9, tier=tier,
            meta={'stage': 'b3_value_refine', 'epoch': 0, 'val': epoch0_val, 'promoted': False},
        )

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_samples)))
        random.shuffle(order)
        tr_win_sum, tr_aux_sum, tr_n = 0.0, 0.0, 0
        t_ep = time.perf_counter()

        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            chunk = [train_samples[j] for j in idxs]
            batch = collate_v9([unpack_encoded_v9(s.packed_v9) for s in chunk], dev)
            win_t = torch.tensor([s.win_target for s in chunk], dtype=torch.float32, device=dev)
            aux_t = torch.from_numpy(np.stack([s.aux_targets for s in chunk], axis=0)).to(dev)
            aux_m = torch.from_numpy(np.stack([s.aux_masks for s in chunk], axis=0)).to(dev)
            weights = torch.tensor([s.weight for s in chunk], dtype=torch.float32, device=dev)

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
                w_logit, a_raw = model.forward_heads(batch)
                loss, st_d = compute_value_v2_loss(
                    w_logit.float(), a_raw.float(), win_t,
                    aux_targets=aux_t, aux_masks=aux_m,
                    label_smoothing=label_smoothing, aux_coef=aux_coef,
                    sample_weights=weights,
                )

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
            tr_win_sum += st_d['win_loss'] * n
            tr_aux_sum += st_d['aux_loss'] * n
            tr_n += n

        val_res = _evaluate_value_v2(model, val_samples, batch_size, dev, amp_dtype, aux_coef)
        ov = val_res['overall']
        row = {
            'epoch': ep,
            'train_win_loss': round(tr_win_sum / max(1, tr_n), 5),
            'train_aux_loss': round(tr_aux_sum / max(1, tr_n), 5),
            'val': ov,
            'lr': round(cur_lr, 7),
            'seconds': round(time.perf_counter() - t_ep, 1),
        }
        history.append(row)
        print(json.dumps({'mode': 'b3_value_epoch', **row}, ensure_ascii=False), flush=True)

        save_v2_value_checkpoint(
            out / 'latest.pt', model, encoder_v9, tier=tier,
            meta={'stage': 'b3_value', 'epoch': ep, 'val': val_res},
        )
        if ov['bce'] < best_bce:
            best_bce = ov['bce']
            best_val = val_res
            promoted = True
            save_v2_value_checkpoint(
                out / 'best.pt', model, encoder_v9, tier=tier,
                meta={'stage': 'b3_value_refine' if init_checkpoint else 'b3_value', 'epoch': ep, 'val': val_res, 'promoted': True},
            )

    summary = {
        'mode': 'b3_value_done',
        'tier': tier,
        'valueParams': count_trainable_params(model),
        'output': str(out),
        'bestCheckpoint': str(out / 'best.pt'),
        'datasetStats': dataset['stats'],
        'epoch0Val': epoch0_val,
        'promoted': promoted,
        'bestVal': best_val,
        'history': history,
    }
    atomic_write_json(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def merge_value_v2_datasets(
    base_dataset: dict,
    extra_dataset: dict,
    *,
    extra_weight: float = 2.0,
) -> dict:
    """Merge a base B3 ValueNet dataset with an independent extra dataset (e.g. B4 strong-search value export).

    Preserves each source's pre-existing episode-level train/val split with zero overlap by offsetting
    `extra_dataset` episode IDs, and applies `extra_weight` to extra training samples.
    """
    base_train = list(base_dataset.get('train') or [])
    base_val = list(base_dataset.get('val') or [])
    extra_train_raw = list(extra_dataset.get('train') or [])
    extra_val_raw = list(extra_dataset.get('val') or [])

    max_base_ep = max([int(s.episode_id) for s in (base_train + base_val)], default=0)
    ep_offset = max_base_ep + 10_000

    def _clone_sample(s: ValueV2Sample, weight_mult: float) -> ValueV2Sample:
        return ValueV2Sample(
            episode_id=int(s.episode_id) + ep_offset,
            seat=int(s.seat),
            deck_id=str(s.deck_id),
            phase=str(s.phase),
            packed_v9=s.packed_v9,
            win_target=float(s.win_target),
            aux_targets=s.aux_targets,
            aux_masks=s.aux_masks,
            weight=float(s.weight) * float(weight_mult),
        )

    extra_train = [_clone_sample(s, extra_weight) for s in extra_train_raw]
    extra_val = [_clone_sample(s, 1.0) for s in extra_val_raw]

    merged_train = base_train + extra_train
    merged_val = base_val + extra_val

    base_stats = dict(base_dataset.get('stats') or {})
    extra_stats = dict(extra_dataset.get('stats') or {})
    return {
        'catalog': base_dataset['catalog'],
        'encoderMeta': base_dataset.get('encoderMeta'),
        'auxTargetNames': base_dataset.get('auxTargetNames', list(AUX_V2_TARGET_NAMES)),
        'train': merged_train,
        'val': merged_val,
        'stats': {
            **base_stats,
            'trainSamples': len(merged_train),
            'valSamples': len(merged_val),
            'baseTrainSamples': len(base_train),
            'baseValSamples': len(base_val),
            'extraTrainSamples': len(extra_train),
            'extraValSamples': len(extra_val),
            'extraWeight': float(extra_weight),
            'valIndependentEpisodes': int(base_stats.get('valIndependentEpisodes', 0)) + int(extra_stats.get('valIndependentEpisodes', 0)),
            'source': 'b3_plus_b4_strong_search',
        },
    }


def main():
    ap = argparse.ArgumentParser(description='Stage B3: 100% From-Scratch ValueNet v2 (10-dim Prize-Map Aux)')
    ap.add_argument('--policy', type=str, default='', help='v2 policy checkpoint for trajectory collection (optional when --dataset-cache exists)')
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--tier', type=str, default=DEFAULT_TIER)
    ap.add_argument('--v1-opponent', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--decks', type=str, default='all19')
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--envs', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-end', type=float, default=3e-5)
    ap.add_argument('--aux-coef', type=float, default=0.35)
    ap.add_argument('--dataset-cache', type=str, default='')
    ap.add_argument('--extra-dataset', type=str, default='', help='Optional extra ValueV2 dataset (e.g. b4-exit/value_dataset.pt) to mix in for refinement')
    ap.add_argument('--extra-weight', type=float, default=2.0, help='Sample weight multiplier for --extra-dataset training samples')
    ap.add_argument('--init-checkpoint', type=str, default='')
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202603)
    args = ap.parse_args()

    cache_p = Path(args.dataset_cache) if args.dataset_cache else None
    if cache_p and cache_p.exists():
        dataset = torch.load(cache_p, map_location='cpu', weights_only=False)
    else:
        if not args.policy:
            raise SystemExit('ERROR: --policy is required when --dataset-cache does not exist')
        dataset = collect_value_v2_dataset(
            policy_checkpoint=args.policy,
            games=args.games,
            envs=args.envs,
            deck_spec=args.decks,
            v1_opponent_path=(args.v1_opponent or None),
            device=args.device,
            seed=args.seed,
        )
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dataset, cache_p)

    if args.extra_dataset:
        extra_p = Path(args.extra_dataset)
        if extra_p.exists():
            extra_ds = torch.load(extra_p, map_location='cpu', weights_only=False)
            dataset = merge_value_v2_datasets(dataset, extra_ds, extra_weight=args.extra_weight)

    train_value_v2(
        dataset,
        output_dir=args.output,
        tier=args.tier,
        init_checkpoint=(args.init_checkpoint or None),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        aux_coef=args.aux_coef,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
