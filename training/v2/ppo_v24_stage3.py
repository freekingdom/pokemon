"""V2.4 Stage-3 Trainer: Transaction-Level Joint-Path PPO + Reverse Curriculum + Sync-CRN Multi-Branch L_aux.

Breaks through the Stage-2 single-trajectory PPO deal-noise plateau (`b=57, c=57, Delta J = 0%`)
under 100% pure autonomous RL (zero human gameplay data, zero hardcoded card-name rules,
strict zero hidden-card leakage `TV == 0.0`):

  1. Live Zero-Leak Reverse Curriculum (`--comeback-start-prob 0.15`):
     - Continuously harvests clean mid-game `action`-boundary snapshots (`Turn >= 4`, prize deficit
       `-1 / -2 / -3+`) directly from live Turn-1 training episodes (`export_slot` + public belief),
       with an isolated startup pre-fill so curriculum starts are active from Update 1 and maintain
       0.0% overlap with evaluation benchmark `comeback_200.json.gz` or `Seed A/B/C`.
     - Starts 15% of episodes directly from stratified mid-game deficit positions (with fresh
       `rng_seed` and full `PublicMemoryTracker` continuity), forcing the learner & online critic
       to practice comeback play at 6x-8x higher density.
  2. Synchronized Common Random Numbers (`Sync-CRN`) Multi-Branch Counterfactual Verification (`L_aux`):
     - At high-leverage learner decisions (`choice` tutor/discard/target menus and mid-game/deficit
       `action` menus), determinizes `K` closed-deck hidden worlds strictly from player-visible
       state + `PublicMemoryTracker` (`0.0%` hidden-info leakage).
     - Forks each world `W_k` into `M` synchronized copies (identical opponent hand, prizes, deck
       order, and RNG seed) testing top-`M-1` policy priors + 1 distinct exploration candidate
       (including multi-pick discard/tutor completion inside `ChoiceController`!).
     - Rolls all `B * K * M` branches forward lock-step in parallel across all `n_envs` Node
       `search-env.mjs` processes + batched GPU inference for `H` steps, scoring terminal `+-1.0`
       or player-perspective Dual-Value (`StandaloneValueNetV2 + model.critic`) leaves.
     - Accepts ONLY strictly verified counterfactual winners (`mean_gain >= min_gain`, `LCB > 0.02`,
       `wins >= losses + 2`) into a rolling `verified_aux_buffer` and distills them gently alongside
       Transaction PPO (`L_total = L_ppo + value_coef * L_v - ent_coef * H + aux_coef * L_aux`).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from itertools import groupby
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.rl.choices import ChoiceController
from training.rl.is_mcts import (
    _extract_choice_replay_deck_constraints,
    _revealed_coin_flips,
    _revealed_confusion_flips,
    canonical_action_signature,
    deterministic_argmax_probs,
    semantic_choice_selection,
)
from training.rl.network import collate as collate_v8
from training.rl.ppo import (
    Transition,
    scale_advantages,
    transaction_batches,
)
from training.v2.architectures_v2 import (
    _atomic_save,
    count_trainable_params,
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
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
from training.v2.eval_v2 import _advance_tx_root
from training.v2.ppo_v2 import (
    V2_CANCEL_CREDIT_MODES,
    _finish_tx_records,
    _legal_reverse_kl,
    _merge_tiny_tail_tx_batch,
    _set_critic_only_mode,
    _settle_last_action_result_tx,
    _settle_slot_if_done_tx,
    _should_update_best_checkpoint,
    _value_only_v2,
)
from training.v2.public_memory import PublicMemoryTracker


# ---------------------------------------------------------------------------
# Multi-Process Pipelined `ParallelSearchEnv` (Live Rollout + Curriculum + Sync-CRN)
# ---------------------------------------------------------------------------

class _SearchWorkerPipe:
    """Thin pipelined JSONL RPC client over one `tools/search-env.mjs` Node subprocess."""

    def __init__(self, *, custom_deck_file: Path | str | None, max_steps: int, max_turns: int, node: str = 'node'):
        root = Path(__file__).resolve().parents[2]
        worker_js = root / 'tools' / 'search-env.mjs'
        self._proc = subprocess.Popen(
            [node, str(worker_js)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            bufsize=1,
        )
        self._serial = 0
        opts = {'maxSteps': int(max_steps), 'maxTurns': int(max_turns)}
        if custom_deck_file:
            opts['customDeckFile'] = str(custom_deck_file)
        self.call('configure', options=opts)

    def send(self, command: str, **fields) -> int:
        self._serial += 1
        req = {'requestId': self._serial, 'command': command, **fields}
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
        self._proc.stdin.flush()
        return self._serial

    def recv(self, expected_id: int):
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError('search-env worker exited unexpectedly')
        resp = json.loads(line)
        if resp.get('requestId') != expected_id:
            raise RuntimeError(f"search-env out-of-sequence response: {resp.get('requestId')} != {expected_id}")
        if 'error' in resp:
            raise ValueError(resp['error']['message'])
        return resp['result']

    def call(self, command: str, **fields):
        return self.recv(self.send(command, **fields))

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self.call('shutdown')
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=1)
                except Exception:
                    pass
        for pipe in (self._proc.stdin, self._proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


class ParallelSearchEnv:
    """Pool of `size` parallel Node `search-env.mjs` processes supporting:
      - Standard `ParallelPokemonEnv` rollout API (`catalog`, `reset`, `step_many`, `final_view`, `truncate`)
      - Zero-leak mid-game Reverse Curriculum (`export_live_snapshot`, `load_live_snapshot`)
      - Parallel multi-worker `Sync-CRN` counterfactual simulation RPCs!
    """

    LIVE_SLOT = 'live'

    def __init__(
        self,
        *,
        size: int = 12,
        custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
        max_steps: int = 550,
        max_turns: int = 100,
    ):
        self.size = max(1, int(size))
        self.max_steps = int(max_steps)
        self.max_turns = int(max_turns)
        self.workers = [
            _SearchWorkerPipe(
                custom_deck_file=custom_deck_file,
                max_steps=max_steps,
                max_turns=max_turns,
            )
            for _ in range(self.size)
        ]

    def __enter__(self) -> 'ParallelSearchEnv':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def catalog(self) -> dict:
        return self.workers[0].call('catalog')

    def reset(self, *, seed: int, decks: list, first: int, env_id: int = 0) -> dict:
        res = self.workers[int(env_id)].call(
            'reset_slot',
            slotId=self.LIVE_SLOT,
            seed=int(seed),
            decks=list(decks),
            first=int(first),
        )
        return res['packet']

    def load_live_snapshot(self, snapshot: dict, *, rng_seed: int, env_id: int = 0) -> dict:
        res = self.workers[int(env_id)].call(
            'load_slot',
            slotId=self.LIVE_SLOT,
            snapshot=snapshot,
            rngSeed=int(rng_seed),
        )
        return res['packet']

    def export_live_snapshot(self, env_id: int = 0) -> dict:
        res = self.workers[int(env_id)].call('export_slot', slotId=self.LIVE_SLOT)
        return res['snapshot']

    def final_view(self, seat: int, *, env_id: int = 0) -> dict:
        res = self.workers[int(env_id)].call('final_view', slotId=self.LIVE_SLOT, seat=int(seat))
        return res['packet']

    def truncate(self, reason: str = 'policy_loop', *, env_id: int = 0) -> dict:
        res = self.workers[int(env_id)].call('truncate_slot', slotId=self.LIVE_SLOT, reason=str(reason))
        return res['packet']

    def step_many(self, commands: list[tuple[int, dict]]) -> dict[int, dict]:
        """Pipelined concurrent step across all active live rollout slots."""
        pending: list[tuple[int, int]] = []
        for env_id, sel in commands:
            rid = self.workers[int(env_id)].send(
                'batch_step',
                commands=[{'slotId': self.LIVE_SLOT, 'selection': sel}],
            )
            pending.append((int(env_id), rid))
        out: dict[int, dict] = {}
        for env_id, rid in pending:
            res_list = self.workers[env_id].recv(rid)
            item = res_list[0]
            if 'error' in item:
                raise ValueError(f"Live slot {env_id} step error: {item['error']['message']}")
            out[env_id] = item['transition']
        return out

    def parallel_call(self, per_worker_reqs: dict[int, tuple[str, dict]]) -> dict[int, object]:
        """Send 1 batched RPC to each participating worker concurrently, then collect all responses."""
        pending = []
        for w_idx, (cmd, fields) in per_worker_reqs.items():
            rid = self.workers[w_idx].send(cmd, **fields)
            pending.append((w_idx, rid))
        return {w_idx: self.workers[w_idx].recv(rid) for w_idx, rid in pending}


# ---------------------------------------------------------------------------
# Zero-Leak Memory Belief Export & Reverse Curriculum Pool
# ---------------------------------------------------------------------------

def export_public_belief_dict(mem: PublicMemoryTracker) -> dict:
    """Export strictly player-visible public memory (never touches hidden zones!)."""
    return {
        'ownDeckList': dict(mem.own_deck_list) if mem.own_deck_list else None,
        'ownPrizeExact': dict(mem.own_prize_exact),
        'knownOppHand': dict(mem.known_opp_hand),
        'revealedOppKeys': sorted(mem.revealed_opp_keys),
    }


class StratifiedCurriculumPool:
    """Rolling stratified mid-game prize-deficit buffer (`behind_1`, `behind_2`, `behind_3plus`)."""

    def __init__(self, max_per_stratum: int = 256):
        self.max_per_stratum = max(16, int(max_per_stratum))
        self.buckets: dict[str, deque[dict]] = {
            'behind_1': deque(maxlen=self.max_per_stratum),
            'behind_2': deque(maxlen=self.max_per_stratum),
            'behind_3plus': deque(maxlen=self.max_per_stratum),
        }

    def __len__(self) -> int:
        return sum(len(b) for b in self.buckets.values())

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.buckets.items()}

    @staticmethod
    def stratum_for_deficit(deficit: int) -> str | None:
        if deficit == 1:
            return 'behind_1'
        if deficit == 2:
            return 'behind_2'
        if deficit >= 3:
            return 'behind_3plus'
        return None

    def add(self, item: dict) -> None:
        st = item.get('stratum')
        if st in self.buckets:
            self.buckets[st].append(item)

    def sample(self, rng: random.Random, *, allowed_decks: set[str] | None = None) -> dict | None:
        non_empty = [(k, b) for k, b in self.buckets.items() if len(b) > 0]
        if not non_empty:
            return None
        # Target 40% (-1 prize) / 36% (-2 prizes) / 24% (-3+ prizes) matching comeback distribution
        target_w = {'behind_1': 0.40, 'behind_2': 0.36, 'behind_3plus': 0.24}
        ks = [k for k, _ in non_empty]
        ws = [target_w.get(k, 0.33) for k in ks]
        chosen_k = rng.choices(ks, weights=ws, k=1)[0]
        cand_list = list(self.buckets[chosen_k])
        if allowed_decks:
            filtered = [x for x in cand_list if x.get('deficit_deck') in allowed_decks]
            if filtered:
                cand_list = filtered
        return rng.choice(cand_list)

    def export_state(self, max_each: int = 96) -> dict[str, list[dict]]:
        return {k: list(v)[-max_each:] for k, v in self.buckets.items()}

    def load_state(self, payload: dict | None) -> None:
        if not isinstance(payload, dict):
            return
        for k, b in self.buckets.items():
            items = payload.get(k)
            if isinstance(items, list):
                b.clear()
                for it in items[-self.max_per_stratum:]:
                    if isinstance(it, dict) and 'snapshot' in it:
                        b.append(it)


def _check_curriculum_capture_eligibility(pkt: dict) -> tuple[bool, int, str | None]:
    """Return `(eligible, deficit_seat, stratum)` when `pkt` is a clean mid-game deficit action boundary."""
    if pkt.get('terminated') or pkt.get('truncated'):
        return False, -1, None
    d = pkt.get('decision') or {}
    if d.get('kind') != 'action':
        return False, -1, None
    state = (pkt.get('observation') or {}).get('state') or {}
    if state.get('phase') != 'play':
        return False, -1, None
    turn = int(state.get('turn') or 0)
    if turn < 4:
        return False, -1, None
    seat = int(pkt.get('player', 0))
    players = state.get('players') or []
    if len(players) < 2:
        return False, -1, None
    own_p = len(players[seat].get('prizes') or [])
    opp_p = len(players[1 - seat].get('prizes') or [])
    if own_p <= 0 or opp_p <= 0:
        return False, -1, None
    deficit = own_p - opp_p
    stratum = StratifiedCurriculumPool.stratum_for_deficit(deficit)
    if stratum is None:
        return False, -1, None
    return True, seat, stratum


# ---------------------------------------------------------------------------
# Sync-CRN Candidate Selection & Parallel Multi-World Counterfactual Verifier
# ---------------------------------------------------------------------------

@dataclass
class SyncCRNProbeCandidate:
    priority: float
    seat: int
    deck_id: str
    kind: str                      # 'action' | 'choice'
    packet: dict
    packed_v9: dict
    prior_probs: np.ndarray        # float32 [K_legal_pad]
    mask: np.ndarray               # bool [K_legal_pad]
    tx_root: dict | None
    controller_selected: list[int]
    controller_amount: int | None
    belief_dict: dict
    memory_snap: PublicMemoryTracker
    own_deck_list: dict[str, int] | None


@dataclass
class VerifiedAuxSample:
    packed_v9: dict
    target_probs: np.ndarray       # float16 [K]
    weight: float
    is_flip: bool
    gain: float
    deck_id: str
    uses: int = 0


def _option_dedup_key(pkt: dict, ctrl: ChoiceController, tok_idx: int) -> str:
    """Group identical physical card copies (e.g. 3x Basic Fire Energy in deck/hand) so Sync-CRN tests distinct tactics."""
    tokens, _ = ctrl.menu()
    tok = tokens[tok_idx]
    d = pkt['decision']
    if d['kind'] == 'action':
        cand = d['candidates'][tok.index]
        act = cand['action']
        feat = cand.get('features') or {}
        atype = act.get('type', '')
        ck = feat.get('cardKey') or ''
        if atype == 'play':
            return f"play:{ck}:{act.get('targetId', '')}"
        return f"{atype}:{ck}:{act.get('index', '')}:{act.get('id', '')}"
    if tok.kind != 'option':
        return f'op:{tok.kind}:{tok.index}'
    opts = (d.get('choice') or {}).get('options') or []
    if 0 <= tok.index < len(opts):
        o = opts[tok.index]
        if o.get('mon') and isinstance(o['mon'], dict):
            st = o['mon'].get('stack') or []
            top_k = st[-1].get('key', '') if st else ''
            return f"mon:{o['mon'].get('id')}:{top_k}"
        if o.get('card') and isinstance(o['card'], dict) and not o['card'].get('hidden'):
            return f"card:{o['card'].get('key', tok.index)}"
    return f'opt:{tok.index}'


def _select_synccrn_tokens(
    pkt: dict,
    ctrl: ChoiceController,
    mask: np.ndarray,
    prior: np.ndarray,
    catalog_cards: dict,
    max_cands: int,
    rng: random.Random,
) -> list[int]:
    """Select `[top1, top_distinct..., 1_explore_slot]` with 0 hardcoded card names!"""
    legal = [int(i) for i in np.flatnonzero(mask)]
    if len(legal) <= 1:
        return legal
    tokens, _ = ctrl.menu()
    d = pkt['decision']
    if d['kind'] == 'action':
        cands = d.get('candidates') or []
        non_concede = [
            i for i in legal
            if tokens[i].kind == 'action' and cands[tokens[i].index]['action'].get('type') != 'concede'
        ]
        if len(non_concede) >= 2:
            legal = non_concede

    top1 = deterministic_argmax_probs(prior, mask)
    if top1 not in legal:
        top1 = legal[0]

    if d['kind'] == 'choice':
        non_cancel = [i for i in legal if tokens[i].kind not in ('cancel', 'back')]
        if len(non_cancel) >= 2:
            legal = non_cancel if top1 in non_cancel else [top1, *[i for i in non_cancel if i != top1]]

    ranked = [top1] + sorted(
        [i for i in legal if i != top1],
        key=lambda i: (-float(prior[i]), i),
    )

    chosen: list[int] = []
    seen_keys: set[str] = set()
    distinct_pool: list[int] = []
    for idx in ranked:
        dk = _option_dedup_key(pkt, ctrl, idx)
        if dk in seen_keys:
            continue
        seen_keys.add(dk)
        distinct_pool.append(idx)

    if len(distinct_pool) <= max_cands:
        return distinct_pool

    # Reserve up to `max_cands - 1` slots for top distinct priors (ensuring best attack on action steps),
    # and 1 dedicated exploration slot for a distinct lower-prior tactical alternative!
    chosen = list(distinct_pool[: max(1, max_cands - 1)])
    rem = [i for i in distinct_pool if i not in chosen]

    if d['kind'] == 'action':
        cands = d.get('candidates') or []
        atk_rem = [i for i in rem if cands[tokens[i].index]['action'].get('type') == 'attack']
        if atk_rem and not any(cands[tokens[j].index]['action'].get('type') == 'attack' for j in chosen):
            chosen.append(atk_rem[0])
            return chosen[:max_cands]

    # Generic structural diversity bonus for exploration slot (0 card names!):
    # On Pokemon tutor/discard choices, prefer testing an unexplored Pokemon with attacks/abilities or different card kind
    exp_weights: list[float] = []
    opts = ((d.get('choice') or {}).get('options') or []) if d['kind'] == 'choice' else []
    for idx in rem:
        w = 1.0
        tok = tokens[idx]
        if d['kind'] == 'choice' and tok.kind == 'option' and 0 <= tok.index < len(opts):
            ck = (opts[tok.index].get('card') or {}).get('key')
            cdef = catalog_cards.get(ck) if ck else None
            if isinstance(cdef, dict):
                if cdef.get('kind') == 'pokemon':
                    if cdef.get('attacks'):
                        w += 1.5
                    ab = cdef.get('ability')
                    if isinstance(ab, dict) and ab.get('text'):
                        w += 1.5
                elif cdef.get('kind') in ('energy', 'supporter', 'item', 'tool'):
                    w += 0.8
        elif d['kind'] == 'action':
            at = d['candidates'][tok.index]['action'].get('type')
            if at in ('play', 'ability', 'attack', 'retreat'):
                w += 1.2
        exp_weights.append(w)

    exp_pick = rng.choices(rem, weights=exp_weights, k=1)[0]
    chosen.append(exp_pick)
    return chosen[:max_cands]


def _resolve_candidate_branch_spec(
    probe: SyncCRNProbeCandidate,
    tok_idx: int,
    encoder_v9: EncoderV9,
    model: torch.nn.Module,
    dev: str,
    amp_dtype,
) -> dict | None:
    """Resolve `tok_idx` into a complete engine branch command (`actionSignature` or `branchSelection`).

    Supports BOTH single-pick choices AND multi-pick choices (e.g. pick #1 of Ultra Ball's 2-card
    discard) by completing any remaining picks inside a cloned `ChoiceController` with greedy `model`!
    """
    pkt = probe.packet
    d = pkt['decision']
    if probe.kind == 'action':
        cands = d.get('candidates') or []
        if not (0 <= tok_idx < len(cands)):
            return None
        return {'mode': 'action', 'actionSignature': canonical_action_signature(cands[tok_idx]['action'])}

    if probe.tx_root is None:
        return None
    ctrl = ChoiceController(pkt, allow_concede=False)
    ctrl.selected = list(probe.controller_selected)
    ctrl.amount = probe.controller_amount
    try:
        sel = ctrl.advance(int(tok_idx))
    except Exception:
        return None

    # Complete remaining picks of a multi-pick choice (e.g. 2nd discard of Ultra Ball / 2nd Basic of Poffin)
    guard = 0
    while sel is None and guard < 6:
        guard += 1
        _, sub_mask_list = ctrl.menu()
        sub_mask = np.asarray(sub_mask_list, dtype=bool)
        if int(sub_mask.sum()) == 0:
            return None
        if int(sub_mask.sum()) == 1:
            next_tok = int(np.flatnonzero(sub_mask)[0])
        else:
            # Lightweight history-free encode on current packet + updated ChoiceController
            dummy_sess = V2Session(encoder_v9, probe.seat, SIM_SESSION_DEFAULTS, own_deck_list=probe.own_deck_list)
            dummy_sess.memory = probe.memory_snap.snapshot()
            enc_next = encoder_v9.encode(pkt, ctrl, dummy_sess.history, memory=dummy_sess.memory)
            with torch.no_grad():
                with amp_autocast(dev, amp_dtype):
                    dist_n, _ = model(collate_v9([enc_next], dev))
                pr_n = dist_n.probs[0].float().cpu().numpy()
            next_tok = deterministic_argmax_probs(pr_n, np.asarray(enc_next.mask, dtype=bool))
        sel = ctrl.advance(int(next_tok))

    if sel is None:
        return None
    sem_sel = semantic_choice_selection(pkt, sel)
    if sem_sel is None:
        return None
    return {'mode': 'choice', 'branchSelection': sem_sel}


def run_synccrn_verification_batch(
    probes: list[SyncCRNProbeCandidate],
    *,
    env: ParallelSearchEnv,
    encoder_v9: EncoderV9,
    model: torch.nn.Module,
    val_net: torch.nn.Module | None,
    val_critic_mix: float,
    dev: str,
    amp_dtype,
    n_worlds: int = 6,
    max_cands: int = 4,
    max_sim_steps: int = 64,
    min_gain_flip: float = 0.10,
    min_gain_sharpen: float = 0.14,
    rng: random.Random,
    base_seed: int,
) -> tuple[list[VerifiedAuxSample], dict]:
    """Run lock-step multi-worker `Sync-CRN` counterfactual rollouts and return verified `L_aux` winners."""
    stats = {'probes': 0, 'validProbes': 0, 'verifiedFlips': 0, 'verifiedSharpens': 0, 'terminalShare': 0.0}
    if not probes or n_worlds < 2 or max_cands < 2:
        return [], stats

    catalog_cards = (encoder_v9.catalog or {}).get('cards') or {}
    verified_out: list[VerifiedAuxSample] = []
    n_workers = env.size
    # Process in waves so each worker holds at most ~12-16 lightweight clones simultaneously
    wave_size = max(1, min(len(probes), max(2, (n_workers * 2) // max(1, n_worlds))))
    total_branches_finished = 0
    total_branches_terminal = 0

    model.eval()
    if val_net is not None:
        val_net.eval()

    for w_start in range(0, len(probes), wave_size):
        wave = probes[w_start:w_start + wave_size]
        # 1. Resolve distinct root candidates for each probe in wave
        probe_plans = []
        for p_local, pr in enumerate(wave):
            ctrl_tmp = ChoiceController(pr.packet, allow_concede=False)
            ctrl_tmp.selected = list(pr.controller_selected)
            ctrl_tmp.amount = pr.controller_amount
            cand_toks = _select_synccrn_tokens(
                pr.packet, ctrl_tmp, pr.mask, pr.prior_probs, catalog_cards, max_cands, rng,
            )
            resolved: list[tuple[int, dict]] = []
            for ti in cand_toks:
                spec = _resolve_candidate_branch_spec(pr, ti, encoder_v9, model, dev, amp_dtype)
                if spec is not None:
                    resolved.append((ti, spec))
            # Candidate 0 MUST be top-1 baseline so paired deltas compare directly against bare policy top-1!
            top1_tok = deterministic_argmax_probs(pr.prior_probs, pr.mask)
            if len(resolved) >= 2 and resolved[0][0] == top1_tok:
                probe_plans.append((p_local, pr, resolved))

        if not probe_plans:
            continue
        stats['probes'] += len(probe_plans)

        # 2. Determinize `n_worlds` closed-deck belief worlds per probe across `n_workers` concurrently
        det_by_worker: dict[int, list[dict]] = {}
        world_worker_map: dict[tuple[int, int], tuple[int, str, int]] = {}  # (p_local, k) -> (w_idx, base_slot, br_seed)
        slots_to_cleanup: dict[int, list[str]] = {}

        rr_counter = 0
        for p_local, pr, _resolved in probe_plans:
            if pr.kind == 'choice':
                assert pr.tx_root is not None
                det_state = pr.tx_root['visibleState']
                known_top, min_own_deck = _extract_choice_replay_deck_constraints(pr.packet, pr.tx_root)
            else:
                det_state = pr.packet['observation']['state']
                known_top = pr.packet['observation'].get('knownDeckTop')
                min_own_deck = None

            for k in range(n_worlds):
                w_idx = rr_counter % n_workers
                rr_counter += 1
                w_seed = int((base_seed + (w_start + p_local) * 1009 + k * 7919 + 37) & 0x7fffffff)
                br_seed = int((w_seed ^ 0x5A5AA5A5) & 0x7fffffff)
                base_slot = f'sc_base_{p_local}_{k}'
                world_worker_map[(p_local, k)] = (w_idx, base_slot, br_seed)
                slots_to_cleanup.setdefault(w_idx, []).append(base_slot)
                det_item = {
                    'slotId': base_slot,
                    'visibleState': det_state,
                    'knownDeckTop': known_top,
                    'belief': pr.belief_dict,
                    'seat': int(pr.seat),
                    'seed': w_seed,
                    'jitterSlots': 4,
                    'posteriorTemp': 1.0,
                }
                if min_own_deck:
                    det_item['minOwnDeckCounts'] = min_own_deck
                det_by_worker.setdefault(w_idx, []).append(det_item)

        try:
            det_reqs = {wi: ('determinize_many', {'items': items}) for wi, items in det_by_worker.items()}
            env.parallel_call(det_reqs)

            # 3. Fork each world `(p_local, k)` into `M` synchronized candidate branches!
            act_fork_by_w: dict[int, list[dict]] = {}
            ch_fork_by_w: dict[int, list[dict]] = {}
            branch_meta: dict[tuple[int, str], tuple[int, int, int]] = {}  # (w_idx, br_slot) -> (p_local, k, m_idx)

            for p_local, pr, resolved in probe_plans:
                rev_flips = []
                rev_conf = []
                choice_title = ''
                if pr.kind == 'choice' and pr.tx_root is not None:
                    cur_st = (pr.packet.get('observation') or {}).get('state') or {}
                    rev_flips = _revealed_coin_flips(pr.tx_root['visibleState'], cur_st)
                    rev_conf = _revealed_confusion_flips(pr.tx_root['visibleState'], cur_st)
                    choice_title = str(((pr.packet.get('decision') or {}).get('choice') or {}).get('title') or '')

                for k in range(n_worlds):
                    w_idx, base_slot, br_seed = world_worker_map[(p_local, k)]
                    for m_idx, (_tok_i, spec) in enumerate(resolved):
                        br_slot = f'sc_br_{p_local}_{k}_{m_idx}'
                        slots_to_cleanup.setdefault(w_idx, []).append(br_slot)
                        branch_meta[(w_idx, br_slot)] = (p_local, k, m_idx)
                        if spec['mode'] == 'action':
                            act_fork_by_w.setdefault(w_idx, []).append({
                                'fromSlotId': base_slot,
                                'toSlotId': br_slot,
                                'rngSeed': br_seed,
                                'actionSignature': spec['actionSignature'],
                            })
                        else:
                            assert pr.tx_root is not None
                            ch_fork_by_w.setdefault(w_idx, []).append({
                                'fromSlotId': base_slot,
                                'toSlotId': br_slot,
                                'rngSeed': br_seed,
                                'rootActionSignature': pr.tx_root['rootActionSig'],
                                'prefixSelections': pr.tx_root.get('prefixSelections') or [],
                                'revealedFlips': rev_flips,
                                'revealedConfusionFlips': rev_conf,
                                'currentChoiceTitle': choice_title,
                                'branchSelection': spec['branchSelection'],
                            })

            active_branches: list[dict] = []
            probe_by_local = {p_local: (pr, resolved) for p_local, pr, resolved in probe_plans}

            def _ingest_fork_responses(res_map: dict[int, object]) -> None:
                for w_idx, items in res_map.items():
                    for it in (items or []):
                        if 'error' in it or 'transition' not in it:
                            continue
                        br_slot = it['slotId']
                        p_local, k, m_idx = branch_meta[(w_idx, br_slot)]
                        pr, _ = probe_by_local[p_local]
                        pkt_init = it['transition']
                        s0 = V2Session(encoder_v9, 0, SIM_SESSION_DEFAULTS, own_deck_list=(pr.own_deck_list if pr.seat == 0 else None))
                        s1 = V2Session(encoder_v9, 1, SIM_SESSION_DEFAULTS, own_deck_list=(pr.own_deck_list if pr.seat == 1 else None))
                        sessions = [s0, s1]
                        sessions[pr.seat].memory = pr.memory_snap.snapshot()
                        sessions[0].result(pkt_init)
                        sessions[1].result(pkt_init)
                        active_branches.append({
                            'w_idx': w_idx,
                            'slot': br_slot,
                            'p_local': p_local,
                            'k': k,
                            'm_idx': m_idx,
                            'probe_seat': int(pr.seat),
                            'pkt': pkt_init,
                            'sessions': sessions,
                            'done': False,
                            'ret': None,
                        })

            if act_fork_by_w:
                _ingest_fork_responses(env.parallel_call({
                    wi: ('clone_and_step_many', {'items': items}) for wi, items in act_fork_by_w.items()
                }))
            if ch_fork_by_w:
                _ingest_fork_responses(env.parallel_call({
                    wi: ('clone_and_replay_choice_many', {'items': items}) for wi, items in ch_fork_by_w.items()
                }))

            # 4. Lock-step parallel rollout across all active branches (`max_sim_steps` substeps)
            for _step_t in range(max_sim_steps):
                need_gpu = []
                step_by_w: dict[int, list[dict]] = {}
                step_lookup: dict[tuple[int, str], tuple[dict, str, int, dict, object, object, object, object]] = {}

                for br in active_branches:
                    if br['done']:
                        continue
                    pkt = br['pkt']
                    p_seat = br['probe_seat']
                    if pkt.get('terminated'):
                        rews = pkt.get('rewards') or [0.0, 0.0]
                        br['ret'] = float(rews[p_seat])
                        br['done'] = True
                        total_branches_finished += 1
                        total_branches_terminal += 1
                        continue
                    if pkt.get('truncated') or pkt.get('decision') is None:
                        br['done'] = True
                        total_branches_finished += 1
                        continue

                    seat = int(pkt['player'])
                    sess = br['sessions'][seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        step_by_w.setdefault(br['w_idx'], []).append({'slotId': br['slot'], 'selection': forced})
                        step_lookup[(br['w_idx'], br['slot'])] = (br, 'forced', seat, pkt, None, None, None, None)
                        continue

                    enc_b, fb = sess.prepare(pkt)
                    if fb['stop']:
                        # Policy loop penalizes offending seat
                        br['ret'] = -1.0 if (seat == p_seat) else +1.0
                        br['done'] = True
                        total_branches_finished += 1
                        total_branches_terminal += 1
                        continue
                    need_gpu.append((br, seat, pkt, enc_b))

                if not need_gpu and not step_by_w:
                    break

                if need_gpu:
                    batch_b = collate_v9([x[3] for x in need_gpu], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist_b, vals_b = model(batch_b)
                        probs_b = dist_b.probs.float().cpu().numpy()
                        vals_bl = vals_b.float().cpu().tolist()

                    for r_i, (br, seat, pkt, enc_b) in enumerate(need_gpu):
                        mask_b = np.asarray(enc_b.mask, dtype=bool)
                        pr_row = probs_b[r_i, :len(mask_b)]
                        act_b = deterministic_argmax_probs(pr_row, mask_b)
                        val_b = float(vals_bl[r_i])
                        sess = br['sessions'][seat]
                        ctrl_b, tok_b, sel_b, tr_b = sess.begin_step(pkt, act_b, {}, val_b, capture_trace=False)
                        if sel_b is None:
                            br['pkt'], _ = sess.finish_step(pkt, ctrl_b, tok_b, None, pkt, tr_b)
                        else:
                            step_by_w.setdefault(br['w_idx'], []).append({'slotId': br['slot'], 'selection': sel_b})
                            step_lookup[(br['w_idx'], br['slot'])] = (br, 'step', seat, pkt, ctrl_b, tok_b, sel_b, tr_b)

                if step_by_w:
                    resp_w = env.parallel_call({
                        wi: ('batch_step', {'commands': cmds}) for wi, cmds in step_by_w.items()
                    })
                    for w_idx, items in resp_w.items():
                        for it in (items or []):
                            key = (w_idx, it['slotId'])
                            if key not in step_lookup:
                                continue
                            br, kind_s, seat, p_before, ctrl_b, tok_b, sel_b, tr_b = step_lookup[key]
                            if 'error' in it or 'transition' not in it:
                                br['done'] = True
                                continue
                            after_p = it['transition']
                            if kind_s == 'forced':
                                br['pkt'] = after_p
                                for s in br['sessions']:
                                    s.result(after_p)
                            else:
                                br['pkt'], _ = br['sessions'][seat].finish_step(p_before, ctrl_b, tok_b, sel_b, after_p, tr_b)
                                br['sessions'][1 - seat].result(br['pkt'])

            # 5. Evaluate any non-terminal horizon leaves strictly from `probe_seat`'s visible perspective!
            leaf_branches = []
            for br in active_branches:
                if br['ret'] is not None:
                    continue
                pkt = br['pkt']
                p_seat = br['probe_seat']
                if pkt.get('terminated'):
                    rews = pkt.get('rewards') or [0.0, 0.0]
                    br['ret'] = float(rews[p_seat])
                    total_branches_finished += 1
                    total_branches_terminal += 1
                else:
                    leaf_branches.append(br)
                    if not br['done']:
                        total_branches_finished += 1

            if leaf_branches:
                # Fetch `probe_seat`'s own visible view for each non-terminal leaf slot
                leaf_encs = []
                valid_leaves = []
                for br in leaf_branches:
                    try:
                        fv = env.workers[br['w_idx']].call('final_view', slotId=br['slot'], seat=br['probe_seat'])['packet']
                        sess_p = br['sessions'][br['probe_seat']]
                        sess_p.observe(fv)
                        info_f = fv.get('info') or {}
                        int_tx = str(info_f.get('engineActionId')) if (info_f.get('interruptedAction') and info_f.get('engineActionId') is not None) else None
                        enc_leaf = sess_p.session.external_bootstrap(fv, int_tx)
                        leaf_encs.append(enc_leaf)
                        valid_leaves.append(br)
                    except Exception:
                        continue

                if valid_leaves:
                    b_leaf = collate_v9(leaf_encs, dev)
                    with torch.no_grad():
                        v_online = _value_only_v2(model, b_leaf, dev, amp_dtype)
                        if val_net is not None and val_critic_mix < 1.0:
                            with amp_autocast(dev, amp_dtype):
                                v_r2 = val_net.predict_value(b_leaf, beta_normal=0.03, beta_behind=0.18).float()
                            v_blend = (1.0 - float(val_critic_mix)) * v_r2 + float(val_critic_mix) * v_online
                        else:
                            v_blend = v_online
                    for br, vv in zip(valid_leaves, v_blend.cpu().tolist()):
                        br['ret'] = float(max(-1.0, min(1.0, vv)))

            # 6. Paired Common-Random-Numbers statistical verification per probe!
            returns_by_probe: dict[int, dict[tuple[int, int], float]] = {}
            for br in active_branches:
                if br['ret'] is not None:
                    returns_by_probe.setdefault(br['p_local'], {})[(br['k'], br['m_idx'])] = float(br['ret'])

            min_valid_worlds = max(2, (n_worlds + 1) // 2)
            for p_local, pr, resolved in probe_plans:
                rmap = returns_by_probe.get(p_local) or {}
                m_cnt = len(resolved)
                # Keep worlds where baseline m=0 succeeded
                base_worlds = [k for k in range(n_worlds) if (k, 0) in rmap]
                if len(base_worlds) < min_valid_worlds:
                    continue
                stats['validProbes'] += 1

                best_alt_m = None
                best_alt_gain = -999.0
                best_alt_lcb = -999.0
                best_alt_dom = False

                second_worst_margin = 999.0
                top1_dom_all = True

                for m_idx in range(1, m_cnt):
                    shared_k = [k for k in base_worlds if (k, m_idx) in rmap]
                    if len(shared_k) < min_valid_worlds:
                        top1_dom_all = False
                        continue
                    diffs = np.asarray([rmap[(k, m_idx)] - rmap[(k, 0)] for k in shared_k], dtype=np.float64)
                    gain = float(diffs.mean())
                    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                    lcb = gain - se
                    n_better = int(np.sum(diffs > 0.05))
                    n_worse = int(np.sum(diffs < -0.05))
                    dom = (gain >= min_gain_flip) and (lcb > 0.02) and (n_better >= n_worse + 2)
                    if gain > best_alt_gain:
                        best_alt_gain = gain
                        best_alt_lcb = lcb
                        best_alt_m = m_idx
                        best_alt_dom = dom

                    # Also check reverse dominance (does m=0 dominate m_idx when top-1 prior was hesitant?)
                    rev_gain = -gain
                    rev_lcb = rev_gain - se
                    if not (rev_gain >= min_gain_sharpen and rev_lcb > 0.03 and n_worse >= n_better + 2):
                        top1_dom_all = False
                    else:
                        second_worst_margin = min(second_worst_margin, rev_gain)

                winner_tok = None
                sample_w = 0.0
                is_flip = False
                rec_gain = 0.0

                if best_alt_m is not None and best_alt_dom:
                    winner_tok = resolved[best_alt_m][0]
                    sample_w = 1.0
                    is_flip = True
                    rec_gain = best_alt_gain
                    stats['verifiedFlips'] += 1
                elif top1_dom_all and m_cnt >= 2 and float(pr.prior_probs[resolved[0][0]]) < 0.55 and second_worst_margin < 900.0:
                    winner_tok = resolved[0][0]
                    sample_w = 0.5
                    is_flip = False
                    rec_gain = second_worst_margin
                    stats['verifiedSharpens'] += 1

                if winner_tok is not None:
                    # Smooth target: 0.90 on verified winner + 0.10 preserving legal prior shape
                    base_p = np.where(pr.mask, np.maximum(pr.prior_probs, 0.0), 0.0).astype(np.float64)
                    s_p = float(base_p.sum())
                    if s_p > 0.0:
                        base_p /= s_p
                    else:
                        base_p[pr.mask] = 1.0 / max(1, int(pr.mask.sum()))
                    tgt_p = 0.10 * base_p
                    tgt_p[int(winner_tok)] += 0.90
                    tgt_p /= max(float(tgt_p.sum()), 1e-12)
                    verified_out.append(VerifiedAuxSample(
                        packed_v9=pr.packed_v9,
                        target_probs=tgt_p.astype(np.float16),
                        weight=float(sample_w),
                        is_flip=bool(is_flip),
                        gain=round(float(rec_gain), 4),
                        deck_id=pr.deck_id,
                    ))
        finally:
            if slots_to_cleanup:
                env.parallel_call({
                    wi: ('release_slots', {'slotIds': sids}) for wi, sids in slots_to_cleanup.items() if sids
                })

    if total_branches_finished > 0:
        stats['terminalShare'] = round(total_branches_terminal / total_branches_finished, 4)
    return verified_out, stats


def _legal_forward_kl(target_probs: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Forward KL `sum_{a in legal} q*(a) * (log q*(a) - log pi_theta(a))`."""
    p = target_probs.float().clamp(min=0.0) * mask.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_p = torch.where(p > 1e-12, torch.log(p.clamp(min=1e-12)), torch.zeros_like(p))
    log_q = F.log_softmax(student_logits.float().masked_fill(~mask, -1e9), dim=-1)
    return torch.where(p > 1e-12, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1).clamp(min=0.0)


# ---------------------------------------------------------------------------
# Main Stage-3 Training Loop
# ---------------------------------------------------------------------------

def run_ppo_v24_stage3(
    *,
    init_checkpoint: Path | str,
    output_dir: Path | str,
    value_checkpoint: Path | str | None = None,
    val_critic_mix: float = 0.25,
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
    comeback_start_prob: float = 0.15,
    curriculum_warmup_games: int = 36,
    curriculum_max_per_stratum: int = 256,
    aux_coef: float = 0.08,
    aux_batch_size: int = 64,
    aux_buffer_size: int = 4096,
    aux_max_uses: int = 6,
    synccrn_probes_per_update: int = 128,
    synccrn_worlds: int = 6,
    synccrn_cands: int = 4,
    synccrn_sim_steps: int = 64,
    synccrn_min_gain: float = 0.10,
    envs: int = 12,
    total_steps: int = 3_000_000,
    max_updates: int = 0,
    rollout_steps: int = 16384,
    epochs: int = 2,
    minibatch_size: int = 2048,
    lr: float = 1.5e-5,
    lr_end: float = 5e-6,
    weight_decay: float = 0.0,
    critic_warmup_steps: int = 0,
    critic_warmup_lr: float = 1.5e-4,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_ratio: float = 0.18,
    entropy_coef: float = 0.003,
    entropy_coef_end: float = 0.002,
    value_coef: float = 0.5,
    anchor_kl_coef: float = 0.0,
    target_kl: float = 0.025,
    max_grad_norm: float = 0.5,
    cancel_credit: str = 'repeat_joint',
    cancel_zero_entropy: bool = True,
    loop_penalty: float = 0.06,
    loop_penalty_cap: float = 0.36,
    self_play_ratio: float = 0.50,
    snapshot_ratio: float = 0.30,
    ref_v2_ratio: float = 0.10,
    v1_ratio: float = 0.10,
    snapshot_every: int = 3,
    snapshot_pool_size: int = 8,
    checkpoint_every: int = 5,
    state_save_every: int = 5,
    resume_if_exists: bool = False,
    max_loop_rate: float = 0.15,
    loop_abort_patience: int = 5,
    max_steps: int = 550,
    max_turns: int = 100,
    device: str = 'auto',
    seed: int = 202730,
) -> dict:
    cancel_credit = str(cancel_credit or 'repeat_joint').strip().lower()
    if cancel_credit not in V2_CANCEL_CREDIT_MODES:
        raise ValueError(f'Unknown cancel_credit {cancel_credit!r}')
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
    eff_curric_prob = max(0.0, min(0.80, float(comeback_start_prob)))
    eff_aux_coef = max(0.0, float(aux_coef))
    eff_probes_per_upd = int(synccrn_probes_per_update) if eff_aux_coef > 0.0 else 0

    with ParallelSearchEnv(size=n_envs, custom_deck_file=custom_deck_file, max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        encoder_v9 = EncoderV9(catalog)
        all_resolved_decks = [resolve_deck_spec_dict(did, deck_specs, catalog) for did in sorted(set(deck_specs.keys()))]
        jitter_pool = build_deck_jitter_pool(catalog, all_resolved_decks)
        eff_jitter_prob = max(0.0, min(1.0, float(deck_jitter_prob)))
        eff_jitter_slots = max(0, int(deck_jitter_slots))

        model, init_meta = load_v2_policy_checkpoint(Path(init_checkpoint), encoder_v9, device=dev)
        tier_eff = str(init_meta.get('tier') or tier)
        model.train()

        val_net = None
        if value_checkpoint and Path(value_checkpoint).is_file() and eff_probes_per_upd > 0:
            val_net, _ = load_v2_value_checkpoint(Path(value_checkpoint), encoder_v9, device=dev)
            val_net.eval().requires_grad_(False)

        anchor_model = copy.deepcopy(model).eval().requires_grad_(False) if float(anchor_kl_coef) > 0.0 else None

        v1_net, v8_enc = None, None
        if v1_anchor_path and Path(v1_anchor_path).exists() and v1_ratio > 0.0:
            v1_net, v8_enc, _ = load_v1_teacher(v1_anchor_path, catalog, dev)

        ref_v2_net = None
        if ref_v2_opponent_path and Path(ref_v2_opponent_path).exists() and ref_v2_ratio > 0.0:
            ref_v2_net, _ = load_v2_policy_checkpoint(Path(ref_v2_opponent_path), encoder_v9, device=dev)
            ref_v2_net.eval().requires_grad_(False)

        snap_pool: deque[dict] = deque(maxlen=max(1, int(snapshot_pool_size)))
        snap_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        opp_snap_model = copy.deepcopy(model).eval().requires_grad_(False)

        curriculum_pool = StratifiedCurriculumPool(max_per_stratum=curriculum_max_per_stratum)
        verified_aux_buffer: deque[VerifiedAuxSample] = deque(maxlen=max(64, int(aux_buffer_size)))

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
        scaler = make_grad_scaler(amp_dtype)

        slots: list[dict | None] = [None] * n_envs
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
            curriculum_pool.load_state(st.get('curriculumPool'))
            for vs in (st.get('verifiedAuxBuffer') or []):
                if isinstance(vs, VerifiedAuxSample):
                    verified_aux_buffer.append(vs)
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
                'mode': 'v24_s3_resumed',
                'statePath': str(state_path),
                'update': update_idx,
                'steps': total_collected,
                'curriculumPool': len(curriculum_pool),
                'verifiedAuxBuffer': len(verified_aux_buffer),
            }, ensure_ascii=False), flush=True)

        # Isolated startup pre-fill of Reverse Curriculum pool (0% overlap with comeback_200.json.gz!)
        if eff_curric_prob > 0.0 and len(curriculum_pool) == 0 and int(curriculum_warmup_games) > 0:
            t_wm = time.perf_counter()
            model.eval()
            wm_games_target = int(curriculum_warmup_games)
            wm_started = 0
            wm_slots = []
            for wi in range(n_envs):
                if wm_started >= wm_games_target:
                    wm_slots.append(None)
                    continue
                wm_started += 1
                d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=mirror_prob, deck_weights=parsed_weights)
                sp0 = resolve_deck_spec_dict(d0, deck_specs, catalog)
                sp1 = resolve_deck_spec_dict(d1, deck_specs, catalog)
                w_seed = int((seed * 173 + 990_000 + wm_started * 7919) & 0x7fffffff)
                pkt_w = env.reset(seed=w_seed, decks=[sp0, sp1], first=rng_py.randrange(2), env_id=wi)
                wm_slots.append({
                    'decks': (d0, d1),
                    'deck_lists': (sp0['list'], sp1['list']),
                    'pkt': pkt_w,
                    'sessions': [
                        V2Session(encoder_v9, 0, session_cfg, own_deck_list=sp0['list']),
                        V2Session(encoder_v9, 1, session_cfg, own_deck_list=sp1['list']),
                    ],
                    'captured': False,
                })
            wm_ticks = 0
            while any(x is not None for x in wm_slots) and wm_ticks < max_steps * 3:
                wm_ticks += 1
                cmds_w = []
                meta_w = {}
                need_w = []
                for wi, ws in enumerate(wm_slots):
                    if ws is None:
                        continue
                    pw = ws['pkt']
                    if pw.get('terminated') or pw.get('truncated') or pw.get('decision') is None:
                        if wm_started < wm_games_target:
                            wm_started += 1
                            d0, d1 = sample_deck_pair(rng_py, deck_ids, mirror_prob=mirror_prob, deck_weights=parsed_weights)
                            sp0 = resolve_deck_spec_dict(d0, deck_specs, catalog)
                            sp1 = resolve_deck_spec_dict(d1, deck_specs, catalog)
                            w_seed = int((seed * 173 + 990_000 + wm_started * 7919) & 0x7fffffff)
                            pkt_n = env.reset(seed=w_seed, decks=[sp0, sp1], first=rng_py.randrange(2), env_id=wi)
                            wm_slots[wi] = {
                                'decks': (d0, d1),
                                'deck_lists': (sp0['list'], sp1['list']),
                                'pkt': pkt_n,
                                'sessions': [
                                    V2Session(encoder_v9, 0, session_cfg, own_deck_list=sp0['list']),
                                    V2Session(encoder_v9, 1, session_cfg, own_deck_list=sp1['list']),
                                ],
                                'captured': False,
                            }
                        else:
                            wm_slots[wi] = None
                        continue

                    if not ws['captured']:
                        ok_c, def_seat, strat = _check_curriculum_capture_eligibility(pw)
                        if ok_c and strat is not None:
                            ws['sessions'][def_seat].observe(pw)
                            snap_raw = env.export_live_snapshot(env_id=wi)
                            curriculum_pool.add({
                                'stratum': strat,
                                'deficit_seat': int(def_seat),
                                'deficit_deck': ws['decks'][def_seat],
                                'decks': ws['decks'],
                                'deck_lists': ws['deck_lists'],
                                'snapshot': snap_raw,
                                'beliefs': [
                                    export_public_belief_dict(ws['sessions'][0].memory),
                                    export_public_belief_dict(ws['sessions'][1].memory),
                                ],
                            })
                            ws['captured'] = True

                    seat_w = int(pw['player'])
                    sess_w = ws['sessions'][seat_w]
                    forced_w = sess_w.forced_request(pw)
                    if forced_w is not None:
                        cmds_w.append((wi, forced_w))
                        meta_w[wi] = ('forced', seat_w, pw, None, None, None, None)
                        continue
                    enc_w, fb_w = sess_w.prepare(pw)
                    if fb_w['stop']:
                        ws['pkt'] = env.truncate('policy_loop', env_id=wi)
                        continue
                    need_w.append((wi, seat_w, pw, enc_w))

                if need_w:
                    bw = collate_v9([x[3] for x in need_w], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dw, vw = model(bw)
                        aw_l = dw.sample().cpu().tolist()
                        vw_l = vw.float().cpu().tolist()
                    for r_i, (wi, seat_w, pw, _ew) in enumerate(need_w):
                        ws = wm_slots[wi]
                        ctrl_w, tok_w, sel_w, tr_w = ws['sessions'][seat_w].begin_step(pw, int(aw_l[r_i]), {}, float(vw_l[r_i]), capture_trace=False)
                        if sel_w is None:
                            ws['pkt'], _ = ws['sessions'][seat_w].finish_step(pw, ctrl_w, tok_w, None, pw, tr_w)
                        else:
                            cmds_w.append((wi, sel_w))
                            meta_w[wi] = ('step', seat_w, pw, ctrl_w, tok_w, sel_w, tr_w)

                if cmds_w:
                    amap_w = env.step_many(cmds_w)
                    for wi, aft_w in amap_w.items():
                        ws = wm_slots[wi]
                        mw = meta_w[wi]
                        if mw[0] == 'forced':
                            ws['pkt'] = aft_w
                            for s in ws['sessions']:
                                s.result(aft_w)
                        else:
                            _, seat_w, pb_w, ctrl_w, tok_w, sel_w, tr_w = mw
                            ws['pkt'], _ = ws['sessions'][seat_w].finish_step(pb_w, ctrl_w, tok_w, sel_w, aft_w, tr_w)
                            ws['sessions'][1 - seat_w].result(ws['pkt'])

            print(json.dumps({
                'mode': 'v24_s3_curriculum_warmup',
                'warmupGames': wm_games_target,
                'capturedSnapshots': len(curriculum_pool),
                'strataCounts': curriculum_pool.counts(),
                'seconds': round(time.perf_counter() - t_wm, 1),
            }, ensure_ascii=False), flush=True)

        run_cfg = {
            'stage': 'v24_stage3',
            'tier': tier_eff,
            'ppoMode': 'transaction',
            'cancelCredit': cancel_credit,
            'cancelZeroEntropy': bool(cancel_zero_entropy),
            'decks': decks,
            'learnerDecks': str(learner_decks).strip() if (learner_decks and str(learner_decks).strip()) else None,
            'numDecks': len(deck_ids),
            'weighted': bool(parsed_weights),
            'mirrorProb': float(mirror_prob),
            'deckJitterProb': eff_jitter_prob,
            'deckJitterSlots': eff_jitter_slots,
            'comebackStartProb': eff_curric_prob,
            'auxCoef': eff_aux_coef,
            'auxBatchSize': int(aux_batch_size),
            'auxMaxUses': int(aux_max_uses),
            'syncCrnProbesPerUpdate': eff_probes_per_upd,
            'syncCrnWorlds': int(synccrn_worlds),
            'syncCrnCands': int(synccrn_cands),
            'syncCrnSimSteps': int(synccrn_sim_steps),
            'syncCrnMinGain': float(synccrn_min_gain),
            'dualValueLeaf': bool(val_net is not None),
            'envs': n_envs,
            'totalSteps': int(total_steps),
            'maxUpdates': int(max_updates),
            'rolloutSteps': int(rollout_steps),
            'gamma': float(gamma),
            'gaeLambda': float(gae_lambda),
            'lr': float(lr),
            'lrEnd': float(lr_end),
            'weightDecay': float(weight_decay),
            'selfPlayRatio': float(self_play_ratio),
            'snapshotRatio': float(snapshot_ratio),
            'refV2Ratio': float(ref_v2_ratio) if ref_v2_net is not None else 0.0,
            'v1Ratio': float(v1_ratio) if v1_net is not None else 0.0,
            'snapshotEvery': int(snapshot_every),
            'snapshotPoolSize': max(1, int(snapshot_pool_size)),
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

        curric_starts_this_rollout = 0

        def _reset_slot(slot_i: int):
            nonlocal ep_counter, curric_starts_this_rollout
            ep_counter += 1
            opp_kind = _pick_opp_kind()
            ep_seed = int((seed * 131 + ep_counter * 7919 + 17) & 0x7fffffff)

            # 15% Reverse Curriculum Mid-Game Deficit Takeover (when pool is ready; Note: v1 Encoder v8 lacks midgame belief sync so restrict v1_opp to normal Turn-1 starts!)
            use_curric = (
                eff_curric_prob > 0.0
                and len(curriculum_pool) >= 4
                and opp_kind != 'v1'
                and rng_py.random() < eff_curric_prob
            )
            curric_item = curriculum_pool.sample(rng_py, allowed_decks=learner_deck_set) if use_curric else None

            if curric_item is not None:
                curric_starts_this_rollout += 1
                d0, d1 = curric_item['decks']
                dl0, dl1 = curric_item['deck_lists']
                learner_seat = int(curric_item['deficit_seat'])
                pkt = env.load_live_snapshot(curric_item['snapshot'], rng_seed=ep_seed, env_id=slot_i)
                sessions = [
                    V2Session(encoder_v9, 0, session_cfg, own_deck_list=dl0),
                    V2Session(encoder_v9, 1, session_cfg, own_deck_list=dl1),
                ]
                sessions[0].memory.sync_from_belief(curric_item['beliefs'][0])
                sessions[1].memory.sync_from_belief(curric_item['beliefs'][1])
                is_curric = True
            else:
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

                spec0 = resolve_deck_spec_dict(d0, deck_specs, catalog)
                spec1 = resolve_deck_spec_dict(d1, deck_specs, catalog)
                if eff_jitter_prob > 0.0 and eff_jitter_slots > 0:
                    if rng_py.random() < eff_jitter_prob:
                        spec0 = mutate_deck_spec(spec0, catalog, rng_py, max_slots=eff_jitter_slots, jitter_pool=jitter_pool)
                    if rng_py.random() < eff_jitter_prob:
                        spec1 = mutate_deck_spec(spec1, catalog, rng_py, max_slots=eff_jitter_slots, jitter_pool=jitter_pool)
                pkt = env.reset(seed=ep_seed, decks=[spec0, spec1], first=rng_py.randrange(2), env_id=slot_i)
                dl0, dl1 = spec0['list'], spec1['list']
                sessions = [
                    V2Session(encoder_v9, 0, session_cfg, own_deck_list=dl0),
                    V2Session(encoder_v9, 1, session_cfg, own_deck_list=dl1),
                ]
                is_curric = False

            slots[slot_i] = {
                'ep_id': ep_counter,
                'decks': (d0, d1),
                'deck_lists': (dl0, dl1),
                'learner_seat': learner_seat,
                'opp_kind': opp_kind,
                'pkt': pkt,
                'sessions': sessions,
                'tx_root': [None, None],
                'ep_steps': [[], []],
                'settled_result_ids': set(),
                'loop_offender_seat': None,
                'is_curriculum': is_curric,
                'captured_curriculum': is_curric,  # never re-snapshot a curriculum takeover episode
            }

        for i in range(n_envs):
            _reset_slot(i)

        t_start = time.perf_counter()

        def _save_train_state() -> None:
            _atomic_save(state_path, {
                'formatVersion': 2,
                'stage': 'v24_stage3',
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
                'curriculumPool': curriculum_pool.export_state(max_each=96),
                'verifiedAuxBuffer': list(verified_aux_buffer)[-2048:],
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
            if snap_pool:
                snap_sd = rng_py.choice(list(snap_pool))
                opp_snap_model.load_state_dict(snap_sd, strict=True)
                opp_snap_model.eval()

            settled_records: list[Transition] = []
            rollout_probe_candidates: list[SyncCRNProbeCandidate] = []
            ep_completed_this_rollout = 0
            loop_truncs = 0
            drain_ticks = 0
            rollout_ticks = 0
            max_rollout_ticks = max(int(rollout_steps) * 50, n_envs * int(max_steps) * 20)

            def _settle_terminal_slot(slot_idx: int) -> bool:
                nonlocal ep_completed_this_rollout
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
                if not settled_ok:
                    return False
                ep_completed_this_rollout += 1
                _reset_slot(slot_idx)
                return True

            while True:
                for i in range(len(slots)):
                    _settle_terminal_slot(i)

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

                rollout_ticks += 1
                if rollout_ticks > max_rollout_ticks:
                    raise RuntimeError(f'Rollout sampling limit exceeded ({rollout_ticks} ticks) at update {update_idx}')

                step_cmds = []
                pending_meta = {}
                need_learner = []
                need_snap = []
                need_ref = []
                need_v1 = []

                for i in slot_indices:
                    sl = slots[i]
                    if _settle_terminal_slot(i):
                        continue
                    pkt = sl['pkt']

                    # Online zero-leak harvesting of fresh mid-game deficit positions into Reverse Curriculum pool
                    if eff_curric_prob > 0.0 and not sl['captured_curriculum']:
                        ok_c, def_seat, strat = _check_curriculum_capture_eligibility(pkt)
                        if ok_c and strat is not None:
                            sl['sessions'][def_seat].observe(pkt)
                            snap_raw = env.export_live_snapshot(env_id=i)
                            curriculum_pool.add({
                                'stratum': strat,
                                'deficit_seat': int(def_seat),
                                'deficit_deck': sl['decks'][def_seat],
                                'decks': sl['decks'],
                                'deck_lists': sl['deck_lists'],
                                'snapshot': snap_raw,
                                'beliefs': [
                                    export_public_belief_dict(sl['sessions'][0].memory),
                                    export_public_belief_dict(sl['sessions'][1].memory),
                                ],
                            })
                            sl['captured_curriculum'] = True

                    seat = int(pkt['player'])
                    sess = sl['sessions'][seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        step_cmds.append((i, forced))
                        pending_meta[i] = ('forced', seat, pkt, forced)
                        continue

                    enc_v9, fb = sess.prepare(pkt)
                    if fb.get('penalty') and _should_collect_seat(sl, seat) and sl['ep_steps'][seat]:
                        sl['ep_steps'][seat][-1].reward += float(fb['penalty'])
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

                # 1. Batched learner / self-play inference + Sync-CRN candidate harvesting
                if need_learner:
                    b_v9 = collate_v9([r[3] for r in need_learner], dev)
                    with torch.no_grad():
                        with amp_autocast(dev, amp_dtype):
                            dist, vals = model(b_v9)
                        acts = dist.sample()
                        logps = dist.log_prob(acts).float().cpu().tolist()
                        probs_np = dist.probs.float().cpu().numpy() if eff_probes_per_upd > 0 else None
                        ents_l = dist.entropy().float().cpu().tolist() if eff_probes_per_upd > 0 else None
                        acts_l = acts.cpu().tolist()
                        vals_l = vals.float().cpu().tolist()

                    for row_i, (slot_i, seat, pkt, enc_v9) in enumerate(need_learner):
                        sl = slots[slot_i]
                        act_i = int(acts_l[row_i])
                        lp_f = float(logps[row_i])
                        val_f = float(vals_l[row_i])
                        sess = sl['sessions'][seat]
                        collect_here = _should_collect_seat(sl, seat)

                        # Harvest eligible high-leverage decision states for post-rollout Sync-CRN verification!
                        if collect_here and eff_probes_per_upd > 0 and probs_np is not None and ents_l is not None:
                            mask_arr = np.asarray(enc_v9.mask, dtype=bool)
                            n_leg = int(mask_arr.sum())
                            st_obs = ((pkt.get('observation') or {}).get('state') or {})
                            if n_leg >= 2 and st_obs.get('phase') == 'play':
                                d_cur = pkt['decision']
                                d_kind = d_cur['kind']
                                prior_row = np.asarray(probs_np[row_i, :len(mask_arr)], dtype=np.float32)
                                top1_p = float(prior_row[mask_arr].max())
                                ent_v = float(ents_l[row_i])
                                players_s = st_obs.get('players') or [{}, {}]
                                own_pr = len(players_s[seat].get('prizes') or []) if seat < len(players_s) else 6
                                opp_pr = len(players_s[1 - seat].get('prizes') or []) if (1 - seat) < len(players_s) else 6
                                deficit = max(0, own_pr - opp_pr)
                                turn_n = int(st_obs.get('turn') or 0)

                                eligible_probe = False
                                prio = ent_v + 0.25 * min(3, deficit)
                                if d_kind == 'choice':
                                    ch_obj = d_cur.get('choice') or {}
                                    if (not ch_obj.get('view')) and sl['tx_root'][seat] is not None and top1_p < 0.992:
                                        eligible_probe = True
                                        # Tutor & discard choices are highest-value counterfactual credit bottlenecks!
                                        prio += 1.2
                                elif d_kind == 'action':
                                    if top1_p < 0.94 and (turn_n >= 3 or deficit >= 1 or sl['is_curriculum']):
                                        eligible_probe = True
                                        if deficit >= 1 or sl['is_curriculum']:
                                            prio += 0.6

                                if eligible_probe and len(rollout_probe_candidates) < eff_probes_per_upd * 10:
                                    # Add small jitter so ties spread evenly across episodes & decks
                                    prio += rng_py.random() * 0.15
                                    rollout_probe_candidates.append(SyncCRNProbeCandidate(
                                        priority=prio,
                                        seat=seat,
                                        deck_id=sl['decks'][seat],
                                        kind=d_kind,
                                        packet=pkt,
                                        packed_v9=pack_encoded_v9(enc_v9),
                                        prior_probs=prior_row,
                                        mask=mask_arr,
                                        tx_root=copy.deepcopy(sl['tx_root'][seat]) if d_kind == 'choice' else None,
                                        controller_selected=list(sess.controller.selected),
                                        controller_amount=sess.controller.amount,
                                        belief_dict=export_public_belief_dict(sess.memory),
                                        memory_snap=sess.memory.snapshot(),
                                        own_deck_list=sl['deck_lists'][seat],
                                    ))

                        ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
                        tx_row = None
                        if collect_here:
                            d_cur = pkt['decision']
                            tx_id = str(
                                d_cur['id']
                                if d_cur['kind'] == 'action'
                                else (pkt.get('info') or {}).get('engineActionId', d_cur['id'])
                            )
                            tx_row = Transition(enc_v9, act_i, lp_f, val_f, tx_id)
                            tx_row.token_kind = tok.kind
                            sl['ep_steps'][seat].append(tx_row)

                        if sel is None:
                            sl['pkt'], tr_after = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                            if tx_row is not None:
                                tx_row.outcome = tr_after.get('outcome', tx_row.outcome)
                        else:
                            step_cmds.append((slot_i, sel))
                            pending_meta[slot_i] = ('step', seat, pkt, ctrl, tok, sel, tr, tx_row)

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
                            _, seat, p_before, forced_sel = meta
                            sl['pkt'] = after
                            for s in sl['sessions']:
                                s.result(after)
                            sl['tx_root'][seat] = _advance_tx_root(sl['tx_root'][seat], p_before, forced_sel, after, seat)
                            _settle_last_action_result_tx(sl)
                        else:
                            _, seat, p_before, ctrl, tok, sel, tr, tx_row = meta
                            sl['pkt'], tr_after = sl['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                            if tx_row is not None:
                                tx_row.outcome = tr_after.get('outcome', tx_row.outcome)
                            sl['sessions'][1 - seat].result(sl['pkt'])
                            sl['tx_root'][seat] = _advance_tx_root(sl['tx_root'][seat], p_before, sel, sl['pkt'], seat)
                            _settle_last_action_result_tx(sl)

            for i in range(len(slots)):
                _settle_terminal_slot(i)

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
                        recs, 0.0, boot_v, gamma, gae_lambda,
                        policy_loop=False, cancel_credit=cancel_credit,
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

            # ---------------------------------------------------------------
            # Post-Rollout Parallel `Sync-CRN` Multi-Branch Verification Wave
            # ---------------------------------------------------------------
            t_sync = time.perf_counter()
            sync_stats = {'probes': 0, 'validProbes': 0, 'verifiedFlips': 0, 'verifiedSharpens': 0, 'terminalShare': 0.0}
            if eff_probes_per_upd > 0 and rollout_probe_candidates:
                rollout_probe_candidates.sort(key=lambda c: c.priority, reverse=True)
                selected_probes = rollout_probe_candidates[:eff_probes_per_upd]
                new_verified, sync_stats = run_synccrn_verification_batch(
                    selected_probes,
                    env=env,
                    encoder_v9=encoder_v9,
                    model=model,
                    val_net=val_net,
                    val_critic_mix=val_critic_mix,
                    dev=dev,
                    amp_dtype=amp_dtype,
                    n_worlds=int(synccrn_worlds),
                    max_cands=int(synccrn_cands),
                    max_sim_steps=int(synccrn_sim_steps),
                    min_gain_flip=float(synccrn_min_gain),
                    min_gain_sharpen=max(0.12, float(synccrn_min_gain) + 0.04),
                    rng=rng_py,
                    base_seed=int((seed * 97 + update_idx * 100_003) & 0x7fffffff),
                )
                for vs in new_verified:
                    verified_aux_buffer.append(vs)
            sync_sec = time.perf_counter() - t_sync

            # ---------------------------------------------------------------
            # Transaction PPO + Verified Sync-CRN `L_aux` Gradient Update
            # ---------------------------------------------------------------
            prog_steps = steps_before_batch / max(1, total_steps)
            prog_upds = (update_idx - 1) / max(1, int(max_updates) - 1) if int(max_updates) > 1 else 0.0
            prog = min(1.0, max(prog_steps, prog_upds) if int(max_updates) > 0 else prog_steps)
            cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
            cur_ent = entropy_coef_end + (entropy_coef - entropy_coef_end) * (1.0 - prog)
            critic_only = steps_before_batch < critic_warmup_steps
            eff_lr = float(critic_warmup_lr) if (critic_only and critic_warmup_lr > 0.0) else float(cur_lr)
            for pg in opt.param_groups:
                pg['lr'] = eff_lr

            active_params = _set_critic_only_mode(model, critic_only)
            pg_losses, v_losses, ent_vals, kl_vals, anchor_kls, clip_fracs, aux_losses = [], [], [], [], [], [], []
            early_stopped = False

            tx_adv_list = [float(next((r.advantage for r in g if r.actor_active), 0.0)) for g in groups]
            tx_adv_t = scale_advantages(torch.tensor(tx_adv_list, dtype=torch.float32, device=dev))
            aux_pool_list = list(verified_aux_buffer)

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
                        pg_loss_val = ent_val = approx_kl = a_kl_val = clip_frac = aux_loss_val = 0.0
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

                            # Verified Sync-CRN multi-branch auxiliary supervision (`L_aux`)
                            # Ramp effective weight by `min(1, pool_len / aux_batch_size)` so small early
                            # buffers never over-amplify a handful of samples, and retire samples after `aux_max_uses`.
                            eligible_aux = [s for s in aux_pool_list if s.uses < int(aux_max_uses)]
                            if eff_aux_coef > 0.0 and len(eligible_aux) > 0:
                                k_aux = min(int(aux_batch_size), len(eligible_aux))
                                aux_chunk = rng_py.sample(eligible_aux, k=k_aux)
                                for s in aux_chunk:
                                    s.uses += 1
                                pool_ramp = min(1.0, len(eligible_aux) / max(1.0, float(aux_batch_size)))
                                aux_batch = collate_v9([unpack_encoded_v9(s.packed_v9) for s in aux_chunk], dev)
                                max_ka = aux_batch['mask'].shape[1]
                                tgt_t = torch.zeros((k_aux, max_ka), dtype=torch.float32, device=dev)
                                w_t = torch.tensor([float(s.weight) for s in aux_chunk], dtype=torch.float32, device=dev)
                                for ai, s in enumerate(aux_chunk):
                                    tp = s.target_probs.astype(np.float32)
                                    tgt_t[ai, :len(tp)] = torch.from_numpy(tp).to(dev)
                                aux_dist, _ = model(aux_batch)
                                aux_kl_vec = _legal_forward_kl(tgt_t, aux_dist.logits, aux_batch['mask'])
                                raw_aux_loss = (aux_kl_vec * w_t).sum() / w_t.sum().clamp(min=1e-6)
                                aux_loss = pool_ramp * raw_aux_loss
                            else:
                                aux_loss = pg_loss.new_tensor(0.0)

                            loss = (
                                pg_loss
                                + value_coef * v_loss
                                - cur_ent * ent
                                + float(anchor_kl_coef) * a_kl
                                + eff_aux_coef * aux_loss
                            )

                        path_kl = ((ratio - 1.0) - log_ratio).detach()
                        approx_kl = float(path_kl.mean().item())
                        if not math.isfinite(approx_kl) or not bool(torch.isfinite(loss)):
                            raise FloatingPointError(f'Non-finite Stage-3 PPO loss/KL at update {update_idx}')
                        if target_kl > 0 and approx_kl > 1.5 * target_kl:
                            early_stopped = True
                            break
                        pg_loss_val = float(pg_loss.item())
                        ent_val = float(ent.item())
                        a_kl_val = float(a_kl.item())
                        aux_loss_val = float(aux_loss.item())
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
                    aux_losses.append(aux_loss_val)
                if early_stopped:
                    break
            if critic_only:
                _set_critic_only_mode(model, False)

            if int(aux_max_uses) > 0 and verified_aux_buffer:
                kept_aux = [s for s in verified_aux_buffer if s.uses < int(aux_max_uses)]
                verified_aux_buffer.clear()
                verified_aux_buffer.extend(kept_aux)

            curric_eps_logged = curric_starts_this_rollout
            curric_starts_this_rollout = 0

            wr_all = float(np.mean(recent_wins_all)) if recent_wins_all else None
            wr_v1 = float(np.mean(recent_wins_v1)) if recent_wins_v1 else None
            wr_ref = float(np.mean(recent_wins_ref)) if recent_wins_ref else None
            upd_sec = time.perf_counter() - t_upd

            # Keep `mode: b2_ppo_update` so `eval_stage2_lr.py` Table 0 parses logs seamlessly!
            row = {
                'mode': 'b2_ppo_update',
                'stage': 'v24_stage3',
                'ppoMode': 'transaction',
                'update': update_idx,
                'steps': total_collected,
                'totalSteps': total_steps,
                'batchSteps': n_samples,
                'transactions': n_tx,
                'multiStepShare': round(multi_step_share, 4),
                'cancelledTx': cancelled_tx,
                'episodes': ep_completed_this_rollout,
                'curricEps': curric_eps_logged,
                'curricPool': len(curriculum_pool),
                'probes': sync_stats['probes'],
                'verFlips': sync_stats['verifiedFlips'],
                'verSharp': sync_stats['verifiedSharpens'],
                'syncTermShare': sync_stats['terminalShare'],
                'auxBuf': len(verified_aux_buffer),
                'auxLoss': round(float(np.mean(aux_losses)) if aux_losses else 0.0, 5),
                'syncSec': round(sync_sec, 1),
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
                'stage': 'v24_stage3',
                'update': update_idx,
                'steps': total_collected,
                'comebackStartProb': eff_curric_prob,
                'auxCoef': eff_aux_coef,
                'auxBufferSize': len(verified_aux_buffer),
                'wrAll': wr_all,
                'wrVsV1': wr_v1,
                'wrVsRefV2': wr_ref,
            }
            is_final_update = (total_collected >= total_steps) or (int(max_updates) > 0 and update_idx >= int(max_updates))
            save_v2_policy_checkpoint(out / 'latest.pt', model, encoder_v9, tier=tier_eff, meta=ckpt_meta)
            if update_idx % max(1, checkpoint_every) == 0 or is_final_update:
                save_v2_policy_checkpoint(out / 'updates' / f'u{update_idx:04d}.pt', model, encoder_v9, tier=tier_eff, meta=ckpt_meta)

            if critic_only:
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
                raise RuntimeError(
                    f'Loop explosion circuit breaker tripped at update {update_idx}: '
                    f'{loop_truncs}/{ep_completed_this_rollout} ({cur_loop_rate:.1%})'
                )

        summary = {
            'mode': 'b2_ppo_done',
            'stage': 'v24_stage3',
            'tier': tier_eff,
            'config': run_cfg,
            'policyParams': count_trainable_params(model),
            'totalSteps': total_collected,
            'updates': update_idx,
            'elapsedSeconds': round(prior_elapsed + (time.perf_counter() - t_start), 1),
            'curriculumPoolFinal': curriculum_pool.counts(),
            'verifiedAuxBufferFinal': len(verified_aux_buffer),
            'bestCheckpoint': str(out / 'best.pt'),
            'latestCheckpoint': str(out / 'latest.pt'),
            'trainStateCheckpoint': str(state_path),
            'finalWrAll': round(float(np.mean(recent_wins_all)), 4) if recent_wins_all else None,
            'finalWrVsV1': round(float(np.mean(recent_wins_v1)), 4) if recent_wins_v1 else None,
            'finalWrVsRefV2': round(float(np.mean(recent_wins_ref)), 4) if recent_wins_ref else None,
            'historyTail': history[-20:],
        }
        atomic_write_json(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description='V2.4 Stage-3: Transaction PPO + Reverse Curriculum + Sync-CRN Multi-Branch L_aux')
    ap.add_argument('--init-checkpoint', type=str, required=True)
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--value-checkpoint', type=str, default='',
                    help='Optional StandaloneValueNetV2 checkpoint for Dual-Value leaf bootstrap inside Sync-CRN')
    ap.add_argument('--val-critic-mix', type=float, default=0.25,
                    help='Online critic blend weight when --value-checkpoint is set (default 0.25 => 0.75 R2 + 0.25 Critic)')
    ap.add_argument('--tier', type=str, default=DEFAULT_TIER)
    ap.add_argument('--v1-anchor', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--ref-v2-opponent', type=str, default='')
    ap.add_argument('--decks', type=str, default='all19')
    ap.add_argument('--learner-decks', type=str, default='')
    ap.add_argument('--deck-weights', type=str, default='')
    ap.add_argument('--mirror-prob', type=float, default=0.25)
    ap.add_argument('--deck-jitter-prob', type=float, default=0.20)
    ap.add_argument('--deck-jitter-slots', type=int, default=3)
    ap.add_argument('--comeback-start-prob', type=float, default=0.15,
                    help='Probability of starting an episode from a live zero-leak mid-game prize-deficit snapshot')
    ap.add_argument('--curriculum-warmup-games', type=int, default=36)
    ap.add_argument('--aux-coef', type=float, default=0.08,
                    help='Weight on verified Sync-CRN counterfactual winner KL loss (0.0 disables Sync-CRN)')
    ap.add_argument('--aux-batch-size', type=int, default=64)
    ap.add_argument('--aux-buffer-size', type=int, default=4096)
    ap.add_argument('--aux-max-uses', type=int, default=6,
                    help='Max minibatch replays per verified Sync-CRN sample so buffer stays near-on-policy')
    ap.add_argument('--synccrn-probes-per-update', type=int, default=128)
    ap.add_argument('--synccrn-worlds', type=int, default=6)
    ap.add_argument('--synccrn-cands', type=int, default=4)
    ap.add_argument('--synccrn-sim-steps', type=int, default=64)
    ap.add_argument('--synccrn-min-gain', type=float, default=0.10)
    ap.add_argument('--envs', type=int, default=12)
    ap.add_argument('--total-steps', type=int, default=3_000_000)
    ap.add_argument('--max-updates', type=int, default=0)
    ap.add_argument('--rollout-steps', type=int, default=16384)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--minibatch-size', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1.5e-5)
    ap.add_argument('--lr-end', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--critic-warmup-steps', type=int, default=0)
    ap.add_argument('--critic-warmup-lr', type=float, default=1.5e-4)
    ap.add_argument('--gamma', type=float, default=1.0)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--clip-ratio', type=float, default=0.18)
    ap.add_argument('--entropy-coef', type=float, default=0.003)
    ap.add_argument('--entropy-coef-end', type=float, default=0.002)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--anchor-kl-coef', type=float, default=0.0)
    ap.add_argument('--target-kl', type=float, default=0.025)
    ap.add_argument('--cancel-credit', type=str, default='repeat_joint', choices=V2_CANCEL_CREDIT_MODES)
    ap.add_argument('--cancel-zero-entropy', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--loop-penalty', type=float, default=0.06)
    ap.add_argument('--loop-penalty-cap', type=float, default=0.36)
    ap.add_argument('--self-play-ratio', type=float, default=0.50)
    ap.add_argument('--snapshot-ratio', type=float, default=0.30)
    ap.add_argument('--ref-v2-ratio', type=float, default=0.10)
    ap.add_argument('--v1-ratio', type=float, default=0.10)
    ap.add_argument('--snapshot-every', type=int, default=3)
    ap.add_argument('--snapshot-pool-size', type=int, default=8)
    ap.add_argument('--checkpoint-every', type=int, default=5)
    ap.add_argument('--state-save-every', type=int, default=5)
    ap.add_argument('--resume-if-exists', action='store_true')
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202730)
    args = ap.parse_args()

    run_ppo_v24_stage3(
        init_checkpoint=args.init_checkpoint,
        output_dir=args.output,
        value_checkpoint=(args.value_checkpoint or None),
        val_critic_mix=args.val_critic_mix,
        tier=args.tier,
        v1_anchor_path=(args.v1_anchor or None),
        ref_v2_opponent_path=(args.ref_v2_opponent or None),
        decks=args.decks,
        learner_decks=(args.learner_decks or None),
        deck_weights=(args.deck_weights or None),
        mirror_prob=args.mirror_prob,
        deck_jitter_prob=args.deck_jitter_prob,
        deck_jitter_slots=args.deck_jitter_slots,
        comeback_start_prob=args.comeback_start_prob,
        curriculum_warmup_games=args.curriculum_warmup_games,
        aux_coef=args.aux_coef,
        aux_batch_size=args.aux_batch_size,
        aux_buffer_size=args.aux_buffer_size,
        aux_max_uses=args.aux_max_uses,
        synccrn_probes_per_update=args.synccrn_probes_per_update,
        synccrn_worlds=args.synccrn_worlds,
        synccrn_cands=args.synccrn_cands,
        synccrn_sim_steps=args.synccrn_sim_steps,
        synccrn_min_gain=args.synccrn_min_gain,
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
        cancel_credit=args.cancel_credit,
        cancel_zero_entropy=args.cancel_zero_entropy,
        loop_penalty=args.loop_penalty,
        loop_penalty_cap=args.loop_penalty_cap,
        self_play_ratio=args.self_play_ratio,
        snapshot_ratio=args.snapshot_ratio,
        ref_v2_ratio=args.ref_v2_ratio,
        v1_ratio=args.v1_ratio,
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
