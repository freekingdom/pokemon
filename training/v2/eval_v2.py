"""Unified v2 Evaluation Harness: Paired-Seat Head-to-Head Duel (v2 vs v1 / v2 vs v2) & Fixed-Board Probes.

Supports:
  1. `run_paired_duel`: Fair paired-seat (seat-swapped, identical RNG seed + identical first player!)
     matches comparing:
       - v2 Policy (`EncoderV9`) [raw or timed IS-MCTS with `StandaloneValueNetV2`]
       - vs v1 Policy (`Encoder v8`, e.g. `R2`) [raw or IS-MCTS with `V3`] OR another v2 checkpoint!
     Reports overall & per-deck win rate, paired `swept / split / lostBoth`, latency stats, and timeouts.
  2. `run_v2_quick_probes`: Evaluates v2 Policy + v2 ValueNet natively on fixed tactical positions
     (including anti-saturation check on Probe 12) to catch regressions immediately after B1/B2/B3/B4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.cancel_guard import GuardedSession
from training.rl.choices import ChoiceController
from training.rl.encoding import Encoder
from training.rl.history import PolicyHistory
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    canonical_action_signature,
    deterministic_argmax_probs,
    match_planned_choice_token,
    semantic_choice_selection,
)
from training.rl.network import collate as collate_v8
from training.stage9_value_net import load_value_network
from training.stage10_tactical_probes import (
    _build_eevee_trap_state,
    _build_probe12_behind_survival_state,
    _build_t1_neo_upper_state,
    _build_t1_sada_order_state,
)
from training.v2.architectures_v2 import (
    load_v2_policy_checkpoint,
    load_v2_value_checkpoint,
)
from training.v2.common import (
    DEFAULT_CUSTOM_DECK_FILE,
    DEFAULT_V1_TEACHER,
    DEFAULT_V1_VALUE,
    PRESET_11_DECKS,
    SIM_SESSION_DEFAULTS,
    V2Session,
    atomic_write_json,
    load_deck_pool,
    load_v1_teacher,
    resolve_device,
)
from training.v2.encoding_v9 import EncoderV9, collate_v9
from training.v2.public_memory import PublicMemoryTracker


def _advance_tx_root(prev_tx_root, prev_pkt, sel, after_pkt, seat):
    """Keep `tx_root` cleanly synchronized across normal, forced, and view choices."""
    after_d = (after_pkt or {}).get('decision') or {}
    if after_d.get('kind') != 'choice' or after_pkt.get('player') != seat:
        return None
    prev_d = (prev_pkt or {}).get('decision') or {}
    prev_kind = prev_d.get('kind')
    if prev_kind == 'action':
        phase = (((prev_pkt or {}).get('observation') or {}).get('state') or {}).get('phase')
        if phase != 'play' or not isinstance(sel, dict):
            return None
        cand = next((c for c in (prev_d.get('candidates') or []) if c['id'] == sel.get('actionId')), None)
        if cand is None:
            return None
        return {
            'visibleState': prev_pkt['observation']['state'],
            'knownDeckTop': prev_pkt['observation'].get('knownDeckTop'),
            'rootActionSig': canonical_action_signature(cand['action']),
            'prefixSelections': [],
        }
    if prev_kind == 'choice' and prev_tx_root is not None:
        if (prev_d.get('choice') or {}).get('view'):
            return None
        sem_s = semantic_choice_selection(prev_pkt, sel)
        if sem_s is None:
            return None
        return {
            **prev_tx_root,
            'prefixSelections': [*prev_tx_root.get('prefixSelections', []), sem_s],
        }
    return None


class _SideAgent:
    """Unified wrapper so a duel side can be either v2 (`EncoderV9`) or v1 (`Encoder v8`), raw or searched."""

    def __init__(
        self,
        *,
        version: str,
        policy,
        encoder,
        device: str,
        searcher: GumbelISSearcher | None = None,
        search_env: SearchEnv | None = None,
    ):
        self.version = version  # 'v2' | 'v1'
        self.policy = policy
        self.encoder = encoder
        self.device = device
        self.searcher = searcher
        self.search_env = search_env
        self.latencies_ms: list[float] = []
        self.timeouts = 0
        self.failed_branches = 0
        self.searched_decisions = 0

    def new_session(self, seat: int, own_deck_list: dict | None):
        if self.version == 'v2':
            return V2Session(self.encoder, seat, SIM_SESSION_DEFAULTS, own_deck_list=own_deck_list)
        return GuardedSession(self.encoder, SIM_SESSION_DEFAULTS)

    def select_action(self, *, pkt: dict, enc, sess, tracker_id: str | None, tx_root: dict | None,
                      planned_next_sig: str | None, planned_choice_sigs: list | None, seed: int):
        t0 = time.perf_counter()
        mask = np.asarray(enc.mask, dtype=bool)
        if self.version == 'v2':
            batch = collate_v9([enc], self.device)
        else:
            batch = collate_v8([enc], self.device)
        with torch.no_grad():
            dist, rv = self.policy(batch)
            prior = dist.probs[0].float().cpu().numpy()
            root_v = float(rv.float().item())

        d_kind = (pkt.get('decision') or {}).get('kind')
        if d_kind == 'choice' and planned_choice_sigs:
            m_tok, rem = match_planned_choice_token(pkt, sess.controller, enc, planned_choice_sigs)
            if m_tok is not None:
                self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                return int(m_tok), root_v, planned_next_sig, rem

        if self.searcher is None or self.search_env is None or int(mask.sum()) <= 1:
            act_i = deterministic_argmax_probs(prior, mask)
            self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return act_i, root_v, None, None

        mem = sess.memory if self.version == 'v2' else None
        res = self.searcher.search_one(SearchRequest(
            game_id='duel',
            packet=pkt,
            encoded=enc,
            prior_probs=prior,
            root_value=root_v,
            search_env=self.search_env,
            seed=seed,
            tracker_id=tracker_id,
            session_history=sess.history,
            controller=sess.controller,
            tx_root=tx_root,
            planned_action_sig=planned_next_sig,
            public_memory=mem,
        ))
        self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.searched:
            self.searched_decisions += 1
        if res.timed_out:
            self.timeouts += 1
        self.failed_branches += int(res.failed_branches)
        return (
            int(res.action_index),
            float(res.search_value),
            res.planned_next_action_sig,
            list(res.planned_choice_option_sigs) if res.planned_choice_option_sigs else None,
        )


def _build_side_agent(
    *,
    policy_path: Path,
    value_path: Path | None,
    version: str,
    catalog: dict,
    device: str,
    use_search: bool,
    search_cfg: SearchConfig | None,
    search_env: SearchEnv | None,
    beta_normal: float = 0.03,
    beta_behind: float = 0.18,
) -> _SideAgent:
    if version == 'v2':
        enc = EncoderV9(catalog)
        pol, _ = load_v2_policy_checkpoint(policy_path, enc, device=device)
        val_fn = None
        if use_search:
            if value_path is not None:
                val_net, _ = load_v2_value_checkpoint(value_path, enc, device=device)
                val_fn = lambda b: val_net.predict_value(b, beta_normal=beta_normal, beta_behind=beta_behind)
            searcher = GumbelISSearcher(enc, pol, device, search_cfg, value_eval_fn=val_fn)
        else:
            searcher = None
        return _SideAgent(version='v2', policy=pol, encoder=enc, device=device, searcher=searcher, search_env=search_env)

    # v1 (`Encoder v8`)
    pol, enc, _ = load_v1_teacher(policy_path, catalog, device)
    val_fn = None
    if use_search:
        if value_path is not None:
            v1_eval_fn, _, _ = load_value_network(value_path, enc, device)
            val_fn = v1_eval_fn
        searcher = GumbelISSearcher(enc, pol, device, search_cfg, value_eval_fn=val_fn)
    else:
        searcher = None
    return _SideAgent(version='v1', policy=pol, encoder=enc, device=device, searcher=searcher, search_env=search_env)


CORE_CROSS_MATCHUPS: tuple[tuple[str, str], ...] = (
    ('preset-fire', 'preset-dragapult'),
    ('preset-fire', 'preset-gardevoir'),
    ('preset-fire', 'preset-raging-bolt'),
    ('preset-selfdestruct-dragapult', 'preset-gholdengo'),
    ('preset-festival', 'preset-joltik'),
    ('preset-dragapult', 'preset-gardevoir'),
    ('preset-raging-bolt', 'preset-gholdengo'),
    ('preset-n-zoroark', 'preset-selfdestruct-dragapult'),
    ('preset-froslass', 'preset-eevee-box'),
    ('preset-n-zoroark', 'preset-gardevoir'),
    ('preset-froslass', 'preset-dragapult'),
    ('preset-eevee-box', 'preset-joltik'),
)


def resolve_cross_matchups(
    spec: str | list[tuple[str, str]] | None,
    deck_ids: list[str],
    deck_specs: dict[str, dict],
) -> list[tuple[str, str]]:
    """Resolve cross-matchup pairs (`dA != dB`) from `'core'`, `'all_pairs'`, or `'a:b,c:d'`."""
    if isinstance(spec, list):
        pairs = [(str(a).strip(), str(b).strip()) for a, b in spec]
    else:
        raw = str(spec or 'core').strip()
        if not raw or raw == 'core':
            pairs = [(a, b) for a, b in CORE_CROSS_MATCHUPS if a in deck_specs and b in deck_specs]
            if not pairs:
                pairs = [(deck_ids[i], deck_ids[j]) for i in range(len(deck_ids)) for j in range(i + 1, len(deck_ids))]
        elif raw == 'all_pairs':
            pairs = [(deck_ids[i], deck_ids[j]) for i in range(len(deck_ids)) for j in range(i + 1, len(deck_ids))]
        else:
            pairs = []
            for item in raw.split(','):
                tok = item.strip()
                if not tok:
                    continue
                if ':' not in tok:
                    raise ValueError(f'Invalid cross-matchup entry {tok!r}; expected deckA:deckB')
                a, b = [x.strip() for x in tok.split(':', 1)]
                pairs.append((a, b))
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for a, b in pairs:
        if a not in deck_specs or b not in deck_specs:
            raise ValueError(f'Unknown deck in cross-matchup {a}:{b}')
        if a == b:
            raise ValueError(f'Cross-matchup decks must differ, got {a}:{b}')
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b))
    return out


def _empty_side_stats() -> dict:
    return {'games': 0, 'terminated': 0, 'wins': 0, 'losses': 0, 'draws': 0, 'truncated': 0, 'loopTruncs': 0}


def _record_outcome(stats: dict, *, terminated: bool, reward: float, loop_trunc: bool) -> float | None:
    stats['games'] += 1
    if terminated:
        stats['terminated'] += 1
        if reward > 0.5:
            stats['wins'] += 1
            return 1.0
        if reward < -0.5:
            stats['losses'] += 1
            return 0.0
        stats['draws'] += 1
        return 0.5
    stats['truncated'] += 1
    if loop_trunc:
        stats['loopTruncs'] += 1
    return None


def _finalize_side_stats(stats: dict) -> dict:
    t = int(stats['wins']) + int(stats['losses']) + int(stats['draws'])
    return {
        **stats,
        'terminated': t,
        'winRate': round((stats['wins'] + 0.5 * stats['draws']) / t, 4) if t > 0 else None,
        'truncationRate': round(stats['truncated'] / max(1, stats['games']), 4),
    }


def _merge_side_stats(dst: dict, src: dict) -> dict:
    for k in ('games', 'terminated', 'wins', 'losses', 'draws', 'truncated', 'loopTruncs'):
        dst[k] = int(dst.get(k, 0)) + int(src.get(k, 0))
    return _finalize_side_stats(dst)


def _play_one_duel_game(
    *,
    env: PokemonEnv,
    cand: _SideAgent,
    opp: _SideAgent,
    deck0: dict,
    deck1: dict,
    cand_seat: int,
    game_seed: int,
    use_search: bool,
    tag: str,
) -> tuple[bool, float, bool]:
    """Run one single head-to-head game; returns `(terminated, cand_reward, loop_trunc)`."""
    pkt = env.reset(seed=game_seed, decks=[deck0, deck1], first=0)
    agents = [opp, opp]
    agents[cand_seat] = cand
    agents[1 - cand_seat] = opp
    dl0 = pkt['observation']['state']['players'][0].get('deckList')
    dl1 = pkt['observation']['state']['players'][1].get('deckList')
    sessions = [agents[0].new_session(0, dl0), agents[1].new_session(1, dl1)]
    tids = [None, None]
    if use_search:
        tids = [f'{tag}_s0', f'{tag}_s1']
        agents[0].search_env.belief_create(tids[0], 0, dl0)
        agents[1].search_env.belief_create(tids[1], 1, dl1)
    tx_roots = [None, None]
    plan_next = [None, None]
    plan_ch = [None, None]
    step_n = 0

    try:
        while not pkt.get('terminated') and not pkt.get('truncated') and pkt.get('decision') is not None:
            seat = int(pkt['player'])
            ag = agents[seat]
            sess = sessions[seat]
            if use_search and tids[seat]:
                js_b = ag.search_env.belief_observe(tids[seat], pkt)
                if ag.version == 'v2':
                    sess.memory.sync_from_belief(js_b)
            forced = sess.forced_request(pkt)
            if forced is not None:
                prev_p = pkt
                pkt = env.step(forced)
                for s in sessions:
                    s.result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, forced, pkt, seat)
                continue
            enc, fb = sess.prepare(pkt)
            if fb['stop']:
                pkt = env.truncate('policy_loop')
                break
            step_n += 1
            act_i, val_f, p_next, p_ch = ag.select_action(
                pkt=pkt, enc=enc, sess=sess, tracker_id=tids[seat],
                tx_root=tx_roots[seat], planned_next_sig=plan_next[seat],
                planned_choice_sigs=plan_ch[seat],
                seed=int((game_seed + step_n * 131 + seat * 17) & 0xffffffff),
            )
            plan_next[seat] = p_next
            plan_ch[seat] = p_ch
            ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, val_f, capture_trace=False)
            if sel is None:
                pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
            else:
                prev_p = pkt
                after = env.step(sel)
                pkt, _ = sess.finish_step(prev_p, ctrl, tok, sel, after, tr)
                sessions[1 - seat].result(pkt)
                tx_roots[seat] = _advance_tx_root(tx_roots[seat], prev_p, sel, pkt, seat)
    finally:
        if use_search and tids[0] is not None:
            agents[0].search_env.belief_release([tids[0]])
            agents[1].search_env.belief_release([tids[1]])

    if pkt.get('terminated'):
        r = float((pkt.get('rewards') or [0.0, 0.0])[cand_seat])
        return True, r, False
    info = pkt.get('info') or {}
    loop_trunc = (info.get('reason') or info.get('truncationReason')) == 'policy_loop'
    return False, 0.0, loop_trunc


def run_paired_duel(
    *,
    cand_policy: Path | str,
    cand_value: Path | str | None = None,
    cand_version: str = 'v2',
    opp_policy: Path | str = DEFAULT_V1_TEACHER,
    opp_value: Path | str | None = DEFAULT_V1_VALUE,
    opp_version: str = 'v1',
    decks: str = 'all11',
    pairs_per_deck: int = 5,
    eval_mode: str = 'mirror',
    cross_matchups: str | list[tuple[str, str]] | None = None,
    use_search: bool = False,
    step_time_budget_ms: float = 1800.0,
    endgame_time_budget_ms: float = 4500.0,
    max_steps: int = 550,
    max_turns: int = 100,
    device: str = 'auto',
    seed: int = 202610,
    out_path: Path | str | None = None,
    workers: int = 1,
    include_raw_latencies: bool = False,
    mirror_indices: list[int] | None = None,
    cross_indices: list[int] | None = None,
) -> dict:
    """Run fair paired-seat mirror and/or symmetric 4-game cross-matchup duels with exact seed & first-turn parity.

    Modes (`eval_mode`):
      - `'mirror'` (default): `2 * pairs_per_deck` seat-swapped games per deck in `decks`.
      - `'cross'`: `4 * pairs_per_deck` symmetric games per `(dA, dB)` pair in `cross_matchups`
        (2 sub-pairs per seed: A-first seat-swapped + B-first seat-swapped, zero deck/first-turn bias!).
      - `'both'`: runs both mirror and cross matchups in one unified evaluation pass.

    Supports `--workers N` multi-process parallelism across mirrors & cross matchups.
    Strictly separates decisive wins/losses/draws from truncated/loop games so truncated
    matches NEVER disguise themselves as 50% win rate!
    """
    if eval_mode not in ('mirror', 'cross', 'both'):
        raise ValueError(f'Unknown eval_mode: {eval_mode!r} (expected mirror|cross|both)')

    deck_ids, deck_specs = load_deck_pool(decks, custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
    if eval_mode in ('cross', 'both'):
        # Ensure all 19 catalog decks are available when resolving cross matchups (e.g. 'core' or explicit pairs)
        _, all_specs = load_deck_pool('all19', custom_deck_file=DEFAULT_CUSTOM_DECK_FILE)
        deck_specs = {**all_specs, **deck_specs}
        cross_pairs = resolve_cross_matchups(cross_matchups or 'core', deck_ids, deck_specs)
    else:
        cross_pairs = []

    mirror_decks = list(deck_ids) if eval_mode in ('mirror', 'both') else []
    m_global_indices = list(mirror_indices) if mirror_indices is not None else list(range(len(mirror_decks)))
    c_global_indices = list(cross_indices) if cross_indices is not None else list(range(len(cross_pairs)))
    if len(m_global_indices) != len(mirror_decks):
        raise ValueError(f'mirror_indices length ({len(m_global_indices)}) != mirror_decks ({len(mirror_decks)})')
    if len(c_global_indices) != len(cross_pairs):
        raise ValueError(f'cross_indices length ({len(c_global_indices)}) != cross_pairs ({len(cross_pairs)})')

    tasks = (
        [('mirror', g_idx, did) for g_idx, did in zip(m_global_indices, mirror_decks)]
        + [('cross', g_idx, f'{a}:{b}') for g_idx, (a, b) in zip(c_global_indices, cross_pairs)]
    )
    if not tasks:
        raise ValueError('No evaluation matchups scheduled (check --eval-mode, --decks, --cross-matchups)')

    n_workers = max(1, min(int(workers), len(tasks)))
    if n_workers > 1:
        t0_p = time.perf_counter()
        buckets = [[] for _ in range(n_workers)]
        for i, task in enumerate(tasks):
            buckets[i % n_workers].append(task)
        env_vars = dict(os.environ)
        env_vars.setdefault('OMP_NUM_THREADS', '1')
        env_vars.setdefault('MKL_NUM_THREADS', '1')
        with tempfile.TemporaryDirectory(prefix='eval_v2_workers_') as td:
            td_p = Path(td)
            procs = []
            out_files = []
            for wi, b_tasks in enumerate(buckets):
                b_mirrors = [(g_idx, val) for kind, g_idx, val in b_tasks if kind == 'mirror']
                b_cross = [(g_idx, val) for kind, g_idx, val in b_tasks if kind == 'cross']
                if b_mirrors and b_cross:
                    w_mode = 'both'
                elif b_cross:
                    w_mode = 'cross'
                else:
                    w_mode = 'mirror'
                wf = td_p / f'w_{wi}.json'
                out_files.append(wf)
                cmd = [
                    sys.executable, '-m', 'training.v2.eval_v2',
                    '--cand-policy', str(cand_policy),
                    '--cand-version', str(cand_version),
                    '--opp-policy', str(opp_policy),
                    '--opp-version', str(opp_version),
                    '--eval-mode', w_mode,
                    '--decks', ','.join(val for _, val in b_mirrors) if b_mirrors else 'all11',
                    '--pairs-per-deck', str(pairs_per_deck),
                    '--max-steps', str(max_steps),
                    '--max-turns', str(max_turns),
                    '--step-time-budget-ms', str(step_time_budget_ms),
                    '--endgame-time-budget-ms', str(endgame_time_budget_ms),
                    '--device', str(device),
                    '--seed', str(seed),
                    '--workers', '1',
                    '--out', str(wf),
                    '--include-raw-latencies',
                ]
                if b_mirrors:
                    cmd.extend(['--mirror-indices', ','.join(str(g_idx) for g_idx, _ in b_mirrors)])
                if b_cross:
                    cmd.extend(['--cross-matchups', ','.join(val for _, val in b_cross)])
                    cmd.extend(['--cross-indices', ','.join(str(g_idx) for g_idx, _ in b_cross)])
                if cand_value:
                    cmd.extend(['--cand-value', str(cand_value)])
                if opp_value:
                    cmd.extend(['--opp-value', str(opp_value)])
                if use_search:
                    cmd.append('--search')
                procs.append((wi, subprocess.Popen(cmd, env=env_vars)))
            for wi, p in procs:
                rc = p.wait()
                if rc != 0:
                    for _, op in procs:
                        if op.poll() is None:
                            op.terminate()
                    raise RuntimeError(f'eval_v2 worker {wi + 1}/{n_workers} failed with exit code {rc}')

            by_deck_m = {}
            by_matchup_m = {}
            by_deck_played_m: dict[str, dict] = {}
            tot_g = tot_w = tot_l = tot_d = tot_tr = tot_lp = 0
            tot_sw = tot_sp = tot_lb = tot_inc = 0
            tot_to = tot_fb = 0
            mir_w = mir_n = 0.0
            crs_w = crs_n = 0.0
            preset_w = custom_w = 0.0
            preset_n = custom_n = 0
            all_lats = []
            all_sched_entries: list[str] = []
            preset_set = set(PRESET_11_DECKS)
            for wf in out_files:
                r = json.loads(wf.read_text(encoding='utf-8'))
                all_lats.extend(r.get('candLatenciesMs') or [])
                all_sched_entries.extend(r.get('scheduleEntries') or [])
                tot_to += int(r.get('candTimeouts', 0))
                tot_fb += int(r.get('candFailedBranches', 0))
                for did, ds in (r.get('byDeck') or {}).items():
                    by_deck_m[did] = ds
                    tot_g += int(ds['games'])
                    tot_w += int(ds['wins'])
                    tot_l += int(ds['losses'])
                    tot_d += int(ds['draws'])
                    tot_tr += int(ds['truncated'])
                    tot_lp += int(ds['loopTruncs'])
                    tot_sw += int(ds['swept']); tot_sp += int(ds['split'])
                    tot_lb += int(ds['lostBoth']); tot_inc += int(ds['incomplete'])
                    dt = int(ds['terminated'])
                    mir_w += ds['wins'] + 0.5 * ds['draws']; mir_n += dt
                    if did in preset_set:
                        preset_w += ds['wins'] + 0.5 * ds['draws']; preset_n += dt
                    else:
                        custom_w += ds['wins'] + 0.5 * ds['draws']; custom_n += dt
                for mkey, ms in (r.get('byMatchup') or {}).items():
                    by_matchup_m[mkey] = ms
                    tot_g += int(ms['games'])
                    tot_w += int(ms['wins'])
                    tot_l += int(ms['losses'])
                    tot_d += int(ms['draws'])
                    tot_tr += int(ms['truncated'])
                    tot_lp += int(ms['loopTruncs'])
                    tot_sw += int(ms['swept']); tot_sp += int(ms['split'])
                    tot_lb += int(ms['lostBoth']); tot_inc += int(ms['incomplete'])
                    mt = int(ms['terminated'])
                    crs_w += ms['wins'] + 0.5 * ms['draws']; crs_n += mt
                    for side_dk, side_s in ((ms['deckA'], ms['candAsA']), (ms['deckB'], ms['candAsB'])):
                        st_n = int(side_s['terminated'])
                        if side_dk in preset_set:
                            preset_w += side_s['wins'] + 0.5 * side_s['draws']; preset_n += st_n
                        else:
                            custom_w += side_s['wins'] + 0.5 * side_s['draws']; custom_n += st_n
                for did, dps in (r.get('byDeckPlayed') or {}).items():
                    by_deck_played_m[did] = _merge_side_stats(by_deck_played_m.get(did, _empty_side_stats()), dps)

            tot_t = tot_w + tot_l + tot_d
            dec_wr = round((tot_w + 0.5 * tot_d) / tot_t, 4) if tot_t > 0 else None
            lat_arr = np.asarray(all_lats, dtype=np.float64) if all_lats else np.zeros(1)
            ordered_by_deck = {did: by_deck_m[did] for did in mirror_decks if did in by_deck_m}
            for did, ds in by_deck_m.items():
                if did not in ordered_by_deck:
                    ordered_by_deck[did] = ds
            ordered_by_matchup = {
                f'{a}__vs__{b}': by_matchup_m[f'{a}__vs__{b}']
                for a, b in cross_pairs if f'{a}__vs__{b}' in by_matchup_m
            }
            for mk, ms in by_matchup_m.items():
                if mk not in ordered_by_matchup:
                    ordered_by_matchup[mk] = ms
            sched_fp = hashlib.sha256('\n'.join(sorted(all_sched_entries)).encode('utf-8')).hexdigest()[:16]
            merged = {
                'mode': 'v2_paired_duel_done',
                'evalMode': eval_mode,
                'seed': int(seed),
                'scheduleFingerprint': sched_fp,
                'cand': {'version': cand_version, 'policy': str(cand_policy), 'value': str(cand_value) if cand_value else None},
                'opp': {'version': opp_version, 'policy': str(opp_policy), 'value': str(opp_value) if opp_value else None},
                'useSearch': use_search,
                'workers': n_workers,
                'games': tot_g, 'terminated': tot_t,
                'wins': tot_w, 'losses': tot_l, 'draws': tot_d,
                'truncated': tot_tr, 'loopTruncs': tot_lp,
                'winRate': dec_wr, 'decisiveWinRate': dec_wr,
                'mirrorWinRate': round(mir_w / mir_n, 4) if mir_n > 0 else None,
                'crossWinRate': round(crs_w / crs_n, 4) if crs_n > 0 else None,
                'presetWinRate': round(preset_w / preset_n, 4) if preset_n > 0 else None,
                'customWinRate': round(custom_w / custom_n, 4) if custom_n > 0 else None,
                'drawRate': round(tot_d / max(1, tot_g), 4),
                'truncationRate': round(tot_tr / max(1, tot_g), 4),
                'loopRate': round(tot_lp / max(1, tot_g), 4),
                'paired': {'swept': tot_sw, 'split': tot_sp, 'lostBoth': tot_lb, 'incomplete': tot_inc},
                'candLatencyMs': {
                    'p50': round(float(np.percentile(lat_arr, 50)), 1),
                    'p95': round(float(np.percentile(lat_arr, 95)), 1),
                    'max': round(float(lat_arr.max()), 1),
                },
                'candTimeouts': tot_to,
                'candFailedBranches': tot_fb,
                'byDeck': ordered_by_deck,
                'byMatchup': ordered_by_matchup,
                'byDeckPlayed': by_deck_played_m,
                'elapsedSeconds': round(time.perf_counter() - t0_p, 1),
            }
            if out_path:
                atomic_write_json(Path(out_path), merged)
            print(json.dumps(merged, ensure_ascii=False), flush=True)
            return merged

    dev = resolve_device(device)
    scfg = SearchConfig(
        worlds=3, top_k=3, turn_horizon=2, max_sim_steps=64,
        skip_prior_threshold=0.85, always_include_attack_and_end=True,
        search_choices=True, choice_scope='board_hand_deck',
        choice_top_k=3, choice_skip_prior_threshold=0.85,
        deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
        search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70,
        ply3_skip_prior_threshold=0.65, ply2_include_attack=True, ply2_on_choices=True,
        max_deep_splits_per_world=4, q_scale=3.0,
        step_time_budget_ms=step_time_budget_ms,
        endgame_time_budget_ms=endgame_time_budget_ms,
    ) if use_search else None

    t0 = time.perf_counter()
    by_deck = {}
    by_matchup = {}
    by_deck_played: dict[str, dict] = {}
    tot_games = 0
    tot_wins = 0
    tot_losses = 0
    tot_draws = 0
    tot_truncated = 0
    tot_loop_truncs = 0
    tot_swept, tot_split, tot_lost, tot_incomplete = 0, 0, 0, 0
    mir_dec_w, mir_dec_n = 0.0, 0
    crs_dec_w, crs_dec_n = 0.0, 0
    preset_set = set(PRESET_11_DECKS)
    preset_dec_w, preset_dec_n = 0.0, 0
    custom_dec_w, custom_dec_n = 0.0, 0
    schedule_entries: list[str] = []

    with PokemonEnv(max_steps=max_steps, max_turns=max_turns) as env:
        catalog = env.catalog()
        senv_c = SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=max_steps, max_turns=max_turns) if use_search else None
        senv_o = SearchEnv(custom_deck_file=DEFAULT_CUSTOM_DECK_FILE, max_steps=max_steps, max_turns=max_turns) if use_search else None
        try:
            cand = _build_side_agent(
                policy_path=Path(cand_policy), value_path=(Path(cand_value) if cand_value else None),
                version=cand_version, catalog=catalog, device=dev,
                use_search=use_search, search_cfg=scfg, search_env=senv_c,
            )
            opp = _build_side_agent(
                policy_path=Path(opp_policy), value_path=(Path(opp_value) if opp_value else None),
                version=opp_version, catalog=catalog, device=dev,
                use_search=use_search, search_cfg=scfg, search_env=senv_o,
            )

            # 1) Mirror matchups (`2 * pairs_per_deck` per deck) — seeded strictly by global `d_idx`!
            for d_idx, did in zip(m_global_indices, mirror_decks):
                d_st = _empty_side_stats()
                dp_st = by_deck_played.setdefault(did, _empty_side_stats())
                swept, split, lost_both, incomplete = 0, 0, 0, 0
                for p_idx in range(pairs_per_deck):
                    pair_seed = int((seed + d_idx * 1009 + p_idx * 97) & 0x7fffffff)
                    pair_scores = []
                    pair_complete = True
                    for cand_seat in (0, 1):
                        schedule_entries.append(f'mirror:{did}:p{p_idx}:cs{cand_seat}:seed={pair_seed}')
                        term, rew, loop_t = _play_one_duel_game(
                            env=env, cand=cand, opp=opp,
                            deck0=deck_specs[did], deck1=deck_specs[did],
                            cand_seat=cand_seat, game_seed=pair_seed,
                            use_search=use_search, tag=f'm{d_idx}_p{p_idx}_cs{cand_seat}',
                        )
                        sc = _record_outcome(d_st, terminated=term, reward=rew, loop_trunc=loop_t)
                        _record_outcome(dp_st, terminated=term, reward=rew, loop_trunc=loop_t)
                        if sc is None:
                            pair_complete = False
                        else:
                            pair_scores.append(sc)
                    if not pair_complete:
                        incomplete += 1
                    elif sum(pair_scores) >= 1.99:
                        swept += 1
                    elif sum(pair_scores) <= 0.01:
                        lost_both += 1
                    else:
                        split += 1

                fin = _finalize_side_stats(d_st)
                by_deck[did] = {**fin, 'swept': swept, 'split': split, 'lostBoth': lost_both, 'incomplete': incomplete}
                tot_games += fin['games']
                tot_wins += fin['wins']
                tot_losses += fin['losses']
                tot_draws += fin['draws']
                tot_truncated += fin['truncated']
                tot_loop_truncs += fin['loopTruncs']
                tot_swept += swept; tot_split += split; tot_lost += lost_both; tot_incomplete += incomplete
                mir_dec_w += fin['wins'] + 0.5 * fin['draws']
                mir_dec_n += fin['terminated']
                if did in preset_set:
                    preset_dec_w += fin['wins'] + 0.5 * fin['draws']
                    preset_dec_n += fin['terminated']
                else:
                    custom_dec_w += fin['wins'] + 0.5 * fin['draws']
                    custom_dec_n += fin['terminated']

            # 2) Symmetric 4-game cross matchups (`4 * pairs_per_deck` per `(dA, dB)` pair) — seeded strictly by global `m_idx`!
            for m_idx, (dA, dB) in zip(c_global_indices, cross_pairs):
                m_st = _empty_side_stats()
                as_a_st = _empty_side_stats()
                as_b_st = _empty_side_stats()
                dp_a = by_deck_played.setdefault(dA, _empty_side_stats())
                dp_b = by_deck_played.setdefault(dB, _empty_side_stats())
                swept, split, lost_both, incomplete = 0, 0, 0, 0
                for p_idx in range(pairs_per_deck):
                    base_seed = int((seed + 50021 + m_idx * 1009 + p_idx * 193) & 0x7fffffff)
                    # Sub-pair 0: (dA first, dB second); Sub-pair 1: (dB first, dA second)
                    for ord_idx, (dk0, dk1, s_off) in enumerate(((dA, dB, 0), (dB, dA, 53))):
                        sub_seed = int((base_seed + s_off) & 0x7fffffff)
                        pair_scores = []
                        pair_complete = True
                        for cand_seat in (0, 1):
                            schedule_entries.append(f'cross:{dk0}:{dk1}:p{p_idx}:o{ord_idx}:cs{cand_seat}:seed={sub_seed}')
                            cand_dk = dk0 if cand_seat == 0 else dk1
                            term, rew, loop_t = _play_one_duel_game(
                                env=env, cand=cand, opp=opp,
                                deck0=deck_specs[dk0], deck1=deck_specs[dk1],
                                cand_seat=cand_seat, game_seed=sub_seed,
                                use_search=use_search, tag=f'c{m_idx}_p{p_idx}_o{ord_idx}_cs{cand_seat}',
                            )
                            sc = _record_outcome(m_st, terminated=term, reward=rew, loop_trunc=loop_t)
                            if cand_dk == dA:
                                _record_outcome(as_a_st, terminated=term, reward=rew, loop_trunc=loop_t)
                                _record_outcome(dp_a, terminated=term, reward=rew, loop_trunc=loop_t)
                            else:
                                _record_outcome(as_b_st, terminated=term, reward=rew, loop_trunc=loop_t)
                                _record_outcome(dp_b, terminated=term, reward=rew, loop_trunc=loop_t)
                            if sc is None:
                                pair_complete = False
                            else:
                                pair_scores.append(sc)
                        if not pair_complete:
                            incomplete += 1
                        elif sum(pair_scores) >= 1.99:
                            swept += 1
                        elif sum(pair_scores) <= 0.01:
                            lost_both += 1
                        else:
                            split += 1

                fin_m = _finalize_side_stats(m_st)
                fin_a = _finalize_side_stats(as_a_st)
                fin_b = _finalize_side_stats(as_b_st)
                by_matchup[f'{dA}__vs__{dB}'] = {
                    'deckA': dA,
                    'deckB': dB,
                    **fin_m,
                    'swept': swept, 'split': split, 'lostBoth': lost_both, 'incomplete': incomplete,
                    'candAsA': fin_a,
                    'candAsB': fin_b,
                }
                tot_games += fin_m['games']
                tot_wins += fin_m['wins']
                tot_losses += fin_m['losses']
                tot_draws += fin_m['draws']
                tot_truncated += fin_m['truncated']
                tot_loop_truncs += fin_m['loopTruncs']
                tot_swept += swept; tot_split += split; tot_lost += lost_both; tot_incomplete += incomplete
                crs_dec_w += fin_m['wins'] + 0.5 * fin_m['draws']
                crs_dec_n += fin_m['terminated']
                for side_dk, side_fin in ((dA, fin_a), (dB, fin_b)):
                    if side_dk in preset_set:
                        preset_dec_w += side_fin['wins'] + 0.5 * side_fin['draws']
                        preset_dec_n += side_fin['terminated']
                    else:
                        custom_dec_w += side_fin['wins'] + 0.5 * side_fin['draws']
                        custom_dec_n += side_fin['terminated']

            tot_term = tot_wins + tot_losses + tot_draws
            dec_wr = round((tot_wins + 0.5 * tot_draws) / tot_term, 4) if tot_term > 0 else None
            cand_lats = np.asarray(cand.latencies_ms, dtype=np.float64) if cand.latencies_ms else np.zeros(1)
            sched_fp = hashlib.sha256('\n'.join(sorted(schedule_entries)).encode('utf-8')).hexdigest()[:16]
            report = {
                'mode': 'v2_paired_duel_done',
                'evalMode': eval_mode,
                'seed': int(seed),
                'scheduleFingerprint': sched_fp,
                'cand': {'version': cand_version, 'policy': str(cand_policy), 'value': str(cand_value) if cand_value else None},
                'opp': {'version': opp_version, 'policy': str(opp_policy), 'value': str(opp_value) if opp_value else None},
                'useSearch': use_search,
                'games': tot_games,
                'terminated': tot_term,
                'wins': tot_wins,
                'losses': tot_losses,
                'draws': tot_draws,
                'truncated': tot_truncated,
                'loopTruncs': tot_loop_truncs,
                'winRate': dec_wr,
                'decisiveWinRate': dec_wr,
                'mirrorWinRate': round(mir_dec_w / mir_dec_n, 4) if mir_dec_n > 0 else None,
                'crossWinRate': round(crs_dec_w / crs_dec_n, 4) if crs_dec_n > 0 else None,
                'presetWinRate': round(preset_dec_w / preset_dec_n, 4) if preset_dec_n > 0 else None,
                'customWinRate': round(custom_dec_w / custom_dec_n, 4) if custom_dec_n > 0 else None,
                'drawRate': round(tot_draws / max(1, tot_games), 4),
                'truncationRate': round(tot_truncated / max(1, tot_games), 4),
                'loopRate': round(tot_loop_truncs / max(1, tot_games), 4),
                'paired': {'swept': tot_swept, 'split': tot_split, 'lostBoth': tot_lost, 'incomplete': tot_incomplete},
                'candLatencyMs': {
                    'p50': round(float(np.percentile(cand_lats, 50)), 1),
                    'p95': round(float(np.percentile(cand_lats, 95)), 1),
                    'max': round(float(cand_lats.max()), 1),
                },
                'candTimeouts': cand.timeouts,
                'candFailedBranches': cand.failed_branches,
                'byDeck': by_deck,
                'byMatchup': by_matchup,
                'byDeckPlayed': {k: _finalize_side_stats(v) for k, v in by_deck_played.items()},
                'elapsedSeconds': round(time.perf_counter() - t0, 1),
            }
            if include_raw_latencies:
                report['candLatenciesMs'] = [round(float(x), 2) for x in cand.latencies_ms]
                report['scheduleEntries'] = schedule_entries
            if out_path:
                atomic_write_json(Path(out_path), report)
            if not include_raw_latencies:
                print(json.dumps(report, ensure_ascii=False), flush=True)
            return report
        finally:
            if senv_c is not None:
                senv_c.close()
            if senv_o is not None:
                senv_o.close()


def main():
    ap = argparse.ArgumentParser(description='Unified v2 Paired-Seat Duel Evaluation Harness (Mirror + Symmetric Cross)')
    ap.add_argument('--cand-policy', type=str, required=True)
    ap.add_argument('--cand-value', type=str, default='')
    ap.add_argument('--cand-version', type=str, default='v2', choices=['v2', 'v1'])
    ap.add_argument('--opp-policy', type=str, default=str(DEFAULT_V1_TEACHER))
    ap.add_argument('--opp-value', type=str, default=str(DEFAULT_V1_VALUE))
    ap.add_argument('--opp-version', type=str, default='v1', choices=['v2', 'v1'])
    ap.add_argument('--eval-mode', type=str, default='mirror', choices=['mirror', 'cross', 'both'])
    ap.add_argument('--decks', type=str, default='all11')
    ap.add_argument('--cross-matchups', type=str, default='core',
                    help="Cross matchups for eval-mode=cross|both: 'core' (12 curated preset pairs), 'all_pairs', or 'deckA:deckB,...'")
    ap.add_argument('--pairs-per-deck', type=int, default=5)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=550)
    ap.add_argument('--max-turns', type=int, default=100)
    ap.add_argument('--step-time-budget-ms', type=float, default=1800.0)
    ap.add_argument('--endgame-time-budget-ms', type=float, default=4500.0)
    ap.add_argument('--search', action='store_true')
    ap.add_argument('--out', type=str, default='')
    ap.add_argument('--include-raw-latencies', action='store_true')
    ap.add_argument('--mirror-indices', type=str, default='',
                    help='Internal worker global mirror matchup indices (comma-separated)')
    ap.add_argument('--cross-indices', type=str, default='',
                    help='Internal worker global cross matchup indices (comma-separated)')
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=202610)
    args = ap.parse_args()
    m_idx_arg = [int(x) for x in args.mirror_indices.split(',') if x.strip()] if args.mirror_indices.strip() else None
    c_idx_arg = [int(x) for x in args.cross_indices.split(',') if x.strip()] if args.cross_indices.strip() else None

    run_paired_duel(
        cand_policy=args.cand_policy,
        cand_value=(args.cand_value or None),
        cand_version=args.cand_version,
        opp_policy=args.opp_policy,
        opp_value=(args.opp_value or None),
        opp_version=args.opp_version,
        eval_mode=args.eval_mode,
        decks=args.decks,
        cross_matchups=args.cross_matchups,
        pairs_per_deck=args.pairs_per_deck,
        workers=args.workers,
        max_steps=args.max_steps,
        max_turns=args.max_turns,
        step_time_budget_ms=args.step_time_budget_ms,
        endgame_time_budget_ms=args.endgame_time_budget_ms,
        use_search=args.search,
        out_path=(args.out or None),
        include_raw_latencies=args.include_raw_latencies,
        mirror_indices=m_idx_arg,
        cross_indices=c_idx_arg,
        device=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
