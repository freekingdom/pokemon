"""Stage 9.1: Incomplete-Information Cross-Turn Gumbel Search (IS-MCTS / Root Rollout).

Design invariants:
1. ZERO HARDCODED CARD RULES: Search relies purely on the generic rules engine
   (`tools/search-env.mjs`) and the neural network's own policy prior `pi_theta` and
   value head `V_theta`.
2. STRICT ZERO-LEAK & CLOSED-DECKLIST: All parallel worlds are created exclusively via
   `tools/search-env.mjs` + `training/determinize.mjs` (`BeliefTracker` + closed-decklist
   Bayesian posterior + count jitter). Hidden opponent hand, deck, prizes, deckList,
   deckId, and deck name are never exposed.
3. ZERO FINGERPRINT IMPACT: Lives outside all hashed RL/Stage7/Guard/Architecture tuples.
4. DUAL-USE FOR STAGE 9.1 & 9.2: Produces both the selected action (Stage 9.1 zero-training
   benchmark) AND Gumbel-improved policy/value targets `(improved_probs, search_value)`
   ready for Stage 9.2 Expert Iteration distillation.
"""
from dataclasses import dataclass, field
import copy
import json
import math
import pathlib
import subprocess
import numpy as np
import torch

from .cancel_guard import GuardedSession
from .choices import ChoiceController
from .network import collate


def canonical_action_signature(action):
    return json.dumps(action, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def option_semantic_sig(opt):
    """Canonical semantic identifier for a choice option across determinized worlds."""
    if opt.get('mon'):
        return {'monId': opt['mon']['id']}
    card = opt.get('card')
    if card and not card.get('hidden'):
        sig = {'cardKey': card.get('key')}
        if card.get('id'):
            sig['cardId'] = card['id']
        return sig
    return {'label': opt.get('label')}


def option_dedup_key(opt):
    """Equivalence key so identical deck copies (e.g. 2x miraidon) are not searched twice."""
    if opt.get('mon'):
        return f"mon:{opt['mon']['id']}"
    card = opt.get('card')
    if card and not card.get('hidden'):
        return f"card:{card.get('key')}"
    return f"label:{opt.get('label')}"


def semantic_choice_selection(packet, selection):
    """Convert an engine choice `selection` into a world-transferable semantic dict."""
    op = selection.get('operation', 'select')
    if op != 'select':
        return {'operation': op, 'optionSigs': []}
    by_id = {o['id']: o for o in (packet.get('decision', {}).get('choice', {}).get('options') or [])}
    sigs = []
    for oid in selection.get('ids') or []:
        opt = by_id.get(oid)
        if opt is None:
            return None
        sigs.append(option_semantic_sig(opt))
    return {'operation': 'select', 'optionSigs': sigs}


class SearchEnv:
    """Python JSONL client for a standalone `tools/search-env.mjs` Node worker."""

    def __init__(self, *, custom_deck_file=None, max_steps=400, max_turns=100, node='node'):
        root = pathlib.Path(__file__).resolve().parents[2]
        worker = root / 'tools' / 'search-env.mjs'
        self._process = subprocess.Popen(
            [node, str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding='utf-8', bufsize=1,
        )
        self._serial = 0
        try:
            self.configure(custom_deck_file=custom_deck_file, max_steps=max_steps, max_turns=max_turns)
        except Exception:
            self.close()
            raise

    def _send(self, command, **fields):
        self._serial += 1
        req = {'requestId': self._serial, 'command': command, **fields}
        self._process.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
        self._process.stdin.flush()
        return self._serial

    def _recv(self, expected_id):
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError('search-env worker exited unexpectedly')
        resp = json.loads(line)
        if resp.get('requestId') != expected_id:
            raise RuntimeError(f"search-env out-of-sequence response: {resp.get('requestId')} != {expected_id}")
        if 'error' in resp:
            raise ValueError(resp['error']['message'])
        return resp['result']

    def _call(self, command, **fields):
        return self._recv(self._send(command, **fields))

    def configure(self, *, custom_deck_file=None, max_steps=400, max_turns=100):
        opts = {'maxSteps': int(max_steps), 'maxTurns': int(max_turns)}
        if custom_deck_file:
            opts['customDeckFile'] = str(custom_deck_file)
        return self._call('configure', options=opts)

    def belief_create(self, tracker_id, seat, own_deck_list=None):
        return self._call('belief_create', trackerId=tracker_id, seat=int(seat), ownDeckList=own_deck_list)

    def belief_observe(self, tracker_id, packet):
        return self._call('belief_observe', trackerId=tracker_id, packet=packet)

    def belief_release(self, tracker_ids):
        return self._call('belief_release', trackerIds=list(tracker_ids))

    def determinize_many(self, items):
        return self._call('determinize_many', items=items)

    def clone_and_step_many(self, items):
        return self._call('clone_and_step_many', items=items)

    def batch_step(self, commands):
        return self._call('batch_step', commands=commands)

    def release_slots(self, slot_ids):
        if not slot_ids:
            return {'activeSlots': 0}
        return self._call('release_slots', slotIds=list(slot_ids))

    def send_determinize_many(self, items):
        return self._send('determinize_many', items=items)

    def send_clone_and_step_many(self, items):
        return self._send('clone_and_step_many', items=items)

    def send_clone_and_replay_choice_many(self, items):
        return self._send('clone_and_replay_choice_many', items=items)

    def send_clone_and_promote_many(self, items):
        return self._send('clone_and_promote_many', items=items)

    def send_batch_step(self, commands):
        return self._send('batch_step', commands=commands)

    def send_release_slots(self, slot_ids):
        return self._send('release_slots', slotIds=list(slot_ids))

    def recv(self, req_id):
        return self._recv(req_id)

    def close(self):
        proc = getattr(self, '_process', None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    self._call('shutdown')
                except (BrokenPipeError, RuntimeError, ValueError, OSError):
                    pass
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.stdout:
                proc.stdout.close()
            self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass
class SearchConfig:
    worlds: int = 4
    top_k: int = 4
    turn_horizon: int = 2
    max_sim_steps: int = 48
    skip_prior_threshold: float = 0.85
    always_include_attack_and_end: bool = True
    always_include_retreat: bool = False
    search_choices: bool = True
    choice_scope: str = 'all'
    choice_top_k: int = 3
    choice_skip_prior_threshold: float = 0.85
    search_depth: int = 1
    ply2_top_k: int = 2
    ply2_skip_prior_threshold: float = 0.70
    ply3_skip_prior_threshold: float = 0.65
    ply2_include_attack: bool = True
    ply2_on_choices: bool = True
    deep_q_scale: float = 1.0
    max_deep_splits_per_world: int = 8
    search_opponent_turn_promotions: bool = True
    q_scale: float = 4.0
    jitter_slots: int = 4
    posterior_temp: float = 1.0
    cancel_penalty: float = 0.15
    terminal_progress_tiebreak: float = 0.12

    def __post_init__(self):
        if self.choice_scope not in ('all', 'board', 'board_hand', 'none'):
            raise ValueError(f'Unknown choice_scope: {self.choice_scope!r}')
        if self.choice_scope == 'none':
            self.search_choices = False
        elif not self.search_choices:
            self.choice_scope = 'none'
        self.search_depth = max(1, min(3, int(self.search_depth)))
        self.ply2_top_k = max(1, int(self.ply2_top_k))
        self.max_deep_splits_per_world = max(1, int(self.max_deep_splits_per_world))


@dataclass
class SearchRequest:
    game_id: str
    packet: dict
    encoded: object
    prior_probs: np.ndarray
    root_value: float
    search_env: SearchEnv
    seed: int
    tracker_id: str = None
    session_history: object = None
    controller: object = None
    tx_root: dict = None
    planned_action_sig: str = None


@dataclass
class SearchResult:
    action_index: int
    improved_probs: np.ndarray
    search_value: float
    chosen_q: float
    root_value: float
    searched: bool
    flipped_top1: bool
    decision_kind: str = 'action'
    candidate_q: dict = field(default_factory=dict)
    sim_steps: int = 0
    failed_branches: int = 0
    ply2_splits: int = 0
    ko_promotion: bool = False
    planned_next_action_sig: str = None
    world_agreement: float = 1.0
    q_margin: float = 0.0


def deterministic_argmax_probs(probs, mask, *, tol=1e-5):
    """Deterministic tie-breaking argmax so batched BLAS rounding (envs=1 vs envs=N)
    never flips identical options (e.g., face-down hidden prize cards)."""
    legal = np.asarray(mask, dtype=bool)
    p = np.where(legal, np.asarray(probs[:len(legal)], dtype=np.float64), -1.0)
    max_p = float(p.max())
    tied = np.flatnonzero(legal & (p >= max_p - tol))
    return int(tied[0]) if len(tied) > 0 else int(np.argmax(p))


def _select_root_candidates(packet, encoded, prior_probs, cfg: SearchConfig, *, planned_action_sig=None):
    """Select top-K legal non-concede root candidates, keeping BOTH best attack, legal tool
    attack (`index == 99`), best end, and any persisted multi-step continuation plan."""
    decision = packet.get('decision') or {}
    cands = decision.get('candidates') or []
    legal_indices = [
        i for i, m in enumerate(encoded.mask)
        if bool(m) and i < len(cands) and cands[i]['action'].get('type') != 'concede'
    ]
    if not legal_indices:
        legal_indices = [i for i, m in enumerate(encoded.mask) if bool(m)]
    if len(legal_indices) <= 1:
        return legal_indices

    # Deterministic tie-break by index for identical prior probs
    ranked = sorted(legal_indices, key=lambda i: (-round(float(prior_probs[i]), 5), i))

    tool_atk_idx = next(
        (i for i in ranked if cands[i]['action'].get('type') == 'attack' and cands[i]['action'].get('index') == 99),
        None,
    )
    planned_idx = None
    if planned_action_sig:
        planned_idx = next(
            (i for i in ranked if canonical_action_signature(cands[i]['action']) == planned_action_sig),
            None,
        )

    force_search = False
    if cfg.always_include_attack_and_end and tool_atk_idx is not None and tool_atk_idx != ranked[0]:
        force_search = True
    if planned_idx is not None and planned_idx != ranked[0]:
        force_search = True
    if cfg.always_include_retreat:
        has_retreat = any(cands[i]['action'].get('type') == 'retreat' for i in legal_indices)
        seat = packet.get('player')
        players = ((packet.get('observation') or {}).get('state') or {}).get('players') or []
        own_active = players[seat] if (isinstance(seat, int) and 0 <= seat < len(players)) else None
        active_mon = own_active.get('active') if isinstance(own_active, dict) else None
        if has_retreat and active_mon and int(active_mon.get('damage', 0) or 0) > 0:
            force_search = True
    if float(prior_probs[ranked[0]]) >= cfg.skip_prior_threshold and not force_search:
        return [ranked[0]]

    chosen = list(ranked[: max(1, min(cfg.top_k, len(ranked)))])
    if len(ranked) > len(chosen):
        must_types = []
        if cfg.always_include_attack_and_end:
            must_types.extend(('attack', 'end'))
        if cfg.always_include_retreat:
            must_types.append('retreat')
        for must_type in must_types:
            best_of_type = next((i for i in ranked if cands[i]['action'].get('type') == must_type), None)
            if best_of_type is not None and best_of_type not in chosen:
                if float(prior_probs[best_of_type]) >= 1e-4 or must_type in ('attack', 'retreat'):
                    chosen.append(best_of_type)
        if cfg.always_include_attack_and_end and tool_atk_idx is not None and tool_atk_idx not in chosen:
            chosen.append(tool_atk_idx)
        if planned_idx is not None and planned_idx not in chosen:
            chosen.append(planned_idx)
    return chosen


def _select_choice_candidates(packet, controller, encoded, prior_probs, cfg: SearchConfig):
    """Select top-K semantically distinct complete-submission candidates for a `choice` menu.

    Scopes (0 card-specific rules):
    - `all`: all non-hidden, non-view choices
    - `board`: in-play Pokemon targets (`opt['mon']`) + public discard recovery (`ruleFacts.kind == 'recovery'`)
    - `board_hand`: `board` + pure own-hand choices (`opt['card']['id'] in own.hand`, e.g. hand discard costs),
      including 2-pick lookahead completion on exact 2-card own-hand choices (`min == max == 2`)
    - `none`: disabled
    Returns list of `(token_index, semantic_branch_selection)`.
    """
    if not cfg.search_choices or cfg.choice_scope == 'none' or controller is None:
        return []
    decision = packet.get('decision') or {}
    if decision.get('kind') != 'choice':
        return []
    choice = decision.get('choice') or {}
    # Skip top-N random view peeks (`pokegear`, `electricGenerator`, `explorer`, `bug`, `eri`, `heavyBall`)
    if choice.get('view'):
        return []
    options = choice.get('options') or []
    # Skip hidden menus (e.g. face-down prize selection)
    if any((o.get('card') or {}).get('hidden') for o in options):
        return []

    state = (packet.get('observation') or {}).get('state') or {}
    seat = packet.get('player')
    players = state.get('players') or []
    own = players[seat] if (isinstance(seat, int) and 0 <= seat < len(players)) else {}
    own_hand_ids = {c.get('id') for c in (own.get('hand') or []) if isinstance(c, dict) and c.get('id')}
    is_own_hand = bool(options) and bool(own_hand_ids) and all(
        isinstance(o.get('card'), dict) and o['card'].get('id') in own_hand_ids
        for o in options
    )

    if cfg.choice_scope in ('board', 'board_hand'):
        is_board_mon = bool(options) and all(isinstance(o.get('mon'), dict) for o in options)
        is_public_recovery = bool(options) and all(
            isinstance(o.get('ruleFacts'), dict) and o['ruleFacts'].get('kind') == 'recovery'
            for o in options
        )
        allowed = is_board_mon or is_public_recovery or (cfg.choice_scope == 'board_hand' and is_own_hand)
        if not allowed:
            return []

    tokens, ctrl_mask = controller.menu()
    target_max = controller.amount if controller.amount is not None else int(choice.get('max', 1))
    already_selected = list(controller.selected)
    already_sigs = [option_semantic_sig(options[i]) for i in already_selected]

    # Exact 2-card own-hand pick-1 lookahead (e.g. Ultra Ball / Superior Energy Retrieval discard cost):
    # evaluates complete 2-card discard pairs so pick 1 can avoid discarding a key card!
    if (cfg.choice_scope in ('board_hand', 'all')
            and is_own_hand
            and len(already_selected) == 0
            and int(choice.get('min', 0)) == 2
            and int(choice.get('max', 0)) == 2
            and target_max == 2
            and getattr(controller, 'plans', None) is None
            and choice.get('energyCost') is None):
        hand_groups = {}
        legal_opt_tokens = []
        for tok_i, tok in enumerate(tokens):
            if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
                continue
            if tok.kind != 'option':
                continue
            opt = options[tok.index]
            dkey = option_dedup_key(opt)
            p_val = float(prior_probs[tok_i])
            legal_opt_tokens.append((tok_i, tok.index, dkey, p_val, opt))
            g = hand_groups.get(dkey)
            if g is None:
                hand_groups[dkey] = {'best_idx': tok_i, 'opt_idx': tok.index, 'best_p': p_val, 'sum_p': p_val, 'dkey': dkey, 'opt': opt}
            else:
                g['sum_p'] += p_val
                if p_val > g['best_p'] + 1e-6:
                    g['best_idx'] = tok_i
                    g['opt_idx'] = tok.index
                    g['best_p'] = p_val
                    g['opt'] = opt
        if len(hand_groups) >= 3:
            ranked_h = sorted(hand_groups.values(), key=lambda g: (-round(g['sum_p'], 5), g['best_idx']))
            if ranked_h[0]['sum_p'] >= cfg.choice_skip_prior_threshold:
                return []
            k = max(2, min(int(cfg.choice_top_k), len(ranked_h)))
            top_dkey = ranked_h[0]['dkey']
            ranked_all_opts = sorted(legal_opt_tokens, key=lambda x: (-round(x[3], 5), x[0]))
            out = []
            for g in ranked_h[:k]:
                # Pair candidate `g` with best distinct partner; for non-top1 candidates prefer a partner
                # different from top-1 so search explicitly evaluates keeping `ranked_h[0]` in hand!
                partner = None
                if g['dkey'] != top_dkey:
                    partner = next(
                        (x for x in ranked_all_opts if x[1] != g['opt_idx'] and x[2] != top_dkey),
                        None,
                    )
                if partner is None:
                    partner = next((x for x in ranked_all_opts if x[1] != g['opt_idx']), None)
                if partner is None:
                    continue
                sem = {
                    'operation': 'select',
                    'optionSigs': [option_semantic_sig(g['opt']), option_semantic_sig(partner[4])],
                }
                out.append((g['best_idx'], sem))
            if len(out) >= 2:
                return out
        return []

    # Collect legal complete-submission tokens, deduplicating identical deck copies
    groups = {}  # dedup_key -> {'best_idx': int, 'best_p': float, 'sum_p': float, 'sem': dict}
    for tok_i, tok in enumerate(tokens):
        if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
            continue
        if tok.kind == 'finish':
            sem = {'operation': 'select', 'optionSigs': list(already_sigs)}
            dkey = '__finish__'
        elif tok.kind == 'option':
            # Only branch when selecting this option directly completes & submits the choice
            if len(already_selected) + 1 < target_max:
                continue
            opt = options[tok.index]
            sem = {'operation': 'select', 'optionSigs': [*already_sigs, option_semantic_sig(opt)]}
            dkey = option_dedup_key(opt)
        else:
            continue
        p_val = float(prior_probs[tok_i])
        g = groups.get(dkey)
        if g is None:
            groups[dkey] = {'best_idx': tok_i, 'best_p': p_val, 'sum_p': p_val, 'sem': sem}
        else:
            g['sum_p'] += p_val
            if p_val > g['best_p'] + 1e-6:
                g['best_idx'] = tok_i
                g['best_p'] = p_val
                g['sem'] = sem

    if len(groups) < 2:
        return []

    ranked = sorted(groups.values(), key=lambda g: (-round(g['sum_p'], 5), g['best_idx']))
    if ranked[0]['sum_p'] >= cfg.choice_skip_prior_threshold:
        return []

    k = max(2, min(int(cfg.choice_top_k), len(ranked)))
    return [(g['best_idx'], g['sem']) for g in ranked[:k]]


def _is_ko_promotion_choice(packet, cfg: SearchConfig):
    """Generic structural detector for post-KO active promotion choices (0 card rules!).

    Matches when `own.active is None`, `opp.active is not None`, `len(own.bench) >= 2`,
    and every legal option is a single-pick bench Pokemon of the deciding seat.
    """
    if (not cfg.search_choices
            or cfg.choice_scope not in ('all', 'board', 'board_hand')
            or not cfg.search_opponent_turn_promotions):
        return False
    decision = packet.get('decision') or {}
    if decision.get('kind') != 'choice':
        return False
    choice = decision.get('choice') or {}
    if choice.get('view') or int(choice.get('min', 0)) != 1 or int(choice.get('max', 0)) != 1:
        return False
    state = (packet.get('observation') or {}).get('state') or {}
    if state.get('phase') != 'play':
        return False
    seat = packet.get('player')
    players = state.get('players') or []
    if not isinstance(seat, int) or not (0 <= seat < len(players)) or len(players) < 2:
        return False
    own = players[seat]
    opp = players[1 - seat]
    if own.get('active') is not None or opp.get('active') is None:
        return False
    bench = own.get('bench') or []
    if len(bench) < 2:
        return False
    bench_ids = {m.get('id') for m in bench if isinstance(m, dict) and m.get('id')}
    options = choice.get('options') or []
    return bool(options) and all(
        isinstance(o.get('mon'), dict) and o['mon'].get('id') in bench_ids
        for o in options
    )


def _infer_promotion_advance_mode(packet):
    """Infer how the rules engine advances immediately after `promote()` completes.

    - Own turn (`state.current == seat`): `'none'` (learner continues own turn)
    - Checkup KO (`own.koTurn != state.turn`): `'afterCheckup'` (swap turn & beginTurn)
    - Opponent attack KO (`own.damageKoTurn == state.turn` or attack log this turn): `'endTurn'`
    - Opponent mid-turn ability/trainer KO: `'none'` (opponent continues their turn & may attack)
    """
    state = (packet.get('observation') or {}).get('state') or {}
    seat = int(packet['player'])
    if state.get('current') == seat:
        return 'none'
    players = state.get('players') or []
    own = players[seat]
    turn = state.get('turn')
    if own.get('koTurn') != turn:
        return 'afterCheckup'
    if own.get('damageKoTurn') == turn:
        return 'endTurn'
    for line in reversed(state.get('logs') or []):
        s_line = str(line)
        if '回合开始，抽1张牌' in s_line:
            break
        if '使用「' in s_line:
            return 'endTurn'
    return 'none'


def _select_ply2_candidates(packet, encoded, prior_probs, cfg: SearchConfig, *, skip_threshold=None):
    """Select up to `ply2_top_k` (+ optional best legal attack & tool attack `index == 99`)
    candidates at a post-root same-turn `action` node for Stage 9.3 multi-ply combo tree expansion."""
    decision = packet.get('decision') or {}
    cands = decision.get('candidates') or []
    legal_indices = [
        i for i, m in enumerate(encoded.mask)
        if bool(m) and i < len(cands) and cands[i]['action'].get('type') != 'concede'
    ]
    if not legal_indices:
        legal_indices = [i for i, m in enumerate(encoded.mask) if bool(m)]
    if len(legal_indices) <= 1:
        return legal_indices

    ranked = sorted(legal_indices, key=lambda i: (-round(float(prior_probs[i]), 5), i))
    tool_atk_idx = next(
        (i for i in ranked if cands[i]['action'].get('type') == 'attack' and cands[i]['action'].get('index') == 99),
        None,
    )
    thresh = cfg.ply2_skip_prior_threshold if skip_threshold is None else float(skip_threshold)
    force_tool = bool(cfg.ply2_include_attack and tool_atk_idx is not None and tool_atk_idx != ranked[0])
    if float(prior_probs[ranked[0]]) >= thresh and not force_tool:
        return [ranked[0]]

    chosen = list(ranked[: max(1, min(int(cfg.ply2_top_k), len(ranked)))])
    if cfg.ply2_include_attack and len(ranked) > len(chosen):
        best_atk = next((i for i in ranked if cands[i]['action'].get('type') == 'attack'), None)
        if best_atk is not None and best_atk not in chosen and float(prior_probs[best_atk]) >= 1e-4:
            chosen.append(best_atk)
        if tool_atk_idx is not None and tool_atk_idx not in chosen:
            chosen.append(tool_atk_idx)
    return chosen


def _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale):
    """Compute sound Gumbel improved policy over legal actions.

    Key safety invariant (Stage 9.2 distillation hygiene):
    - Unsearched actions NEVER receive boosted probability above their original prior `p[i]`!
    - Probability mass `p_S = sum_{a in S} p[a]` is redistributed strictly among searched
      actions `S = candidate_q.keys()` via `prior[a] * exp(q_scale * (Q(a) - mean_Q_S))`.
    - Returns `(improved_probs, searched_expected_value)`.
    """
    n = len(mask)
    legal = np.asarray(mask, dtype=bool)
    p = np.asarray(prior_probs[:n], dtype=np.float64).copy()
    p[~legal] = 0.0
    s = float(p.sum())
    if s > 0.0:
        p /= s
    else:
        p[legal] = 1.0 / max(1, int(legal.sum()))

    searched_ids = [i for i in sorted(candidate_q) if 0 <= i < n and legal[i]]
    if not searched_ids:
        return p.astype(np.float32), None

    q_vals = np.array([float(candidate_q[i]) for i in searched_ids], dtype=np.float64)
    q_baseline = float(q_vals.mean())
    logits = np.array(
        [math.log(max(float(p[i]), 1e-8)) + q_scale * (float(candidate_q[i]) - q_baseline) for i in searched_ids],
        dtype=np.float64,
    )
    logits -= float(logits.max())
    exps = np.exp(np.clip(logits, -60.0, 60.0))
    searched_dist = exps / max(float(exps.sum()), 1e-12)

    p_searched_mass = float(sum(p[i] for i in searched_ids))
    # Ensure searched set always holds at least its prior mass (and never shrinks to 0)
    p_searched_mass = min(1.0, max(p_searched_mass, 1e-6))

    improved = p.copy()
    for i in searched_ids:
        improved[i] = 0.0
    for i, w in zip(searched_ids, searched_dist):
        improved[i] = p_searched_mass * float(w)
    imp_sum = float(improved.sum())
    if imp_sum > 0.0:
        improved /= imp_sum

    expected_v = float(np.dot(searched_dist, q_vals))
    return improved.astype(np.float32), expected_v


def _terminal_progress_score(pkt, root_seat: int, base_r: float) -> float:
    """Secondary tie-break score in [0, 1] for equal-outcome terminal branches ONLY.

    Never modifies the primary terminal value (+1.0 for win, -1.0 for loss).
    """
    if base_r == 0.0:
        return 0.0
    players = ((pkt.get('observation') or {}).get('state') or {}).get('players') or []
    if len(players) < 2:
        return 0.0
    own_p = len(players[root_seat].get('prizes') or [])
    opp_pl = players[1 - root_seat]
    opp_p = len(opp_pl.get('prizes') or [])
    if base_r < 0.0:
        prize_prog = max(0.0, min(1.0, (6.0 - float(own_p)) / 6.0))
        opp_mons = [m for m in ([opp_pl.get('active')] + list(opp_pl.get('bench') or [])) if isinstance(m, dict)]
        opp_dmg = sum(float(m.get('damage', 0) or 0) for m in opp_mons)
        dmg_prog = max(0.0, min(1.0, opp_dmg / 600.0))
        return float(0.85 * prize_prog + 0.15 * dmg_prog)
    return float(max(0.0, min(1.0, float(opp_p) / 6.0)))


def _select_root_decision_from_q(
    prior_probs: np.ndarray,
    mask: np.ndarray,
    candidate_q: dict[int, float],
    candidate_tb: dict[int, float],
    top1_idx: int,
    node_values: dict,
    req_idx: int,
    worlds: int,
    q_scale: float,
    terminal_progress_tiebreak: float = 0.0,
) -> tuple[int, np.ndarray, float, float, float]:
    """Select root action & improved policy with strict lexicographic terminal tiers and conservative world agreement.

    Invariants:
    1. Tier 1 (Guaranteed Win): If any candidate achieves +1.0 across its valid worlds, selection is
       restricted strictly to guaranteed-win candidates — NEVER beaten by a non-win (< +1.0),
       regardless of prior probabilities (e.g. 40% prior +1.0 ALWAYS beats 60% prior +0.99).
    2. Tier 2 (Avoid Guaranteed Loss): If no guaranteed win exists but at least one candidate
       survives (> -1.0), guaranteed-loss candidates (-1.0) are excluded from selection — NEVER
       chosen over a surviving line, regardless of prior (e.g. 60% prior -1.0 NEVER beats 40% prior -0.95).
    3. Tier 3 (All Forced Loss): Only when EVERY searched candidate is -1.0 does `candidate_tb`
       (prize/damage progress) break the deadlock, while `expected_v` stays exact -1.0.
    4. `world_agreement` divides by configured `worlds` (never just `shared_w`), is 0.0 whenever
       `top1_idx` lacks a valid simulation, and `q_margin` is computed strictly on shared valid worlds.
    """
    valid_cands = sorted(candidate_q)
    tb_amp = float(terminal_progress_tiebreak or 0.0)
    win_cands = [c for c in valid_cands if candidate_q[c] >= 1.0 - 1e-6]
    surv_cands = [c for c in valid_cands if candidate_q[c] > -1.0 + 1e-6]

    if win_cands:
        # Tier 1: Restrict strictly to guaranteed-win candidates (100% immune to prior dominance!)
        win_mask = np.zeros_like(mask, dtype=bool)
        for c in win_cands:
            win_mask[c] = True
        if tb_amp > 0.0 and len(win_cands) > 1:
            tb_q = {c: 1.0 + tb_amp * float(candidate_tb.get(c, 0.0)) for c in win_cands}
            improved, _ = _gumbel_improved_policy(prior_probs, win_mask, tb_q, q_scale)
            best_cand = max(
                win_cands,
                key=lambda c: (round(float(improved[c]), 5), round(float(candidate_tb.get(c, 0.0)), 5), -c),
            )
        else:
            win_q = {c: 1.0 for c in win_cands}
            improved, _ = _gumbel_improved_policy(prior_probs, win_mask, win_q, q_scale)
            best_cand = max(win_cands, key=lambda c: (round(float(improved[c]), 5), -c))
        expected_v = 1.0
    elif surv_cands and len(surv_cands) < len(valid_cands):
        # Tier 2: Exclude guaranteed-loss (-1.0) candidates whenever any surviving line exists!
        surv_mask = mask.copy()
        for c in valid_cands:
            if c not in surv_cands:
                surv_mask[c] = False
        surv_q = {c: candidate_q[c] for c in surv_cands}
        improved, expected_v = _gumbel_improved_policy(prior_probs, surv_mask, surv_q, q_scale)
        best_cand = max(surv_cands, key=lambda c: (round(float(improved[c]), 5), -c))
    elif not surv_cands:
        # Tier 3: Every searched candidate is a guaranteed -1.0 loss -> break tie by prize/damage progress
        if tb_amp > 0.0 and len(valid_cands) >= 2:
            tb_q = {c: -1.0 + tb_amp * float(candidate_tb.get(c, 0.0)) for c in valid_cands}
            improved, _ = _gumbel_improved_policy(prior_probs, mask, tb_q, q_scale)
            best_cand = max(
                valid_cands,
                key=lambda c: (round(float(candidate_tb.get(c, 0.0)), 5), round(float(improved[c]), 5), -c),
            )
        else:
            improved, _ = _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale)
            best_cand = max(valid_cands, key=lambda c: (round(float(improved[c]), 5), -c))
        expected_v = -1.0
    else:
        # Normal non-terminal comparison
        improved, expected_v = _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale)
        best_cand = max(valid_cands, key=lambda c: (round(float(improved[c]), 5), -c))

    if int(best_cand) == int(top1_idx):
        world_agree = 1.0
        q_margin = 0.0
    else:
        world_agree = 0.0
        q_margin = 0.0
        if int(top1_idx) in candidate_q:
            shared_diffs = []
            for w_idx in range(max(1, int(worlds))):
                nid_b = (req_idx, w_idx, int(best_cand))
                nid_t = (req_idx, w_idx, int(top1_idx))
                if nid_b in node_values and nid_t in node_values:
                    shared_diffs.append(float(node_values[nid_b]) - float(node_values[nid_t]))
            if shared_diffs:
                agree_w = sum(1 for d in shared_diffs if d > 1e-4)
                world_agree = float(agree_w) / float(max(1, int(worlds)))
                q_margin = float(sum(shared_diffs) / len(shared_diffs))

    return int(best_cand), improved, float(expected_v), float(world_agree), float(q_margin)


class GumbelISSearcher:
    """Batched Cross-Turn Incomplete-Information Gumbel Searcher.

    Batches neural policy & value inference across all active (game, world, action) branches
    in lockstep so CUDA utilization stays high even across parallel games.
    """

    def __init__(self, encoder, model, device, config: SearchConfig = None, *, sim_session_config=None, value_eval_fn=None):
        self.encoder = encoder
        self.model = model
        self.device = device
        self.config = config or SearchConfig()
        self.value_eval_fn = value_eval_fn
        self.sim_session_config = dict(sim_session_config or {
            'allow_concede': False,
            'merge_zero_cost_retreat': True,
            'loop_review_after': 3,
            'loop_stop_after': 8,
        })
        self.sim_session_config['allow_concede'] = False

    def search_one(self, req: SearchRequest) -> SearchResult:
        return self.search_batch([req])[0]

    def search_batch(self, requests: list[SearchRequest]) -> list[SearchResult]:
        if not requests:
            return []
        cfg = self.config
        results = [None] * len(requests)
        active_reqs = []  # (req_idx, req, kind, cand_entries, top1_idx)
        # cand_entries: for 'action': [(cand_idx, None), ...]; for 'choice': [(tok_idx, sem_sel), ...]

        for idx, req in enumerate(requests):
            pkt = req.packet
            state = pkt.get('observation', {}).get('state', {})
            decision = pkt.get('decision') or {}
            kind = decision.get('kind') or 'action'
            mask = np.asarray(req.encoded.mask, dtype=bool)
            top1_idx = deterministic_argmax_probs(req.prior_probs, mask)

            if state.get('phase') != 'play' or kind not in ('action', 'choice'):
                results[idx] = SearchResult(
                    action_index=top1_idx,
                    improved_probs=self._norm_prior(req.prior_probs, mask),
                    search_value=float(req.root_value),
                    chosen_q=float(req.root_value),
                    root_value=float(req.root_value),
                    searched=False,
                    flipped_top1=False,
                    decision_kind=kind,
                )
                continue

            branch_mode = 'action'
            promote_advance = 'none'
            if kind == 'action':
                cands = _select_root_candidates(
                    pkt, req.encoded, req.prior_probs, cfg,
                    planned_action_sig=req.planned_action_sig,
                )
                entries = [(c, None) for c in cands]
            else:
                # 1) Own-turn choice with clean pre-action transaction root snapshot
                act_ctx = (pkt.get('info') or {}).get('actionContext') or {}
                if (cfg.search_choices
                        and req.tx_root
                        and req.tx_root.get('rootActionSig')
                        and act_ctx.get('seat') == int(pkt['player'])):
                    branch_mode = 'choice_replay'
                    entries = _select_choice_candidates(pkt, req.controller, req.encoded, req.prior_probs, cfg)
                # 2) Stage 9.3: Post-KO active promotion choice (opponent turn / checkup / fallback)
                elif _is_ko_promotion_choice(pkt, cfg):
                    branch_mode = 'ko_promote'
                    promote_advance = _infer_promotion_advance_mode(pkt)
                    entries = _select_choice_candidates(pkt, req.controller, req.encoded, req.prior_probs, cfg)
                else:
                    entries = []

            if len(entries) <= 1:
                act_idx = entries[0][0] if entries else top1_idx
                results[idx] = SearchResult(
                    action_index=act_idx,
                    improved_probs=self._norm_prior(req.prior_probs, mask),
                    search_value=float(req.root_value),
                    chosen_q=float(req.root_value),
                    root_value=float(req.root_value),
                    searched=False,
                    flipped_top1=False,
                    decision_kind=kind,
                    ko_promotion=(branch_mode == 'ko_promote'),
                )
                continue
            active_reqs.append((idx, req, kind, branch_mode, promote_advance, entries, top1_idx))

        if not active_reqs:
            return results

        # Group spawned slot IDs by SearchEnv worker for guaranteed cleanup
        env_slots = {}  # id(search_env) -> (search_env, [slot_id, ...])

        def register_slot(senv, slot_id):
            key = id(senv)
            if key not in env_slots:
                env_slots[key] = (senv, [])
            env_slots[key][1].append(slot_id)

        try:
            # 1. Determinize K closed-decklist parallel worlds per active request (pipelined across workers!)
            det_by_env = {}  # id(senv) -> (senv, [item, ...])
            for req_idx, req, kind, branch_mode, _adv, entries, _ in active_reqs:
                key = id(req.search_env)
                if key not in det_by_env:
                    det_by_env[key] = (req.search_env, [])
                if branch_mode == 'choice_replay':
                    # Determinize from clean pre-action root state using CURRENT BeliefTracker (incl. legal prize checks!)
                    det_state = req.tx_root['visibleState']
                    known_top = req.tx_root.get('knownDeckTop')
                else:
                    det_state = req.packet['observation']['state']
                    known_top = req.packet['observation'].get('knownDeckTop')
                seat = int(req.packet['player'])
                for w in range(cfg.worlds):
                    slot_id = f"r{req_idx}_w{w}"
                    register_slot(req.search_env, slot_id)
                    item = {
                        'slotId': slot_id,
                        'visibleState': det_state,
                        'knownDeckTop': known_top,
                        'seat': seat,
                        # Strictly batch-position independent seed (envs=1 === envs=N!)
                        'seed': int((req.seed + w * 9973) & 0xffffffff),
                        'jitterSlots': int(cfg.jitter_slots),
                        'posteriorTemp': float(cfg.posterior_temp),
                    }
                    if req.tracker_id:
                        item['trackerId'] = req.tracker_id
                    det_by_env[key][1].append(item)

            det_pending = [(senv, senv.send_determinize_many(items)) for senv, items in det_by_env.values()]
            for senv, rid in det_pending:
                senv.recv(rid)

            # 2. Clone each world for every candidate & execute root action, choice replay, or KO promote IN ONE BATCH!
            clone_action_by_env = {}   # id(senv) -> (senv, [item, ...])
            clone_choice_by_env = {}   # id(senv) -> (senv, [item, ...])
            clone_promote_by_env = {}  # id(senv) -> (senv, [item, ...])
            branch_meta = {}           # (id(senv), branch_slot_id) -> dict
            for req_idx, req, kind, branch_mode, promote_advance, entries, _ in active_reqs:
                senv = req.search_env
                key = id(senv)
                raw_turn = int(req.packet['observation']['state']['turn'])
                root_seat = int(req.packet['player'])
                # For opponent-turn KO promotion, anchor horizon on learner's upcoming turn (raw_turn + 1)
                effective_root_turn = (
                    raw_turn + 1
                    if (branch_mode == 'ko_promote' and req.packet['observation']['state'].get('current') != root_seat)
                    else raw_turn
                )
                ply2_eligible = (
                    cfg.search_depth >= 2
                    and (branch_mode == 'action' or (branch_mode == 'choice_replay' and cfg.ply2_on_choices))
                )
                root_cands = req.packet['decision'].get('candidates') or []
                cur_choice_title = (req.packet['decision'].get('choice') or {}).get('title')
                for w in range(cfg.worlds):
                    base_slot = f"r{req_idx}_w{w}"
                    for cand_idx, branch_sem in entries:
                        branch_id = f"r{req_idx}_w{w}_c{cand_idx}"
                        register_slot(senv, branch_id)
                        rng_seed = int((req.seed + w * 7919 + cand_idx * 3571 + 17) & 0xffffffff)
                        if branch_mode == 'action':
                            if key not in clone_action_by_env:
                                clone_action_by_env[key] = (senv, [])
                            sig = canonical_action_signature(root_cands[cand_idx]['action'])
                            clone_action_by_env[key][1].append({
                                'fromSlotId': base_slot,
                                'toSlotId': branch_id,
                                'actionSignature': sig,
                                'rngSeed': rng_seed,
                            })
                        elif branch_mode == 'choice_replay':
                            if key not in clone_choice_by_env:
                                clone_choice_by_env[key] = (senv, [])
                            clone_choice_by_env[key][1].append({
                                'fromSlotId': base_slot,
                                'toSlotId': branch_id,
                                'rootActionSignature': req.tx_root['rootActionSig'],
                                'prefixSelections': req.tx_root.get('prefixSelections') or [],
                                'currentChoiceTitle': cur_choice_title,
                                'branchSelection': branch_sem,
                                'rngSeed': rng_seed,
                            })
                        else:
                            if key not in clone_promote_by_env:
                                clone_promote_by_env[key] = (senv, [])
                            mon_id = (branch_sem.get('optionSigs') or [{}])[0].get('monId')
                            clone_promote_by_env[key][1].append({
                                'fromSlotId': base_slot,
                                'toSlotId': branch_id,
                                'seat': root_seat,
                                'monId': mon_id,
                                'advanceMode': promote_advance,
                                'rngSeed': rng_seed,
                            })

                        root_sess = GuardedSession(self.encoder, self.sim_session_config)
                        if req.session_history is not None:
                            if hasattr(req.session_history, 'exclusions'):
                                root_sess.history = copy.deepcopy(req.session_history)
                            else:
                                for attr, val in req.session_history.__dict__.items():
                                    setattr(root_sess.history, attr, copy.deepcopy(val))
                        opp_sess = GuardedSession(self.encoder, self.sim_session_config)
                        sessions = [opp_sess, opp_sess]
                        sessions[root_seat] = root_sess
                        sessions[1 - root_seat] = opp_sess
                        branch_meta[(key, branch_id)] = {
                            'req_idx': req_idx,
                            'req': req,
                            'kind': kind,
                            'branch_mode': branch_mode,
                            'cand_idx': cand_idx,
                            'world_idx': w,
                            'node_id': (req_idx, w, cand_idx),
                            'parent_node_id': None,
                            'edge_action': None,
                            'edge_sig': None,
                            'depth': 1,
                            'ply2_eligible': ply2_eligible,
                            'senv': senv,
                            'slot_id': branch_id,
                            'root_turn': effective_root_turn,
                            'root_seat': root_seat,
                            'root_action_id': None,
                            'seen_cancel_ids': set(),
                            'learner_cancels': 0,
                            'steps': 1,
                            'sessions': sessions,
                            'packet': None,
                            'value': None,
                            'terminal_tiebreak': 0.0,
                            'failed': False,
                            'done': False,
                        }

            clone_pending = [
                (key, senv, senv.send_clone_and_step_many(items))
                for key, (senv, items) in clone_action_by_env.items()
            ] + [
                (key, senv, senv.send_clone_and_replay_choice_many(items))
                for key, (senv, items) in clone_choice_by_env.items()
            ] + [
                (key, senv, senv.send_clone_and_promote_many(items))
                for key, (senv, items) in clone_promote_by_env.items()
            ]
            for key, senv, rid in clone_pending:
                res_list = senv.recv(rid)
                for r in res_list:
                    bm = branch_meta[(key, r['slotId'])]
                    if 'error' in r:
                        # Exclude errored/diverged simulations rather than poisoning Q!
                        bm['failed'] = True
                        bm['done'] = True
                        continue
                    pkt = r['transition']
                    bm['packet'] = pkt
                    info = pkt.get('info') or {}
                    bm['root_action_id'] = info.get('engineActionId')
                    # Detect immediate cancelled root action
                    last_res = info.get('lastActionResult') or {}
                    if last_res.get('status') == 'cancelled' and last_res.get('seat') == bm['root_seat']:
                        cid = last_res.get('id')
                        if cid not in bm['seen_cancel_ids']:
                            bm['seen_cancel_ids'].add(cid)
                            bm['learner_cancels'] += 1
                        bm['value'] = float(max(-1.0, min(1.0, float(bm['req'].root_value) - cfg.cancel_penalty)))
                        bm['done'] = True
                    else:
                        self._check_branch_terminal_or_horizon(bm)

            # 3. Lockstep batched rollout across ALL unfinished branches (with optional Stage 9.3 2/3-ply combo tree!)
            req_sim_steps = {req_idx: 0 for req_idx, *_ in active_reqs}
            req_ply2_splits = {req_idx: 0 for req_idx, *_ in active_reqs}
            world_split_counts = {}  # (req_idx, world_idx) -> int
            tree_nodes = {}          # node_id -> {'prior_probs', 'mask', 'depth', 'parent_node_id', 'edge_action', 'edge_sig'}

            while True:
                need_model = []        # (bm, seat, encoded)
                step_by_env = {}       # id(senv) -> (senv, [(bm, selection, pending_info), ...])
                ply2_clones_by_env = {}  # id(senv) -> (senv, [(bm_child, from_slot, sig, rng_seed, pending_info), ...])

                def queue_step(bm, selection, pending_info):
                    ek = id(bm['senv'])
                    if ek not in step_by_env:
                        step_by_env[ek] = (bm['senv'], [])
                    step_by_env[ek][1].append((bm, selection, pending_info))

                any_active = False
                for bm in list(branch_meta.values()):
                    if bm['done']:
                        continue
                    any_active = True
                    pkt = bm['packet']
                    seat = int(pkt['player'])
                    sess = bm['sessions'][seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        queue_step(bm, forced, None)
                        continue
                    enc, fb = sess.prepare(pkt)
                    if fb['stop']:
                        # Loop detected inside simulation -> mark done for leaf value eval
                        bm['done'] = True
                        continue
                    need_model.append((bm, seat, enc))

                if not any_active:
                    break

                if need_model:
                    batch = collate([row[2] for row in need_model], self.device)
                    with torch.no_grad():
                        dist, values = self.model(batch)
                        probs_np = dist.probs.detach().cpu().numpy()
                        vals = values.detach().cpu().tolist()
                    for row_i, ((bm, seat, enc_sim), val_f) in enumerate(zip(need_model, vals)):
                        pkt = bm['packet']
                        d_kind = (pkt.get('decision') or {}).get('kind')
                        cur_turn = int(pkt['observation']['state']['turn'])
                        w_key = (bm['req_idx'], bm['world_idx'])
                        can_expand = (
                            bm['ply2_eligible']
                            and bm['depth'] < cfg.search_depth
                            and d_kind == 'action'
                            and seat == bm['root_seat']
                            and cur_turn == bm['root_turn']
                            and world_split_counts.get(w_key, 0) < cfg.max_deep_splits_per_world
                        )
                        if can_expand:
                            parent_depth = bm['depth']
                            skip_t = cfg.ply2_skip_prior_threshold if parent_depth == 1 else cfg.ply3_skip_prior_threshold
                            deep_cands = _select_ply2_candidates(
                                pkt, enc_sim, probs_np[row_i], cfg, skip_threshold=skip_t
                            )
                            if len(deep_cands) >= 2:
                                parent_nid = bm['node_id']
                                tree_nodes[parent_nid] = {
                                    'prior_probs': probs_np[row_i].copy(),
                                    'mask': np.asarray(enc_sim.mask, dtype=bool).copy(),
                                    'depth': parent_depth,
                                    'parent_node_id': bm['parent_node_id'],
                                    'edge_action': bm['edge_action'],
                                    'edge_sig': bm['edge_sig'],
                                }
                                req_ply2_splits[bm['req_idx']] += 1
                                world_split_counts[w_key] = world_split_counts.get(w_key, 0) + 1
                                cands_list = pkt['decision'].get('candidates') or []
                                next_depth = parent_depth + 1
                                # Spawn sibling clones BEFORE mutating parent `bm` via Child 0!
                                for c_next in deep_cands[1:]:
                                    c_int = int(c_next)
                                    child_sessions = copy.deepcopy(bm['sessions'])
                                    ctrl2, tok2, sel2, tr2 = child_sessions[seat].begin_step(
                                        pkt, c_int, {}, float(val_f), capture_trace=False
                                    )
                                    if sel2 is None:
                                        continue
                                    child_slot_id = f"{bm['slot_id']}_d{next_depth}p{c_int}"
                                    register_slot(bm['senv'], child_slot_id)
                                    sig_next = canonical_action_signature(cands_list[c_int]['action'])
                                    child_seed = int((
                                        bm['req'].seed
                                        + bm['world_idx'] * 7919
                                        + bm['cand_idx'] * 3571
                                        + next_depth * 2027
                                        + c_int * 1013
                                        + 31
                                    ) & 0xffffffff)
                                    bm_child = {
                                        'req_idx': bm['req_idx'],
                                        'req': bm['req'],
                                        'kind': bm['kind'],
                                        'branch_mode': bm['branch_mode'],
                                        'cand_idx': bm['cand_idx'],
                                        'world_idx': bm['world_idx'],
                                        'node_id': parent_nid + (c_int,),
                                        'parent_node_id': parent_nid,
                                        'edge_action': c_int,
                                        'edge_sig': sig_next,
                                        'depth': next_depth,
                                        'ply2_eligible': bm['ply2_eligible'],
                                        'senv': bm['senv'],
                                        'slot_id': child_slot_id,
                                        'root_turn': bm['root_turn'],
                                        'root_seat': bm['root_seat'],
                                        'root_action_id': bm['root_action_id'],
                                        'seen_cancel_ids': set(bm['seen_cancel_ids']),
                                        'learner_cancels': bm['learner_cancels'],
                                        'steps': bm['steps'],
                                        'sessions': child_sessions,
                                        'packet': None,
                                        'value': None,
                                        'failed': False,
                                        'done': False,
                                    }
                                    ek = id(bm['senv'])
                                    if ek not in ply2_clones_by_env:
                                        ply2_clones_by_env[ek] = (bm['senv'], [])
                                    ply2_clones_by_env[ek][1].append(
                                        (bm_child, bm['slot_id'], sig_next, child_seed, (seat, pkt, ctrl2, tok2, sel2, tr2))
                                    )
                                d0 = int(deep_cands[0])
                                bm['parent_node_id'] = parent_nid
                                bm['node_id'] = parent_nid + (d0,)
                                bm['edge_action'] = d0
                                bm['edge_sig'] = canonical_action_signature(cands_list[d0]['action'])
                                bm['depth'] = next_depth
                                act_i = d0
                            else:
                                bm['depth'] = parent_depth + 1
                                act_i = int(deep_cands[0]) if deep_cands else deterministic_argmax_probs(probs_np[row_i], enc_sim.mask)
                        else:
                            act_i = deterministic_argmax_probs(probs_np[row_i], enc_sim.mask)

                        sess = bm['sessions'][seat]
                        ctrl, tok, sel, tr = sess.begin_step(pkt, int(act_i), {}, float(val_f), capture_trace=False)
                        if sel is None:
                            bm['packet'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                            self._check_branch_terminal_or_horizon(bm)
                        else:
                            queue_step(bm, sel, (seat, pkt, ctrl, tok, tr))

                # CRITICAL ORDERING: Execute deep clones BEFORE Child 0's `batch_step` mutates parent slots!
                if ply2_clones_by_env:
                    p2_pending = [
                        (ek, senv, items, senv.send_clone_and_step_many([
                            {
                                'fromSlotId': from_slot,
                                'toSlotId': bm_c['slot_id'],
                                'actionSignature': sig,
                                'rngSeed': c_seed,
                            }
                            for bm_c, from_slot, sig, c_seed, _ in items
                        ]))
                        for ek, (senv, items) in ply2_clones_by_env.items()
                    ]
                    for ek, senv, items, rid in p2_pending:
                        resp_list = senv.recv(rid)
                        by_id = {r['slotId']: r for r in resp_list}
                        for bm_c, _from_slot, _sig, _c_seed, (seat, p_before, ctrl2, tok2, sel2, tr2) in items:
                            branch_meta[(ek, bm_c['slot_id'])] = bm_c
                            r = by_id.get(bm_c['slot_id'])
                            if r is None or 'error' in r:
                                bm_c['failed'] = True
                                bm_c['done'] = True
                                continue
                            after = r['transition']
                            bm_c['steps'] += 1
                            req_sim_steps[bm_c['req_idx']] += 1
                            bm_c['packet'], _ = bm_c['sessions'][seat].finish_step(
                                p_before, ctrl2, tok2, sel2, after, tr2
                            )
                            bm_c['sessions'][1 - seat].result(bm_c['packet'])
                            last_res = (bm_c['packet'].get('info') or {}).get('lastActionResult') or {}
                            if last_res.get('status') == 'cancelled' and last_res.get('seat') == bm_c['root_seat']:
                                cid = last_res.get('id')
                                if cid not in bm_c['seen_cancel_ids']:
                                    bm_c['seen_cancel_ids'].add(cid)
                                    bm_c['learner_cancels'] += 1
                            self._check_branch_terminal_or_horizon(bm_c)

                if not step_by_env:
                    continue

                step_pending = [
                    (ek, senv, items, senv.send_batch_step([{'slotId': bm['slot_id'], 'selection': sel} for bm, sel, _ in items]))
                    for ek, (senv, items) in step_by_env.items()
                ]
                for ek, senv, items, rid in step_pending:
                    resp_list = senv.recv(rid)
                    by_id = {r['slotId']: r for r in resp_list}
                    for bm, sel, pending_info in items:
                        r = by_id[bm['slot_id']]
                        if 'error' in r:
                            bm['failed'] = True
                            bm['done'] = True
                            continue
                        after = r['transition']
                        bm['steps'] += 1
                        req_sim_steps[bm['req_idx']] += 1
                        if pending_info is not None:
                            seat, p_before, ctrl, tok, tr = pending_info
                            bm['packet'], _ = bm['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                            bm['sessions'][1 - seat].result(bm['packet'])
                        else:
                            bm['packet'] = after
                            for s in bm['sessions']:
                                s.result(after)
                        # Track choice-phase cancellations by root_seat (including cancelling the root action itself!)
                        last_res = (bm['packet'].get('info') or {}).get('lastActionResult') or {}
                        if last_res.get('status') == 'cancelled' and last_res.get('seat') == bm['root_seat']:
                            cid = last_res.get('id')
                            if cid not in bm['seen_cancel_ids']:
                                bm['seen_cancel_ids'].add(cid)
                                bm['learner_cancels'] += 1
                                if cid == bm['root_action_id']:
                                    bm['value'] = float(max(-1.0, min(1.0, float(bm['req'].root_value) - cfg.cancel_penalty)))
                                    bm['done'] = True
                                    continue
                        self._check_branch_terminal_or_horizon(bm)

            # 4. Batched GPU leaf value evaluation for all non-terminal, non-failed horizon leaves
            #    (Explicitly passes live `bm['sessions'][seat].history` for exact train/eval feature consistency!)
            need_leaf_eval = []  # (bm, encoded, sign)
            for bm in branch_meta.values():
                if bm['failed'] or bm['value'] is not None:
                    continue
                pkt = bm['packet']
                if pkt is None or pkt.get('decision') is None:
                    bm['failed'] = True
                    continue
                seat = int(pkt['player'])
                sign = 1.0 if seat == bm['root_seat'] else -1.0
                enc = self.encoder.encode(
                    pkt,
                    ChoiceController(pkt, allow_concede=False),
                    bm['sessions'][seat].history,
                )
                need_leaf_eval.append((bm, enc, sign))

            if need_leaf_eval:
                batch = collate([row[1] for row in need_leaf_eval], self.device)
                with torch.no_grad():
                    if self.value_eval_fn is not None:
                        leaf_values = self.value_eval_fn(batch)
                    else:
                        _, leaf_values = self.model(batch)
                    leaf_vals = leaf_values.detach().cpu().tolist()
                for (bm, _, sign), v in zip(need_leaf_eval, leaf_vals):
                    pen = min(0.85, cfg.cancel_penalty * bm['learner_cancels']) if bm['learner_cancels'] > 0 else 0.0
                    bm['value'] = float(max(-1.0, min(1.0, sign * v - pen)))

            # 5. Recursive bottom-up debiased backup (depth 3 -> 2 -> 1 via `deep_q_scale`, then cross-world mean -> root!)
            node_values = {}
            node_tiebreaks = {}
            node_edge_action = {}
            node_edge_sig = {}
            children_by_parent = {}
            for nid, meta in tree_nodes.items():
                node_edge_action[nid] = meta['edge_action']
                node_edge_sig[nid] = meta['edge_sig']
                if meta['parent_node_id'] is not None:
                    children_by_parent.setdefault(meta['parent_node_id'], []).append(nid)
            for bm in branch_meta.values():
                if bm['failed'] or bm['value'] is None:
                    continue
                nid = bm['node_id']
                node_values[nid] = float(bm['value'])
                node_tiebreaks[nid] = float(bm.get('terminal_tiebreak', 0.0) or 0.0)
                node_edge_action[nid] = bm['edge_action']
                node_edge_sig[nid] = bm['edge_sig']
                if bm['parent_node_id'] is not None:
                    children_by_parent.setdefault(bm['parent_node_id'], []).append(nid)

            for d_lvl in range(cfg.search_depth - 1, 0, -1):
                for nid, meta in tree_nodes.items():
                    if meta['depth'] != d_lvl:
                        continue
                    valid_cids = [
                        cid for cid in children_by_parent.get(nid, [])
                        if cid in node_values and node_edge_action.get(cid) is not None
                    ]
                    child_q = {node_edge_action[cid]: node_values[cid] for cid in valid_cids}
                    if len(child_q) >= 2:
                        win_cids = [cid for cid in valid_cids if node_values[cid] >= 1.0 - 1e-6]
                        surv_cids = [cid for cid in valid_cids if node_values[cid] > -1.0 + 1e-6]
                        if win_cids:
                            # Learner controls internal same-turn node: any guaranteed-win child makes node +1.0!
                            node_values[nid] = 1.0
                            node_tiebreaks[nid] = max(node_tiebreaks.get(cid, 0.0) for cid in win_cids)
                        elif not surv_cids:
                            node_values[nid] = -1.0
                            node_tiebreaks[nid] = max(node_tiebreaks.get(cid, 0.0) for cid in valid_cids)
                        else:
                            if len(surv_cids) < len(valid_cids):
                                surv_mask = np.asarray(meta['mask'], dtype=bool).copy()
                                for cid in valid_cids:
                                    if cid not in surv_cids:
                                        surv_mask[node_edge_action[cid]] = False
                                surv_q = {node_edge_action[cid]: node_values[cid] for cid in surv_cids}
                                _, v_node = _gumbel_improved_policy(meta['prior_probs'], surv_mask, surv_q, cfg.deep_q_scale)
                            else:
                                _, v_node = _gumbel_improved_policy(meta['prior_probs'], meta['mask'], child_q, cfg.deep_q_scale)
                            node_values[nid] = float(v_node)
                            node_tiebreaks[nid] = 0.0
                    elif len(child_q) == 1:
                        only_cid = valid_cids[0]
                        node_values[nid] = float(node_values[only_cid])
                        node_tiebreaks[nid] = float(node_tiebreaks.get(only_cid, 0.0))

            for req_idx, req, kind, branch_mode, _adv, entries, top1_idx in active_reqs:
                cands = [c for c, _ in entries]
                failed_count = sum(
                    1 for bm in branch_meta.values()
                    if bm['req_idx'] == req_idx and (bm['failed'] or bm['value'] is None)
                )
                q_buckets = {c: [] for c in cands}
                tb_buckets = {c: [] for c in cands}
                for c_idx in cands:
                    for w_idx in range(cfg.worlds):
                        root_nid = (req_idx, w_idx, c_idx)
                        if root_nid in node_values:
                            q_buckets[c_idx].append(float(node_values[root_nid]))
                            tb_buckets[c_idx].append(float(node_tiebreaks.get(root_nid, 0.0)))

                # Only include candidates that actually have >=1 valid non-failed simulation!
                candidate_q = {
                    c: sum(vs) / len(vs)
                    for c, vs in q_buckets.items()
                    if len(vs) > 0
                }
                candidate_tb = {
                    c: sum(tbs) / len(tbs)
                    for c, tbs in tb_buckets.items()
                    if len(tbs) > 0
                }
                mask = np.asarray(req.encoded.mask, dtype=bool)
                if len(candidate_q) < 2:
                    # Simulation failed to compare >=2 candidates -> fall back to raw policy (searched=False!)
                    results[req_idx] = SearchResult(
                        action_index=int(top1_idx),
                        improved_probs=self._norm_prior(req.prior_probs, mask),
                        search_value=float(req.root_value),
                        chosen_q=float(req.root_value),
                        root_value=float(req.root_value),
                        searched=False,
                        flipped_top1=False,
                        decision_kind=kind,
                        candidate_q=candidate_q,
                        sim_steps=int(req_sim_steps.get(req_idx, 0)),
                        failed_branches=failed_count,
                        ply2_splits=int(req_ply2_splits.get(req_idx, 0)),
                        ko_promotion=(branch_mode == 'ko_promote'),
                        world_agreement=0.0,
                        q_margin=0.0,
                    )
                    continue

                best_cand, improved, expected_v, world_agree, q_margin = _select_root_decision_from_q(
                    req.prior_probs,
                    mask,
                    candidate_q,
                    candidate_tb,
                    int(top1_idx),
                    node_values,
                    req_idx,
                    cfg.worlds,
                    cfg.q_scale,
                    cfg.terminal_progress_tiebreak,
                )

                # Extract best cross-world non-`end` continuation action signature for turn-level plan coherence!
                planned_next_sig = None
                if branch_mode in ('action', 'choice_replay'):
                    sig_vals = {}
                    for w_idx in range(cfg.worlds):
                        root_nid = (req_idx, w_idx, best_cand)
                        for cid in children_by_parent.get(root_nid, []):
                            if cid not in node_values:
                                continue
                            esig = node_edge_sig.get(cid)
                            if not esig or esig == '{"type":"end"}':
                                continue
                            sig_vals.setdefault(esig, []).append(float(node_values[cid]))
                    if sig_vals:
                        planned_next_sig = max(
                            sorted(sig_vals),
                            key=lambda s_k: (round(sum(sig_vals[s_k]) / len(sig_vals[s_k]), 5), len(sig_vals[s_k])),
                        )

                results[req_idx] = SearchResult(
                    action_index=int(best_cand),
                    improved_probs=improved,
                    search_value=float(expected_v),
                    chosen_q=float(candidate_q[best_cand]),
                    root_value=float(req.root_value),
                    searched=True,
                    flipped_top1=(int(best_cand) != int(top1_idx)),
                    decision_kind=kind,
                    candidate_q=candidate_q,
                    sim_steps=int(req_sim_steps.get(req_idx, 0)),
                    failed_branches=failed_count,
                    ply2_splits=int(req_ply2_splits.get(req_idx, 0)),
                    ko_promotion=(branch_mode == 'ko_promote'),
                    planned_next_action_sig=planned_next_sig,
                    world_agreement=float(world_agree),
                    q_margin=float(q_margin),
                )
        finally:
            rel_pending = [(senv, senv.send_release_slots(sids)) for senv, sids in env_slots.values()]
            for senv, rid in rel_pending:
                try:
                    senv.recv(rid)
                except Exception:
                    pass

        return results

    def _check_branch_terminal_or_horizon(self, bm):
        pkt = bm['packet']
        if pkt is None:
            bm['done'] = True
            return
        if pkt.get('terminated'):
            base_r = float(pkt['rewards'][bm['root_seat']])
            # Primary terminal value stays strictly exact (+1.0 win / -1.0 loss / 0.0 tie)!
            # Secondary progress score is stored separately for equal-outcome tie-breaking only.
            bm['value'] = float(base_r)
            bm['terminal_tiebreak'] = _terminal_progress_score(pkt, bm['root_seat'], base_r)
            bm['done'] = True
            return
        if pkt.get('truncated') or pkt.get('decision') is None:
            bm['value'] = 0.0
            bm['done'] = True
            return
        state = pkt['observation']['state']
        cur_turn = int(state['turn'])
        cur_actor = int(pkt['player'])
        kind = pkt['decision']['kind']
        cfg = self.config
        # Allow up to +6 grace micro-steps to finish an open choice transaction cleanly back to an `action` node
        if bm['steps'] >= cfg.max_sim_steps and (kind == 'action' or bm['steps'] >= cfg.max_sim_steps + 6):
            bm['done'] = True
            return
        if kind == 'action':
            if cfg.turn_horizon <= 1:
                if cur_turn > bm['root_turn'] or cur_actor != bm['root_seat']:
                    bm['done'] = True
            else:
                # Reached start of learner's next turn after opponent's full reply turn!
                if cur_turn >= bm['root_turn'] + cfg.turn_horizon and cur_actor == bm['root_seat']:
                    bm['done'] = True
                elif cur_turn > bm['root_turn'] + cfg.turn_horizon:
                    bm['done'] = True

    @staticmethod
    def _norm_prior(prior_probs, mask):
        legal = np.asarray(mask, dtype=bool)
        p = np.asarray(prior_probs[:len(legal)], dtype=np.float32).copy()
        p[~legal] = 0.0
        s = float(p.sum())
        if s > 0.0:
            p /= s
        elif legal.any():
            p[legal] = 1.0 / float(legal.sum())
        return p
