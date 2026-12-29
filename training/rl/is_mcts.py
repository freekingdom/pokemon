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
from collections import Counter
from dataclasses import dataclass, field
import copy
import itertools
import json
import math
import pathlib
import re
import subprocess
import time
import numpy as np
import torch

from .cancel_guard import GuardedSession
from .choices import ChoiceController
from .network import collate


def _is_v9_encoder(encoder) -> bool:
    return int(getattr(encoder, 'encoder_version', 8) or 8) >= 9


def _collate_for_encoder(encoder, encoded_list, device):
    if _is_v9_encoder(encoder):
        from training.v2.encoding_v9 import collate_v9
        return collate_v9(encoded_list, device)
    return collate(encoded_list, device)


class _MemoryBoundEncoder:
    """Thin proxy binding an isolated per-branch `PublicMemoryTracker` to `EncoderV9`
    so frozen `training/rl/session.py` stays 100% untouched."""

    def __init__(self, encoder, memory):
        self._encoder = encoder
        self.memory = memory

    def encode(self, packet, controller=None, history=None, *, memory=None):
        return self._encoder.encode(
            packet, controller, history,
            memory=(self.memory if memory is None else memory),
        )

    def __getattr__(self, name):
        return getattr(self._encoder, name)

    def __deepcopy__(self, memo):
        if self.memory is not None and hasattr(self.memory, 'snapshot'):
            new_mem = self.memory.snapshot()
        else:
            new_mem = copy.deepcopy(self.memory, memo)
        return _MemoryBoundEncoder(self._encoder, new_mem)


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
    sig = {'label': opt.get('label')}
    val = opt.get('value')
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        sig['value'] = val
    return sig


def option_dedup_key(opt):
    """Equivalence key so identical deck copies (e.g. 2x miraidon) are not searched twice."""
    if opt.get('mon'):
        return f"mon:{opt['mon']['id']}"
    card = opt.get('card')
    if card and not card.get('hidden'):
        return f"card:{card.get('key')}"
    val = opt.get('value')
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"val:{val}"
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


def match_planned_choice_token(packet, controller, encoded, planned_sigs):
    """Match the next planned semantic option signature from a searched multi-pick choice
    to a currently legal unselected `option` token. Returns `(token_idx, remaining_sigs)`
    or `(None, None)` if no legal match exists."""
    if not planned_sigs or controller is None:
        return None, None
    decision = (packet or {}).get('decision') or {}
    if decision.get('kind') != 'choice':
        return None, None
    options = (decision.get('choice') or {}).get('options') or []
    tokens, ctrl_mask = controller.menu()
    already_set = set(controller.selected)
    target = planned_sigs[0] or {}
    if target.get('kind') == 'finish':
        for tok_i, tok in enumerate(tokens):
            if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
                continue
            if tok.kind == 'finish':
                return tok_i, list(planned_sigs[1:])
        return None, None
    legal_opts = []
    for tok_i, tok in enumerate(tokens):
        if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
            continue
        if tok.kind != 'option' or tok.index in already_set or tok.index >= len(options):
            continue
        legal_opts.append((tok_i, options[tok.index]))
    if not legal_opts:
        return None, None

    matched_tok = None
    if target.get('cardId'):
        for tok_i, opt in legal_opts:
            card = opt.get('card') or {}
            if not card.get('hidden') and card.get('id') == target['cardId']:
                matched_tok = tok_i
                break
    if matched_tok is None and target.get('monId'):
        for tok_i, opt in legal_opts:
            if (opt.get('mon') or {}).get('id') == target['monId']:
                matched_tok = tok_i
                break
    if matched_tok is None and target.get('cardKey'):
        for tok_i, opt in legal_opts:
            card = opt.get('card') or {}
            if not card.get('hidden') and card.get('key') == target['cardKey']:
                matched_tok = tok_i
                break
    if matched_tok is None and target.get('label') is not None:
        for tok_i, opt in legal_opts:
            if opt.get('label') == target['label']:
                matched_tok = tok_i
                break
    if matched_tok is None:
        return None, None
    rem = list(planned_sigs[1:])
    return int(matched_tok), (rem if rem else None)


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

    def send_clone_and_opp_board_many(self, items):
        return self._send('clone_and_opp_board_many', items=items)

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
    deck_search_choice_top_k: int = 3
    deck_search_skip_prior_threshold: float = 0.85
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
    cvar_alpha: float = 0.20
    endgame_cvar_alpha: float = 0.35
    empty_search_penalty: float = 0.12
    known_top_shuffle_penalty: float = 0.10
    supporter_skip_prior_threshold: float = 0.92
    ko_promotion_skip_prior_threshold: float = 0.995
    hand_discard_skip_prior_threshold: float = 0.98
    near_loss_threshold: float = -0.92
    forced_prior_mix: float = 0.35
    step_time_budget_ms: float = 0.0
    endgame_time_budget_ms: float = 0.0
    time_safety_margin_ms: float = 120.0

    def __post_init__(self):
        if self.choice_scope not in ('all', 'board', 'board_hand', 'board_hand_deck', 'none'):
            raise ValueError(f'Unknown choice_scope: {self.choice_scope!r}')
        if self.choice_scope == 'none':
            self.search_choices = False
        elif not self.search_choices:
            self.choice_scope = 'none'
        self.deck_search_choice_top_k = max(2, int(self.deck_search_choice_top_k))
        self.deck_search_skip_prior_threshold = max(0.0, min(1.0, float(self.deck_search_skip_prior_threshold)))
        self.search_depth = max(1, min(3, int(self.search_depth)))
        self.ply2_top_k = max(1, int(self.ply2_top_k))
        self.max_deep_splits_per_world = max(1, int(self.max_deep_splits_per_world))
        self.cvar_alpha = max(0.0, min(0.5, float(self.cvar_alpha)))
        self.endgame_cvar_alpha = max(0.0, min(0.5, float(self.endgame_cvar_alpha)))
        self.empty_search_penalty = max(0.0, float(self.empty_search_penalty))
        self.known_top_shuffle_penalty = max(0.0, float(self.known_top_shuffle_penalty))
        self.forced_prior_mix = max(0.05, min(1.0, float(self.forced_prior_mix)))
        self.step_time_budget_ms = max(0.0, float(self.step_time_budget_ms))
        self.endgame_time_budget_ms = max(0.0, float(self.endgame_time_budget_ms))
        self.time_safety_margin_ms = max(0.0, float(self.time_safety_margin_ms))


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
    public_memory: object = None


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
    planned_choice_option_sigs: list = None
    world_agreement: float = 1.0
    q_margin: float = 0.0
    tiebreak_flip: bool = False
    timed_out: bool = False
    elapsed_ms: float = 0.0
    aborted_splits: int = 0


def deterministic_argmax_probs(probs, mask, *, tol=1e-5):
    """Deterministic tie-breaking argmax so batched BLAS rounding (envs=1 vs envs=N)
    never flips identical options (e.g., face-down hidden prize cards)."""
    legal = np.asarray(mask, dtype=bool)
    p = np.where(legal, np.asarray(probs[:len(legal)], dtype=np.float64), -1.0)
    max_p = float(p.max())
    tied = np.flatnonzero(legal & (p >= max_p - tol))
    return int(tied[0]) if len(tied) > 0 else int(np.argmax(p))


def _cand_tool_attack_flags(cand):
    """Generic engine-fact detector for tool cards that grant a tool attack (`index == 99`).

    Returns `(grants_tool_attack, has_usable_tool_attack)` with zero hardcoded card names.
    """
    rf = (cand.get('features') or {}).get('ruleFacts')
    if not isinstance(rf, dict) or rf.get('kind') != 'tool':
        return False, False
    grants = False
    usable = False
    for opt in rf.get('options') or []:
        after = opt.get('after') if isinstance(opt, dict) else None
        for atk in (after.get('attacks') or []) if isinstance(after, dict) else []:
            if atk.get('index') == 99:
                grants = True
                if atk.get('usable'):
                    usable = True
    return grants, usable


def _is_deck_shuffle_play(card_def):
    """Generic catalog detector for `play` cards (items/supporters) that shuffle the deck."""
    if not isinstance(card_def, dict):
        return False
    if card_def.get('kind') not in ('item', 'supporter'):
        return False
    text = str(card_def.get('text') or '')
    return any(tok in text for tok in ('重洗牌库', '洗切牌库', '洗牌', '牌库洗切'))


def _is_discard_deck_search_play(card_def):
    """Generic catalog detector for discard-cost deck-search items (e.g. Ultra Ball / Vessel / Secret Box)."""
    if not isinstance(card_def, dict) or card_def.get('kind') != 'item':
        return False
    text = str(card_def.get('text') or '')
    return ('放于弃牌区后才可使用' in text) and _is_deck_shuffle_play(card_def)


def _is_restricted_deck_search_ability(card_def):
    """Generic catalog detector for subset-restricted deck-searching abilities (e.g. Metal Signal / Tandem Unit)."""
    if not isinstance(card_def, dict):
        return False
    ab = card_def.get('ability')
    if not isinstance(ab, dict):
        return False
    text = str(ab.get('text') or '')
    return (
        '牌库' in text
        and any(tok in text for tok in ('重洗', '洗切', '洗牌'))
        and ('任意1张' not in text)
    )


def _is_topdeck_draw_ability(card_def):
    """Generic catalog detector for non-shuffling abilities that draw or peek from top of deck
    (e.g. Coin Bonus, Recon Directive, Flip the Script, Restart, Trade, Teal Dance)."""
    if not isinstance(card_def, dict):
        return False
    ab = card_def.get('ability')
    if not isinstance(ab, dict):
        return False
    text = str(ab.get('text') or '')
    return (
        '牌库' in text
        and ('抽' in text or '查看自己牌库上方' in text)
        and not any(tok in text for tok in ('重洗', '洗切', '洗牌'))
    )


def _has_live_hand_size_draw_candidate(after_pkt, after_own, cards_catalog):
    """Engine-verified check: after playing an empty item, does the rules engine ACTUALLY offer
    a legal draw-up-to-N ability (e.g. Mew ex Restart '直到自己的手牌变为') in `after_pkt`?
    Automatically enforces unused-this-turn, not ability-locked, non-empty deck, AND hand < N!"""
    if not isinstance(after_pkt, dict) or not cards_catalog:
        return False
    dec = after_pkt.get('decision') or {}
    if dec.get('kind') != 'action':
        return False
    for cand in (dec.get('candidates') or []):
        if (cand.get('action') or {}).get('type') != 'ability':
            continue
        cdef = _cand_card_def(cand, after_own, cards_catalog)
        ab = cdef.get('ability') if isinstance(cdef, dict) else None
        if isinstance(ab, dict) and '直到自己的手牌变为' in str(ab.get('text') or ''):
            return True
    return False


def _is_deck_search_candidate(cand, own, state, cards_catalog):
    """Generic detector for any root candidate whose primary effect shuffles/searches own deck."""
    atype = (cand.get('action') or {}).get('type')
    if atype == 'ability':
        return _is_restricted_deck_search_ability(_cand_card_def(cand, own, cards_catalog))
    if atype == 'play':
        return _is_deck_shuffle_play(_cand_card_def(cand, own, cards_catalog))
    if atype == 'stadium' and isinstance(state, dict) and cards_catalog:
        st_obj = state.get('stadium')
        st_key = (st_obj.get('card') or {}).get('key') if isinstance(st_obj, dict) else None
        st_text = str((cards_catalog.get(st_key) or {}).get('text') or '') if st_key else ''
        return ('牌库' in st_text) and any(tok in st_text for tok in ('重洗', '洗切', '洗牌'))
    return False


def _own_visible_zone_keys(player_obj):
    """Count card keys currently in own hand + in-play Pokemon (stack/energies/tool) for tracking
    whether pre-action `knownDeckTop` cards were actually acquired vs shuffled away."""
    counts = Counter()
    if not isinstance(player_obj, dict):
        return counts
    for c in (player_obj.get('hand') or []):
        if isinstance(c, dict) and c.get('key'):
            counts[c['key']] += 1
    for m in [player_obj.get('active'), *(player_obj.get('bench') or [])]:
        if not isinstance(m, dict):
            continue
        for c in (m.get('stack') or []):
            if isinstance(c, dict) and c.get('key'):
                counts[c['key']] += 1
        for e in (m.get('energies') or []):
            if isinstance(e, dict) and e.get('key'):
                counts[e['key']] += 1
        t = m.get('tool')
        if isinstance(t, dict) and t.get('key'):
            counts[t['key']] += 1
    return counts


def _cand_card_def(cand, own, cards_catalog):
    """Resolve a candidate action's catalog definition from `features.cardKey` or board/hand `action.id`."""
    if not cards_catalog:
        return {}
    key = (cand.get('features') or {}).get('cardKey')
    if not key and isinstance(own, dict):
        aid = (cand.get('action') or {}).get('id')
        if aid:
            for c in (own.get('hand') or []):
                if isinstance(c, dict) and c.get('id') == aid:
                    key = c.get('key')
                    break
            if not key:
                for m in [own.get('active'), *(own.get('bench') or [])]:
                    if isinstance(m, dict) and m.get('id') == aid:
                        st = m.get('stack') or []
                        if st and isinstance(st[-1], dict):
                            key = st[-1].get('key')
                        break
    return (cards_catalog.get(key) or {}) if key else {}


def _select_root_candidates(packet, encoded, prior_probs, cfg: SearchConfig, *, planned_action_sig=None, catalog=None, return_meta=False):
    """Select top-K legal non-concede root candidates, keeping BOTH best attack, legal tool
    attack (`index == 99`), best end, strategic retreat, and any persisted multi-step plan."""
    decision = packet.get('decision') or {}
    cands = decision.get('candidates') or []
    legal_indices = [
        i for i, m in enumerate(encoded.mask)
        if bool(m) and i < len(cands) and cands[i]['action'].get('type') != 'concede'
    ]
    if not legal_indices:
        legal_indices = [i for i, m in enumerate(encoded.mask) if bool(m)]
    if len(legal_indices) <= 1:
        return (legal_indices, {'tactical_force': False, 'plan_only_force': False}) if return_meta else legal_indices

    # Deterministic tie-break: preserve fine prior differences (<5e-6) and never let
    # index-0 `end` steal top-K slots from real playable actions on underflowed priors.
    ranked = sorted(
        legal_indices,
        key=lambda i: (-round(float(prior_probs[i]), 9), 1 if cands[i]['action'].get('type') == 'end' else 0, i),
    )
    cards_catalog = (catalog or {}).get('cards') if isinstance(catalog, dict) else None

    obs = packet.get('observation') or {}
    state = obs.get('state') or {}
    seat = packet.get('player')
    players = state.get('players') or []
    own = players[seat] if (isinstance(seat, int) and 0 <= seat < len(players)) else {}
    opp = players[1 - seat] if (isinstance(seat, int) and len(players) >= 2 and 0 <= (1 - seat) < len(players)) else {}
    active_mon = own.get('active') if isinstance(own, dict) else None
    own_prizes = len(own.get('prizes') or []) if isinstance(own, dict) and isinstance(own.get('prizes'), list) else 6
    opp_prizes = len(opp.get('prizes') or []) if isinstance(opp, dict) and isinstance(opp.get('prizes'), list) else 6
    has_known_deck_top = bool((obs.get('knownDeckTop') or {}).get('cards'))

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
    retreat_idx = next((i for i in ranked if cands[i]['action'].get('type') == 'retreat'), None)

    top0 = cands[ranked[0]]
    top0_type = top0['action'].get('type')
    top0_def = _cand_card_def(top0, own, cards_catalog)
    top0_prior = float(prior_probs[ranked[0]])

    tactical_force = False
    plan_force = False
    extra_must_include = []

    if cfg.always_include_attack_and_end and tool_atk_idx is not None and tool_atk_idx != ranked[0]:
        tactical_force = True
    if (planned_idx is not None
            and planned_idx != ranked[0]
            and not (top0_type in ('play', 'ability', 'attack') and top0_prior >= 0.99)):
        plan_force = True

    # Generic TM tool guard (0 card rules):
    # 1) If top-1 attaches a tool that grants an index==99 attack, but CANNOT use it this turn -> force search!
    # 2) If top-1 is `end` while holding a tool that WOULD grant a usable index==99 attack -> force search & include it!
    if top0_type == 'play':
        grants_tm, usable_tm = _cand_tool_attack_flags(top0)
        if grants_tm and not usable_tm and top0_prior < 0.995:
            tactical_force = True
    elif top0_type == 'end':
        usable_tm_idx = next(
            (i for i in ranked[1:] if cands[i]['action'].get('type') == 'play' and _cand_tool_attack_flags(cands[i])[1]),
            None,
        )
        if usable_tm_idx is not None and top0_prior < 0.995:
            tactical_force = True
            extra_must_include.append(usable_tm_idx)

    # Generic knownDeckTop shuffle protection (0 card rules):
    # Don't let high-prior deck-shuffling abilities, stadiums, or items/supporters (e.g. Poke Pad,
    # Nest Ball, Ultra Ball, Metal Signal) skip search and silently wash away Ciphermaniac topdeck!
    if has_known_deck_top and (
        top0_type in ('ability', 'stadium')
        or (top0_type == 'play' and _is_deck_shuffle_play(top0_def))
    ):
        tactical_force = True
        # Explicitly include the best topdeck-drawing/peeking ability (e.g. Coin Bonus / Recon Directive)
        # so unrelated board abilities like Munkidori Adrena-Brain never steal this slot!
        draw_ab = next(
            (
                i for i in ranked[1:]
                if cands[i]['action'].get('type') == 'ability'
                and _is_topdeck_draw_ability(_cand_card_def(cands[i], own, cards_catalog))
            ),
            None,
        )
        if draw_ab is not None:
            extra_must_include.append(draw_ab)

    # Generic last-bench-slot conflict guard: stadium filling bench when a Basic Pokemon is playable from hand!
    if top0_type == 'stadium' and isinstance(own, dict) and cards_catalog:
        bench_len = len(own.get('bench') or [])
        if bench_len >= 4:
            basic_play_idx = next(
                (
                    i for i in ranked[1:]
                    if cands[i]['action'].get('type') == 'play'
                    and (cards_catalog.get((cands[i].get('features') or {}).get('cardKey')) or {}).get('kind') == 'pokemon'
                    and int((cards_catalog.get((cands[i].get('features') or {}).get('cardKey')) or {}).get('stage', 1) or 0) == 0
                ),
                None,
            )
            if basic_play_idx is not None and top0_prior < 0.998:
                tactical_force = True
                extra_must_include.append(basic_play_idx)

    # Generic damaged-active / endgame retreat check (0 card rules!)
    include_retreat = bool(cfg.always_include_retreat)
    if retreat_idx is not None and isinstance(active_mon, dict):
        dmg = int(active_mon.get('damage', 0) or 0)
        stack = active_mon.get('stack') or []
        act_key = (stack[-1] or {}).get('key') if stack and isinstance(stack[-1], dict) else None
        act_def = (cards_catalog.get(act_key) or {}) if (cards_catalog and act_key) else {}
        max_hp = int(active_mon.get('maxHP', 0) or active_mon.get('maxHp', 0) or act_def.get('hp', 0) or 0)
        act_is_ex = bool(act_def.get('ex'))
        critical_retreat = (
            (dmg > 0 and (opp_prizes <= 3 or (max_hp > 0 and dmg * 2 >= max_hp) or (act_is_ex and dmg >= 100)))
            or (opp_prizes <= 2 and act_is_ex)
            or (top0_type == 'end' and (dmg > 0 or act_is_ex))
        )
        if cfg.always_include_retreat and dmg > 0:
            tactical_force = True
        elif critical_retreat and retreat_idx != ranked[0] and top0_prior < 0.9995:
            tactical_force = True
            include_retreat = True

    eff_skip = cfg.skip_prior_threshold
    cur_turn = int(state.get('turn', 0) or 0)
    own_deck_count = len(own['deck']) if (isinstance(own, dict) and isinstance(own.get('deck'), list)) else 60
    empty_search_guard = False
    if top0_type == 'play' and top0_def.get('kind') == 'supporter':
        eff_skip = max(eff_skip, cfg.supporter_skip_prior_threshold)
    elif top0_type == 'play' and _is_discard_deck_search_play(top0_def):
        # Discard-cost deck search items (Ultra Ball / Vessel / Secret Box): raise skip threshold,
        # and in mid/late game (turn >= 4 or deck <= 20) unconditionally enter search so even 99%
        # empty Ultra Ball is caught while genuine energy-dump discards are still evaluated cleanly!
        eff_skip = max(eff_skip, cfg.hand_discard_skip_prior_threshold)
        if cur_turn >= 4 or own_deck_count <= 20:
            tactical_force = True
            empty_search_guard = True
    elif top0_type == 'play' and top0_def.get('kind') == 'item' and _is_deck_shuffle_play(top0_def):
        # Late-game / thin-deck non-discard deck-search items (Poke Pad / Nest Ball / Buddy-Buddy Poffin):
        # unconditionally enter search so 99% empty searches are caught cleanly without slowing early turns!
        if cur_turn >= 8 or own_deck_count <= 20:
            tactical_force = True
            empty_search_guard = True
    elif top0_type == 'ability' and _is_restricted_deck_search_ability(top0_def) and cur_turn >= 3:
        # Mid/late-game restricted deck-search abilities (e.g. Metal Signal / Tandem Unit):
        # unconditionally enter search so even 99.96%-prior empty searches are caught and suppressed!
        tactical_force = True
        empty_search_guard = True
    elif top0_type == 'stadium' and cur_turn >= 3 and cards_catalog:
        st_obj = state.get('stadium')
        st_key = (st_obj.get('card') or {}).get('key') if isinstance(st_obj, dict) else None
        st_text = str((cards_catalog.get(st_key) or {}).get('text') or '') if st_key else ''
        if '牌库' in st_text and any(tok in st_text for tok in ('重洗', '洗切', '洗牌')):
            tactical_force = True
            empty_search_guard = True

    # Stage 10.1 (2B-1): Endgame broad Pokemon-tutor & ETB-support / finisher-in-hand guarantee (0 card rules!).
    # In the closing prize window (`own_prizes <= 2`):
    # 1) Ensure a broad Pokemon deck-search item (e.g. Ultra Ball / Nest Ball / Master Ball / Poke Pad)
    #    is not crowded out of `top_k=3` by low-impact items/stadiums.
    # 2) Ensure a playable Basic Pokemon in hand with an ETB damage/weakness ability (e.g. Hawlucha /
    #    Lillie's Clefairy ex) or <=1-energy high-damage attack (e.g. Bloodmoon Ursaluna ex) is not
    #    skipped when raw PPO gives 98%+ to direct `attack` or `end`!
    if own_prizes <= 2 and cards_catalog:
        def _is_broad_pokemon_tutor(cdef):
            if not isinstance(cdef, dict) or cdef.get('kind') != 'item':
                return False
            txt = str(cdef.get('text') or '')
            if '牌库' not in txt or '宝可梦' not in txt:
                return False
            return _is_discard_deck_search_play(cdef) or ('HP' not in txt and '道具' not in txt)

        def _is_endgame_impact_basic(cdef):
            if not isinstance(cdef, dict) or cdef.get('kind') != 'pokemon' or int(cdef.get('stage', 1) or 0) != 0:
                return False
            ab = cdef.get('ability') if isinstance(cdef.get('ability'), dict) else {}
            ab_txt = str(ab.get('text') or '')
            if (any(tok in ab_txt for tok in ('放于备战区时', '放置到备战区时', '出场时'))
                    and ('伤害指示物' in ab_txt or '伤害' in ab_txt)):
                return True
            if '弱点' in ab_txt and '伤害' in ab_txt:
                return True
            reduces_c = ('减少' in ab_txt and '奖赏卡' in ab_txt and ('无' in ab_txt or '能量' in ab_txt))
            opp_taken = max(0, 6 - opp_prizes)
            for atk in (cdef.get('attacks') or []):
                if not isinstance(atk, dict):
                    continue
                cost = str(atk.get('cost') or '')
                dmg = int(atk.get('damage') or 0)
                c_cnt = cost.count('C')
                eff_cost = (len(cost) - c_cnt) + max(0, c_cnt - (opp_taken if reduces_c else 0))
                if eff_cost <= 1 and dmg >= 100:
                    return True
            return False

        top_k_preview = ranked[: max(1, min(cfg.top_k, len(ranked)))]
        if not any(
            cands[i]['action'].get('type') == 'play'
            and _is_broad_pokemon_tutor(_cand_card_def(cands[i], own, cards_catalog))
            for i in top_k_preview
        ):
            broad_tutor_idx = next(
                (
                    i for i in ranked[1:]
                    if cands[i]['action'].get('type') == 'play'
                    and _is_broad_pokemon_tutor(_cand_card_def(cands[i], own, cards_catalog))
                ),
                None,
            )
            if broad_tutor_idx is not None:
                extra_must_include.append(broad_tutor_idx)
                if top0_prior < 0.999:
                    tactical_force = True

        impact_basic_idx = next(
            (
                i for i in ranked[1:]
                if cands[i]['action'].get('type') == 'play'
                and _is_endgame_impact_basic(_cand_card_def(cands[i], own, cards_catalog))
            ),
            None,
        )
        if impact_basic_idx is not None:
            extra_must_include.append(impact_basic_idx)
            if top0_prior < 0.999:
                tactical_force = True

    force_search = tactical_force or plan_force
    meta = {'tactical_force': tactical_force, 'plan_only_force': (plan_force and not tactical_force)}
    if top0_prior >= eff_skip and not force_search:
        return ([ranked[0]], meta) if return_meta else [ranked[0]]

    # When empty-search guard triggered OR the top-K window is filled exclusively with deck-search
    # candidates, ensure at least one active non-`end`, non-deck-search move (preferring draw abilities
    # like Coin Bonus / Recon Directive, else any active non-search move) enters candidates so empty
    # searches are never pitted solely against `end`!
    top_k_window = ranked[: max(1, min(cfg.top_k, len(ranked)))]
    if cards_catalog and (
        empty_search_guard
        or all(_is_deck_search_candidate(cands[i], own, state, cards_catalog) for i in top_k_window)
    ):
        alt_active = next(
            (
                i for i in ranked[1:]
                if cands[i]['action'].get('type') == 'ability'
                and _is_topdeck_draw_ability(_cand_card_def(cands[i], own, cards_catalog))
            ),
            None,
        )
        if alt_active is None:
            alt_active = next(
                (
                    i for i in ranked[1:]
                    if cands[i]['action'].get('type') != 'end'
                    and not _is_deck_search_candidate(cands[i], own, state, cards_catalog)
                ),
                None,
            )
        if alt_active is not None:
            extra_must_include.append(alt_active)

    chosen = list(top_k_window)
    if len(ranked) > len(chosen):
        must_types = []
        if cfg.always_include_attack_and_end:
            must_types.extend(('attack', 'end'))
        if include_retreat:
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
        for ex_i in extra_must_include:
            if ex_i not in chosen:
                chosen.append(ex_i)
    return (chosen, meta) if return_meta else chosen


def _is_pure_numeric_choice(packet) -> bool:
    dec = (packet or {}).get('decision') or {}
    if dec.get('kind') != 'choice':
        return False
    choice = dec.get('choice') or {}
    if choice.get('view'):
        return False
    options = choice.get('options') or []
    return bool(options) and all(
        isinstance(o.get('value'), (int, float))
        and not isinstance(o.get('value'), bool)
        and not isinstance(o.get('mon'), dict)
        and not isinstance(o.get('card'), dict)
        for o in options
    )


def _is_damage_counter_target_choice(packet) -> bool:
    """Generic detector for damage-counter target-selection bench menus (0 card names!)."""
    dec = (packet or {}).get('decision') or {}
    if dec.get('kind') != 'choice':
        return False
    choice = dec.get('choice') or {}
    if choice.get('view'):
        return False
    options = choice.get('options') or []
    if not options or not all(isinstance(o.get('mon'), dict) and o['mon'].get('id') for o in options):
        return False
    title = str(choice.get('title') or '')
    if '伤害指示物' in title:
        return True
    return any('伤害指示物' in str(o.get('hint') or '') or '已分配' in str(o.get('hint') or '') for o in options)


def _damage_counter_bench_caps(packet, tx_root=None, catalog=None):
    """Compute exact remaining damage-counter capacities on opponent bench Pokemon (0 card names!).

    Combines live `fieldFacts.monsters[id].maxHP`, `mon.damage`, generic effect protections
    (`sphere`, `veil`, `mist`, or option hint `'保护生效'`), and deferred counter assignments from
    BOTH option hints (`已分配X个`, available even without `tx_root`) AND `tx_root.prefixSelections`.
    Returns `(rem_caps: dict[mon_id, int], pending_mon_id: str|None, opp_bench: list[dict])`.
    """
    obs = (packet or {}).get('observation') or {}
    state = obs.get('state') or {}
    seat = (packet or {}).get('player')
    players = state.get('players') or []
    if not isinstance(seat, int) or not (0 <= seat < len(players)) or len(players) < 2:
        return {}, None, []
    own = players[seat] or {}
    opp = players[1 - seat] or {}
    opp_bench = [m for m in (opp.get('bench') or []) if isinstance(m, dict) and m.get('id')]
    if not opp_bench:
        return {}, None, []

    assigned = {}
    pending_mon_id = None
    if tx_root:
        for pref in (tx_root.get('prefixSelections') or []):
            if not isinstance(pref, dict):
                continue
            op = pref.get('operation', 'select')
            if op == 'back':
                if pending_mon_id is not None:
                    pending_mon_id = None
                else:
                    assigned.clear()
                continue
            if op != 'select':
                continue
            sigs = pref.get('optionSigs') or []
            if not sigs:
                continue
            sig0 = sigs[0] or {}
            if sig0.get('monId'):
                pending_mon_id = sig0['monId']
            elif pending_mon_id is not None:
                cnt = sig0.get('value')
                if cnt is None and isinstance(sig0.get('label'), str):
                    m_dig = re.search(r'\d+', sig0['label'])
                    cnt = int(m_dig.group(0)) if m_dig else None
                if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and int(cnt) > 0:
                    assigned[pending_mon_id] = assigned.get(pending_mon_id, 0) + int(cnt)
                pending_mon_id = None

    # Also read authoritative deferred counts & protection flags directly from target menu hints
    hint_protected = set()
    choice = ((packet or {}).get('decision') or {}).get('choice') or {}
    for o in (choice.get('options') or []):
        mon = o.get('mon')
        if not isinstance(mon, dict) or not mon.get('id'):
            continue
        mid = mon['id']
        hint = str(o.get('hint') or '')
        if '保护生效' in hint:
            hint_protected.add(mid)
        m_asg = re.search(r'已分配(\d+)个', hint)
        if m_asg:
            assigned[mid] = max(int(assigned.get(mid, 0)), int(m_asg.group(1)))

    cards_map = (catalog or {}).get('cards') if isinstance(catalog, dict) else {}
    ff_mons = (obs.get('fieldFacts') or {}).get('monsters') or {}

    def _ab_effect(mon):
        if not isinstance(mon, dict):
            return None
        st = mon.get('stack') or []
        ck = (st[-1] or {}).get('key') if st and isinstance(st[-1], dict) else None
        ab = (cards_map.get(ck) or {}).get('ability') if ck else None
        return ab.get('effect') if isinstance(ab, dict) else None

    own_act_ab = _ab_effect(own.get('active'))
    opp_has_sphere = any(
        _ab_effect(m) == 'sphere' and not (m is opp.get('active') and own_act_ab == 'midnightFlutter')
        for m in [opp.get('active'), *opp_bench]
        if isinstance(m, dict)
    )

    def _is_effect_protected(mon):
        if mon['id'] in hint_protected:
            return True
        if opp_has_sphere:
            return True
        if _ab_effect(mon) == 'veil':
            return True
        return any(
            isinstance(e, dict) and (e.get('key') == 'mist' or (cards_map.get(e.get('key')) or {}).get('effect') == 'mist')
            for e in (mon.get('energies') or [])
        )

    rem_caps = {}
    for mon in opp_bench:
        mid = mon['id']
        if _is_effect_protected(mon):
            rem_caps[mid] = 0
            continue
        max_hp = int((ff_mons.get(mid) or {}).get('maxHP') or 0)
        if max_hp <= 0:
            st = mon.get('stack') or []
            ck = (st[-1] or {}).get('key') if st and isinstance(st[-1], dict) else None
            max_hp = int((cards_map.get(ck) or {}).get('hp') or 0) if ck else 0
        rem_hp = max(0, max_hp - int(mon.get('damage') or 0))
        rem_caps[mid] = max(0, ((rem_hp + 9) // 10) - int(assigned.get(mid, 0)))
    return rem_caps, pending_mon_id, opp_bench


def _damage_counter_target_penalties(packet, tx_root, entries, catalog=None, *, penalty: float = 0.24) -> dict[int, float]:
    """Generic saturated/protected target penalty for damage-counter target menus (0 card names!).

    When at least one bench Pokemon still has positive remaining counter capacity (`rem_cap > 0`),
    flag already-lethal-assigned or effect-protected bench targets (`rem_cap == 0`) so search never
    re-selects a dead target (e.g. Budew already assigned 3/3 counters) while another bench target
    can still take counters. Necessary overkill (all bench targets `rem_cap == 0`) gets `{}`.
    """
    if not entries or not _is_damage_counter_target_choice(packet):
        return {}
    rem_caps, _, _ = _damage_counter_bench_caps(packet, tx_root=tx_root, catalog=catalog)
    if not rem_caps:
        return {}
    # Only consider bench mons present in this choice's entries
    entry_mids = []
    for tok_i, sem in entries:
        sigs = (sem or {}).get('optionSigs') or []
        mid = (sigs[-1] or {}).get('monId') if sigs else None
        if mid and mid in rem_caps:
            entry_mids.append((int(tok_i), mid))
    if not entry_mids or not any(rem_caps[mid] > 0 for _, mid in entry_mids):
        return {}
    return {tok_i: float(penalty) for tok_i, mid in entry_mids if rem_caps[mid] <= 0}


def _numeric_overkill_penalties(packet, tx_root, entries, catalog=None, *, penalty_per_wasted: float = 0.08) -> dict[int, float]:
    """Generic avoidable-overkill penalty for numeric damage-counter allocation menus (0 card names!).

    Computes exact remaining counter capacity on the currently targeted opponent bench Pokemon
    and on all OTHER unprotected opponent bench Pokemon using live `fieldFacts.monsters[id].maxHP`
    and `tx_root.prefixSelections` (mirroring `engine.js` `phantomCounters` deferred damage).
    - Necessary overkill (when no other unprotected bench Pokemon can absorb the excess) gets 0 penalty.
    - Avoidable overkill (counters wasted on a dead target while other unprotected bench Pokemon have HP)
      receives `penalty_per_wasted * avoidable_wasted`.
    """
    if not tx_root or not entries or not _is_pure_numeric_choice(packet):
        return {}
    choice = (packet.get('decision') or {}).get('choice') or {}
    options = choice.get('options') or []
    title = str(choice.get('title') or '')
    if '伤害指示物' not in title and not any('伤害指示物' in str(o.get('label') or '') for o in options):
        return {}

    rem_caps, pending_mon_id, opp_bench = _damage_counter_bench_caps(packet, tx_root=tx_root, catalog=catalog)
    if not pending_mon_id or pending_mon_id not in rem_caps:
        return {}

    target_cap = rem_caps[pending_mon_id]
    other_cap = sum(cap for mid, cap in rem_caps.items() if mid != pending_mon_id)
    if other_cap <= 0:
        return {}

    max_avail = max(int(o['value']) for o in options if isinstance(o.get('value'), (int, float)))
    max_other_at_cap = min(other_cap, max(0, max_avail - target_cap))
    penalties = {}
    for tok_i, sem in entries:
        sigs = (sem or {}).get('optionSigs') or []
        val = (sigs[-1] or {}).get('value') if sigs else None
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        v = int(val)
        if v <= target_cap:
            continue
        useful_other_at_v = min(other_cap, max(0, max_avail - v))
        avoidable_wasted = max(0, max_other_at_cap - useful_other_at_v)
        if avoidable_wasted > 0:
            penalties[int(tok_i)] = float(penalty_per_wasted * avoidable_wasted)
    return penalties


def _filter_rollout_damage_counter_choice(pkt, bm, mask, probs, catalog=None):
    """Generic rollout-policy filter for damage-counter allocation choices (0 card names!).

    Prevents raw-PPO rollouts inside search from re-selecting already-lethal-assigned bench targets,
    overkilling when another bench target can absorb counters, or looping on `back` (`重新选择`/`重新分配`),
    so multi-step splits (e.g. 3+3 double KO) are accurately evaluated during lookahead!
    """
    dec = (pkt or {}).get('decision') or {}
    if dec.get('kind') != 'choice':
        return None
    choice = dec.get('choice') or {}
    options = choice.get('options') or []
    if not options:
        return None
    ctrl = ChoiceController(pkt, allow_concede=False)
    tokens, ctrl_mask = ctrl.menu()
    legal_mask = np.asarray(mask, dtype=bool)
    n_tok = min(len(tokens), len(legal_mask), len(ctrl_mask))

    if _is_damage_counter_target_choice(pkt):
        rem_caps, _, _ = _damage_counter_bench_caps(pkt, tx_root=None, catalog=catalog)
        if rem_caps:
            bm['sim_dmg_caps'] = dict(rem_caps)
        opt_toks = [
            i for i in range(n_tok)
            if legal_mask[i] and ctrl_mask[i] and tokens[i].kind == 'option' and tokens[i].index < len(options)
        ]
        if not opt_toks:
            return None
        unsat = [i for i in opt_toks if rem_caps.get((options[tokens[i].index].get('mon') or {}).get('id'), 0) > 0]
        keep = unsat if unsat else opt_toks
        fmask = np.zeros_like(legal_mask, dtype=bool)
        for i in keep:
            fmask[i] = True
        return deterministic_argmax_probs(probs, fmask)

    if _is_pure_numeric_choice(pkt):
        title = str(choice.get('title') or '')
        if '伤害指示物' not in title and not any('伤害指示物' in str(o.get('label') or '') for o in options):
            return None
        opt_toks = [
            i for i in range(n_tok)
            if legal_mask[i] and ctrl_mask[i] and tokens[i].kind == 'option' and tokens[i].index < len(options)
        ]
        if not opt_toks:
            return None
        # Resolve pending target & remaining capacities from saved rollout caps or actionContext.selections
        sels = ((pkt.get('info') or {}).get('actionContext') or {}).get('selections') or []
        pending_mid = None
        for sel in reversed(sels):
            targs = (sel or {}).get('targets') or []
            if targs and isinstance(targs[0], dict) and targs[0].get('id'):
                pending_mid = targs[0]['id']
                break
        rem_caps = bm.get('sim_dmg_caps')
        if not rem_caps and pending_mid:
            rem_caps, _, _ = _damage_counter_bench_caps(pkt, tx_root=None, catalog=catalog)
        keep = opt_toks
        if rem_caps and pending_mid in rem_caps:
            target_cap = int(rem_caps[pending_mid])
            other_cap = sum(int(cap) for mid, cap in rem_caps.items() if mid != pending_mid)
            if other_cap > 0:
                max_avail = max(int(options[tokens[i].index]['value']) for i in opt_toks)
                max_other_at_cap = min(other_cap, max(0, max_avail - target_cap))
                wastes = {}
                for i in opt_toks:
                    v = int(options[tokens[i].index]['value'])
                    if v <= target_cap:
                        wastes[i] = 0
                    else:
                        wastes[i] = max(0, max_other_at_cap - min(other_cap, max(0, max_avail - v)))
                min_w = min(wastes.values())
                best_opt_toks = [i for i in opt_toks if wastes[i] == min_w]
                if best_opt_toks:
                    keep = best_opt_toks
        fmask = np.zeros_like(legal_mask, dtype=bool)
        for i in keep:
            fmask[i] = True
        return deterministic_argmax_probs(probs, fmask)

    return None


def _revealed_coin_flips(before, after):
    """Only results published since the root action, including sliding log windows."""
    old = before.get('logs') or []
    cur = after.get('logs') or []
    overlap = min(len(old), len(cur))
    while overlap and old[-overlap:] != cur[:overlap]:
        overlap -= 1
    if old and not overlap:
        return []  # cannot establish the transaction boundary
    flips = []
    for row in cur[overlap:]:
        text = row.get('text', '') if isinstance(row, dict) else str(row)
        if '潮旋投币' in text:
            # Whirlpool uses `this.rng()` directly rather than `this.random()`, so `replayFlips` must not expect it.
            continue
        match = re.search(r'投币[：:](正面|反面)', text)
        if match:
            flips.append(match[1] == '正面')
    return flips


def _extract_choice_replay_deck_constraints(packet, tx_root):
    """Extract legally visible `knownDeckTop` and `minOwnDeckCounts` for `choice_replay`.

    100% cheat-free (reads ONLY cards legally revealed to `seat` in `packet` / `tx_root`):
    - Updates `knownDeckTop` from `packet` when the current pending action legally peeked at
      more top-of-deck cards without modifying deck length (e.g. Drakloak Recon Directive).
    - Collects exact lower-bound `minOwnDeckCounts` for cards legally shown in the current
      own-deck `choice.options` plus any own-deck cards already selected in `prefixSelections`,
      preventing `determinizeState` from prizing cards the player is legally looking at!
    """
    tx_known_top = tx_root.get('knownDeckTop')
    obs = packet.get('observation') or {}
    cur_known_top = obs.get('knownDeckTop')
    cur_state = obs.get('state') or {}
    tx_state = tx_root.get('visibleState') or {}
    seat = packet.get('player')
    tx_players = tx_state.get('players') or []
    cur_players = cur_state.get('players') or []
    if not isinstance(seat, int) or not (0 <= seat < len(tx_players)) or not (0 <= seat < len(cur_players)):
        return tx_known_top, None

    tx_own = tx_players[seat] or {}
    cur_own = cur_players[seat] or {}
    tx_deck_len = len(tx_own.get('deck') or [])
    cur_deck_len = len(cur_own.get('deck') or [])
    tx_kt_cards = (tx_known_top or {}).get('cards') or []
    cur_kt_cards = (cur_known_top or {}).get('cards') or []
    known_top = (
        cur_known_top
        if (cur_deck_len == tx_deck_len and len(cur_kt_cards) > len(tx_kt_cards))
        else tx_known_top
    )

    tx_non_deck_ids = set()
    for c in (tx_own.get('hand') or []) + (tx_own.get('discard') or []):
        if isinstance(c, dict) and c.get('id'):
            tx_non_deck_ids.add(c['id'])
    for m in [tx_own.get('active'), *(tx_own.get('bench') or [])]:
        if not isinstance(m, dict):
            continue
        for c in (m.get('stack') or []) + (m.get('energies') or []):
            if isinstance(c, dict) and c.get('id'):
                tx_non_deck_ids.add(c['id'])
        t = m.get('tool')
        if isinstance(t, dict) and t.get('id'):
            tx_non_deck_ids.add(t['id'])
    st_obj = tx_state.get('stadium')
    if isinstance(st_obj, dict) and st_obj.get('owner') == seat:
        sc = st_obj.get('card')
        if isinstance(sc, dict) and sc.get('id'):
            tx_non_deck_ids.add(sc['id'])

    cur_hand_ids = {c.get('id') for c in (cur_own.get('hand') or []) if isinstance(c, dict) and c.get('id')}
    cur_discard_ids = {c.get('id') for c in (cur_own.get('discard') or []) if isinstance(c, dict) and c.get('id')}
    opp_prefix = f'{1 - seat}-'

    counts = Counter()
    seen_ids = set()

    # 1. Own-deck cards already chosen in earlier steps of this same transaction (`prefixSelections`)
    for pref in (tx_root.get('prefixSelections') or []):
        if not isinstance(pref, dict) or pref.get('operation', 'select') != 'select':
            continue
        for sig in (pref.get('optionSigs') or []):
            if not isinstance(sig, dict) or sig.get('monId'):
                continue
            ck = sig.get('cardKey')
            cid = sig.get('cardId')
            if not ck or not cid:
                continue
            if str(cid).startswith(opp_prefix) or cid in tx_non_deck_ids or cid in seen_ids:
                continue
            seen_ids.add(cid)
            counts[ck] += 1

    # 2. Cards legally visible right now in an own-deck `choice.options` menu
    decision = packet.get('decision') or {}
    choice = decision.get('choice') or {}
    options = choice.get('options') or []
    is_own_deck_menu = (
        decision.get('kind') == 'choice'
        and not choice.get('view')
        and bool(options)
        and all(
            isinstance(o.get('card'), dict)
            and not o['card'].get('hidden')
            and o['card'].get('key')
            and not isinstance(o.get('mon'), dict)
            for o in options
        )
        and not all(isinstance(o.get('ruleFacts'), dict) and o['ruleFacts'].get('kind') == 'recovery' for o in options)
        and not (bool(cur_hand_ids) and all(o['card'].get('id') in cur_hand_ids for o in options))
        and not (bool(cur_discard_ids) and all(o['card'].get('id') in cur_discard_ids for o in options))
    )
    if is_own_deck_menu:
        for o in options:
            c = o['card']
            cid = c.get('id')
            ck = c.get('key')
            if not ck:
                continue
            if cid:
                if str(cid).startswith(opp_prefix) or cid in tx_non_deck_ids or cid in cur_hand_ids or cid in cur_discard_ids or cid in seen_ids:
                    continue
                seen_ids.add(cid)
            counts[ck] += 1

    return known_top, (dict(counts) if counts else None)


def _own_bench_limit(state: dict, own: dict, cards_catalog: dict) -> int:
    """Dynamic rules-accurate bench capacity (8 when Area Zero Underdepths + own Tera in play, else 5)."""
    stadium = (state or {}).get('stadium')
    st_key = (stadium.get('card') or {}).get('key') if isinstance(stadium, dict) else None
    if st_key != 'areaZero':
        return 5
    bench = own.get('bench') or []
    own_in_play = [own.get('active'), *bench]
    has_tera = any(
        bool((cards_catalog.get(((m.get('stack') or [{}])[-1]).get('key')) or {}).get('tera'))
        for m in own_in_play if isinstance(m, dict)
    )
    return 8 if has_tera else 5


def _endgame_deck_search_extras(packet, ranked, cards_catalog):
    """Select up to 2 low-prior generic Basic Pokemon functional slots for late-game 1-card
    deck searches (0 card-name rules; inspects ONLY catalog `kind/stage/attacks/ability.text`):
      - Slot A: highest-damage Basic attacker playable in <=1 energy (given opp prizes taken;
                e.g. Bloodmoon Ursaluna ex with prize-based Colorless cost reduction).
      - Slot B: Basic Pokemon with a bench-entry damage/counter or weakness-modifier ability
                (e.g. Hawlucha Flying Entry, Lillie's Clefairy ex Fairy Zone).
    Triggers ONLY when `(own_prizes <= 2 or opp_prizes <= 2)` and bench has space
    (`< _own_bench_limit`, respecting Area Zero Underdepths 8-slot bench).
    """
    if not cards_catalog or not ranked:
        return []
    state = ((packet or {}).get('observation') or {}).get('state') or {}
    seat = (packet or {}).get('player')
    players = state.get('players') or []
    if not isinstance(seat, int) or not (0 <= seat < len(players)) or len(players) < 2:
        return []
    own = players[seat] or {}
    opp = players[1 - seat] or {}
    own_prizes = len(own.get('prizes') or []) if isinstance(own.get('prizes'), list) else 6
    opp_prizes = len(opp.get('prizes') or []) if isinstance(opp.get('prizes'), list) else 6
    if own_prizes > 2 and opp_prizes > 2:
        return []
    if len(own.get('bench') or []) >= _own_bench_limit(state, own, cards_catalog):
        return []

    opp_prizes_taken = max(0, 6 - opp_prizes)
    best_attacker = None  # (score_tuple, group)
    best_support = None   # (score_tuple, group)

    for grp in ranked:
        sigs = (grp.get('sem') or {}).get('optionSigs') or []
        ck = sigs[-1].get('cardKey') if sigs and isinstance(sigs[-1], dict) else None
        if not ck:
            continue
        cdef = cards_catalog.get(ck)
        if not isinstance(cdef, dict) or cdef.get('kind') != 'pokemon' or int(cdef.get('stage', 1) or 0) != 0:
            continue
        ab = cdef.get('ability') if isinstance(cdef.get('ability'), dict) else {}
        ab_txt = str(ab.get('text') or '')

        # Slot A: Basic attacker usable at <=1 effective energy this turn
        reduces_c = ('减少' in ab_txt and '奖赏卡' in ab_txt and ('无' in ab_txt or '能量' in ab_txt))
        for atk in (cdef.get('attacks') or []):
            if not isinstance(atk, dict):
                continue
            cost = str(atk.get('cost') or '')
            dmg = int(atk.get('damage') or 0)
            c_cnt = cost.count('C')
            non_c = len(cost) - c_cnt
            eff_cost = non_c + max(0, c_cnt - (opp_prizes_taken if reduces_c else 0))
            if eff_cost <= 1 and dmg >= 100:
                sc = (2, dmg, -eff_cost, float(grp.get('sum_p', 0.0)))
                if best_attacker is None or sc > best_attacker[0]:
                    best_attacker = (sc, grp)

        # Slot B: Bench-entry damage/counter ability OR weakness-modifier ability
        is_etb_dmg = (
            any(tok in ab_txt for tok in ('放于备战区时', '放置到备战区时', '出场时'))
            and ('伤害指示物' in ab_txt or '伤害' in ab_txt)
        )
        is_weak_mod = ('弱点' in ab_txt and '伤害' in ab_txt)
        if is_etb_dmg or is_weak_mod:
            sc_s = (2 if is_etb_dmg else 1, float(grp.get('sum_p', 0.0)))
            if best_support is None or sc_s > best_support[0]:
                best_support = (sc_s, grp)

    extras = []
    seen_dk = set()
    for pair in (best_attacker, best_support):
        if pair is None:
            continue
        g = pair[1]
        if g['dkey'] not in seen_dk:
            seen_dk.add(g['dkey'])
            extras.append(g)
    return extras


def _select_choice_candidates(packet, controller, encoded, prior_probs, cfg: SearchConfig, *, catalog=None, is_ko_promotion=False, opp_board_mode=None):
    """Select top-K semantically distinct complete-submission candidates for a `choice` menu.

    Scopes (0 card-specific rules):
    - `all`: all non-view, non-hidden complete-submission choices (+ 2-card deck search lookahead).
    - `board`: in-play Pokemon target choices (`opt.mon`) + public discard recovery (`ruleFacts.kind == 'recovery'`).
    - `board_hand`: `board` + own-hand card choices (incl. 2/3-card hand discard lookahead)
      + generic cross-category 1-card deck tutors (`min<=1, max==1`, options spanning >=2 card kinds,
      e.g. Boom Boom Groove / Quick Search, always keeping highest-prior energy option alongside top-K).
    - `board_hand_deck`: `board_hand` + targeted full-deck card searches (1-card and 2-card unordered
      pair lookahead, e.g. Nest Ball / Ultra Ball target / Buddy-Buddy Poffin / Arven / Earthen Vessel).
    - `none`: disabled.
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
    own_discard_ids = {c.get('id') for c in (own.get('discard') or []) if isinstance(c, dict) and c.get('id')}
    is_own_hand = bool(options) and bool(own_hand_ids) and all(
        isinstance(o.get('card'), dict) and o['card'].get('id') in own_hand_ids
        for o in options
    )
    is_own_discard = bool(options) and bool(own_discard_ids) and all(
        isinstance(o.get('card'), dict) and o['card'].get('id') in own_discard_ids
        for o in options
    )
    is_board_mon = bool(options) and all(isinstance(o.get('mon'), dict) for o in options)
    is_public_recovery = bool(options) and all(
        isinstance(o.get('ruleFacts'), dict) and o['ruleFacts'].get('kind') == 'recovery'
        for o in options
    )
    is_numeric_choice = (
        bool(options)
        and not is_own_hand
        and not is_own_discard
        and not is_board_mon
        and not is_public_recovery
        and all(
            isinstance(o.get('value'), (int, float))
            and not isinstance(o.get('value'), bool)
            and not isinstance(o.get('mon'), dict)
            and not isinstance(o.get('card'), dict)
            for o in options
        )
    )
    is_deck_card_choice = (
        bool(options)
        and not is_own_hand
        and not is_own_discard
        and not is_board_mon
        and not is_public_recovery
        and not is_numeric_choice
        and all(isinstance(o.get('card'), dict) and o['card'].get('key') for o in options)
    )

    cards_catalog = (catalog or {}).get('cards') if isinstance(catalog, dict) else None
    is_universal_tutor = False
    if (cfg.choice_scope in ('board_hand', 'board_hand_deck', 'all')
            and is_deck_card_choice
            and bool(cards_catalog)
            and int(choice.get('min', 0)) <= 1
            and int(choice.get('max', 0)) == 1):
        opt_kinds = {
            (cards_catalog.get(o['card']['key']) or {}).get('kind')
            for o in options
        }
        opt_kinds.discard(None)
        if len(opt_kinds) >= 2:
            is_universal_tutor = True

    if cfg.choice_scope in ('board', 'board_hand', 'board_hand_deck'):
        allowed = (
            is_board_mon
            or is_public_recovery
            or is_numeric_choice
            or (cfg.choice_scope in ('board_hand', 'board_hand_deck') and (is_own_hand or is_universal_tutor))
            or (cfg.choice_scope == 'board_hand_deck' and is_deck_card_choice)
        )
        if not allowed:
            return []

    is_dmg_target_choice = _is_damage_counter_target_choice(packet)
    eff_skip = cfg.choice_skip_prior_threshold
    eff_top_k = int(cfg.choice_top_k)
    if is_numeric_choice or is_dmg_target_choice:
        # Damage-counter allocation menus (both bench target selection and 1..6 numeric count):
        # NEVER skip on high raw prior (raw PPO reaches 99.3% on already-dead targets and 99.999%
        # on overkill 6), and evaluate all bench targets / all 6 distinct counts!
        eff_skip = 1.01
        eff_top_k = max(eff_top_k, len(options), 6)
    elif is_deck_card_choice and not is_universal_tutor and cfg.choice_scope in ('board_hand_deck', 'all'):
        eff_skip = float(cfg.deck_search_skip_prior_threshold)
        eff_top_k = int(cfg.deck_search_choice_top_k)
    if is_own_hand or opp_board_mode == 'bench_discard':
        eff_skip = max(eff_skip, cfg.hand_discard_skip_prior_threshold)
    if is_ko_promotion and is_board_mon:
        # Raise threshold when bench options differ in identity, damage, exact energy types/special energies,
        # tool, status/lock flags, or usable attacks / retreat cost!
        mon_sigs = set()
        for o in options:
            m = o.get('mon') or {}
            st = m.get('stack') or []
            ck = (st[-1] or {}).get('key') if st and isinstance(st[-1], dict) else None
            en_keys = tuple(sorted(
                (e.get('key') if isinstance(e, dict) else str(e))
                for e in (m.get('energies') or [])
            ))
            rf = o.get('ruleFacts') if isinstance(o, dict) else None
            rf_opt = (rf.get('options') or [None])[0] if isinstance(rf, dict) else None
            bef = rf_opt.get('before') if isinstance(rf_opt, dict) else None
            ret_cost = bef.get('retreatCost') if isinstance(bef, dict) else None
            atk_sig = tuple(
                (a.get('index'), bool(a.get('usableIfActive')))
                for a in (bef.get('attacks') or [])
            ) if isinstance(bef, dict) else ()
            mon_sigs.add((
                ck,
                int(m.get('damage', 0) or 0),
                en_keys,
                (m.get('tool') or {}).get('key'),
                m.get('status'),
                m.get('attackBlockedTurn'),
                m.get('retreatBlockedTurn'),
                ret_cost,
                atk_sig,
            ))
        if len(mon_sigs) >= 2:
            eff_skip = max(eff_skip, cfg.ko_promotion_skip_prior_threshold)

    tokens, ctrl_mask = controller.menu()
    target_max = controller.amount if controller.amount is not None else int(choice.get('max', 1))
    already_selected = list(controller.selected)
    already_set = set(already_selected)
    already_sigs = [option_semantic_sig(options[i]) for i in already_selected]

    # Exact 2/3-card own-hand multi-pick lookahead (e.g. Ultra Ball / Superior Energy Retrieval / Secret Box discard):
    # enumerates unique unordered discard multisets so duplicate hand cards (e.g. [ralts, ralts, arven, nest])
    # still search distinct keep choices, and no two branches waste budget on the same discard set in different orders!
    rem_picks = target_max - len(already_selected)
    if (cfg.choice_scope in ('board_hand', 'board_hand_deck', 'all')
            and is_own_hand
            and int(choice.get('min', 0)) in (2, 3)
            and int(choice.get('max', 0)) == int(choice.get('min', 0))
            and target_max == int(choice.get('max', 0))
            and rem_picks >= 2
            and getattr(controller, 'plans', None) is None
            and choice.get('energyCost') is None):
        legal_opt_tokens = []
        for tok_i, tok in enumerate(tokens):
            if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
                continue
            if tok.kind != 'option' or tok.index in already_set:
                continue
            opt = options[tok.index]
            dkey = option_dedup_key(opt)
            p_val = float(prior_probs[tok_i])
            legal_opt_tokens.append((tok_i, tok.index, dkey, p_val, opt))
        if len(legal_opt_tokens) >= rem_picks + 1:
            ranked_all_opts = sorted(legal_opt_tokens, key=lambda x: (-round(x[3], 5), x[0]))
            if ranked_all_opts[0][3] >= eff_skip:
                return []
            # Consider combinations over the top `rem_picks + 5` highest-prior options (bounded <= C(8,3)=56)
            pool = ranked_all_opts[: min(len(ranked_all_opts), rem_picks + 5)]
            combo_map = {}  # sorted_dkeys_tuple -> (score, combo_tuple)
            for combo in itertools.combinations(pool, rem_picks):
                mset = tuple(sorted(x[2] for x in combo))
                score = sum(x[3] for x in combo)
                prev = combo_map.get(mset)
                if prev is None or score > prev[0] + 1e-6:
                    combo_map[mset] = (score, combo)
            if len(combo_map) >= 2:
                ranked_combos = sorted(
                    combo_map.values(),
                    key=lambda item: (-round(item[0], 5), tuple(x[0] for x in item[1])),
                )
                # Always keep #1 highest-prior discard multiset, then prioritize distinct multisets
                # that discard FEWER copies of `top_dkey` so search explicitly tests KEEPING the top-1 card!
                top_dkey = ranked_all_opts[0][2]
                top_combo = ranked_combos[0]
                top_dkey_cnt = sum(1 for x in top_combo[1] if x[2] == top_dkey)
                keep_top_combos = [
                    it for it in ranked_combos[1:]
                    if sum(1 for x in it[1] if x[2] == top_dkey) < top_dkey_cnt
                ]
                other_combos = [
                    it for it in ranked_combos[1:]
                    if sum(1 for x in it[1] if x[2] == top_dkey) >= top_dkey_cnt
                ]
                ordered_candidates = [top_combo, *keep_top_combos, *other_combos]
                k = max(2, min(int(cfg.choice_top_k), len(ordered_candidates)))
                used_lead_toks = set()
                out = []
                for _score, combo in ordered_candidates:
                    if len(out) >= k:
                        break
                    # Assign a unique lead token `tok_i` from this discard combination so `candidate_q[tok_i]`
                    # maps 1-to-1 to a unique unordered discard multiset!
                    lead = next((x for x in combo if x[0] not in used_lead_toks), None)
                    if lead is None:
                        continue
                    used_lead_toks.add(lead[0])
                    ordered_combo = [lead] + [x for x in combo if x[0] != lead[0]]
                    sem = {
                        'operation': 'select',
                        'optionSigs': [*already_sigs, *[option_semantic_sig(x[4]) for x in ordered_combo]],
                    }
                    out.append((lead[0], sem))
                if len(out) >= 2:
                    return out
        return []

    # Opponent-turn forced bench discard (e.g. Area Zero Underdepths replaced -> discard excess bench Pokemon):
    # Support BOTH single-pick (rem_picks == 1) and multi-pick (rem_picks in 2..3) combinations, ALWAYS testing
    # raw top-1 AND combinations that discard the least-invested (0-energy / no-tool / non-ex) bench Pokemon!
    if opp_board_mode == 'bench_discard' and 1 <= rem_picks <= 3 and getattr(controller, 'plans', None) is None:
        cards_cat = cards_catalog or {}
        legal_bench_opts = []
        for tok_i, tok in enumerate(tokens):
            if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
                continue
            if tok.kind != 'option' or tok.index in already_set:
                continue
            opt = options[tok.index]
            mon = opt.get('mon') if isinstance(opt.get('mon'), dict) else {}
            stk = mon.get('stack') or []
            top_key = stk[-1].get('key') if stk and isinstance(stk[-1], dict) else ''
            cdef = cards_cat.get(top_key) or {}
            # Generic board investment score (0 card names): energies + tool + ex/stage/HP
            inv_score = (
                len(mon.get('energies') or []) * 100
                + (40 if mon.get('tool') else 0)
                + (30 if cdef.get('ex') else 0)
                + int(cdef.get('stage') or 0) * 15
                + int(cdef.get('hp') or 0) // 20
            )
            legal_bench_opts.append((tok_i, tok.index, option_dedup_key(opt), float(prior_probs[tok_i]), opt, inv_score))
        if len(legal_bench_opts) > rem_picks:
            ranked_b = sorted(legal_bench_opts, key=lambda x: (-round(x[3], 5), x[0]))
            if ranked_b[0][3] >= eff_skip:
                return []
            if rem_picks == 1:
                k = max(3, min(int(cfg.choice_top_k), len(ranked_b)))
                picked_b = list(ranked_b[:k])
                lowest_inv = min(ranked_b, key=lambda x: (x[5], -round(x[3], 5), x[0]))
                if all(x[0] != lowest_inv[0] for x in picked_b):
                    picked_b.append(lowest_inv)
                return [
                    (x[0], {'operation': 'select', 'optionSigs': [*already_sigs, option_semantic_sig(x[4])]})
                    for x in picked_b
                ]
            # Multi-pick (2 or 3 bench discards): enumerate distinct discard combinations
            top1_tok = deterministic_argmax_probs(prior_probs, encoded.mask)
            combo_map = {}
            for combo in itertools.combinations(ranked_b, rem_picks):
                mset = tuple(sorted(x[4]['mon']['id'] for x in combo))
                p_score = sum(x[3] for x in combo)
                inv_sum = sum(x[5] for x in combo)
                combo_map[mset] = (p_score, inv_sum, combo)
            if len(combo_map) >= 2:
                by_prior = sorted(combo_map.values(), key=lambda it: (-round(it[0], 5), it[1], tuple(x[0] for x in it[2])))
                by_low_inv = sorted(combo_map.values(), key=lambda it: (it[1], -round(it[0], 5), tuple(x[0] for x in it[2])))
                top_entry = next((it for it in by_prior if any(x[0] == top1_tok for x in it[2])), by_prior[0])
                ordered_combos = [top_entry]
                seen_msets = {tuple(sorted(x[4]['mon']['id'] for x in top_entry[2]))}
                for it in by_low_inv[:2] + by_prior:
                    ms = tuple(sorted(x[4]['mon']['id'] for x in it[2]))
                    if ms not in seen_msets:
                        seen_msets.add(ms)
                        ordered_combos.append(it)
                k = max(3, min(int(cfg.choice_top_k) + 1, len(ordered_combos)))
                used_leads = set()
                out_b = []
                for idx_c, (_ps, _inv, combo) in enumerate(ordered_combos):
                    if len(out_b) >= k:
                        break
                    lead = None
                    if idx_c == 0:
                        lead = next((x for x in combo if x[0] == top1_tok and x[0] not in used_leads), None)
                    if lead is None:
                        lead = next((x for x in combo if x[0] not in used_leads), None)
                    if lead is None:
                        continue
                    used_leads.add(lead[0])
                    ordered_c = [lead] + [x for x in combo if x[0] != lead[0]]
                    out_b.append((
                        lead[0],
                        {'operation': 'select', 'optionSigs': [*already_sigs, *[option_semantic_sig(x[4]) for x in ordered_c]]},
                    ))
                if len(out_b) >= 2:
                    return out_b
        return []

    # Stage 10 Step 1: 0/1/2-card lookahead for targeted full-deck searches with max==2
    # (e.g. Buddy-Buddy Poffin / Earthen Vessel / Noctowl Jewel Seeker / Techno Radar / Jacq / Ciphermaniac).
    # Generates legal 0-card (`finish`), 1-card (`finishAfter=True`), and 2-card unordered pairs,
    # guarantees the policy's raw `top1_tok` is ALWAYS included in the searched set so `improved_probs`
    # stays strictly consistent with `best_cand` for ExIt distillation, and caps each card key to <=2
    # copies in the pair pool so 4-of duplicates never crowd out distinct 2nd targets!
    if (cfg.choice_scope in ('board_hand_deck', 'all')
            and is_deck_card_choice
            and int(choice.get('max', 0)) == 2
            and int(choice.get('min', 0)) <= 2
            and target_max == 2
            and rem_picks == 2
            and getattr(controller, 'plans', None) is None
            and choice.get('energyCost') is None):
        min_pick = int(choice.get('min', 0))
        finish_tok = None
        finish_prior = 0.0
        legal_opt_tokens = []
        for tok_i, tok in enumerate(tokens):
            if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
                continue
            p_val = float(prior_probs[tok_i])
            if tok.kind == 'finish':
                finish_tok = tok_i
                finish_prior = p_val
                continue
            if tok.kind != 'option' or tok.index in already_set:
                continue
            opt = options[tok.index]
            dkey = option_dedup_key(opt)
            legal_opt_tokens.append((tok_i, tok.index, dkey, p_val, opt))
        if finish_tok is not None and finish_prior >= eff_skip:
            return []
        if not legal_opt_tokens:
            return []
        ranked_all_opts = sorted(legal_opt_tokens, key=lambda x: (-round(x[3], 5), x[0]))
        if ranked_all_opts[0][3] >= eff_skip:
            return []

        top1_tok = deterministic_argmax_probs(prior_probs, encoded.mask)
        # Keep at most 2 copies per distinct card key so 4-of cards cannot starve other options
        pool = []
        dkey_counts = {}
        for item in ranked_all_opts:
            dk = item[2]
            cnt = dkey_counts.get(dk, 0)
            if cnt >= 2:
                continue
            dkey_counts[dk] = cnt + 1
            pool.append(item)
            if len(pool) >= 8:
                break

        # Enumerate unique 2-card unordered multisets
        combo_map = {}
        for combo in itertools.combinations(pool, 2):
            mset = tuple(sorted(x[2] for x in combo))
            score = combo[0][3] + combo[1][3]
            prev = combo_map.get(mset)
            if prev is None or score > prev[0] + 1e-6:
                combo_map[mset] = (score, combo)
        ranked_combos = sorted(
            combo_map.values(),
            key=lambda item: (-round(item[0], 5), tuple(x[0] for x in item[1])),
        )

        # Build 1-card candidates (valid whenever min_pick <= 1) keyed by distinct card key,
        # preserving ALL tokens of that card key so a spare copy can serve as lead if copy #1 led a pair!
        one_card_groups = []
        if min_pick <= 1:
            by_dkey = {}
            for item in ranked_all_opts:
                by_dkey.setdefault(item[2], []).append(item)
            one_card_groups = sorted(
                by_dkey.values(),
                key=lambda items: (-round(sum(x[3] for x in items), 5), items[0][0]),
            )

        out = []
        used_lead_toks = set()
        used_pair_msets = set()
        used_one_dkeys = set()

        def _add_finish():
            if min_pick == 0 and finish_tok is not None and finish_tok not in used_lead_toks:
                used_lead_toks.add(finish_tok)
                out.append((finish_tok, {'operation': 'select', 'optionSigs': list(already_sigs)}))
                return True
            return False

        def _add_pair(combo, *, prefer_tok=None):
            mset = tuple(sorted(x[2] for x in combo))
            if mset in used_pair_msets:
                return False
            lead = None
            if prefer_tok is not None:
                lead = next((x for x in combo if x[0] == prefer_tok and x[0] not in used_lead_toks), None)
            if lead is None:
                lead = next((x for x in combo if x[0] not in used_lead_toks), None)
            if lead is None:
                return False
            used_pair_msets.add(mset)
            used_lead_toks.add(lead[0])
            ordered_combo = [lead] + [x for x in combo if x[0] != lead[0]]
            out.append((
                lead[0],
                {
                    'operation': 'select',
                    'optionSigs': [*already_sigs, *[option_semantic_sig(x[4]) for x in ordered_combo]],
                },
            ))
            return True

        def _add_one_card(items, *, prefer_tok=None):
            dkey_one = items[0][2] if items else None
            if dkey_one in used_one_dkeys:
                return False
            lead = None
            if prefer_tok is not None:
                lead = next((x for x in items if x[0] == prefer_tok and x[0] not in used_lead_toks), None)
            if lead is None:
                lead = next((x for x in items if x[0] not in used_lead_toks), None)
            if lead is None:
                return False
            used_one_dkeys.add(dkey_one)
            used_lead_toks.add(lead[0])
            out.append((
                lead[0],
                {
                    'operation': 'select',
                    'optionSigs': [*already_sigs, option_semantic_sig(lead[4])],
                    'finishAfter': True,
                },
            ))
            return True

        # 1. Guarantee raw `top1_tok` is ALWAYS included as candidate #0!
        if top1_tok == finish_tok:
            _add_finish()
        else:
            top_pair = next((c for _, c in ranked_combos if any(x[0] == top1_tok for x in c)), None)
            if top_pair is not None:
                _add_pair(top_pair, prefer_tok=top1_tok)
            elif min_pick <= 1:
                top_grp = next((grp for grp in one_card_groups if any(x[0] == top1_tok for x in grp)), None)
                if top_grp is not None:
                    _add_one_card(top_grp, prefer_tok=top1_tok)

        # 2. Fill top distinct 2-card pairs up to `eff_top_k`, reserving >=1 free option token
        #    for a legal 1-card choice whenever `min_pick <= 1` and >=2 option tokens exist
        #    (e.g. 3 distinct deck targets -> 2 pairs + 1 single-card + 1 finish, never starving 1-card!).
        pair_budget = max(2, eff_top_k)
        reserve_opt_for_one = 1 if (min_pick <= 1 and len(legal_opt_tokens) >= 2) else 0
        opt_tok_set = {x[0] for x in legal_opt_tokens}
        for _score, combo in ranked_combos:
            if len(out) >= pair_budget:
                break
            if len(opt_tok_set - used_lead_toks) <= reserve_opt_for_one:
                break
            _add_pair(combo)

        # 3. For optional `min_pick <= 1` searches, also include a legal 1-card option (stops via finishAfter)
        #    and/or `finish` (0-card) so search can choose 0, 1, or 2 cards without forcing full-2 bench clog!
        max_total = pair_budget + (1 if min_pick == 0 and finish_tok is not None else 0) + (1 if min_pick <= 1 else 0)
        if min_pick <= 1 and len(out) < max_total:
            for grp in one_card_groups:
                if _add_one_card(grp):
                    break
        if min_pick == 0 and finish_tok is not None and finish_tok not in used_lead_toks and len(out) < max_total:
            _add_finish()

        if len(out) >= 2:
            return out
        return []

    # Collect legal complete-submission tokens, deduplicating identical deck copies
    groups = {}  # dedup_key -> {'best_idx': int, 'best_p': float, 'sum_p': float, 'sem': dict, 'opt': dict|None}
    for tok_i, tok in enumerate(tokens):
        if tok_i >= len(encoded.mask) or not bool(encoded.mask[tok_i]) or not bool(ctrl_mask[tok_i]):
            continue
        if tok.kind == 'finish':
            sem = {'operation': 'select', 'optionSigs': list(already_sigs)}
            dkey = '__finish__'
            opt_ref = None
        elif tok.kind == 'option':
            # Only branch when selecting this option directly completes & submits the choice
            if len(already_selected) + 1 < target_max:
                continue
            opt = options[tok.index]
            sem = {'operation': 'select', 'optionSigs': [*already_sigs, option_semantic_sig(opt)]}
            dkey = option_dedup_key(opt)
            opt_ref = opt
        else:
            continue
        p_val = float(prior_probs[tok_i])
        g = groups.get(dkey)
        if g is None:
            groups[dkey] = {'best_idx': tok_i, 'best_p': p_val, 'sum_p': p_val, 'sem': sem, 'dkey': dkey, 'opt': opt_ref}
        else:
            g['sum_p'] += p_val
            if p_val > g['best_p'] + 1e-6:
                g['best_idx'] = tok_i
                g['best_p'] = p_val
                g['sem'] = sem
                g['opt'] = opt_ref

    if len(groups) < 2:
        # On a damage-counter allocation menu with only 1 legal option (e.g. `remaining == 1`
        # -> only `1个` + `back`), return that sole option so search never falls back to raw
        # PPO clicking `back` in an infinite policy_loop!
        if len(groups) == 1 and (is_numeric_choice or is_dmg_target_choice):
            only_g = next(iter(groups.values()))
            return [(only_g['best_idx'], only_g['sem'])]
        return []

    ranked = sorted(groups.values(), key=lambda g: (-round(g['sum_p'], 5), g['best_idx']))

    # Generic trapped-active energy-attach bypass (0 card rules!):
    # When attaching energy to a board Pokemon (`ruleFacts.kind == 'energy'`), if Active currently has
    # no usable attack & lacks energy to retreat, and attaching to Active unlocks retreat or an attack
    # while a bench Pokemon has energy / usableIfActive -> force search and include Active!
    trapped_active_group = None
    if is_board_mon:
        has_ready_bench = False
        active_cand = None
        for g in ranked:
            opt = g.get('opt') or {}
            rf = opt.get('ruleFacts') if isinstance(opt, dict) else None
            if not isinstance(rf, dict) or rf.get('kind') != 'energy':
                continue
            rf_opts = rf.get('options') or []
            if not rf_opts or not isinstance(rf_opts[0], dict):
                continue
            bef = rf_opts[0].get('before') or {}
            aft = rf_opts[0].get('after') or {}
            if bef.get('active'):
                bef_usable = any(a.get('usable') for a in (bef.get('attacks') or []))
                aft_usable = any(a.get('usable') for a in (aft.get('attacks') or []))
                bef_ret = int(bef.get('retreatCost', 0) or 0)
                bef_en = int(bef.get('energyCount', 0) or 0)
                aft_en = int(aft.get('energyCount', 0) or 0)
                if not bef_usable and ((bef_ret > 0 and bef_en < bef_ret and aft_en >= bef_ret) or aft_usable):
                    active_cand = g
            else:
                if int(bef.get('energyCount', 0) or 0) > 0 or any(a.get('usableIfActive') for a in (bef.get('attacks') or [])):
                    has_ready_bench = True
        if active_cand is not None and has_ready_bench and active_cand['dkey'] != ranked[0]['dkey']:
            trapped_active_group = active_cand

    # Stage 10.1 (2A): Endgame functional Basic slots on 1-card deck searches (0 card rules)
    endgame_deck_extras = []
    if (is_deck_card_choice
            and int(choice.get('max', 0)) == 1
            and cards_catalog):
        endgame_deck_extras = _endgame_deck_search_extras(packet, ranked, cards_catalog)
    has_non_top_endgame_extra = any(g['dkey'] != ranked[0]['dkey'] for g in endgame_deck_extras)

    if ranked[0]['sum_p'] >= eff_skip and trapped_active_group is None and not has_non_top_endgame_extra:
        return []

    k = max(2, min(eff_top_k, len(ranked)))
    picked = list(ranked[:k])
    if trapped_active_group is not None and all(g['dkey'] != trapped_active_group['dkey'] for g in picked):
        picked.append(trapped_active_group)
    for eg in endgame_deck_extras:
        if all(g['dkey'] != eg['dkey'] for g in picked):
            picked.append(eg)
    if is_universal_tutor and cards_catalog and len(ranked) > len(picked):
        # Always include the highest-prior energy card alongside top-K in cross-category 1-card tutors
        # so search can explicitly evaluate grabbing an energy to attack this turn (0 card rules!).
        def _is_energy_group(grp):
            sigs = (grp.get('sem') or {}).get('optionSigs') or []
            ck = sigs[-1].get('cardKey') if sigs else None
            return bool(ck and (cards_catalog.get(ck) or {}).get('kind') == 'energy')

        if not any(_is_energy_group(g) for g in picked):
            best_en = next((g for g in ranked[k:] if _is_energy_group(g) and g['sum_p'] >= 1e-4), None)
            if best_en is not None:
                picked.append(best_en)
    return [(g['best_idx'], g['sem']) for g in picked]


def _is_ko_promotion_choice(packet, cfg: SearchConfig):
    """Generic structural detector for post-KO active promotion choices (0 card rules!).

    Matches when `own.active is None`, `opp.active is not None`, `len(own.bench) >= 2`,
    and every legal option is a single-pick bench Pokemon of the deciding seat.
    """
    if (not cfg.search_choices
            or cfg.choice_scope not in ('all', 'board', 'board_hand', 'board_hand_deck')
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


def _detect_opponent_turn_board_choice(packet, cfg: SearchConfig, *, catalog=None):
    """Generic structural detector for non-KO opponent-turn forced own-board choices (0 card rules!).

    Detects:
      - `'bench_discard'`: opponent's action lowered own bench limit below `len(own.bench)` (e.g.
        replacing Area Zero Underdepths or KO'ing last Tera Pokemon), forcing exact `excess` discards.
      - `'bench_switch'`: opponent's effect forces own seat to choose 1 bench Pokemon to become active
        while `own.active` is still present (e.g. Iron Bundle Hyper Blower / Escape Rope-like effects).
    """
    if (not cfg.search_choices
            or cfg.choice_scope not in ('all', 'board', 'board_hand', 'board_hand_deck')
            or not cfg.search_opponent_turn_promotions):
        return None
    decision = packet.get('decision') or {}
    if decision.get('kind') != 'choice':
        return None
    choice = decision.get('choice') or {}
    if choice.get('view') or choice.get('energyCost') is not None:
        return None
    state = (packet.get('observation') or {}).get('state') or {}
    if state.get('phase') != 'play':
        return None
    seat = packet.get('player')
    players = state.get('players') or []
    if not isinstance(seat, int) or not (0 <= seat < len(players)) or len(players) < 2:
        return None
    if state.get('current') == seat:
        return None
    own = players[seat]
    if own.get('active') is None:
        return None
    bench = own.get('bench') or []
    if len(bench) < 2:
        return None
    min_pick = int(choice.get('min', 0))
    max_pick = int(choice.get('max', 0))
    if min_pick < 1 or min_pick != max_pick:
        return None
    bench_ids = {m.get('id') for m in bench if isinstance(m, dict) and m.get('id')}
    options = choice.get('options') or []
    if len(options) <= min_pick or not all(
        isinstance(o.get('mon'), dict) and o['mon'].get('id') in bench_ids
        for o in options
    ):
        return None
    cards_catalog = (catalog or {}).get('cards') or {}
    bench_limit = _own_bench_limit(state, own, cards_catalog)
    excess = len(bench) - bench_limit
    if excess >= 1 and min_pick == excess:
        return 'bench_discard'
    if excess <= 0 and min_pick == 1:
        return 'bench_switch'
    return None


def _infer_promotion_advance_mode(packet):
    """Infer how the rules engine advances immediately after `promote()` completes.

    Checked in strict rules order (handles BOTH own-turn and opponent-turn KOs):
    1. Pokemon Checkup KO (`own.koTurn != state.turn` OR current-turn log contains `昏厥（宝可梦检查）`):
       `'afterCheckup'` (swaps turn & calls `beginTurn()`, e.g. Poison, Burn, Froslass Freezing Shroud).
    2. Attack / confusion recoil KO (`own.damageKoTurn == state.turn` OR current-turn log contains
       attack declaration `'使用「'` or confusion self-hit `'混乱判定：反面'`):
       `'endTurn'` (runs checkup & passes turn).
    3. Mid-turn non-attack KO (e.g. own Dusclops/Dusknoir Cursed Blast, or opponent ability KO):
       `'none'` (active turn owner continues their current turn).
    """
    state = (packet.get('observation') or {}).get('state') or {}
    seat = int(packet['player'])
    players = state.get('players') or []
    own = players[seat]
    turn = state.get('turn')

    turn_logs = []
    for line in reversed(state.get('logs') or []):
        s_line = str(line)
        if '回合开始，抽1张牌' in s_line:
            break
        turn_logs.append(s_line)

    # 1. Checkup KO ALWAYS advances via `afterCheckup` — even when `state.current == seat`!
    if own.get('koTurn') != turn or any('昏厥（宝可梦检查）' in s for s in turn_logs):
        return 'afterCheckup'

    # 2. Attack / confusion self-damage KO ALWAYS advances via `endTurn`
    if own.get('damageKoTurn') == turn:
        return 'endTurn'
    if any(('使用「' in s) or ('混乱判定：反面' in s) for s in turn_logs):
        return 'endTurn'

    # 3. Mid-turn ability/trainer KO (own self-KO or opponent mid-turn ability KO)
    return 'none'


def _select_ply2_candidates(packet, encoded, prior_probs, cfg: SearchConfig, *, skip_threshold=None, must_play_card_key=None):
    """Select up to `ply2_top_k` (+ optional best legal attack, tool attack `index == 99`,
    and freshly-tutored `must_play_card_key`) candidates at a post-root same-turn `action` node
    for Stage 9.3/10.1 multi-ply combo tree expansion."""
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
    must_play_idx = None
    if must_play_card_key:
        must_play_idx = next(
            (
                i for i in ranked
                if cands[i]['action'].get('type') == 'play'
                and (cands[i].get('features') or {}).get('cardKey') == must_play_card_key
            ),
            None,
        )
    thresh = cfg.ply2_skip_prior_threshold if skip_threshold is None else float(skip_threshold)
    force_tool = bool(cfg.ply2_include_attack and tool_atk_idx is not None and tool_atk_idx != ranked[0])
    force_tutored = bool(must_play_idx is not None and must_play_idx != ranked[0])
    if float(prior_probs[ranked[0]]) >= thresh and not force_tool and not force_tutored:
        return [ranked[0]]

    chosen = list(ranked[: max(1, min(int(cfg.ply2_top_k), len(ranked)))])
    if must_play_idx is not None and must_play_idx not in chosen:
        chosen.append(must_play_idx)
    if cfg.ply2_include_attack and len(ranked) > len(chosen):
        best_atk = next((i for i in ranked if cands[i]['action'].get('type') == 'attack'), None)
        if best_atk is not None and best_atk not in chosen and float(prior_probs[best_atk]) >= 1e-4:
            chosen.append(best_atk)
        if tool_atk_idx is not None and tool_atk_idx not in chosen:
            chosen.append(tool_atk_idx)
    return chosen


def _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale, *, prior_mix=1.0):
    """Compute sound Gumbel improved policy over legal actions.

    Key safety invariant (Stage 9.2 distillation hygiene):
    - Unsearched actions NEVER receive boosted probability above their original prior `p[i]`!
    - Probability mass `p_S = sum_{a in S} p[a]` is redistributed strictly among searched
      actions `S = candidate_q.keys()` via `prior_eff[a] * exp(q_scale * (Q(a) - mean_Q_S))`.
    - When `prior_mix < 1.0` (used ONLY for forced tactical-override searches where raw PPO
      had an extreme 99.9% vs 0.0% blind spot), `prior_eff` blends `prior_mix * p_S_norm +
      (1 - prior_mix) / |S|` so decisive Q advantages can actually flip a 0% prior action!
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
    p_searched_mass = float(sum(p[i] for i in searched_ids))
    mix = max(0.0, min(1.0, float(prior_mix)))
    if mix < 1.0 and len(searched_ids) >= 2:
        denom = max(p_searched_mass, 1e-12)
        unif = 1.0 / float(len(searched_ids))
        p_eff = {i: mix * (float(p[i]) / denom) + (1.0 - mix) * unif for i in searched_ids}
    else:
        p_eff = {i: float(p[i]) for i in searched_ids}

    logits = np.array(
        [math.log(max(float(p_eff[i]), 1e-8)) + q_scale * (float(candidate_q[i]) - q_baseline) for i in searched_ids],
        dtype=np.float64,
    )
    logits -= float(logits.max())
    exps = np.exp(np.clip(logits, -60.0, 60.0))
    searched_dist = exps / max(float(exps.sum()), 1e-12)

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


def _terminal_progress_score(pkt, root_seat: int, base_r: float, *, steps: int = 0) -> float:
    """Secondary tie-break score in [0, 1] for equal-outcome terminal / near-loss branches ONLY.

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


def _enforce_best_cand_argmax(improved: np.ndarray, legal_mask: np.ndarray, searched_cands, best_cand: int) -> np.ndarray:
    """Guarantee `int(np.argmax(improved)) == int(best_cand)` without EVER boosting unsearched actions.

    When searched probability mass is split across several close branches, a legal unsearched action
    can retain a prior higher than `improved[best_cand]`, causing ExIt distillation supervision
    (`improved`) to disagree with the executed search choice (`best_cand`). This smoothly scales down
    ONLY the unsearched mass and transfers it proportionally into the searched distribution so
    `best_cand` strictly leads all unsearched actions while preserving sum=1.0 and relative ratios.
    """
    n = len(improved)
    b = int(best_cand)
    if not (0 <= b < n):
        return improved
    imp = np.asarray(improved, dtype=np.float64).copy()
    s_set = {int(c) for c in searched_cands if 0 <= int(c) < n and bool(legal_mask[int(c)])}
    if b not in s_set:
        return improved
    unsearched = [i for i in range(n) if bool(legal_mask[i]) and i not in s_set]
    if unsearched:
        max_u = max(float(imp[i]) for i in unsearched)
        best_p = float(imp[b])
        if best_p <= max_u + 1e-5:
            u_sum = sum(float(imp[i]) for i in unsearched)
            s_sum = sum(float(imp[i]) for i in s_set)
            if u_sum > 1e-12 and s_sum > 1e-12 and best_p > 1e-12:
                s_best_share = best_p / s_sum
                u_max_share = max_u / u_sum
                margin = 0.01
                p_s_new = min(1.0, max(s_sum, (u_max_share + margin) / max(s_best_share + u_max_share, 1e-12)))
                u_scale = (1.0 - p_s_new) / u_sum
                s_scale = p_s_new / s_sum
                for i in unsearched:
                    imp[i] *= u_scale
                for i in s_set:
                    imp[i] *= s_scale
                total = float(imp.sum())
                if total > 0.0:
                    imp /= total
    out = imp.astype(np.float32)
    # Guard against sub-1e-6 float32 rounding ties inside s_set so argmax(out) == b strictly
    if int(np.argmax(out)) != b:
        max_other = max((float(out[i]) for i in range(n) if i != b), default=0.0)
        if max_other >= float(out[b]):
            imp[b] = max(float(imp[b]), max_other + 1e-4)
            imp /= max(float(imp.sum()), 1e-12)
            out = imp.astype(np.float32)
    return out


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
    near_loss_threshold: float = -0.92,
    *,
    term_win_cands=None,
    term_loss_cands=None,
    candidate_win_keys: dict = None,
    node_tiebreaks: dict = None,
    forced_prior_mix: float = 1.0,
    return_meta: bool = False,
):
    """Select root action & improved policy with strict lexicographic terminal tiers and conservative world agreement.

    Invariants:
    1. Tier 1 (Confirmed Guaranteed Win): Only candidates that ACTUALLY terminated as a win across
       ALL `worlds` enter Tier 1 (never ValueNet scores or partial-world simulations!).
       Strictly lexicographic order: (1) confirmed win -> (2) fewest winning steps ->
       (3) more opp prizes remaining -> (4) higher prior. `argmax(improved_probs) == best_cand` ALWAYS!
    2. Tier 2 (Avoid Confirmed Forced Loss): Only candidates that ACTUALLY terminated as a loss across
       ALL `worlds` are excluded whenever any surviving line exists (never penalized non-terminals!).
    3. Tier 3 (All Confirmed Forced Loss): Break tie strictly by `candidate_tb` (prize/damage progress)
       with `argmax(improved_probs) == best_cand` and exact `expected_v == -1.0`.
    3b. Tier 3b (All Near-Loss Saturated): When all candidates are <= `near_loss_threshold` within 0.04,
       use `candidate_tb` to prefer fighting lines over passive pass, keeping `argmax(improved_probs) == best_cand`.
    4. Forced Tactical-Override Prior Tempering: When `forced_prior_mix < 1.0`, cap extreme raw prior
       dominance so decisive Q gains can flip a 0% prior action (e.g. trapped active energy attach).
    5. `world_agreement` divides by configured `worlds`, is 0.0 whenever `top1_idx` lacks a valid
       simulation, and `q_margin` is computed strictly on shared valid worlds.
    """
    valid_cands = sorted(candidate_q)
    tb_amp = float(terminal_progress_tiebreak or 0.0)
    w_count = max(1, int(worlds))

    def _all_worlds_present(c):
        return all((req_idx, w_idx, int(c)) in node_values for w_idx in range(w_count))

    if term_win_cands is not None:
        win_cands = [c for c in valid_cands if c in term_win_cands]
    else:
        win_cands = [c for c in valid_cands if candidate_q[c] >= 1.0 - 1e-6 and _all_worlds_present(c)]

    if term_loss_cands is not None:
        loss_set = set(term_loss_cands)
        surv_cands = [c for c in valid_cands if c not in loss_set]
    else:
        surv_cands = [c for c in valid_cands if not (candidate_q[c] <= -1.0 + 1e-6 and _all_worlds_present(c))]

    mix = max(0.05, min(1.0, float(forced_prior_mix)))

    def _pure_group_policy(group_cands):
        g_mask = np.zeros_like(mask, dtype=bool)
        for c in group_cands:
            g_mask[c] = True
        g_q = {c: 0.0 for c in group_cands}
        imp, _ = _gumbel_improved_policy(prior_probs, g_mask, g_q, 0.0, prior_mix=mix)
        best = max(group_cands, key=lambda c: (round(float(imp[c]), 6), -c))
        return best, imp

    tier_used = 'normal'
    if win_cands:
        tier_used = 'tier1_win'
        # Tier 1: Strict lexicographic order: confirmed win -> fewest steps -> most opp prizes -> highest prior!
        if candidate_win_keys:
            best_key = max(candidate_win_keys[c] for c in win_cands if c in candidate_win_keys)
            top_winners = [c for c in win_cands if candidate_win_keys.get(c) == best_key]
        elif tb_amp > 0.0 and len(win_cands) > 1:
            max_tb = max(round(float(candidate_tb.get(c, 0.0)), 5) for c in win_cands)
            top_winners = [c for c in win_cands if round(float(candidate_tb.get(c, 0.0)), 5) == max_tb]
        else:
            top_winners = win_cands
        best_cand, improved = _pure_group_policy(top_winners)
        expected_v = 1.0
    elif surv_cands and len(surv_cands) < len(valid_cands):
        tier_used = 'tier2_surv'
        # Tier 2: Exclude confirmed forced-loss candidates whenever any surviving line exists!
        # Transfer evicted loss-candidate mass strictly to surviving searched lines (NEVER boosting unsearched actions!).
        legal_f = np.asarray(mask, dtype=bool)
        p_orig = np.asarray(prior_probs[:len(legal_f)], dtype=np.float64).copy()
        p_orig[~legal_f] = 0.0
        p_orig_sum = float(p_orig.sum())
        if p_orig_sum > 0.0:
            p_orig /= p_orig_sum
        elif legal_f.any():
            p_orig[legal_f] = 1.0 / float(legal_f.sum())
        surv_only_mask = np.zeros_like(legal_f, dtype=bool)
        for c in surv_cands:
            surv_only_mask[c] = True
        surv_q = {c: candidate_q[c] for c in surv_cands}
        surv_dist, expected_v = _gumbel_improved_policy(prior_probs, surv_only_mask, surv_q, q_scale, prior_mix=mix)
        total_searched_mass = float(sum(p_orig[c] for c in valid_cands))
        improved_f = p_orig.copy()
        for c in valid_cands:
            improved_f[c] = 0.0
        for c in surv_cands:
            improved_f[c] = total_searched_mass * float(surv_dist[c])
        imp_sum = float(improved_f.sum())
        if imp_sum > 0.0:
            improved_f /= imp_sum
        improved = improved_f.astype(np.float32)
        surv_mask = legal_f.copy()
        for c in valid_cands:
            if c not in surv_cands:
                surv_mask[c] = False
        best_cand = max(surv_cands, key=lambda c: (round(float(improved[c]), 6), -c))
        improved = _enforce_best_cand_argmax(improved, surv_mask, surv_cands, best_cand)
    elif not surv_cands:
        tier_used = 'tier3_all_loss'
        # Tier 3: Every searched candidate is a confirmed forced loss -> strict tiebreak by progress!
        if tb_amp > 0.0 and len(valid_cands) >= 2:
            max_tb = max(round(float(candidate_tb.get(c, 0.0)), 5) for c in valid_cands)
            top_fighters = [c for c in valid_cands if round(float(candidate_tb.get(c, 0.0)), 5) >= max_tb - 1e-4]
            best_cand, improved = _pure_group_policy(top_fighters)
        else:
            improved, _ = _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale, prior_mix=mix)
            best_cand = max(valid_cands, key=lambda c: (round(float(improved[c]), 6), -c))
            improved = _enforce_best_cand_argmax(improved, mask, valid_cands, best_cand)
        expected_v = -1.0
    else:
        # Normal non-terminal comparison (with Tier 3b anti-resignation if all candidates saturate near -1.0)
        q_vals = [candidate_q[c] for c in valid_cands]
        if (tb_amp > 0.0
                and len(valid_cands) >= 2
                and max(q_vals) <= float(near_loss_threshold)
                and (max(q_vals) - min(q_vals)) < 0.04
                and any(float(candidate_tb.get(c, 0.0)) > 0.0 for c in valid_cands)):
            tier_used = 'tier3b_near_loss'
            tb_q = {c: candidate_q[c] + max(tb_amp, 0.35) * float(candidate_tb.get(c, 0.0)) for c in valid_cands}
            improved, _ = _gumbel_improved_policy(prior_probs, mask, tb_q, q_scale, prior_mix=min(mix, 0.35))
            _, expected_v = _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale, prior_mix=mix)
            best_cand = max(valid_cands, key=lambda c: (round(float(improved[c]), 6), -c))
        else:
            improved, expected_v = _gumbel_improved_policy(prior_probs, mask, candidate_q, q_scale, prior_mix=mix)
            best_cand = max(valid_cands, key=lambda c: (round(float(improved[c]), 6), -c))
        improved = _enforce_best_cand_argmax(improved, mask, valid_cands, best_cand)

    tiebreak_flip = False
    if int(best_cand) == int(top1_idx):
        world_agree = 1.0
        q_margin = 0.0
    else:
        world_agree = 0.0
        q_margin = 0.0
        if int(top1_idx) in candidate_q:
            shared_diffs = []
            for w_idx in range(w_count):
                nid_b = (req_idx, w_idx, int(best_cand))
                nid_t = (req_idx, w_idx, int(top1_idx))
                if nid_b in node_values and nid_t in node_values:
                    shared_diffs.append(float(node_values[nid_b]) - float(node_values[nid_t]))
            if shared_diffs:
                agree_w = sum(1 for d in shared_diffs if d > 1e-4)
                world_agree = float(agree_w) / float(w_count)
                q_margin = float(sum(shared_diffs) / len(shared_diffs))
            # Handle verified lexicographic tiebreak flips (e.g. 4-step vs 5-step +1.0 lethal,
            # or Tier 3 / 3b fighting progress tiebreaks) so ExIt distillation learns them cleanly!
            if tier_used == 'tier1_win' and int(top1_idx) in win_cands:
                if candidate_win_keys and int(best_cand) in candidate_win_keys and int(top1_idx) in candidate_win_keys:
                    if candidate_win_keys[int(best_cand)] > candidate_win_keys[int(top1_idx)]:
                        world_agree = 1.0
                        tiebreak_flip = True
                elif float(candidate_tb.get(int(best_cand), 0.0)) > float(candidate_tb.get(int(top1_idx), 0.0)) + 1e-4:
                    world_agree = 1.0
                    tiebreak_flip = True
            elif tier_used == 'tier3_all_loss':
                tb_diff = float(candidate_tb.get(int(best_cand), 0.0)) - float(candidate_tb.get(int(top1_idx), 0.0))
                if tb_diff >= 0.10:
                    if node_tiebreaks:
                        tb_agree_w = sum(
                            1 for w_idx in range(w_count)
                            if (req_idx, w_idx, int(best_cand)) in node_tiebreaks
                            and (req_idx, w_idx, int(top1_idx)) in node_tiebreaks
                            and float(node_tiebreaks[(req_idx, w_idx, int(best_cand))]) > float(node_tiebreaks[(req_idx, w_idx, int(top1_idx))]) + 1e-4
                        )
                        world_agree = max(world_agree, float(tb_agree_w) / float(w_count))
                    elif len(shared_diffs) == w_count:
                        world_agree = 1.0
                    tiebreak_flip = True

    if return_meta:
        return int(best_cand), improved, float(expected_v), float(world_agree), float(q_margin), bool(tiebreak_flip)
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
        t_search_start = time.perf_counter()
        cfg = self.config
        is_v9 = _is_v9_encoder(self.encoder)
        PublicMemoryTrackerCls = None
        if is_v9:
            from training.v2.public_memory import PublicMemoryTracker as PublicMemoryTrackerCls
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
            is_ko_promo = False
            plan_only_force = False
            is_num_choice = False
            if kind == 'action':
                cands, root_meta = _select_root_candidates(
                    pkt, req.encoded, req.prior_probs, cfg,
                    planned_action_sig=req.planned_action_sig,
                    catalog=getattr(self.encoder, 'catalog', None),
                    return_meta=True,
                )
                plan_only_force = bool(root_meta.get('plan_only_force', False))
                entries = [(c, None) for c in cands]
            else:
                # Detect KO promotion FIRST and route EVERY post-KO promotion (both own-turn self-KO
                # like Dusclops/Dusknoir Cursed Blast where opponent took a prize in between, AND
                # opponent-turn KO) directly through `ko_promote` with `_infer_promotion_advance_mode`!
                is_ko_promo = _is_ko_promotion_choice(pkt, cfg)
                opp_board_mode = None if is_ko_promo else _detect_opponent_turn_board_choice(
                    pkt, cfg, catalog=getattr(self.encoder, 'catalog', None),
                )
                act_ctx = (pkt.get('info') or {}).get('actionContext') or {}
                if is_ko_promo:
                    branch_mode = 'ko_promote'
                    promote_advance = _infer_promotion_advance_mode(pkt)
                    entries = _select_choice_candidates(
                        pkt, req.controller, req.encoded, req.prior_probs, cfg,
                        catalog=getattr(self.encoder, 'catalog', None),
                        is_ko_promotion=True,
                    )
                elif opp_board_mode:
                    branch_mode = 'opp_board'
                    promote_advance = opp_board_mode
                    entries = _select_choice_candidates(
                        pkt, req.controller, req.encoded, req.prior_probs, cfg,
                        catalog=getattr(self.encoder, 'catalog', None),
                        opp_board_mode=opp_board_mode,
                    )
                elif (cfg.search_choices
                        and req.tx_root
                        and req.tx_root.get('rootActionSig')
                        and act_ctx.get('seat') == int(pkt['player'])):
                    branch_mode = 'choice_replay'
                    is_num_choice = _is_pure_numeric_choice(pkt) or _is_damage_counter_target_choice(pkt)
                    entries = _select_choice_candidates(
                        pkt, req.controller, req.encoded, req.prior_probs, cfg,
                        catalog=getattr(self.encoder, 'catalog', None),
                        is_ko_promotion=False,
                    )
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
                    ko_promotion=is_ko_promo,
                )
                continue
            active_reqs.append((idx, req, kind, branch_mode, promote_advance, entries, top1_idx, is_ko_promo, plan_only_force, is_num_choice))

        if not active_reqs:
            elapsed_ms_all = (time.perf_counter() - t_search_start) * 1000.0
            for res in results:
                if res is not None:
                    res.elapsed_ms = elapsed_ms_all
            return results

        # Per-request two-stage anytime time budgets (0.0 = unlimited)
        req_budget_ms = {}
        req_soft_ms = {}
        req_split_ms = {}
        req_timed_out = {}
        req_aborted_splits = {}
        for req_idx, req, *_ in active_reqs:
            r_seat = int(req.packet['player'])
            r_players = ((req.packet.get('observation') or {}).get('state') or {}).get('players') or []
            own_p = len(r_players[r_seat].get('prizes') or []) if r_seat < len(r_players) else 6
            opp_p = len(r_players[1 - r_seat].get('prizes') or []) if len(r_players) >= 2 else 6
            is_endgame = (own_p <= 2 or opp_p <= 2)
            if is_endgame and cfg.endgame_time_budget_ms > 0.0:
                b_ms = float(cfg.endgame_time_budget_ms)
            elif cfg.step_time_budget_ms > 0.0:
                b_ms = float(cfg.step_time_budget_ms)
            else:
                b_ms = 0.0
            req_budget_ms[req_idx] = b_ms
            if b_ms > 0.0:
                margin = min(float(cfg.time_safety_margin_ms), 0.35 * b_ms)
                req_soft_ms[req_idx] = max(0.0, b_ms - margin)
                req_split_ms[req_idx] = max(0.0, min(req_soft_ms[req_idx], 0.75 * b_ms))
            else:
                req_soft_ms[req_idx] = 0.0
                req_split_ms[req_idx] = 0.0
            req_timed_out[req_idx] = False
            req_aborted_splits[req_idx] = 0

        def _budget_exceeded(r_idx: int) -> bool:
            b = req_budget_ms.get(r_idx, 0.0)
            if b <= 0.0:
                return False
            return ((time.perf_counter() - t_search_start) * 1000.0) >= req_soft_ms[r_idx]

        def _split_budget_exceeded(r_idx: int) -> bool:
            b = req_budget_ms.get(r_idx, 0.0)
            if b <= 0.0:
                return False
            return ((time.perf_counter() - t_search_start) * 1000.0) >= req_split_ms[r_idx]

        def _observe_branch_memory(bm_obj, pkt_obj):
            if not is_v9 or pkt_obj is None:
                return
            ps = pkt_obj.get('player')
            if isinstance(ps, int) and 0 <= ps < 2:
                enc_proxy = bm_obj['sessions'][ps].encoder
                mem = getattr(enc_proxy, 'memory', None)
                if mem is not None:
                    mem.observe(pkt_obj)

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
            for req_idx, req, kind, branch_mode, _adv, entries, _, _is_ko, _plan_only, _is_num in active_reqs:
                key = id(req.search_env)
                if key not in det_by_env:
                    det_by_env[key] = (req.search_env, [])
                min_own_deck_counts = None
                seat = int(req.packet['player'])
                if branch_mode == 'choice_replay':
                    # Determinize from clean pre-action root state using CURRENT BeliefTracker (incl. legal prize checks!)
                    det_state = req.tx_root['visibleState']
                    known_top, min_own_deck_counts = _extract_choice_replay_deck_constraints(req.packet, req.tx_root)
                else:
                    det_state = req.packet['observation']['state']
                    known_top = req.packet['observation'].get('knownDeckTop')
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
                    if min_own_deck_counts:
                        item['minOwnDeckCounts'] = min_own_deck_counts
                    if req.tracker_id:
                        item['trackerId'] = req.tracker_id
                    det_by_env[key][1].append(item)

            det_pending = [(senv, senv.send_determinize_many(items)) for senv, items in det_by_env.values()]
            for senv, rid in det_pending:
                senv.recv(rid)

            # 2. Clone each world for every candidate & execute root action, choice replay, KO promote, or opp-turn board choice IN ONE BATCH!
            clone_action_by_env = {}    # id(senv) -> (senv, [item, ...])
            clone_choice_by_env = {}    # id(senv) -> (senv, [item, ...])
            clone_promote_by_env = {}   # id(senv) -> (senv, [item, ...])
            clone_opp_board_by_env = {} # id(senv) -> (senv, [item, ...])
            branch_meta = {}            # (id(senv), branch_slot_id) -> dict
            for req_idx, req, kind, branch_mode, promote_advance, entries, _, _is_ko, _plan_only, _is_num in active_reqs:
                senv = req.search_env
                key = id(senv)
                raw_turn = int(req.packet['observation']['state']['turn'])
                root_seat = int(req.packet['player'])
                # For opponent-turn KO promotion or forced board choice, anchor horizon on learner's upcoming turn (raw_turn + 1)
                effective_root_turn = (
                    raw_turn + 1
                    if (branch_mode in ('ko_promote', 'opp_board') and req.packet['observation']['state'].get('current') != root_seat)
                    else raw_turn
                )
                ply2_eligible = (
                    cfg.search_depth >= 2
                    and (
                        branch_mode == 'action'
                        or (branch_mode == 'choice_replay' and cfg.ply2_on_choices)
                        or (
                            branch_mode == 'ko_promote'
                            and promote_advance == 'none'
                            and req.packet['observation']['state'].get('current') == root_seat
                            and cfg.ply2_on_choices
                        )
                    )
                )
                root_cands = req.packet['decision'].get('candidates') or []
                revealed_flips = (_revealed_coin_flips(req.tx_root['visibleState'], req.packet['observation']['state'])
                                  if branch_mode == 'choice_replay' else [])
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
                                'revealedFlips': revealed_flips,
                                'branchSelection': branch_sem,
                                'rngSeed': rng_seed,
                            })
                        elif branch_mode == 'opp_board':
                            if key not in clone_opp_board_by_env:
                                clone_opp_board_by_env[key] = (senv, [])
                            mon_ids = [
                                s.get('monId')
                                for s in (branch_sem.get('optionSigs') or [])
                                if isinstance(s, dict) and s.get('monId')
                            ]
                            clone_opp_board_by_env[key][1].append({
                                'fromSlotId': base_slot,
                                'toSlotId': branch_id,
                                'seat': root_seat,
                                'mode': promote_advance,
                                'monIds': mon_ids,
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

                        if is_v9:
                            if req.public_memory is not None and hasattr(req.public_memory, 'snapshot'):
                                root_mem = req.public_memory.snapshot()
                            else:
                                root_mem = PublicMemoryTrackerCls(root_seat, getattr(self.encoder, 'catalog', None))
                                root_mem.observe(req.packet)
                            opp_mem = PublicMemoryTrackerCls(1 - root_seat, getattr(self.encoder, 'catalog', None))
                            root_sess = GuardedSession(_MemoryBoundEncoder(self.encoder, root_mem), self.sim_session_config)
                            opp_sess = GuardedSession(_MemoryBoundEncoder(self.encoder, opp_mem), self.sim_session_config)
                        else:
                            root_sess = GuardedSession(self.encoder, self.sim_session_config)
                            opp_sess = GuardedSession(self.encoder, self.sim_session_config)
                        if req.session_history is not None:
                            if hasattr(req.session_history, 'exclusions'):
                                root_sess.history = copy.deepcopy(req.session_history)
                            else:
                                for attr, val in req.session_history.__dict__.items():
                                    setattr(root_sess.history, attr, copy.deepcopy(val))
                        sessions = [opp_sess, opp_sess]
                        sessions[root_seat] = root_sess
                        sessions[1 - root_seat] = opp_sess
                        req_obs = req.packet.get('observation') or {}
                        req_players_b = (req_obs.get('state') or {}).get('players') or []
                        req_own_b = req_players_b[root_seat] if (root_seat < len(req_players_b) and isinstance(req_players_b[root_seat], dict)) else {}
                        root_before_hand = len(req_own_b.get('hand') or [])
                        root_before_discard = len(req_own_b.get('discard') or [])
                        root_before_kt_cards = (req_obs.get('knownDeckTop') or {}).get('cards') or []
                        root_before_kt = len(root_before_kt_cards)
                        root_before_kt_keys = Counter(
                            c.get('key') for c in root_before_kt_cards if isinstance(c, dict) and c.get('key')
                        )
                        root_before_zone_keys = _own_visible_zone_keys(req_own_b)
                        init_tutored_key = None
                        if branch_mode == 'choice_replay' and isinstance(branch_sem, dict):
                            osigs = branch_sem.get('optionSigs') or []
                            if len(osigs) == 1 and isinstance(osigs[0], dict) and osigs[0].get('cardKey'):
                                init_tutored_key = osigs[0]['cardKey']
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
                            'used_choice_split': False,
                            'just_tutored_key': init_tutored_key,
                            'tx_from_slot': base_slot if branch_mode == 'action' else None,
                            'tx_root_state': req.packet['observation']['state'] if branch_mode == 'action' else None,
                            'tx_root_sig': canonical_action_signature(root_cands[cand_idx]['action']) if branch_mode == 'action' and cand_idx < len(root_cands) else None,
                            'tx_prefix_sels': [],
                            'senv': senv,
                            'slot_id': branch_id,
                            'root_turn': effective_root_turn,
                            'root_seat': root_seat,
                            'root_action_id': None,
                            'root_action_type': root_cands[cand_idx]['action'].get('type') if branch_mode == 'action' and cand_idx < len(root_cands) else None,
                            'root_before_known_top_len': root_before_kt,
                            'root_before_known_top_keys': root_before_kt_keys,
                            'root_before_zone_keys': root_before_zone_keys,
                            'root_before_hand_len': root_before_hand,
                            'root_before_discard_len': root_before_discard,
                            'root_tx_open': (branch_mode == 'action' and cand_idx < len(root_cands) and root_cands[cand_idx]['action'].get('type') in ('play', 'ability', 'stadium')),
                            'root_tx_saw_empty': False,
                            'root_tx_gained': False,
                            'empty_root_search': False,
                            'pure_noop_empty': False,
                            'shuffled_known_top': False,
                            'seen_cancel_ids': set(),
                            'learner_cancels': 0,
                            'steps': 1,
                            'sessions': sessions,
                            'packet': None,
                            'value': None,
                            'is_terminal_win': False,
                            'is_terminal_loss': False,
                            'win_steps': 0,
                            'opp_prizes_left': 0,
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
            ] + [
                (key, senv, senv.send_clone_and_opp_board_many(items))
                for key, (senv, items) in clone_opp_board_by_env.items()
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
                    _observe_branch_memory(bm, pkt)
                    info = pkt.get('info') or {}
                    bm['root_action_id'] = info.get('engineActionId')
                    self._update_root_tx_state(bm, None, None, pkt, cards_catalog=getattr(self.encoder, 'catalog', None))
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
                ply2_choice_clones_by_env = {}  # id(senv) -> (senv, [(bm_child, from_slot, root_sig, prefix_sels, title, revealed_flips, branch_sem, rng_seed, pending_info), ...])

                def queue_step(bm, selection, pending_info):
                    ek = id(bm['senv'])
                    if ek not in step_by_env:
                        step_by_env[ek] = (bm['senv'], [])
                    step_by_env[ek][1].append((bm, selection, pending_info))

                any_active = False
                for bm in list(branch_meta.values()):
                    if bm['done']:
                        continue
                    if _budget_exceeded(bm['req_idx']):
                        # Two-stage anytime safety: stop rolling out and route cleanly to ValueNet leaf eval
                        # (NEVER mark failed or terminal loss!)
                        req_timed_out[bm['req_idx']] = True
                        bm['done'] = True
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
                    batch = _collate_for_encoder(self.encoder, [row[2] for row in need_model], self.device)
                    with torch.no_grad():
                        dist, values = self.model(batch)
                        probs_np = dist.probs.detach().cpu().numpy()
                        vals = values.detach().cpu().tolist()
                    for row_i, ((bm, seat, enc_sim), val_f) in enumerate(zip(need_model, vals)):
                        pkt = bm['packet']
                        d_kind = (pkt.get('decision') or {}).get('kind')
                        cur_turn = int(pkt['observation']['state']['turn'])
                        w_key = (bm['req_idx'], bm['world_idx'])
                        eff_depth_cap = cfg.search_depth + (1 if bm.get('used_choice_split') else 0)
                        has_tutored_play = bool(bm.get('just_tutored_key'))
                        split_cap = cfg.max_deep_splits_per_world + (2 if has_tutored_play else 0)
                        can_expand = (
                            bm['ply2_eligible']
                            and bm['depth'] < eff_depth_cap
                            and d_kind == 'action'
                            and seat == bm['root_seat']
                            and cur_turn == bm['root_turn']
                            and world_split_counts.get(w_key, 0) < split_cap
                        )
                        # Stage 10.1 (2B-2): Controlled depth-1 choice branching inside endgame deck searches
                        # (e.g. Ultra Ball -> Hawlucha / Bloodmoon) using existing `clone_and_replay_choice_many`!
                        sim_players = ((pkt.get('observation') or {}).get('state') or {}).get('players') or []
                        sim_own_prizes = (
                            len(sim_players[seat].get('prizes') or [])
                            if seat < len(sim_players) and isinstance(sim_players[seat].get('prizes'), list)
                            else 6
                        )
                        sim_choice = (pkt.get('decision') or {}).get('choice') or {} if d_kind == 'choice' else {}
                        can_expand_choice = (
                            bm['ply2_eligible']
                            and bm['depth'] == 1
                            and not bm.get('used_choice_split')
                            and bm.get('tx_from_slot') is not None
                            and bm.get('tx_root_sig') is not None
                            and d_kind == 'choice'
                            and seat == bm['root_seat']
                            and cur_turn == bm['root_turn']
                            and sim_own_prizes <= 2
                            and not sim_choice.get('view')
                            and int(sim_choice.get('max', 0)) == 1
                            and world_split_counts.get(w_key, 0) < cfg.max_deep_splits_per_world + 1
                        )
                        if (can_expand or can_expand_choice) and _split_budget_exceeded(bm['req_idx']):
                            can_expand = False
                            can_expand_choice = False
                            req_timed_out[bm['req_idx']] = True
                            req_aborted_splits[bm['req_idx']] += 1
                        if can_expand:
                            parent_depth = bm['depth']
                            skip_t = cfg.ply2_skip_prior_threshold if parent_depth == 1 else cfg.ply3_skip_prior_threshold
                            tutored_k = bm.get('just_tutored_key')
                            bm['just_tutored_key'] = None
                            deep_cands = _select_ply2_candidates(
                                pkt, enc_sim, probs_np[row_i], cfg, skip_threshold=skip_t, must_play_card_key=tutored_k,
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
                                        'used_choice_split': bm.get('used_choice_split', False),
                                        'just_tutored_key': None,
                                        'tx_from_slot': None,
                                        'tx_root_state': None,
                                        'tx_root_sig': None,
                                        'tx_prefix_sels': [],
                                        'senv': bm['senv'],
                                        'slot_id': child_slot_id,
                                        'root_turn': bm['root_turn'],
                                        'root_seat': bm['root_seat'],
                                        'root_action_id': bm['root_action_id'],
                                        'root_action_type': bm['root_action_type'],
                                        'root_before_known_top_len': bm['root_before_known_top_len'],
                                        'root_before_known_top_keys': bm.get('root_before_known_top_keys'),
                                        'root_before_zone_keys': bm.get('root_before_zone_keys'),
                                        'root_before_hand_len': bm['root_before_hand_len'],
                                        'root_before_discard_len': bm.get('root_before_discard_len', 0),
                                        'root_tx_open': bm['root_tx_open'],
                                        'root_tx_saw_empty': bm['root_tx_saw_empty'],
                                        'root_tx_gained': bm['root_tx_gained'],
                                        'empty_root_search': bm['empty_root_search'],
                                        'pure_noop_empty': bm.get('pure_noop_empty', False),
                                        'shuffled_known_top': bm['shuffled_known_top'],
                                        'seen_cancel_ids': set(bm['seen_cancel_ids']),
                                        'learner_cancels': bm['learner_cancels'],
                                        'steps': bm['steps'],
                                        'sessions': child_sessions,
                                        'packet': None,
                                        'value': None,
                                        'is_terminal_win': False,
                                        'is_terminal_loss': False,
                                        'win_steps': 0,
                                        'opp_prizes_left': 0,
                                        'terminal_tiebreak': 0.0,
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
                        elif can_expand_choice:
                            sess_c = bm['sessions'][seat]
                            cat_obj = getattr(self.encoder, 'catalog', None)
                            c_entries = _select_choice_candidates(
                                pkt, sess_c.controller, enc_sim, probs_np[row_i], cfg, catalog=cat_obj,
                            )
                            # Keep at most 4 choice branches (top-2 + up to 2 endgame functional slots) to bound latency
                            if len(c_entries) >= 2:
                                if len(c_entries) > 4:
                                    c_entries = [c_entries[0], c_entries[1], *c_entries[-2:]]
                                cards_map_c = (cat_obj or {}).get('cards') if isinstance(cat_obj, dict) else {}

                                def _is_basic_key(ck):
                                    cd = cards_map_c.get(ck) if (cards_map_c and ck) else None
                                    return bool(isinstance(cd, dict) and cd.get('kind') == 'pokemon' and int(cd.get('stage', 1) or 0) == 0)

                                parent_nid = bm['node_id']
                                parent_depth = bm['depth']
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
                                next_depth = parent_depth + 1
                                cur_c_title = sim_choice.get('title')
                                prefix_snap = list(bm.get('tx_prefix_sels') or [])
                                tx_from = bm['tx_from_slot']
                                tx_rsig = bm['tx_root_sig']
                                tx_flips = (
                                    _revealed_coin_flips(bm['tx_root_state'], pkt['observation']['state'])
                                    if bm.get('tx_root_state') is not None
                                    else []
                                )
                                for c_tok, c_sem in c_entries[1:]:
                                    c_int = int(c_tok)
                                    child_sessions = copy.deepcopy(bm['sessions'])
                                    ctrl2, tok2, sel2, tr2 = child_sessions[seat].begin_step(
                                        pkt, c_int, {}, float(val_f), capture_trace=False
                                    )
                                    if sel2 is None:
                                        continue
                                    child_slot_id = f"{bm['slot_id']}_d{next_depth}ch{c_int}"
                                    register_slot(bm['senv'], child_slot_id)
                                    child_seed = int((
                                        bm['req'].seed
                                        + bm['world_idx'] * 7919
                                        + bm['cand_idx'] * 3571
                                        + next_depth * 2027
                                        + c_int * 1013
                                        + 73
                                    ) & 0xffffffff)
                                    c_osigs = (c_sem.get('optionSigs') or []) if isinstance(c_sem, dict) else []
                                    raw_ck = c_osigs[-1].get('cardKey') if c_osigs and isinstance(c_osigs[-1], dict) else None
                                    c_tut_key = raw_ck if _is_basic_key(raw_ck) else None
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
                                        'edge_sig': None,
                                        'depth': next_depth,
                                        'ply2_eligible': bm['ply2_eligible'],
                                        'used_choice_split': True,
                                        'just_tutored_key': c_tut_key,
                                        'tx_from_slot': None,
                                        'tx_root_state': None,
                                        'tx_root_sig': None,
                                        'tx_prefix_sels': [],
                                        'senv': bm['senv'],
                                        'slot_id': child_slot_id,
                                        'root_turn': bm['root_turn'],
                                        'root_seat': bm['root_seat'],
                                        'root_action_id': bm['root_action_id'],
                                        'root_action_type': bm['root_action_type'],
                                        'root_before_known_top_len': bm['root_before_known_top_len'],
                                        'root_before_known_top_keys': bm.get('root_before_known_top_keys'),
                                        'root_before_zone_keys': bm.get('root_before_zone_keys'),
                                        'root_before_hand_len': bm['root_before_hand_len'],
                                        'root_before_discard_len': bm.get('root_before_discard_len', 0),
                                        'root_tx_open': bm['root_tx_open'],
                                        'root_tx_saw_empty': bm['root_tx_saw_empty'],
                                        'root_tx_gained': bm['root_tx_gained'],
                                        'empty_root_search': bm['empty_root_search'],
                                        'pure_noop_empty': bm.get('pure_noop_empty', False),
                                        'shuffled_known_top': bm['shuffled_known_top'],
                                        'seen_cancel_ids': set(bm['seen_cancel_ids']),
                                        'learner_cancels': bm['learner_cancels'],
                                        'steps': bm['steps'],
                                        'sessions': child_sessions,
                                        'packet': None,
                                        'value': None,
                                        'is_terminal_win': False,
                                        'is_terminal_loss': False,
                                        'win_steps': 0,
                                        'opp_prizes_left': 0,
                                        'terminal_tiebreak': 0.0,
                                        'failed': False,
                                        'done': False,
                                    }
                                    ek = id(bm['senv'])
                                    if ek not in ply2_choice_clones_by_env:
                                        ply2_choice_clones_by_env[ek] = (bm['senv'], [])
                                    ply2_choice_clones_by_env[ek][1].append((
                                        bm_child, tx_from, tx_rsig, prefix_snap, cur_c_title, tx_flips, c_sem, child_seed,
                                        (seat, pkt, ctrl2, tok2, sel2, tr2),
                                    ))
                                c0_tok, c0_sem = c_entries[0]
                                c0_int = int(c0_tok)
                                c0_osigs = (c0_sem.get('optionSigs') or []) if isinstance(c0_sem, dict) else []
                                bm['parent_node_id'] = parent_nid
                                bm['node_id'] = parent_nid + (c0_int,)
                                bm['edge_action'] = c0_int
                                bm['edge_sig'] = None
                                bm['depth'] = next_depth
                                bm['used_choice_split'] = True
                                bm['just_tutored_key'] = c0_osigs[-1].get('cardKey') if c0_osigs and isinstance(c0_osigs[-1], dict) else None
                                bm['tx_from_slot'] = None
                                bm['tx_root_state'] = None
                                act_i = c0_int
                            else:
                                act_i = deterministic_argmax_probs(probs_np[row_i], enc_sim.mask)
                        else:
                            act_i = None
                            if d_kind == 'choice':
                                act_i = _filter_rollout_damage_counter_choice(
                                    pkt, bm, enc_sim.mask, probs_np[row_i], getattr(self.encoder, 'catalog', None),
                                )
                            if act_i is None:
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
                            _observe_branch_memory(bm_c, bm_c['packet'])
                            last_res = (bm_c['packet'].get('info') or {}).get('lastActionResult') or {}
                            if last_res.get('status') == 'cancelled' and last_res.get('seat') == bm_c['root_seat']:
                                cid = last_res.get('id')
                                if cid not in bm_c['seen_cancel_ids']:
                                    bm_c['seen_cancel_ids'].add(cid)
                                    bm_c['learner_cancels'] += 1
                            self._check_branch_terminal_or_horizon(bm_c)

                if ply2_choice_clones_by_env:
                    p2c_pending = [
                        (ek, senv, items, senv.send_clone_and_replay_choice_many([
                            {
                                'fromSlotId': tx_from,
                                'toSlotId': bm_c['slot_id'],
                                'rootActionSignature': tx_rsig,
                                'prefixSelections': pref_sels,
                                'currentChoiceTitle': c_title,
                                'revealedFlips': c_flips,
                                'branchSelection': c_sem,
                                'rngSeed': c_seed,
                            }
                            for bm_c, tx_from, tx_rsig, pref_sels, c_title, c_flips, c_sem, c_seed, _ in items
                        ]))
                        for ek, (senv, items) in ply2_choice_clones_by_env.items()
                    ]
                    for ek, senv, items, rid in p2c_pending:
                        resp_list = senv.recv(rid)
                        by_id = {r['slotId']: r for r in resp_list}
                        for bm_c, _f, _rs, _ps, _ct, _cf, _cs, _sd, (seat, p_before, ctrl2, tok2, sel2, tr2) in items:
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
                            _observe_branch_memory(bm_c, bm_c['packet'])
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
                        prev_pkt_for_tx = bm['packet']
                        if pending_info is not None:
                            seat, p_before, ctrl, tok, tr = pending_info
                            bm['packet'], _ = bm['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                            bm['sessions'][1 - seat].result(bm['packet'])
                        else:
                            bm['packet'] = after
                            for s in bm['sessions']:
                                s.result(after)
                        _observe_branch_memory(bm, bm['packet'])
                        self._update_root_tx_state(bm, prev_pkt_for_tx, sel, bm['packet'], cards_catalog=getattr(self.encoder, 'catalog', None))
                        if bm.get('tx_from_slot') is not None:
                            prev_d = (prev_pkt_for_tx or {}).get('decision') or {}
                            if prev_d.get('kind') == 'choice':
                                if (prev_d.get('choice') or {}).get('view'):
                                    bm['tx_from_slot'] = None
                                    bm['tx_root_state'] = None
                                else:
                                    sem_step = semantic_choice_selection(prev_pkt_for_tx, sel)
                                    if sem_step is None:
                                        bm['tx_from_slot'] = None
                                        bm['tx_root_state'] = None
                                    else:
                                        bm['tx_prefix_sels'].append(sem_step)
                            if (bm['packet'].get('decision') or {}).get('kind') != 'choice':
                                bm['tx_from_slot'] = None
                                bm['tx_root_state'] = None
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
                if is_v9:
                    enc = self.encoder.encode(
                        pkt,
                        ChoiceController(pkt, allow_concede=False),
                        bm['sessions'][seat].history,
                        memory=getattr(bm['sessions'][seat].encoder, 'memory', None),
                    )
                else:
                    enc = self.encoder.encode(
                        pkt,
                        ChoiceController(pkt, allow_concede=False),
                        bm['sessions'][seat].history,
                    )
                need_leaf_eval.append((bm, enc, sign))

            if need_leaf_eval:
                batch = _collate_for_encoder(self.encoder, [row[1] for row in need_leaf_eval], self.device)
                with torch.no_grad():
                    if self.value_eval_fn is not None:
                        leaf_values = self.value_eval_fn(batch)
                    else:
                        _, leaf_values = self.model(batch)
                    leaf_vals = leaf_values.detach().cpu().tolist()
                for (bm, _, sign), v in zip(need_leaf_eval, leaf_vals):
                    pen = min(0.85, cfg.cancel_penalty * bm['learner_cancels']) if bm['learner_cancels'] > 0 else 0.0
                    if bm.get('empty_root_search') and cfg.empty_search_penalty > 0.0:
                        pen += cfg.empty_search_penalty
                    if bm.get('shuffled_known_top') and cfg.known_top_shuffle_penalty > 0.0:
                        pen += cfg.known_top_shuffle_penalty
                    # Strictly clamp non-terminal values to [-0.999, +0.999] so penalized ValueNet
                    # outputs NEVER pretend to be an exact ±1.0 terminal outcome!
                    val_clamped = float(max(-0.999, min(0.999, sign * v - pen)))
                    bm['value'] = val_clamped
                    bm['is_terminal_win'] = False
                    bm['is_terminal_loss'] = False
                    if val_clamped <= cfg.near_loss_threshold and bm.get('packet') is not None:
                        bm['terminal_tiebreak'] = _terminal_progress_score(bm['packet'], bm['root_seat'], -1.0)

            # 5. Recursive bottom-up debiased backup (depth 3 -> 2 -> 1 via `deep_q_scale`, then CVaR across worlds!)
            node_values = {}
            node_tiebreaks = {}
            node_term_win = {}
            node_term_loss = {}
            node_win_steps = {}
            node_opp_prizes = {}
            node_edge_action = {}
            node_edge_sig = {}
            children_by_parent = {}
            for nid, meta in tree_nodes.items():
                node_edge_action[nid] = meta['edge_action']
                node_edge_sig[nid] = meta['edge_sig']
                if meta['parent_node_id'] is not None:
                    children_by_parent.setdefault(meta['parent_node_id'], []).append(nid)
            root_empty_worlds = {}          # (req_idx, w_idx, c_idx) -> bool
            root_noop_empty_worlds = {}     # (req_idx, w_idx, c_idx) -> bool
            root_shuffled_top_worlds = {}   # (req_idx, w_idx, c_idx) -> bool
            for bm in branch_meta.values():
                if bm['failed'] or bm['value'] is None:
                    continue
                rwc = (bm['req_idx'], bm['world_idx'], bm['cand_idx'])
                if bm.get('empty_root_search'):
                    root_empty_worlds[rwc] = True
                if bm.get('pure_noop_empty'):
                    root_noop_empty_worlds[rwc] = True
                if bm.get('shuffled_known_top'):
                    root_shuffled_top_worlds[rwc] = True
                nid = bm['node_id']
                node_values[nid] = float(bm['value'])
                node_tiebreaks[nid] = float(bm.get('terminal_tiebreak', 0.0) or 0.0)
                node_term_win[nid] = bool(bm.get('is_terminal_win', False))
                node_term_loss[nid] = bool(bm.get('is_terminal_loss', False))
                node_win_steps[nid] = int(bm.get('win_steps', 0) or 0)
                node_opp_prizes[nid] = int(bm.get('opp_prizes_left', 0) or 0)
                node_edge_action[nid] = bm['edge_action']
                node_edge_sig[nid] = bm['edge_sig']
                if bm['parent_node_id'] is not None:
                    children_by_parent.setdefault(bm['parent_node_id'], []).append(nid)

            max_tree_depth = max((int(m['depth']) for m in tree_nodes.values()), default=0)
            for d_lvl in range(max_tree_depth, 0, -1):
                for nid, meta in tree_nodes.items():
                    if meta['depth'] != d_lvl:
                        continue
                    valid_cids = [
                        cid for cid in children_by_parent.get(nid, [])
                        if cid in node_values and node_edge_action.get(cid) is not None
                    ]
                    child_q = {node_edge_action[cid]: node_values[cid] for cid in valid_cids}
                    if len(child_q) >= 2:
                        win_cids = [cid for cid in valid_cids if node_term_win.get(cid, False)]
                        surv_cids = [cid for cid in valid_cids if not node_term_loss.get(cid, False)]
                        if win_cids:
                            # Learner controls internal same-turn node: pick fastest confirmed win!
                            best_wcid = max(
                                win_cids,
                                key=lambda cid: (-int(node_win_steps.get(cid, 0)), int(node_opp_prizes.get(cid, 0))),
                            )
                            node_values[nid] = 1.0
                            node_term_win[nid] = True
                            node_term_loss[nid] = False
                            node_win_steps[nid] = int(node_win_steps.get(best_wcid, 0))
                            node_opp_prizes[nid] = int(node_opp_prizes.get(best_wcid, 0))
                            node_tiebreaks[nid] = float(node_tiebreaks.get(best_wcid, 0.0))
                        elif not surv_cids:
                            node_values[nid] = -1.0
                            node_term_win[nid] = False
                            node_term_loss[nid] = True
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
                            node_values[nid] = float(max(-0.999, min(0.999, v_node)))
                            node_term_win[nid] = False
                            node_term_loss[nid] = False
                            node_tiebreaks[nid] = (
                                max(node_tiebreaks.get(cid, 0.0) for cid in surv_cids)
                                if float(v_node) <= cfg.near_loss_threshold
                                else 0.0
                            )
                    elif len(child_q) == 1:
                        only_cid = valid_cids[0]
                        node_values[nid] = float(node_values[only_cid])
                        node_term_win[nid] = bool(node_term_win.get(only_cid, False))
                        node_term_loss[nid] = bool(node_term_loss.get(only_cid, False))
                        node_win_steps[nid] = int(node_win_steps.get(only_cid, 0))
                        node_opp_prizes[nid] = int(node_opp_prizes.get(only_cid, 0))
                        node_tiebreaks[nid] = float(node_tiebreaks.get(only_cid, 0.0))

            for req_idx, req, kind, branch_mode, _adv, entries, top1_idx, is_ko_promo, plan_only_force, is_num_choice in active_reqs:
                cands = [c for c, _ in entries]
                failed_count = sum(
                    1 for bm in branch_meta.values()
                    if bm['req_idx'] == req_idx and (bm['failed'] or bm['value'] is None)
                )
                q_buckets = {c: [] for c in cands}
                tb_buckets = {c: [] for c in cands}
                win_step_buckets = {c: [] for c in cands}
                opp_prize_buckets = {c: [] for c in cands}
                term_win_counts = {c: 0 for c in cands}
                term_loss_counts = {c: 0 for c in cands}
                empty_search_counts = {c: 0 for c in cands}
                noop_empty_counts = {c: 0 for c in cands}
                shuffled_top_counts = {c: 0 for c in cands}
                for c_idx in cands:
                    for w_idx in range(cfg.worlds):
                        root_nid = (req_idx, w_idx, c_idx)
                        if root_nid in node_values:
                            q_buckets[c_idx].append(float(node_values[root_nid]))
                            tb_buckets[c_idx].append(float(node_tiebreaks.get(root_nid, 0.0)))
                            if root_empty_worlds.get(root_nid, False):
                                empty_search_counts[c_idx] += 1
                            if root_noop_empty_worlds.get(root_nid, False):
                                noop_empty_counts[c_idx] += 1
                            if root_shuffled_top_worlds.get(root_nid, False):
                                shuffled_top_counts[c_idx] += 1
                            if node_term_win.get(root_nid, False):
                                term_win_counts[c_idx] += 1
                                win_step_buckets[c_idx].append(int(node_win_steps.get(root_nid, 0)))
                                opp_prize_buckets[c_idx].append(int(node_opp_prizes.get(root_nid, 0)))
                            if node_term_loss.get(root_nid, False):
                                term_loss_counts[c_idx] += 1

                # Risk-averse CVaR cross-world aggregation: `(1 - alpha)*mean + alpha*min`.
                # Enforce minimum world coverage UNCONDITIONALLY (`len(vs) >= min_req_worlds`),
                # and NEVER let an optimistic `root_value` inflate missing/failed worlds (`fill_v <= 0.0`)!
                root_seat = int(req.packet['player'])
                req_players = ((req.packet.get('observation') or {}).get('state') or {}).get('players') or []
                opp_prizes = (
                    len(req_players[1 - root_seat].get('prizes') or [])
                    if len(req_players) >= 2 and isinstance(req_players[1 - root_seat].get('prizes'), list)
                    else 6
                )
                cvar_a = cfg.endgame_cvar_alpha if opp_prizes <= 2 else cfg.cvar_alpha
                min_req_worlds = max(2, (cfg.worlds + 1) // 2) if cfg.worlds >= 2 else 1
                candidate_q = {}
                for c, vs in q_buckets.items():
                    if len(vs) < min_req_worlds:
                        continue
                    if len(vs) < cfg.worlds:
                        fill_v = min(0.0, float(req.root_value), float(min(vs)))
                        padded = list(vs) + [fill_v] * (cfg.worlds - len(vs))
                    else:
                        padded = vs
                    candidate_q[c] = (1.0 - cvar_a) * (sum(padded) / len(padded)) + cvar_a * min(padded)

                candidate_tb = {
                    c: sum(tbs) / len(tbs)
                    for c, tbs in tb_buckets.items()
                    if c in candidate_q and len(tbs) > 0
                }
                # Only ALL planned worlds succeeding AND terminating in win/loss qualify for Tier 1 / Tier 2!
                term_win_cands = {c for c in candidate_q if term_win_counts[c] == cfg.worlds}
                term_loss_cands = {c for c in candidate_q if term_loss_counts[c] == cfg.worlds}
                # Apply generic avoidable-overkill / saturated-target penalty on non-terminal damage-counter
                # allocation menus (both count menus AND bench target menus; never overrides Tier-1/Tier-2!).
                ok_pens = {}
                if is_num_choice and branch_mode == 'choice_replay' and candidate_q:
                    cat_obj = getattr(self.encoder, 'catalog', None)
                    if _is_damage_counter_target_choice(req.packet):
                        ok_pens = _damage_counter_target_penalties(req.packet, req.tx_root, entries, catalog=cat_obj)
                    else:
                        ok_pens = _numeric_overkill_penalties(req.packet, req.tx_root, entries, catalog=cat_obj)
                    for c_tok, pen_v in ok_pens.items():
                        if c_tok in candidate_q and c_tok not in term_win_cands and c_tok not in term_loss_cands:
                            candidate_q[c_tok] = float(max(-0.999, min(0.999, candidate_q[c_tok] - pen_v)))
                candidate_win_keys = {
                    c: (
                        int(empty_search_counts[c] == 0),
                        -round(sum(win_step_buckets[c]) / len(win_step_buckets[c]), 4),
                        round(sum(opp_prize_buckets[c]) / len(opp_prize_buckets[c]), 4),
                    )
                    for c in term_win_cands
                    if win_step_buckets[c]
                }

                # Temper extreme raw prior dominance when a tactical high-prior bypass, low-prior
                # candidate injection, or all-worlds empty-search / known-topdeck-shuffle flaw is detected
                # on top1 while a clean alternative exists!
                base_skip = cfg.skip_prior_threshold if kind == 'action' else cfg.choice_skip_prior_threshold
                top1_p = float(req.prior_probs[top1_idx]) if top1_idx < len(req.prior_probs) else 0.0
                # Never treat deck-search `finish` / `finishAfter` early-stop tokens as low-prior tactical
                # injections that flatten all choice candidates toward uniform!
                choice_finish_cands = set()
                if kind == 'choice' and req.controller is not None:
                    toks_req, _ = req.controller.menu()
                    for c_i, sem in entries:
                        if isinstance(sem, dict) and sem.get('finishAfter'):
                            choice_finish_cands.add(int(c_i))
                        elif 0 <= int(c_i) < len(toks_req) and toks_req[int(c_i)].kind == 'finish':
                            choice_finish_cands.add(int(c_i))
                has_injected_low = any(
                    c != top1_idx and c not in choice_finish_cands
                    and c < len(req.prior_probs) and float(req.prior_probs[c]) < 0.02
                    for c in candidate_q
                )
                top1_n_valid = len(q_buckets.get(int(top1_idx), []))
                top1_all_empty = (
                    int(top1_idx) in candidate_q
                    and top1_n_valid > 0
                    and empty_search_counts.get(int(top1_idx), 0) == top1_n_valid
                    and any(empty_search_counts.get(c, 0) == 0 for c in candidate_q if c != int(top1_idx))
                )
                top1_all_shuffled_top = (
                    int(top1_idx) in candidate_q
                    and top1_n_valid > 0
                    and shuffled_top_counts.get(int(top1_idx), 0) == top1_n_valid
                    and any(shuffled_top_counts.get(c, 0) == 0 for c in candidate_q if c != int(top1_idx))
                )
                use_forced_mix = (
                    (top1_p >= base_skip)
                    or (top1_p >= 0.50 and has_injected_low)
                    or top1_all_empty
                    or top1_all_shuffled_top
                    or is_num_choice
                    or (branch_mode == 'opp_board' and promote_advance == 'bench_discard')
                )
                if plan_only_force and not top1_all_empty and not top1_all_shuffled_top:
                    # Pure plan-continuity search must NOT give near-zero-prior `end` artificial uniform mass!
                    # (Tier-1 confirmed lethal and Tier-2 forced-loss avoidance still override unconditionally.)
                    use_forced_mix = False
                eff_prior_mix = cfg.forced_prior_mix if use_forced_mix else 1.0
                if top1_all_empty or top1_all_shuffled_top or is_num_choice:
                    # Keep penalties gentle while tempering extreme 99.999% raw prior down to 0.05
                    # so empty searches, topdeck shuffles, and numeric counter splits flip cleanly on Q!
                    eff_prior_mix = min(eff_prior_mix, 0.05)

                mask = np.asarray(req.encoded.mask, dtype=bool)
                top1_failed_coverage = (int(top1_idx) in cands and int(top1_idx) not in candidate_q and not term_win_cands)
                if (len(candidate_q) < 2 and not term_win_cands) or top1_failed_coverage:
                    # Simulation failed to compare >=2 adequately covered candidates (and no all-worlds confirmed win exists)
                    # -> fall back cleanly to raw policy!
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
                        ko_promotion=is_ko_promo,
                        world_agreement=0.0,
                        q_margin=0.0,
                        tiebreak_flip=False,
                        timed_out=bool(req_timed_out.get(req_idx, False)),
                        aborted_splits=int(req_aborted_splits.get(req_idx, 0)),
                    )
                    continue

                # Anti-Winner's-Curse dominance pruning for PURE NO-OP empty searches:
                # Actions that gain 0 cards, discard 0 extra cards (unlike Ultra Ball/Vessel), and don't
                # enable draw-up-to-N hand thinning (e.g. Mew ex Restart) only randomize an unknown deck
                # order; across 3 worlds, RNG shuffle noise can create phantom +0.25 Q gains!
                # Exclude confirmed all-worlds pure no-op empty searches whenever a non-noop alternative
                # exists (preserving any unique confirmed all-worlds win and NEVER boosting unsearched priors!).
                noop_empty_cands = {
                    c for c in candidate_q
                    if len(q_buckets[c]) > 0 and noop_empty_counts.get(c, 0) == len(q_buckets[c])
                }
                non_noop_cands = [c for c in candidate_q if c not in noop_empty_cands]
                eff_prior_probs = np.asarray(req.prior_probs, dtype=np.float64).copy()
                # Fix duplicate-copy prior theft on optional 1-card (`finishAfter=True`) deck searches:
                # When a 2-card pair exists, a `finishAfter=True` branch borrows a 2nd copy's token whose
                # raw prior means "pick this card as card #1", NOT "stop after 1 card and refuse card #2".
                # Scale its prior by `max(finish_prior, 0.08)` and transfer the freed duplicate-copy mass
                # strictly onto the searched 2-card pairs (preferring pairs containing the same cardKey).
                if branch_mode == 'choice_replay' and req.controller is not None and candidate_q:
                    pair_entries = [
                        (int(c_i), sem) for c_i, sem in entries
                        if int(c_i) in candidate_q and isinstance(sem, dict)
                        and not sem.get('finishAfter') and len(sem.get('optionSigs') or []) >= 2
                    ]
                    if pair_entries:
                        toks_fa, _ = req.controller.menu()
                        finish_p = max(
                            (float(req.prior_probs[ti]) for ti, tk in enumerate(toks_fa)
                             if tk.kind == 'finish' and ti < len(req.prior_probs)),
                            default=0.0,
                        )
                        fa_factor = max(finish_p, 0.08)
                        for c_i, sem in entries:
                            ci = int(c_i)
                            if (ci == int(top1_idx) or ci not in candidate_q
                                    or not (isinstance(sem, dict) and sem.get('finishAfter'))
                                    or ci >= len(eff_prior_probs)):
                                continue
                            orig_p = float(eff_prior_probs[ci])
                            capped_p = min(orig_p, max(1e-3, orig_p * fa_factor))
                            freed = orig_p - capped_p
                            if freed <= 1e-12:
                                continue
                            eff_prior_probs[ci] = capped_p
                            fa_key = ((sem.get('optionSigs') or [{}])[-1] or {}).get('cardKey')
                            same_key_pairs = [
                                pi for pi, psem in pair_entries
                                if fa_key and any((s or {}).get('cardKey') == fa_key for s in (psem.get('optionSigs') or []))
                            ]
                            recv_pairs = same_key_pairs or [pi for pi, _ in pair_entries]
                            recv_mass = sum(float(eff_prior_probs[pi]) for pi in recv_pairs if pi < len(eff_prior_probs))
                            for pi in recv_pairs:
                                if pi < len(eff_prior_probs):
                                    share = (float(eff_prior_probs[pi]) / recv_mass) if recv_mass > 1e-12 else (1.0 / len(recv_pairs))
                                    eff_prior_probs[pi] += freed * share
                eff_cand_q = candidate_q
                eff_cand_tb = candidate_tb
                eff_term_win = term_win_cands
                eff_term_loss = term_loss_cands
                eff_win_keys = candidate_win_keys
                # Strictly preserve BOTH Tier-1 confirmed wins AND Tier-2 survival:
                # NEVER prune surviving empty-search actions when every non-noop alternative is a
                # confirmed all-worlds loss (e.g. forcing `end` -> 3/3 defeat)!
                has_surviving_non_noop = any(c not in term_loss_cands for c in non_noop_cands)
                has_surviving_noop = any(c not in term_loss_cands for c in noop_empty_cands)
                prune_noop = (
                    bool(noop_empty_cands)
                    and bool(non_noop_cands)
                    and not (term_win_cands and not (term_win_cands - noop_empty_cands))
                    and (has_surviving_non_noop or not has_surviving_noop)
                )
                if prune_noop:
                    # Transfer pruned no-op prior mass strictly onto `non_noop_cands` so unsearched actions
                    # NEVER receive boosted probability above their original prior!
                    freed_mass = sum(float(eff_prior_probs[c]) for c in noop_empty_cands if c < len(eff_prior_probs))
                    for c in noop_empty_cands:
                        if c < len(eff_prior_probs):
                            eff_prior_probs[c] = 0.0
                    keep_mass = sum(float(eff_prior_probs[c]) for c in non_noop_cands if c < len(eff_prior_probs))
                    for c in non_noop_cands:
                        if c < len(eff_prior_probs):
                            share = (float(eff_prior_probs[c]) / keep_mass) if keep_mass > 1e-12 else (1.0 / len(non_noop_cands))
                            eff_prior_probs[c] += freed_mass * share
                    eff_cand_q = {c: candidate_q[c] for c in non_noop_cands}
                    eff_cand_tb = {c: candidate_tb[c] for c in non_noop_cands if c in candidate_tb}
                    eff_term_win = {c for c in term_win_cands if c in eff_cand_q}
                    eff_term_loss = {c for c in term_loss_cands if c in eff_cand_q}
                    eff_win_keys = {c: candidate_win_keys[c] for c in eff_term_win if c in candidate_win_keys}
                    if int(top1_idx) in noop_empty_cands:
                        # `top1_idx` was already pruned out — do NOT keep the aggressive 0.05 mix
                        # across the surviving normal candidates (e.g. 12% Coin Bonus vs 1% `end`)!
                        new_top_nn = max(non_noop_cands, key=lambda c: (round(float(eff_prior_probs[c]), 6), -c))
                        new_top_shuf = (
                            len(q_buckets.get(new_top_nn, [])) > 0
                            and shuffled_top_counts.get(new_top_nn, 0) == len(q_buckets[new_top_nn])
                            and any(shuffled_top_counts.get(c, 0) == 0 for c in non_noop_cands if c != new_top_nn)
                        )
                        has_low_nn = any(
                            c != new_top_nn and c < len(eff_prior_probs) and float(eff_prior_probs[c]) < 0.02
                            for c in non_noop_cands
                        )
                        eff_prior_mix = 0.05 if new_top_shuf else (cfg.forced_prior_mix if has_low_nn else 1.0)

                # Generic avoidable-overkill dominance pruning for numeric damage-counter allocation:
                # When another unprotected bench target can absorb excess counters, counts with avoidable
                # waste (> minimum waste among searched counts) are strictly dominated — Monte Carlo
                # variance across 3 worlds must not pick 4/5/6 counters on a 30-HP target over 1/2/3!
                # Strictly preserves Tier-1 unique wins, Tier-2 survival, and necessary overkill (ok_pens empty).
                if ok_pens and eff_cand_q:
                    min_ok = min(float(ok_pens.get(c, 0.0)) for c in eff_cand_q)
                    overkill_cands = {c for c in eff_cand_q if float(ok_pens.get(c, 0.0)) > min_ok + 1e-9}
                    non_overkill_cands = [c for c in eff_cand_q if c not in overkill_cands]
                    has_surviving_non_ok = any(c not in eff_term_loss for c in non_overkill_cands)
                    has_surviving_ok = any(c not in eff_term_loss for c in overkill_cands)
                    prune_overkill = (
                        bool(overkill_cands)
                        and bool(non_overkill_cands)
                        and not (eff_term_win and not (eff_term_win - overkill_cands))
                        and (has_surviving_non_ok or not has_surviving_ok)
                    )
                    if prune_overkill:
                        freed_ok = sum(float(eff_prior_probs[c]) for c in overkill_cands if c < len(eff_prior_probs))
                        for c in overkill_cands:
                            if c < len(eff_prior_probs):
                                eff_prior_probs[c] = 0.0
                        keep_ok = sum(float(eff_prior_probs[c]) for c in non_overkill_cands if c < len(eff_prior_probs))
                        for c in non_overkill_cands:
                            if c < len(eff_prior_probs):
                                share = (float(eff_prior_probs[c]) / keep_ok) if keep_ok > 1e-12 else (1.0 / len(non_overkill_cands))
                                eff_prior_probs[c] += freed_ok * share
                        eff_cand_q = {c: eff_cand_q[c] for c in non_overkill_cands}
                        eff_cand_tb = {c: eff_cand_tb[c] for c in non_overkill_cands if c in eff_cand_tb}
                        eff_term_win = {c for c in eff_term_win if c in eff_cand_q}
                        eff_term_loss = {c for c in eff_term_loss if c in eff_cand_q}
                        eff_win_keys = {c: eff_win_keys[c] for c in eff_term_win if c in eff_win_keys}

                best_cand, improved, expected_v, world_agree, q_margin, is_tb_flip = _select_root_decision_from_q(
                    eff_prior_probs,
                    mask,
                    eff_cand_q,
                    eff_cand_tb,
                    int(top1_idx),
                    node_values,
                    req_idx,
                    cfg.worlds,
                    cfg.q_scale,
                    cfg.terminal_progress_tiebreak,
                    cfg.near_loss_threshold,
                    term_win_cands=eff_term_win,
                    term_loss_cands=eff_term_loss,
                    candidate_win_keys=eff_win_keys,
                    node_tiebreaks=node_tiebreaks,
                    forced_prior_mix=eff_prior_mix,
                    return_meta=True,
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

                # Persist remaining optionSigs of a searched multi-pick choice combo (e.g. Secret Box / Ultra Ball
                # 2/3-card discard, or optional 1-card deck search ending with `finishAfter`) so sequential substeps
                # execute the exact winning combination!
                planned_choice_sigs = None
                if branch_mode in ('choice_replay', 'opp_board'):
                    chosen_sem = next((sem for c_i, sem in entries if int(c_i) == int(best_cand)), None)
                    already_len = len(req.controller.selected) if req.controller is not None else 0
                    if isinstance(chosen_sem, dict) and chosen_sem.get('operation') == 'select':
                        opt_sigs = chosen_sem.get('optionSigs') or []
                        if len(opt_sigs) > already_len + 1:
                            planned_choice_sigs = list(opt_sigs[already_len + 1:])
                        elif chosen_sem.get('finishAfter') and len(opt_sigs) == already_len + 1:
                            planned_choice_sigs = [{'kind': 'finish'}]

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
                    ko_promotion=is_ko_promo,
                    planned_next_action_sig=planned_next_sig,
                    planned_choice_option_sigs=planned_choice_sigs,
                    world_agreement=float(world_agree),
                    q_margin=float(q_margin),
                    tiebreak_flip=bool(is_tb_flip),
                    timed_out=bool(req_timed_out.get(req_idx, False)),
                    aborted_splits=int(req_aborted_splits.get(req_idx, 0)),
                )
        finally:
            rel_pending = [(senv, senv.send_release_slots(sids)) for senv, sids in env_slots.values()]
            for senv, rid in rel_pending:
                try:
                    senv.recv(rid)
                except Exception:
                    pass

        elapsed_ms_total = (time.perf_counter() - t_search_start) * 1000.0
        for res in results:
            if res is not None:
                res.elapsed_ms = elapsed_ms_total
        return results

    @staticmethod
    def _update_root_tx_state(bm, prev_pkt, sel_made, after_pkt, *, cards_catalog=None):
        """Track the ENTIRE root action transaction (`engineActionId`) to detect empty searches
        accurately (no false positives on multi-step Arven, no false negatives on Ultra Ball / Crispin)
        and independently detect `knownDeckTop` shuffle loss!"""
        if not bm.get('root_tx_open') or after_pkt is None:
            return
        if prev_pkt is not None and sel_made is not None:
            prev_eid = (prev_pkt.get('info') or {}).get('engineActionId')
            prev_dec = prev_pkt.get('decision') or {}
            if prev_dec.get('kind') == 'choice' and prev_eid == bm.get('root_action_id'):
                ch = prev_dec.get('choice') or {}
                if int(ch.get('min', 0)) == 0 and sel_made.get('operation') == 'select':
                    if len(sel_made.get('ids') or []) == 0:
                        bm['root_tx_saw_empty'] = True
                    else:
                        bm['root_tx_gained'] = True

        after_eid = (after_pkt.get('info') or {}).get('engineActionId')
        after_dec = after_pkt.get('decision') or {}
        if after_dec.get('kind') == 'choice' and after_eid == bm.get('root_action_id'):
            ch = after_dec.get('choice') or {}
            if int(ch.get('min', 0)) == 0 and len(ch.get('options') or []) == 0:
                bm['root_tx_saw_empty'] = True
            return

        # Root action transaction just completed! Finalize empty-search & topdeck-shuffle flags cleanly.
        bm['root_tx_open'] = False
        logs_after = ((after_pkt.get('observation') or {}).get('state') or {}).get('logs') or []
        if logs_after:
            last_txt = logs_after[-1].get('text', '') if isinstance(logs_after[-1], dict) else str(logs_after[-1])
            if any(tok in last_txt for tok in ('检索未选取卡牌', '找到0张卡牌', '展示并加入手牌：0张卡牌', '展示并加入手牌：未选择卡牌')):
                bm['root_tx_saw_empty'] = True
        bm['empty_root_search'] = bool(bm.get('root_tx_saw_empty') and not bm.get('root_tx_gained'))
        if bm['empty_root_search']:
            after_players_e = ((after_pkt.get('observation') or {}).get('state') or {}).get('players') or []
            r_seat_e = int(bm.get('root_seat', 0))
            after_own_e = after_players_e[r_seat_e] if (0 <= r_seat_e < len(after_players_e) and isinstance(after_players_e[r_seat_e], dict)) else {}
            discard_delta = len(after_own_e.get('discard') or []) - int(bm.get('root_before_discard_len', 0) or 0)
            ra_type = bm.get('root_action_type')
            cards_map = (cards_catalog or {}).get('cards') if isinstance(cards_catalog, dict) else None
            live_hand_draw = (
                ra_type == 'play'
                and _has_live_hand_size_draw_candidate(after_pkt, after_own_e, cards_map)
            )
            bm['pure_noop_empty'] = bool(
                (ra_type in ('ability', 'stadium') and discard_delta <= 0)
                or (ra_type == 'play' and discard_delta <= 1 and not live_hand_draw)
            )
        if int(bm.get('root_before_known_top_len', 0) or 0) > 0:
            after_obs = after_pkt.get('observation') or {}
            after_kt = after_obs.get('knownDeckTop') or {}
            last_chg = after_kt.get('lastChange') or {}
            if last_chg.get('type') == 'shuffled' and int(last_chg.get('knownCardsInvalidated', 0) or 0) > 0:
                before_kt_keys = bm.get('root_before_known_top_keys')
                if before_kt_keys:
                    after_kt_keys = Counter(
                        c.get('key') for c in (after_kt.get('cards') or [])
                        if isinstance(c, dict) and c.get('key')
                    )
                    after_players = (after_obs.get('state') or {}).get('players') or []
                    r_seat = int(bm.get('root_seat', 0))
                    after_own = after_players[r_seat] if (0 <= r_seat < len(after_players) and isinstance(after_players[r_seat], dict)) else {}
                    before_zone = bm.get('root_before_zone_keys') or Counter()
                    after_zone = _own_visible_zone_keys(after_own)
                    # Only penalize when at least one PRE-ACTION known topdeck card was actually lost
                    # (neither kept on top of deck nor acquired into hand/board — e.g. Pokegear 3.0
                    # successfully grabbing topdecked Boss then shuffling the other 6 cards is NOT penalized!).
                    lost_any = False
                    for k, need_cnt in before_kt_keys.items():
                        gained = max(0, after_zone.get(k, 0) - before_zone.get(k, 0))
                        if after_kt_keys.get(k, 0) + gained < need_cnt:
                            lost_any = True
                            break
                    if lost_any:
                        bm['shuffled_known_top'] = True
                else:
                    bm['shuffled_known_top'] = True

    def _check_branch_terminal_or_horizon(self, bm):
        pkt = bm['packet']
        if pkt is None:
            bm['done'] = True
            return
        if pkt.get('terminated'):
            base_r = float(pkt['rewards'][bm['root_seat']])
            # Primary terminal value stays strictly exact (+1.0 win / -1.0 loss / 0.0 tie)!
            bm['value'] = float(base_r)
            bm['is_terminal_win'] = bool(base_r > 0.5)
            bm['is_terminal_loss'] = bool(base_r < -0.5)
            bm['win_steps'] = int(bm.get('steps', 0) or 0)
            players = ((pkt.get('observation') or {}).get('state') or {}).get('players') or []
            bm['opp_prizes_left'] = (
                len(players[1 - bm['root_seat']].get('prizes') or [])
                if len(players) >= 2 and isinstance(players[1 - bm['root_seat']].get('prizes'), list)
                else 0
            )
            bm['terminal_tiebreak'] = _terminal_progress_score(pkt, bm['root_seat'], base_r, steps=bm.get('steps', 0))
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
            elif cfg.turn_horizon % 2 == 1:
                # Odd horizon (e.g. 3 = own T + opp T+1 + own T+2 -> stop at start of opp T+3;
                # on opp-turn KO promotion root T_opp, own T+1 + opp T+2 + own T+3 -> stop at opp T+4).
                if cur_turn >= bm['root_turn'] + cfg.turn_horizon and cur_actor != bm['root_seat']:
                    bm['done'] = True
                elif cur_turn > bm['root_turn'] + cfg.turn_horizon:
                    bm['done'] = True
            else:
                # Even horizon (e.g. 2 = own T + opp T+1 -> stop at start of own T+2;
                # on opp-turn KO promotion root T_opp, own T+1 + opp T+2 -> stop at own T+3).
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
