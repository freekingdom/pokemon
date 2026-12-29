"""Encoder v9: 56-Entity, Strictly Cheat-Free Feature Encoder for PTCG AI v2.

Composes the frozen `Encoder(catalog, encoder_version=8)` without touching any byte of
`training/rl/encoding.py`, so all v1 (`v8`) checkpoints and fingerprints remain 100% intact.

Exact v9 additions over v8 (zero card-name hardcoding, zero hidden-zone leakage):
  - `static`:     `+3` dims (`max_evo_stage/2`, `can_evolve_to_stage2`, `requires_stage2_effect`)
  - `board`:      `119 -> 124` (`+5` dynamic evolutionary-potential dims)
  - `bags`:       `8 -> 10` bags (`bags[8] = own_gained_this_turn`, `bags[9] = opp_known_hand`)
  - `own_deck_struct`: `6` dims enhancing `bags[3]` in-place (Innovation 1a; zero duplicate entity!)
  - `global`:     `47 -> 55` (`+8` unique dims; lawful unseen-zone resource ratios NEVER read `own.deck`)
  - `candidates`: `720 -> 726` (`+6` dynamic tactical-semantic dims, instance-level gained-this-turn)
  - `hand_cards`: `12` individual hand entity slots (`card_id` + 4 scalars)
  - `opp_revealed_archetype`: persistent legally observed opponent card-key set (Innovation 1b)
  - `own_prize_known_mask` (M) + `own_prize_exact_counts` (C): dual-channel legal Prize-Check
    entity distinguishing "unknown (0,0)" from "confirmed 0 (1,0)" and "confirmed n (1,n)" (Innovation 2a)

Total entities in v2 attention backbone:
  1 global + 18 board + 10 bags + 12 hand + 1 pending + 12 history + 1 opp_archetype + 1 prize_check = 56.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from training.rl.encoding import Encoder, KINDS, TYPES
from training.v2.public_memory import PublicMemoryTracker, _count_public_cards

ENCODER_V9_VERSION = 9
HAND_ENTITY_SLOTS = 12
HAND_FEATURE_DIM = 4
OWN_DECK_STRUCT_DIM = 6
STATIC_V9_EXTRA_DIM = 3
BOARD_V9_EXTRA_DIM = 5
GLOBAL_V9_EXTRA_DIM = 8
CANDIDATE_V9_EXTRA_DIM = 6
NUM_BAGS_V9 = 10


def _compute_evolution_tables(cards: dict) -> tuple[dict[str, int], dict[str, set[str]], dict[str, set[str]]]:
    """Derive exact evolution chains purely from catalog `from` & `name` fields (zero card-name rules)."""
    name_to_keys: dict[str, list[str]] = {}
    for k, c in cards.items():
        if (c or {}).get('kind') == 'pokemon' and c.get('name'):
            name_to_keys.setdefault(str(c['name']), []).append(k)

    # direct_evos[key] = set of cardKeys that evolve directly from `cards[key].name`
    direct_evos: dict[str, set[str]] = {k: set() for k in cards}
    by_from: dict[str, list[str]] = {}
    for k, c in cards.items():
        if (c or {}).get('kind') == 'pokemon' and c.get('from'):
            by_from.setdefault(str(c['from']), []).append(k)

    for k, c in cards.items():
        if (c or {}).get('kind') != 'pokemon':
            continue
        nm = str(c.get('name') or '')
        for ek in by_from.get(nm, ()):
            direct_evos[k].add(ek)

    # stage2_evos[basic_key] = set of stage-2 cardKeys reachable in 2 hops
    stage2_evos: dict[str, set[str]] = {k: set() for k in cards}
    max_stage: dict[str, int] = {}
    for k, c in cards.items():
        if (c or {}).get('kind') != 'pokemon':
            max_stage[k] = 0
            continue
        cur_s = int(c.get('stage', 0) or 0)
        best = cur_s
        for e1 in direct_evos[k]:
            s1 = int((cards.get(e1) or {}).get('stage', cur_s + 1) or (cur_s + 1))
            if s1 > best:
                best = s1
            for e2 in direct_evos.get(e1, ()):
                s2 = int((cards.get(e2) or {}).get('stage', s1 + 1) or (s1 + 1))
                if s2 > best:
                    best = s2
                if cur_s == 0 and s2 >= 2:
                    stage2_evos[k].add(e2)
        max_stage[k] = min(2, best)
    return max_stage, direct_evos, stage2_evos


def _is_stage2_conditional_card(cdef: dict) -> bool:
    """Explicit catalog metadata check (never guesses by card key)."""
    if not isinstance(cdef, dict):
        return False
    if cdef.get('requiresStage2') or cdef.get('stage2Only'):
        return True
    txt = str(cdef.get('text') or '')
    return '2阶进化' in txt or '2阶' in txt


def _is_rare_candy_card(cdef: dict) -> bool:
    if not isinstance(cdef, dict) or cdef.get('kind') != 'item':
        return False
    txt = str(cdef.get('text') or '')
    return ('2阶进化' in txt and '跳过' in txt) or cdef.get('effect') == 'candy'


def _is_search_item_card(cdef: dict) -> bool:
    if not isinstance(cdef, dict) or cdef.get('kind') != 'item':
        return False
    txt = str(cdef.get('text') or '')
    return ('牌库' in txt) and ('选择' in txt or '找到' in txt)


def _is_hand_reset_supporter(cdef: dict) -> bool:
    if not isinstance(cdef, dict) or cdef.get('kind') != 'supporter':
        return False
    txt = str(cdef.get('text') or '')
    return any(tok in txt for tok in ('所有手牌', '全部手牌', '手牌反面朝上重洗', '手牌放回牌库', '手牌全部丢弃'))


def _is_hand_entry_ability(cdef: dict) -> bool:
    if not isinstance(cdef, dict) or cdef.get('kind') != 'pokemon':
        return False
    ab = cdef.get('ability')
    if not isinstance(ab, dict):
        return False
    if ab.get('effect') == 'entry':
        return True
    txt = str(ab.get('text') or '')
    return ('从手牌' in txt and '备战区' in txt)


def _is_low_cost_high_dmg_basic(cdef: dict, opp_prizes_taken: int) -> bool:
    if not isinstance(cdef, dict) or cdef.get('kind') != 'pokemon' or int(cdef.get('stage', 1) or 0) != 0:
        return False
    ab_txt = str(((cdef.get('ability') or {}) if isinstance(cdef.get('ability'), dict) else {}).get('text') or '')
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
            return True
    return False


@dataclass
class EncodedV9:
    board_cards: np.ndarray              # [18] int64
    board_tools: np.ndarray              # [18] int64
    board_energy: np.ndarray             # [18, V] float32 (raw counts / 1.0, exact v8 contract)
    board: np.ndarray                    # [18, board_dim] float32
    bags: np.ndarray                     # [10, V] float32
    own_deck_struct: np.ndarray          # [6] float32 (Innovation 1a, in-place on bags[3])
    global_features: np.ndarray          # [55] float32
    context: int
    candidate_cards: np.ndarray          # [K, 3] int64
    candidates: np.ndarray               # [K, candidate_dim] float32
    mask: np.ndarray                     # [K] bool
    recent_cards: np.ndarray             # [12, 2] int64
    recent_features: np.ndarray          # [12, HISTORY_DIM] float32
    pending_cards: np.ndarray            # [3] int64
    pending_features: np.ndarray         # [PENDING_DIM] float32
    candidate_modes: np.ndarray          # [K] int64
    hand_cards: np.ndarray               # [12] int64
    hand_features: np.ndarray            # [12, 4] float32
    opp_revealed_archetype: np.ndarray   # [V] float32 (Innovation 1b, binary {0, 1})
    own_prize_known_mask: np.ndarray     # [V] float32 (Innovation 2a channel M: {0, 1})
    own_prize_exact_counts: np.ndarray   # [V] float32 (Innovation 2a channel C: count / 6.0)


class EncoderV9:
    """56-entity strictly cheat-free encoder composing frozen `Encoder` (v8)."""

    def __init__(self, catalog: dict):
        self.v8 = Encoder(catalog, encoder_version=8)
        self.encoder_version = ENCODER_V9_VERSION
        self.legacy = False
        self.catalog = catalog
        self.cards = catalog.get('cards') or {}
        self.keys = list(self.v8.keys)
        self.num_cards = len(self.keys)
        self.ids = dict(self.v8.ids)
        self.max_attacks = self.v8.max_attacks

        self.max_evo_stage, self.direct_evos, self.stage2_evos = _compute_evolution_tables(self.cards)
        self._candy_keys = frozenset(k for k, c in self.cards.items() if _is_rare_candy_card(c))
        self._search_item_keys = frozenset(k for k, c in self.cards.items() if _is_search_item_card(c))
        self._hand_reset_keys = frozenset(k for k, c in self.cards.items() if _is_hand_reset_supporter(c))

        # Static table: v8 static + 3 evolution/rule-metadata columns
        v8_static = self.v8.static
        extra_static = np.zeros((len(self.keys), STATIC_V9_EXTRA_DIM), dtype=np.float32)
        for k, c in self.cards.items():
            idx = self.ids[k]
            ms = self.max_evo_stage.get(k, 0)
            extra_static[idx, 0] = ms / 2.0
            extra_static[idx, 1] = float(ms >= 2)
            extra_static[idx, 2] = float(_is_stage2_conditional_card(c))
        self.static = np.concatenate([v8_static, extra_static], axis=1).astype(np.float32)

        self.board_dim = self.v8.board_dim + BOARD_V9_EXTRA_DIM
        self.global_dim = self.v8.global_dim + GLOBAL_V9_EXTRA_DIM
        self.candidate_dim = self.v8.candidate_dim + CANDIDATE_V9_EXTRA_DIM
        self.num_bags = NUM_BAGS_V9
        self.hand_slots = HAND_ENTITY_SLOTS
        self.hand_feature_dim = HAND_FEATURE_DIM
        self.own_deck_struct_dim = OWN_DECK_STRUCT_DIM

        code = hashlib.sha256()
        code.update(self.v8.metadata['encoderCode'].encode('utf8'))
        for p in (Path(__file__), Path(__file__).with_name('public_memory.py')):
            code.update(p.read_bytes())
        self.metadata = {
            'encoderVersion': self.encoder_version,
            'rulesFingerprint': catalog['rulesFingerprint'],
            'keys': self.keys,
            'maxAttacks': self.max_attacks,
            'staticDim': int(self.static.shape[1]),
            'boardDim': self.board_dim,
            'globalDim': self.global_dim,
            'candidateDim': self.candidate_dim,
            'numBags': self.num_bags,
            'handSlots': self.hand_slots,
            'handFeatureDim': self.hand_feature_dim,
            'ownDeckStructDim': self.own_deck_struct_dim,
            'historyLength': self.v8.metadata['historyLength'],
            'creditAssignment': 'joint_engine_actions_v2',
            'encoderCode': code.hexdigest(),
        }
        self.metadata['layoutFingerprint'] = hashlib.sha256(
            json.dumps(self.metadata, sort_keys=True).encode('utf8')
        ).hexdigest()

    def key(self, card) -> int:
        return self.v8.key(card)

    def static_column_keys(self) -> list[tuple[str, str | int]]:
        """Semantic column identifiers for lossless additive card-pool migration."""
        cards_vals = self.cards.values()
        attacks = sorted({a.get('effect', '') for c in cards_vals for a in (c.get('attacks') or [])})
        abilities = sorted({(c.get('ability') or {}).get('effect', '') for c in cards_vals})
        cols = (
            [('base', i) for i in range(len(KINDS) + len(TYPES) + 10)]
            + [('attack', x) for x in attacks]
            + [('ability', x) for x in abilities]
            + [('damage_cost', i) for i in range(1 + len(TYPES))]
            + [('v9_evo', 'max_stage'), ('v9_evo', 'stage2_line'), ('v9_evo', 'requires_stage2')]
        )
        if len(cols) != self.static.shape[1]:
            raise ValueError(f'static_column_keys mismatch: {len(cols)} != {self.static.shape[1]}')
        return cols

    def _compute_own_deck_struct(self, deck_list: dict[str, int] | None) -> np.ndarray:
        """Innovation 1a: 6-dim structured composition stats for `bags[3]` strictly from catalog."""
        out = np.zeros(OWN_DECK_STRUCT_DIM, dtype=np.float32)
        if not deck_list:
            return out
        total = max(1.0, float(sum(int(v) for v in deck_list.values() if int(v) > 0)))
        for k, raw_cnt in deck_list.items():
            cnt = int(raw_cnt)
            if cnt <= 0:
                continue
            c = self.cards.get(k) or {}
            kind = c.get('kind')
            if kind == 'pokemon':
                st = int(c.get('stage', 0) or 0)
                if st == 0:
                    out[0] += cnt
                elif st == 1:
                    out[1] += cnt
                else:
                    out[2] += cnt
                if c.get('ex') or c.get('ruleBox'):
                    out[3] += cnt
            elif kind == 'energy':
                if c.get('basic'):
                    out[4] += cnt
                else:
                    out[5] += cnt
        out /= total
        return out

    def encode(
        self,
        packet: dict,
        controller=None,
        history=None,
        memory: PublicMemoryTracker | None = None,
    ) -> EncodedV9:
        base = self.v8.encode(packet, controller=controller, history=history)
        state = packet['observation']['state']
        seat = int(packet['player'])
        own = state['players'][seat]
        other = state['players'][1 - seat]
        turn = int(state.get('turn', 0) or 0)
        num_keys = len(self.keys)

        own_deck_list = own.get('deckList') if isinstance(own.get('deckList'), dict) else (
            memory.own_deck_list if memory is not None else None
        )
        own_deck_keys = {k for k, v in (own_deck_list or {}).items() if int(v) > 0}
        own_hand = [c for c in (own.get('hand') or []) if isinstance(c, dict) and not c.get('hidden') and c.get('key')]
        own_hand_keys = {c['key'] for c in own_hand}
        has_candy = any(k in self._candy_keys for k in own_hand_keys)

        gained_ids = dict(memory.own_gained_this_turn_ids) if memory is not None else {}
        known_opp_hand = dict(memory.known_opp_hand) if memory is not None else {}
        revealed_opp_keys = set(memory.revealed_opp_keys) if memory is not None else set()
        own_prize_exact = dict(memory.own_prize_exact) if memory is not None else {}

        # Always include currently public opponent board/discard in `revealed_opp_keys` even without memory tracker
        cur_opp_public = _count_public_cards(state, 1 - seat)
        revealed_opp_keys.update(cur_opp_public.keys())
        revealed_opp_keys.update(known_opp_hand.keys())

        # 1. Board +5 dynamic evolution potential dims -> [18, 124]
        board_extra = np.zeros((18, BOARD_V9_EXTRA_DIM), dtype=np.float32)
        own_board_direct_evo_keys: set[str] = set()
        for side, p in enumerate((own, other)):
            if side == 1 and state.get('phase') == 'setup':
                continue
            for slot, mon in enumerate([p.get('active')] + list(p.get('bench') or [])):
                if not isinstance(mon, dict):
                    continue
                row = side * 9 + slot
                top_c = (mon.get('stack') or [{}])[-1]
                ck = top_c.get('key')
                if not ck or ck not in self.cards:
                    continue
                ms = self.max_evo_stage.get(ck, 0)
                cur_s = int((self.cards[ck] or {}).get('stage', 0) or 0)
                d_evos = self.direct_evos.get(ck, set())
                s2_evos = self.stage2_evos.get(ck, set())
                board_extra[row, 0] = ms / 2.0
                if side == 0:
                    own_board_direct_evo_keys.update(d_evos)
                    board_extra[row, 1] = float(bool(d_evos & own_deck_keys) or bool(s2_evos & own_deck_keys))
                    board_extra[row, 2] = float(bool(d_evos & own_hand_keys))
                    board_extra[row, 3] = float(cur_s == 0 and has_candy and bool(s2_evos & own_hand_keys))
                    born_earlier = int(mon.get('born', turn) if mon.get('born') is not None else turn) < turn
                    board_extra[row, 4] = float(born_earlier and ms > cur_s)
        board_v9 = np.concatenate([base.board, board_extra], axis=1).astype(np.float32)

        # 2. Bags 8 -> 10 (`bags[8]` = own_gained_this_turn, `bags[9]` = opp_known_hand)
        bags_v9 = np.zeros((NUM_BAGS_V9, num_keys), dtype=np.float32)
        bags_v9[:8] = base.bags
        for cid, ck in gained_ids.items():
            if ck in self.ids:
                bags_v9[8, self.ids[ck]] += 1.0 / 60.0
        for ck, cnt in known_opp_hand.items():
            if ck in self.ids and cnt > 0:
                bags_v9[9, self.ids[ck]] += float(cnt) / 60.0

        # 3. Innovation 1a: in-place 6-dim structured deck composition on bags[3]
        own_deck_struct = self._compute_own_deck_struct(own_deck_list)

        # 4. Global 47 -> 55 (+8 strictly unique & cheat-free dims!)
        #    Lawful remaining unseen-zone counts = deckList - public_own - legally_confirmed_prized.
        #    NEVER reads hidden `own.deck` card keys!
        global_extra = np.zeros(GLOBAL_V9_EXTRA_DIM, dtype=np.float32)
        opp_hand_len = len(other.get('hand') or [])
        global_extra[0] = min(1.0, float(sum(known_opp_hand.values())) / max(1.0, float(opp_hand_len)))
        global_extra[1] = min(1.0, float(len(gained_ids)) / 10.0)
        if own_deck_list:
            public_own = _count_public_cards(state, seat)
            rem_total = 0.0
            r_basic_e = r_spec_e = r_evo = r_supp = r_search = 0.0
            for k, total_k in own_deck_list.items():
                unseen = max(0, int(total_k) - public_own.get(k, 0))
                if k in own_prize_exact:
                    unseen = max(0, unseen - int(own_prize_exact[k]))
                if unseen <= 0:
                    continue
                rem_total += unseen
                c = self.cards.get(k) or {}
                kind = c.get('kind')
                if kind == 'energy':
                    if c.get('basic'):
                        r_basic_e += unseen
                    else:
                        r_spec_e += unseen
                elif kind == 'pokemon' and int(c.get('stage', 0) or 0) >= 1:
                    r_evo += unseen
                elif kind == 'supporter':
                    r_supp += unseen
                elif k in self._search_item_keys:
                    r_search += unseen
            denom = max(1.0, rem_total)
            global_extra[2] = r_basic_e / denom
            global_extra[3] = r_spec_e / denom
            global_extra[4] = r_evo / denom
            global_extra[5] = r_supp / denom
            global_extra[6] = r_search / denom
        own_prizes_len = len(own.get('prizes') or [])
        opp_prizes_len = len(other.get('prizes') or [])
        global_extra[7] = (opp_prizes_len - own_prizes_len) / 6.0
        global_v9 = np.concatenate([base.global_features, global_extra], axis=0).astype(np.float32)

        # 5. Hand entity slots (up to 12 distinct card keys with 4 scalars each)
        d = packet.get('decision') or {}
        playable_hand_keys: set[str] = set()
        if d.get('kind') == 'action':
            for cand in (d.get('candidates') or []):
                a = cand.get('action') or {}
                if a.get('type') == 'play':
                    ck = (cand.get('features') or {}).get('cardKey')
                    if ck:
                        playable_hand_keys.add(ck)
        hand_counts: dict[str, int] = {}
        hand_has_gained: dict[str, bool] = {}
        for c in own_hand:
            ck = c['key']
            hand_counts[ck] = hand_counts.get(ck, 0) + 1
            if str(c.get('id') or '') in gained_ids:
                hand_has_gained[ck] = True
        sorted_hand_keys = sorted(
            hand_counts.keys(),
            key=lambda k: (
                0 if hand_has_gained.get(k) else 1,
                0 if k in playable_hand_keys else 1,
                0 if k in own_board_direct_evo_keys else 1,
                k,
            ),
        )[:HAND_ENTITY_SLOTS]
        hand_cards = np.zeros(HAND_ENTITY_SLOTS, dtype=np.int64)
        hand_features = np.zeros((HAND_ENTITY_SLOTS, HAND_FEATURE_DIM), dtype=np.float32)
        for i, ck in enumerate(sorted_hand_keys):
            if ck in self.ids:
                hand_cards[i] = self.ids[ck]
                hand_features[i, 0] = min(1.0, hand_counts[ck] / 4.0)
                hand_features[i, 1] = float(hand_has_gained.get(ck, False))
                hand_features[i, 2] = float(ck in playable_hand_keys)
                hand_features[i, 3] = float(ck in own_board_direct_evo_keys)

        # 6. Candidates 720 -> 726 (+6 dynamic tactical-semantic dims)
        num_cands = base.candidates.shape[0]
        cand_extra = np.zeros((num_cands, CANDIDATE_V9_EXTRA_DIM), dtype=np.float32)
        opp_prizes_taken = max(0, 6 - opp_prizes_len)
        gained_cnt_norm = min(1.0, len(gained_ids) / 4.0)
        if d.get('kind') == 'action':
            cands = d.get('candidates') or []
            for i, cand in enumerate(cands[:num_cands]):
                a = cand.get('action') or {}
                aid = str(a.get('id') or '')
                ck = (cand.get('features') or {}).get('cardKey')
                cdef = self.cards.get(ck) if ck else None
                if aid and aid in gained_ids:
                    cand_extra[i, 2] = 1.0
                if a.get('type') == 'play' and ck in self._hand_reset_keys:
                    cand_extra[i, 3] = gained_cnt_norm
                if cdef is not None:
                    cand_extra[i, 4] = float(_is_low_cost_high_dmg_basic(cdef, opp_prizes_taken))
                    cand_extra[i, 5] = float(_is_hand_entry_ability(cdef))
        elif d.get('kind') == 'choice':
            ch = d.get('choice') or {}
            opts = ch.get('options') or []
            title = str(ch.get('title') or '')
            is_discard_choice = ('弃' in title or '丢弃' in title)
            toks, _ = controller.menu() if controller is not None else ([], None)
            for i in range(min(num_cands, len(toks))):
                tk = toks[i]
                if tk.kind != 'option' or not (0 <= tk.index < len(opts)):
                    continue
                opt = opts[tk.index] or {}
                mon = opt.get('mon')
                card = opt.get('card')
                if isinstance(mon, dict):
                    mtop = (mon.get('stack') or [{}])[-1]
                    mk = mtop.get('key')
                    if mk in self.cards:
                        ms = self.max_evo_stage.get(mk, 0)
                        cur_s = int((self.cards[mk] or {}).get('stage', 0) or 0)
                        cand_extra[i, 0] = float(ms >= 2)
                        cand_extra[i, 1] = float(cur_s == 0 and ms == 0 and int(mon.get('damage', 0) or 0) == 0)
                if isinstance(card, dict) and not card.get('hidden'):
                    ck = card.get('key')
                    cid = str(card.get('id') or '')
                    cdef = self.cards.get(ck) if ck else None
                    is_gained = bool(cid and cid in gained_ids)
                    cand_extra[i, 2] = float(is_gained)
                    if is_discard_choice and is_gained:
                        cand_extra[i, 3] = 0.25
                    if cdef is not None:
                        cand_extra[i, 4] = float(_is_low_cost_high_dmg_basic(cdef, opp_prizes_taken))
                        cand_extra[i, 5] = float(_is_hand_entry_ability(cdef))
        candidates_v9 = np.concatenate([base.candidates, cand_extra], axis=1).astype(np.float32)

        # 7. Innovation 1b: persistent legally revealed opponent archetype vector (binary {0, 1})
        opp_arch = np.zeros(num_keys, dtype=np.float32)
        for ck in revealed_opp_keys:
            if ck in self.ids:
                opp_arch[self.ids[ck]] = 1.0

        # 8. Innovation 2a: dual-channel legal Prize-Check [M, C]
        prize_mask = np.zeros(num_keys, dtype=np.float32)
        prize_counts = np.zeros(num_keys, dtype=np.float32)
        for ck, exact_cnt in own_prize_exact.items():
            if ck in self.ids:
                idx = self.ids[ck]
                prize_mask[idx] = 1.0
                prize_counts[idx] = max(0.0, float(exact_cnt)) / 6.0

        return EncodedV9(
            board_cards=base.board_cards,
            board_tools=base.board_tools,
            board_energy=base.board_energy,
            board=board_v9,
            bags=bags_v9,
            own_deck_struct=own_deck_struct,
            global_features=global_v9,
            context=base.context,
            candidate_cards=base.candidate_cards,
            candidates=candidates_v9,
            mask=base.mask,
            recent_cards=base.recent_cards,
            recent_features=base.recent_features,
            pending_cards=base.pending_cards,
            pending_features=base.pending_features,
            candidate_modes=base.candidate_modes,
            hand_cards=hand_cards,
            hand_features=hand_features,
            opp_revealed_archetype=opp_arch,
            own_prize_known_mask=prize_mask,
            own_prize_exact_counts=prize_counts,
        )


def pack_encoded_v9(enc: EncodedV9) -> dict:
    """Compact `uint8`-backed disk representation (~75% smaller for 450-card datasets!)."""
    int_bag_rows = (0, 1, 2, 3, 4, 6, 8, 9)
    bags_int_u8 = np.rint(enc.bags[list(int_bag_rows)] * 60.0).clip(0, 255).astype(np.uint8)
    bags_pos_f16 = enc.bags[[5, 7]].astype(np.float16)
    return {
        'v': ENCODER_V9_VERSION,
        'board_cards': enc.board_cards.astype(np.int16),
        'board_tools': enc.board_tools.astype(np.int16),
        'board_energy_u8': np.rint(enc.board_energy * 10.0).clip(0, 255).astype(np.uint8),
        'board': enc.board.astype(np.float16),
        'bags_int_u8': bags_int_u8,
        'bags_pos_f16': bags_pos_f16,
        'own_deck_struct': enc.own_deck_struct.astype(np.float16),
        'global_features': enc.global_features.astype(np.float32),
        'context': int(enc.context),
        'candidate_cards': enc.candidate_cards.astype(np.int16),
        'candidates': enc.candidates.astype(np.float16),
        'mask': enc.mask.astype(np.bool_),
        'recent_cards': enc.recent_cards.astype(np.int16),
        'recent_features': enc.recent_features.astype(np.float16),
        'pending_cards': enc.pending_cards.astype(np.int16),
        'pending_features': enc.pending_features.astype(np.float16),
        'candidate_modes': enc.candidate_modes.astype(np.int16),
        'hand_cards': enc.hand_cards.astype(np.int16),
        'hand_features': enc.hand_features.astype(np.float16),
        'opp_arch_u8': (enc.opp_revealed_archetype > 0.5).astype(np.uint8),
        'prize_m_u8': (enc.own_prize_known_mask > 0.5).astype(np.uint8),
        'prize_c_u8': np.rint(enc.own_prize_exact_counts * 6.0).clip(0, 6).astype(np.uint8),
    }


def unpack_encoded_v9(packed: dict) -> EncodedV9:
    """Restore `EncodedV9` from compact `uint8` representation cleanly to FP32 tensors."""
    num_keys = packed['board_energy_u8'].shape[1]
    bags = np.zeros((NUM_BAGS_V9, num_keys), dtype=np.float32)
    int_bag_rows = (0, 1, 2, 3, 4, 6, 8, 9)
    bags[list(int_bag_rows)] = packed['bags_int_u8'].astype(np.float32) / 60.0
    bags[[5, 7]] = packed['bags_pos_f16'].astype(np.float32)
    return EncodedV9(
        board_cards=packed['board_cards'].astype(np.int64),
        board_tools=packed['board_tools'].astype(np.int64),
        board_energy=packed['board_energy_u8'].astype(np.float32) / 10.0,
        board=packed['board'].astype(np.float32),
        bags=bags,
        own_deck_struct=packed['own_deck_struct'].astype(np.float32),
        global_features=packed['global_features'].astype(np.float32),
        context=int(packed['context']),
        candidate_cards=packed['candidate_cards'].astype(np.int64),
        candidates=packed['candidates'].astype(np.float32),
        mask=packed['mask'].astype(np.bool_),
        recent_cards=packed['recent_cards'].astype(np.int64),
        recent_features=packed['recent_features'].astype(np.float32),
        pending_cards=packed['pending_cards'].astype(np.int64),
        pending_features=packed['pending_features'].astype(np.float32),
        candidate_modes=packed['candidate_modes'].astype(np.int64),
        hand_cards=packed['hand_cards'].astype(np.int64),
        hand_features=packed['hand_features'].astype(np.float32),
        opp_revealed_archetype=packed['opp_arch_u8'].astype(np.float32),
        own_prize_known_mask=packed['prize_m_u8'].astype(np.float32),
        own_prize_exact_counts=packed['prize_c_u8'].astype(np.float32) / 6.0,
    )


def collate_v9(items: list[EncodedV9], device) -> dict[str, torch.Tensor]:
    """Collate a list of `EncodedV9` into a GPU/CPU tensor dict with dynamic candidate padding."""
    bsz = len(items)
    max_k = max(int(x.candidates.shape[0]) for x in items)
    cand_dim = items[0].candidates.shape[1]
    cand_cards = np.zeros((bsz, max_k, 3), dtype=np.int64)
    cands = np.zeros((bsz, max_k, cand_dim), dtype=np.float32)
    mask = np.zeros((bsz, max_k), dtype=np.bool_)
    cand_modes = np.zeros((bsz, max_k), dtype=np.int64)
    for i, x in enumerate(items):
        k = x.candidates.shape[0]
        cand_cards[i, :k] = x.candidate_cards
        cands[i, :k] = x.candidates
        mask[i, :k] = x.mask
        cand_modes[i, :k] = x.candidate_modes

    return {
        'board_cards': torch.as_tensor(np.stack([x.board_cards for x in items]), dtype=torch.long, device=device),
        'board_tools': torch.as_tensor(np.stack([x.board_tools for x in items]), dtype=torch.long, device=device),
        'board_energy': torch.as_tensor(np.stack([x.board_energy for x in items]), dtype=torch.float32, device=device),
        'board': torch.as_tensor(np.stack([x.board for x in items]), dtype=torch.float32, device=device),
        'bags': torch.as_tensor(np.stack([x.bags for x in items]), dtype=torch.float32, device=device),
        'own_deck_struct': torch.as_tensor(np.stack([x.own_deck_struct for x in items]), dtype=torch.float32, device=device),
        'global_features': torch.as_tensor(np.stack([x.global_features for x in items]), dtype=torch.float32, device=device),
        'context': torch.as_tensor([x.context for x in items], dtype=torch.long, device=device),
        'candidate_cards': torch.as_tensor(cand_cards, dtype=torch.long, device=device),
        'candidates': torch.as_tensor(cands, dtype=torch.float32, device=device),
        'mask': torch.as_tensor(mask, dtype=torch.bool, device=device),
        'recent_cards': torch.as_tensor(np.stack([x.recent_cards for x in items]), dtype=torch.long, device=device),
        'recent_features': torch.as_tensor(np.stack([x.recent_features for x in items]), dtype=torch.float32, device=device),
        'pending_cards': torch.as_tensor(np.stack([x.pending_cards for x in items]), dtype=torch.long, device=device),
        'pending_features': torch.as_tensor(np.stack([x.pending_features for x in items]), dtype=torch.float32, device=device),
        'candidate_modes': torch.as_tensor(cand_modes, dtype=torch.long, device=device),
        'hand_cards': torch.as_tensor(np.stack([x.hand_cards for x in items]), dtype=torch.long, device=device),
        'hand_features': torch.as_tensor(np.stack([x.hand_features for x in items]), dtype=torch.float32, device=device),
        'opp_revealed_archetype': torch.as_tensor(np.stack([x.opp_revealed_archetype for x in items]), dtype=torch.float32, device=device),
        'own_prize_known_mask': torch.as_tensor(np.stack([x.own_prize_known_mask for x in items]), dtype=torch.float32, device=device),
        'own_prize_exact_counts': torch.as_tensor(np.stack([x.own_prize_exact_counts for x in items]), dtype=torch.float32, device=device),
    }
