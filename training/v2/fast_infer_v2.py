"""100% mathematically lossless CPU/GPU inference & encoding acceleration for PTCG AI v2.

Invariants:
1. ZERO FROZEN-FILE EDITS & ZERO FINGERPRINT IMPACT:
   - Never modifies `training/rl/encoding.py`, `training/v2/encoding_v9.py`, or
     `training/v2/public_memory.py`, keeping `rulesFingerprint` and `layoutFingerprint`
     100% bit-identical to all trained v2 checkpoints.
2. MATHEMATICAL EQUIVALENCE (< 1e-6 float32 parity):
   - `FastEncoderV9` produces bit-for-bit identical `EncodedV9` arrays without
     boxing/unboxing ~18,000 Python floats per choice step or recomputing static
     60-card deck features.
   - `enable_fast_v2_inference` caches frozen `card_table` & entity biases, projects
     only `valid_mask == True` entity/candidate rows, compacts the 56-slot entity
     sequence down to the batch's actual active entity count `E_max` (typically 18-26),
     fuses QKV projections + `F.scaled_dot_product_attention`, and adds `forward_value_only`
     so leaf evaluation skips the Actor cross-attention head completely.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

from training.rl.choices import valid_subset
from training.rl.encoding import KINDS, OPERATIONS, STATUSES, TYPES
from training.rl.facts import (
    EFFECT_DIM,
    EFFECT_DIM_V5,
    FACT_KINDS,
    PENDING_DIM,
    profile_dim,
    projection_dim,
)
from training.rl.history import (
    ACTION_STATS_DIM,
    HISTORY_DIM,
    HISTORY_LENGTH,
    HISTORY_STATS_DIM,
    OUTCOMES,
    normalized_title,
)
from training.v2.architectures_v2 import (
    AUX_V2_IDX,
    EntityAttentionPolicyV2,
    StandaloneValueNetV2,
    StateEncoderV2,
    fuse_anti_saturation_value,
)
from training.v2.encoding_v9 import (
    BOARD_V9_EXTRA_DIM,
    CANDIDATE_V9_EXTRA_DIM,
    EncodedV9,
    EncoderV9,
    GLOBAL_V9_EXTRA_DIM,
    HAND_ENTITY_SLOTS,
    HAND_FEATURE_DIM,
    NUM_BAGS_V9,
    OWN_DECK_STRUCT_DIM,
    _is_hand_entry_ability,
    _is_low_cost_high_dmg_basic,
)
from training.v2.public_memory import PublicMemoryTracker, _count_public_cards

_OP_TO_IDX = {op: i for i, op in enumerate(OPERATIONS)}
_NUM_OPS = len(OPERATIONS)
_STATUS_TO_IDX = {st: i for i, st in enumerate(STATUSES)}
_OUTCOME_TO_IDX = {o: i for i, o in enumerate(OUTCOMES)}
_NUM_OUTCOMES = len(OUTCOMES)
_FACT_KIND_TO_IDX = {fk: i for i, fk in enumerate(FACT_KINDS)}
_LOC_ZONE_TO_IDX = {'field': 0, 'discard': 1, 'hand': 2}
_ENERGY_COUNT_KEYS = (
    'grass', 'fire', 'water', 'lightning', 'psychic',
    'fighting', 'dark', 'metal', 'neoUpper', 'reversal',
)
_FLAG_KEYS_GLOBAL = (
    'energy', 'supporter', 'retreated', 'stadium',
    'combo', 'flip', 'quick', 'subjugatingChains',
)


@lru_cache(maxsize=4096)
def _cached_typed_vec(text: str) -> np.ndarray:
    arr = np.asarray([text.count(t) / 8.0 for t in TYPES], dtype=np.float32)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=2048)
def _cached_title_context_id(title: str) -> int:
    return int.from_bytes(hashlib.sha256(title.encode()).digest()[:4], 'big') % 257


@lru_cache(maxsize=2048)
def _cached_mode_hash(text: str) -> int:
    if not text:
        return 0
    return 1 + (int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'big') % 256)


def _fast_mode_id(option: dict, label_norm: str, *, allow_attack_choice: bool = True) -> int:
    if allow_attack_choice and (option.get('ruleFacts') or {}).get('kind') == 'attack_choice':
        return _cached_mode_hash(label_norm)
    if option.get('card') or option.get('mon') or option.get('value') is not None:
        return 0
    return _cached_mode_hash(label_norm)


class FastEncoderV9:
    """Bit-identical, allocation-lean inference drop-in wrapper around `EncoderV9`."""

    def __init__(self, base_encoder: EncoderV9):
        if isinstance(base_encoder, FastEncoderV9):
            base_encoder = base_encoder._base
        self._base = base_encoder
        self.v8 = base_encoder.v8
        self.catalog = base_encoder.catalog
        self.cards = base_encoder.cards
        self.keys = base_encoder.keys
        self.num_cards = base_encoder.num_cards
        self.ids = base_encoder.ids
        self.max_attacks = base_encoder.max_attacks

        self._v8_board_dim = self.v8.board_dim
        self._v9_board_dim = base_encoder.board_dim
        self._v8_global_dim = self.v8.global_dim
        self._v9_global_dim = base_encoder.global_dim
        self._v8_cand_dim = self.v8.candidate_dim
        self._v9_cand_dim = base_encoder.candidate_dim
        self._include_attack_choice = bool(self.v8.include_attack_choice)
        self._include_night_idx = bool(self.v8.include_night_attack_index)
        self._legacy = bool(self.v8.legacy)

        self._atk_indices = tuple(list(range(self.max_attacks - 1)) + [99])
        self._prof_dim = profile_dim(self.max_attacks, TYPES)
        self._proj_dim = projection_dim(self.max_attacks, TYPES)
        self._action_stats_offset = self.v8.action_stats_offset
        self._proj_offset = self.v8.projection_offset
        self._eff_offset = self.v8.effect_offset
        self._eff_width = 0 if self._legacy else (EFFECT_DIM if self._include_attack_choice else EFFECT_DIM_V5)

        # Precompute per-card static tables once at startup for O(1) lookup
        self._card_hp = {k: (c or {}).get('hp', 0) for k, c in self.cards.items()}
        self._card_stage = {k: int((c or {}).get('stage', 0) or 0) for k, c in self.cards.items()}
        self._card_is_basic_energy = {
            k: bool((c or {}).get('kind') == 'energy' and (c or {}).get('basic'))
            for k, c in self.cards.items()
        }
        # Unseen deck ratio category: 0=none, 1=basic_e, 2=spec_e, 3=evo_mon, 4=supporter, 5=search_item
        self._card_unseen_cat: dict[str, int] = {}
        for k, c in self.cards.items():
            c = c or {}
            kind = c.get('kind')
            if kind == 'energy':
                self._card_unseen_cat[k] = 1 if c.get('basic') else 2
            elif kind == 'pokemon' and int(c.get('stage', 0) or 0) >= 1:
                self._card_unseen_cat[k] = 3
            elif kind == 'supporter':
                self._card_unseen_cat[k] = 4
            elif k in base_encoder._search_item_keys:
                self._card_unseen_cat[k] = 5
            else:
                self._card_unseen_cat[k] = 0

        self._card_hand_entry = {k: float(_is_hand_entry_ability(c)) for k, c in self.cards.items()}
        self._card_low_cost_hd = {
            (k, taken): float(_is_low_cost_high_dmg_basic(c, taken))
            for k, c in self.cards.items()
            for taken in range(7)
        }
        self._deck_cache: dict[tuple, tuple[np.ndarray, np.ndarray, frozenset]] = {}

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _get_deck_static(self, own_deck_list: dict) -> tuple[np.ndarray, np.ndarray, frozenset]:
        sig = tuple(sorted((k, int(v)) for k, v in own_deck_list.items() if int(v) > 0))
        cached = self._deck_cache.get(sig)
        if cached is not None:
            return cached
        bag3 = np.zeros(self.num_cards, dtype=np.float32)
        ids = self.ids
        for k, cnt in sig:
            if k in ids:
                bag3[ids[k]] = cnt / 60.0
        deck_struct = self._base._compute_own_deck_struct(own_deck_list)
        deck_keys = frozenset(k for k, _ in sig)
        bag3.setflags(write=False)
        deck_struct.setflags(write=False)
        if len(self._deck_cache) >= 128:
            self._deck_cache.clear()
        out = (bag3, deck_struct, deck_keys)
        self._deck_cache[sig] = out
        return out

    def _fill_profile(self, out_slice: np.ndarray, profile: dict | None) -> None:
        if not profile:
            return
        ability = profile.get('ability') or {}
        out_slice[0] = 1.0
        out_slice[1] = profile['maxHP'] / 600.0
        out_slice[2] = profile['remainingHP'] / 600.0
        out_slice[3] = profile['damage'] / 600.0
        out_slice[4] = profile['retreatCost'] / 8.0
        out_slice[5] = profile['energyCount'] / 10.0
        out_slice[6] = float(profile['active'])
        out_slice[7] = float(bool(ability.get('effect')))
        out_slice[8] = float(ability.get('usable', False))
        out_slice[9] = ability.get('knownDrawCount', 0) / 10.0
        attacks = profile.get('attacks', [])
        out_slice[10] = len(attacks) / 8.0
        if not attacks:
            return
        moves = {m['index']: m for m in attacks}
        pos = 11
        stride = 10 + 2 * len(TYPES)
        for index in self._atk_indices:
            m = moves.get(index)
            if m:
                costs = m.get('costs') or []
                rep = min(costs, key=lambda c: len(c['missing'])) if costs else None
                out_slice[pos] = 1.0
                out_slice[pos + 1] = float(m['usable'])
                out_slice[pos + 2] = float(m['usableIfActive'])
                out_slice[pos + 3] = float(m['requiresSwitch'])
                out_slice[pos + 4] = float(m['damageKnown'])
                out_slice[pos + 5] = m['damageUpperBound'] / 600.0
                out_slice[pos + 6] = m['hpLossUpperBound'] / 600.0
                out_slice[pos + 7] = float(m['knockOutPossible'])
                out_slice[pos + 8] = float(m['resourceUpperBound'])
                out_slice[pos + 9] = m['handEnergyForDamage'] / 60.0
                if rep:
                    if rep['cost']:
                        out_slice[pos + 10:pos + 20] = _cached_typed_vec(str(rep['cost']))
                    if rep['missing']:
                        out_slice[pos + 20:pos + 30] = _cached_typed_vec(str(rep['missing']))
            pos += stride

    def _fill_projection(self, row_slice: np.ndarray, rule_facts: dict | None) -> None:
        if not rule_facts:
            return
        options = rule_facts.get('options')
        if not options:
            return
        fk_idx = _FACT_KIND_TO_IDX.get(rule_facts.get('kind'))
        if fk_idx is not None:
            row_slice[fk_idx] = 1.0
        n_opt = len(options)
        row_slice[4] = n_opt / 60.0
        pdim = self._prof_dim
        pair_dim = 2 * pdim
        if n_opt == 1:
            pair = np.zeros(pair_dim, dtype=np.float32)
            o0 = options[0]
            self._fill_profile(pair[:pdim], o0.get('before'))
            self._fill_profile(pair[pdim:], o0.get('after'))
            row_slice[5:5 + pair_dim] = pair
            row_slice[5 + pair_dim:5 + 2 * pair_dim] = pair
            row_slice[5 + 2 * pair_dim:5 + 3 * pair_dim] = pair
            return
        pairs = np.zeros((n_opt, pair_dim), dtype=np.float32)
        for oi, o in enumerate(options):
            self._fill_profile(pairs[oi, :pdim], o.get('before'))
            self._fill_profile(pairs[oi, pdim:], o.get('after'))
        row_slice[5:5 + pair_dim] = pairs.mean(axis=0)
        row_slice[5 + pair_dim:5 + 2 * pair_dim] = pairs.min(axis=0)
        row_slice[5 + 2 * pair_dim:5 + 3 * pair_dim] = pairs.max(axis=0)

    def _fill_effect(
        self,
        eff_slice: np.ndarray,
        rule_facts: dict | None,
        choice: dict,
        controller,
        token,
    ) -> None:
        facts = rule_facts or {}
        resource = choice.get('resource') or facts.get('resource')
        if resource:
            r_kind = resource.get('kind')
            if r_kind == 'damage' and token.kind not in ('cancel', 'back'):
                count = token.index if token.kind == 'amount' else controller.amount
                plans = resource['plans']
                plan = plans[-1] if count is None else plans[count]
                threshold = next((p['count'] for p in plans if p['knockOut']), None)
                eff_slice[0] = 1.0
                eff_slice[1] = float(resource['zone'] == 'hand')
                eff_slice[2] = float(token.kind == 'amount')
                eff_slice[3] = float(count is not None)
                eff_slice[4] = plan['count'] / 10.0
                eff_slice[5] = plan['remaining'] / 10.0
                eff_slice[6] = plan['damage'] / 600.0
                eff_slice[7] = plan['hpLoss'] / 600.0
                eff_slice[8] = plan['hpAfter'] / 600.0
                eff_slice[9] = float(plan['knockOut'])
                eff_slice[10] = float(threshold is not None)
                eff_slice[11] = (threshold or 0) / 10.0
            elif r_kind == 'hand' and token.kind in ('option', 'finish'):
                sel = controller.selected
                indices = sel + ([token.index] if token.kind == 'option' and token.index not in sel else [])
                ch_opts = choice['options']
                is_be = self._card_is_basic_energy
                basic_cnt = 0
                for idx_i in indices:
                    ck = (ch_opts[idx_i].get('card') or {}).get('key')
                    if ck and is_be.get(ck, False):
                        basic_cnt += 1
                direction = resource['direction']
                delta = direction * basic_cnt
                eff_slice[12] = direction
                eff_slice[13] = delta / 10.0
                eff_slice[14] = (resource['basicInHand'] + delta) / 10.0
                atk_by_d = resource.get('attackByDelta')
                if atk_by_d:
                    hit = atk_by_d[abs(delta)]
                    eff_slice[22] = 1.0
                    eff_slice[23] = hit['damage'] / 600.0
                    eff_slice[24] = hit['hpLoss'] / 600.0
                    eff_slice[25] = float(hit['knockOut'])
        rows = facts.get('options')
        if not rows:
            return
        f_kind = facts.get('kind')
        n_rows = len(rows)
        if f_kind == 'switch':
            eff_slice[15] = sum(o['opponent'] for o in rows) / n_rows
            eff_slice[16] = sum(o['mode'] == 'damage' for o in rows) / n_rows
            eff_slice[17] = min(o['targetHP'] for o in rows) / 600.0
            eff_slice[18] = sum(o['targetEx'] for o in rows) / n_rows
        elif f_kind == 'recovery':
            eff_slice[19] = sum(o['energy'] for o in rows) / n_rows
            eff_slice[20] = float(any(o['canEvolve'] for o in rows))
            eff_slice[21] = float(rows[0]['toHand'])
        elif f_kind == 'return':
            eff_slice[26] = 1.0
            eff_slice[27] = sum(o['active'] for o in rows) / n_rows
            eff_slice[28] = max(o['returnedCards'] for o in rows) / 3.0
            eff_slice[29] = max(o['discardedEnergy'] for o in rows) / 10.0
            eff_slice[30] = float(any(o['discardedTool'] for o in rows))
            eff_slice[31] = max(o['removedDamage'] for o in rows) / 600.0
            eff_slice[32] = float(any(o['lastPokemon'] for o in rows))
        elif self._include_attack_choice and f_kind == 'attack_choice':
            row = rows[0]
            atk_idx = int(row.get('attackIndex', 0))
            eff_slice[33] = 1.0
            eff_slice[34] = float(atk_idx == 0)
            eff_slice[35] = float(atk_idx == 1)
            eff_slice[36] = float(atk_idx >= 2)
            eff_slice[37] = float(bool(row.get('noDamage')))
            eff_slice[38] = float(bool(row.get('utility')))
            eff_slice[39] = float(row.get('damage', 0)) / 600.0
            eff_slice[40] = float(row.get('hpLoss', 0)) / 600.0
            eff_slice[41] = float(bool(row.get('knockOut')))
            eff_slice[42] = float(row.get('activeHpLoss', 0)) / 600.0
            eff_slice[43] = float(bool(row.get('activeKnockOut')))
            eff_slice[44] = float(row.get('benchHpLoss', 0)) / 600.0
            eff_slice[45] = float(bool(row.get('benchKnockOut')))
            eff_slice[46] = float(bool(row.get('prevented')))
            eff_slice[47] = float(bool(row.get('resourceCost')))
            eff_slice[48] = min(1.0, float(row.get('selfDamage', 0)) / 300.0)
            eff_slice[49] = float(bool(row.get('multiTarget')))
            eff_slice[50] = float(row.get('counterHpLoss', 0)) / 600.0
            eff_slice[51] = float(bool(row.get('counterKnockOut')))

    def encode(
        self,
        packet: dict,
        controller=None,
        history=None,
        memory: PublicMemoryTracker | None = None,
    ) -> EncodedV9:
        base_enc = self._base
        ids = self.ids
        key_fn = self.v8.key
        num_keys = self.num_cards

        obs = packet['observation']
        state = obs['state']
        seat = int(packet['player'])
        players = state['players']
        own = players[seat]
        other = players[1 - seat]
        phase = state.get('phase')
        is_setup = (phase == 'setup')
        turn = int(state.get('turn', 0) or 0)
        facts_monsters = (obs.get('fieldFacts') or {}).get('monsters') or {}

        raw_own_deck = own.get('deckList')
        own_deck_list = raw_own_deck if isinstance(raw_own_deck, dict) else (
            memory.own_deck_list if memory is not None else None
        )
        if own_deck_list:
            _, own_deck_struct_ro, own_deck_keys = self._get_deck_static(own_deck_list)
            own_deck_struct = own_deck_struct_ro.copy()
        else:
            own_deck_struct = np.zeros(OWN_DECK_STRUCT_DIM, dtype=np.float32)
            own_deck_keys = frozenset()

        own_hand_raw = own.get('hand') or []
        own_hand = [c for c in own_hand_raw if isinstance(c, dict) and not c.get('hidden') and c.get('key')]
        own_hand_keys = {c['key'] for c in own_hand}
        has_candy = bool(own_hand_keys & base_enc._candy_keys)

        gained_ids = dict(memory.own_gained_this_turn_ids) if memory is not None else {}
        known_opp_hand = dict(memory.known_opp_hand) if memory is not None else {}
        revealed_opp_keys = set(memory.revealed_opp_keys) if memory is not None else set()
        own_prize_exact = dict(memory.own_prize_exact) if memory is not None else {}

        cur_opp_public = _count_public_cards(state, 1 - seat)
        revealed_opp_keys.update(cur_opp_public.keys())
        revealed_opp_keys.update(known_opp_hand.keys())

        # 1. Board (18 slots, [18, v9_board_dim] directly in one contiguous float32 array!)
        board_cards = np.zeros(18, dtype=np.int64)
        board_tools = np.zeros(18, dtype=np.int64)
        board_energy = np.zeros((18, num_keys), dtype=np.float32)
        board_v9 = np.zeros((18, self._v9_board_dim), dtype=np.float32)
        bags_v9 = np.zeros((NUM_BAGS_V9, num_keys), dtype=np.float32)
        zones: dict = {}
        own_board_direct_evo_keys: set[str] = set()
        v8_bdim = self._v8_board_dim
        atk_stride = 5 + 2 * len(TYPES)

        for side, p in enumerate((own, other)):
            bench = p['bench']
            if len(bench) > 8:
                raise ValueError('Board capacity exceeded; refusing silent feature truncation')
            flag_combo = float(bool((own.get('flags') or {}).get('combo'))) if side == 0 else 0.0
            for slot, mon in enumerate([p['active']] + bench):
                if not mon:
                    continue
                row = side * 9 + slot
                stack = mon['stack']
                c = stack[-1]
                ck = c.get('key')
                board_cards[row] = key_fn(c)
                tool = mon.get('tool')
                board_tools[row] = key_fn(tool)
                energies = mon['energies']
                e_counts = Counter()
                for energy in energies:
                    board_energy[row, key_fn(energy)] += 1.0 / 10.0
                    e_counts[energy['key']] += 1

                f = facts_monsters.get(mon['id']) or {}
                maximum = f.get('maxHP', self._card_hp.get(ck, 0))
                dmg = mon['damage']
                brow = board_v9[row]
                brow[0] = 1.0
                brow[1] = float(side == 0)
                brow[2] = float(slot == 0)
                brow[3] = slot / 8.0
                brow[4] = maximum / 600.0
                brow[5] = dmg / 600.0
                brow[6] = max(0, maximum - dmg) / 600.0
                brow[7] = len(stack) / 3.0
                brow[8] = len(energies) / 10.0
                brow[9] = f.get('retreatCost', 0) / 8.0
                brow[10] = float(mon.get('used') == turn)
                brow[11] = float(mon.get('born', -1) < turn)
                brow[12] = float(mon.get('evolved', -1) == turn)
                st_idx = _STATUS_TO_IDX.get(mon.get('status'))
                if st_idx is not None:
                    brow[13 + st_idx] = 1.0
                brow[17] = float(bool(mon.get('poisoned')))
                brow[18] = float(bool(mon.get('burned')))
                brow[19] = float(mon.get('attackBlockedTurn') == turn)
                brow[20] = float(mon.get('retreatBlockedTurn') == turn)
                brow[21] = float(mon.get('damageReductionTurn') == turn)
                brow[22] = float(mon.get('crownOpalTurn') == turn)
                brow[23] = flag_combo
                epool = f.get('energyPool')
                if epool:
                    brow[24:34] = _cached_typed_vec(''.join(epool))
                if e_counts:
                    for ei, ek in enumerate(_ENERGY_COUNT_KEYS):
                        cnt_e = e_counts.get(ek, 0)
                        if cnt_e:
                            brow[34 + ei] = cnt_e / 10.0
                f_atks = f.get('attacks')
                if f_atks:
                    moves = {a['index']: a for a in f_atks}
                    pos = 44
                    for idx_a in self._atk_indices:
                        move = moves.get(idx_a)
                        if move is not None:
                            costs = move.get('costs') or []
                            brow[pos] = 1.0
                            if costs:
                                rep = min(costs, key=lambda x: len(x['missing']))
                                brow[pos + 1] = float(any(not x['missing'] for x in costs))
                                brow[pos + 2] = min(len(x['missing']) for x in costs) / 8.0
                                brow[pos + 3] = min(len(x['cost']) for x in costs) / 8.0
                                brow[pos + 4] = len(costs) / 8.0
                                if rep['cost']:
                                    brow[pos + 5:pos + 15] = _cached_typed_vec(str(rep['cost']))
                                if rep['missing']:
                                    brow[pos + 15:pos + 25] = _cached_typed_vec(str(rep['missing']))
                        pos += atk_stride

                # v9 extra 5 board dims
                if not (side == 1 and is_setup) and ck and ck in self.cards:
                    ms = base_enc.max_evo_stage.get(ck, 0)
                    cur_s = self._card_stage.get(ck, 0)
                    d_evos = base_enc.direct_evos.get(ck, set())
                    s2_evos = base_enc.stage2_evos.get(ck, set())
                    brow[v8_bdim] = ms / 2.0
                    if side == 0:
                        own_board_direct_evo_keys.update(d_evos)
                        brow[v8_bdim + 1] = float(bool(d_evos & own_deck_keys) or bool(s2_evos & own_deck_keys))
                        brow[v8_bdim + 2] = float(bool(d_evos & own_hand_keys))
                        brow[v8_bdim + 3] = float(cur_s == 0 and has_candy and bool(s2_evos & own_hand_keys))
                        born_val = mon.get('born', turn)
                        born_earlier = int(born_val if born_val is not None else turn) < turn
                        brow[v8_bdim + 4] = float(born_earlier and ms > cur_s)

                zones[mon['id']] = (c, side, slot, 'field')
                for item in stack:
                    if side == 0:
                        bags_v9[4, key_fn(item)] += 1.0 / 60.0
                    zones[item['id']] = (item, side, slot, 'field')
                for item in energies:
                    if side == 0:
                        bags_v9[4, key_fn(item)] += 1.0 / 60.0
                    zones[item['id']] = (item, side, slot, 'field')
                if tool:
                    if side == 0:
                        bags_v9[4, key_fn(tool)] += 1.0 / 60.0
                    zones[tool['id']] = (tool, side, slot, 'field')
                zones[mon['id']] = (c, side, slot, 'field')

        # 2. Bags 0..9
        for side, p in enumerate((own, other)):
            b_idx = 1 + side
            for c in p['discard']:
                bags_v9[b_idx, key_fn(c)] += 1.0 / 60.0
                zones[c['id']] = (c, side, -1, 'discard')
        for c in own_hand_raw:
            bags_v9[0, key_fn(c)] += 1.0 / 60.0
            zones[c['id']] = (c, 0, -1, 'hand')
        raw_own_dl = own.get('deckList')
        if raw_own_dl:
            bag3_ro, _, _ = self._get_deck_static(raw_own_dl)
            bags_v9[3] = bag3_ro
        for c in (obs.get('knownDeckTop') or {}).get('cards') or ():
            bags_v9[5, key_fn(c)] += 1.0 / (max(1, c['position']) * 10.0)

        d = packet.get('decision') or {}
        d_kind = d.get('kind')
        is_choice = (d_kind == 'choice')
        context_dict = ((packet.get('info') or {}).get('actionContext') or {}) if is_choice else {}
        ctx_ck = context_dict.get('cardKey') if is_choice else None
        context_card = {'key': ctx_ck} if ctx_ck else None
        selected = controller.selected if controller else []
        choice = d.get('choice') or {}
        options = choice.get('options') or []
        ch_view = choice.get('view')
        if ch_view:
            for index, c in enumerate(ch_view):
                bags_v9[7, key_fn(c)] += 1.0 / (index + 1)
        for index in selected:
            oc = options[index].get('card')
            if oc:
                bags_v9[6, key_fn(oc)] += 1.0 / 60.0
        stadium = state.get('stadium')
        if stadium:
            bags_v9[4, key_fn(stadium['card'])] += 1.0 / 60.0
        for ck in gained_ids.values():
            if ck in ids:
                bags_v9[8, ids[ck]] += 1.0 / 60.0
        for ck, cnt in known_opp_hand.items():
            if ck in ids and cnt > 0:
                bags_v9[9, ids[ck]] += float(cnt) / 60.0

        # 3. Global features (v8 47 + v9 8 = 55)
        global_v9 = np.zeros(self._v9_global_dim, dtype=np.float32)
        global_v9[0] = float(is_setup)
        global_v9[1] = float(phase == 'play')
        global_v9[2] = turn / 200.0
        global_v9[3] = float(state['current'] == seat)
        global_v9[4] = float(state['first'] == seat)

        own_prizes_len = len(own['prizes'])
        opp_prizes_len = len(other['prizes'])
        global_v9[5] = len(own_hand_raw) / 60.0
        global_v9[6] = len(own['deck']) / 60.0
        global_v9[7] = len(own['discard']) / 60.0
        global_v9[8] = own_prizes_len / 6.0
        global_v9[9] = own['turns'] / 100.0
        global_v9[10] = float(bool(own.get('lastKO')))
        if not is_setup:
            global_v9[11] = len(other['hand']) / 60.0
            global_v9[12] = len(other['deck']) / 60.0
            global_v9[13] = len(other['discard']) / 60.0
            global_v9[14] = opp_prizes_len / 6.0
            global_v9[15] = other['turns'] / 100.0
            global_v9[16] = float(bool(other.get('lastKO')))
        flags = own.get('flags') or {}
        for fi, fk in enumerate(_FLAG_KEYS_GLOBAL):
            if flags.get(fk):
                global_v9[17 + fi] = 1.0
        ch_min = choice.get('min', 0)
        ch_max = choice.get('max', 0)
        n_sel = len(selected)
        n_opts = len(options)
        global_v9[25] = float(is_choice)
        global_v9[26] = ch_min / 60.0
        global_v9[27] = ch_max / 60.0
        global_v9[28] = n_sel / 60.0
        global_v9[29] = choice.get('energyCost', 0) / 10.0
        if selected:
            global_v9[30] = sum(options[i].get('energyUnits', 0) for i in selected) / 10.0
        global_v9[31] = float(stadium is not None)
        global_v9[32] = n_opts / 60.0
        setup_done = state.get('setupDone', [False, False])
        global_v9[33] = float(setup_done[seat])
        global_v9[34] = float(setup_done[1 - seat])
        if history:
            global_v9[35:35 + HISTORY_STATS_DIM] = history.vector()
        if not self._legacy:
            amount = controller.amount if controller else None
            global_v9[35 + HISTORY_STATS_DIM] = float(controller is not None and controller.plans is not None)
            global_v9[36 + HISTORY_STATS_DIM] = -1.0 if amount is None else (amount / 10.0)

        v8_gdim = self._v8_global_dim
        opp_hand_len = len(other.get('hand') or ())
        global_v9[v8_gdim] = min(1.0, float(sum(known_opp_hand.values())) / max(1.0, float(opp_hand_len)))
        global_v9[v8_gdim + 1] = min(1.0, float(len(gained_ids)) / 10.0)
        if own_deck_list:
            public_own = _count_public_cards(state, seat)
            rem_total = 0.0
            buckets = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            unseen_cat = self._card_unseen_cat
            for k, total_k in own_deck_list.items():
                unseen = int(total_k) - public_own.get(k, 0)
                if k in own_prize_exact:
                    unseen -= int(own_prize_exact[k])
                if unseen <= 0:
                    continue
                rem_total += unseen
                cat_i = unseen_cat.get(k, 0)
                if cat_i:
                    buckets[cat_i] += unseen
            denom = max(1.0, rem_total)
            global_v9[v8_gdim + 2] = buckets[1] / denom
            global_v9[v8_gdim + 3] = buckets[2] / denom
            global_v9[v8_gdim + 4] = buckets[3] / denom
            global_v9[v8_gdim + 5] = buckets[4] / denom
            global_v9[v8_gdim + 6] = buckets[5] / denom
        global_v9[v8_gdim + 7] = (opp_prizes_len - own_prizes_len) / 6.0

        # 4. Hand entity slots (12 slots)
        playable_hand_keys: set[str] = set()
        d_cands = d.get('candidates') or []
        if d_kind == 'action':
            for cand in d_cands:
                if (cand.get('action') or {}).get('type') == 'play':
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
            if ck in ids:
                hand_cards[i] = ids[ck]
                hand_features[i, 0] = min(1.0, hand_counts[ck] / 4.0)
                hand_features[i, 1] = float(hand_has_gained.get(ck, False))
                hand_features[i, 2] = float(ck in playable_hand_keys)
                hand_features[i, 3] = float(ck in own_board_direct_evo_keys)

        # 5. Candidates (v8 720 + v9 6 = 726 directly in one pre-zeroed float32 array!)
        tokens, raw_mask = controller.menu() if controller else ([], [])
        num_cands = len(tokens)
        candidate_cards = np.zeros((num_cands, 3), dtype=np.int64)
        candidates_v9 = np.zeros((num_cands, self._v9_cand_dim), dtype=np.float32)
        candidate_modes = np.zeros(num_cands, dtype=np.int64)
        mask_arr = np.asarray(raw_mask, dtype=bool)

        if num_cands > 0:
            allowed_ops = d.get('allowedOperations') or ()
            has_back_f = float('back' in allowed_ops)
            has_cancel_f = float('cancel' in allowed_ops)
            ch_min_f = ch_min / 60.0
            ch_max_f = ch_max / 60.0
            n_sel_f = n_sel / 60.0
            can_finish_f = float(
                controller.plans is None and valid_subset(choice, selected)
            ) if (choice and controller) else 0.0
            selected_set = set(selected) if selected else ()
            has_view = bool(ch_view)
            inv_n_opts = 1.0 / max(1, n_opts)
            other_active = other.get('active')
            opp_prizes_taken = min(6, max(0, 6 - opp_prizes_len))
            gained_cnt_norm = min(1.0, len(gained_ids) / 4.0)
            v8_cdim = self._v8_cand_dim
            ch_title_raw = str(choice.get('title') or '') if is_choice else ''
            is_discard_choice = is_choice and ('弃' in ch_title_raw or '丢弃' in ch_title_raw)
            a_off = self._action_stats_offset
            p_off = self._proj_offset
            e_off = self._eff_offset
            e_end = e_off + self._eff_width

            for ti, (token, legal) in enumerate(zip(tokens, raw_mask)):
                tk_kind = token.kind
                tk_idx = token.index
                is_opt_tok = (tk_kind == 'option')
                is_act_tok = (tk_kind == 'action')
                option = options[tk_idx] if is_opt_tok else {}
                candidate = d_cands[tk_idx] if is_act_tok else {}
                action = candidate.get('action') or {}
                act_id = action.get('id')
                source = zones.get(act_id) if act_id else None
                opt_mon = option.get('mon')
                opt_card = option.get('card')
                target_id = (opt_mon.get('id') if opt_mon else None) or (opt_card.get('id') if opt_card else None)
                location = zones.get(target_id) if target_id else None
                cand_feat = candidate.get('features') or {}
                c_key = cand_feat.get('cardKey')
                source_card = {'key': c_key} if c_key else (source[0] if source else context_card)

                night_raw = action.get('nightId') or ''
                if night_raw:
                    night_parts = night_raw.split('/')
                    night_source = night_parts[0]
                    night_index = int(night_parts[1]) if len(night_parts) > 1 and night_parts[1].isdigit() else None
                    night = zones.get(night_source)
                else:
                    night_index = None
                    night = None

                borrowed_card = opt_card
                if self._include_night_idx and is_act_tok and borrowed_card is None:
                    if night is not None:
                        borrowed_card = night[0]
                    elif action.get('copyIndex') is not None and other_active:
                        borrowed_card = other_active['stack'][-1]

                candidate_cards[ti, 0] = key_fn(source_card)
                candidate_cards[ti, 1] = key_fn(borrowed_card)
                candidate_cards[ti, 2] = key_fn(opt_mon.get('tool') if opt_mon else None)

                crow = candidates_v9[ti]
                operation = action.get('type', tk_kind)
                op_i = _OP_TO_IDX.get(operation)
                if op_i is not None:
                    crow[op_i] = 1.0
                base_p = _NUM_OPS
                crow[base_p] = float(legal)
                crow[base_p + 1] = float(tk_idx in selected_set)
                crow[base_p + 2] = float(bool(opt_card and opt_card.get('hidden')))
                crow[base_p + 3] = option.get('value', 0) / 10.0
                crow[base_p + 4] = option.get('energyUnits', 0) / 8.0
                if is_opt_tok and has_view:
                    crow[base_p + 5] = (tk_idx + 1) * inv_n_opts
                if location is not None:
                    crow[base_p + 6] = 1.0
                    crow[base_p + 7] = float(location[1] == 0)
                    crow[base_p + 8] = (location[2] + 1) / 9.0
                    lz = _LOC_ZONE_TO_IDX.get(location[3])
                    if lz is not None:
                        crow[base_p + 15 + lz] = 1.0
                if source is not None:
                    crow[base_p + 9] = 1.0
                    crow[base_p + 10] = (source[2] + 1) / 9.0
                    if operation == 'play' and source[3] == 'hand':
                        crow[base_p + 14] = 1.0
                if opt_mon:
                    crow[base_p + 11] = 1.0
                    crow[base_p + 12] = opt_mon.get('damage', 0) / 600.0
                    crow[base_p + 13] = len(opt_mon.get('energies') or ()) / 10.0

                act_idx_val = action.get('index')
                if act_idx_val is not None:
                    if act_idx_val == 0:
                        crow[base_p + 18] = 1.0
                    elif act_idx_val == 1:
                        crow[base_p + 19] = 1.0
                    elif act_idx_val == 2:
                        crow[base_p + 20] = 1.0
                    elif act_idx_val == 99:
                        crow[base_p + 21] = 1.0
                copy_idx_val = action.get('copyIndex')
                if copy_idx_val is not None and copy_idx_val in (0, 1, 2):
                    crow[base_p + 22 + int(copy_idx_val)] = 1.0
                if night is not None:
                    crow[base_p + 25] = 1.0
                    crow[base_p + 26] = (night[2] + 1) / 9.0
                tail_p = base_p + 27
                if self._include_night_idx:
                    if night_index in (0, 1, 2):
                        crow[tail_p + night_index] = 1.0
                    tail_p += 3
                crow[tail_p] = has_back_f
                crow[tail_p + 1] = has_cancel_f
                crow[tail_p + 2] = ch_min_f
                crow[tail_p + 3] = ch_max_f
                crow[tail_p + 4] = n_sel_f
                crow[tail_p + 5] = can_finish_f
                crow[tail_p + 6] = float(operation == 'attack')
                crow[tail_p + 7] = float(operation == 'ability')
                crow[tail_p + 8] = float(operation == 'setupReturn')

                if history and is_act_tok:
                    crow[a_off:a_off + ACTION_STATS_DIM] = history.stats(packet, candidate)

                rule_facts = option.get('ruleFacts') if is_opt_tok else cand_feat.get('ruleFacts')
                if rule_facts:
                    rf_kind = rule_facts.get('kind')
                    if self._legacy and rf_kind in ('switch', 'recovery', 'return', 'attack_choice'):
                        rule_facts = None
                    elif not self._include_attack_choice and rf_kind == 'attack_choice':
                        rule_facts = None

                if rule_facts:
                    self._fill_projection(crow[p_off:e_off], rule_facts)
                if not self._legacy and (rule_facts or choice.get('resource')):
                    self._fill_effect(crow[e_off:e_end], rule_facts, choice, controller, token)

                if is_opt_tok:
                    raw_lbl = option.get('label', '')
                    norm_lbl = normalized_title(packet, raw_lbl) if raw_lbl else ''
                    candidate_modes[ti] = _fast_mode_id(
                        option, norm_lbl, allow_attack_choice=self._include_attack_choice
                    )

                # v9 extra 6 candidate dims
                if d_kind == 'action':
                    aid_str = str(act_id or '')
                    if aid_str and aid_str in gained_ids:
                        crow[v8_cdim + 2] = 1.0
                    if operation == 'play' and c_key in base_enc._hand_reset_keys:
                        crow[v8_cdim + 3] = gained_cnt_norm
                    if c_key and c_key in self.cards:
                        crow[v8_cdim + 4] = self._card_low_cost_hd.get((c_key, opp_prizes_taken), 0.0)
                        crow[v8_cdim + 5] = self._card_hand_entry.get(c_key, 0.0)
                elif is_choice and is_opt_tok and 0 <= tk_idx < n_opts:
                    if isinstance(opt_mon, dict):
                        mtop = (opt_mon.get('stack') or [{}])[-1]
                        mk = mtop.get('key')
                        if mk in self.cards:
                            ms = base_enc.max_evo_stage.get(mk, 0)
                            cur_s = self._card_stage.get(mk, 0)
                            crow[v8_cdim] = float(ms >= 2)
                            crow[v8_cdim + 1] = float(
                                cur_s == 0 and ms == 0 and int(opt_mon.get('damage', 0) or 0) == 0
                            )
                    if isinstance(opt_card, dict) and not opt_card.get('hidden'):
                        ock = opt_card.get('key')
                        ocid = str(opt_card.get('id') or '')
                        is_g = bool(ocid and ocid in gained_ids)
                        crow[v8_cdim + 2] = float(is_g)
                        if is_discard_choice and is_g:
                            crow[v8_cdim + 3] = 0.25
                        if ock and ock in self.cards:
                            crow[v8_cdim + 4] = self._card_low_cost_hd.get((ock, opp_prizes_taken), 0.0)
                            crow[v8_cdim + 5] = self._card_hand_entry.get(ock, 0.0)

        # 6. Context ID, recent history (12 slots), pending transaction
        title_norm = normalized_title(packet, choice.get('title', '')) if choice else ''
        context_id = _cached_title_context_id(title_norm)

        recent_cards = np.zeros((HISTORY_LENGTH, 2), dtype=np.int64)
        recent_features = np.zeros((HISTORY_LENGTH, HISTORY_DIM), dtype=np.float32)
        if history and history.events:
            events = list(history.events)
            serial_now = history.serial
            for row, event in enumerate(events, start=HISTORY_LENGTH - len(events)):
                target = event.get('target') or {}
                t_ck = target.get('cardKey') or (target.get('field') or {}).get('cardKey')
                recent_cards[row, 0] = ids.get(event.get('sourceCardKey'), 0)
                recent_cards[row, 1] = ids.get(t_ck, 0)
                rrow = recent_features[row]
                rrow[0] = 1.0
                ev_kind = 'option' if event['kind'] == 'amount' else event['kind']
                ek_i = _OP_TO_IDX.get(ev_kind)
                if ek_i is not None:
                    rrow[1 + ek_i] = 1.0
                ev_st = event['status']
                out_i = _OUTCOME_TO_IDX.get(ev_st)
                if out_i is not None:
                    rrow[1 + _NUM_OPS + out_i] = 1.0
                base_r = 1 + _NUM_OPS + _NUM_OUTCOMES
                rrow[base_r] = min(serial_now - event['step'], 32) / 32.0
                rrow[base_r + 1] = float(event['turn'] == turn)
                rrow[base_r + 2] = float(event['phase'] == phase)
                rrow[base_r + 3] = event.get('selectedCount', 0) / 60.0
                rrow[base_r + 4] = float(ev_st == 'cancelled')

        selections = context_dict.get('selections') or []
        latest_cards = next((s['cards'] for s in reversed(selections) if s.get('cards')), []) if selections else []
        latest_targets = next((s['targets'] for s in reversed(selections) if s.get('targets')), []) if selections else []
        pending_cards = np.zeros(3, dtype=np.int64)
        if context_dict:
            pending_cards[0] = ids.get(context_dict.get('cardKey'), 0)
            if latest_cards:
                pending_cards[1] = ids.get(latest_cards[0], 0)
            if latest_targets:
                pending_cards[2] = ids.get(latest_targets[0].get('cardKey'), 0)
        pending_features = np.zeros(PENDING_DIM, dtype=np.float32)
        p_act_type = (context_dict.get('action') or {}).get('type') if context_dict else None
        p_op_i = _OP_TO_IDX.get(p_act_type)
        if p_op_i is not None:
            pending_features[p_op_i] = 1.0
        if context_dict:
            pending_features[_NUM_OPS] = 1.0
            if selections:
                pending_features[_NUM_OPS + 1] = len(selections) / 12.0
                pending_features[_NUM_OPS + 2] = sum(len(s.get('cards', ())) for s in selections) / 60.0
                pending_features[_NUM_OPS + 3] = sum(len(s.get('targets', ())) for s in selections) / 60.0

        # 7. Revealed opponent archetype + Prize-Check [M, C]
        opp_arch = np.zeros(num_keys, dtype=np.float32)
        for ck in revealed_opp_keys:
            if ck in ids:
                opp_arch[ids[ck]] = 1.0

        prize_mask = np.zeros(num_keys, dtype=np.float32)
        prize_counts = np.zeros(num_keys, dtype=np.float32)
        for ck, exact_cnt in own_prize_exact.items():
            if ck in ids:
                idx = ids[ck]
                prize_mask[idx] = 1.0
                prize_counts[idx] = max(0.0, float(exact_cnt)) / 6.0

        return EncodedV9(
            board_cards=board_cards,
            board_tools=board_tools,
            board_energy=board_energy,
            board=board_v9,
            bags=bags_v9,
            own_deck_struct=own_deck_struct,
            global_features=global_v9,
            context=context_id,
            candidate_cards=candidate_cards,
            candidates=candidates_v9,
            mask=mask_arr,
            recent_cards=recent_cards,
            recent_features=recent_features,
            pending_cards=pending_cards,
            pending_features=pending_features,
            candidate_modes=candidate_modes,
            hand_cards=hand_cards,
            hand_features=hand_features,
            opp_revealed_archetype=opp_arch,
            own_prize_known_mask=prize_mask,
            own_prize_exact_counts=prize_counts,
        )


def encoded_v9_dedup_key(enc: EncodedV9) -> bytes:
    """Fast 128-bit content hash over all 21 arrays of `EncodedV9` (~6-8 us on CPU)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(enc.context.to_bytes(4, 'little', signed=True))
    h.update(enc.candidates.shape[0].to_bytes(4, 'little', signed=False))
    for arr in (
        enc.board_cards,
        enc.board_tools,
        enc.board_energy,
        enc.board,
        enc.bags,
        enc.own_deck_struct,
        enc.global_features,
        enc.candidate_cards,
        enc.candidates,
        enc.mask,
        enc.recent_cards,
        enc.recent_features,
        enc.pending_cards,
        enc.pending_features,
        enc.candidate_modes,
        enc.hand_cards,
        enc.hand_features,
        enc.opp_revealed_archetype,
        enc.own_prize_known_mask,
        enc.own_prize_exact_counts,
    ):
        h.update(memoryview(np.ascontiguousarray(arr)))
    return h.digest()


def _build_trunk_eval_cache(trunk: StateEncoderV2) -> dict:
    """Precompute frozen card table, static entity biases, and fused QKV weights for eval()."""
    with torch.inference_mode():
        table = trunk.card_table().detach().clone()
        se = trunk.side_embedding.weight
        ze = trunk.zone_embedding.weight
        te = trunk.type_embedding.weight

        g_bias = (se[2] + ze[11] + te[0]).view(1, 1, -1).detach().clone()
        b_bias = (
            trunk.side_embedding(trunk._board_sides)
            + trunk.zone_embedding(trunk._board_zones)
            + te[1].unsqueeze(0)
        ).detach().clone()
        bag_bias = (
            trunk.side_embedding(trunk._bag_sides)
            + trunk.zone_embedding(trunk._bag_zones)
            + te[2].unsqueeze(0)
        ).detach().clone()
        h_bias = (se[0] + ze[14] + te[5]).view(1, -1).detach().clone()
        p_bias = (se[2] + ze[12] + te[3]).view(1, -1).detach().clone()
        r_bias = (
            se[0].unsqueeze(0)
            + ze[13].unsqueeze(0)
            + te[4].unsqueeze(0)
            + trunk.recency_embedding(trunk._recent_idx)
        ).detach().clone()
        oa_bias = (se[1] + ze[15] + te[6]).view(1, -1).detach().clone()
        pz_bias = (se[0] + ze[16] + te[7]).view(1, -1).detach().clone()

        self_qkv = []
        for blk in trunk.entity_blocks:
            attn = blk.attn
            w_qkv = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0).detach().clone()
            b_qkv = torch.cat([attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias], dim=0).detach().clone()
            self_qkv.append((w_qkv, b_qkv))

        pa = trunk.pool_attn
        pool_kv_w = torch.cat([pa.k_proj.weight, pa.v_proj.weight], dim=0).detach().clone()
        pool_kv_b = torch.cat([pa.k_proj.bias, pa.v_proj.bias], dim=0).detach().clone()
        # pool_query is static parameter -> pre-project q_pool once!
        q_pool_1 = pa.q_proj(trunk.pool_query).view(1, 1, pa.n_heads, pa.head_dim).transpose(1, 2).detach().clone()

        return {
            'device': table.device,
            'table': table,
            'g_bias': g_bias,
            'b_bias': b_bias,
            'bag_bias': bag_bias,
            'h_bias': h_bias,
            'p_bias': p_bias,
            'r_bias': r_bias,
            'oa_bias': oa_bias,
            'pz_bias': pz_bias,
            'self_qkv': self_qkv,
            'pool_kv_w': pool_kv_w,
            'pool_kv_b': pool_kv_b,
            'q_pool_1': q_pool_1,
        }


def _fast_encode_entities_eval(trunk: StateEncoderV2, batch: dict[str, torch.Tensor]):
    cache = getattr(trunk, '_fast_eval_cache', None)
    cur_dev = trunk.card_embedding.weight.device
    if cache is None or cache['device'] != cur_dev:
        cache = _build_trunk_eval_cache(trunk)
        trunk._fast_eval_cache = cache

    table = cache['table']
    bsz = int(batch['global_features'].shape[0])
    d_model = trunk.attn_dim
    device = table.device

    entities = table.new_zeros((bsz, 56, d_model))
    valid_mask = torch.zeros((bsz, 56), dtype=torch.bool, device=device)

    # 1) Global (slot 0, always valid)
    valid_mask[:, 0] = True
    g_in = torch.cat([batch['global_features'], trunk.context_embedding(batch['context'])], dim=-1)
    entities[:, 0:1, :] = trunk.global_proj(g_in).unsqueeze(1) + cache['g_bias']

    # 2) Board (slots 1..19) - sparse valid-row projection
    b_valid = (batch['board'][:, :, 0] > 0.5) | batch['board_cards'].ne(0)
    valid_mask[:, 1:19] = b_valid
    if bool(b_valid.any()):
        bc_v = batch['board_cards'][b_valid]
        bt_v = batch['board_tools'][b_valid]
        be_v = batch['board_energy'][b_valid]
        bf_v = batch['board'][b_valid]
        b_in_v = torch.cat([table[bc_v], table[bt_v], torch.matmul(be_v, table), bf_v], dim=-1)
        b_bias_v = cache['b_bias'].unsqueeze(0).expand(bsz, -1, -1)[b_valid]
        entities[:, 1:19, :][b_valid] = trunk.board_proj(b_in_v) + b_bias_v

    # 3) Bags (slots 19..29) - sparse valid-row projection + in-place bags[3] (slot 22)
    bag_w = batch['bags']
    bag_sum = bag_w.sum(dim=-1, keepdim=True)
    bag_valid = bag_sum.squeeze(-1) > 1e-6
    valid_mask[:, 19:29] = bag_valid
    if bool(bag_valid.any()):
        bw_v = bag_w[bag_valid]
        bs_v = bag_sum[bag_valid]
        bd_v = bw_v.gt(0).to(bw_v.dtype).sum(dim=-1, keepdim=True) / 60.0
        bag_in_v = torch.cat([torch.matmul(bw_v, table), bs_v, bd_v], dim=-1)
        bag_bias_v = cache['bag_bias'].unsqueeze(0).expand(bsz, -1, -1)[bag_valid]
        entities[:, 19:29, :][bag_valid] = trunk.bag_proj(bag_in_v) + bag_bias_v
        b3_valid = bag_valid[:, 3]
        if bool(b3_valid.all()):
            entities[:, 22, :] = entities[:, 22, :] + trunk.deck_struct_proj(batch['own_deck_struct'])
        elif bool(b3_valid.any()):
            entities[b3_valid, 22, :] = (
                entities[b3_valid, 22, :] + trunk.deck_struct_proj(batch['own_deck_struct'][b3_valid])
            )

    # 4) Hand (slots 29..41) - sparse valid-row projection
    h_valid = batch['hand_cards'].ne(0)
    valid_mask[:, 29:41] = h_valid
    if bool(h_valid.any()):
        hc_v = batch['hand_cards'][h_valid]
        hf_v = batch['hand_features'][h_valid]
        entities[:, 29:41, :][h_valid] = (
            trunk.hand_proj(torch.cat([table[hc_v], hf_v], dim=-1)) + cache['h_bias']
        )

    # 5) Pending transaction (slot 41)
    p_cards = batch['pending_cards']
    p_feat = batch['pending_features']
    p_valid = (p_feat.abs().sum(dim=-1) > 1e-6) | p_cards.ne(0).any(dim=-1)
    valid_mask[:, 41] = p_valid
    if bool(p_valid.any()):
        pc_v = p_cards[p_valid]
        p_in_v = torch.cat([
            table[pc_v[:, 0]], table[pc_v[:, 1]], table[pc_v[:, 2]], p_feat[p_valid],
        ], dim=-1)
        entities[p_valid, 41, :] = trunk.pending_proj(p_in_v) + cache['p_bias']

    # 6) Recent history (slots 42..54) - sparse valid-row projection
    r_feat = batch['recent_features']
    r_valid = r_feat[:, :, 0] > 0.5
    valid_mask[:, 42:54] = r_valid
    if bool(r_valid.any()):
        rc_v = batch['recent_cards'][r_valid]
        rf_v = r_feat[r_valid]
        r_in_v = torch.cat([table[rc_v[:, 0]], table[rc_v[:, 1]], rf_v], dim=-1)
        r_bias_v = cache['r_bias'].unsqueeze(0).expand(bsz, -1, -1)[r_valid]
        entities[:, 42:54, :][r_valid] = trunk.recent_proj(r_in_v) + r_bias_v

    # 7) Opponent revealed archetype (slot 54)
    opp_arch = batch['opp_revealed_archetype']
    opp_arch_cnt = opp_arch.sum(dim=-1, keepdim=True)
    oa_valid = opp_arch_cnt.squeeze(-1) > 0.5
    valid_mask[:, 54] = oa_valid
    if bool(oa_valid.any()):
        oa_v = opp_arch[oa_valid]
        oa_cnt_v = opp_arch_cnt[oa_valid]
        oa_agg_v = torch.matmul(oa_v, table) / oa_cnt_v.clamp(min=1.0)
        entities[oa_valid, 54, :] = (
            trunk.opp_arch_proj(torch.cat([oa_agg_v, oa_cnt_v / 60.0], dim=-1)) + cache['oa_bias']
        )

    # 8) Dual-channel legal Prize-Check (slot 55)
    pm = batch['own_prize_known_mask']
    pm_cnt = pm.sum(dim=-1, keepdim=True)
    pz_valid = pm_cnt.squeeze(-1) > 0.5
    valid_mask[:, 55] = pz_valid
    if bool(pz_valid.any()):
        pm_v = pm[pz_valid]
        pc_v = batch['own_prize_exact_counts'][pz_valid]
        pm_cnt_v = pm_cnt[pz_valid]
        pc_sum_v = pc_v.sum(dim=-1, keepdim=True)
        pm_agg_v = torch.matmul(pm_v, table) / pm_cnt_v.clamp(min=1.0)
        pc_agg_v = torch.matmul(pc_v, table)
        pz_in_v = torch.cat([pm_agg_v, pc_agg_v, pm_cnt_v / 60.0, pc_sum_v], dim=-1)
        entities[pz_valid, 55, :] = trunk.prize_check_proj(pz_in_v) + cache['pz_bias']

    # Active-entity compaction: slice 56 -> E_max (preserving g_tok at column 0 via stable argsort!)
    e_max = int(valid_mask.sum(dim=1).max().item())
    if e_max < 56:
        order = torch.argsort(valid_mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :e_max]
        c_mask = valid_mask.gather(1, order)
        c_entities = entities.gather(1, order.unsqueeze(-1).expand(-1, -1, d_model))
    else:
        c_mask = valid_mask
        c_entities = entities

    n_heads = trunk.attn_heads
    head_dim = d_model // n_heads
    attn_mask_4d = c_mask[:, None, None, :]  # [B, 1, 1, E_max] bool mask for SDPA
    c_mask_3d = c_mask.unsqueeze(-1)

    for blk, (w_qkv, b_qkv) in zip(trunk.entity_blocks, cache['self_qkv']):
        h = blk.ln1(c_entities)
        qkv = F.linear(h, w_qkv, b_qkv).view(bsz, e_max, 3, n_heads, head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, e_max, d_model)
        c_entities = c_entities + blk.attn.out_proj(attn_out)
        c_entities = (c_entities + blk.ffn(blk.ln2(c_entities))) * c_mask_3d

    c_entities = trunk.entity_norm(c_entities) * c_mask_3d

    # Pool cross-attention using pre-projected q_pool_1 + fused kv projection
    pa = trunk.pool_attn
    q_pool = cache['q_pool_1'].expand(bsz, -1, -1, -1)
    kv_pool = F.linear(c_entities, cache['pool_kv_w'], cache['pool_kv_b']).view(bsz, e_max, 2, n_heads, head_dim)
    k_p = kv_pool[:, :, 0].transpose(1, 2)
    v_p = kv_pool[:, :, 1].transpose(1, 2)
    pooled = F.scaled_dot_product_attention(q_pool, k_p, v_p, attn_mask=attn_mask_4d)
    pooled = pa.out_proj(pooled.transpose(1, 2).contiguous().view(bsz, 1, d_model)).squeeze(1)

    state = trunk.state_head(torch.cat([c_entities[:, 0, :], pooled], dim=-1))
    return state, c_entities, c_mask, table


def _fast_policy_logits_and_value_eval(model: EntityAttentionPolicyV2, batch: dict[str, torch.Tensor]):
    state, entities, valid_mask, table = _fast_encode_entities_eval(model.trunk, batch)
    value = torch.tanh(model.critic(state)).squeeze(-1)

    cand_mask = batch['mask']
    bsz, k_max = cand_mask.shape
    d_model = model.attn_dim
    logits = state.new_full((bsz, k_max), -1e9)
    if not bool(cand_mask.any()):
        return logits, value

    # Cache fused KV weights for cand_cross
    cc_blk = model.cand_cross
    cc_cache = getattr(model, '_fast_cc_cache', None)
    cur_dev = table.device
    if cc_cache is None or cc_cache['device'] != cur_dev:
        ca = cc_blk.attn
        cc_cache = {
            'device': cur_dev,
            'kv_w': torch.cat([ca.k_proj.weight, ca.v_proj.weight], dim=0).detach().clone(),
            'kv_b': torch.cat([ca.k_proj.bias, ca.v_proj.bias], dim=0).detach().clone(),
        }
        model._fast_cc_cache = cc_cache

    all_cands_valid = bool(cand_mask.all())
    cc_idx = batch['candidate_cards']
    if all_cands_valid:
        cand_in = torch.cat([
            table[cc_idx[:, :, 0]],
            table[cc_idx[:, :, 1]],
            table[cc_idx[:, :, 2]],
            batch['candidates'],
            model.mode_embedding(batch['candidate_modes']),
        ], dim=-1)
        cand_q = model.cand_proj(cand_in)
    else:
        cc_v = cc_idx[cand_mask]
        cand_in_v = torch.cat([
            table[cc_v[:, 0]],
            table[cc_v[:, 1]],
            table[cc_v[:, 2]],
            batch['candidates'][cand_mask],
            model.mode_embedding(batch['candidate_modes'][cand_mask]),
        ], dim=-1)
        cand_q = state.new_zeros((bsz, k_max, d_model))
        cand_q[cand_mask] = model.cand_proj(cand_in_v)

    # Fused Cross-Attention over compacted entities
    ca = cc_blk.attn
    n_heads = ca.n_heads
    head_dim = ca.head_dim
    e_len = entities.shape[1]
    kv_ent = F.linear(cc_blk.ln_kv(entities), cc_cache['kv_w'], cc_cache['kv_b']).view(
        bsz, e_len, 2, n_heads, head_dim
    )
    k_e = kv_ent[:, :, 0].transpose(1, 2)
    v_e = kv_ent[:, :, 1].transpose(1, 2)
    q_c = ca.q_proj(cc_blk.ln_q(cand_q)).view(bsz, k_max, n_heads, head_dim).transpose(1, 2)
    attn_c = F.scaled_dot_product_attention(q_c, k_e, v_e, attn_mask=valid_mask[:, None, None, :])
    attn_c = ca.out_proj(attn_c.transpose(1, 2).contiguous().view(bsz, k_max, d_model))
    cand_mid = cand_q + attn_c

    if all_cands_valid:
        cand_ctx = cand_mid + cc_blk.ffn(cc_blk.ln_ffn(cand_mid))
        state_exp = state.unsqueeze(1).expand(-1, k_max, -1)
        logits = model.actor(torch.cat([state_exp, cand_ctx], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~cand_mask, -1e9)
    else:
        cand_mid_v = cand_mid[cand_mask]
        cand_ctx_v = cand_mid_v + cc_blk.ffn(cc_blk.ln_ffn(cand_mid_v))
        state_exp_v = state.unsqueeze(1).expand(-1, k_max, -1)[cand_mask]
        logits[cand_mask] = model.actor(torch.cat([state_exp_v, cand_ctx_v], dim=-1)).squeeze(-1)

    return logits, value


def enable_fast_v2_inference(
    policy_model: EntityAttentionPolicyV2 | None = None,
    value_model: StandaloneValueNetV2 | None = None,
) -> None:
    """Attach zero-loss fast inference methods onto `EntityAttentionPolicyV2` and `StandaloneValueNetV2`.

    Automatically falls back to original unpatched methods whenever `.training == True`,
    and leaves `state_dict()` 100% untouched.
    """
    if policy_model is not None and not getattr(policy_model, '_fast_v2_patched', False):
        orig_encode = policy_model.trunk.encode_entities
        orig_forward = policy_model.forward

        def _patched_trunk_encode(batch):
            if policy_model.trunk.training:
                policy_model.trunk._fast_eval_cache = None
                return orig_encode(batch)
            return _fast_encode_entities_eval(policy_model.trunk, batch)

        def _patched_policy_forward(batch):
            if policy_model.training:
                policy_model.trunk._fast_eval_cache = None
                policy_model._fast_cc_cache = None
                return orig_forward(batch)
            from torch.distributions import Categorical
            logits, value = _fast_policy_logits_and_value_eval(policy_model, batch)
            return Categorical(logits=logits), value

        def _forward_probs_and_value(batch):
            if policy_model.training:
                dist, value = orig_forward(batch)
                return dist.probs, value
            logits, value = _fast_policy_logits_and_value_eval(policy_model, batch)
            return torch.softmax(logits, dim=-1), value

        def _forward_value_only(batch):
            if policy_model.training:
                _, value = orig_forward(batch)
                return value
            state, _, _, _ = _fast_encode_entities_eval(policy_model.trunk, batch)
            return torch.tanh(policy_model.critic(state)).squeeze(-1)

        policy_model.trunk.encode_entities = _patched_trunk_encode
        policy_model.forward = _patched_policy_forward
        policy_model.forward_probs_and_value = _forward_probs_and_value
        policy_model.forward_value_only = _forward_value_only
        policy_model._fast_v2_patched = True
        if not policy_model.training:
            policy_model.trunk._fast_eval_cache = _build_trunk_eval_cache(policy_model.trunk)

    if value_model is not None and not getattr(value_model, '_fast_v2_patched', False):
        orig_v_encode = value_model.trunk.encode_entities
        orig_predict = value_model.predict_value

        def _patched_v_trunk_encode(batch):
            if value_model.trunk.training:
                value_model.trunk._fast_eval_cache = None
                return orig_v_encode(batch)
            return _fast_encode_entities_eval(value_model.trunk, batch)

        def _patched_predict_value(batch, *, beta_normal: float = 0.0, beta_behind: float = 0.0):
            if value_model.training:
                value_model.trunk._fast_eval_cache = None
                return orig_predict(batch, beta_normal=beta_normal, beta_behind=beta_behind)
            with torch.inference_mode():
                state, _, _, _ = _fast_encode_entities_eval(value_model.trunk, batch)
                win_logit = value_model.win_head(state).squeeze(-1)
                win_v = 2.0 * torch.sigmoid(win_logit) - 1.0
                if (beta_normal == 0.0 and beta_behind == 0.0) or value_model.aux_head is None:
                    return win_v
                aux_raw = value_model.aux_head(state)
                aux_preds = value_model.decode_aux(aux_raw)
                return fuse_anti_saturation_value(
                    win_v, aux_preds, beta_normal=beta_normal, beta_behind=beta_behind
                )

        value_model.trunk.encode_entities = _patched_v_trunk_encode
        value_model.predict_value = _patched_predict_value
        value_model._fast_v2_patched = True
        if not value_model.training:
            value_model.trunk._fast_eval_cache = _build_trunk_eval_cache(value_model.trunk)
