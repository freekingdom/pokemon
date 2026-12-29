"""Cheat-free player-perspective PublicMemoryTracker for Encoder v9 (1b + 2a + gainedThisTurn).

100% consistent across all 4 pipelines (ordinary self-play PPO, IS-MCTS search,
web inference, and B1 dual-encoding distillation):
  - `own_gained_this_turn`: instance-level `card.id -> cardKey` for cards entering `own.hand`
    during the current own turn (automatically exact across cancel/back rollbacks).
  - `own_prize_exact`: dict[cardKey -> exact integer count in own.prizes, INCLUDING 0!].
    Missing key strictly means UNKNOWN (never conflates "not searched yet" with "confirmed 0").
    Follows the exact full-deck search predicate rules of `training/determinize.mjs`.
  - `known_opp_hand`: dict[cardKey -> lower-bound count legally confirmed still in opp.hand].
    Cleared on opponent hand shuffles/resets (Iono/Lillie/Judge/Professor), NOT cleared on
    pure deck shuffles.
  - `revealed_opp_keys`: set[cardKey] legally observed from opponent across the entire game
    (board, discard, public reveals); persists across Iono, cleared only on new game.

NEVER reads hidden zones (`own.deck` card keys, `own.prizes` card keys, `opp.hand` hidden
cards, `opp.deck`, `opp.prizes`). Simulation branches MUST call `.snapshot()` so determinized
worlds never pollute real-game memory.
"""
from __future__ import annotations

import copy
import re


OPP_HAND_RESET_CARDS = frozenset({'iono', 'lillie', 'judge', 'professor', 'carmine'})
OWN_HAND_RESET_CARDS = frozenset({'iono', 'judge', 'unfairStamp'})


def _add_count(dst: dict[str, int], key: str | None, n: int = 1) -> None:
    if not key or n <= 0:
        return
    dst[key] = dst.get(key, 0) + int(n)


def _count_public_cards(state: dict, seat: int) -> dict[str, int]:
    """Count ONLY legally public cards belonging to `seat` (never hidden deck/prizes/opp hand)."""
    players = state.get('players') or []
    if not (0 <= seat < len(players)):
        return {}
    p = players[seat] or {}
    out: dict[str, int] = {}
    phase = state.get('phase')
    # Setup hides opponent board until play begins
    for c in (p.get('discard') or []):
        if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
            _add_count(out, c['key'], 1)
    for c in (p.get('hand') or []):
        if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
            _add_count(out, c['key'], 1)
    if not (phase == 'setup' and seat != state.get('current') and all(
        isinstance(c, dict) and c.get('hidden') for c in (p.get('hand') or [])
    )):
        mons = ([p.get('active')] if isinstance(p.get('active'), dict) else []) + list(p.get('bench') or [])
        for m in mons:
            if not isinstance(m, dict):
                continue
            for c in (m.get('stack') or []):
                if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                    _add_count(out, c['key'], 1)
            for c in (m.get('energies') or []):
                if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                    _add_count(out, c['key'], 1)
            t = m.get('tool')
            if isinstance(t, dict) and not t.get('hidden') and t.get('key'):
                _add_count(out, t['key'], 1)
    return out


def _turn_owner_seat(turn, first_seat: int) -> int | None:
    if not isinstance(turn, int) or turn < 1:
        return None
    return first_seat if (turn % 2 == 1) else (1 - first_seat)


def _log_entry_sig(entry) -> str:
    if isinstance(entry, dict):
        return f"{entry.get('turn', '')}|{entry.get('text', '')}"
    return f"|{entry}"


def _extract_new_log_entries(prev_tail: list[str], cur_logs: list | None) -> tuple[list, list[str]]:
    logs = list(cur_logs or [])
    sigs = [_log_entry_sig(e) for e in logs]
    if not prev_tail:
        return logs, sigs[-16:]
    max_ov = min(len(prev_tail), len(sigs))
    ov = 0
    for k in range(max_ov, 0, -1):
        if prev_tail[-k:] == sigs[:k]:
            ov = k
            break
    return logs[ov:], sigs[-16:]


def _match_full_deck_search_predicate(choice: dict, action_context: dict | None, cards_catalog: dict):
    """Exact Python mirror of `matchFullDeckSearchPredicate` in `training/determinize.mjs`.

    Returns a predicate `pred(card_def) -> bool` ONLY when the choice legally inspected
    the ENTIRE own deck (never for top-N peeks like Recon Directive or Pokégear!).
    """
    if not isinstance(choice, dict):
        return None
    if choice.get('view'):
        return None
    title = str(choice.get('title') or '')
    ctx_key = (action_context or {}).get('cardKey') if isinstance(action_context, dict) else None

    # Exclude top-N peeks / discard / hand / board choices
    if any(tok in title for tok in ('牌库上方', '牌库顶', '弃牌区', '手牌', '备战区', '战斗场', '附着于', '宝可梦身上')):
        return None

    # Exact full-deck search patterns (mirroring determinize.mjs lines 250-310)
    if title.startswith('伙伴宝芬') or title.startswith('友好宝芬') or (ctx_key == 'poffin' and '基础宝可梦' in title):
        return lambda c: c.get('kind') == 'pokemon' and int(c.get('stage', 0) or 0) == 0 and int(c.get('hp', 999) or 999) <= 70
    if title.startswith('嵌套球') or (ctx_key == 'nest' and '基础宝可梦' in title):
        return lambda c: c.get('kind') == 'pokemon' and int(c.get('stage', 0) or 0) == 0
    if title.startswith('高级球') or (ctx_key == 'ultra' and '宝可梦' in title and '弃' not in title):
        return lambda c: c.get('kind') == 'pokemon'
    if title.startswith('呼叫铃') or (ctx_key == 'fanRotom95' and '无色' in title):
        return lambda c: c.get('kind') == 'pokemon' and c.get('type') == 'C' and int(c.get('hp', 999) or 999) <= 100
    if title.startswith('大地容器') or (ctx_key == 'vessel' and '基本能量' in title and '弃' not in title):
        return lambda c: c.get('kind') == 'energy' and bool(c.get('basic'))
    if title.startswith('赤松') or (ctx_key == 'crispin' and '基本能量' in title and '加入手牌' not in title and '附着' not in title):
        return lambda c: c.get('kind') == 'energy' and bool(c.get('basic'))
    if title.startswith('能量输送PRO') or (ctx_key == 'energySearchPro' and '基本能量' in title):
        return lambda c: c.get('kind') == 'energy' and bool(c.get('basic'))
    if title.startswith('派帕') or ctx_key == 'arven':
        if '物品' in title:
            return lambda c: c.get('kind') == 'item'
        if '宝可梦道具' in title or '道具' in title:
            return lambda c: c.get('kind') == 'tool'
    if title.startswith('斗子') or ctx_key == 'hilda':
        if '进化宝可梦' in title:
            return lambda c: c.get('kind') == 'pokemon' and int(c.get('stage', 0) or 0) >= 1
        if '能量' in title:
            return lambda c: c.get('kind') == 'energy'
    if title.startswith('宝石搜寻') or (ctx_key == 'noctowl' and '训练家' in title):
        return lambda c: c.get('kind') in ('supporter', 'item', 'tool', 'stadium')
    if title.startswith('音速搜索') or (ctx_key == 'pidgeot4' and '牌库' in title):
        return lambda c: True
    if title.startswith('阿克罗玛的执念') or ctx_key == 'colress':
        if '竞技场' in title or '场地' in title:
            return lambda c: c.get('kind') == 'stadium'
        if '能量' in title:
            return lambda c: c.get('kind') == 'energy'
    if title.startswith('泰拉宝珠') or (ctx_key == 'teraOrb' and '太晶' in title):
        return lambda c: c.get('kind') == 'pokemon' and bool(c.get('tera'))
    if title.startswith('技术雷达') or (ctx_key == 'technoRadar' and '未来' in title and '弃' not in title):
        return lambda c: c.get('kind') == 'pokemon' and bool(c.get('future'))
    if title.startswith('蕾冠') or (ctx_key == 'jacq' and '进化宝可梦' in title):
        return lambda c: c.get('kind') == 'pokemon' and int(c.get('stage', 0) or 0) >= 1
    if title.startswith('丹瑜') or title.startswith('奇巴纳'):
        return None
    if '选择' in title and '张宝可梦加入手牌' in title:
        return lambda c: c.get('kind') == 'pokemon'
    return None


class PublicMemoryTracker:
    """Strictly cheat-free player-perspective memory tracker for Encoder v9."""

    def __init__(self, seat: int, catalog: dict, own_deck_list: dict[str, int] | None = None):
        self.seat = int(seat)
        self.catalog = catalog
        self.cards = (catalog or {}).get('cards') or {}
        self._name_to_keys: dict[str, list[str]] = {}
        for k, cdef in self.cards.items():
            nm = str((cdef or {}).get('name') or '')
            if nm:
                self._name_to_keys.setdefault(nm, []).append(k)
        for lst in self._name_to_keys.values():
            lst.sort()

        self.own_deck_list: dict[str, int] | None = dict(own_deck_list) if own_deck_list else None
        self.own_prize_exact: dict[str, int] = {}    # key -> exact known count in own.prizes (including 0!)
        self.known_opp_hand: dict[str, int] = {}     # key -> confirmed lower-bound count in opp.hand
        self.revealed_opp_keys: set[str] = set()     # all opp cardKeys legally observed in this game

        # Instance-level gained-this-turn hand tracking (exact across cancel/back)
        self._turn_scope: tuple | None = None
        self._turn_start_hand_ids: set[str] = set()
        self.own_gained_this_turn_ids: dict[str, str] = {}  # card.id -> cardKey currently in own.hand

        self._prev: dict | None = None
        self._pending_heavy_ball: dict | None = None
        self._seen_log_tail: list[str] = []
        self._last_opp_recovery_to_hand: bool = False

    def _resolve_key_by_name(self, name: str, opp_public: dict[str, int]) -> str | None:
        cands = self._name_to_keys.get(name.strip())
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        # Prefer printing already seen from opponent
        for k in cands:
            if opp_public.get(k, 0) > 0 or k in self.revealed_opp_keys:
                return k
        return cands[0]

    def _subtract_known_by_name(self, target: dict[str, int], name: str, n: int = 1) -> None:
        cands = self._name_to_keys.get(name.strip()) or []
        rem = int(n)
        for k in cands:
            if rem <= 0:
                break
            cur = target.get(k, 0)
            if cur > 0:
                take = min(cur, rem)
                if cur - take <= 0:
                    target.pop(k, None)
                else:
                    target[k] = cur - take
                rem -= take

    def _parse_card_name_list(self, body: str, opp_public: dict[str, int]) -> list[str]:
        out: list[str] = []
        for raw in re.split(r'[、,，]', body):
            part = raw.strip()
            if not part:
                continue
            m = re.match(r'^(.+?)[×xX*](\d+)$', part)
            if m:
                nm, cnt = m.group(1).strip(), int(m.group(2))
            else:
                nm, cnt = part, 1
            k = self._resolve_key_by_name(nm, opp_public)
            if k:
                out.extend([k] * max(1, cnt))
        return out

    def observe(self, packet: dict) -> None:
        """Update memory strictly from legal visible fields of `packet` for `self.seat`."""
        pkt_player = (packet or {}).get('player')
        if pkt_player is not None and int(pkt_player) != self.seat:
            return
        obs = (packet or {}).get('observation') or {}
        state = obs.get('state')
        if not isinstance(state, dict):
            return
        players = state.get('players') or []
        if len(players) < 2:
            return
        own = players[self.seat] or {}
        opp = players[1 - self.seat] or {}

        if self.own_deck_list is None and isinstance(own.get('deckList'), dict):
            self.own_deck_list = {str(k): int(v) for k, v in own['deckList'].items() if int(v) > 0}

        # 0. Track instance-level gained-this-turn hand cards (own turn only)
        cur_hand_by_id: dict[str, str] = {}
        for c in (own.get('hand') or []):
            if isinstance(c, dict) and not c.get('hidden') and c.get('id') and c.get('key'):
                cur_hand_by_id[str(c['id'])] = str(c['key'])
        cur_hand_ids = set(cur_hand_by_id.keys())
        scope = (state.get('phase'), state.get('turn'), state.get('current'))
        if scope != self._turn_scope:
            self._turn_scope = scope
            self._turn_start_hand_ids = set(cur_hand_ids)
        if state.get('phase') == 'play' and state.get('current') == self.seat:
            self.own_gained_this_turn_ids = {
                cid: ck for cid, ck in cur_hand_by_id.items() if cid not in self._turn_start_hand_ids
            }
        else:
            self.own_gained_this_turn_ids = {}

        cur_own_prizes_len = len(own.get('prizes') or [])
        cur_own_deck_len = len(own.get('deck') or [])
        cur_opp_deck_len = len(opp.get('deck') or [])
        cur_opp_hand_len = len(opp.get('hand') or [])
        cur_opp_public = _count_public_cards(state, 1 - self.seat)
        cur_opp_discard: dict[str, int] = {}
        for c in (opp.get('discard') or []):
            if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                _add_count(cur_opp_discard, c['key'], 1)
        cur_own_discard: dict[str, int] = {}
        for c in (own.get('discard') or []):
            if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                _add_count(cur_own_discard, c['key'], 1)

        # 1. Reconcile pending Hisuian Heavy Ball swap once choice finishes
        d = packet.get('decision') or {}
        if self._pending_heavy_ball is not None and d.get('kind') != 'choice':
            before_prizes = dict(self._pending_heavy_ball['prizes'])
            before_hand_ids = self._pending_heavy_ball['handIds']
            added_keys = [ck for cid, ck in cur_hand_by_id.items() if cid not in before_hand_ids]
            if len(added_keys) == 1 and before_prizes.get(added_keys[0], 0) > 0:
                before_prizes[added_keys[0]] -= 1
                before_prizes['heavyBall'] = before_prizes.get('heavyBall', 0) + 1
            if self.own_deck_list:
                for k in self.own_deck_list:
                    self.own_prize_exact[k] = int(before_prizes.get(k, 0))
            self._pending_heavy_ball = None

        # 2. Track prize-taking into own hand (sound invalidation when ambiguous!)
        if self._prev is not None and cur_own_prizes_len < self._prev['ownPrizesLen']:
            taken = self._prev['ownPrizesLen'] - cur_own_prizes_len
            added_keys = [ck for cid, ck in cur_hand_by_id.items() if cid not in self._prev['handIds']]
            if cur_own_deck_len == self._prev['ownDeckLen'] and len(added_keys) == taken:
                for ck in added_keys:
                    if ck in self.own_prize_exact:
                        self.own_prize_exact[ck] = max(0, self.own_prize_exact[ck] - 1)
            else:
                # Ambiguous simultaneous draw + prize take: keep confirmed 0s, revoke uncertain positives!
                for k in [k for k, v in self.own_prize_exact.items() if v > 0]:
                    del self.own_prize_exact[k]

        # 3. Chronological legal opponent hand reveal tracking from visible logs
        new_entries, next_tail = _extract_new_log_entries(self._seen_log_tail, state.get('logs'))
        self._seen_log_tail = next_tail
        opp_seat = 1 - self.seat
        opp_name = str(opp.get('name') or '')
        first_seat = int(state.get('first', 0) or 0)
        log_sub_by_name: dict[str, int] = {}
        added_in_logs: dict[str, int] = {}
        log_had_reset = False

        def _note_sub(nm: str, n: int = 1):
            if not nm or n <= 0:
                return
            self._subtract_known_by_name(self.known_opp_hand, nm, n)
            self._subtract_known_by_name(added_in_logs, nm, n)
            log_sub_by_name[nm] = log_sub_by_name.get(nm, 0) + n

        def _note_add(ck: str | None, n: int = 1):
            if not ck or n <= 0:
                return
            _add_count(self.known_opp_hand, ck, n)
            _add_count(added_in_logs, ck, n)
            self.revealed_opp_keys.add(ck)

        for entry in new_entries:
            turn = entry.get('turn') if isinstance(entry, dict) else None
            text = str(entry.get('text', '') if isinstance(entry, dict) else entry)
            if not text or (isinstance(turn, int) and turn < 1):
                continue
            owner = _turn_owner_seat(turn, first_seat)

            if ('双方手牌洗匀置于牌库底' in text) or (
                owner == opp_seat and any(tok in text for tok in ('重新洗手并抽', '弃掉全部手牌', '英武重抽'))
            ):
                self.known_opp_hand.clear()
                added_in_logs.clear()
                self._last_opp_recovery_to_hand = False
                log_had_reset = True
                continue

            if owner == self.seat:
                m_devo = re.match(r'^(.+?)退化为.+，移除的进化卡加入手牌', text)
                if m_devo:
                    _note_add(self._resolve_key_by_name(m_devo.group(1), cur_opp_public), 1)
                continue

            if owner != opp_seat:
                continue

            if opp_name and text in (f'{opp_name}使用夜间担架。', f'{opp_name}使用水莲的照顾。'):
                self._last_opp_recovery_to_hand = True
            elif opp_name and text == f'{opp_name}使用厉害钓竿。':
                self._last_opp_recovery_to_hand = False

            if opp_name and text.startswith(opp_name):
                rest = text[len(opp_name):]
                m = re.match(r'^使用(.+)。$', rest)
                if m:
                    played_name = m.group(1)
                    _note_sub(played_name, 1)
                    pk = self._resolve_key_by_name(played_name, cur_opp_public)
                    if pk and pk in OPP_HAND_RESET_CARDS:
                        self.known_opp_hand.clear()
                        added_in_logs.clear()
                        log_had_reset = True
                    continue
                for pat in (r'^打出(.+)。$', r'^附上(.+)。$', r'^将(.+)放入备战区。$', r'^将(.+)进化登场。$', r'^为.+附着(.+)。$'):
                    m = re.match(pat, rest)
                    if m:
                        _note_sub(m.group(1), 1)
                        break
                else:
                    m = re.match(r'^检索(.+)，并洗牌。$', rest)
                    if m:
                        body = m.group(1)
                        if '直接放入备战区' not in body and '无需向对手展示' not in body and body != '未选取卡牌':
                            for k in self._parse_card_name_list(body, cur_opp_public):
                                _note_add(k, 1)
                continue

            m = re.search(r'费用：弃掉(.+)。$', text) or re.match(r'^交易弃掉(.+)，抽\d+张牌。$', text)
            if m:
                for part in m.group(1).split('、'):
                    _note_sub(part.strip(), 1)
                continue
            m = re.match(r'^淘金潮弃掉\d+张手牌基本能量：(.+)；', text)
            if m:
                for part in m.group(1).split('、'):
                    _note_sub(part.strip(), 1)
                continue
            m = re.match(r'^赤松展示：(.+)。$', text)
            if m:
                for k in self._parse_card_name_list(m.group(1), cur_opp_public):
                    _note_add(k, 1)
                continue
            m = re.match(r'^赤松为.+附着(.+)（不占通常附能次数）。$', text)
            if m:
                _note_sub(m.group(1).strip(), 1)
                continue
            m = (
                re.match(r'^(?:派帕|捕虫套装|揽客)找到(.+?)(?:，其余洗回)?。$', text)
                or re.match(r'^(?:宝可装置3\.0|秘密箱|斗子|阿克罗玛的执念|能量输送PRO|能量回收)展示并加入手牌：(.+?)(?:，并洗牌)?。$', text)
                or re.match(r'^超级能量回收展示并回收：(.+)。$', text)
            )
            if m:
                for k in self._parse_card_name_list(m.group(1), cur_opp_public):
                    _note_add(k, 1)
                continue
            m = re.match(r'^酿光市回收(\d+)张基本雷能量。$', text)
            if m:
                lk = self._resolve_key_by_name('基本雷能量', cur_opp_public)
                if lk:
                    _note_add(lk, int(m.group(1)))
                continue
            m = re.match(r'^回收(.+)。$', text)
            if m:
                if self._last_opp_recovery_to_hand:
                    for k in self._parse_card_name_list(m.group(1), cur_opp_public):
                        _note_add(k, 1)
                self._last_opp_recovery_to_hand = False

        # 3b. Reconcile unlogged hand resets & public zone deltas
        if self._prev is not None and self.known_opp_hand:
            unlogged_reset = cur_opp_hand_len == 0
            if not unlogged_reset and not log_had_reset:
                if not new_entries and cur_opp_deck_len > self._prev['oppDeckLen']:
                    unlogged_reset = True
                if not unlogged_reset:
                    for k in OPP_HAND_RESET_CARDS:
                        if cur_opp_discard.get(k, 0) > self._prev['oppDiscard'].get(k, 0):
                            unlogged_reset = True
                            break
                if not unlogged_reset:
                    for k in OWN_HAND_RESET_CARDS:
                        if cur_own_discard.get(k, 0) > self._prev['ownDiscard'].get(k, 0):
                            unlogged_reset = True
                            break
            if unlogged_reset:
                self.known_opp_hand = {} if (cur_opp_hand_len == 0 or not added_in_logs) else dict(added_in_logs)
            if self.known_opp_hand:
                pub_delta_by_name: dict[str, int] = {}
                for k, cnt in cur_opp_public.items():
                    prev_cnt = self._prev['oppPublic'].get(k, 0)
                    nm = str((self.cards.get(k) or {}).get('name') or '')
                    if cnt > prev_cnt and nm:
                        pub_delta_by_name[nm] = pub_delta_by_name.get(nm, 0) + (cnt - prev_cnt)
                for nm, delta in pub_delta_by_name.items():
                    rem = delta - log_sub_by_name.get(nm, 0)
                    if rem > 0:
                        self._subtract_known_by_name(self.known_opp_hand, nm, rem)

        if cur_opp_hand_len == 0 or sum(self.known_opp_hand.values()) > cur_opp_hand_len:
            self.known_opp_hand.clear()

        # 4. Legal choice observations when it's our decision (Prize Check + Eri)
        if packet.get('player') == self.seat and d.get('kind') == 'choice':
            choice = d.get('choice') or {}
            title = str(choice.get('title') or '')
            if title.startswith('洗翠的沉重球') and isinstance(choice.get('view'), list):
                p_counts: dict[str, int] = {}
                for c in choice['view']:
                    if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                        _add_count(p_counts, c['key'], 1)
                if self.own_deck_list:
                    for k in self.own_deck_list:
                        self.own_prize_exact[k] = int(p_counts.get(k, 0))
                self._pending_heavy_ball = {'prizes': p_counts, 'handIds': set(cur_hand_ids)}
            elif title.startswith('枇琶') and isinstance(choice.get('view'), list):
                opp_hand: dict[str, int] = {}
                for c in choice['view']:
                    if isinstance(c, dict) and not c.get('hidden') and c.get('key'):
                        _add_count(opp_hand, c['key'], 1)
                        self.revealed_opp_keys.add(c['key'])
                self.known_opp_hand = opp_hand
            elif self.own_deck_list:
                pred = _match_full_deck_search_predicate(
                    choice, (packet.get('info') or {}).get('actionContext'), self.cards
                )
                if pred is not None:
                    seen_in_deck: dict[str, int] = {}
                    for o in (choice.get('options') or []):
                        card = (o or {}).get('card') if isinstance(o, dict) else None
                        if isinstance(card, dict) and not card.get('hidden') and card.get('key'):
                            _add_count(seen_in_deck, card['key'], 1)
                    public_own = _count_public_cards(state, self.seat)
                    for k, deck_total in self.own_deck_list.items():
                        cdef = self.cards.get(k)
                        if not isinstance(cdef, dict) or not pred(cdef):
                            continue
                        inferred = int(deck_total) - public_own.get(k, 0) - seen_in_deck.get(k, 0)
                        if 0 <= inferred <= cur_own_prizes_len:
                            self.own_prize_exact[k] = inferred

        # 5. Soundness clamp on `own_prize_exact`
        if self.own_deck_list:
            public_own = _count_public_cards(state, self.seat)
            pinned_sum = 0
            for k in list(self.own_prize_exact.keys()):
                rem = max(0, int(self.own_deck_list.get(k, 0)) - public_own.get(k, 0))
                if self.own_prize_exact[k] > rem:
                    self.own_prize_exact[k] = rem
                pinned_sum += self.own_prize_exact[k]
            if pinned_sum > cur_own_prizes_len:
                for k in [k for k, v in self.own_prize_exact.items() if v > 0]:
                    del self.own_prize_exact[k]

        # 6. Persistent revealed opponent archetype set (1b)
        for k in cur_opp_public:
            self.revealed_opp_keys.add(k)
        for k in self.known_opp_hand:
            self.revealed_opp_keys.add(k)

        self._prev = {
            'handIds': set(cur_hand_ids),
            'ownPrizesLen': cur_own_prizes_len,
            'ownDeckLen': cur_own_deck_len,
            'oppPublic': cur_opp_public,
            'oppDiscard': cur_opp_discard,
            'ownDiscard': cur_own_discard,
            'oppDeckLen': cur_opp_deck_len,
            'oppHandLen': cur_opp_hand_len,
        }

    def sync_from_belief(self, belief_export: dict | None) -> None:
        """Optionally synchronize exact prize & opponent hand memory from JS `BeliefTracker`."""
        if not isinstance(belief_export, dict):
            return
        if isinstance(belief_export.get('ownPrizeExact'), dict):
            self.own_prize_exact = {str(k): int(v) for k, v in belief_export['ownPrizeExact'].items()}
        if isinstance(belief_export.get('knownOppHand'), dict):
            self.known_opp_hand = {str(k): int(v) for k, v in belief_export['knownOppHand'].items() if int(v) > 0}
        if isinstance(belief_export.get('revealedOppKeys'), (list, set)):
            self.revealed_opp_keys.update(str(k) for k in belief_export['revealedOppKeys'] if k)

    def snapshot(self) -> 'PublicMemoryTracker':
        """Deep-copy for isolated simulation branches (never mutates real game memory)."""
        return copy.deepcopy(self)
