"""Read-only generic Human-Likeness / Blunder Auditor for Stage 9 evaluation.

Strictly observational: NEVER influences AI decisions and NEVER imports/mutates any
frozen RL/Stage7/Guard files. Uses only generic engine packet fields & public logs to
measure unmistakable non-human blunders across all 19 decks:

1. `wastedTempTools`: Learner turn ended discarding a temporary TM tool without having
   executed a tool attack (`index == 99`) that turn. Also tracks `tmAttacksUsed`.
2. `contradictoryDiscards`: Learner tutored/recovered a card key into hand and then
   discarded that exact same card key as a hand discard cost in the SAME turn.
3. `missedDirectKOs`: Learner turn had a legal attack with guaranteed direct KO
   (`ruleFacts.knockOut == True`), yet ended the turn without taking any KO.
4. `exposedExPromotions`: On an opponent-turn KO promotion where learner had both an
   ex (2-prize) and non-ex (1-prize) bench Pokemon, learner promoted the ex AND that ex
   was KO'd before learner's turn finished / on opponent's immediate reply turn.
5. `emptyVoluntarySearches`: Learner submitted 0 selections on a voluntary search choice
   that had >=1 selectable non-hidden card option.
"""


def _card_key(card):
    return card.get('key') if isinstance(card, dict) else None


def _mon_top_card(mon):
    if not isinstance(mon, dict):
        return {}
    stack = mon.get('stack') or []
    return stack[-1] if stack and isinstance(stack[-1], dict) else {}


class HumanBlunderAuditor:
    """Per-episode read-only observer for a single learner seat."""

    def __init__(self, learner_seat: int, catalog: dict = None):
        self.seat = int(learner_seat)
        self.cards = (catalog or {}).get('cards') or {}
        self.wasted_temp_tools = 0
        self.tm_attacks_used = 0
        self.contradictory_discards = 0
        self.missed_direct_kos = 0
        self.exposed_ex_promotions = 0
        self.empty_voluntary_searches = 0
        self.ko_promotions_total = 0

        # Per-turn tracking
        self._cur_turn = None
        self._turn_used_tm_attack = False
        self._turn_saw_direct_ko = False
        self._turn_took_ko = False
        self._turn_gained_keys = set()
        self._seen_log_waste_turns = set()
        self._pending_ex_promo = None  # {'monId': str, 'expireTurn': int}

    def _is_ex_mon(self, mon):
        top = _mon_top_card(mon)
        key = top.get('key')
        if key and key in self.cards:
            return bool(self.cards[key].get('ex'))
        return bool(top.get('ex'))

    def _reset_turn(self, turn):
        if self._cur_turn is not None and self._turn_saw_direct_ko and not self._turn_took_ko:
            self.missed_direct_kos += 1
        self._cur_turn = turn
        self._turn_used_tm_attack = False
        self._turn_saw_direct_ko = False
        self._turn_took_ko = False
        self._turn_gained_keys = set()

    def observe_before_decision(self, packet, selection):
        """Call right when learner submits a final `selection` on `packet`."""
        if not packet or not selection:
            return
        state = (packet.get('observation') or {}).get('state') or {}
        if state.get('phase') != 'play':
            return
        seat = int(packet.get('player', -1))
        if seat != self.seat:
            return
        turn = int(state.get('turn', 0))
        players = state.get('players') or []
        if len(players) < 2:
            return
        own = players[self.seat]
        opp = players[1 - self.seat]

        if state.get('current') == self.seat and turn != self._cur_turn:
            self._reset_turn(turn)

        cur_hand_ids = {c.get('id') for c in (own.get('hand') or []) if isinstance(c, dict) and c.get('id')}

        decision = packet.get('decision') or {}
        kind = decision.get('kind')

        if kind == 'action' and state.get('current') == self.seat:
            cands = decision.get('candidates') or []
            for c in cands:
                act = c.get('action') or {}
                if act.get('type') == 'attack':
                    rf = (c.get('features') or {}).get('ruleFacts') or {}
                    if not rf.get('conditional'):
                        if rf.get('knockOut') or rf.get('activeKnockOut'):
                            self._turn_saw_direct_ko = True
                        else:
                            opts = rf.get('options') or []
                            atks = ((opts[0].get('before') or {}).get('attacks') or []) if opts else []
                            act_idx = act.get('index')
                            for a_info in atks:
                                if (a_info.get('index') == act_idx
                                        and a_info.get('usable')
                                        and a_info.get('knockOutPossible')):
                                    self._turn_saw_direct_ko = True
                                    break
            chosen = next((c for c in cands if c.get('id') == selection.get('actionId')), None)
            if chosen is not None:
                act = chosen.get('action') or {}
                if act.get('type') == 'attack' and act.get('index') == 99:
                    self._turn_used_tm_attack = True
                    self.tm_attacks_used += 1

        elif kind == 'choice':
            choice = decision.get('choice') or {}
            options = choice.get('options') or []
            op = selection.get('operation', 'select')
            sel_ids = set(selection.get('ids') or [])
            title = str(choice.get('title') or '')

            # 1) Opponent-turn KO promotion audit (ex vs non-ex bench choice)
            if (state.get('current') != self.seat
                    and own.get('active') is None
                    and opp.get('active') is not None
                    and len(own.get('bench') or []) >= 2
                    and options and all(isinstance(o.get('mon'), dict) for o in options)):
                self.ko_promotions_total += 1
                has_non_ex = any(not self._is_ex_mon(o['mon']) for o in options)
                chosen_opt = next((o for o in options if o.get('id') in sel_ids), None)
                if op == 'select' and has_non_ex and chosen_opt and self._is_ex_mon(chosen_opt['mon']):
                    self._pending_ex_promo = {
                        'monId': chosen_opt['mon'].get('id'),
                        'expireTurn': turn + 2,
                    }

            is_hand_discard = (
                state.get('current') == self.seat
                and op == 'select' and bool(sel_ids)
                and ('弃掉' in title or '弃牌' in title)
                and bool(options)
                and all(isinstance(o.get('card'), dict) and o['card'].get('id') in cur_hand_ids for o in options)
            )
            # 2a) Record explicitly tutored / recovered cards into hand (excludes random draw!)
            if (state.get('current') == self.seat
                    and op == 'select' and bool(sel_ids)
                    and not is_hand_discard
                    and bool(options)
                    and not any(isinstance(o.get('mon'), dict) for o in options)
                    and not any((o.get('card') or {}).get('hidden') for o in options)
                    and '备战区' not in title and '附着' not in title and '进化' not in title):
                for o in options:
                    if o.get('id') in sel_ids and isinstance(o.get('card'), dict):
                        cid = o['card'].get('id')
                        if cid and cid not in cur_hand_ids:
                            ck = _card_key(o['card'])
                            if ck:
                                self._turn_gained_keys.add(ck)

            # 2b) Contradictory hand discard (discarding a card key explicitly tutored/recovered THIS turn!)
            if is_hand_discard:
                for o in options:
                    if o.get('id') in sel_ids:
                        ck = _card_key(o.get('card'))
                        if ck and ck in self._turn_gained_keys:
                            self.contradictory_discards += 1
                            self._turn_gained_keys.discard(ck)

            # 3) Empty voluntary deck search (0 picked when selectable options existed)
            if (state.get('current') == self.seat
                    and op == 'select' and len(sel_ids) == 0
                    and int(choice.get('min', 0)) == 0
                    and int(choice.get('max', 0)) >= 1
                    and not choice.get('view')
                    and options
                    and not any((o.get('card') or {}).get('hidden') for o in options)
                    and not any(isinstance(o.get('mon'), dict) for o in options)
                    and not all(isinstance(o.get('card'), dict) and o['card'].get('id') in cur_hand_ids for o in options)
                    and '可选' not in title):
                self.empty_voluntary_searches += 1

    def observe_after_packet(self, packet):
        """Call on every post-step packet (both learner and opponent transitions)."""
        if not packet:
            return
        state = (packet.get('observation') or {}).get('state') or {}
        players = state.get('players') or []
        if len(players) < 2:
            return
        turn = int(state.get('turn', 0))
        own = players[self.seat]
        opp = players[1 - self.seat]

        # Detect learner taking a KO during learner's turn (via lastActionResult or opponent prize/KO change)
        last_res = (packet.get('info') or {}).get('lastActionResult') or {}
        if last_res.get('seat') == self.seat:
            atk = last_res.get('attack') or {}
            if (atk.get('knockOuts', 0) or 0) > 0 or (atk.get('counterKOs', 0) or 0) > 0:
                self._turn_took_ko = True
        if self._cur_turn is not None and opp.get('koTurn') == self._cur_turn:
            self._turn_took_ko = True

        # Detect wasted temporary TM tool discarded at end of learner's turn without using index==99
        if self._cur_turn is not None and not self._turn_used_tm_attack:
            if self._cur_turn not in self._seen_log_waste_turns and turn > self._cur_turn:
                logs = state.get('logs') or []
                for line in reversed(logs):
                    s_line = str(line)
                    if '回合开始，抽1张牌' in s_line:
                        continue
                    if '回合结束，弃掉招式学习器' in s_line:
                        self.wasted_temp_tools += 1
                        self._seen_log_waste_turns.add(self._cur_turn)
                        break

        # Detect exposed ex promotion getting KO'd before expiring
        # (Check `own.koTurn == turn` or `damageKoTurn == turn` because engine pauses for prize-pick BEFORE shrinking opp.prizes!)
        if self._pending_ex_promo is not None:
            mon_id = self._pending_ex_promo['monId']
            exp_turn = self._pending_ex_promo['expireTurn']
            in_play_ids = {m.get('id') for m in ([own.get('active')] + list(own.get('bench') or [])) if isinstance(m, dict)}
            if mon_id not in in_play_ids:
                if own.get('koTurn') == turn or own.get('damageKoTurn') == turn:
                    self.exposed_ex_promotions += 1
                self._pending_ex_promo = None
            elif turn > exp_turn:
                self._pending_ex_promo = None

        # Finalize missed direct KO when turn advances away from learner or game finishes
        if self._cur_turn is not None and (
            state.get('phase') == 'finished' or state.get('current') != self.seat
        ):
            if self._turn_saw_direct_ko and not self._turn_took_ko:
                self.missed_direct_kos += 1
            self._turn_saw_direct_ko = False
            self._turn_took_ko = False

    def summary(self):
        total = (
            self.wasted_temp_tools
            + self.contradictory_discards
            + self.missed_direct_kos
            + self.exposed_ex_promotions
            + self.empty_voluntary_searches
        )
        return {
            'wastedTempTools': self.wasted_temp_tools,
            'tmAttacksUsed': self.tm_attacks_used,
            'contradictoryDiscards': self.contradictory_discards,
            'missedDirectKOs': self.missed_direct_kos,
            'exposedExPromotions': self.exposed_ex_promotions,
            'emptyVoluntarySearches': self.empty_voluntary_searches,
            'koPromotionsTotal': self.ko_promotions_total,
            'totalBlunders': total,
        }


def aggregate_human_audits(episodes):
    keys = (
        'wastedTempTools',
        'tmAttacksUsed',
        'contradictoryDiscards',
        'missedDirectKOs',
        'exposedExPromotions',
        'emptyVoluntarySearches',
        'koPromotionsTotal',
        'totalBlunders',
    )
    totals = {k: 0 for k in keys}
    n = 0
    for ep in episodes or []:
        ha = ep.get('humanAudit')
        if not isinstance(ha, dict):
            continue
        n += 1
        for k in keys:
            totals[k] += int(ha.get(k, 0) or 0)
    totals['games'] = n
    totals['blundersPer100Games'] = round(100.0 * totals['totalBlunders'] / max(1, n), 2)
    return totals
