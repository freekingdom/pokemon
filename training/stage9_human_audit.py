"""Read-only generic Human-Likeness / Blunder Auditor for Stage 9/10 evaluation.

Strictly observational: NEVER influences AI decisions and NEVER imports/mutates any
frozen RL/Stage7/Guard files. Uses only generic engine packet fields, catalog rules,
and strictly turn-scoped public logs to measure unmistakable non-human blunders across
all decks:

Core metrics (bugs fixed in Stage 10):
1. `wastedTempTools`: Learner turn ended discarding a temporary TM tool (`tm`, `tmTurbo`,
   `tmDevo`) without having executed a tool attack (`index == 99`) that turn. Strictly
   deduplicated by tool entity ID and exact turn number (never re-counts old logs across
   turns or opponent discards). Also tracks `tmAttacksUsed`.
2. `contradictoryDiscards`: Learner explicitly tutored/recovered a non-basic-energy card
   *entity* (`card.id`) into hand and discarded that exact same card entity in the SAME
   turn (excludes different copies of the same card name and intentional basic-energy
   discard fodder).
3. `missedDirectKOs`: Learner turn had a legal attack with guaranteed direct KO
   (`ruleFacts.knockOut == True` / `knockOutPossible`), yet ended the turn without
   taking any KO.
4. `exposedExPromotions`: On an opponent-turn KO promotion where opponent still had >=2
   prizes left and learner had both an ex (2-prize) and non-ex (1-prize) bench Pokemon,
   learner promoted the ex AND that ex was passively KO'd within `turn + 2` WITHOUT
   having executed an attack (legitimate offensive promotions and 1-prize endgames are
   not penalized). Also tracks `koPromotionsTotal`.
5. `emptyVoluntarySearches`: Learner submitted 0 selections on a voluntary deck/discard
   search choice that had >=1 selectable non-hidden card option.

Specialized diagnostic metrics (added in Stage 10):
6. `overkillDamageCounters` (+ `overkillWastedCounters`): In spread damage-counter
   placement (e.g. Dragapult ex Phantom Dive / Hex Hurl), learner placed strictly more
   counters on a target than needed to KO it (or placed counters on an effect-protected
   target) even though another unprotected opponent bench Pokemon with >0 remaining HP
   existed.
7. `bypassedHandEntryAbilities`: On a voluntary direct-to-bench deck search (e.g.
   Buddy-Buddy Poffin / Nest Ball), learner selected a Pokemon whose catalog ability
   triggers only when played from hand to bench (`ability.effect == 'entry'`), wasting
   its entry ability.
8. `attackBreakingRetreats`: Learner already had a legal attack available before
   choosing `retreat`, retreated, and then ended the turn without attacking at all.
9. `ignoredPublicLethals`: Learner had non-trivial options during their turn, left a
   100% publicly visible, already-energized 0-condition opponent active lethal on the
   board at turn end, and immediately lost on opponent's very next turn.
"""

_TEMP_TM_KEYS = frozenset({'tm', 'tmTurbo', 'tmDevo'})
_NON_FIXED_DAMAGE_EFFECTS = frozenset({
    'tripleStab', 'makeRain', 'bellowingThunder', 'rage20', 'scream',
    'balloonBomb', 'luckyAttach', 'strangeHacking', 'tm', 'turbo', 'devo',
    'family', 'friend', 'flare', 'stadium', 'draw1', 'messenger', 'charmVoice',
    'joltCharge', 'copy', 'nightJoker', 'reviveDuskull', 'millOne',
    'discardDraw6', 'angelite', 'moonMirage', 'exRain',
})


def _card_key(card):
    return card.get('key') if isinstance(card, dict) else None


def _mon_top_card(mon):
    if not isinstance(mon, dict):
        return {}
    stack = mon.get('stack') or []
    return stack[-1] if stack and isinstance(stack[-1], dict) else {}


def _own_in_play_mons(player):
    if not isinstance(player, dict):
        return []
    mons = []
    if isinstance(player.get('active'), dict):
        mons.append(player['active'])
    for m in (player.get('bench') or []):
        if isinstance(m, dict):
            mons.append(m)
    return mons


def _parse_choice_int(opt):
    if not isinstance(opt, dict):
        return None
    if isinstance(opt.get('value'), (int, float)):
        return int(opt['value'])
    oid = opt.get('id')
    if isinstance(oid, str) and oid.isdigit():
        return int(oid)
    lbl = str(opt.get('label') or '')
    digits = ''
    for ch in lbl:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    return int(digits) if digits else None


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

        # Stage 10 specialized diagnostic metrics
        self.overkill_damage_counters = 0
        self.overkill_wasted_counters = 0
        self.bypassed_hand_entry_abilities = 0
        self.attack_breaking_retreats = 0
        self.ignored_public_lethals = 0

        # Per-turn tracking
        self._cur_turn = None
        self._turn_used_tm_attack = False
        self._turn_saw_direct_ko = False
        self._turn_took_ko = False
        self._turn_gained_card_ids = set()
        self._turn_own_tm_tools = set()  # {(mon_id, tool_id)}
        self._turn_retreated_when_attack_legal = False
        self._pending_retreat_when_attack_legal = None  # {'activeId': str, 'prevResId': str|None}
        self._turn_executed_attack = False
        self._turn_had_non_end_action = False

        # Cross-turn deduplication & pending confirmations
        self._seen_log_waste_turns = set()
        self._counted_wasted_tool_ids = set()
        self._seen_legacy_waste_logs = set()
        self._pending_entry_card_ids = set()
        self._counted_bypassed_entry_ids = set()
        self._pending_ex_promo = None  # {'monId': str, 'expireTurn': int}
        self._pending_public_lethal = None  # {'oppTurn': int, 'oppActiveId': str, 'ownActiveId': str}

        # Spread damage-counter placement sequence tracking (evaluated order-invariantly on commit)
        self._counter_initial_caps = None  # {monId: max useful counters}
        self._counter_expected_total = 0
        self._counter_action_id = None
        self._counter_prev_res_id = None
        self._counter_assigned = {}  # monId -> counters assigned so far in current spread choice
        self._pending_counter_mon_id = None

    def _card_rule(self, key):
        return self.cards.get(key) if key and isinstance(self.cards, dict) else None

    def _is_ex_mon(self, mon):
        top = _mon_top_card(mon)
        key = top.get('key')
        rule = self._card_rule(key)
        if rule is not None:
            return bool(rule.get('ex'))
        return bool(top.get('ex'))

    def _is_basic_energy(self, card):
        if not isinstance(card, dict):
            return False
        key = card.get('key')
        rule = self._card_rule(key)
        if isinstance(rule, dict):
            if rule.get('basic') and (rule.get('kind') == 'energy' or rule.get('energy')):
                return True
            if rule.get('kind') == 'energy' and rule.get('basic') is not False and key in {
                'grass', 'fire', 'water', 'lightning', 'psychic', 'fighting', 'dark', 'metal',
            }:
                return True
        return bool(card.get('basic') and card.get('energy'))

    def _is_hand_entry_ability_card(self, card):
        if not isinstance(card, dict):
            return False
        key = card.get('key')
        rule = self._card_rule(key)
        if isinstance(rule, dict):
            ab = rule.get('ability')
            if isinstance(ab, dict):
                if ab.get('effect') == 'entry':
                    return True
                text = str(ab.get('text') or '')
                if not rule.get('ex') and '从手牌' in text and '备战区' in text:
                    return True
        return key == 'hawlucha'

    def _mon_max_hp(self, mon, field_facts=None):
        if not isinstance(mon, dict):
            return 0
        mid = mon.get('id')
        ff_mons = (field_facts or {}).get('monsters') or {}
        if mid and mid in ff_mons and ff_mons[mid].get('maxHP'):
            return int(ff_mons[mid]['maxHP'])
        if mon.get('maxHp'):
            return int(mon['maxHp'])
        if mon.get('maxHP'):
            return int(mon['maxHP'])
        top = _mon_top_card(mon)
        rule = self._card_rule(top.get('key'))
        if isinstance(rule, dict) and rule.get('hp'):
            return int(rule['hp'])
        return int(top.get('hp') or 0)

    def _stadium_key(self, state):
        st = state.get('stadium')
        if isinstance(st, dict):
            card = st.get('card')
            if isinstance(card, dict):
                return card.get('key')
            return st.get('key')
        return None

    def _tool_key(self, mon, stadium_key=None):
        if stadium_key == 'jamming' or not isinstance(mon, dict):
            return None
        tool = mon.get('tool')
        return tool.get('key') if isinstance(tool, dict) else None

    def _mon_ability_effect(self, mon, state=None, owner_seat=None):
        if not isinstance(mon, dict):
            return None
        top = _mon_top_card(mon)
        rule = self._card_rule(top.get('key')) or {}
        ab = rule.get('ability')
        eff = ab.get('effect') if isinstance(ab, dict) else None
        if not eff or state is None:
            return eff
        stadium_key = self._stadium_key(state)
        if stadium_key == 'watchtower' and rule.get('type') == 'C':
            return None
        players = state.get('players') or []
        if len(players) < 2:
            return eff
        if owner_seat is None:
            for si, pl in enumerate(players):
                if any(m.get('id') == mon.get('id') for m in _own_in_play_mons(pl)):
                    owner_seat = si
                    break
        # Iron Thorns ex `initialization` suppresses non-future ex/ruleBox abilities unless suppressed by Flutter Mane
        if not rule.get('future') and (rule.get('ex') or rule.get('ruleBox')):
            for si, pl in enumerate(players):
                act = pl.get('active')
                if not isinstance(act, dict):
                    continue
                act_ab = self._mon_ability_effect(act)
                if act_ab == 'initialization':
                    opp_act = players[1 - si].get('active')
                    if self._mon_ability_effect(opp_act) != 'midnightFlutter':
                        return None
        # Flutter Mane `midnightFlutter` suppresses opposing active's ability (except midnightFlutter)
        if owner_seat is not None:
            pl = players[owner_seat]
            opp_act = players[1 - owner_seat].get('active')
            if isinstance(pl.get('active'), dict) and pl['active'].get('id') == mon.get('id'):
                if self._mon_ability_effect(opp_act) == 'midnightFlutter' and eff != 'midnightFlutter':
                    return None
        return eff

    def _is_sphere_protected(self, mon, is_bench, own_in_play, state=None, owner_seat=None):
        if not is_bench:
            return False
        return any(self._mon_ability_effect(m, state, owner_seat) == 'sphere' for m in own_in_play)

    def _is_effect_protected(self, mon, is_bench=False, own_in_play=None, state=None, owner_seat=None):
        if self._mon_ability_effect(mon, state, owner_seat) == 'veil':
            return True
        for e in (mon.get('energies') or []):
            if isinstance(e, dict) and e.get('key') == 'mist':
                return True
        if own_in_play and self._is_sphere_protected(mon, is_bench, own_in_play, state, owner_seat):
            return True
        return False

    def _is_bench_damage_protected(self, mon, is_bench, own_in_play, state=None, owner_seat=None):
        if not is_bench:
            return False
        if self._is_sphere_protected(mon, True, own_in_play, state, owner_seat):
            return True
        top = _mon_top_card(mon)
        rule = self._card_rule(top.get('key')) or {}
        if rule.get('tera'):
            return True
        # Matches dist/engine.js:501 (`!t.ex && inPlay(o).some(m => abilityEffect(m) === 'flower')`)
        if not rule.get('ex') and any(self._mon_ability_effect(m, state, owner_seat) == 'flower' for m in own_in_play):
            return True
        return False

    def _mon_has_dark_energy(self, mon, field_facts=None):
        mid = mon.get('id')
        ff_mons = (field_facts or {}).get('monsters') or {}
        # Trust engine-computed energyPool authoritatively whenever present (correctly handles luminous + other special energy!)
        if mid and mid in ff_mons and 'energyPool' in ff_mons[mid]:
            pool = ff_mons[mid].get('energyPool')
            if isinstance(pool, dict):
                return int(pool.get('D', 0) or 0) > 0 or int(pool.get('*', 0) or 0) > 0
            if isinstance(pool, (list, tuple, set)):
                return ('D' in pool) or ('*' in pool)
            if isinstance(pool, str):
                return ('D' in pool) or ('*' in pool)
            return False
        energies = [e for e in (mon.get('energies') or []) if isinstance(e, dict)]
        for e in energies:
            ek = e.get('key')
            if ek == 'luminous':
                # Matches dist/engine.js:53: luminous provides '*' ONLY if no other non-basic energy is attached
                has_other_special = any(
                    (other is not e and other.get('id') != e.get('id') and not self._is_basic_energy(other))
                    for other in energies
                )
                if not has_other_special:
                    return True
                continue
            if ek in ('dark', 'prism', 'legacy', 'legacyEnergy'):
                return True
            er = self._card_rule(ek) or {}
            if er.get('energy') == 'D':
                return True
        return False

    def _calc_direct_attack_hit(self, state, opp_active, opp_rule, opp_in_play, own_mon, own_in_play,
                                base_dmg, cur_hp, max_hp, is_bench=False, attack=None):
        """Mirror dist/engine.js:calculateDamage (lines 493-532) including endure, neutralization, tools, reductions."""
        if base_dmg <= 0 or cur_hp <= 0:
            return 0, False
        stadium_key = self._stadium_key(state)
        opp_seat = 1 - self.seat
        own_seat = self.seat
        players = state.get('players') or []
        own = players[own_seat]
        opp = players[opp_seat]
        own_top = _mon_top_card(own_mon)
        own_rule = self._card_rule(own_top.get('key')) or {}
        eff = (attack or {}).get('effect') or ''
        pierce = (eff == 'demolish')
        next_turn = int(state.get('turn', 0))

        opp_ab = self._mon_ability_effect(opp_active, state, opp_seat)
        own_ab = self._mon_ability_effect(own_mon, state, own_seat)
        opp_ex_or_rb = bool(opp_rule.get('ex') or opp_rule.get('ruleBox'))
        own_ex_or_rb = bool(own_rule.get('ex') or own_rule.get('ruleBox'))

        # Prevention checks (exact mirror of dist/engine.js:500-503)
        if not pierce and (
            (own_ab == 'safeguard' and opp_ex_or_rb)
            or (own_ab == 'cornerstone' and opp_ab)
            or (stadium_key == 'neutralization' and not own_ex_or_rb and opp_ex_or_rb)
        ):
            return 0, False
        if is_bench and self._is_bench_damage_protected(own_mon, True, own_in_play, state, own_seat):
            return 0, False
        if not pierce and own_mon.get('crownOpalTurn') == next_turn and opp_rule.get('stage', 0) == 0 and opp_rule.get('type') != 'C':
            return 0, False

        dmg = int(base_dmg)
        atk_tool = self._tool_key(opp_active, stadium_key)
        if not is_bench:
            if own_rule.get('ex'):
                if atk_tool == 'maxbelt':
                    dmg += 50
                if atk_tool == 'brave' and not opp_rule.get('ex'):
                    dmg += 30
            if atk_tool == 'defiance' and len(opp.get('prizes') or []) > len(own.get('prizes') or []):
                dmg += 30
            if atk_tool == 'bindingMochi' and opp_active.get('poisoned'):
                dmg += 40
            if atk_tool == 'vitality':
                dmg += 10
            if atk_tool == 'futureBooster' and opp_rule.get('future'):
                dmg += 20
            if opp_ab == 'compound' and own_ab:
                dmg += 50
            if opp_active.get('charmReductionTurn') == next_turn:
                dmg = max(0, dmg - 100)
            if not pierce and not (attack or {}).get('ignoreWeakness'):
                opp_type = opp_rule.get('type')
                # Weakness (including Fairy Zone turning Dragon weakness to Psychic)
                has_fairy_zone = any(self._mon_ability_effect(m, state, opp_seat) == 'fairyZone' for m in opp_in_play)
                own_weak = 'P' if (own_rule.get('type') == 'N' and has_fairy_zone) else own_rule.get('weak')
                if opp_type and own_weak == opp_type:
                    dmg *= 2
                if opp_type and own_rule.get('resist') == opp_type:
                    dmg -= 30
        else:
            if opp_active.get('charmReductionTurn') == next_turn:
                dmg = max(0, dmg - 100)

        if not pierce:
            def_tool = self._tool_key(own_mon, stadium_key)
            if (def_tool == 'rigidBand' and own_rule.get('stage') == 1) or (def_tool == 'rockChestplate' and own_rule.get('type') == 'F'):
                dmg -= 30
            if own_mon.get('damageReductionTurn') == next_turn:
                dmg -= 30
        dmg = max(0, dmg)

        # Resolute Heart (`endure`, e.g. full-HP Pikachu ex survives at 10 HP!)
        is_full_hp = (cur_hp >= max_hp and max_hp > 0)
        endured = (own_ab == 'endure' and is_full_hp and dmg >= max_hp)
        if endured:
            return max(0, cur_hp - 10), True
        return min(cur_hp, dmg), False

    def _effective_direct_prize_value(self, mon, stadium_key, own_legacy_used, bonus_amp=False):
        """Mirror dist/engine.js:731 prize calculation for direct attack-damage KO."""
        top = _mon_top_card(mon)
        rule = self._card_rule(top.get('key')) or {}
        prz = 2 if rule.get('ex') else 1
        if self._tool_key(mon, stadium_key) == 'luxuriousCape' and not rule.get('ex') and not rule.get('ruleBox'):
            prz += 1
        has_legacy = any(isinstance(e, dict) and e.get('key') == 'legacyEnergy' for e in (mon.get('energies') or []))
        uses_legacy = (has_legacy and not own_legacy_used)
        if uses_legacy:
            prz = max(0, prz - 1)
        if bonus_amp:
            prz += 1
        return prz, uses_legacy

    def _can_reach_lethal(self, target_hps, target_prizes, opp_prizes_left,
                          blast_chunks, max_blasts, adrena_count, opp_mon_damages,
                          spread_counters=0, spread_mask=None,
                          direct_ko_prizes=None, own_legacy_used=False, target_has_legacy=None):
        """Exact bounded solver: can opponent assign public blasts + per-entity adrena + exact knapsack spread counters to win?"""
        n = len(target_hps)
        if n == 0:
            return False

        def check_win(hps, spread_left):
            base_prizes = 0
            legacy_spent = bool(own_legacy_used)
            alive_non_spread = 0
            spread_items = []  # (need_counters, prize_val)
            for i in range(n):
                if hps[i] <= 0:
                    if direct_ko_prizes and direct_ko_prizes[i] is not None:
                        p_val = direct_ko_prizes[i]
                        # Legacy Energy only reduces prize count ONCE per player per game (dist/engine.js:731)
                        if target_has_legacy and target_has_legacy[i]:
                            if not legacy_spent:
                                legacy_spent = True
                            else:
                                p_val += 1
                        base_prizes += p_val
                    else:
                        base_prizes += target_prizes[i]
                elif spread_left > 0 and spread_mask and spread_mask[i]:
                    need = (hps[i] + 9) // 10
                    spread_items.append((need, target_prizes[i]))
                else:
                    alive_non_spread += 1
            if base_prizes >= opp_prizes_left or (alive_non_spread == 0 and not spread_items):
                return True
            if spread_left <= 0 or not spread_items:
                return False
            # Exact subset / 0-1 knapsack over unprotected bench targets (<= 5 items)
            if alive_non_spread == 0 and sum(need for need, _ in spread_items) <= spread_left:
                return True
            cap = int(spread_left)
            dp = [0] * (cap + 1)
            for need, prz in spread_items:
                if need <= cap:
                    for c in range(cap, need - 1, -1):
                        v = dp[c - need] + prz
                        if v > dp[c]:
                            dp[c] = v
            return (base_prizes + dp[cap]) >= opp_prizes_left

        def assign_adrena(rem_adrena, hps, src_dmgs):
            if check_win(hps, spread_counters):
                return True
            if rem_adrena <= 0:
                return False
            seen_src_caps = set()
            for si, sd in enumerate(src_dmgs):
                avail = min(30, (int(sd) // 10) * 10)
                if avail <= 0:
                    continue
                if (si, avail) in seen_src_caps:
                    continue
                seen_src_caps.add((si, avail))
                for ti in range(n):
                    if hps[ti] <= 0:
                        continue
                    use = min(avail, ((hps[ti] + 9) // 10) * 10)
                    if use <= 0:
                        continue
                    nxt_hps = list(hps)
                    nxt_hps[ti] = max(0, nxt_hps[ti] - use)
                    nxt_dmgs = list(src_dmgs)
                    nxt_dmgs[si] = max(0, nxt_dmgs[si] - use)
                    if assign_adrena(rem_adrena - 1, nxt_hps, nxt_dmgs):
                        return True
            return False

        def assign_blasts(idx, used, hps):
            if assign_adrena(adrena_count, hps, opp_mon_damages):
                return True
            if idx >= len(blast_chunks) or used >= max_blasts:
                return False
            if assign_blasts(idx + 1, used, hps):
                return True
            dmg = blast_chunks[idx]
            for i in range(n):
                if hps[i] <= 0:
                    continue
                nxt = list(hps)
                nxt[i] = max(0, nxt[i] - dmg)
                if assign_blasts(idx + 1, used + 1, nxt):
                    return True
            return False

        return assign_blasts(0, 0, list(target_hps))

    def _has_public_active_lethal(self, state, field_facts):
        """Conservative check for a 100% public, 0-condition opponent board lethal next turn.

        Mirrors dist/engine.js calculateDamage + resolveKOs + festival double-attack +
        per-entity adrena + cursedBlast + exact 0/1 knapsack spread counters.
        """
        players = state.get('players') or []
        if len(players) < 2:
            return False
        own = players[self.seat]
        opp = players[1 - self.seat]
        own_active = own.get('active')
        opp_active = opp.get('active')
        if not isinstance(own_active, dict) or not isinstance(opp_active, dict):
            return False
        opp_deck = opp.get('deck')
        if isinstance(opp_deck, list) and len(opp_deck) == 0:
            return False
        opp_prizes_left = len(opp.get('prizes') or [])
        own_prizes_left = len(own.get('prizes') or [])
        if opp_prizes_left <= 0:
            return False

        own_in_play = _own_in_play_mons(own)
        opp_in_play = _own_in_play_mons(opp)
        if not own_in_play or not opp_in_play:
            return False

        stadium_key = self._stadium_key(state)
        own_legacy_used = bool(own.get('legacyUsed'))
        opp_seat = 1 - self.seat

        target_max_hps = []
        target_hps = []
        target_prizes = []
        target_eff_prot = []
        target_bench_prot = []
        target_has_legacy = []
        for idx_m, m in enumerate(own_in_play):
            m_hp = self._mon_max_hp(m, field_facts)
            if m_hp <= 0:
                return False
            is_bench = (idx_m > 0)
            target_max_hps.append(m_hp)
            target_hps.append(max(0, m_hp - int(m.get('damage') or 0)))
            target_prizes.append(2 if self._is_ex_mon(m) else 1)
            target_eff_prot.append(self._is_effect_protected(m, is_bench=is_bench, own_in_play=own_in_play, state=state, owner_seat=self.seat))
            target_bench_prot.append((not is_bench) or self._is_bench_damage_protected(m, is_bench=True, own_in_play=own_in_play, state=state, owner_seat=self.seat))
            target_has_legacy.append(any(isinstance(e, dict) and e.get('key') == 'legacyEnergy' for e in (m.get('energies') or [])))

        damp_active = any(self._mon_ability_effect(m, state) == 'damp' for m in (own_in_play + opp_in_play))

        opp_mon_damages = [int(m.get('damage') or 0) for m in opp_in_play]
        adrena_count = 0
        blast_chunks = []
        for om in opp_in_play:
            ab = self._mon_ability_effect(om, state, opp_seat)
            if ab == 'adrena' and any(d >= 10 for d in opp_mon_damages) and self._mon_has_dark_energy(om, field_facts):
                adrena_count += 1
            elif ab == 'cursedBlast' and not damp_active:
                top_o = _mon_top_card(om)
                rule_o = self._card_rule(top_o.get('key')) or {}
                bc = int(rule_o.get('blastCounters') or 0)
                if bc > 0:
                    blast_chunks.append(bc * 10)

        max_blasts = max(0, min(len(blast_chunks), own_prizes_left - 1, len(opp_in_play) - 1))

        # Scenario 0: ability-only lethal (Munkidori + Cursed Blast without even needing an attack)
        if (adrena_count > 0 or max_blasts > 0) and self._can_reach_lethal(
            target_hps, target_prizes, opp_prizes_left,
            blast_chunks, max_blasts, adrena_count, opp_mon_damages,
        ):
            return True

        if opp_active.get('status') in ('asleep', 'paralyzed', 'confused'):
            return False
        next_turn = int(state.get('turn', 0))
        if opp_active.get('attackBlockedTurn') == next_turn:
            return False

        opp_top = _mon_top_card(opp_active)
        opp_rule = self._card_rule(opp_top.get('key')) or {}
        ff_mons = (field_facts or {}).get('monsters') or {}
        opp_ff = ff_mons.get(opp_active.get('id')) or {}
        ff_attacks = opp_ff.get('attacks') or []
        rule_attacks = opp_rule.get('attacks') or []
        if not ff_attacks or not rule_attacks:
            return False

        own_prizes_taken = max(0, 6 - own_prizes_left)
        opp_act_ab = self._mon_ability_effect(opp_active, state, opp_seat)
        opp_act_is_blast = (opp_act_ab == 'cursedBlast' and not damp_active)
        atk_blast_chunks = blast_chunks[1:] if opp_act_is_blast else blast_chunks
        atk_max_blasts = min(max_blasts, len(atk_blast_chunks))
        festival_hits = 2 if (opp_act_ab == 'festival' and stadium_key == 'grounds') else 1

        for fa in ff_attacks:
            idx = fa.get('index')
            if not isinstance(idx, int) or idx < 0 or idx >= len(rule_attacks):
                continue
            costs = fa.get('costs') or []
            if not any(isinstance(c, dict) and c.get('missing') == '' for c in costs):
                continue
            atk = rule_attacks[idx]
            if not isinstance(atk, dict):
                continue
            eff = atk.get('effect') or ''
            if eff in _NON_FIXED_DAMAGE_EFFECTS:
                continue

            if eff == 'ghostEye':
                hps = list(target_hps)
                if not target_eff_prot[0]:
                    hps[0] = max(0, hps[0] - 70)
                if self._can_reach_lethal(hps, target_prizes, opp_prizes_left, atk_blast_chunks, atk_max_blasts, adrena_count, opp_mon_damages):
                    return True
                continue

            base = int(atk.get('damage') or 0)
            if eff == 'wave':
                base = 20 * len(opp.get('bench') or [])
            if base <= 0:
                continue
            if eff == 'darkness':
                base += 30 * own_prizes_taken

            bonus_amp = (eff == 'amp')
            hits = festival_hits if idx != 99 else 1

            def apply_direct_hits(ti, is_bench_t, dmg_base, hp_cur, hit_count):
                h = hp_cur
                for _ in range(hit_count):
                    if h <= 0:
                        break
                    loss, _ = self._calc_direct_attack_hit(
                        state, opp_active, opp_rule, opp_in_play, own_in_play[ti], own_in_play,
                        dmg_base, h, target_max_hps[ti], is_bench=is_bench_t, attack=atk,
                    )
                    h = max(0, h - loss)
                return h

            if eff == 'snipe':
                for ti in range(len(own_in_play)):
                    if ti > 0 and target_bench_prot[ti]:
                        continue
                    hps = list(target_hps)
                    hps[ti] = apply_direct_hits(ti, ti > 0, base, hps[ti], hits)
                    d_prizes = [None] * len(own_in_play)
                    if hps[ti] <= 0:
                        d_prizes[ti], _ = self._effective_direct_prize_value(own_in_play[ti], stadium_key, own_legacy_used, bonus_amp=bonus_amp)
                    if self._can_reach_lethal(
                        hps, target_prizes, opp_prizes_left,
                        atk_blast_chunks, atk_max_blasts, adrena_count, opp_mon_damages,
                        direct_ko_prizes=d_prizes, own_legacy_used=own_legacy_used, target_has_legacy=target_has_legacy,
                    ):
                        return True
                continue

            # Fixed active hits (1 hit normally, or 2 hits for Festival Lead + Festival Grounds)
            base_hps = list(target_hps)
            base_hps[0] = apply_direct_hits(0, False, base, base_hps[0], hits)
            d_prizes_base = [None] * len(own_in_play)
            if base_hps[0] <= 0:
                d_prizes_base[0], _ = self._effective_direct_prize_value(own_in_play[0], stadium_key, own_legacy_used, bonus_amp=bonus_amp)

            # Note: if own.active has `endure` and was at full HP, a single pre-attack Munkidori/blast chip breaks `endure`!
            # Check both post-attack (no pre-chip) AND (if endure triggered and opponent has pre-attack chips) breaking endure first.
            endure_broken_candidates = [(base_hps, d_prizes_base, adrena_count, opp_mon_damages, atk_blast_chunks, atk_max_blasts)]
            if (self._mon_ability_effect(own_active, state, self.seat) == 'endure'
                    and target_hps[0] >= target_max_hps[0]
                    and base_hps[0] == 10):
                # If opponent has an adrena chip (>=10) they can break endure BEFORE attacking!
                if adrena_count > 0:
                    for si, sd in enumerate(opp_mon_damages):
                        if sd >= 10:
                            chip_hps = list(target_hps)
                            chip_hps[0] = max(0, chip_hps[0] - 10)
                            chip_hps[0] = apply_direct_hits(0, False, base, chip_hps[0], hits)
                            chip_dp = [None] * len(own_in_play)
                            if chip_hps[0] <= 0:
                                chip_dp[0], _ = self._effective_direct_prize_value(own_in_play[0], stadium_key, own_legacy_used, bonus_amp=bonus_amp)
                            nxt_dmgs = list(opp_mon_damages)
                            nxt_dmgs[si] -= 10
                            endure_broken_candidates.append((chip_hps, chip_dp, adrena_count - 1, nxt_dmgs, atk_blast_chunks, atk_max_blasts))
                            break

            for cand_hps, cand_dp, c_adrena, c_dmgs, c_blasts, c_max_b in endure_broken_candidates:
                if eff in ('phantom', 'hexHurl'):
                    spread_n = 6 if eff == 'phantom' else 2
                    spread_mask = [False] + [not target_eff_prot[i] for i in range(1, len(own_in_play))]
                    if self._can_reach_lethal(
                        cand_hps, target_prizes, opp_prizes_left,
                        c_blasts, c_max_b, c_adrena, c_dmgs,
                        spread_counters=spread_n, spread_mask=spread_mask,
                        direct_ko_prizes=cand_dp, own_legacy_used=own_legacy_used, target_has_legacy=target_has_legacy,
                    ):
                        return True
                elif eff in ('shadowbullet', 'fireCannon', 'torrentialPump'):
                    bench_dmg = 30 if eff == 'shadowbullet' else (90 if eff == 'fireCannon' else 120)
                    if eff == 'torrentialPump' and len(opp_active.get('energies') or []) < 3:
                        bench_dmg = 0
                    if bench_dmg > 0 and len(own_in_play) > 1:
                        for bi in range(1, len(own_in_play)):
                            hps = list(cand_hps)
                            dp_row = list(cand_dp)
                            if not target_bench_prot[bi]:
                                hps[bi] = apply_direct_hits(bi, True, bench_dmg, hps[bi], 1)
                                if hps[bi] <= 0:
                                    dp_row[bi], _ = self._effective_direct_prize_value(own_in_play[bi], stadium_key, own_legacy_used, bonus_amp=False)
                            if self._can_reach_lethal(
                                hps, target_prizes, opp_prizes_left,
                                c_blasts, c_max_b, c_adrena, c_dmgs,
                                direct_ko_prizes=dp_row, own_legacy_used=own_legacy_used, target_has_legacy=target_has_legacy,
                            ):
                                return True
                    else:
                        if self._can_reach_lethal(
                            cand_hps, target_prizes, opp_prizes_left,
                            c_blasts, c_max_b, c_adrena, c_dmgs,
                            direct_ko_prizes=cand_dp, own_legacy_used=own_legacy_used, target_has_legacy=target_has_legacy,
                        ):
                            return True
                else:
                    if self._can_reach_lethal(
                        cand_hps, target_prizes, opp_prizes_left,
                        c_blasts, c_max_b, c_adrena, c_dmgs,
                        direct_ko_prizes=cand_dp, own_legacy_used=own_legacy_used, target_has_legacy=target_has_legacy,
                    ):
                        return True
        return False

    def _discard_counter_sequence(self):
        self._counter_initial_caps = None
        self._counter_expected_total = 0
        self._counter_action_id = None
        self._counter_prev_res_id = None
        self._counter_assigned = {}
        self._pending_counter_mon_id = None

    def _commit_counter_sequence(self):
        if self._counter_initial_caps is not None and self._counter_assigned:
            total_placed = sum(int(v) for v in self._counter_assigned.values())
            if self._counter_expected_total <= 0 or total_placed >= self._counter_expected_total:
                max_useful = min(total_placed, sum(int(c) for c in self._counter_initial_caps.values()))
                actual_useful = sum(
                    min(int(cnt), int(self._counter_initial_caps.get(mid, 0)))
                    for mid, cnt in self._counter_assigned.items()
                )
                avoidable_waste = max(0, max_useful - actual_useful)
                if avoidable_waste > 0:
                    self.overkill_damage_counters += 1
                    self.overkill_wasted_counters += int(avoidable_waste)
        self._discard_counter_sequence()

    def _finalize_turn_metrics(self):
        self._commit_counter_sequence()
        if self._cur_turn is None:
            return
        if self._turn_saw_direct_ko and not self._turn_took_ko:
            self.missed_direct_kos += 1
        if self._turn_retreated_when_attack_legal and not self._turn_executed_attack:
            self.attack_breaking_retreats += 1
        self._turn_saw_direct_ko = False
        self._turn_took_ko = False
        self._turn_retreated_when_attack_legal = False
        self._pending_retreat_when_attack_legal = None
        self._turn_executed_attack = False

    def _reset_turn(self, turn):
        self._finalize_turn_metrics()
        self._cur_turn = turn
        self._turn_used_tm_attack = False
        self._turn_saw_direct_ko = False
        self._turn_took_ko = False
        self._turn_gained_card_ids = set()
        self._turn_own_tm_tools = set()
        self._turn_retreated_when_attack_legal = False
        self._pending_retreat_when_attack_legal = None
        self._turn_executed_attack = False
        self._turn_had_non_end_action = False
        self._pending_entry_card_ids = set()

    def _record_own_tm_tools(self, own):
        for m in _own_in_play_mons(own):
            tool = m.get('tool')
            if isinstance(tool, dict) and tool.get('key') in _TEMP_TM_KEYS and tool.get('id') and m.get('id'):
                self._turn_own_tm_tools.add((m['id'], tool['id']))

    def observe_before_decision(self, packet, selection):
        """Call right when learner submits a final `selection` on `packet`."""
        if not packet or not selection:
            return
        obs = packet.get('observation') or {}
        state = obs.get('state') or {}
        field_facts = obs.get('fieldFacts') or {}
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
        if state.get('current') == self.seat:
            self._record_own_tm_tools(own)

        cur_hand_ids = {c.get('id') for c in (own.get('hand') or []) if isinstance(c, dict) and c.get('id')}

        decision = packet.get('decision') or {}
        kind = decision.get('kind')

        if kind == 'action' and state.get('current') == self.seat:
            # New top-level action commits any completed spread counter placement sequence
            self._commit_counter_sequence()
            self._pending_entry_card_ids.clear()
            # If a previous pending retreat was not confirmed by observe_after_packet, check state fallback and clear
            if self._pending_retreat_when_attack_legal is not None:
                prev_act_id = self._pending_retreat_when_attack_legal.get('activeId')
                cur_act_id = (own.get('active') or {}).get('id')
                if bool((own.get('flags') or {}).get('retreated')) or (prev_act_id and cur_act_id and cur_act_id != prev_act_id):
                    self._turn_retreated_when_attack_legal = True
                self._pending_retreat_when_attack_legal = None

            cands = decision.get('candidates') or []
            has_legal_attack = False
            for c in cands:
                act = c.get('action') or {}
                atype = act.get('type')
                if atype and atype != 'end' and atype != 'concede':
                    self._turn_had_non_end_action = True
                if atype == 'attack':
                    has_legal_attack = True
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
                atype = act.get('type')
                if atype == 'attack':
                    self._turn_executed_attack = True
                    if act.get('index') == 99:
                        self._turn_used_tm_attack = True
                        self.tm_attacks_used += 1
                    # If the promoted ex actually executes an attack, it was an offensive promotion, not passive exposure
                    if (self._pending_ex_promo is not None
                            and isinstance(own.get('active'), dict)
                            and own['active'].get('id') == self._pending_ex_promo.get('monId')):
                        self._pending_ex_promo = None
                elif atype == 'retreat' and has_legal_attack:
                    prev_res = (packet.get('info') or {}).get('lastActionResult') or {}
                    self._pending_retreat_when_attack_legal = {
                        'activeId': (own.get('active') or {}).get('id'),
                        'prevResId': prev_res.get('id'),
                    }

        elif kind == 'choice':
            choice = decision.get('choice') or {}
            options = choice.get('options') or []
            op = selection.get('operation', 'select')
            sel_ids = set(selection.get('ids') or [])
            title = str(choice.get('title') or '')

            # Cancelling a retreat choice immediately clears pending attack-breaking retreat
            if state.get('current') == self.seat and op == 'cancel' and self._pending_retreat_when_attack_legal is not None:
                self._pending_retreat_when_attack_legal = None

            # 0a) Spread damage-counter target selection (e.g. Phantom Dive / Hex Hurl)
            if state.get('current') == self.seat and '选择放置伤害指示物的备战目标' in title:
                if op == 'back':
                    self._counter_assigned = {}
                    self._pending_counter_mon_id = None
                elif op == 'select' and sel_ids:
                    if self._counter_initial_caps is None:
                        caps = {}
                        for o in options:
                            om = o.get('mon')
                            if not isinstance(om, dict) or not om.get('id'):
                                continue
                            if '保护生效' in str(o.get('hint') or ''):
                                caps[om['id']] = 0
                            else:
                                o_hp = self._mon_max_hp(om, field_facts)
                                o_rem = max(0, o_hp - int(om.get('damage') or 0))
                                caps[om['id']] = (o_rem + 9) // 10 if o_rem > 0 else 0
                        self._counter_initial_caps = caps
                        pkt_info = packet.get('info') or {}
                        self._counter_action_id = pkt_info.get('engineActionId')
                        self._counter_prev_res_id = (pkt_info.get('lastActionResult') or {}).get('id')
                        # Parse expected total remaining counters from title ('还剩6个')
                        if '还剩' in title:
                            tail = title.split('还剩', 1)[1]
                            digits = ''
                            for ch in tail:
                                if ch.isdigit():
                                    digits += ch
                                elif digits:
                                    break
                            if digits:
                                self._counter_expected_total = int(digits)
                    chosen_opt = next((o for o in options if o.get('id') in sel_ids and isinstance(o.get('mon'), dict)), None)
                    self._pending_counter_mon_id = chosen_opt['mon'].get('id') if chosen_opt is not None else None
                return

            # 0b) Spread damage-counter count selection
            if state.get('current') == self.seat and '分配几个' in title and self._pending_counter_mon_id is not None:
                if op == 'back':
                    self._pending_counter_mon_id = None
                elif op == 'select' and sel_ids:
                    chosen_opt = next((o for o in options if o.get('id') in sel_ids), None)
                    cnt = _parse_choice_int(chosen_opt)
                    mid = self._pending_counter_mon_id
                    self._pending_counter_mon_id = None
                    if cnt is not None and cnt > 0 and mid:
                        max_avail = max((_parse_choice_int(o) or 0) for o in options) if options else 0
                        if self._counter_expected_total <= 0 and max_avail > 0:
                            self._counter_expected_total = max_avail
                        self._counter_assigned[mid] = int(self._counter_assigned.get(mid, 0)) + cnt
                        # Defer committing until observe_after_packet confirms attack completion (or non-truncated end),
                        # so truncation mid-prize-pick after placing all 6 counters discards cleanly instead of false-flagging!
                return

            # 1) Opponent-turn KO promotion audit (ex vs non-ex bench choice)
            # Only arm when opponent still has >= 2 prizes left (at 1 prize, 1-prize vs 2-prize has identical prize risk).
            if (state.get('current') != self.seat
                    and own.get('active') is None
                    and opp.get('active') is not None
                    and len(opp.get('prizes') or []) >= 2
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
            # 2a) Record explicitly tutored / recovered non-basic-energy card *entities* into hand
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
                        if cid and cid not in cur_hand_ids and not self._is_basic_energy(o['card']):
                            self._turn_gained_card_ids.add(cid)

            # 2b) Contradictory hand discard (exact same non-basic-energy card entity tutored THIS turn)
            if is_hand_discard:
                for o in options:
                    if o.get('id') in sel_ids and isinstance(o.get('card'), dict):
                        cid = o['card'].get('id')
                        if cid and cid in self._turn_gained_card_ids and not self._is_basic_energy(o['card']):
                            self.contradictory_discards += 1
                            self._turn_gained_card_ids.discard(cid)

            # 2c) Direct-to-bench deck search bypassing hand-to-bench entry abilities (e.g. Poffin/Nest Ball/Artazon -> Hawlucha)
            # Detect immediately when title specifies bench, AND arm state-based confirmation for all non-hand searches
            # (Poffin/Artazon/Call for Family titles omit '备战区', so observe_after_packet checks if the picked card landed directly on bench!).
            if (state.get('current') == self.seat
                    and op == 'select' and bool(sel_ids)
                    and not is_hand_discard
                    and '弃掉' not in title
                    and bool(options)
                    and not any(isinstance(o.get('mon'), dict) for o in options)
                    and not any((o.get('card') or {}).get('hidden') for o in options)
                    and (int(choice.get('min', 0)) == 0 or len(options) > int(choice.get('min', 0)))):
                is_explicit_bench_title = ('备战区' in title)
                for o in options:
                    if o.get('id') in sel_ids and isinstance(o.get('card'), dict):
                        cid = o['card'].get('id')
                        if cid and cid not in cur_hand_ids and self._is_hand_entry_ability_card(o['card']):
                            if is_explicit_bench_title:
                                if cid not in self._counted_bypassed_entry_ids:
                                    self._counted_bypassed_entry_ids.add(cid)
                                    self.bypassed_hand_entry_abilities += 1
                            else:
                                self._pending_entry_card_ids.add(cid)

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
        obs = packet.get('observation') or {}
        state = obs.get('state') or {}
        field_facts = obs.get('fieldFacts') or {}
        players = state.get('players') or []
        if len(players) < 2:
            return
        turn = int(state.get('turn', 0))
        own = players[self.seat]
        opp = players[1 - self.seat]

        if state.get('current') == self.seat and self._cur_turn == turn:
            self._record_own_tm_tools(own)

        # Confirm state-based direct-to-bench entry-ability bypass (e.g. Buddy-Buddy Poffin / Artazon -> Hawlucha)
        if self._pending_entry_card_ids:
            bench_card_ids = {
                c.get('id')
                for m in (own.get('bench') or [])
                if isinstance(m, dict)
                for c in (m.get('stack') or [])
                if isinstance(c, dict) and c.get('id')
            }
            hand_card_ids = {
                c.get('id') for c in (own.get('hand') or [])
                if isinstance(c, dict) and c.get('id')
            }
            for cid in list(self._pending_entry_card_ids):
                if cid in bench_card_ids and cid not in self._counted_bypassed_entry_ids:
                    self._counted_bypassed_entry_ids.add(cid)
                    self.bypassed_hand_entry_abilities += 1
                    self._pending_entry_card_ids.discard(cid)
                elif cid in hand_card_ids:
                    # Landed in hand (e.g. Ultra Ball) -> legitimate hand tutor, NOT bypassed!
                    self._pending_entry_card_ids.discard(cid)

        # P2 guard: if episode was truncated or THIS counter action was interrupted/cancelled mid-choice (including
        # mid-prize-pick AFTER placing all 6 counters), discard cleanly; commit ONLY once this attack completes!
        info = packet.get('info') or {}
        last_res = info.get('lastActionResult') or {}
        if self._counter_initial_caps is not None:
            res_id = last_res.get('id')
            is_this_action_res = (
                (self._counter_action_id is not None and res_id == self._counter_action_id)
                or (
                    self._counter_action_id is None
                    and last_res.get('type') == 'attack'
                    and (res_id is None or res_id != self._counter_prev_res_id)
                )
            )
            is_this_action_aborted = (
                last_res.get('status') in ('cancelled', 'interrupted', 'failed') and is_this_action_res
            )
            if packet.get('truncated') or info.get('interruptedAction') or is_this_action_aborted:
                self._discard_counter_sequence()
            elif last_res.get('status') == 'completed' and is_this_action_res:
                self._commit_counter_sequence()

        # Confirm or clear pending attack-breaking retreat strictly when retreat completes or cancels
        if self._pending_retreat_when_attack_legal is not None:
            prev_res_id = self._pending_retreat_when_attack_legal.get('prevResId')
            res_id = last_res.get('id')
            is_fresh_retreat_res = (
                last_res.get('seat') == self.seat
                and last_res.get('type') == 'retreat'
                and (res_id is None or res_id != prev_res_id)
            )
            if is_fresh_retreat_res:
                if last_res.get('status') == 'completed':
                    self._turn_retreated_when_attack_legal = True
                self._pending_retreat_when_attack_legal = None
            else:
                dec_kind = (packet.get('decision') or {}).get('kind')
                if dec_kind in (None, 'action'):
                    prev_act_id = self._pending_retreat_when_attack_legal.get('activeId')
                    cur_act_id = (own.get('active') or {}).get('id')
                    if bool((own.get('flags') or {}).get('retreated')) or (prev_act_id and cur_act_id and cur_act_id != prev_act_id):
                        self._turn_retreated_when_attack_legal = True
                    self._pending_retreat_when_attack_legal = None

        # Detect learner taking a KO during learner's turn (via lastActionResult or opponent KO turn)
        if last_res.get('seat') == self.seat:
            atk = last_res.get('attack') or {}
            if (atk.get('knockOuts', 0) or 0) > 0 or (atk.get('counterKOs', 0) or 0) > 0:
                self._turn_took_ko = True
        if self._cur_turn is not None and opp.get('koTurn') == self._cur_turn:
            self._turn_took_ko = True

        # Detect wasted temporary TM tool discarded at end of learner's turn without using index==99.
        # Strictly deduplicated by tool entity ID and exact turn number so old logs are NEVER re-counted.
        if (self._cur_turn is not None
                and not self._turn_used_tm_attack
                and self._cur_turn not in self._seen_log_waste_turns
                and (turn > self._cur_turn or state.get('phase') == 'finished')):
            in_play_mons = _own_in_play_mons(own)
            in_play_mon_ids = {m.get('id') for m in in_play_mons if m.get('id')}
            in_play_tool_ids = {
                m['tool'].get('id')
                for m in in_play_mons
                if isinstance(m.get('tool'), dict) and m['tool'].get('id')
            }
            discard_ids = {
                c.get('id') for c in (own.get('discard') or [])
                if isinstance(c, dict) and c.get('id')
            }
            state_wasted = 0
            for mid, tid in list(self._turn_own_tm_tools):
                # Only count state-based discard if the holder Pokemon survived in play (not KO'd)
                # and the TM tool moved off it into discard at turn end.
                if (tid not in self._counted_wasted_tool_ids
                        and mid in in_play_mon_ids
                        and tid not in in_play_tool_ids
                        and tid in discard_ids):
                    self._counted_wasted_tool_ids.add(tid)
                    state_wasted += 1
            if state_wasted > 0:
                self.wasted_temp_tools += state_wasted
                self._seen_log_waste_turns.add(self._cur_turn)
            else:
                logs = state.get('logs') or []
                for entry in reversed(logs):
                    if isinstance(entry, dict):
                        e_turn = entry.get('turn')
                        e_text = str(entry.get('text') or '')
                        if e_turn == self._cur_turn and '回合结束，弃掉招式学习器' in e_text:
                            self.wasted_temp_tools += 1
                            self._seen_log_waste_turns.add(self._cur_turn)
                            break
                    elif isinstance(entry, str):
                        if '回合结束，弃掉招式学习器' in entry and entry not in self._seen_legacy_waste_logs:
                            self._seen_legacy_waste_logs.add(entry)
                            self.wasted_temp_tools += 1
                            self._seen_log_waste_turns.add(self._cur_turn)
                            break

        # Detect exposed ex promotion getting KO'd before expiring
        if self._pending_ex_promo is not None:
            mon_id = self._pending_ex_promo['monId']
            exp_turn = self._pending_ex_promo['expireTurn']
            in_play_ids = {m.get('id') for m in _own_in_play_mons(own) if m.get('id')}
            if mon_id not in in_play_ids:
                if own.get('koTurn') == turn or own.get('damageKoTurn') == turn:
                    self.exposed_ex_promotions += 1
                self._pending_ex_promo = None
            elif turn > exp_turn:
                self._pending_ex_promo = None

        # Confirm or clear pending public lethal from previous learner turn
        if self._pending_public_lethal is not None:
            opp_turn = self._pending_public_lethal['oppTurn']
            if state.get('phase') == 'finished':
                if state.get('winner') == (1 - self.seat) and turn <= opp_turn:
                    self.ignored_public_lethals += 1
                self._pending_public_lethal = None
            elif turn > opp_turn:
                self._pending_public_lethal = None

        # Finalize turn-level metrics when turn advances away from learner or game finishes
        if self._cur_turn is not None and (
            state.get('phase') == 'finished' or state.get('current') != self.seat
        ):
            # Arm public lethal tracker right when handing control to opponent in play phase
            if (state.get('phase') == 'play'
                    and state.get('current') == (1 - self.seat)
                    and turn == self._cur_turn + 1
                    and self._turn_had_non_end_action
                    and self._pending_public_lethal is None
                    and self._has_public_active_lethal(state, field_facts)):
                self._pending_public_lethal = {
                    'oppTurn': turn,
                    'oppActiveId': (opp.get('active') or {}).get('id'),
                    'ownActiveId': (own.get('active') or {}).get('id'),
                }
            self._finalize_turn_metrics()
            self._turn_own_tm_tools = set()
            self._turn_had_non_end_action = False

    def summary(self):
        self._commit_counter_sequence()
        total = (
            self.wasted_temp_tools
            + self.contradictory_discards
            + self.missed_direct_kos
            + self.exposed_ex_promotions
            + self.empty_voluntary_searches
            + self.overkill_damage_counters
            + self.bypassed_hand_entry_abilities
            + self.attack_breaking_retreats
            + self.ignored_public_lethals
        )
        return {
            'wastedTempTools': self.wasted_temp_tools,
            'tmAttacksUsed': self.tm_attacks_used,
            'contradictoryDiscards': self.contradictory_discards,
            'missedDirectKOs': self.missed_direct_kos,
            'exposedExPromotions': self.exposed_ex_promotions,
            'emptyVoluntarySearches': self.empty_voluntary_searches,
            'overkillDamageCounters': self.overkill_damage_counters,
            'overkillWastedCounters': self.overkill_wasted_counters,
            'bypassedHandEntryAbilities': self.bypassed_hand_entry_abilities,
            'attackBreakingRetreats': self.attack_breaking_retreats,
            'ignoredPublicLethals': self.ignored_public_lethals,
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
        'overkillDamageCounters',
        'overkillWastedCounters',
        'bypassedHandEntryAbilities',
        'attackBreakingRetreats',
        'ignoredPublicLethals',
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
