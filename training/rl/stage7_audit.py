"""Read-only, transaction-aware diagnostics. Never change observation, mask or reward."""
from collections import Counter
from .session import PolicySession


def field(player):
    return [m for m in [player['active'], *player['bench']] if m]


def energy_map(player):
    return {e['id']: (m['id'], m['stack'][-1]['key'], e['key'])
            for m in field(player) for e in m['energies']}


class AuditSession(PolicySession):
    def __init__(self, encoder, config):
        super().__init__(encoder, config)
        self.extras = set(config['stage7']['new_keys'])
        self.in_deck, self.seen, self.used = set(), set(), set()
        self.stats = Counter()
        self.targets, self.evolutions = Counter(), Counter()
        self.transactions = None
        self.turns, self.attacked, self.charged = set(), set(), set()
        self.events = []

    def forced_request(self, packet):
        # Called before each learner decision (also for automatically resolved menus).
        player = packet['observation']['state']['players'][packet['player']]
        self.in_deck.update(self.extras.intersection(player.get('deckList', {})))
        self.seen.update(c['key'] for c in player['hand'] if c.get('key') in self.extras)
        request = super().forced_request(packet)
        if request:
            self._choice(packet, request)
        return request

    def begin_step(self, packet, index, diagnostics, value, capture_trace=True):
        result = super().begin_step(packet, index, diagnostics, value, capture_trace)
        d = packet['decision']
        if d['kind'] == 'action':
            state = packet['observation']['state']
            own = state['players'][packet['player']]
            candidate = d['candidates'][index]
            kind = candidate['action']['type']
            key = candidate['features'].get('cardKey')
            if kind == 'attack':
                key = own['active']['stack'][-1]['key']
            self.transactions = dict(id=d['id'], seat=packet['player'], turn=state['turn'],
                                     phase=state['phase'], kind=kind, key=key,
                                     energy=energy_map(own), tops={m['stack'][-1]['id'] for m in field(own)},
                                     excess=0, options=set())
        elif result[2]:
            self._choice(packet, result[2])
        return result

    def _choice(self, packet, request):
        tx = self.transactions
        if not tx or packet['info'].get('engineActionId') != tx['id']:
            return
        choice = packet['decision']['choice']
        resource = choice.get('resource', {})
        if request['operation'] == 'select' and resource.get('kind') == 'damage':
            spent = len(request['ids'])
            kos = [p['count'] for p in resource['plans'] if p['knockOut']]
            tx['excess'] = max(0, spent - min(kos)) if kos else 0
        if tx['key'] == 'joltik' and tx['kind'] == 'attack':
            for o in choice['options']:
                if o.get('mon') and o['mon'].get('stack'):
                    tx['options'].add(o['mon']['stack'][-1]['key'])

    def result(self, packet):
        super().result(packet)
        self._settle(packet)

    def finish_step(self, packet, controller, token, selection, after, trace):
        result = super().finish_step(packet, controller, token, selection, after, trace)
        self._settle(after)
        return result

    def _settle(self, packet):
        tx = self.transactions
        r = packet['info'].get('lastActionResult')
        if not tx or not r or tx['id'] != r['id']:
            return
        self.transactions = None
        if r['status'] != 'completed':
            return
        kind, key, turn = tx['kind'], tx['key'], tx['turn']
        if kind in ('play', 'attack', 'ability') and key in self.extras:
            self.used.add(key)
        if tx['phase'] != 'play':
            return
        self.turns.add(turn)
        own = packet['observation']['state']['players'][tx['seat']]
        for mon in field(own):
            top = mon['stack'][-1]
            if top['id'] not in tx['tops'] and len(mon['stack']) > 1:
                self.evolutions[top['key']] += 1
                self.stats['evolutions'] += 1
                if top['key'] in self.extras:
                    self.used.add(top['key'])
        targets = Counter()
        for cid, (mid, name, energy) in energy_map(own).items():
            if cid not in tx['energy'] or tx['energy'][cid][0] != mid:
                targets[name] += 1
                if energy in self.extras:
                    self.used.add(energy)
        if targets:
            self.stats['energyAddedOrMoved'] += sum(targets.values())
            self.events.append(dict(turn=turn, source=key, type=kind, targets=dict(targets)))
        if kind == 'attack':
            self.attacked.add(turn)
            if key == 'joltik' and targets:
                self.charged.add(turn)
                self.targets.update(targets)
                self.events[-1]['options'] = sorted(tx['options'])
                self.stats['chargesWithIronHandsOption'] += int('ironHands' in tx['options'])
            self.stats['extraEnergyAboveKO'] += tx['excess']
            self.stats['overKOAttacks'] += int(tx['excess'] > 0)

    def summary(self):
        stats = self.stats.copy()
        stats.update(ownTurns=len(self.turns), attackTurns=len(self.attacked),
                     consecutivePairs=sum(t+2 in self.attacked for t in self.attacked),
                     noAttackGames=int(not self.attacked), chargeTurns=len(self.charged))
        # Do not score a missing follow-up when the game already ended.
        for gap in (2, 4):
            labels = [t+gap for t in self.charged if t+gap in self.turns]
            stats[f'afterCharge{gap//2}Turns'] = len(labels)
            stats[f'afterCharge{gap//2}Attacks'] = sum(t in self.attacked for t in labels)
        audit = dict(inDeck=sorted(self.in_deck), seenInHand=sorted(self.seen), used=sorted(self.used),
                     stats=dict(stats), joltikTargets=dict(self.targets), evolutionCounts=dict(self.evolutions),
                     attackTurns=sorted(self.attacked), energyEvents=self.events)
        return dict(super().summary(), stage7=audit)
