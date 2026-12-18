"""Pure player-relative numeric features; IDs/seed/log text never become features."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .history import HISTORY_LENGTH,HISTORY_DIM,HISTORY_STATS_DIM,ACTION_STATS_DIM,OUTCOMES,normalized_title
from .facts import (
    projection_dim,projection_vector,mode_id,PENDING_DIM,EFFECT_DIM,EFFECT_DIM_V5,effect_vector,
)

ENCODER_VERSION = 8
DECK_IDS = ('preset-festival', 'preset-gholdengo')
TYPES = 'GRWLPFDMC*'
KINDS = ('pokemon', 'supporter', 'item', 'tool', 'stadium', 'energy')
OPERATIONS = ('play', 'ready', 'end', 'retreat', 'ability', 'setupReturn', 'attack', 'stadium', 'concede', 'option', 'finish', 'cancel', 'back')
STATUSES = (None, 'asleep', 'paralyzed', 'confused')


def onehot(value, choices):
    return [float(value == item) for item in choices]


def typed(text):
    return [str(text).count(t) / 8 for t in TYPES]


@dataclass
class Encoded:
    board_cards: np.ndarray
    board_tools: np.ndarray
    board_energy: np.ndarray
    board: np.ndarray
    bags: np.ndarray
    global_features: np.ndarray
    context: int
    candidate_cards: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray
    recent_cards: np.ndarray
    recent_features: np.ndarray
    pending_cards: np.ndarray
    pending_features: np.ndarray
    candidate_modes: np.ndarray


class Encoder:
    def __init__(self, catalog, *, legacy=False, encoder_version=None):
        if legacy and encoder_version is not None and encoder_version!=3:
            raise ValueError('Cannot combine legacy=True with non-v3 encoder_version')
        if encoder_version is not None and encoder_version not in (5, 7, ENCODER_VERSION):
            raise ValueError(f'Unsupported encoder_version: {encoder_version}')
        self.legacy=legacy
        self.encoder_version=3 if legacy else (encoder_version if encoder_version is not None else ENCODER_VERSION)
        self.include_attack_choice=not legacy and self.encoder_version>=7
        self.include_night_attack_index=not legacy and self.encoder_version>=8
        self.catalog = catalog
        self.keys = ['<none>'] + sorted(catalog['cards'])
        self.ids = {k: i for i, k in enumerate(self.keys)}
        self.max_attacks = max(len(c.get('attacks', [])) for c in catalog['cards'].values()) + 1
        effects = sorted({a.get('effect', '') for c in catalog['cards'].values() for a in c.get('attacks', [])})
        abilities = sorted({(c.get('ability') or {}).get('effect', '') for c in catalog['cards'].values()})
        self.static = np.zeros((len(self.keys), len(self.card_features({}, effects, abilities))), dtype=np.float32)
        for key, c in catalog['cards'].items():
            self.static[self.ids[key]] = self.card_features(c, effects, abilities)
        self.board_dim = 24 + len(TYPES) * 2 + self.max_attacks * (5+2*len(TYPES))
        self.global_dim = 35+HISTORY_STATS_DIM+(0 if legacy else 2)
        self.action_stats_offset=len(OPERATIONS)+(39 if self.include_night_attack_index else 36)
        self.projection_offset=self.action_stats_offset+ACTION_STATS_DIM
        self.effect_offset = self.projection_offset+projection_dim(self.max_attacks,TYPES)
        effect_width = 0 if legacy else (EFFECT_DIM if self.include_attack_choice else EFFECT_DIM_V5)
        self.candidate_dim=self.effect_offset+effect_width
        code=hashlib.sha256()
        for name in ('encoding.py','choices.py','network.py','history.py','session.py','facts.py','ppo.py','rollout.py'):
            code.update(Path(__file__).with_name(name).read_bytes())
        self.metadata = {'encoderVersion': self.encoder_version, 'rulesFingerprint': catalog['rulesFingerprint'],
                         'keys': self.keys, 'maxAttacks': self.max_attacks,'boardDim':self.board_dim,
                         'globalDim':self.global_dim,'candidateDim':self.candidate_dim,'historyLength':HISTORY_LENGTH,
                         'creditAssignment':'joint_engine_actions_v2','encoderCode':code.hexdigest()}
        self.metadata['layoutFingerprint'] = hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def card_features(c, effects, abilities):
        attacks = c.get('attacks', [])
        return (onehot(c.get('kind'), KINDS) + onehot(c.get('type') or c.get('energy'), TYPES)
                + [c.get('hp', 0)/600, c.get('retreat', 0)/8, (c.get('stage') or 0)/2]
                + [float(bool(c.get(k))) for k in ('ex', 'tera', 'ace', 'basic', 'future', 'ancient', 'n')]
                + [float(any(a.get('effect', '') == e for a in attacks)) for e in effects]
                + onehot((c.get('ability') or {}).get('effect', ''), abilities)
                + [max([a.get('damage', 0) or 0 for a in attacks] or [0])/600]
                + typed(''.join(a.get('cost','') for a in attacks)))

    def key(self, card):
        if not card or card.get('hidden'):
            return 0
        key = card.get('key')
        if key not in self.ids:
            raise ValueError(f'Unknown card key: {key}')
        return self.ids[key]

    def encode(self, packet, controller=None, history=None):
        state = packet['observation']['state']
        seat = packet['player']
        own, other = state['players'][seat], state['players'][1-seat]
        facts = packet['observation'].get('fieldFacts', {}).get('monsters', {})
        board_cards = np.zeros(18, dtype=np.int64)
        board_tools = np.zeros(18, dtype=np.int64)
        board_energy = np.zeros((18,len(self.keys)), dtype=np.float32)
        board = np.zeros((18, self.board_dim), dtype=np.float32)
        zones = {}
        bags = np.zeros((8, len(self.keys)), dtype=np.float32)
        for side, p in enumerate((own, other)):
            if len(p['bench']) > 8:
                raise ValueError('Board capacity exceeded; refusing silent feature truncation')
            for slot, mon in enumerate([p['active']] + p['bench']):
                if not mon:
                    continue
                row = side*9 + slot
                c = mon['stack'][-1]
                board_cards[row] = self.key(c)
                board_tools[row] = self.key(mon.get('tool'))
                for energy in mon['energies']:
                    board_energy[row,self.key(energy)] += 1/10
                f = facts.get(mon['id'], {})
                maximum = f.get('maxHP', self.catalog['cards'][c['key']].get('hp', 0))
                energy_keys = [e['key'] for e in mon['energies']]
                flag = own.get('flags', {}) if side == 0 else {}
                values = [1, float(side == 0), float(slot == 0), slot/8, maximum/600,
                          mon['damage']/600, max(0, maximum-mon['damage'])/600,
                          len(mon['stack'])/3, len(mon['energies'])/10,
                          f.get('retreatCost', 0)/8, float(mon.get('used') == state['turn']),
                          float(mon.get('born', -1) < state['turn']), float(mon.get('evolved', -1) == state['turn'])]
                values += onehot(mon.get('status'), STATUSES)
                values += [float(bool(mon.get(k))) for k in ('poisoned', 'burned')]
                values += [float(mon.get(k) == state['turn']) for k in ('attackBlockedTurn', 'retreatBlockedTurn', 'damageReductionTurn', 'crownOpalTurn')]
                values += [float(bool(flag.get('combo')))]
                values += typed(''.join(f.get('energyPool', [])))
                values += [energy_keys.count(k)/10 for k in ('grass','fire','water','lightning','psychic','fighting','dark','metal','neoUpper','reversal')]
                moves = {a['index']: a for a in f.get('attacks', [])}
                indices = list(range(self.max_attacks-1)) + [99]
                for index in indices:
                    move = moves.get(index)
                    costs = move.get('costs', []) if move else []
                    representative=min(costs,key=lambda c:len(c['missing'])) if costs else {'cost':'','missing':''}
                    values += [float(move is not None), float(any(not c['missing'] for c in costs)),
                               min([len(c['missing']) for c in costs] or [0])/8,
                               min([len(c['cost']) for c in costs] or [0])/8, len(costs)/8]
                    values += typed(representative['cost'])+typed(representative['missing'])
                assert len(values) == self.board_dim
                board[row] = values
                zones[mon['id']] = (c, side, slot, 'field')
                for item in mon['stack'] + mon['energies'] + ([mon['tool']] if mon.get('tool') else []):
                    if side == 0:
                        bags[4, self.key(item)] += 1/60
                    zones[item['id']] = (item, side, slot, 'field')
                # A stack top can share its ID with the Pokemon. Field identity
                # always refers to the visible top, never the original basic.
                zones[mon['id']] = (c, side, slot, 'field')
        for side, p in enumerate((own, other)):
            for c in p['discard']:
                bags[1+side, self.key(c)] += 1/60
                zones[c['id']] = (c, side, -1, 'discard')
        for c in own['hand']:
            bags[0, self.key(c)] += 1/60
            zones[c['id']] = (c, 0, -1, 'hand')
        for key, count in own.get('deckList', {}).items():
            bags[3, self.ids[key]] = count/60
        for c in packet['observation'].get('knownDeckTop', {}).get('cards', []):
            bags[5, self.key(c)] += 1/(max(1, c['position'])*10)
        context = (packet.get('info', {}).get('actionContext') or {}) if (packet.get('decision') or {}).get('kind')=='choice' else {}
        context_card = {'key': context['cardKey']} if context.get('cardKey') and (packet.get('decision') or {}).get('kind')=='choice' else None
        selected = controller.selected if controller else []
        d = packet.get('decision') or {}
        choice = d.get('choice', {})
        options = choice.get('options', [])
        for index,c in enumerate(choice.get('view') or []):
            bags[7,self.key(c)] += 1/(index+1)
        for index in selected:
            if options[index].get('card'):
                bags[6, self.key(options[index]['card'])] += 1/60
        global_values = [float(state['phase']=='setup'), float(state['phase']=='play'), state['turn']/200,
                         float(state['current']==seat), float(state['first']==seat)]
        for side,p in enumerate((own, other)):
            global_values += ([0.0]*6 if side==1 and state['phase']=='setup' else
                              [len(p[z])/60 for z in ('hand','deck','discard')] + [len(p['prizes'])/6, p['turns']/100, float(bool(p.get('lastKO')))])
        flags = own.get('flags', {})
        global_values += [float(bool(flags.get(k))) for k in ('energy','supporter','retreated','stadium','combo','flip','quick','subjugatingChains')]
        global_values += [float(d.get('kind')=='choice'), choice.get('min',0)/60, choice.get('max',0)/60,
                          len(selected)/60, choice.get('energyCost',0)/10,
                          sum(options[i].get('energyUnits',0) for i in selected)/10,
                          float(state.get('stadium') is not None), len(options)/60,
                          float(state.get('setupDone',[False,False])[seat]), float(state.get('setupDone',[False,False])[1-seat])]
        global_values += history.vector() if history else [0.]*HISTORY_STATS_DIM
        if not self.legacy:
            amount=controller.amount if controller else None
            global_values.extend([float(controller is not None and controller.plans is not None),
                                  -1. if amount is None else amount/10])
        assert len(global_values) == self.global_dim
        if state.get('stadium'):
            bags[4, self.key(state['stadium']['card'])] += 1/60
        tokens, mask = controller.menu() if controller else ([], [])
        candidate_cards, rows, candidate_modes = [], [], []
        for token, legal in zip(tokens, mask):
            option = options[token.index] if token.kind=='option' else {}
            candidate = d['candidates'][token.index] if token.kind=='action' else {}
            action = candidate.get('action', {})
            source = zones.get(action.get('id'))
            target_id = option.get('mon',{}).get('id') or option.get('card',{}).get('id')
            location = zones.get(target_id)
            mon = option.get('mon') or {}
            c = candidate.get('features',{}).get('cardKey')
            source_card = {'key':c} if c else source[0] if source else context_card
            night_raw = action.get('nightId') or ''
            night_parts = night_raw.split('/') if night_raw else []
            night_source = night_parts[0] if night_parts else ''
            night_index = int(night_parts[1]) if len(night_parts) > 1 and night_parts[1].isdigit() else None
            night = zones.get(night_source)
            borrowed_card = option.get('card')
            if self.include_night_attack_index and token.kind=='action' and borrowed_card is None:
                if night is not None:
                    borrowed_card = night[0]
                elif action.get('copyIndex') is not None and other.get('active'):
                    borrowed_card = other['active']['stack'][-1]
            candidate_cards.append([self.key(source_card), self.key(borrowed_card), self.key(mon.get('tool'))])
            operation = action.get('type', token.kind)
            values = onehot(operation, OPERATIONS)
            values += [float(legal), float(token.index in selected), float(bool(option.get('card',{}).get('hidden'))),
                       option.get('value',0)/10, option.get('energyUnits',0)/8,
                       (token.index+1)/max(1,len(options)) if token.kind=='option' and choice.get('view') else 0,
                       float(location is not None), float(location is not None and location[1]==0),
                       (location[2]+1)/9 if location else 0,
                       float(source is not None), (source[2]+1)/9 if source else 0,
                       float(bool(mon)), mon.get('damage',0)/600, len(mon.get('energies',[]))/10,
                       float(operation=='play' and source is not None and source[3]=='hand')]
            values += onehot(location[3] if location else None, ('field','discard','hand'))
            values += [float(action.get('index')==i) for i in (0,1,2,99)]
            values += [float(action.get('copyIndex')==i) for i in (0,1,2)]
            values += [float(night is not None), (night[2]+1)/9 if night else 0]
            if self.include_night_attack_index:
                values += [float(night_index==i) for i in (0,1,2)]
            values += [float('back' in d.get('allowedOperations',[])), float('cancel' in d.get('allowedOperations',[])),
                       choice.get('min',0)/60, choice.get('max',0)/60, len(selected)/60,
                       float(controller.plans is None and valid_finish(choice, selected)) if choice and controller else 0,
                       float(operation=='attack'), float(operation=='ability'), float(operation=='setupReturn')]
            values += history.stats(packet,candidate) if history and token.kind=='action' else [0.]*ACTION_STATS_DIM
            rule_facts=option.get('ruleFacts') if token.kind=='option' else candidate.get('features',{}).get('ruleFacts')
            if self.legacy and (rule_facts or {}).get('kind') in ('switch','recovery','return','attack_choice'):
                rule_facts=None
            elif not self.include_attack_choice and (rule_facts or {}).get('kind')=='attack_choice':
                rule_facts=None
            values.extend(projection_vector(rule_facts,self.max_attacks,TYPES))
            if not self.legacy:
                values.extend(effect_vector(rule_facts,choice,controller,token,self.catalog,
                                            include_attack_choice=self.include_attack_choice))
            candidate_modes.append(mode_id(dict(option,label=normalized_title(packet,option.get('label',''))),
                                           allow_attack_choice=self.include_attack_choice) if token.kind=='option' else 0)
            assert len(values) == self.candidate_dim, len(values)
            rows.append(values)
        title = normalized_title(packet,choice.get('title','')) if choice else ''
        context_id = int.from_bytes(hashlib.sha256(title.encode()).digest()[:4], 'big') % 257
        recent_cards=np.zeros((HISTORY_LENGTH,2),dtype=np.int64)
        recent_features=np.zeros((HISTORY_LENGTH,HISTORY_DIM),dtype=np.float32)
        events=list(history.events) if history else []
        for row,event in enumerate(events,start=HISTORY_LENGTH-len(events)):
            target=event.get('target') or {}
            recent_cards[row]=[self.ids.get(event.get('sourceCardKey'),0),self.ids.get(target.get('cardKey') or (target.get('field') or {}).get('cardKey'),0)]
            numbers=([1.]+onehot('option' if event['kind']=='amount' else event['kind'],OPERATIONS)+onehot(event['status'],OUTCOMES)
                     +[min(history.serial-event['step'],32)/32,float(event['turn']==state['turn']),
                       float(event['phase']==state['phase']),event.get('selectedCount',0)/60,
                       float(event['status']=='cancelled')])
            assert len(numbers)==HISTORY_DIM
            recent_features[row]=numbers
        selections=context.get('selections') or []
        latest_cards=next((s['cards'] for s in reversed(selections) if s.get('cards')),[])
        latest_targets=next((s['targets'] for s in reversed(selections) if s.get('targets')),[])
        pending_cards=np.asarray([self.ids.get(context.get('cardKey'),0),self.ids.get(latest_cards[0],0) if latest_cards else 0,
                                  self.ids.get(latest_targets[0].get('cardKey'),0) if latest_targets else 0],np.int64)
        pending_features=np.asarray(onehot((context.get('action') or {}).get('type'),OPERATIONS)+[
            float(bool(context)),len(selections)/12,sum(len(s.get('cards',[])) for s in selections)/60,
            sum(len(s.get('targets',[])) for s in selections)/60],np.float32)
        assert len(pending_features)==PENDING_DIM
        return Encoded(board_cards, board_tools, board_energy, board, bags, np.asarray(global_values,np.float32), context_id,
                       np.asarray(candidate_cards,np.int64).reshape(-1,3),
                       np.asarray(rows,np.float32).reshape(-1,self.candidate_dim), np.asarray(mask,bool),recent_cards,recent_features,
                       pending_cards,pending_features,np.asarray(candidate_modes,np.int64))


def valid_finish(choice, selected):
    from .choices import valid_subset
    return valid_subset(choice, selected)
