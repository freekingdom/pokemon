"""Sequential subset selection; masks enforce engine constraints, never tactics."""
from dataclasses import dataclass


def valid_subset(choice, selected):
    if len(set(selected)) != len(selected):
        return False
    if not choice['min'] <= len(selected) <= choice['max']:
        return False
    if 'energyCost' not in choice:
        return True
    units = [choice['options'][i].get('energyUnits', 0) for i in selected]
    total = sum(units)
    cost = choice['energyCost']
    return total >= cost and all(total - unit < cost for unit in units)


def can_complete(choice, selected):
    n = len(choice['options'])
    if len(set(selected)) != len(selected) or any(i < 0 or i >= n for i in selected):
        return False
    if len(selected) > choice['max']:
        return False
    if 'energyCost' not in choice:
        return n >= choice['min']
    # DP preserves already selected cards. Minimal payment requires removing
    # ANY selected card to make payment insufficient, including multi-unit Energy.
    units = [choice['options'][i].get('energyUnits', 0) for i in selected]
    if any(u <= 0 for u in units):
        return False
    states = {(sum(units), len(units), min(units, default=10**9))}
    rest = [o.get('energyUnits', 0) for i, o in enumerate(choice['options']) if i not in selected]
    cost = choice['energyCost']
    for unit in rest:
        if unit <= 0:
            continue
        states |= {(total + unit, count + 1, min(smallest, unit))
                   for total, count, smallest in tuple(states)
                   if total < cost and count < choice['max']}
    return any(choice['min'] <= count <= choice['max'] and total >= cost
               and (count == 0 or total - smallest < cost)
               for total, count, smallest in states)


@dataclass(frozen=True)
class Token:
    kind: str
    index: int = -1


class ChoiceController:
    def __init__(self, packet, *, plan_resources=True, allow_concede=True):
        self.packet = packet
        self.selected = []
        self.allow_concede = bool(allow_concede)
        if packet['decision'] is None:
            raise ValueError('Episode has ended')

        choice=packet['decision'].get('choice',{})
        resource=choice.get('resource',{})
        self.plans=resource.get('plans') if plan_resources and resource.get('kind')=='damage' else None
        self.amount=None
        if self.plans is not None:
            n=len(choice['options'])
            if (choice['min']!=0 or choice['max']!=n or 'energyCost' in choice or
                    [p['count'] for p in self.plans]!=list(range(n+1))):
                raise ValueError('Damage plans do not match the legal resource set')

    def menu(self):
        d = self.packet['decision']
        if d['kind'] == 'action':
            candidates = d['candidates']
            tokens = [Token('action', i) for i in range(len(candidates))]
            mask = [True] * len(candidates)
            if not self.allow_concede:
                non_concede = [c['action']['type'] != 'concede' for c in candidates]
                if any(non_concede):
                    mask = non_concede
            return tokens, mask
        choice = d['choice']
        if self.plans is not None and self.amount is None:
            tokens=[Token('amount',p['count']) for p in self.plans]
            mask=[True]*len(tokens)
        else:
            tokens = [Token('option', i) for i in range(len(choice['options']))]
            mask = [i not in self.selected and can_complete(choice, self.selected + [i])
                    for i in range(len(choice['options']))]
            if self.amount is None:
                tokens.append(Token('finish'))
                mask.append(valid_subset(choice, self.selected))
        for operation in ('cancel', 'back'):
            if operation in d['allowedOperations']:
                tokens.append(Token(operation))
                mask.append(True)
        if not any(mask):
            raise ValueError('No legal subset continuation; engine/adapter mismatch')
        return tokens, mask

    def advance(self, index):
        tokens, mask = self.menu()
        if not isinstance(index, int) or index < 0 or index >= len(tokens) or not mask[index]:
            raise ValueError('Illegal policy token')
        token = tokens[index]
        d = self.packet['decision']
        if token.kind == 'action':
            return {'decisionId': d['id'], 'actionId': d['candidates'][token.index]['id']}
        if token.kind in ('cancel', 'back'):
            return {'decisionId': d['id'], 'operation': token.kind, 'ids': []}
        if token.kind == 'amount':
            self.amount=token.index
            # Exactly one subset for zero or all. Otherwise the policy must
            # still decide which physical resources (including types) to spend.
            if 0<self.amount<len(d['choice']['options']):
                return None
            self.selected=list(range(self.amount))
        if token.kind == 'option':
            self.selected.append(token.index)
            # Reaching max leaves no further subset-size decision. This commits
            # only the exact resources chosen by the policy, without picking more.
            if len(self.selected) < (self.amount if self.amount is not None else d['choice']['max']):
                return None
        if not valid_subset(d['choice'], self.selected):
            raise ValueError('Attempted to submit an invalid subset')
        return {'decisionId': d['id'], 'operation': 'select',
                'ids': [d['choice']['options'][i]['id'] for i in self.selected]}
