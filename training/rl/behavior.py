"""Observational counters only. Never used by the actor, critic or rewards."""
from collections import Counter, defaultdict


MAIN={
    'preset-festival':'dipplin',
    'preset-gholdengo':'gholdengo',
    'preset-fire':'charizard',
    'preset-dragapult':'dragapult',
    'preset-selfdestruct-dragapult':'dragapult',
    'preset-gardevoir':'gardevoir',
    'preset-froslass':'marnieGrimmsnarl',
    'preset-n-zoroark':'nZoroark',
}


def knockout_available(candidates):
    for candidate in candidates:
        a=candidate['action']
        if a['type']!='attack':
            continue
        facts=candidate.get('features',{}).get('ruleFacts') or {}
        if facts.get('conditional'):
            continue
        for target in facts.get('options',[]):
            for move in (target.get('before') or {}).get('attacks',[]):
                if move['index']==a['index'] and move['usable'] and move['knockOutPossible']:
                    return True
    return False


class Behavior:
    def __init__(self):
        self.pending=None
        self.payment=None
        self.available=set()
        self.evolutions=Counter()
        self.attacks=defaultdict(Counter)
        self.opportunities=0
        self.missed=0
        self.automatic=0

    def start(self,packet,index):
        d=packet['decision']
        if d['kind']!='action' or packet['observation']['state']['phase']!='play':
            return
        candidates=d['candidates']
        for c in candidates:
            facts=c.get('features',{}).get('ruleFacts') or {}
            if facts.get('kind')=='evolution':
                self.available.update(o['after']['cardKey'] for o in facts['options'])
        selected=candidates[index]
        kind=selected['action']['type']
        key=selected.get('features',{}).get('cardKey')
        if kind=='attack':
            key=packet['observation']['state']['players'][packet['player']]['active']['stack'][-1]['key']
        self.pending=(d['id'],kind,key,kind in ('attack','end','concede') and knockout_available(candidates))

    def payment_selected(self,packet,selection):
        if not self.pending or self.pending[0]!=packet['info'].get('engineActionId') or not selection:
            return
        choice=packet['decision'].get('choice',{})
        if selection.get('operation')=='select' and choice.get('resource',{}).get('kind')=='damage':
            self.payment=(len(choice['options']),len(selection['ids']))

    def settle(self,packet):
        result=packet['info'].get('lastActionResult')
        if not result or not self.pending or self.pending[0]!=result['id']:
            return
        _,kind,key,possible=self.pending
        self.pending=None
        payment,self.payment=self.payment,None
        if result['status']!='completed':
            return
        if kind=='play' and key in MAIN.values():
            self.evolutions[key]+=1
        hit=result.get('attack',{})
        if possible:
            self.opportunities+=1
            any_ko=bool(hit.get('activeKO') or hit.get('knockOuts',0)>0 or hit.get('counterKOs',0)>0)
            self.missed+=int(not any_ko)
        if kind=='attack':
            loss=hit['hpLoss']
            direct_kos=hit['knockOuts']
            counter_kos=hit.get('counterKOs',0)
            self.attacks[key].update(
                attacks=1,damagingAttacks=int(loss>0),hpLoss=loss,
                directKnockOuts=direct_kos,counterKnockOuts=counter_kos,
                knockOuts=direct_kos+counter_kos,
            )

            if payment is not None:
                available,spent=payment
                self.attacks[key].update(resourceAttacks=1,spentEnergy=spent,noEnergyAttacks=int(available==0),
                                         zeroSpentWithEnergy=int(available>0 and spent==0))

    def summary(self):
        return dict(evolutionAvailable=sorted(self.available),evolutions=dict(self.evolutions),
                    attacksByCard={k:dict(row) for k,row in self.attacks.items()},
                    knockoutOpportunities=self.opportunities,missedKnockouts=self.missed,
                    automaticChoices=self.automatic)


def rate(n,d):
    return n/d if d else None


def summarize_behavior(rows):
    totals=Counter(hpLoss=0,directKnockOuts=0,counterKnockOuts=0,knockOuts=0,resourceAttacks=0,spentEnergy=0,noEnergyAttacks=0,zeroSpentWithEnergy=0)
    attackers=defaultdict(Counter)
    mains=defaultdict(Counter)
    for row in rows:
        b=row.get('behavior',{})
        key=MAIN.get(row.get('learnerDeck'))
        if key:
            n=b.get('evolutions',{}).get(key,0)
            mains[key].update(games=1,availableGames=int(key in b.get('evolutionAvailable',[])),
                              evolvedGames=int(n>0),evolutions=n)
        for card,stats in b.get('attacksByCard',{}).items():
            attackers[card].update(stats)
            totals.update(stats)
        won=row['terminated'] and row['winner']==row['learnerSeat']
        totals.update(wins=int(won),prizeWins=int(won and row.get('reason')=='拿完全部奖赏卡'))
        for k in ('knockoutOpportunities','missedKnockouts','automaticChoices'):
            totals[k]+=b.get(k,0)
        for k in ('cancellations','repeatCancellations'):
            totals[k]+=row.get(k,0)
    return {**totals,'attacks':totals['attacks'],'damagingAttacks':totals['damagingAttacks'],
            'damagingAttackRate':rate(totals['damagingAttacks'],totals['attacks']),
            'missedKnockoutRate':rate(totals['missedKnockouts'],totals['knockoutOpportunities']),
            'repeatCancellationRate':rate(totals['repeatCancellations'],totals['cancellations']),
            'prizeWinShare':rate(totals['prizeWins'],totals['wins']),
            'mainEvolution':{k:{**v,'rate':rate(v['evolvedGames'],v['availableGames'])} for k,v in mains.items()},
            'attacksByCard':{k:{**v,'hpLossShare':rate(v['hpLoss'],totals['hpLoss'])} for k,v in attackers.items()}}
