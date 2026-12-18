"""Numeric rule facts; pooling describes all targets without ranking them."""
import hashlib
import numpy as np

FACT_KINDS=('evolution','energy','tool','attack')
PENDING_DIM=17
MODE_VOCABULARY=257


def mode_id(option, *, allow_attack_choice=True):
    # Labels of public non-card modes are meaningful (e.g. switch vs damage),
    # as are attack_choice options (nightJoker / copy) where multiple moves
    # can share the same source Pokemon/card.
    # Temporary option IDs, hidden prizes and card instance labels are excluded.
    if allow_attack_choice and (option.get('ruleFacts') or {}).get('kind')=='attack_choice':
        text=option.get('label','')
        return 1+int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],'big')%256 if text else 0
    if option.get('card') or option.get('mon') or option.get('value') is not None:
        return 0
    text=option.get('label','')
    return 1+int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],'big')%256 if text else 0


def profile_dim(max_attacks,types):
    return 11+max_attacks*(10+2*len(types))


def projection_dim(max_attacks,types):
    return len(FACT_KINDS)+1+6*profile_dim(max_attacks,types)


def profile_vector(profile,max_attacks,types):
    if not profile:
        return np.zeros(profile_dim(max_attacks,types),np.float32)
    ability=profile.get('ability') or {}
    values=[1,profile['maxHP']/600,profile['remainingHP']/600,profile['damage']/600,
            profile['retreatCost']/8,profile['energyCount']/10,float(profile['active']),
            float(bool(ability.get('effect'))),float(ability.get('usable',False)),ability.get('knownDrawCount',0)/10,
            len(profile.get('attacks',[]))/8]
    moves={m['index']:m for m in profile.get('attacks',[])}
    for index in list(range(max_attacks-1))+[99]:
        m=moves.get(index)
        if not m:
            values.extend([0.]*(10+2*len(types)));continue
        costs=m.get('costs') or []
        representative=min(costs,key=lambda c:len(c['missing'])) if costs else {'cost':'','missing':''}
        values.extend([1,float(m['usable']),float(m['usableIfActive']),float(m['requiresSwitch']),
                       float(m['damageKnown']),m['damageUpperBound']/600,m['hpLossUpperBound']/600,
                       float(m['knockOutPossible']),float(m['resourceUpperBound']),m['handEnergyForDamage']/60])
        for field in ('cost','missing'):
            values.extend(representative[field].count(t)/8 for t in types)
    return np.asarray(values,np.float32)


def projection_vector(facts,max_attacks,types):
    options=(facts or {}).get('options') or []
    if not options:
        return np.zeros(projection_dim(max_attacks,types),np.float32)
    pairs=np.stack([np.concatenate([profile_vector(o.get('before'),max_attacks,types),
                                    profile_vector(o.get('after'),max_attacks,types)]) for o in options])
    # Mean/min/max are uniform descriptive statistics, not a chosen target or
    # hand-written value function. The next decision still chooses the target.
    return np.concatenate([np.asarray([float(facts['kind']==k) for k in FACT_KINDS]+[len(options)/60],np.float32),
                           pairs.mean(0),pairs.min(0),pairs.max(0)])

# Added after the v3 projection so previous widths remain available for
# read-only evaluation. No recommendations, bonuses or candidate ranking.
EFFECT_DIM_V5=33
ATTACK_CHOICE_DIM=19
EFFECT_DIM=EFFECT_DIM_V5+ATTACK_CHOICE_DIM


def effect_vector(facts,choice,controller,token,catalog,*,include_attack_choice=True):
    facts=facts or {}
    resource=choice.get('resource') or facts.get('resource') or {}
    result=np.zeros(EFFECT_DIM if include_attack_choice else EFFECT_DIM_V5,np.float32)
    if resource.get('kind')=='damage' and token.kind not in ('cancel','back'):
        count=token.index if token.kind=='amount' else controller.amount
        plans=resource['plans']
        # The root sees the range and KO threshold. At a quantity or card
        # decision use only the exact consequence of that proposed quantity.
        plan=plans[-1] if count is None else plans[count]
        threshold=next((p['count'] for p in plans if p['knockOut']),None)
        result[:12]=[1,resource['zone']=='hand',token.kind=='amount',count is not None,
                     plan['count']/10,plan['remaining']/10,plan['damage']/600,plan['hpLoss']/600,
                     plan['hpAfter']/600,plan['knockOut'],threshold is not None,(threshold or 0)/10]
    if resource.get('kind')=='hand' and token.kind in ('option','finish'):
        indices=controller.selected+([token.index] if token.kind=='option' and token.index not in controller.selected else [])
        cards=[catalog['cards'].get((choice['options'][i].get('card') or {}).get('key'),{}) for i in indices]
        delta=resource['direction']*sum(bool(c.get('basic')) for c in cards if c.get('kind')=='energy')
        result[12:15]=[resource['direction'],delta/10,(resource['basicInHand']+delta)/10]
        if resource.get('attackByDelta'):
            hit=resource['attackByDelta'][abs(delta)]
            result[22:26]=[1,hit['damage']/600,hit['hpLoss']/600,hit['knockOut']]
    rows=facts.get('options',[])
    if rows and facts['kind']=='switch':
        result[15:19]=[sum(o['opponent'] for o in rows)/len(rows),
                       sum(o['mode']=='damage' for o in rows)/len(rows),
                       min(o['targetHP'] for o in rows)/600,sum(o['targetEx'] for o in rows)/len(rows)]
    if rows and facts['kind']=='recovery':
        result[19:22]=[sum(o['energy'] for o in rows)/len(rows),any(o['canEvolve'] for o in rows),rows[0]['toHand']]
    if rows and facts['kind']=='return':
        result[26:33]=[1,sum(o['active'] for o in rows)/len(rows),max(o['returnedCards'] for o in rows)/3,
                       max(o['discardedEnergy'] for o in rows)/10,any(o['discardedTool'] for o in rows),
                       max(o['removedDamage'] for o in rows)/600,any(o['lastPokemon'] for o in rows)]
    if include_attack_choice and rows and facts['kind']=='attack_choice':
        row=rows[0]
        atk_idx=int(row.get('attackIndex',0))
        result[33:52]=[
            1.0,
            float(atk_idx==0),float(atk_idx==1),float(atk_idx>=2),
            float(bool(row.get('noDamage'))),
            float(bool(row.get('utility'))),
            float(row.get('damage',0))/600,
            float(row.get('hpLoss',0))/600,
            float(bool(row.get('knockOut'))),
            float(row.get('activeHpLoss',0))/600,
            float(bool(row.get('activeKnockOut'))),
            float(row.get('benchHpLoss',0))/600,
            float(bool(row.get('benchKnockOut'))),
            float(bool(row.get('prevented'))),
            float(bool(row.get('resourceCost'))),
            min(1.0,float(row.get('selfDamage',0))/300),
            float(bool(row.get('multiTarget'))),
            float(row.get('counterHpLoss',0))/600,
            float(bool(row.get('counterKnockOut'))),
        ]
    return result
