"""Numeric rule facts; pooling describes all targets without ranking them."""
import hashlib
import numpy as np

FACT_KINDS=('evolution','energy','tool','attack')
PENDING_DIM=17
MODE_VOCABULARY=257


def mode_id(option):
    # Labels of public non-card modes are meaningful (e.g. switch vs damage).
    # Temporary option IDs, hidden prizes and card instance labels are excluded.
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
