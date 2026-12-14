"""Bounded learner-visible history and semantic repetition, never a tactical mask."""
import copy
import hashlib
import json
from collections import Counter,OrderedDict,deque

HISTORY_LENGTH=12
OUTCOMES=('pending','internal','submitted','completed','cancelled','back','failed','interrupted')
HISTORY_DIM=1+13+len(OUTCOMES)+5
HISTORY_STATS_DIM=10
ACTION_STATS_DIM=5


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def card_key(card):
    return None if not card or card.get('hidden') else card.get('key')


def counts(cards):
    return sorted(Counter(card_key(c) for c in cards if card_key(c)).items())


def mon_state(mon,turn):
    if not mon:
        return None
    return {'stack':[card_key(c) for c in mon['stack']],'energy':counts(mon['energies']),
            'tool':card_key(mon.get('tool')),'damage':mon['damage'],'status':mon.get('status'),
            'poisoned':bool(mon.get('poisoned')),'burned':bool(mon.get('burned')),
            'bornEarlier':mon.get('born',-1)<turn,'evolvedNow':mon.get('evolved',-1)==turn,
            'abilityUsed':mon.get('used',-1)==turn,
            'locks':[mon.get(k)==turn for k in ('attackBlockedTurn','retreatBlockedTurn','damageReductionTurn','crownOpalTurn')]}


def field_ref(packet,identifier):
    state=packet['observation']['state'];seat=packet['player']
    for owner,p in enumerate(state['players']):
        if state['phase']=='setup' and owner!=seat:
            continue
        for slot,m in enumerate([p['active']]+p['bench']):
            if m and m['id']==identifier:
                return {'side':'own' if owner==seat else 'opponent','zone':'active' if slot==0 else 'bench',
                        'cardKey':card_key(m['stack'][-1]),'state':mon_state(m,state['turn'])}
    return None


def option_identity(packet,option):
    value={'cardKey':card_key(option.get('card')),'hidden':bool((option.get('card') or {}).get('hidden')),
           'value':option.get('value'),'energyUnits':option.get('energyUnits')}
    if option.get('mon'):
        value['field']=field_ref(packet,option['mon']['id'])
    if not option.get('card') and not option.get('mon') and option.get('value') is None and option.get('label'):
        value['mode']=normalized_title(packet,option['label'])
    return value


def action_identity(packet,candidate):
    action=candidate['action'];state=packet['observation']['state'];own=state['players'][packet['player']]
    source=next((c for c in own['hand'] if c.get('id')==action.get('id')),None)
    value={'type':action['type'],'cardKey':candidate.get('features',{}).get('cardKey') or card_key(source),
           'field':field_ref(packet,action.get('id')),'index':action.get('index'),'copyIndex':action.get('copyIndex')}
    if action.get('nightId'):
        source,index=action['nightId'].rsplit('/',1)
        value['borrowed']={'source':field_ref(packet,source),'index':index}
    return value


def normalized_title(packet,title):
    for player in packet['observation']['state']['players']:
        name=player.get('name','')
        if name and any(title.startswith(name+s) for s in ('：',':')):
            title='<player>'+title[len(name):]
    return title


def position_identity(packet,controller=None):
    state=packet['observation']['state'];seat=packet['player'];players=[]
    aliases={}
    for owner,p in enumerate(state['players']):
        if owner==seat:
            for c in p['hand']+p['discard']:
                aliases[c.get('id')]=c.get('key')
        for m in [p['active']]+p['bench']:
            if m and not (state['phase']=='setup' and owner!=seat):
                aliases[m['id']]=digest(mon_state(m,state['turn']))
    def normalize(value):
        if isinstance(value,str):
            return aliases.get(value,value)
        if isinstance(value,list):
            return [normalize(v) for v in value]
        if isinstance(value,dict):
            return {k:normalize(v) for k,v in value.items()}
        return value
    for owner,p in enumerate(state['players']):
        hidden_setup=owner!=seat and state['phase']=='setup'
        players.append({'active':None if hidden_setup else mon_state(p['active'],state['turn']),
                        'bench':[] if hidden_setup else sorted((mon_state(m,state['turn']) for m in p['bench']),key=digest),
                        'hand':counts(p['hand']) if owner==seat else None if hidden_setup else len(p['hand']),
                        'deck':None if hidden_setup else len(p['deck']),'prizes':None if hidden_setup else len(p['prizes']),
                        'discard':counts(p['discard']),'flags':normalize(p.get('flags',{})) if owner==seat else None,
                        'turns':p['turns']})
    stadium=state.get('stadium')
    value={'phase':state['phase'],'turn':state['turn'],'currentIsOwn':state['current']==seat,
           'firstIsOwn':state['first']==seat,'setupDone':state.get('setupDone'), 'players':players,
           'stadium':None if not stadium else {'key':card_key(stadium['card']),'used':stadium.get('usedTurn')==state['turn']},
           'knownTop':[{'position':c.get('position'),'key':card_key(c)} for c in packet['observation'].get('knownDeckTop',{}).get('cards',[])]}
    d=packet.get('decision')
    if d:
        value['kind']=d['kind']
        if d['kind']=='action':
            value['actions']=sorted((action_identity(packet,c) for c in d['candidates']),key=digest)
        else:
            ch=d['choice'];options=[option_identity(packet,o) for o in ch['options']]
            value['choice']={'title':normalized_title(packet,ch.get('title','')),'min':ch['min'],'max':ch['max'],
                             'cost':ch.get('energyCost'),'operations':sorted(d['allowedOperations']),
                             'options':options if ch.get('view') else sorted(options,key=digest),
                             'view':[card_key(c) for c in ch.get('view') or []],
                             'selected':sorted((options[i] for i in controller.selected),key=digest) if controller else [],
                             'source':packet.get('info',{}).get('actionContext',{}).get('cardKey')}
            if controller and controller.amount is not None:
                value['choice']['amount']=controller.amount
    return value


class PolicyHistory:
    def __init__(self,config=None):
        config=config or {}
        self.review=config.get('loop_review_after',3)
        self.stop=config.get('loop_stop_after',8)
        self.penalty=config.get('loop_penalty',.02)
        self.penalty_cap=config.get('loop_penalty_cap',.25)
        self.events=deque(maxlen=HISTORY_LENGTH)
        self.visits=OrderedDict();self.actions={};self.transactions={};self.results=set()
        self.scope=None;self.serial=0;self.cached=None;self.facts={};self.last_new=0
        self.total_penalty=0.;self.cancellations=0;self.backs=0;self.max_repeat=0
        self.last_cancel=None;self.last_action=None;self.last_eligible=False
        self.cancel_origin=None;self.cancel_streak=0;self.repeat_cancellations=0
        self.cancel_feedback={}

    def _charge(self,multiplier=1):
        amount=min(self.penalty*multiplier,max(0.,self.penalty_cap+self.total_penalty))
        self.total_penalty-=amount
        return -amount

    def begin(self,packet,controller):
        tag=(packet['decision']['id'],tuple(controller.selected),controller.amount,self.serial)
        if tag==self.cached:
            return self.facts
        self.result(packet)
        self.align_scope(packet)
        key=digest(position_identity(packet,controller))
        old=self.visits.pop(key,(0,self.serial))
        count=old[0]+1;distance=self.serial-old[1]
        self.visits[key]=(count,self.serial)
        if len(self.visits)>1024:
            self.visits.popitem(last=False)
        if count==1:
            self.last_new=self.serial
        self.max_repeat=max(self.max_repeat,count)
        penalty=0.
        if count>=self.review and self.last_eligible:
            penalty=self._charge()
        self.facts={'fingerprint':key,'repeatCount':count,'distance':distance,'uniquePositions':len(self.visits),
                    'stepsSinceNewPosition':self.serial-self.last_new,'review':count>=self.review,
                    'stop':count>=self.stop,'cancelStreak':self.cancel_streak,'penalty':penalty,'penaltyTotal':self.total_penalty}
        self.cached=tag
        return self.facts

    def align_scope(self,packet):
        """Match the observed turn without adding a visit or charging feedback."""
        s=packet['observation']['state'];scope=(s['phase'],s['turn'],s['current'])
        if scope!=self.scope:
            self.scope=scope;self.visits.clear();self.actions.clear();self.last_cancel=None;self.last_action=None;self.last_eligible=False
            self.cancel_origin=None;self.cancel_streak=0
            self.last_new=self.serial;self.facts={};self.cached=None

    def stats(self,packet,candidate):
        key=digest(action_identity(packet,candidate))
        attempt,cancel,completed=self.actions.get(key,(0,0,0))
        return [min(attempt,16)/16,min(cancel,16)/16,min(completed,16)/16,float(key==self.last_cancel),float(key==self.last_action)]

    def record(self,packet,controller,token,selection,after):
        d=packet['decision'];s=packet['observation']['state']
        tx=d['id'] if d['kind']=='action' else packet['info'].get('engineActionId',d['id'])
        source=packet.get('info',{}).get('actionContext',{}).get('cardKey')
        target=None;action_type=token.kind
        if token.kind=='action':
            identity=action_identity(packet,d['candidates'][token.index]);key=digest(identity)
            action_type=identity['type'];source=identity['cardKey'] or (identity['field'] or {}).get('cardKey')
            stats=self.actions.setdefault(key,[0,0,0]);stats[0]+=1
            self.transactions[tx]=(key,self.facts['fingerprint']);self.last_action=key
        elif token.kind=='option':
            target=option_identity(packet,d['choice']['options'][token.index])
        status='internal' if selection is None else 'pending' if token.kind=='action' else 'submitted'
        if token.kind=='back':
            status='back';self.backs+=1
        event={'kind':action_type,'sourceCardKey':source,'target':target,'transaction':tx,
               'status':status,'turn':s['turn'],'phase':s['phase'],'step':self.serial,
               'selectedCount':token.index if token.kind=='amount' else len(controller.selected)}
        self.events.append(event);self.serial+=1;self.cached=None
        self.last_eligible=status=='back'
        if after is not None:
            self.result(after)
        return event

    def result(self,packet):
        result=packet.get('info',{}).get('lastActionResult')
        if not result or (result['id'],result['status']) in self.results:
            return
        self.results.add((result['id'],result['status']))
        if len(self.results)>256:
            self.results={(result['id'],result['status'])}
        related=[e for e in self.events if e['transaction']==result['id']]
        for e in related:
            if e['status'] not in ('back','internal'):
                e['status']=result['status']
        root=self.transactions.pop(result['id'],None)
        if root:
            key,origin=root
            stats=self.actions.setdefault(key,[0,0,0])
            if result['status']=='cancelled':
                stats[1]+=1;self.cancellations+=1;self.last_cancel=key
                # Count consecutive rollbacks from the same visible root, even
                # when the learner alternates cards. Charge on settlement so a
                # time limit immediately after cancel cannot lose the cost.
                self.cancel_streak=self.cancel_streak+1 if origin==self.cancel_origin else 1
                self.cancel_origin=origin
                if self.cancel_streak>1:
                    self.repeat_cancellations+=1
                    self.cancel_feedback[result['id']]=self._charge(min(4,self.cancel_streak-1))
            elif result['status']=='completed':
                stats[2]+=1
                self.cancel_origin=None;self.cancel_streak=0
        if related and related[-1] is self.events[-1]:
            # Cancels already have transaction-specific feedback.
            self.last_eligible=result['status']=='completed'

    def vector(self):
        f=self.facts
        return [min(f.get('repeatCount',0),16)/16,min(f.get('distance',0),32)/32,
                min(f.get('uniquePositions',0),64)/64,min(f.get('stepsSinceNewPosition',0),32)/32,
                min(self.cancellations,32)/32,min(self.backs,32)/32,
                float(f.get('review',False)),max(0,self.stop-f.get('repeatCount',0))/max(1,self.stop),
                max(0,self.penalty_cap+self.total_penalty)/max(.001,self.penalty_cap),float(self.last_eligible)]

    def snapshot(self):
        return copy.deepcopy(self)
