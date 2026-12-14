"""Same history, loop feedback and action diagnostics for collection/evaluation."""
from collections import Counter
import math
import copy
from .choices import ChoiceController
from .behavior import Behavior
from .history import PolicyHistory,action_identity,option_identity,position_identity


def policy_decisions(model,samples,device,deterministic=False,top_k=5):
    if hasattr(model,'analyze') and top_k>=0:
        return model.analyze(samples,device,deterministic,top_k)
    actions,logps,values=model.act(samples,device,deterministic=deterministic)
    return actions,logps,values,[{'chosenProbability':math.exp(p),'topCandidates':[],
                                 'entropy':None,'concedeProbability':None} for p in logps]


class PolicySession:
    def __init__(self,encoder,config,*,allow_concede=None,merge_zero_cost=None):
        self.encoder=encoder;self.config=config;self.history=PolicyHistory(config)
        self.controller=None;self.before_transactions={}
        self.behavior=Behavior()
        self.allow_concede=config.get('allow_concede',True) if allow_concede is None else bool(allow_concede)
        self.merge_zero_cost=config.get('merge_zero_cost_retreat',False) if merge_zero_cost is None else bool(merge_zero_cost)
        self.retreat=Counter()
        self.pending_retreat=None

    def result(self,packet):
        self.history.result(packet)
        self.behavior.settle(packet)
        self._settle_retreat(packet)

    def _settle_retreat(self,packet,choice=None):
        result=packet['info'].get('lastActionResult')
        if not result or self.pending_retreat is None or result['id']!=self.pending_retreat[0]:
            return
        _,cost=self.pending_retreat
        self.pending_retreat=None
        if result['status']=='completed':
            self.retreat['completed']+=1
            if cost==0:
                self.retreat['zeroCostCompleted']+=1
        elif result['status']=='cancelled':
            self.retreat['cancelled']+=1
            if cost==0:
                stage='zeroCostPaymentCancelled' if (choice or {}).get('energyCost')==0 else 'zeroCostTargetCancelled'
                self.retreat[stage]+=1
            else:
                self.retreat['paidCancelled']+=1

    def _forced_zero_cost_retreat(self,packet):
        decision=packet['decision']
        context=packet['info'].get('actionContext') or {}
        choice=decision.get('choice',{})
        selections=context.get('selections',[])
        if (
            self.merge_zero_cost
            and not self.encoder.legacy
            and self.controller is None
            and self.pending_retreat is not None
            and self.pending_retreat[0]==packet['info'].get('engineActionId')
            and decision['kind']=='choice'
            and context.get('seat')==packet['player']
            and context.get('action',{}).get('type')=='retreat'
            and len(selections)==1
            and len(selections[0].get('targets',[]))==1
            and decision['allowedOperations']==['select','cancel']
            and choice.get('view') is None
            and choice.get('energyCost')==choice['min']==choice['max']==0
        ):
            # The model could still cancel on the target menu. Once it has
            # chosen a target, the engine validates the unique empty payment.
            self.behavior.automatic+=1
            self.retreat['mergedPayments']+=1
            return {'decisionId':decision['id'],'operation':'select','ids':[]}
        return None

    def forced_request(self,packet):
        # Only skip a unique mandatory answer (or merged zero-cost retreat
        # empty payment after target selection). Never bypass a chance to
        # cancel a target, go back, choose a subset/order, inspect a reveal,
        # or select a prize.
        merged=self._forced_zero_cost_retreat(packet)
        if merged is not None:
            return merged
        d=packet['decision']
        if self.encoder.legacy or self.controller or d['kind']!='choice' or d['allowedOperations']!=['select']:
            return None
        choice=d['choice']
        if choice.get('view') is not None or choice['max']>1 or any((o.get('card') or {}).get('hidden') for o in choice['options']):
            return None
        controller=ChoiceController(packet)
        _,mask=controller.menu()
        if sum(mask)!=1:
            return None
        selection=controller.advance(mask.index(True))
        if selection is not None:
            self.behavior.payment_selected(packet,selection)
            self.behavior.automatic+=1
        return selection

    def prepare(self,packet):
        if self.controller is None:
            self.controller=ChoiceController(packet,plan_resources=not self.encoder.legacy,allow_concede=self.allow_concede)
        d=packet['decision'];tx=d['id'] if d['kind']=='action' else packet['info'].get('engineActionId',d['id'])
        if tx not in self.before_transactions:
            self.before_transactions[tx]=self.history.snapshot()
            if len(self.before_transactions)>32:
                self.before_transactions.pop(next(iter(self.before_transactions)))
        feedback=self.history.begin(packet,self.controller)
        if feedback['stop']:
            return None,feedback
        return self.encoder.encode(packet,self.controller,self.history),feedback

    def begin_step(self,packet,index,diagnostics,value,capture_trace=True):
        controller=self.controller;d=packet['decision'];tokens,_=controller.menu();token=tokens[index]
        if d['kind']=='action' and d['candidates'][index]['action']['type']=='retreat':
            observation=packet['observation']
            active=observation['state']['players'][packet['player']]['active']
            cost=observation.get('fieldFacts',{}).get('monsters',{}).get(active['id'],{}).get('retreatCost',0) if active else 0
            self.pending_retreat=(d['id'],cost)
            self.retreat['attempts']+=1
            if cost==0:
                self.retreat['zeroCostAttempts']+=1
        self.behavior.start(packet,index)
        trace=self._trace(packet,controller,tokens,token,diagnostics,value) if capture_trace else {}
        selection=controller.advance(index)
        self.behavior.payment_selected(packet,selection)
        return controller,token,selection,trace

    def finish_step(self,packet,controller,token,selection,after,trace):
        event=self.history.record(packet,controller,token,selection,after if selection is not None else None)
        self.behavior.settle(after)
        self._settle_retreat(after,packet['decision'].get('choice'))
        trace['request']=selection;trace['outcome']=event['status']
        if event['status']=='cancelled':
            trace['cancelStreak']=self.history.cancel_streak
            trace['cancelPenalty']=self.history.cancel_feedback.get(event['transaction'],0.)
        if selection is not None:
            self.controller=None
        return after,trace

    def step(self,packet,index,diagnostics,value,env,env_id=0,capture_trace=True):
        controller,token,selection,trace=self.begin_step(packet,index,diagnostics,value,capture_trace=capture_trace)
        after=env.step(selection,env_id=env_id) if selection is not None else packet
        return self.finish_step(packet,controller,token,selection,after,trace)

    def _trace(self,packet,controller,tokens,token,diagnostics,value):
        d=packet['decision']
        def describe(t):
            if t.kind=='action':
                return {'kind':'action',**action_identity(packet,d['candidates'][t.index])}
            if t.kind=='option':
                return {'kind':'option',**option_identity(packet,d['choice']['options'][t.index])}
            if t.kind=='amount':
                return {'kind':'amount',**controller.plans[t.index]}
            return {'kind':t.kind}
        selected=describe(token)
        # Decode diagnostic indices against this exact menu, without saving any
        # unseen opponent cards or reusing IDs from previous decisions.
        top=[]
        for item in diagnostics.get('topCandidates',[]):
            t=tokens[item['index']]
            identity=describe(t)
            top.append({'selection':identity,'probability':item['probability']})
        trace={'event':'policy_step','engineStep':packet['steps'],'decisionId':d['id'],
               'engineActionId':d['id'] if d['kind']=='action' else packet['info'].get('engineActionId'),
               'phase':packet['observation']['state']['phase'],'turn':packet['observation']['state']['turn'],
               'selection':selected,'chosenProbability':diagnostics.get('chosenProbability'),
               'entropy':diagnostics.get('entropy'),'concedeProbability':diagnostics.get('concedeProbability'),
               'value':value,'legalCandidateCount':sum(controller.menu()[1]),'topCandidates':top,
               'repetition':self.history.facts.copy(),'recentActions':copy.deepcopy(list(self.history.events)),
               'visiblePosition':position_identity(packet,controller)}
        context=packet.get('info',{}).get('actionContext') if d['kind']=='choice' else None
        if context:
            trace['pendingAction']={'type':(context.get('action') or {}).get('type'),'cardKey':context.get('cardKey'),
                                    'previousSelections':copy.deepcopy(context.get('selections') or [])}
        facts=(d['candidates'][token.index].get('features',{}).get('ruleFacts') if token.kind=='action'
               else d['choice']['options'][token.index].get('ruleFacts') if token.kind=='option' else None)
        if facts:
            trace['ruleFacts']=copy.deepcopy(facts)
        if d.get('choice',{}).get('resource'):
            trace['resource']=d['choice']['resource']
        return trace

    def external_bootstrap(self,packet,transaction=None):
        # The engine rolled back a partial action. Restore the history from
        # BEFORE its first owned decision as well; speculative search selections
        # cannot survive into the value estimate of a rolled-back state.
        if transaction in self.before_transactions:
            self.history=self.before_transactions[transaction].snapshot()
        self.history.align_scope(packet)
        self.controller=None
        return self.encoder.encode(packet,history=self.history)

    def summary(self):
        return {'behavior':self.behavior.summary(),'retreat':dict(self.retreat),
                'cancellations':self.history.cancellations,'repeatCancellations':self.history.repeat_cancellations,
                'backs':self.history.backs,
                'maxDecisionRepeat':self.history.max_repeat,'loopPenalty':self.history.total_penalty}
