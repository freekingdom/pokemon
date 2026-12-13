"""Same history, loop feedback and action diagnostics for collection/evaluation."""
import math
import copy
from .choices import ChoiceController
from .history import PolicyHistory,action_identity,option_identity,position_identity


def policy_decisions(model,samples,device,deterministic=False,top_k=5):
    if hasattr(model,'analyze') and top_k>=0:
        return model.analyze(samples,device,deterministic,top_k)
    actions,logps,values=model.act(samples,device,deterministic=deterministic)
    return actions,logps,values,[{'chosenProbability':math.exp(p),'topCandidates':[],
                                 'entropy':None,'concedeProbability':None} for p in logps]


class PolicySession:
    def __init__(self,encoder,config):
        self.encoder=encoder;self.config=config;self.history=PolicyHistory(config)
        self.controller=None;self.before_transactions={}

    def prepare(self,packet):
        if self.controller is None:
            self.controller=ChoiceController(packet)
        d=packet['decision'];tx=d['id'] if d['kind']=='action' else packet['info'].get('engineActionId',d['id'])
        if tx not in self.before_transactions:
            self.before_transactions[tx]=self.history.snapshot()
            if len(self.before_transactions)>32:
                self.before_transactions.pop(next(iter(self.before_transactions)))
        feedback=self.history.begin(packet,self.controller)
        if feedback['stop']:
            return None,feedback
        return self.encoder.encode(packet,self.controller,self.history),feedback

    def step(self,packet,index,diagnostics,value,env,env_id=0,capture_trace=True):
        controller=self.controller;d=packet['decision'];tokens,_=controller.menu();token=tokens[index]
        if not capture_trace:
            selection=controller.advance(index)
            after=env.step(selection,env_id=env_id) if selection is not None else packet
            event=self.history.record(packet,controller,token,selection,after if selection is not None else None)
            if selection is not None:
                self.controller=None
            return after,{'request':selection,'outcome':event['status']}
        if token.kind=='action':
            selected={'kind':'action',**action_identity(packet,d['candidates'][token.index])}
        elif token.kind=='option':
            selected={'kind':'option',**option_identity(packet,d['choice']['options'][token.index])}
        else:
            selected={'kind':token.kind}
        # Decode diagnostic indices against this exact menu, without saving any
        # unseen opponent cards or reusing IDs from previous decisions.
        top=[]
        for item in diagnostics.get('topCandidates',[]):
            t=tokens[item['index']]
            identity=({'kind':'action',**action_identity(packet,d['candidates'][t.index])} if t.kind=='action'
                      else {'kind':'option',**option_identity(packet,d['choice']['options'][t.index])} if t.kind=='option'
                      else {'kind':t.kind})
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
        selection=controller.advance(index)
        after=env.step(selection,env_id=env_id) if selection is not None else packet
        event=self.history.record(packet,controller,token,selection,after if selection is not None else None)
        trace['request']=selection;trace['outcome']=event['status']
        if selection is not None:
            self.controller=None
        return after,trace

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
        return {'cancellations':self.history.cancellations,'backs':self.history.backs,
                'maxDecisionRepeat':self.history.max_repeat,'loopPenalty':self.history.total_penalty}
