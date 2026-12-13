"""Fixed-deck rollouts against isolated baseline opponents, no tactical shaping."""
import hashlib
from .encoding import DECK_IDS
from .ppo import Transition,finish_trajectory
from .session import PolicySession,policy_decisions


def episode_seed(seed,index,evaluation=False):
    digest=hashlib.sha256(f'{seed}:{index}'.encode()).digest()
    return (int.from_bytes(digest[:4],'big')&0x7fffffff) | (0x80000000 if evaluation else 0)


def lineup(index,seed,evaluation=False,opponent=None):
    # Cross deck/seat/first independently. Opponent policy changes only after a
    # complete 8-case cycle, so neither deck nor initiative predicts its kind.
    learner_deck=index%2
    learner_seat=(index//2)%2
    first=(index//4)%2
    decks=[DECK_IDS[1-learner_deck],DECK_IDS[1-learner_deck]]
    decks[learner_seat]=DECK_IDS[learner_deck]
    return {'seed':episode_seed(seed,index,evaluation),'decks':decks,'first':first,
            'learner':learner_seat,'opponent':opponent or ('random' if (index//8)%2==0 else 'fallback')}


class Collector:
    def __init__(self,env,encoder,model,config,device='cpu',episode_index=0):
        self.env,self.encoder,self.model,self.config,self.device=env,encoder,model,config,device
        self.episode_index=episode_index

    def new_slot(self,env_id):
        spec=lineup(self.episode_index,self.config['seed'])
        self.episode_index+=1
        packet=self.env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'],env_id=env_id)
        return {'packet':packet,'spec':spec,'session':PolicySession(self.encoder,self.config),
                'records':[],'policy_steps':0,'conceded':False}

    def collect(self,target_steps):
        slots={i:self.new_slot(i) for i in range(self.config['envs'])}
        settled,episodes=[],[]
        attempted,engine_steps=0,0
        self.model.eval()
        while slots:
            learner_rows=[]
            for env_id,slot in list(slots.items()):
                p=slot['packet'];session=slot['session']
                if p['player']!=slot['spec']['learner']:
                    selection=self.env.baseline(slot['spec']['opponent'],env_id=env_id)
                    slot['packet']=self.env.step(selection,env_id=env_id)
                    session.history.result(slot['packet'])
                    engine_steps+=1
                else:
                    encoded,feedback=session.prepare(p)
                    if feedback['penalty'] and slot['records']:
                        slot['records'][-1].reward+=feedback['penalty']
                    if feedback['stop']:
                        slot['packet']=self.env.truncate('policy_loop',env_id=env_id)
                        session.history.result(slot['packet'])
                    else:
                        learner_rows.append((env_id,encoded))
            if learner_rows:
                actions,logps,values,diagnostics=policy_decisions(self.model,[row[1] for row in learner_rows],self.device,
                                                                top_k=-1)
                for (env_id,encoded),action,logp,value,detail in zip(learner_rows,actions,logps,values,diagnostics):
                    slot=slots[env_id];p=slot['packet'];d=p['decision']
                    transaction=d['id'] if d['kind']=='action' else p['info'].get('engineActionId',d['id'])
                    row=Transition(encoded,action,logp,value,transaction)
                    slot['records'].append(row);slot['policy_steps']+=1;attempted+=1
                    if d['kind']=='action' and d['candidates'][action]['action']['type']=='concede':
                        slot['conceded']=True
                    slot['packet'],trace=slot['session'].step(p,action,detail,value,self.env,env_id,capture_trace=False)
                    row.outcome=trace['outcome']
                    engine_steps+=int(trace['request'] is not None)
            for env_id,slot in list(slots.items()):
                p=slot['packet'];records=slot['records'];session=slot['session']
                result=p['info'].get('lastActionResult')
                if result:
                    for row in records:
                        if row.transaction_id==result['id']:
                            row.outcome=result['status']
                if p['decision'] is not None:
                    continue
                learner=slot['spec']['learner'];loop=p['info']['reason']=='policy_loop'
                discarded=0;kept_loop=0;transaction=p['info'].get('engineActionId')
                if p['info'].get('interruptedAction'):
                    if loop:
                        # Deliberate loop failures must retain the decisions that
                        # caused them, labeled interrupted, not successful play.
                        for row in records:
                            if row.transaction_id==transaction:
                                row.outcome='loop_interrupted';kept_loop+=1
                    else:
                        filtered=[row for row in records if row.transaction_id!=transaction]
                        discarded=len(records)-len(filtered);records=filtered
                terminal_reward=p['rewards'][learner] if p['terminated'] else self.config['loop_failure_return'] if loop else 0.
                if p['terminated'] or loop:
                    bootstrap=0.
                else:
                    final=self.env.final_view(learner,env_id=env_id)
                    encoded=session.external_bootstrap(final,transaction if p['info'].get('interruptedAction') else None)
                    bootstrap=self.model.values([encoded],self.device)[0]
                settled.extend(finish_trajectory(records,terminal_reward,bootstrap,self.config['gamma'],self.config['gae_lambda']))
                episodes.append({'learnerDeck':slot['spec']['decks'][learner],'learnerSeat':learner,'first':slot['spec']['first'],
                                 'seed':slot['spec']['seed'],'opponent':slot['spec']['opponent'],
                                 'winner':p['info']['winner'],'terminated':p['terminated'],'truncated':p['truncated'],
                                 'reward':p['rewards'][learner],'terminalLearningReward':terminal_reward,
                                 'appliedLoopPenalty':sum(r.reward for r in records),'bootstrapValue':bootstrap,
                                 'feedbackMode':'game_terminal' if p['terminated'] else 'loop_failure' if loop else 'external_bootstrap',
                                 'engineSteps':p['steps'],'policySteps':slot['policy_steps'],
                                 'discardedInterruptedSteps':discarded,'retainedLoopInterruptedSteps':kept_loop,
                                 'learnerConceded':slot['conceded'],'reason':p['info']['reason'],**session.summary()})
                if len(settled)<target_steps:
                    slots[env_id]=self.new_slot(env_id)
                else:
                    del slots[env_id]
            if attempted+engine_steps>max(target_steps*100,self.config['envs']*self.config['max_steps']*100):
                raise RuntimeError('Unable to collect settled policy data within the sampling limit')
        return settled,episodes
