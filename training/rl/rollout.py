"""Fixed-deck rollouts against isolated baseline opponents, no tactical shaping."""
import hashlib
from .choices import ChoiceController
from .encoding import DECK_IDS
from .ppo import Transition,finish_trajectory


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

    def collect(self,target_steps):
        slots={}
        for env_id in range(self.config['envs']):
            spec=lineup(self.episode_index,self.config['seed'])
            self.episode_index+=1
            packet=self.env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'],env_id=env_id)
            slots[env_id]={'packet':packet,'spec':spec,'controller':None,'records':[],'policy_steps':0,'conceded':False}
        settled,episodes=[],[]
        attempted,engine_steps=0,0
        self.model.eval()
        # Finish whole episodes before each PPO update. No old-policy partial
        # rollout survives an update and no opponent transition enters PPO.
        while slots:
            learner_rows=[]
            for env_id,slot in list(slots.items()):
                p=slot['packet']
                if p['player']!=slot['spec']['learner']:
                    selection=self.env.baseline(slot['spec']['opponent'],env_id=env_id)
                    slot['packet']=self.env.step(selection,env_id=env_id)
                    engine_steps+=1
                else:
                    if slot['controller'] is None:
                        slot['controller']=ChoiceController(p)
                    controller=slot['controller']
                    encoded=self.encoder.encode(p,controller)
                    learner_rows.append((env_id,encoded))
            if learner_rows:
                actions,logps,values=self.model.act([row[1] for row in learner_rows],self.device)
                for (env_id,encoded),action,logp,value in zip(learner_rows,actions,logps,values):
                    slot=slots[env_id]
                    p=slot['packet']
                    transaction=p['decision']['id'] if p['decision']['kind']=='action' else p['info'].get('engineActionId',p['decision']['id'])
                    slot['records'].append(Transition(encoded,action,logp,value,transaction))
                    slot['policy_steps']+=1
                    attempted+=1
                    if p['decision']['kind']=='action' and p['decision']['candidates'][action]['action']['type']=='concede':
                        slot['conceded']=True
                    selection=slot['controller'].advance(action)
                    if selection is not None:
                        slot['packet']=self.env.step(selection,env_id=env_id)
                        engine_steps+=1
                        slot['controller']=None
            for env_id,slot in list(slots.items()):
                p=slot['packet']
                if p['decision'] is not None:
                    continue
                learner=slot['spec']['learner']
                records=slot['records']
                discarded=0
                if p['info'].get('interruptedAction'):
                    transaction=p['info']['engineActionId']
                    filtered=[row for row in records if row.transaction_id!=transaction]
                    discarded=len(records)-len(filtered)
                    records=filtered
                final=self.env.final_view(learner,env_id=env_id)
                bootstrap=0.0 if p['terminated'] else self.model.values([self.encoder.encode(final)],self.device)[0]
                settled.extend(finish_trajectory(records,p['rewards'][learner] if p['terminated'] else 0.0,
                                                  bootstrap,self.config['gamma'],self.config['gae_lambda']))
                episodes.append({'learnerDeck':slot['spec']['decks'][learner],'learnerSeat':learner,'first':slot['spec']['first'],
                                 'seed':slot['spec']['seed'],'opponent':slot['spec']['opponent'],
                                 'winner':p['info']['winner'],'terminated':p['terminated'],'truncated':p['truncated'],
                                 'reward':p['rewards'][learner],'engineSteps':p['steps'],'policySteps':slot['policy_steps'],
                                 'discardedInterruptedSteps':discarded,'learnerConceded':slot['conceded'],'reason':p['info']['reason']})
                if len(settled)<target_steps:
                    spec=lineup(self.episode_index,self.config['seed'])
                    self.episode_index+=1
                    packet=self.env.reset(seed=spec['seed'],decks=spec['decks'],first=spec['first'],env_id=env_id)
                    slots[env_id]={'packet':packet,'spec':spec,'controller':None,'records':[],'policy_steps':0,'conceded':False}
                else:
                    del slots[env_id]
            if attempted+engine_steps>max(target_steps*100,self.config['envs']*self.config['max_steps']*100):
                raise RuntimeError('Unable to collect settled policy data within the sampling limit')
        return settled,episodes
