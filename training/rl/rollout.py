"""Fixed-deck rollouts against isolated baseline opponents, no tactical shaping."""
import hashlib
from .deck_variants import resolve_match_decks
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
        self.variant_ratio=float(config.get('variant_ratio',0.0) or 0.0)
        self.variant_edits=int(config.get('variant_edits',6) or 6)

    def new_slot(self,env_id):
        ep_idx=self.episode_index
        spec=lineup(ep_idx,self.config['seed'])
        self.episode_index+=1
        env_decks,var_meta=resolve_match_decks(
            spec['decks'],self.encoder.catalog,seed=self.config['seed'],
            episode_index=ep_idx,variant_ratio=self.variant_ratio,max_edits=self.variant_edits,
        )
        packet=self.env.reset(seed=spec['seed'],decks=env_decks,first=spec['first'],env_id=env_id)
        return {'packet':packet,'spec':spec,'variant_meta':var_meta,'session':PolicySession(self.encoder,self.config),
                'records':[],'policy_steps':0,'conceded':False}

    def collect(self,target_steps):
        slots={i:self.new_slot(i) for i in range(self.config['envs'])}
        settled,episodes=[],[]
        attempted,engine_steps=0,0
        self.model.eval()
        while slots:
            learner_rows=[]
            baseline_requests=[]
            step_requests=[]
            for env_id,slot in list(slots.items()):
                p=slot['packet'];session=slot['session']
                if p['player']!=slot['spec']['learner']:
                    baseline_requests.append((env_id,slot['spec']['opponent']))
                else:
                    forced=session.forced_request(p)
                    if forced is not None:
                        step_requests.append((env_id,forced))
                        continue
                    encoded,feedback=session.prepare(p)
                    if feedback['penalty'] and slot['records']:
                        slot['records'][-1].reward+=feedback['penalty']
                    if feedback['stop']:
                        slot['packet']=self.env.truncate('policy_loop',env_id=env_id)
                        session.result(slot['packet'])
                    else:
                        learner_rows.append((env_id,encoded))
            if baseline_requests:
                if hasattr(self.env,'baseline_many') and len(baseline_requests)>1:
                    selections=self.env.baseline_many(baseline_requests)
                else:
                    selections={env_id:self.env.baseline(kind,env_id=env_id) for env_id,kind in baseline_requests}
                for env_id,_ in baseline_requests:
                    step_requests.append((env_id,selections[env_id]))
            if step_requests:
                if hasattr(self.env,'step_many') and len(step_requests)>1:
                    packets=self.env.step_many(step_requests)
                else:
                    packets={env_id:self.env.step(sel,env_id=env_id) for env_id,sel in step_requests}
                for env_id,_ in step_requests:
                    slot=slots[env_id]
                    slot['packet']=packets[env_id]
                    slot['session'].result(slot['packet'])
                    engine_steps+=1
            if learner_rows:
                actions,logps,values,diagnostics=policy_decisions(self.model,[row[1] for row in learner_rows],self.device,
                                                                top_k=-1)
                staged=[]
                learner_steps=[]
                for (env_id,encoded),action,logp,value,detail in zip(learner_rows,actions,logps,values,diagnostics):
                    slot=slots[env_id];p=slot['packet'];d=p['decision']
                    transaction=d['id'] if d['kind']=='action' else p['info'].get('engineActionId',d['id'])
                    row=Transition(encoded,action,logp,value,transaction)
                    slot['records'].append(row);slot['policy_steps']+=1;attempted+=1
                    if d['kind']=='action' and d['candidates'][action]['action']['type']=='concede':
                        slot['conceded']=True
                    controller,token,selection,trace=slot['session'].begin_step(p,action,detail,value,capture_trace=False)
                    row.token_kind=token.kind
                    staged.append((env_id,slot,p,row,controller,token,selection,trace))
                    if selection is not None:
                        learner_steps.append((env_id,selection))
                if learner_steps:
                    if hasattr(self.env,'step_many') and len(learner_steps)>1:
                        packets=self.env.step_many(learner_steps)
                    else:
                        packets={env_id:self.env.step(sel,env_id=env_id) for env_id,sel in learner_steps}
                else:
                    packets={}
                for env_id,slot,p,row,controller,token,selection,trace in staged:
                    after=packets[env_id] if selection is not None else p
                    slot['packet'],trace=slot['session'].finish_step(p,controller,token,selection,after,trace)
                    row.outcome=trace['outcome']
                    engine_steps+=int(trace['request'] is not None)
            for env_id,slot in list(slots.items()):
                p=slot['packet'];records=slot['records'];session=slot['session']
                result=p['info'].get('lastActionResult')
                if result:
                    # Only the newest path can have just settled. A pending
                    # decision may still carry the preceding result packet.
                    for row in reversed(records):
                        if row.transaction_id!=result['id']:
                            break
                        row.outcome=result['status']
                        row.reward+=session.history.cancel_feedback.pop(result['id'],0.)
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
                settled.extend(finish_trajectory(records,terminal_reward,bootstrap,self.config['gamma'],
                                                 self.config['gae_lambda'],policy_loop=loop,
                                                 cancel_credit=self.config.get('cancel_credit_mode','joint')))
                var_meta=slot.get('variant_meta') or {'variantsUsed':[False,False],'fingerprints':[None,None]}
                episodes.append({'learnerDeck':slot['spec']['decks'][learner],
                                 'learnerVariant':bool(var_meta['variantsUsed'][learner]),
                                 'opponentVariant':bool(var_meta['variantsUsed'][1-learner]),
                                 'learnerDeckFingerprint':var_meta['fingerprints'][learner],
                                 'opponentDeckFingerprint':var_meta['fingerprints'][1-learner],
                                 'learnerSeat':learner,'first':slot['spec']['first'],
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
