"""PPO-Clip with GAE; complete learner trajectories keep opponent turns separate."""
from dataclasses import dataclass
import math
import torch
from .network import collate


@dataclass
class Transition:
    encoded: object
    action: int
    log_prob: float
    value: float
    transaction_id: str
    advantage: float=0.0
    returns: float=0.0
    reward: float=0.0
    outcome: str='pending'


def finish_trajectory(records,reward,bootstrap=0.0,gamma=1.0,lam=0.95):
    """Combine explicit per-decision feedback and the final learning reward.

    gamma=1 avoids preferring tactics merely because they require fewer target
    choices. Lambda decays only across resolved engine actions, not resource
    prefixes or cancelled transactions. External limits bootstrap; loops receive
    explicit failure target without pretending the opponent won the game.
    """
    next_value,advantage=bootstrap,0.0
    for i in reversed(range(len(records))):
        row=records[i]
        immediate=row.reward+(reward if i==len(records)-1 else 0.0)
        same_action=i+1<len(records) and row.transaction_id==records[i+1].transaction_id
        staged=row.outcome in ('cancelled','failed','loop_interrupted')
        step_gamma=1.0 if same_action or staged else gamma
        trace_lambda=1.0 if same_action or staged else lam
        delta=immediate+step_gamma*next_value-row.value
        advantage=delta+step_gamma*trace_lambda*advantage
        row.advantage=advantage
        row.returns=advantage+row.value
        next_value=row.value
    return records


class PPO:
    def __init__(self,model,config,device='cpu'):
        self.model,self.config,self.device=model,config,device
        self.optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],eps=1e-5)

    def update(self,records):
        if not records:
            raise ValueError('No settled learner transitions in rollout')
        cfg=self.config
        advantages=torch.tensor([r.advantage for r in records],dtype=torch.float32,device=self.device)
        advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-8)
        totals=[]
        self.model.train()
        for epoch in range(cfg['epochs']):
            order=torch.randperm(len(records)).tolist()
            stop=False
            for offset in range(0,len(order),cfg['minibatch_size']):
                ids=order[offset:offset+cfg['minibatch_size']]
                rows=[records[i] for i in ids]
                distribution,value=self.model(collate([r.encoded for r in rows],self.device))
                action=torch.tensor([r.action for r in rows],dtype=torch.long,device=self.device)
                old_logp=torch.tensor([r.log_prob for r in rows],dtype=torch.float32,device=self.device)
                returns=torch.tensor([r.returns for r in rows],dtype=torch.float32,device=self.device)
                logp=distribution.log_prob(action)
                log_ratio=logp-old_logp
                ratio=log_ratio.exp()
                adv=advantages[ids]
                policy_loss=-torch.minimum(ratio*adv,ratio.clamp(1-cfg['clip_ratio'],1+cfg['clip_ratio'])*adv).mean()
                value_loss=0.5*(value-returns).square().mean()
                entropy=distribution.entropy().mean()
                loss=policy_loss+cfg['value_coef']*value_loss-cfg['entropy_coef']*entropy
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Non-finite PPO loss')
                approx_kl=((ratio-1)-log_ratio).mean()
                if float(approx_kl.detach())>cfg['target_kl']*1.5:
                    stop=True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
                self.optimizer.step()
                totals.append(dict(policy_loss=float(policy_loss.detach()),value_loss=float(value_loss.detach()),
                                   entropy=float(entropy.detach()),approx_kl=float(approx_kl.detach()),grad_norm=float(norm)))
            if stop:
                break
        result={k:sum(row[k] for row in totals)/len(totals) for k in totals[0]} if totals else {}
        if any(not math.isfinite(v) for v in result.values()):
            raise FloatingPointError('Non-finite PPO metrics')
        return dict(result,minibatches=len(totals),epochs_attempted=epoch+1,samples=len(records))
