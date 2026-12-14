"""PPO-Clip with GAE; complete learner trajectories keep opponent turns separate."""
from dataclasses import dataclass, field
from itertools import groupby
import math
import torch
from .network import collate

CANCEL_CREDIT_MODES = ('joint', 'cancel_only')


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
    token_kind: str=''
    actor_active: bool=True
    # Engine IDs are local to an environment. This marker is shared only by
    # learner decisions in one transaction of one finished trajectory.
    credit_group: object=field(default_factory=object,repr=False,compare=False)


def finish_trajectory(records,reward,bootstrap=0.0,gamma=1.0,lam=0.95,*,policy_loop=False,cancel_credit='joint'):
    """GAE over resolved engine actions, with one actor signal per path.

    Rollbacks cost no game time. The critic still predicts subsequent returns,
    but an undone path gets only its own no-progress costs as policy feedback.
    With cancel_credit='cancel_only', each engine transaction remains a single
    credit group (preserving identical advantage scaling, critic, entropy and
    batch weights), while only the cancel step stays actor-active.
    """
    if cancel_credit not in CANCEL_CREDIT_MODES:
        raise ValueError(f'Unknown cancel_credit mode: {cancel_credit}')
    groups=[list(g) for _,g in groupby(records,key=lambda r:r.transaction_id)]
    next_value=next_return=bootstrap
    for index in reversed(range(len(groups))):
        group=groups[index]
        last=index==len(groups)-1
        local=sum(r.reward for r in group)
        immediate=local+(reward if last else 0.)
        outcome=group[-1].outcome
        if outcome in ('cancelled','failed','loop_interrupted'):
            target=immediate+next_return
            advantage=immediate if policy_loop or outcome=='loop_interrupted' else local
            # Carry costs past rollbacks even at lambda=0. Never bootstrap a
            # preceding completed action from a speculative pending selection.
            next_value+=immediate
        else:
            target=immediate+gamma*((1-lam)*next_value+lam*next_return)
            advantage=target-group[0].value
            next_value=group[0].value
        next_return=target
        marker=object()
        split_cancel=(cancel_credit=='cancel_only' and outcome=='cancelled'
                      and any(r.token_kind=='cancel' for r in group))
        for row in group:
            row.credit_group=marker
            row.returns=target
            if split_cancel:
                is_cancel=row.token_kind=='cancel'
                row.actor_active=is_cancel
                row.advantage=advantage if is_cancel else 0.0
            else:
                row.actor_active=True
                row.advantage=advantage
    return records


def transaction_batches(groups,budget):
    """Shuffle whole paths. A single long path can exceed the row budget."""
    ids=[];size=0
    for i in torch.randperm(len(groups)).tolist():
        if ids and size+len(groups[i])>budget:
            yield ids
            ids=[];size=0
        ids.append(i)
        size+=len(groups[i])
    if ids:
        yield ids


def scale_advantages(advantages):
    # Centering could reward a neutral cancellation in a losing batch.
    return advantages/advantages.square().mean().sqrt().clamp_min(1e-8)


class PPO:
    def __init__(self,model,config,device='cpu'):
        self.model,self.config,self.device=model,config,device
        self.optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],eps=1e-5)
        self.last_kl_diagnostics={}

    def update(self,records):
        if not records:
            raise ValueError('No settled learner transitions in rollout')
        cfg=self.config
        groups=[list(g) for _,g in groupby(records,key=lambda r:r.credit_group)]
        tx_advantages=[next((r.advantage for r in g if r.actor_active),0.0) for g in groups]
        advantages=scale_advantages(torch.tensor(tx_advantages,dtype=torch.float32,device=self.device))
        threshold=cfg['target_kl']*1.5
        totals=[]
        single_kl_sum=0.0;single_kl_n=0
        multi_kl_sum=0.0;multi_kl_n=0
        completed_kl_sum=0.0;completed_kl_n=0
        cancel_step_kl_sum=0.0;cancel_step_kl_n=0
        cancel_prefix_kl_sum=0.0;cancel_prefix_kl_n=0
        max_approx_kl=0.0
        planned_per_epoch=0
        diag={
            'earlyStopped':False,'threshold':threshold,'stopEpoch':None,'stopMinibatch':None,
            'triggerKl':None,'triggerCompletedKl':None,'triggerCancelStepKl':None,'triggerCancelPrefixKl':None,
            'triggerSingleStepKl':None,'triggerMultiStepKl':None,
            'triggerMaxPathKl':None,'triggerMaxPathLength':None,'triggerMaxPathActiveSteps':None,
            'triggerMaxPathOutcome':None,'triggerMaxPathToken':None,'triggerMaxPathAbsLogRatio':None,
            'triggerMaxPathAdvantage':None,
            'completedKl':None,'cancelStepKl':None,'cancelPrefixKl':None,
            'multiStepPathShare':sum(len(g)>1 for g in groups)/len(groups),
            'maxPathLength':max(len(g) for g in groups),
            'completedMinibatches':0,'plannedMinibatchesPerEpoch':0,
        }
        self.model.train()
        for epoch in range(cfg['epochs']):
            stop=False
            batches=list(transaction_batches(groups,cfg['minibatch_size']))
            planned_per_epoch=len(batches)
            for batch_index,ids in enumerate(batches,start=1):
                rows=[row for i in ids for row in groups[i]]
                lengths=[len(groups[i]) for i in ids]
                owner=torch.tensor([j for j,n in enumerate(lengths) for _ in range(n)],device=self.device)
                sizes=torch.tensor(lengths,device=self.device)
                actor_mask=torch.tensor([float(r.actor_active) for r in rows],dtype=torch.float32,device=self.device)
                def path_sum(values):
                    return values.new_zeros(len(ids)).index_add(0,owner,values)
                distribution,value=self.model(collate([r.encoded for r in rows],self.device))
                action=torch.tensor([r.action for r in rows],dtype=torch.long,device=self.device)
                old_logp=torch.tensor([r.log_prob for r in rows],dtype=torch.float32,device=self.device)
                returns=torch.tensor([r.returns for r in rows],dtype=torch.float32,device=self.device)
                logp=distribution.log_prob(action)
                # The probability of the sampled path is the product of
                # conditional probabilities over actor-active steps. Clip once.
                step_log_ratio=logp-old_logp
                log_ratio=path_sum(step_log_ratio*actor_mask)
                ratio=log_ratio.exp()
                adv=advantages[ids]
                policy_loss=-torch.minimum(ratio*adv,ratio.clamp(1-cfg['clip_ratio'],1+cfg['clip_ratio'])*adv).mean()
                value_loss=0.5*(path_sum((value-returns).square())/sizes).mean()
                entropy=(path_sum(distribution.entropy())/sizes).mean()
                loss=policy_loss+cfg['value_coef']*value_loss-cfg['entropy_coef']*entropy
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Non-finite PPO loss')
                path_kl=((ratio-1)-log_ratio).detach()
                approx_kl=path_kl.mean()
                kl_val=float(approx_kl)
                if not math.isfinite(kl_val):
                    raise FloatingPointError('Non-finite PPO approx_kl')
                if kl_val>max_approx_kl:
                    max_approx_kl=kl_val
                active_steps=path_sum(actor_mask).detach()
                single_mask=active_steps==1
                multi_mask=active_steps>1
                cancel_mask=torch.tensor([groups[i][-1].outcome in ('cancelled','loop_interrupted') for i in ids],
                                         dtype=torch.bool,device=self.device)
                completed_mask=~cancel_mask
                prefix_mask_rows=1.0-actor_mask
                has_prefix=path_sum(prefix_mask_rows).detach()>0
                prefix_log_ratio=path_sum(step_log_ratio.detach()*prefix_mask_rows)
                prefix_kl=prefix_log_ratio.exp()-1.0-prefix_log_ratio
                if kl_val>threshold:
                    stop=True
                    worst_j=int(path_kl.argmax())
                    worst_group=groups[ids[worst_j]]
                    worst_token=next((r.token_kind for r in reversed(worst_group) if r.actor_active),worst_group[-1].token_kind)
                    diag.update(
                        earlyStopped=True,stopEpoch=epoch+1,stopMinibatch=batch_index,triggerKl=kl_val,
                        triggerCompletedKl=float(path_kl[completed_mask].mean()) if bool(completed_mask.any()) else None,
                        triggerCancelStepKl=float(path_kl[cancel_mask].mean()) if bool(cancel_mask.any()) else None,
                        triggerCancelPrefixKl=float(prefix_kl[has_prefix].mean()) if bool(has_prefix.any()) else None,
                        triggerSingleStepKl=float(path_kl[single_mask].mean()) if bool(single_mask.any()) else None,
                        triggerMultiStepKl=float(path_kl[multi_mask].mean()) if bool(multi_mask.any()) else None,
                        triggerMaxPathKl=float(path_kl[worst_j]),
                        triggerMaxPathLength=int(lengths[worst_j]),
                        triggerMaxPathActiveSteps=int(active_steps[worst_j]),
                        triggerMaxPathOutcome=worst_group[-1].outcome,
                        triggerMaxPathToken=worst_token or None,
                        triggerMaxPathAbsLogRatio=float(log_ratio.detach()[worst_j].abs()),
                        triggerMaxPathAdvantage=float(tx_advantages[ids[worst_j]]),
                    )
                    break
                if bool(single_mask.any()):
                    single_kl_sum+=float(path_kl[single_mask].sum())
                    single_kl_n+=int(single_mask.sum())
                if bool(multi_mask.any()):
                    multi_kl_sum+=float(path_kl[multi_mask].sum())
                    multi_kl_n+=int(multi_mask.sum())
                if bool(completed_mask.any()):
                    completed_kl_sum+=float(path_kl[completed_mask].sum())
                    completed_kl_n+=int(completed_mask.sum())
                if bool(cancel_mask.any()):
                    cancel_step_kl_sum+=float(path_kl[cancel_mask].sum())
                    cancel_step_kl_n+=int(cancel_mask.sum())
                if bool(has_prefix.any()):
                    cancel_prefix_kl_sum+=float(prefix_kl[has_prefix].sum())
                    cancel_prefix_kl_n+=int(has_prefix.sum())
                clip_fraction=float(((ratio.detach()-1).abs()>cfg['clip_ratio']).float().mean())
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
                self.optimizer.step()
                totals.append(dict(policy_loss=float(policy_loss.detach()),value_loss=float(value_loss.detach()),
                                   entropy=float(entropy.detach()),approx_kl=kl_val,
                                   clip_fraction=clip_fraction,grad_norm=float(norm)))
            if stop:
                break
        diag['completedMinibatches']=len(totals)
        diag['plannedMinibatchesPerEpoch']=planned_per_epoch
        diag['completedKl']=completed_kl_sum/completed_kl_n if completed_kl_n else None
        diag['cancelStepKl']=cancel_step_kl_sum/cancel_step_kl_n if cancel_step_kl_n else None
        diag['cancelPrefixKl']=cancel_prefix_kl_sum/cancel_prefix_kl_n if cancel_prefix_kl_n else None
        self.last_kl_diagnostics=diag
        result={k:sum(row[k] for row in totals)/len(totals) for k in totals[0]} if totals else {}
        result.update(
            max_approx_kl=max_approx_kl,
            kl_early_stopped=int(diag['earlyStopped']),
            kl_trigger=float(diag['triggerKl'] or 0.0),
            kl_single_step=single_kl_sum/single_kl_n if single_kl_n else 0.0,
            kl_multi_step=multi_kl_sum/multi_kl_n if multi_kl_n else 0.0,
            kl_completed=float(diag['completedKl'] or 0.0),
            kl_cancel_step=float(diag['cancelStepKl'] or 0.0),
            kl_cancel_prefix=float(diag['cancelPrefixKl'] or 0.0),
        )
        if any(not math.isfinite(v) for v in result.values()):
            raise FloatingPointError('Non-finite PPO metrics')
        return dict(result,minibatches=len(totals),epochs_attempted=epoch+1,samples=len(records),
                    transactions=len(groups),cancelledTransactions=sum(g[-1].outcome=='cancelled' for g in groups))
