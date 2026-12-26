"""RLHF-style anchored PPO with Critic Warmup, Anchor-KL regularization, and cancel zero-entropy.

Kept strictly outside encoding.py's and stage7.py's hashed module tuples so
layoutFingerprint and stage7Fingerprint remain 100% unchanged and fully compatible
with all historical Stage 5/6/7 checkpoints.
"""
import copy
from itertools import groupby
import math
import torch

from .network import collate
from .ppo import PPO, scale_advantages, transaction_batches

ANCHOR_KL_MODES = ('reverse', 'forward')


class AnchoredPPO(PPO):
    """Drop-in PPO subclass adding:
    1. Critic Warmup (`critic_warmup_steps`): freezes all non-critic weights so the BC/anchor
       actor stays bit-for-bit invariant while `critic.*` calibrates across all decks.
    2. Anchor-KL regularization (`anchor_kl_coef`, `anchor_kl_mode='reverse'|'forward'`):
       penalizes divergence from the frozen initialization anchor policy (reverse KL
       `KL(pi_new || pi_anchor)` prevents hallucinating low-probability exploits while
       allowing sharpening onto genuinely winning lines).
    3. Zero entropy on cancelled/interrupted transactions (`cancel_zero_entropy`):
       removes the free entropy-farming reward on cancelled retreat/ability paths.
    """

    def __init__(self, model, config, device='cpu', *, anchor_model=None):
        super().__init__(model, config, device)
        self.critic_warmup_steps = int(config.get('critic_warmup_steps', 0) or 0)
        self.anchor_kl_coef = float(config.get('anchor_kl_coef', 0.0) or 0.0)
        self.anchor_kl_mode = str(config.get('anchor_kl_mode', 'reverse') or 'reverse')
        self.cancel_zero_entropy = bool(config.get('cancel_zero_entropy', False))
        if self.anchor_kl_mode not in ANCHOR_KL_MODES:
            raise ValueError(f'anchor_kl_mode must be one of {ANCHOR_KL_MODES}')
        if self.anchor_kl_coef > 0.0:
            if anchor_model is not None:
                self.anchor_model = anchor_model
            else:
                cloned = copy.deepcopy(model).to(device).eval()
                for p in cloned.parameters():
                    p.requires_grad_(False)
                self.anchor_model = cloned
        else:
            self.anchor_model = anchor_model

    def in_critic_warmup(self, current_steps):
        return self.critic_warmup_steps > 0 and int(current_steps) < self.critic_warmup_steps

    def _compute_step_anchor_kl(self, distribution, batch):
        with torch.no_grad():
            anchor_dist, _ = self.anchor_model(batch)
        p_a = anchor_dist.probs.clamp_min(1e-8)
        p_n = distribution.probs.clamp_min(1e-8)
        if self.anchor_kl_mode == 'forward':
            p_a_masked = torch.where(batch['mask'], anchor_dist.probs, torch.zeros_like(p_a))
            return (p_a_masked * (p_a.log() - p_n.log())).sum(dim=-1).clamp_min(0.0)
        # Reverse KL: KL(pi_new || pi_anchor) — standard RLHF mode-seeking regularizer
        p_n_masked = torch.where(batch['mask'], distribution.probs, torch.zeros_like(p_n))
        return (p_n_masked * (p_n.log() - p_a.log())).sum(dim=-1).clamp_min(0.0)

    def _critic_warmup_update(self, groups, cfg):
        """Train ONLY `critic.*` parameters on on-policy returns; actor stays bit-for-bit frozen."""
        critic_params = []
        saved_flags = []
        for name, param in self.model.named_parameters():
            saved_flags.append((param, param.requires_grad))
            is_critic = name.startswith('critic.')
            param.requires_grad_(is_critic)
            if is_critic:
                critic_params.append(param)
        if not critic_params:
            for param, flag in saved_flags:
                param.requires_grad_(flag)
            raise ValueError('No critic.* parameters found for critic warmup')

        totals = []
        diag = {
            'earlyStopped': False, 'threshold': cfg['target_kl'] * 1.5, 'stopEpoch': None, 'stopMinibatch': None,
            'triggerKl': None, 'triggerCompletedKl': None, 'triggerCancelStepKl': None, 'triggerCancelPrefixKl': None,
            'triggerSingleStepKl': None, 'triggerMultiStepKl': None,
            'triggerMaxPathKl': None, 'triggerMaxPathLength': None, 'triggerMaxPathActiveSteps': None,
            'triggerMaxPathOutcome': None, 'triggerMaxPathToken': None, 'triggerMaxPathAbsLogRatio': None,
            'triggerMaxPathAdvantage': None,
            'completedKl': None, 'cancelStepKl': None, 'cancelPrefixKl': None,
            'multiStepPathShare': sum(len(g) > 1 for g in groups) / len(groups),
            'maxPathLength': max(len(g) for g in groups),
            'completedMinibatches': 0, 'plannedMinibatchesPerEpoch': 0,
            'criticWarmup': True,
        }
        try:
            self.model.train()
            for _ in range(cfg['epochs']):
                batches = list(transaction_batches(groups, cfg['minibatch_size']))
                diag['plannedMinibatchesPerEpoch'] = len(batches)
                for ids in batches:
                    rows = [row for i in ids for row in groups[i]]
                    lengths = [len(groups[i]) for i in ids]
                    owner = torch.tensor([j for j, n in enumerate(lengths) for _ in range(n)], device=self.device)
                    sizes = torch.tensor(lengths, device=self.device)
                    batch = collate([r.encoded for r in rows], self.device)
                    _, value = self.model(batch)
                    returns = torch.tensor([r.returns for r in rows], dtype=torch.float32, device=self.device)
                    path_vloss = value.new_zeros(len(ids)).index_add(0, owner, (value - returns).square()) / sizes
                    value_loss = 0.5 * path_vloss.mean()
                    loss = cfg['value_coef'] * value_loss
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Non-finite critic warmup loss')
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(critic_params, cfg['max_grad_norm'], error_if_nonfinite=True))
                    self.optimizer.step()
                    diag['completedMinibatches'] += 1
                    totals.append((0.0, float(value_loss.detach()), 0.0, 0.0, 0.0, grad_norm, 0.0))
        finally:
            for param, flag in saved_flags:
                param.requires_grad_(flag)

        self.last_kl_diagnostics = diag
        count = max(1, len(totals))
        names = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm', 'anchor_kl')
        out = {k: sum(row[i] for row in totals) / count for i, k in enumerate(names)}
        out.update(
            max_approx_kl=0.0, kl_early_stopped=0, kl_trigger=0.0,
            kl_single_step=0.0, kl_multi_step=0.0, kl_completed=0.0,
            kl_cancel_step=0.0, kl_cancel_prefix=0.0,
            criticWarmup=True,
        )
        return out

    def update(self, records, *, current_steps=0):
        if not records:
            raise ValueError('No settled learner transitions in rollout')
        cfg = self.config
        groups = [list(g) for _, g in groupby(records, key=lambda r: r.credit_group)]
        if self.in_critic_warmup(current_steps):
            return self._critic_warmup_update(groups, cfg)

        tx_advantages = [next((r.advantage for r in g if r.actor_active), 0.0) for g in groups]
        advantages = scale_advantages(torch.tensor(tx_advantages, dtype=torch.float32, device=self.device))
        threshold = cfg['target_kl'] * 1.5
        totals = []
        single_kl_sum = 0.0; single_kl_n = 0
        multi_kl_sum = 0.0; multi_kl_n = 0
        completed_kl_sum = 0.0; completed_kl_n = 0
        cancel_step_kl_sum = 0.0; cancel_step_kl_n = 0
        cancel_prefix_kl_sum = 0.0; cancel_prefix_kl_n = 0
        max_approx_kl = 0.0
        planned_per_epoch = 0
        diag = {
            'earlyStopped': False, 'threshold': threshold, 'stopEpoch': None, 'stopMinibatch': None,
            'triggerKl': None, 'triggerCompletedKl': None, 'triggerCancelStepKl': None, 'triggerCancelPrefixKl': None,
            'triggerSingleStepKl': None, 'triggerMultiStepKl': None,
            'triggerMaxPathKl': None, 'triggerMaxPathLength': None, 'triggerMaxPathActiveSteps': None,
            'triggerMaxPathOutcome': None, 'triggerMaxPathToken': None, 'triggerMaxPathAbsLogRatio': None,
            'triggerMaxPathAdvantage': None,
            'completedKl': None, 'cancelStepKl': None, 'cancelPrefixKl': None,
            'multiStepPathShare': sum(len(g) > 1 for g in groups) / len(groups),
            'maxPathLength': max(len(g) for g in groups),
            'completedMinibatches': 0, 'plannedMinibatchesPerEpoch': 0,
            'criticWarmup': False,
        }
        self.model.train()
        for epoch in range(cfg['epochs']):
            stop = False
            batches = list(transaction_batches(groups, cfg['minibatch_size']))
            planned_per_epoch = len(batches)
            for batch_index, ids in enumerate(batches, start=1):
                rows = [row for i in ids for row in groups[i]]
                lengths = [len(groups[i]) for i in ids]
                owner = torch.tensor([j for j, n in enumerate(lengths) for _ in range(n)], device=self.device)
                sizes = torch.tensor(lengths, device=self.device)
                actor_mask = torch.tensor([float(r.actor_active) for r in rows], dtype=torch.float32, device=self.device)

                def path_sum(values):
                    return values.new_zeros(len(ids)).index_add(0, owner, values)

                batch = collate([r.encoded for r in rows], self.device)
                distribution, value = self.model(batch)
                action = torch.tensor([r.action for r in rows], dtype=torch.long, device=self.device)
                old_logp = torch.tensor([r.log_prob for r in rows], dtype=torch.float32, device=self.device)
                returns = torch.tensor([r.returns for r in rows], dtype=torch.float32, device=self.device)
                logp = distribution.log_prob(action)
                step_log_ratio = logp - old_logp
                log_ratio = path_sum(step_log_ratio * actor_mask)
                ratio = log_ratio.exp()
                adv = advantages[ids]
                policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg['clip_ratio'], 1 + cfg['clip_ratio']) * adv).mean()
                value_loss = 0.5 * (path_sum((value - returns).square()) / sizes).mean()

                cancel_mask = torch.tensor(
                    [groups[i][-1].outcome in ('cancelled', 'loop_interrupted') for i in ids],
                    dtype=torch.bool, device=self.device,
                )
                completed_mask = ~cancel_mask
                per_path_entropy = path_sum(distribution.entropy()) / sizes
                if self.cancel_zero_entropy:
                    entropy = per_path_entropy[completed_mask].mean() if bool(completed_mask.any()) else per_path_entropy.new_tensor(0.0)
                else:
                    entropy = per_path_entropy.mean()

                if self.anchor_kl_coef > 0.0 and self.anchor_model is not None:
                    step_anchor_kl = self._compute_step_anchor_kl(distribution, batch)
                    anchor_kl = (path_sum(step_anchor_kl) / sizes).mean()
                else:
                    anchor_kl = policy_loss.new_tensor(0.0)

                loss = (
                    policy_loss
                    + cfg['value_coef'] * value_loss
                    - cfg['entropy_coef'] * entropy
                    + self.anchor_kl_coef * anchor_kl
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Non-finite AnchoredPPO loss')

                path_kl = ((ratio - 1) - log_ratio).detach()
                approx_kl = path_kl.mean()
                kl_val = float(approx_kl)
                if not math.isfinite(kl_val):
                    raise FloatingPointError('Non-finite AnchoredPPO approx_kl')
                if kl_val > max_approx_kl:
                    max_approx_kl = kl_val
                active_steps = path_sum(actor_mask).detach()
                single_mask = active_steps == 1
                multi_mask = active_steps > 1
                prefix_mask_rows = 1.0 - actor_mask
                has_prefix = path_sum(prefix_mask_rows).detach() > 0
                prefix_log_ratio = path_sum(step_log_ratio.detach() * prefix_mask_rows)
                prefix_kl = prefix_log_ratio.exp() - 1.0 - prefix_log_ratio
                if kl_val > threshold:
                    stop = True
                    worst_j = int(path_kl.argmax())
                    worst_group = groups[ids[worst_j]]
                    worst_token = next((r.token_kind for r in reversed(worst_group) if r.actor_active), worst_group[-1].token_kind)
                    diag.update(
                        earlyStopped=True, stopEpoch=epoch + 1, stopMinibatch=batch_index, triggerKl=kl_val,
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
                    single_kl_sum += float(path_kl[single_mask].sum())
                    single_kl_n += int(single_mask.sum())
                if bool(multi_mask.any()):
                    multi_kl_sum += float(path_kl[multi_mask].sum())
                    multi_kl_n += int(multi_mask.sum())
                if bool(completed_mask.any()):
                    completed_kl_sum += float(path_kl[completed_mask].sum())
                    completed_kl_n += int(completed_mask.sum())
                if bool(cancel_mask.any()):
                    cancel_step_kl_sum += float(path_kl[cancel_mask].sum())
                    cancel_step_kl_n += int(cancel_mask.sum())
                if bool(has_prefix.any()):
                    cancel_prefix_kl_sum += float(prefix_kl[has_prefix].sum())
                    cancel_prefix_kl_n += int(has_prefix.sum())
                clip_fraction = float(((ratio.detach() - 1).abs() > cfg['clip_ratio']).float().mean())
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True))
                self.optimizer.step()
                diag['completedMinibatches'] += 1
                totals.append((
                    float(policy_loss.detach()),
                    float(value_loss.detach()),
                    float(entropy.detach()),
                    kl_val,
                    clip_fraction,
                    grad_norm,
                    float(anchor_kl.detach()),
                ))
            if stop:
                break

        diag['plannedMinibatchesPerEpoch'] = planned_per_epoch
        diag['completedKl'] = (completed_kl_sum / completed_kl_n) if completed_kl_n else None
        diag['cancelStepKl'] = (cancel_step_kl_sum / cancel_step_kl_n) if cancel_step_kl_n else None
        diag['cancelPrefixKl'] = (cancel_prefix_kl_sum / cancel_prefix_kl_n) if cancel_prefix_kl_n else None
        self.last_kl_diagnostics = diag
        count = max(1, len(totals))
        names = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'grad_norm', 'anchor_kl')
        out = {k: sum(row[i] for row in totals) / count for i, k in enumerate(names)}
        out.update(
            max_approx_kl=max_approx_kl,
            kl_early_stopped=1 if diag['earlyStopped'] else 0,
            kl_trigger=float(diag['triggerKl'] or 0.0),
            kl_single_step=(single_kl_sum / single_kl_n) if single_kl_n else 0.0,
            kl_multi_step=(multi_kl_sum / multi_kl_n) if multi_kl_n else 0.0,
            kl_completed=float(diag['completedKl'] or 0.0),
            kl_cancel_step=float(diag['cancelStepKl'] or 0.0),
            kl_cancel_prefix=float(diag['cancelPrefixKl'] or 0.0),
            criticWarmup=False,
        )
        return out
