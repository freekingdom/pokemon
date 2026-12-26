"""Cancellation protection for Stage7 learners, leaving reference policies frozen.

The original panel and collector are covered by the U165 checkpoint fingerprint.
Reuse their exact schedules, opponent selection, rule checks and episode summaries.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

from . import cancel_guard, stage7
from .checkpoint import atomic_json
from .evaluation import summarize
from .self_play import OpponentPool, SelfPlayCollector
from .stage7_audit import AuditSession
from .stage7_eval import Panel


def guard_fingerprint():
    return hashlib.sha256(Path(cancel_guard.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()


class GuardedAuditSession(cancel_guard.CancelGuard, AuditSession):
    pass


class GuardedCollector(SelfPlayCollector):
    def new_slot(self, env_id):
        slot = super().new_slot(env_id)
        slot['session'] = GuardedAuditSession(self.encoder, self.config)
        return slot

    def collect(self, target_steps, *, evaluation_games=None):
        mode = self.config.get('cancel_credit_mode', 'joint')
        if mode != 'repeat_joint' or evaluation_games is not None:
            return super().collect(target_steps, evaluation_games=evaluation_games)
        self.config['cancel_credit_mode'] = 'cancel_only'
        try:
            settled, episodes = super().collect(target_steps, evaluation_games=evaluation_games)
        finally:
            self.config['cancel_credit_mode'] = mode
        cancel_guard.apply_repeat_joint_cancel_credit(settled)
        return settled, episodes


def guard_summary(rows):
    guards = [row['cancelGuard'] for row in rows]
    return dict(games=sum(bool(g.get('decisions')) for g in guards),
                decisions=sum(g.get('decisions', 0) for g in guards),
                retreat=sum(g.get('retreat', 0) for g in guards),
                policyLoops=sum(row['reason'] == 'policy_loop' for row in rows))


def _groups(episodes, key):
    groups = defaultdict(list)
    for e in episodes:
        groups[key(e)].append(e)
    return {k: dict(summarize(rows), cancelGuard=guard_summary(rows)) for k, rows in groups.items()}


@torch.no_grad()
def run_guarded_panel(env, encoder, model, cfg, curriculum, anchor, reference, teacher,
                      device, progress, output, *, seed, full=False, opponents=None, learners=None):
    steps = progress['steps']
    nets = {'u1300': reference, 'init': anchor, 'teacher': None}
    pool = OpponentPool(encoder, cfg, device=device, deterministic=True)
    scores = {}
    for label in opponents or nets:
        schedule = Panel(curriculum, seed, label, cfg['eval_games_per_case'], full=full)
        if learners:
            schedule.cases = [c for c in schedule.cases if c[0] in learners]
        if not schedule.cases:
            raise ValueError('No learner decks for evaluation')
        print(json.dumps(dict(evaluating=label, games=len(schedule.cases), steps=steps)), flush=True)
        collector = GuardedCollector(env, encoder, model, cfg, pool, device, teacher=teacher,
                                     session_factory=AuditSession, curriculum=schedule,
                                     reference=(label, nets[label]))
        _, episodes = collector.collect(0, evaluation_games=len(schedule.cases))
        for e in episodes:
            e['opponent'] = label
            for k in ('terminalLearningReward', 'feedbackMode', 'bootstrapValue', 'appliedLoopPenalty'):
                e.pop(k, None)
        guard = guard_summary(episodes)
        report = dict(checkpointSteps=steps, updates=progress['updates'], opponent=label,
                      runId=progress['runId'], initialization=cfg['stage7']['initialization'],
                      rulesFingerprint=encoder.metadata['rulesFingerprint'], evaluationSeed=seed,
                      cancelGuardFingerprint=guard_fingerprint(), cancelGuard=guard,
                      full=full, deterministic=True, summary=summarize(episodes),
                      byDeck=_groups(episodes, lambda e: e['learnerDeck']),
                      byPool=_groups(episodes, lambda e: 'custom' if e['learnerDeck'] in curriculum.custom else 'preset'),
                      byMatchup=_groups(episodes, lambda e: e['learnerDeck']+'_vs_'+e['opponentDeck']),
                      stage7=stage7.summary(episodes), episodes=episodes)
        atomic_json(Path(output)/f'{steps:09d}-vs-{label}.json', report)
        scores[label] = {k: v['winRateAllAttempts'] for k, v in report['byPool'].items()}
        print(json.dumps(dict(evaluated=label, winRates=scores[label], steps=steps, cancelGuard=guard)), flush=True)
    return scores
