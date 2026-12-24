"""Fixed deterministic regression panel. Reuse batched collector without PPO or sampling."""
import hashlib
import json
from pathlib import Path

import torch

from .architectures import build_policy_network
from .checkpoint import atomic_json, load_checkpoint
from .deck_variants import deck_list_fingerprint
from .evaluation import summarize
from .rollout import episode_seed
from .self_play import SelfPlayCollector, OpponentPool
from .stage7 import ROOT, summary
from .stage7_audit import AuditSession


def load_reference(cfg, encoder, device, *, resume):
    plan = cfg['stage7']
    path = ROOT / plan['reference']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if resume and digest != plan.get('referenceSHA256'):
        raise ValueError('Frozen Stage7 reference changed since training')
    data = load_checkpoint(path, encoder, evaluation_only=True)
    if data['encoder'] != encoder.metadata or data.get('migration', {}).get('sourceUpdates') != 1300:
        raise ValueError('Expected migrated U1300 reference weights')
    plan['referenceSHA256'] = digest
    net = build_policy_network(encoder, cfg).to(device)
    net.load_state_dict(data['model'], strict=True)
    return ('u1300', net.eval().requires_grad_(False))


class Panel:
    def __init__(self, curriculum, seed, opponent, repeats, *, full=False):
        self.seed = seed
        self.opponent = opponent
        self.lists = {d['id']: d for d in curriculum.catalog['decks']}
        self.lists.update(curriculum.custom)
        self.custom = curriculum.custom
        self.cases = []
        # Fixed panel = one matchup per deck, with four seat/initiative combinations.
        # Full = every ordered pair, including mirrors. Keep training and eval seeds disjoint.
        ids = curriculum.ids
        focus = {'preset-eevee-box': 'preset-gholdengo',
                 'preset-joltik': 'preset-selfdestruct-dragapult',
                 'preset-gardevoir': 'preset-froslass'}
        for i, deck in enumerate(ids):
            other = focus.get(deck)
            if other not in ids:
                other = ids[(i+3) % len(ids)]
            for opp in ids if full else [other]:
                for _ in range(repeats):
                    for seat in (0, 1):
                        for first in (0, 1):
                            self.cases.append((deck, opp, seat, first))

    def match(self, index, mix):
        deck, opp, seat, first = self.cases[index]
        pair = [deck, opp] if not seat else [opp, deck]
        spec = dict(seed=episode_seed(self.seed, index, evaluation=True), decks=pair,
                    learner=seat, first=first, isMirror=deck == opp, reference=True,
                    opponent='teacher' if self.opponent == 'teacher' else 'self_play')
        return (spec, [self.custom.get(k, k) for k in pair],
                dict(variantsUsed=[False, False], fingerprints=[
                    deck_list_fingerprint(self.lists[k]['list']) for k in pair]))


@torch.no_grad()
def run_panel(env, encoder, model, cfg, curriculum, anchor, reference, teacher,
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
        collector = SelfPlayCollector(env, encoder, model, cfg, pool, device, teacher=teacher,
                                      session_factory=AuditSession, curriculum=schedule,
                                      reference=(label, nets[label]))
        _, episodes = collector.collect(0, evaluation_games=len(schedule.cases))
        for e in episodes:
            e['opponent'] = label
            for k in ('terminalLearningReward', 'feedbackMode', 'bootstrapValue', 'appliedLoopPenalty'):
                e.pop(k, None)
        def group(key):
            groups = {}
            for e in episodes:
                groups.setdefault(key(e), []).append(e)
            return {k: summarize(v) for k, v in groups.items()}
        report = dict(checkpointSteps=steps, updates=progress['updates'], opponent=label,
                      runId=progress['runId'], initialization=cfg['stage7']['initialization'],
                      rulesFingerprint=encoder.metadata['rulesFingerprint'], evaluationSeed=seed,
                      full=full, deterministic=True, summary=summarize(episodes),
                      byDeck=group(lambda e: e['learnerDeck']),
                      byPool=group(lambda e: 'custom' if e['learnerDeck'] in curriculum.custom else 'preset'),
                      byMatchup=group(lambda e: e['learnerDeck']+'_vs_'+e['opponentDeck']),
                      stage7=summary(episodes), episodes=episodes)
        atomic_json(Path(output)/f'{steps:09d}-vs-{label}.json', report)
        scores[label] = {k: v['winRateAllAttempts'] for k, v in report['byPool'].items()}
        print(json.dumps(dict(evaluated=label, winRates=scores[label], steps=steps)), flush=True)
    return scores
