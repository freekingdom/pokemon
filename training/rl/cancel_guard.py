"""Prevent repeated cancelled transactions without changing the engine's menus."""
from collections import Counter
from itertools import groupby

from .history import PolicyHistory, action_identity, digest, position_identity
from .session import PolicySession


def apply_repeat_joint_cancel_credit(records):
    """Post-process cancel_only trajectories for repeat_joint credit assignment.

    Kept outside encoding.py's hashed module tuple so layoutFingerprint stays identical!
    - 1st cancellation (local == 0.0): remains cancel_only & penalty-free (preserves reasonable cancel).
    - Repeated cancellation (local < 0.0, streak >= 2): activates BOTH the initiating root step (pos 0)
      and the cancel step with the negative repeat-cancel advantage so the policy learns to stop
      repeatedly opening abandoned retreat/ability transactions at the root.
    """
    for _, group_iter in groupby(records, key=lambda r: r.credit_group):
        group = list(group_iter)
        if not group or group[-1].outcome != 'cancelled':
            continue
        cancel_rows = [r for r in group if r.token_kind == 'cancel']
        if not cancel_rows:
            continue
        adv = cancel_rows[-1].advantage
        if adv < 0.0:
            group[0].actor_active = True
            group[0].advantage = adv
    return records


class CancelHistory(PolicyHistory):
    """Only count *settled* rollbacks, identified by visible root and semantic action."""

    def __init__(self, config):
        super().__init__(config)
        self.cancelled_here = Counter()
        self.guard_counts = Counter()

    def align_scope(self, packet):
        super().align_scope(packet)
        if not self.cancel_streak:
            self.cancelled_here.clear()

    def result(self, packet):
        previous = self.cancellations
        super().result(packet)
        if not self.cancel_streak or (self.cancellations != previous and self.cancel_streak == 1):
            self.cancelled_here.clear()
        if self.cancellations != previous:
            self.cancelled_here[self.last_cancel] += 1

    def exclusions(self, packet, mask, *, fingerprint=None):
        # One retry is always free to choose. With the normal 8-visit limit,
        # leave three attempts before excluding a repeatedly abandoned action.
        streak = self.cancel_streak
        threshold = min(3, self.stop - 2)
        decision = packet['decision']
        if (streak < threshold or decision['kind'] != 'action'
                or packet['observation']['state']['phase'] != 'play'):
            return []
        if (fingerprint or digest(position_identity(packet))) != self.cancel_origin:
            return []
        # If alternating among several cards, also avoid previous cancellations
        # near the existing hard limit. Never force a concession or an empty menu.
        cutoff = 1 if streak >= self.stop - 3 else threshold
        blocked = []
        alternative = False
        for i, candidate in enumerate(decision['candidates']):
            if not mask[i] or candidate['action']['type'] == 'concede':
                continue
            if self.cancelled_here[digest(action_identity(packet, candidate))] >= cutoff:
                blocked.append(i)
            else:
                alternative = True
        return blocked if alternative else []


class CancelGuard:
    """Mixin for the acting side only. Preserve snapshots and PPO sampling masks."""

    def __init__(self, encoder, config, **kwargs):
        super().__init__(encoder, config, **kwargs)
        self.history = CancelHistory(config)

    def prepare(self, packet):
        encoded, feedback = super().prepare(packet)
        if encoded is not None:
            blocked = self.history.exclusions(packet, encoded.mask, fingerprint=feedback['fingerprint'])
            if blocked:
                encoded.mask[blocked] = False
                feedback['cancelGuard'] = blocked
        return encoded, feedback

    def begin_step(self, packet, index, diagnostics, value, capture_trace=True):
        step = super().begin_step(packet, index, diagnostics, value, capture_trace)
        blocked = self.history.facts.get('cancelGuard')
        if blocked:
            actions = packet['decision']['candidates']
            kinds = {actions[i]['action']['type'] for i in blocked}
            self.history.guard_counts['decisions'] += 1
            if 'retreat' in kinds:
                self.history.guard_counts['retreat'] += 1
            if capture_trace:
                step[3]['cancelGuardIds'] = [actions[i]['id'] for i in blocked]
                step[3]['policyCandidateCount'] = step[3]['legalCandidateCount'] - len(blocked)
        return step

    def summary(self):
        return {**super().summary(), 'cancelGuard': dict(self.history.guard_counts)}


class GuardedSession(CancelGuard, PolicySession):
    pass
