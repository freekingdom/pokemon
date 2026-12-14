"""Read-only A/B session for merging the zero-cost retreat confirmation."""
from collections import Counter

from .session import PolicySession


class RetreatAblationSession(PolicySession):
    """Explicit A/B wrapper for merging the zero-cost retreat confirmation."""

    def __init__(self, encoder, config, *, merge_zero_cost=False):
        super().__init__(encoder, config, merge_zero_cost=merge_zero_cost)


def summarize_retreats(episodes):
    totals = Counter()
    for episode in episodes:
        totals.update(episode.get("retreat", {}))
    keys = (
        "attempts", "completed", "cancelled", "paidCancelled",
        "zeroCostAttempts", "zeroCostCompleted", "zeroCostTargetCancelled",
        "zeroCostPaymentCancelled", "mergedPayments",
    )
    rates = {
        "cancellationRate": totals["cancelled"] / totals["attempts"] if totals["attempts"] else None,
        "zeroCostCancellationRate": (
            (totals["zeroCostTargetCancelled"] + totals["zeroCostPaymentCancelled"]) / totals["zeroCostAttempts"]
            if totals["zeroCostAttempts"] else None
        ),
    }
    return {**{key: totals[key] for key in keys}, **rates}
