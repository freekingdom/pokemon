"""Paired resource-feature arms. Old V5 encoding and PPO remain intact."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from .behavior import Behavior, rate
from .encoding import Encoder
from .retreat_ablation import RetreatAblationSession
from .rollout import Collector


ARMS = ("control", "features")
RESOURCE_KINDS = ("draw", "search", "recover", "attach")
FACT_KINDS = (*RESOURCE_KINDS, "attack")


def ranged(effects, key, scale):
    return [effects[key]["min"] / scale, effects[key]["max"] / scale]


def optional(value, scale):
    return [float(value is not None), (value or 0) / scale]


def resource_vector(facts):
    before, after = facts["before"], facts["after"]
    return [
        *(float(facts["kind"] == kind) for kind in FACT_KINDS),
        before["handCards"] / 60, before["basicInHand"] / 10,
        *ranged(facts, "handCards", 60), *ranged(facts, "basicInHand", 10),
        *ranged(facts, "discardedBasic", 10),
        facts["drawn"] / 10, facts["recoverableBasic"] / 10,
        facts["attachedCards"] / 8, facts["targetCount"] / 9,
        before["hpLoss"]["max"] / 600, *ranged(after, "damage", 600), *ranged(after, "hpLoss", 600),
        after["hpGap"] / 600, float(after["moveKnown"]), float(after["attackReady"]),
        *optional(after["minAttackCostMissing"], 8),
        *optional(after["requiredDamageEnergy"], 10), *optional(after["damageEnergyGap"], 10),
        float(after["conditional"]),
    ]


RESOURCE_DIM = 32


class RootResourceEncoder:
    legacy = False

    def __init__(self, catalog, arm):
        if arm not in ARMS or "rootResourceFingerprint" not in catalog:
            raise ValueError("The root resource ablation requires its projection worker and a valid arm")
        self.base = Encoder(catalog)
        self.arm = arm
        self.catalog = catalog
        self.keys, self.static = self.base.keys, self.base.static
        self.board_dim, self.global_dim = self.base.board_dim, self.base.global_dim
        self.candidate_dim = self.base.candidate_dim + RESOURCE_DIM
        code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.metadata = self.base.metadata.copy()
        self.metadata.update(encoderVersion=6, candidateDim=self.candidate_dim,
                             rootResourceArm=arm, rootResourceCode=code,
                             rootResourceFingerprint=catalog["rootResourceFingerprint"])
        self.metadata.pop("layoutFingerprint")
        self.metadata["layoutFingerprint"] = hashlib.sha256(
            json.dumps(self.metadata, sort_keys=True).encode()
        ).hexdigest()

    def encode(self, packet, controller=None, history=None):
        encoded = self.base.encode(packet, controller, history)
        projection = np.zeros((len(encoded.mask), RESOURCE_DIM), dtype=np.float32)
        decision = packet.get("decision") or {}
        if self.arm == "features" and decision.get("kind") == "action" and controller is not None:
            for index, candidate in enumerate(decision["candidates"]):
                facts = candidate["features"].get("rootResourceFacts")
                if facts is not None:
                    projection[index] = resource_vector(facts)
        return replace(encoded, candidates=np.concatenate((encoded.candidates, projection), axis=1))


def legal_resource_options(candidates):
    return [
        facts for candidate in candidates
        if (facts := candidate["features"].get("rootResourceFacts")) and facts["kind"] in RESOURCE_KINDS
    ]


def improving_resource_options(candidates, index, options):
    """Other legal roots that could increase same-turn direct HP loss."""
    chosen = candidates[index]["features"].get("rootResourceFacts") or {}
    if chosen.get("kind") != "attack":
        return []
    ceiling = chosen["after"]["hpLoss"]["max"]
    return [facts for facts in options if facts["after"]["hpLoss"]["max"] > ceiling]


class RootResourceBehavior(Behavior):
    def __init__(self):
        super().__init__()
        self.resource_options = False
        self.legal_resource_options = False
        self.resource_attack_counts = Counter()

    def start(self, packet, index):
        super().start(packet, index)
        decision = packet["decision"]
        if decision["kind"] == "action" and decision["candidates"][index]["action"]["type"] == "attack":
            candidates = decision["candidates"]
            options = legal_resource_options(candidates)
            self.legal_resource_options = bool(options)
            self.resource_options = bool(improving_resource_options(candidates, index, options))

    def settle(self, packet):
        result = packet["info"].get("lastActionResult")
        if self.pending and result and result["id"] == self.pending[0]:
            has_option, self.resource_options = self.resource_options, False
            has_legal_option, self.legal_resource_options = self.legal_resource_options, False
            if self.payment is not None and result["status"] == "completed" and self.pending[1] == "attack":
                available, _ = self.payment
                empty = result["attack"]["hpLoss"] == 0
                self.resource_attack_counts.update(
                    resourceAttacksWithOption=int(has_option),
                    emptyAttacksWithOption=int(has_option and empty),
                    noEnergyAttacksWithOption=int(has_option and available == 0),
                    resourceAttacksWithLegalOption=int(has_legal_option),
                    emptyAttacksWithLegalOption=int(has_legal_option and empty),
                    emptyAttacks=int(empty),
                )
        super().settle(packet)


class RootResourceSession(RetreatAblationSession):
    def __init__(self, encoder, config, *, merge_zero_cost=None):
        merge = config.get("merge_zero_cost_retreat", False) if merge_zero_cost is None else merge_zero_cost
        super().__init__(encoder, config, merge_zero_cost=merge)
        self.behavior = RootResourceBehavior()

    def summary(self):
        return {**super().summary(), "rootResources": dict(self.behavior.resource_attack_counts)}

    def _trace(self, packet, controller, tokens, token, diagnostics, value):
        trace = super()._trace(packet, controller, tokens, token, diagnostics, value)
        if token.kind == "action":
            candidates = packet["decision"]["candidates"]
            selected = candidates[token.index]
            if facts := selected["features"].get("rootResourceFacts"):
                trace["rootResourceFacts"] = facts
                if facts["kind"] == "attack":
                    options = legal_resource_options(candidates)
                    trace["legalResourceOptions"] = len(options)
                    trace["improvingResourceOptions"] = len(improving_resource_options(candidates, token.index, options))
        return trace


class RootResourceCollector(Collector):
    def new_slot(self, env_id):
        slot = super().new_slot(env_id)
        slot["session"] = RootResourceSession(self.encoder, self.config)
        return slot


def summarize_root_resources(episodes):
    keys = ("resourceAttacksWithOption", "emptyAttacksWithOption", "noEnergyAttacksWithOption",
            "resourceAttacksWithLegalOption", "emptyAttacksWithLegalOption", "emptyAttacks")
    counts = {key: sum(row.get("rootResources", {}).get(key, 0) for row in episodes) for key in keys}
    return {**counts, "emptyAttackRateWithOption": rate(counts["emptyAttacksWithOption"], counts["resourceAttacksWithOption"]),
            "emptyAttackRateWithLegalOption": rate(counts["emptyAttacksWithLegalOption"], counts["resourceAttacksWithLegalOption"]),
            "resourceOptionShareOfEmptyAttacks": rate(counts["emptyAttacksWithOption"], counts["emptyAttacks"])}
