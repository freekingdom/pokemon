"""Cross-architecture helpers for Stage 8 (2.22M+ models evaluating/training against 928k references).

Kept strictly outside encoding.py, stage7.py, and guarded_stage7.py hashed modules so
layoutFingerprint, stage7Fingerprint, guard_fingerprint, and architectureFingerprint
remain 100% byte-for-byte unchanged.
"""
import hashlib

from . import stage7
from .architectures import build_policy_network
from .checkpoint import load_checkpoint


def load_reference_compat(cfg, encoder, device, *, resume):
    """Load the frozen Stage7 U1300 reference using the reference checkpoint's OWN network config.

    Unlike stage7_eval.load_reference (which builds the reference using the learner's cfg),
    this allows expanded Stage 8 learners (e.g. hidden=384, attn_dim=192, attn_layers=3)
    to train and evaluate cleanly against the 928k U1300 reference with zero shape mismatch.
    """
    plan = cfg['stage7']
    path = stage7.ROOT / plan['reference']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if resume and digest != plan.get('referenceSHA256'):
        raise ValueError('Frozen Stage7 reference changed since training')
    data = load_checkpoint(path, encoder, evaluation_only=True)
    if data['encoder'] != encoder.metadata or data.get('migration', {}).get('sourceUpdates') != 1300:
        raise ValueError('Expected migrated U1300 reference weights')
    plan['referenceSHA256'] = digest
    ref_cfg = dict(data.get('config') or cfg)
    net = build_policy_network(encoder, ref_cfg).to(device)
    net.load_state_dict(data['model'], strict=True)
    return ('u1300', net.eval().requires_grad_(False))


def load_checkpoint_network(path, encoder, device, *, fallback_cfg=None):
    """Load any v5 checkpoint into a frozen eval network using its own stored architecture config."""
    data = load_checkpoint(path, encoder, evaluation_only=True)
    net_cfg = dict(data.get('config') or fallback_cfg or {})
    net = build_policy_network(encoder, net_cfg).to(device)
    net.load_state_dict(data['model'], strict=True)
    return net.eval().requires_grad_(False), data
