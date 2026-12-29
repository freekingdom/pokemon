"""Lossless Additive Card-Pool Migration for PTCG AI v2 (239 -> 350~450+ cards).

Remaps `trunk.card_embedding.weight` rows by exact `cardKey` and `trunk.card_rules_encoder.weight`
columns by exact semantic `static_column_keys()`, zero-initializing newly added card rows and
newly added attack/ability effect columns so identical old-catalog states preserve:
  - Policy action probabilities within `<= 1e-5` max absolute error
  - ValueNet main win value & all 10 auxiliary outputs within `<= 1e-5` max absolute error

Supports both `EntityAttentionPolicyV2` and `StandaloneValueNetV2`.
"""
from __future__ import annotations

import torch

from training.v2.architectures_v2 import (
    EntityAttentionPolicyV2,
    StandaloneValueNetV2,
)
from training.v2.encoding_v9 import EncoderV9


def _validate_additive_v9(old_enc: EncoderV9, new_enc: EncoderV9) -> None:
    removed = sorted(set(old_enc.keys) - set(new_enc.keys))
    if removed:
        raise ValueError(f'Non-additive card pool change: removed cards {removed[:8]}')
    if new_enc.max_attacks < old_enc.max_attacks:
        raise ValueError(f'max_attacks shrank ({old_enc.max_attacks} -> {new_enc.max_attacks})')
    if new_enc.board_dim != old_enc.board_dim or new_enc.global_dim != old_enc.global_dim or new_enc.candidate_dim != old_enc.candidate_dim:
        raise ValueError('Feature widths changed beyond additive card pool / static rule columns')


def migrate_v2_state_dict(
    old_state: dict[str, torch.Tensor],
    old_enc: EncoderV9,
    new_enc: EncoderV9,
    target_model: EntityAttentionPolicyV2 | StandaloneValueNetV2,
) -> dict[str, torch.Tensor]:
    """Remap a v2 policy or value state_dict losslessly from `old_enc` to `new_enc`."""
    _validate_additive_v9(old_enc, new_enc)
    new_sd = target_model.state_dict()

    old_cols = old_enc.static_column_keys()
    new_cols = new_enc.static_column_keys()
    new_col_idx = {k: i for i, k in enumerate(new_cols)}
    missing_cols = [c for c in old_cols if c not in new_col_idx]
    if missing_cols:
        raise ValueError(f'Non-additive static columns removed: {missing_cols[:8]}')

    for name, dst_t in new_sd.items():
        if name == 'trunk.card_rules':
            # Keep new encoder's static card_rules buffer as-is
            continue
        if name not in old_state:
            raise KeyError(f'Missing parameter in old v2 checkpoint: {name}')
        src_t = old_state[name]
        if name == 'trunk.card_embedding.weight':
            remapped = torch.zeros_like(dst_t)
            for old_i, ck in enumerate(old_enc.keys):
                new_i = new_enc.ids[ck]
                remapped[new_i] = src_t[old_i].to(dtype=dst_t.dtype, device=dst_t.device)
            remapped[0] = 0.0
            new_sd[name] = remapped
        elif name == 'trunk.card_rules_encoder.weight':
            remapped = torch.zeros_like(dst_t)
            for old_j, col_key in enumerate(old_cols):
                new_j = new_col_idx[col_key]
                remapped[:, new_j] = src_t[:, old_j].to(dtype=dst_t.dtype, device=dst_t.device)
            new_sd[name] = remapped
        else:
            if src_t.shape != dst_t.shape:
                raise ValueError(f'Shape mismatch on {name}: {tuple(src_t.shape)} vs {tuple(dst_t.shape)}')
            new_sd[name] = src_t.to(dtype=dst_t.dtype, device=dst_t.device).clone()

    target_model.load_state_dict(new_sd, strict=True)
    return new_sd
