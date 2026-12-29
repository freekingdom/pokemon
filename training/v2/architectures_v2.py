"""PTCG AI v2 Neural Architectures: 56-Entity Attention Policy v2 & 10-Aux Standalone ValueNet v2.

Supports BOTH finalized candidate tiers cleanly via config:
  - `tier_b_224` (Primary B-tier): 3L / attn_dim=224 / 8 heads / ffn=448 / hidden=352 / emb=64
      -> Policy ~2.99M trainable params, ValueNet ~2.24M trainable params (total ~5.23M)
  - `tier_a_192` (Fallback):       3L / attn_dim=192 / 6 heads / ffn=384 / hidden=320 / emb=64
      -> Policy ~2.28M trainable params, ValueNet ~1.70M trainable params (total ~3.98M)

56-entity sequence (all zero-cheat, zero card-name hardcoding):
  1 global + 18 board + 10 bags (bags[3] enhanced in-place with 6-dim deck struct)
  + 12 hand entities + 1 pending + 12 recent history
  + 1 opp_revealed_archetype (1b) + 1 dual-channel own_prize_check [M, C] (2a) = 56.

Strict fail-loud checkpoint loading: refuses silent fallback to legacy Critic on mismatch.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
import uuid
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from training.rl.facts import MODE_VOCABULARY, PENDING_DIM
from training.rl.history import HISTORY_DIM, HISTORY_LENGTH
from training.v2.encoding_v9 import (
    ENCODER_V9_VERSION,
    EncoderV9,
    HAND_ENTITY_SLOTS,
    HAND_FEATURE_DIM,
    NUM_BAGS_V9,
    OWN_DECK_STRUCT_DIM,
)

ARCHITECTURE_V2_NAME = 'entity_attention_v2'
VALUE_NET_V2_KIND = 'v2_standalone_value_net'
CHECKPOINT_V2_FORMAT_VERSION = 6

# Exact 10-dim Prize-Map & strategic auxiliary heads (Innovation 2b)
AUX_V2_TARGET_NAMES = (
    'own_prizes_t1',          # 0: own prizes taken in next own turn (1st), /6 (soft BCE)
    'own_prizes_t2',          # 1: own prizes taken in 2nd own turn, /6 (soft BCE)
    'own_prizes_t3',          # 2: own prizes taken in 3rd own turn, /6 (soft BCE)
    'opp_prizes_t1',          # 3: opp prizes taken in next opp turn (1st), /6 (soft BCE)
    'opp_prizes_t2',          # 4: opp prizes taken in 2nd opp turn, /6 (soft BCE)
    'opp_prizes_t3',          # 5: opp prizes taken in 3rd opp turn, /6 (soft BCE)
    'next_2_own_attacks',     # 6: effective own attacks in next 2 own turns, /2 (soft BCE)
    'next_opp_active_ko',     # 7: opp KOs our active on their next turn, {0,1} (BCE)
    'final_prize_margin',     # 8: final (opp_prizes - own_prizes)/6 in [-1,1] (tanh + SmoothL1)
    'remaining_turns_norm',   # 9: remaining turns / 20 in [0,1] (soft BCE)
)
AUX_V2_TARGET_DIM = len(AUX_V2_TARGET_NAMES)
AUX_V2_IDX = {name: i for i, name in enumerate(AUX_V2_TARGET_NAMES)}

V2_TIER_PRESETS = {
    'tier_b_224': {
        'embedding': 64,
        'attn_dim': 224,
        'attn_heads': 8,
        'attn_layers': 3,
        'ffn_dim': 448,
        'hidden': 352,
    },
    'tier_a_192': {
        'embedding': 64,
        'attn_dim': 192,
        'attn_heads': 6,
        'attn_layers': 3,
        'ffn_dim': 384,
        'hidden': 320,
    },
}

# Zone bag layout in encoding_v9.py (10 bags):
# 0: own hand, 1: own discard, 2: opp discard, 3: own deckList (enhanced in-place!),
# 4: own field, 5: known deck top, 6: selected cards, 7: choice view,
# 8: own_gained_this_turn, 9: opp_known_hand
_BAG_SIDES_V9 = (0, 0, 1, 0, 0, 0, 2, 2, 0, 1)
_BAG_ZONES_V9 = (2, 3, 3, 4, 5, 6, 7, 8, 9, 10)
# Zone IDs: 0=active, 1=bench, 2..10=bags, 11=global, 12=pending, 13=recent, 14=hand_slot, 15=opp_arch, 16=prize_check
_NUM_SIDES_V9 = 3
_NUM_ZONES_V9 = 17
# Entity types: 0=global, 1=board, 2=bag, 3=pending, 4=recent, 5=hand_slot, 6=opp_arch, 7=prize_check
_NUM_ENTITY_TYPES_V9 = 8


def architecture_v2_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(f'{ARCHITECTURE_V2_NAME}:v2:'.encode('utf8'))
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f'attn_dim ({d_model}) must be divisible by attn_heads ({n_heads})')
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query, key_value, key_valid_mask):
        bsz, q_len, _ = query.shape
        k_len = key_value.shape[1]
        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~key_valid_mask[:, None, None, :], -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out)


class _SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x, valid_mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, valid_mask)
        x = x + self.ffn(self.ln2(x))
        return x * valid_mask.unsqueeze(-1)


class _CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = _MultiHeadAttention(d_model, n_heads)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, queries, entities, entity_valid_mask):
        q = queries + self.attn(self.ln_q(queries), self.ln_kv(entities), entity_valid_mask)
        return q + self.ffn(self.ln_ffn(q))


class StateEncoderV2(nn.Module):
    """56-entity Transformer state encoder (independent instances for Policy and ValueNet)."""

    def __init__(
        self,
        encoder: EncoderV9,
        *,
        hidden: int = 352,
        embedding: int = 64,
        attn_dim: int = 224,
        attn_heads: int = 8,
        attn_layers: int = 3,
        ffn_dim: int | None = None,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.embedding = int(embedding)
        self.attn_dim = int(attn_dim)
        self.attn_heads = int(attn_heads)
        self.attn_layers = int(attn_layers)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else int(attn_dim * 2)

        # Shared card table with additive migration contract (padding_idx=0)
        self.register_buffer('card_rules', torch.from_numpy(encoder.static.copy()))
        self.card_embedding = nn.Embedding(len(encoder.keys), self.embedding, padding_idx=0)
        self.card_rules_encoder = nn.Linear(encoder.static.shape[1], self.embedding, bias=False)
        self.context_embedding = nn.Embedding(257, 16)

        # Explicit identity embeddings
        self.side_embedding = nn.Embedding(_NUM_SIDES_V9, self.attn_dim)
        self.zone_embedding = nn.Embedding(_NUM_ZONES_V9, self.attn_dim)
        self.type_embedding = nn.Embedding(_NUM_ENTITY_TYPES_V9, self.attn_dim)
        self.recency_embedding = nn.Embedding(HISTORY_LENGTH, self.attn_dim)

        board_sides = [0] * 9 + [1] * 9
        board_zones = [0] + [1] * 8 + [0] + [1] * 8
        self.register_buffer('_board_sides', torch.tensor(board_sides, dtype=torch.long), persistent=False)
        self.register_buffer('_board_zones', torch.tensor(board_zones, dtype=torch.long), persistent=False)
        self.register_buffer('_bag_sides', torch.tensor(_BAG_SIDES_V9, dtype=torch.long), persistent=False)
        self.register_buffer('_bag_zones', torch.tensor(_BAG_ZONES_V9, dtype=torch.long), persistent=False)
        self.register_buffer('_recent_idx', torch.arange(HISTORY_LENGTH, dtype=torch.long), persistent=False)

        # Per-entity projections into attn_dim
        self.global_proj = nn.Sequential(
            nn.Linear(encoder.global_dim + 16, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.board_proj = nn.Sequential(
            nn.Linear(3 * self.embedding + encoder.board_dim, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.bag_proj = nn.Sequential(
            nn.Linear(self.embedding + 2, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        # Innovation 1a: in-place structured deck stats added directly to bags[3] (no duplicate entity!)
        self.deck_struct_proj = nn.Sequential(
            nn.Linear(OWN_DECK_STRUCT_DIM, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.hand_proj = nn.Sequential(
            nn.Linear(self.embedding + HAND_FEATURE_DIM, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.pending_proj = nn.Sequential(
            nn.Linear(3 * self.embedding + PENDING_DIM, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.recent_proj = nn.Sequential(
            nn.Linear(2 * self.embedding + HISTORY_DIM, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        # Innovation 1b: persistent legally revealed opponent archetype entity
        self.opp_arch_proj = nn.Sequential(
            nn.Linear(self.embedding + 1, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        # Innovation 2a: dual-channel legal Prize-Check entity [M_agg, C_agg, M_ratio, C_ratio]
        self.prize_check_proj = nn.Sequential(
            nn.Linear(2 * self.embedding + 2, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )

        # Self-attention backbone
        self.entity_blocks = nn.ModuleList([
            _SelfAttentionBlock(self.attn_dim, self.attn_heads, self.ffn_dim)
            for _ in range(self.attn_layers)
        ])
        self.entity_norm = nn.LayerNorm(self.attn_dim)

        # Learned-query attention pooling -> state_head
        self.pool_query = nn.Parameter(torch.zeros(1, 1, self.attn_dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.pool_attn = _MultiHeadAttention(self.attn_dim, self.attn_heads)
        self.state_head = nn.Sequential(
            nn.Linear(self.attn_dim * 2, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )

    def card_table(self) -> torch.Tensor:
        table = self.card_embedding.weight + self.card_rules_encoder(self.card_rules)
        table = table.clone()
        table[0] = 0.0
        return table

    def encode_entities(self, batch: dict[str, torch.Tensor]):
        table = self.card_table()
        bsz = batch['global_features'].shape[0]
        device = table.device

        # 1) Global (1 token, always valid)
        g_in = torch.cat([batch['global_features'], self.context_embedding(batch['context'])], dim=-1)
        g_tok = (
            self.global_proj(g_in).unsqueeze(1)
            + self.side_embedding.weight[2].view(1, 1, -1)
            + self.zone_embedding.weight[11].view(1, 1, -1)
            + self.type_embedding.weight[0].view(1, 1, -1)
        )
        g_valid = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        # 2) Board (18 tokens)
        b_in = torch.cat([
            table[batch['board_cards']],
            table[batch['board_tools']],
            torch.matmul(batch['board_energy'], table),
            batch['board'],
        ], dim=-1)
        b_tok = (
            self.board_proj(b_in)
            + self.side_embedding(self._board_sides).unsqueeze(0)
            + self.zone_embedding(self._board_zones).unsqueeze(0)
            + self.type_embedding.weight[1].view(1, 1, -1)
        )
        b_valid = (batch['board'][:, :, 0] > 0.5) | batch['board_cards'].ne(0)

        # 3) Bags (10 tokens; bags[3] enhanced in-place with own_deck_struct!)
        bag_w = batch['bags']
        bag_sum = bag_w.sum(dim=-1, keepdim=True)
        bag_dist = bag_w.gt(0).to(bag_w.dtype).sum(dim=-1, keepdim=True) / 60.0
        bag_in = torch.cat([torch.matmul(bag_w, table), bag_sum, bag_dist], dim=-1)
        bag_tok = (
            self.bag_proj(bag_in)
            + self.side_embedding(self._bag_sides).unsqueeze(0)
            + self.zone_embedding(self._bag_zones).unsqueeze(0)
            + self.type_embedding.weight[2].view(1, 1, -1)
        )
        # In-place structured deck stats added strictly to bags[3]
        deck_delta = self.deck_struct_proj(batch['own_deck_struct'])
        bag_tok = bag_tok.clone()
        bag_tok[:, 3, :] = bag_tok[:, 3, :] + deck_delta
        bag_valid = bag_sum.squeeze(-1) > 1e-6

        # 4) Individual own hand entities (12 tokens)
        h_in = torch.cat([table[batch['hand_cards']], batch['hand_features']], dim=-1)
        h_tok = (
            self.hand_proj(h_in)
            + self.side_embedding.weight[0].view(1, 1, -1)
            + self.zone_embedding.weight[14].view(1, 1, -1)
            + self.type_embedding.weight[5].view(1, 1, -1)
        )
        h_valid = batch['hand_cards'].ne(0)

        # 5) Pending transaction (1 token)
        p_cards = batch['pending_cards']
        p_in = torch.cat([
            table[p_cards[:, 0]], table[p_cards[:, 1]], table[p_cards[:, 2]],
            batch['pending_features'],
        ], dim=-1)
        p_tok = (
            self.pending_proj(p_in).unsqueeze(1)
            + self.side_embedding.weight[2].view(1, 1, -1)
            + self.zone_embedding.weight[12].view(1, 1, -1)
            + self.type_embedding.weight[3].view(1, 1, -1)
        )
        p_valid = (batch['pending_features'].abs().sum(dim=-1, keepdim=True) > 1e-6) | p_cards.ne(0).any(dim=-1, keepdim=True)

        # 6) Recent history (12 tokens)
        r_cards = batch['recent_cards']
        r_in = torch.cat([table[r_cards[:, :, 0]], table[r_cards[:, :, 1]], batch['recent_features']], dim=-1)
        r_tok = (
            self.recent_proj(r_in)
            + self.side_embedding.weight[0].view(1, 1, -1)
            + self.zone_embedding.weight[13].view(1, 1, -1)
            + self.type_embedding.weight[4].view(1, 1, -1)
            + self.recency_embedding(self._recent_idx).unsqueeze(0)
        )
        r_valid = batch['recent_features'][:, :, 0] > 0.5

        # 7) Innovation 1b: Opponent revealed archetype entity (1 token)
        opp_arch = batch['opp_revealed_archetype']  # [B, V] binary
        opp_arch_cnt = opp_arch.sum(dim=-1, keepdim=True)  # [B, 1]
        opp_arch_agg = torch.matmul(opp_arch, table) / opp_arch_cnt.clamp(min=1.0)
        oa_in = torch.cat([opp_arch_agg, opp_arch_cnt / 60.0], dim=-1)
        oa_tok = (
            self.opp_arch_proj(oa_in).unsqueeze(1)
            + self.side_embedding.weight[1].view(1, 1, -1)
            + self.zone_embedding.weight[15].view(1, 1, -1)
            + self.type_embedding.weight[6].view(1, 1, -1)
        )
        oa_valid = opp_arch_cnt > 0.5

        # 8) Innovation 2a: Dual-channel legal Prize-Check entity [M, C] (1 token)
        #    CRITICAL: active whenever ANY M[k] == 1, even if all confirmed C[k] == 0!
        pm = batch['own_prize_known_mask']    # [B, V] {0, 1}
        pc = batch['own_prize_exact_counts']  # [B, V] count / 6.0
        pm_cnt = pm.sum(dim=-1, keepdim=True)
        pc_sum = pc.sum(dim=-1, keepdim=True)
        pm_agg = torch.matmul(pm, table) / pm_cnt.clamp(min=1.0)
        pc_agg = torch.matmul(pc, table)
        pz_in = torch.cat([pm_agg, pc_agg, pm_cnt / 60.0, pc_sum], dim=-1)
        pz_tok = (
            self.prize_check_proj(pz_in).unsqueeze(1)
            + self.side_embedding.weight[0].view(1, 1, -1)
            + self.zone_embedding.weight[16].view(1, 1, -1)
            + self.type_embedding.weight[7].view(1, 1, -1)
        )
        pz_valid = pm_cnt > 0.5

        # Assemble exact 56 entities: 1 + 18 + 10 + 12 + 1 + 12 + 1 + 1 = 56
        entities = torch.cat([g_tok, b_tok, bag_tok, h_tok, p_tok, r_tok, oa_tok, pz_tok], dim=1)
        valid_mask = torch.cat([g_valid, b_valid, bag_valid, h_valid, p_valid, r_valid, oa_valid, pz_valid], dim=1)

        entities = entities * valid_mask.unsqueeze(-1)
        for blk in self.entity_blocks:
            entities = blk(entities, valid_mask)
        entities = self.entity_norm(entities) * valid_mask.unsqueeze(-1)

        pool_q = self.pool_query.expand(bsz, -1, -1)
        pooled = self.pool_attn(pool_q, entities, valid_mask).squeeze(1)
        state = self.state_head(torch.cat([entities[:, 0, :], pooled], dim=-1))
        return state, entities, valid_mask, table


class EntityAttentionPolicyV2(nn.Module):
    """v2 56-Entity Attention Policy Network (B-tier 224 = ~2.99M / 192 fallback = ~2.28M)."""

    def __init__(
        self,
        encoder: EncoderV9,
        *,
        hidden: int = 352,
        embedding: int = 64,
        attn_dim: int = 224,
        attn_heads: int = 8,
        attn_layers: int = 3,
        ffn_dim: int | None = None,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.embedding = int(embedding)
        self.attn_dim = int(attn_dim)
        self.attn_heads = int(attn_heads)
        self.attn_layers = int(attn_layers)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else int(attn_dim * 2)

        self.trunk = StateEncoderV2(
            encoder,
            hidden=self.hidden,
            embedding=self.embedding,
            attn_dim=self.attn_dim,
            attn_heads=self.attn_heads,
            attn_layers=self.attn_layers,
            ffn_dim=self.ffn_dim,
        )
        self.mode_embedding = nn.Embedding(MODE_VOCABULARY, 16, padding_idx=0)
        cand_in_dim = 3 * self.embedding + encoder.candidate_dim + 16
        self.cand_proj = nn.Sequential(
            nn.Linear(cand_in_dim, self.attn_dim),
            nn.LayerNorm(self.attn_dim),
            nn.GELU(),
            nn.Linear(self.attn_dim, self.attn_dim),
        )
        self.cand_cross = _CrossAttentionBlock(self.attn_dim, self.attn_heads, self.ffn_dim)
        self.actor = nn.Sequential(
            nn.Linear(self.hidden + self.attn_dim, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 1),
        )
        self.critic = nn.Linear(self.hidden, 1)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    @property
    def card_rules(self):
        return self.trunk.card_rules

    @property
    def card_embedding(self):
        return self.trunk.card_embedding

    @property
    def card_rules_encoder(self):
        return self.trunk.card_rules_encoder

    def forward(self, batch: dict[str, torch.Tensor]):
        state, entities, valid_mask, table = self.trunk.encode_entities(batch)
        cc = batch['candidate_cards']
        cand_in = torch.cat([
            table[cc[:, :, 0]],
            table[cc[:, :, 1]],
            table[cc[:, :, 2]],
            batch['candidates'],
            self.mode_embedding(batch['candidate_modes']),
        ], dim=-1)
        cand_q = self.cand_proj(cand_in)
        cand_ctx = self.cand_cross(cand_q, entities, valid_mask)
        state_exp = state.unsqueeze(1).expand(-1, cand_ctx.shape[1], -1)
        logits = self.actor(torch.cat([state_exp, cand_ctx], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~batch['mask'], -1e9)
        value = torch.tanh(self.critic(state)).squeeze(-1)
        return Categorical(logits=logits), value


def compute_anti_saturation_progress(aux_preds: torch.Tensor) -> torch.Tensor:
    """Directional 2-turn prize progress score in [-1, 1] from 10-dim aux predictions:
    `progress = (pred_own_t1 + pred_own_t2 - pred_opp_t1 - pred_opp_t2)` (already `/6` scaled!)."""
    own2 = aux_preds[:, AUX_V2_IDX['own_prizes_t1']] + aux_preds[:, AUX_V2_IDX['own_prizes_t2']]
    opp2 = aux_preds[:, AUX_V2_IDX['opp_prizes_t1']] + aux_preds[:, AUX_V2_IDX['opp_prizes_t2']]
    return (own2 - opp2).clamp(-1.0, 1.0)


def fuse_anti_saturation_value(
    win_v: torch.Tensor,
    aux_preds: torch.Tensor | None,
    *,
    beta_normal: float = 0.03,
    beta_behind: float = 0.18,
    behind_start: float = -0.85,
    behind_full: float = -0.98,
) -> torch.Tensor:
    """Smooth anti-saturation leaf score strictly for Tier-3 search evaluation (NEVER overrides terminal!)."""
    if aux_preds is None or (beta_normal == 0.0 and beta_behind == 0.0):
        return win_v
    prog = compute_anti_saturation_progress(aux_preds)
    # Ramp smoothly from beta_normal at win_v >= behind_start to beta_behind at win_v <= behind_full
    span = max(1e-4, abs(behind_start - behind_full))
    t = ((behind_start - win_v) / span).clamp(0.0, 1.0)
    beta = float(beta_normal) + t * (float(beta_behind) - float(beta_normal))
    return (win_v + beta * prog).clamp(-0.9999, 0.9999)


class StandaloneValueNetV2(nn.Module):
    """Independent 56-Entity Value Network v2 with calibrated win head + 10-dim Prize-Map aux head."""

    def __init__(
        self,
        encoder: EncoderV9,
        *,
        hidden: int = 352,
        embedding: int = 64,
        attn_dim: int = 224,
        attn_heads: int = 8,
        attn_layers: int = 3,
        ffn_dim: int | None = None,
        dropout: float = 0.15,
        aux_dim: int = AUX_V2_TARGET_DIM,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.embedding = int(embedding)
        self.attn_dim = int(attn_dim)
        self.attn_heads = int(attn_heads)
        self.attn_layers = int(attn_layers)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else int(attn_dim * 2)
        self.dropout = float(dropout)
        self.aux_dim = int(aux_dim)
        mid = max(64, self.hidden // 2)

        self.trunk = StateEncoderV2(
            encoder,
            hidden=self.hidden,
            embedding=self.embedding,
            attn_dim=self.attn_dim,
            attn_heads=self.attn_heads,
            attn_layers=self.attn_layers,
            ffn_dim=self.ffn_dim,
        )
        self.win_head = nn.Sequential(
            nn.Linear(self.hidden, mid),
            nn.LayerNorm(mid),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(mid, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(self.hidden, mid),
            nn.LayerNorm(mid),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(mid, self.aux_dim),
        ) if self.aux_dim > 0 else None

    @property
    def card_rules(self):
        return self.trunk.card_rules

    @property
    def card_embedding(self):
        return self.trunk.card_embedding

    @property
    def card_rules_encoder(self):
        return self.trunk.card_rules_encoder

    def forward_heads(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        state, _, _, _ = self.trunk.encode_entities(batch)
        win_logit = self.win_head(state).squeeze(-1)
        aux_raw = self.aux_head(state) if self.aux_head is not None else None
        return win_logit, aux_raw

    def decode_aux(self, aux_raw: torch.Tensor | None) -> torch.Tensor | None:
        if aux_raw is None:
            return None
        # Channels 0..7 & 9 are [0, 1] via sigmoid; channel 8 (`final_prize_margin`) is [-1, 1] via tanh
        out = torch.sigmoid(aux_raw)
        if aux_raw.shape[-1] > AUX_V2_IDX['final_prize_margin']:
            out = out.clone()
            idx_m = AUX_V2_IDX['final_prize_margin']
            out[:, idx_m] = torch.tanh(aux_raw[:, idx_m])
        return out

    @torch.no_grad()
    def predict_value(
        self,
        batch: dict[str, torch.Tensor],
        *,
        beta_normal: float = 0.0,
        beta_behind: float = 0.0,
    ) -> torch.Tensor:
        """Predict calibrated value in [-1, 1], with optional anti-saturation progress fusion."""
        win_logit, aux_raw = self.forward_heads(batch)
        win_v = 2.0 * torch.sigmoid(win_logit) - 1.0
        if beta_normal == 0.0 and beta_behind == 0.0:
            return win_v
        aux_preds = self.decode_aux(aux_raw)
        return fuse_anti_saturation_value(win_v, aux_preds, beta_normal=beta_normal, beta_behind=beta_behind)


def compute_value_v2_loss(
    win_logit: torch.Tensor,
    aux_raw: torch.Tensor | None,
    win_targets: torch.Tensor,
    *,
    aux_targets: torch.Tensor | None = None,
    aux_masks: torch.Tensor | None = None,
    label_smoothing: float = 0.03,
    aux_coef: float = 0.35,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calibrated BCE (with label smoothing) + per-item masked 10-dim Prize-Map aux loss."""
    smooth_y = win_targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    win_loss_vec = F.binary_cross_entropy_with_logits(win_logit, smooth_y, reduction='none')
    if sample_weights is not None:
        win_loss = (win_loss_vec * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)
    else:
        win_loss = win_loss_vec.mean()

    aux_loss = win_loss.new_tensor(0.0)
    if aux_raw is not None and aux_targets is not None and aux_coef > 0.0:
        if aux_masks is None:
            aux_masks = torch.ones_like(aux_targets, dtype=aux_raw.dtype)
        idx_m = AUX_V2_IDX['final_prize_margin']
        per_elem = F.binary_cross_entropy_with_logits(aux_raw, aux_targets.clamp(0.0, 1.0), reduction='none')
        if aux_raw.shape[-1] > idx_m:
            margin_loss = F.smooth_l1_loss(torch.tanh(aux_raw[:, idx_m]), aux_targets[:, idx_m], reduction='none')
            per_elem = per_elem.clone()
            per_elem[:, idx_m] = margin_loss
        if sample_weights is not None:
            w = aux_masks * sample_weights.unsqueeze(-1)
        else:
            w = aux_masks
        denom = w.sum().clamp(min=1e-6)
        aux_loss = (per_elem * w).sum() / denom

    total = win_loss + float(aux_coef) * aux_loss
    return total, {'total': float(total.item()), 'win_loss': float(win_loss.item()), 'aux_loss': float(aux_loss.item())}


def build_v2_policy(encoder: EncoderV9, tier: str = 'tier_b_224', **overrides) -> EntityAttentionPolicyV2:
    if tier not in V2_TIER_PRESETS:
        raise ValueError(f'Unknown v2 tier {tier!r}; expected one of {tuple(V2_TIER_PRESETS)}')
    kw = {**V2_TIER_PRESETS[tier], **overrides}
    return EntityAttentionPolicyV2(encoder, **kw)


def build_v2_value_net(encoder: EncoderV9, tier: str = 'tier_b_224', **overrides) -> StandaloneValueNetV2:
    if tier not in V2_TIER_PRESETS:
        raise ValueError(f'Unknown v2 tier {tier!r}; expected one of {tuple(V2_TIER_PRESETS)}')
    kw = {**V2_TIER_PRESETS[tier], **overrides}
    return StandaloneValueNetV2(encoder, **kw)


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _atomic_save(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}')
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_v2_policy_checkpoint(path: Path, model: EntityAttentionPolicyV2, encoder: EncoderV9, *, tier: str, meta: dict | None = None) -> None:
    payload = {
        'formatVersion': CHECKPOINT_V2_FORMAT_VERSION,
        'kind': ARCHITECTURE_V2_NAME,
        'tier': tier,
        'archConfig': {
            'hidden': model.hidden,
            'embedding': model.embedding,
            'attn_dim': model.attn_dim,
            'attn_heads': model.attn_heads,
            'attn_layers': model.attn_layers,
            'ffn_dim': model.ffn_dim,
        },
        'architectureFingerprint': architecture_v2_fingerprint(),
        'encoder': encoder.metadata,
        'trainableParams': count_trainable_params(model),
        'model': model.state_dict(),
        'meta': meta or {},
    }
    _atomic_save(Path(path), payload)


def save_v2_value_checkpoint(path: Path, model: StandaloneValueNetV2, encoder: EncoderV9, *, tier: str, meta: dict | None = None) -> None:
    payload = {
        'formatVersion': CHECKPOINT_V2_FORMAT_VERSION,
        'kind': VALUE_NET_V2_KIND,
        'tier': tier,
        'archConfig': {
            'hidden': model.hidden,
            'embedding': model.embedding,
            'attn_dim': model.attn_dim,
            'attn_heads': model.attn_heads,
            'attn_layers': model.attn_layers,
            'ffn_dim': model.ffn_dim,
            'dropout': model.dropout,
            'aux_dim': model.aux_dim,
        },
        'auxTargetNames': list(AUX_V2_TARGET_NAMES[:model.aux_dim]),
        'architectureFingerprint': architecture_v2_fingerprint(),
        'encoder': encoder.metadata,
        'trainableParams': count_trainable_params(model),
        'model': model.state_dict(),
        'meta': meta or {},
    }
    _atomic_save(Path(path), payload)


class V2CheckpointLoadError(RuntimeError):
    """Explicit fail-loud error when loading a v2 policy or value checkpoint fails."""


def load_v2_policy_checkpoint(path: Path, encoder: EncoderV9, device: str = 'cpu') -> tuple[EntityAttentionPolicyV2, dict]:
    p = Path(path)
    if not p.exists():
        raise V2CheckpointLoadError(f'Missing v2 policy checkpoint: {p}')
    try:
        ckpt = torch.load(p, map_location=device, weights_only=False)
    except Exception as exc:
        raise V2CheckpointLoadError(f'Corrupted v2 policy checkpoint {p}: {exc}') from exc
    if ckpt.get('kind') != ARCHITECTURE_V2_NAME or ckpt.get('formatVersion') != CHECKPOINT_V2_FORMAT_VERSION:
        raise V2CheckpointLoadError(f'Incompatible v2 policy checkpoint format: kind={ckpt.get("kind")}, ver={ckpt.get("formatVersion")}')
    enc_meta = ckpt.get('encoder') or {}
    if enc_meta.get('encoderVersion') != ENCODER_V9_VERSION:
        raise V2CheckpointLoadError(f'Expected Encoder v9, got v{enc_meta.get("encoderVersion")}')
    if enc_meta.get('layoutFingerprint') != encoder.metadata['layoutFingerprint']:
        raise V2CheckpointLoadError('Encoder v9 layoutFingerprint mismatch (run migrate_v2.py if card pool expanded)')
    model = EntityAttentionPolicyV2(encoder, **ckpt['archConfig']).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    return model, ckpt


def load_v2_value_checkpoint(path: Path, encoder: EncoderV9, device: str = 'cpu') -> tuple[StandaloneValueNetV2, dict]:
    """Fail-loud loader: NEVER silently falls back to policy critic on missing/corrupted/mismatched file!"""
    p = Path(path)
    if not p.exists():
        raise V2CheckpointLoadError(f'Missing v2 value checkpoint (silent critic fallback forbidden): {p}')
    try:
        ckpt = torch.load(p, map_location=device, weights_only=False)
    except Exception as exc:
        raise V2CheckpointLoadError(f'Corrupted v2 value checkpoint {p}: {exc}') from exc
    if ckpt.get('kind') != VALUE_NET_V2_KIND or ckpt.get('formatVersion') != CHECKPOINT_V2_FORMAT_VERSION:
        raise V2CheckpointLoadError(f'Incompatible v2 value checkpoint format: kind={ckpt.get("kind")}, ver={ckpt.get("formatVersion")}')
    enc_meta = ckpt.get('encoder') or {}
    if enc_meta.get('encoderVersion') != ENCODER_V9_VERSION:
        raise V2CheckpointLoadError(f'Expected Encoder v9 for value net, got v{enc_meta.get("encoderVersion")}')
    if enc_meta.get('layoutFingerprint') != encoder.metadata['layoutFingerprint']:
        raise V2CheckpointLoadError('ValueNet v2 layoutFingerprint mismatch (run migrate_v2.py if card pool expanded)')
    model = StandaloneValueNetV2(encoder, **ckpt['archConfig']).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    return model, ckpt
