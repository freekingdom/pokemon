"""Optional model architectures sharing the exact Encoded layout of PolicyNetwork.

Kept in a separate module so training/rl/network.py (hashed into layoutFingerprint)
remains byte-for-byte unchanged and all frozen datasets and MLP checkpoints stay
100% compatible.
"""
import hashlib
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .facts import MODE_VOCABULARY, PENDING_DIM
from .history import HISTORY_DIM, HISTORY_LENGTH
from .network import PolicyNetwork, collate

ARCHITECTURES = ('mlp', 'entity_attention')
ARCHITECTURE_VERSION = 1


def architecture_fingerprint(arch='mlp'):
    """Independent code fingerprint for non-MLP architectures without altering layoutFingerprint."""
    if arch is None or arch == 'mlp':
        return None
    if arch not in ARCHITECTURES:
        raise ValueError(f'Unsupported architecture: {arch!r}; expected one of {ARCHITECTURES}')
    digest = hashlib.sha256()
    digest.update(f'{arch}:v{ARCHITECTURE_VERSION}:'.encode('utf8'))
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()

# Zone bag layout in encoding.py:
# 0: own hand, 1: own discard, 2: opp discard, 3: own deck,
# 4: own field, 5: known deck top, 6: selected cards, 7: choice view
_BAG_SIDES = (0, 0, 1, 0, 0, 0, 2, 2)  # 0=own, 1=opp, 2=context
_BAG_ZONES = (2, 3, 3, 4, 5, 6, 7, 8)  # 0=active, 1=bench, 2..8=bags, 9=global, 10=pending, 11=recent
_NUM_SIDES = 3
_NUM_ZONES = 12
_NUM_ENTITY_TYPES = 5  # 0=global, 1=board, 2=bag, 3=pending, 4=recent


class _MultiHeadAttention(nn.Module):
    """Explicit masked multi-head attention with deterministic CPU/MPS behavior."""

    def __init__(self, d_model, n_heads):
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
        # query: (B, Q, D), key_value: (B, K, D), key_valid_mask: (B, K) bool (True=valid)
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
    def __init__(self, d_model, n_heads, ffn_dim):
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
    def __init__(self, d_model, n_heads, ffn_dim):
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


class EntityAttentionPolicyNetwork(nn.Module):
    """Lightweight Entity/Set Attention policy over board, bags, recent, pending and candidates."""

    def __init__(self, encoder, hidden=256, embedding=32, attn_dim=128, attn_heads=4, attn_layers=2):
        super().__init__()
        if attn_dim % attn_heads != 0:
            raise ValueError(f'attn_dim ({attn_dim}) must be divisible by attn_heads ({attn_heads})')
        self.hidden = hidden
        self.embedding = embedding
        self.attn_dim = attn_dim
        self.attn_heads = attn_heads
        self.attn_layers = attn_layers

        # Shared card table (identical contract to PolicyNetwork so zero-init works unchanged)
        self.register_buffer('card_rules', torch.from_numpy(encoder.static.copy()))
        self.card_embedding = nn.Embedding(len(encoder.keys), embedding, padding_idx=0)
        self.card_rules_encoder = nn.Linear(encoder.static.shape[1], embedding, bias=False)
        self.context_embedding = nn.Embedding(257, 16)
        self.mode_embedding = nn.Embedding(MODE_VOCABULARY, 16, padding_idx=0)

        # Explicit entity identity embeddings (own/opp/context, zone role, entity type, recency)
        self.side_embedding = nn.Embedding(_NUM_SIDES, attn_dim)
        self.zone_embedding = nn.Embedding(_NUM_ZONES, attn_dim)
        self.type_embedding = nn.Embedding(_NUM_ENTITY_TYPES, attn_dim)
        self.recency_embedding = nn.Embedding(HISTORY_LENGTH, attn_dim)

        # Static slot metadata buffers (non-trainable structural indices)
        board_sides = [0] * 9 + [1] * 9
        board_zones = [0] + [1] * 8 + [0] + [1] * 8
        self.register_buffer('_board_sides', torch.tensor(board_sides, dtype=torch.long), persistent=False)
        self.register_buffer('_board_zones', torch.tensor(board_zones, dtype=torch.long), persistent=False)
        self.register_buffer('_bag_sides', torch.tensor(_BAG_SIDES, dtype=torch.long), persistent=False)
        self.register_buffer('_bag_zones', torch.tensor(_BAG_ZONES, dtype=torch.long), persistent=False)
        self.register_buffer('_recent_idx', torch.arange(HISTORY_LENGTH, dtype=torch.long), persistent=False)

        # Per-entity input projections into shared attn_dim
        self.global_proj = nn.Sequential(
            nn.Linear(encoder.global_dim + 16, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.board_proj = nn.Sequential(
            nn.Linear(3 * embedding + encoder.board_dim, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.bag_proj = nn.Sequential(
            nn.Linear(embedding + 2, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.pending_proj = nn.Sequential(
            nn.Linear(3 * embedding + PENDING_DIM, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.recent_proj = nn.Sequential(
            nn.Linear(2 * embedding + HISTORY_DIM, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )

        # Entity self-attention encoder
        ffn_dim = attn_dim * 2
        self.entity_blocks = nn.ModuleList([
            _SelfAttentionBlock(attn_dim, attn_heads, ffn_dim)
            for _ in range(attn_layers)
        ])
        self.entity_norm = nn.LayerNorm(attn_dim)

        # Learned-query attention pooling for state summary & critic
        self.pool_query = nn.Parameter(torch.zeros(1, 1, attn_dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.pool_attn = _MultiHeadAttention(attn_dim, attn_heads)
        self.state_head = nn.Sequential(
            nn.Linear(attn_dim * 2, hidden),
            nn.Tanh(),
        )
        self.critic = nn.Linear(hidden, 1)

        # Candidate projection + cross-attention onto contextualized state entities
        cand_in_dim = 3 * embedding + encoder.candidate_dim + 16
        self.cand_proj = nn.Sequential(
            nn.Linear(cand_in_dim, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.cand_cross = _CrossAttentionBlock(attn_dim, attn_heads, ffn_dim)
        self.actor = nn.Sequential(
            nn.Linear(hidden + attn_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Same unbiased action-score init as PolicyNetwork.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def _build_entities(self, batch, table):
        bsz = batch['global_features'].shape[0]
        device = table.device

        # 1) Global + action-context token (always valid)
        global_in = torch.cat([batch['global_features'], self.context_embedding(batch['context'])], dim=-1)
        global_tok = self.global_proj(global_in).unsqueeze(1)
        global_tok = (
            global_tok
            + self.side_embedding.weight[2].view(1, 1, -1)
            + self.zone_embedding.weight[9].view(1, 1, -1)
            + self.type_embedding.weight[0].view(1, 1, -1)
        )
        global_valid = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        # 2) 18 board Pokemon slots (own 0..8, opp 9..17; empty slots strictly masked)
        board_card_feats = torch.cat([
            table[batch['board_cards']],
            table[batch['board_tools']],
            torch.matmul(batch['board_energy'], table),
            batch['board'],
        ], dim=-1)
        board_tok = self.board_proj(board_card_feats)
        board_tok = (
            board_tok
            + self.side_embedding(self._board_sides).unsqueeze(0)
            + self.zone_embedding(self._board_zones).unsqueeze(0)
            + self.type_embedding.weight[1].view(1, 1, -1)
        )
        board_valid = (batch['board'][:, :, 0] > 0.5) | batch['board_cards'].ne(0)

        # 3) 8 zone bag entities (hand, own/opp discard, deck, field, known top, selected, view)
        bag_weights = batch['bags']
        bag_sum = bag_weights.sum(dim=-1, keepdim=True)
        bag_distinct = bag_weights.gt(0).to(bag_weights.dtype).sum(dim=-1, keepdim=True) / 60.0
        bag_in = torch.cat([torch.matmul(bag_weights, table), bag_sum, bag_distinct], dim=-1)
        bag_tok = self.bag_proj(bag_in)
        bag_tok = (
            bag_tok
            + self.side_embedding(self._bag_sides).unsqueeze(0)
            + self.zone_embedding(self._bag_zones).unsqueeze(0)
            + self.type_embedding.weight[2].view(1, 1, -1)
        )
        bag_valid = bag_sum.squeeze(-1) > 1e-6

        # 4) Pending multi-step choice entity (valid only inside a choice context)
        pending_in = torch.cat([table[batch['pending_cards']].flatten(1), batch['pending_features']], dim=-1)
        pending_tok = self.pending_proj(pending_in).unsqueeze(1)
        pending_tok = (
            pending_tok
            + self.side_embedding.weight[2].view(1, 1, -1)
            + self.zone_embedding.weight[10].view(1, 1, -1)
            + self.type_embedding.weight[3].view(1, 1, -1)
        )
        pending_valid = ((batch['pending_features'][:, 13] > 0.5) | batch['pending_cards'].ne(0).any(dim=-1)).unsqueeze(1)

        # 5) Recent action history entities (8 slots; padded slots strictly masked)
        recent_in = torch.cat([table[batch['recent_cards']].flatten(2), batch['recent_features']], dim=-1)
        recent_tok = self.recent_proj(recent_in)
        recent_tok = (
            recent_tok
            + self.recency_embedding(self._recent_idx).unsqueeze(0)
            + self.side_embedding.weight[2].view(1, 1, -1)
            + self.zone_embedding.weight[11].view(1, 1, -1)
            + self.type_embedding.weight[4].view(1, 1, -1)
        )
        recent_valid = batch['recent_features'][:, :, 0] > 0.5

        tokens = torch.cat([global_tok, board_tok, bag_tok, pending_tok, recent_tok], dim=1)
        valid_mask = torch.cat([global_valid, board_valid, bag_valid, pending_valid, recent_valid], dim=1)
        tokens = tokens * valid_mask.unsqueeze(-1)
        return tokens, valid_mask

    def forward(self, batch):
        table = self.card_embedding.weight + self.card_rules_encoder(self.card_rules)
        table = table * torch.arange(len(table), device=table.device).ne(0).unsqueeze(-1)

        entities, valid_mask = self._build_entities(batch, table)
        for block in self.entity_blocks:
            entities = block(entities, valid_mask)
        entities = self.entity_norm(entities) * valid_mask.unsqueeze(-1)

        bsz = entities.shape[0]
        pooled = self.pool_attn(self.pool_query.expand(bsz, -1, -1), entities, valid_mask).squeeze(1)
        state = self.state_head(torch.cat([entities[:, 0], pooled], dim=-1))

        cand_in = torch.cat([
            table[batch['candidate_cards']].flatten(2),
            batch['candidates'],
            self.mode_embedding(batch['candidate_modes']),
        ], dim=-1)
        cand_q = self.cand_proj(cand_in)
        cand_ctx = self.cand_cross(cand_q, entities, valid_mask)

        n = cand_ctx.shape[1]
        actor_in = torch.cat([state.unsqueeze(1).expand(-1, n, -1), cand_ctx], dim=-1)
        logits = self.actor(actor_in).squeeze(-1).masked_fill(~batch['mask'], -torch.inf)
        if not bool(batch['mask'].any(dim=-1).all()):
            raise ValueError('Every policy row must have a legal continuation')
        return Categorical(logits=logits), self.critic(state).squeeze(-1)

    @torch.no_grad()
    def act(self, samples, device='cpu', deterministic=False):
        return self.analyze(samples, device, deterministic, -1)[:3]

    @torch.no_grad()
    def analyze(self, samples, device='cpu', deterministic=False, top_k=5):
        distribution, value = self(collate(samples, device))
        action = distribution.probs.argmax(-1) if deterministic else torch.multinomial(distribution.probs.cpu(), 1).squeeze(-1).to(device)
        actions = action.cpu().tolist()
        details = []
        probabilities = distribution.probs.cpu() if top_k >= 0 else None
        entropies = distribution.entropy().cpu() if top_k >= 0 else None
        for i, sample in enumerate(samples if top_k >= 0 else []):
            valid = np.flatnonzero(sample.mask).tolist()
            ordered = sorted(valid, key=lambda j: float(probabilities[i, j]), reverse=True)
            if top_k:
                ordered = ordered[:top_k]
            concede = sum(float(probabilities[i, j]) for j in valid if sample.candidates[j, 8] > .5)
            details.append({
                'chosenProbability': float(probabilities[i, actions[i]]),
                'entropy': float(entropies[i]),
                'concedeProbability': concede,
                'topCandidates': [{'index': j, 'probability': float(probabilities[i, j])} for j in ordered],
            })
        return actions, distribution.log_prob(action).cpu().tolist(), value.cpu().tolist(), details

    @torch.no_grad()
    def values(self, samples, device='cpu'):
        return self(collate(samples, device))[1].cpu().tolist()


def architecture_summary(cfg):
    arch = cfg.get('architecture', 'mlp')
    info = {
        'architecture': arch,
        'hidden': int(cfg.get('hidden', 256)),
        'embedding': int(cfg.get('embedding', 32)),
    }
    if arch == 'entity_attention':
        info['attnDim'] = int(cfg.get('attn_dim', 128))
        info['attnHeads'] = int(cfg.get('attn_heads', 4))
        info['attnLayers'] = int(cfg.get('attn_layers', 2))
        info['architectureFingerprint'] = architecture_fingerprint(arch)
    return info


def build_policy_network(encoder, cfg):
    arch = cfg.get('architecture', 'mlp')
    hidden = int(cfg.get('hidden', 256))
    embedding = int(cfg.get('embedding', 32))
    if arch == 'mlp':
        return PolicyNetwork(encoder, hidden, embedding)
    if arch == 'entity_attention':
        return EntityAttentionPolicyNetwork(
            encoder,
            hidden=hidden,
            embedding=embedding,
            attn_dim=int(cfg.get('attn_dim', 128)),
            attn_heads=int(cfg.get('attn_heads', 4)),
            attn_layers=int(cfg.get('attn_layers', 2)),
        )
    raise ValueError(f'Unsupported architecture: {arch!r}; expected one of {ARCHITECTURES}')


@torch.no_grad()
def benchmark_inference_speed(model, samples, device='cpu', repeats=20):
    """Measure average forward inference latency (ms) for single-step and mini-batch."""
    was_training = model.training
    model.eval()
    try:
        single = [samples[0]]
        batch32 = [samples[i % len(samples)] for i in range(32)]
        # Warmup
        model.act(single, device, deterministic=True)
        model.act(batch32, device, deterministic=True)
        t0 = time.perf_counter()
        for _ in range(repeats):
            model.act(single, device, deterministic=True)
        single_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        t1 = time.perf_counter()
        for _ in range(repeats):
            model.act(batch32, device, deterministic=True)
        batch32_ms = (time.perf_counter() - t1) * 1000.0 / repeats
        return {
            'singleSampleMs': round(single_ms, 3),
            'batch32Ms': round(batch32_ms, 3),
            'perSampleInBatch32Ms': round(batch32_ms / 32.0, 3),
        }
    finally:
        if was_training:
            model.train()
