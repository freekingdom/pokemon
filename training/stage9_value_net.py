"""Stage 9.1c: Dedicated Standalone Value Network (AlphaGo-style Policy/Value Decoupling).

Design invariants:
1. ZERO HARDCODED CARD RULES: Learns deep nonlinear board evaluation across all 19 decks
   (including comeback / self-damage decks like Gardevoir & Froslass) purely from game outcomes.
2. ZERO ACTOR INTERFERENCE: 100% of parameters optimize win-probability BCE loss; the policy
   model (e.g. `BC_r2`) remains untouched.
3. EXPLORATORY OFF-POLICY COVERAGE: Mixes greedy play, diverse opponents (`u1300`, extra
   checkpoints), and temperature/deviation exploratory games so the ValueNet sees non-mainstream
   tactical branches (retreating damaged actives, holding KOs, alternative charge/energy targets).
4. STRICT FEATURE CONSISTENCY: Encodes states with live `GuardedSession` decision history
   (matching `is_mcts.py` leaf evaluation) and splits train/val strictly by episode_id.
5. ZERO FINGERPRINT IMPACT: Completely outside all hashed RL/Stage7/Guard/Architecture tuples.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl import stage7
from training.rl.architectures import architecture_fingerprint, build_policy_network
from training.rl.cancel_guard import GuardedSession
from training.rl.checkpoint import atomic_json
from training.rl.config import load_config, resolve_device
from training.rl.encoding import Encoder
from training.rl.network import collate
from training.rl.stage8 import load_checkpoint_network, load_reference_compat

VALUE_NET_KIND = 'stage9_standalone_value_net'
VALUE_NET_VERSION = 1
VALUE_DATASET_VERSION = 1


class StandaloneValueNet(nn.Module):
    """Dedicated EntityAttention board evaluator predicting calibrated win probability.

    Reuses `EntityAttentionPolicy`'s card/board/bag/history attention encoder while skipping
    the candidate cross-attention & actor head (2x faster leaf evaluation), feeding the pooled
    state representation into a dedicated 2-layer MLP head with LayerNorm + Dropout.
    """

    def __init__(self, backbone, hidden_dim: int, dropout: float = 0.15):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        mid = max(64, self.hidden_dim // 2)
        self.value_mlp = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, mid),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(mid, 1),
        )

    def encode_state(self, batch):
        b = self.backbone
        table = b.card_embedding.weight + b.card_rules_encoder(b.card_rules)
        table = table * torch.arange(len(table), device=table.device).ne(0).unsqueeze(-1)
        entities, valid_mask = b._build_entities(batch, table)
        for block in b.entity_blocks:
            entities = block(entities, valid_mask)
        entities = b.entity_norm(entities) * valid_mask.unsqueeze(-1)
        bsz = entities.shape[0]
        pooled = b.pool_attn(b.pool_query.expand(bsz, -1, -1), entities, valid_mask).squeeze(1)
        return b.state_head(torch.cat([entities[:, 0], pooled], dim=-1))

    def forward_logit(self, batch):
        state = self.encode_state(batch)
        return self.value_mlp(state).squeeze(-1)

    def forward(self, batch):
        return self.forward_logit(batch)

    @torch.no_grad()
    def predict_win_prob(self, batch):
        return torch.sigmoid(self.forward_logit(batch))

    @torch.no_grad()
    def predict_value(self, batch):
        """Returns calibrated value in (-1, +1) via `2 * p_win - 1`."""
        return 2.0 * torch.sigmoid(self.forward_logit(batch)) - 1.0


def load_value_network(path, encoder, device):
    """Load either a Stage 9 `StandaloneValueNet` checkpoint OR a standard policy checkpoint.

    Returns `(evaluator_fn, checkpoint_dict, kind_label)` where `evaluator_fn(batch)` returns
    a 1D float tensor of values in `[-1, +1]` on `device`.
    """
    ck = torch.load(Path(path).expanduser().resolve(), map_location=device, weights_only=False)
    if ck.get('kind') == VALUE_NET_KIND:
        if ck.get('encoder') != encoder.metadata:
            raise ValueError('ValueNet checkpoint encoder metadata mismatch')
        v_cfg = ck['config']
        if ck.get('architectureFingerprint') != architecture_fingerprint(v_cfg.get('architecture', 'mlp')):
            raise ValueError('ValueNet checkpoint architectureFingerprint mismatch')
        backbone = build_policy_network(encoder, v_cfg).to(device)
        net = StandaloneValueNet(backbone, hidden_dim=int(v_cfg['hidden']), dropout=float(ck.get('dropout', 0.15))).to(device)
        net.load_state_dict(ck['model'], strict=True)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net.predict_value, ck, VALUE_NET_KIND

    # Fallback: standard policy checkpoint (uses its built-in critic head)
    model, ck = load_checkpoint_network(path, encoder, device)
    @torch.no_grad()
    def _critic_eval(batch):
        _, values = model(batch)
        return values.clamp(-1.0, 1.0)
    return _critic_eval, ck, 'policy_critic'


@dataclass
class ValueSample:
    encoded: object
    target_prob: float  # 1.0 = win, 0.0 = loss, 0.5 = tie
    episode_index: int
    deck_id: str
    opponent_deck_id: str
    turn: int
    phase_bucket: str   # 'early' (<=3), 'mid' (4..8), 'late' (>=9)
    exploratory: bool


def _phase_bucket(turn: int) -> str:
    if turn <= 3:
        return 'early'
    if turn <= 8:
        return 'mid'
    return 'late'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _stratified_subsample(records, max_samples: int, rng: random.Random):
    """Sample up to `max_samples` states evenly across early / mid / late buckets
    while preserving a healthy mix of root `action` and non-hidden `choice` states."""
    if len(records) <= max_samples:
        return list(records)
    by_bucket = defaultdict(list)
    for r in records:
        by_bucket[r.phase_bucket].append(r)
    buckets = [b for b in ('early', 'mid', 'late') if by_bucket[b]]
    chosen = []
    for b in buckets:
        rng.shuffle(by_bucket[b])
    per_bucket = max(1, max_samples // max(1, len(buckets)))
    leftover = []
    for b in buckets:
        chosen.extend(by_bucket[b][:per_bucket])
        leftover.extend(by_bucket[b][per_bucket:])
    if len(chosen) < max_samples and leftover:
        rng.shuffle(leftover)
        chosen.extend(leftover[: max_samples - len(chosen)])
    return chosen[:max_samples]


def build_value_schedule(curriculum, total_games: int, *, seed: int, explore_ratio: float, opponent_kinds: list[str]):
    rng = random.Random(int(seed) + 91901)
    all_decks = list(curriculum.presets) + list(curriculum.custom)
    specs = []
    for idx in range(int(total_games)):
        # Round-robin primary deck for uniform 19-deck coverage; random opponent deck
        d0 = all_decks[idx % len(all_decks)]
        d1 = all_decks[rng.randrange(len(all_decks))]
        first = idx % 2
        opp_kind = opponent_kinds[idx % len(opponent_kinds)]
        exploratory = rng.random() < explore_ratio
        specs.append({
            'index': idx,
            'seed': int((seed + idx * 1009 + 77) & 0xffffffff),
            'decks': [d0, d1],
            'first': first,
            'oppKind': opp_kind,
            'exploratory': exploratory,
        })
    return specs


def _resolve_deck(curriculum, deck_id):
    return curriculum.custom[deck_id] if deck_id in curriculum.custom else deck_id


@torch.no_grad()
def collect_value_episodes(
    env,
    encoder,
    models_by_name: dict,
    cfg: dict,
    curriculum,
    total_games: int,
    *,
    seed: int = 919101,
    num_envs: int = 16,
    device: str = 'cpu',
    explore_ratio: float = 0.40,
    explore_temp: float = 1.25,
    deviate_prob: float = 0.12,
    samples_per_game: int = 8,
    on_progress=None,
    progress_every: int = 100,
    specs: list = None,
):
    """Collect balanced 19-deck self-play + exploratory episodes for ValueNet training."""
    opp_kinds = list(models_by_name.keys())
    if specs is None:
        specs = build_value_schedule(
            curriculum, total_games, seed=seed, explore_ratio=explore_ratio, opponent_kinds=opp_kinds,
        )
    session_cfg = {
        'allow_concede': False,
        'merge_zero_cost_retreat': cfg.get('merge_zero_cost_retreat', True),
        'loop_review_after': cfg.get('loop_review_after', 3),
        'loop_stop_after': cfg.get('loop_stop_after', 8),
    }

    t0 = time.monotonic()
    rng = random.Random(int(seed) + 31337)
    torch_gen = torch.Generator().manual_seed(int(seed) + 51517)
    next_spec = 0
    num_slots = min(int(num_envs), len(specs))

    def open_slot(env_id):
        nonlocal next_spec
        if next_spec >= len(specs):
            return None
        spec = specs[next_spec]
        next_spec += 1
        env_decks = [_resolve_deck(curriculum, d) for d in spec['decks']]
        pkt = env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        return {
            'spec': spec,
            'packet': pkt,
            'sessions': [GuardedSession(encoder, session_cfg), GuardedSession(encoder, session_cfg)],
            'seatModels': ['primary', spec['oppKind']],
            'rawStates': [[], []],  # per-seat list of (encoded, turn)
        }

    slots = {}
    for i in range(num_slots):
        s = open_slot(i)
        if s is not None:
            slots[i] = s

    episodes = []
    while slots:
        forced_steps = []
        by_model = defaultdict(list)  # model_name -> [(env_id, seat, encoded)]

        for env_id, slot in list(slots.items()):
            pkt = slot['packet']
            seat = int(pkt['player'])
            sess = slot['sessions'][seat]
            forced = sess.forced_request(pkt)
            if forced is not None:
                forced_steps.append((env_id, forced, None))
                continue
            enc, fb = sess.prepare(pkt)
            if fb['stop']:
                after = env.truncate('policy_loop', env_id=env_id)
                slot['packet'] = after
                for s in slot['sessions']:
                    s.result(after)
                continue
            # Record play-phase root action states AND non-hidden choice states WITH full live session history
            # so ValueNet is in-distribution on both root nodes and mid-choice search evaluations!
            st = pkt['observation']['state']
            if st['phase'] == 'play':
                dkind = pkt['decision']['kind']
                if dkind == 'action':
                    slot['rawStates'][seat].append((enc, int(st['turn'])))
                elif dkind == 'choice':
                    opts = (pkt['decision'].get('choice') or {}).get('options') or []
                    if not any((o.get('card') or {}).get('hidden') for o in opts) and rng.random() < 0.30:
                        slot['rawStates'][seat].append((enc, int(st['turn'])))
            model_name = slot['seatModels'][seat]
            by_model[model_name].append((env_id, seat, enc))

        for model_name, rows in by_model.items():
            model = models_by_name[model_name]
            batch = collate([r[2] for r in rows], device)
            dist, values = model(batch)
            logits_cpu = dist.logits.detach().cpu()
            probs_cpu = dist.probs.detach().cpu()
            vals_list = values.detach().cpu().tolist()
            for row_i, (env_id, seat, enc) in enumerate(rows):
                slot = slots[env_id]
                pkt = slot['packet']
                sess = slot['sessions'][seat]
                spec = slot['spec']
                mask = torch.from_numpy(enc.mask.astype(bool))
                n_legal = int(mask.sum().item())
                if spec['exploratory'] and n_legal >= 2:
                    # Occasional explicit 2nd/3rd-choice deviation to generate true off-policy branches!
                    if rng.random() < deviate_prob:
                        legal_probs = probs_cpu[row_i, :len(enc.mask)].masked_fill(~mask, -1.0)
                        top_k = min(3, n_legal)
                        top_ids = torch.topk(legal_probs, k=top_k).indices.tolist()
                        act_i = int(rng.choice(top_ids[1:])) if len(top_ids) > 1 else int(top_ids[0])
                    else:
                        scaled = (logits_cpu[row_i, :len(enc.mask)] / max(0.25, float(explore_temp))).masked_fill(~mask, -1e9)
                        samp_p = F.softmax(scaled, dim=-1)
                        act_i = int(torch.multinomial(samp_p, 1, generator=torch_gen).item())
                else:
                    legal_probs = probs_cpu[row_i, :len(enc.mask)].masked_fill(~mask, -1.0)
                    act_i = int(legal_probs.argmax().item())

                ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, float(vals_list[row_i]), capture_trace=False)
                if sel is None:
                    slot['packet'], _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                else:
                    forced_steps.append((env_id, sel, (seat, pkt, ctrl, tok, tr)))

        if forced_steps:
            step_pairs = [(eid, sel) for eid, sel, _ in forced_steps]
            if hasattr(env, 'step_many') and len(step_pairs) > 1:
                packets = env.step_many(step_pairs)
            else:
                packets = {eid: env.step(sel, env_id=eid) for eid, sel in step_pairs}
            for eid, sel, pending in forced_steps:
                slot = slots[eid]
                after = packets[eid]
                if pending is not None:
                    seat, p_before, ctrl, tok, tr = pending
                    slot['packet'], _ = slot['sessions'][seat].finish_step(p_before, ctrl, tok, sel, after, tr)
                    slot['sessions'][1 - seat].result(slot['packet'])
                else:
                    slot['packet'] = after
                    for s in slot['sessions']:
                        s.result(after)

        for env_id, slot in list(slots.items()):
            pkt = slot['packet']
            if pkt.get('decision') is not None:
                continue
            spec = slot['spec']
            ep_samples = []
            if pkt.get('terminated'):
                winner = pkt['info'].get('winner')
                for seat in (0, 1):
                    if winner == 'tie' or winner is None:
                        y = 0.5
                    else:
                        y = 1.0 if int(winner) == seat else 0.0
                    seat_records = [
                        ValueSample(
                            encoded=enc_obs,
                            target_prob=y,
                            episode_index=spec['index'],
                            deck_id=spec['decks'][seat],
                            opponent_deck_id=spec['decks'][1 - seat],
                            turn=turn,
                            phase_bucket=_phase_bucket(turn),
                            exploratory=bool(spec['exploratory']),
                        )
                        for enc_obs, turn in slot['rawStates'][seat]
                    ]
                    ep_samples.extend(_stratified_subsample(seat_records, max(1, samples_per_game // 2), rng))

            episodes.append({
                'index': spec['index'],
                'decks': spec['decks'],
                'exploratory': bool(spec['exploratory']),
                'oppKind': spec['oppKind'],
                'terminated': bool(pkt.get('terminated')),
                'truncated': bool(pkt.get('truncated')),
                'winner': pkt['info'].get('winner'),
                'samples': ep_samples,
            })
            if on_progress is not None and progress_every and (len(episodes) % progress_every == 0 or len(episodes) == len(specs)):
                on_progress(len(episodes), len(specs), time.monotonic() - t0)
            nxt = open_slot(env_id)
            if nxt is None:
                del slots[env_id]
            else:
                slots[env_id] = nxt

    return episodes


def _value_sample_fingerprint(s: ValueSample) -> str:
    """Canonical content fingerprint of a ValueSample for cross-dataset train/val dedup."""
    h = hashlib.sha1()
    h.update(f'{s.deck_id}|{s.opponent_deck_id}|{int(s.turn)}|{float(s.target_prob):.4f}'.encode('utf8'))
    enc = s.encoded
    if enc is not None:
        for attr in ('global_features', 'board_cards', 'board', 'bags'):
            arr = getattr(enc, attr, None)
            if arr is not None:
                h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def split_value_episodes(episodes, *, val_fraction: float = 0.10, seed: int = 919101):
    """Strict episode-level train/val split (zero cross-leak of same-game frames).

    Filters out empty/truncated episodes first and splits randomly by episode_index
    so opponent types stay balanced and train/val episode sets are strictly disjoint.
    """
    valid_eps = sorted([ep for ep in (episodes or []) if ep.get('samples')], key=lambda e: int(e['index']))
    if not valid_eps:
        return [], []
    if len(valid_eps) == 1:
        return list(valid_eps[0]['samples']), []
    shuffled = list(valid_eps)
    random.Random(int(seed) + 7717).shuffle(shuffled)
    n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * max(0.0, float(val_fraction))))))
    val_eps = shuffled[:n_val]
    train_eps = shuffled[n_val:]
    train_s = [s for ep in train_eps for s in ep['samples']]
    val_s = [s for ep in val_eps for s in ep['samples']]
    tr_ids = {s.episode_index for s in train_s}
    va_ids = {s.episode_index for s in val_s}
    if tr_ids & va_ids:
        raise ValueError(f'Episode overlap between train and val split: {sorted(tr_ids & va_ids)[:5]}')
    return train_s, val_s


def validate_loaded_dataset(ds, encoder):
    """Strict compatibility & integrity check when reusing `--load-dataset`."""
    if not isinstance(ds, dict):
        raise ValueError('Dataset payload must be a dict')
    if ds.get('version') != VALUE_DATASET_VERSION:
        raise ValueError(f"Unsupported ValueNet dataset version: {ds.get('version')} != {VALUE_DATASET_VERSION}")
    if ds.get('encoder') != encoder.metadata:
        raise ValueError('Dataset encoder metadata mismatch; cannot reuse dataset safely')
    train_s = ds.get('train') or []
    val_s = ds.get('val') or []
    if not train_s:
        raise ValueError('Loaded dataset has empty train split')
    for split_name, rows in (('train', train_s), ('val', val_s)):
        for s in rows:
            if not (0.0 <= float(s.target_prob) <= 1.0):
                raise ValueError(f'Invalid target_prob {s.target_prob} in {split_name} split')
    tr_ids = {s.episode_index for s in train_s}
    va_ids = {s.episode_index for s in val_s}
    if tr_ids & va_ids:
        raise ValueError(f'Loaded dataset has train/val episode overlap: {sorted(tr_ids & va_ids)[:5]}')
    return train_s, val_s, ds.get('dataset') or {}


def _compute_metrics_from_arrays(probs: np.ndarray, targets: np.ndarray, *, n_bins: int = 10):
    if len(probs) == 0:
        return {}
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = targets.astype(np.float64)
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    v_pred = 2.0 * p - 1.0
    v_true = 2.0 * y - 1.0
    mse_v = float(np.mean((v_pred - v_true) ** 2))
    non_tie = y != 0.5
    sign_acc = float(np.mean((p[non_tie] >= 0.5) == (y[non_tie] > 0.5))) if non_tie.any() else None
    corr = float(np.corrcoef(v_pred, v_true)[0, 1]) if (np.std(v_pred) > 1e-6 and np.std(v_true) > 1e-6) else 0.0

    # Calibration ECE across `n_bins`
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_report = []
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_p = float(p[in_bin].mean())
            avg_y = float(y[in_bin].mean())
            ece += (cnt / len(p)) * abs(avg_p - avg_y)
            bins_report.append({'range': [round(float(lo), 2), round(float(hi), 2)], 'n': cnt, 'pred': round(avg_p, 4), 'actual': round(avg_y, 4)})
    return {
        'samples': int(len(p)),
        'log_loss': bce,
        'brier': brier,
        'mse_v': mse_v,
        'sign_acc': sign_acc,
        'corr': corr,
        'ece': float(ece),
        'calibrationBins': bins_report,
    }


@torch.no_grad()
def evaluate_value_net(net: StandaloneValueNet, samples: list[ValueSample], *, batch_size: int = 256, device: str = 'cpu', detailed: bool = False):
    if not samples:
        return {}
    was_training = net.training
    net.eval()
    all_p = []
    all_y = []
    try:
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            batch = collate([s.encoded for s in chunk], device)
            probs = torch.sigmoid(net.forward_logit(batch)).cpu().numpy()
            all_p.append(probs)
            all_y.extend([s.target_prob for s in chunk])
    finally:
        net.train(was_training)

    probs_np = np.concatenate(all_p, axis=0)
    y_np = np.asarray(all_y, dtype=np.float64)
    summary = _compute_metrics_from_arrays(probs_np, y_np)

    if detailed:
        by_phase = {}
        for phase in ('early', 'mid', 'late'):
            idx = [i for i, s in enumerate(samples) if s.phase_bucket == phase]
            if idx:
                m = _compute_metrics_from_arrays(probs_np[idx], y_np[idx])
                m.pop('calibrationBins', None)
                by_phase[phase] = m
        by_deck = {}
        for dk in sorted({s.deck_id for s in samples}):
            idx = [i for i, s in enumerate(samples) if s.deck_id == dk]
            m = _compute_metrics_from_arrays(probs_np[idx], y_np[idx])
            m.pop('calibrationBins', None)
            by_deck[dk] = m
        summary['byPhase'] = by_phase
        summary['byDeck'] = by_deck
    else:
        summary.pop('calibrationBins', None)
    return summary


def train_value_net(
    net: StandaloneValueNet,
    train_samples: list[ValueSample],
    val_samples: list[ValueSample],
    *,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    backbone_lr_mult: float = 0.25,
    weight_decay: float = 1e-2,
    max_grad_norm: float = 1.0,
    device: str = 'cpu',
    seed: int = 919202,
    on_epoch=None,
):
    head_params = [p for p in net.value_mlp.parameters() if p.requires_grad]
    backbone_params = [p for p in net.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': head_params, 'lr': lr, 'weight_decay': weight_decay},
        {'params': backbone_params, 'lr': lr * backbone_lr_mult, 'weight_decay': weight_decay},
    ])
    batches_per_epoch = max(1, (len(train_samples) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * batches_per_epoch)
    step_idx = 0
    best_loss = float('inf')
    best_state = None
    history = []
    t0 = time.monotonic()

    for epoch in range(1, epochs + 1):
        net.train()
        gen = torch.Generator()
        gen.manual_seed(int(seed) + epoch * 9973)
        order = torch.randperm(len(train_samples), generator=gen).tolist()
        loss_sum = 0.0
        total_n = 0
        grad_sum = 0.0
        n_batches = 0
        cur_lr = lr

        for offset in range(0, len(order), batch_size):
            if lr_end < lr:
                prog = step_idx / max(1, total_steps - 1)
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * prog))
                optimizer.param_groups[0]['lr'] = cur_lr
                optimizer.param_groups[1]['lr'] = cur_lr * backbone_lr_mult
            step_idx += 1
            chunk = [train_samples[i] for i in order[offset:offset + batch_size]]
            batch = collate([s.encoded for s in chunk], device)
            target = torch.tensor([s.target_prob for s in chunk], dtype=torch.float32, device=device)
            logits = net.forward_logit(batch)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite ValueNet BCE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True))
            optimizer.step()

            n = len(chunk)
            loss_sum += float(loss.detach()) * n
            total_n += n
            grad_sum += gnorm
            n_batches += 1

        val_metrics = evaluate_value_net(net, val_samples, batch_size=batch_size, device=device, detailed=False)
        val_loss = float(val_metrics.get('log_loss', loss_sum / max(1, total_n)))
        is_best = val_loss < best_loss
        if is_best:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        row = {
            'epoch': epoch,
            'lr': cur_lr,
            'elapsedSeconds': round(time.monotonic() - t0, 2),
            'train': {
                'samples': total_n,
                'log_loss': loss_sum / max(1, total_n),
                'grad_norm': grad_sum / max(1, n_batches),
            },
            'val': val_metrics,
            'isBest': is_best,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return history, best_state


def _run_multiprocess_value_collection(args, out_dir: Path, num_workers: int, envs_per_worker: int) -> list:
    """Spawn W isolated child processes to saturate multi-core CPU + single GPU for ValueNet collection."""
    shard_dir = out_dir / '.shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_paths = []
    try:
        for w in range(num_workers):
            sp = shard_dir / f'shard_{w}.pt'
            shard_paths.append(sp)
            cmd = [
                sys.executable, '-m', 'training.stage9_value_net',
                '--config', str(args.config),
                '--policy-checkpoint', str(args.policy_checkpoint),
                '--output', str(out_dir),
                '--games', str(args.games),
                '--workers', '1',
                '--envs', str(envs_per_worker),
                '--device', str(args.device),
                '--seed', str(args.seed),
                '--explore-ratio', str(args.explore_ratio),
                '--explore-temp', str(args.explore_temp),
                '--deviate-prob', str(args.deviate_prob),
                '--samples-per-game', str(args.samples_per_game),
                '--_worker-shard', f'{w}/{num_workers}',
                '--_shard-output', str(sp),
            ]
            if args.extra_checkpoints:
                cmd.append('--extra-checkpoints')
                cmd.extend(str(p) for p in args.extra_checkpoints)
            procs.append((w, subprocess.Popen(cmd)))

        failed = []
        for w, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((w, rc))
        if failed:
            raise RuntimeError(f'ValueNet collection worker shards failed: {failed}')
    except BaseException:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        for _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        raise

    episodes = []
    for sp in shard_paths:
        blob = torch.load(sp, map_location='cpu', weights_only=False)
        episodes.extend(blob['episodes'])
        try:
            sp.unlink()
        except OSError:
            pass
    try:
        shard_dir.rmdir()
    except OSError:
        pass

    episodes.sort(key=lambda e: e['index'])
    ep_ids = [e['index'] for e in episodes]
    if len(ep_ids) != len(set(ep_ids)):
        raise RuntimeError('Duplicate episode indices detected across ValueNet worker shards')
    return episodes


def main():
    parser = argparse.ArgumentParser(description='Stage 9.1c: Train Dedicated Standalone ValueNet across all 19 decks')
    parser.add_argument('--config', default='training/configs/stage7-rlhf.json', help='Backbone architecture & Stage 7 deck config')
    parser.add_argument('--policy-checkpoint', required=True, help='Primary policy checkpoint for rollouts & backbone warm-start')
    parser.add_argument('--extra-checkpoints', nargs='*', default=[], help='Optional extra opponent policy checkpoints')
    parser.add_argument('--from-scratch', action='store_true', help='Initialize ValueNet backbone randomly instead of warm-starting')
    parser.add_argument('--games', type=int, default=4000)
    parser.add_argument('--envs', type=int, default=24)
    parser.add_argument('--workers', type=int, default=1, help='Parallel Python collection worker processes (e.g. 6 on 12-core CPU)')
    parser.add_argument('--envs-per-worker', type=int, default=None, help='Parallel game envs per Python worker (default: envs // workers)')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=919101)
    parser.add_argument('--explore-ratio', type=float, default=0.40)
    parser.add_argument('--explore-temp', type=float, default=1.25)
    parser.add_argument('--deviate-prob', type=float, default=0.12)
    parser.add_argument('--samples-per-game', type=int, default=8)
    parser.add_argument('--val-fraction', type=float, default=0.10)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lr-end', type=float, default=3e-5)
    parser.add_argument('--backbone-lr-mult', type=float, default=0.25)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--dropout', type=float, default=0.15)
    parser.add_argument('--load-dataset', default=None, help='Reuse an existing dataset.pt without re-collecting')
    parser.add_argument('--merge-datasets', nargs='*', default=[],
                        help='Optional extra ValueNet dataset.pt files to blend into training (e.g. V2 + S9.3b searched trajectories)')
    parser.add_argument('--merge-max-samples', type=int, default=0,
                        help='Optional cap on train samples taken from each merged dataset (0=all)')
    parser.add_argument('--primary-repeat', type=int, default=1,
                        help='Upweight factor for primary dataset train samples when merging (e.g. 2 or 3)')
    parser.add_argument('--warm-start-value', default=None,
                        help='Optional existing StandaloneValueNet checkpoint to fine-tune from (e.g. stage9-value-v2/best.pt)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--_worker-shard', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--_shard-output', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    # Full deterministic seeding across Python, NumPy, CPU/CUDA Torch init & Dropout
    random.seed(int(args.seed))
    np.random.seed(int(args.seed) & 0xffffffff)
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_path = Path(args.policy_checkpoint).expanduser().resolve()
    policy_sha = _sha256_file(policy_path)

    # Validate --merge-datasets paths upfront (works with OR without --load-dataset; never silently ignored!)
    resolved_merge_paths = []
    for mp in (args.merge_datasets or []):
        m_path = Path(mp).expanduser().resolve()
        if not m_path.is_file():
            raise FileNotFoundError(f'--merge-datasets file not found: {m_path}')
        resolved_merge_paths.append(m_path)

    # Worker-shard child process path: collect assigned slice, save atomically, and exit!
    if args._worker_shard:
        w_str, total_w_str = args._worker_shard.split('/')
        w_idx, total_w = int(w_str), int(total_w_str)
        shard_out = Path(args._shard_output)
        env_size = max(1, min(int(args.envs), max(1, (args.games + total_w - 1) // total_w)))
        env_cls = ParallelPokemonEnv if env_size > 1 else PokemonEnv
        with env_cls(size=env_size, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            curriculum = stage7.Curriculum(cfg, catalog)
            primary_model, _ = load_checkpoint_network(policy_path, encoder, device)
            models_by_name = {'primary': primary_model}
            ref_path = Path(cfg['stage7']['reference'])
            if ref_path.exists():
                ref_label, ref_model = load_reference_compat(cfg, encoder, device, resume=False)
                models_by_name[ref_label] = ref_model
            for ei, extra_p in enumerate(args.extra_checkpoints or []):
                em, _ = load_checkpoint_network(extra_p, encoder, device)
                models_by_name[f'extra_{ei}'] = em
            all_specs = build_value_schedule(
                curriculum, args.games, seed=args.seed,
                explore_ratio=args.explore_ratio, opponent_kinds=list(models_by_name.keys()),
            )
            my_specs = all_specs[w_idx::total_w]
            def _on_prog(done, total, elapsed):
                print(json.dumps({
                    'mode': 'stage9_value_shard_progress',
                    'shard': f'{w_idx + 1}/{total_w}',
                    'completed': done,
                    'total': total,
                    'elapsedSeconds': round(elapsed, 1),
                    'gamesPerSec': round(done / max(elapsed, 1e-3), 2),
                }), flush=True)
            episodes = collect_value_episodes(
                env, encoder, models_by_name, cfg, curriculum, len(my_specs),
                seed=args.seed + w_idx * 10007, num_envs=env_size, device=device,
                explore_ratio=args.explore_ratio, explore_temp=args.explore_temp,
                deviate_prob=args.deviate_prob, samples_per_game=args.samples_per_game,
                on_progress=_on_prog, progress_every=max(50, len(my_specs) // 5) if len(my_specs) >= 50 else 0,
                specs=my_specs,
            )
        _atomic_torch_save(shard_out, {'episodes': episodes})
        return 0

    num_workers = max(1, min(int(args.workers), int(args.games))) if not args.load_dataset else 1
    envs_per_worker = (
        int(args.envs_per_worker)
        if args.envs_per_worker is not None
        else (max(1, int(args.envs) // num_workers) if num_workers > 1 else int(args.envs))
    )

    env_cls = ParallelPokemonEnv if (not args.load_dataset and num_workers == 1 and args.envs > 1) else PokemonEnv
    env_size = args.envs if (not args.load_dataset and num_workers == 1) else 1

    dataset_source = None
    with env_cls(size=env_size, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        stage7.bind_plan(cfg, catalog)
        curriculum = stage7.Curriculum(cfg, catalog)

        extra_val_sets = []
        merged_sources = []
        if args.load_dataset:
            ds_path = Path(args.load_dataset).expanduser().resolve()
            ds = torch.load(ds_path, map_location='cpu', weights_only=False)
            train_samples, val_samples, ds_stats = validate_loaded_dataset(ds, encoder)
            dataset_source = {
                'reusedFrom': str(ds_path),
                'datasetPolicySha256': ds.get('policySha256'),
            }
        else:
            t0 = time.monotonic()
            if num_workers > 1:
                opp_names = ['primary']
                if Path(cfg['stage7']['reference']).exists():
                    opp_names.append('u1300')
                opp_names.extend(f'extra_{i}' for i in range(len(args.extra_checkpoints or [])))
                print(json.dumps({
                    'mode': 'stage9_value_collecting',
                    'output': str(out_dir),
                    'device': device,
                    'games': args.games,
                    'workers': num_workers,
                    'envsPerWorker': envs_per_worker,
                    'opponents': opp_names,
                    'exploreRatio': args.explore_ratio,
                    'samplesPerGame': args.samples_per_game,
                }), flush=True)
                episodes = _run_multiprocess_value_collection(args, out_dir, num_workers, envs_per_worker)
            else:
                primary_model, _ = load_checkpoint_network(policy_path, encoder, device)
                models_by_name = {'primary': primary_model}
                ref_path = Path(cfg['stage7']['reference'])
                if ref_path.exists():
                    ref_label, ref_model = load_reference_compat(cfg, encoder, device, resume=False)
                    models_by_name[ref_label] = ref_model
                for ei, extra_p in enumerate(args.extra_checkpoints or []):
                    em, _ = load_checkpoint_network(extra_p, encoder, device)
                    models_by_name[f'extra_{ei}'] = em

                print(json.dumps({
                    'mode': 'stage9_value_collecting',
                    'output': str(out_dir),
                    'device': device,
                    'games': args.games,
                    'workers': 1,
                    'envs': args.envs,
                    'opponents': list(models_by_name.keys()),
                    'exploreRatio': args.explore_ratio,
                    'samplesPerGame': args.samples_per_game,
                }), flush=True)

                def _on_prog(done, total, elapsed):
                    print(json.dumps({
                        'mode': 'stage9_value_collecting_progress',
                        'completed': done,
                        'total': total,
                        'elapsedSeconds': round(elapsed, 1),
                        'gamesPerSec': round(done / max(elapsed, 1e-3), 2),
                    }), flush=True)

                episodes = collect_value_episodes(
                    env, encoder, models_by_name, cfg, curriculum, args.games,
                    seed=args.seed, num_envs=args.envs, device=device,
                    explore_ratio=args.explore_ratio, explore_temp=args.explore_temp,
                    deviate_prob=args.deviate_prob, samples_per_game=args.samples_per_game,
                    on_progress=_on_prog, progress_every=max(50, args.games // 10) if args.games >= 50 else 0,
                )
            train_samples, val_samples = split_value_episodes(episodes, val_fraction=args.val_fraction, seed=args.seed)
            ds_stats = {
                'games': len(episodes),
                'workers': num_workers,
                'terminated': sum(e['terminated'] for e in episodes),
                'truncated': sum(e['truncated'] for e in episodes),
                'exploratoryGames': sum(e['exploratory'] for e in episodes),
                'trainSamples': len(train_samples),
                'valSamples': len(val_samples),
                'decksCovered': len({s.deck_id for s in train_samples}),
                'phaseCounts': dict(Counter(s.phase_bucket for s in train_samples)),
                'collectionSeconds': round(time.monotonic() - t0, 2),
            }
            _atomic_torch_save(out_dir / 'dataset.pt', {
                'version': VALUE_DATASET_VERSION,
                'encoder': encoder.metadata,
                'policySha256': policy_sha,
                'dataset': ds_stats,
                'train': train_samples,
                'val': val_samples,
            })

        # Blend any --merge-datasets (works with BOTH --load-dataset AND fresh collection)
        # with content-fingerprint deduplication across ALL train & val sets to prevent leakage!
        if resolved_merge_paths:
            loaded_merges = []
            for m_path in resolved_merge_paths:
                m_ds = torch.load(m_path, map_location='cpu', weights_only=False)
                m_tr, m_val, _ = validate_loaded_dataset(m_ds, encoder)
                loaded_merges.append((m_path, m_tr, m_val))

            all_val_fps = {_value_sample_fingerprint(s) for s in val_samples}
            for _, _, m_val in loaded_merges:
                for s in m_val:
                    all_val_fps.add(_value_sample_fingerprint(s))

            # Drop any primary train sample that matches any merged val set, then apply primary_repeat
            primary_clean = []
            primary_fps = set()
            dropped_primary = 0
            for s in train_samples:
                fp = _value_sample_fingerprint(s)
                if fp in all_val_fps:
                    dropped_primary += 1
                    continue
                primary_clean.append(s)
                primary_fps.add(fp)
            rep = max(1, int(args.primary_repeat))
            train_samples = list(primary_clean) * rep

            seen_train_fps = set(primary_fps)
            dropped_merged = 0
            merge_rng = random.Random(int(args.seed) + 55109)
            for m_idx, (m_path, m_tr, m_val) in enumerate(loaded_merges):
                offset_id = (m_idx + 1) * 10_000_000
                dedup_m_tr = []
                for s in m_tr:
                    fp = _value_sample_fingerprint(s)
                    if fp in all_val_fps or fp in seen_train_fps:
                        dropped_merged += 1
                        continue
                    seen_train_fps.add(fp)
                    dedup_m_tr.append(s)
                if int(args.merge_max_samples) > 0 and len(dedup_m_tr) > int(args.merge_max_samples):
                    dedup_m_tr = merge_rng.sample(dedup_m_tr, int(args.merge_max_samples))
                m_tr_shifted = [
                    ValueSample(
                        encoded=s.encoded, target_prob=s.target_prob,
                        episode_index=int(s.episode_index) + offset_id,
                        deck_id=s.deck_id, opponent_deck_id=s.opponent_deck_id,
                        turn=s.turn, phase_bucket=s.phase_bucket, exploratory=s.exploratory,
                    )
                    for s in dedup_m_tr
                ]
                train_samples.extend(m_tr_shifted)
                extra_val_sets.append((m_path.parent.name + '/' + m_path.name, m_val))
                merged_sources.append({
                    'path': str(m_path),
                    'addedTrainSamples': len(m_tr_shifted),
                    'valSamples': len(m_val),
                })

            ds_stats = {
                **ds_stats,
                'primaryRepeat': rep,
                'mergedSources': merged_sources,
                'dedupDroppedPrimaryTrain': dropped_primary,
                'dedupDroppedMergedTrain': dropped_merged,
                'totalMergedTrainSamples': len(train_samples),
            }
            dataset_source = {
                **(dataset_source or {'collectedFresh': True}),
                'mergedSources': merged_sources,
            }

    # Construct StandaloneValueNet (warm-started from previous ValueNet OR policy backbone unless --from-scratch)
    backbone = build_policy_network(encoder, cfg).to(device)
    if args.warm_start_value:
        v_ck = torch.load(Path(args.warm_start_value).expanduser().resolve(), map_location=device, weights_only=False)
        if v_ck.get('kind') != VALUE_NET_KIND:
            raise ValueError(f'--warm-start-value must be a {VALUE_NET_KIND} checkpoint')
        if v_ck.get('encoder') != encoder.metadata:
            raise ValueError('--warm-start-value encoder metadata mismatch')
        net = StandaloneValueNet(backbone, hidden_dim=int(cfg['hidden']), dropout=args.dropout).to(device)
        net.load_state_dict(v_ck['model'], strict=True)
    else:
        if not args.from_scratch:
            p_ck = torch.load(policy_path, map_location=device, weights_only=False)
            backbone.load_state_dict(p_ck['model'], strict=True)
        net = StandaloneValueNet(backbone, hidden_dim=int(cfg['hidden']), dropout=args.dropout).to(device)
    # Only count actually trained backbone+head params (exclude unused actor/cand modules from grad!)
    for name, param in net.backbone.named_parameters():
        if name.startswith(('cand_proj.', 'cand_cross.', 'actor.', 'mode_embedding.', 'critic.')):
            param.requires_grad_(False)
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    print(json.dumps({
        'mode': 'stage9_value_training',
        'trainableParams': trainable_params,
        'warmStart': not args.from_scratch,
        'epochs': args.epochs,
        'dataset': ds_stats,
    }), flush=True)

    metrics_path = out_dir / 'metrics.jsonl'
    def _on_epoch(row):
        with metrics_path.open('a', encoding='utf8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)

    history, best_state = train_value_net(
        net, train_samples, val_samples,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, lr_end=args.lr_end,
        backbone_lr_mult=args.backbone_lr_mult,
        weight_decay=args.weight_decay,
        device=device, seed=args.seed,
        on_epoch=_on_epoch,
    )

    net.load_state_dict(best_state, strict=True)
    detailed_val = evaluate_value_net(net, val_samples, batch_size=args.batch_size, device=device, detailed=True)
    extra_val_metrics = {}
    for ev_name, ev_samples in extra_val_sets:
        if ev_samples:
            extra_val_metrics[ev_name] = evaluate_value_net(net, ev_samples, batch_size=args.batch_size, device=device, detailed=False)

    arch_fp = architecture_fingerprint(cfg.get('architecture', 'mlp'))
    ckpt_payload = {
        'kind': VALUE_NET_KIND,
        'version': VALUE_NET_VERSION,
        'formatVersion': 5,
        'runId': uuid.uuid4().hex,
        'config': cfg,
        'encoder': encoder.metadata,
        'architectureFingerprint': arch_fp,
        'dropout': args.dropout,
        'policyCheckpoint': str(policy_path),
        'policySha256': policy_sha,
        'trainableParams': trainable_params,
        'model': best_state,
        'valMetrics': detailed_val,
    }
    _atomic_torch_save(out_dir / 'best.pt', ckpt_payload)
    atomic_json(out_dir / 'manifest.json', {
        'mode': VALUE_NET_KIND,
        'policyCheckpoint': str(policy_path),
        'policySha256': policy_sha,
        'datasetSource': dataset_source,
        'seed': int(args.seed),
        'trainableParams': trainable_params,
        'warmStart': not args.from_scratch,
        'warmStartValue': str(Path(args.warm_start_value).expanduser().resolve()) if args.warm_start_value else None,
        'dataset': ds_stats,
        'valDetailed': detailed_val,
        'extraValMetrics': extra_val_metrics,
    })
    print(json.dumps({
        'mode': 'stage9_value_done',
        'output': str(out_dir),
        'bestCheckpoint': str(out_dir / 'best.pt'),
        'trainableParams': trainable_params,
        'valSummary': {k: detailed_val.get(k) for k in ('samples', 'log_loss', 'brier', 'mse_v', 'sign_acc', 'corr', 'ece')},
        'byPhase': detailed_val.get('byPhase'),
        'extraValMetrics': extra_val_metrics,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
