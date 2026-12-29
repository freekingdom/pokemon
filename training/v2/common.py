"""Shared utilities for PTCG AI v2 training, evaluation, and self-play pipelines.

Ensures 100% identical `EncoderV9` + `PublicMemoryTracker` + `GuardedSession` lifecycle
across B1 (dual-encoding distillation), B2 (PPO v2), B3 (ValueNet v2), B4 (ExIt v2),
and `eval_v2.py` — without touching any frozen v8 file!
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import numpy as np
import torch


@dataclass
class DistillSample:
    episode_id: int
    seat: int
    deck_id: str
    packed_v9: dict
    teacher_probs: np.ndarray     # float16 [K]
    teacher_value: float
    outcome_z: float              # +1 / -1 / 0
    terminated: bool = True


@dataclass
class ValueV2Sample:
    episode_id: int
    seat: int
    deck_id: str
    phase: str                    # 'early' | 'mid' | 'late'
    packed_v9: dict
    win_target: float             # 1.0 win, 0.0 loss
    aux_targets: np.ndarray       # float32 [10]
    aux_masks: np.ndarray         # float32 [10]
    weight: float = 1.0


@dataclass
class ExItV2Sample:
    episode_id: int
    seat: int
    deck_id: str
    packed_v9: dict
    target_probs: np.ndarray      # float16 [K]
    prior_probs: np.ndarray       # float16 [K]
    search_value: float
    outcome_z: float
    searched: bool
    flipped: bool
    world_agreement: float
    q_margin: float
    tiebreak_flip: bool
    failed_branches: int = 0
    terminated: bool = True
    planned_choice_step: bool = False

from training.rl.cancel_guard import GuardedSession
from training.rl.encoding import Encoder
from training.rl.stage8 import load_checkpoint_network
from training.v2.encoding_v9 import EncoderV9
from training.v2.public_memory import PublicMemoryTracker


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V1_TEACHER = ROOT / 'models' / 'ppo-stage7-latest.pt'
DEFAULT_V1_VALUE = ROOT / 'models' / 'stage9-value-v3.pt'
DEFAULT_CUSTOM_DECK_FILE = ROOT / 'training' / 'configs' / 'stage7-decks-phase3.json'
DEFAULT_TIER = 'tier_b_224'

PRESET_11_DECKS = (
    'preset-fire',
    'preset-festival',
    'preset-dragapult',
    'preset-froslass',
    'preset-gholdengo',
    'preset-joltik',
    'preset-selfdestruct-dragapult',
    'preset-n-zoroark',
    'preset-gardevoir',
    'preset-raging-bolt',
    'preset-eevee-box',
)

SIM_SESSION_DEFAULTS = {
    'allow_concede': False,
    'merge_zero_cost_retreat': True,
    'loop_review_after': 3,
    'loop_stop_after': 8,
}


def resolve_device(spec: str = 'auto') -> str:
    if spec and spec != 'auto':
        return spec
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def resolve_amp_dtype(device: str):
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        return None
    if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def amp_autocast(device: str, amp_dtype):
    """Cross-version PyTorch 2.x AMP autocast context manager (no-op on CPU)."""
    if amp_dtype is None or not str(device).startswith('cuda'):
        return contextlib.nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda', dtype=amp_dtype)
    return torch.cuda.amp.autocast(dtype=amp_dtype)


def make_grad_scaler(amp_dtype):
    """Cross-version PyTorch 2.x GradScaler (enabled only for fp16 CUDA)."""
    enabled = (amp_dtype == torch.float16)
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def load_deck_pool(
    deck_spec: str = 'all19',
    *,
    custom_deck_file: Path | str | None = DEFAULT_CUSTOM_DECK_FILE,
) -> tuple[list[str], dict[str, object]]:
    """Return `(deck_ids, env_deck_specs)` supporting `'all11'`, `'all19'`, or comma-separated IDs.

    Preset IDs map to their string ID; custom decks map to their JSON dict `{'id','name','list'}`.
    """
    custom_map: dict[str, dict] = {}
    if custom_deck_file is not None and Path(custom_deck_file).exists():
        raw = json.loads(Path(custom_deck_file).read_text(encoding='utf-8'))
        for item in raw:
            if isinstance(item, dict) and item.get('id') and isinstance(item.get('list'), dict):
                custom_map[str(item['id'])] = item

    spec_norm = str(deck_spec or 'all19').strip().lower()
    if spec_norm == 'all11':
        ids = list(PRESET_11_DECKS)
    elif spec_norm == 'all19':
        ids = list(PRESET_11_DECKS) + sorted(custom_map.keys())
    else:
        ids = [p.strip() for p in str(deck_spec).split(',') if p.strip()]
        if not ids:
            raise ValueError(f'Empty deck specification: {deck_spec!r}')

    specs: dict[str, object] = {}
    for did in ids:
        if did in PRESET_11_DECKS or did.startswith('preset-'):
            specs[did] = did
        elif did in custom_map:
            specs[did] = custom_map[did]
        else:
            raise ValueError(f'Unknown deck ID {did!r} (not in preset-11 or {custom_deck_file})')
    return ids, specs


def load_v1_teacher(path: Path | str, catalog: dict, device: str = 'cpu'):
    """Load frozen v1 (`Encoder v8`) policy checkpoint for B1 distillation or league anchor."""
    v8_enc = Encoder(catalog, encoder_version=8)
    net, ckpt = load_checkpoint_network(Path(path), v8_enc, device)
    net.eval().requires_grad_(False)
    return net, v8_enc, ckpt


class _SessionMemoryEncoderProxy:
    """Binds a `PublicMemoryTracker` to `EncoderV9` for `GuardedSession` without touching `session.py`."""

    def __init__(self, encoder: EncoderV9, memory: PublicMemoryTracker):
        self._encoder = encoder
        self.memory = memory

    def encode(self, packet, controller=None, history=None, *, memory=None):
        return self._encoder.encode(
            packet, controller, history,
            memory=(self.memory if memory is None else memory),
        )

    def __getattr__(self, name):
        return getattr(self._encoder, name)

    def __deepcopy__(self, memo):
        return _SessionMemoryEncoderProxy(self._encoder, self.memory.snapshot())


class V2Session:
    """Unified `GuardedSession` + `PublicMemoryTracker` wrapper for all v2 pipelines."""

    def __init__(
        self,
        encoder: EncoderV9,
        seat: int,
        session_config: dict | None = None,
        *,
        own_deck_list: dict[str, int] | None = None,
    ):
        self.encoder = encoder
        self.seat = int(seat)
        self.memory = PublicMemoryTracker(self.seat, encoder.catalog, own_deck_list=own_deck_list)
        self._proxy = _SessionMemoryEncoderProxy(encoder, self.memory)
        self.session = GuardedSession(self._proxy, dict(session_config or SIM_SESSION_DEFAULTS))

    @property
    def history(self):
        return self.session.history

    @property
    def controller(self):
        return self.session.controller

    def observe(self, packet: dict) -> None:
        self.memory.observe(packet)

    def forced_request(self, packet: dict):
        self.memory.observe(packet)
        return self.session.forced_request(packet)

    def prepare(self, packet: dict):
        self.memory.observe(packet)
        return self.session.prepare(packet)

    def begin_step(self, packet, index, diagnostics, value, capture_trace=False):
        return self.session.begin_step(packet, index, diagnostics, value, capture_trace=capture_trace)

    def finish_step(self, packet, controller, token, selection, after, trace):
        out_pkt, out_tr = self.session.finish_step(packet, controller, token, selection, after, trace)
        self.memory.observe(out_pkt)
        return out_pkt, out_tr

    def result(self, packet: dict) -> None:
        self.session.result(packet)
        self.memory.observe(packet)


def compute_calibration_metrics(probs: np.ndarray, targets: np.ndarray, *, n_bins: int = 10) -> dict[str, float]:
    """Compute BCE, Brier, sign accuracy, Pearson correlation, and 10-bin ECE."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(targets, dtype=np.float64)
    if len(p) == 0:
        return {'n': 0, 'bce': 0.0, 'brier': 0.0, 'sign_acc': 0.0, 'corr': 0.0, 'ece': 0.0}
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    sign_acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    if np.std(p) > 1e-9 and np.std(y) > 1e-9:
        corr = float(np.corrcoef(p, y)[0, 1])
    else:
        corr = 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / len(p)) * abs(float(p[in_bin].mean()) - float(y[in_bin].mean()))
    return {
        'n': int(len(p)),
        'bce': round(bce, 5),
        'brier': round(brier, 5),
        'sign_acc': round(sign_acc, 5),
        'corr': round(corr, 5),
        'ece': round(float(ece), 5),
    }


def sample_deck_pair(rng: random.Random, deck_ids: list[str], *, mirror_prob: float = 0.25) -> tuple[str, str]:
    d0 = rng.choice(deck_ids)
    if len(deck_ids) == 1 or rng.random() < mirror_prob:
        return d0, d0
    d1 = rng.choice([d for d in deck_ids if d != d0])
    return d0, d1


def split_train_val_non_overlapping(
    samples: list,
    *,
    val_ratio: float = 0.10,
    seed: int = 0,
) -> tuple[list, list, dict]:
    """Split samples into strictly non-overlapping `(train, val, meta)` by `episode_id`.

    Never duplicates training samples into validation! If fewer than 2 distinct episodes
    exist (e.g. tiny smoke test), slices disjoint tail samples and explicitly flags
    `valSplitMode = 'intra_episode_non_overlapping'` & `valIndependentEpisodes = 0`.
    """
    if not samples:
        return [], [], {'valSplitMode': 'empty', 'valIndependentEpisodes': 0, 'trainEpisodes': 0}
    ep_ids = sorted({s.episode_id for s in samples})
    if len(ep_ids) >= 2:
        rng = random.Random(int(seed))
        rng.shuffle(ep_ids)
        n_val_eps = max(1, min(len(ep_ids) - 1, int(round(len(ep_ids) * val_ratio))))
        val_ep_set = set(ep_ids[:n_val_eps])
        train = [s for s in samples if s.episode_id not in val_ep_set]
        val = [s for s in samples if s.episode_id in val_ep_set]
        return train, val, {
            'valSplitMode': 'by_episode',
            'valIndependentEpisodes': len(val_ep_set),
            'trainEpisodes': len(ep_ids) - len(val_ep_set),
        }
    if len(samples) >= 2:
        n_val = max(1, min(len(samples) - 1, int(round(len(samples) * val_ratio))))
        return samples[:-n_val], samples[-n_val:], {
            'valSplitMode': 'intra_episode_non_overlapping',
            'valIndependentEpisodes': 0,
            'trainEpisodes': 1,
        }
    return list(samples), [], {
        'valSplitMode': 'no_val_available',
        'valIndependentEpisodes': 0,
        'trainEpisodes': len(ep_ids),
    }


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)
