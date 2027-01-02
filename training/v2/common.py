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
        mem = memo.get(id(self.memory))
        if mem is None:
            mem = self.memory.snapshot()
            memo[id(self.memory)] = mem
        out = _SessionMemoryEncoderProxy(self._encoder, mem)
        memo[id(self)] = out
        return out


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

    def __deepcopy__(self, memo):
        cls = self.__class__
        out = cls.__new__(cls)
        memo[id(self)] = out
        out.encoder = self.encoder
        out.seat = self.seat
        out.memory = self.memory.snapshot()
        memo[id(self.memory)] = out.memory
        out._proxy = _SessionMemoryEncoderProxy(self.encoder, out.memory)
        memo[id(self._proxy)] = out._proxy
        out.session = copy.deepcopy(self.session, memo)
        out.session.encoder = out._proxy
        return out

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
    # Track extreme overconfidence rate (|2p - 1| > 0.92, i.e. p < 0.04 or p > 0.96)
    extreme_rate = float(np.mean(np.abs(2.0 * p - 1.0) > 0.92))
    return {
        'n': int(len(p)),
        'bce': round(bce, 5),
        'brier': round(brier, 5),
        'sign_acc': round(sign_acc, 5),
        'corr': round(corr, 5),
        'ece': round(float(ece), 5),
        'extreme_rate': round(extreme_rate, 5),
    }


def parse_deck_weights(spec: str | dict | None, deck_ids: list[str]) -> dict[str, float] | None:
    """Parse deck weight spec (`'preset-gholdengo=2.0,preset-froslass=2.0'` or JSON path/dict).

    Unspecified decks in `deck_ids` default to weight `1.0`. Returns `None` if `spec` is empty.
    """
    if not spec:
        return None
    if isinstance(spec, dict):
        raw = {str(k): float(v) for k, v in spec.items()}
    else:
        s = str(spec).strip()
        if not s:
            return None
        p = Path(s)
        if p.exists() and p.is_file():
            raw = {str(k): float(v) for k, v in json.loads(p.read_text(encoding='utf-8')).items()}
        elif s.startswith('{'):
            raw = {str(k): float(v) for k, v in json.loads(s).items()}
        else:
            raw = {}
            for item in s.split(','):
                item = item.strip()
                if not item:
                    continue
                if '=' not in item:
                    raise ValueError(f'Invalid deck weight token {item!r} (expected deck_id=weight)')
                k, v = item.split('=', 1)
                raw[k.strip()] = float(v.strip())
    weights = {did: max(0.0, float(raw.get(did, 1.0))) for did in deck_ids}
    if sum(weights.values()) <= 0.0:
        raise ValueError(f'Deck weights sum to 0 for decks={deck_ids}')
    return weights


def sample_deck_pair(
    rng: random.Random,
    deck_ids: list[str],
    *,
    mirror_prob: float = 0.25,
    deck_weights: dict[str, float] | None = None,
) -> tuple[str, str]:
    if not deck_weights:
        d0 = rng.choice(deck_ids)
        if len(deck_ids) == 1 or rng.random() < mirror_prob:
            return d0, d0
        d1 = rng.choice([d for d in deck_ids if d != d0])
        return d0, d1
    w0 = [max(0.0, float(deck_weights.get(d, 1.0))) for d in deck_ids]
    d0 = rng.choices(deck_ids, weights=w0, k=1)[0]
    if len(deck_ids) == 1 or rng.random() < mirror_prob:
        return d0, d0
    others = [d for d in deck_ids if d != d0]
    w1 = [max(0.0, float(deck_weights.get(d, 1.0))) for d in others]
    if sum(w1) <= 0.0:
        d1 = rng.choice(others)
    else:
        d1 = rng.choices(others, weights=w1, k=1)[0]
    return d0, d1


_COLOR_WORDS_BY_SYM = {
    'R': '火能量',
    'W': '水能量',
    'G': '草能量',
    'L': '雷能量',
    'P': '超能量',
    'F': '斗能量',
    'D': '恶能量',
    'M': '钢能量',
}


def resolve_deck_spec_dict(deck_id: str, deck_specs: dict[str, object], catalog: dict) -> dict:
    """Resolve either a preset string ID or custom deck dict into a clean `{'id', 'name', 'list'}` copy."""
    spec = deck_specs.get(deck_id, deck_id)
    if isinstance(spec, dict) and isinstance(spec.get('list'), dict):
        return {
            'id': str(spec.get('id') or deck_id),
            'name': str(spec.get('name') or deck_id),
            'list': {str(k): int(v) for k, v in spec['list'].items() if int(v) > 0},
        }
    for d in (catalog.get('decks') or []):
        if isinstance(d, dict) and d.get('id') == deck_id and isinstance(d.get('list'), dict):
            return {
                'id': str(deck_id),
                'name': str(d.get('name') or deck_id),
                'list': {str(k): int(v) for k, v in d['list'].items() if int(v) > 0},
            }
    raise ValueError(f'Cannot resolve deck list for {deck_id!r} from deck_specs or catalog')


def validate_deck_list_py(deck_list: dict[str, int], cards_catalog: dict) -> tuple[bool, list[str]]:
    """Exact Python mirror of `validateDeck` in `dist/decks.js` (60 cards, <=4 by printed name, <=1 ACE, >=1 Basic)."""
    errors: list[str] = []
    if not isinstance(deck_list, dict) or not deck_list:
        return False, ['empty deck_list']
    total = 0
    ace_cnt = 0
    basic_pok_cnt = 0
    by_name: dict[str, int] = {}
    for k, n in deck_list.items():
        c = cards_catalog.get(k)
        if not isinstance(c, dict):
            errors.append(f'unknown card {k}')
            continue
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n > 60:
            errors.append(f'invalid count {k}={n}')
            continue
        total += n
        if c.get('ace'):
            ace_cnt += n
        if c.get('kind') == 'pokemon' and int(c.get('stage', 1) or 0) == 0:
            basic_pok_cnt += n
        if not (c.get('kind') == 'energy' and c.get('basic')):
            nm = str(c.get('name') or k)
            by_name[nm] = by_name.get(nm, 0) + n
    if total != 60:
        errors.append(f'total={total} != 60')
    for nm, cnt in by_name.items():
        if cnt > 4:
            errors.append(f'name {nm} count={cnt} > 4')
    if ace_cnt > 1:
        errors.append(f'ace={ace_cnt} > 1')
    if basic_pok_cnt < 1:
        errors.append('basic_pok < 1')
    return (len(errors) == 0), errors


def build_deck_jitter_pool(catalog: dict, all_deck_dicts: list[dict] | None = None) -> list[tuple[str, float]]:
    """Build a 100% generic cross-archetype staple/tech pool `(card_key, weight)` from `catalog` (0 card names!)."""
    cards = (catalog or {}).get('cards') or {}
    decks_src = list(all_deck_dicts) if all_deck_dicts else list((catalog or {}).get('decks') or [])
    deck_freq: dict[str, int] = {}
    for d in decks_src:
        dl = d.get('list') if isinstance(d, dict) else None
        if not isinstance(dl, dict):
            continue
        for k, n in dl.items():
            if int(n or 0) > 0 and k in cards:
                deck_freq[k] = deck_freq.get(k, 0) + 1

    pok_names = {
        str(c.get('name'))
        for c in cards.values()
        if isinstance(c, dict) and c.get('kind') == 'pokemon' and c.get('name') and len(str(c.get('name'))) >= 2
    }
    pre_evo_names = {
        str(c.get('from'))
        for c in cards.values()
        if isinstance(c, dict) and c.get('kind') == 'pokemon' and c.get('from')
    }

    pool: list[tuple[str, float]] = []
    for k, freq in sorted(deck_freq.items()):
        if freq < 2:
            continue
        c = cards.get(k)
        if not isinstance(c, dict) or c.get('ace'):
            continue
        kind = c.get('kind')
        if kind in ('supporter', 'item', 'tool', 'stadium'):
            txt = str(c.get('text') or '')
            # Exclude trainers locked to a specific Pokemon species name
            if any(nm in txt for nm in pok_names):
                continue
            pool.append((k, 1.0 + 0.6 * float(freq)))
        elif kind == 'pokemon' and int(c.get('stage', 1) or 0) == 0 and freq >= 3:
            nm = str(c.get('name') or k)
            if nm in pre_evo_names:
                continue
            pool.append((k, 0.6 + 0.35 * float(freq)))
    return pool


def mutate_deck_spec(
    base_spec: dict,
    catalog: dict,
    rng: random.Random,
    *,
    max_slots: int = 3,
    jitter_pool: list[tuple[str, float]] | None = None,
) -> dict:
    """Create a tournament-realistic, `validateDeck`-verified 1..`max_slots` card mutation of `base_spec`.

    Preserves core Pokemon evolution lines, ACE SPEC, 1-of tech pieces, and energy color compatibility
    so training sees realistic unknown-60-card opponent & own decklist variations without bricking engines.
    """
    cards = (catalog or {}).get('cards') or {}
    orig_list = {str(k): int(v) for k, v in (base_spec.get('list') or {}).items() if int(v) > 0}
    if max_slots <= 0 or not cards or not orig_list:
        return {'id': str(base_spec['id']), 'name': str(base_spec['name']), 'list': orig_list}

    pool = jitter_pool if jitter_pool is not None else build_deck_jitter_pool(catalog)
    if not pool:
        return {'id': str(base_spec['id']), 'name': str(base_spec['name']), 'list': orig_list}

    # Determine basic energy symbols actually played in this deck so color-specific cards stay compatible
    deck_energy_syms = {
        str((cards.get(k) or {}).get('energy'))
        for k, n in orig_list.items()
        if n > 0 and (cards.get(k) or {}).get('kind') == 'energy' and (cards.get(k) or {}).get('basic')
    }
    deck_energy_syms.discard('None')
    deck_energy_syms.discard('')

    compat_pool: list[tuple[str, float]] = []
    for k, w in pool:
        c = cards.get(k) or {}
        kind = c.get('kind')
        if kind in ('supporter', 'item', 'tool', 'stadium'):
            txt = str(c.get('text') or '')
            bad_color = any(
                c_word in txt and sym not in deck_energy_syms
                for sym, c_word in _COLOR_WORDS_BY_SYM.items()
            )
            if bad_color:
                continue
        elif kind == 'pokemon':
            bad_atk = False
            for atk in (c.get('attacks') or []):
                if not isinstance(atk, dict):
                    continue
                req_syms = {ch for ch in str(atk.get('cost') or '') if ch != 'C'}
                if req_syms and not req_syms.issubset(deck_energy_syms):
                    bad_atk = True
                    break
            if bad_atk and not isinstance(c.get('ability'), dict):
                continue
        compat_pool.append((k, w))

    if not compat_pool:
        return {'id': str(base_spec['id']), 'name': str(base_spec['name']), 'list': orig_list}

    cur_list = dict(orig_list)
    orig_basic_en_total = sum(
        n for k, n in orig_list.items()
        if (cards.get(k) or {}).get('kind') == 'energy' and (cards.get(k) or {}).get('basic')
    )
    trimmed_basic_en = 0
    trimmed_per_key: dict[str, int] = {}
    want_swaps = rng.randint(1, max(1, int(max_slots)))
    pool_keys = [x[0] for x in compat_pool]
    pool_weights = [x[1] for x in compat_pool]

    def _name_cnt(dl: dict[str, int], printed_nm: str) -> int:
        return sum(
            cnt for ck, cnt in dl.items()
            if cnt > 0 and str((cards.get(ck) or {}).get('name') or ck) == printed_nm
        )

    for _ in range(want_swaps):
        removable: list[str] = []
        for k, cnt in cur_list.items():
            if cnt < 2 or trimmed_per_key.get(k, 0) >= 1:
                continue
            c = cards.get(k) or {}
            if c.get('ace'):
                continue
            ckind = c.get('kind')
            if ckind in ('supporter', 'item', 'tool', 'stadium'):
                # Keep Stage-2 skip items (`candy`) untouched so Stage-2 decks never brick
                txt = str(c.get('text') or '')
                if ckind == 'item' and ('2阶进化' in txt and '跳过' in txt):
                    continue
                removable.append(k)
            elif ckind == 'energy' and c.get('basic'):
                if orig_basic_en_total >= 8 and trimmed_basic_en < 1 and cnt >= 3:
                    removable.append(k)
        if not removable:
            break
        drop_k = rng.choice(removable)
        drop_nm = str((cards.get(drop_k) or {}).get('name') or drop_k)

        added_ok = False
        for _try in range(12):
            add_k = rng.choices(pool_keys, weights=pool_weights, k=1)[0]
            if add_k == drop_k:
                continue
            add_c = cards.get(add_k) or {}
            add_nm = str(add_c.get('name') or add_k)
            if add_nm == drop_nm or add_c.get('ace'):
                continue
            if _name_cnt(cur_list, add_nm) >= 4:
                continue
            cur_list[drop_k] -= 1
            if cur_list[drop_k] <= 0:
                del cur_list[drop_k]
            cur_list[add_k] = cur_list.get(add_k, 0) + 1
            trimmed_per_key[drop_k] = trimmed_per_key.get(drop_k, 0) + 1
            if (cards.get(drop_k) or {}).get('kind') == 'energy' and (cards.get(drop_k) or {}).get('basic'):
                trimmed_basic_en += 1
            added_ok = True
            break
        if not added_ok:
            continue

    ok, _errs = validate_deck_list_py(cur_list, cards)
    if not ok:
        return {'id': str(base_spec['id']), 'name': str(base_spec['name']), 'list': orig_list}
    return {
        'id': str(base_spec['id']),
        'name': str(base_spec['name']),
        'list': cur_list,
    }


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
