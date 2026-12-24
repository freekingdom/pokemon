"""Self-play opponent pool, mixed-opponent rollout collector, and head-to-head evaluation.

Kept outside the hashed encoder modules so encoderCode and layoutFingerprint
remain strictly unchanged and fully compatible with existing v5 checkpoints.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import torch
from .behavior import summarize_behavior
from .checkpoint import atomic_json
from .deck_variants import resolve_match_decks
from .encoding import DECK_IDS
from .evaluation import summarize
from .architectures import build_policy_network
from .ppo import Transition, finish_trajectory
from .retreat_ablation import summarize_retreats
from .rollout import episode_seed, lineup
from .session import PolicySession, policy_decisions
from .traces import public_snapshot

OPPONENT_KINDS = ('self_play', 'teacher', 'fallback', 'random')
DEFAULT_SELF_PLAY_MIX = {'self_play': 0.5, 'fallback': 0.4, 'random': 0.1}


def parse_opponent_mix(value):
    if value is None:
        return None
    if isinstance(value, str):
        parsed = {}
        for part in value.split(','):
            item = part.strip()
            if not item:
                continue
            if '=' not in item:
                raise ValueError(f'Invalid opponent-mix entry: {item!r} (expected kind=weight)')
            key, raw = item.split('=', 1)
            key = key.strip()
            if key not in OPPONENT_KINDS:
                raise ValueError(f'Unknown opponent kind {key!r}; expected one of {OPPONENT_KINDS}')
            parsed[key] = float(raw.strip())
        value = parsed
    if not isinstance(value, dict) or not value:
        raise ValueError('opponent_mix must be a non-empty mapping')
    unknown = set(value) - set(OPPONENT_KINDS)
    if unknown:
        raise ValueError(f'Unknown opponent_mix keys: {sorted(unknown)}')
    weights = {k: float(value.get(k, 0.0)) for k in OPPONENT_KINDS}
    if any(w < 0 for w in weights.values()):
        raise ValueError('opponent_mix weights must be non-negative')
    total = sum(weights.values())
    if total <= 0:
        raise ValueError('opponent_mix weights must sum to a positive number')
    return {k: weights[k] / total for k in OPPONENT_KINDS}


def scheduled_opponent(case_cycle, mix):
    """Deterministic largest-remainder schedule matching normalized mix weights.

    Called independently for each of the 8 (deck, seat, first) cases so every
    case receives the exact opponent ratio without ordering bias.
    """
    counts = {k: 0 for k in OPPONENT_KINDS}
    chosen = 'fallback'
    for step in range(1, case_cycle + 2):
        chosen = max(
            OPPONENT_KINDS,
            key=lambda k: (mix[k] * step - counts[k], mix[k]) if mix[k] > 0 else (-1e9, -1.0),
        )
        counts[chosen] += 1
    return chosen


def parse_decks(value, valid_decks=None):
    if value is None:
        return DECK_IDS
    if isinstance(value, str):
        parts = [item.strip() for item in value.split(',') if item.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
        if len(parts) != len(value):
            raise ValueError('decks must contain only non-empty string deck IDs')
    else:
        raise ValueError('decks must be a comma-separated string or sequence of deck IDs')
    if len(parts) < 2 or len(set(parts)) != len(parts):
        raise ValueError(f'decks must contain at least 2 unique deck IDs; got {parts!r}')
    if valid_decks is not None:
        valid_set = set(valid_decks)
        unknown = [d for d in parts if d not in valid_set]
        if unknown:
            raise ValueError(f'Unknown deck IDs {unknown}; valid decks: {sorted(valid_set)}')
    return tuple(parts)


def parse_learner_decks(value, decks):
    deck_ids = parse_decks(decks)
    if value is None:
        return deck_ids
    if isinstance(value, str):
        parts = [item.strip() for item in value.split(',') if item.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
        if len(parts) != len(value):
            raise ValueError('learner_decks must contain only non-empty string deck IDs')
    else:
        raise ValueError('learner_decks must be a comma-separated string or sequence of deck IDs')
    if not parts or len(set(parts)) != len(parts):
        raise ValueError(f'learner_decks must contain at least 1 unique deck ID; got {parts!r}')
    valid_set = set(deck_ids)
    unknown = [d for d in parts if d not in valid_set]
    if unknown:
        raise ValueError(f'learner_decks {unknown} must be a subset of decks {list(deck_ids)}')
    return tuple(parts)


def resolve_mirror_ratio(include_mirrors=False, mirror_ratio=None):
    if mirror_ratio is not None:
        if isinstance(mirror_ratio, bool) or type(mirror_ratio) not in (int, float) or not 0.0 <= float(mirror_ratio) <= 1.0:
            raise ValueError('mirror_ratio must be a number in [0, 1]')
        return float(mirror_ratio)
    return 0.5 if include_mirrors else 0.0


def mirror_block_slot(block, ratio):
    """Deterministic mirror schedule returning (is_mirror, sub_cycle) with zero harmonic aliasing."""
    if ratio <= 0.0:
        return False, block
    if ratio >= 1.0:
        return True, block
    before = int(math.floor(block * ratio + 1e-12))
    after = int(math.floor((block + 1) * ratio + 1e-12))
    is_mirror = after > before
    return is_mirror, (before if is_mirror else (block - before))


def mixed_lineup(
    index,
    seed,
    mix,
    evaluation=False,
    *,
    include_mirrors=False,
    mirror_ratio=None,
    decks=None,
    learner_decks=None,
):
    deck_ids = parse_decks(decks) if decks is not None else DECK_IDS
    ld_ids = parse_learner_decks(learner_decks, deck_ids) if learner_decks is not None else deck_ids
    ratio = resolve_mirror_ratio(include_mirrors, mirror_ratio)
    if deck_ids == DECK_IDS and ld_ids == deck_ids:
        if ratio <= 0.0:
            base = lineup(index, seed, evaluation=evaluation, opponent='fallback')
            base['opponent'] = scheduled_opponent(index // 8, mix)
            base['isMirror'] = False
            return base
        # Each 8-episode block balances 2 learner_decks x 2 seats x 2 first;
        # cross and mirror blocks track their own sub_cycle so both receive the exact opponent mix.
        learner_deck = index % 2
        learner_seat = (index // 2) % 2
        first = (index // 4) % 2
        is_mirror, sub_cycle = mirror_block_slot(index // 8, ratio)
        opp_deck = learner_deck if is_mirror else (1 - learner_deck)
        pair = [deck_ids[opp_deck], deck_ids[opp_deck]]
        pair[learner_seat] = deck_ids[learner_deck]
        return {
            'seed': episode_seed(seed, index, evaluation),
            'decks': pair,
            'first': first,
            'learner': learner_seat,
            'opponent': scheduled_opponent(sub_cycle, mix),
            'isMirror': is_mirror,
        }
    if ld_ids == deck_ids:
        n = len(deck_ids)
        unit = 4 * n
        block = index // unit
        rem = index % unit
        d_idx = rem % n
        learner_seat = (rem // n) % 2
        first = (rem // (2 * n)) % 2
        is_mirror, sub_cycle = mirror_block_slot(block, ratio)
        learner_deck_id = deck_ids[d_idx]
        if is_mirror:
            opp_deck_id = learner_deck_id
            opp_cycle = sub_cycle
        else:
            opp_offset = (sub_cycle % (n - 1)) + 1
            opp_deck_id = deck_ids[(d_idx + opp_offset) % n]
            opp_cycle = sub_cycle // (n - 1)
    else:
        k = len(ld_ids)
        unit = 4 * k
        block = index // unit
        rem = index % unit
        d_idx = rem % k
        learner_seat = (rem // k) % 2
        first = (rem // (2 * k)) % 2
        is_mirror, sub_cycle = mirror_block_slot(block, ratio)
        learner_deck_id = ld_ids[d_idx]
        if is_mirror:
            opp_deck_id = learner_deck_id
            opp_cycle = sub_cycle
        else:
            cross_opps = [d for d in deck_ids if d != learner_deck_id]
            m = len(cross_opps)
            opp_deck_id = cross_opps[sub_cycle % m]
            opp_cycle = sub_cycle // m
    pair = [opp_deck_id, opp_deck_id]
    pair[learner_seat] = learner_deck_id
    return {
        'seed': episode_seed(seed, index, evaluation),
        'decks': pair,
        'first': first,
        'learner': learner_seat,
        'opponent': scheduled_opponent(opp_cycle, mix),
        'isMirror': is_mirror,
    }


def _state_dict_sha256(state_dict):
    h = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode('utf8'))
        h.update(str(tensor.dtype).encode('utf8'))
        h.update(str(tuple(tensor.shape)).encode('utf8'))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def _atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _encode_rng_state(state):
    version, mt, gauss = state
    return [version, list(mt), gauss]


def _decode_rng_state(encoded):
    version, mt, gauss = encoded
    return (int(version), tuple(int(x) for x in mt), gauss)


class OpponentPool:
    """Frozen historical checkpoints plus an always-kept anchor snapshot."""

    def __init__(self, encoder, config, *, device='cpu', max_size=8, latest_prob=0.5, deterministic=False):
        if max_size < 1:
            raise ValueError('self_play_pool_size must be at least 1')
        if not 0.0 <= latest_prob <= 1.0:
            raise ValueError('self_play_latest_prob must be in [0, 1]')
        self.encoder = encoder
        self.config = dict(config)
        self.device = device
        self.max_size = int(max_size)
        self.latest_prob = float(latest_prob)
        self.deterministic = bool(deterministic)
        self.anchor = None  # (label, frozen PolicyNetwork)
        self.anchor_meta = None  # {'label', 'file', 'sha256'}
        self.snapshots = []  # list of (label, frozen PolicyNetwork), newest last
        self.snapshot_metas = []  # parallel list of {'label', 'file', 'sha256'}
        self._snapshot_seq = 0

    def _clone_model(self, state_dict):
        net = build_policy_network(self.encoder, self.config).to(self.device)
        net.load_state_dict(copy.deepcopy(state_dict), strict=True)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)
        return net

    @property
    def anchor_sha256(self):
        return self.anchor_meta['sha256'] if self.anchor_meta else None

    def set_anchor(self, state_dict, label='anchor'):
        cloned = self._clone_model(state_dict)
        self.anchor = (label, cloned)
        self.anchor_meta = {'label': label, 'file': 'anchor.pt', 'sha256': _state_dict_sha256(cloned.state_dict())}

    def add_snapshot(self, state_dict, label):
        if self.anchor is None:
            self.set_anchor(state_dict, label=label)
            return
        cloned = self._clone_model(state_dict)
        self._snapshot_seq += 1
        safe = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(label)) or 'snap'
        meta = {
            'label': label,
            'file': f'snap-{self._snapshot_seq:05d}-{safe}.pt',
            'sha256': _state_dict_sha256(cloned.state_dict()),
        }
        self.snapshots.append((label, cloned))
        self.snapshot_metas.append(meta)
        limit = max(0, self.max_size - 1)
        if limit == 0:
            self.snapshots.clear()
            self.snapshot_metas.clear()
        elif len(self.snapshots) > limit:
            self.snapshots = self.snapshots[-limit:]
            self.snapshot_metas = self.snapshot_metas[-limit:]

    def entries(self):
        items = []
        if self.anchor is not None:
            items.append(self.anchor)
        items.extend(self.snapshots)
        return items

    def sample(self, rng):
        items = self.entries()
        if not items:
            raise RuntimeError('OpponentPool is empty; call add_snapshot or set_anchor first')
        if len(items) == 1:
            return items[0]
        if rng.random() < self.latest_prob:
            return items[-1]
        return rng.choice(items[:-1])

    def referenced_files(self):
        files = set()
        if self.anchor_meta is not None:
            files.add(self.anchor_meta['file'])
        for meta in self.snapshot_metas:
            files.add(meta['file'])
        return files

    def export_state(self, directory, collector_rng_state=None, *, steps=None, updates=None, write_manifest=True):
        """Write any new weight files to directory and return a version-bound state dict."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.anchor is not None and self.anchor_meta is not None:
            anchor_file = directory / self.anchor_meta['file']
            if not anchor_file.exists():
                cpu_sd = {k: v.detach().cpu() for k, v in self.anchor[1].state_dict().items()}
                _atomic_torch_save(anchor_file, {'model': cpu_sd, 'sha256': self.anchor_meta['sha256']})
        for (_, net), meta in zip(self.snapshots, self.snapshot_metas):
            snap_file = directory / meta['file']
            if not snap_file.exists():
                cpu_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                _atomic_torch_save(snap_file, {'model': cpu_sd, 'sha256': meta['sha256']})
        state = {
            'version': 1,
            'steps': steps,
            'updates': updates,
            'maxSize': self.max_size,
            'latestProb': self.latest_prob,
            'deterministic': self.deterministic,
            'anchor': dict(self.anchor_meta) if self.anchor_meta else None,
            'snapshots': [dict(meta) for meta in self.snapshot_metas],
            'snapshotSeq': self._snapshot_seq,
            'collectorRngState': _encode_rng_state(collector_rng_state) if collector_rng_state is not None else None,
        }
        if write_manifest:
            atomic_json(directory / 'pool_state.json', state)
        return state

    def save_state(self, directory, collector_rng_state=None, *, steps=None, updates=None, keep_files=None):
        directory = Path(directory)
        state = self.export_state(
            directory, collector_rng_state, steps=steps, updates=updates, write_manifest=True
        )
        protected = set(keep_files or ()) | self.referenced_files()
        self.prune_unreferenced(directory, protected)
        return state

    @staticmethod
    def prune_unreferenced(directory, protected_files):
        directory = Path(directory)
        if not directory.is_dir():
            return
        protected = set(protected_files)
        for existing in directory.glob('*.pt'):
            if existing.name not in protected:
                try:
                    existing.unlink()
                except OSError:
                    pass

    def load_state_data(
        self,
        directory,
        data,
        *,
        expected_anchor_sha256=None,
        expected_steps=None,
        expected_updates=None,
    ):
        directory = Path(directory)
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('Unsupported or missing self-play pool state version')
        if expected_steps is not None and data.get('steps') != expected_steps:
            raise ValueError(
                f"Self-play pool steps ({data.get('steps')}) do not match checkpoint steps ({expected_steps})"
            )
        if expected_updates is not None and data.get('updates') != expected_updates:
            raise ValueError(
                f"Self-play pool updates ({data.get('updates')}) do not match checkpoint updates ({expected_updates})"
            )
        anchor_meta = data.get('anchor')
        if not anchor_meta:
            raise ValueError('Self-play pool state missing anchor entry')
        if expected_anchor_sha256 and anchor_meta.get('sha256') != expected_anchor_sha256:
            raise ValueError('Self-play anchor identity mismatch on resume')
        anchor_path = directory / anchor_meta['file']
        if not anchor_path.is_file():
            raise ValueError(f"Self-play anchor file missing: {anchor_meta['file']}")
        anchor_payload = torch.load(anchor_path, map_location='cpu', weights_only=True)
        anchor_net = self._clone_model(anchor_payload['model'])
        actual_anchor_sha = _state_dict_sha256(anchor_net.state_dict())
        if actual_anchor_sha != anchor_meta.get('sha256'):
            raise ValueError('Self-play anchor weights checksum mismatch')
        if expected_anchor_sha256 and actual_anchor_sha != expected_anchor_sha256:
            raise ValueError('Self-play anchor weights do not match manifest anchor identity')

        snapshots = []
        snapshot_metas = []
        for meta in data.get('snapshots', []):
            snap_path = directory / meta['file']
            if not snap_path.is_file():
                raise ValueError(f"Self-play snapshot file missing: {meta['file']}")
            snap_payload = torch.load(snap_path, map_location='cpu', weights_only=True)
            snap_net = self._clone_model(snap_payload['model'])
            if _state_dict_sha256(snap_net.state_dict()) != meta.get('sha256'):
                raise ValueError(f"Self-play snapshot checksum mismatch: {meta['file']}")
            snapshots.append((meta['label'], snap_net))
            snapshot_metas.append(dict(meta))

        self.anchor = (anchor_meta['label'], anchor_net)
        self.anchor_meta = dict(anchor_meta)
        self.snapshots = snapshots
        self.snapshot_metas = snapshot_metas
        self._snapshot_seq = int(data.get('snapshotSeq', len(snapshots)))
        raw_rng = data.get('collectorRngState')
        return _decode_rng_state(raw_rng) if raw_rng is not None else None

    def load_state(self, directory, *, expected_anchor_sha256=None, expected_steps=None, expected_updates=None):
        directory = Path(directory)
        state_path = directory / 'pool_state.json'
        if not state_path.is_file():
            raise ValueError('Saved self-play pool state not found; cannot faithfully resume opponent pool')
        data = json.loads(state_path.read_text(encoding='utf8'))
        return self.load_state_data(
            directory,
            data,
            expected_anchor_sha256=expected_anchor_sha256,
            expected_steps=expected_steps,
            expected_updates=expected_updates,
        )


class SelfPlayCollector:
    """Mixed-opponent collector supporting Self-Play pool + Universal Teacher + Fallback + Random."""

    def __init__(
        self,
        env,
        encoder,
        model,
        config,
        pool,
        device='cpu',
        episode_index=0,
        *,
        session_factory=PolicySession,
        teacher=None,
        curriculum=None, reference=None,
    ):
        self.env = env
        self.encoder = encoder
        self.model = model
        self.config = config
        self.pool = pool
        self.device = device
        self.episode_index = episode_index
        self.session_factory = session_factory
        self.teacher = teacher
        self.curriculum = curriculum
        self.reference = reference
        self.decks = parse_decks(config.get('decks'))
        self.learner_decks = parse_learner_decks(config.get('learner_decks'), self.decks)
        self.mirror_ratio = resolve_mirror_ratio(config.get('include_mirrors', False), config.get('mirror_ratio'))
        self.include_mirrors = self.mirror_ratio > 0.0
        self.mix = parse_opponent_mix(config.get('opponent_mix') or DEFAULT_SELF_PLAY_MIX)
        self.variant_ratio = float(config.get('variant_ratio', 0.0) or 0.0)
        self.variant_edits = int(config.get('variant_edits', 6) or 6)
        if self.mix.get('teacher', 0.0) > 0 and self.teacher is None:
            raise ValueError('teacher client is required when opponent_mix includes teacher')
        self.rng = random.Random(int(config['seed']) ^ 0x5F3759DF ^ int(episode_index))

    def new_slot(self, env_id):
        ep_idx = self.episode_index
        self.episode_index += 1
        if self.curriculum is not None:
            spec, env_decks, var_meta = self.curriculum.match(ep_idx, self.mix)
        else:
            spec = mixed_lineup(
                ep_idx, self.config['seed'], self.mix,
                mirror_ratio=self.mirror_ratio, decks=self.decks, learner_decks=self.learner_decks,
            )
            env_decks, var_meta = resolve_match_decks(
                spec['decks'],
                self.encoder.catalog,
                seed=self.config['seed'],
                episode_index=ep_idx,
                variant_ratio=self.variant_ratio,
                max_edits=self.variant_edits,
            )
        packet = self.env.reset(seed=spec['seed'], decks=env_decks, first=spec['first'], env_id=env_id)
        opp_model, opp_label, opp_session = None, spec['opponent'], None
        if spec['opponent'] == 'self_play':
            opp_deck = spec['decks'][1 - spec['learner']]
            if spec.get('reference'):
                opp_label, opp_model = self.reference
            elif opp_deck not in self.learner_decks and self.pool.anchor is not None:
                # Learner snapshots never train on decks outside learner_decks;
                # use the frozen multi-deck anchor so cross-deck self_play opponents stay intact.
                opp_label, opp_model = self.pool.anchor
            else:
                opp_label, opp_model = self.pool.sample(self.rng)
            opp_label = f'self_play:{opp_label}'
            opp_session = self.session_factory(self.encoder, self.config)
        return {
            'packet': packet,
            'spec': spec,
            'variant_meta': var_meta,
            'session': self.session_factory(self.encoder, self.config),
            'opponent_model': opp_model,
            'opponent_label': opp_label,
            'opponent_session': opp_session,
            'records': [],
            'policy_steps': 0,
            'conceded': False,
            'learner_looped': False,
            'opponent_looped': False,
        }

    def collect(self, target_steps, *, evaluation_games=None):
        evaluating = evaluation_games is not None
        first_batch = min(self.config['envs'], evaluation_games) if evaluating else self.config['envs']
        slots = {i: self.new_slot(i) for i in range(first_batch)}
        settled, episodes = [], []
        attempted, engine_steps = 0, 0
        self.model.eval()

        while slots:
            learner_rows = []
            opponent_groups = {}  # id(model) -> (model, [(env_id, encoded)])
            baseline_requests = []
            teacher_requests = []
            step_requests = []

            for env_id, slot in list(slots.items()):
                p = slot['packet']
                session = slot['session']
                if p['player'] != slot['spec']['learner']:
                    if slot['spec']['opponent'] == 'teacher':
                        teacher_requests.append((env_id, p))
                    elif slot['spec']['opponent'] != 'self_play':
                        baseline_requests.append((env_id, slot['spec']['opponent']))
                    else:
                        opp_session = slot['opponent_session']
                        forced = opp_session.forced_request(p)
                        if forced is not None:
                            step_requests.append((env_id, forced, None, None))
                            continue
                        encoded, feedback = opp_session.prepare(p)
                        if feedback['stop']:
                            slot['opponent_looped'] = True
                            slot['packet'] = self.env.truncate('policy_loop', env_id=env_id)
                            session.result(slot['packet'])
                            opp_session.result(slot['packet'])
                        else:
                            opp_model = slot['opponent_model']
                            bucket = opponent_groups.setdefault(id(opp_model), (opp_model, []))
                            bucket[1].append((env_id, encoded))
                else:
                    forced = session.forced_request(p)
                    if forced is not None:
                        step_requests.append((env_id, forced, None, None))
                        continue
                    encoded, feedback = session.prepare(p)
                    if feedback['penalty'] and slot['records']:
                        slot['records'][-1].reward += feedback['penalty']
                    if feedback['stop']:
                        slot['learner_looped'] = True
                        slot['packet'] = self.env.truncate('policy_loop', env_id=env_id)
                        session.result(slot['packet'])
                        if slot['opponent_session'] is not None:
                            slot['opponent_session'].result(slot['packet'])
                    else:
                        learner_rows.append((env_id, encoded))

            if baseline_requests:
                if hasattr(self.env, 'baseline_many') and len(baseline_requests) > 1:
                    selections = self.env.baseline_many(baseline_requests)
                else:
                    selections = {env_id: self.env.baseline(kind, env_id=env_id) for env_id, kind in baseline_requests}
                for env_id, _ in baseline_requests:
                    step_requests.append((env_id, selections[env_id], None, None))

            if teacher_requests:
                if hasattr(self.teacher, 'decide_many') and len(teacher_requests) > 1:
                    selections = self.teacher.decide_many(teacher_requests)
                else:
                    selections = {env_id: self.teacher.decide(pkt) for env_id, pkt in teacher_requests}
                for env_id, _ in teacher_requests:
                    step_requests.append((env_id, selections[env_id], None, None))

            if opponent_groups:
                for opp_model, rows in opponent_groups.values():
                    actions, _, values, details = policy_decisions(
                        opp_model,
                        [encoded for _, encoded in rows],
                        self.device,
                        deterministic=self.pool.deterministic,
                        top_k=-1,
                    )
                    for (env_id, _), action, value, diag in zip(rows, actions, values, details):
                        slot = slots[env_id]
                        p = slot['packet']
                        opp_session = slot['opponent_session']
                        controller, token, selection, trace = opp_session.begin_step(
                            p, action, diag, value, capture_trace=False
                        )
                        if selection is None:
                            opp_session.finish_step(p, controller, token, None, p, trace)
                        else:
                            step_requests.append(
                                (env_id, selection, None, (p, controller, token, selection, trace))
                            )

            if learner_rows:
                actions, logps, values, details = policy_decisions(
                    self.model, [encoded for _, encoded in learner_rows], self.device, deterministic=evaluating, top_k=-1
                )
                for (env_id, encoded), action, logp, value, diag in zip(
                    learner_rows, actions, logps, values, details
                ):
                    slot = slots[env_id]
                    p = slot['packet']
                    session = slot['session']
                    d = p['decision']
                    tx = d['id'] if d['kind'] == 'action' else p['info'].get('engineActionId', d['id'])
                    row = Transition(encoded, action, logp, value, tx)
                    if not evaluating:
                        slot['records'].append(row)
                    slot['policy_steps'] += 1
                    attempted += 1
                    if d['kind'] == 'action' and d['candidates'][action]['action']['type'] == 'concede':
                        slot['conceded'] = True
                    controller, token, selection, trace = session.begin_step(
                        p, action, diag, value, capture_trace=False
                    )
                    row.token_kind = token.kind
                    if selection is None:
                        slot['packet'], trace = session.finish_step(p, controller, token, None, p, trace)
                        row.outcome = trace['outcome']
                    else:
                        step_requests.append(
                            (env_id, selection, (p, controller, token, selection, trace, row), None)
                        )

            if step_requests:
                step_pairs = [(env_id, sel) for env_id, sel, _, _ in step_requests]
                if hasattr(self.env, 'step_many') and len(step_pairs) > 1:
                    packets = self.env.step_many(step_pairs)
                else:
                    packets = {env_id: self.env.step(sel, env_id=env_id) for env_id, sel in step_pairs}
                for env_id, _, learner_pending, opp_pending in step_requests:
                    slot = slots[env_id]
                    after = packets[env_id]
                    engine_steps += 1
                    if learner_pending is not None:
                        p, controller, token, selection, trace, row = learner_pending
                        slot['packet'], trace = slot['session'].finish_step(p, controller, token, selection, after, trace)
                        row.outcome = trace['outcome']
                        if slot['opponent_session'] is not None:
                            slot['opponent_session'].result(slot['packet'])
                    elif opp_pending is not None:
                        p, controller, token, selection, trace = opp_pending
                        slot['packet'], _ = slot['opponent_session'].finish_step(
                            p, controller, token, selection, after, trace
                        )
                        slot['session'].result(slot['packet'])
                    else:
                        slot['packet'] = after
                        slot['session'].result(after)
                        if slot['opponent_session'] is not None:
                            slot['opponent_session'].result(after)

            for env_id, slot in list(slots.items()):
                p = slot['packet']
                records = slot['records']
                session = slot['session']
                result = p['info'].get('lastActionResult')
                if result:
                    for row in reversed(records):
                        if row.transaction_id != result['id']:
                            break
                        row.outcome = result['status']
                        row.reward += session.history.cancel_feedback.pop(result['id'], 0.0)
                if p['decision'] is not None:
                    continue
                spec = slot['spec']
                learner = spec['learner']
                loop = slot['learner_looped']
                discarded = 0
                kept_loop = 0
                transaction = p['info'].get('engineActionId')
                if p['info'].get('interruptedAction'):
                    if loop:
                        for row in records:
                            if row.transaction_id == transaction:
                                row.outcome = 'loop_interrupted'
                                kept_loop += 1
                    else:
                        filtered = [row for row in records if row.transaction_id != transaction]
                        discarded = len(records) - len(filtered)
                        records = filtered
                terminal_reward = (
                    p['rewards'][learner]
                    if p['terminated']
                    else self.config['loop_failure_return']
                    if loop
                    else 0.0
                )
                if evaluating or p['terminated'] or loop:
                    bootstrap = 0.0
                else:
                    final = self.env.final_view(learner, env_id=env_id)
                    encoded = session.external_bootstrap(
                        final, transaction if p['info'].get('interruptedAction') else None
                    )
                    bootstrap = self.model.values([encoded], self.device)[0]
                if not evaluating:
                    settled.extend(finish_trajectory(
                        records,
                        terminal_reward,
                        bootstrap,
                        self.config['gamma'],
                        self.config['gae_lambda'],
                        policy_loop=loop,
                        cancel_credit=self.config.get('cancel_credit_mode', 'joint'),
                    ))
                var_meta = slot.get('variant_meta') or {'variantsUsed': [False, False], 'fingerprints': [None, None]}
                episodes.append({
                    **({'sampleGroup': spec['sampleGroup']} if 'sampleGroup' in spec else {}),
                    'learnerDeck': spec['decks'][learner],
                    'opponentDeck': spec['decks'][1 - learner],
                    'learnerVariant': bool(var_meta['variantsUsed'][learner]),
                    'opponentVariant': bool(var_meta['variantsUsed'][1 - learner]),
                    'learnerDeckFingerprint': var_meta['fingerprints'][learner],
                    'opponentDeckFingerprint': var_meta['fingerprints'][1 - learner],
                    'isMirror': bool(spec.get('isMirror', spec['decks'][0] == spec['decks'][1])),
                    'learnerSeat': learner,
                    'first': spec['first'],
                    'seed': spec['seed'],
                    'opponent': spec['opponent'],
                    'opponentLabel': slot['opponent_label'],
                    'opponentLooped': slot['opponent_looped'],
                    'winner': p['info']['winner'],
                    'terminated': p['terminated'],
                    'truncated': p['truncated'],
                    'reward': p['rewards'][learner],
                    'terminalLearningReward': terminal_reward,
                    'appliedLoopPenalty': sum(r.reward for r in records),
                    'bootstrapValue': bootstrap,
                    'feedbackMode': 'game_terminal' if p['terminated'] else 'loop_failure' if loop else 'external_bootstrap',
                    'engineSteps': p['steps'],
                    'policySteps': slot['policy_steps'],
                    'discardedInterruptedSteps': discarded,
                    'retainedLoopInterruptedSteps': kept_loop,
                    'learnerConceded': slot['conceded'],
                    'reason': 'opponent_policy_loop' if slot['opponent_looped'] and not loop else p['info']['reason'],
                    **session.summary(),
                })
                more = self.episode_index < evaluation_games if evaluating else len(settled) < target_steps
                if more:
                    slots[env_id] = self.new_slot(env_id)
                else:
                    del slots[env_id]
            if not evaluating and attempted + engine_steps > max(target_steps * 100, self.config['envs'] * self.config['max_steps'] * 100):
                raise RuntimeError('Unable to collect settled policy data within the sampling limit')
        return settled, episodes


def summarize_by_opponent(episodes):
    groups = {}
    for kind in OPPONENT_KINDS:
        rows = [e for e in episodes if e.get('opponent') == kind]
        if rows:
            groups[kind] = {
                'games': len(rows),
                'completed': sum(1 for r in rows if r['terminated']),
                'wins': sum(1 for r in rows if r['terminated'] and r['winner'] == r['learnerSeat']),
                'winRateCompleted': (
                    sum(1 for r in rows if r['terminated'] and r['winner'] == r['learnerSeat'])
                    / max(1, sum(1 for r in rows if r['terminated']))
                    if any(r['terminated'] for r in rows)
                    else None
                ),
                'policyLoops': sum(1 for r in rows if r.get('reason') == 'policy_loop'),
            }
    return groups


def eval_lineup(index, seed, *, opponent, include_mirrors=False, decks=None, learner_decks=None):
    deck_ids = parse_decks(decks) if decks is not None else DECK_IDS
    ld_ids = parse_learner_decks(learner_decks, deck_ids) if learner_decks is not None else deck_ids
    if deck_ids == DECK_IDS and ld_ids == deck_ids:
        if not include_mirrors:
            base = lineup(index, seed, evaluation=True, opponent=opponent)
            base['isMirror'] = False
            return base
        learner_deck = index % 2
        learner_seat = (index // 2) % 2
        first = (index // 4) % 2
        mirror = (index // 8) % 2
        opp_deck = learner_deck if mirror else (1 - learner_deck)
        pair = [deck_ids[opp_deck], deck_ids[opp_deck]]
        pair[learner_seat] = deck_ids[learner_deck]
        return {
            'seed': episode_seed(seed, index, evaluation=True),
            'decks': pair,
            'first': first,
            'learner': learner_seat,
            'opponent': opponent,
            'isMirror': bool(mirror),
        }
    pairs = [(d0, d1) for d0 in ld_ids for d1 in deck_ids if d0 != d1]
    if include_mirrors:
        pairs.extend((d, d) for d in ld_ids)
    m = len(pairs)
    pair_idx = index % m
    learner_seat = (index // m) % 2
    first = (index // (2 * m)) % 2
    ld, od = pairs[pair_idx]
    pair = [od, od]
    pair[learner_seat] = ld
    return {
        'seed': episode_seed(seed, index, evaluation=True),
        'decks': pair,
        'first': first,
        'learner': learner_seat,
        'opponent': opponent,
        'isMirror': ld == od,
    }


def evaluate_head_to_head(
    env,
    encoder,
    model,
    config,
    opponent_encoder,
    opponent_model,
    opponent_config,
    *,
    games_per_case=10,
    seed=2026,
    device='cpu',
    deterministic=True,
    opponent_deterministic=None,
    opponent_label='opponent_checkpoint',
    session_factory=PolicySession,
    opponent_session_factory=PolicySession,
    include_mirrors=False,
    decks=None,
    learner_decks=None,
):
    """Evaluate frozen model vs another frozen PPO checkpoint across balanced deck matchups."""
    if games_per_case < 1:
        raise ValueError('games_per_case must be positive')
    deck_ids = parse_decks(decks if decks is not None else config.get('decks'))
    raw_ld = learner_decks if learner_decks is not None else config.get('learner_decks')
    learner_deck_ids = parse_learner_decks(raw_ld, deck_ids)
    matchup_pairs = [(d0, d1) for d0 in learner_deck_ids for d1 in deck_ids if d0 != d1]
    if include_mirrors:
        matchup_pairs.extend((d, d) for d in learner_deck_ids)
    num_cases = 4 * len(matchup_pairs)
    opp_det = deterministic if opponent_deterministic is None else bool(opponent_deterministic)
    episodes = []
    was_training = model.training
    opp_was_training = opponent_model.training
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.eval()
        opponent_model.eval()
        try:
            for case in range(num_cases):
                for repeat in range(games_per_case):
                    spec = eval_lineup(
                        case + repeat * num_cases,
                        seed,
                        opponent=opponent_label,
                        include_mirrors=include_mirrors,
                        decks=deck_ids,
                        learner_decks=learner_deck_ids,
                    )
                    p = env.reset(seed=spec['seed'], decks=spec['decks'], first=spec['first'])
                    learner_session = session_factory(encoder, config)
                    opp_session = opponent_session_factory(opponent_encoder, opponent_config)
                    conceded = False
                    opponent_looped = False
                    trace_steps = 0
                    while p['decision'] is not None:
                        is_learner = p['player'] == spec['learner']
                        active_session = learner_session if is_learner else opp_session
                        other_session = opp_session if is_learner else learner_session
                        active_model = model if is_learner else opponent_model
                        active_det = deterministic if is_learner else opp_det
                        forced = active_session.forced_request(p)
                        if forced is not None:
                            p = env.step(forced)
                            learner_session.result(p)
                            opp_session.result(p)
                            continue
                        encoded, feedback = active_session.prepare(p)
                        if feedback['stop']:
                            if not is_learner:
                                opponent_looped = True
                            p = env.truncate('policy_loop')
                            learner_session.result(p)
                            opp_session.result(p)
                            break
                        actions, _, values, details = policy_decisions(
                            active_model, [encoded], device, deterministic=active_det, top_k=-1
                        )
                        action = actions[0]
                        if is_learner and p['decision']['kind'] == 'action':
                            if p['decision']['candidates'][action]['action']['type'] == 'concede':
                                conceded = True
                        p, _ = active_session.step(p, action, details[0], values[0], env, capture_trace=False)
                        other_session.result(p)
                        if is_learner:
                            trace_steps += 1
                    episodes.append({
                        'opponent': opponent_label,
                        'learnerDeck': spec['decks'][spec['learner']],
                        'opponentDeck': spec['decks'][1 - spec['learner']],
                        'isMirror': bool(spec.get('isMirror', False)),
                        'learnerSeat': spec['learner'],
                        'first': spec['first'],
                        'seed': spec['seed'],
                        'winner': p['info']['winner'],
                        'terminated': p['terminated'],
                        'truncated': p['truncated'],
                        'engineSteps': p['steps'],
                        'learnerConceded': conceded,
                        'opponentLooped': opponent_looped,
                        'reason': 'opponent_policy_loop' if opponent_looped else p['info']['reason'],
                        'episodeId': f'{opponent_label}:{case}:{repeat}',
                        'policyTraceSteps': trace_steps,
                        **learner_session.summary(),
                    })
        finally:
            model.train(was_training)
            opponent_model.train(opp_was_training)

    by_deck = {
        deck: summarize([r for r in episodes if r['learnerDeck'] == deck])
        for deck in learner_deck_ids
    }
    cases = []
    for case in range(num_cases):
        spec = eval_lineup(
            case, seed, opponent=opponent_label, include_mirrors=include_mirrors,
            decks=deck_ids, learner_decks=learner_deck_ids,
        )
        rows = [
            r for r in episodes
            if r['learnerDeck'] == spec['decks'][spec['learner']]
            and r['opponentDeck'] == spec['decks'][1 - spec['learner']]
            and r['learnerSeat'] == spec['learner']
            and r['first'] == spec['first']
        ]
        cases.append(dict(
            opponent=opponent_label,
            learnerDeck=spec['decks'][spec['learner']],
            opponentDeck=spec['decks'][1 - spec['learner']],
            isMirror=bool(spec.get('isMirror', False)),
            learnerSeat=spec['learner'],
            first=spec['first'],
            **summarize(rows),
        ))
    report = {
        'evaluationSeed': seed,
        'gamesPerCase': games_per_case,
        'deterministic': deterministic,
        'opponentDeterministic': opp_det,
        'opponentLabel': opponent_label,
        'evaluationProtocol': 5,
        'rulesFingerprint': encoder.catalog['rulesFingerprint'],
        'decks': list(deck_ids),
        'summary': summarize(episodes),
        'byDeck': by_deck,
        'cases': cases,
        'episodes': episodes,
    }
    if learner_deck_ids != deck_ids:
        report['learnerDecks'] = list(learner_deck_ids)
    if include_mirrors or len(deck_ids) > 2 or learner_deck_ids != deck_ids:
        if include_mirrors:
            report['includeMirrors'] = True
        report['byMatchup'] = {
            f'{d0}_vs_{d1}': summarize([r for r in episodes if r['learnerDeck'] == d0 and r['opponentDeck'] == d1])
            for d0, d1 in matchup_pairs
        }
    return report
