"""Read-only stdio JSONL inference worker for web human-vs-PPO battles.

Never imports PPO/optim, never updates weights, and never writes any checkpoint.
Reuses training-time Encoder, PolicyNetwork, PolicySession, ChoiceController and
strict read-only checkpoint verification.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from .rl.checkpoint import load_checkpoint
from .rl.choices import ChoiceController
from .rl.config import resolve_device
from .rl.encoding import Encoder
from .rl.architectures import build_policy_network
from .rl.root_resources import RootResourceEncoder, RootResourceSession
from .rl.cancel_guard import CancelGuard, GuardedSession
from .rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    canonical_action_signature,
    deterministic_argmax_probs,
    make_v24_halving_search_config,
    match_planned_choice_token,
    semantic_choice_selection,
)
from .rl.network import collate
from .stage9_value_net import load_value_network

MAX_SUBSTEPS = 64
MAX_ROOMS = 128
DEFAULT_V22_VALUE_REFINED_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'v2-full-r2' / 'value-refined' / 'best.pt'
DEFAULT_V22_VALUE_SELECTED_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'v2-full-r2' / 'value-selected' / 'best.pt'
DEFAULT_V2_VALUE_REFINED_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'v2-full-r1' / 'b4-value-refined' / 'best.pt'
DEFAULT_V2_VALUE_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'v2-full-r1' / 'b3-value' / 'best.pt'
DEFAULT_STAGE9_VALUE_V3_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'stage9-value-v3.pt'
DEFAULT_STAGE9_VALUE_V2_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'stage9-value-v2.pt'
DEFAULT_STAGE9_VALUE_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'stage9-value-v1.pt'
DEFAULT_CUSTOM_DECK_FILE = Path(__file__).resolve().parents[1] / 'training' / 'configs' / 'stage7-decks-phase3.json'


class GuardedRootSession(CancelGuard, RootResourceSession):
    pass


class GuardedV2Session(GuardedSession):
    """GuardedSession bound to EncoderV9 + cheat-free PublicMemoryTracker with snapshot/restore."""

    def __init__(self, encoder, seat, config, *, own_deck_list=None):
        from .v2.common import _SessionMemoryEncoderProxy
        from .v2.public_memory import PublicMemoryTracker

        self.v9_encoder = encoder
        self._seat_bound = seat is not None
        self._init_own_deck_list = dict(own_deck_list) if isinstance(own_deck_list, dict) else None
        self.memory = PublicMemoryTracker(
            int(seat) if seat is not None else 0,
            encoder.catalog,
            own_deck_list=self._init_own_deck_list,
        )
        self._mem_proxy = _SessionMemoryEncoderProxy(encoder, self.memory)
        super().__init__(self._mem_proxy, config)

    def bind_memory(self, memory, *, seat_bound=True):
        self.memory = memory
        self._mem_proxy.memory = memory
        self._seat_bound = bool(seat_bound)

    def observe_packet(self, packet):
        if not isinstance(packet, dict):
            return
        if not self._seat_bound and packet.get('player') is not None:
            from .v2.public_memory import PublicMemoryTracker

            seat = int(packet['player'])
            own_deck = self._init_own_deck_list
            if own_deck is None:
                players = ((packet.get('observation') or {}).get('state') or {}).get('players') or []
                if 0 <= seat < len(players) and isinstance((players[seat] or {}).get('deckList'), dict):
                    own_deck = {str(k): int(v) for k, v in players[seat]['deckList'].items() if int(v) > 0}
            self.bind_memory(
                PublicMemoryTracker(seat, self.v9_encoder.catalog, own_deck_list=own_deck),
                seat_bound=True,
            )
        self.memory.observe(packet)

    def forced_request(self, packet):
        self.observe_packet(packet)
        return super().forced_request(packet)

    def prepare(self, packet):
        self.observe_packet(packet)
        return super().prepare(packet)

    def finish_step(self, packet, controller, token, selection, after, trace):
        out = super().finish_step(packet, controller, token, selection, after, trace)
        self.observe_packet(after)
        return out

    def result(self, packet):
        super().result(packet)
        self.observe_packet(packet)


def _is_v2_policy_checkpoint(peek):
    if not isinstance(peek, dict):
        return False
    enc = peek.get('encoder') or {}
    return bool(peek.get('kind') == 'entity_attention_v2' or int(enc.get('encoderVersion') or 0) >= 9)


def _is_v2_value_checkpoint(peek):
    if not isinstance(peek, dict):
        return False
    enc = peek.get('encoder') or {}
    return bool(peek.get('kind') == 'v2_standalone_value_net' or int(enc.get('encoderVersion') or 0) >= 9)


def _peek_checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except Exception:
        return None


def _checkpoint_label(path):
    p = Path(path)
    parent = p.parent.name
    return f'{parent}/{p.name}' if parent else p.name


def _build_encoder(catalog, raw_encoder_meta):
    frozen = json.loads(Path(__file__).with_name('compat').joinpath('stage6-catalog.json').read_text())
    if (raw_encoder_meta or {}).get('keys') == ['<none>'] + sorted(frozen['cards']):
        catalog = frozen
    arm = (raw_encoder_meta or {}).get('rootResourceArm')
    if arm:
        return RootResourceEncoder(catalog, arm), True
    if (raw_encoder_meta or {}).get('encoderVersion') in (5, 7):
        return Encoder(catalog, encoder_version=raw_encoder_meta['encoderVersion']), False
    return Encoder(catalog), False


def _snapshot_session(session):
    snap = {
        'history': session.history.snapshot(),
        'behavior': copy.deepcopy(session.behavior),
        'retreat': copy.deepcopy(session.retreat),
        'pending_retreat': copy.deepcopy(session.pending_retreat),
        'before_transactions': copy.deepcopy(session.before_transactions),
    }
    if hasattr(session, 'memory') and hasattr(session.memory, 'snapshot'):
        snap['memory'] = session.memory.snapshot()
        snap['seat_bound'] = bool(getattr(session, '_seat_bound', True))
    return snap


def _restore_session(session, snapshot):
    session.history = snapshot['history'].snapshot()
    session.behavior = copy.deepcopy(snapshot['behavior'])
    session.retreat = copy.deepcopy(snapshot['retreat'])
    session.pending_retreat = copy.deepcopy(snapshot['pending_retreat'])
    session.before_transactions = copy.deepcopy(snapshot['before_transactions'])
    if 'memory' in snapshot and hasattr(session, 'bind_memory'):
        session.bind_memory(snapshot['memory'].snapshot(), seat_bound=snapshot.get('seat_bound', True))
    session.controller = None


class _RoomEntry:
    def __init__(self, session, *, search=False, seat=None, own_deck_list=None):
        self.session = session
        self.pending = None  # {'proposalId': str, 'snapshot': dict, 'nextTxRoot': ...}
        self.search = bool(search)
        self.seat = int(seat) if isinstance(seat, int) else None
        self.own_deck_list = dict(own_deck_list) if isinstance(own_deck_list, dict) else None
        self.tracker_id = None
        self.tx_root = None
        self.planned_sig = None
        self.planned_turn = None
        self.step_counter = 0


class PPOInferenceService:
    def __init__(self, checkpoint_path, *, value_checkpoint_path=None, deterministic=True, device='cpu', threads=1, node_bin=None):
        self.checkpoint_path = Path(checkpoint_path)
        self.value_checkpoint_path = Path(value_checkpoint_path) if value_checkpoint_path else None
        self.deterministic = bool(deterministic)
        self.device = device
        self.threads = max(1, int(threads))
        self.node_bin = str(node_bin or os.environ.get('PPO_NODE_BIN') or 'node')
        self.encoder = None
        self.use_root_resources = False
        self.is_v2 = False
        self.v2_tier = None
        self.v2_params = 0
        self.model = None
        self.config = None
        self.progress = {}
        self.rooms = {}
        self.meta = None
        self._proposal_seq = 0
        self._tracker_seq = 0
        self.value_eval_fn = None
        self.value_net_name = None
        self._search_env = None
        self._searcher = None

    def close(self):
        if self._search_env is not None:
            try:
                self._search_env.close()
            except Exception:
                pass
            self._search_env = None
        self._searcher = None

    def _release_room_tracker(self, entry):
        if entry is not None and entry.tracker_id and self._search_env is not None:
            try:
                self._search_env.belief_release([entry.tracker_id])
            except Exception:
                pass
            entry.tracker_id = None

    def _ensure_searcher(self):
        if self._searcher is not None and self._search_env is not None:
            proc = getattr(self._search_env, '_process', None)
            if proc is not None and proc.poll() is None:
                return self._search_env, self._searcher
            # SearchEnv child exited unexpectedly -> reset & cleanly respawn!
            self.close()
            for entry in self.rooms.values():
                entry.tracker_id = None
                entry.tx_root = None
        custom_deck_env = os.environ.get('PPO_CUSTOM_DECK_FILE', '').strip()
        custom_deck_path = Path(custom_deck_env) if custom_deck_env else DEFAULT_CUSTOM_DECK_FILE
        self._search_env = SearchEnv(
            custom_deck_file=(custom_deck_path if custom_deck_path.is_file() else None),
            max_steps=320,
            max_turns=80,
            node=self.node_bin,
        )
        search_mode = str(os.environ.get('PPO_SEARCH_MODE', 'v24_halving' if self.is_v2 else 'legacy')).strip().lower()
        default_blend_w = '0.25' if (self.is_v2 and search_mode == 'v24_halving') else '0.0'
        blend_critic_w = float(os.environ.get('PPO_BLEND_ONLINE_CRITIC', default_blend_w))
        if search_mode == 'v24_halving':
            default_step_ms = '3200.0'
            default_end_ms = '4800.0'
            search_cfg = make_v24_halving_search_config(
                step_time_budget_ms=float(os.environ.get('PPO_STEP_BUDGET_MS', default_step_ms)),
                endgame_time_budget_ms=float(os.environ.get('PPO_ENDGAME_BUDGET_MS', default_end_ms)),
                blend_online_critic_weight=blend_critic_w,
            )
        else:
            search_cfg = SearchConfig(
                worlds=3,
                top_k=3,
                turn_horizon=2,
                max_sim_steps=64,
                skip_prior_threshold=0.85,
                always_include_attack_and_end=True,
                always_include_retreat=False,
                search_choices=True,
                choice_scope='board_hand_deck',
                choice_top_k=3,
                choice_skip_prior_threshold=0.85,
                deck_search_choice_top_k=3,
                deck_search_skip_prior_threshold=0.85,
                search_depth=3,
                ply2_top_k=2,
                ply2_skip_prior_threshold=0.70,
                ply3_skip_prior_threshold=0.65,
                ply2_include_attack=True,
                ply2_on_choices=True,
                deep_q_scale=1.0,
                max_deep_splits_per_world=4,
                search_opponent_turn_promotions=True,
                q_scale=3.0,
                jitter_slots=4,
                posterior_temp=1.0,
                cancel_penalty=0.15,
                terminal_progress_tiebreak=0.12,
                cvar_alpha=0.20,
                endgame_cvar_alpha=0.35,
                empty_search_penalty=0.12,
                known_top_shuffle_penalty=0.10,
                supporter_skip_prior_threshold=0.92,
                ko_promotion_skip_prior_threshold=0.995,
                hand_discard_skip_prior_threshold=0.98,
                near_loss_threshold=-0.92,
                step_time_budget_ms=float(os.environ.get('PPO_STEP_BUDGET_MS', '0.0')),
                endgame_time_budget_ms=float(os.environ.get('PPO_ENDGAME_BUDGET_MS', '0.0')),
                time_safety_margin_ms=120.0,
                blend_online_critic_weight=blend_critic_w,
            )
        sim_cfg = {
            **self.config,
            'allow_concede': False,
            'merge_zero_cost_retreat': bool(self.config.get('merge_zero_cost_retreat', True)),
            'loop_review_after': int(self.config.get('loop_review_after', 3)),
            'loop_stop_after': int(self.config.get('loop_stop_after', 8)),
        }
        self._searcher = GumbelISSearcher(
            self.encoder,
            self.model,
            self.device,
            search_cfg,
            sim_session_config=sim_cfg,
            value_eval_fn=self.value_eval_fn,
        )
        return self._search_env, self._searcher

    def init(self, catalog, checkpoint=None, deterministic=None, value_checkpoint=None):
        if checkpoint:
            self.checkpoint_path = Path(checkpoint)
        if value_checkpoint is not None:
            self.value_checkpoint_path = Path(value_checkpoint) if value_checkpoint else None
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'PPO checkpoint not found: {self.checkpoint_path.name}')
        # Peek encoder metadata read-only to pick v2 (EncoderV9) vs legacy v1 (Encoder v8).
        peek = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        torch.set_num_threads(self.threads)
        self.close()
        self.rooms.clear()
        self.value_eval_fn = None
        self.value_net_name = None

        if _is_v2_policy_checkpoint(peek):
            from .v2.architectures_v2 import (
                ARCHITECTURE_V2_NAME,
                load_v2_policy_checkpoint,
                load_v2_value_checkpoint,
            )
            from .v2.common import SIM_SESSION_DEFAULTS
            from .v2.encoding_v9 import EncoderV9
            from .v2.fast_infer_v2 import FastEncoderV9, enable_fast_v2_inference

            raw_encoder = EncoderV9(catalog)
            model, ckpt = load_v2_policy_checkpoint(self.checkpoint_path, raw_encoder, device=self.device)
            model.eval()
            enable_fast_v2_inference(policy_model=model)
            encoder = FastEncoderV9(raw_encoder)
            tier = str(ckpt.get('tier') or 'tier_b_224')
            meta_blob = dict(ckpt.get('meta') or {})
            cfg = {
                **SIM_SESSION_DEFAULTS,
                'architecture': f'{ARCHITECTURE_V2_NAME}:{tier}',
                'multi_deck': True,
            }
            self.encoder = encoder
            self.use_root_resources = False
            self.is_v2 = True
            self.v2_tier = tier
            self.v2_params = int(ckpt.get('trainableParams', 0) or 0)
            self.model = model
            self.config = cfg
            self.progress = {
                'steps': int(meta_blob.get('steps', meta_blob.get('totalSteps', 0)) or 0),
                'updates': int(meta_blob.get('updates', meta_blob.get('update', 0)) or 0),
            }

            # Resolve v2 StandaloneValueNet (explicit v2 path, or auto-fallback to refined B4.5 / B3)
            val_path = self.value_checkpoint_path
            if val_path is not None and val_path.is_file():
                if not _is_v2_value_checkpoint(_peek_checkpoint(val_path)):
                    val_path = None
            elif val_path is not None:
                val_path = None
            if val_path is None:
                for cand_val in (
                    DEFAULT_V22_VALUE_REFINED_CHECKPOINT,
                    DEFAULT_V22_VALUE_SELECTED_CHECKPOINT,
                    DEFAULT_V2_VALUE_REFINED_CHECKPOINT,
                    DEFAULT_V2_VALUE_CHECKPOINT,
                ):
                    if cand_val.is_file():
                        val_path = cand_val
                        break
            if val_path is not None and val_path.is_file():
                try:
                    val_net, _ = load_v2_value_checkpoint(val_path, raw_encoder, device=self.device)
                    enable_fast_v2_inference(value_model=val_net)
                    self.value_eval_fn = lambda b, _vn=val_net: _vn.predict_value(
                        b, beta_normal=0.03, beta_behind=0.18
                    )
                    self.value_net_name = _checkpoint_label(val_path)
                except Exception as exc:
                    sys.stderr.write(f'[ppo_inference] Failed loading v2 ValueNet {val_path}: {exc}\n')
                    sys.stderr.flush()
                    self.value_eval_fn = None
                    self.value_net_name = None

            supports_expanded = bool(set((catalog or {}).get('cards') or ()).issubset(set(encoder.keys)))
            self.meta = {
                'available': True,
                'modelVersion': 'v2',
                'encoderVersion': int(encoder.encoder_version),
                'tier': self.v2_tier,
                'trainableParams': self.v2_params,
                'model': f'ppo-v2:{_checkpoint_label(self.checkpoint_path)}',
                'checkpointName': _checkpoint_label(self.checkpoint_path),
                'architecture': cfg['architecture'],
                'multiDeck': True,
                'allowAllDecks': True,
                'supportsExpandedCards': supports_expanded,
                'cardVocabulary': max(0, len(encoder.keys) - 1),
                'formatVersion': ckpt.get('formatVersion'),
                'steps': int(self.progress.get('steps', 0) or 0),
                'update': int(self.progress.get('updates', 0) or 0),
                'allowConcede': False,
                'mergeZeroCostRetreat': bool(cfg.get('merge_zero_cost_retreat', True)),
                'deterministic': self.deterministic,
                'rulesFingerprint': encoder.metadata.get('rulesFingerprint'),
                'layoutFingerprint': encoder.metadata.get('layoutFingerprint'),
                'rootResourceArm': None,
                'stage9SearchAvailable': True,
                'stage9ValueNetLoaded': bool(self.value_eval_fn is not None),
                'stage9ValueNetName': self.value_net_name,
            }
            return self.status()

        encoder, use_rr = _build_encoder(catalog, peek.get('encoder'))
        loaded = load_checkpoint(self.checkpoint_path, encoder, evaluation_only=True)
        cfg = dict(loaded.get('config') or {})
        model = build_policy_network(encoder, cfg).to(self.device)
        model.load_state_dict(loaded['model'], strict=True)
        model.eval()
        self.encoder = encoder
        self.use_root_resources = use_rr
        self.is_v2 = False
        self.v2_tier = None
        self.v2_params = 0
        self.model = model
        self.config = cfg
        self.progress = dict(loaded.get('progress') or {})

        # Optional decoupled Stage 9 ValueNet (gracefully falls back to policy critic if absent)
        val_path = self.value_checkpoint_path
        if val_path is not None and val_path.is_file() and _is_v2_value_checkpoint(_peek_checkpoint(val_path)):
            # Do not pass a v2 ValueNet into a legacy v1 policy; fall back to v1 defaults.
            val_path = None
        if val_path is None:
            if DEFAULT_STAGE9_VALUE_V3_CHECKPOINT.is_file():
                val_path = DEFAULT_STAGE9_VALUE_V3_CHECKPOINT
            elif DEFAULT_STAGE9_VALUE_V2_CHECKPOINT.is_file():
                val_path = DEFAULT_STAGE9_VALUE_V2_CHECKPOINT
            elif DEFAULT_STAGE9_VALUE_CHECKPOINT.is_file():
                val_path = DEFAULT_STAGE9_VALUE_CHECKPOINT
        if val_path is not None and val_path.is_file():
            try:
                v_fn, _, _ = load_value_network(val_path, encoder, self.device)
                self.value_eval_fn = v_fn
                self.value_net_name = _checkpoint_label(val_path)
            except Exception:
                self.value_eval_fn = None
                self.value_net_name = None

        supports_expanded = bool(set((catalog or {}).get('cards') or ()).issubset(set(encoder.keys)))
        self.meta = {
            'available': True,
            'modelVersion': 'v1',
            'encoderVersion': int(encoder.metadata.get('encoderVersion') or 8),
            'model': f'ppo:{_checkpoint_label(self.checkpoint_path)}',
            'checkpointName': _checkpoint_label(self.checkpoint_path),
            'architecture': cfg.get('architecture', 'mlp'),
            'multiDeck': bool(cfg.get('multi_deck', False)),
            'allowAllDecks': bool(cfg.get('multi_deck', False) or cfg.get('architecture', 'mlp') != 'mlp'),
            'supportsExpandedCards': supports_expanded,
            'cardVocabulary': max(0, len(encoder.keys) - 1),
            'formatVersion': loaded.get('formatVersion'),
            'steps': int(self.progress.get('steps', 0) or 0),
            'update': int(self.progress.get('updates', self.progress.get('update', 0)) or 0),
            'allowConcede': bool(cfg.get('allow_concede', True)),
            'mergeZeroCostRetreat': bool(cfg.get('merge_zero_cost_retreat', False)),
            'deterministic': self.deterministic,
            'rulesFingerprint': encoder.metadata.get('rulesFingerprint'),
            'layoutFingerprint': encoder.metadata.get('layoutFingerprint'),
            'rootResourceArm': encoder.metadata.get('rootResourceArm'),
            'stage9SearchAvailable': True,
            'stage9ValueNetLoaded': bool(self.value_eval_fn is not None),
            'stage9ValueNetName': self.value_net_name,
        }
        return self.status()

    def _require_ready(self):
        if self.model is None or self.encoder is None or self.config is None:
            raise RuntimeError('Inference worker has not been initialized')

    def _make_session(self, *, seat=None, own_deck_list=None):
        if self.is_v2:
            return GuardedV2Session(self.encoder, seat, self.config, own_deck_list=own_deck_list)
        if self.use_root_resources:
            return GuardedRootSession(self.encoder, self.config)
        return GuardedSession(self.encoder, self.config)

    def _collate(self, samples):
        if self.is_v2:
            from .v2.encoding_v9 import collate_v9
            return collate_v9(samples, self.device)
        return collate(samples, self.device)

    @torch.inference_mode()
    def _analyze(self, samples, *, deterministic=False, top_k=5, return_probs=False):
        if not self.is_v2:
            res = self.model.analyze(samples, self.device, deterministic=deterministic, top_k=top_k)
            if not return_probs:
                return res
            batch = self._collate(samples)
            dist, _ = self.model(batch)
            return (*res, dist.probs.detach().cpu().numpy())
        batch = self._collate(samples)
        distribution, value = self.model(batch)
        if self.value_eval_fn is not None:
            value = self.value_eval_fn(batch)
        probs_cpu = distribution.probs.cpu()
        action = (
            probs_cpu.argmax(-1).to(self.device)
            if deterministic
            else torch.multinomial(probs_cpu, 1).squeeze(-1).to(self.device)
        )
        actions = action.cpu().tolist()
        details = []
        probabilities = probs_cpu if top_k >= 0 else None
        entropies = distribution.entropy().cpu() if top_k >= 0 else None
        for i, sample in enumerate(samples if top_k >= 0 else []):
            valid = np.flatnonzero(sample.mask).tolist()
            ordered = sorted(valid, key=lambda j: float(probabilities[i, j]), reverse=True)
            if top_k:
                ordered = ordered[:top_k]
            concede = sum(float(probabilities[i, j]) for j in valid if sample.candidates[j, 8] > 0.5)
            details.append({
                'chosenProbability': float(probabilities[i, actions[i]]),
                'entropy': float(entropies[i]),
                'concedeProbability': concede,
                'topCandidates': [{'index': j, 'probability': float(probabilities[i, j])} for j in ordered],
            })
        out = (actions, distribution.log_prob(action).cpu().tolist(), value.cpu().tolist(), details)
        if return_probs:
            return (*out, probs_cpu.numpy())
        return out

    @torch.inference_mode()
    def _values(self, samples):
        if not self.is_v2:
            return self.model.values(samples, self.device)
        batch = self._collate(samples)
        if self.value_eval_fn is not None:
            return self.value_eval_fn(batch).cpu().tolist()
        return self.model(batch)[1].cpu().tolist()

    def _get_room(self, room_id):
        key = str(room_id)
        entry = self.rooms.get(key)
        if entry is None:
            if len(self.rooms) >= MAX_ROOMS:
                oldest = next(iter(self.rooms))
                self._release_room_tracker(self.rooms.pop(oldest, None))
            entry = _RoomEntry(self._make_session())
            self.rooms[key] = entry
        return entry

    def _rollback_pending(self, entry, proposal_id=None):
        if entry.pending is None:
            return False
        if proposal_id is not None and entry.pending['proposalId'] != proposal_id:
            return False
        _restore_session(entry.session, entry.pending['snapshot'])
        entry.pending = None
        return True

    def status(self):
        self._require_ready()
        return {**self.meta, 'activeRooms': len(self.rooms)}

    def open_room(self, room_id, *, search=False, seat=None, own_deck_list=None):
        self._require_ready()
        key = str(room_id)
        if key in self.rooms:
            self._release_room_tracker(self.rooms[key])
        elif len(self.rooms) >= MAX_ROOMS:
            oldest = next(iter(self.rooms))
            self._release_room_tracker(self.rooms.pop(oldest, None))
        self.rooms[key] = _RoomEntry(
            self._make_session(seat=seat, own_deck_list=own_deck_list),
            search=bool(search),
            seat=seat,
            own_deck_list=own_deck_list,
        )
        return {'opened': True, 'roomId': key, 'search': bool(search)}

    def close_room(self, room_id):
        key = str(room_id)
        removed_entry = self.rooms.pop(key, None)
        self._release_room_tracker(removed_entry)
        return {'closed': True, 'removed': removed_entry is not None, 'roomId': key}

    def commit(self, room_id, proposal_id):
        self._require_ready()
        entry = self.rooms.get(str(room_id))
        if entry is None or entry.pending is None:
            return {'committed': False}
        if proposal_id is not None and entry.pending['proposalId'] != proposal_id:
            return {'committed': False}
        if 'nextTxRoot' in entry.pending:
            entry.tx_root = entry.pending['nextTxRoot']
        if 'nextPlannedSig' in entry.pending:
            entry.planned_sig = entry.pending['nextPlannedSig']
            entry.planned_turn = entry.pending.get('nextPlannedTurn')
        entry.step_counter += 1
        entry.pending = None
        return {'committed': True}

    def rollback(self, room_id, proposal_id=None):
        self._require_ready()
        entry = self.rooms.get(str(room_id))
        if entry is None:
            return {'rolledBack': False}
        rolled = self._rollback_pending(entry, proposal_id)
        return {'rolledBack': rolled}

    def notify(self, room_id, packet):
        self._require_ready()
        entry = self.rooms.get(str(room_id))
        if entry is not None and packet is not None:
            entry.session.result(packet)
            entry.session.controller = None
            if entry.tracker_id and self._search_env is not None and packet.get('observation'):
                try:
                    self._search_env.belief_observe(entry.tracker_id, packet)
                except Exception:
                    pass
        return {'ok': True}

    def record_external(self, room_id, packet, selection, proposal_id=None):
        """Roll back any uncommitted proposal and sync an externally executed fallback action/choice."""
        self._require_ready()
        entry = self._get_room(room_id)
        entry.tx_root = None
        entry.planned_sig = None
        entry.planned_turn = None
        # Always discard any uncommitted proposal before recording what actually executed.
        if entry.pending is not None:
            if proposal_id is None or entry.pending['proposalId'] == proposal_id:
                self._rollback_pending(entry)
            else:
                self._rollback_pending(entry)
        session = entry.session
        session.controller = None
        if packet is None:
            return {'recorded': False}
        session.result(packet)
        d = packet.get('decision')
        if d is None or not isinstance(selection, dict):
            return {'recorded': False}

        diag = {'chosenProbability': 1.0, 'topCandidates': []}
        snapshot = _snapshot_session(session)
        try:
            if d['kind'] == 'action':
                action_id = selection.get('actionId')
                idx = next((i for i, c in enumerate(d['candidates']) if c['id'] == action_id), None)
                if idx is None:
                    return {'recorded': False}
                session.controller = ChoiceController(
                    packet, plan_resources=not session.encoder.legacy, allow_concede=True
                )
                session.history.begin(packet, session.controller)
                controller, token, out_sel, _ = session.begin_step(packet, idx, diag, 0.0, capture_trace=False)
                session.history.record(packet, controller, token, out_sel, None)
                session.controller = None
                return {'recorded': True}

            if d['kind'] == 'choice':
                forced = session.forced_request(packet)
                if forced is not None and forced == selection:
                    return {'recorded': True, 'automatic': True}
                session.controller = ChoiceController(
                    packet, plan_resources=not session.encoder.legacy, allow_concede=True
                )
                op = selection.get('operation', 'select')
                ids = selection.get('ids') or []
                if op in ('cancel', 'back'):
                    session.history.begin(packet, session.controller)
                    tokens, mask = session.controller.menu()
                    idx = next((i for i, (t, ok) in enumerate(zip(tokens, mask)) if ok and t.kind == op), None)
                    if idx is None:
                        _restore_session(session, snapshot)
                        return {'recorded': False}
                    controller, token, out_sel, _ = session.begin_step(packet, idx, diag, 0.0, capture_trace=False)
                    session.history.record(packet, controller, token, out_sel, None)
                    session.controller = None
                    return {'recorded': True}

                target_indices = [
                    int(x[1:]) for x in ids
                    if isinstance(x, str) and len(x) >= 2 and x[0] == 'o' and x[1:].isdigit()
                ]
                for _ in range(MAX_SUBSTEPS):
                    session.history.begin(packet, session.controller)
                    tokens, mask = session.controller.menu()
                    idx = None
                    if session.controller.plans is not None and session.controller.amount is None:
                        idx = next(
                            (i for i, (t, ok) in enumerate(zip(tokens, mask))
                             if ok and t.kind == 'amount' and t.index == len(target_indices)),
                            None,
                        )
                    else:
                        remaining = [opt for opt in target_indices if opt not in session.controller.selected]
                        if remaining:
                            want = remaining[0]
                            idx = next(
                                (i for i, (t, ok) in enumerate(zip(tokens, mask))
                                 if ok and t.kind == 'option' and t.index == want),
                                None,
                            )
                        else:
                            idx = next(
                                (i for i, (t, ok) in enumerate(zip(tokens, mask)) if ok and t.kind == 'finish'),
                                None,
                            )
                    if idx is None:
                        _restore_session(session, snapshot)
                        return {'recorded': False}
                    controller, token, out_sel, trace = session.begin_step(packet, idx, diag, 0.0, capture_trace=False)
                    if out_sel is None:
                        session.finish_step(packet, controller, token, None, packet, trace)
                        continue
                    session.history.record(packet, controller, token, out_sel, None)
                    session.controller = None
                    return {'recorded': True}
                _restore_session(session, snapshot)
                return {'recorded': False}
        except Exception:
            _restore_session(session, snapshot)
            raise

        return {'recorded': False}

    def inspect_room(self, room_id):
        self._require_ready()
        entry = self.rooms.get(str(room_id))
        if entry is None:
            return {'exists': False}
        session = entry.session
        return {
            'exists': True,
            'hasPendingProposal': entry.pending is not None,
            'pendingProposalId': entry.pending['proposalId'] if entry.pending else None,
            'events': copy.deepcopy(list(session.history.events)),
            'serial': session.history.serial,
            'pendingTransactions': list(session.history.transactions.keys()),
            'summary': session.summary(),
        }

    @staticmethod
    def _compute_next_tx_root(prev_tx_root, packet, selection):
        if selection is None or packet is None:
            return None
        d = packet.get('decision') or {}
        kind = d.get('kind')
        if kind == 'action':
            cand = next((c for c in (d.get('candidates') or []) if c['id'] == selection.get('actionId')), None)
            phase = ((packet.get('observation') or {}).get('state') or {}).get('phase')
            if cand is not None and phase == 'play':
                return {
                    'visibleState': packet['observation']['state'],
                    'knownDeckTop': packet['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(cand['action']),
                    'prefixSelections': [],
                }
            return None
        if kind == 'choice' and prev_tx_root is not None:
            if (d.get('choice') or {}).get('view'):
                return None
            sem = semantic_choice_selection(packet, selection)
            if sem is None:
                return None
            return {
                **prev_tx_root,
                'prefixSelections': [*prev_tx_root.get('prefixSelections', []), sem],
            }
        return None

    def _sync_room_belief(self, entry, packet):
        senv, searcher = self._ensure_searcher()
        seat = int(packet['player'])
        if entry.tracker_id is None or entry.seat != seat:
            self._release_room_tracker(entry)
            self._tracker_seq += 1
            new_tid = f'web_{self._tracker_seq}'
            senv.belief_create(new_tid, seat, own_deck_list=entry.own_deck_list)
            entry.seat = seat
            entry.tracker_id = new_tid
        senv.belief_observe(entry.tracker_id, packet)
        if (packet.get('decision') or {}).get('kind') == 'action':
            entry.tx_root = None
        return senv, searcher

    @torch.inference_mode()
    def decide(self, room_id, packet, deterministic=None, search=False):
        self._require_ready()
        started = time.perf_counter()
        entry = self._get_room(room_id)
        # Any previous proposal that was never committed is discarded before this decision.
        self._rollback_pending(entry)
        session = entry.session
        session.controller = None
        session.result(packet)

        if packet.get('decision') is None:
            raise ValueError('Packet has no active decision')

        use_stage9_search = bool(search or entry.search)
        senv = searcher = None
        stage9_error = None
        if use_stage9_search:
            try:
                senv, searcher = self._sync_room_belief(entry, packet)
            except Exception as first_exc:
                # Auto-recover once if SearchEnv died or tracker desynced
                sys.stderr.write(f'[ppo_inference] Stage 9 search sync error (retrying): {first_exc}\n')
                sys.stderr.flush()
                self.close()
                for r_entry in self.rooms.values():
                    r_entry.tracker_id = None
                    r_entry.tx_root = None
                try:
                    senv, searcher = self._sync_room_belief(entry, packet)
                except Exception as second_exc:
                    stage9_error = f'{type(second_exc).__name__}: {second_exc}'
                    sys.stderr.write(f'[ppo_inference] Stage 9 search disabled for step: {stage9_error}\n')
                    sys.stderr.flush()
                    use_stage9_search = False

        snapshot = _snapshot_session(session)
        self._proposal_seq += 1
        proposal_id = f'p{self._proposal_seq}'

        try:
            forced = session.forced_request(packet)
            if forced is not None:
                next_tx = self._compute_next_tx_root(entry.tx_root, packet, forced) if use_stage9_search else None
                entry.pending = {'proposalId': proposal_id, 'snapshot': snapshot, 'nextTxRoot': next_tx}
                return {
                    'proposalId': proposal_id,
                    'selection': forced,
                    'automatic': True,
                    'loopStop': False,
                    'reason': 'forced_request',
                    'modelSteps': 0,
                    'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
                }

            det = self.deterministic if deterministic is None else bool(deterministic)
            steps = []
            stage9_meta = None
            next_planned_sig = None
            next_planned_turn = None
            planned_choice_sigs = None
            cur_turn = int(((packet.get('observation') or {}).get('state') or {}).get('turn') or 0)
            active_plan_sig = entry.planned_sig if (entry.planned_turn == cur_turn) else None
            for _ in range(MAX_SUBSTEPS):
                encoded, feedback = session.prepare(packet)
                if feedback.get('stop'):
                    _restore_session(session, snapshot)
                    entry.pending = None
                    return {
                        'proposalId': None,
                        'selection': None,
                        'automatic': False,
                        'loopStop': True,
                        'repeatCount': int(feedback.get('repeatCount', 0)),
                        'stepsSinceNewPosition': int(feedback.get('stepsSinceNewPosition', 0)),
                        'modelSteps': len(steps),
                        'steps': steps,
                        'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
                    }
                actions, _logps, values, details, probs_batch_np = self._analyze(
                    [encoded], deterministic=det, top_k=3, return_probs=True
                )
                action_idx = int(actions[0])
                value = float(values[0])
                diag = details[0]

                # Follow remaining planned picks of a searched multi-pick choice combo (e.g. Secret Box / Ultra Ball)
                used_planned_choice = False
                if planned_choice_sigs and (packet.get('decision') or {}).get('kind') == 'choice':
                    ptok, prem = match_planned_choice_token(packet, session.controller, encoded, planned_choice_sigs)
                    if ptok is not None:
                        action_idx = int(ptok)
                        planned_choice_sigs = prem
                        used_planned_choice = True
                    else:
                        planned_choice_sigs = None

                # Stage 9.1 / v2 closed-decklist cross-turn Gumbel search (0 hardcoded rules!)
                if (not used_planned_choice
                        and use_stage9_search and senv is not None and searcher is not None
                        and ((packet.get('observation') or {}).get('state') or {}).get('phase') == 'play'):
                    prior_probs = probs_batch_np[0]
                    root_val = float(value)
                    d_kind = (packet.get('decision') or {}).get('kind')
                    req_seed = int((abs(hash(str(room_id))) + entry.step_counter * 4099 + len(steps) * 131 + 17) & 0xffffffff)
                    sres = searcher.search_one(SearchRequest(
                        game_id=f'web_{room_id}',
                        packet=packet,
                        encoded=encoded,
                        prior_probs=prior_probs,
                        root_value=root_val,
                        search_env=senv,
                        seed=req_seed,
                        tracker_id=entry.tracker_id,
                        session_history=session.history,
                        controller=session.controller if d_kind == 'choice' else None,
                        tx_root=entry.tx_root if d_kind == 'choice' else None,
                        planned_action_sig=active_plan_sig if d_kind == 'action' else None,
                        public_memory=(session.memory if self.is_v2 else None),
                    ))
                    if sres.searched:
                        action_idx = int(sres.action_index)
                        value = float(sres.search_value)
                        if sres.planned_next_action_sig:
                            next_planned_sig = sres.planned_next_action_sig
                            next_planned_turn = cur_turn
                        if sres.planned_choice_option_sigs:
                            planned_choice_sigs = list(sres.planned_choice_option_sigs)
                        stage9_meta = {
                            'searched': True,
                            'flippedTop1': bool(sres.flipped_top1),
                            'timedOut': bool(getattr(sres, 'timed_out', False)),
                            'decisionKind': sres.decision_kind,
                            'koPromotion': bool(getattr(sres, 'ko_promotion', False)),
                            'ply2Splits': int(getattr(sres, 'ply2_splits', 0)),
                            'halvingRounds': int(getattr(sres, 'halving_rounds', 1)),
                            'phase1Candidates': int(getattr(sres, 'phase1_candidates', 0)),
                            'phase2Candidates': int(getattr(sres, 'phase2_candidates', 0)),
                            'searchValue': round(float(sres.search_value), 4),
                            'rootValue': round(float(sres.root_value), 4),
                            'simSteps': int(sres.sim_steps),
                            'failedBranches': int(sres.failed_branches),
                            'valueNet': bool(self.value_eval_fn is not None),
                        }
                    else:
                        action_idx = deterministic_argmax_probs(prior_probs, encoded.mask)
                        if self.value_eval_fn is not None:
                            value = float(root_val)
                        if stage9_meta is None:
                            stage9_meta = {
                                'searched': False,
                                'flippedTop1': False,
                                'timedOut': bool(getattr(sres, 'timed_out', False)),
                                'decisionKind': sres.decision_kind,
                                'koPromotion': bool(getattr(sres, 'ko_promotion', False)),
                                'searchValue': round(float(root_val), 4),
                                'rootValue': round(float(root_val), 4),
                                'simSteps': int(sres.sim_steps),
                                'failedBranches': int(sres.failed_branches),
                                'valueNet': bool(self.value_eval_fn is not None),
                            }

                controller, token, selection, trace = session.begin_step(
                    packet, action_idx, diag, value, capture_trace=True
                )
                step_info = {
                    'kind': token.kind,
                    'selection': trace.get('selection'),
                    'chosenProbability': float(diag.get('chosenProbability', 0.0)),
                    'entropy': float(diag.get('entropy', 0.0)) if diag.get('entropy') is not None else None,
                    'value': value,
                    'legalCandidateCount': int(trace.get('legalCandidateCount', 0)),
                    'topCandidates': trace.get('topCandidates', []),
                }
                steps.append(step_info)
                if selection is None:
                    # Internal sequential step (e.g. amount plan or multi-select item):
                    # keep controller active and continue selecting the remaining tokens.
                    session.finish_step(packet, controller, token, None, packet, trace)
                    continue
                # Stage the submitted/pending event; Node must call commit() once the
                # engine accepts the selection, or rollback()/record_external() if discarded/replaced.
                session.history.record(packet, controller, token, selection, None)
                session.controller = None
                next_tx = self._compute_next_tx_root(entry.tx_root, packet, selection) if use_stage9_search else None
                entry.pending = {
                    'proposalId': proposal_id,
                    'snapshot': snapshot,
                    'nextTxRoot': next_tx,
                    'nextPlannedSig': next_planned_sig,
                    'nextPlannedTurn': next_planned_turn,
                }
                out = {
                    'proposalId': proposal_id,
                    'selection': selection,
                    'automatic': False,
                    'loopStop': False,
                    'modelSteps': len(steps),
                    'chosenProbability': step_info['chosenProbability'],
                    'entropy': step_info['entropy'],
                    'value': step_info['value'],
                    'legalCandidateCount': step_info['legalCandidateCount'],
                    'topCandidates': step_info['topCandidates'],
                    'cancelGuardIds': trace.get('cancelGuardIds', []),
                    'steps': steps,
                    'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
                }
                if stage9_meta is not None:
                    out['stage9Search'] = stage9_meta
                elif stage9_error is not None:
                    out['stage9Search'] = {'searched': False, 'flippedTop1': False, 'error': stage9_error}
                return out

            raise RuntimeError(f'Exceeded maximum sequential sub-steps ({MAX_SUBSTEPS})')
        except Exception:
            _restore_session(session, snapshot)
            entry.pending = None
            raise

    def _readonly_history(self, room_id):
        if room_id is None:
            return None
        entry = self.rooms.get(str(room_id))
        if entry is None:
            return None
        # If a decide() proposal is currently uncommitted, read the pre-proposal committed
        # history snapshot so stateless search RPCs see the exact same history as decide().
        if entry.pending is not None and entry.pending.get('snapshot') is not None:
            return entry.pending['snapshot']['history'].snapshot()
        return entry.session.history.snapshot()

    def _readonly_memory(self, room_id):
        if not self.is_v2 or room_id is None:
            return None
        entry = self.rooms.get(str(room_id))
        if entry is None:
            return None
        if entry.pending is not None and entry.pending.get('snapshot') is not None:
            snap_mem = entry.pending['snapshot'].get('memory')
            if snap_mem is not None:
                return snap_mem.snapshot()
        mem = getattr(entry.session, 'memory', None)
        return mem.snapshot() if mem is not None else None

    def _encode_readonly(self, pkt, *, controller=None, history=None, memory=None):
        if self.is_v2:
            mem_snap = memory.snapshot() if memory is not None else None
            if mem_snap is not None:
                mem_snap.observe(pkt)
            return self.encoder.encode(pkt, controller=controller, history=history, memory=mem_snap)
        return self.encoder.encode(pkt, controller=controller, history=history)

    @torch.inference_mode()
    def value_batch(self, packets, room_id=None):
        """Stateless batched critic evaluation; never mutates room state."""
        self._require_ready()
        started = time.perf_counter()
        if not isinstance(packets, list):
            raise ValueError('packets must be a list')
        if not packets:
            return {'values': [], 'elapsedMs': 0.0}
        base_history = self._readonly_history(room_id)
        base_memory = self._readonly_memory(room_id)
        encoded = [
            self._encode_readonly(
                pkt,
                controller=None,
                history=base_history.snapshot() if base_history is not None else None,
                memory=base_memory,
            )
            for pkt in packets
        ]
        vals = [float(v) for v in self._values(encoded)]
        return {
            'values': vals,
            'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
        }

    @torch.inference_mode()
    def score_batch(self, packets, room_id=None, deterministic=None, top_k=0, resolve=False):
        """Stateless batched policy+value scoring (and optional multi-step choice resolution).

        Never mutates room sessions or history.
        """
        self._require_ready()
        started = time.perf_counter()
        if not isinstance(packets, list):
            raise ValueError('packets must be a list')
        if not packets:
            return {'results': [], 'elapsedMs': 0.0}

        det = self.deterministic if deterministic is None else bool(deterministic)
        allow_concede = bool(self.config.get('allow_concede', True))
        base_history = self._readonly_history(room_id)
        base_memory = self._readonly_memory(room_id)
        plan_resources = not self.encoder.legacy

        def _describe_token(packet, controller, token):
            d = packet['decision']
            if token.kind == 'action':
                cand = d['candidates'][token.index]
                return {'kind': 'action', 'id': cand['id'], 'action': cand['action']}
            if token.kind == 'option':
                opt = d['choice']['options'][token.index]
                return {'kind': 'option', 'id': opt['id'], 'label': opt.get('label', '')}
            if token.kind == 'amount':
                plan = controller.plans[token.index]
                return {'kind': 'amount', 'index': token.index, 'count': plan.get('count'), 'units': plan.get('units')}
            return {'kind': token.kind}

        controllers = []
        histories = []
        results = [None] * len(packets)
        active_indices = []

        for idx, pkt in enumerate(packets):
            d = pkt.get('decision')
            if d is None:
                controllers.append(None)
                histories.append(None)
                continue
            ctrl = ChoiceController(pkt, plan_resources=plan_resources, allow_concede=allow_concede)
            hist = base_history.snapshot() if base_history is not None else None
            controllers.append(ctrl)
            histories.append(hist)
            active_indices.append(idx)

        # Value-only fallback for any packet without an active decision.
        value_only_indices = [i for i, pkt in enumerate(packets) if pkt.get('decision') is None]
        if value_only_indices:
            enc_v = [
                self._encode_readonly(
                    packets[i],
                    controller=None,
                    history=base_history.snapshot() if base_history is not None else None,
                    memory=base_memory,
                )
                for i in value_only_indices
            ]
            vals = self._values(enc_v)
            for i, v in zip(value_only_indices, vals):
                results[i] = {'value': float(v), 'selection': None, 'candidates': []}

        substep = 0
        pending = list(active_indices)
        while pending and substep < MAX_SUBSTEPS:
            substep += 1
            encoded = [
                self._encode_readonly(packets[i], controller=controllers[i], history=histories[i], memory=base_memory)
                for i in pending
            ]
            for i, sample in zip(pending, encoded):
                if histories[i] is not None:
                    blocked = histories[i].exclusions(packets[i], sample.mask)
                    if blocked:
                        sample.mask[blocked] = False
            actions, _logps, values, details = self._analyze(
                encoded, deterministic=det, top_k=int(top_k)
            )
            next_pending = []
            for i, action_idx, val, diag in zip(pending, actions, values, details):
                pkt = packets[i]
                ctrl = controllers[i]
                tokens, _mask = ctrl.menu()
                token = tokens[int(action_idx)]
                candidates = []
                if substep == 1:
                    for item in diag.get('topCandidates', []):
                        t = tokens[item['index']]
                        info = _describe_token(pkt, ctrl, t)
                        info['index'] = int(item['index'])
                        info['probability'] = float(item['probability'])
                        candidates.append(info)
                selection = ctrl.advance(int(action_idx))
                if substep == 1:
                    results[i] = {
                        'value': float(val),
                        'chosenIndex': int(action_idx),
                        'chosenProbability': float(diag.get('chosenProbability', 0.0)),
                        'entropy': float(diag.get('entropy', 0.0)) if diag.get('entropy') is not None else None,
                        'selection': selection,
                        'candidates': candidates,
                        'substeps': 1,
                    }
                else:
                    results[i]['selection'] = selection
                    results[i]['substeps'] = substep
                if resolve and selection is None:
                    next_pending.append(i)
            pending = next_pending

        return {
            'results': results,
            'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
        }


def _error_code(exc):
    if isinstance(exc, FileNotFoundError):
        return 'checkpoint_missing'
    if isinstance(exc, ValueError):
        text = str(exc)
        if 'Checkpoint incompatible' in text:
            return 'checkpoint_incompatible'
        return 'invalid_input'
    if isinstance(exc, RuntimeError):
        return 'inference_runtime_error'
    return 'inference_error'


def serve(service, stdin=None, stdout=None):
    stream_in = sys.stdin if stdin is None else stdin
    stream_out = sys.stdout if stdout is None else stdout
    for raw in stream_in:
        line = raw.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get('id')
            cmd = req.get('cmd')
            if cmd == 'init':
                result = service.init(
                    req['catalog'],
                    checkpoint=req.get('checkpoint'),
                    deterministic=req.get('deterministic'),
                    value_checkpoint=req.get('valueCheckpoint'),
                )
            elif cmd == 'status':
                result = service.status()
            elif cmd == 'open_room':
                result = service.open_room(
                    req['roomId'],
                    search=bool(req.get('search', False)),
                    seat=req.get('seat'),
                    own_deck_list=req.get('ownDeckList'),
                )
            elif cmd == 'close_room':
                result = service.close_room(req['roomId'])
            elif cmd == 'commit':
                result = service.commit(req['roomId'], req.get('proposalId'))
            elif cmd == 'rollback':
                result = service.rollback(req['roomId'], req.get('proposalId'))
            elif cmd == 'notify':
                result = service.notify(req['roomId'], req.get('packet'))
            elif cmd == 'record_external':
                result = service.record_external(
                    req['roomId'],
                    req.get('packet'),
                    req.get('selection'),
                    proposal_id=req.get('proposalId'),
                )
            elif cmd == 'inspect_room':
                result = service.inspect_room(req['roomId'])
            elif cmd == 'decide':
                result = service.decide(
                    req['roomId'],
                    req['packet'],
                    deterministic=req.get('deterministic'),
                    search=bool(req.get('search', False)),
                )
            elif cmd == 'value_batch':
                result = service.value_batch(
                    req['packets'],
                    room_id=req.get('roomId'),
                )
            elif cmd == 'score_batch':
                result = service.score_batch(
                    req['packets'],
                    room_id=req.get('roomId'),
                    deterministic=req.get('deterministic'),
                    top_k=req.get('topK', 0),
                    resolve=bool(req.get('resolve', False)),
                )
            elif cmd == 'shutdown':
                service.close()
                stream_out.write(json.dumps({'id': req_id, 'ok': True, 'result': {'shutdown': True}}, ensure_ascii=False) + '\n')
                stream_out.flush()
                return
            else:
                raise ValueError(f'Unknown command: {cmd}')
            payload = {'id': req_id, 'ok': True, 'result': result}
        except Exception as exc:  # noqa: BLE001
            payload = {
                'id': req_id,
                'ok': False,
                'error': {'code': _error_code(exc), 'message': str(exc)},
            }
        stream_out.write(json.dumps(payload, ensure_ascii=False) + '\n')
        stream_out.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only PPO inference worker for web AI battles')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Path to trained PPO checkpoint (.pt)')
    parser.add_argument('--value-checkpoint', type=Path, default=None, help='Optional Stage 9 standalone ValueNet (.pt)')
    parser.add_argument('--stochastic', action='store_true', help='Sample instead of deterministic argmax')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda', 'auto'])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--node', default=None, help='Explicit Node.js binary path for SearchEnv worker')
    args = parser.parse_args(argv)
    service = PPOInferenceService(
        args.checkpoint,
        value_checkpoint_path=args.value_checkpoint,
        deterministic=not args.stochastic,
        device=resolve_device(args.device),
        threads=args.threads,
        node_bin=args.node,
    )
    try:
        serve(service)
    finally:
        service.close()


if __name__ == '__main__':
    main()
