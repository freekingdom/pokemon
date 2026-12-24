"""Read-only stdio JSONL inference worker for web human-vs-PPO battles.

Never imports PPO/optim, never updates weights, and never writes any checkpoint.
Reuses training-time Encoder, PolicyNetwork, PolicySession, ChoiceController and
strict read-only checkpoint verification.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import torch
from .rl.checkpoint import load_checkpoint
from .rl.choices import ChoiceController
from .rl.config import resolve_device
from .rl.encoding import Encoder
from .rl.architectures import build_policy_network
from .rl.root_resources import RootResourceEncoder, RootResourceSession
from .rl.cancel_guard import CancelGuard, GuardedSession

MAX_SUBSTEPS = 64
MAX_ROOMS = 128


class GuardedRootSession(CancelGuard, RootResourceSession):
    pass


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
    return {
        'history': session.history.snapshot(),
        'behavior': copy.deepcopy(session.behavior),
        'retreat': copy.deepcopy(session.retreat),
        'pending_retreat': copy.deepcopy(session.pending_retreat),
        'before_transactions': copy.deepcopy(session.before_transactions),
    }


def _restore_session(session, snapshot):
    session.history = snapshot['history'].snapshot()
    session.behavior = copy.deepcopy(snapshot['behavior'])
    session.retreat = copy.deepcopy(snapshot['retreat'])
    session.pending_retreat = copy.deepcopy(snapshot['pending_retreat'])
    session.before_transactions = copy.deepcopy(snapshot['before_transactions'])
    session.controller = None


class _RoomEntry:
    def __init__(self, session):
        self.session = session
        self.pending = None  # {'proposalId': str, 'snapshot': dict}


class PPOInferenceService:
    def __init__(self, checkpoint_path, *, deterministic=True, device='cpu', threads=1):
        self.checkpoint_path = Path(checkpoint_path)
        self.deterministic = bool(deterministic)
        self.device = device
        self.threads = max(1, int(threads))
        self.encoder = None
        self.use_root_resources = False
        self.model = None
        self.config = None
        self.progress = {}
        self.rooms = {}
        self.meta = None
        self._proposal_seq = 0

    def init(self, catalog, checkpoint=None, deterministic=None):
        if checkpoint:
            self.checkpoint_path = Path(checkpoint)
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'PPO checkpoint not found: {self.checkpoint_path.name}')
        # Peek encoder metadata read-only to pick the matching Encoder class.
        peek = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        encoder, use_rr = _build_encoder(catalog, peek.get('encoder'))
        loaded = load_checkpoint(self.checkpoint_path, encoder, evaluation_only=True)
        cfg = dict(loaded.get('config') or {})
        torch.set_num_threads(self.threads)
        model = build_policy_network(encoder, cfg).to(self.device)
        model.load_state_dict(loaded['model'], strict=True)
        model.eval()
        self.encoder = encoder
        self.use_root_resources = use_rr
        self.model = model
        self.config = cfg
        self.progress = dict(loaded.get('progress') or {})
        self.rooms.clear()
        self.meta = {
            'available': True,
            'model': f'ppo:{_checkpoint_label(self.checkpoint_path)}',
            'checkpointName': _checkpoint_label(self.checkpoint_path),
            'architecture': cfg.get('architecture', 'mlp'),
            'multiDeck': bool(cfg.get('multi_deck', False)),
            'allowAllDecks': bool(cfg.get('multi_deck', False) or cfg.get('architecture', 'mlp') != 'mlp'),
            'formatVersion': loaded.get('formatVersion'),
            'steps': int(self.progress.get('steps', 0) or 0),
            'update': int(self.progress.get('update', 0) or 0),
            'allowConcede': bool(cfg.get('allow_concede', True)),
            'mergeZeroCostRetreat': bool(cfg.get('merge_zero_cost_retreat', False)),
            'deterministic': self.deterministic,
            'rulesFingerprint': encoder.metadata.get('rulesFingerprint'),
            'layoutFingerprint': encoder.metadata.get('layoutFingerprint'),
            'rootResourceArm': encoder.metadata.get('rootResourceArm'),
        }
        return self.status()

    def _require_ready(self):
        if self.model is None or self.encoder is None or self.config is None:
            raise RuntimeError('Inference worker has not been initialized')

    def _make_session(self):
        if self.use_root_resources:
            return GuardedRootSession(self.encoder, self.config)
        return GuardedSession(self.encoder, self.config)

    def _get_room(self, room_id):
        key = str(room_id)
        entry = self.rooms.get(key)
        if entry is None:
            if len(self.rooms) >= MAX_ROOMS:
                oldest = next(iter(self.rooms))
                self.rooms.pop(oldest, None)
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

    def open_room(self, room_id):
        self._require_ready()
        key = str(room_id)
        if len(self.rooms) >= MAX_ROOMS and key not in self.rooms:
            oldest = next(iter(self.rooms))
            self.rooms.pop(oldest, None)
        self.rooms[key] = _RoomEntry(self._make_session())
        return {'opened': True, 'roomId': key}

    def close_room(self, room_id):
        key = str(room_id)
        removed = self.rooms.pop(key, None) is not None
        return {'closed': True, 'removed': removed, 'roomId': key}

    def commit(self, room_id, proposal_id):
        self._require_ready()
        entry = self.rooms.get(str(room_id))
        if entry is None or entry.pending is None:
            return {'committed': False}
        if proposal_id is not None and entry.pending['proposalId'] != proposal_id:
            return {'committed': False}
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
        return {'ok': True}

    def record_external(self, room_id, packet, selection, proposal_id=None):
        """Roll back any uncommitted proposal and sync an externally executed fallback action/choice."""
        self._require_ready()
        entry = self._get_room(room_id)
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

    @torch.no_grad()
    def decide(self, room_id, packet, deterministic=None):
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

        snapshot = _snapshot_session(session)
        self._proposal_seq += 1
        proposal_id = f'p{self._proposal_seq}'

        try:
            forced = session.forced_request(packet)
            if forced is not None:
                entry.pending = {'proposalId': proposal_id, 'snapshot': snapshot}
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
                actions, _logps, values, details = self.model.analyze(
                    [encoded], self.device, deterministic=det, top_k=3
                )
                action_idx = int(actions[0])
                value = float(values[0])
                diag = details[0]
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
                entry.pending = {'proposalId': proposal_id, 'snapshot': snapshot}
                return {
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

    @torch.no_grad()
    def value_batch(self, packets, room_id=None):
        """Stateless batched critic evaluation; never mutates room state."""
        self._require_ready()
        started = time.perf_counter()
        if not isinstance(packets, list):
            raise ValueError('packets must be a list')
        if not packets:
            return {'values': [], 'elapsedMs': 0.0}
        base_history = self._readonly_history(room_id)
        encoded = [
            self.encoder.encode(
                pkt,
                controller=None,
                history=base_history.snapshot() if base_history is not None else None,
            )
            for pkt in packets
        ]
        vals = [float(v) for v in self.model.values(encoded, self.device)]
        return {
            'values': vals,
            'elapsedMs': round((time.perf_counter() - started) * 1000, 2),
        }

    @torch.no_grad()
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
                self.encoder.encode(
                    packets[i],
                    controller=None,
                    history=base_history.snapshot() if base_history is not None else None,
                )
                for i in value_only_indices
            ]
            vals = self.model.values(enc_v, self.device)
            for i, v in zip(value_only_indices, vals):
                results[i] = {'value': float(v), 'selection': None, 'candidates': []}

        substep = 0
        pending = list(active_indices)
        while pending and substep < MAX_SUBSTEPS:
            substep += 1
            encoded = [
                self.encoder.encode(packets[i], controllers[i], histories[i])
                for i in pending
            ]
            for i, sample in zip(pending, encoded):
                if histories[i] is not None:
                    blocked = histories[i].exclusions(packets[i], sample.mask)
                    if blocked:
                        sample.mask[blocked] = False
            actions, _logps, values, details = self.model.analyze(
                encoded, self.device, deterministic=det, top_k=int(top_k)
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
                )
            elif cmd == 'status':
                result = service.status()
            elif cmd == 'open_room':
                result = service.open_room(req['roomId'])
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
    parser.add_argument('--stochastic', action='store_true', help='Sample instead of deterministic argmax')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda', 'auto'])
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    service = PPOInferenceService(
        args.checkpoint,
        deterministic=not args.stochastic,
        device=resolve_device(args.device),
        threads=args.threads,
    )
    serve(service)


if __name__ == '__main__':
    main()
