"""Stage 10: Universal Additive Card-Pool Migration for Policy & Standalone ValueNet (V3/V4).

Supports lossless expansion when adding 100+ new cards (and/or new attack/ability effects)
while keeping all historical cards (e.g. G-block) in the append-only model card pool:
  - Auto-detects standard `formatVersion: 5` `EntityAttentionPolicy` checkpoints AND
    `stage9_standalone_value_net` checkpoints (both V3 `auxDim=0` and V4 `auxDim=6`).
  - Remaps `card_embedding.weight` rows and `card_rules_encoder.weight` columns by exact
    card/effect key, zero-initializing new cards/effects so existing representations match
    to <= 1e-6.
  - Verifies output equivalence on real-engine probe trajectories before writing atomic
    `.pt` + `.pt.json` sidecar files.
  - Provides `--snapshot-catalog` to freeze the pre-expansion catalog snapshot cleanly.

Zero impact on any frozen Stage 6/7/8 fingerprint or engine file.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import tempfile

import torch

from .pokemon_env import PokemonEnv
from .rl.architectures import architecture_fingerprint, build_policy_network
from .rl.checkpoint import atomic_json, load_checkpoint
from .rl.choices import ChoiceController
from .rl.encoding import Encoder, KINDS, TYPES
from .rl.facts import profile_dim
from .rl.network import collate
from .stage9_value_net import StandaloneValueNet, VALUE_NET_KIND

DEFAULT_SOURCE_CATALOG = Path(__file__).parent / 'compat' / 'stage9-catalog.json'


def columns(enc: Encoder):
    """Return exact semantic column keys matching `Encoder.card_features`."""
    cards = enc.catalog['cards'].values()
    attacks = sorted({a.get('effect', '') for c in cards for a in c.get('attacks', [])})
    abilities = sorted({(c.get('ability') or {}).get('effect', '') for c in cards})
    keys = (
        [('base', i) for i in range(len(KINDS) + len(TYPES) + 10)]
        + [('attack', x) for x in attacks]
        + [('ability', x) for x in abilities]
        + [('damage_cost', i) for i in range(1 + len(TYPES))]
    )
    if len(keys) != enc.static.shape[1]:
        raise ValueError(f'Unhandled card_features layout: expected {len(keys)}, got {enc.static.shape[1]}')
    return keys


def snapshot_catalog(output_path: Path, *, overwrite: bool = False) -> dict:
    """Export the live engine catalog to a compact JSON snapshot for future migrations."""
    out = Path(output_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f'Refusing to overwrite existing catalog snapshot: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with PokemonEnv() as env:
        cat = env.catalog()
    fd, tmp_name = tempfile.mkstemp(prefix='.' + out.name, dir=out.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as stream:
            json.dump(cat, stream, ensure_ascii=False, separators=(',', ':'))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, out)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return {
        'output': str(out),
        'cards': len(cat.get('cards') or {}),
        'decks': len(cat.get('decks') or []),
        'rulesFingerprint': cat.get('rulesFingerprint'),
        'coreFingerprint': cat.get('coreFingerprint'),
    }


def _validate_additive_encoders(old: Encoder, new: Encoder):
    if old.encoder_version != 8 or new.encoder_version != 8:
        raise ValueError(f'Expected v8 encoders (got old={old.encoder_version}, new={new.encoder_version})')
    old_keys = set(old.keys)
    new_keys = set(new.keys)
    removed = sorted(old_keys - new_keys)
    if removed:
        raise ValueError(f'Non-additive catalog change: cards were removed ({removed[:8]}). Never delete rotated cards!')
    if new.max_attacks < old.max_attacks:
        raise ValueError('Cannot remove attack slots')
    for k, v in old.metadata.items():
        if k not in ('rulesFingerprint', 'layoutFingerprint', 'keys', 'maxAttacks', 'boardDim', 'candidateDim') and new.metadata.get(k) != v:
            raise ValueError(f'Unexpected encoder metadata change on `{k}`: {v!r} -> {new.metadata.get(k)!r}')
    old_cols = columns(old)
    new_cols = columns(new)
    missing_cols = [c for c in old_cols if c not in new_cols]
    if missing_cols:
        raise ValueError(f'Non-additive feature column change: {missing_cols[:8]}')
    rows = [new.ids[key] for key in old.keys]
    cols = [new_cols.index(key) for key in old_cols]
    return rows, cols


def _card_table(backbone):
    return backbone.card_embedding.weight + backbone.card_rules_encoder(backbone.card_rules)


def _input_columns(old, new, embedding):
    """Preserve index 99 (tool move) at the END of each expanded move block."""
    prefix = 3 * embedding
    board_move = 5 + 2 * len(TYPES)
    board = list(range(prefix + old.board_dim - board_move))
    board.extend(range(prefix + new.board_dim - board_move, prefix + new.board_dim))

    # Candidate projections contain six profiles (before/after x mean/min/max).
    old_width = profile_dim(old.max_attacks, TYPES)
    new_width = profile_dim(new.max_attacks, TYPES)
    move = 10 + 2 * len(TYPES)
    start = prefix + old.effect_offset - 6 * old_width
    candidate = list(range(start))
    for i in range(6):
        pos = start + i * new_width
        candidate.extend(range(pos, pos + old_width - move))
        candidate.extend(range(pos + new_width - move, pos + new_width))
    candidate.extend(range(prefix + new.effect_offset, prefix + new.candidate_dim + 16))
    return {'board_proj.0.weight': board, 'cand_proj.0.weight': candidate}


def _copy_expanded(old, new, src, dst, state, rows, cols, prefix=''):
    src.load_state_dict(state, strict=True)
    source = src.backbone if prefix else src
    dest = dst.backbone if prefix else dst
    if not torch.equal(source.card_rules, torch.from_numpy(old.static)):
        raise ValueError('Source card_rules differs from source catalog')
    aligned = torch.zeros_like(dest.card_rules[rows])
    aligned[:, cols] = source.card_rules
    if not torch.equal(aligned, dest.card_rules[rows]):
        raise ValueError('Existing card static features changed; additive migration is unsafe')
    inputs = _input_columns(old, new, source.card_embedding.embedding_dim)
    inputs['card_rules_encoder.weight'] = cols
    target = dst.state_dict()
    for k, v in state.items():
        if not torch.isfinite(v).all():
            raise ValueError(f'Non-finite source tensor: {k}')
        key = k.removeprefix(prefix)
        if key == 'card_rules':
            continue
        if key == 'card_embedding.weight':
            target[k].zero_()
            target[k][rows] = v
        elif key in inputs:
            target[k].zero_()
            target[k][:, inputs[key]] = v
        else:
            target[k] = v
    dst.load_state_dict(target, strict=True)


@torch.no_grad()
def remap_policy(old: Encoder, new: Encoder, state: dict, cfg: dict):
    """Losslessly remap an `EntityAttentionPolicy` state_dict onto an expanded catalog."""
    if cfg.get('architecture') != 'entity_attention':
        raise ValueError(f'Expected entity_attention architecture, got {cfg.get("architecture")!r}')
    rows, cols = _validate_additive_encoders(old, new)
    src = build_policy_network(old, cfg).eval()
    dst = build_policy_network(new, cfg).eval()
    _copy_expanded(old, new, src, dst, state, rows, cols)
    err = (_card_table(src) - _card_table(dst)[rows]).abs().max().item()
    if err > 1e-6:
        raise ValueError(f'Old policy card representation drift too high: {err}')
    return src, dst, err


@torch.no_grad()
def remap_value_net(old: Encoder, new: Encoder, state: dict, v_cfg: dict, *, dropout: float = 0.15, aux_dim: int = 0):
    """Losslessly remap a Stage 9/10 `StandaloneValueNet` (V3 or V4 with aux head) onto an expanded catalog."""
    if v_cfg.get('architecture') != 'entity_attention':
        raise ValueError(f'Expected entity_attention ValueNet backbone, got {v_cfg.get("architecture")!r}')
    rows, cols = _validate_additive_encoders(old, new)
    src = StandaloneValueNet(
        build_policy_network(old, v_cfg),
        hidden_dim=int(v_cfg['hidden']),
        dropout=float(dropout),
        aux_dim=int(aux_dim),
    ).eval()
    dst = StandaloneValueNet(
        build_policy_network(new, v_cfg),
        hidden_dim=int(v_cfg['hidden']),
        dropout=float(dropout),
        aux_dim=int(aux_dim),
    ).eval()
    _copy_expanded(old, new, src, dst, state, rows, cols, prefix='backbone.')
    err = (_card_table(src.backbone) - _card_table(dst.backbone)[rows]).abs().max().item()
    if err > 1e-6:
        raise ValueError(f'Old ValueNet card representation drift too high: {err}')
    return src, dst, err


def _collect_probe_batches(env: PokemonEnv, old: Encoder, new: Encoder, *, max_decks: int = 11, steps_per_deck: int = 10):
    samples_old, samples_new = [], []
    decks = old.catalog['decks'][:max_decks]  # frozen lists, even if live presets rotate
    for i, deck in enumerate(decks):
        opp = decks[(i + 1) % len(decks)]
        p = env.reset(seed=10123000 + i, decks=[deck, opp], first=i % 2)
        for _ in range(steps_per_deck):
            if not p.get('decision'):
                break
            ctrl = ChoiceController(p, allow_concede=False)
            samples_old.append(old.encode(p, ctrl))
            samples_new.append(new.encode(p, ctrl))
            p = env.step(env.baseline('fallback'))
    return collate(samples_old), collate(samples_new)


def _reference_forward(net, batch, *, value=False):
    # Widened matrix products change fp32 rounding even when all added columns
    # are zero. Check mathematical equivalence independently in double precision.
    model = copy.deepcopy(net).double()
    inputs = {k: t.double() if t.is_floating_point() else t for k, t in batch.items()}
    if value:
        return model.forward_with_aux(inputs)
    dist, v = model(inputs)
    return dist.probs, v


def _reference_error(*pairs):
    errors = []
    for left, right in pairs:
        if left is None and right is None:
            continue
        torch.testing.assert_close(left, right, atol=1e-6, rtol=0)
        errors.append((left - right).abs().max().item())
    return max(errors)


@torch.no_grad()
def check_policy_probes(env: PokemonEnv, old: Encoder, new: Encoder, src, dst) -> dict:
    b_old, b_new = _collect_probe_batches(env, old, new)
    (a_dist, va), (b_dist, vb) = src(b_old), dst(b_new)
    torch.testing.assert_close(a_dist.probs, b_dist.probs, atol=1e-5, rtol=0)
    torch.testing.assert_close(va, vb, atol=1e-5, rtol=0)
    if not torch.equal(a_dist.probs.argmax(1), b_dist.probs.argmax(1)):
        raise ValueError('Policy argmax mismatch on old-deck probes after migration')
    return {
        'maxReferenceError': _reference_error(*zip(_reference_forward(src, b_old),
                                                   _reference_forward(dst, b_new))),
        'probes': int(va.shape[0]),
        'maxProbabilityError': float((a_dist.probs - b_dist.probs).abs().max().item()),
        'maxValueError': float((va - vb).abs().max().item()),
    }


@torch.no_grad()
def check_value_net_probes(env: PokemonEnv, old: Encoder, new: Encoder, src: StandaloneValueNet, dst: StandaloneValueNet) -> dict:
    b_old, b_new = _collect_probe_batches(env, old, new)
    la, aux_a = src.forward_with_aux(b_old)
    lb, aux_b = dst.forward_with_aux(b_new)
    pa, pb = torch.sigmoid(la), torch.sigmoid(lb)
    torch.testing.assert_close(la, lb, atol=1e-5, rtol=0)
    torch.testing.assert_close(pa, pb, atol=1e-5, rtol=0)
    out = {
        'maxReferenceError': _reference_error(*zip(_reference_forward(src, b_old, value=True),
                                                   _reference_forward(dst, b_new, value=True))),
        'probes': int(la.shape[0]),
        'maxLogitError': float((la - lb).abs().max().item()),
        'maxProbError': float((pa - pb).abs().max().item()),
    }
    if aux_a is not None and aux_b is not None:
        torch.testing.assert_close(aux_a, aux_b, atol=1e-5, rtol=0)
        out['maxAuxLogitError'] = float((aux_a - aux_b).abs().max().item())
    return out


def _atomic_save_pt(output: Path, data: dict, *, overwrite: bool = False):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(f'Refusing to overwrite {output} without --overwrite')
    fd, tmp_name = tempfile.mkstemp(prefix='.' + output.name, suffix='.pt', dir=output.parent)
    os.close(fd)
    try:
        torch.save(data, tmp_name)
        os.replace(tmp_name, output)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def migrate_checkpoint(
    source: Path,
    output: Path,
    *,
    source_catalog: Path | dict = DEFAULT_SOURCE_CATALOG,
    target_catalog: Path | dict | None = None,
    overwrite: bool = False,
    skip_env_probes: bool = False,
    strict_fp32: bool = False,
) -> dict:
    """Migrate either a Policy or StandaloneValueNet (V3/V4) checkpoint to an expanded catalog."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError('Use a separate migration output to preserve the source checkpoint')
    if strict_fp32 and skip_env_probes:
        raise ValueError('strict_fp32 requires environment probes')
    for dest in (output, Path(str(output) + '.json')):
        if dest.resolve() == source.resolve():
            raise ValueError('Migration output conflicts with the source checkpoint')
        if dest.exists() and not overwrite:
            raise FileExistsError(f'Refusing to replace {dest}')

    old_cat = source_catalog if isinstance(source_catalog, dict) else json.loads(Path(source_catalog).read_text(encoding='utf8'))
    old = Encoder(old_cat)
    raw_ck = torch.load(source, map_location='cpu', weights_only=True)
    is_value_net = (raw_ck.get('kind') == VALUE_NET_KIND)

    env_ctx = None if (target_catalog is not None and skip_env_probes) else PokemonEnv()
    try:
        if target_catalog is None:
            new_cat = env_ctx.catalog()
        elif isinstance(target_catalog, dict):
            new_cat = target_catalog
        else:
            new_cat = json.loads(Path(target_catalog).read_text(encoding='utf8'))
        new = Encoder(new_cat)

        if is_value_net:
            if raw_ck.get('encoder') != old.metadata:
                raise ValueError('ValueNet migration requires exact source catalog metadata match')
            v_cfg = dict(raw_ck['config'])
            if raw_ck.get('architectureFingerprint') != architecture_fingerprint(v_cfg.get('architecture', 'mlp')):
                raise ValueError('ValueNet checkpoint architectureFingerprint mismatch')
            dropout = float(raw_ck.get('dropout', 0.15))
            aux_dim = int(raw_ck.get('auxDim', 0) or 0)
            src, dst, err = remap_value_net(old, new, raw_ck['model'], v_cfg, dropout=dropout, aux_dim=aux_dim)
            checks = {} if skip_env_probes else check_value_net_probes(env_ctx, old, new, src, dst)
            info = {
                'kind': VALUE_NET_KIND,
                'source': source.name,
                'auxDim': aux_dim,
                'sourceLayout': old.metadata['layoutFingerprint'],
                'destinationLayout': new.metadata['layoutFingerprint'],
                'oldCards': len(old.keys) - 1,
                'newCards': len(new.keys) - 1,
                'oldFeatureCols': int(old.static.shape[1]),
                'newFeatureCols': int(new.static.shape[1]),
                'maxTableError': float(err),
                **checks,
            }
            data = {
                **{k: v for k, v in raw_ck.items() if k not in ('model', 'encoder', 'migration')},
                'kind': VALUE_NET_KIND,
                'encoder': new.metadata,
                'config': v_cfg,
                'trainableParams': dst.freeze_unused_and_count(),
                'architectureFingerprint': architecture_fingerprint(v_cfg.get('architecture', 'mlp')),
                'model': dst.state_dict(),
                'migration': info,
            }
        else:
            ckpt = load_checkpoint(source, old, evaluation_only=True)
            if ckpt['encoder'] != old.metadata:
                raise ValueError('Policy migration requires exact source catalog metadata match')
            cfg = dict(ckpt['config'])
            cfg.pop('stage7', None)
            src, dst, err = remap_policy(old, new, ckpt['model'], cfg)
            checks = {} if skip_env_probes else check_policy_probes(env_ctx, old, new, src, dst)
            prog = ckpt.get('progress') or {}
            prior = ckpt.get('migration') or {}
            # Only an untouched initialization inherits the original training counters.
            inherited = bool(ckpt.get('initializationOnly') and not prog.get('updates') and not prog.get('steps'))
            updates = prior.get('sourceUpdates') if inherited else prog.get('updates')
            steps = prior.get('sourceSteps') if inherited else prog.get('steps')
            info = {
                'kind': 'policy',
                'source': source.name,
                'originalSource': (prior.get('originalSource') or prior.get('source') or source.name) if inherited else source.name,
                'sourceUpdates': int(updates or 0),
                'sourceSteps': int(steps or 0),
                'sourceLayout': old.metadata['layoutFingerprint'],
                'destinationLayout': new.metadata['layoutFingerprint'],
                'oldCards': len(old.keys) - 1,
                'newCards': len(new.keys) - 1,
                'oldFeatureCols': int(old.static.shape[1]),
                'newFeatureCols': int(new.static.shape[1]),
                'maxTableError': float(err),
                **checks,
            }
            data = {
                'formatVersion': 5,
                'encoder': new.metadata,
                'config': cfg,
                'model': dst.state_dict(),
                'architectureFingerprint': ckpt.get('architectureFingerprint') or architecture_fingerprint(cfg.get('architecture', 'mlp')),
                'migration': info,
                'initializationOnly': True,
                'progress': {'steps': 0, 'updates': 0},
            }
    finally:
        if env_ctx is not None:
            env_ctx.close()

    if checks:
        info['maxFp32Error'] = max(v for k, v in checks.items() if k.endswith('Error') and k != 'maxReferenceError')
        if strict_fp32 and info['maxFp32Error'] > 1e-6:
            raise ValueError(f"FP32 drift exceeds 1e-6: {info['maxFp32Error']}")
    info.update(oldMaxAttacks=old.max_attacks, newMaxAttacks=new.max_attacks,
                verified=not skip_env_probes)
    _atomic_save_pt(output, data, overwrite=overwrite)
    atomic_json(str(output) + '.json', info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot-catalog', type=Path, default=None,
                        help='Export current live engine catalog snapshot to this JSON path and exit')
    parser.add_argument('source', type=Path, nargs='?', default=None, help='Source Policy or ValueNet .pt checkpoint')
    parser.add_argument('output', type=Path, nargs='?', default=None, help='Output migrated .pt checkpoint')
    parser.add_argument('--source-catalog', type=Path, default=DEFAULT_SOURCE_CATALOG,
                        help='Pre-expansion catalog JSON snapshot')
    parser.add_argument('--target-catalog', type=Path, default=None,
                        help='Optional target catalog JSON (defaults to live engine catalog)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--strict-fp32', action='store_true', help='Also require fp32 probe output drift <= 1e-6')
    parser.add_argument('--skip-env-probes', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.snapshot_catalog is not None:
        print(json.dumps(snapshot_catalog(args.snapshot_catalog, overwrite=args.overwrite), ensure_ascii=False, indent=2))
        return 0
    if args.source is None or args.output is None:
        parser.error('Provide either --snapshot-catalog PATH or both SOURCE and OUTPUT checkpoint paths')
    info = migrate_checkpoint(
        args.source,
        args.output,
        source_catalog=args.source_catalog,
        target_catalog=args.target_catalog,
        overwrite=args.overwrite,
        skip_env_probes=args.skip_env_probes, strict_fp32=args.strict_fp32,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
