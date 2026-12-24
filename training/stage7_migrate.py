"""Create initialization-only weights for a strict, additive v8 card catalog expansion."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from .pokemon_env import PokemonEnv
from .rl.architectures import build_policy_network
from .rl.checkpoint import atomic_json, load_checkpoint
from .rl.choices import ChoiceController
from .rl.encoding import Encoder, KINDS, TYPES
from .rl.network import collate

STAGE6 = Path(__file__).parent / 'compat' / 'stage6-catalog.json'


def columns(enc):
    # Keep in sync with Encoder.card_features without changing the v8 code fingerprint.
    cards = enc.catalog['cards'].values()
    attacks = sorted({a.get('effect', '') for c in cards for a in c.get('attacks', [])})
    abilities = sorted({(c.get('ability') or {}).get('effect', '') for c in cards})
    keys = ([('base', i) for i in range(len(KINDS) + len(TYPES) + 10)]
            + [('attack', x) for x in attacks] + [('ability', x) for x in abilities]
            + [('damage_cost', i) for i in range(1 + len(TYPES))])
    if len(keys) != enc.static.shape[1]:
        raise ValueError('Unhandled card_features layout')
    return keys


@torch.no_grad()
def remap(old, new, state, cfg):
    if cfg['architecture'] != 'entity_attention' or old.encoder_version != 8:
        raise ValueError('Expected v8 entity_attention')
    if not set(old.keys) < set(new.keys):
        raise ValueError('Target must be a strict superset of source card keys')
    for k, v in old.metadata.items():
        if k not in ('rulesFingerprint', 'layoutFingerprint', 'keys') and new.metadata.get(k) != v:
            raise ValueError(f'Unexpected encoder change: {k}')
    rows = [new.ids[key] for key in old.keys]
    labels = columns(new)
    cols = [labels.index(key) for key in columns(old)]
    src = build_policy_network(old, cfg).eval()
    dst = build_policy_network(new, cfg).eval()
    src.load_state_dict(state, strict=True)
    target = dst.state_dict()
    if not torch.equal(src.card_rules, torch.from_numpy(old.static)):
        raise ValueError('Source rule table differs from source catalog')
    aligned = torch.zeros_like(dst.card_rules[rows])
    aligned[:, cols] = src.card_rules
    if not torch.equal(aligned, dst.card_rules[rows]):
        raise ValueError('Old card features changed; additive migration is unsafe')
    for k, v in state.items():
        if not torch.isfinite(v).all():
            raise ValueError(f'Non-finite source tensor: {k}')
        if k == 'card_rules':
            continue  # new catalog, including new effects
        if k == 'card_embedding.weight':
            target[k].zero_()
            target[k][rows] = v
        elif k == 'card_rules_encoder.weight':
            target[k].zero_()
            target[k][:, cols] = v
        else:
            target[k] = v
    dst.load_state_dict(target, strict=True)

    def table(net):
        return net.card_embedding.weight + net.card_rules_encoder(net.card_rules)
    err = (table(src) - table(dst)[rows]).abs().max().item()
    if err > 1e-6:
        raise ValueError(f'Old card representation drift: {err}')
    return src, dst, err


@torch.no_grad()
def check_policy(env, old, new, src, dst):
    samples = [[], []]
    deck_ids = [d['id'] for d in old.catalog['decks']]
    for i, deck in enumerate(deck_ids):
        p = env.reset(seed=7123000+i, decks=[deck, deck_ids[(i+1) % len(deck_ids)]], first=i%2)
        for _ in range(12):
            if not p['decision']:
                break
            for encoder, group in zip((old, new), samples):
                group.append(encoder.encode(p, ChoiceController(p, allow_concede=False)))
            p = env.step(env.baseline('fallback'))
    (a, va), (b, vb) = [net(collate(group)) for net, group in zip((src, dst), samples)]
    torch.testing.assert_close(a.probs, b.probs, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(va, vb, atol=2e-5, rtol=1e-5)
    if not torch.equal(a.probs.argmax(1), b.probs.argmax(1)):
        raise ValueError('Decision mismatch on old-deck probes')
    return dict(probes=len(va), maxProbabilityError=(a.probs-b.probs).abs().max().item(),
                maxValueError=(va-vb).abs().max().item())


def migrate(path, output, source_catalog=STAGE6):
    path, output = Path(path), Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to replace {output}')
    old = Encoder(json.loads(Path(source_catalog).read_text(encoding='utf8')))
    ckpt = load_checkpoint(path, old, evaluation_only=True)
    if ckpt['encoder'] != old.metadata:
        raise ValueError('Migration requires exact source metadata')
    cfg = dict(ckpt['config'])
    cfg.pop('stage7', None)
    with PokemonEnv() as env:
        new = Encoder(env.catalog())
        src, dst, err = remap(old, new, ckpt['model'], cfg)
        checks = check_policy(env, old, new, src, dst)
    info = dict(source=path.name, sourceUpdates=ckpt['progress']['updates'],
                sourceSteps=ckpt['progress']['steps'], sourceLayout=old.metadata['layoutFingerprint'],
                destinationLayout=new.metadata['layoutFingerprint'], oldCards=len(old.keys)-1,
                newCards=len(new.keys)-1, maxTableError=err, **checks)
    # No old optimizer, rollout counters or pool. This file cannot resume a run.
    data = dict(formatVersion=5, encoder=new.metadata, config=cfg, model=dst.state_dict(),
                architectureFingerprint=ckpt['architectureFingerprint'], migration=info,
                initializationOnly=True, progress=dict(steps=0, updates=0))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.pt') as tmp:
        torch.save(data, tmp)
        tmp.flush()
        os.link(tmp.name, output)
    atomic_json(str(output)+'.json', info)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-catalog', type=Path, default=STAGE6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(migrate(args.source, args.output, args.source_catalog), indent=2))
