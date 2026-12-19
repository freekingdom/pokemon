"""Versioned, atomic checkpoints outside application data and the code tree."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch
from .architectures import architecture_fingerprint
from .deck_variants import variant_generator_fingerprint


def atomic_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8') as stream:
            json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def move_optimizer_state(optimizer, device):
    """Move loaded optimizer state tensors to `device` so CPU checkpoints resume cleanly on CUDA/MPS."""
    target = torch.device(device)
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor) and key != 'step':
                state[key] = value.to(target)


def save_checkpoint(path,model,optimizer,encoder,config,progress):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    state={'formatVersion':5,'encoder':encoder.metadata,'config':config,'progress':progress,
           'model':_to_cpu(model.state_dict()),'optimizer':_to_cpu(optimizer.state_dict()),'torch_rng':torch.get_rng_state()}
    arch_fp=architecture_fingerprint((config or {}).get('architecture','mlp'))
    if arch_fp is not None:
        state['architectureFingerprint']=arch_fp
    if float((config or {}).get('variant_ratio',0.0) or 0.0)>0.0:
        state['variantGeneratorFingerprint']=variant_generator_fingerprint()
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    os.close(fd)
    try:
        torch.save(state,name)
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


# Only the previous two known layouts can be evaluated. Their full rule
# fingerprint includes the old adapters, so verify unchanged engine sources
# separately and rebuild the expected metadata from today's vocabulary.
_LEGACY_CORE='6e7d0a1ef4365850bcf4115234b87a8fa427547c6c03ad75b57d34b180d92ed5'
_LEGACY_RULES='a461fbf70d6437e5930987c560f6296000e626426d1d2d952d9cd1edea474da8'
_LEGACY_CODES={3:'92ab9bd45a0eab29f3b11808e1698150d6112149b0ca2e8d270362be0fc4729f',
               4:'b66d86f2d4880b77c52379f744320b4d2d35b983b8317712c32cb680e2eeb9b8'}

# Verified read-only evaluation compatibility for previous v5 / root-resource
# checkpoints whose feature layout and rules are identical to today's encoder.
# Old configs omit allow_concede and merge_zero_cost_retreat, so PolicySession
# evaluates them with their original behavior. Resuming training still requires
# an exact match with the current encoder metadata.
_HISTORICAL_V5_CODES = (
    'bb72c5f4453273d15e3fad569c2cedfa543a69a186f239c2b9a6d1266ce33f96',
    'cd8baf8c4c0c13ef37c2d256657ee604101b963515c6ab7249fde98624f6a888',
    'c311964234d6e872926793312e9cb69d8368e5a67c4f0d3ff2ce016ea8b858ad',
)
_HISTORICAL_V5_RULES = (
    'd8742a1e2ca1bc70def586043f7075b9228621a65eb552426e2086bd04ae6b5a',
)
_HISTORICAL_V7_CODES = (
    'd8426cd11afa09d1691f354917f381dcf46862484feaf15122290e2182cd46f2',
)
_HISTORICAL_V7_RULES = (
    'd1aed5b8170967fe793586de5913a9304d3df524d7cf7108bd42cbf03061f001',
)
_HISTORICAL_ROOT_RESOURCE_CODES = (
    'a3222dc10c40a00dc2fdcfc758d3ca5e9247c1e4261dedbbb94f89e209bb75d3',
)

# The special-Energy fix changes the JS projection fingerprint. The already
# trained control used zero for every new column. Match all other metadata
# exactly and permit only this known transition, only for frozen evaluation.
_ZERO_CONTROL_PROJECTIONS = {
    '09dfc1d658a0f38789d4c5e7515542eef11d9c120cd142b9f2b2e8ebf2fc67df':
        '6d13ec9b438fdb833f45c51ddbd78d8fa4675e9da3841e31bd1ee8f93ed3daee',
}


def _with_layout(metadata):
    expected = dict(metadata)
    expected.pop('layoutFingerprint', None)
    expected['layoutFingerprint'] = hashlib.sha256(
        json.dumps(expected, sort_keys=True).encode()
    ).hexdigest()
    return expected


def _historical_v5_metadata(encoder):
    from .encoding import Encoder
    metadata = encoder.metadata
    if not metadata.get('rootResourceArm'):
        base_v5 = Encoder(encoder.catalog, encoder_version=5).metadata
        rules_list = [base_v5['rulesFingerprint']]
        if encoder.catalog.get('coreFingerprint') == _LEGACY_CORE:
            for rf in _HISTORICAL_V5_RULES:
                if rf not in rules_list:
                    rules_list.append(rf)
        return [
            _with_layout(dict(base_v5, encoderCode=code, rulesFingerprint=rf))
            for code in _HISTORICAL_V5_CODES
            for rf in rules_list
        ] + [
            _with_layout(dict(Encoder(encoder.catalog, encoder_version=7).metadata, encoderCode=code, rulesFingerprint=rf))
            for code in _HISTORICAL_V7_CODES
            for rf in ([Encoder(encoder.catalog, encoder_version=7).metadata['rulesFingerprint']]
                       + ([r for r in _HISTORICAL_V7_RULES] if encoder.catalog.get('coreFingerprint') == _LEGACY_CORE else []))
        ]
    encoder_codes = [metadata['encoderCode'], *_HISTORICAL_V5_CODES]
    rr_codes = [metadata['rootResourceCode'], *_HISTORICAL_ROOT_RESOURCE_CODES]
    rr_fps = [metadata['rootResourceFingerprint']]
    if metadata.get('rootResourceArm') == 'control':
        previous = _ZERO_CONTROL_PROJECTIONS.get(metadata.get('rootResourceFingerprint'))
        if previous is not None:
            rr_fps.append(previous)
    candidates = []
    for enc_code in encoder_codes:
        for rr_code in rr_codes:
            for rr_fp in rr_fps:
                if (enc_code == metadata['encoderCode']
                        and rr_code == metadata['rootResourceCode']
                        and rr_fp == metadata['rootResourceFingerprint']):
                    continue
                candidates.append(_with_layout(dict(
                    metadata,
                    encoderCode=enc_code,
                    rootResourceCode=rr_code,
                    rootResourceFingerprint=rr_fp,
                )))
    return candidates


def _legacy_metadata(encoder,version):
    from .encoding import Encoder
    metadata=dict(Encoder(encoder.catalog,legacy=True).metadata,encoderCode=_LEGACY_CODES[version])
    if encoder.catalog.get('coreFingerprint')==_LEGACY_CORE:
        metadata['rulesFingerprint']=_LEGACY_RULES
    if version==3:
        metadata['creditAssignment']='resolved_engine_actions_v1'
    return _with_layout(metadata)


def load_checkpoint(path,encoder,model=None,optimizer=None,restore_rng=False,*,evaluation_only=False):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if evaluation_only and (optimizer is not None or restore_rng):
        raise ValueError('Evaluation cannot restore optimizer or RNG')
    version=data.get('formatVersion')
    legacy=(evaluation_only and not encoder.metadata.get('rootResourceArm')
            and version in _LEGACY_CODES and data.get('encoder')==_legacy_metadata(encoder,version))
    compatible_v5=(evaluation_only and version==5
                   and any(data.get('encoder')==expected for expected in _historical_v5_metadata(encoder)))
    if not legacy and not compatible_v5 and (version!=5 or data.get('encoder')!=encoder.metadata):
        raise ValueError(f'Checkpoint incompatible with encoder schema v{encoder.metadata["encoderVersion"]}. '
                         'Use matching code and ablation arm, or start a separate run.')
    ckpt_arch=(data.get('config') or {}).get('architecture','mlp')
    expected_arch_fp=architecture_fingerprint(ckpt_arch)
    if expected_arch_fp is not None and data.get('architectureFingerprint')!=expected_arch_fp:
        raise ValueError(f'Checkpoint architectureFingerprint mismatch for architecture={ckpt_arch!r}. '
                         'Use matching architecture code or start a separate run.')
    if not evaluation_only and float((data.get('config') or {}).get('variant_ratio',0.0) or 0.0)>0.0:
        expected_var_fp=variant_generator_fingerprint()
        if data.get('variantGeneratorFingerprint')!=expected_var_fp:
            raise ValueError('Checkpoint variantGeneratorFingerprint mismatch; deck_variants.py changed since checkpoint.')
    if model is not None:
        model.load_state_dict(data['model'],strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(data['optimizer'])
    if restore_rng:
        torch.set_rng_state(data['torch_rng'])
    return data
