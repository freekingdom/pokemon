"""Versioned, atomic checkpoints outside application data and the code tree."""
import json
import os
from pathlib import Path
import tempfile
import torch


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


def save_checkpoint(path,model,optimizer,encoder,config,progress):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    state={'formatVersion':3,'encoder':encoder.metadata,'config':config,'progress':progress,
           'model':model.state_dict(),'optimizer':optimizer.state_dict(), 'torch_rng':torch.get_rng_state()}
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    os.close(fd)
    try:
        torch.save(state,name)
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_checkpoint(path,encoder,model=None,optimizer=None,restore_rng=False):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('formatVersion')!=3 or data.get('encoder')!=encoder.metadata:
        raise ValueError('Checkpoint incompatible with rule-facts/credit schema v3. Keep old runs unchanged; use matching old code or start a new run directory.')
    if model is not None:
        model.load_state_dict(data['model'],strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(data['optimizer'])
    if restore_rng:
        torch.set_rng_state(data['torch_rng'])
    return data
