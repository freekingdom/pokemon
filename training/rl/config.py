import json
from pathlib import Path
from .encoding import DECK_IDS

DEFAULT_CONFIG=Path(__file__).resolve().parents[1]/'configs'/'stage1.json'


def load_config(path=None):
    config=json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding='utf8'))
    validate_config(config)
    return config


def validate_config(c):
    if c.get('decks')!=list(DECK_IDS):
        raise ValueError('Stage one fixes decks to festival and gholdengo')
    ranges={'seed':(0,2**31-1),'threads':(1,8),'envs':(1,8),'max_steps':(8,100000),
            'max_turns':(1,10000),'total_steps':(1,100000000),'rollout_steps':(2,65536),
            'hidden':(32,1024),'embedding':(8,128),'epochs':(1,20),'minibatch_size':(2,4096),
            'eval_every':(0,10000),'eval_games_per_case':(1,1000)}
    for key,(lo,hi) in ranges.items():
        if type(c.get(key)) is not int or not lo<=c[key]<=hi:
            raise ValueError(f'{key} must be an integer in [{lo}, {hi}]')
    for key in ('learning_rate','clip_ratio','max_grad_norm','target_kl'):
        if type(c.get(key)) not in (int,float) or not 0<c[key]<=1:
            raise ValueError(f'Invalid {key}')
    for key in ('gamma','gae_lambda','entropy_coef','value_coef'):
        if type(c.get(key)) not in (int,float) or not 0<=c[key]<=1:
            raise ValueError(f'Invalid {key}')
    if c.get('device') not in ('cpu','mps','auto'):
        raise ValueError('Invalid device')
