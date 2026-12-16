import json
from pathlib import Path
from .encoding import DECK_IDS
from .ppo import CANCEL_CREDIT_MODES
from .self_play import parse_opponent_mix

DEFAULT_CONFIG=Path(__file__).resolve().parents[1]/'configs'/'stage1.json'


def load_config(path=None):
    config=json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding='utf8'))
    validate_config(config)
    return config


def validate_config(c):
    if 'multi_deck' in c and type(c['multi_deck']) is not bool:
        raise ValueError('multi_deck must be a boolean')
    if c.get('multi_deck'):
        decks=c.get('decks')
        if (not isinstance(decks,list) or len(decks)<2 or len(set(decks))!=len(decks)
                or any(not isinstance(d,str) or not d.strip() for d in decks)):
            raise ValueError('multi_deck requires decks to be a list of at least 2 unique non-empty deck IDs')
    elif c.get('decks')!=list(DECK_IDS):
        raise ValueError('Stage one fixes decks to festival and gholdengo')
    if 'learner_decks' in c and c['learner_decks'] is not None:
        ldecks=c['learner_decks']
        if (not isinstance(ldecks,list) or not ldecks or len(set(ldecks))!=len(ldecks)
                or any(not isinstance(d,str) or not d.strip() or d not in c['decks'] for d in ldecks)):
            raise ValueError('learner_decks must be a non-empty unique list of deck IDs within decks')
    ranges={'seed':(0,2**31-1),'threads':(1,8),'envs':(1,8),'max_steps':(8,100000),
            'max_turns':(1,10000),'total_steps':(1,100000000),'rollout_steps':(2,65536),
            'hidden':(32,1024),'embedding':(8,128),'epochs':(1,20),'minibatch_size':(2,4096),
            'eval_every':(0,10000),'eval_games_per_case':(1,1000),'loop_review_after':(3,32),
            'loop_stop_after':(4,64),'trace_top_k':(0,256)}
    for key,(lo,hi) in ranges.items():
        if type(c.get(key)) is not int or not lo<=c[key]<=hi:
            raise ValueError(f'{key} must be an integer in [{lo}, {hi}]')
    for key in ('learning_rate','clip_ratio','max_grad_norm','target_kl'):
        if type(c.get(key)) not in (int,float) or not 0<c[key]<=1:
            raise ValueError(f'Invalid {key}')
    if 'learning_rate_end' in c and c['learning_rate_end'] is not None:
        lr_end=c['learning_rate_end']
        if type(lr_end) not in (int,float) or not 0<lr_end<=c['learning_rate']:
            raise ValueError('learning_rate_end must be in (0, learning_rate]')
    if 'learning_rate_decay_steps' in c and c['learning_rate_decay_steps'] is not None:
        decay_steps=c['learning_rate_decay_steps']
        if type(decay_steps) is not int or not 1<=decay_steps<=100000000:
            raise ValueError('learning_rate_decay_steps must be an integer in [1, 100000000]')
    for key in ('gamma','gae_lambda','entropy_coef','value_coef'):
        if type(c.get(key)) not in (int,float) or not 0<=c[key]<=1:
            raise ValueError(f'Invalid {key}')
    if c.get('device') not in ('cpu','mps','auto'):
        raise ValueError('Invalid device')
    for key in ('allow_concede','merge_zero_cost_retreat','eval_trace'):
        if key in c and type(c[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if 'checkpoint_every' in c:
        if type(c['checkpoint_every']) is not int or not 1<=c['checkpoint_every']<=10000:
            raise ValueError('checkpoint_every must be an integer in [1, 10000]')
    if 'cancel_credit_mode' in c and c['cancel_credit_mode'] not in CANCEL_CREDIT_MODES:
        raise ValueError(f'cancel_credit_mode must be one of {CANCEL_CREDIT_MODES}')
    if c['loop_stop_after']<=c['loop_review_after']:
        raise ValueError('loop_stop_after must exceed loop_review_after')
    for key in ('loop_penalty','loop_penalty_cap'):
        if type(c.get(key)) not in (int,float) or not 0<=c[key]<=1:
            raise ValueError(f'Invalid {key}')
    if c['loop_penalty']>c['loop_penalty_cap']:
        raise ValueError('loop_penalty exceeds its episode cap')
    if type(c.get('loop_failure_return')) not in (int,float) or not -1<=c['loop_failure_return']<0:
        raise ValueError('loop_failure_return must be in [-1,0)')
    if 'opponent_mix' in c and c['opponent_mix'] is not None:
        parse_opponent_mix(c['opponent_mix'])
    if 'self_play_pool_size' in c:
        if type(c['self_play_pool_size']) is not int or not 1<=c['self_play_pool_size']<=64:
            raise ValueError('self_play_pool_size must be an integer in [1, 64]')
    if 'self_play_snapshot_every' in c:
        if type(c['self_play_snapshot_every']) is not int or not 1<=c['self_play_snapshot_every']<=1000:
            raise ValueError('self_play_snapshot_every must be an integer in [1, 1000]')
    if 'self_play_latest_prob' in c:
        if type(c['self_play_latest_prob']) not in (int,float) or not 0<=c['self_play_latest_prob']<=1:
            raise ValueError('self_play_latest_prob must be in [0, 1]')
    if 'self_play_deterministic' in c and type(c['self_play_deterministic']) is not bool:
        raise ValueError('self_play_deterministic must be a boolean')
    if 'include_mirrors' in c and type(c['include_mirrors']) is not bool:
        raise ValueError('include_mirrors must be a boolean')
    if 'mirror_ratio' in c and c['mirror_ratio'] is not None:
        mr=c['mirror_ratio']
        if type(mr) not in (int,float) or not 0<=mr<=1:
            raise ValueError('mirror_ratio must be in [0, 1]')
        if 'include_mirrors' in c:
            if c['include_mirrors'] and mr==0:
                raise ValueError('include_mirrors=True conflicts with mirror_ratio=0')
            if not c['include_mirrors'] and mr>0:
                raise ValueError('include_mirrors=False conflicts with mirror_ratio>0')
