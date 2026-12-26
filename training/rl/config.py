import json
from pathlib import Path
import torch
from .architectures import ARCHITECTURES
from .deck_variants import DECK_SPLITS
from .encoding import DECK_IDS
from .ppo import CANCEL_CREDIT_MODES

EXTENDED_CANCEL_CREDIT_MODES = (*CANCEL_CREDIT_MODES, 'repeat_joint')
from .self_play import parse_opponent_mix

DEFAULT_CONFIG=Path(__file__).resolve().parents[1]/'configs'/'stage1.json'


def resolve_device(name):
    """Resolve training/eval device ('cpu', 'mps', 'cuda', or 'auto') without mutating hashed network.py."""
    if name=='auto':
        if torch.cuda.is_available():
            return 'cuda'
        return 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available in this PyTorch installation')
    if name=='mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available in this PyTorch/macOS installation')
    if name not in ('cpu','mps','cuda'):
        raise ValueError('device must be cpu, mps, cuda or auto')
    return name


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
    ranges={'seed':(0,2**31-1),'threads':(1,32),'envs':(1,64),'max_steps':(8,100000),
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
    if c.get('device') not in ('cpu','mps','cuda','auto'):
        raise ValueError('Invalid device')
    for key in ('allow_concede','merge_zero_cost_retreat','eval_trace'):
        if key in c and type(c[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if 'checkpoint_every' in c:
        if type(c['checkpoint_every']) is not int or not 1<=c['checkpoint_every']<=10000:
            raise ValueError('checkpoint_every must be an integer in [1, 10000]')
    if 'cancel_credit_mode' in c and c['cancel_credit_mode'] not in EXTENDED_CANCEL_CREDIT_MODES:
        raise ValueError(f'cancel_credit_mode must be one of {EXTENDED_CANCEL_CREDIT_MODES}')
    if 'critic_warmup_steps' in c and c['critic_warmup_steps'] is not None:
        cw = c['critic_warmup_steps']
        if type(cw) is not int or not 0 <= cw <= 10000000:
            raise ValueError('critic_warmup_steps must be an integer in [0, 10000000]')
    if 'critic_warmup_lr' in c and c['critic_warmup_lr'] is not None:
        cwlr = c['critic_warmup_lr']
        if type(cwlr) not in (int, float) or not 0 < cwlr <= 1:
            raise ValueError('critic_warmup_lr must be in (0, 1]')
    if 'anchor_kl_coef' in c and c['anchor_kl_coef'] is not None:
        ak = c['anchor_kl_coef']
        if type(ak) not in (int, float) or not 0 <= ak <= 10:
            raise ValueError('anchor_kl_coef must be in [0, 10]')
    if 'anchor_kl_mode' in c and c['anchor_kl_mode'] is not None:
        if c['anchor_kl_mode'] not in ('reverse', 'forward'):
            raise ValueError('anchor_kl_mode must be reverse or forward')
    if 'cancel_zero_entropy' in c and type(c['cancel_zero_entropy']) is not bool:
        raise ValueError('cancel_zero_entropy must be a boolean')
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
    if 'architecture' in c and c['architecture'] is not None:
        if c['architecture'] not in ARCHITECTURES:
            raise ValueError(f'architecture must be one of {ARCHITECTURES}')
    if 'attn_dim' in c and c['attn_dim'] is not None:
        if type(c['attn_dim']) is not int or not 32<=c['attn_dim']<=512:
            raise ValueError('attn_dim must be an integer in [32, 512]')
    if 'attn_heads' in c and c['attn_heads'] is not None:
        if type(c['attn_heads']) is not int or not 1<=c['attn_heads']<=16:
            raise ValueError('attn_heads must be an integer in [1, 16]')
    if 'attn_layers' in c and c['attn_layers'] is not None:
        if type(c['attn_layers']) is not int or not 1<=c['attn_layers']<=6:
            raise ValueError('attn_layers must be an integer in [1, 6]')
    if c.get('architecture')=='entity_attention' or 'attn_dim' in c or 'attn_heads' in c:
        ad=c.get('attn_dim',128)
        ah=c.get('attn_heads',4)
        if ad%ah!=0:
            raise ValueError(f'attn_dim ({ad}) must be divisible by attn_heads ({ah})')
    if 'deck_split' in c and c['deck_split'] is not None:
        if c['deck_split'] not in DECK_SPLITS:
            raise ValueError(f'deck_split must be one of {tuple(DECK_SPLITS)}')
        expected_split=list(DECK_SPLITS[c['deck_split']])
        if c.get('decks')!=expected_split:
            raise ValueError(f'deck_split={c["deck_split"]!r} conflicts with decks={c.get("decks")!r}')
    if 'variant_ratio' in c and c['variant_ratio'] is not None:
        vr=c['variant_ratio']
        if isinstance(vr,bool) or type(vr) not in (int,float) or not 0<=float(vr)<=1:
            raise ValueError('variant_ratio must be a number in [0, 1]')
    if 'variant_edits' in c and c['variant_edits'] is not None:
        ve=c['variant_edits']
        if type(ve) is not int or not 1<=ve<=12:
            raise ValueError('variant_edits must be an integer in [1, 12]')
