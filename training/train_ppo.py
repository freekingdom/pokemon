"""Explicit stage-one entry point. Nothing is trained at import or with --check."""
import argparse
import contextlib
from datetime import datetime,timezone
from functools import partial
import json
from pathlib import Path
import platform
import time
import uuid
import torch
from .pokemon_env import ParallelPokemonEnv,PokemonEnv
from .rl.encoding import DECK_IDS,Encoder
from .rl.choices import ChoiceController
from .rl.architectures import architecture_summary, build_policy_network
from .rl.ppo import CANCEL_CREDIT_MODES,PPO
from .rl.ppo_rlhf import AnchoredPPO
from .rl.rollout import Collector,lineup
from .rl.config import EXTENDED_CANCEL_CREDIT_MODES,load_config,resolve_device,validate_config
from .rl.checkpoint import atomic_json,save_checkpoint,load_checkpoint,move_optimizer_state
from .rl.deck_variants import DECK_SPLITS,resolve_deck_split,resolve_match_decks,variant_generator_fingerprint
from .rl.evaluation import evaluate_modes
from .rl.behavior import summarize_behavior
from .rl.retreat_ablation import summarize_retreats
from .rl.root_resources import (
    ARMS, RootResourceCollector, RootResourceEncoder, RootResourceSession, summarize_root_resources,
)
from .rl.self_play import (
    OpponentPool, SelfPlayCollector, evaluate_head_to_head, mixed_lineup, parse_decks, parse_learner_decks,
    parse_opponent_mix, resolve_mirror_ratio, summarize_by_opponent,
)
from .rl.session import PolicySession
from .rl import stage7
from .rl.stage7_audit import AuditSession
from .rl.stage7_eval import run_panel
from .rl.stage8 import load_reference_compat
from .rl.guarded_stage7 import GuardedCollector, guard_fingerprint, guard_summary, run_guarded_panel
from .rl.teacher import TeacherClient, teacher_fingerprint


def scheduled_learning_rate(cfg, steps):
    warmup = int(cfg.get('critic_warmup_steps', 0) or 0)
    if warmup > 0 and steps < warmup:
        return float(cfg.get('critic_warmup_lr') or max(float(cfg['learning_rate']) * 5.0, 1e-4))
    lr_start = float(cfg['learning_rate'])
    lr_end = cfg.get('learning_rate_end')
    if lr_end is None:
        return lr_start
    decay_steps = cfg.get('learning_rate_decay_steps')
    effective_steps = max(0, int(steps) - warmup)
    total = max(1, int(decay_steps if decay_steps is not None else max(1, int(cfg['total_steps']) - warmup)))
    frac = min(1.0, max(0.0, float(effective_steps) / float(total)))
    return lr_start + (float(lr_end) - lr_start) * frac


def check_worker(env, encoder):
    catalog=env.catalog()
    for key in ('rulesFingerprint','rootResourceFingerprint'):
        if catalog.get(key)!=encoder.catalog.get(key):
            raise ValueError('Rules or root resource projection changed; use a consistent checkout')


def main(argv=None):
    parser=argparse.ArgumentParser(description='PPO for preset decks and Stage7 custom pools; requires --train to update weights')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='validate dependencies, encoding and checkpoint; no optimizer or training')
    mode.add_argument('--train',action='store_true',help='explicitly start rollout collection and PPO updates')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--init-weights',type=Path,
                        help='initialize model weights from a compatible checkpoint (e.g. BC) into a new PPO run')
    parser.add_argument('--output',type=Path,help='new run directory; default is ../pokemon-training/<unique run>')
    parser.add_argument('--total-steps',type=int,help='total settled learner decisions, including resumed progress')
    parser.add_argument('--device',choices=['cpu','mps','cuda','auto'])
    parser.add_argument('--envs',type=int,help='number of parallel PokemonEnv workers (1..64)')
    parser.add_argument('--threads',type=int,help='PyTorch CPU thread count (1..32)')
    parser.add_argument('--rollout-steps',type=int,help='override rollout_steps per PPO update for a new run')
    parser.add_argument('--minibatch-size',type=int,help='override minibatch_size for a new run')
    parser.add_argument('--root-resource-ablation',choices=ARMS,
                        help='same-width control or root resource features for a separate run')
    parser.add_argument('--cancel-credit',choices=EXTENDED_CANCEL_CREDIT_MODES,
                        help='override cancel_credit_mode (joint, cancel_only, or repeat_joint) for a new run')
    parser.add_argument('--lr',type=float,help='override learning_rate for a new run (e.g. 0.0001)')
    parser.add_argument('--lr-end',type=float,help='optional final learning rate for linear decay over total_steps')
    parser.add_argument('--gamma',type=float,help='override discount factor gamma in [0, 1] for a new run (e.g. 0.985)')
    parser.add_argument('--opponent-mix',type=str,
                        help='comma-separated opponent weights for a new run, e.g. self_play=0.45,teacher=0.25,fallback=0.2,random=0.1')
    parser.add_argument('--self-play-pool-size',type=int,help='max frozen snapshots in self-play pool (1..64)')
    parser.add_argument('--self-play-snapshot-every',type=int,help='updates between adding self-play snapshots')
    parser.add_argument('--self-play-latest-prob',type=float,help='probability of picking newest pool snapshot (0..1)')
    parser.add_argument('--self-play-deterministic',action='store_true',help='use argmax for self-play opponent')
    parser.add_argument('--decks',type=str,
                        help='comma-separated preset deck IDs for a new run (default: preset-festival,preset-gholdengo)')
    parser.add_argument('--deck-split',choices=tuple(DECK_SPLITS),
                        help='frozen preset deck split (train8, heldout3, all11); mutually exclusive with --decks')
    parser.add_argument('--learner-decks',type=str,
                        help='optional comma-separated subset of --decks for learner specialization (e.g. preset-gholdengo); opponent still covers all --decks')
    parser.add_argument('--eval-every',type=int,
                        help='override eval_every (updates between periodic evaluations; 0 disables) for a new run')
    parser.add_argument('--eval-games-per-case',type=int,
                        help='override eval_games_per_case for a new run (e.g. 1 for 4-deck runs)')
    parser.add_argument('--variant-ratio',type=float,
                        help='fraction of rollout seats mutated into legal 60-card variants in [0, 1] for a new run')
    parser.add_argument('--variant-edits',type=int,
                        help='max single-card edits per generated 60-card variant (1..12) for a new run')
    parser.add_argument('--include-mirrors',action='store_true',
                        help='include Festival-vs-Festival and Gholdengo-vs-Gholdengo mirror matches (default 0.5 mirror ratio)')
    parser.add_argument('--mirror-ratio',type=float,
                        help='fraction of mirror matches in [0, 1] (e.g. 0.2 for 20%% mirrors / 80%% cross-deck)')
    args=parser.parse_args(argv)
    if args.resume and args.init_weights:
        parser.error('cannot combine --resume with --init-weights')
    if args.decks and args.deck_split:
        parser.error('cannot combine --decks with --deck-split')
    if args.include_mirrors and args.mirror_ratio is not None and args.mirror_ratio==0.0:
        parser.error('cannot combine --include-mirrors with --mirror-ratio 0')
    if args.resume and (args.config or args.cancel_credit or args.lr is not None or args.lr_end is not None
                        or args.gamma is not None or args.opponent_mix or args.decks or args.deck_split
                        or args.learner_decks or args.eval_every is not None
                        or args.eval_games_per_case is not None
                        or args.variant_ratio is not None or args.variant_edits is not None
                        or args.include_mirrors or args.mirror_ratio is not None
                        or args.self_play_pool_size is not None or args.self_play_snapshot_every is not None
                        or args.self_play_latest_prob is not None or args.self_play_deterministic
                        or args.rollout_steps is not None or args.minibatch_size is not None):
        parser.error('resume uses its saved configuration; only total-steps/device/envs/threads may be overridden')
    cfg=load_config(args.config)
    if args.deck_split:
        parsed_decks=list(resolve_deck_split(args.deck_split))
        cfg['decks']=parsed_decks
        cfg['deck_split']=args.deck_split
        cfg['multi_deck']=parsed_decks!=list(DECK_IDS)
    elif args.decks:
        parsed_decks=list(parse_decks(args.decks))
        cfg['decks']=parsed_decks
        cfg.pop('deck_split',None)
        cfg['multi_deck']=parsed_decks!=list(DECK_IDS)
    if args.learner_decks:
        cfg['learner_decks']=list(parse_learner_decks(args.learner_decks,cfg['decks']))
    if args.eval_every is not None:
        cfg['eval_every']=args.eval_every
    if args.eval_games_per_case is not None:
        cfg['eval_games_per_case']=args.eval_games_per_case
    if args.variant_ratio is not None:
        cfg['variant_ratio']=args.variant_ratio
    if args.variant_edits is not None:
        cfg['variant_edits']=args.variant_edits
    if args.cancel_credit:
        cfg['cancel_credit_mode']=args.cancel_credit
    if args.lr is not None:
        cfg['learning_rate']=args.lr
    if args.lr_end is not None:
        cfg['learning_rate_end']=args.lr_end
    if args.gamma is not None:
        cfg['gamma']=args.gamma
    if args.opponent_mix:
        cfg['opponent_mix']=parse_opponent_mix(args.opponent_mix)
    if args.self_play_pool_size is not None:
        cfg['self_play_pool_size']=args.self_play_pool_size
    if args.self_play_snapshot_every is not None:
        cfg['self_play_snapshot_every']=args.self_play_snapshot_every
    if args.self_play_latest_prob is not None:
        cfg['self_play_latest_prob']=args.self_play_latest_prob
    if args.self_play_deterministic:
        cfg['self_play_deterministic']=True
    if args.mirror_ratio is not None:
        cfg['mirror_ratio']=args.mirror_ratio
        cfg['include_mirrors']=args.mirror_ratio>0.0
    elif args.include_mirrors:
        cfg['include_mirrors']=True
    if args.rollout_steps is not None:
        cfg['rollout_steps']=args.rollout_steps
    if args.minibatch_size is not None:
        cfg['minibatch_size']=args.minibatch_size
    arm=args.root_resource_ablation
    make_env=partial(PokemonEnv,root_resources=bool(arm))
    make_train_env=lambda size,**kw: (ParallelPokemonEnv if size>1 else PokemonEnv)(size=size,root_resources=bool(arm),**kw)
    with make_env(size=1,max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env:
        catalog=env.catalog()
        encoder=RootResourceEncoder(catalog,arm) if arm else Encoder(catalog)
        loaded=load_checkpoint(args.resume,encoder) if args.resume else None
        init_loaded=load_checkpoint(args.init_weights,encoder,evaluation_only=True) if args.init_weights else None
        if init_loaded and (init_loaded.get('formatVersion')!=5 or init_loaded.get('encoder')!=encoder.metadata):
            raise ValueError('init-weights requires a checkpoint matching the current encoder schema')
        if loaded:
            if loaded.get('initializationOnly'):
                raise ValueError('Migrated files are for --init-weights, not --resume')
            cfg=dict(loaded['config'])
            if cfg.get('learning_rate_end') is not None and cfg.get('learning_rate_decay_steps') is None:
                cfg['learning_rate_decay_steps']=cfg['total_steps']
        elif init_loaded:
            init_cfg=init_loaded.get('config') or {}
            init_arch=init_cfg.get('architecture','mlp')
            if 'architecture' in cfg and cfg['architecture']!=init_arch:
                raise ValueError(f"Config architecture {cfg['architecture']!r} conflicts with init-weights architecture {init_arch!r}")
            for arch_key in ('architecture','attn_dim','attn_heads','attn_layers'):
                if arch_key in init_cfg:
                    if arch_key in cfg and cfg[arch_key]!=init_cfg[arch_key]:
                        raise ValueError(f"Config {arch_key}={cfg[arch_key]!r} conflicts with init-weights {arch_key}={init_cfg[arch_key]!r}")
                    cfg[arch_key]=init_cfg[arch_key]
            if args.config is None:
                for cap_key in ('hidden','embedding'):
                    if cap_key in init_cfg:
                        cfg[cap_key]=init_cfg[cap_key]
        if args.total_steps is not None:
            cfg['total_steps']=args.total_steps
        if cfg.get('learning_rate_end') is not None and cfg.get('learning_rate_decay_steps') is None:
            cfg['learning_rate_decay_steps']=cfg['total_steps']
        if args.device:
            cfg['device']=args.device
        if args.envs is not None:
            cfg['envs']=args.envs
        if args.threads is not None:
            cfg['threads']=args.threads
        validate_config(cfg)
        valid_deck_ids=[d['id'] for d in catalog.get('decks',[])]
        active_decks=parse_decks(cfg['decks'],valid_decks=valid_deck_ids)
        active_learner_decks=parse_learner_decks(cfg.get('learner_decks'),active_decks)
        use_self_play=bool(cfg.get('opponent_mix'))
        if cfg.get('multi_deck') and not use_self_play:
            raise ValueError('--decks (multi-deck) requires --opponent-mix')
        if active_learner_decks!=active_decks and not use_self_play:
            raise ValueError('--learner-decks subset specialization requires --opponent-mix')
        effective_mirror_ratio=resolve_mirror_ratio(cfg.get('include_mirrors',False),cfg.get('mirror_ratio'))
        if effective_mirror_ratio>0.0 and not use_self_play:
            raise ValueError('--include-mirrors / --mirror-ratio requires --opponent-mix')
        needs_teacher=bool(use_self_play and parse_opponent_mix(cfg['opponent_mix']).get('teacher',0.0)>0)
        current_teacher_fp=teacher_fingerprint() if needs_teacher else None
        if loaded and needs_teacher:
            saved_teacher_fp=loaded.get('progress',{}).get('teacherFingerprint')
            if not saved_teacher_fp:
                raise ValueError('Checkpoint is missing bound teacherFingerprint; cannot safely resume teacher opponent')
            if saved_teacher_fp!=current_teacher_fp:
                raise ValueError('Teacher fingerprint mismatch on resume; teacher code changed since checkpoint')
        device=resolve_device(cfg['device'])
        torch.set_num_threads(cfg['threads'])
        torch.manual_seed(cfg['seed'])
        if device=='cuda':
            torch.cuda.manual_seed_all(cfg['seed'])
        model=build_policy_network(encoder,cfg).to(device)
        if loaded:
            model.load_state_dict(loaded['model'],strict=True)
        elif init_loaded:
            model.load_state_dict(init_loaded['model'],strict=True)
        curriculum = reference = None
        guarded = False
        if 'stage7' in cfg:
            if arm or not (loaded or init_loaded):
                raise ValueError('Stage7 requires --init-weights or a Stage7 --resume, without ablation')
            if not loaded:
                stage7.bind_plan(cfg, catalog)
                cfg['stage7']['cancelGuardFingerprint'] = guard_fingerprint()
                cfg['stage7']['initialization'] = init_loaded.get('migration', {
                    'sourceSteps': init_loaded['progress']['steps']})
            # Keep legacy runs on their original sampling protocol when resuming.
            guarded = 'cancelGuardFingerprint' in cfg['stage7']
            if guarded and cfg['stage7']['cancelGuardFingerprint'] != guard_fingerprint():
                raise ValueError('Cancellation guard changed since checkpoint')
            curriculum = stage7.Curriculum(cfg, catalog)
            reference = load_reference_compat(cfg, encoder, device, resume=bool(loaded))
            if loaded and loaded['progress'].get('stage7Fingerprint') != stage7.fingerprint(cfg['stage7']):
                raise ValueError('Stage7 sampling, evaluation or audit code changed since checkpoint')
        if args.check:
            shapes=[]
            check_variants=0
            check_mix=parse_opponent_mix(cfg['opponent_mix']) if use_self_play else {'fallback':1.0}
            v_ratio=float(cfg.get('variant_ratio',0.0) or 0.0)
            v_edits=int(cfg.get('variant_edits',6) or 6)
            if curriculum:
                for custom in curriculum.custom.values():
                    p = env.reset(seed=cfg['seed'], decks=[custom, active_decks[0]], first=0)
                    model.act([encoder.encode(p, ChoiceController(p, allow_concede=False))],device,deterministic=True)

            for index in range(8):
                if curriculum:
                    spec,env_decks,var_meta=curriculum.match(index,check_mix)
                else:
                    spec=(mixed_lineup(index,cfg['seed'],check_mix,mirror_ratio=effective_mirror_ratio,
                                       decks=active_decks,learner_decks=active_learner_decks)
                          if active_decks!=DECK_IDS or active_learner_decks!=active_decks else lineup(index,cfg['seed']))
                    env_decks,var_meta=resolve_match_decks(
                        spec['decks'],catalog,seed=cfg['seed'],episode_index=index,
                        variant_ratio=v_ratio,max_edits=v_edits,
                    )
                check_variants+=sum(1 for flag in var_meta['variantsUsed'] if flag)
                p=env.reset(seed=spec['seed'],decks=env_decks,first=spec['first'])
                encoded=encoder.encode(p,ChoiceController(p,allow_concede=cfg.get('allow_concede',True)))
                model.act([encoded],device,deterministic=True)
                shapes.append(len(encoded.mask))
            arch_info=architecture_summary(cfg)
            print(json.dumps({'mode':'check_only','optimizerCreated':False,'trainingStarted':False,
                              **({'stage7Decks':list(curriculum.custom), 'cancelGuard':guarded, 'missing':curriculum.missing,
                                  'newCards':len(cfg['stage7']['new_keys']), 'reference':reference[0],
                                  'weights':cfg['stage7']['weights']} if curriculum else {}),
                              'pythonArchitecture':platform.machine(),'torch':str(torch.__version__),
                              'cudaAvailable':torch.cuda.is_available(),
                              'cudaDeviceName':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                              'mpsAvailable':torch.backends.mps.is_available(),'device':device,
                              'architecture':arch_info['architecture'],'architectureConfig':arch_info,
                              'parameters':sum(p.numel() for p in model.parameters()),'initialCandidateCounts':shapes,
                              'cardVocabulary':len(encoder.keys),'rulesFingerprint':encoder.metadata['rulesFingerprint'],
                              'layoutFingerprint':encoder.metadata['layoutFingerprint'],'checkpointValidated':bool(loaded or init_loaded),
                              'initWeightsValidated':bool(init_loaded),
                              'allowConcede':cfg.get('allow_concede',True),
                              'mergeZeroCostRetreat':cfg.get('merge_zero_cost_retreat',False),
                              'cancelCreditMode':cfg.get('cancel_credit_mode','joint'),
                              'learningRate':cfg['learning_rate'],
                              'learningRateEnd':cfg.get('learning_rate_end'),
                              'learningRateDecaySteps':cfg.get('learning_rate_decay_steps'),
                              'criticWarmupSteps':int(cfg.get('critic_warmup_steps',0) or 0),
                              'anchorKlCoef':float(cfg.get('anchor_kl_coef',0.0) or 0.0),
                              'anchorKlMode':cfg.get('anchor_kl_mode','reverse'),
                              'cancelZeroEntropy':bool(cfg.get('cancel_zero_entropy',False)),
                              'gamma':cfg['gamma'],
                              'evalEvery':cfg['eval_every'],
                              'deckSplit':cfg.get('deck_split'),
                              'decks':list(active_decks),
                              'learnerDecks':list(active_learner_decks),
                              'variantRatio':v_ratio,
                              'variantEdits':v_edits,
                              'variantGeneratorFingerprint':variant_generator_fingerprint() if v_ratio>0.0 else None,
                              'checkVariantsGenerated':check_variants,
                              'opponentMix':cfg.get('opponent_mix'),
                              'includeMirrors':effective_mirror_ratio>0.0,
                              'mirrorRatio':effective_mirror_ratio,
                              'teacherFingerprint':current_teacher_fp,
                              'selfPlayEnabled':bool(cfg.get('opponent_mix')),
                              'rootResourceArm':arm},ensure_ascii=False))
            return 0
    # Re-open after resume validation so saved env count/limits are respected.
    if args.output:
        output=args.output.expanduser().resolve()
    elif args.resume:
        source=args.resume.expanduser().resolve()
        output=source.parent.parent if source.parent.name=='checkpoints' else source.parent
    else:
        name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        output=Path(__file__).resolve().parents[2]/'pokemon-training'/name
    if output.exists() and not args.resume:
        raise ValueError('Output already exists; choose a new directory or explicitly resume')
    progress=dict(loaded['progress']) if loaded else {'steps':0,'updates':0,'episodes':0,'nextEpisode':0,'runId':uuid.uuid4().hex}
    if progress['steps']>=cfg['total_steps']:
        raise ValueError('Checkpoint already reached total_steps; specify a larger total')
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'manifest.json'
    previous_manifest=None
    if manifest.exists():
        previous_manifest=json.loads(manifest.read_text())
        if previous_manifest.get('encoder')!=encoder.metadata or previous_manifest.get('runId')!=progress.get('runId'):
            raise ValueError('Output directory belongs to another training run or rules/encoder version')
    init_weights_value=(previous_manifest.get('initWeights') if previous_manifest is not None else None) if args.resume else (
        str(args.init_weights.expanduser().resolve()) if args.init_weights else None
    )
    current_variant_fp=variant_generator_fingerprint() if float(cfg.get('variant_ratio',0.0) or 0.0)>0.0 else None
    if current_variant_fp is not None and args.resume and previous_manifest:
        if previous_manifest.get('variantGeneratorFingerprint') not in (None,current_variant_fp):
            raise ValueError('Manifest variantGeneratorFingerprint mismatch on resume')
    if needs_teacher:
        if args.resume:
            if previous_manifest and previous_manifest.get('teacherFingerprint') not in (None,current_teacher_fp):
                raise ValueError('Manifest teacherFingerprint mismatch on resume')
        else:
            progress['teacherFingerprint']=current_teacher_fp
    if curriculum:
        progress['stage7Fingerprint'] = stage7.fingerprint(cfg['stage7'])
        if not loaded:
            atomic_json(output/'catalog.json', catalog)
    pool=None
    pool_dir=output/'self_play_pool'
    saved_collector_rng=None
    saved_checkpoint_pool_files=set()
    if use_self_play:
        if arm:
            raise ValueError('Self-play opponent_mix is not combined with root_resource_ablation')
        pool=OpponentPool(
            encoder,cfg,device=device,
            max_size=cfg.get('self_play_pool_size',8),
            latest_prob=cfg.get('self_play_latest_prob',0.5),
            deterministic=cfg.get('self_play_deterministic',False),
        )
        if args.resume:
            expected_anchor=previous_manifest.get('selfPlayAnchorSha256') if previous_manifest else None
            bound_pool=progress.get('selfPlayPool')
            if bound_pool is None:
                raise ValueError('Checkpoint is missing version-bound selfPlayPool state')
            saved_collector_rng=pool.load_state_data(
                pool_dir,
                bound_pool,
                expected_anchor_sha256=expected_anchor,
                expected_steps=progress['steps'],
                expected_updates=progress['updates'],
            )
            if (output/'checkpoints').is_dir():
                for ckpt_file in (output/'checkpoints').glob('*.pt'):
                    try:
                        ckpt_meta=torch.load(ckpt_file,map_location='cpu',weights_only=True).get('progress',{}).get('selfPlayPool')
                    except Exception:
                        continue
                    if isinstance(ckpt_meta,dict):
                        if ckpt_meta.get('anchor',{}).get('file'):
                            saved_checkpoint_pool_files.add(ckpt_meta['anchor']['file'])
                        for snap_meta in ckpt_meta.get('snapshots',[]):
                            if snap_meta.get('file'):
                                saved_checkpoint_pool_files.add(snap_meta['file'])
        else:
            anchor_label='init' if args.init_weights else 'start'
            anchor_state=init_loaded['model'] if init_loaded else model.state_dict()
            pool.set_anchor(anchor_state,label=anchor_label)
    atomic_json(manifest,{'config':cfg,'encoder':encoder.metadata,'networkParameters':sum(p.numel() for p in model.parameters()),
                          'runId':progress.get('runId'),
                          'initWeights':init_weights_value,
                          'selfPlayAnchorSha256':pool.anchor_sha256 if pool is not None else (
                              previous_manifest.get('selfPlayAnchorSha256') if previous_manifest else None
                          ),
                          'teacherFingerprint':current_teacher_fp if needs_teacher else (
                              previous_manifest.get('teacherFingerprint') if previous_manifest else None
                          ),
                          'variantGeneratorFingerprint':current_variant_fp,
                          'reward':'game terminal +1/-1; repeated no-progress feedback and explicit policy-loop failure; no tactical bonuses','device':device})
    use_anchored_ppo = (
        int(cfg.get('critic_warmup_steps', 0) or 0) > 0
        or float(cfg.get('anchor_kl_coef', 0.0) or 0.0) > 0.0
        or bool(cfg.get('cancel_zero_entropy', False))
    )
    anchor_net = pool.anchor[1] if (pool is not None and pool.anchor is not None) else None
    optimizer = AnchoredPPO(model, cfg, device, anchor_model=anchor_net) if use_anchored_ppo else PPO(model, cfg, device)
    if loaded:
        optimizer.optimizer.load_state_dict(loaded['optimizer'])
        move_optimizer_state(optimizer.optimizer,device)
        torch.set_rng_state(loaded['torch_rng'])
    print(json.dumps({'mode':'training','output':str(output),'device':device,'startingProgress':{k:v for k,v in progress.items() if k!='selfPlayPool'}}),flush=True)
    start=time.monotonic()
    try:
        with make_train_env(size=cfg['envs'],max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as env, \
             (TeacherClient(workers=min(cfg['envs'],8)) if needs_teacher else contextlib.nullcontext(None)) as teacher:
            check_worker(env,encoder)
            if teacher is not None and teacher.fingerprint!=current_teacher_fp:
                raise ValueError('Teacher worker fingerprint mismatch; use a consistent checkout')
            if pool is not None:
                collector_class=GuardedCollector if guarded else SelfPlayCollector
                collector=collector_class(env,encoder,model,cfg,pool,device,progress['nextEpisode'],teacher=teacher,
                    session_factory=AuditSession if curriculum else PolicySession,
                    curriculum=curriculum,reference=reference)
                if saved_collector_rng is not None:
                    collector.rng.setstate(saved_collector_rng)
                else:
                    pool.export_state(
                        pool_dir,collector.rng.getstate(),
                        steps=progress['steps'],updates=progress['updates'],write_manifest=True,
                    )
            else:
                collector_class=RootResourceCollector if arm else Collector
                collector=collector_class(env,encoder,model,cfg,device,progress['nextEpisode'])
            checkpoint_every=cfg.get('checkpoint_every',1)
            snapshot_every=cfg.get('self_play_snapshot_every',10)
            eval_trace=cfg.get('eval_trace',True)
            while progress['steps']<cfg['total_steps']:
                records,episodes=collector.collect(min(cfg['rollout_steps'],cfg['total_steps']-progress['steps']))
                current_lr=scheduled_learning_rate(cfg,progress['steps'])
                for group in optimizer.optimizer.param_groups:
                    group['lr']=current_lr
                metrics=optimizer.update(records,current_steps=progress['steps']) if use_anchored_ppo else optimizer.update(records)
                metrics['learningRate']=current_lr
                progress.update(steps=progress['steps']+len(records),updates=progress['updates']+1,
                                episodes=progress['episodes']+len(episodes),nextEpisode=collector.episode_index)
                if pool is not None:
                    if progress['updates']%snapshot_every==0 and not metrics.get('criticWarmup'):
                        pool.add_snapshot(model.state_dict(),label=f"u{progress['updates']}")
                    # Persist any new pool weight files BEFORE atomically committing the checkpoint,
                    # and bind the exact pool manifest + collector RNG into progress['selfPlayPool'].
                    progress['selfPlayPool']=pool.export_state(
                        pool_dir,collector.rng.getstate(),
                        steps=progress['steps'],updates=progress['updates'],write_manifest=False,
                    )
                progress_log={k:v for k,v in progress.items() if k!='selfPlayPool'}
                metrics.update(behavior=summarize_behavior(episodes),retreat=summarize_retreats(episodes),
                               klDiagnostics=optimizer.last_kl_diagnostics,
                               progress=progress_log,elapsedSeconds=time.monotonic()-start,
                               rolloutEpisodes=len(episodes),
                               rolloutVariantSeats=sum(int(bool(e.get('learnerVariant')))+int(bool(e.get('opponentVariant'))) for e in episodes),
                               rolloutTruncated=sum(e['truncated'] for e in episodes),
                               rolloutPolicyLoops=sum(e['reason']=='policy_loop' for e in episodes),
                               loopPenalty=sum(e['appliedLoopPenalty'] for e in episodes))
                if pool is not None:
                    metrics['byOpponent']=summarize_by_opponent(episodes)
                    metrics['selfPlayPoolSize']=len(pool.entries())
                if curriculum:
                    metrics['stage7'] = stage7.summary(episodes)
                    if guarded:
                        metrics['cancelGuard'] = guard_summary(episodes)
                if arm:
                    metrics['rootResources']=summarize_root_resources(episodes)
                if progress['updates']%checkpoint_every==0 or progress['steps']>=cfg['total_steps']:
                    checkpoint=output/'checkpoints'/f"{progress['steps']:09d}.pt"
                    save_checkpoint(checkpoint,model,optimizer.optimizer,encoder,cfg,progress)
                    if pool is not None:
                        saved_checkpoint_pool_files.update(pool.referenced_files())
                save_checkpoint(output/'latest.pt',model,optimizer.optimizer,encoder,cfg,progress)
                if pool is not None:
                    atomic_json(pool_dir/'pool_state.json',progress['selfPlayPool'])
                    pool.prune_unreferenced(pool_dir,saved_checkpoint_pool_files|pool.referenced_files())
                for filename,rows in [('metrics.jsonl',[metrics]),('episodes.jsonl',episodes)]:
                    with (output/filename).open('a',encoding='utf8') as stream:
                        for row in rows:
                            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                print(json.dumps(metrics,ensure_ascii=False,allow_nan=False),flush=True)
                if curriculum:
                    if cfg['eval_every'] and (progress['updates']%cfg['eval_every']==0 or progress['steps']>=cfg['total_steps']):
                        panel = run_guarded_panel if guarded else run_panel
                        panel(env,encoder,model,cfg,curriculum,pool.anchor[1],reference[1],teacher,
                                  device,progress,output/'evaluations',seed=cfg['stage7']['eval_seed'])
                elif cfg['eval_every'] and progress['updates']%cfg['eval_every']==0:
                    with make_env(max_steps=cfg['max_steps'],max_turns=cfg['max_turns']) as evaluation_env:
                        check_worker(evaluation_env,encoder)
                        base=output/'evaluations'/f"{progress['steps']:09d}"
                        reports=evaluate_modes(evaluation_env,encoder,model,cfg,cfg['eval_games_per_case'],
                                               device=device,output=base.with_suffix('.json'),
                                               trace_path=base.with_suffix('.trace.jsonl') if eval_trace else None,
                                               metadata={'checkpointSteps':progress['steps'],'policy':'checkpoint',
                                                         'rootResourceArm':arm},
                                               session_factory=RootResourceSession if arm else PolicySession,
                                               include_mirrors=effective_mirror_ratio>0.0,
                                               decks=active_decks,learner_decks=active_learner_decks)
                        h2h_summary=None
                        if pool is not None and pool.anchor is not None:
                            anchor_name,anchor_model=pool.anchor
                            h2h_det=evaluate_head_to_head(
                                evaluation_env,encoder,model,cfg,encoder,anchor_model,cfg,
                                games_per_case=cfg['eval_games_per_case'],device=device,
                                deterministic=True,opponent_label=f'anchor:{anchor_name}',
                                include_mirrors=effective_mirror_ratio>0.0,
                                decks=active_decks,learner_decks=active_learner_decks,
                            )
                            atomic_json(output/'evaluations'/f"{progress['steps']:09d}-vs-anchor.json",h2h_det)
                            h2h_summary=h2h_det['summary']
                    eval_log={'evaluation':{mode:r['byOpponent'] for mode,r in reports.items()},
                              'steps':progress['steps']}
                    if h2h_summary is not None:
                        eval_log['vsAnchorDeterministic']=h2h_summary
                    print(json.dumps(eval_log,ensure_ascii=False,allow_nan=False),flush=True)
    except KeyboardInterrupt:
        print(json.dumps({'stopped':True,'lastCheckpoint':str(output/'latest.pt') if (output/'latest.pt').exists() else None,
                          'note':'Incomplete rollout discarded; resume from the last completed update'}),flush=True)
        return 130
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError) as error:
        raise SystemExit(str(error))
