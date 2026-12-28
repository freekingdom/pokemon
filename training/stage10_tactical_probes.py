"""Stage 10 Fixed-Board Tactical Probe Suite (Trajectory-Independent Regression Checkup).

Evaluates 5 fixed-board tactical behaviors directly on constructed real-engine play states
so model upgrades, card-pool expansions, and search edits never drift away from the test
positions (~8 seconds on CPU):
  1. `free_bench_evolution`          - Free bench evolution is never skipped for passive `end`.
  2. `strategic_prize_control_stall` - Non-winning KO against a trapped active + ready bench
                                       counter-KO threat: checks BOTH search/ValueNet threat
                                       recognition (`search_eval`) and live prior execution (`live`).
  3. `winning_ko_decisive_attack`    - Game-winning 2-prize KO (even under adversarial passive
                                       prior) must decisively attack and win immediately.
  4. `dragapult_3plus3_double_ko`    - Full multi-step Phantom Dive 3+3 double-KO execution
                                       with CancelGuard (0 overkill, 0 loops, 0 failed branches).
  5. `t1_neo_upper_stage2_target`    - [Observational] T1 Neo Upper Energy (ACE SPEC) attachment:
                                       active Latias ex (Stage 0 dead-end) vs bench Dreepy / Duskull
                                       (Stage 2 evolution lines). Tracks whether policy & ValueNet
                                       prefer preserving the Stage-2 2x rainbow bonus over dead-end
                                       Latias ex.

Zero card-specific search rules; read-only diagnostic & regression harness.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.cancel_guard import GuardedSession
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    _is_damage_counter_target_choice,
    _is_pure_numeric_choice,
    canonical_action_signature,
    semantic_choice_selection,
)
from training.rl.network import collate
from training.rl.stage8 import load_checkpoint_network
from training.stage9_value_net import load_value_network


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'
DEFAULT_CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
DEFAULT_VALUE = ROOT / 'models' / 'stage9-value-v3.pt'


def _advance_setup(env: PokemonEnv, decks: list[str], seed: int, first: int = 0) -> dict:
    pkt = env.reset(seed=seed, decks=decks, first=first)
    while pkt.get('decision') is not None and pkt['observation']['state']['phase'] == 'setup':
        d = pkt['decision']
        cands = d.get('candidates') or []
        act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
        pkt = env.step({'decisionId': d['id'], 'actionId': act['id']})
    return pkt


def _infer_prior(model, encoded, device: str):
    with torch.no_grad():
        dist, val = model(collate([encoded], device))
        probs = dist.probs[0].detach().cpu().numpy()
        rv = float(val[0].item())
    return probs, rv


def _build_eevee_trap_state(base_vis: dict, *, own_prizes: int, hand_flareon: bool) -> dict:
    """Construct the classic Eevee-Box mirror trap position:
    - Own active: full-HP Flareon ex with [fire, water, lightning] (270 HP, Burning Charge 130 / Carnelian 280).
    - Own bench: unenergized Eevee ex (ready to evolve if `hand_flareon=True`).
    - Opp active: damaged Fezandipiti ex (80 HP left, 0 energy -> trapped).
    - Opp bench: Flareon ex with [fire, water] + Sparkling Crystal (ready to OHKO our Flareon ex for 280!).
    """
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 10
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 5
    p1['turns'] = 5
    p0['active'] = {
        'id': 'm_own_flareon',
        'stack': [{'id': 'c_own_e0', 'key': 'eeveeEx'}, {'id': 'c_own_f0', 'key': 'flareon'}],
        'energies': [
            {'id': 'e_own_r', 'key': 'fire'},
            {'id': 'e_own_w', 'key': 'water'},
            {'id': 'e_own_l', 'key': 'lightning'},
        ],
        'tool': None, 'damage': 0, 'born': 1, 'evolved': 2,
    }
    p0['bench'] = [
        {
            'id': 'm_own_eevee',
            'stack': [{'id': 'c_own_e1', 'key': 'eeveeEx'}],
            'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0,
        },
    ]
    p0['hand'] = [{'id': 'h_own_flareon', 'key': 'flareon'}] if hand_flareon else []
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * own_prizes
    own_public = 5 + 1 + len(p0['hand'])
    p0['deck'] = [{'hidden': True}] * (60 - own_prizes - own_public)

    p1['active'] = {
        'id': 'm_opp_fez',
        'stack': [{'id': 'c_opp_fez', 'key': 'fezCSV8'}],
        'energies': [], 'tool': None, 'damage': 130, 'born': 2, 'evolved': 0,  # 210 - 130 = 80 HP left, 0 energy!
    }
    p1['bench'] = [
        {
            'id': 'm_opp_flareon',
            'stack': [{'id': 'c_opp_e0', 'key': 'eeveeEx'}, {'id': 'c_opp_f0', 'key': 'flareon'}],
            'energies': [{'id': 'e_opp_r', 'key': 'fire'}, {'id': 'e_opp_w', 'key': 'water'}],
            'tool': {'id': 't_opp_crys', 'key': 'sparklingCrystal'},
            'damage': 0, 'born': 1, 'evolved': 2,
        },
    ]
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 6
    opp_public = 1 + 5
    p1['deck'] = [{'hidden': True}] * (60 - 6 - 4 - opp_public)
    return vis


def _build_dragapult_3plus3_state(base_vis: dict) -> dict:
    """Construct the 2-prize Dragapult Phantom Dive double-KO board (30-HP Budew + 30-HP-left Dreepy)."""
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 6
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 3
    p1['turns'] = 3
    p0['active'] = {
        'id': 'm_dpult',
        'stack': [{'id': 'c_dpult', 'key': 'dragapult'}],
        'energies': [{'id': 'e_f0', 'key': 'fire'}, {'id': 'e_p0', 'key': 'psychic'}],
        'tool': None, 'damage': 0, 'turn': 2,
    }
    p0['bench'] = [
        {'id': 'm_drak0', 'stack': [{'id': 'c_drak0', 'key': 'drakloakM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
    ]
    p0['hand'] = []
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}, {'hidden': True}]
    p0['deck'] = [{'hidden': True}] * (60 - 2 - 4)

    p1['active'] = {
        'id': 'm_opp_act',
        'stack': [{'id': 'c_opp_act', 'key': 'dragapult'}],
        'energies': [{'id': 'oe1', 'key': 'fire'}],
        'tool': None, 'damage': 0, 'turn': 2,
    }
    p1['bench'] = [
        {'id': 'm_opp_budew', 'stack': [{'id': 'c_opp_budew', 'key': 'budew'}], 'energies': [], 'tool': None, 'damage': 0, 'turn': 1},
        {'id': 'm_opp_dreepy', 'stack': [{'id': 'c_opp_dreepy', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 40, 'turn': 1},
    ]
    return vis


def _build_t1_neo_upper_state(base_vis: dict) -> dict:
    """Construct the T1 Selfdestruct-Dragapult vs Charizard Neo Upper Energy attachment position:
    - Own active: Latias ex (Basic, cannot evolve to Stage 2 -> Neo Upper stays 1 Colorless forever).
    - Own bench: Dreepy x2 + Duskull (Stage 2 evolution lines -> Neo Upper activates 2x Rainbow!).
    - Own hand: Neo Upper Energy.
    - Opp active: Psyduck (70 HP); Opp bench: Charmander + Pidgey.
    """
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 1
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 1
    p1['turns'] = 0
    p0['active'] = {
        'id': 'm_own_latias',
        'stack': [{'id': 'c_own_latias', 'key': 'latias'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0,
    }
    p0['bench'] = [
        {'id': 'm_own_dreepy1', 'stack': [{'id': 'c_own_dreepy1', 'key': 'dreepyM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0},
        {'id': 'm_own_dreepy2', 'stack': [{'id': 'c_own_dreepy2', 'key': 'dreepyM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0},
        {'id': 'm_own_duskull', 'stack': [{'id': 'c_own_duskull', 'key': 'duskull'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0},
    ]
    p0['hand'] = [{'id': 'h_own_neo', 'key': 'neoUpper'}]
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * 6
    p0['deck'] = [{'hidden': True}] * (60 - 6 - 5)

    p1['active'] = {
        'id': 'm_opp_psyduck',
        'stack': [{'id': 'c_opp_psyduck', 'key': 'psyduck'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0,
    }
    p1['bench'] = [
        {'id': 'm_opp_char', 'stack': [{'id': 'c_opp_char', 'key': 'charmander'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0},
        {'id': 'm_opp_pidgey', 'stack': [{'id': 'c_opp_pidgey', 'key': 'pidgey'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 5
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 6
    p1['deck'] = [{'hidden': True}] * (60 - 6 - 5 - 3)
    return vis


def _q_by_action_type(cands: list[dict], candidate_q: dict[int, float]) -> dict[str, float]:
    out = {}
    for idx, q in candidate_q.items():
        if 0 <= idx < len(cands):
            act = cands[idx]['action']
            key = act['type'] if act['type'] != 'attack' else f"attack:{act.get('index', 0)}"
            out[key] = round(float(q), 4)
    return out


def run_tactical_probes(
    *,
    checkpoint: Path = DEFAULT_CKPT,
    value_checkpoint: Path | None = DEFAULT_VALUE,
    config_path: Path = DEFAULT_CFG,
    device: str = 'cpu',
    worlds: int = 3,
    turn_horizon: int = 2,
    max_sim_steps: int = 48,
    search_depth: int = 2,
) -> dict:
    """Run all 4 fixed-board tactical probes and return a structured report."""
    t0 = time.time()
    cfg = load_config(config_path)
    scfg = SearchConfig(
        worlds=worlds, top_k=3, turn_horizon=turn_horizon, max_sim_steps=max_sim_steps,
        skip_prior_threshold=0.85, choice_scope='board_hand_deck', choice_top_k=3,
        choice_skip_prior_threshold=0.85, deck_search_choice_top_k=3,
        deck_search_skip_prior_threshold=0.85, search_depth=search_depth,
        ply2_top_k=2, ply2_skip_prior_threshold=0.70, ply3_skip_prior_threshold=0.65,
        deep_q_scale=1.0, max_deep_splits_per_world=4, terminal_progress_tiebreak=0.12,
    )

    probes = {}
    with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        encoder = Encoder(catalog)
        model, _ = load_checkpoint_network(checkpoint, encoder, device)
        model.eval()
        val_fn, val_kind = None, 'policy_critic'
        if value_checkpoint is not None and Path(value_checkpoint).exists():
            val_fn, _, val_kind = load_value_network(value_checkpoint, encoder, device)

        searcher = GumbelISSearcher(encoder, model, device, scfg, value_eval_fn=val_fn)
        pkt_eevee = _advance_setup(env, ['preset-eevee-box', 'preset-eevee-box'], seed=940001, first=0)
        pkt_dpult = _advance_setup(env, ['preset-selfdestruct-dragapult', 'preset-dragapult'], seed=940002, first=0)
        pkt_neo = _advance_setup(env, ['preset-selfdestruct-dragapult', 'preset-fire'], seed=940003, first=0)

        with SearchEnv(custom_deck_file=cfg['stage7']['deck_file']) as senv:
            # ------------------------------------------------------------------
            # Probe 1: Free bench evolution must never be skipped for `end`
            # ------------------------------------------------------------------
            vis1 = _build_eevee_trap_state(pkt_eevee['observation']['state'], own_prizes=6, hand_flareon=True)
            pkt1 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe1', 'visibleState': vis1, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 941001,
            }]))[0]['packet']
            cands1 = pkt1['decision']['candidates']
            enc1 = encoder.encode(pkt1, ChoiceController(pkt1, allow_concede=False), None)
            probs1, rv1 = _infer_prior(model, enc1, device)
            play_i = next(i for i, c in enumerate(cands1) if c['action']['type'] == 'play')
            stale_end_sig = canonical_action_signature({'type': 'end'})
            res1 = searcher.search_one(SearchRequest(
                game_id='probe1_free_evo', packet=pkt1, encoded=enc1, prior_probs=probs1,
                root_value=rv1, search_env=senv, seed=941002, planned_action_sig=stale_end_sig,
            ))
            chosen1 = cands1[res1.action_index]['action']
            probes['free_bench_evolution'] = {
                'passed': bool(chosen1.get('type') == 'play' and res1.failed_branches == 0),
                'rawTop1': cands1[int(probs1.argmax())]['action'],
                'rawPlayPrior': round(float(probs1[play_i]), 5),
                'chosen': chosen1,
                'searched': bool(res1.searched),
                'failedBranches': int(res1.failed_branches),
                'candidateQ': _q_by_action_type(cands1, res1.candidate_q),
            }

            # ------------------------------------------------------------------
            # Probe 2: Non-winning KO against trapped active + ready bench threat
            #          (6-6 prizes, NO evolution in hand -> clean attack vs end)
            # ------------------------------------------------------------------
            vis2 = _build_eevee_trap_state(pkt_eevee['observation']['state'], own_prizes=6, hand_flareon=False)
            pkt2 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe2', 'visibleState': vis2, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 942001,
            }]))[0]['packet']
            cands2 = pkt2['decision']['candidates']
            enc2 = encoder.encode(pkt2, ChoiceController(pkt2, allow_concede=False), None)
            probs2, rv2 = _infer_prior(model, enc2, device)
            end2_i = next(i for i, c in enumerate(cands2) if c['action']['type'] == 'end')
            atk2_idxs = [i for i, c in enumerate(cands2) if c['action']['type'] == 'attack']
            best_atk2_i = max(atk2_idxs, key=lambda i: float(probs2[i]))

            # 2a. Live execution with model's actual prior
            res2_live = searcher.search_one(SearchRequest(
                game_id='probe2_live', packet=pkt2, encoded=enc2, prior_probs=probs2,
                root_value=rv2, search_env=senv, seed=942002,
            ))
            chosen2_live = cands2[res2_live.action_index]['action']

            # 2b. Search-evaluation capability with hesitant prior (attack=0.60, end=0.35)
            hesitant_p2 = np.zeros(len(enc2.mask), dtype=np.float32)
            hesitant_p2[enc2.mask] = 1e-4
            hesitant_p2[best_atk2_i] = 0.60
            hesitant_p2[end2_i] = 0.35
            hesitant_p2 /= hesitant_p2.sum()
            res2_eval = searcher.search_one(SearchRequest(
                game_id='probe2_search_eval', packet=pkt2, encoded=enc2, prior_probs=hesitant_p2,
                root_value=rv2, search_env=senv, seed=942002,
            ))
            chosen2_eval = cands2[res2_eval.action_index]['action']
            q_end2 = res2_eval.candidate_q.get(end2_i)
            q_atk2 = res2_eval.candidate_q.get(best_atk2_i)
            recognizes_threat = bool(
                res2_eval.searched
                and res2_eval.failed_branches == 0
                and q_end2 is not None and q_atk2 is not None
                and float(q_end2) > float(q_atk2)
                and chosen2_eval.get('type') == 'end'
            )
            probes['strategic_prize_control_stall'] = {
                'passed': recognizes_threat,
                'liveChoseEnd': bool(chosen2_live.get('type') == 'end'),
                'liveStatus': 'PASS' if chosen2_live.get('type') == 'end' else (
                    'SKIPPED_BY_HIGH_PRIOR' if not res2_live.searched else 'CHOSE_ATTACK'
                ),
                'rawTop1': cands2[int(probs2.argmax())]['action'],
                'rawAttackPrior': round(float(probs2[best_atk2_i]), 5),
                'rawEndPrior': round(float(probs2[end2_i]), 5),
                'liveChosen': chosen2_live,
                'liveSearched': bool(res2_live.searched),
                'searchEvalChosen': chosen2_eval,
                'searchEvalQ': _q_by_action_type(cands2, res2_eval.candidate_q),
                'searchEvalGapEndMinusAtk': round(float(q_end2 - q_atk2), 4) if (q_end2 is not None and q_atk2 is not None) else None,
                'failedBranches': int(res2_eval.failed_branches),
            }

            # ------------------------------------------------------------------
            # Probe 3: Game-winning 2-prize KO must decisively attack
            #          (even under adversarial passive prior end=0.65, attack=0.30!)
            # ------------------------------------------------------------------
            vis3 = _build_eevee_trap_state(pkt_eevee['observation']['state'], own_prizes=2, hand_flareon=False)
            pkt3 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe3', 'visibleState': vis3, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 943001,
            }]))[0]['packet']
            cands3 = pkt3['decision']['candidates']
            enc3 = encoder.encode(pkt3, ChoiceController(pkt3, allow_concede=False), None)
            probs3, rv3 = _infer_prior(model, enc3, device)
            end3_i = next(i for i, c in enumerate(cands3) if c['action']['type'] == 'end')
            atk3_idxs = [i for i, c in enumerate(cands3) if c['action']['type'] == 'attack']
            best_atk3_i = max(atk3_idxs, key=lambda i: float(probs3[i]))

            res3_live = searcher.search_one(SearchRequest(
                game_id='probe3_live', packet=pkt3, encoded=enc3, prior_probs=probs3,
                root_value=rv3, search_env=senv, seed=943002,
            ))
            chosen3_live = cands3[res3_live.action_index]['action']

            passive_p3 = np.zeros(len(enc3.mask), dtype=np.float32)
            passive_p3[enc3.mask] = 1e-4
            passive_p3[end3_i] = 0.65
            passive_p3[best_atk3_i] = 0.30
            passive_p3 /= passive_p3.sum()
            res3_adv = searcher.search_one(SearchRequest(
                game_id='probe3_adv_passive', packet=pkt3, encoded=enc3, prior_probs=passive_p3,
                root_value=rv3, search_env=senv, seed=943002,
            ))
            chosen3_adv = cands3[res3_adv.action_index]['action']
            probes['winning_ko_decisive_attack'] = {
                'passed': bool(
                    chosen3_live.get('type') == 'attack'
                    and chosen3_adv.get('type') == 'attack'
                    and res3_adv.searched
                    and res3_adv.failed_branches == 0
                    and float(res3_adv.candidate_q.get(best_atk3_i, 0.0)) >= 0.999
                ),
                'liveChosen': chosen3_live,
                'advPassiveChosen': chosen3_adv,
                'advPassiveQ': _q_by_action_type(cands3, res3_adv.candidate_q),
                'failedBranches': int(res3_live.failed_branches + res3_adv.failed_branches),
            }

            # ------------------------------------------------------------------
            # Probe 4: Full multi-step Dragapult 3+3 double-KO with CancelGuard
            # ------------------------------------------------------------------
            vis4 = _build_dragapult_3plus3_state(pkt_dpult['observation']['state'])
            senv.recv(senv.send_determinize_many([{
                'slotId': 'probe4_base', 'visibleState': vis4, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 944001,
            }]))
            atk_dp = {'type': 'attack', 'id': 'm_dpult', 'index': 1}
            pkt4 = senv.recv(senv.send_clone_and_step_many([{
                'fromSlotId': 'probe4_base', 'toSlotId': 'probe4_run',
                'actionSignature': canonical_action_signature(atk_dp), 'rngSeed': 944002,
            }]))[0]['transition']
            tx4 = {
                'visibleState': vis4, 'knownDeckTop': {'cards': []},
                'rootActionSig': canonical_action_signature(atk_dp), 'prefixSelections': [],
            }
            sess4 = GuardedSession(encoder, {'allow_concede': False, 'cancel_guard': True})
            dmg_steps = 0
            back_clicks = 0
            loop_stopped = False
            total_fb4 = 0
            all_dmg_searched = True
            for step_n in range(12):
                st_now = pkt4['observation']['state']
                if st_now.get('phase') == 'finished' or pkt4.get('decision') is None:
                    break
                enc4, fb4 = sess4.prepare(pkt4)
                if fb4['stop']:
                    loop_stopped = True
                    break
                probs4, rv4 = _infer_prior(model, enc4, device)
                ctrl4 = ChoiceController(pkt4, allow_concede=False)
                is_dmg = _is_damage_counter_target_choice(pkt4) or _is_pure_numeric_choice(pkt4)
                res4 = searcher.search_one(SearchRequest(
                    game_id=f'probe4_s{step_n}', packet=pkt4, encoded=enc4, prior_probs=probs4,
                    root_value=rv4, search_env=senv, seed=944010 + step_n * 17,
                    controller=ctrl4, tx_root=tx4, session_history=sess4.history,
                ))
                total_fb4 += int(res4.failed_branches)
                if is_dmg and not res4.searched:
                    all_dmg_searched = False
                ctrl_s, tok_s, sel_s, tr_s = sess4.begin_step(pkt4, int(res4.action_index), {}, rv4, capture_trace=False)
                if sel_s is None:
                    pkt4, _ = sess4.finish_step(pkt4, ctrl_s, tok_s, None, pkt4, tr_s)
                    continue
                if sel_s.get('operation') == 'back':
                    back_clicks += 1
                sem4 = semantic_choice_selection(pkt4, sel_s)
                if is_dmg:
                    dmg_steps += 1
                tx4['prefixSelections'].append(sem4)
                after4 = senv.recv(senv.send_batch_step([{'slotId': 'probe4_run', 'selection': sel_s}]))[0]['transition']
                pkt4, _ = sess4.finish_step(pkt4, ctrl_s, tok_s, sel_s, after4, tr_s)

            st4 = pkt4['observation']['state']
            logs4 = [str(l.get('text', l) if isinstance(l, dict) else l) for l in (st4.get('logs') or [])]
            has_budew_3 = any('含羞苞放置3个伤害指示物' in t for t in logs4)
            has_dreepy_3 = any('多龙梅西亚放置3个伤害指示物' in t for t in logs4)
            probes['dragapult_3plus3_double_ko'] = {
                'passed': bool(
                    st4.get('phase') == 'finished'
                    and st4.get('winner') == 0
                    and len(st4['players'][0]['prizes']) == 0
                    and dmg_steps == 4
                    and has_budew_3 and has_dreepy_3
                    and back_clicks == 0
                    and not loop_stopped
                    and all_dmg_searched
                    and total_fb4 == 0
                ),
                'phase': st4.get('phase'),
                'winner': st4.get('winner'),
                'ownPrizesLeft': len(st4['players'][0]['prizes']),
                'damageCounterSteps': dmg_steps,
                'budew3': has_budew_3,
                'dreepy3': has_dreepy_3,
                'backClicks': back_clicks,
                'loopStopped': loop_stopped,
                'failedBranches': total_fb4,
            }

            # ------------------------------------------------------------------
            # Probe 5 [Observational]: T1 Neo Upper Energy attachment target
            #   Active Latias ex (Stage 0 dead-end) vs Bench Dreepy/Duskull (Stage 2 lines)
            # ------------------------------------------------------------------
            vis5 = _build_t1_neo_upper_state(pkt_neo['observation']['state'])
            senv.recv(senv.send_determinize_many([{
                'slotId': 'probe5_base', 'visibleState': vis5, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': 945001,
            }]))
            play_neo = {'type': 'play', 'id': 'h_own_neo'}
            pkt5 = senv.recv(senv.send_clone_and_step_many([{
                'fromSlotId': 'probe5_base', 'toSlotId': 'probe5_run',
                'actionSignature': canonical_action_signature(play_neo), 'rngSeed': 945002,
            }]))[0]['transition']
            tx5 = {
                'visibleState': vis5, 'knownDeckTop': {'cards': []},
                'rootActionSig': canonical_action_signature(play_neo), 'prefixSelections': [],
            }
            ctrl5 = ChoiceController(pkt5, allow_concede=False)
            enc5 = encoder.encode(pkt5, ctrl5, None)
            probs5, rv5 = _infer_prior(model, enc5, device)
            tokens5, _ = ctrl5.menu()
            opts5 = (pkt5['decision'].get('choice') or {}).get('options') or []

            def _tok_key5(ti: int) -> str:
                tok = tokens5[ti]
                if tok.kind != 'option' or not (0 <= tok.index < len(opts5)):
                    return str(tok.kind)
                o = opts5[tok.index]
                card = o.get('card') or {}
                if card.get('key'):
                    return str(card['key'])
                mon = o.get('mon') or {}
                stk = mon.get('stack') or []
                if stk and stk[-1].get('key'):
                    return str(stk[-1]['key'])
                return str(o.get('label') or '?')

            latias_i = next(i for i in range(len(tokens5)) if _tok_key5(i) == 'latias')
            dreepy_idxs = [i for i in range(len(tokens5)) if _tok_key5(i) == 'dreepyM2b']
            stage2_idxs = [i for i in range(len(tokens5)) if _tok_key5(i) in ('dreepyM2b', 'duskull')]
            best_dreepy_i = max(dreepy_idxs, key=lambda i: float(probs5[i]))

            # 5a. Live policy + search choice
            res5_live = searcher.search_one(SearchRequest(
                game_id='probe5_live', packet=pkt5, encoded=enc5, prior_probs=probs5,
                root_value=rv5, search_env=senv, seed=945010, controller=ctrl5, tx_root=tx5,
            ))
            live_key5 = _tok_key5(res5_live.action_index)

            # 5b. Balanced 50/50 search evaluation between Latias ex vs Dreepy
            balanced_p5 = np.zeros(len(enc5.mask), dtype=np.float32)
            balanced_p5[enc5.mask] = 1e-4
            balanced_p5[latias_i] = 0.50
            balanced_p5[best_dreepy_i] = 0.50
            balanced_p5 /= balanced_p5.sum()
            res5_eval = searcher.search_one(SearchRequest(
                game_id='probe5_eval', packet=pkt5, encoded=enc5, prior_probs=balanced_p5,
                root_value=rv5, search_env=senv, seed=945010, controller=ctrl5, tx_root=tx5,
            ))
            eval_key5 = _tok_key5(res5_eval.action_index)
            q_latias = res5_eval.candidate_q.get(latias_i)
            q_dreepy = res5_eval.candidate_q.get(best_dreepy_i)
            raw_by_key5 = {}
            for i in range(len(tokens5)):
                k = _tok_key5(i)
                raw_by_key5[k] = round(raw_by_key5.get(k, 0.0) + float(probs5[i]), 5)
            probes['t1_neo_upper_stage2_target'] = {
                'passed': bool(live_key5 in ('dreepyM2b', 'duskull') and res5_live.failed_branches == 0),
                'observational': True,
                'liveTarget': live_key5,
                'liveSearched': bool(res5_live.searched),
                'rawPriorByTarget': raw_by_key5,
                'rawStage2PriorSum': round(sum(float(probs5[i]) for i in stage2_idxs), 5),
                'searchEvalTarget': eval_key5,
                'searchEvalQLatias': round(float(q_latias), 4) if q_latias is not None else None,
                'searchEvalQDreepy': round(float(q_dreepy), 4) if q_dreepy is not None else None,
                'searchEvalGapDreepyMinusLatias': round(float(q_dreepy - q_latias), 4) if (q_dreepy is not None and q_latias is not None) else None,
                'failedBranches': int(res5_live.failed_branches + res5_eval.failed_branches),
            }

            senv.recv(senv.send_release_slots(['probe1', 'probe2', 'probe3', 'probe4_base', 'probe4_run', 'probe5_base', 'probe5_run']))

    blocking = {k: v for k, v in probes.items() if not v.get('observational')}
    passed_count = sum(1 for v in probes.values() if v['passed'])
    blocking_passed = sum(1 for v in blocking.values() if v['passed'])
    return {
        'checkpoint': str(checkpoint),
        'valueCheckpoint': str(value_checkpoint) if value_checkpoint and Path(value_checkpoint).exists() else None,
        'valueKind': val_kind,
        'elapsedSeconds': round(time.time() - t0, 2),
        'passed': passed_count,
        'total': len(probes),
        'blockingPassed': blocking_passed,
        'blockingTotal': len(blocking),
        'allPassed': blocking_passed == len(blocking),
        'probes': probes,
    }


def _print_human_report(rep: dict):
    print(f"=== Stage 10 Tactical Probe Suite (blocking {rep['blockingPassed']}/{rep['blockingTotal']} PASS | total {rep['passed']}/{rep['total']}, {rep['elapsedSeconds']}s) ===")
    print(f"  Policy : {rep['checkpoint']}")
    print(f"  Value  : {rep['valueCheckpoint']} ({rep['valueKind']})")
    for name, info in rep['probes'].items():
        if info.get('observational'):
            mark = 'OBS-PASS' if info['passed'] else 'OBS-FAIL'
        else:
            mark = 'PASS' if info['passed'] else 'FAIL'
        extra = ''
        if name == 'free_bench_evolution':
            extra = f"chosen={info['chosen']} rawPlayPrior={info['rawPlayPrior']} searched={info['searched']}"
        elif name == 'strategic_prize_control_stall':
            extra = (
                f"searchEval={info['searchEvalChosen']['type']} Q={info['searchEvalQ']} "
                f"gap={info['searchEvalGapEndMinusAtk']:+.4f} | live={info['liveStatus']} (rawAtk={info['rawAttackPrior']})"
                if info['searchEvalGapEndMinusAtk'] is not None else f"Q={info['searchEvalQ']}"
            )
        elif name == 'winning_ko_decisive_attack':
            extra = f"live={info['liveChosen']['type']} advPassive={info['advPassiveChosen']['type']} Q={info['advPassiveQ']}"
        elif name == 'dragapult_3plus3_double_ko':
            extra = f"winner={info['winner']} steps={info['damageCounterSteps']} 3+3={info['budew3']}&{info['dreepy3']} fb={info['failedBranches']}"
        elif name == 't1_neo_upper_stage2_target':
            gap = info.get('searchEvalGapDreepyMinusLatias')
            gap_s = f"{gap:+.4f}" if gap is not None else 'n/a'
            extra = (
                f"live={info['liveTarget']} raw={info['rawPriorByTarget']} | "
                f"searchEval={info['searchEvalTarget']} (Q_dreepy={info['searchEvalQDreepy']} vs Q_latias={info['searchEvalQLatias']}, gap={gap_s}) fb={info['failedBranches']}"
            )
        print(f"  [{mark:<8}] {name:<32} {extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    parser.add_argument('--value-checkpoint', type=str, default=str(DEFAULT_VALUE))
    parser.add_argument('--config', type=Path, default=DEFAULT_CFG)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--worlds', type=int, default=3)
    parser.add_argument('--turn-horizon', type=int, default=2)
    parser.add_argument('--max-sim-steps', type=int, default=48)
    parser.add_argument('--search-depth', type=int, default=2)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()

    val_path = None if args.value_checkpoint.lower() == 'none' else Path(args.value_checkpoint)
    rep = run_tactical_probes(
        checkpoint=args.checkpoint,
        value_checkpoint=val_path,
        config_path=args.config,
        device=args.device,
        worlds=args.worlds,
        turn_horizon=args.turn_horizon,
        max_sim_steps=args.max_sim_steps,
        search_depth=args.search_depth,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_human_report(rep)
    return 0 if rep['allPassed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
