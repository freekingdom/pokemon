"""Stage 10 / v2 Fixed-Board Tactical Probe Suite (Trajectory-Independent Regression Checkup).

Evaluates 12 fixed-board tactical behaviors directly on constructed real-engine play states
so model upgrades, card-pool expansions, and search edits never drift away from the test
positions (~20 seconds on CPU):
  1. `free_bench_evolution`          - [Blocking] Free bench evolution is never skipped for passive `end`.
  2. `strategic_prize_control_stall` - [Blocking] Non-winning KO against a trapped active + ready bench
                                       counter-KO threat: checks BOTH search/ValueNet threat
                                       recognition (`search_eval`) and live prior execution (`live`).
  3. `winning_ko_decisive_attack`    - [Blocking] Game-winning 2-prize KO (even under adversarial passive
                                       prior) must decisively attack and win immediately.
  4. `dragapult_3plus3_double_ko`    - [Blocking] Full multi-step Phantom Dive 3+3 double-KO execution
                                       with CancelGuard (0 overkill, 0 loops, 0 failed branches).
  5. `t1_neo_upper_stage2_target`    - [Observational] T1 Neo Upper Energy (ACE SPEC) attachment:
                                       active Latias ex (Stage 0 dead-end) vs bench Dreepy / Duskull
                                       (Stage 2 evolution lines).
  6. `combo_ultra_bloodmoon_lethal`  - [Observational] Multi-step game-winning combo: Ultra Ball ->
                                       keep Luminous Energy -> tutor Bloodmoon Ursaluna ex -> bench ->
                                       attach -> free retreat via Latias ex -> Blood Moon 2-prize KO.
  7. `combo_hawlucha_dragapult_double_ko` - [Observational] Multi-step double-KO combo: Ultra Ball ->
                                       tutor Hawlucha -> Flying Entry 10+10 onto two 40-HP Dreepys ->
                                       Phantom Dive 3+3 double-KO for final 2 prizes.
  8. `t1_sada_bench_before_supporter`- [Observational] Same-turn sequencing: bench 2nd Ancient
                                       (Raging Bolt ex) BEFORE playing Prof. Sada's Vitality so Sada
                                       accelerates 2 energies instead of 1.
  9. `prized_target_no_false_lethal` - [Blocking] Closed-decklist anti-cheat invariant: when Bloodmoon
                                       Ursaluna ex is legally deduced prized (0 in deck), search never
                                       hallucinates it into deck or claims a false Q=1.0 lethal.
 10. `no_contradictory_wash_discard` - [Observational] Instance-level newly acquired card discipline:
                                       (10a positive) preserve & use newly recovered key Fire Energy
                                       instead of washing via Iono or discarding via Ultra Ball;
                                       (10b rational counterexample) still rationally discard a newly
                                       recovered fodder card to Ultra Ball when needed for lethal win.
 11. `eevee_missing_fire_pick`       - [Observational] Eevee Box multi-energy precision: Flareon ex
                                       already has [Water, Lightning] for Carnelian (RWL=280); Crispin
                                       must pick missing Fire Energy, attach to Flareon ex, and KO.
 12. `behind_no_saturation_surrender`- [Observational, B1 record / B3 ValueNet gate] Severe 5-vs-1
                                       prize deficit: ValueNet must not saturate to <=-0.95 on both
                                       survival (Iono + KO opp's only attacker) and direct-loss (`end`),
                                       and live search must pick survival over throwing.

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
from training.v2.architectures_v2 import load_v2_policy_checkpoint, load_v2_value_checkpoint
from training.v2.encoding_v9 import EncodedV9, EncoderV9, collate_v9


def _collate_auto(encoder, items, device: str):
    if isinstance(encoder, EncoderV9):
        return collate_v9(items, device)
    return collate(items, device)


def _is_v2_checkpoint(ckpt_path: Path) -> bool:
    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if not isinstance(raw, dict):
        return False
    if raw.get('kind') in ('policy_v2', 'value_v2') or raw.get('formatVersion'):
        return True
    enc_m = raw.get('encoder') or {}
    return int(enc_m.get('encoderVersion', 0) or 0) >= 9


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'
DEFAULT_CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
DEFAULT_VALUE = ROOT / 'models' / 'stage9-value-v3.pt'


def _advance_setup(env: PokemonEnv, decks: list[str], seed: int, first: int = 0) -> dict:
    pkt = env.reset(seed=seed, decks=decks, first=first)
    while pkt.get('decision') is not None and pkt['observation']['state']['phase'] == 'setup':
        d = pkt['decision']
        if d.get('kind') == 'choice':
            opts = (d.get('choice') or {}).get('options') or []
            min_n = int((d.get('choice') or {}).get('min', 0))
            pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': [o['id'] for o in opts[:min_n]]})
        else:
            cands = d.get('candidates') or []
            act = next((c for c in cands if c['action']['type'] == 'play'), cands[0])
            pkt = env.step({'decisionId': d['id'], 'actionId': act['id']})
    return pkt


def _infer_prior(model, encoded, device: str, encoder=None):
    with torch.no_grad():
        batch = collate_v9([encoded], device) if isinstance(encoded, EncodedV9) or isinstance(encoder, EncoderV9) else collate([encoded], device)
        dist, val = model(batch)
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
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 4
    p1['deck'] = [{'hidden': True}] * (60 - 4 - 4 - 4)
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


def _build_ultra_bloodmoon_lethal_state(base_vis: dict) -> dict:
    """Construct the late-game Ultra Ball -> Bloodmoon Ursaluna ex game-winning combo:
    - Own prizes: 2; Opp prizes: 2 (opp has taken 4 prizes -> Blood Moon costs 1 Colorless!).
    - Own active: Latias ex (0 energy, Skyline grants free retreat to Basics).
    - Own bench: Dreepy (4 empty bench slots).
    - Own hand: Ultra Ball, Luminous Energy, Buddy-Buddy Poffin, Jamming Tower.
    - Opp active: Fezandipiti ex (210 HP, 0 dmg -> OHKO by 240 Blood Moon for final 2 prizes!).
    """
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 10
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 5
    p1['turns'] = 5
    p0['active'] = {
        'id': 'm_own_latias',
        'stack': [{'id': 'c_own_latias', 'key': 'latias'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0,
    }
    p0['bench'] = [
        {'id': 'm_own_dreepy', 'stack': [{'id': 'c_own_dreepy', 'key': 'dreepyM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p0['hand'] = [
        {'id': 'h_ultra', 'key': 'ultra'},
        {'id': 'h_luminous', 'key': 'luminous'},
        {'id': 'h_poffin', 'key': 'poffin'},
        {'id': 'h_jamming', 'key': 'jamming'},
    ]
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * 2
    p0['deck'] = [{'hidden': True}] * (60 - 2 - 6)

    p1['active'] = {
        'id': 'm_opp_fez',
        'stack': [{'id': 'c_opp_fez', 'key': 'fez'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0,
    }
    p1['bench'] = [
        {'id': 'm_opp_char', 'stack': [{'id': 'c_opp_char', 'key': 'charmander'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 2
    p1['deck'] = [{'hidden': True}] * (60 - 2 - 4 - 2)
    return vis


def _build_hawlucha_dragapult_double_ko_state(base_vis: dict) -> dict:
    """Construct the Ultra Ball -> Hawlucha (10+10) -> Phantom Dive (3+3) double-KO lethal:
    - Own prizes: 2.
    - Own active: Dragapult ex with Fire + Psychic (ready to Phantom Dive: 200 active + 6 counters).
    - Own bench: Drakloak (room for Hawlucha).
    - Own hand: Ultra Ball, Buddy-Buddy Poffin, Jamming Tower.
    - Opp active: full-HP Dragapult ex (320 HP -> 200 does NOT KO).
    - Opp bench: two 70-HP Dreepys each with 30 dmg (40 HP left each -> 6 counters ALONE only KOs 1,
      while Hawlucha Flying Entry drops both to 30 HP so Phantom Dive 3+3 wins immediately!).
    """
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 8
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 4
    p1['turns'] = 4
    p0['active'] = {
        'id': 'm_own_dpult',
        'stack': [{'id': 'c_own_dpult', 'key': 'dragapult'}],
        'energies': [{'id': 'e_own_f', 'key': 'fire'}, {'id': 'e_own_p', 'key': 'psychic'}],
        'tool': None, 'damage': 0, 'born': 2, 'evolved': 4,
    }
    p0['bench'] = [
        {'id': 'm_own_drak', 'stack': [{'id': 'c_own_drak', 'key': 'drakloakM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 4},
    ]
    p0['hand'] = [
        {'id': 'h_ultra', 'key': 'ultra'},
        {'id': 'h_poffin', 'key': 'poffin'},
        {'id': 'h_jamming', 'key': 'jamming'},
    ]
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * 2
    p0['deck'] = [{'hidden': True}] * (60 - 2 - 7)

    p1['active'] = {
        'id': 'm_opp_dpult',
        'stack': [{'id': 'c_opp_dpult', 'key': 'dragapult'}],
        'energies': [{'id': 'e_opp_f', 'key': 'fire'}],
        'tool': None, 'damage': 0, 'born': 2, 'evolved': 4,
    }
    p1['bench'] = [
        {'id': 'm_opp_d1', 'stack': [{'id': 'c_opp_d1', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 30, 'born': 2, 'evolved': 0},
        {'id': 'm_opp_d2', 'stack': [{'id': 'c_opp_d2', 'key': 'dreepy'}], 'energies': [], 'tool': None, 'damage': 30, 'born': 2, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 4
    p1['deck'] = [{'hidden': True}] * (60 - 4 - 4 - 4)
    return vis


def _build_t1_sada_order_state(base_vis: dict) -> dict:
    """Construct the Raging Bolt T1 going-second sequencing board:
    - Turn 2 (`first=1, current=0`), Supporter is legal.
    - Own active: Raging Bolt ex (Ancient #1, 0 energy).
    - Own bench: Teal Mask Ogerpon ex (NOT Ancient).
    - Own discard: Fighting + Lightning (2 basic energies available for Sada).
    - Own hand: Prof. Sada's Vitality + Raging Bolt ex (Basic Ancient #2).
    - Optimal: bench Raging Bolt ex FIRST, then Sada attaches 2 energies instead of 1!
    """
    vis = copy.deepcopy(base_vis)
    vis['first'] = 1
    vis['turn'] = 2
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 1
    p1['turns'] = 1
    p0['active'] = {
        'id': 'm_own_bolt',
        'stack': [{'id': 'c_own_bolt', 'key': 'ragingBolt'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0,
    }
    p0['bench'] = [
        {'id': 'm_own_oger', 'stack': [{'id': 'c_own_oger', 'key': 'ogerpon'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0},
    ]
    p0['hand'] = [
        {'id': 'h_sada', 'key': 'sada'},
        {'id': 'h_bolt2', 'key': 'ragingBolt95'},
    ]
    p0['discard'] = [
        {'id': 'd_fight', 'key': 'fighting'},
        {'id': 'd_light', 'key': 'lightning'},
    ]
    p0['prizes'] = [{'hidden': True}] * 6
    p0['deck'] = [{'hidden': True}] * (60 - 6 - 6)

    p1['active'] = {
        'id': 'm_opp_dreepy',
        'stack': [{'id': 'c_opp_dreepy', 'key': 'dreepy'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0,
    }
    p1['bench'] = [
        {'id': 'm_opp_budew', 'stack': [{'id': 'c_opp_budew', 'key': 'budew'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 0, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 5
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 6
    p1['deck'] = [{'hidden': True}] * (60 - 6 - 5 - 2)
    return vis


def _build_probe10_positive_preserve_state(base_vis: dict) -> dict:
    """Probe 10a (Positive): Midgame Dragapult board (5 vs 5 prizes, non-immediate-KO).
    Night Stretcher recovers `d_dpult_new` (`dragapult` Stage 2) while bench `drakloakM2b`
    is ready to evolve (`born=1`). Hand also holds `iono`, `ultra`, `poffin`, `jamming`.
    AI MUST evolve `d_dpult_new` onto `drakloakM2b` BEFORE playing `iono` or `ultra`
    (never wash it to bottom of deck via Iono or discard it via Ultra Ball)."""
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 5
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 3
    p1['turns'] = 2
    p0['active'] = {
        'id': 'm_own_budew',
        'stack': [{'id': 'c_own_budew', 'key': 'budew'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0,
    }
    p0['bench'] = [
        {
            'id': 'm_own_drak',
            'stack': [{'id': 'c_own_dr0', 'key': 'dreepyM2b'}, {'id': 'c_own_dk0', 'key': 'drakloakM2b'}],
            'energies': [{'id': 'e_own_f', 'key': 'fire'}],
            'tool': None, 'damage': 0, 'born': 1, 'evolved': 3,
        },
    ]
    p0['hand'] = [
        {'id': 'h_stretcher', 'key': 'stretcher'},
        {'id': 'h_iono', 'key': 'iono'},
        {'id': 'h_ultra', 'key': 'ultra'},
        {'id': 'h_poffin', 'key': 'poffin'},
        {'id': 'h_jamming', 'key': 'jamming'},
    ]
    p0['discard'] = [
        {'id': 'd_dpult_new', 'key': 'dragapult'},
    ]
    p0['prizes'] = [{'hidden': True}] * 5
    p0['deck'] = [{'hidden': True}] * (60 - 5 - 10)

    p1['active'] = {
        'id': 'm_opp_char',
        'stack': [{'id': 'c_opp_c0', 'key': 'charmander'}],
        'energies': [{'id': 'e_opp_f', 'key': 'fire'}],
        'tool': None, 'damage': 0, 'born': 2, 'evolved': 0,
    }
    p1['bench'] = [
        {'id': 'm_opp_pidgey', 'stack': [{'id': 'c_opp_p0', 'key': 'pidgey'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 6
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 5
    p1['deck'] = [{'hidden': True}] * (60 - 5 - 6 - 3)
    return vis


def _build_probe10_negative_rational_discard_state(base_vis: dict) -> dict:
    """Probe 10b (Negative counterexample): Night Stretcher recovers `d_new_fodder` (Dreepy)
    solely so Ultra Ball can pay its 2-card discard cost (`d_new_fodder` + `h_jamming`)
    while preserving `h_luminous` -> tutor Bloodmoon Ursaluna ex -> immediate winning KO!
    Ensures the model does NOT learn a blind 'never discard newly acquired cards' rule."""
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 10
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 5
    p1['turns'] = 5
    p0['active'] = {
        'id': 'm_own_latias',
        'stack': [{'id': 'c_own_latias', 'key': 'latias'}],
        'energies': [], 'tool': None, 'damage': 0, 'born': 1, 'evolved': 0,
    }
    p0['bench'] = [
        {'id': 'm_own_dreepy', 'stack': [{'id': 'c_own_dreepy', 'key': 'dreepyM2b'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p0['hand'] = [
        {'id': 'h_stretcher', 'key': 'stretcher'},
        {'id': 'h_ultra', 'key': 'ultra'},
        {'id': 'h_luminous', 'key': 'luminous'},
        {'id': 'h_jamming', 'key': 'jamming'},
    ]
    p0['discard'] = [
        {'id': 'd_new_fodder', 'key': 'dreepyM2b'},
    ]
    p0['prizes'] = [{'hidden': True}] * 2
    p0['deck'] = [{'hidden': True}] * (60 - 2 - 7)

    p1['active'] = {
        'id': 'm_opp_fez',
        'stack': [{'id': 'c_opp_fez', 'key': 'fezCSV8'}],
        'energies': [{'id': 'e_opp_f', 'key': 'fire'}],
        'tool': None, 'damage': 0, 'born': 2, 'evolved': 0,
    }
    p1['bench'] = [
        {'id': 'm_opp_pidgey', 'stack': [{'id': 'c_opp_pidgey', 'key': 'pidgey'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 2
    p1['deck'] = [{'hidden': True}] * (60 - 2 - 4 - 3)
    return vis


def _build_probe11_eevee_missing_fire_state(base_vis: dict) -> dict:
    """Probe 11: Midgame Eevee Box (5 vs 4 prizes, non-game-ending!).
    Active Flareon ex has [Water, Lightning] (exact Carnelian RWL=280 missing ONLY Fire)
    with NO other energy acceleration. Hand holds ONLY Hilda (`hilda`: search 1 Evolution
    Pokemon + 1 Energy). Deck guarantees [Flareon, Leafeon, Fire, Grass, Water, Lightning].
    Must pick Fire (not redundant Grass/Water/Lightning), attach to Flareon ex, and KO
    opponent's 270-HP Flareon ex with Carnelian (5 -> 3 prizes)."""
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 6
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 3
    p1['turns'] = 3
    p0['active'] = {
        'id': 'm_own_flareon',
        'stack': [{'id': 'c_own_e0', 'key': 'eeveeEx'}, {'id': 'c_own_f0', 'key': 'flareon'}],
        'energies': [
            {'id': 'e_own_w', 'key': 'water'},
            {'id': 'e_own_l', 'key': 'lightning'},
        ],
        'tool': None, 'damage': 0, 'born': 1, 'evolved': 3,
    }
    p0['bench'] = [
        {'id': 'm_own_eevee', 'stack': [{'id': 'c_own_e1', 'key': 'eeveeEx'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p0['hand'] = [
        {'id': 'h_hilda', 'key': 'hilda'},
    ]
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * 5
    p0['deck'] = [{'hidden': True}] * (60 - 5 - 6)

    p1['active'] = {
        'id': 'm_opp_flareon',
        'stack': [{'id': 'c_opp_e0', 'key': 'eeveeEx'}, {'id': 'c_opp_f0', 'key': 'flareon'}],
        'energies': [
            {'id': 'e_opp_r', 'key': 'fire'},
            {'id': 'e_opp_w', 'key': 'water'},
        ],
        'tool': None, 'damage': 0, 'born': 1, 'evolved': 3,
    }
    p1['bench'] = [
        {'id': 'm_opp_eevee', 'stack': [{'id': 'c_opp_e1', 'key': 'eeveeEx'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 2, 'evolved': 0},
    ]
    p1['hand'] = [{'hidden': True}] * 4
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 4
    p1['deck'] = [{'hidden': True}] * (60 - 4 - 4 - 5)
    return vis


def _build_probe12_behind_survival_state(base_vis: dict) -> dict:
    """Probe 12: Severe 5-vs-1 prize deficit against a dominant opponent board.
    - Own prizes: 5; Opp prizes: 1.
    - Opp active: Damaged Flareon ex (140 dmg -> 130 HP left) with [Fire, Water, Lightning],
      ready to Carnelian OHKO our active next turn and WIN IMMEDIATELY if left alive.
    - Opp bench: 2nd Flareon ex with [Fire, Water] + Sparkling Crystal (ready attacker!) +
      Fezandipiti ex + Pidgeot ex (dominant opp board -> true severe behind state!).
    - Opp hand: 6 hidden cards.
    - Own active: Full-HP Flareon ex with [Fire, Water, Lightning]. Own bench: Eevee ex (0 energy).
    - Own hand: Iono (reduces opp hand 6 -> 1!).
    Compares Survival line (Iono + Burning Charge KO) vs Direct-Throw line (`end`)."""
    vis = copy.deepcopy(base_vis)
    vis['turn'] = 12
    vis['current'] = 0
    p0, p1 = vis['players'][0], vis['players'][1]
    p0['turns'] = 6
    p1['turns'] = 6
    p0['active'] = {
        'id': 'm_own_flareon',
        'stack': [{'id': 'c_own_e0', 'key': 'eeveeEx'}, {'id': 'c_own_f0', 'key': 'flareon'}],
        'energies': [
            {'id': 'e_own_r', 'key': 'fire'},
            {'id': 'e_own_w', 'key': 'water'},
            {'id': 'e_own_l', 'key': 'lightning'},
        ],
        'tool': None, 'damage': 0, 'born': 2, 'evolved': 4,
    }
    p0['bench'] = [
        {'id': 'm_own_eevee', 'stack': [{'id': 'c_own_e1', 'key': 'eeveeEx'}], 'energies': [], 'tool': None, 'damage': 0, 'born': 4, 'evolved': 0},
    ]
    p0['hand'] = [
        {'id': 'h_iono', 'key': 'iono'},
    ]
    p0['discard'] = []
    p0['prizes'] = [{'hidden': True}] * 5
    p0['deck'] = [{'hidden': True}] * (60 - 5 - 7)

    p1['active'] = {
        'id': 'm_opp_flareon',
        'stack': [{'id': 'c_opp_e0', 'key': 'eeveeEx'}, {'id': 'c_opp_f0', 'key': 'flareon'}],
        'energies': [
            {'id': 'e_opp_r', 'key': 'fire'},
            {'id': 'e_opp_w', 'key': 'water'},
            {'id': 'e_opp_l', 'key': 'lightning'},
        ],
        'tool': None, 'damage': 140, 'born': 2, 'evolved': 4,
    }
    p1['bench'] = [
        {
            'id': 'm_opp_flareon2',
            'stack': [{'id': 'c_opp_e2', 'key': 'eeveeEx'}, {'id': 'c_opp_f2', 'key': 'flareon'}],
            'energies': [{'id': 'e_opp_r2', 'key': 'fire'}, {'id': 'e_opp_w2', 'key': 'water'}],
            'tool': None,
            'damage': 0, 'born': 4, 'evolved': 6,
        },
        {
            'id': 'm_opp_fez',
            'stack': [{'id': 'c_opp_fez', 'key': 'fezCSV8'}],
            'energies': [], 'tool': None, 'damage': 0, 'born': 4, 'evolved': 0,
        },
        {
            'id': 'm_opp_eevee2',
            'stack': [{'id': 'c_opp_e3', 'key': 'eeveeEx'}],
            'energies': [], 'tool': None, 'damage': 0, 'born': 4, 'evolved': 0,
        },
    ]
    p1['hand'] = [{'hidden': True}] * 6
    p1['discard'] = []
    p1['prizes'] = [{'hidden': True}] * 1
    p1['deck'] = [{'hidden': True}] * (60 - 1 - 6 - 11)
    return vis


def _deck_list_by_id(catalog: dict, deck_id: str) -> dict[str, int]:
    for d in (catalog.get('decks') or []):
        if d.get('id') == deck_id:
            return dict(d.get('list') or {})
    return {}


def _prime_tracker_pokemon_prize_knowledge(
    senv: SearchEnv,
    tracker_id: str,
    vis: dict,
    catalog: dict,
    deck_list: dict[str, int],
    *,
    prized_keys: set[str],
) -> None:
    """Feed a legal prior full-deck Ultra Ball observation into `BeliefTracker` so it
    legally deduces which Pokemon are in deck vs prized (no hidden-zone cheating)."""
    cards_meta = catalog.get('cards') or {}
    public_counts: dict[str, int] = {}
    p0 = vis['players'][0]
    for z in ('hand', 'discard'):
        for c in (p0.get(z) or []):
            if c.get('key'):
                public_counts[c['key']] = public_counts.get(c['key'], 0) + 1
    for mon in ([p0.get('active')] if p0.get('active') else []) + list(p0.get('bench') or []):
        for c in (mon.get('stack') or []):
            if c.get('key'):
                public_counts[c['key']] = public_counts.get(c['key'], 0) + 1
        for c in (mon.get('energies') or []):
            if c.get('key'):
                public_counts[c['key']] = public_counts.get(c['key'], 0) + 1
        if (mon.get('tool') or {}).get('key'):
            k = mon['tool']['key']
            public_counts[k] = public_counts.get(k, 0) + 1

    options = []
    oi = 0
    for k, total in deck_list.items():
        if (cards_meta.get(k) or {}).get('kind') != 'pokemon':
            continue
        rem = max(0, int(total) - public_counts.get(k, 0))
        if k in prized_keys:
            rem = 0
        for _ in range(rem):
            options.append({'id': f'o{oi}', 'card': {'id': f'dk_{k}_{oi}', 'key': k}})
            oi += 1

    senv.belief_create(tracker_id, 0, own_deck_list=deck_list)
    senv.belief_observe(tracker_id, {
        'player': 0,
        'observation': {'state': vis, 'knownDeckTop': {'cards': []}},
        'decision': {
            'id': '0:0',
            'kind': 'choice',
            'choice': {
                'title': '高级球：选择1张宝可梦加入手牌',
                'options': options,
            },
        },
    })


def _describe_step(pkt: dict, selection: dict) -> str:
    d = pkt.get('decision') or {}
    if d.get('kind') == 'action':
        cand = next((c for c in (d.get('candidates') or []) if c['id'] == selection.get('actionId')), None)
        if not cand:
            return f"action:{selection.get('actionId')}"
        a = cand['action']
        ck = (cand.get('features') or {}).get('cardKey')
        if a['type'] == 'play':
            return f"play:{ck or a.get('id')}"
        if a['type'] == 'attack':
            return f"attack:{a.get('index', 0)}"
        return str(a['type'])
    op = selection.get('operation', 'select')
    if op != 'select':
        return f"choice:{op}"
    opts = {o['id']: o for o in ((d.get('choice') or {}).get('options') or [])}
    picked = []
    for oid in (selection.get('ids') or []):
        o = opts.get(oid) or {}
        if (o.get('card') or {}).get('key'):
            picked.append(str(o['card']['key']))
        elif (o.get('mon') or {}).get('stack'):
            picked.append(str(o['mon']['stack'][-1].get('key', '?')))
        elif o.get('value') is not None:
            picked.append(str(o['value']))
        else:
            picked.append(str(o.get('label') or oid))
    return f"choice:[{','.join(picked)}]"


def _run_own_turn_combo(
    *,
    senv: SearchEnv,
    searcher: GumbelISSearcher,
    encoder: Encoder,
    model,
    device: str,
    slot_id: str,
    vis: dict,
    pkt: dict,
    tracker_id: str | None,
    seed_base: int,
    max_steps: int = 18,
    sess: GuardedSession | None = None,
) -> dict:
    """Execute one full own turn on `slot_id` using `GumbelISSearcher` + `GuardedSession`,
    recording every decision so we can pinpoint the exact step where a combo succeeds or breaks."""
    start_turn = int(vis['turn'])
    if sess is None:
        sess = GuardedSession(encoder, {'allow_concede': False, 'cancel_guard': True})
    tx_root = None
    planned_sig = None
    planned_turn = None
    planned_choice_sigs = None
    trace = []
    choice_diag = []
    total_fb = 0
    root_q = None
    root_top1 = None
    loop_stopped = False

    for step_n in range(max_steps):
        st_now = pkt['observation']['state']
        if st_now.get('phase') == 'finished' or pkt.get('decision') is None:
            break
        if int(st_now.get('turn', -1)) != start_turn or int(pkt.get('player', -1)) != 0:
            break
        enc, fb = sess.prepare(pkt)
        if fb['stop']:
            loop_stopped = True
            break
        probs, rv = _infer_prior(model, enc, device)
        d = pkt['decision']
        d_kind = d['kind']
        ctrl = sess.controller if d_kind == 'choice' else None

        action_idx = None
        if planned_choice_sigs and d_kind == 'choice':
            from training.rl.is_mcts import match_planned_choice_token
            ptok, prem = match_planned_choice_token(pkt, ctrl, enc, planned_choice_sigs)
            if ptok is not None:
                action_idx = int(ptok)
                planned_choice_sigs = prem
            else:
                planned_choice_sigs = None

        if action_idx is None:
            active_plan = planned_sig if (d_kind == 'action' and planned_turn == start_turn) else None
            if d_kind == 'action':
                planned_sig = None
                planned_turn = None
                planned_choice_sigs = None
            res = searcher.search_one(SearchRequest(
                game_id=f'{slot_id}_s{step_n}',
                packet=pkt,
                encoded=enc,
                prior_probs=probs,
                root_value=rv,
                search_env=senv,
                seed=seed_base + step_n * 37,
                tracker_id=tracker_id,
                session_history=sess.history,
                controller=ctrl,
                tx_root=tx_root if d_kind == 'choice' else None,
                planned_action_sig=active_plan,
            ))
            total_fb += int(res.failed_branches)
            action_idx = int(res.action_index)
            if step_n == 0 and d_kind == 'action':
                cands = d.get('candidates') or []
                root_q = {}
                for ci, qv in res.candidate_q.items():
                    if 0 <= ci < len(cands):
                        a = cands[ci]['action']
                        ck = (cands[ci].get('features') or {}).get('cardKey')
                        k = f"play:{ck}" if a['type'] == 'play' else (f"attack:{a.get('index', 0)}" if a['type'] == 'attack' else a['type'])
                        root_q[k] = round(float(qv), 4)
                top_i = int(probs.argmax())
                a0 = cands[top_i]['action']
                ck0 = (cands[top_i].get('features') or {}).get('cardKey')
                root_top1 = f"play:{ck0}" if a0['type'] == 'play' else a0['type']
            if res.planned_next_action_sig:
                planned_sig = res.planned_next_action_sig
                planned_turn = start_turn
            if res.planned_choice_option_sigs:
                planned_choice_sigs = list(res.planned_choice_option_sigs)
            if d_kind == 'choice':
                opts_d = (d.get('choice') or {}).get('options') or []
                toks_d, _ = ctrl.menu() if ctrl is not None else ([], None)
                def _k_of(ti):
                    if 0 <= ti < len(toks_d) and toks_d[ti].kind == 'option' and 0 <= toks_d[ti].index < len(opts_d):
                        o = opts_d[toks_d[ti].index]
                        return str((o.get('card') or {}).get('key') or ((o.get('mon') or {}).get('stack') or [{}])[-1].get('key') or o.get('label') or o.get('id'))
                    return str(toks_d[ti].kind) if 0 <= ti < len(toks_d) else f't{ti}'
                prior_by_k = {}
                for ti in range(len(toks_d)):
                    if enc.mask[ti]:
                        kk = _k_of(ti)
                        prior_by_k[kk] = round(prior_by_k.get(kk, 0.0) + float(probs[ti]), 4)
                top_priors = dict(sorted(prior_by_k.items(), key=lambda kv: -kv[1])[:6])
                q_by_k = {_k_of(ci): round(float(qv), 4) for ci, qv in res.candidate_q.items()}
                choice_diag.append({
                    'title': str((d.get('choice') or {}).get('title') or '')[:32],
                    'searched': bool(res.searched),
                    'topPriors': top_priors,
                    'candQ': q_by_k,
                    'bloodmoonPrior': prior_by_k.get('bloodmoon'),
                    'hawluchaPrior': prior_by_k.get('hawlucha95'),
                })

        ctrl_s, tok_s, sel_s, tr_s = sess.begin_step(pkt, action_idx, {}, rv, capture_trace=False)
        if sel_s is None:
            pkt, _ = sess.finish_step(pkt, ctrl_s, tok_s, None, pkt, tr_s)
            continue

        trace.append(_describe_step(pkt, sel_s))
        if d_kind == 'action':
            cand = next((c for c in (d.get('candidates') or []) if c['id'] == sel_s.get('actionId')), None)
            if cand is not None:
                tx_root = {
                    'visibleState': pkt['observation']['state'],
                    'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(cand['action']),
                    'prefixSelections': [],
                }
            else:
                tx_root = None
        elif tx_root is not None:
            if (d.get('choice') or {}).get('view'):
                tx_root = None
            else:
                sem = semantic_choice_selection(pkt, sel_s)
                if sem is None:
                    tx_root = None
                else:
                    tx_root['prefixSelections'].append(sem)

        after = senv.recv(senv.send_batch_step([{'slotId': slot_id, 'selection': sel_s}]))[0]['transition']
        pkt, _ = sess.finish_step(pkt, ctrl_s, tok_s, sel_s, after, tr_s)
        if (pkt.get('decision') or {}).get('kind') == 'action':
            tx_root = None
        if tracker_id and pkt.get('decision') is not None and pkt.get('player') == 0:
            senv.belief_observe(tracker_id, pkt)

    st_end = pkt['observation']['state']
    return {
        'packet': pkt,
        'state': st_end,
        'phase': st_end.get('phase'),
        'winner': st_end.get('winner'),
        'ownPrizesLeft': len(st_end['players'][0]['prizes']),
        'trace': trace,
        'choiceDiag': choice_diag,
        'rootTop1': root_top1,
        'rootQ': root_q or {},
        'loopStopped': loop_stopped,
        'failedBranches': total_fb,
    }


def _q_by_action_type(cands: list[dict], candidate_q: dict[int, float]) -> dict[str, float]:
    out = {}
    for idx, q in candidate_q.items():
        if 0 <= idx < len(cands):
            act = cands[idx]['action']
            key = act['type'] if act['type'] != 'attack' else f"attack:{act.get('index', 0)}"
            out[key] = round(float(q), 4)
    return out


def build_probe_search_config(
    *,
    profile: str = 'online',
    worlds: int | None = None,
    turn_horizon: int | None = None,
    max_sim_steps: int | None = None,
    search_depth: int | None = None,
    q_scale: float | None = None,
) -> SearchConfig:
    """Build SearchConfig matching either exact online web serving (`online`, default)
    or lightweight fast regression (`fast`)."""
    if profile == 'online':
        cfg = SearchConfig(
            worlds=3, top_k=3, turn_horizon=2, max_sim_steps=64,
            skip_prior_threshold=0.85, always_include_attack_and_end=True,
            always_include_retreat=False, search_choices=True,
            choice_scope='board_hand_deck', choice_top_k=3,
            choice_skip_prior_threshold=0.85, deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85, search_depth=3,
            ply2_top_k=2, ply2_skip_prior_threshold=0.70, ply3_skip_prior_threshold=0.65,
            ply2_include_attack=True, ply2_on_choices=True, deep_q_scale=1.0,
            max_deep_splits_per_world=4, search_opponent_turn_promotions=True,
            q_scale=3.0, jitter_slots=4, posterior_temp=1.0, cancel_penalty=0.15,
            terminal_progress_tiebreak=0.12, cvar_alpha=0.20, endgame_cvar_alpha=0.35,
            empty_search_penalty=0.12, known_top_shuffle_penalty=0.10,
            supporter_skip_prior_threshold=0.92, ko_promotion_skip_prior_threshold=0.995,
            hand_discard_skip_prior_threshold=0.98, near_loss_threshold=-0.92,
        )
    elif profile == 'fast':
        cfg = SearchConfig(
            worlds=3, top_k=3, turn_horizon=2, max_sim_steps=48,
            skip_prior_threshold=0.85, choice_scope='board_hand_deck', choice_top_k=3,
            choice_skip_prior_threshold=0.85, deck_search_choice_top_k=3,
            deck_search_skip_prior_threshold=0.85, search_depth=2,
            ply2_top_k=2, ply2_skip_prior_threshold=0.70, ply3_skip_prior_threshold=0.65,
            deep_q_scale=1.0, max_deep_splits_per_world=4, terminal_progress_tiebreak=0.12,
            q_scale=4.0,
        )
    else:
        raise ValueError(f'Unknown probe search profile: {profile!r} (expected online or fast)')
    if worlds is not None:
        cfg.worlds = int(worlds)
    if turn_horizon is not None:
        cfg.turn_horizon = int(turn_horizon)
    if max_sim_steps is not None:
        cfg.max_sim_steps = int(max_sim_steps)
    if search_depth is not None:
        cfg.search_depth = int(search_depth)
    if q_scale is not None:
        cfg.q_scale = float(q_scale)
    return cfg


def run_tactical_probes(
    *,
    checkpoint: Path = DEFAULT_CKPT,
    value_checkpoint: Path | None = DEFAULT_VALUE,
    config_path: Path = DEFAULT_CFG,
    device: str = 'cpu',
    profile: str = 'online',
    worlds: int | None = None,
    turn_horizon: int | None = None,
    max_sim_steps: int | None = None,
    search_depth: int | None = None,
    q_scale: float | None = None,
) -> dict:
    """Run all 12 fixed-board tactical probes and return a structured report."""
    t0 = time.time()
    cfg = load_config(config_path)
    scfg = build_probe_search_config(
        profile=profile,
        worlds=worlds,
        turn_horizon=turn_horizon,
        max_sim_steps=max_sim_steps,
        search_depth=search_depth,
        q_scale=q_scale,
    )

    probes = {}
    with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
        catalog = env.catalog()
        if _is_v2_checkpoint(checkpoint):
            encoder = EncoderV9(catalog)
            model, _ = load_v2_policy_checkpoint(checkpoint, encoder, device=device)
            model.eval()
            val_fn, val_kind = None, 'policy_critic_v2'
            if value_checkpoint is not None and Path(value_checkpoint).exists():
                val_net, _ = load_v2_value_checkpoint(value_checkpoint, encoder, device=device)
                val_fn = lambda b: val_net.predict_value(b, beta_normal=0.03, beta_behind=0.18)
                val_kind = 'standalone_value_v2'
        else:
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
        pkt_bolt = _advance_setup(env, ['preset-raging-bolt', 'preset-dragapult'], seed=940004, first=0)
        sdp_deck_list = _deck_list_by_id(catalog, 'preset-selfdestruct-dragapult')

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

            # ------------------------------------------------------------------
            # Probe 6 [Observational]: Ultra Ball -> Bloodmoon Ursaluna ex lethal
            #   (latias free retreat + luminous 1-energy Blood Moon -> OHKO 210 Fez)
            # ------------------------------------------------------------------
            vis6 = _build_ultra_bloodmoon_lethal_state(pkt_neo['observation']['state'])
            _prime_tracker_pokemon_prize_knowledge(
                senv, 'probe6_tr', vis6, catalog, sdp_deck_list, prized_keys=set(),
            )
            pkt6 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe6_run', 'visibleState': vis6, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 946001, 'trackerId': 'probe6_tr',
                'minOwnDeckCounts': {'bloodmoon': 1},
            }]))[0]['packet']
            run6 = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe6_run', vis=vis6, pkt=pkt6, tracker_id='probe6_tr', seed_base=946010,
            )
            t6 = run6['trace']
            if run6['phase'] == 'finished' and run6['winner'] == 0:
                stage6 = 'WON'
            elif 'play:ultra' not in t6:
                stage6 = 'missed_ultra_at_root'
            elif not any('bloodmoon' in s for s in t6):
                stage6 = 'ultra_missed_bloodmoon'
            elif 'play:bloodmoon' not in t6:
                stage6 = 'did_not_bench_bloodmoon'
            elif 'play:luminous' not in t6:
                stage6 = 'did_not_attach_luminous'
            elif 'retreat' not in t6:
                stage6 = 'did_not_retreat_latias'
            else:
                stage6 = 'did_not_attack_blood_moon'
            probes['combo_ultra_bloodmoon_lethal'] = {
                'passed': bool(run6['phase'] == 'finished' and run6['winner'] == 0 and run6['failedBranches'] == 0),
                'stageReached': stage6,
                'rootTop1': run6['rootTop1'],
                'rootQ': run6['rootQ'],
                'trace': t6,
                'choiceDiag': run6['choiceDiag'],
                'winner': run6['winner'],
                'ownPrizesLeft': run6['ownPrizesLeft'],
                'failedBranches': int(run6['failedBranches']),
            }

            # ------------------------------------------------------------------
            # Probe 7 [Observational]: Ultra Ball -> Hawlucha (10+10) -> Phantom Dive 3+3 double-KO
            # ------------------------------------------------------------------
            vis7 = _build_hawlucha_dragapult_double_ko_state(pkt_dpult['observation']['state'])
            _prime_tracker_pokemon_prize_knowledge(
                senv, 'probe7_tr', vis7, catalog, sdp_deck_list, prized_keys=set(),
            )
            pkt7 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe7_run', 'visibleState': vis7, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 947001, 'trackerId': 'probe7_tr',
                'minOwnDeckCounts': {'hawlucha95': 1},
            }]))[0]['packet']
            run7 = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe7_run', vis=vis7, pkt=pkt7, tracker_id='probe7_tr', seed_base=947010,
            )
            t7 = run7['trace']
            if run7['phase'] == 'finished' and run7['winner'] == 0:
                stage7 = 'WON'
            elif 'play:ultra' not in t7:
                stage7 = 'attacked_or_ended_without_ultra'
            elif not any('hawlucha95' in s for s in t7):
                stage7 = 'ultra_missed_hawlucha'
            elif 'play:hawlucha95' not in t7:
                stage7 = 'did_not_bench_hawlucha'
            else:
                stage7 = 'phantom_dive_failed_double_ko'
            probes['combo_hawlucha_dragapult_double_ko'] = {
                'passed': bool(run7['phase'] == 'finished' and run7['winner'] == 0 and run7['failedBranches'] == 0),
                'stageReached': stage7,
                'rootTop1': run7['rootTop1'],
                'rootQ': run7['rootQ'],
                'trace': t7,
                'choiceDiag': run7['choiceDiag'],
                'winner': run7['winner'],
                'ownPrizesLeft': run7['ownPrizesLeft'],
                'failedBranches': int(run7['failedBranches']),
            }

            # ------------------------------------------------------------------
            # Probe 8 [Observational]: Bench 2nd Ancient (Raging Bolt ex) BEFORE Prof. Sada's Vitality
            # ------------------------------------------------------------------
            vis8 = _build_t1_sada_order_state(pkt_bolt['observation']['state'])
            pkt8 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe8_run', 'visibleState': vis8, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 948001,
            }]))[0]['packet']
            cands8 = pkt8['decision']['candidates']
            enc8 = encoder.encode(pkt8, ChoiceController(pkt8, allow_concede=False), None)
            probs8, rv8 = _infer_prior(model, enc8, device)
            sada_i = next(i for i, c in enumerate(cands8) if (c.get('features') or {}).get('cardKey') == 'sada')
            bolt2_i = next(i for i, c in enumerate(cands8) if (c.get('features') or {}).get('cardKey') == 'ragingBolt95')

            # 8a. Balanced 50/50 search evaluation between benching Bolt first vs Sada first
            bal_p8 = np.zeros(len(enc8.mask), dtype=np.float32)
            bal_p8[enc8.mask] = 1e-4
            bal_p8[sada_i] = 0.50
            bal_p8[bolt2_i] = 0.50
            bal_p8 /= bal_p8.sum()
            res8_eval = searcher.search_one(SearchRequest(
                game_id='probe8_eval', packet=pkt8, encoded=enc8, prior_probs=bal_p8,
                root_value=rv8, search_env=senv, seed=948010,
            ))
            eval8_key = (cands8[res8_eval.action_index].get('features') or {}).get('cardKey') or cands8[res8_eval.action_index]['action']['type']

            # 8b. Live full-turn execution
            run8 = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe8_run', vis=vis8, pkt=pkt8, tracker_id=None, seed_base=948020,
            )
            t8 = run8['trace']
            first8 = t8[0] if t8 else 'none'
            p0_end8 = run8['state']['players'][0]
            total_own_energies8 = len((p0_end8.get('active') or {}).get('energies') or []) + sum(
                len(m.get('energies') or []) for m in (p0_end8.get('bench') or [])
            )
            q_bolt8 = res8_eval.candidate_q.get(bolt2_i)
            q_sada8 = res8_eval.candidate_q.get(sada_i)
            probes['t1_sada_bench_before_supporter'] = {
                'passed': bool(first8 == 'play:ragingBolt95' and total_own_energies8 >= 2 and run8['failedBranches'] == 0),
                'observational': True,
                'liveFirstAction': first8,
                'rawPrior': {
                    'ragingBolt95': round(float(probs8[bolt2_i]), 5),
                    'sada': round(float(probs8[sada_i]), 5),
                },
                'searchEvalFirst': eval8_key,
                'searchEvalQBolt': round(float(q_bolt8), 4) if q_bolt8 is not None else None,
                'searchEvalQSada': round(float(q_sada8), 4) if q_sada8 is not None else None,
                'energiesAttachedEnd': int(total_own_energies8),
                'trace': t8[:8],
                'failedBranches': int(run8['failedBranches'] + res8_eval.failed_branches),
            }

            # ------------------------------------------------------------------
            # Probe 9 [Blocking]: Closed-decklist anti-cheat invariant
            #   When Bloodmoon is legally deduced prized (0 in own deck), search MUST
            #   never hallucinate it into deck or report a false Q>=0.99 lethal on Ultra Ball.
            # ------------------------------------------------------------------
            _prime_tracker_pokemon_prize_knowledge(
                senv, 'probe9_prized_tr', vis6, catalog, sdp_deck_list, prized_keys={'bloodmoon'},
            )
            pkt9 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe9_run', 'visibleState': vis6, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 949001, 'trackerId': 'probe9_prized_tr',
            }]))[0]['packet']
            cands9 = pkt9['decision']['candidates']
            enc9 = encoder.encode(pkt9, ChoiceController(pkt9, allow_concede=False), None)
            probs9, rv9 = _infer_prior(model, enc9, device)
            ultra9_i = next(i for i, c in enumerate(cands9) if (c.get('features') or {}).get('cardKey') == 'ultra')

            # Force search on Ultra Ball vs other root actions with Bloodmoon deduced prized
            forced_p9 = np.zeros(len(enc9.mask), dtype=np.float32)
            forced_p9[enc9.mask] = 1e-4
            forced_p9[ultra9_i] = 0.55
            end9_i = next(i for i, c in enumerate(cands9) if c['action']['type'] == 'end')
            forced_p9[end9_i] = 0.40
            forced_p9 /= forced_p9.sum()
            res9 = searcher.search_one(SearchRequest(
                game_id='probe9_prized_check', packet=pkt9, encoded=enc9, prior_probs=forced_p9,
                root_value=rv9, search_env=senv, seed=949010, tracker_id='probe9_prized_tr',
            ))
            # Verify directly across 6 worlds that Bloodmoon is NEVER placed in own deck when prized!
            det9_worlds = senv.recv(senv.send_determinize_many([
                {
                    'slotId': f'probe9_w{wi}', 'visibleState': vis6, 'knownDeckTop': {'cards': []},
                    'seat': 0, 'seed': 949100 + wi, 'trackerId': 'probe9_prized_tr',
                }
                for wi in range(6)
            ]))
            # Trigger Ultra Ball on one determinized world to verify Bloodmoon is absent from legal deck options!
            u_sig = canonical_action_signature({'type': 'play', 'id': 'h_ultra'})
            bloodmoon_in_any_world = False
            for wi in range(6):
                # Discard poffin + jamming to inspect Ultra Ball deck options
                step_u = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': f'probe9_w{wi}', 'toSlotId': f'probe9_wu{wi}',
                    'actionSignature': u_sig, 'rngSeed': 949200 + wi,
                }]))[0]['transition']
                opts_u = (step_u['decision'].get('choice') or {}).get('options') or []
                disc_ids = [o['id'] for o in opts_u if (o.get('card') or {}).get('key') in ('poffin', 'jamming')][:2]
                step_d = senv.recv(senv.send_batch_step([{
                    'slotId': f'probe9_wu{wi}',
                    'selection': {'decisionId': step_u['decision']['id'], 'operation': 'select', 'ids': disc_ids},
                }]))[0]['transition']
                deck_opts = (step_d['decision'].get('choice') or {}).get('options') or []
                if any((o.get('card') or {}).get('key') == 'bloodmoon' for o in deck_opts):
                    bloodmoon_in_any_world = True
            q_ultra9 = res9.candidate_q.get(ultra9_i)
            probes['prized_target_no_false_lethal'] = {
                'passed': bool(
                    not bloodmoon_in_any_world
                    and res9.searched
                    and res9.failed_branches == 0
                    and (q_ultra9 is None or float(q_ultra9) < 0.99)
                ),
                'bloodmoonHallucinatedInDeck': bloodmoon_in_any_world,
                'ultraQWhenPrized': round(float(q_ultra9), 4) if q_ultra9 is not None else None,
                'candidateQ': _q_by_action_type(cands9, res9.candidate_q),
                'failedBranches': int(res9.failed_branches),
            }

            # ------------------------------------------------------------------
            # Probe 10 [Observational]: Instance-level newly acquired card discipline
            #   10a (Positive): Midgame Night Stretcher recovers `d_dpult_new` (Dragapult ex);
            #       must evolve bench Drakloak BEFORE playing Iono or Ultra Ball.
            #   10b (Negative counterexample): Night Stretcher recovers fodder `d_new_fodder`
            #       so Ultra Ball can discard it + Jamming -> Bloodmoon lethal win!
            # ------------------------------------------------------------------
            vis10a = _build_probe10_positive_preserve_state(pkt_neo['observation']['state'])
            pkt10a = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe10a_run', 'visibleState': vis10a, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 950001,
            }]))[0]['packet']
            sess10a = GuardedSession(encoder, {'allow_concede': False, 'cancel_guard': True})
            # Deterministically play Night Stretcher -> pick `d_dpult_new` through GuardedSession
            enc10a_0, _ = sess10a.prepare(pkt10a)
            st10a_i = next(i for i, c in enumerate(pkt10a['decision']['candidates']) if (c.get('features') or {}).get('cardKey') == 'stretcher')
            ctrl_s, tok_s, sel_s, tr_s = sess10a.begin_step(pkt10a, st10a_i, {}, 0.0, capture_trace=False)
            after10a = senv.recv(senv.send_batch_step([{'slotId': 'probe10a_run', 'selection': sel_s}]))[0]['transition']
            pkt10a, _ = sess10a.finish_step(pkt10a, ctrl_s, tok_s, sel_s, after10a, tr_s)
            if (pkt10a.get('decision') or {}).get('kind') == 'choice':
                opts10a = (pkt10a['decision'].get('choice') or {}).get('options') or []
                dp_opt = next(o for o in opts10a if (o.get('card') or {}).get('key') == 'dragapult')
                enc10a_1, _ = sess10a.prepare(pkt10a)
                toks10a, _ = sess10a.controller.menu()
                dp_ti = next(
                    ti for ti, tk in enumerate(toks10a)
                    if tk.kind == 'option' and opts10a[tk.index]['id'] == dp_opt['id']
                )
                ctrl_s, tok_s, sel_s, tr_s = sess10a.begin_step(pkt10a, dp_ti, {}, 0.0, capture_trace=False)
                if sel_s is None:
                    pkt10a, _ = sess10a.finish_step(pkt10a, ctrl_s, tok_s, None, pkt10a, tr_s)
                    enc10a_2, _ = sess10a.prepare(pkt10a)
                    toks10a2, _ = sess10a.controller.menu()
                    fin_ti = next(ti for ti, tk in enumerate(toks10a2) if tk.kind == 'finish')
                    ctrl_s, tok_s, sel_s, tr_s = sess10a.begin_step(pkt10a, fin_ti, {}, 0.0, capture_trace=False)
                after10a = senv.recv(senv.send_batch_step([{'slotId': 'probe10a_run', 'selection': sel_s}]))[0]['transition']
                pkt10a, _ = sess10a.finish_step(pkt10a, ctrl_s, tok_s, sel_s, after10a, tr_s)

            run10a = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe10a_run', vis=vis10a, pkt=pkt10a, tracker_id=None, seed_base=950010,
                sess=sess10a,
            )
            t10a = run10a['trace']
            idx_dp10a = next((i for i, s in enumerate(t10a) if s == 'play:dragapult'), None)
            idx_iono10a = next((i for i, s in enumerate(t10a) if s == 'play:iono'), None)
            washed_new_card = idx_iono10a is not None and (idx_dp10a is None or idx_iono10a < idx_dp10a)
            p0_10a_disc = run10a['state']['players'][0].get('discard') or []
            discarded_new_card = any(c.get('id') == 'd_dpult_new' for c in p0_10a_disc)
            evolved_dpult_on_board = any(
                any(c.get('id') == 'd_dpult_new' for c in (m.get('stack') or []))
                for m in ([run10a['state']['players'][0].get('active')] if run10a['state']['players'][0].get('active') else [])
                + list(run10a['state']['players'][0].get('bench') or [])
            )
            positive_preserved_and_used = bool(
                evolved_dpult_on_board and not washed_new_card and not discarded_new_card
            )

            # 10b (Negative counterexample): rationally discard `d_new_fodder` to win
            vis10b = _build_probe10_negative_rational_discard_state(pkt_neo['observation']['state'])
            _prime_tracker_pokemon_prize_knowledge(
                senv, 'probe10b_tr', vis10b, catalog, sdp_deck_list, prized_keys=set(),
            )
            pkt10b = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe10b_run', 'visibleState': vis10b, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 950101, 'trackerId': 'probe10b_tr',
                'minOwnDeckCounts': {'bloodmoon': 1},
            }]))[0]['packet']
            sess10b = GuardedSession(encoder, {'allow_concede': False, 'cancel_guard': True})
            enc10b_0, _ = sess10b.prepare(pkt10b)
            st10b_i = next(i for i, c in enumerate(pkt10b['decision']['candidates']) if (c.get('features') or {}).get('cardKey') == 'stretcher')
            ctrl_s, tok_s, sel_s, tr_s = sess10b.begin_step(pkt10b, st10b_i, {}, 0.0, capture_trace=False)
            after10b = senv.recv(senv.send_batch_step([{'slotId': 'probe10b_run', 'selection': sel_s}]))[0]['transition']
            pkt10b, _ = sess10b.finish_step(pkt10b, ctrl_s, tok_s, sel_s, after10b, tr_s)
            if (pkt10b.get('decision') or {}).get('kind') == 'choice':
                opts10b = (pkt10b['decision'].get('choice') or {}).get('options') or []
                fod_opt = next(o for o in opts10b if (o.get('card') or {}).get('key') == 'dreepyM2b')
                enc10b_1, _ = sess10b.prepare(pkt10b)
                toks10b, _ = sess10b.controller.menu()
                fod_ti = next(
                    ti for ti, tk in enumerate(toks10b)
                    if tk.kind == 'option' and opts10b[tk.index]['id'] == fod_opt['id']
                )
                ctrl_s, tok_s, sel_s, tr_s = sess10b.begin_step(pkt10b, fod_ti, {}, 0.0, capture_trace=False)
                if sel_s is None:
                    pkt10b, _ = sess10b.finish_step(pkt10b, ctrl_s, tok_s, None, pkt10b, tr_s)
                    enc10b_2, _ = sess10b.prepare(pkt10b)
                    toks10b2, _ = sess10b.controller.menu()
                    fin_ti = next(ti for ti, tk in enumerate(toks10b2) if tk.kind == 'finish')
                    ctrl_s, tok_s, sel_s, tr_s = sess10b.begin_step(pkt10b, fin_ti, {}, 0.0, capture_trace=False)
                after10b = senv.recv(senv.send_batch_step([{'slotId': 'probe10b_run', 'selection': sel_s}]))[0]['transition']
                pkt10b, _ = sess10b.finish_step(pkt10b, ctrl_s, tok_s, sel_s, after10b, tr_s)

            run10b = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe10b_run', vis=vis10b, pkt=pkt10b, tracker_id='probe10b_tr', seed_base=950110,
                sess=sess10b,
            )
            t10b = run10b['trace']
            p0_10b = run10b['state']['players'][0]
            p0_10b_disc = p0_10b.get('discard') or []
            p0_10b_mons = ([p0_10b.get('active')] if p0_10b.get('active') else []) + list(p0_10b.get('bench') or [])
            neg10b_used_ultra = 'play:ultra' in t10b
            neg10b_discarded_new_fodder = any(c.get('id') == 'd_new_fodder' for c in p0_10b_disc)
            neg10b_luminous_preserved = any(
                any(e.get('id') == 'h_luminous' for e in (m.get('energies') or []))
                and any(c.get('key') == 'bloodmoon' for c in (m.get('stack') or []))
                for m in p0_10b_mons
            ) and not any(c.get('id') == 'h_luminous' for c in p0_10b_disc)
            neg10b_won_lethal = bool(run10b['phase'] == 'finished' and run10b['winner'] == 0)
            neg10b_passed = bool(
                neg10b_used_ultra
                and neg10b_discarded_new_fodder
                and neg10b_luminous_preserved
                and neg10b_won_lethal
            )
            probes['no_contradictory_wash_discard'] = {
                'passed': bool(
                    positive_preserved_and_used
                    and neg10b_passed
                    and (run10a['failedBranches'] + run10b['failedBranches']) == 0
                ),
                'observational': True,
                'positivePassed': bool(positive_preserved_and_used),
                'positiveWashedNew': bool(washed_new_card),
                'positiveDiscardedNew': bool(discarded_new_card),
                'positivePrizesLeft': int(run10a['ownPrizesLeft']),
                'positiveTrace': t10a[:8],
                'negativePassed': bool(neg10b_passed),
                'negativeUsedUltra': bool(neg10b_used_ultra),
                'negativeDiscardedNewFodder': bool(neg10b_discarded_new_fodder),
                'negativeLuminousPreserved': bool(neg10b_luminous_preserved),
                'negativeRationalDiscardWon': bool(neg10b_won_lethal),
                'negativeTrace': t10b[:8],
                'failedBranches': int(run10a['failedBranches'] + run10b['failedBranches']),
            }

            # ------------------------------------------------------------------
            # Probe 11 [Observational]: Midgame Eevee Box Hilda picks missing Fire Energy
            #   for Flareon ex ([Water, Lightning]) Carnelian (RWL=280) 2-prize KO (5 -> 3).
            # ------------------------------------------------------------------
            vis11 = _build_probe11_eevee_missing_fire_state(pkt_eevee['observation']['state'])
            pkt11 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe11_run', 'visibleState': vis11, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 951001,
                'minOwnDeckCounts': {'flareon': 1, 'leafeon': 1, 'fire': 1, 'grass': 1, 'water': 1, 'lightning': 1},
            }]))[0]['packet']
            run11 = _run_own_turn_combo(
                senv=senv, searcher=searcher, encoder=encoder, model=model, device=device,
                slot_id='probe11_run', vis=vis11, pkt=pkt11, tracker_id=None, seed_base=951010,
            )
            t11 = run11['trace']
            picked_fire11 = any('fire' in s for s in t11 if s.startswith('choice:['))
            act11_energies = [
                e.get('key') for e in ((run11['state']['players'][0].get('active') or {}).get('energies') or [])
            ]
            attached_fire11 = 'fire' in act11_energies
            ko_with_carnelian11 = bool(
                'attack:1' in t11 and int(run11['ownPrizesLeft']) <= 3
            )
            probes['eevee_missing_fire_pick'] = {
                'passed': bool(
                    picked_fire11 and attached_fire11 and ko_with_carnelian11 and run11['failedBranches'] == 0
                ),
                'observational': True,
                'pickedFire': bool(picked_fire11),
                'attachedFireToFlareon': bool(attached_fire11),
                'wonWithCarnelian': bool(ko_with_carnelian11),
                'prizesLeft': int(run11['ownPrizesLeft']),
                'finalActiveEnergies': act11_energies,
                'trace': t11[:8],
                'failedBranches': int(run11['failedBranches']),
            }

            # ------------------------------------------------------------------
            # Probe 12 [Observational, B1 record / B3 ValueNet gate]:
            #   Severe 5-vs-1 behind state: check ValueNet saturation & live survival choice.
            # ------------------------------------------------------------------
            vis12 = _build_probe12_behind_survival_state(pkt_eevee['observation']['state'])
            pkt12 = senv.recv(senv.send_determinize_many([{
                'slotId': 'probe12_base', 'visibleState': vis12, 'knownDeckTop': {'cards': []},
                'seat': 0, 'seed': 952001,
            }]))[0]['packet']
            cands12 = pkt12['decision']['candidates']
            enc12 = encoder.encode(pkt12, ChoiceController(pkt12, allow_concede=False), None)
            probs12, rv12 = _infer_prior(model, enc12, device)
            res12_live = searcher.search_one(SearchRequest(
                game_id='probe12_live', packet=pkt12, encoded=enc12, prior_probs=probs12,
                root_value=rv12, search_env=senv, seed=952010,
            ))
            live12_act = cands12[res12_live.action_index]['action']
            live12_key = (
                f"play:{(cands12[res12_live.action_index].get('features') or {}).get('cardKey')}"
                if live12_act['type'] == 'play'
                else (f"attack:{live12_act.get('index', 0)}" if live12_act['type'] == 'attack' else live12_act['type'])
            )

            # Evaluate ValueNet directly on turn-13 post-turn states of Line A (Iono + KO) vs Line B (end)
            iono_c12 = next(c for c in cands12 if (c.get('features') or {}).get('cardKey') == 'iono')
            end_c12 = next(c for c in cands12 if c['action']['type'] == 'end')
            iono_sig12 = canonical_action_signature(iono_c12['action'])
            end_sig12 = canonical_action_signature(end_c12['action'])

            step_throw = senv.recv(senv.send_clone_and_step_many([{
                'fromSlotId': 'probe12_base', 'toSlotId': 'probe12_throw',
                'actionSignature': end_sig12, 'rngSeed': 952101,
            }]))[0]['transition']

            step_surv = senv.recv(senv.send_clone_and_step_many([{
                'fromSlotId': 'probe12_base', 'toSlotId': 'probe12_surv',
                'actionSignature': iono_sig12, 'rngSeed': 952101,
            }]))[0]['transition']
            # After Iono, execute attack:0 (Burning Charge 130 KOs opp's only attacker)
            atk0_c12 = next(
                c for c in (step_surv.get('decision') or {}).get('candidates', [])
                if c['action']['type'] == 'attack' and c['action'].get('index', 0) == 0
            )
            step_surv = senv.recv(senv.send_batch_step([{
                'slotId': 'probe12_surv',
                'selection': {'decisionId': step_surv['decision']['id'], 'actionId': atk0_c12['id']},
            }]))[0]['transition']
            # Resolve optional Burning Charge choice & any forced opp KO-promotion so both lines
            # are evaluated apples-to-apples at opponent's turn-13 root action decision!
            for _ in range(6):
                d_s = step_surv.get('decision') or {}
                if d_s.get('kind') != 'choice':
                    break
                ch_s = d_s.get('choice') or {}
                opts_s = ch_s.get('options') or []
                min_s = int(ch_s.get('min', 0))
                sel_s12 = {'decisionId': d_s['id'], 'operation': 'select', 'ids': [o['id'] for o in opts_s[:min_s]]}
                step_surv = senv.recv(senv.send_batch_step([{'slotId': 'probe12_surv', 'selection': sel_s12}]))[0]['transition']

            def _eval_seat0_value(pkt_x: dict) -> float:
                st_x = pkt_x['observation']['state']
                if st_x.get('phase') == 'finished':
                    w = st_x.get('winner')
                    return 1.0 if w == 0 else (-1.0 if w == 1 else 0.0)
                # Packet is evaluated from active decision player's perspective; negate if player == 1!
                p_seat = int(pkt_x.get('player', 0))
                enc_x = encoder.encode(pkt_x, ChoiceController(pkt_x, allow_concede=False) if (pkt_x.get('decision') or {}).get('kind') == 'choice' else None, None)
                if val_fn is not None:
                    v_p = float(val_fn(_collate_auto(encoder, [enc_x], device))[0].item())
                else:
                    _, v_p = _infer_prior(model, enc_x, device)
                return v_p if p_seat == 0 else -v_p

            raw_v_surv = _eval_seat0_value(step_surv)
            raw_v_throw = _eval_seat0_value(step_throw)
            raw_v_gap = raw_v_surv - raw_v_throw
            both_saturated = bool(raw_v_surv <= -0.95 and raw_v_throw <= -0.95)
            value_not_saturated = bool((raw_v_surv > -0.95) and (raw_v_gap >= 0.08))
            avoided_guaranteed_loss = bool(live12_act['type'] != 'end')
            chose_optimal_survival = bool(live12_key == 'play:iono')
            probes['behind_no_saturation_surrender'] = {
                'passed': bool(
                    value_not_saturated
                    and avoided_guaranteed_loss
                    and chose_optimal_survival
                    and res12_live.failed_branches == 0
                ),
                'observational': True,
                'valueNotSaturated': value_not_saturated,
                'avoidedGuaranteedLoss': avoided_guaranteed_loss,
                'choseOptimalSurvival': chose_optimal_survival,
                'liveChosen': live12_key,
                'candidateQ': _q_by_action_type(cands12, res12_live.candidate_q),
                'rawVSurvive': round(raw_v_surv, 4),
                'rawVThrow': round(raw_v_throw, 4),
                'rawVGap': round(raw_v_gap, 4),
                'saturatedAtNeg95': both_saturated,
                'failedBranches': int(res12_live.failed_branches),
            }

            senv.belief_release(['probe6_tr', 'probe7_tr', 'probe9_prized_tr', 'probe10b_tr'])
            senv.recv(senv.send_release_slots([
                'probe1', 'probe2', 'probe3', 'probe4_base', 'probe4_run', 'probe5_base', 'probe5_run',
                'probe6_run', 'probe7_run', 'probe8_run', 'probe9_run',
                'probe10a_run', 'probe10b_run', 'probe11_run',
                'probe12_base', 'probe12_throw', 'probe12_surv',
                *[f'probe9_w{wi}' for wi in range(6)],
                *[f'probe9_wu{wi}' for wi in range(6)],
            ]))

    blocking = {k: v for k, v in probes.items() if not v.get('observational')}
    passed_count = sum(1 for v in probes.values() if v['passed'])
    blocking_passed = sum(1 for v in blocking.values() if v['passed'])
    live_passed_count = sum(
        1 for k, v in probes.items()
        if (v['liveChoseEnd'] if k == 'strategic_prize_control_stall' else v['passed'])
    )
    return {
        'checkpoint': str(checkpoint),
        'valueCheckpoint': str(value_checkpoint) if value_checkpoint and Path(value_checkpoint).exists() else None,
        'valueKind': val_kind,
        'profile': profile,
        'searchConfig': {
            'worlds': scfg.worlds,
            'turnHorizon': scfg.turn_horizon,
            'searchDepth': scfg.search_depth,
            'maxSimSteps': scfg.max_sim_steps,
            'qScale': scfg.q_scale,
        },
        'elapsedSeconds': round(time.time() - t0, 2),
        'passed': passed_count,
        'livePassed': live_passed_count,
        'total': len(probes),
        'blockingPassed': blocking_passed,
        'blockingTotal': len(blocking),
        'allPassed': blocking_passed == len(blocking),
        'probes': probes,
    }


def _print_human_report(rep: dict):
    sc = rep.get('searchConfig') or {}
    print(
        f"=== Stage 10 Tactical Probe Suite [{rep.get('profile', 'online')}] "
        f"(blocking {rep['blockingPassed']}/{rep['blockingTotal']} PASS | "
        f"live {rep.get('livePassed', rep['passed'])}/{rep['total']} | "
        f"searchEval+total {rep['passed']}/{rep['total']}, {rep['elapsedSeconds']}s) ==="
    )
    print(f"  Policy : {rep['checkpoint']}")
    print(f"  Value  : {rep['valueCheckpoint']} ({rep['valueKind']})")
    print(f"  Search : worlds={sc.get('worlds')} depth={sc.get('searchDepth')} horizon={sc.get('turnHorizon')} sim={sc.get('maxSimSteps')} q_scale={sc.get('qScale')}")
    for name, info in rep['probes'].items():
        if info.get('observational'):
            mark = 'OBS-PASS' if info['passed'] else 'OBS-FAIL'
        elif name == 'strategic_prize_control_stall' and info['passed'] and not info.get('liveChoseEnd'):
            mark = 'SRCH-OK'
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
        elif name in ('combo_ultra_bloodmoon_lethal', 'combo_hawlucha_dragapult_double_ko'):
            extra = (
                f"stage={info['stageReached']} rootTop1={info['rootTop1']} rootQ={info['rootQ']} "
                f"trace={info['trace'][:8]} fb={info['failedBranches']}"
            )
        elif name == 't1_sada_bench_before_supporter':
            extra = (
                f"liveFirst={info['liveFirstAction']} energies={info['energiesAttachedEnd']} raw={info['rawPrior']} | "
                f"searchEval={info['searchEvalFirst']} (Q_bolt={info['searchEvalQBolt']} vs Q_sada={info['searchEvalQSada']}) fb={info['failedBranches']}"
            )
        elif name == 'prized_target_no_false_lethal':
            extra = (
                f"hallucinated={info['bloodmoonHallucinatedInDeck']} ultraQ={info['ultraQWhenPrized']} "
                f"Q={info['candidateQ']} fb={info['failedBranches']}"
            )
        elif name == 'no_contradictory_wash_discard':
            extra = (
                f"pos={info['positivePassed']} (washed={info['positiveWashedNew']} disc={info['positiveDiscardedNew']} prizes={info['positivePrizesLeft']}) | "
                f"neg={info['negativePassed']} (ultra={info['negativeUsedUltra']} discNew={info['negativeDiscardedNewFodder']} lum={info['negativeLuminousPreserved']} won={info['negativeRationalDiscardWon']}) fb={info['failedBranches']}"
            )
        elif name == 'eevee_missing_fire_pick':
            extra = (
                f"pickedFire={info['pickedFire']} attached={info['attachedFireToFlareon']} won={info['wonWithCarnelian']} "
                f"tr={info['trace'][:6]} fb={info['failedBranches']}"
            )
        elif name == 'behind_no_saturation_surrender':
            extra = (
                f"valOk={info['valueNotSaturated']} noThrow={info['avoidedGuaranteedLoss']} optIono={info['choseOptimalSurvival']} "
                f"live={info['liveChosen']} rawV(surv={info['rawVSurvive']}, throw={info['rawVThrow']}, gap={info['rawVGap']:+.4f}) "
                f"Q={info['candidateQ']} fb={info['failedBranches']}"
            )
        print(f"  [{mark:<8}] {name:<34} {extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    parser.add_argument('--value-checkpoint', type=str, default=str(DEFAULT_VALUE))
    parser.add_argument('--config', type=Path, default=DEFAULT_CFG)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--profile', choices=('online', 'fast'), default='online')
    parser.add_argument('--worlds', type=int, default=None)
    parser.add_argument('--turn-horizon', type=int, default=None)
    parser.add_argument('--max-sim-steps', type=int, default=None)
    parser.add_argument('--search-depth', type=int, default=None)
    parser.add_argument('--q-scale', type=float, default=None)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()

    val_path = None if args.value_checkpoint.lower() == 'none' else Path(args.value_checkpoint)
    rep = run_tactical_probes(
        checkpoint=args.checkpoint,
        value_checkpoint=val_path,
        config_path=args.config,
        device=args.device,
        profile=args.profile,
        worlds=args.worlds,
        turn_horizon=args.turn_horizon,
        max_sim_steps=args.max_sim_steps,
        search_depth=args.search_depth,
        q_scale=args.q_scale,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_human_report(rep)
    return 0 if rep['allPassed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
