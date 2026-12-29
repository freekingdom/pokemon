import unittest
from pathlib import Path

from training.rl.is_mcts import _endgame_deck_search_extras, _own_bench_limit, _revealed_coin_flips
from training.stage10_tactical_probes import (
    DEFAULT_CKPT,
    DEFAULT_VALUE,
    _build_dragapult_3plus3_state,
    _build_eevee_trap_state,
    _build_hawlucha_dragapult_double_ko_state,
    _build_probe10_negative_rational_discard_state,
    _build_probe10_positive_preserve_state,
    _build_probe11_eevee_missing_fire_state,
    _build_probe12_behind_survival_state,
    _build_t1_neo_upper_state,
    _build_t1_sada_order_state,
    _build_ultra_bloodmoon_lethal_state,
    run_tactical_probes,
)


def _count_player_cards(p: dict) -> int:
    n = len(p.get('hand') or []) + len(p.get('discard') or []) + len(p.get('prizes') or []) + len(p.get('deck') or [])
    for m in ([p.get('active')] if p.get('active') else []) + list(p.get('bench') or []):
        n += len(m.get('stack') or []) + len(m.get('energies') or []) + (1 if m.get('tool') else 0)
    return n


class Stage10TacticalProbesTests(unittest.TestCase):
    def test_revealed_coin_flips_extracts_new_flip_sequence_from_logs(self):
        before = {'logs': ['第1回合开始', '粉碎之锤投币：反面']}
        after = {'logs': ['第1回合开始', '粉碎之锤投币：反面', '使用粉碎之锤', '粉碎之锤投币：正面']}
        self.assertEqual(_revealed_coin_flips(before, after), [True])

    def test_endgame_deck_search_extras_respects_area_zero_8_bench(self):
        catalog = {
            'terapagos': {'kind': 'pokemon', 'stage': 0, 'tera': True},
            'dreepyM2b': {'kind': 'pokemon', 'stage': 0, 'tera': False},
            'bloodmoon': {
                'kind': 'pokemon', 'stage': 0, 'tera': False,
                'ability': {'text': '对手已拿取奖赏卡越多，使用招式所需的无色能量减少。'},
                'attacks': [{'name': '血月', 'cost': 'CCCCC', 'damage': 240}],
            },
        }
        bench5 = [{'id': f'b{i}', 'stack': [{'key': 'dreepyM2b'}]} for i in range(5)]
        ranked = [{'dkey': 'bloodmoon', 'sem': {'optionSigs': [{'cardKey': 'bloodmoon'}]}, 'sum_p': 0.01}]
        base_state = {
            'players': [
                {'active': {'id': 'a0', 'stack': [{'key': 'terapagos'}]}, 'bench': bench5, 'prizes': [{}] * 2},
                {'active': {'id': 'oa0', 'stack': [{'key': 'dreepyM2b'}]}, 'bench': [], 'prizes': [{}] * 2},
            ],
            'stadium': None,
        }
        # Without Area Zero: 5 bench is full -> returns []
        self.assertEqual(_own_bench_limit(base_state, base_state['players'][0], catalog), 5)
        self.assertEqual(_endgame_deck_search_extras({'player': 0, 'observation': {'state': base_state}}, ranked, catalog), [])
        # With Area Zero + own Tera in play: 8 bench limit -> 5 bench still has 3 empty slots -> returns Bloodmoon!
        az_state = {**base_state, 'stadium': {'card': {'key': 'areaZero'}}}
        self.assertEqual(_own_bench_limit(az_state, az_state['players'][0], catalog), 8)
        extras = _endgame_deck_search_extras({'player': 0, 'observation': {'state': az_state}}, ranked, catalog)
        self.assertEqual(len(extras), 1)
        self.assertEqual(extras[0]['sem']['optionSigs'][-1]['cardKey'], 'bloodmoon')
        # With Area Zero + 8 bench full -> returns []
        az_full = {
            **az_state,
            'players': [
                {**az_state['players'][0], 'bench': bench5 + [{'id': f'b{i}', 'stack': [{'key': 'dreepyM2b'}]} for i in range(5, 8)]},
                az_state['players'][1],
            ],
        }
        self.assertEqual(_endgame_deck_search_extras({'player': 0, 'observation': {'state': az_full}}, ranked, catalog), [])

    def test_all_probe_builders_have_exact_60_cards_each_side(self):
        dummy = {'turn': 1, 'current': 0, 'players': [{'turns': 0}, {'turns': 0}]}
        builders = {
            'probe1_free_evo': _build_eevee_trap_state(dummy, own_prizes=6, hand_flareon=True),
            'probe2_stall': _build_eevee_trap_state(dummy, own_prizes=6, hand_flareon=False),
            'probe3_win_ko': _build_eevee_trap_state(dummy, own_prizes=2, hand_flareon=False),
            'probe4_3plus3': _build_dragapult_3plus3_state(dummy),
            'probe5_neo_upper': _build_t1_neo_upper_state(dummy),
            'probe6_bloodmoon': _build_ultra_bloodmoon_lethal_state(dummy),
            'probe7_hawlucha': _build_hawlucha_dragapult_double_ko_state(dummy),
            'probe8_sada': _build_t1_sada_order_state(dummy),
            'probe10a_preserve': _build_probe10_positive_preserve_state(dummy),
            'probe10b_rational': _build_probe10_negative_rational_discard_state(dummy),
            'probe11_eevee_fire': _build_probe11_eevee_missing_fire_state(dummy),
            'probe12_behind': _build_probe12_behind_survival_state(dummy),
        }
        for name, vis in builders.items():
            self.assertEqual(_count_player_cards(vis['players'][0]), 60, f'{name} p0 != 60')
            self.assertEqual(_count_player_cards(vis['players'][1]), 60, f'{name} p1 != 60')

    @unittest.skipUnless(DEFAULT_CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_all_fixed_board_tactical_probes_pass(self):
        rep = run_tactical_probes(
            checkpoint=DEFAULT_CKPT,
            value_checkpoint=DEFAULT_VALUE if DEFAULT_VALUE.exists() else None,
            device='cpu',
            profile='online',
        )
        self.assertEqual(rep['profile'], 'online')
        self.assertEqual(rep['searchConfig']['searchDepth'], 3)
        self.assertEqual(rep['searchConfig']['maxSimSteps'], 64)
        self.assertEqual(rep['searchConfig']['qScale'], 3.0)
        self.assertIn('livePassed', rep)
        for name, info in rep['probes'].items():
            if info.get('observational'):
                self.assertEqual(info['failedBranches'], 0, f'Observational probe `{name}` had failedBranches: {info}')
            else:
                self.assertTrue(info['passed'], f'Tactical probe `{name}` failed: {info}')
        self.assertTrue(rep['allPassed'])
        self.assertEqual(rep['blockingTotal'], 7)
        self.assertEqual(rep['total'], 12)
        for combo_name in ('combo_ultra_bloodmoon_lethal', 'combo_hawlucha_dragapult_double_ko'):
            cinfo = rep['probes'][combo_name]
            self.assertTrue(cinfo['passed'], f'Combo probe `{combo_name}` failed: {cinfo}')
            self.assertEqual(cinfo['stageReached'], 'WON')
            self.assertEqual(cinfo['failedBranches'], 0)
        p10 = rep['probes']['no_contradictory_wash_discard']
        self.assertTrue(p10['negativePassed'], f'Probe 10b failed: {p10}')
        self.assertTrue(p10['negativeUsedUltra'])
        self.assertTrue(p10['negativeDiscardedNewFodder'])
        self.assertTrue(p10['negativeLuminousPreserved'])
        self.assertTrue(p10['negativeRationalDiscardWon'])
        p12 = rep['probes']['behind_no_saturation_surrender']
        for k in ('valueNotSaturated', 'avoidedGuaranteedLoss', 'choseOptimalSurvival'):
            self.assertIn(k, p12)
        for expected in (
            't1_neo_upper_stage2_target',
            'combo_ultra_bloodmoon_lethal',
            'combo_hawlucha_dragapult_double_ko',
            't1_sada_bench_before_supporter',
            'prized_target_no_false_lethal',
            'no_contradictory_wash_discard',
            'eevee_missing_fire_pick',
            'behind_no_saturation_surrender',
        ):
            self.assertIn(expected, rep['probes'])


if __name__ == '__main__':
    unittest.main()
