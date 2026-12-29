import unittest
from pathlib import Path

from training.stage10_tactical_probes import DEFAULT_CKPT, DEFAULT_VALUE, run_tactical_probes


class Stage10TacticalProbesTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_all_four_fixed_board_tactical_probes_pass(self):
        rep = run_tactical_probes(
            checkpoint=DEFAULT_CKPT,
            value_checkpoint=DEFAULT_VALUE if DEFAULT_VALUE.exists() else None,
            device='cpu',
        )
        for name, info in rep['probes'].items():
            if info.get('observational'):
                self.assertEqual(info['failedBranches'], 0, f'Observational probe `{name}` had failedBranches: {info}')
            else:
                self.assertTrue(info['passed'], f'Tactical probe `{name}` failed: {info}')
        self.assertTrue(rep['allPassed'])
        self.assertEqual(rep['blockingTotal'], 5)
        self.assertEqual(rep['total'], 12)
        for combo_name in ('combo_ultra_bloodmoon_lethal', 'combo_hawlucha_dragapult_double_ko'):
            cinfo = rep['probes'][combo_name]
            self.assertTrue(cinfo['passed'], f'Combo probe `{combo_name}` failed: {cinfo}')
            self.assertEqual(cinfo['stageReached'], 'WON')
            self.assertEqual(cinfo['failedBranches'], 0)
        # Probe 10b rational-discard counterexample must pass even on v1 (2A+2B handles lethal)
        self.assertTrue(
            rep['probes']['no_contradictory_wash_discard']['negativeRationalDiscardWon'],
            f"Probe 10b rational discard counterexample failed: {rep['probes']['no_contradictory_wash_discard']}",
        )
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
