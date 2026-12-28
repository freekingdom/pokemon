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
                self.assertIn('liveTarget', info)
            else:
                self.assertTrue(info['passed'], f'Tactical probe `{name}` failed: {info}')
        self.assertTrue(rep['allPassed'])
        self.assertIn('t1_neo_upper_stage2_target', rep['probes'])


if __name__ == '__main__':
    unittest.main()
