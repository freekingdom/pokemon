"""Unit and end-to-end tests for Stage 1.3 frozen deck splits and Stage 2 legal 60-card variant generator."""
import json
from pathlib import Path
import subprocess
import unittest

from training.bc_ppo import main as bc_main
from training.pokemon_env import PokemonEnv
from training.rl.bc import collect_demos
from training.rl.config import load_config
from training.rl.deck_variants import (
    ALL_PRESET_DECK_IDS,
    DECK_SPLITS,
    HELDOUT_DECK_IDS,
    TRAIN_DECK_IDS,
    generate_deck_variant,
    resolve_deck_split,
    resolve_match_decks,
    validate_deck_list,
)
from training.rl.encoding import Encoder
from training.rl.evaluation import evaluate
from training.rl.network import PolicyNetwork
from training.rl.teacher import TeacherClient

HELDOUT_EXCLUSIVE_KEYS = {
    'ralts', 'kirlia', 'gardevoir', 'gardevoirL1', 'frillish', 'jellicent', 'screamTail',
    'ragingBolt', 'ragingBolt95', 'ragingBoltPlain', 'sada', 'slitherWing', 'ogerpon', 'ogerpon95',
    'eevee', 'eeveeEx', 'flareon', 'leafeon', 'wellspring', 'terapagos', 'noctowl', 'glassTrumpet', 'briar', 'areaZero',
}


class DeckVariantsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with PokemonEnv(size=1) as env:
            cls.catalog = env.catalog()
        cls.cards = cls.catalog['cards']
        cls.decks_by_id = {d['id']: d for d in cls.catalog['decks']}

    def test_frozen_split_invariants(self):
        self.assertEqual(len(TRAIN_DECK_IDS), 8)
        self.assertEqual(len(HELDOUT_DECK_IDS), 3)
        self.assertEqual(set(HELDOUT_DECK_IDS), {'preset-gardevoir', 'preset-raging-bolt', 'preset-eevee-box'})
        self.assertTrue(set(TRAIN_DECK_IDS).isdisjoint(HELDOUT_DECK_IDS))
        self.assertEqual(set(ALL_PRESET_DECK_IDS), set(self.decks_by_id))
        self.assertEqual(resolve_deck_split('train8', valid_decks=list(self.decks_by_id)), TRAIN_DECK_IDS)
        self.assertEqual(resolve_deck_split('heldout3', valid_decks=list(self.decks_by_id)), HELDOUT_DECK_IDS)
        self.assertEqual(resolve_deck_split('all11', valid_decks=list(self.decks_by_id)), ALL_PRESET_DECK_IDS)
        with self.assertRaises(ValueError):
            resolve_deck_split('unknown_split')

    def test_220_variants_pass_python_and_node_legality_and_playability(self):
        generated = []
        for deck_id in ALL_PRESET_DECK_IDS:
            base = self.decks_by_id[deck_id]
            fps = set()
            for idx in range(20):
                v = generate_deck_variant(base, self.cards, seed=20261216, variant_index=idx, max_edits=6)
                v_repeat = generate_deck_variant(base, self.cards, seed=20261216, variant_index=idx, max_edits=6)
                self.assertEqual(v['list'], v_repeat['list'], 'Variant generation must be deterministic')
                self.assertEqual(v['fingerprint'], v_repeat['fingerprint'])
                ok, errs = validate_deck_list(v['list'], self.cards)
                self.assertTrue(ok, f'{deck_id} v{idx} failed Python validation: {errs}')
                fps.add(v['fingerprint'])

                # Check evolution chain integrity: every Stage-1/2 still has its pre-evolution (or Rare Candy if base deck used Candy)
                present_names = {self.cards[k]['name'] for k in v['list']}
                base_names = {self.cards[k]['name'] for k in base['list']}
                for k in v['list']:
                    c = self.cards[k]
                    if c.get('kind') == 'pokemon' and (c.get('stage') or 0) >= 1:
                        if c['from'] in base_names:
                            self.assertIn(c['from'], present_names, f'{deck_id} v{idx} orphaned evolution {k}')
                        elif (c.get('stage') or 0) == 2:
                            self.assertIn('candy', v['list'], f'{deck_id} v{idx} dropped required Rare Candy for {k}')

                # Strict no-leakage check for train8 decks
                if deck_id in TRAIN_DECK_IDS:
                    leaked = set(v['list']).intersection(HELDOUT_EXCLUSIVE_KEYS) - set(base['list'])
                    self.assertFalse(leaked, f'Train deck {deck_id} leaked held-out cards: {leaked}')

                generated.append({'name': v['name'], 'list': v['list']})

            self.assertGreaterEqual(len(fps), 10, f'Expected >=10 unique variants for {deck_id}, got {len(fps)}')

        # Cross-verify all 220 generated variants against Node dist/decks.js:validateDeck!
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                'node', '--input-type=module', '-e',
                "import fs from 'node:fs'; import {validateDeck} from './dist/decks.js';"
                "const decks = JSON.parse(fs.readFileSync(0, 'utf8'));"
                "const bad = decks.map(d => ({name: d.name, ...validateDeck(d)})).filter(r => !r.valid);"
                "console.log(JSON.stringify({checked: decks.length, invalid: bad}));",
            ],
            input=json.dumps(generated, ensure_ascii=False),
            text=True, capture_output=True, cwd=str(root), check=True,
        )
        res = json.loads(proc.stdout)
        self.assertEqual(res['checked'], 220)
        self.assertEqual(res['invalid'], [], f'Node validateDeck rejected variants: {res["invalid"][:3]}')

    def test_bc_check_and_variant_teacher_demos_and_heldout_eval(self):
        # 1) CLI --check with --deck-split train8 --variant-ratio 0.6
        rc = bc_main([
            '--check', '--source', 'teacher', '--deck-split', 'train8',
            '--mirror-ratio', '0.2', '--variant-ratio', '0.6', '--seed', '20261216',
        ])
        self.assertEqual(rc, 0)

        # 2) End-to-end Teacher BC collection on 100% legal 60-card variants of train8!
        cfg = load_config()
        cfg['max_steps'] = 600
        cfg['max_turns'] = 100
        encoder = Encoder(self.catalog)
        self.assertTrue(self.catalog['coreFingerprint'].startswith('081b9c36'))
        self.assertEqual(encoder.metadata['encoderVersion'], 8)

        with PokemonEnv(size=1, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env, TeacherClient() as teacher:
            episodes = collect_demos(
                env, encoder, cfg, games=4, seed=20261216, num_envs=1,
                source='teacher', teacher=teacher, mirror_ratio=0.25,
                decks=TRAIN_DECK_IDS, variant_ratio=1.0, variant_edits=6,
            )
            self.assertEqual(len(episodes), 4)
            for ep in episodes:
                self.assertEqual(ep['variantsUsed'], [True, True])
                self.assertGreater(ep['sampleCount'], 10)
                self.assertFalse(ep['truncated'], f'Unexpected truncation on variant game: {ep["reason"]}')

            # 3) End-to-end heldout3 variant evaluation with random untrained PolicyNetwork!
            model = PolicyNetwork(encoder, cfg['hidden'], cfg['embedding'])
            report = evaluate(
                env, encoder, model, cfg, games_per_case=1, seed=2026,
                deterministic=True, opponents=('random',),
                include_mirrors=False, decks=HELDOUT_DECK_IDS,
                learner_decks=(HELDOUT_DECK_IDS[0],), variant_ratio=1.0, variant_edits=6,
            )
            self.assertEqual(report['variantRatio'], 1.0)
            self.assertEqual(report['decks'], list(HELDOUT_DECK_IDS))
            self.assertEqual(report['summary']['games'], 8)


if __name__ == '__main__':
    unittest.main()
