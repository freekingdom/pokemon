"""Read-only compatibility regression against the deployed stage6 checkpoint."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from training.pokemon_env import PokemonEnv
from training.ppo_inference import PPOInferenceService

ROOT=Path(__file__).resolve().parents[1]
FROZEN=json.loads((ROOT/'training/compat/stage6-catalog.json').read_text())
CHECKPOINT=ROOT/'models/ppo-stage6-all11-u500-best.pt'

class Stage6CardPoolTests(unittest.TestCase):
    @unittest.skipUnless(CHECKPOINT.is_file(), 'deployed checkpoint not installed')
    def test_original_vocab_and_predictions_survive_catalog_expansion(self):
        before=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
        with PokemonEnv(size=1,max_steps=40,max_turns=20) as env:
            expanded=env.catalog()
            self.assertEqual(len(expanded['cards']),239)
            old=PPOInferenceService(CHECKPOINT)
            new=PPOInferenceService(CHECKPOINT)
            old.init(FROZEN)
            new.init(expanded)
            self.assertEqual(len(new.encoder.keys),184)
            self.assertEqual(old.encoder.metadata,new.encoder.metadata)
            np.testing.assert_array_equal(old.encoder.static,new.encoder.static)
            for d in FROZEN['decks']:
                packet=env.reset(seed=17,decks=[d['id'],'preset-joltik'],first=0)
                a=old.encoder.encode(packet)
                b=new.encoder.encode(packet)
                for k in vars(a):
                    np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
                with torch.no_grad():
                    x=old.model.analyze([a], 'cpu',True,0)
                    y=new.model.analyze([b], 'cpu',True,0)
                self.assertEqual(x[0],y[0])
            for key in ('drifloon','magneton','blissey','grandTree','spikyEnergy'):
                with self.assertRaisesRegex(ValueError,'Unknown card key'):
                    new.encoder.key({'key':key})
        self.assertEqual(before,hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
