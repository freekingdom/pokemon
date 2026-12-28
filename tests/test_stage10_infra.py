import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from training.pokemon_env import PokemonEnv
from training.rl import stage7
from training.rl.architectures import architecture_fingerprint, build_policy_network
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.is_mcts import SearchConfig
from training.rl.stage8 import load_checkpoint_network, load_reference_compat
from training.stage9_exit import collect_exit_episodes, split_exit_episodes, build_exit_schedule
from training.stage9_search_eval import run_benchmark_arm, build_match_schedule
from training.stage10_pool import bind_curriculum
from training.stage9_value_net import (
    AUX_TARGET_DIM,
    AUX_TARGET_NAMES,
    StandaloneValueNet,
    VALUE_NET_KIND,
    VALUE_NET_VERSION,
    load_value_network,
    sample_has_aux,
)
from training.stage10_migrate import DEFAULT_SOURCE_CATALOG, migrate_checkpoint


ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
V3_CKPT = ROOT / 'models' / 'stage9-value-v3.pt'
CFG_PATH = ROOT / 'training' / 'configs' / 'stage7-rlhf.json'


def _make_expanded_catalog(base_cat: dict, *, n_new_cards: int = 105) -> dict:
    """Append `n_new_cards` synthetic H/I/J cards + brand-new attack/ability effects onto `base_cat`."""
    exp = copy.deepcopy(base_cat)
    exp['rulesFingerprint'] = 'synthetic_stage10_expanded_rules_fp'
    cards = exp['cards']
    for i in range(n_new_cards):
        key = f'synNewCard{i:03d}'
        if i % 5 == 0:
            cards[key] = {
                'key': key,
                'name': f'新宝可梦{i}',
                'kind': 'pokemon',
                'type': ['G', 'R', 'W', 'L', 'P', 'F', 'D', 'M', 'C'][i % 9],
                'hp': 120 + (i % 4) * 50,
                'stage': i % 3,
                'from': None if (i % 3 == 0) else f'新宝可梦{max(0, i - 1)}',
                'retreat': 1 + (i % 2),
                'ex': (i % 10 == 0),
                'attacks': [{
                    'name': f'新招式{i}',
                    'cost': 'RC',
                    'damage': 90,
                    'effect': f'synNewAtkEffect{i % 4}',
                    'text': '新环境测试招式',
                }],
                'ability': {
                    'name': f'新特性{i}',
                    'effect': f'synNewAbEffect{i % 3}',
                    'text': '新环境测试特性',
                } if (i % 2 == 0) else None,
            }
        elif i % 5 == 1:
            cards[key] = {'key': key, 'name': f'新支援者{i}', 'kind': 'supporter', 'text': '抽3张牌。'}
        elif i % 5 == 2:
            cards[key] = {'key': key, 'name': f'新物品{i}', 'kind': 'item', 'text': '检索1张基础宝可梦。'}
        elif i % 5 == 3:
            cards[key] = {'key': key, 'name': f'新道具{i}', 'kind': 'tool', 'text': '伤害+20。'}
        else:
            cards[key] = {'key': key, 'name': f'新竞技场{i}', 'kind': 'stadium', 'text': '每回合1次。'}
    return exp


class Stage10InfraTests(unittest.TestCase):
    def test_public_flip_replayed_before_hammer_target(self):
        from training.rl.is_mcts import SearchEnv, canonical_action_signature, _revealed_coin_flips

        with PokemonEnv() as env, SearchEnv() as search:
            pkt = env.reset(seed=619, decks=['preset-dragapult', 'preset-fire'], first=0)
            while pkt['observation']['state']['phase'] == 'setup':
                pkt = env.step(env.baseline('fallback'))
            state = pkt['observation']['state']
            state.update(turn=6, current=0)
            me, opp = state['players']
            me.update(turns=3, hand=[dict(id='hammer1', key='hammer')], discard=[], bench=[])
            me['deck'] = [{'hidden': True}] * (58 - len(me['prizes']))
            bench = copy.deepcopy(opp['active'])
            bench['id'] = bench['stack'][0]['id'] = 'second'
            bench['stack'][0]['key'] = 'charmander'
            opp['bench'] = [bench]
            for i, mon in enumerate([opp['active'], bench]):
                mon['energies'] = [dict(id=f'energy{i}', key='fire')]
            root = search.determinize_many([dict(slotId='root', visibleState=state, seat=0, seed=20)])[0]
            state = root['packet']['observation']['state']  # simulation starts with an empty log
            sig = canonical_action_signature(dict(type='play', id='hammer1'))
            branches = [dict(fromSlotId='root', toSlotId=f'test{i}', rngSeed=i) for i in range(12)]
            first = search.clone_and_step_many([dict(item, actionSignature=sig) for item in branches])
            flips = [_revealed_coin_flips(state, row['transition']['observation']['state']) for row in first]
            self.assertIn([False], flips)
            self.assertIn([True], flips)
            heads = first[flips.index([True])]['transition']
            title = heads['decision']['choice']['title']
            previous = [dict(text='捕捉器投币：反面'), dict(text='上一步')]
            current = previous[1:] + heads['observation']['state']['logs']
            observed = _revealed_coin_flips(dict(logs=previous), dict(logs=current))
            self.assertEqual(observed, [True])
            req = [dict(item, rootActionSignature=sig, currentChoiceTitle=title,
                        revealedFlips=observed,
                        branchSelection=dict(operation='select', optionSigs=[dict(monId=opp['active']['id'])]))
                   for item in branches]
            results = search.recv(search.send_clone_and_replay_choice_many(req))
            self.assertEqual(len(results), len(branches))
            for row in results:
                self.assertNotIn('error', row)
                self.assertEqual(_revealed_coin_flips(state, row['transition']['observation']['state']), [True])

    def test_stage10_pool_and_schedule(self):
        cat = _make_expanded_catalog(json.loads(DEFAULT_SOURCE_CATALOG.read_text()))
        cfg = load_config(CFG_PATH)
        cur = bind_curriculum(cfg, cat)
        self.assertNotIn('synNewCard000', cfg['stage7']['new_keys'])
        self.assertEqual(len(cur.ids), 19)
        subset = cur.ids[:6]
        specs = build_exit_schedule(cur, games=24, opponent_names=['self'],
                                    learner_decks=subset, opponent_decks=subset)
        self.assertEqual({d for row in specs for d in row['decks']}, set(subset))
        pairs = build_match_schedule(cur, learner_decks=subset[:1], opponent_decks=subset[1:2],
                                     games_per_deck=2, paired_seats=True)
        self.assertEqual(len(pairs), 4)
        for a, b in zip(pairs[::2], pairs[1::2]):
            for k in ('seed', 'decks', 'first', 'pairId'):
                self.assertEqual(a[k], b[k])
            self.assertEqual(a['learnerDeck'], b['opponentDeck'])
            self.assertNotEqual(a['learnerSeat'], b['learnerSeat'])
        cfg['stage10_pool'] = {'required_cards': ['synNewCard000']}
        with self.assertRaisesRegex(ValueError, 'Required cards'):
            bind_curriculum(cfg, cat)
        cfg['stage10_pool'] = {'excluded_cards': ['charizard']}
        with self.assertRaisesRegex(ValueError, 'Illegal cards'):
            bind_curriculum(cfg, cat)

    @unittest.skipUnless((ROOT / 'models/stage7-u1300.pt').exists(), 'Requires U1300')
    def test_repeated_u1300_migration(self):
        cat = _make_expanded_catalog(json.loads(DEFAULT_SOURCE_CATALOG.read_text()))
        cat['cards']['synNewCard000']['attacks'] *= 3
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'reference.pt'
            info = migrate_checkpoint(ROOT / 'models/stage7-u1300.pt', out, target_catalog=cat)
            self.assertEqual(info['sourceUpdates'], 1300)
            self.assertEqual(info['sourceSteps'], 7826474)
            label, _ = load_reference_compat({'stage7': {'reference': str(out)}}, Encoder(cat), 'cpu', resume=False)
            self.assertEqual(label, 'u1300')

    def test_stage9_catalog_snapshot_matches_live_engine(self):
        self.assertTrue(DEFAULT_SOURCE_CATALOG.exists(), 'stage9-catalog.json snapshot must exist')
        snap = json.loads(DEFAULT_SOURCE_CATALOG.read_text(encoding='utf8'))
        with PokemonEnv() as env:
            live = env.catalog()
        self.assertTrue(set(snap['cards']) <= set(live['cards']))
        for key, card in snap['cards'].items():
            self.assertEqual(card, live['cards'][key], key)
        self.assertEqual(len(snap['cards']), 239)

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_additive_migration_policy_and_valuenet_v3_v4_with_105_new_cards(self):
        base_cat = json.loads(DEFAULT_SOURCE_CATALOG.read_text(encoding='utf8'))
        exp_cat = _make_expanded_catalog(base_cat, n_new_cards=105)
        # Grow both the move vocabulary and number of physical slots before TM index 99.
        exp_cat['cards']['synNewCard000']['attacks'] *= 3
        old_enc = Encoder(base_cat)
        new_enc = Encoder(exp_cat)
        self.assertEqual(len(new_enc.keys) - len(old_enc.keys), 105)
        self.assertGreater(new_enc.static.shape[1], old_enc.static.shape[1])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Policy checkpoint migration (+105 cards + new effects + real-engine probe verification!)
            pol_out = td_path / 'policy-migrated.pt'
            pol_info = migrate_checkpoint(
                CKPT, pol_out,
                source_catalog=base_cat,
                target_catalog=exp_cat,
                skip_env_probes=False,
            )
            self.assertEqual(pol_info['kind'], 'policy')
            self.assertEqual(pol_info['newMaxAttacks'], old_enc.max_attacks + 1)
            self.assertLess(pol_info['maxReferenceError'], 1e-6)
            self.assertEqual(pol_info['oldCards'], 239)
            self.assertEqual(pol_info['newCards'], 344)
            self.assertLessEqual(pol_info['maxTableError'], 1e-6)
            self.assertLessEqual(pol_info['maxProbabilityError'], 2e-5)
            self.assertLessEqual(pol_info['maxValueError'], 2e-5)
            self.assertGreater(pol_info['probes'], 20)
            mig_pol, _ = load_checkpoint_network(pol_out, new_enc, 'cpu')
            self.assertEqual(mig_pol.card_embedding.num_embeddings, len(new_enc.keys))
            src, _ = load_checkpoint_network(CKPT, old_enc, 'cpu')
            board = mig_pol.board_proj[0].weight
            self.assertTrue(torch.equal(board[:, -25:], src.board_proj[0].weight[:, -25:]))
            self.assertEqual(torch.count_nonzero(board[:, -50:-25]).item(), 0)
            start = 3 * src.card_embedding.embedding_dim + old_enc.effect_offset - 6 * 101
            for i in range(6):
                orig = start + i * 101
                dest = start + i * 131
                a, b = src.cand_proj[0].weight, mig_pol.cand_proj[0].weight
                self.assertTrue(torch.equal(a[:, orig+71:orig+101], b[:, dest+101:dest+131]))
                self.assertEqual(torch.count_nonzero(b[:, dest+71:dest+101]).item(), 0)

            # 2. Real ValueNet V3 migration (`auxDim=0`)
            if V3_CKPT.exists():
                v3_out = td_path / 'v3-migrated.pt'
                v3_info = migrate_checkpoint(
                    V3_CKPT, v3_out,
                    source_catalog=base_cat,
                    target_catalog=exp_cat,
                    skip_env_probes=False,
                )
                self.assertEqual(v3_info['kind'], VALUE_NET_KIND)
                self.assertEqual(v3_info['auxDim'], 0)
                self.assertEqual(v3_info['newCards'], 344)
                self.assertLessEqual(v3_info['maxTableError'], 1e-6)
                self.assertLessEqual(v3_info['maxProbError'], 2e-5)
                eval_fn, v3_ck, v3_kind = load_value_network(v3_out, new_enc, 'cpu')
                self.assertEqual(v3_kind, VALUE_NET_KIND)
                self.assertEqual(v3_ck['encoder'], new_enc.metadata)
                self.assertTrue(callable(eval_fn))

            # 3. ValueNet V4 migration (`auxDim=6` multi-task auxiliary head!)
            v4_cfg = load_config(CFG_PATH)
            v4_src_net = StandaloneValueNet(
                build_policy_network(old_enc, v4_cfg),
                hidden_dim=int(v4_cfg['hidden']),
                dropout=0.15,
                aux_dim=AUX_TARGET_DIM,
            ).eval()
            v4_src_path = td_path / 'v4-src.pt'
            torch.save({
                'kind': VALUE_NET_KIND,
                'version': VALUE_NET_VERSION,
                'encoder': old_enc.metadata,
                'config': v4_cfg,
                'architectureFingerprint': architecture_fingerprint(v4_cfg.get('architecture', 'mlp')),
                'dropout': 0.15,
                'auxDim': AUX_TARGET_DIM,
                'auxTargets': list(AUX_TARGET_NAMES),
                'model': v4_src_net.state_dict(),
            }, v4_src_path)
            v4_out = td_path / 'v4-migrated.pt'
            v4_info = migrate_checkpoint(
                v4_src_path, v4_out,
                source_catalog=base_cat,
                target_catalog=exp_cat,
                skip_env_probes=False,
            )
            self.assertEqual(v4_info['auxDim'], AUX_TARGET_DIM)
            self.assertLessEqual(v4_info['maxTableError'], 1e-6)
            self.assertLessEqual(v4_info['maxProbError'], 2e-5)
            self.assertLessEqual(v4_info['maxAuxLogitError'], 2e-5)
            _, v4_ck, _ = load_value_network(v4_out, new_enc, 'cpu')
            self.assertEqual(v4_ck['auxDim'], AUX_TARGET_DIM)

            # 4. Safety invariant: deleting a rotated G-block card must raise loudly!
            bad_cat = copy.deepcopy(exp_cat)
            del bad_cat['cards']['charizard']
            with self.assertRaises(ValueError) as ctx:
                migrate_checkpoint(
                    CKPT, td_path / 'should-fail.pt',
                    source_catalog=base_cat,
                    target_catalog=bad_cat,
                    skip_env_probes=True,
                )
            self.assertIn('Never delete rotated cards', str(ctx.exception))

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_search_vs_search_eval_mode_and_cli(self):
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            curriculum = stage7.Curriculum(cfg, catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            val_fn = load_value_network(V3_CKPT, encoder, 'cpu')[0] if V3_CKPT.exists() else None

            l_scfg = SearchConfig(
                worlds=2, top_k=2, turn_horizon=1, max_sim_steps=18,
                search_choices=True, choice_scope='board_hand_deck', search_depth=1,
            )
            o_scfg = SearchConfig(
                worlds=2, top_k=2, turn_horizon=1, max_sim_steps=18,
                search_choices=True, choice_scope='board', search_depth=1,
            )
            specs = [{
                'index': 0, 'seed': 931001, 'learnerDeck': 'preset-fire', 'opponentDeck': 'preset-joltik',
                'learnerSeat': 0, 'first': 0, 'decks': ['preset-fire', 'preset-joltik'],
            }]
            rep = run_benchmark_arm(
                env=env, encoder=encoder, learner_model=model, opp_model=model,
                curriculum=curriculum, cfg=cfg, specs=specs, device='cpu',
                use_search=True, search_cfg=l_scfg, use_cancel_guard=False,
                custom_deck_file=cfg['stage7']['deck_file'], value_eval_fn=val_fn,
                opp_use_search=True, opp_search_cfg=o_scfg, opp_value_eval_fn=val_fn,
                progress_every=0, label='search_vs_search',
            )
            s = rep['summary']
            self.assertEqual(s['games'], 1)
            self.assertIsNotNone(s['searchStats'])
            self.assertIsNotNone(s['oppSearchStats'])
            self.assertGreater(s['searchStats']['searchedDecisions'], 0)
            self.assertGreater(s['oppSearchStats']['searchedDecisions'], 0)
            self.assertEqual(s['searchStats']['failedBranches'], 0)
            self.assertEqual(s['oppSearchStats']['failedBranches'], 0)

        # CLI end-to-end smoke with --opponent-search --skip-raw
        with tempfile.TemporaryDirectory() as td:
            cmd = [
                sys.executable, '-m', 'training.stage9_search_eval',
                '--config', str(CFG_PATH),
                '--checkpoint', str(CKPT),
                '--opponent', 'self',
                '--opponent-search',
                '--skip-raw', '--paired-seats', '--cancel-guard',
                '--decks', 'preset-fire',
                '--games-per-deck', '1',
                '--envs', '1',
                '--device', 'cpu',
                '--worlds', '2',
                '--top-k', '2',
                '--turn-horizon', '1',
                '--max-sim-steps', '16',
                '--choice-scope', 'board_hand_deck',
                '--opp-choice-scope', 'board',
                '--output', td,
            ]
            if V3_CKPT.exists():
                cmd.extend(['--value-checkpoint', str(V3_CKPT)])
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
            summary = json.loads((Path(td) / 'summary.json').read_text(encoding='utf8'))
            self.assertTrue(summary['opponentSearch'])
            self.assertEqual(summary['games'], 2)
            self.assertEqual(summary['policy']['sha256'], summary['opponentPolicy']['sha256'])
            self.assertTrue(summary['pairedSeats'])
            report = json.loads((Path(td) / 'search-report.json').read_text())
            left, right = report['episodes']
            self.assertEqual(left['seed'], right['seed'])
            self.assertNotEqual(left['learnerSeat'], right['learnerSeat'])
            self.assertIsNotNone(left['opponentCancelGuard'])
            self.assertIsNone(summary['raw'])
            self.assertEqual(summary['oppSearchConfig']['choice_scope'], 'board')
            self.assertEqual(summary['searchConfig']['choice_scope'], 'board_hand_deck')
            self.assertGreater(summary['search']['oppSearchStats']['searchedDecisions'], 0)

    @unittest.skipUnless(CKPT.exists(), 'Requires models/ppo-stage7-latest.pt')
    def test_exit_both_sides_search_exports_dual_policy_and_v4_value_samples(self):
        cfg = load_config(CFG_PATH)
        with PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            stage7.bind_plan(cfg, catalog)
            curriculum = stage7.Curriculum(cfg, catalog)
            model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
            val_fn = load_value_network(V3_CKPT, encoder, 'cpu')[0] if V3_CKPT.exists() else None

            scfg = SearchConfig(
                worlds=2, top_k=2, turn_horizon=1, max_sim_steps=18,
                search_choices=True, choice_scope='board_hand_deck', search_depth=1,
            )
            specs = [
                {
                    'index': 0, 'seed': 932001, 'decks': ['preset-fire', 'preset-joltik'],
                    'learnerDeck': 'preset-fire', 'opponentDeck': 'preset-joltik',
                    'learnerSeat': 0, 'first': 0, 'opponentName': 'self',
                },
                {
                    'index': 1, 'seed': 932009, 'decks': ['preset-joltik', 'preset-fire'],
                    'learnerDeck': 'preset-fire', 'opponentDeck': 'preset-joltik',
                    'learnerSeat': 1, 'first': 1, 'opponentName': 'self',
                },
            ]
            episodes, stats = collect_exit_episodes(
                env, encoder, model, {'self': model}, curriculum, cfg, specs,
                device='cpu', search_cfg=scfg, custom_deck_file=cfg['stage7']['deck_file'],
                value_eval_fn=val_fn, both_sides_search=True, seed=932001, progress_every=0,
            )
            self.assertEqual(len(episodes), 2)
            self.assertEqual(stats['failedBranches'], 0)
            for ep in episodes:
                decks_in_samples = {s.deck_id for s in ep['samples']}
                self.assertEqual(
                    decks_in_samples, {'preset-fire', 'preset-joltik'},
                    'both_sides_search must collect ExIt policy targets from BOTH seats',
                )
                if ep['terminated'] and not ep['truncated']:
                    # Winning side gets terminal_value=+1, losing side gets -1!
                    z_by_deck = {s.deck_id: s.terminal_value for s in ep['samples']}
                    self.assertEqual(set(z_by_deck.values()), {1.0, -1.0})

                    v_samples = ep['valueSamples']
                    v_decks = {vs.deck_id for vs in v_samples}
                    self.assertEqual(
                        v_decks, {'preset-fire', 'preset-joltik'},
                        'both_sides_search must export stratified V4 ValueSamples from BOTH seats',
                    )
                    p_by_deck = {vs.deck_id: vs.target_prob for vs in v_samples}
                    self.assertEqual(set(p_by_deck.values()), {0.0, 1.0})
                    for vs in v_samples:
                        self.assertTrue(sample_has_aux(vs))
                        self.assertEqual(len(vs.aux_targets), AUX_TARGET_DIM)

            # Verify episode-level split keeps both seats of the same episode together (0 leakage!)
            tr_s, va_s = split_exit_episodes(episodes, val_fraction=0.5, seed=932001)
            self.assertTrue(tr_s and va_s)
            self.assertEqual({s.episode_id for s in tr_s} & {s.episode_id for s in va_s}, set())


if __name__ == '__main__':
    unittest.main()
