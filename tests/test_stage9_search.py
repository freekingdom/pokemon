import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from training.pokemon_env import ParallelPokemonEnv, PokemonEnv
from training.rl import stage7
from training.rl.choices import ChoiceController
from training.rl.config import load_config
from training.rl.encoding import Encoder
from training.rl.guarded_stage7 import guard_fingerprint
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    _gumbel_improved_policy,
    _infer_promotion_advance_mode,
    _is_ko_promotion_choice,
    _select_choice_candidates,
    _select_ply2_candidates,
    _select_root_candidates,
    _select_root_decision_from_q,
    canonical_action_signature,
)
from training.rl.network import collate
from training.rl.stage8 import load_checkpoint_network, load_reference_compat
from training.stage9_human_audit import HumanBlunderAuditor, aggregate_human_audits
from training.stage9_search_eval import build_match_schedule, run_benchmark_arm


ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'models' / 'ppo-stage7-latest.pt'
CFG_PATH = ROOT / 'training' / 'configs' / 'stage8-rlhf.json'


class Stage9SearchTests(unittest.TestCase):
    def test_gumbel_improved_policy_monotonicity_and_unsearched_safety(self):
        # 1) Higher Q flips prior top-1 cleanly
        prior = np.array([0.60, 0.30, 0.10, 0.00], dtype=np.float32)
        mask = np.array([True, True, True, False], dtype=bool)
        improved, exp_v = _gumbel_improved_policy(prior, mask, candidate_q={0: -0.25, 1: 0.45}, q_scale=4.0)
        self.assertAlmostEqual(float(improved.sum()), 1.0, places=5)
        self.assertEqual(float(improved[3]), 0.0)
        self.assertEqual(int(np.argmax(improved)), 1, 'Higher cross-turn Q must flip prior top-1')
        self.assertGreaterEqual(exp_v, -0.25)
        self.assertLessEqual(exp_v, 0.45)

        # 2) Codex Regression (Stage 9.2 label hygiene):
        #    When searched candidates 0 & 1 BOTH have bad Q (-0.7, -0.6), unsearched candidate 2
        #    MUST NEVER be boosted above its prior (0.05)!
        prior2 = np.array([0.55, 0.40, 0.05], dtype=np.float32)
        mask2 = np.array([True, True, True], dtype=bool)
        imp2, exp_v2 = _gumbel_improved_policy(prior2, mask2, candidate_q={0: -0.70, 1: -0.60}, q_scale=4.0)
        self.assertAlmostEqual(float(imp2.sum()), 1.0, places=5)
        self.assertLessEqual(float(imp2[2]), 0.05 + 1e-6, 'Unsearched action must NEVER gain probability over its prior')
        self.assertGreaterEqual(exp_v2, -0.70 - 1e-6)
        self.assertLessEqual(exp_v2, -0.60 + 1e-6)

    def test_select_root_candidates_keeps_both_attack_and_end(self):
        # Codex Regression P1: `end` must NEVER overwrite `attack`!
        pkt = {
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}},
                    {'action': {'type': 'play', 'id': 'c1'}},
                    {'action': {'type': 'play', 'id': 'c2'}},
                    {'action': {'type': 'ability', 'id': 'a0'}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                    {'action': {'type': 'end'}},
                ],
            }
        }
        enc = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
        prior = np.array([0.35, 0.25, 0.20, 0.15, 0.03, 0.02], dtype=np.float32)
        chosen = _select_root_candidates(pkt, enc, prior, SearchConfig(top_k=4, always_include_attack_and_end=True))
        self.assertIn(4, chosen, 'Legal attack candidate must not be dropped')
        self.assertIn(5, chosen, 'Legal end candidate must also be kept')

    def test_failed_simulation_branches_fallback_cleanly(self):
        # Codex Regression P1: if simulation errors occur across branches, fall back to raw policy with searched=False!
        class BrokenSearchEnv:
            def send_determinize_many(self, items): return 1
            def send_clone_and_step_many(self, items):
                self._clone_items = items
                return 2
            def send_release_slots(self, slot_ids): return 3
            def recv(self, rid):
                if rid == 1:
                    return []
                if rid == 2:
                    return [{'slotId': it['toSlotId'], 'error': {'message': 'simulated failure'}} for it in self._clone_items]
                return {'activeSlots': 0}

        pkt = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'turn': 2}, 'knownDeckTop': {'cards': []}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                ],
            },
        }
        enc = SimpleNamespace(mask=np.array([True, True], dtype=bool))
        prior = np.array([0.65, 0.35], dtype=np.float32)
        searcher = GumbelISSearcher(None, None, 'cpu', SearchConfig(worlds=2, top_k=2))
        res = searcher.search_one(SearchRequest(
            game_id='err0', packet=pkt, encoded=enc, prior_probs=prior,
            root_value=0.1, search_env=BrokenSearchEnv(), seed=123,
        ))
        self.assertFalse(res.searched, 'All-failed simulation MUST return searched=False')
        self.assertEqual(res.action_index, 0, 'Must fall back cleanly to raw neural top-1')
        self.assertEqual(res.failed_branches, 4)

    def test_live_search_one_and_slot_cleanup(self):
        self.assertTrue(CKPT.exists(), f'Missing local Stage 7 checkpoint {CKPT}')
        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=200, max_turns=40) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=200, max_turns=40) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            self.assertEqual(
                encoder.metadata['layoutFingerprint'],
                '9dffc9baeeba7cd0a69d4a9f66dcfc2c45fd93d875807419a7116bbe4ca3c1e3',
            )
            self.assertTrue(bool(guard_fingerprint()))
            # Also verify P0: load_reference_compat(..., resume=False) works cleanly when reference exists
            stage7.bind_plan(cfg, catalog)
            ref_path = ROOT / cfg['stage7']['reference']
            if ref_path.exists():
                ref_label, ref_model = load_reference_compat(cfg, encoder, 'cpu', resume=False)
                self.assertTrue(bool(ref_label) and ref_model is not None)

            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            pkt = env.reset(seed=202609, decks=['preset-joltik', 'preset-fire'], first=0)
            while pkt['observation']['state']['phase'] == 'setup':
                d = pkt['decision']
                if d['kind'] == 'action':
                    play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                    ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                    pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                    pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                else:
                    ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                    pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})

            seat = int(pkt['player'])
            senv.belief_create('t0', seat)
            senv.belief_observe('t0', pkt)

            enc = encoder.encode(pkt, ChoiceController(pkt, allow_concede=False))
            batch = collate([enc], 'cpu')
            with torch.no_grad():
                dist, val = model(batch)
                probs = dist.probs[0].cpu().numpy()
                root_v = float(val[0].item())

            searcher = GumbelISSearcher(
                encoder, model, 'cpu',
                SearchConfig(worlds=2, top_k=3, turn_horizon=2, max_sim_steps=20, skip_prior_threshold=0.999),
            )
            res = searcher.search_one(SearchRequest(
                game_id='g0', packet=pkt, encoded=enc, prior_probs=probs,
                root_value=root_v, search_env=senv, seed=999, tracker_id='t0',
            ))
            self.assertTrue(res.searched)
            self.assertEqual(res.failed_branches, 0)
            self.assertTrue(bool(enc.mask[res.action_index]))
            self.assertAlmostEqual(float(res.improved_probs.sum()), 1.0, places=5)
            self.assertTrue(all(-1.05 <= q <= 1.05 for q in res.candidate_q.values()))
            self.assertGreater(len(res.candidate_q), 1)
            rel = senv.release_slots([])
            self.assertEqual(rel['activeSlots'], 0)
            senv.belief_release(['t0'])

    def test_envs_1_vs_envs_2_exact_reproducibility(self):
        # Codex Regression P1 + Stage 9.1b: identical seeds MUST give 100% identical results
        # across envs=1 vs envs=2 with BOTH root AND choice search enabled!
        cfg = load_config(str(CFG_PATH))
        search_cfg = SearchConfig(
            worlds=2, top_k=2, turn_horizon=1, max_sim_steps=12,
            skip_prior_threshold=0.90,
            search_choices=True, choice_top_k=2, choice_skip_prior_threshold=0.95,
        )

        def run_with_envs(n_envs):
            env_cls = ParallelPokemonEnv if n_envs > 1 else PokemonEnv
            with env_cls(size=n_envs, max_steps=120, max_turns=25) as env:
                catalog = env.catalog()
                encoder = Encoder(catalog)
                stage7.bind_plan(cfg, catalog)
                curriculum = stage7.Curriculum(cfg, catalog)
                model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
                specs = build_match_schedule(
                    curriculum,
                    learner_decks=['preset-joltik', 's7-generator'],
                    opponent_decks=['preset-fire', 'preset-gholdengo'],
                    games_per_deck=2,
                    seed=919007,
                )
                raw = run_benchmark_arm(
                    env=env, encoder=encoder, learner_model=model, opp_model=model,
                    curriculum=curriculum, cfg=cfg, specs=specs, device='cpu',
                    use_search=False, search_cfg=search_cfg, use_cancel_guard=False,
                    custom_deck_file=cfg['stage7']['deck_file'], progress_every=0, label='raw',
                )
                searched = run_benchmark_arm(
                    env=env, encoder=encoder, learner_model=model, opp_model=model,
                    curriculum=curriculum, cfg=cfg, specs=specs, device='cpu',
                    use_search=True, search_cfg=search_cfg, use_cancel_guard=False,
                    custom_deck_file=cfg['stage7']['deck_file'], progress_every=0, label='search',
                )
                return raw, searched

        raw1, sea1 = run_with_envs(1)
        raw2, sea2 = run_with_envs(2)

        sig = lambda rep: [(e['index'], e['winner'], e['steps'], e['reason']) for e in rep['episodes']]
        self.assertEqual(sig(raw1), sig(raw2), 'Raw arm MUST be bit-for-bit identical between envs=1 and envs=2')
        self.assertEqual(sig(sea1), sig(sea2), 'Search arm MUST be bit-for-bit identical between envs=1 and envs=2')
        self.assertEqual(
            sea1['summary']['searchStats']['searchedDecisions'],
            sea2['summary']['searchStats']['searchedDecisions'],
        )
        self.assertEqual(
            sea1['summary']['searchStats']['choiceSearched'],
            sea2['summary']['searchStats']['choiceSearched'],
        )
        self.assertGreater(sea1['summary']['searchStats']['rootSearched'], 0)
        self.assertGreater(sea1['summary']['searchStats']['choiceSearched'], 0)
        self.assertEqual(sea1['summary']['searchStats']['failedBranches'], 0)

    def test_choice_phase_cancel_penalty_takes_effect(self):
        # Codex Regression: root action (e.g. attach energy) enters a `choice`, then policy selects `cancel`.
        # Changing `cancel_penalty` from 0.15 -> 0.80 MUST lower that candidate's Q score accordingly!
        class AlwaysCancelChoiceModel:
            def __call__(self, batch):
                bsz, n_cand = batch['mask'].shape
                probs = torch.zeros((bsz, n_cand), dtype=torch.float32)
                for i in range(bsz):
                    legal = torch.nonzero(batch['mask'][i], as_tuple=False).flatten()
                    # Cancel is always the last legal token in ChoiceController menus (`cancel`)
                    probs[i, int(legal[-1])] = 1.0
                return SimpleNamespace(probs=probs), torch.zeros((bsz,), dtype=torch.float32)

        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=120, max_turns=25) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=120, max_turns=25) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            # Find a Turn-1 state with a cancellable `play` energy (or supporter/item) + `end`
            found = False
            for seed in range(200, 230):
                pkt = env.reset(seed=seed, decks=['preset-fire', 'preset-joltik'], first=0)
                while pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                        ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                        pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                        pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                    else:
                        ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                        pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})
                cands = pkt['decision']['candidates']
                energy_idx = next((i for i, c in enumerate(cands) if c['action']['type'] == 'play' and c['features'].get('cardKey') in ('fire', 'dark', 'grass', 'lightning')), None)
                end_idx = next((i for i, c in enumerate(cands) if c['action']['type'] == 'end'), None)
                if energy_idx is None or end_idx is None:
                    continue

                enc = encoder.encode(pkt, ChoiceController(pkt, allow_concede=False))
                prior = np.full(len(enc.mask), 1e-4, dtype=np.float32)
                prior[energy_idx] = 0.55
                prior[end_idx] = 0.44
                prior[~enc.mask] = 0.0
                prior /= prior.sum()

                dummy_model = AlwaysCancelChoiceModel()
                q_low = GumbelISSearcher(
                    encoder, dummy_model, 'cpu',
                    SearchConfig(worlds=2, top_k=2, turn_horizon=1, max_sim_steps=10, skip_prior_threshold=0.99, cancel_penalty=0.15),
                ).search_one(SearchRequest(
                    game_id='c0', packet=pkt, encoded=enc, prior_probs=prior,
                    root_value=0.0, search_env=senv, seed=42,
                ))
                q_high = GumbelISSearcher(
                    encoder, dummy_model, 'cpu',
                    SearchConfig(worlds=2, top_k=2, turn_horizon=1, max_sim_steps=10, skip_prior_threshold=0.99, cancel_penalty=0.80),
                ).search_one(SearchRequest(
                    game_id='c0', packet=pkt, encoded=enc, prior_probs=prior,
                    root_value=0.0, search_env=senv, seed=42,
                ))
                self.assertAlmostEqual(q_low.candidate_q[energy_idx], -0.15, places=4)
                self.assertAlmostEqual(q_high.candidate_q[energy_idx], -0.80, places=4)
                found = True
                break
            self.assertTrue(found, 'Expected to find a Turn-1 state with an attachable basic energy')

    def test_stage9_1b_choice_dedup_view_skip_and_live_target_search(self):
        # 1) Deduplication of identical deck copies + skipping view/hidden menus
        nest_pkt = {
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '巢穴球：选择1只基础宝可梦直接放入备战区',
                    'min': 0,
                    'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'd0', 'key': 'miraidon'}},
                        {'id': 'o1', 'card': {'id': 'd1', 'key': 'miraidon'}},
                        {'id': 'o2', 'card': {'id': 'd2', 'key': 'ironHands'}},
                        {'id': 'o3', 'card': {'id': 'd3', 'key': 'pikachu'}},
                    ],
                },
            }
        }
        ctrl = ChoiceController(nest_pkt, allow_concede=False)
        enc = SimpleNamespace(mask=np.array([True, True, True, True, True], dtype=bool))
        prior = np.array([0.35, 0.30, 0.25, 0.08, 0.02], dtype=np.float32)
        cands = _select_choice_candidates(nest_pkt, ctrl, enc, prior, SearchConfig(choice_top_k=3, choice_skip_prior_threshold=0.85))
        # Two copies of miraidon collapse into 1 candidate (o0), plus ironHands (o2) and pikachu (o3)!
        cand_ids = [idx for idx, _ in cands]
        self.assertEqual(cand_ids, [0, 2, 3], 'Duplicate miraidon copies must collapse into a single search branch')

        # Top-N `view` peek must be skipped automatically
        view_pkt = {
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '宝可装置3.0：从牌库顶7张选最多1张支援者',
                    'view': [{'id': 'v0', 'key': 'boss'}],
                    'min': 0, 'max': 1,
                    'options': [{'id': 'o0', 'card': {'id': 'v0', 'key': 'boss'}}, {'id': 'o1', 'card': {'id': 'v1', 'key': 'iono'}}],
                },
            }
        }
        self.assertEqual(
            _select_choice_candidates(view_pkt, ChoiceController(view_pkt, allow_concede=False),
                                      SimpleNamespace(mask=np.array([True, True, True])),
                                      np.array([0.5, 0.4, 0.1], dtype=np.float32),
                                      SearchConfig()),
            [],
            'Random top-N view peeks must skip choice search',
        )

        # 2) Live choice search on real Nest Ball / Attach Energy in TrainingEnv
        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=160, max_turns=30) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=160, max_turns=30) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            searched_live_choice = False
            for seed in range(100, 140):
                pkt = env.reset(seed=seed, decks=['preset-joltik', 'preset-fire'], first=0)
                while pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                        ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                        pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                        pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                    else:
                        ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                        pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})
                nest_cand = next((c for c in pkt['decision']['candidates'] if c['action']['type'] == 'play' and c['features'].get('cardKey') == 'nest'), None)
                if nest_cand is None:
                    continue
                seat = int(pkt['player'])
                senv.belief_create('tc', seat)
                senv.belief_observe('tc', pkt)
                tx_root = {
                    'visibleState': pkt['observation']['state'],
                    'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                    'rootActionSig': canonical_action_signature(nest_cand['action']),
                    'prefixSelections': [],
                }
                choice_pkt = env.step({'decisionId': pkt['decision']['id'], 'actionId': nest_cand['id']})
                senv.belief_observe('tc', choice_pkt)
                c_ctrl = ChoiceController(choice_pkt, allow_concede=False)
                c_enc = encoder.encode(choice_pkt, c_ctrl)
                with torch.no_grad():
                    dist, val = model(collate([c_enc], 'cpu'))
                    c_probs = dist.probs[0].cpu().numpy()
                    c_val = float(val[0].item())
                res = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=2, choice_top_k=3, choice_skip_prior_threshold=0.999, turn_horizon=1, max_sim_steps=12),
                ).search_one(SearchRequest(
                    game_id='live_c', packet=choice_pkt, encoded=c_enc, prior_probs=c_probs,
                    root_value=c_val, search_env=senv, seed=555, tracker_id='tc',
                    controller=c_ctrl, tx_root=tx_root,
                ))
                self.assertEqual(res.decision_kind, 'choice')
                self.assertTrue(res.searched)
                self.assertEqual(res.failed_branches, 0)
                self.assertTrue(bool(c_enc.mask[res.action_index]))
                self.assertAlmostEqual(float(res.improved_probs.sum()), 1.0, places=5)
                self.assertEqual(senv.release_slots([])['activeSlots'], 0)
                senv.belief_release(['tc'])
                searched_live_choice = True
                break
            self.assertTrue(searched_live_choice, 'Expected to run live Nest Ball choice search')

    def test_choice_scope_board_filters_deck_and_keeps_board_targets(self):
        # Deck-search choice: options have `card`, NO `mon`
        deck_pkt = {
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '巢穴球：选择1只基础宝可梦',
                    'min': 0, 'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'c1', 'key': 'miraidon'}},
                        {'id': 'o1', 'card': {'id': 'c2', 'key': 'ironHands'}},
                    ],
                },
            }
        }
        # In-play board-target choice: every option has `mon` (Joltik attach / Embrace / Boss / Retreat / Adrena)
        board_pkt = {
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '电电充能：将基本草能量附着给哪只宝可梦？',
                    'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'c1', 'key': 'miraidon'}, 'mon': {'id': 'm1'}},
                        {'id': 'o1', 'card': {'id': 'c2', 'key': 'ironHands'}, 'mon': {'id': 'm2'}},
                        {'id': 'o2', 'card': {'id': 'c3', 'key': 'latias'}, 'mon': {'id': 'm3'}},
                    ],
                },
            }
        }
        deck_ctrl = ChoiceController(deck_pkt, allow_concede=False)
        deck_enc = SimpleNamespace(mask=np.array([True, True, True]))
        deck_prior = np.array([0.50, 0.40, 0.10], dtype=np.float32)

        board_ctrl = ChoiceController(board_pkt, allow_concede=False)
        board_enc = SimpleNamespace(mask=np.array([True, True, True, False]))
        board_prior = np.array([0.45, 0.40, 0.15, 0.0], dtype=np.float32)

        cfg_board = SearchConfig(choice_scope='board', choice_top_k=3, choice_skip_prior_threshold=0.85)
        cfg_all = SearchConfig(choice_scope='all', choice_top_k=3, choice_skip_prior_threshold=0.85)
        cfg_none = SearchConfig(choice_scope='none', choice_top_k=3, choice_skip_prior_threshold=0.85)
        self.assertTrue(cfg_board.search_choices)
        self.assertFalse(cfg_none.search_choices)
        self.assertEqual(SearchConfig(search_choices=False).choice_scope, 'none')
        with self.assertRaises(ValueError):
            SearchConfig(choice_scope='invalid')

        # `board` skips deck-search choices, keeps board-target choices AND public discard recovery choices
        self.assertEqual(_select_choice_candidates(deck_pkt, deck_ctrl, deck_enc, deck_prior, cfg_board), [])
        self.assertEqual(len(_select_choice_candidates(deck_pkt, deck_ctrl, deck_enc, deck_prior, cfg_all)), 3)
        board_cands = _select_choice_candidates(board_pkt, board_ctrl, board_enc, board_prior, cfg_board)
        self.assertEqual([idx for idx, _ in board_cands], [0, 1, 2])
        self.assertEqual(_select_choice_candidates(board_pkt, board_ctrl, board_enc, board_prior, cfg_none), [])

        recovery_pkt = {
            'decision': {
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '夜间担架：从弃牌区选择1张宝可梦或基本能量加入手牌',
                    'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'd1', 'key': 'psychic'}, 'ruleFacts': {'kind': 'recovery', 'options': [{'recoveryId': 'd1', 'energy': True, 'toHand': True}]}},
                        {'id': 'o1', 'card': {'id': 'd2', 'key': 'gardevoir'}, 'ruleFacts': {'kind': 'recovery', 'options': [{'recoveryId': 'd2', 'energy': False, 'toHand': True}]}},
                    ],
                },
            }
        }
        rec_ctrl = ChoiceController(recovery_pkt, allow_concede=False)
        rec_enc = SimpleNamespace(mask=np.array([True, True, False]))
        rec_prior = np.array([0.55, 0.45, 0.0], dtype=np.float32)
        rec_cands = _select_choice_candidates(recovery_pkt, rec_ctrl, rec_enc, rec_prior, cfg_board)
        self.assertEqual([idx for idx, _ in rec_cands], [0, 1], 'choice_scope=board must include public discard recovery choices')
        self.assertEqual(_select_choice_candidates(recovery_pkt, rec_ctrl, rec_enc, rec_prior, cfg_none), [])

        # Live Nest Ball check: `choice_scope='board'` must NOT search Nest Ball deck pick,
        # while a live in-play Energy attach target choice IS searched with 0 failed branches.
        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=160, max_turns=30) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=160, max_turns=30) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            checked_nest_skip = False
            checked_board_search = False
            for seed in range(100, 180):
                if checked_nest_skip and checked_board_search:
                    break
                pkt = env.reset(seed=seed, decks=['preset-joltik', 'preset-fire'], first=0)
                while pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                        ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                        pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                        pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                    else:
                        ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                        pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})
                seat = int(pkt['player'])
                # Put a bench Pokemon down if possible so Energy attach has >=2 board targets
                if not checked_board_search:
                    basic_play = next((
                        c for c in pkt['decision']['candidates']
                        if c['action']['type'] == 'play'
                        and (catalog['cards'].get(c['features'].get('cardKey') or '') or {}).get('kind') == 'pokemon'
                    ), None)
                    if basic_play is not None:
                        pkt = env.step({'decisionId': pkt['decision']['id'], 'actionId': basic_play['id']})
                if pkt['decision'] and pkt['decision']['kind'] == 'action' and int(pkt['player']) == seat:
                    if not checked_nest_skip:
                        nest_cand = next((c for c in pkt['decision']['candidates'] if c['action']['type'] == 'play' and c['features'].get('cardKey') == 'nest'), None)
                        if nest_cand is not None:
                            senv.belief_create('tb_n', seat)
                            senv.belief_observe('tb_n', pkt)
                            tx_root = {
                                'visibleState': pkt['observation']['state'],
                                'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                                'rootActionSig': canonical_action_signature(nest_cand['action']),
                                'prefixSelections': [],
                            }
                            cpkt = env.step({'decisionId': pkt['decision']['id'], 'actionId': nest_cand['id']})
                            senv.belief_observe('tb_n', cpkt)
                            c_ctrl = ChoiceController(cpkt, allow_concede=False)
                            c_enc = encoder.encode(cpkt, c_ctrl)
                            with torch.no_grad():
                                dist, val = model(collate([c_enc], 'cpu'))
                                c_probs = dist.probs[0].cpu().numpy()
                                c_val = float(val[0].item())
                            res = GumbelISSearcher(
                                encoder, model, 'cpu',
                                SearchConfig(worlds=2, choice_scope='board', choice_top_k=3, choice_skip_prior_threshold=0.999, turn_horizon=1, max_sim_steps=12),
                            ).search_one(SearchRequest(
                                game_id='live_nest_skip', packet=cpkt, encoded=c_enc, prior_probs=c_probs,
                                root_value=c_val, search_env=senv, seed=555, tracker_id='tb_n',
                                controller=c_ctrl, tx_root=tx_root,
                            ))
                            self.assertFalse(res.searched, 'choice_scope=board must skip Nest Ball deck search')
                            senv.belief_release(['tb_n'])
                            checked_nest_skip = True
                            continue
                    if not checked_board_search:
                        en_cand = next((
                            c for c in pkt['decision']['candidates']
                            if c['action']['type'] == 'play'
                            and (catalog['cards'].get(c['features'].get('cardKey') or '') or {}).get('kind') == 'energy'
                        ), None)
                        if en_cand is not None and len(pkt['observation']['state']['players'][seat]['bench']) >= 1:
                            senv.belief_create('tb_e', seat)
                            senv.belief_observe('tb_e', pkt)
                            tx_root = {
                                'visibleState': pkt['observation']['state'],
                                'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                                'rootActionSig': canonical_action_signature(en_cand['action']),
                                'prefixSelections': [],
                            }
                            cpkt = env.step({'decisionId': pkt['decision']['id'], 'actionId': en_cand['id']})
                            if cpkt['decision'] and cpkt['decision']['kind'] == 'choice':
                                senv.belief_observe('tb_e', cpkt)
                                c_ctrl = ChoiceController(cpkt, allow_concede=False)
                                c_enc = encoder.encode(cpkt, c_ctrl)
                                with torch.no_grad():
                                    dist, val = model(collate([c_enc], 'cpu'))
                                    c_probs = dist.probs[0].cpu().numpy()
                                    c_val = float(val[0].item())
                                res = GumbelISSearcher(
                                    encoder, model, 'cpu',
                                    SearchConfig(worlds=2, choice_scope='board', choice_top_k=3, choice_skip_prior_threshold=0.999, turn_horizon=1, max_sim_steps=12),
                                ).search_one(SearchRequest(
                                    game_id='live_board_en', packet=cpkt, encoded=c_enc, prior_probs=c_probs,
                                    root_value=c_val, search_env=senv, seed=556, tracker_id='tb_e',
                                    controller=c_ctrl, tx_root=tx_root,
                                ))
                                self.assertEqual(res.decision_kind, 'choice')
                                self.assertTrue(res.searched, 'choice_scope=board must search in-play energy attach targets')
                                self.assertEqual(res.failed_branches, 0)
                                self.assertEqual(senv.release_slots([])['activeSlots'], 0)
                                checked_board_search = True
                            senv.belief_release(['tb_e'])
            self.assertTrue(checked_nest_skip, 'Expected live Nest Ball skip check')
            self.assertTrue(checked_board_search, 'Expected live in-play energy attach search check')

    def test_stage93_ko_promotion_detector_and_ply2_selector(self):
        cfg_board = SearchConfig(choice_scope='board', search_opponent_turn_promotions=True)
        cfg_off = SearchConfig(choice_scope='board', search_opponent_turn_promotions=False)

        base_state = {
            'phase': 'play',
            'turn': 6,
            'current': 1,
            'logs': ['玩家2回合开始，抽1张牌。', '玩家2的火焰鸟使用「火焰」造成120伤害。', '玩家1的宝可梦昏厥。'],
            'players': [
                {'active': None, 'bench': [{'id': 'b1'}, {'id': 'b2'}], 'koTurn': 6, 'damageKoTurn': 6},
                {'active': {'id': 'o1'}, 'bench': []},
            ],
        }
        promo_pkt = {
            'player': 0,
            'observation': {'state': base_state},
            'decision': {
                'kind': 'choice',
                'choice': {
                    'title': '玩家1：请选择新的战斗宝可梦',
                    'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'b1'}},
                        {'id': 'o1', 'mon': {'id': 'b2'}},
                    ],
                },
            },
        }
        self.assertTrue(_is_ko_promotion_choice(promo_pkt, cfg_board))
        self.assertFalse(_is_ko_promotion_choice(promo_pkt, cfg_off))
        self.assertEqual(_infer_promotion_advance_mode(promo_pkt), 'endTurn')

        # Checkup KO (koTurn != turn) -> afterCheckup
        checkup_pkt = {
            **promo_pkt,
            'observation': {'state': {
                **base_state,
                'players': [
                    {'active': None, 'bench': [{'id': 'b1'}, {'id': 'b2'}], 'koTurn': 4, 'damageKoTurn': 4},
                    {'active': {'id': 'o1'}, 'bench': []},
                ],
            }},
        }
        self.assertEqual(_infer_promotion_advance_mode(checkup_pkt), 'afterCheckup')

        # Opponent mid-turn ability KO (no attack log, damageKoTurn != turn, koTurn == turn) -> none
        ability_pkt = {
            **promo_pkt,
            'observation': {'state': {
                **base_state,
                'logs': ['玩家2回合开始，抽1张牌。', '玩家2的夜黑魔人发动诅咒炸弹。', '玩家1的宝可梦昏厥。'],
                'players': [
                    {'active': None, 'bench': [{'id': 'b1'}, {'id': 'b2'}], 'koTurn': 6, 'damageKoTurn': 2},
                    {'active': {'id': 'o1'}, 'bench': []},
                ],
            }},
        }
        self.assertEqual(_infer_promotion_advance_mode(ability_pkt), 'none')

        # Double KO (opp active also null) -> must reject
        dbl_pkt = {
            **promo_pkt,
            'observation': {'state': {
                **base_state,
                'players': [
                    {'active': None, 'bench': [{'id': 'b1'}, {'id': 'b2'}], 'koTurn': 6, 'damageKoTurn': 6},
                    {'active': None, 'bench': [{'id': 'o2'}]},
                ],
            }},
        }
        self.assertFalse(_is_ko_promotion_choice(dbl_pkt, cfg_board))

        # Ply-2 candidate selector: keeps best attack even outside ply2_top_k=2, skips above threshold
        act_pkt = {
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}},
                    {'action': {'type': 'play', 'id': 'c1'}},
                    {'action': {'type': 'play', 'id': 'c2'}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                ],
            }
        }
        enc = SimpleNamespace(mask=np.array([True, True, True, True], dtype=bool))
        p_uncertain = np.array([0.45, 0.35, 0.12, 0.08], dtype=np.float32)
        p_confident = np.array([0.90, 0.05, 0.03, 0.02], dtype=np.float32)
        cfg_p2 = SearchConfig(search_depth=2, ply2_top_k=2, ply2_skip_prior_threshold=0.85, ply2_include_attack=True)
        self.assertEqual(_select_ply2_candidates(act_pkt, enc, p_uncertain, cfg_p2), [0, 1, 3])
        self.assertEqual(_select_ply2_candidates(act_pkt, enc, p_confident, cfg_p2), [0])

    def test_stage93_live_2ply_tree_and_ko_promotion_e2e(self):
        cfg = load_config(str(CFG_PATH))
        with PokemonEnv(size=1, max_steps=200, max_turns=40) as env, \
             SearchEnv(custom_deck_file=cfg['stage7']['deck_file'], max_steps=200, max_turns=40) as senv:
            catalog = env.catalog()
            encoder = Encoder(catalog)
            model, _ = load_checkpoint_network(str(CKPT), encoder, 'cpu')
            searcher_2ply = GumbelISSearcher(
                encoder, model, 'cpu',
                SearchConfig(
                    worlds=2, top_k=3, turn_horizon=2, max_sim_steps=28,
                    skip_prior_threshold=0.99, choice_scope='board',
                    choice_top_k=3, choice_skip_prior_threshold=0.99,
                    search_depth=2, ply2_top_k=2, ply2_skip_prior_threshold=0.99,
                    ply2_include_attack=True, ply2_on_choices=True,
                    search_opponent_turn_promotions=True,
                ),
            )
            # 1) Live 2-ply combo tree search (incl. turn_horizon=2 cross-turn attack settlement) + slot cleanup + determinism
            found_2ply = False
            found_2ply_turn2 = False
            for seed in range(200, 235):
                pkt = env.reset(seed=seed, decks=['preset-joltik', 'preset-fire'], first=0)
                while pkt['observation']['state']['phase'] == 'setup':
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        play = next((c for c in d['candidates'] if c['action']['type'] == 'play'), None)
                        ready = next((c for c in d['candidates'] if c['action']['type'] == 'ready'), None)
                        pick = play if (not pkt['observation']['state']['players'][pkt['player']]['active'] and play) else (ready or play or d['candidates'][0])
                        pkt = env.step({'decisionId': d['id'], 'actionId': pick['id']})
                    else:
                        ids = [o['id'] for o in d['choice']['options'][:d['choice']['min']]]
                        pkt = env.step({'decisionId': d['id'], 'operation': 'select', 'ids': ids})
                # Advance to turn 2 (going second can attack!) on second pass to test ply-2 attack settlement!
                if found_2ply and not found_2ply_turn2:
                    end_c = next((c for c in pkt['decision']['candidates'] if c['action']['type'] == 'end'), None)
                    if end_c is not None:
                        pkt = env.step({'decisionId': pkt['decision']['id'], 'actionId': end_c['id']})
                seat = int(pkt['player'])
                senv.belief_create('t93', seat)
                senv.belief_observe('t93', pkt)
                enc = encoder.encode(pkt, ChoiceController(pkt, allow_concede=False))
                with torch.no_grad():
                    dist, val = model(collate([enc], 'cpu'))
                    probs = dist.probs[0].cpu().numpy()
                    v = float(val[0].item())
                req = SearchRequest(
                    game_id='live_2ply', packet=pkt, encoded=enc, prior_probs=probs,
                    root_value=v, search_env=senv, seed=888, tracker_id='t93',
                )
                res1 = searcher_2ply.search_one(req)
                res2 = searcher_2ply.search_one(req)
                senv.belief_release(['t93'])
                self.assertEqual(senv.release_slots([])['activeSlots'], 0, '2-ply search must leak zero slots')
                if res1.searched and res1.ply2_splits > 0:
                    self.assertEqual(res1.failed_branches, 0)
                    self.assertGreaterEqual(res1.world_agreement, 0.0)
                    self.assertLessEqual(res1.world_agreement, 1.0)
                    self.assertTrue(np.isfinite(res1.q_margin))
                    self.assertEqual(res1.action_index, res2.action_index, '2-ply search must be deterministic for same seed')
                    self.assertAlmostEqual(res1.search_value, res2.search_value, places=5)
                    if not found_2ply:
                        found_2ply = True
                    else:
                        found_2ply_turn2 = True
                        break
            self.assertTrue(found_2ply and found_2ply_turn2, 'Expected live 2-ply split on both turn 1 and turn 2 (attack-eligible)')

            # 2) Live opponent-turn KO promotion search (runs a real game until a KO promotion with >=2 bench!)
            found_promo = False
            from training.rl.session import PolicySession
            sess_cfg = {**cfg, 'allow_concede': False}
            for seed in range(300, 325):
                if found_promo:
                    break
                pkt = env.reset(seed=seed, decks=['preset-fire', 'preset-joltik'], first=0)
                sessions = [PolicySession(encoder, sess_cfg), PolicySession(encoder, sess_cfg)]
                for _ in range(180):
                    if pkt.get('decision') is None:
                        break
                    seat = int(pkt['player'])
                    if (pkt['decision']['kind'] == 'choice'
                            and pkt['observation']['state']['current'] != seat
                            and _is_ko_promotion_choice(pkt, searcher_2ply.config)):
                        senv.belief_create('t93p', seat)
                        senv.belief_observe('t93p', pkt)
                        ctrl = ChoiceController(pkt, allow_concede=False)
                        enc = encoder.encode(pkt, ctrl, sessions[seat].history)
                        with torch.no_grad():
                            dist, val = model(collate([enc], 'cpu'))
                            probs = dist.probs[0].cpu().numpy()
                            v = float(val[0].item())
                        res_p = searcher_2ply.search_one(SearchRequest(
                            game_id='live_promo', packet=pkt, encoded=enc, prior_probs=probs,
                            root_value=v, search_env=senv, seed=999, tracker_id='t93p',
                            session_history=sessions[seat].history, controller=ctrl, tx_root=None,
                        ))
                        senv.belief_release(['t93p'])
                        self.assertEqual(senv.release_slots([])['activeSlots'], 0, 'KO promotion search must leak zero slots')
                        self.assertTrue(res_p.ko_promotion)
                        self.assertTrue(res_p.searched, 'Opponent-turn KO promotion with >=2 bench must be searched')
                        self.assertEqual(res_p.failed_branches, 0)
                        self.assertGreaterEqual(len(res_p.candidate_q), 2)
                        found_promo = True
                        break
                    sess = sessions[seat]
                    forced = sess.forced_request(pkt)
                    if forced is not None:
                        pkt = env.step(forced)
                        for s in sessions:
                            s.result(pkt)
                        continue
                    enc, fb = sess.prepare(pkt)
                    if fb['stop']:
                        break
                    with torch.no_grad():
                        dist, val = model(collate([enc], 'cpu'))
                        act_i = int(np.argmax(np.where(enc.mask, dist.probs[0].cpu().numpy(), -1.0)))
                        v = float(val[0].item())
                    ctrl, tok, sel, tr = sess.begin_step(pkt, act_i, {}, v, capture_trace=False)
                    if sel is None:
                        pkt, _ = sess.finish_step(pkt, ctrl, tok, None, pkt, tr)
                    else:
                        after = env.step(sel)
                        pkt, _ = sess.finish_step(pkt, ctrl, tok, sel, after, tr)
                        sessions[1 - seat].result(pkt)
            self.assertTrue(found_promo, 'Expected to encounter and search a live opponent-turn KO promotion')

    def test_stage93b_tool_attack_plan_persistence_and_hand_discard(self):
        # 1) Tool attack (index=99) and persisted plan bypass skip_prior=0.85 and enter candidates
        pkt = {
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'end'}},
                    {'action': {'type': 'play', 'id': 'c1'}},
                    {'action': {'type': 'play', 'id': 'c2'}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}},
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 99}},
                ],
            }
        }
        enc = SimpleNamespace(mask=np.array([True] * 5, dtype=bool))
        prior = np.array([0.88, 0.04, 0.03, 0.03, 0.02], dtype=np.float32)
        cfg = SearchConfig(top_k=3, skip_prior_threshold=0.85, always_include_attack_and_end=True)
        chosen = _select_root_candidates(pkt, enc, prior, cfg)
        self.assertIn(4, chosen, 'Legal tool attack (index=99) must bypass skip_prior and be included')
        self.assertIn(3, chosen, 'Best normal attack must also be kept')

        # Persisted plan bypasses skip_prior even without tool attack
        pkt_no_tm = {
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'end'}},
                    {'action': {'type': 'play', 'id': 'c1'}},
                    {'action': {'type': 'play', 'id': 'c2'}},
                    {'action': {'type': 'play', 'id': 'c3'}},
                ],
            }
        }
        enc4 = SimpleNamespace(mask=np.array([True] * 4, dtype=bool))
        prior4 = np.array([0.90, 0.04, 0.03, 0.03], dtype=np.float32)
        self.assertEqual(_select_root_candidates(pkt_no_tm, enc4, prior4, cfg), [0])
        plan_sig = canonical_action_signature({'type': 'play', 'id': 'c3'})
        chosen_plan = _select_root_candidates(pkt_no_tm, enc4, prior4, cfg, planned_action_sig=plan_sig)
        self.assertIn(3, chosen_plan, 'Persisted plan signature must bypass skip_prior and enter root candidates')

        # Ply-2 selector keeps BOTH normal attack AND index=99 tool attack
        cfg_d = SearchConfig(search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70, ply2_include_attack=True)
        p2_cands = _select_ply2_candidates(pkt, enc, prior, cfg_d)
        self.assertIn(3, p2_cands)
        self.assertIn(4, p2_cands)

        # 2) choice_scope='board_hand': searches 2-card own-hand discard via 2-pick lookahead & keeps deck search skipped
        ultra_discard_pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play',
                    'players': [
                        {'hand': [
                            {'id': 'h0', 'key': 'gardevoir'},
                            {'id': 'h1', 'key': 'jellicent'},
                            {'id': 'h2', 'key': 'psychic'},
                            {'id': 'h3', 'key': 'lillie'},
                        ]},
                        {'hand': []},
                    ],
                }
            },
            'decision': {
                'id': '1:5',
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '高级球：弃掉2张手牌',
                    'min': 2,
                    'max': 2,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'h0', 'key': 'gardevoir'}},
                        {'id': 'o1', 'card': {'id': 'h1', 'key': 'jellicent'}},
                        {'id': 'o2', 'card': {'id': 'h2', 'key': 'psychic'}},
                        {'id': 'o3', 'card': {'id': 'h3', 'key': 'lillie'}},
                    ],
                },
            },
        }
        ctrl_u = ChoiceController(ultra_discard_pkt, allow_concede=False)
        enc_u = SimpleNamespace(mask=np.array([True, True, True, True, False]))
        prior_u = np.array([0.45, 0.30, 0.15, 0.10, 0.0], dtype=np.float32)
        cfg_bh = SearchConfig(choice_scope='board_hand', choice_top_k=3, choice_skip_prior_threshold=0.85)
        cfg_b = SearchConfig(choice_scope='board', choice_top_k=3, choice_skip_prior_threshold=0.85)
        self.assertEqual(_select_choice_candidates(ultra_discard_pkt, ctrl_u, enc_u, prior_u, cfg_b), [])
        bh_cands = _select_choice_candidates(ultra_discard_pkt, ctrl_u, enc_u, prior_u, cfg_bh)
        self.assertEqual([idx for idx, _ in bh_cands], [0, 1, 2])
        # Non-top1 candidates (1 and 2) must NOT pair with top1 ('gardevoir'), so search can evaluate keeping gardevoir!
        for idx, sem in bh_cands[1:]:
            keys = [s['cardKey'] for s in sem['optionSigs']]
            self.assertEqual(len(keys), 2)
            self.assertNotIn('gardevoir', keys, f'Candidate {idx} should test keeping top-1 card in hand')

        # Deck search (card IDs not in own.hand) MUST still be skipped by choice_scope='board_hand'
        deck_pkt = {
            **ultra_discard_pkt,
            'decision': {
                'id': '1:6',
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '巢穴球：选择1只基础宝可梦',
                    'min': 0,
                    'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'd0', 'key': 'ralts'}},
                        {'id': 'o1', 'card': {'id': 'd1', 'key': 'munkidori'}},
                    ],
                },
            },
        }
        ctrl_d = ChoiceController(deck_pkt, allow_concede=False)
        enc_d = SimpleNamespace(mask=np.array([True, True, True]))
        prior_d = np.array([0.50, 0.45, 0.05], dtype=np.float32)
        self.assertEqual(_select_choice_candidates(deck_pkt, ctrl_d, enc_d, prior_d, cfg_bh), [])

    def test_stage93b_human_blunder_auditor_and_mirror_schedule(self):
        catalog = {'cards': {'gardevoir': {'ex': True}, 'munkidori': {'ex': False}}}
        aud = HumanBlunderAuditor(0, catalog)

        # Turn 2: legal direct KO available via real engine ruleFacts.options[0].before.attacks[*].knockOutPossible,
        # learner ends turn + discards wasted TM Evolution
        p_t2 = {
            'player': 0,
            'observation': {'state': {
                'phase': 'play', 'turn': 2, 'current': 0,
                'players': [
                    {'hand': [{'id': 'h1', 'key': 'ultra'}], 'active': {'id': 'a0', 'stack': [{'key': 'munkidori'}]}, 'bench': [], 'prizes': [1, 2]},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1, 2]},
                ],
                'logs': [],
            }},
            'decision': {
                'id': '1:1', 'kind': 'action',
                'candidates': [
                    {
                        'id': 'a0',
                        'action': {'type': 'attack', 'id': 'a0', 'index': 0},
                        'features': {
                            'ruleFacts': {
                                'conditional': False,
                                'options': [{
                                    'before': {
                                        'attacks': [{'index': 0, 'usable': True, 'knockOutPossible': True}],
                                    }
                                }],
                            }
                        },
                    },
                    {'id': 'a1', 'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        aud.observe_before_decision(p_t2, {'decisionId': '1:1', 'actionId': 'a1'})
        aud.observe_after_packet({
            'player': 1,
            'observation': {'state': {
                'phase': 'play', 'turn': 3, 'current': 1,
                'players': p_t2['observation']['state']['players'],
                'logs': ['回合结束，弃掉招式学习器 进化。', '对手回合开始，抽1张牌。'],
            }},
            'info': {},
        })

        # Turn 3 (opp turn): KO promotion exposes ex over non-ex, and ex gets KO'd on Turn 5 (koTurn=5 BEFORE prize pick!)
        p_promo = {
            'player': 0,
            'observation': {'state': {
                'phase': 'play', 'turn': 3, 'current': 1,
                'players': [
                    {'hand': [{'id': 'h1', 'key': 'ultra'}], 'active': None, 'bench': [
                        {'id': 'b_ex', 'stack': [{'key': 'gardevoir'}]},
                        {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]},
                    ], 'prizes': [1, 2], 'koTurn': 3, 'damageKoTurn': 3},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1, 2]},
                ],
                'logs': [],
            }},
            'decision': {
                'id': '1:2', 'kind': 'choice',
                'choice': {
                    'title': '玩家1：请选择新的战斗宝可梦', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'b_ex', 'stack': [{'key': 'gardevoir'}]}},
                        {'id': 'o1', 'mon': {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}},
                    ],
                },
            },
        }
        aud.observe_before_decision(p_promo, {'decisionId': '1:2', 'operation': 'select', 'ids': ['o0']})
        aud.observe_after_packet({
            'player': 1,
            'observation': {'state': {
                'phase': 'play', 'turn': 5, 'current': 1,
                'players': [
                    {'hand': [{'id': 'h1', 'key': 'ultra'}], 'active': None, 'bench': [{'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}], 'prizes': [1, 2], 'koTurn': 5, 'damageKoTurn': 5},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1, 2]},
                ],
                'logs': [],
            }},
            'info': {},
        })

        # Turn 4:
        # (a) Randomly drawn 'lillie' appears in hand without tutor choice -> discarding it MUST NOT count as contradictory!
        # (b) Explicitly tutored 'gardevoir' via non-discard choice -> discarding it same turn MUST count as contradictory!
        p_t4_tutor = {
            'player': 0,
            'observation': {'state': {
                'phase': 'play', 'turn': 4, 'current': 0,
                'players': [
                    {'hand': [{'id': 'h1', 'key': 'ultra'}, {'id': 'h_draw', 'key': 'lillie'}], 'active': {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}, 'bench': [], 'prizes': [1, 2]},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1]},
                ],
                'logs': [],
            }},
            'decision': {
                'id': '1:3', 'kind': 'choice',
                'choice': {
                    'title': '夜间担架：从弃牌区选择1张宝可梦加入手牌', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o_rec', 'card': {'id': 'd_g', 'key': 'gardevoir'}},
                    ],
                },
            },
        }
        aud.observe_before_decision(p_t4_tutor, {'decisionId': '1:3', 'operation': 'select', 'ids': ['o_rec']})

        p_t4_discard = {
            'player': 0,
            'observation': {'state': {
                'phase': 'play', 'turn': 4, 'current': 0,
                'players': [
                    {'hand': [{'id': 'h1', 'key': 'ultra'}, {'id': 'h_draw', 'key': 'lillie'}, {'id': 'd_g', 'key': 'gardevoir'}], 'active': {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}, 'bench': [], 'prizes': [1, 2]},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1]},
                ],
                'logs': [],
            }},
            'decision': {
                'id': '1:4', 'kind': 'choice',
                'choice': {
                    'title': '高级球：弃掉2张手牌', 'min': 2, 'max': 2,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'h_draw', 'key': 'lillie'}},
                        {'id': 'o1', 'card': {'id': 'd_g', 'key': 'gardevoir'}},
                    ],
                },
            },
        }
        aud.observe_before_decision(p_t4_discard, {'decisionId': '1:4', 'operation': 'select', 'ids': ['o0', 'o1']})

        s = aud.summary()
        self.assertEqual(s['wastedTempTools'], 1)
        self.assertEqual(s['missedDirectKOs'], 1)
        self.assertEqual(s['exposedExPromotions'], 1)
        self.assertEqual(s['contradictoryDiscards'], 1, 'Only explicitly tutored/recovered card discard counts, NOT random draw')
        self.assertEqual(s['totalBlunders'], 4)
        agg = aggregate_human_audits([{'humanAudit': s}])
        self.assertEqual(agg['blundersPer100Games'], 400.0)

        # Anti-resignation terminal tie-breaker & multi-world consistency regression tests:
        # 1) Primary terminal value MUST stay strictly exact (+1.0 win / -1.0 loss); progress goes ONLY to terminal_tiebreak!
        def _eval_terminal(own_prizes_left, opp_damage, reward_val, tb):
            pkt = {
                'terminated': True,
                'truncated': False,
                'decision': None,
                'rewards': [reward_val, -reward_val],
                'observation': {'state': {
                    'turn': 10, 'current': 1,
                    'players': [
                        {'prizes': [1] * own_prizes_left, 'active': None, 'bench': []},
                        {'prizes': [1, 2] if reward_val > 0 else [], 'active': {'damage': opp_damage, 'maxHp': 200}, 'bench': []},
                    ],
                }},
            }
            bm = {'packet': pkt, 'root_seat': 0, 'root_turn': 9, 'steps': 4, 'done': False, 'value': None, 'terminal_tiebreak': 0.0}
            fake_searcher = SimpleNamespace(config=SearchConfig(terminal_progress_tiebreak=tb))
            GumbelISSearcher._check_branch_terminal_or_horizon(fake_searcher, bm)
            self.assertTrue(bm['done'])
            return bm['value'], bm['terminal_tiebreak']

        v_giveup, tb_giveup = _eval_terminal(6, 0, -1.0, 0.12)
        v_fight, tb_fight = _eval_terminal(1, 160, -1.0, 0.12)
        v_win, tb_win = _eval_terminal(0, 200, +1.0, 0.12)
        self.assertEqual(v_giveup, -1.0)
        self.assertEqual(v_fight, -1.0, 'Guaranteed loss must keep exact primary value -1.0')
        self.assertEqual(v_win, 1.0, 'Guaranteed win must keep exact primary value +1.0')
        self.assertGreater(tb_fight, tb_giveup + 0.5)
        self.assertGreater(tb_win, 0.0)

        # 2) Exact win-priority & avoid-guaranteed-loss regression (BOTH equal AND unequal priors!):
        mask2 = np.array([True, True], dtype=bool)
        for p_win, p_other in ((0.50, 0.50), (0.40, 0.60), (0.10, 0.90)):
            bc_win, imp_win, ev_win, _, _ = _select_root_decision_from_q(
                np.array([p_win, p_other], dtype=np.float32), mask2,
                {0: 1.0, 1: 0.99}, {0: 0.0, 1: 0.0},
                top1_idx=1, node_values={(0, 0, 0): 1.0, (0, 0, 1): 0.99},
                req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12,
            )
            self.assertEqual(bc_win, 0, f'Guaranteed win (+1.0, prior={p_win}) must ALWAYS beat +0.99 (prior={p_other})')
            self.assertAlmostEqual(float(imp_win[0]), 1.0, places=5)
            self.assertEqual(ev_win, 1.0)

        for p_loss, p_surv in ((0.50, 0.50), (0.60, 0.40), (0.90, 0.10)):
            bc_surv, imp_surv, ev_surv, _, _ = _select_root_decision_from_q(
                np.array([p_loss, p_surv], dtype=np.float32), mask2,
                {0: -1.0, 1: -0.95}, {0: 0.85, 1: 0.0},
                top1_idx=0, node_values={(0, 0, 0): -1.0, (0, 0, 1): -0.95},
                req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12,
            )
            self.assertEqual(bc_surv, 1, f'Survival (-0.95, prior={p_surv}) must ALWAYS beat guaranteed loss (-1.0, prior={p_loss})')
            self.assertAlmostEqual(float(imp_surv[0]), 0.0, places=5)
            self.assertAlmostEqual(float(imp_surv[1]), 1.0, places=5)
            self.assertAlmostEqual(ev_surv, -0.95, places=5)

        # 2c) When EVERY candidate is a guaranteed loss (-1.0), secondary progress tiebreak breaks deadlock cleanly!
        bc_fight, _, ev_all_loss, _, _ = _select_root_decision_from_q(
            np.array([0.75, 0.25], dtype=np.float32), mask2,
            {0: -1.0, 1: -1.0}, {0: 0.0, 1: 0.72},
            top1_idx=0, node_values={(0, 0, 0): -1.0, (0, 0, 1): -1.0},
            req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12,
        )
        self.assertEqual(bc_fight, 1, 'Among all-forced-loss candidates, higher prize/damage progress must win tiebreak')
        self.assertEqual(ev_all_loss, -1.0, 'All-forced-loss expected_v must remain exact -1.0')

        # 3) Conservative multi-world agreement & shared-world q_margin regression:
        # 3a) worlds=3, only 1 shared world succeeded -> agreement must be 1/3 (NOT 100%)!
        #     Also world 1 only has cand 1 (-0.8), so shared-world q_margin must be (0.6 - 0.1) = +0.5!
        bc_w, _, _, wa_1of3, qm_shared = _select_root_decision_from_q(
            np.array([0.5, 0.5], dtype=np.float32), mask2,
            {0: 0.1, 1: 0.4}, {0: 0.0, 1: 0.0},
            top1_idx=0,
            node_values={(0, 0, 0): 0.1, (0, 0, 1): 0.6, (0, 1, 1): -0.8},
            req_idx=0, worlds=3, q_scale=3.0, terminal_progress_tiebreak=0.12,
        )
        self.assertEqual(bc_w, 1)
        self.assertAlmostEqual(wa_1of3, 1.0 / 3.0, places=5, msg='Denominator must be configured worlds=3, not shared_w=1')
        self.assertAlmostEqual(qm_shared, 0.5, places=5, msg='q_margin must be computed strictly on shared valid worlds')
        # 3b) Missing top1_idx simulation -> world_agreement must be 0.0 (NOT 1.0)!
        bc_miss, _, _, wa_miss, qm_miss = _select_root_decision_from_q(
            np.array([0.5, 0.3, 0.2], dtype=np.float32), np.array([True, True, True], dtype=bool),
            {1: 0.2, 2: 0.5}, {1: 0.0, 2: 0.0},
            top1_idx=0,
            node_values={(0, 0, 1): 0.2, (0, 0, 2): 0.5},
            req_idx=0, worlds=3, q_scale=3.0, terminal_progress_tiebreak=0.12,
        )
        self.assertEqual(bc_miss, 2)
        self.assertEqual(wa_miss, 0.0, 'Missing top1_idx simulation must yield world_agreement=0.0')
        self.assertEqual(qm_miss, 0.0)

        # Mirror schedule check
        cur = SimpleNamespace(presets=['preset-fire', 'preset-gardevoir'], custom={'s7-embrace': {}})
        specs = build_match_schedule(cur, learner_decks=['preset-fire', 's7-embrace'], games_per_deck=4, seed=7, mirror=True)
        self.assertEqual(len(specs), 8)
        for sp in specs:
            self.assertEqual(sp['learnerDeck'], sp['opponentDeck'])

    def test_stage93b_live_3ply_mirror_board_hand_e2e(self):
        cfg = load_config(str(CFG_PATH))
        with ParallelPokemonEnv(size=2, max_steps=cfg['max_steps'], max_turns=cfg['max_turns']) as env:
            cat = env.catalog()
            enc = Encoder(cat)
            stage7.bind_plan(cfg, cat)
            cur = stage7.Curriculum(cfg, cat)
            model, _ = load_checkpoint_network(str(CKPT), enc, 'cpu')
            specs = build_match_schedule(cur, learner_decks=['preset-fire', 'preset-gardevoir'], games_per_deck=1, seed=920777, mirror=True)
            rep = run_benchmark_arm(
                env=env, encoder=enc, learner_model=model, opp_model=model,
                curriculum=cur, cfg=cfg, specs=specs, device='cpu',
                use_search=True,
                search_cfg=SearchConfig(
                    worlds=2, top_k=3, turn_horizon=2, max_sim_steps=36,
                    skip_prior_threshold=0.85, choice_scope='board_hand',
                    choice_top_k=3, choice_skip_prior_threshold=0.85,
                    search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70,
                    ply3_skip_prior_threshold=0.65, deep_q_scale=1.0,
                    max_deep_splits_per_world=6, q_scale=3.0,
                ),
                use_cancel_guard=False, custom_deck_file=cfg['stage7']['deck_file'],
                progress_every=0, label='s93b_e2e',
            )
            self.assertEqual(rep['summary']['games'], 2)
            self.assertIn('humanAudit', rep['summary'])
            self.assertGreater(rep['summary']['searchStats']['ply2Splits'], 0)
            self.assertEqual(rep['episodes'][0]['learnerDeck'], rep['episodes'][0]['opponentDeck'])


if __name__ == '__main__':
    unittest.main()
