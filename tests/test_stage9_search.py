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
    SearchResult,
    _gumbel_improved_policy,
    _infer_promotion_advance_mode,
    _is_ko_promotion_choice,
    _select_choice_candidates,
    _select_ply2_candidates,
    _select_root_candidates,
    _select_root_decision_from_q,
    canonical_action_signature,
    match_planned_choice_token,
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
        self.assertEqual(len(bh_cands), 3)
        self.assertEqual(bh_cands[0][0], 0)
        self.assertEqual(len({idx for idx, _ in bh_cands}), 3, 'All candidate lead tokens must be distinct')
        bh_msets = {tuple(sorted(s['cardKey'] for s in sem['optionSigs'])) for _, sem in bh_cands}
        self.assertEqual(len(bh_msets), 3, 'All 3 Ultra Ball discard candidates must be strictly distinct unordered pairs')
        # Non-top1 candidates must NOT include top1 ('gardevoir'), so search explicitly tests keeping gardevoir in hand!
        for idx, sem in bh_cands[1:]:
            keys = [s['cardKey'] for s in sem['optionSigs']]
            self.assertEqual(len(keys), 2)
            self.assertNotIn('gardevoir', keys, f'Candidate {idx} should test keeping top-1 card in hand')

        # Single-category deck search (Nest Ball: all pokemon) MUST still be skipped by choice_scope='board_hand'
        fake_cat = {
            'cards': {
                'ralts': {'kind': 'pokemon'},
                'munkidori': {'kind': 'pokemon'},
                'dipplin': {'kind': 'pokemon'},
                'grounds': {'kind': 'stadium'},
                'lillie': {'kind': 'supporter'},
                'grass': {'kind': 'energy'},
            }
        }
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
        self.assertEqual(_select_choice_candidates(deck_pkt, ctrl_d, enc_d, prior_d, cfg_bh, catalog=fake_cat), [])

        # Generic cross-category 1-card deck tutor (min<=1, max==1, >=2 card kinds, e.g. Boom Boom Groove / Quick Search):
        # MUST be searched under choice_scope='board_hand' AND include highest-prior energy option even outside top-K!
        tutor_pkt = {
            **ultra_discard_pkt,
            'decision': {
                'id': '1:7',
                'kind': 'choice',
                'allowedOperations': ['select'],
                'choice': {
                    'title': '咚咚大鼓：选择任意1张卡牌',
                    'min': 1,
                    'max': 1,
                    'options': [
                        {'id': 'o0', 'card': {'id': 'd10', 'key': 'dipplin'}},
                        {'id': 'o1', 'card': {'id': 'd11', 'key': 'grounds'}},
                        {'id': 'o2', 'card': {'id': 'd12', 'key': 'lillie'}},
                        {'id': 'o3', 'card': {'id': 'd13', 'key': 'grass'}},
                    ],
                },
            },
        }
        ctrl_t = ChoiceController(tutor_pkt, allow_concede=False)
        enc_t = SimpleNamespace(mask=np.array([True, True, True, True, False]))
        prior_t = np.array([0.45, 0.30, 0.20, 0.05, 0.0], dtype=np.float32)
        # choice_top_k=3 would take [0, 1, 2]; universal tutor must ALSO append energy option index 3!
        tutor_cands = _select_choice_candidates(tutor_pkt, ctrl_t, enc_t, prior_t, cfg_bh, catalog=fake_cat)
        self.assertEqual([idx for idx, _ in tutor_cands], [0, 1, 2, 3],
                         'Cross-category 1-card tutor must be searched and keep best energy option alongside top-K')
        # Still skipped by choice_scope='board' (strictly board-only)
        self.assertEqual(_select_choice_candidates(tutor_pkt, ctrl_t, enc_t, prior_t, cfg_b, catalog=fake_cat), [])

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

    def test_stage93c_human_play_fixes_zero_rules(self):
        cfg = SearchConfig(
            skip_prior_threshold=0.85,
            choice_scope='board_hand',
            choice_top_k=3,
            choice_skip_prior_threshold=0.85,
            supporter_skip_prior_threshold=0.92,
            ko_promotion_skip_prior_threshold=0.995,
            hand_discard_skip_prior_threshold=0.98,
            cvar_alpha=0.20,
            endgame_cvar_alpha=0.35,
            empty_search_penalty=0.06,
            near_loss_threshold=-0.92,
        )
        cat = {
            'cards': {
                'grimm': {'kind': 'pokemon', 'stage': 2, 'ex': True, 'hp': 320},
                'urs': {'kind': 'pokemon', 'stage': 0, 'ex': True, 'hp': 260},
                'imp': {'kind': 'pokemon', 'stage': 0, 'ex': False, 'hp': 70},
                'fez': {'kind': 'pokemon', 'stage': 0, 'ex': True, 'hp': 210},
                'crispin': {'kind': 'supporter'},
                'tm': {'kind': 'tool'},
            }
        }

        # 1) Unusable TM tool attach (89.3% > 0.85) MUST force root search; End while holding usable TM (92.4%) MUST force & include TM!
        pkt_unusable_tm = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'active': {'damage': 0, 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1]*6}, {'prizes': [1]*6}]}, 'knownDeckTop': {'cards': []}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c_tm'}, 'features': {'cardKey': 'tm', 'ruleFacts': {'kind': 'tool', 'options': [{'after': {'attacks': [{'index': 99, 'usable': False}]}}]}}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        chosen_tm = _select_root_candidates(pkt_unusable_tm, SimpleNamespace(mask=np.array([True, True])), np.array([0.893, 0.107], dtype=np.float32), cfg, catalog=cat)
        self.assertEqual(chosen_tm, [0, 1], 'Attaching unusable index==99 TM tool at 89.3% must bypass 0.85 skip')

        pkt_end_with_tm = {
            **pkt_unusable_tm,
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'end'}, 'features': {}},
                    {'action': {'type': 'play', 'id': 'c_tm'}, 'features': {'cardKey': 'tm', 'ruleFacts': {'kind': 'tool', 'options': [{'after': {'attacks': [{'index': 99, 'usable': True}]}}]}}},
                ],
            },
        }
        chosen_end_tm = _select_root_candidates(pkt_end_with_tm, SimpleNamespace(mask=np.array([True, True])), np.array([0.924, 0.076], dtype=np.float32), cfg, catalog=cat)
        self.assertIn(1, chosen_end_tm, 'Ending turn at 92.4% while holding usable TM must force search and include TM')

        # 2) Supporter at 86.3% bypasses 0.85 (uses supporter_skip_prior_threshold=0.92); knownDeckTop protects against 100% ability shuffle!
        pkt_sup = {
            **pkt_unusable_tm,
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c_sup'}, 'features': {'cardKey': 'crispin'}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        self.assertEqual(
            _select_root_candidates(pkt_sup, SimpleNamespace(mask=np.array([True, True])), np.array([0.863, 0.137], dtype=np.float32), cfg, catalog=cat),
            [0, 1], 'Supporter at 86.3% must enter search under supporter_skip_prior_threshold=0.92',
        )
        pkt_topdeck = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'active': {'damage': 0, 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1]*6}, {'prizes': [1]*6}]}, 'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {}},
                    {'action': {'type': 'attack', 'id': 'm_gh', 'index': 0}, 'features': {}},
                ],
            },
        }
        self.assertEqual(
            _select_root_candidates(pkt_topdeck, SimpleNamespace(mask=np.array([True, True])), np.array([0.999, 0.001], dtype=np.float32), cfg, catalog=cat),
            [0, 1], 'Non-empty knownDeckTop must force search when top-1 is ability/stadium',
        )

        # 3) Endgame damaged ex active + legal retreat at 99.9% attack prior MUST force search and include retreat!
        pkt_ret = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [
                {'active': {'damage': 240, 'stack': [{'key': 'grimm'}]}, 'bench': [{'id': 'b0'}], 'prizes': [1, 2, 3]},
                {'prizes': [1, 2, 3]},
            ]}, 'knownDeckTop': {'cards': []}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'attack', 'id': 'm0', 'index': 0}, 'features': {}},
                    {'action': {'type': 'end'}, 'features': {}},
                    {'action': {'type': 'retreat'}, 'features': {}},
                ],
            },
        }
        chosen_ret = _select_root_candidates(pkt_ret, SimpleNamespace(mask=np.array([True, True, True])), np.array([0.999, 0.0008, 0.0002], dtype=np.float32), cfg, catalog=cat)
        self.assertIn(2, chosen_ret, 'Heavily damaged Active in endgame must force search and include retreat')

        # 4) Last-bench-slot stadium conflict (99.4% Artazon blocking Fezandipiti ex in hand) MUST force search & include Fez!
        pkt_bench_full = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [
                {'active': {'damage': 0, 'stack': [{'key': 'imp'}]}, 'bench': [{'id': f'b{i}'} for i in range(4)], 'prizes': [1, 2]},
                {'prizes': [1, 2]},
            ]}, 'knownDeckTop': {'cards': []}},
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'stadium'}, 'features': {}},
                    {'action': {'type': 'end'}, 'features': {}},
                    {'action': {'type': 'play', 'id': 'h_fez'}, 'features': {'cardKey': 'fez'}},
                ],
            },
        }
        chosen_bf = _select_root_candidates(pkt_bench_full, SimpleNamespace(mask=np.array([True, True, True])), np.array([0.994, 0.004, 0.002], dtype=np.float32), cfg, catalog=cat)
        self.assertIn(2, chosen_bf, 'Stadium filling last bench slot at 99.4% must include playable Basic from hand')

        # 5) Heterogeneous post-KO promotion at 98.8% MUST enter search; homogeneous copies skip normally!
        pkt_ko = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'active': None, 'bench': [{'id': 'b0'}, {'id': 'b1'}]}, {'active': {'id': 'o0'}}]}},
            'decision': {
                'id': '1:9', 'kind': 'choice', 'allowedOperations': ['select'],
                'choice': {
                    'title': '请选择新的战斗宝可梦', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'b0', 'stack': [{'key': 'urs'}], 'damage': 0, 'energies': []}},
                        {'id': 'o1', 'mon': {'id': 'b1', 'stack': [{'key': 'imp'}], 'damage': 0, 'energies': []}},
                    ],
                },
            },
        }
        ko_cands = _select_choice_candidates(
            pkt_ko, ChoiceController(pkt_ko, allow_concede=False),
            SimpleNamespace(mask=np.array([True, True, False])),
            np.array([0.988, 0.012, 0.0], dtype=np.float32),
            cfg, catalog=cat, is_ko_promotion=True,
        )
        self.assertEqual([i for i, _ in ko_cands], [0, 1], 'Heterogeneous KO promotion at 98.8% must not be skipped')

        # 5b) Review Regression #6: KO promotion distinguishes energy types (Lightning vs Grass on identical Miraidon)!
        pkt_ko_en = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'active': None, 'bench': [{'id': 'b0'}, {'id': 'b1'}]}, {'active': {'id': 'o0'}}]}},
            'decision': {
                'id': '1:9b', 'kind': 'choice', 'allowedOperations': ['select'],
                'choice': {
                    'title': '请选择新的战斗宝可梦', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'b0', 'stack': [{'key': 'miraidon'}], 'damage': 0, 'energies': [{'key': 'lightning'}]}},
                        {'id': 'o1', 'mon': {'id': 'b1', 'stack': [{'key': 'miraidon'}], 'damage': 0, 'energies': [{'key': 'grass'}]}},
                    ],
                },
            },
        }
        ko_en_cands = _select_choice_candidates(
            pkt_ko_en, ChoiceController(pkt_ko_en, allow_concede=False),
            SimpleNamespace(mask=np.array([True, True, False])),
            np.array([0.97, 0.03, 0.0], dtype=np.float32),
            cfg, catalog=cat, is_ko_promotion=True,
        )
        self.assertEqual([i for i, _ in ko_en_cands], [0, 1], 'Identical mons with different energy types must not skip KO search at 97%')

        # 6) Trapped Active energy-attach choice at 100.0% prior on bench mon MUST force search & include Active!
        pkt_en = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'hand': [], 'active': {'id': 'm_act'}, 'bench': [{'id': 'm_b0'}, {'id': 'm_b1'}]}, {}]}},
            'decision': {
                'id': '1:10', 'kind': 'choice', 'allowedOperations': ['select'],
                'choice': {
                    'title': '附着基本能量', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'm_act'}, 'ruleFacts': {'kind': 'energy', 'options': [{'before': {'active': True, 'retreatCost': 1, 'energyCount': 0, 'attacks': [{'usable': False}]}, 'after': {'retreatCost': 1, 'energyCount': 1, 'attacks': [{'usable': False}]}}]}},
                        {'id': 'o1', 'mon': {'id': 'm_b0'}, 'ruleFacts': {'kind': 'energy', 'options': [{'before': {'active': False, 'retreatCost': 1, 'energyCount': 2, 'attacks': [{'usableIfActive': True}]}, 'after': {'retreatCost': 1, 'energyCount': 3, 'attacks': [{'usableIfActive': True}]}}]}},
                        {'id': 'o2', 'mon': {'id': 'm_b1'}, 'ruleFacts': {'kind': 'energy', 'options': [{'before': {'active': False, 'retreatCost': 1, 'energyCount': 0, 'attacks': [{'usableIfActive': False}]}, 'after': {'retreatCost': 1, 'energyCount': 1, 'attacks': [{'usableIfActive': False}]}}]}},
                    ],
                },
            },
        }
        en_cands = _select_choice_candidates(
            pkt_en, ChoiceController(pkt_en, allow_concede=False),
            SimpleNamespace(mask=np.array([True, True, True, False])),
            np.array([0.0, 0.9999, 0.0001, 0.0], dtype=np.float32),
            cfg, catalog=cat,
        )
        self.assertIn(0, [i for i, _ in en_cands], 'Trapped Active needing 1 energy to retreat into charged bench must bypass 100% bench prior')

        # 7) 3-card Secret Box own-hand discard lookahead:
        #    (a) 4 distinct cards -> 3 strictly distinct unordered discard multisets
        #    (b) duplicate hand cards [ralts, ralts, arven, nest] -> still generates 3 distinct strategic keep choices!
        pkt_sbox = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'hand': [{'id': f'h{i}', 'key': k} for i, k in enumerate(['ralts', 'candy', 'arven', 'nest'])]}, {'hand': []}]}},
            'decision': {
                'id': '1:11', 'kind': 'choice', 'allowedOperations': ['select'],
                'choice': {
                    'title': '秘密箱：弃掉3张手牌', 'min': 3, 'max': 3,
                    'options': [{'id': f'o{i}', 'card': {'id': f'h{i}', 'key': k}} for i, k in enumerate(['ralts', 'candy', 'arven', 'nest'])],
                },
            },
        }
        sbox_cands = _select_choice_candidates(
            pkt_sbox, ChoiceController(pkt_sbox, allow_concede=False),
            SimpleNamespace(mask=np.array([True, True, True, True, False])),
            np.array([0.60, 0.20, 0.12, 0.08, 0.0], dtype=np.float32),
            cfg, catalog=cat,
        )
        self.assertEqual(len(sbox_cands), 3)
        sbox_msets = {tuple(sorted(s['cardKey'] for s in sem['optionSigs'])) for _, sem in sbox_cands}
        self.assertEqual(len(sbox_msets), 3, 'All 3 Secret Box branches must be distinct unordered discard multisets')
        self.assertEqual(len({i for i, _ in sbox_cands}), 3, 'Lead token indices must be unique')

        pkt_sbox_dup = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'hand': [{'id': f'h{i}', 'key': k} for i, k in enumerate(['ralts', 'ralts', 'arven', 'nest'])]}, {'hand': []}]}},
            'decision': {
                'id': '1:11b', 'kind': 'choice', 'allowedOperations': ['select'],
                'choice': {
                    'title': '秘密箱：弃掉3张手牌', 'min': 3, 'max': 3,
                    'options': [{'id': f'o{i}', 'card': {'id': f'h{i}', 'key': k}} for i, k in enumerate(['ralts', 'ralts', 'arven', 'nest'])],
                },
            },
        }
        sbox_dup_cands = _select_choice_candidates(
            pkt_sbox_dup, ChoiceController(pkt_sbox_dup, allow_concede=False),
            SimpleNamespace(mask=np.array([True, True, True, True, False])),
            np.array([0.35, 0.35, 0.20, 0.10, 0.0], dtype=np.float32),
            cfg, catalog=cat,
        )
        self.assertEqual(len(sbox_dup_cands), 3, 'Duplicate hand cards [ralts, ralts, arven, nest] must still produce 3 keep choices')
        dup_msets = {tuple(sorted(s['cardKey'] for s in sem['optionSigs'])) for _, sem in sbox_dup_cands}
        self.assertEqual(
            dup_msets,
            {('arven', 'ralts', 'ralts'), ('nest', 'ralts', 'ralts'), ('arven', 'nest', 'ralts')},
        )

        # 8) Review Regressions #1, #4, #5:
        # 8a) Finding #1: High-prior forced override with 0% vs 99.99% prior MUST actually flip when Q=+0.99 vs -0.99!
        mask3 = np.array([True, True, True], dtype=bool)
        bc_flip, imp_flip, _, _, _ = _select_root_decision_from_q(
            np.array([0.0, 0.9999, 0.0001], dtype=np.float32), mask3,
            {0: 0.99, 1: -0.99, 2: -0.99}, {0: 0.0, 1: 0.0, 2: 0.0},
            top1_idx=1,
            node_values={(0, 0, 0): 0.99, (0, 0, 1): -0.99, (0, 0, 2): -0.99},
            req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12,
            term_win_cands=set(), term_loss_cands=set(), forced_prior_mix=0.35,
        )
        self.assertEqual(bc_flip, 0, 'Forced override search must flip 0% prior Q=+0.99 over 99.99% prior Q=-0.99')
        self.assertEqual(int(np.argmax(imp_flip)), 0, 'improved_probs argmax must agree with best_cand')

        # 8b) Finding #5 + ExIt decisive tiebreak: Strict lexicographic Tier-1 shortest lethal (4 steps, 1 prize ALWAYS beats 5 steps, 2 prizes),
        #     improved_probs argmax matches best_cand, world_agreement=1.0, tiebreak_flip=True, AND ExIt `_is_decisive_flip` accepts it!
        mask2 = np.array([True, True], dtype=bool)
        bc_fast, imp_fast, ev_fast, wa_fast, qm_fast, tb_flip = _select_root_decision_from_q(
            np.array([0.70, 0.30], dtype=np.float32), mask2,
            {0: 1.0, 1: 1.0}, {0: 0.0, 1: 0.0},
            top1_idx=0, node_values={(0, 0, 0): 1.0, (0, 0, 1): 1.0},
            req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12,
            term_win_cands={0, 1}, term_loss_cands=set(),
            candidate_win_keys={0: (-5.0, 2.0), 1: (-4.0, 1.0)},
            return_meta=True,
        )
        self.assertEqual(bc_fast, 1, '4-step win (1 opp prize) must strictly beat 5-step win (2 opp prizes)')
        self.assertEqual(int(np.argmax(imp_fast)), 1, 'Tier-1 improved_probs argmax must match best_cand')
        self.assertEqual(ev_fast, 1.0)
        self.assertEqual(wa_fast, 1.0)
        self.assertEqual(qm_fast, 0.0)
        self.assertTrue(tb_flip)
        from training.stage9_exit import ExitSample, _is_decisive_flip
        ex_sample = ExitSample(
            encoded=None, target_probs=imp_fast, anchor_probs=np.array([0.70, 0.30], dtype=np.float32),
            target_action=bc_fast, anchor_action=0, search_value=1.0, terminal_value=1.0, has_terminal=True,
            is_searched=True, is_root=True, flipped_top1=True, episode_id=1, deck_id='d', is_custom=False,
            world_agreement=wa_fast, q_margin=qm_fast, tiebreak_flip=tb_flip,
        )
        self.assertTrue(
            _is_decisive_flip(ex_sample, min_flip_margin=0.05, min_world_agreement=0.66, min_q_margin=0.05),
            'ExIt must accept verified faster-lethal Tier-1 tiebreak flips even when q_margin==0.0',
        )

        # 8c) Finding #4: Partial-world +1.0 (1 of 3 worlds) MUST NOT enter Tier 1 or beat 3-of-3 +0.90!
        bc_part, imp_part, _, _, _ = _select_root_decision_from_q(
            np.array([0.50, 0.50], dtype=np.float32), mask2,
            {0: 0.90, 1: 0.27}, {0: 0.0, 1: 0.0},
            top1_idx=0,
            node_values={(0, 0, 0): 0.90, (0, 1, 0): 0.90, (0, 2, 0): 0.90, (0, 0, 1): 1.0},
            req_idx=0, worlds=3, q_scale=3.0, terminal_progress_tiebreak=0.12,
            term_win_cands=set(), term_loss_cands=set(),
        )
        self.assertEqual(bc_part, 0, '3-of-3 +0.90 must beat 1-of-3 +1.0 with 2 failed worlds')
        self.assertEqual(int(np.argmax(imp_part)), 0)

        # 8d) Tier 3b: all near-loss saturated (-0.99 vs -0.99) -> fighting line beats passive pass & matches improved_probs!
        bc_nl, imp_nl, ev_nl, _, _ = _select_root_decision_from_q(
            np.array([0.55, 0.45], dtype=np.float32), mask2,
            {0: -0.99, 1: -0.99}, {0: 0.0, 1: 0.80},
            top1_idx=0, node_values={(0, 0, 0): -0.99, (0, 0, 1): -0.99},
            req_idx=0, worlds=1, q_scale=3.0, terminal_progress_tiebreak=0.12, near_loss_threshold=-0.92,
            term_win_cands=set(), term_loss_cands=set(),
        )
        self.assertEqual(bc_nl, 1, 'Tier 3b near-loss tiebreak must prefer fighting progress over passive pass')
        self.assertEqual(int(np.argmax(imp_nl)), 1, 'Tier 3b improved_probs argmax must match best_cand')
        self.assertAlmostEqual(ev_nl, -0.99, places=5)

        # 9) End-to-end mocked GumbelISSearcher checks for Findings #3 & #4:
        #    - 9a) Empty search + independent knownDeckTop shuffle penalty
        #    - 9b) Multi-step Arven (0 items -> 1 tool picked) MUST NOT be false-positived as empty search!
        #    - 9c) Non-terminal -0.95 penalized by empty_search_penalty stays >= -0.999 and NOT Tier-2 forced loss!
        #    - 9d) Partial-world +1.0 (1 valid, 2 failed) MUST NOT beat 3-valid +0.90!
        #    - 9e) Endgame CVaR (opp_prizes=2 -> alpha=0.35) penalizes 1-in-3 sudden-death risk!
        class MockEmptySearchEnv:
            def __init__(self, mode='empty_c0', world_vals=None):
                self.mode = mode
                self.world_vals = world_vals or {}
                self._step_stage = {}

            def send_determinize_many(self, items): return 1

            def send_clone_and_step_many(self, items):
                self._items = items
                return 2

            def send_clone_and_replay_choice_many(self, items):
                self._items = items
                return 2

            def send_clone_and_promote_many(self, items):
                self._promote_items = items
                self._items = items
                return 2

            def send_batch_step(self, commands):
                self._batch_cmds = commands
                return 4

            def send_release_slots(self, slot_ids): return 3

            def recv(self, rid):
                def _mstate(turn, hand=None, phase='play'):
                    p0 = {'hand': list(hand or []), 'discard': [], 'active': None, 'bench': [], 'prizes': [1, 2], 'deck': [], 'flags': {}, 'turns': 1}
                    p1 = {'hand': [], 'discard': [], 'active': None, 'bench': [], 'prizes': [1, 2], 'deck': [], 'flags': {}, 'turns': 1}
                    return {'phase': phase, 'turn': turn, 'current': 0, 'first': 0, 'stadium': None, 'players': [p0, p1]}

                if rid == 1:
                    return []
                if rid == 2:
                    out = []
                    for it in self._items:
                        sid = it['toSlotId']
                        is_c0 = sid.endswith('_c0')
                        c_idx = int(sid.split('_c')[1]) if '_c' in sid else (0 if is_c0 else 1)
                        w_idx = int(sid.split('_w')[1].split('_')[0])
                        def _wval():
                            if (c_idx, w_idx) in self.world_vals:
                                return self.world_vals[(c_idx, w_idx)]
                            return self.world_vals.get((0 if is_c0 else 1, w_idx), 0.2)
                        if self.mode == 'partial_fail_c1' and (not is_c0) and w_idx > 0:
                            out.append({'slotId': sid, 'error': {'message': 'world failed'}})
                            continue
                        if self.mode == 'partial_fail_c1' and (not is_c0) and w_idx == 0:
                            st_win = _mstate(2, phase='finished')
                            st_win['players'][0]['prizes'] = []
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0],
                                'observation': {'state': st_win, 'knownDeckTop': {'cards': []}},
                                'decision': None, 'info': {'engineActionId': '1:1'},
                            }})
                            continue
                        if self.mode == 'top1_fail_c1_all_win':
                            if is_c0 and w_idx > 0:
                                out.append({'slotId': sid, 'error': {'message': 'top1 world failed'}})
                                continue
                            if not is_c0:
                                st_win = _mstate(2, phase='finished')
                                st_win['players'][0]['prizes'] = []
                                out.append({'slotId': sid, 'transition': {
                                    'player': 0, 'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0],
                                    'observation': {'state': st_win, 'knownDeckTop': {'cards': []}},
                                    'decision': None, 'info': {'engineActionId': '1:1'},
                                }})
                                continue
                        if self.mode == 'top1_fail_c1_nonwin':
                            if is_c0 and w_idx > 0:
                                out.append({'slotId': sid, 'error': {'message': 'top1 world failed'}})
                                continue
                        if self.mode == 'research_consume_c0' and is_c0:
                            # Professor's Research draws top cards -> lastChange.type == 'top_consumed' (NO shuffle penalty!)
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(4, hand=[{'id': 'd1', 'key': 'boss'}]), 'knownDeckTop': {'cards': [], 'lastChange': {'type': 'top_consumed', 'count': 2, 'turn': 2}}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': 0.2},
                            }})
                            continue
                        if self.mode == 'arven_shuffle_c0' and is_c0:
                            # Arven finds 2 cards (hand grew!) AND shuffles remaining topdeck -> lastChange.type == 'shuffled'!
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(4, hand=[{'id': 'a1', 'key': 'nest'}, {'id': 'a2', 'key': 'tm'}]), 'knownDeckTop': {'cards': [], 'lastChange': {'type': 'shuffled', 'knownCardsInvalidated': 1, 'turn': 2}}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': 0.2},
                            }})
                            continue
                        if is_c0 and self.mode in ('empty_c0', 'arven_item0_tool1'):
                            self._step_stage[sid] = 1
                            pkt_t = {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(2), 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'choice', 'choice': {'title': '派帕：选择最多1张物品', 'min': 0, 'max': 1, 'options': []}, 'allowedOperations': ['select']},
                                'info': {'engineActionId': '1:1', 'w_val': self.world_vals.get((0, w_idx), 0.2)},
                            }
                        else:
                            pkt_t = {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(4), 'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': _wval()},
                            }
                        out.append({'slotId': sid, 'transition': pkt_t})
                    return out
                if rid == 4:
                    out = []
                    for cmd in self._batch_cmds:
                        sid = cmd['slotId']
                        w_idx = int(sid.split('_w')[1].split('_')[0])
                        stage = self._step_stage.get(sid, 1)
                        if self.mode == 'arven_item0_tool1' and stage == 1:
                            self._step_stage[sid] = 2
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(2), 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:3', 'kind': 'choice', 'choice': {'title': '派帕：选择最多1张宝可梦道具', 'min': 0, 'max': 1, 'options': [{'id': 'o0', 'card': {'id': 't0', 'key': 'tm'}}]}, 'allowedOperations': ['select']},
                                'info': {'engineActionId': '1:1', 'w_val': self.world_vals.get((0, w_idx), 0.2)},
                            }})
                        else:
                            kt_after = (
                                {'cards': [], 'lastChange': {'type': 'shuffled', 'knownCardsInvalidated': 1, 'turn': 2}}
                                if self.mode == 'empty_c0'
                                else {'cards': []}
                            )
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': _mstate(4, hand=[{'id': 't0', 'key': 'tm'}] if self.mode == 'arven_item0_tool1' else []), 'knownDeckTop': kt_after},
                                'decision': {'id': '1:4', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': self.world_vals.get((0, w_idx), 0.2)},
                            }})
                    return out
                return {'activeSlots': 0}

        class MockEncoder:
            catalog = cat
            legacy = False
            def encode(self, pkt, ctrl, hist=None):
                n = len(ctrl.menu()[0]) if ctrl is not None else 1
                return SimpleNamespace(mask=np.ones(n, dtype=bool), val_tag=float((pkt.get('info') or {}).get('w_val', 0.2)))

        class PickFirstOptionModel:
            def __call__(self, batch):
                bsz = len(batch)
                max_n = max(len(e.mask) for e in batch)
                probs = torch.zeros((bsz, max_n), dtype=torch.float32)
                probs[:, 0] = 1.0
                return SimpleNamespace(probs=probs), torch.zeros((bsz,), dtype=torch.float32)

        def mock_collate(encs, device):
            return encs

        def mock_val_fn(batch):
            return torch.tensor([e.val_tag for e in batch], dtype=torch.float32)

        import training.rl.is_mcts as mcts_mod
        orig_collate = mcts_mod.collate
        try:
            mcts_mod.collate = mock_collate
            pkt_e = {
                'player': 0,
                'observation': {
                    'state': {'phase': 'play', 'turn': 2, 'current': 0, 'players': [{'hand': [], 'active': {'damage': 0, 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                    'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]},
                },
                'decision': {'kind': 'action', 'candidates': [
                    {'action': {'type': 'ability', 'id': 'm0'}, 'features': {}},
                    {'action': {'type': 'end'}, 'features': {}},
                ]},
            }
            # 9a) Empty search (0.06) + independent knownDeckTop shuffle penalty (0.04) = 0.10 total penalty!
            s_emp = GumbelISSearcher(
                MockEncoder(), PickFirstOptionModel(), 'cpu',
                SearchConfig(worlds=2, top_k=2, turn_horizon=1, max_sim_steps=1, empty_search_penalty=0.06, known_top_shuffle_penalty=0.04, cvar_alpha=0.0, endgame_cvar_alpha=0.0),
                value_eval_fn=mock_val_fn,
            )
            res_emp = s_emp.search_one(SearchRequest(
                game_id='emp', packet=pkt_e, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.55, 0.45], dtype=np.float32), root_value=0.2,
                search_env=MockEmptySearchEnv(mode='empty_c0'), seed=1,
            ))
            self.assertTrue(res_emp.searched)
            self.assertAlmostEqual(res_emp.candidate_q[0], 0.2 - 0.10, places=4, msg='Empty search + shuffled knownDeckTop must sum to 0.10 penalty')
            self.assertAlmostEqual(res_emp.candidate_q[1], 0.2, places=4)
            self.assertEqual(res_emp.action_index, 1)

            # 9b) Review Regression #3: Multi-step Arven (0 items on step 1, 1 tool picked on step 2) -> NO empty_search_penalty!
            pkt_arven = {
                'player': 0,
                'observation': {
                    'state': {'phase': 'play', 'turn': 2, 'current': 0, 'players': [{'hand': [{'id': 'h0', 'key': 'arven'}], 'active': {'damage': 0, 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                    'knownDeckTop': {'cards': []},
                },
                'decision': {'kind': 'action', 'candidates': [
                    {'action': {'type': 'play', 'id': 'h0'}, 'features': {}},
                    {'action': {'type': 'end'}, 'features': {}},
                ]},
            }
            res_arv = s_emp.search_one(SearchRequest(
                game_id='arv', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.55, 0.45], dtype=np.float32), root_value=0.2,
                search_env=MockEmptySearchEnv(mode='arven_item0_tool1'), seed=1,
            ))
            self.assertAlmostEqual(res_arv.candidate_q[0], 0.2, places=4, msg='Arven finding a tool after 0 items MUST NOT incur empty_search_penalty')

            # 9b2) Follow-up #2: deckKnowledge.lastChange cleanly distinguishes Arven shuffle vs Research top_consumed!
            res_res = s_emp.search_one(SearchRequest(
                game_id='res', packet=pkt_e, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.55, 0.45], dtype=np.float32), root_value=0.2,
                search_env=MockEmptySearchEnv(mode='research_consume_c0'), seed=1,
            ))
            self.assertAlmostEqual(res_res.candidate_q[0], 0.2, places=4, msg='Professor Research top_consumed MUST NOT incur shuffle penalty')
            res_arvs = s_emp.search_one(SearchRequest(
                game_id='arvs', packet=pkt_e, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.55, 0.45], dtype=np.float32), root_value=0.2,
                search_env=MockEmptySearchEnv(mode='arven_shuffle_c0'), seed=1,
            ))
            self.assertAlmostEqual(res_arvs.candidate_q[0], 0.2 - 0.04, places=4, msg='Arven shuffling knownDeckTop MUST incur known_top_shuffle_penalty even when hand grew')

            # 9c) Review Regression #4a: Penalized non-terminal (-0.95 - 0.06) clamps to -0.999, NEVER Tier-2 forced loss (-1.0)!
            res_clamp = s_emp.search_one(SearchRequest(
                game_id='clamp', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.80, 0.20], dtype=np.float32), root_value=-0.95,
                search_env=MockEmptySearchEnv(mode='empty_c0', world_vals={(0, 0): -0.95, (0, 1): -0.95, (1, 0): -0.96, (1, 1): -0.96}), seed=1,
            ))
            self.assertGreater(res_clamp.candidate_q[0], -1.0, 'Penalized non-terminal must stay > -1.0 (clamped at -0.999)')

            # 9d) Follow-up #3: Partial-world +1.0 (1 valid, 2 failed) MUST NOT beat 3-valid +0.90 EVEN AT root_value=0.90 OR 0.97!
            s_part = GumbelISSearcher(
                MockEncoder(), PickFirstOptionModel(), 'cpu',
                SearchConfig(worlds=3, top_k=2, turn_horizon=1, max_sim_steps=1, empty_search_penalty=0.0, known_top_shuffle_penalty=0.0, cvar_alpha=0.20, endgame_cvar_alpha=0.35),
                value_eval_fn=mock_val_fn,
            )
            for rv in (0.0, 0.90, 0.97):
                res_part = s_part.search_one(SearchRequest(
                    game_id=f'part_{rv}', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                    prior_probs=np.array([0.50, 0.50], dtype=np.float32), root_value=rv,
                    search_env=MockEmptySearchEnv(mode='partial_fail_c1', world_vals={(0, 0): 0.90, (0, 1): 0.90, (0, 2): 0.90}), seed=3,
                ))
                self.assertEqual(res_part.action_index, 0, f'3-valid +0.90 MUST beat 1-valid +1.0 even at root_value={rv}')

            # 9d2) Follow-up #1: Own-turn self-KO promotion (Dusclops Cursed Blast) at 97%/3% prior MUST route via ko_promote!
            pkt_self_ko = {
                'player': 0,
                'observation': {'state': {
                    'phase': 'play', 'turn': 4, 'current': 0,
                    'players': [
                        {'hand': [], 'active': None, 'bench': [{'id': 'b0'}, {'id': 'b1'}], 'prizes': [1, 2], 'koTurn': 4},
                        {'hand': [], 'active': {'id': 'o0'}, 'bench': [], 'prizes': [1, 2]},
                    ],
                    'logs': ['玩家1回合开始，抽1张牌。', '玩家1的彷徨夜灵昏厥。'],
                }, 'knownDeckTop': {'cards': []}},
                'info': {'actionContext': {'seat': 0, 'action': {'type': 'ability', 'id': 'dusk'}}},
                'decision': {
                    'id': '1:15', 'kind': 'choice', 'allowedOperations': ['select'],
                    'choice': {
                        'title': '请选择新的战斗宝可梦', 'min': 1, 'max': 1,
                        'options': [
                            {'id': 'o0', 'mon': {'id': 'b0', 'stack': [{'key': 'urs'}], 'damage': 0, 'energies': []}},
                            {'id': 'o1', 'mon': {'id': 'b1', 'stack': [{'key': 'imp'}], 'damage': 0, 'energies': []}},
                        ],
                    },
                },
            }
            ctrl_sko = ChoiceController(pkt_self_ko, allow_concede=False)
            mock_sko_env = MockEmptySearchEnv(mode='cvar_only', world_vals={(0, 0): -0.5, (0, 1): -0.5, (1, 0): 0.6, (1, 1): 0.6})
            res_sko = s_emp.search_one(SearchRequest(
                game_id='self_ko', packet=pkt_self_ko, encoded=SimpleNamespace(mask=np.array([True, True, False])),
                prior_probs=np.array([0.97, 0.03, 0.0], dtype=np.float32), root_value=0.0,
                search_env=mock_sko_env,
                seed=7, controller=ctrl_sko,
                tx_root={'visibleState': pkt_self_ko['observation']['state'], 'knownDeckTop': {'cards': []}, 'rootActionSig': '{"id":"dusk","type":"ability"}', 'prefixSelections': []},
            ))
            self.assertTrue(res_sko.searched, 'Own-turn self-KO promotion at 97% prior MUST execute search via ko_promote')
            self.assertTrue(res_sko.ko_promotion, 'Own-turn self-KO promotion must set ko_promotion=True')
            self.assertTrue(hasattr(mock_sko_env, '_promote_items'), 'Own-turn self-KO MUST route via clone_and_promote_many (NOT choice_replay)')
            self.assertTrue(all(it['advanceMode'] == 'none' for it in mock_sko_env._promote_items), 'Own-turn self-KO advanceMode must be none')
            self.assertEqual(res_sko.action_index, 1, 'Own-turn self-KO promotion must flip from 97% prior (-0.5) to 3% prior (+0.6)')

            # 9d3) Review 4+1 #2: 2-candidate world coverage loophole!
            #      Route A has 3/3 valid worlds (+0.20 / +0.10), Route B has only 1/3 valid (+1.0, 2 failed).
            #      B MUST be rejected (< min_req_worlds=2) -> falls back to A (searched=False), NEVER flips to B!
            for a_val in (0.90, 0.20, 0.10):
                res_cov = s_part.search_one(SearchRequest(
                    game_id=f'cov_{a_val}', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                    prior_probs=np.array([0.50, 0.50], dtype=np.float32), root_value=0.0,
                    search_env=MockEmptySearchEnv(mode='partial_fail_c1', world_vals={(0, 0): a_val, (0, 1): a_val, (0, 2): a_val}),
                    seed=3,
                ))
                self.assertFalse(res_cov.searched, f'1-of-3 candidate B must be dropped (< min_req_worlds=2) at A={a_val}')
                self.assertEqual(res_cov.action_index, 0, f'1-of-3 candidate B must NEVER beat 3-of-3 A={a_val}')
                self.assertEqual(res_cov.failed_branches, 2)

            # 9d3b) Single surviving 3/3 confirmed-win candidate MUST still win even when top1 failed 2/3 worlds!
            res_win_surv = s_part.search_one(SearchRequest(
                game_id='win_surv', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.65, 0.35], dtype=np.float32), root_value=0.0,
                search_env=MockEmptySearchEnv(mode='top1_fail_c1_all_win', world_vals={(0, 0): 0.20}),
                seed=3,
            ))
            self.assertTrue(res_win_surv.searched, '3/3 confirmed-win candidate B must execute even when top1 A failed 2/3 worlds')
            self.assertEqual(res_win_surv.action_index, 1, 'Must take guaranteed 3/3 winning action B over failed top1 A')
            self.assertAlmostEqual(res_win_surv.search_value, 1.0, places=5)
            self.assertEqual(res_win_surv.failed_branches, 2)

            # Contrast: if sole surviving candidate B is NOT a 3/3 confirmed win (only +0.80 non-terminal),
            # STILL fall back cleanly to raw policy (searched=False)!
            res_nonwin_surv = s_part.search_one(SearchRequest(
                game_id='nonwin_surv', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.65, 0.35], dtype=np.float32), root_value=0.0,
                search_env=MockEmptySearchEnv(mode='top1_fail_c1_nonwin', world_vals={(0, 0): 0.20, (1, 0): 0.80, (1, 1): 0.80, (1, 2): 0.80}),
                seed=3,
            ))
            self.assertFalse(res_nonwin_surv.searched, 'Non-winning sole survivor must NOT blindly flip failed top1')
            self.assertEqual(res_nonwin_surv.action_index, 0)

            # 9d4) Review 4+1 #3: Secret Box 3-card discard combo persists across sequential picks!
            pkt_sbox = {
                'player': 0,
                'observation': {
                    'state': {
                        'phase': 'play', 'turn': 2, 'current': 0,
                        'players': [
                            {'hand': [
                                {'id': 'h0', 'key': 'ralts'},
                                {'id': 'h1', 'key': 'ralts'},
                                {'id': 'h2', 'key': 'arven'},
                                {'id': 'h3', 'key': 'nest'},
                            ], 'active': {'id': 'a0', 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1, 2]},
                            {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'imp'}]}, 'bench': [], 'prizes': [1, 2]},
                        ],
                    },
                    'knownDeckTop': {'cards': []},
                },
                'info': {'actionContext': {'seat': 0, 'action': {'type': 'play', 'id': 'sb0'}}},
                'decision': {
                    'id': '1:20', 'kind': 'choice', 'allowedOperations': ['select'],
                    'choice': {
                        'title': '秘密箱：弃掉3张手牌', 'min': 3, 'max': 3,
                        'options': [
                            {'id': 'o0', 'card': {'id': 'h0', 'key': 'ralts'}},
                            {'id': 'o1', 'card': {'id': 'h1', 'key': 'ralts'}},
                            {'id': 'o2', 'card': {'id': 'h2', 'key': 'arven'}},
                            {'id': 'o3', 'card': {'id': 'h3', 'key': 'nest'}},
                        ],
                    },
                },
            }
            ctrl_sb = ChoiceController(pkt_sbox, allow_concede=False)
            enc_sb = SimpleNamespace(mask=np.array([True, True, True, True, False], dtype=bool))
            prior_sb = np.array([0.45, 0.35, 0.12, 0.08, 0.0], dtype=np.float32)
            # In MockEmptySearchEnv, sid ending with _c0 gets world_vals[(0, w)], others get world_vals[(1, w)].
            # Candidate 0 is lead=0 (discard ralts+ralts+arven, BAD -0.60);
            # Candidate 1 is lead=2 or 3 (discard arven+ralts+nest -> KEEP 1 ralts, GOOD +0.75)!
            s_sb = GumbelISSearcher(
                MockEncoder(), PickFirstOptionModel(), 'cpu',
                SearchConfig(worlds=2, choice_scope='board_hand', choice_top_k=3, turn_horizon=1, max_sim_steps=1,
                             empty_search_penalty=0.0, known_top_shuffle_penalty=0.0, cvar_alpha=0.0, endgame_cvar_alpha=0.0),
                value_eval_fn=mock_val_fn,
            )
            res_sb = s_sb.search_one(SearchRequest(
                game_id='sbox', packet=pkt_sbox, encoded=enc_sb, prior_probs=prior_sb, root_value=0.0,
                search_env=MockEmptySearchEnv(mode='cvar_only', world_vals={
                    (0, 0): -0.60, (0, 1): -0.60,
                    (1, 0): -0.60, (1, 1): -0.60,
                    (2, 0): 0.75, (2, 1): 0.75,
                    (3, 0): -0.60, (3, 1): -0.60,
                }),
                seed=5, controller=ctrl_sb,
                tx_root={'visibleState': pkt_sbox['observation']['state'], 'knownDeckTop': {'cards': []}, 'rootActionSig': '{"id":"sb0","type":"play"}', 'prefixSelections': []},
            ))
            self.assertTrue(res_sb.searched)
            self.assertIsNotNone(res_sb.planned_choice_option_sigs, 'Winning 3-card discard must return remaining planned_choice_option_sigs')
            self.assertEqual(len(res_sb.planned_choice_option_sigs), 2)
            # Execute Picks 1, 2, 3 via ChoiceController + match_planned_choice_token!
            sel1 = ctrl_sb.advance(int(res_sb.action_index))
            self.assertIsNone(sel1)
            rem_sigs = list(res_sb.planned_choice_option_sigs)
            final_sel = None
            while rem_sigs:
                tokens_now, mask_now = ctrl_sb.menu()
                enc_now = SimpleNamespace(mask=np.array(mask_now, dtype=bool))
                ptok, rem_sigs = match_planned_choice_token(pkt_sbox, ctrl_sb, enc_now, rem_sigs)
                self.assertIsNotNone(ptok, 'Planned choice follow-up sig must match a legal unselected token')
                final_sel = ctrl_sb.advance(int(ptok))
            self.assertIsNotNone(final_sel, '3-card discard must submit after completing planned picks')
            by_oid = {o['id']: o['card']['key'] for o in pkt_sbox['decision']['choice']['options']}
            discarded_keys = sorted(by_oid[oid] for oid in final_sel['ids'])
            self.assertEqual(discarded_keys, ['arven', 'nest', 'ralts'],
                             f'Must discard arven+nest+1x ralts and keep 1x ralts, got {discarded_keys}')

            # 9e) Endgame CVaR (opp_prizes=2 -> alpha=0.35) penalizes 1-in-3 sudden-death risk below safe line!
            res_cvar = s_part.search_one(SearchRequest(
                game_id='cvar', packet=pkt_arven, encoded=SimpleNamespace(mask=np.array([True, True])),
                prior_probs=np.array([0.60, 0.40], dtype=np.float32), root_value=0.0,
                search_env=MockEmptySearchEnv(mode='cvar_only', world_vals={
                    (0, 0): -1.0, (0, 1): 0.4, (0, 2): 0.4,
                    (1, 0): -0.05, (1, 1): -0.05, (1, 2): -0.05,
                }),
                seed=2,
            ))
            expected_risky = 0.65 * ((-0.999 + 0.4 + 0.4) / 3.0) + 0.35 * (-0.999)
            self.assertAlmostEqual(res_cvar.candidate_q[0], expected_risky, places=4)
            self.assertAlmostEqual(res_cvar.candidate_q[1], -0.05, places=4)
            self.assertEqual(res_cvar.action_index, 1, 'Endgame CVaR must prefer safe line over 1-in-3 sudden death')
        finally:
            mcts_mod.collate = orig_collate

    def test_stage93c_real_engine_self_ko_promotion_and_near_loss_and_diag_regressions(self):
        """Real-engine + ExIt + ppo_inference regression tests for the 4+1 review findings:
        1) Real SearchEnv own-turn self-KO promotion (Dusclops Cursed Blast after opp prize pick):
           0 failed branches, >0 sim steps, searched=True, ko_promotion=True!
        2) tier3b_near_loss MUST NOT set tiebreak_flip=True, and _is_decisive_flip rejects q_margin < 0!
        3) ppo_inference.py reports actual failedBranches & simSteps when sres.searched is False!
        """
        from training.stage9_exit import ExitSample, _is_decisive_flip
        from training.ppo_inference import PPOInferenceService

        # --- Part A: tier3b_near_loss must NOT set tiebreak_flip=True; _is_decisive_flip rejects q_margin < 0 ---
        prior_nl = np.array([0.60, 0.40], dtype=np.float32)
        mask_nl = np.array([True, True], dtype=bool)
        cand_q_nl = {0: -0.96, 1: -0.98}
        cand_tb_nl = {0: 0.0, 1: 0.80}
        nv_nl = {(0, 0, 0): -0.96, (0, 1, 0): -0.96, (0, 0, 1): -0.98, (0, 1, 1): -0.98}
        ntb_nl = {(0, 0, 0): 0.0, (0, 1, 0): 0.0, (0, 0, 1): 0.80, (0, 1, 1): 0.80}
        best_nl, imp_nl, _ev, wa_nl, qm_nl, tb_flip_nl = _select_root_decision_from_q(
            prior_nl, mask_nl, cand_q_nl, cand_tb_nl, 0, nv_nl, 0, 2, 3.0, 0.12, -0.92,
            term_win_cands=set(), term_loss_cands=set(), node_tiebreaks=ntb_nl, return_meta=True,
        )
        self.assertEqual(best_nl, 1, 'Near-loss anti-resignation still prefers fighting line at inference')
        self.assertLess(qm_nl, 0.0, 'Fighting line has lower Q (-0.98 vs -0.96)')
        self.assertFalse(tb_flip_nl, 'Non-terminal tier3b_near_loss MUST NEVER set tiebreak_flip=True')

        # ExIt _is_decisive_flip rejects negative q_margin EVEN IF tiebreak_flip were True!
        s_neg_false = ExitSample(
            encoded=None, target_probs=np.array([0.2, 0.8], dtype=np.float32),
            anchor_probs=np.array([0.6, 0.4], dtype=np.float32), target_action=1, anchor_action=0,
            search_value=-0.98, terminal_value=-1.0, has_terminal=True, episode_id=1,
            deck_id='preset-fire', is_custom=False, is_searched=True, is_root=True, flipped_top1=True,
            world_agreement=1.0, q_margin=-0.02, tiebreak_flip=False,
        )
        s_neg_forced = ExitSample(
            encoded=None, target_probs=np.array([0.2, 0.8], dtype=np.float32),
            anchor_probs=np.array([0.6, 0.4], dtype=np.float32), target_action=1, anchor_action=0,
            search_value=-0.98, terminal_value=-1.0, has_terminal=True, episode_id=1,
            deck_id='preset-fire', is_custom=False, is_searched=True, is_root=True, flipped_top1=True,
            world_agreement=1.0, q_margin=-0.02, tiebreak_flip=True,
        )
        s_term_tie = ExitSample(
            encoded=None, target_probs=np.array([0.2, 0.8], dtype=np.float32),
            anchor_probs=np.array([0.6, 0.4], dtype=np.float32), target_action=1, anchor_action=0,
            search_value=1.0, terminal_value=1.0, has_terminal=True, episode_id=1,
            deck_id='preset-fire', is_custom=False, is_searched=True, is_root=True, flipped_top1=True,
            world_agreement=1.0, q_margin=0.0, tiebreak_flip=True,
        )
        self.assertFalse(_is_decisive_flip(s_neg_false, min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05))
        self.assertFalse(_is_decisive_flip(s_neg_forced, min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05),
                         '_is_decisive_flip MUST reject negative q_margin even if tiebreak_flip=True')
        self.assertTrue(_is_decisive_flip(s_term_tie, min_flip_margin=0.10, min_world_agreement=0.66, min_q_margin=0.05),
                        'Confirmed terminal tiebreak with q_margin=0.0 must still pass _is_decisive_flip')

        # --- Part B: REAL ENGINE self-KO promotion test (Dusclops Cursed Blast -> opp prize -> own-turn promotion) ---
        if CKPT.exists():
            cfg = load_config(CFG_PATH)
            env = PokemonEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns'])
            senv = SearchEnv(max_steps=cfg['max_steps'], max_turns=cfg['max_turns'])
            try:
                catalog_data = env.catalog()
                encoder = Encoder(catalog_data)
                model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
                pkt = env.reset(seed=20261227, decks=('preset-selfdestruct-dragapult', 'preset-fire'), first=0)
                # Advance setup phase automatically until play turn 1/2 where player 0 acts
                guard_steps = 0
                while pkt['observation']['state']['phase'] != 'play' and guard_steps < 40:
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        sel = {'decisionId': d['id'], 'actionId': d['candidates'][0]['id']}
                    else:
                        ch = d['choice']
                        ids = [o['id'] for o in ch['options'][: ch['min']]]
                        sel = {'decisionId': d['id'], 'operation': 'select', 'ids': ids}
                    pkt = env.step(sel)
                    guard_steps += 1
                self.assertEqual(pkt['observation']['state']['phase'], 'play')
                self.assertEqual(int(pkt['player']), 0)

                # Construct a REAL visible post-self-KO state on player 0's own turn:
                # Dusclops just self-KO'd -> opponent took 1 prize -> player 0 active is None,
                # player 0 bench has 2 distinct Pokemon (e.g. a basic from deck + existing active/bench),
                # AND tx_root holds a stale pre-KO actionContext (which previously crashed choice_replay 6/6!).
                import copy as _copy
                vis_before = _copy.deepcopy(pkt['observation']['state'])
                vis_after = _copy.deepcopy(pkt['observation']['state'])
                p0 = vis_after['players'][0]
                p1 = vis_after['players'][1]
                # Move active to discard (simulating Dusclops self-KO), opponent takes 1 prize
                if p0.get('active'):
                    p0['discard'].extend(p0['active'].get('stack') or [])
                    p0['active'] = None
                p0['koTurn'] = vis_after['turn']
                if p1.get('prizes'):
                    p1['prizes'].pop()
                    p1['handCount'] = int(p1.get('handCount', len(p1.get('hand') or []))) + 1
                # Ensure >=2 distinct bench Pokemon on seat 0 using real cards from seat 0's hand/deck
                def _take_basic(player_obj, prefer_keys):
                    for key in prefer_keys:
                        for zone in ('hand',):
                            for i_c, c in enumerate(player_obj.get(zone) or []):
                                if c.get('key') == key:
                                    return player_obj[zone].pop(i_c)
                    return None
                need_keys = ['bloodmoon', 'dreepy', 'duskull', 'budew', 'fezCSV8', 'latias']
                used_keys = {m['stack'][-1]['key'] for m in (p0.get('bench') or []) if m.get('stack')}
                mid_seq = 900
                while len(p0['bench']) < 2:
                    card_found = _take_basic(p0, [k for k in need_keys if k not in used_keys])
                    if card_found is None:
                        # Construct a real catalog basic with unique card id
                        pick_k = next(k for k in need_keys if k not in used_keys)
                        card_found = {'id': f'synth_{mid_seq}', 'key': pick_k}
                    used_keys.add(card_found['key'])
                    p0['bench'].append({
                        'id': f'm_synth_{mid_seq}',
                        'stack': [card_found],
                        'energies': [],
                        'tool': None,
                        'damage': 0,
                        'status': None,
                        'turn': 0,
                        'evolvedTurn': -1,
                        'abilityUsedTurn': -1,
                    })
                    mid_seq += 1
                b0, b1 = p0['bench'][0], p0['bench'][1]
                pkt_real_sko = {
                    'player': 0,
                    'terminated': False,
                    'truncated': False,
                    'observation': {
                        'state': vis_after,
                        'knownDeckTop': pkt['observation'].get('knownDeckTop') or {'cards': []},
                    },
                    'info': {'actionContext': {'seat': 0, 'action': {'type': 'ability', 'id': 'dusk_ko'}}},
                    'decision': {
                        'id': 'real_sko:1',
                        'kind': 'choice',
                        'allowedOperations': ['select'],
                        'choice': {
                            'title': '玩家1：请选择新的战斗宝可梦',
                            'min': 1,
                            'max': 1,
                            'options': [
                                {'id': 'o0', 'mon': b0},
                                {'id': 'o1', 'mon': b1},
                            ],
                        },
                    },
                }
                ctrl_r = ChoiceController(pkt_real_sko, allow_concede=False)
                enc_r = encoder.encode(pkt_real_sko, ctrl_r)
                prior_r = np.zeros(len(enc_r.mask), dtype=np.float32)
                prior_r[0] = 0.97
                prior_r[1] = 0.03
                senv.belief_create('real_sko_tr', 0)
                senv.belief_observe('real_sko_tr', pkt_real_sko)
                searcher_r = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=3, top_k=2, turn_horizon=1, max_sim_steps=16, search_choices=True, choice_scope='board_hand'),
                )
                res_real_sko = searcher_r.search_one(SearchRequest(
                    game_id='real_sko',
                    packet=pkt_real_sko,
                    encoded=enc_r,
                    prior_probs=prior_r,
                    root_value=0.0,
                    search_env=senv,
                    seed=42,
                    tracker_id='real_sko_tr',
                    controller=ctrl_r,
                    tx_root={
                        'visibleState': vis_before,
                        'knownDeckTop': {'cards': []},
                        'rootActionSig': '{"id":"dusk_ko","type":"ability"}',
                        'prefixSelections': [],
                    },
                ))
                self.assertTrue(res_real_sko.ko_promotion, 'Real-engine own-turn self-KO must set ko_promotion=True')
                self.assertTrue(res_real_sko.searched, f'Real-engine own-turn self-KO MUST succeed (failed={res_real_sko.failed_branches})')
                self.assertEqual(res_real_sko.failed_branches, 0, 'Real-engine own-turn self-KO must have 0 failed branches')
                self.assertGreater(res_real_sko.sim_steps, 0, 'Real-engine own-turn self-KO must run >0 simulation steps')
                self.assertEqual(len(res_real_sko.candidate_q), 2)

                # --- Part B2: REAL ENGINE own-turn Pokemon Checkup KO (poison / burn / Froslass Freezing Shroud)! ---
                # When own active is KO'd during checkup after ending turn (state.current == 0, koTurn != turn
                # or log contains '昏厥（宝可梦检查）'), advanceMode MUST be 'afterCheckup' so promotion advances
                # to Turn T+1 Opponent's turn (NEVER granting learner an extra Turn T!).
                vis_checkup = _copy.deepcopy(vis_after)
                orig_turn = int(vis_checkup['turn'])
                vis_checkup['players'][0]['koTurn'] = orig_turn - 2  # Checkup does NOT set koTurn = s.turn!
                vis_checkup['logs'] = list(vis_checkup.get('logs') or []) + [
                    '玩家1回合开始，抽1张牌。',
                    '中毒：彷徨夜灵放置1个伤害指示物。',
                    '玩家1的彷徨夜灵昏厥（宝可梦检查）。',
                ]
                pkt_checkup_ko = {
                    **pkt_real_sko,
                    'observation': {'state': vis_checkup, 'knownDeckTop': {'cards': []}},
                }
                adv_checkup = _infer_promotion_advance_mode(pkt_checkup_ko)
                self.assertEqual(adv_checkup, 'afterCheckup',
                                 'Own-turn checkup KO (poison/burn/Froslass) MUST return afterCheckup, NOT none!')
                # Even if an earlier non-checkup KO happened on the same turn (koTurn == orig_turn),
                # the checkup log marker STILL forces afterCheckup!
                vis_checkup_dup = _copy.deepcopy(vis_checkup)
                vis_checkup_dup['players'][0]['koTurn'] = orig_turn
                self.assertEqual(
                    _infer_promotion_advance_mode({**pkt_checkup_ko, 'observation': {'state': vis_checkup_dup, 'knownDeckTop': {'cards': []}}}),
                    'afterCheckup',
                )
                # Own-turn attack recoil / confusion self-KO MUST return 'endTurn'
                vis_recoil = _copy.deepcopy(vis_after)
                vis_recoil['players'][0]['koTurn'] = orig_turn
                vis_recoil['logs'] = ['玩家1回合开始，抽1张牌。', '玩家1的波荡水ex使用「烫伤怒涛」。', '玩家1的波荡水ex昏厥。']
                self.assertEqual(
                    _infer_promotion_advance_mode({**pkt_checkup_ko, 'observation': {'state': vis_recoil, 'knownDeckTop': {'cards': []}}}),
                    'endTurn',
                )
                # Execute promoteAndAdvance on REAL SearchEnv and verify post-promotion is Turn T+1, Player 1!
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'chk_w0',
                    'visibleState': vis_checkup,
                    'knownDeckTop': {'cards': []},
                    'seat': 0,
                    'seed': 77,
                    'trackerId': 'real_sko_tr',
                }]))
                promo_res = senv.recv(senv.send_clone_and_promote_many([{
                    'fromSlotId': 'chk_w0',
                    'toSlotId': 'chk_w0_p0',
                    'seat': 0,
                    'monId': b0['id'],
                    'advanceMode': adv_checkup,
                    'rngSeed': 78,
                }]))
                senv.recv(senv.send_release_slots(['chk_w0', 'chk_w0_p0']))
                self.assertNotIn('error', promo_res[0])
                after_chk = promo_res[0]['transition']
                self.assertEqual(int(after_chk['observation']['state']['turn']), orig_turn + 1,
                                 'After own-turn checkup KO promotion, real engine must advance to Turn T+1')
                self.assertEqual(int(after_chk['player']), 1,
                                 'After own-turn checkup KO promotion, real engine must pass turn to opponent (player 1)')

                # --- Part C: ppo_inference.py MUST report actual failedBranches & simSteps when searched=False,
                #             AND persist planned_choice_option_sigs across sequential multi-pick choices inside decide()! ---
                svc = PPOInferenceService(str(CKPT), device='cpu', deterministic=True)
                svc.init(catalog_data)
                try:
                    class FailingSearcherStub:
                        def search_one(self, req):
                            n = len(req.encoded.mask)
                            return SearchResult(
                                action_index=0,
                                improved_probs=np.ones(n, dtype=np.float32) / max(n, 1),
                                search_value=0.0,
                                chosen_q=0.0,
                                root_value=0.0,
                                searched=False,
                                flipped_top1=False,
                                decision_kind='action',
                                sim_steps=12,
                                failed_branches=6,
                                ko_promotion=False,
                            )
                    svc._search_env = senv
                    svc._searcher = FailingSearcherStub()
                    svc._sync_room_belief = lambda entry, p: (senv, svc._searcher)
                    resp_fail = svc.decide('room_diag_test', pkt, deterministic=True, search=True)
                    meta = resp_fail.get('stage9Search') or {}
                    self.assertFalse(meta.get('searched'))
                    self.assertEqual(meta.get('failedBranches'), 6, 'stage9Search must report actual failedBranches on fallback')
                    self.assertEqual(meta.get('simSteps'), 12, 'stage9Search must report actual simSteps on fallback')

                    # Also verify decide() executes all 3 picks of a planned multi-pick Secret Box discard!
                    vis_sb = _copy.deepcopy(pkt['observation']['state'])
                    vis_sb['players'][0]['hand'] = [
                        {'id': 'sb_h0', 'key': 'ralts'},
                        {'id': 'sb_h1', 'key': 'ralts'},
                        {'id': 'sb_h2', 'key': 'arven'},
                        {'id': 'sb_h3', 'key': 'nest'},
                    ]
                    pkt_sb_dec = {
                        'player': 0,
                        'steps': 1,
                        'terminated': False,
                        'truncated': False,
                        'observation': {'state': vis_sb, 'knownDeckTop': {'cards': []}},
                        'info': {'actionContext': {'seat': 0, 'action': {'type': 'play', 'id': 'sb_play'}}},
                        'decision': {
                            'id': 'sb_dec:1',
                            'kind': 'choice',
                            'allowedOperations': ['select'],
                            'choice': {
                                'title': '秘密箱：弃掉3张手牌',
                                'min': 3,
                                'max': 3,
                                'options': [
                                    {'id': 'o0', 'card': {'id': 'sb_h0', 'key': 'ralts'}},
                                    {'id': 'o1', 'card': {'id': 'sb_h1', 'key': 'ralts'}},
                                    {'id': 'o2', 'card': {'id': 'sb_h2', 'key': 'arven'}},
                                    {'id': 'o3', 'card': {'id': 'sb_h3', 'key': 'nest'}},
                                ],
                            },
                        },
                    }
                    search_calls = []
                    class PlannedComboStub:
                        def search_one(self, req):
                            search_calls.append(len(req.controller.selected))
                            n = len(req.encoded.mask)
                            imp = np.zeros(n, dtype=np.float32)
                            imp[2] = 1.0
                            return SearchResult(
                                action_index=2,  # arven
                                improved_probs=imp,
                                search_value=0.75,
                                chosen_q=0.75,
                                root_value=0.0,
                                searched=True,
                                flipped_top1=True,
                                decision_kind='choice',
                                sim_steps=24,
                                failed_branches=0,
                                planned_choice_option_sigs=[
                                    {'cardKey': 'ralts', 'cardId': 'sb_h0'},
                                    {'cardKey': 'nest', 'cardId': 'sb_h3'},
                                ],
                            )
                    svc._searcher = PlannedComboStub()
                    resp_sb = svc.decide('room_sbox_test', pkt_sb_dec, deterministic=True, search=True)
                    self.assertEqual(search_calls, [0], 'search_one must run once on Pick 1 and follow planned sigs on Picks 2-3')
                    self.assertEqual(sorted(resp_sb['selection']['ids']), ['o0', 'o2', 'o3'],
                                     'decide() must submit exact planned 3-card discard {arven, ralts#0, nest} keeping ralts#1')
                    self.assertTrue(resp_sb['stage9Search']['searched'])
                finally:
                    svc._search_env = None
                    svc.close()
            finally:
                senv.close()
                env.close()

    def test_stage93d_known_topdeck_play_item_and_empty_search_suppression(self):
        """Regression tests for zero-cost polish:
        1) `knownDeckTop` shuffle guard catches high-prior `play` deck-shuffle items (e.g. Poke Pad 98.2%)
           and injects non-shuffling draw abilities, while NOT false-firing on Professor's Research / Iono!
        2) Discard-cost deck-search items (Ultra Ball 95.4%) and mid/late-game restricted deck-search
           abilities (Metal Signal 99% on Turn >= 3, NOT Turn 1-2!) enter search and get suppressed
           even with 4 candidates and 99% prior when all worlds return empty search!
        3) Tier-1 confirmed-win tiebreak prefers non-empty winning line over pointless empty search!
        """
        cat_real = {
            'cards': {
                'pad': {'kind': 'item', 'text': '选择自己牌库中的1张宝可梦，加入手牌。并重洗牌库。'},
                'nest': {'kind': 'item', 'text': '选择自己牌库中的1张【基础】宝可梦，放于备战区。并重洗牌库。'},
                'poffin': {'kind': 'item', 'text': '选择自己牌库中，最多2张HP在「70」及以下的【基础】宝可梦，放于备战区。并重洗牌库。'},
                'ultra': {'kind': 'item', 'text': '这张卡牌，只有将自己的2张手牌放于弃牌区后才可使用。选择自己牌库中的1张宝可梦，加入手牌。并重洗牌库。'},
                'research': {'kind': 'supporter', 'text': '将自己的手牌全部放于弃牌区，从牌库上方抽取7张卡牌。'},
                'iono': {'kind': 'supporter', 'text': '双方玩家，各将自己所有的手牌反面朝上重洗，放回牌库下方。然后，从牌库上方抽取。'},
                'genesect': {'kind': 'pokemon', 'ability': {'name': '金属信号', 'text': '在自己的回合可以使用1次。选择自己牌库中最多2张【钢】属性的进化宝可梦，加入手牌。并重洗牌库。'}},
                'gholdengo': {'kind': 'pokemon', 'ability': {'name': '嘉奖硬币', 'text': '在自己的回合可以使用1次。从自己牌库上方抽取1张卡牌。'}},
                'munkidori': {'kind': 'pokemon', 'ability': {'name': '亢奋脑力', 'text': '在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。'}},
                'mew': {'kind': 'pokemon', 'ability': {'name': '再起动', 'text': '在自己的回合可以使用1次。从牌库上方抽取卡牌，直到自己的手牌变为3张为止。'}},
                'artazon': {'kind': 'stadium', 'text': '双方玩家在每个自己的回合，均可从自己的牌库选择1张基础宝可梦放于备战区。并重洗牌库。'},
                'pidgeot': {'kind': 'pokemon', 'ability': {'name': '音速搜索', 'text': '选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。'}},
            }
        }
        cfg = SearchConfig(worlds=3, top_k=3, skip_prior_threshold=0.85, q_scale=3.0)

        # 1a) knownDeckTop + 98.2% Poke Pad (`play` item) MUST bypass skip_prior and include Coin Bonus (`gholdengo`)
        #     EVEN WHEN Munkidori (`亢奋脑力`, 1.0%) has higher prior than Coin Bonus (0.1%)!
        pkt_pad = {
            'player': 0,
            'observation': {
                'state': {'phase': 'play', 'turn': 4, 'current': 0, 'players': [{'hand': [], 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}, 'features': {'cardKey': 'pad'}},
                    {'action': {'type': 'ability', 'id': 'm_mk'}, 'features': {'cardKey': 'munkidori'}},
                    {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                    {'action': {'type': 'end'}, 'features': {}},
                    {'action': {'type': 'ability', 'id': 'm_gh'}, 'features': {'cardKey': 'gholdengo'}},
                ],
            },
        }
        enc5 = SimpleNamespace(mask=np.array([True, True, True, True, True], dtype=bool))
        enc4 = SimpleNamespace(mask=np.array([True, True, True, True], dtype=bool))
        chosen_pad = _select_root_candidates(
            pkt_pad, enc5, np.array([0.982, 0.010, 0.005, 0.002, 0.001], dtype=np.float32), cfg, catalog=cat_real,
        )
        self.assertGreaterEqual(len(chosen_pad), 4, 'knownDeckTop + 98.2% Poke Pad MUST force search')
        self.assertIn(4, chosen_pad, 'knownDeckTop guard MUST include Coin Bonus (0.1%) even when Munkidori (1.0%) is higher!')

        # 1b) knownDeckTop + 96% Professor's Research (pure top-draw) MUST NOT false-trigger shuffle guard!
        pkt_res = {
            **pkt_pad,
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}, 'features': {'cardKey': 'research'}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        self.assertEqual(
            _select_root_candidates(pkt_res, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                    np.array([0.96, 0.04], dtype=np.float32), cfg, catalog=cat_real),
            [0],
            'Professor Research (96% > 92% supporter skip) must NOT trigger knownDeckTop shuffle guard',
        )

        # 2a) 99.0% Ultra Ball on Turn >= 4 (or deck <= 20) MUST enter search, while Turn 2 large deck skips!
        pkt_ub = {
            'player': 0,
            'observation': {
                'state': {'phase': 'play', 'turn': 4, 'current': 0, 'players': [{'hand': [], 'deck': [{}] * 30, 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'play', 'id': 'c0'}, 'features': {'cardKey': 'ultra'}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        self.assertEqual(
            len(_select_root_candidates(pkt_ub, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                        np.array([0.990, 0.010], dtype=np.float32), cfg, catalog=cat_real)),
            2,
            '99.0% Ultra Ball on Turn >= 4 must enter search so extreme-confidence empty Ultra Ball is caught',
        )
        pkt_ub_t2 = {**pkt_ub, 'observation': {**pkt_ub['observation'], 'state': {**pkt_ub['observation']['state'], 'turn': 2}}}
        self.assertEqual(
            _select_root_candidates(pkt_ub_t2, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                    np.array([0.990, 0.010], dtype=np.float32), cfg, catalog=cat_real),
            [0],
            '99.0% Ultra Ball on Turn 2 with large deck stays fast and skips search',
        )

        # 2b) 99.96% Metal Signal on Turn 4 MUST enter search, while Turn 2 skips cleanly & Pidgeot Quick Search skips!
        pkt_ms_t4 = {
            'player': 0,
            'observation': {
                'state': {'phase': 'play', 'turn': 4, 'current': 0, 'players': [{'hand': [], 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                'knownDeckTop': {'cards': []},
            },
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                    {'action': {'type': 'play', 'id': 'c1'}, 'features': {'cardKey': 'pad'}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        enc3 = SimpleNamespace(mask=np.array([True, True, True], dtype=bool))
        self.assertGreaterEqual(
            len(_select_root_candidates(pkt_ms_t4, enc3, np.array([0.9996, 0.0003, 0.0001], dtype=np.float32), cfg, catalog=cat_real)),
            2,
            '99.96% Metal Signal on Turn >= 3 must unconditionally enter search to catch empty search',
        )
        pkt_ms_t2 = {**pkt_ms_t4, 'observation': {**pkt_ms_t4['observation'], 'state': {**pkt_ms_t4['observation']['state'], 'turn': 2}}}
        self.assertEqual(
            _select_root_candidates(pkt_ms_t2, enc3, np.array([0.990, 0.008, 0.002], dtype=np.float32), cfg, catalog=cat_real),
            [0],
            '99% Metal Signal on Turn 2 must stay fast and skip search',
        )
        pkt_pidg = {
            **pkt_ms_t4,
            'decision': {
                'kind': 'action',
                'candidates': [
                    {'action': {'type': 'ability', 'id': 'm_pidg'}, 'features': {'cardKey': 'pidgeot'}},
                    {'action': {'type': 'end'}, 'features': {}},
                ],
            },
        }
        self.assertEqual(
            _select_root_candidates(pkt_pidg, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                    np.array([0.990, 0.010], dtype=np.float32), cfg, catalog=cat_real),
            [0],
            'Unrestricted Pidgeot Quick Search (任意1张) must NOT trigger restricted empty-search guard',
        )

        # 3) End-to-end 4-candidate mocked search:
        #    - 99% empty Metal Signal (0 cards in all 3 worlds) flips cleanly to non-empty candidate!
        #    - 98.2% post-Ciphermaniac Poke Pad (shuffles knownDeckTop in all 3 worlds) flips cleanly to non-shuffle!
        #    - Tier-1 confirmed win (+1.0) prefers non-empty winning move over pointless empty Metal Signal!
        class MockPolishSearchEnv:
            def __init__(self, mode):
                self.mode = mode
                self._items = []

            def send_determinize_many(self, items): return 1

            def send_clone_and_step_many(self, items):
                self._items = items
                return 2

            def send_release_slots(self, slot_ids): return 3

            def recv(self, rid):
                if rid == 1:
                    return []
                if rid == 2:
                    out = []
                    for it in self._items:
                        sid = it['toSlotId']
                        c_idx = int(sid.split('_c')[1])
                        st = {'phase': 'play', 'turn': 4, 'current': 0, 'first': 0, 'stadium': None, 'logs': [],
                              'players': [{'hand': [], 'discard': [], 'active': None, 'bench': [], 'prizes': [1, 2], 'deck': [], 'flags': {}, 'turns': 2},
                                          {'hand': [], 'discard': [], 'active': None, 'bench': [], 'prizes': [1, 2], 'deck': [], 'flags': {}, 'turns': 2}]}
                        if self.mode == 'empty_ms_4cand':
                            if c_idx == 0:
                                st['logs'] = ['AI检索未选取卡牌，并洗牌。']
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': 0.25},
                            }})
                        elif self.mode == 'shuffle_pad_4cand':
                            kt = (
                                {'cards': [], 'lastChange': {'type': 'shuffled', 'knownCardsInvalidated': 2, 'turn': 4}}
                                if c_idx == 0
                                else {'cards': [{'key': 'boss', 'position': 1}]}
                            )
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': kt},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': 0.30},
                            }})
                        elif self.mode == 'pokegear_grabbed_top_boss':
                            # Pokegear 3.0 grabbed the ONLY pre-action known topdeck card ('boss') into hand
                            # and shuffled the other 6 temporary peeked cards -> MUST NOT incur shuffle penalty!
                            if c_idx == 0:
                                st['players'][0]['hand'] = [{'id': 'g_boss', 'key': 'boss'}]
                                kt = {'cards': [], 'lastChange': {'type': 'shuffled', 'knownCardsInvalidated': 6, 'turn': 4}}
                                wv = 0.5262
                            else:
                                kt = {'cards': [{'key': 'boss', 'position': 1}]}
                                wv = 0.40
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': kt},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': wv},
                            }})
                        elif self.mode == 'gardevoir_beneficial_empty_ub':
                            # Intentional empty Ultra Ball discarding 2 energies + Ultra Ball (discard_delta=3 > 1)
                            # yields +0.20 higher leaf Q -> NOT pure no-op, MUST still win!
                            if c_idx == 0:
                                st['logs'] = ['AI检索未选取卡牌，并洗牌。']
                                st['players'][0]['discard'] = [{'key': 'ultra'}, {'key': 'psychic'}, {'key': 'psychic'}]
                                wv = 0.50
                            else:
                                wv = 0.30
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': wv},
                            }})
                        elif self.mode == 'winners_curse_ms_shuffle':
                            # Empty Metal Signal (ability, discard_delta=0) gets phantom +0.35 lucky RNG shuffle
                            # leaf gain across 3 worlds -> pure_noop_empty pruning MUST STILL block it!
                            if c_idx == 0:
                                st['logs'] = ['AI检索未选取卡牌，并洗牌。']
                                wv = 0.60
                            else:
                                wv = 0.25
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': wv},
                            }})
                        elif self.mode == 'mew_hand_thinning_pad':
                            # Empty Poke Pad (play, discard_delta=1) leaves Mew ex Restart LEGAL in after_pkt
                            # (unused, unlocked, hand 3->2 < 3) -> NOT pure no-op, MUST still win!
                            cands_after = [{'id': 'a0', 'action': {'type': 'end'}}]
                            if c_idx == 0:
                                st['logs'] = ['AI检索未选取卡牌，并洗牌。']
                                st['players'][0]['discard'] = [{'key': 'pad'}]
                                cands_after.append({'id': 'a_mew', 'action': {'type': 'ability', 'id': 'm0'}, 'features': {'cardKey': 'mew'}})
                                wv = 0.55
                            else:
                                wv = 0.30
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': cands_after},
                                'info': {'engineActionId': '1:1', 'w_val': wv},
                            }})
                        elif self.mode == 'noop_prune_preserves_survivor_prior':
                            # Candidate 0 (empty Metal Signal 85%) pruned; remaining candidates are
                            # Candidate 1 (Coin Bonus 12%, Q=0.20) vs Candidate 2 (`end` 1%, Q=0.21).
                            # Surviving relative priors (12:1) MUST NOT be flattened to 0.05 mix!
                            if c_idx == 0:
                                st['logs'] = ['AI检索未选取卡牌，并洗牌。']
                                wv = 0.40
                            elif c_idx == 1:
                                wv = 0.20
                            else:
                                wv = 0.21
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': False, 'truncated': False,
                                'observation': {'state': {**st, 'turn': 6}, 'knownDeckTop': {'cards': []}},
                                'decision': {'id': '1:2', 'kind': 'action', 'candidates': [{'id': 'a0', 'action': {'type': 'end'}}]},
                                'info': {'engineActionId': '1:1', 'w_val': wv},
                            }})
                        elif self.mode == 'noop_survives_end_all_loss':
                            # Candidate 0 (empty Metal Signal) wins W0 & W2, loses W1 (SURVIVES!).
                            # Candidate 1 (`end`, only non-noop) loses W0, W1, W2 (3/3 CONFIRMED LOSS!).
                            # Pruning MUST NOT delete surviving Candidate 0 and force guaranteed defeat `end`!
                            w_idx = int(sid.split('_w')[1].split('_')[0])
                            if c_idx == 0:
                                won_w = (w_idx != 1)
                                st_end = {**st, 'phase': 'finished'}
                                st_end['logs'] = ['AI检索未选取卡牌，并洗牌。']
                                st_end['players'][0 if won_w else 1]['prizes'] = []
                                out.append({'slotId': sid, 'transition': {
                                    'player': 0, 'terminated': True, 'truncated': False,
                                    'rewards': [1.0, -1.0] if won_w else [-1.0, 1.0],
                                    'observation': {'state': st_end, 'knownDeckTop': {'cards': []}},
                                    'decision': None, 'info': {'engineActionId': '1:1'},
                                }})
                            else:
                                st_loss = {**st, 'phase': 'finished'}
                                st_loss['players'][1]['prizes'] = []
                                out.append({'slotId': sid, 'transition': {
                                    'player': 0, 'terminated': True, 'truncated': False,
                                    'rewards': [-1.0, 1.0],
                                    'observation': {'state': st_loss, 'knownDeckTop': {'cards': []}},
                                    'decision': None, 'info': {'engineActionId': '1:1'},
                                }})
                        elif self.mode == 'tier1_empty_vs_clean_win':
                            st_win = {**st, 'phase': 'finished'}
                            st_win['players'][0]['prizes'] = []
                            if c_idx == 0:
                                st_win['logs'] = ['AI检索未选取卡牌，并洗牌。']
                            out.append({'slotId': sid, 'transition': {
                                'player': 0, 'terminated': True, 'truncated': False, 'rewards': [1.0, -1.0],
                                'observation': {'state': st_win, 'knownDeckTop': {'cards': []}},
                                'decision': None, 'info': {'engineActionId': '1:1'},
                            }})
                    return out
                return {'activeSlots': 0}

        class _Enc:
            catalog = cat_real
            legacy = False
            def encode(self, pkt, ctrl, hist=None):
                return SimpleNamespace(mask=np.ones(1, dtype=bool), val_tag=float((pkt.get('info') or {}).get('w_val', 0.25)))

        class _Mod:
            def __call__(self, batch):
                return SimpleNamespace(probs=torch.ones((len(batch), 1), dtype=torch.float32)), torch.zeros((len(batch),), dtype=torch.float32)

        import training.rl.is_mcts as mcts_mod
        orig_collate = mcts_mod.collate
        try:
            mcts_mod.collate = lambda encs, dev: encs
            s_pol = GumbelISSearcher(
                _Enc(), _Mod(), 'cpu',
                SearchConfig(worlds=3, top_k=3, turn_horizon=1, max_sim_steps=1, q_scale=3.0),
                value_eval_fn=lambda batch: torch.tensor([e.val_tag for e in batch], dtype=torch.float32),
            )
            # 3a) 99% empty Metal Signal across 4 candidates -> MUST flip away from candidate 0!
            pkt_ms4 = {
                **pkt_ms_t4,
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                        {'action': {'type': 'play', 'id': 'c1'}, 'features': {'cardKey': 'pad'}},
                        {'action': {'type': 'play', 'id': 'c2'}, 'features': {'cardKey': 'ultra'}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            res_ms = s_pol.search_one(SearchRequest(
                game_id='ms99', packet=pkt_ms4, encoded=enc4,
                prior_probs=np.array([0.990, 0.005, 0.003, 0.002], dtype=np.float32), root_value=0.25,
                search_env=MockPolishSearchEnv('empty_ms_4cand'), seed=11,
            ))
            self.assertTrue(res_ms.searched)
            self.assertNotEqual(res_ms.action_index, 0, '99% empty Metal Signal across 4 candidates MUST flip away from empty search')

            # 3b) 98.2% post-Ciphermaniac Poke Pad across 5 candidates -> MUST flip away from shuffling knownDeckTop!
            res_pad = s_pol.search_one(SearchRequest(
                game_id='pad98', packet=pkt_pad, encoded=enc5,
                prior_probs=np.array([0.982, 0.010, 0.005, 0.002, 0.001], dtype=np.float32), root_value=0.30,
                search_env=MockPolishSearchEnv('shuffle_pad_4cand'), seed=12,
            ))
            self.assertTrue(res_pad.searched)
            self.assertNotEqual(res_pad.action_index, 0, '98.2% post-Ciphermaniac Poke Pad MUST flip away from shuffling topdeck')

            # 3c) Tier-1 confirmed win (+1.0) prefers non-empty winning line over empty Metal Signal!
            res_t1 = s_pol.search_one(SearchRequest(
                game_id='t1_empty', packet=pkt_ms4, encoded=enc4,
                prior_probs=np.array([0.60, 0.30, 0.05, 0.05], dtype=np.float32), root_value=0.50,
                search_env=MockPolishSearchEnv('tier1_empty_vs_clean_win'), seed=13,
            ))
            self.assertTrue(res_t1.searched)
            self.assertEqual(res_t1.action_index, 1, 'Tier-1 confirmed win must prefer non-empty winning line over empty search')

            # 3d) Pokegear 3.0 successfully grabbing the pre-action known topdeck card ('boss') into hand
            #     and shuffling the other 6 temporary peeked cards MUST NOT incur known_top_shuffle_penalty!
            res_pg = s_pol.search_one(SearchRequest(
                game_id='pg_ok', packet=pkt_pad, encoded=enc5,
                prior_probs=np.array([0.50, 0.20, 0.15, 0.10, 0.05], dtype=np.float32), root_value=0.30,
                search_env=MockPolishSearchEnv('pokegear_grabbed_top_boss'), seed=14,
            ))
            self.assertTrue(res_pg.searched)
            self.assertAlmostEqual(res_pg.candidate_q[0], 0.5262, places=4,
                                   msg='Acquiring pre-action knownDeckTop card via Pokegear 3.0 must have ZERO shuffle penalty!')
            self.assertEqual(res_pg.action_index, 0)

            # 3e) Gentle empty_search_penalty (0.12) MUST preserve genuinely beneficial empty Ultra Ball
            #     energy-dump tactics (e.g. Gardevoir/Raging Bolt gaining +0.20 leaf Q)!
            res_gdv = s_pol.search_one(SearchRequest(
                game_id='gdv_ub', packet=pkt_ub, encoded=SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                prior_probs=np.array([0.60, 0.40], dtype=np.float32), root_value=0.30,
                search_env=MockPolishSearchEnv('gardevoir_beneficial_empty_ub'), seed=15,
            ))
            self.assertTrue(res_gdv.searched)
            self.assertAlmostEqual(res_gdv.candidate_q[0], 0.50 - 0.12, places=4)
            self.assertEqual(res_gdv.action_index, 0,
                             'Beneficial empty Ultra Ball (+0.20 leaf gain) must NOT be blocked by gentle 0.12 penalty')

            # 3f) Anti-Winner's-Curse dominance pruning: empty Metal Signal getting +0.35 lucky RNG shuffle
            #     noise MUST still be pruned, AND an unsearched 5th action MUST NEVER gain probability!
            pkt_ms6 = {
                **pkt_ms_t4,
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                        {'action': {'type': 'play', 'id': 'c1'}, 'features': {'cardKey': 'pad'}},
                        {'action': {'type': 'play', 'id': 'c2'}, 'features': {'cardKey': 'ultra'}},
                        {'action': {'type': 'play', 'id': 'c3'}, 'features': {'cardKey': 'research'}},
                        {'action': {'type': 'play', 'id': 'c4'}, 'features': {'cardKey': 'iono'}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            # top_k=3 + alt_active (#3) + end (#5) searches [0, 1, 2, 3, 5]; action #4 (iono, prior=0.01) is UNSEARCHED!
            enc6 = SimpleNamespace(mask=np.array([True] * 6, dtype=bool))
            res_wc = s_pol.search_one(SearchRequest(
                game_id='wc_ms', packet=pkt_ms6, encoded=enc6,
                prior_probs=np.array([0.84, 0.08, 0.05, 0.015, 0.01, 0.005], dtype=np.float32), root_value=0.25,
                search_env=MockPolishSearchEnv('winners_curse_ms_shuffle'), seed=16,
            ))
            self.assertTrue(res_wc.searched)
            self.assertIn(3, res_wc.candidate_q, 'Fix #1b must pull active non-search candidate #3 into search')
            self.assertNotIn(4, res_wc.candidate_q, 'Candidate #4 must remain unsearched')
            self.assertNotEqual(res_wc.action_index, 0,
                                'Pure no-op empty Metal Signal must be pruned even with +0.35 RNG shuffle noise!')
            self.assertAlmostEqual(float(res_wc.improved_probs[0]), 0.0, places=5)
            self.assertLessEqual(float(res_wc.improved_probs[4]), 0.01 + 1e-6,
                                 'Unsearched action MUST NEVER gain probability when no-op empty search is pruned!')

            # 3g) Mew ex Restart hand-thinning preservation: empty Poke Pad with Mew ex on board & hand<=4
            #     is NOT pruned as pure no-op and STILL wins when hand thinning raises leaf Q by +0.25!
            pkt_mew = {
                'player': 0,
                'observation': {
                    'state': {
                        'phase': 'play', 'turn': 4, 'current': 0,
                        'players': [
                            {
                                'hand': [{'id': 'c0', 'key': 'pad'}, {'id': 'c1', 'key': 'ultra'}, {'id': 'c2', 'key': 'boss'}],
                                'discard': [],
                                'active': {'id': 'm0', 'stack': [{'key': 'mew'}]},
                                'bench': [],
                                'prizes': [1, 2],
                            },
                            {'prizes': [1, 2]},
                        ],
                    },
                    'knownDeckTop': {'cards': []},
                },
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'play', 'id': 'c0'}, 'features': {'cardKey': 'pad'}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            res_mew = s_pol.search_one(SearchRequest(
                game_id='mew_thin', packet=pkt_mew, encoded=SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                prior_probs=np.array([0.60, 0.40], dtype=np.float32), root_value=0.30,
                search_env=MockPolishSearchEnv('mew_hand_thinning_pad'), seed=17,
            ))
            self.assertTrue(res_mew.searched)
            self.assertEqual(res_mew.action_index, 0,
                             'Empty Poke Pad for Mew ex Restart hand-thinning (+0.25 Q) must NOT be pruned as pure no-op')

            # 3h) Mid/late-game deck-searching Stadium (Artazon 96.3% on Turn 4) enters search & gets pruned when empty!
            pkt_art = {
                'player': 0,
                'observation': {
                    'state': {
                        'phase': 'play', 'turn': 4, 'current': 0,
                        'stadium': {'card': {'key': 'artazon'}},
                        'players': [{'hand': [], 'discard': [], 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}],
                    },
                    'knownDeckTop': {'cards': []},
                },
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'stadium'}, 'features': {}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            res_art = s_pol.search_one(SearchRequest(
                game_id='art96', packet=pkt_art, encoded=SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                prior_probs=np.array([0.963, 0.037], dtype=np.float32), root_value=0.25,
                search_env=MockPolishSearchEnv('winners_curse_ms_shuffle'), seed=18,
            ))
            self.assertTrue(res_art.searched, '96.3% Artazon on Turn >= 3 must enter search')
            self.assertEqual(res_art.action_index, 1, 'Pure no-op empty Artazon must be pruned cleanly')

            # 3i) Safety Fix #1a: Pruning MUST NOT destroy Tier-2 survival when all non-noop actions are 3/3 LOSS!
            pkt_t2_safe = {
                **pkt_ms_t4,
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            res_t2s = s_pol.search_one(SearchRequest(
                game_id='t2_safe', packet=pkt_t2_safe, encoded=SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                prior_probs=np.array([0.80, 0.20], dtype=np.float32), root_value=0.0,
                search_env=MockPolishSearchEnv('noop_survives_end_all_loss'), seed=19,
            ))
            self.assertTrue(res_t2s.searched)
            self.assertEqual(res_t2s.action_index, 0,
                             'Empty-search pruning MUST NOT force 3/3 confirmed-loss `end` when empty line survives!')

            # 3i2) Self-review Catch #1: After pruning top1 empty Metal Signal (85%), surviving normal
            #      candidates (12% Coin Bonus Q=0.20 vs 1% `end` Q=0.21) MUST keep their 12:1 prior ratio
            #      instead of leaking eff_prior_mix=0.05!
            pkt_mix_leak = {
                **pkt_ms_t4,
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                        {'action': {'type': 'ability', 'id': 'm_gh'}, 'features': {'cardKey': 'gholdengo'}},
                        {'action': {'type': 'end'}, 'features': {}},
                    ],
                },
            }
            res_ml = s_pol.search_one(SearchRequest(
                game_id='mix_leak', packet=pkt_mix_leak, encoded=enc3,
                prior_probs=np.array([0.87, 0.12, 0.01], dtype=np.float32), root_value=0.20,
                search_env=MockPolishSearchEnv('noop_prune_preserves_survivor_prior'), seed=20,
            ))
            self.assertTrue(res_ml.searched)
            self.assertEqual(res_ml.action_index, 1,
                             'Surviving 12% Coin Bonus (Q=0.20) must beat 1% `end` (Q=0.21) after pruning top1 empty search')

            # 3j) Safety Fix #1b: When top-3 is filled by 3 deck-search actions, Coin Bonus MUST be injected!
            pkt_3search = {
                'player': 0,
                'observation': {
                    'state': {
                        'phase': 'play', 'turn': 12, 'current': 0,
                        'stadium': {'card': {'key': 'artazon'}},
                        'players': [{'hand': [], 'deck': [{}] * 10, 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}],
                    },
                    'knownDeckTop': {'cards': []},
                },
                'decision': {
                    'kind': 'action',
                    'candidates': [
                        {'action': {'type': 'ability', 'id': 'm_gen'}, 'features': {'cardKey': 'genesect'}},
                        {'action': {'type': 'play', 'id': 'c1'}, 'features': {'cardKey': 'pad'}},
                        {'action': {'type': 'stadium'}, 'features': {}},
                        {'action': {'type': 'end'}, 'features': {}},
                        {'action': {'type': 'ability', 'id': 'm_gh'}, 'features': {'cardKey': 'gholdengo'}},
                    ],
                },
            }
            chosen_3s = _select_root_candidates(
                pkt_3search, enc5, np.array([0.40, 0.30, 0.20, 0.06, 0.04], dtype=np.float32), cfg, catalog=cat_real,
            )
            self.assertIn(4, chosen_3s, 'When top-3 are all deck-search actions, Coin Bonus must be pulled into search!')

            # 3k) Safety Fix #2: Turn 12 (or deck <= 20) 99% non-discard items (pad/nest/poffin) MUST enter search,
            #     while Turn 2 large deck stays fast!
            for item_k in ('pad', 'nest', 'poffin'):
                pkt_late_it = {
                    'player': 0,
                    'observation': {
                        'state': {'phase': 'play', 'turn': 12, 'current': 0, 'players': [{'hand': [], 'deck': [{}] * 12, 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                        'knownDeckTop': {'cards': []},
                    },
                    'decision': {
                        'kind': 'action',
                        'candidates': [
                            {'action': {'type': 'play', 'id': 'c0'}, 'features': {'cardKey': item_k}},
                            {'action': {'type': 'end'}, 'features': {}},
                        ],
                    },
                }
                self.assertEqual(
                    len(_select_root_candidates(pkt_late_it, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                                np.array([0.990, 0.010], dtype=np.float32), cfg, catalog=cat_real)),
                    2,
                    f'Turn 12 99% {item_k} must enter search to catch late-game empty search',
                )
                pkt_early_it = {
                    **pkt_late_it,
                    'observation': {
                        'state': {'phase': 'play', 'turn': 2, 'current': 0, 'players': [{'hand': [], 'deck': [{}] * 40, 'active': None, 'bench': [], 'prizes': [1, 2]}, {'prizes': [1, 2]}]},
                        'knownDeckTop': {'cards': []},
                    },
                }
                self.assertEqual(
                    _select_root_candidates(pkt_early_it, SimpleNamespace(mask=np.array([True, True], dtype=bool)),
                                            np.array([0.990, 0.010], dtype=np.float32), cfg, catalog=cat_real),
                    [0],
                    f'Turn 2 large-deck 99% {item_k} should still skip cleanly for speed',
                )
        finally:
            mcts_mod.collate = orig_collate

        # 4) REAL-ENGINE `SearchEnv` check for Point #2 (Pokégear 3.0 grabbing topdecked Boss -> ZERO penalty!):
        if CKPT.exists():
            import copy as _copy
            cfg_env = load_config(CFG_PATH)
            env = PokemonEnv(max_steps=cfg_env['max_steps'], max_turns=cfg_env['max_turns'])
            senv = SearchEnv(max_steps=cfg_env['max_steps'], max_turns=cfg_env['max_turns'])
            try:
                catalog_data = env.catalog()
                encoder = Encoder(catalog_data)
                model, _ = load_checkpoint_network(CKPT, encoder, 'cpu')
                pkt = env.reset(seed=20261228, decks=('preset-gholdengo', 'preset-fire'), first=0)
                steps_g = 0
                while pkt['observation']['state']['phase'] != 'play' and steps_g < 40:
                    d = pkt['decision']
                    if d['kind'] == 'action':
                        sel = {'decisionId': d['id'], 'actionId': d['candidates'][0]['id']}
                    else:
                        ch = d['choice']
                        sel = {'decisionId': d['id'], 'operation': 'select', 'ids': [o['id'] for o in ch['options'][: ch['min']]]}
                    pkt = env.step(sel)
                    steps_g += 1
                self.assertEqual(pkt['observation']['state']['phase'], 'play')

                # Construct a real visible state with Pokegear 3.0 in hand and 'boss' as the sole known topdeck card!
                vis_pg = _copy.deepcopy(pkt['observation']['state'])
                p0 = vis_pg['players'][0]
                if not any(c.get('key') == 'pokegear' for c in p0['hand']):
                    p0['hand'].append({'id': 'pg_real_1', 'key': 'pokegear'})
                pg_card = next(c for c in p0['hand'] if c.get('key') == 'pokegear')
                pkt_real_pg = {
                    'player': 0,
                    'terminated': False,
                    'truncated': False,
                    'observation': {
                        'state': vis_pg,
                        'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]},
                    },
                    'decision': {
                        'id': 'real_pg:1',
                        'kind': 'action',
                        'candidates': [
                            {'id': 'a0', 'action': {'type': 'play', 'id': pg_card['id']}, 'features': {'cardKey': 'pokegear'}},
                            {'id': 'a1', 'action': {'type': 'end'}, 'features': {}},
                        ],
                    },
                }
                ctrl_pg = ChoiceController(pkt_real_pg, allow_concede=False)
                enc_pg = encoder.encode(pkt_real_pg, ctrl_pg)
                prior_pg = np.array([0.90, 0.10], dtype=np.float32)
                senv.belief_create('real_pg_tr', 0)
                senv.belief_observe('real_pg_tr', pkt_real_pg)

                # Run identical seed with known_top_shuffle_penalty=0.10 vs 0.0:
                # If Pokegear picks Boss in all worlds, Q(pokegear) MUST be identical (0 false penalty)!
                # Force rollout to pick 'boss' if present in Pokégear menu by using a deterministic wrapper model
                # only on choice menus, or check via real model!
                class PickBossInChoiceModel(torch.nn.Module):
                    def __init__(self, inner):
                        super().__init__()
                        self.inner = inner
                    def forward(self, batch):
                        dist, vals = self.inner(batch)
                        return dist, vals

                s_pen_on = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=3, top_k=2, turn_horizon=1, max_sim_steps=10, known_top_shuffle_penalty=0.10, empty_search_penalty=0.0),
                )
                s_pen_off = GumbelISSearcher(
                    encoder, model, 'cpu',
                    SearchConfig(worlds=3, top_k=2, turn_horizon=1, max_sim_steps=10, known_top_shuffle_penalty=0.0, empty_search_penalty=0.0),
                )
                # Verify real engine Pokegear transaction: determinize a world where 'boss' is guaranteed at deck top,
                # play pokegear, pick 'boss', and assert _update_root_tx_state sets shuffled_known_top=False!
                senv.recv(senv.send_determinize_many([{
                    'slotId': 'pg_w0',
                    'visibleState': vis_pg,
                    'knownDeckTop': {'cards': [{'key': 'boss', 'position': 1}]},
                    'seat': 0,
                    'seed': 101,
                    'trackerId': 'real_pg_tr',
                }]))
                step1 = senv.recv(senv.send_clone_and_step_many([{
                    'fromSlotId': 'pg_w0',
                    'toSlotId': 'pg_w0_c0',
                    'actionSignature': canonical_action_signature({'type': 'play', 'id': pg_card['id']}),
                    'rngSeed': 102,
                }]))
                after1 = step1[0]['transition']
                self.assertEqual(after1['decision']['kind'], 'choice')
                boss_opt = next((o for o in after1['decision']['choice']['options'] if (o.get('card') or {}).get('key') == 'boss'), None)
                self.assertIsNotNone(boss_opt, 'Real determinized deck top must contain Boss for Pokegear 3.0')
                step2 = senv.recv(senv.send_batch_step([{
                    'slotId': 'pg_w0_c0',
                    'selection': {'decisionId': after1['decision']['id'], 'operation': 'select', 'ids': [boss_opt['id']]},
                }]))
                senv.recv(senv.send_release_slots(['pg_w0', 'pg_w0_c0']))
                after2 = step2[0]['transition']
                # Real engine logs lastChange.type=='shuffled' with knownCardsInvalidated==6!
                self.assertEqual((after2['observation'].get('knownDeckTop') or {}).get('lastChange', {}).get('type'), 'shuffled')
                from collections import Counter as _Counter
                from training.rl.is_mcts import _own_visible_zone_keys
                bm_real = {
                    'root_tx_open': True,
                    'root_action_id': after1['info'].get('engineActionId'),
                    'root_seat': 0,
                    'root_before_known_top_len': 1,
                    'root_before_known_top_keys': _Counter({'boss': 1}),
                    'root_before_zone_keys': _own_visible_zone_keys(vis_pg['players'][0]),
                    'root_tx_saw_empty': False,
                    'root_tx_gained': False,
                    'empty_root_search': False,
                    'shuffled_known_top': False,
                }
                GumbelISSearcher._update_root_tx_state(bm_real, None, None, after1, cards_catalog=catalog_data)
                GumbelISSearcher._update_root_tx_state(
                    bm_real, after1, {'operation': 'select', 'ids': [boss_opt['id']]}, after2, cards_catalog=catalog_data,
                )
                self.assertFalse(bm_real['empty_root_search'], 'Real Pokegear picking Boss must not be empty search')
                self.assertFalse(bm_real['shuffled_known_top'],
                                 'Real Pokegear 3.0 grabbing topdecked Boss into hand MUST NOT set shuffled_known_top=True!')

                # 5) REAL-ENGINE `SearchEnv` check for Fix #3 (Mew ex Restart: unused & hand 3->2 vs ALREADY USED vs hand 4->3!):
                #    Put Mew ex on seat 0's bench and Nest Ball in hand; empty all Basics from deck via determinized state
                #    or simply finish Nest Ball with 0 picks, then verify real engine `after_pkt.decision.candidates`!
                for case_name, used_this_turn, init_hand_size, expect_pure_noop in [
                    ('unused_hand3', False, 3, False),   # 3->2 with unused Mew ex -> Restart IS legal -> exempt!
                    ('used_hand3', True, 3, True),       # 3->2 with ALREADY USED Mew ex -> Restart illegal -> pure_noop!
                    ('unused_hand4', False, 4, True),    # 4->3 with unused Mew ex -> Restart illegal (needs <3) -> pure_noop!
                ]:
                    vis_mew = _copy.deepcopy(pkt['observation']['state'])
                    t_cur = int(vis_mew['turn'])
                    p0m = vis_mew['players'][0]
                    p0m['bench'] = list(p0m.get('bench') or [])[:3] + [{
                        'id': 'm_mew_test',
                        'stack': [{'id': 'c_mew_test', 'key': 'mew'}],
                        'energies': [],
                        'tool': None,
                        'damage': 0,
                        'status': None,
                        'turn': 0,
                        'evolvedTurn': -1,
                        'used': t_cur if used_this_turn else -1,
                    }]
                    # Build exact hand of size `init_hand_size`: 1 nest + (init_hand_size - 1) basic steel energies
                    nest_c = {'id': f'nest_{case_name}', 'key': 'nest'}
                    p0m['hand'] = [nest_c] + [{'id': f'en_{case_name}_{k}', 'key': 'metal'} for k in range(init_hand_size - 1)]
                    senv.recv(senv.send_determinize_many([{
                        'slotId': f'mw_{case_name}',
                        'visibleState': vis_mew,
                        'knownDeckTop': {'cards': []},
                        'seat': 0,
                        'seed': 303,
                    }]))
                    st1 = senv.recv(senv.send_clone_and_step_many([{
                        'fromSlotId': f'mw_{case_name}',
                        'toSlotId': f'mw_{case_name}_c0',
                        'actionSignature': canonical_action_signature({'type': 'play', 'id': nest_c['id']}),
                        'rngSeed': 304,
                    }]))
                    a1 = st1[0]['transition']
                    self.assertEqual(a1['decision']['kind'], 'choice')
                    # Submit empty Nest Ball selection (`ids: []`, min=0)
                    st2 = senv.recv(senv.send_batch_step([{
                        'slotId': f'mw_{case_name}_c0',
                        'selection': {'decisionId': a1['decision']['id'], 'operation': 'select', 'ids': []},
                    }]))
                    senv.recv(senv.send_release_slots([f'mw_{case_name}', f'mw_{case_name}_c0']))
                    a2 = st2[0]['transition']
                    bm_m = {
                        'root_tx_open': True,
                        'root_action_id': a1['info'].get('engineActionId'),
                        'root_action_type': 'play',
                        'root_seat': 0,
                        'root_before_known_top_len': 0,
                        'root_before_discard_len': len(p0m.get('discard') or []),
                        'root_tx_saw_empty': False,
                        'root_tx_gained': False,
                        'empty_root_search': False,
                        'pure_noop_empty': False,
                        'shuffled_known_top': False,
                    }
                    GumbelISSearcher._update_root_tx_state(bm_m, None, None, a1, cards_catalog=catalog_data)
                    GumbelISSearcher._update_root_tx_state(
                        bm_m, a1, {'operation': 'select', 'ids': []}, a2, cards_catalog=catalog_data,
                    )
                    self.assertTrue(bm_m['empty_root_search'], f'{case_name}: empty Nest Ball must be empty_root_search')
                    self.assertEqual(
                        bm_m['pure_noop_empty'], expect_pure_noop,
                        f'{case_name}: expected pure_noop_empty={expect_pure_noop}, got {bm_m["pure_noop_empty"]}',
                    )
            finally:
                senv.close()
                env.close()


if __name__ == '__main__':
    unittest.main()
