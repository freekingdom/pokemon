"""15-Second Local Search vs Raw Policy Probe on `u127` Blind-Spot Positions.

Tests on authentic real-engine states (`probe_counterfactual_opp.py` Scenarios 3, 4, 5):
  1. `Raw`         : `u127` bare policy argmax (no search)
  2. `Search_Cur`  : `u127` + current production web `SearchConfig` (`deck_search_choice_top_k=3, choice_top_k=3, skip=0.85`) + `R2 StandaloneValueNetV2`
  3. `Search_Wide` : `u127` + widened choice search (`deck_search_choice_top_k=10, choice_top_k=8, skip=0.98`) + `R2 StandaloneValueNetV2`
  4. `Search_Wide_OnlineCritic` : Same widened search but using `u127`'s own online `model.critic` instead of `R2 StandaloneValueNetV2`
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import time

import numpy as np
import torch

from training.pokemon_env import PokemonEnv
from training.rl.is_mcts import (
    GumbelISSearcher,
    SearchConfig,
    SearchEnv,
    SearchRequest,
    canonical_action_signature,
    deterministic_argmax_probs,
    make_v24_halving_search_config,
    semantic_choice_selection,
)
from training.v2.architectures_v2 import load_v2_policy_checkpoint, load_v2_value_checkpoint
from training.v2.common import SIM_SESSION_DEFAULTS, V2Session
from training.v2.encoding_v9 import EncoderV9, collate_v9


def _advance_setup(env: PokemonEnv, decks: list[str], seed: int = 950001, first: int = 0) -> dict:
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


def _deck_list_by_id(catalog: dict, deck_id: str) -> dict[str, int]:
    for d in (catalog.get('decks') or []):
        if d.get('id') == deck_id:
            return dict(d.get('list') or {})
    return {}


def _mon(mid: str, stack_keys: list[str], energy_keys: list[str] | None = None, damage: int = 0, born: int = 1, evolved: int = 0) -> dict:
    return {
        'id': mid,
        'stack': [{'id': f'c_{mid}_{i}', 'key': k} for i, k in enumerate(stack_keys)],
        'energies': [{'id': f'e_{mid}_{i}', 'key': ek} for i, ek in enumerate(energy_keys or [])],
        'tool': None,
        'damage': damage,
        'born': born,
        'evolved': evolved,
    }


def _recompute_hidden_deck_len(player_state: dict) -> None:
    pub = len(player_state.get('hand') or []) + len(player_state.get('discard') or [])
    mons = ([player_state.get('active')] if isinstance(player_state.get('active'), dict) else []) + list(player_state.get('bench') or [])
    for m in mons:
        if not isinstance(m, dict):
            continue
        pub += len(m.get('stack') or []) + len(m.get('energies') or []) + (1 if m.get('tool') else 0)
    prizes = len(player_state.get('prizes') or [])
    player_state['deck'] = [{'hidden': True}] * max(5, 60 - prizes - pub)


def _set_opp_board(vis: dict, active_mon: dict, bench_mons: list[dict], discard_keys: list[str] | None = None, opp_prizes: int = 6) -> dict:
    out = copy.deepcopy(vis)
    p1 = out['players'][1]
    p1['active'] = copy.deepcopy(active_mon)
    p1['bench'] = copy.deepcopy(bench_mons)
    p1['discard'] = [{'id': f'od_{i}', 'key': k} for i, k in enumerate(discard_keys or [])]
    p1['hand'] = [{'hidden': True}] * 5
    p1['prizes'] = [{'hidden': True}] * opp_prizes
    _recompute_hidden_deck_len(p1)
    return out


def _online_prod_cfg() -> SearchConfig:
    return SearchConfig(
        worlds=3, top_k=3, turn_horizon=2, max_sim_steps=64,
        skip_prior_threshold=0.85, always_include_attack_and_end=True,
        search_choices=True, choice_scope='board_hand_deck',
        choice_top_k=3, choice_skip_prior_threshold=0.85,
        deck_search_choice_top_k=3, deck_search_skip_prior_threshold=0.85,
        search_depth=3, ply2_top_k=2, ply2_skip_prior_threshold=0.70,
        ply3_skip_prior_threshold=0.65, ply2_include_attack=True, ply2_on_choices=True,
        max_deep_splits_per_world=4, q_scale=3.0,
    )


def _wide_choice_cfg(*, step_ms: float = 0.0, endgame_ms: float = 0.0) -> SearchConfig:
    cfg = _online_prod_cfg()
    cfg.top_k = 5
    cfg.choice_top_k = 8
    cfg.deck_search_choice_top_k = 10
    cfg.skip_prior_threshold = 0.96
    cfg.choice_skip_prior_threshold = 0.98
    cfg.deck_search_skip_prior_threshold = 0.99
    cfg.hand_discard_skip_prior_threshold = 0.995
    cfg.step_time_budget_ms = float(step_ms)
    cfg.endgame_time_budget_ms = float(endgame_ms)
    return cfg


def _token_label(pkt: dict, ctrl, tidx: int, cname: dict[str, str]) -> str:
    tokens, _ = ctrl.menu()
    tok = tokens[int(tidx)]
    d = pkt['decision']
    if d['kind'] == 'action':
        c = d['candidates'][tok.index]
        a = c['action']
        ck = (c.get('features') or {}).get('cardKey')
        return f"{a['type']}:{cname.get(ck, ck) if ck else a.get('index', '')}"
    opts = d['choice'].get('options') or []
    if tok.kind == 'option' and 0 <= tok.index < len(opts):
        o = opts[tok.index]
        if (o.get('card') or {}).get('key'):
            ck = str(o['card']['key'])
            return f"{cname.get(ck, ck)}({ck})"
        if (o.get('mon') or {}).get('stack'):
            mk = str(o['mon']['stack'][-1]['key'])
            return f"{cname.get(mk, mk)}({mk})"
    return f'[{tok.kind}]'


def _prepare_choice_with_tx_root(senv: SearchEnv, slot_id: str, vis: dict, seed: int, prefix_steps: list[dict]):
    """Step from top-level action into target choice while preserving exact `tx_root` so `IS-MCTS` can determinize mid-transaction!"""
    pkt = senv.recv(senv.send_determinize_many([{
        'slotId': slot_id, 'visibleState': vis, 'knownDeckTop': {'cards': []}, 'seat': 0, 'seed': seed,
    }]))[0]['packet']
    tx_root = None
    for st in prefix_steps:
        d = pkt['decision']
        if st['kind'] == 'play_card':
            cand = next(c for c in d['candidates'] if c['action']['type'] == 'play' and c['features'].get('cardKey') == st['cardKey'])
            sel = {'decisionId': d['id'], 'actionId': cand['id']}
            tx_root = {
                'visibleState': pkt['observation']['state'],
                'knownDeckTop': pkt['observation'].get('knownDeckTop'),
                'rootActionSig': canonical_action_signature(cand['action']),
                'prefixSelections': [],
            }
        elif st['kind'] == 'select_cards':
            c_max = int(d['choice'].get('max', len(st['keys'])))
            want = list(st['keys'])[:max(1, c_max)]
            picked_ids = []
            for wk in want:
                oid = next(o['id'] for o in d['choice']['options'] if (o.get('card') or {}).get('key') == wk and o['id'] not in picked_ids)
                picked_ids.append(oid)
            sel = {'decisionId': d['id'], 'operation': 'select', 'ids': picked_ids}
            sem = semantic_choice_selection(pkt, sel)
            if tx_root is not None and sem is not None:
                tx_root['prefixSelections'].append(sem)
        else:
            raise ValueError(st)
        pkt = senv.recv(senv.send_batch_step([{'slotId': slot_id, 'selection': sel}]))[0]['transition']
    return pkt, tx_root


def main() -> None:
    t0_all = time.perf_counter()
    pol_path = Path('models/v2-full-r3/ppo-v23/selected_best.pt')
    val_path = Path('models/v2-full-r2/value-selected/best.pt')
    device = 'cpu'
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    with PokemonEnv(max_steps=550, max_turns=100) as env:
        catalog = env.catalog()
        cname = {k: str(v.get('name') or k) for k, v in (catalog.get('cards') or {}).items() if isinstance(v, dict)}
        encoder = EncoderV9(catalog)
        model, ckpt = load_v2_policy_checkpoint(pol_path, encoder, device=device)
        val_net, vckpt = load_v2_value_checkpoint(val_path, encoder, device=device)
        model.eval()
        val_net.eval()
        val_fn = lambda b: val_net.predict_value(b, beta_normal=0.03, beta_behind=0.18)

        cfg_cur_timed = _online_prod_cfg()
        cfg_cur_timed.step_time_budget_ms = 2500.0
        cfg_cur_timed.endgame_time_budget_ms = 3600.0

        searcher_cur = GumbelISSearcher(encoder, model, device, cfg_cur_timed, value_eval_fn=val_fn)
        searcher_wide_timed = GumbelISSearcher(encoder, model, device, _wide_choice_cfg(step_ms=2500.0, endgame_ms=3600.0), value_eval_fn=val_fn)
        searcher_halving_timed = GumbelISSearcher(
            encoder, model, device,
            make_v24_halving_search_config(step_time_budget_ms=2500.0, endgame_time_budget_ms=3600.0, blend_online_critic_weight=0.0),
            value_eval_fn=val_fn,
        )
        searcher_halving_dual = GumbelISSearcher(
            encoder, model, device,
            make_v24_halving_search_config(step_time_budget_ms=2500.0, endgame_time_budget_ms=3600.0, blend_online_critic_weight=0.25),
            value_eval_fn=val_fn,
        )
        searcher_wide_untimed = GumbelISSearcher(encoder, model, device, _wide_choice_cfg(step_ms=0.0, endgame_ms=0.0), value_eval_fn=val_fn)

        dl_joltik = _deck_list_by_id(catalog, 'preset-joltik')
        dl_eevee = _deck_list_by_id(catalog, 'preset-eevee-box')
        dl_garde = _deck_list_by_id(catalog, 'preset-gardevoir')

        base_joltik = _advance_setup(env, ['preset-joltik', 'preset-fire'], seed=950011, first=0)['observation']['state']
        base_eevee = _advance_setup(env, ['preset-eevee-box', 'preset-dragapult'], seed=950012, first=0)['observation']['state']
        base_garde = _advance_setup(env, ['preset-gardevoir', 'preset-fire'], seed=950013, first=0)['observation']['state']
        base_joltik['players'][0]['deckList'] = dl_joltik
        base_eevee['players'][0]['deckList'] = dl_eevee
        base_garde['players'][0]['deckList'] = dl_garde

        cases = []

        # Case 1: 电电虫 T3 vs 330血恶太晶喷火龙ex (场上3草+1雷+1超，拿铁斑叶ex当场360秒杀拿最后2奖直接获胜 vs 4奖中盘斩杀!)
        for prizes_left, tag_p in ((2, '残局2奖直接获胜盘'), (4, '中盘4奖秒杀主力盘')):
            v_j = copy.deepcopy(base_joltik)
            v_j['turn'] = 6
            v_j['current'] = 0
            p0 = v_j['players'][0]
            p0['turns'] = 3
            v_j['players'][1]['turns'] = 3
            p0['active'] = _mon('j3_act', ['miraidon'], ['grass', 'lightning'])
            p0['bench'] = [_mon('j3_b1', ['joltik'], ['grass', 'grass']), _mon('j3_b2', ['latias'], ['psychic'])]
            p0['hand'] = [
                {'id': 'j3h_u', 'key': 'ultra'},
                {'id': 'j3h_d1', 'key': 'nest'},
                {'id': 'j3h_d2', 'key': 'pokegear'},
            ]
            p0['discard'] = []
            p0['prizes'] = [{'hidden': True}] * prizes_left
            _recompute_hidden_deck_len(p0)
            vis_char = _set_opp_board(
                v_j,
                _mon('oa', ['charmander', 'charizard'], ['fire', 'fire'], evolved=2),
                [_mon('ob1', ['pidgey'])],
                ['candy', 'arven'],
                opp_prizes=4,
            )
            cases.append((
                f'盘面 {len(cases)+1}：电电虫 vs 330血喷火龙ex [{tag_p}] — 高级球检索 (正解: 铁斑叶ex 当场360秒杀!)',
                vis_char, dl_joltik,
                [{'kind': 'play_card', 'cardKey': 'ultra'}, {'kind': 'select_cards', 'keys': ['nest', 'pokegear']}],
            ))

        # Case 3: 电电虫 T3 vs 320血玛俐的长毛巨魔ex [中盘4奖]
        vis_grim = _set_opp_board(
            copy.deepcopy(cases[1][1]),
            _mon('oa', ['marnieImpidimp', 'marnieGrimmsnarl'], ['dark', 'dark'], evolved=2),
            [_mon('ob1', ['snorunt', 'froslass'])],
            ['candy', 'spikemuth'],
            opp_prizes=4,
        )
        cases.append((
            '盘面 3：电电虫 vs 320血玛俐长毛巨魔ex [中盘4奖] — 高级球检索 (正解: 铁斑叶ex 当场360秒杀!)',
            vis_grim, dl_joltik,
            [{'kind': 'play_card', 'cardKey': 'ultra'}, {'kind': 'select_cards', 'keys': ['nest', 'pokegear']}],
        ))

        # Case 4: 伊布Box T2 vs 多龙铺场 (前含羞苞30血 + 后排2只多龙梅西亚70血；后排伊布ex带水能，手握赤松+喷射能量+能量转移 -> 合法同回合水井厄诡椪3能激流水泵100+120双杀，6步跨动作考题!)
        v_e = copy.deepcopy(base_eevee)
        v_e['turn'] = 3
        v_e['current'] = 0
        pe = v_e['players'][0]
        pe['turns'] = 2
        v_e['players'][1]['turns'] = 1
        pe['active'] = _mon('ea', ['fanRotom95'], [])
        eevee_mon = _mon('eb1', ['eeveeEx'], ['water'])
        pe['bench'] = [eevee_mon, _mon('eb2', ['hoothoot'])]
        pe['hand'] = [
            {'id': 'eh_u', 'key': 'ultra'},
            {'id': 'eh_d1', 'key': 'poffin'},
            {'id': 'eh_d2', 'key': 'nest'},
            {'id': 'eh_cr', 'key': 'crispin'},
            {'id': 'eh_es', 'key': 'energySwitch'},
            {'id': 'eh_jet', 'key': 'jet'},
        ]
        pe['discard'] = []
        pe['prizes'] = [{'hidden': True}] * 6
        _recompute_hidden_deck_len(pe)
        vis_eevee = _set_opp_board(
            v_e,
            _mon('oa', ['budew']),
            [_mon('ob1', ['dreepy']), _mon('ob2', ['dreepy'])],
            ['poffin'],
            opp_prizes=6,
        )
        cases.append((
            '盘面 4 [6步连招题]：伊布Box T2 vs 多龙铺场(含羞苞+2多龙梅西亚) — 高级球检索 (手握赤松+喷射能+能量转移，拿水井面具可6步双杀!)',
            vis_eevee, dl_eevee,
            [{'kind': 'play_card', 'cardKey': 'ultra'}, {'kind': 'select_cards', 'keys': ['poffin', 'nest']}],
        ))

        # Case 5: 沙奈朵 T3 vs 玛俐长毛巨魔ex — 大地容器弃 1 张手牌 ([吼叫尾, 基本超能量x2, 奇鲁莉安]，备战已有沙奈朵ex!)
        v_g = copy.deepcopy(base_garde)
        v_g['turn'] = 5
        v_g['current'] = 0
        pg = v_g['players'][0]
        pg['turns'] = 3
        v_g['players'][1]['turns'] = 2
        ralts_act = _mon('ga', ['ralts'])
        ralts_act['tool'] = {'id': 'gt_bal', 'key': 'balloon'}
        pg['active'] = ralts_act
        pg['bench'] = [_mon('gb1', ['ralts', 'kirlia', 'gardevoir'], [], evolved=2), _mon('gb2', ['munkidoriCBB6'], ['dark'])]
        pg['hand'] = [
            {'id': 'gh_v', 'key': 'vessel'},
            {'id': 'gh_st', 'key': 'screamTail'},
            {'id': 'gh_p1', 'key': 'psychic'},
            {'id': 'gh_p2', 'key': 'psychic'},
            {'id': 'gh_k', 'key': 'kirlia'},
        ]
        pg['discard'] = [{'id': 'gd1', 'key': 'psychic'}, {'id': 'gd2', 'key': 'psychic'}]
        pg['prizes'] = [{'hidden': True}] * 5
        _recompute_hidden_deck_len(pg)
        vis_garde = _set_opp_board(
            v_g,
            _mon('oa', ['marnieImpidimp', 'marnieGrimmsnarl'], ['dark', 'dark'], evolved=2),
            [_mon('ob1', ['snorunt', 'froslass'])],
            ['spikemuth'],
            opp_prizes=4,
        )
        cases.append((
            '盘面 5：沙奈朵 T3 vs 长毛巨魔ex — 大地容器弃1张手牌 (正解: 弃基本超能量喂沙奈朵特性，保留吼叫尾!)',
            vis_garde, dl_garde,
            [{'kind': 'play_card', 'cardKey': 'vessel'}],
        ))

        print(f'=== 本地 u127 裸策略 vs 实战搜索(窄/宽/在线Critic) 实测对比 ===')
        with SearchEnv() as senv:
            for c_idx, (title, vis_c, dl_c, pref) in enumerate(cases):
                print(f'\n-------------------- {title} --------------------')
                pkt, tx_root = _prepare_choice_with_tx_root(senv, f'sc_{c_idx}', vis_c, 970100 + c_idx, pref)
                tid = f'trk_{c_idx}'
                senv.belief_create(tid, 0, dl_c)
                js_b = senv.belief_observe(tid, pkt)

                sess = V2Session(encoder, 0, SIM_SESSION_DEFAULTS, own_deck_list=dl_c)
                sess.memory.sync_from_belief(js_b)
                enc, _ = sess.prepare(pkt)
                batch = collate_v9([enc], device)
                with torch.no_grad():
                    dist, rv_t = model(batch)
                    prior = dist.probs[0].float().cpu().numpy()
                    root_v = float(rv_t[0].float().item())
                    r2_v = float(val_fn(batch)[0].float().item())

                raw_act = deterministic_argmax_probs(prior, np.asarray(enc.mask, dtype=bool))
                raw_lbl = _token_label(pkt, sess.controller, raw_act, cname)
                print(f'  [A. 裸策略 Raw]          选择 = {raw_lbl:22s} (先验={prior[raw_act]*100:5.2f}%) | 在线Critic V={root_v:+.3f} | 独立R2 ValueNet V={r2_v:+.3f}')

                for s_name, srch in (
                    ('B. 旧默认窄搜(top3,限时)', searcher_cur),
                    ('C. 均匀宽搜(top10,限时2.5/3.6s)', searcher_wide_timed),
                    ('D. V2.4逐次减半(8->3,限时)', searcher_halving_timed),
                    ('E. V2.4逐次减半+双估值(限时)', searcher_halving_dual),
                    ('F. 均匀宽搜(top10,不限时对照)', searcher_wide_untimed),
                ):
                    ts = time.perf_counter()
                    res = srch.search_one(SearchRequest(
                        game_id=f'g_{c_idx}',
                        packet=pkt,
                        encoded=enc,
                        prior_probs=prior,
                        root_value=root_v,
                        search_env=senv,
                        seed=975000 + c_idx,
                        tracker_id=tid,
                        session_history=sess.history,
                        controller=sess.controller,
                        tx_root=tx_root,
                        public_memory=sess.memory,
                    ))
                    dt_ms = (time.perf_counter() - ts) * 1000.0
                    ch_lbl = _token_label(pkt, sess.controller, res.action_index, cname)
                    q_items = sorted(
                        [(_token_label(pkt, sess.controller, k, cname), float(v)) for k, v in (res.candidate_q or {}).items()],
                        key=lambda x: x[1],
                        reverse=True,
                    )
                    q_str = ', '.join(f'{lb}={qv:+.3f}' for lb, qv in q_items[:4])
                    hv_str = f'r={res.halving_rounds}({res.phase1_candidates}->{res.phase2_candidates})'
                    print(
                        f'  [{s_name:30s}] 选择 = {ch_lbl:22s} | srch={str(res.searched):5s} '
                        f'to={str(res.timed_out):5s} {hv_str:10s} ({dt_ms:5.0f}ms) | Q: {q_str}'
                    )
                senv.belief_release([tid])

    print(f'\n[本地探针总耗时: {time.perf_counter() - t0_all:.2f}s]')


if __name__ == '__main__':
    main()
