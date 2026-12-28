import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stage9_human_audit import HumanBlunderAuditor, aggregate_human_audits


def _base_catalog():
    return {
        'cards': {
            'gardevoir': {'kind': 'pokemon', 'ex': True, 'hp': 310, 'type': 'P', 'weak': 'D', 'attacks': [{'name': '奇迹之力', 'damage': 190}]},
            'munkidori': {'kind': 'pokemon', 'ex': False, 'hp': 110, 'type': 'P', 'weak': 'D', 'ability': {'name': '亢奋脑力', 'effect': 'adrena'}, 'attacks': [{'name': '精神幻觉', 'damage': 60}]},
            'charizard': {'kind': 'pokemon', 'ex': True, 'hp': 330, 'type': 'D', 'weak': 'G', 'attacks': [{'name': '燃烧黑暗', 'damage': 180, 'effect': 'darkness'}]},
            'dragapult': {'kind': 'pokemon', 'ex': True, 'hp': 320, 'type': 'N', 'attacks': [{'name': '喷射头击', 'damage': 70}, {'name': '幻影潜袭', 'damage': 200, 'effect': 'phantom'}]},
            'marnieGrimmsnarl': {'kind': 'pokemon', 'ex': True, 'hp': 320, 'type': 'D', 'attacks': [{'name': '暗影子弹', 'damage': 180, 'effect': 'shadowbullet'}]},
            'dusknoir': {'kind': 'pokemon', 'ex': False, 'hp': 160, 'type': 'P', 'blastCounters': 13, 'ability': {'name': '咒怨炸弹', 'effect': 'cursedBlast'}},
            'psyduck': {'kind': 'pokemon', 'ex': False, 'hp': 70, 'type': 'W', 'ability': {'name': '湿气', 'effect': 'damp'}},
            'rabsca': {'kind': 'pokemon', 'ex': False, 'hp': 70, 'type': 'G', 'ability': {'name': '球形护盾', 'effect': 'sphere'}},
            'shaymin': {'kind': 'pokemon', 'ex': False, 'hp': 80, 'type': 'G', 'ability': {'name': '花之纱幔', 'effect': 'flower'}},
            'pikachu': {'kind': 'pokemon', 'ex': True, 'hp': 200, 'type': 'L', 'ability': {'name': '顽强之心', 'effect': 'endure'}, 'attacks': [{'name': '黄晶伏特', 'damage': 300}]},
            'dipplin': {'kind': 'pokemon', 'ex': False, 'hp': 80, 'type': 'G', 'ability': {'name': '祭典乐舞', 'effect': 'festival'}, 'attacks': [{'name': '朋友环', 'damage': 0, 'effect': 'wave'}]},
            'latias': {'kind': 'pokemon', 'ex': True, 'hp': 210, 'type': 'P'},
            'dreepy': {'kind': 'pokemon', 'ex': False, 'hp': 70, 'type': 'N'},
            'charmander': {'kind': 'pokemon', 'ex': False, 'hp': 60, 'type': 'R'},
            'budew': {'kind': 'pokemon', 'ex': False, 'hp': 30, 'type': 'G'},
            'hawlucha': {'kind': 'pokemon', 'ex': False, 'hp': 70, 'type': 'F', 'ability': {'name': '飞身入场', 'effect': 'entry', 'text': '从手牌放入备战区时，可向对手的2只备战宝可梦各放置1个伤害指示物。'}},
            'ironLeaves': {'kind': 'pokemon', 'ex': True, 'hp': 220, 'type': 'G', 'ability': {'name': '快速游标', 'effect': 'vernier', 'text': '从手牌放入备战区时可换入战斗场'}},
            'fire': {'kind': 'energy', 'basic': True, 'energy': 'R'},
            'dark': {'kind': 'energy', 'basic': True, 'energy': 'D'},
            'luminous': {'kind': 'energy', 'basic': False, 'energy': 'C'},
            'mist': {'kind': 'energy', 'basic': False, 'energy': 'C'},
            'legacyEnergy': {'kind': 'energy', 'basic': False, 'energy': 'C'},
            'vitality': {'kind': 'tool'},
            'lillie': {'kind': 'supporter'},
            'tm': {'kind': 'tool'},
            'tmTurbo': {'kind': 'tool'},
        }
    }


def _end_action_packet(turn, current=0, own_active=None, own_bench=None, own_discard=None, own_hand=None,
                       opp_active=None, opp_prizes=None, own_prizes=None, logs=None, candidates=None,
                       field_facts=None, opp_deck=None):
    return {
        'player': current,
        'observation': {
            'state': {
                'phase': 'play',
                'turn': turn,
                'current': current,
                'players': [
                    {
                        'hand': own_hand or [],
                        'active': own_active or {'id': 'a0', 'stack': [{'key': 'munkidori'}], 'damage': 0},
                        'bench': own_bench if own_bench is not None else [{'id': 'b0', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
                        'discard': own_discard or [],
                        'prizes': own_prizes if own_prizes is not None else [1, 2, 3, 4],
                        'deck': [1, 2, 3, 4, 5],
                    },
                    {
                        'hand': [],
                        'active': opp_active or {'id': 'o0', 'stack': [{'key': 'gardevoir'}], 'damage': 0},
                        'bench': [],
                        'discard': [],
                        'prizes': opp_prizes if opp_prizes is not None else [1, 2, 3, 4],
                        'deck': opp_deck if opp_deck is not None else [1, 2, 3, 4, 5],
                    },
                ],
                'logs': logs or [],
            },
            'fieldFacts': field_facts or {'monsters': {}},
        },
        'decision': {
            'id': f'1:{turn}',
            'kind': 'action',
            'candidates': candidates if candidates is not None else [{'id': 'a_end', 'action': {'type': 'end'}, 'features': {}}],
        },
        'info': {},
    }


class Stage9HumanAuditTests(unittest.TestCase):
    def test_wasted_temp_tool_no_cross_turn_duplicate_and_no_opponent_leak(self):
        aud = HumanBlunderAuditor(0, _base_catalog())

        # Turn 2: learner has TM attached on a0 and ends turn without using index==99
        p_t2 = _end_action_packet(
            turn=2, current=0,
            own_active={'id': 'a0', 'stack': [{'key': 'munkidori'}], 'tool': {'id': 'tm_1', 'key': 'tm'}, 'damage': 0},
        )
        aud.observe_before_decision(p_t2, {'decisionId': '1:2', 'actionId': 'a_end'})
        # Turn 3 begins: tm_1 moved to own discard AND log has T2 discard dict
        p_t3 = _end_action_packet(
            turn=3, current=1,
            own_active={'id': 'a0', 'stack': [{'key': 'munkidori'}], 'tool': None, 'damage': 0},
            own_discard=[{'id': 'tm_1', 'key': 'tm'}],
            logs=[
                {'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'},
                {'turn': 3, 'text': '对手回合开始，抽1张牌。'},
            ],
        )
        aud.observe_after_packet(p_t3)

        # Turn 3 opponent ALSO wastes a TM tool -> Turn 4 begins with both T2 and T3 logs still in last-12 window!
        p_t4 = _end_action_packet(
            turn=4, current=0,
            own_active={'id': 'a0', 'stack': [{'key': 'munkidori'}], 'tool': None, 'damage': 0},
            own_discard=[{'id': 'tm_1', 'key': 'tm'}],
            logs=[
                {'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'},
                {'turn': 3, 'text': '回合结束，弃掉招式学习器 能量涡轮。'},
                {'turn': 4, 'text': '我方回合开始，抽1张牌。'},
            ],
        )
        aud.observe_before_decision(p_t4, {'decisionId': '1:4', 'actionId': 'a_end'})
        p_t5 = _end_action_packet(
            turn=5, current=1,
            own_active={'id': 'a0', 'stack': [{'key': 'munkidori'}], 'tool': None, 'damage': 0},
            own_discard=[{'id': 'tm_1', 'key': 'tm'}],
            logs=[
                {'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'},
                {'turn': 3, 'text': '回合结束，弃掉招式学习器 能量涡轮。'},
                {'turn': 5, 'text': '对手回合开始，抽1张牌。'},
            ],
        )
        aud.observe_after_packet(p_t5)

        # Turn 6 -> Turn 7 with the same T2/T3 logs still lingering in window
        p_t6 = _end_action_packet(turn=6, current=0, own_discard=[{'id': 'tm_1', 'key': 'tm'}])
        aud.observe_before_decision(p_t6, {'decisionId': '1:6', 'actionId': 'a_end'})
        aud.observe_after_packet(_end_action_packet(
            turn=7, current=1, own_discard=[{'id': 'tm_1', 'key': 'tm'}],
            logs=[{'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'}, {'turn': 3, 'text': '回合结束，弃掉招式学习器 能量涡轮。'}],
        ))

        self.assertEqual(aud.summary()['wastedTempTools'], 1, 'Same TM discard must never be double-counted across turns or leaked from opponent')

    def test_wasted_temp_tool_log_only_dict_strictly_scoped_by_turn(self):
        # Even without tool id in state, dict logs must only count exact turn == _cur_turn
        aud = HumanBlunderAuditor(0, _base_catalog())
        aud.observe_before_decision(_end_action_packet(turn=2, current=0), {'decisionId': '1:2', 'actionId': 'a_end'})
        aud.observe_after_packet(_end_action_packet(
            turn=3, current=1,
            logs=[{'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'}],
        ))
        aud.observe_before_decision(_end_action_packet(turn=4, current=0), {'decisionId': '1:4', 'actionId': 'a_end'})
        aud.observe_after_packet(_end_action_packet(
            turn=5, current=1,
            logs=[{'turn': 2, 'text': '回合结束，弃掉招式学习器 进化。'}],
        ))
        self.assertEqual(aud.summary()['wastedTempTools'], 1)

    def test_contradictory_discard_distinguishes_entity_id_and_basic_energy(self):
        aud = HumanBlunderAuditor(0, _base_catalog())

        # Tutor second copy of gardevoir ('d_g2') while already holding 'h_g1', plus tutor basic fire ('d_f1') and lillie ('d_l1')
        tutor_pkt = _end_action_packet(
            turn=2, current=0,
            own_hand=[{'id': 'h_g1', 'key': 'gardevoir'}, {'id': 'h_ub', 'key': 'ultra'}],
        )
        tutor_pkt['decision'] = {
            'id': '1:10', 'kind': 'choice',
            'choice': {
                'title': '检索卡牌加入手牌', 'min': 1, 'max': 3,
                'options': [
                    {'id': 'o0', 'card': {'id': 'd_g2', 'key': 'gardevoir'}},
                    {'id': 'o1', 'card': {'id': 'd_f1', 'key': 'fire'}},
                    {'id': 'o2', 'card': {'id': 'd_l1', 'key': 'lillie'}},
                ],
            },
        }
        aud.observe_before_decision(tutor_pkt, {'decisionId': '1:10', 'operation': 'select', 'ids': ['o0', 'o1', 'o2']})

        # Discard: (1) OLD copy 'h_g1' (NOT contradictory!), (2) basic energy 'd_f1' (fodder, NOT contradictory!), (3) exact 'd_l1' (CONTRADICTORY!)
        disc_pkt = _end_action_packet(
            turn=2, current=0,
            own_hand=[
                {'id': 'h_g1', 'key': 'gardevoir'},
                {'id': 'd_g2', 'key': 'gardevoir'},
                {'id': 'd_f1', 'key': 'fire'},
                {'id': 'd_l1', 'key': 'lillie'},
            ],
        )
        disc_pkt['decision'] = {
            'id': '1:11', 'kind': 'choice',
            'choice': {
                'title': '高级球：弃掉手牌', 'min': 3, 'max': 3,
                'options': [
                    {'id': 'o0', 'card': {'id': 'h_g1', 'key': 'gardevoir'}},
                    {'id': 'o1', 'card': {'id': 'd_f1', 'key': 'fire'}},
                    {'id': 'o2', 'card': {'id': 'd_l1', 'key': 'lillie'}},
                ],
            },
        }
        aud.observe_before_decision(disc_pkt, {'decisionId': '1:11', 'operation': 'select', 'ids': ['o0', 'o1', 'o2']})
        self.assertEqual(aud.summary()['contradictoryDiscards'], 1)

    def test_exposed_ex_promotion_allows_attacker_and_one_prize_endgame(self):
        # Case 1: opp only has 1 prize left -> promoting ex is NOT an exposed-ex blunder
        aud1 = HumanBlunderAuditor(0, _base_catalog())
        p1 = {
            'player': 0,
            'observation': {'state': {
                'phase': 'play', 'turn': 5, 'current': 1,
                'players': [
                    {'hand': [], 'active': None, 'bench': [
                        {'id': 'b_ex', 'stack': [{'key': 'gardevoir'}]},
                        {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]},
                    ], 'prizes': [1, 2]},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'charizard'}]}, 'bench': [], 'prizes': [1]},
                ],
                'logs': [],
            }},
            'decision': {'id': '1:1', 'kind': 'choice', 'choice': {
                'title': '请选择新的战斗宝可梦', 'min': 1, 'max': 1,
                'options': [
                    {'id': 'o0', 'mon': {'id': 'b_ex', 'stack': [{'key': 'gardevoir'}]}},
                    {'id': 'o1', 'mon': {'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}},
                ],
            }},
        }
        aud1.observe_before_decision(p1, {'decisionId': '1:1', 'operation': 'select', 'ids': ['o0']})
        aud1.observe_after_packet({
            'player': 1,
            'observation': {'state': {
                'phase': 'finished', 'turn': 7, 'current': 1, 'winner': 1,
                'players': [
                    {'hand': [], 'active': None, 'bench': [{'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}], 'prizes': [1, 2], 'koTurn': 7},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'charizard'}]}, 'bench': [], 'prizes': []},
                ],
                'logs': [],
            }},
            'info': {},
        })
        self.assertEqual(aud1.summary()['exposedExPromotions'], 0, '1-prize endgame ex promotion must not be penalized')

        # Case 2: opp has 3 prizes, learner promotes ex AND actually attacks with it on next turn -> NOT passive exposure
        aud2 = HumanBlunderAuditor(0, _base_catalog())
        p2 = json.loads(json.dumps(p1))
        p2['observation']['state']['players'][1]['prizes'] = [1, 2, 3]
        aud2.observe_before_decision(p2, {'decisionId': '1:1', 'operation': 'select', 'ids': ['o0']})
        atk_pkt = _end_action_packet(
            turn=6, current=0,
            own_active={'id': 'b_ex', 'stack': [{'key': 'gardevoir'}], 'damage': 0},
            opp_prizes=[1, 2, 3],
            candidates=[
                {'id': 'a_atk', 'action': {'type': 'attack', 'id': 'b_ex', 'index': 0}, 'features': {}},
                {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
            ],
        )
        aud2.observe_before_decision(atk_pkt, {'decisionId': '1:6', 'actionId': 'a_atk'})
        aud2.observe_after_packet({
            'player': 1,
            'observation': {'state': {
                'phase': 'play', 'turn': 7, 'current': 1,
                'players': [
                    {'hand': [], 'active': None, 'bench': [{'id': 'b_1p', 'stack': [{'key': 'munkidori'}]}], 'prizes': [1, 2], 'koTurn': 7},
                    {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'charizard'}]}, 'bench': [], 'prizes': [1]},
                ],
                'logs': [],
            }},
            'info': {},
        })
        self.assertEqual(aud2.summary()['exposedExPromotions'], 0, 'Offensive ex promotion that executed an attack must not be penalized')

    def test_overkill_damage_counters_and_back_reset(self):
        cat = _base_catalog()
        aud = HumanBlunderAuditor(0, cat)
        ff = {'monsters': {'o_b1': {'maxHP': 70}, 'o_b2': {'maxHP': 110}}}
        # Target o_b1 has 60 damage on 70 HP (needs only 1 counter); o_b2 has 0 damage on 110 HP (unprotected)
        tgt_pkt = {
            'player': 0,
            'observation': {
                'state': {
                    'phase': 'play', 'turn': 4, 'current': 0,
                    'players': [
                        {'hand': [], 'active': {'id': 'a0', 'stack': [{'key': 'gardevoir'}]}, 'bench': [], 'prizes': [1, 2]},
                        {'hand': [], 'active': {'id': 'o0', 'stack': [{'key': 'charizard'}]}, 'bench': [
                            {'id': 'o_b1', 'stack': [{'key': 'dreepy'}], 'damage': 60},
                            {'id': 'o_b2', 'stack': [{'key': 'munkidori'}], 'damage': 0},
                        ], 'prizes': [1, 2]},
                    ],
                    'logs': [],
                },
                'fieldFacts': ff,
            },
            'decision': {
                'id': '1:20', 'kind': 'choice',
                'choice': {
                    'title': '幻影潜袭：选择放置伤害指示物的备战目标（还剩6个）', 'min': 1, 'max': 1,
                    'options': [
                        {'id': 'o0', 'mon': {'id': 'o_b1', 'stack': [{'key': 'dreepy'}], 'damage': 60}, 'hint': '已分配0个；每个指示物扣除10HP'},
                        {'id': 'o1', 'mon': {'id': 'o_b2', 'stack': [{'key': 'munkidori'}], 'damage': 0}, 'hint': '已分配0个；每个指示物扣除10HP'},
                    ],
                },
            },
        }
        cnt_pkt = json.loads(json.dumps(tgt_pkt))
        cnt_pkt['decision'] = {
            'id': '1:21', 'kind': 'choice',
            'choice': {
                'title': '幻影潜袭：向多龙梅西亚分配几个？', 'min': 1, 'max': 1,
                'options': [{'id': f'o{i}', 'value': i + 1, 'label': f'{i+1}个伤害指示物'} for i in range(6)],
            },
        }
        # Put all 6 counters on 10-HP-left o_b1 -> 1 overkill event, 5 wasted counters
        aud.observe_before_decision(tgt_pkt, {'decisionId': '1:20', 'operation': 'select', 'ids': ['o0']})
        aud.observe_before_decision(cnt_pkt, {'decisionId': '1:21', 'operation': 'select', 'ids': ['o5']})
        self.assertEqual(aud.summary()['overkillDamageCounters'], 1)
        self.assertEqual(aud.summary()['overkillWastedCounters'], 5)

        # Clean allocation (1 on o_b1, 5 on o_b2) -> 0 overkill
        aud_ok = HumanBlunderAuditor(0, cat)
        aud_ok.observe_before_decision(tgt_pkt, {'decisionId': '1:20', 'operation': 'select', 'ids': ['o0']})
        aud_ok.observe_before_decision(cnt_pkt, {'decisionId': '1:21', 'operation': 'select', 'ids': ['o0']})
        aud_ok.observe_before_decision(tgt_pkt, {'decisionId': '1:22', 'operation': 'select', 'ids': ['o1']})
        cnt5_pkt = json.loads(json.dumps(cnt_pkt))
        cnt5_pkt['decision']['choice']['options'] = [{'id': f'o{i}', 'value': i + 1, 'label': f'{i+1}个伤害指示物'} for i in range(5)]
        aud_ok.observe_before_decision(cnt5_pkt, {'decisionId': '1:23', 'operation': 'select', 'ids': ['o4']})
        self.assertEqual(aud_ok.summary()['overkillDamageCounters'], 0)
        self.assertEqual(aud_ok.summary()['overkillWastedCounters'], 0)

        # P2 regression: order-invariant avoidable overflow when BOTH bench targets only need 1 counter (10 HP left)
        # Total capacity = 1 + 1 = 2, total placed = 6 -> 4 counters are mathematically unavoidable overflow!
        # Both (5 on A, 1 on B) and (1 on A, 5 on B) KO both targets -> 0 avoidable waste!
        # Only (6 on A, 0 on B) leaves B alive -> 1 avoidable wasted counter!
        ff_two10 = {'monsters': {'o_b1': {'maxHP': 70}, 'o_b2': {'maxHP': 70}}}
        tgt_two10 = json.loads(json.dumps(tgt_pkt))
        tgt_two10['observation']['fieldFacts'] = ff_two10
        tgt_two10['observation']['state']['players'][1]['bench'] = [
            {'id': 'o_b1', 'stack': [{'key': 'dreepy'}], 'damage': 60},
            {'id': 'o_b2', 'stack': [{'key': 'dreepy'}], 'damage': 60},
        ]
        tgt_two10['decision']['choice']['options'] = [
            {'id': 'o0', 'mon': {'id': 'o_b1', 'stack': [{'key': 'dreepy'}], 'damage': 60}, 'hint': '已分配0个'},
            {'id': 'o1', 'mon': {'id': 'o_b2', 'stack': [{'key': 'dreepy'}], 'damage': 60}, 'hint': '已分配0个'},
        ]

        for first_cnt, second_cnt in ((5, 1), (1, 5)):
            aud_ord = HumanBlunderAuditor(0, cat)
            aud_ord.observe_before_decision(tgt_two10, {'decisionId': '1:50', 'operation': 'select', 'ids': ['o0']})
            aud_ord.observe_before_decision(cnt_pkt, {'decisionId': '1:51', 'operation': 'select', 'ids': [f'o{first_cnt - 1}']})
            aud_ord.observe_before_decision(tgt_two10, {'decisionId': '1:52', 'operation': 'select', 'ids': ['o1']})
            cnt_rem = json.loads(json.dumps(cnt_pkt))
            cnt_rem['decision']['choice']['options'] = [{'id': f'o{i}', 'value': i + 1, 'label': f'{i+1}个伤害指示物'} for i in range(6 - first_cnt)]
            aud_ord.observe_before_decision(cnt_rem, {'decisionId': '1:53', 'operation': 'select', 'ids': [f'o{second_cnt - 1}']})
            self.assertEqual(aud_ord.summary()['overkillDamageCounters'], 0, f'Order ({first_cnt}, {second_cnt}) must have 0 avoidable overkill')
            self.assertEqual(aud_ord.summary()['overkillWastedCounters'], 0, f'Order ({first_cnt}, {second_cnt}) must have 0 avoidable waste')

        aud_miss_b = HumanBlunderAuditor(0, cat)
        aud_miss_b.observe_before_decision(tgt_two10, {'decisionId': '1:60', 'operation': 'select', 'ids': ['o0']})
        aud_miss_b.observe_before_decision(cnt_pkt, {'decisionId': '1:61', 'operation': 'select', 'ids': ['o5']})  # 6 on A, 0 on B
        self.assertEqual(aud_miss_b.summary()['overkillDamageCounters'], 1)
        self.assertEqual(aud_miss_b.summary()['overkillWastedCounters'], 1, 'Putting 6 on A when A&B each need 1 avoids only 1 useful counter -> avoidable waste = 1')

        # If learner puts 2 on o_b1 (overkill by 1) then clicks back ('重新分配全部') and fixes it -> 0 overkill!
        aud_back = HumanBlunderAuditor(0, cat)
        aud_back.observe_before_decision(tgt_pkt, {'decisionId': '1:20', 'operation': 'select', 'ids': ['o0']})
        aud_back.observe_before_decision(cnt_pkt, {'decisionId': '1:21', 'operation': 'select', 'ids': ['o1']})  # 2 counters (pending)
        aud_back.observe_before_decision(tgt_pkt, {'decisionId': '1:22', 'operation': 'back', 'ids': []})
        aud_back.observe_before_decision(tgt_pkt, {'decisionId': '1:23', 'operation': 'select', 'ids': ['o0']})
        aud_back.observe_before_decision(cnt_pkt, {'decisionId': '1:24', 'operation': 'select', 'ids': ['o0']})  # 1 counter
        aud_back.observe_before_decision(tgt_pkt, {'decisionId': '1:25', 'operation': 'select', 'ids': ['o1']})
        aud_back.observe_before_decision(cnt5_pkt, {'decisionId': '1:26', 'operation': 'select', 'ids': ['o4']})  # 5 counters
        self.assertEqual(aud_back.summary()['overkillDamageCounters'], 0)

        # P2 regression: interruptedAction / truncated episode mid-allocation must NOT falsely report overkill!
        aud_trunc = HumanBlunderAuditor(0, cat)
        aud_trunc.observe_before_decision(tgt_pkt, {'decisionId': '1:70', 'operation': 'select', 'ids': ['o0']})
        aud_trunc.observe_before_decision(cnt_pkt, {'decisionId': '1:71', 'operation': 'select', 'ids': ['o2']})  # 3 of 6 placed, then truncated!
        trunc_after = _end_action_packet(turn=4, current=0)
        trunc_after['truncated'] = True
        trunc_after['decision'] = None
        trunc_after['info'] = {'interruptedAction': True, 'lastActionResult': {'seat': 0, 'type': 'attack', 'status': 'interrupted'}}
        aud_trunc.observe_after_packet(trunc_after)
        self.assertEqual(aud_trunc.summary()['overkillDamageCounters'], 0, 'Truncated mid-spread sequence must not record overkill')
        self.assertEqual(aud_trunc.summary()['overkillWastedCounters'], 0)

        # P2b regression: ALL 6 counters placed, then game hits max_steps / interruptedAction BEFORE prize pick finishes!
        aud_trunc_after6 = HumanBlunderAuditor(0, cat)
        aud_trunc_after6.observe_before_decision(tgt_pkt, {'decisionId': '1:75', 'operation': 'select', 'ids': ['o0']})
        aud_trunc_after6.observe_before_decision(cnt_pkt, {'decisionId': '1:76', 'operation': 'select', 'ids': ['o5']})  # all 6 placed!
        aud_trunc_after6.observe_after_packet(trunc_after)  # truncated before attack finishes!
        self.assertEqual(aud_trunc_after6.summary()['overkillDamageCounters'], 0, 'Attack truncated after all 6 counters placed (before prize pick) must discard overkill')
        self.assertEqual(aud_trunc_after6.summary()['overkillWastedCounters'], 0)

        # P2 regression: a PREVIOUS cancelled retreat (id='1:10') lingering in lastActionResult during the NEXT
        # attack (engineActionId='1:11') must NOT wipe Phantom Dive's overkill detection!
        aud_prev_cancel = HumanBlunderAuditor(0, cat)
        stale_cancel = {'id': '1:10', 'seat': 0, 'type': 'retreat', 'status': 'cancelled'}
        tgt_after_cancel = json.loads(json.dumps(tgt_pkt))
        tgt_after_cancel['info'] = {'engineActionId': '1:11', 'lastActionResult': stale_cancel}
        cnt_after_cancel = json.loads(json.dumps(cnt_pkt))
        cnt_after_cancel['info'] = {'engineActionId': '1:11', 'lastActionResult': stale_cancel}
        aud_prev_cancel.observe_before_decision(tgt_after_cancel, {'decisionId': '1:80', 'operation': 'select', 'ids': ['o0']})
        aud_prev_cancel.observe_after_packet(cnt_after_cancel)  # stale 1:10 cancelled retreat arrives mid-attack!
        aud_prev_cancel.observe_before_decision(cnt_after_cancel, {'decisionId': '1:81', 'operation': 'select', 'ids': ['o5']})
        self.assertEqual(aud_prev_cancel.summary()['overkillDamageCounters'], 1, 'Stale cancelled retreat must not erase subsequent attack overkill')
        self.assertEqual(aud_prev_cancel.summary()['overkillWastedCounters'], 5)

    def test_bypassed_hand_entry_abilities(self):
        aud = HumanBlunderAuditor(0, _base_catalog())
        # Buddy-Buddy Poffin pulling Hawlucha directly to bench -> flagged!
        poffin_pkt = _end_action_packet(turn=2, current=0)
        poffin_pkt['decision'] = {
            'id': '1:30', 'kind': 'choice',
            'choice': {
                'title': '友好宝芬：选择最多2只HP≤70的基础宝可梦放入备战区', 'min': 0, 'max': 2,
                'options': [
                    {'id': 'o0', 'card': {'id': 'd_haw', 'key': 'hawlucha'}},
                    {'id': 'o1', 'card': {'id': 'd_dre', 'key': 'dreepy'}},
                ],
            },
        }
        aud.observe_before_decision(poffin_pkt, {'decisionId': '1:30', 'operation': 'select', 'ids': ['o0', 'o1']})
        self.assertEqual(aud.summary()['bypassedHandEntryAbilities'], 1)

        # Nest Ball pulling Iron Leaves ex (220HP ex attacker) -> NOT flagged!
        nest_pkt = _end_action_packet(turn=2, current=0)
        nest_pkt['decision'] = {
            'id': '1:31', 'kind': 'choice',
            'choice': {
                'title': '巢穴球：选择最多1只基础宝可梦放入备战区', 'min': 0, 'max': 1,
                'options': [{'id': 'o0', 'card': {'id': 'd_il', 'key': 'ironLeaves'}}],
            },
        }
        aud.observe_before_decision(nest_pkt, {'decisionId': '1:31', 'operation': 'select', 'ids': ['o0']})
        self.assertEqual(aud.summary()['bypassedHandEntryAbilities'], 1)

        # Ultra Ball pulling Hawlucha to HAND -> NOT flagged!
        ub_pkt = _end_action_packet(turn=2, current=0)
        ub_pkt['decision'] = {
            'id': '1:32', 'kind': 'choice',
            'choice': {
                'title': '高级球：选择1只宝可梦加入手牌', 'min': 0, 'max': 1,
                'options': [{'id': 'o0', 'card': {'id': 'd_haw2', 'key': 'hawlucha'}}],
            },
        }
        aud.observe_before_decision(ub_pkt, {'decisionId': '1:32', 'operation': 'select', 'ids': ['o0']})
        self.assertEqual(aud.summary()['bypassedHandEntryAbilities'], 1)

    def test_attack_breaking_retreat(self):
        cat = _base_catalog()
        # Case 1: legal attack available, chooses retreat, retreat COMPLETES, then ends turn without attacking -> flagged!
        aud1 = HumanBlunderAuditor(0, cat)
        p_ret = _end_action_packet(
            turn=4, current=0,
            candidates=[
                {'id': 'a_atk', 'action': {'type': 'attack', 'id': 'a0', 'index': 0}, 'features': {}},
                {'id': 'a_ret', 'action': {'type': 'retreat'}, 'features': {}},
                {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
            ],
        )
        p_ret_done = _end_action_packet(
            turn=4, current=0,
            own_active={'id': 'b0', 'stack': [{'key': 'dreepy'}], 'damage': 0},
        )
        p_ret_done['info'] = {'lastActionResult': {'id': '1:4', 'seat': 0, 'type': 'retreat', 'status': 'completed'}}
        aud1.observe_before_decision(p_ret, {'decisionId': '1:4', 'actionId': 'a_ret'})
        aud1.observe_after_packet(p_ret_done)
        aud1.observe_before_decision(p_ret_done, {'decisionId': '1:4b', 'actionId': 'a_end'})
        aud1.observe_after_packet(_end_action_packet(turn=5, current=1))
        self.assertEqual(aud1.summary()['attackBreakingRetreats'], 1)

        # Case 1b (P1 regression): legal attack available, clicks retreat, CANCELS retreat, then ends turn -> MUST BE 0!
        aud_cancel = HumanBlunderAuditor(0, cat)
        aud_cancel.observe_before_decision(p_ret, {'decisionId': '1:4', 'actionId': 'a_ret'})
        p_ret_choice = _end_action_packet(turn=4, current=0)
        p_ret_choice['decision'] = {
            'id': '1:4c', 'kind': 'choice',
            'choice': {'title': '选择换入战斗场的备战宝可梦', 'min': 1, 'max': 1, 'options': [{'id': 'o0', 'mon': {'id': 'b0', 'stack': [{'key': 'dreepy'}]}}]},
        }
        aud_cancel.observe_before_decision(p_ret_choice, {'decisionId': '1:4c', 'operation': 'cancel', 'ids': []})
        p_ret_cancelled = _end_action_packet(turn=4, current=0)
        p_ret_cancelled['info'] = {'lastActionResult': {'id': '1:4', 'seat': 0, 'type': 'retreat', 'status': 'cancelled'}}
        aud_cancel.observe_after_packet(p_ret_cancelled)
        aud_cancel.observe_before_decision(p_ret_cancelled, {'decisionId': '1:4d', 'actionId': 'a_end'})
        aud_cancel.observe_after_packet(_end_action_packet(turn=5, current=1))
        self.assertEqual(aud_cancel.summary()['attackBreakingRetreats'], 0, 'Cancelled retreat must NOT count as attack-breaking retreat')

        # Case 1c (P1 regression without explicit choice cancel): lastActionResult.status == 'cancelled' alone must also clear pending retreat!
        aud_cancel2 = HumanBlunderAuditor(0, cat)
        aud_cancel2.observe_before_decision(p_ret, {'decisionId': '1:4', 'actionId': 'a_ret'})
        aud_cancel2.observe_after_packet(p_ret_cancelled)
        aud_cancel2.observe_before_decision(p_ret_cancelled, {'decisionId': '1:4d', 'actionId': 'a_end'})
        aud_cancel2.observe_after_packet(_end_action_packet(turn=5, current=1))
        self.assertEqual(aud_cancel2.summary()['attackBreakingRetreats'], 0)

        # Case 2: legal attack available, retreats to better attacker AND attacks -> NOT flagged!
        aud2 = HumanBlunderAuditor(0, cat)
        aud2.observe_before_decision(p_ret, {'decisionId': '1:4', 'actionId': 'a_ret'})
        aud2.observe_after_packet(p_ret_done)
        p_atk2 = _end_action_packet(
            turn=4, current=0,
            own_active={'id': 'b0', 'stack': [{'key': 'dreepy'}], 'damage': 0},
            candidates=[{'id': 'a_atk2', 'action': {'type': 'attack', 'id': 'b0', 'index': 0}, 'features': {}}],
        )
        aud2.observe_before_decision(p_atk2, {'decisionId': '1:4b', 'actionId': 'a_atk2'})
        aud2.observe_after_packet(_end_action_packet(turn=5, current=1))
        self.assertEqual(aud2.summary()['attackBreakingRetreats'], 0)

        # Case 3: NO legal attack before retreating -> NOT flagged!
        aud3 = HumanBlunderAuditor(0, cat)
        p_noatk = _end_action_packet(
            turn=4, current=0,
            candidates=[
                {'id': 'a_ret', 'action': {'type': 'retreat'}, 'features': {}},
                {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
            ],
        )
        aud3.observe_before_decision(p_noatk, {'decisionId': '1:4', 'actionId': 'a_ret'})
        aud3.observe_after_packet(p_ret_done)
        aud3.observe_after_packet(_end_action_packet(turn=5, current=1))
        self.assertEqual(aud3.summary()['attackBreakingRetreats'], 0)

    def test_ignored_public_lethal(self):
        cat = _base_catalog()
        # Opponent Charizard ex is ALREADY energized on board (missing == ''), opp has 2 prizes left,
        # own active is Gardevoir ex (310 HP, 140 damage -> 170 rem HP; Charizard base 180 + 30*2 = 240 >= 170, also dark weak x2!).
        ff_lethal = {
            'monsters': {
                'a_ex': {'maxHP': 310, 'attacks': []},
                'o_zard': {'maxHP': 330, 'attacks': [{'index': 0, 'costs': [{'cost': 'RR', 'missing': ''}]}]},
            }
        }
        aud = HumanBlunderAuditor(0, cat)
        # Turn 6: learner had non-end action (retreat), chose end instead
        p_t6 = _end_action_packet(
            turn=6, current=0,
            own_active={'id': 'a_ex', 'stack': [{'key': 'gardevoir'}], 'damage': 140},
            opp_active={'id': 'o_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            opp_prizes=[1, 2], own_prizes=[1, 2, 3, 4],
            field_facts=ff_lethal,
            candidates=[
                {'id': 'a_ret', 'action': {'type': 'retreat'}, 'features': {}},
                {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
            ],
        )
        aud.observe_before_decision(p_t6, {'decisionId': '1:6', 'actionId': 'a_end'})
        # Turn 7 begins with opponent's public lethal intact on board
        p_t7 = _end_action_packet(
            turn=7, current=1,
            own_active={'id': 'a_ex', 'stack': [{'key': 'gardevoir'}], 'damage': 140},
            opp_active={'id': 'o_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            opp_prizes=[1, 2], own_prizes=[1, 2, 3, 4],
            field_facts=ff_lethal,
        )
        aud.observe_after_packet(p_t7)
        # Opponent immediately KOs Gardevoir ex on Turn 7 and wins!
        p_win = json.loads(json.dumps(p_t7))
        p_win['observation']['state']['phase'] = 'finished'
        p_win['observation']['state']['winner'] = 1
        aud.observe_after_packet(p_win)
        self.assertEqual(aud.summary()['ignoredPublicLethals'], 1)

        # If opponent was NOT yet energized (missing == 'R'), must NOT count as public lethal!
        ff_not_ready = {
            'monsters': {
                'a_ex': {'maxHP': 310, 'attacks': []},
                'o_zard': {'maxHP': 330, 'attacks': [{'index': 0, 'costs': [{'cost': 'RR', 'missing': 'R'}]}]},
            }
        }
        aud2 = HumanBlunderAuditor(0, cat)
        aud2.observe_before_decision(p_t6, {'decisionId': '1:6', 'actionId': 'a_end'})
        p_t7_nr = json.loads(json.dumps(p_t7))
        p_t7_nr['observation']['fieldFacts'] = ff_not_ready
        aud2.observe_after_packet(p_t7_nr)
        aud2.observe_after_packet(p_win)
        self.assertEqual(aud2.summary()['ignoredPublicLethals'], 0)

    def test_ignored_public_lethal_adrena_cursed_blast_and_multi_target_combos(self):
        cat = _base_catalog()

        def run_lethal_case(own_active, own_bench, opp_active, opp_bench, own_prizes, opp_prizes, ff, stadium=None):
            aud = HumanBlunderAuditor(0, cat)
            p_t6 = _end_action_packet(
                turn=6, current=0,
                own_active=own_active, own_bench=own_bench,
                opp_active=opp_active, own_prizes=own_prizes, opp_prizes=opp_prizes,
                field_facts=ff,
                candidates=[
                    {'id': 'a_ret', 'action': {'type': 'retreat'}, 'features': {}},
                    {'id': 'a_end', 'action': {'type': 'end'}, 'features': {}},
                ],
            )
            p_t6['observation']['state']['players'][1]['bench'] = opp_bench
            if stadium is not None:
                p_t6['observation']['state']['stadium'] = {'card': {'key': stadium}}
            aud.observe_before_decision(p_t6, {'decisionId': '1:6', 'actionId': 'a_end'})
            p_t7 = json.loads(json.dumps(p_t6))
            p_t7['player'] = 1
            p_t7['observation']['state']['turn'] = 7
            p_t7['observation']['state']['current'] = 1
            aud.observe_after_packet(p_t7)
            p_win = json.loads(json.dumps(p_t7))
            p_win['observation']['state']['phase'] = 'finished'
            p_win['observation']['state']['winner'] = 1
            aud.observe_after_packet(p_win)
            return aud.summary()['ignoredPublicLethals']

        # 1) Munkidori `adrena` ability-only lethal (opp needs 1 prize, moves 30 damage onto 30-HP bench Budew)
        res_adrena = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0}],
            opp_active={'id': 'o_munki', 'stack': [{'key': 'munkidori'}], 'damage': 30, 'energies': [{'id': 'e_d', 'key': 'dark'}]},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1],
            ff={'monsters': {
                'a_zard': {'maxHP': 330, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'o_munki': {'maxHP': 110, 'energyPool': {'D': 1}, 'attacks': []},
            }},
        )
        self.assertEqual(res_adrena, 1, 'Energized Munkidori moving 30 onto 30-HP bench Budew for last prize is a public lethal')

        # 2) Dusknoir `cursedBlast` (130) + Dragapult `phantom` (200 + 60) 3-prize combo lethal!
        ff_dp = {'monsters': {
            'a_zard': {'maxHP': 330, 'attacks': []},
            'b_char': {'maxHP': 60, 'attacks': []},
            'b_psy': {'maxHP': 70, 'attacks': []},
            'o_dp': {'maxHP': 320, 'attacks': [{'index': 1, 'costs': [{'cost': 'RP', 'missing': ''}]}]},
            'o_dusk': {'maxHP': 160, 'attacks': []},
        }}
        res_combo = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_char', 'stack': [{'key': 'charmander'}], 'damage': 0}],
            opp_active={'id': 'o_dp', 'stack': [{'key': 'dragapult'}], 'damage': 0},
            opp_bench=[{'id': 'o_dusk', 'stack': [{'key': 'dusknoir'}], 'damage': 0}],
            own_prizes=[1, 2], opp_prizes=[1, 2, 3],
            ff=ff_dp,
        )
        self.assertEqual(res_combo, 1, 'Dusknoir 130 + Dragapult 200+60 taking 3 prizes is a public combo lethal')

        # 2b) Same board WITH Psyduck (`damp`) on bench -> Dusknoir blocked -> NOT a public lethal!
        res_damp = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[
                {'id': 'b_char', 'stack': [{'key': 'charmander'}], 'damage': 0},
                {'id': 'b_psy', 'stack': [{'key': 'psyduck'}], 'damage': 0},
            ],
            opp_active={'id': 'o_dp', 'stack': [{'key': 'dragapult'}], 'damage': 0},
            opp_bench=[{'id': 'o_dusk', 'stack': [{'key': 'dusknoir'}], 'damage': 0}],
            own_prizes=[1, 2], opp_prizes=[1, 2, 3],
            ff=ff_dp,
        )
        self.assertEqual(res_damp, 0, 'Psyduck damp blocks cursedBlast so combo is NOT public lethal')

        # 2c) Same board when learner only has 1 prize left -> Dusknoir self-KO would lose/tie -> NOT a public lethal!
        res_own1p = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_char', 'stack': [{'key': 'charmander'}], 'damage': 0}],
            opp_active={'id': 'o_dp', 'stack': [{'key': 'dragapult'}], 'damage': 0},
            opp_bench=[{'id': 'o_dusk', 'stack': [{'key': 'dusknoir'}], 'damage': 0}],
            own_prizes=[1], opp_prizes=[1, 2, 3],
            ff=ff_dp,
        )
        self.assertEqual(res_own1p, 0, 'Dusknoir cannot safely fire when learner has only 1 prize left')

        # 3) Grimmsnarl `shadowbullet` (180 active + 30 bench) 3-prize multi-target lethal!
        res_grimm = run_lethal_case(
            own_active={'id': 'a_gard', 'stack': [{'key': 'gardevoir'}], 'damage': 130},  # 180 rem HP (2 prizes)
            own_bench=[{'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0}],     # 30 rem HP (1 prize)
            opp_active={'id': 'o_grimm', 'stack': [{'key': 'marnieGrimmsnarl'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2, 3],
            ff={'monsters': {
                'a_gard': {'maxHP': 310, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'o_grimm': {'maxHP': 320, 'attacks': [{'index': 0, 'costs': [{'cost': 'DD', 'missing': ''}]}]},
            }},
        )
        self.assertEqual(res_grimm, 1, 'Grimmsnarl shadowbullet KOing active ex + 30-HP bench Budew for 3 prizes is a public lethal')

        # 4) Knapsack vs Greedy regression: opp needs 2 prizes; bench has 10-HP Hawlucha (1p) + 60-HP Latias ex (2p);
        # Dragapult (200+60) hits full-HP active Charizard (330 HP) + puts all 6 counters on Latias ex -> MUST detect lethal!
        ff_knap = {'monsters': {
            'a_zard': {'maxHP': 330, 'attacks': []},
            'b_haw': {'maxHP': 70, 'attacks': []},
            'b_latias': {'maxHP': 210, 'attacks': []},
            'b_rabsca': {'maxHP': 70, 'attacks': []},
            'o_dp': {'maxHP': 320, 'attacks': [{'index': 1, 'costs': [{'cost': 'RP', 'missing': ''}]}]},
        }}
        res_knap = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[
                {'id': 'b_haw', 'stack': [{'key': 'hawlucha'}], 'damage': 60},      # 10 HP left, 1 prize
                {'id': 'b_latias', 'stack': [{'key': 'latias'}], 'damage': 150},   # 60 HP left, 2 prizes
            ],
            opp_active={'id': 'o_dp', 'stack': [{'key': 'dragapult'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff=ff_knap,
        )
        self.assertEqual(res_knap, 1, 'Exact knapsack must pick 6-counter Latias ex (2p) over 1-counter Hawlucha (1p)')

        # 5) Rabsca (`sphere`) on bench protects Latias ex from Dragapult counter placement -> NOT lethal!
        res_rabsca = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[
                {'id': 'b_haw', 'stack': [{'key': 'hawlucha'}], 'damage': 60},
                {'id': 'b_latias', 'stack': [{'key': 'latias'}], 'damage': 150},
                {'id': 'b_rabsca', 'stack': [{'key': 'rabsca'}], 'damage': 0},
            ],
            opp_active={'id': 'o_dp', 'stack': [{'key': 'dragapult'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff=ff_knap,
        )
        self.assertEqual(res_rabsca, 0, 'Rabsca sphere protects bench from Phantom Dive counters')

        # 6) Shaymin (`flower`) on bench protects non-ex Budew from Grimmsnarl shadowbullet bench damage -> NOT lethal!
        res_shaymin = run_lethal_case(
            own_active={'id': 'a_gard', 'stack': [{'key': 'gardevoir'}], 'damage': 130},
            own_bench=[
                {'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0},
                {'id': 'b_shay', 'stack': [{'key': 'shaymin'}], 'damage': 0},
            ],
            opp_active={'id': 'o_grimm', 'stack': [{'key': 'marnieGrimmsnarl'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2, 3],
            ff={'monsters': {
                'a_gard': {'maxHP': 310, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'b_shay': {'maxHP': 80, 'attacks': []},
                'o_grimm': {'maxHP': 320, 'attacks': [{'index': 0, 'costs': [{'cost': 'DD', 'missing': ''}]}]},
            }},
        )
        self.assertEqual(res_shaymin, 0, 'Shaymin flower protects non-ex bench Budew from shadowbullet damage')

        # 7) Per-entity Munkidori adrena: 3 opp mons with 10 damage each + 1 Munkidori can ONLY move 10 (NOT 30!)
        res_split_dmg = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0}],  # 30 HP
            opp_active={'id': 'o_munki', 'stack': [{'key': 'munkidori'}], 'damage': 10, 'energies': [{'id': 'e_d', 'key': 'dark'}]},
            opp_bench=[
                {'id': 'o_b1', 'stack': [{'key': 'dreepy'}], 'damage': 10},
                {'id': 'o_b2', 'stack': [{'key': 'dreepy'}], 'damage': 10},
            ],
            own_prizes=[1, 2], opp_prizes=[1],
            ff={'monsters': {
                'a_zard': {'maxHP': 330, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'o_munki': {'maxHP': 110, 'energyPool': ['D'], 'attacks': []},
                'o_b1': {'maxHP': 70, 'attacks': []},
                'o_b2': {'maxHP': 70, 'attacks': []},
            }},
        )
        self.assertEqual(res_split_dmg, 0, 'Single Munkidori cannot merge 10+10+10 from 3 separate Pokemon')

        # 8) Luminous + another special energy (mist) turns luminous into 'C' -> Munkidori does NOT have Dark!
        res_lum_disabled = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0}],
            opp_active={'id': 'o_munki', 'stack': [{'key': 'munkidori'}], 'damage': 30, 'energies': [
                {'id': 'e_l', 'key': 'luminous'}, {'id': 'e_m', 'key': 'mist'},
            ]},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1],
            ff={'monsters': {
                'a_zard': {'maxHP': 330, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'o_munki': {'maxHP': 110, 'energyPool': ['C', 'C'], 'attacks': []},
            }},
        )
        self.assertEqual(res_lum_disabled, 0, 'Luminous paired with another special energy provides C, not D')

        # 8b) Solo luminous provides '*' -> Munkidori DOES have Dark!
        res_lum_solo = run_lethal_case(
            own_active={'id': 'a_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            own_bench=[{'id': 'b_budew', 'stack': [{'key': 'budew'}], 'damage': 0}],
            opp_active={'id': 'o_munki', 'stack': [{'key': 'munkidori'}], 'damage': 30, 'energies': [{'id': 'e_l', 'key': 'luminous'}]},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1],
            ff={'monsters': {
                'a_zard': {'maxHP': 330, 'attacks': []},
                'b_budew': {'maxHP': 30, 'attacks': []},
                'o_munki': {'maxHP': 110, 'energyPool': ['*'], 'attacks': []},
            }},
        )
        self.assertEqual(res_lum_solo, 1, 'Solo luminous energy provides wildcard D for Munkidori adrena')

        # 9) Full-HP Pikachu ex Resolute Heart (`endure`) survives 200+ single hit at 10 HP -> NOT lethal!
        res_endure = run_lethal_case(
            own_active={'id': 'a_pika', 'stack': [{'key': 'pikachu'}], 'damage': 0},
            own_bench=[{'id': 'b_dr', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
            opp_active={'id': 'o_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff={'monsters': {
                'a_pika': {'maxHP': 200, 'attacks': []},
                'b_dr': {'maxHP': 70, 'attacks': []},
                'o_zard': {'maxHP': 330, 'attacks': [{'index': 0, 'costs': [{'cost': 'RR', 'missing': ''}]}]},
            }},
        )
        self.assertEqual(res_endure, 0, 'Full-HP Pikachu ex endure survives single Charizard hit at 10 HP')

        # 10) Legacy Energy reduces direct-KO prizes by 1 (ex gives 1 prize instead of 2; opp needs 2 -> NOT lethal!)
        res_legacy = run_lethal_case(
            own_active={'id': 'a_gard', 'stack': [{'key': 'gardevoir'}], 'damage': 200, 'energies': [{'id': 'e_leg', 'key': 'legacyEnergy'}]},
            own_bench=[{'id': 'b_dr', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
            opp_active={'id': 'o_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff={'monsters': {
                'a_gard': {'maxHP': 310, 'attacks': []},
                'b_dr': {'maxHP': 70, 'attacks': []},
                'o_zard': {'maxHP': 330, 'attacks': [{'index': 0, 'costs': [{'cost': 'RR', 'missing': ''}]}]},
            }},
        )
        self.assertEqual(res_legacy, 0, 'Legacy Energy reduces direct KO on ex from 2 prizes to 1 prize')

        # 11) Neutralization Zone protects non-ex active from ex attack -> NOT lethal!
        res_neut = run_lethal_case(
            own_active={'id': 'a_munki', 'stack': [{'key': 'munkidori'}], 'damage': 0},
            own_bench=[{'id': 'b_dr', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
            opp_active={'id': 'o_zard', 'stack': [{'key': 'charizard'}], 'damage': 0},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1],
            ff={'monsters': {
                'a_munki': {'maxHP': 110, 'attacks': []},
                'b_dr': {'maxHP': 70, 'attacks': []},
                'o_zard': {'maxHP': 330, 'attacks': [{'index': 0, 'costs': [{'cost': 'RR', 'missing': ''}]}]},
            }},
            stadium='neutralization',
        )
        self.assertEqual(res_neut, 0, 'Neutralization Zone blocks ex attack damage onto non-ex')

        # 12) Vitality Band (+10) pushes 190 Gardevoir attack to 200 -> KOs 200-HP Latias ex (damaged 10) for lethal!
        res_vit = run_lethal_case(
            own_active={'id': 'a_lat', 'stack': [{'key': 'latias'}], 'damage': 10},  # 200 rem HP (not weak to P)
            own_bench=[{'id': 'b_dr', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
            opp_active={'id': 'o_gard', 'stack': [{'key': 'gardevoir'}], 'damage': 0, 'tool': {'id': 't_vit', 'key': 'vitality'}},
            opp_bench=[],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff={'monsters': {
                'a_lat': {'maxHP': 210, 'attacks': []},
                'b_dr': {'maxHP': 70, 'attacks': []},
                'o_gard': {'maxHP': 310, 'attacks': [{'index': 0, 'costs': [{'cost': 'PPC', 'missing': ''}]}]},
            }},
        )
        self.assertEqual(res_vit, 1, 'Vitality Band +10 reaches 200 damage KO on 200-HP Latias ex')

        # 13) Festival Lead (`festival` + `grounds` stadium) hits TWICE: 5 bench = 100 × 2 = 200 -> KOs 200-HP Latias ex!
        res_fest = run_lethal_case(
            own_active={'id': 'a_lat', 'stack': [{'key': 'latias'}], 'damage': 10},  # 200 rem HP
            own_bench=[{'id': 'b_dr', 'stack': [{'key': 'dreepy'}], 'damage': 0}],
            opp_active={'id': 'o_dip', 'stack': [{'key': 'dipplin'}], 'damage': 0},
            opp_bench=[{'id': f'ob{i}', 'stack': [{'key': 'dreepy'}], 'damage': 0} for i in range(5)],
            own_prizes=[1, 2], opp_prizes=[1, 2],
            ff={'monsters': {
                'a_lat': {'maxHP': 210, 'attacks': []},
                'b_dr': {'maxHP': 70, 'attacks': []},
                'o_dip': {'maxHP': 80, 'attacks': [{'index': 0, 'costs': [{'cost': 'G', 'missing': ''}]}]},
                **{f'ob{i}': {'maxHP': 70, 'attacks': []} for i in range(5)},
            }},
            stadium='grounds',
        )
        self.assertEqual(res_fest, 1, 'Festival Lead + Festival Grounds attacks twice (100 x 2 = 200) for lethal')

    def test_real_engine_tm_discard_and_poffin_hawlucha_and_phantom_overkill(self):
        """Drive the real JS engine (TrainingEnv) through:
        1) Real Buddy-Buddy Poffin pulling Hawlucha directly to bench -> bypassedHandEntryAbilities == 1
        2) Real Phantom Dive putting 6 counters on a 10-HP-left bench mon when another exists -> overkillDamageCounters == 1, overkillWastedCounters == 5
        3) Real TM Evolution discarded on T2, followed by T4->T5 without TM -> wastedTempTools == 1 (NO double count!)
        """
        script = r"""
import {Game} from './dist/engine.js';
import {CARDS} from './dist/data.js';
import {visibleBattleState} from './dist/battle-records.js';
import {trainingFieldFacts} from './training/features.mjs';
import {numericChoiceValue} from './server/ai-policy.mjs';

const mkCard = (key, id) => ({key, id});
const mkMon = (key, id, damage=0, energies=[], tool=null) => ({
  id, stack: [mkCard(key, id+'_c')], damage, energies, tool,
  status: null, poisoned: false, burned: false, played: 0, evolved: 0,
  attackBlockedTurn: -1, attackBlockedReason: '', retreatBlockedTurn: -1,
});
const makeState = () => ({
  version: 1, phase: 'play', turn: 2, current: 0, first: 1,
  setupDone: [true, true], stadium: null, winner: null, reason: '', logs: [],
  players: [
    {
      name: 'P0', turns: 1, flags: {}, mulligans: 0, koTurn: -1, damageKoTurn: -1, angeliteBlockedTurn: -1,
      active: mkMon('dragapult', 'm_p0_act', 0, [mkCard('fire', 'e1'), mkCard('psychic', 'e2')], mkCard('tm', 'tm_real_1')),
      bench: [mkMon('dreepy', 'm_p0_b1')],
      hand: [mkCard('poffin', 'c_poffin')],
      deck: [mkCard('hawlucha', 'c_haw'), mkCard('dreepy', 'c_dr2'), mkCard('fire', 'd1'), mkCard('fire', 'd2'), mkCard('fire', 'd3')],
      discard: [], prizes: [mkCard('fire', 'p1'), mkCard('fire', 'p2')],
    },
    {
      name: 'P1', turns: 1, flags: {}, mulligans: 0, koTurn: -1, damageKoTurn: -1, angeliteBlockedTurn: -1,
      active: mkMon('charizard', 'm_p1_act', 0, []),
      bench: [mkMon('dreepy', 'm_p1_b1', 60), mkMon('munkidori', 'm_p1_b2', 0)],
      hand: [],
      deck: [mkCard('fire', 'od1'), mkCard('fire', 'od2'), mkCard('fire', 'od3'), mkCard('fire', 'od4')],
      discard: [], prizes: [mkCard('fire', 'op1'), mkCard('fire', 'op2')],
    },
  ],
});

const g = new Game(makeState(), () => 0.5);
const events = [];
const snap = (seat=0, decision=null) => ({
  player: seat,
  observation: {state: visibleBattleState({...g.s, logs: g.s.logs.slice(-12)}, seat), fieldFacts: trainingFieldFacts(g, seat)},
  decision,
  info: {},
});

let choiceIdx = 0;
const makeChoose = (pickFn) => async (spec) => {
  const ordered = [...spec.options];
  const opts = ordered.map((o, i) => ({...structuredClone(o), id: `o${i}`, ...(numericChoiceValue(o)!==null?{value:numericChoiceValue(o)}:{})}));
  const did = `1:c${choiceIdx++}`;
  const pkt = snap(spec.owner, {id: did, kind: 'choice', choice: {title: spec.title, min: spec.min, max: spec.max, options: opts}});
  const selIds = pickFn(spec, opts);
  events.push({kind: 'before', packet: pkt, selection: {decisionId: did, operation: 'select', ids: selIds}});
  const raw = selIds.map(sid => ordered[Number(sid.slice(1))].id);
  return raw;
};

// 1) Play Buddy-Buddy Poffin and pick Hawlucha directly to bench!
await g.act({type: 'play', id: 'c_poffin'}, makeChoose((spec, opts) => {
  const haw = opts.find(o => o.card?.key === 'hawlucha');
  return [haw.id];
}));
events.push({kind: 'after', packet: snap(0)});

// 2) Attack with Dragapult Phantom Dive (index 1), dump all 6 counters onto 10-HP-left dreepy!
const atkPkt = snap(0, {id: '1:atk', kind: 'action', candidates: [{id: 'a0', action: {type: 'attack', id: 'm_p0_act', index: 1}, features: {}}]});
events.push({kind: 'before', packet: atkPkt, selection: {decisionId: '1:atk', actionId: 'a0'}});
await g.act({type: 'attack', id: 'm_p0_act', index: 1}, makeChoose((spec, opts) => {
  if (spec.title.includes('选择放置伤害指示物的备战目标')) {
    return [opts.find(o => o.mon?.id === 'm_p1_b1').id];
  }
  if (spec.title.includes('分配几个')) {
    return [opts.find(o => o.value === 6).id];
  }
  return opts.slice(0, Math.max(1, spec.min)).map(o => o.id);
}));
// T2 ends -> TM Evolution discarded at end of T2 -> T3 begins!
events.push({kind: 'after', packet: snap(1)});

// 3) T3 opponent ends -> T4 learner ends (no TM on T4) -> T5 begins (T2 TM discard log is STILL in logs!)
await g.act({type: 'end'}, makeChoose((s, o) => []));
events.push({kind: 'after', packet: snap(0)});
const endT4 = snap(0, {id: '1:t4end', kind: 'action', candidates: [{id: 'a0', action: {type: 'end'}, features: {}}]});
events.push({kind: 'before', packet: endT4, selection: {decisionId: '1:t4end', actionId: 'a0'}});
await g.act({type: 'end'}, makeChoose((s, o) => []));
events.push({kind: 'after', packet: snap(1)});

console.log(JSON.stringify({cards: Object.fromEntries(Object.entries(CARDS).map(([k, v]) => [k, {kind: v.kind, ex: v.ex, hp: v.hp, basic: v.basic, energy: v.energy, type: v.type, weak: v.weak, resist: v.resist, ability: v.ability, attacks: v.attacks}])), events}));
"""
        proc = subprocess.run(['node', '--input-type=module', '-e', script], cwd=str(ROOT), capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout)
        aud = HumanBlunderAuditor(0, {'cards': payload['cards']})
        for ev in payload['events']:
            if ev['kind'] == 'before':
                aud.observe_before_decision(ev['packet'], ev['selection'])
            else:
                aud.observe_after_packet(ev['packet'])
        s = aud.summary()
        self.assertEqual(s['bypassedHandEntryAbilities'], 1, f'Real Poffin->Hawlucha must trigger bypass audit: {s}')
        self.assertEqual(s['overkillDamageCounters'], 1, f'Real Phantom Dive 6-on-10HP must trigger overkill audit: {s}')
        self.assertEqual(s['overkillWastedCounters'], 5, f'Real Phantom Dive must report 5 wasted counters: {s}')
        self.assertEqual(s['wastedTempTools'], 1, f'Real T2 TM discard must count EXACTLY once even after T4->T5: {s}')

        agg = aggregate_human_audits([{'humanAudit': s}])
        self.assertEqual(agg['overkillDamageCounters'], 1)
        self.assertEqual(agg['overkillWastedCounters'], 5)
        self.assertEqual(agg['bypassedHandEntryAbilities'], 1)


if __name__ == '__main__':
    unittest.main()
