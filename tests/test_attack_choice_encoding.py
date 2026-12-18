import json
import subprocess
import unittest
from pathlib import Path
import numpy as np
from training.pokemon_env import PokemonEnv
from training.ppo_inference import PPOInferenceService
from training.rl.choices import ChoiceController
from training.rl.encoding import ENCODER_VERSION, Encoder

ROOT = Path(__file__).resolve().parents[1]


def _run_node_json(script):
    proc = subprocess.run(
        ['node', '--input-type=module', '-e', script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


class TestAttackChoiceEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with PokemonEnv(size=1, max_steps=40, max_turns=20) as env:
            cls.catalog = env.catalog()
        cls.encoder = Encoder(cls.catalog)
        cls.v5_encoder = Encoder(cls.catalog, encoder_version=5)

    def test_night_joker_distinguishes_same_mon_moves_and_protection(self):
        script = r"""
import {Game} from './dist/engine.js';
import {DECKS} from './dist/data.js';
import {trainingActionFacts, trainingChoiceFacts} from './training/decision-facts.mjs';
import {trainingFieldFacts} from './training/features.mjs';
import {visibleBattleState} from './dist/battle-records.js';

function mon(id, keys, {energies=[], damage=0}={}) {
  return {id, stack: keys.map((k,i)=>({key:k, id:`${id}-s${i}`})), energies: energies.map((k,i)=>({key:k, id:`${id}-e${i}`})), tool:null, damage, born:0, evolved:-1, used:-1, status:null};
}
function makeGame({zoroEnergies=['dark','dark'], oppBenchProtected=false}={}) {
  const deck = DECKS.find(d=>d.id==='preset-n-zoroark').list;
  const p0 = {name:'P0', deckId:'preset-n-zoroark', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'dark',id:'p0'}],
    active: mon('0-z', ['nZorua','nZoroark'], {energies: zoroEnergies}),
    bench: [mon('0-r', ['nReshiram']), mon('0-d', ['nDarumaka','nDarmanitan'])],
    turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false};
  const p1 = {name:'P1', deckId:'preset-festival', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'grass',id:'p1'}],
    active: mon('1-a', ['applinGrass','dipplin']),
    bench: oppBenchProtected ? [mon('1-b', ['grookey'], {energies:['mist']}), mon('1-s', ['rellor','rabsca'])] : [mon('1-b', ['grookey'])],
    turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false};
  return new Game({version:1, phase:'play', turn:4, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[], players:[p0,p1]});
}
function buildChoicePacket(g) {
  const action = {type:'attack', id:'0-z', index:0};
  const rootFacts = trainingActionFacts(g, 0, action);
  const spec = {title:'暗夜王牌：选择自己备战N的宝可梦的招式', min:1, max:1, owner:0, options: g.nightChoices()};
  const ctx = {seat:0, action, selections:[], decisionIndex:1, cardId:null, cardKey:'nZoroark'};
  const cFacts = trainingChoiceFacts(g, 0, spec, ctx);
  const options = spec.options.map((o, i) => ({
    ...structuredClone(o), id:`o${i}`,
    ruleFacts: {kind: cFacts.kind, options: cFacts.options.filter(f => f.optionId === o.id)},
  }));
  const state = visibleBattleState(g.s, 0);
  return {
    rootFacts,
    packet: {
      episode:1, steps:1, player:0,
      observation:{state, knownDeckTop:{cards:[]}, fieldFacts: trainingFieldFacts(g, 0)},
      rewards:[0,0], terminated:false, truncated:false,
      info:{actionContext: ctx},
      decision:{id:'1:1', kind:'choice', allowedOperations:['select'], choice:{title:spec.title, min:1, max:1, options}},
    },
  };
}
const ready = buildChoicePacket(makeGame({zoroEnergies:['dark','dark'], oppBenchProtected:false}));
const lowE = buildChoicePacket(makeGame({zoroEnergies:['dark'], oppBenchProtected:false}));
const prot = buildChoicePacket(makeGame({zoroEnergies:['dark','dark'], oppBenchProtected:true}));
console.log(JSON.stringify({ready, lowE, prot}));
"""
        data = _run_node_json(script)
        # 1) Root attack sees full upper bound (170 dmg & KO on 80 HP Dipplin)
        root_atk = data['ready']['rootFacts']['options'][0]['before']['attacks'][0]
        self.assertTrue(root_atk['usable'])
        self.assertTrue(root_atk['damageKnown'])
        self.assertEqual(root_atk['damageUpperBound'], 170)
        self.assertTrue(root_atk['knockOutPossible'])

        # 2) Insufficient energy: usable=False, missing='D', but counterfactual damage still known!
        low_atk = data['lowE']['rootFacts']['options'][0]['before']['attacks'][0]
        self.assertFalse(low_atk['usable'])
        self.assertEqual(low_atk['costs'][0]['missing'], 'D')
        self.assertTrue(low_atk['damageKnown'])
        self.assertEqual(low_atk['damageUpperBound'], 170)

        # 3) Encoded v7 choice options MUST clearly distinguish 力量愤怒(0) vs 纯真火焰(170) and 复燃(0) vs 焚身加农炮(90+90)
        pkt = data['ready']['packet']
        ctrl = ChoiceController(pkt)
        enc = self.encoder.encode(pkt, controller=ctrl)
        opts = pkt['decision']['choice']['options']
        idx_rage = next(i for i, o in enumerate(opts) if '力量愤怒' in o['label'])
        idx_flame = next(i for i, o in enumerate(opts) if '纯真火焰' in o['label'])
        idx_back = next(i for i, o in enumerate(opts) if '复燃' in o['label'])
        idx_cannon = next(i for i, o in enumerate(opts) if '焚身加农炮' in o['label'])

        # Distinct mode IDs (no longer collapsed to 0!)
        self.assertGreater(int(enc.candidate_modes[idx_rage]), 0)
        self.assertGreater(int(enc.candidate_modes[idx_flame]), 0)
        self.assertNotEqual(int(enc.candidate_modes[idx_rage]), int(enc.candidate_modes[idx_flame]))
        self.assertNotEqual(int(enc.candidate_modes[idx_back]), int(enc.candidate_modes[idx_cannon]))

        # Distinct numeric attack_choice slices
        sl_rage = enc.candidates[idx_rage, self.encoder.effect_offset + 33:]
        sl_flame = enc.candidates[idx_flame, self.encoder.effect_offset + 33:]
        sl_back = enc.candidates[idx_back, self.encoder.effect_offset + 33:]
        sl_cannon = enc.candidates[idx_cannon, self.encoder.effect_offset + 33:]
        self.assertFalse(np.allclose(sl_rage, sl_flame))
        self.assertFalse(np.allclose(sl_back, sl_cannon))
        # Rage=0 dmg, Flame=170/600 dmg & KO=1
        self.assertAlmostEqual(float(sl_rage[6]), 0.0, places=5)
        self.assertAlmostEqual(float(sl_flame[6]), 170.0 / 600.0, places=5)
        self.assertEqual(float(sl_flame[8]), 1.0)
        # Cannon has benchHpLoss > 0, resourceCost=1, multiTarget=1
        self.assertGreater(float(sl_cannon[11]), 0.0)
        self.assertEqual(float(sl_cannon[14]), 1.0)
        self.assertEqual(float(sl_cannon[16]), 1.0)

        # 4) Bench protection (Rabsca sphere) reduces Cannon's benchHpLoss to 0!
        prot_pkt = data['prot']['packet']
        prot_ctrl = ChoiceController(prot_pkt)
        prot_enc = self.encoder.encode(prot_pkt, controller=prot_ctrl)
        sl_cannon_prot = prot_enc.candidates[idx_cannon, self.encoder.effect_offset + 33:]
        self.assertAlmostEqual(float(sl_cannon_prot[11]), 0.0, places=5)
        self.assertEqual(float(sl_cannon_prot[12]), 0.0)

    def test_copy_chain_and_zero_damage_utility_moves(self):
        script = r"""
import {Game} from './dist/engine.js';
import {DECKS} from './dist/data.js';
import {trainingActionFacts, trainingChoiceFacts} from './training/decision-facts.mjs';
import {trainingFieldFacts} from './training/features.mjs';
import {visibleBattleState} from './dist/battle-records.js';

function mon(id, keys, {energies=[]}={}) {
  return {id, stack: keys.map((k,i)=>({key:k, id:`${id}-s${i}`})), energies: energies.map((k,i)=>({key:k, id:`${id}-e${i}`})), tool:null, damage:0, born:0, evolved:-1, used:-1, status:null};
}
const deck = DECKS.find(d=>d.id==='preset-n-zoroark').list;
// Case A: Mew ex copies opponent N's Zoroark ex's nightJoker -> chains into own bench N's Reshiram!
const gChain = new Game({
  version:1, phase:'play', turn:4, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[],
  players:[
    {name:'P0', deckId:'preset-n-zoroark', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'dark',id:'p0'}],
     active: mon('0-mew', ['mew'], {energies:['dark','dark','dark']}),
     bench: [mon('0-r', ['nReshiram'])],
     turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
    {name:'P1', deckId:'preset-n-zoroark', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'dark',id:'p1'}],
     active: mon('1-z', ['nZorua','nZoroark']), bench:[],
     turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
  ],
});
const act = {type:'attack', id:'0-mew', index:0};
const rootChain = trainingActionFacts(gChain, 0, act);
const copySpec = {title:'基因侵入：选择对方战斗宝可梦的1个招式', min:1, max:1, owner:0,
  options: gChain.copyOptions().map(a=>({id:String(a.index), label:`${a.name} ${a.damageText||a.damage||'—'}`}))};
const copyCtx = {seat:0, action:act, selections:[], decisionIndex:1, cardId:null, cardKey:'mew'};
const copyFacts = trainingChoiceFacts(gChain, 0, copySpec, copyCtx);

const nightSpec = {title:'暗夜王牌：选择自己备战N的宝可梦的招式', min:1, max:1, owner:0, options: gChain.nightChoices()};
const nightCtx = {seat:0, action:act, selections:[{title:copySpec.title, optionIds:['0'], cards:[], targets:[]}], decisionIndex:1, cardId:null, cardKey:'mew'};
const nightFacts = trainingChoiceFacts(gChain, 0, nightSpec, nightCtx);

// Case B: Mew ex copies opponent Joltik's 0-damage utility attack joltCharge!
const gUtil = new Game({
  version:1, phase:'play', turn:4, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[],
  players:[
    {name:'P0', deckId:'preset-joltik', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'lightning',id:'p0'}],
     active: mon('0-mew', ['mew'], {energies:['grass','grass','grass']}), bench:[],
     turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
    {name:'P1', deckId:'preset-joltik', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'lightning',id:'p1'}],
     active: mon('1-j', ['joltik']), bench:[],
     turns:2, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
  ],
});
const utilSpec = {title:'基因侵入：选择对方战斗宝可梦的1个招式', min:1, max:1, owner:0,
  options: gUtil.copyOptions().map(a=>({id:String(a.index), label:`${a.name} ${a.damageText||a.damage||'—'}`}))};
const utilFacts = trainingChoiceFacts(gUtil, 0, utilSpec, {seat:0, action:act, selections:[], decisionIndex:1, cardId:null, cardKey:'mew'});
const utilOpts = utilSpec.options.map((o,i)=>({...structuredClone(o), id:`o${i}`, ruleFacts:{kind:utilFacts.kind, options:utilFacts.options.filter(f=>f.optionId===o.id)}}));
const utilPacket = {
  episode:1, steps:1, player:0,
  observation:{state:visibleBattleState(gUtil.s,0), knownDeckTop:{cards:[]}, fieldFacts:trainingFieldFacts(gUtil,0)},
  rewards:[0,0], terminated:false, truncated:false,
  info:{actionContext:{seat:0, action:act, selections:[], cardKey:'mew'}},
  decision:{id:'1:2', kind:'choice', allowedOperations:['select'], choice:{title:utilSpec.title, min:1, max:1, options:utilOpts}},
};
console.log(JSON.stringify({rootChain, copyFacts, nightFacts, utilFacts, utilPacket}));
"""
        data = _run_node_json(script)
        # Copy chain root sees 170 damage through Mew -> Zoroark -> Reshiram!
        self.assertEqual(data['rootChain']['options'][0]['before']['attacks'][0]['damageUpperBound'], 170)
        # Step 1 (copy choice) sees 170 damage for nightJoker option!
        self.assertEqual(data['copyFacts']['options'][0]['damage'], 170)
        # Step 2 (nested nightJoker choice) distinguishes Rage (0) vs Innocent Flame (170)!
        nf_opts = data['nightFacts']['options']
        self.assertEqual(len(nf_opts), 2)
        self.assertEqual(nf_opts[0]['damage'], 0)
        self.assertEqual(nf_opts[1]['damage'], 170)

        # Zero-damage utility attack (joltCharge) has noDamage=True, utility=True, damage=0
        u_opt = data['utilFacts']['options'][0]
        self.assertTrue(u_opt['noDamage'])
        self.assertTrue(u_opt['utility'])
        self.assertEqual(u_opt['damage'], 0)
        u_pkt = data['utilPacket']
        u_enc = self.encoder.encode(u_pkt, controller=ChoiceController(u_pkt))
        sl_util = u_enc.candidates[0, self.encoder.effect_offset + 33:]
        self.assertEqual(float(sl_util[0]), 1.0)  # attack_choice flag
        self.assertEqual(float(sl_util[4]), 1.0)  # noDamage
        self.assertEqual(float(sl_util[5]), 1.0)  # utility
        self.assertEqual(float(sl_util[6]), 0.0)  # damage

    def test_copy_phantom_dive_counter_ko_and_protection_separate_from_direct_bench_damage(self):
        script = r"""
import {Game} from './dist/engine.js';
import {DECKS} from './dist/data.js';
import {trainingActionFacts, trainingChoiceFacts} from './training/decision-facts.mjs';
import {trainingFieldFacts} from './training/features.mjs';
import {visibleBattleState} from './dist/battle-records.js';

function mon(id, keys, {energies=[], damage=0}={}) {
  return {id, stack: keys.map((k,i)=>({key:k, id:`${id}-s${i}`})), energies: energies.map((k,i)=>({key:k, id:`${id}-e${i}`})), tool:null, damage, born:0, evolved:-1, used:-1, status:null};
}
const deck = DECKS.find(d=>d.id==='preset-dragapult').list;
function runCase(benchProtected) {
  const g = new Game({
    version:1, phase:'play', turn:6, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[],
    players:[
      {name:'P0', deckId:'preset-gardevoir', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'psychic',id:'p0'}],
       active: mon('0-mew', ['mew'], {energies:['psychic','psychic','psychic']}), bench:[],
       turns:3, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
      {name:'P1', deckId:'preset-dragapult', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'fire',id:'p1'}],
       active: mon('1-dp', ['dreepy','drakloak','dragapult'], {damage:0}),
       bench: [mon('1-gr', ['grookey'], {damage:40, energies: benchProtected ? ['mist'] : []})],
       turns:3, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
    ],
  });
  const act = {type:'attack', id:'0-mew', index:0};
  const rootFacts = trainingActionFacts(g, 0, act);
  const copySpec = {title:'基因侵入：选择对方战斗宝可梦的1个招式', min:1, max:1, owner:0,
    options: g.copyOptions().map(a=>({id:String(a.index), label:`${a.name} ${a.damageText||a.damage||'—'}`}))};
  const copyFacts = trainingChoiceFacts(g, 0, copySpec, {seat:0, action:act, selections:[], decisionIndex:1, cardId:null, cardKey:'mew'});
  const options = copySpec.options.map((o,i)=>({...structuredClone(o), id:`o${i}`, ruleFacts:{kind:copyFacts.kind, options:copyFacts.options.filter(f=>f.optionId===o.id)}}));
  const pkt = {
    episode:1, steps:1, player:0,
    observation:{state:visibleBattleState(g.s,0), knownDeckTop:{cards:[]}, fieldFacts:trainingFieldFacts(g,0)},
    rewards:[0,0], terminated:false, truncated:false,
    info:{actionContext:{seat:0, action:act, selections:[], cardKey:'mew'}},
    decision:{id:'1:3', kind:'choice', allowedOperations:['select'], choice:{title:copySpec.title, min:1, max:1, options}},
  };
  return {rootFacts, copyFacts, pkt};
}
console.log(JSON.stringify({open: runCase(false), protected: runCase(true)}));
"""
        data = _run_node_json(script)
        # Unprotected 30 HP bench Grookey: Phantom Dive (index 1) has active=200 (not KO on 320 HP Dragapult),
        # direct benchHpLoss=0 (not conflated with direct bench damage!), counterHpLoss=30, counterKnockOut=True, knockOut=True!
        self.assertTrue(data['open']['rootFacts']['options'][0]['before']['attacks'][0]['knockOutPossible'])
        pd_open = next(o for o in data['open']['copyFacts']['options'] if o['attackIndex'] == 1)
        self.assertEqual(pd_open['benchHpLoss'], 0)
        self.assertFalse(pd_open['benchKnockOut'])
        self.assertEqual(pd_open['counterHpLoss'], 30)
        self.assertTrue(pd_open['counterKnockOut'])
        self.assertTrue(pd_open['knockOut'])

        pkt_open = data['open']['pkt']
        enc_open = self.encoder.encode(pkt_open, controller=ChoiceController(pkt_open))
        sl_open = enc_open.candidates[1, self.encoder.effect_offset + 33:]
        self.assertEqual(float(sl_open[8]), 1.0)             # overall knockOut
        self.assertAlmostEqual(float(sl_open[11]), 0.0)      # direct benchHpLoss stays 0
        self.assertAlmostEqual(float(sl_open[17]), 30.0 / 600.0, places=5)  # counterHpLoss
        self.assertEqual(float(sl_open[18]), 1.0)            # counterKnockOut

        # Protected bench Grookey (Mist Energy): counterHpLoss=0, counterKnockOut=False, knockOut=False!
        self.assertFalse(data['protected']['rootFacts']['options'][0]['before']['attacks'][0]['knockOutPossible'])
        pd_prot = next(o for o in data['protected']['copyFacts']['options'] if o['attackIndex'] == 1)
        self.assertEqual(pd_prot['counterHpLoss'], 0)
        self.assertFalse(pd_prot['counterKnockOut'])
        self.assertFalse(pd_prot['knockOut'])

    def test_original_and_copied_attack_root_previews_match_for_bench_ko_and_protection(self):
        script = r"""
import {Game} from './dist/engine.js';
import {DECKS} from './dist/data.js';
import {trainingActionFacts} from './training/decision-facts.mjs';

function mon(id, keys, {energies=[], damage=0}={}) {
  return {id, stack: keys.map((k,i)=>({key:k, id:`${id}-s${i}`})), energies: energies.map((k,i)=>({key:k, id:`${id}-e${i}`})), tool:null, damage, born:0, evolved:-1, used:-1, status:null};
}
const deck = DECKS.find(d=>d.id==='preset-dragapult').list;
function evalPhantom(useMew, benchProtected) {
  const activeMon = useMew
    ? mon('0-mew', ['mew'], {energies:['psychic','psychic','psychic']})
    : mon('0-dp', ['dreepy','drakloak','dragapult'], {energies:['fire','psychic']});
  const atkIndex = useMew ? 0 : 1;
  const g = new Game({
    version:1, phase:'play', turn:6, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[],
    players:[
      {name:'P0', deckId:'preset-dragapult', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'psychic',id:'p0'}],
       active: activeMon, bench:[], turns:3, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
      {name:'P1', deckId:'preset-dragapult', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'fire',id:'p1'}],
       active: mon('1-dp', ['dreepy','drakloak','dragapult'], {damage:0}),
       bench: [mon('1-gr', ['grookey'], {damage:40, energies: benchProtected ? ['mist'] : []})],
       turns:3, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
    ],
  });
  const facts = trainingActionFacts(g, 0, {type:'attack', id:activeMon.id, index:atkIndex});
  const atk = facts.options[0].before.attacks.find(a=>a.index===atkIndex);
  return {
    damageKnown: atk.damageKnown,
    damageUpperBound: atk.damageUpperBound,
    hpLossUpperBound: atk.hpLossUpperBound,
    knockOutPossible: atk.knockOutPossible,
  };
}
function evalScream(hasRabsca) {
  const g = new Game({
    version:1, phase:'play', turn:8, first:1, current:0, setupDone:[true,true], stadium:null, winner:null, reason:null, logs:[],
    players:[
      {name:'P0', deckId:'preset-gardevoir', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'psychic',id:'p0'}],
       active: mon('0-st', ['screamTail'], {damage:40, energies:['psychic','psychic']}), bench:[],
       turns:4, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
      {name:'P1', deckId:'preset-dragapult', deckList:{...deck}, deck:[], hand:[], discard:[], prizes:[{key:'fire',id:'p1'}],
       active: mon('1-dp', ['dreepy','drakloak','dragapult'], {damage:0}),
       bench: [
         mon('1-gr', ['grookey'], {damage:0}),
         ...(hasRabsca ? [mon('1-rab', ['rellor','rabsca'])] : []),
       ],
       turns:4, mulligans:0, flags:{}, lastKO:false, lastDamageKO:false, koNow:false, damageKoNow:false},
    ],
  });
  const facts = trainingActionFacts(g, 0, {type:'attack', id:'0-st', index:1});
  const atk = facts.options[0].before.attacks.find(a=>a.index===1);
  return {knockOutPossible: atk.knockOutPossible, damageUpperBound: atk.damageUpperBound};
}
console.log(JSON.stringify({
  origOpen: evalPhantom(false, false),
  copyOpen: evalPhantom(true, false),
  origProt: evalPhantom(false, true),
  copyProt: evalPhantom(true, true),
  screamOpen: evalScream(false),
  screamRabsca: evalScream(true),
}));
"""
        data = _run_node_json(script)
        # Original Dragapult Phantom Dive and Mew copied Phantom Dive MUST agree identically!
        self.assertEqual(data['origOpen'], data['copyOpen'])
        self.assertTrue(data['origOpen']['knockOutPossible'])
        self.assertEqual(data['origProt'], data['copyProt'])
        self.assertFalse(data['origProt']['knockOutPossible'])
        # Normal direct bench snipe (Scream Tail 80 dmg vs 70 HP bench Grookey) also reflects bench KO & Rabsca protection!
        self.assertTrue(data['screamOpen']['knockOutPossible'])
        self.assertFalse(data['screamRabsca']['knockOutPossible'])

    def test_v8_root_night_id_and_copy_index_are_distinct_with_per_variant_facts(self):
        script = """
import {Game} from './dist/engine.js';
import {trainingActionFacts} from './training/decision-facts.mjs';
import {trainingFieldFacts} from './training/features.mjs';
import {visibleBattleState} from './dist/battle-records.js';

function makeMon(id, keys, {energies = [], damage = 0} = {}) {
  return {
    id,
    stack: keys.map((key, i) => ({key, id: `${id}-s${i}`})),
    energies: energies.map((key, i) => ({key, id: `${id}-e${i}`})),
    tool: null, damage, born: 0, evolved: -1, used: -1, status: null,
  };
}

// 1) Root nightId expansion: N's Zoroark ex (0 dmg) + benched N's Reshiram (0-r/0 = 0 dmg rage20, 0-r/1 = 170 dmg KO!).
const gNight = new Game({
  version: 1, phase: 'play', turn: 6, first: 0, current: 0,
  setupDone: [true, true], stadium: null, winner: null, reason: '', logs: [],
  players: [
    {
      name: 'P0', deckList: {}, deckId: 'preset-n-zoroark', deck: [], hand: [], discard: [],
      prizes: [{key: 'dark', id: 'p0-0'}],
      active: makeMon('0-z', ['nZorua', 'nZoroark'], {energies: ['dark', 'dark'], damage: 0}),
      bench: [makeMon('0-r', ['nReshiram'])],
      turns: 3, mulligans: 0, flags: {}, lastKO: false, lastDamageKO: false, koNow: false, damageKoNow: false,
    },
    {
      name: 'P1', deckList: {}, deckId: 'preset-fire', deck: [], hand: [], discard: [],
      prizes: [{key: 'fire', id: 'p1-0'}],
      active: makeMon('1-c', ['charmander']), // 70 HP -> 0-r/0 deals 0 (no KO), 0-r/1 deals 170 (KO!)
      bench: [],
      turns: 3, mulligans: 0, flags: {}, lastKO: false, lastDamageKO: false, koNow: false, damageKoNow: false,
    },
  ],
});
const a0 = {type: 'attack', id: '0-z', index: 0, nightId: '0-r/0'};
const a1 = {type: 'attack', id: '0-z', index: 0, nightId: '0-r/1'};
const nightPacket = {
  episode: 1, steps: 1, player: 0,
  observation: {state: visibleBattleState(gNight.s, 0), knownDeckTop: {cards: []}, fieldFacts: trainingFieldFacts(gNight, 0)},
  rewards: [0, 0], terminated: false, truncated: false, info: {},
  decision: {
    id: '1:1', kind: 'action',
    candidates: [
      {id: 'a0', action: a0, features: {type: 'attack', sourceId: '0-z', cardKey: 'nZoroark', index: 0, nightId: '0-r/0', ruleFacts: trainingActionFacts(gNight, 0, a0)}},
      {id: 'a1', action: a1, features: {type: 'attack', sourceId: '0-z', cardKey: 'nZoroark', index: 0, nightId: '0-r/1', ruleFacts: trainingActionFacts(gNight, 0, a1)}},
    ],
  },
};

// 2) Root copyIndex expansion: Mew ex copying Flareon ex (copyIndex 0 = 130 dmg no KO vs 200 HP, copyIndex 1 = 280 dmg KO!).
const gCopy = new Game({
  version: 1, phase: 'play', turn: 6, first: 0, current: 0,
  setupDone: [true, true], stadium: null, winner: null, reason: '', logs: [],
  players: [
    {
      name: 'P0', deckList: {}, deckId: 'preset-gardevoir', deck: [], hand: [], discard: [],
      prizes: [{key: 'psychic', id: 'p0-0'}],
      active: makeMon('0-m', ['mew'], {energies: ['psychic', 'psychic', 'psychic']}),
      bench: [],
      turns: 3, mulligans: 0, flags: {}, lastKO: false, lastDamageKO: false, koNow: false, damageKoNow: false,
    },
    {
      name: 'P1', deckList: {}, deckId: 'preset-eevee-box', deck: [], hand: [], discard: [],
      prizes: [{key: 'fire', id: 'p1-0'}],
      active: makeMon('1-f', ['eevee', 'flareon'], {damage: 70}), // 270-70 = 200 HP -> 130 no KO, 280 KO!
      bench: [],
      turns: 3, mulligans: 0, flags: {}, lastKO: false, lastDamageKO: false, koNow: false, damageKoNow: false,
    },
  ],
});
const c0 = {type: 'attack', id: '0-m', index: 0, copyIndex: 0};
const c1 = {type: 'attack', id: '0-m', index: 0, copyIndex: 1};
const copyPacket = {
  episode: 1, steps: 1, player: 0,
  observation: {state: visibleBattleState(gCopy.s, 0), knownDeckTop: {cards: []}, fieldFacts: trainingFieldFacts(gCopy, 0)},
  rewards: [0, 0], terminated: false, truncated: false, info: {},
  decision: {
    id: '1:1', kind: 'action',
    candidates: [
      {id: 'a0', action: c0, features: {type: 'attack', sourceId: '0-m', cardKey: 'mew', index: 0, copyIndex: 0, ruleFacts: trainingActionFacts(gCopy, 0, c0)}},
      {id: 'a1', action: c1, features: {type: 'attack', sourceId: '0-m', cardKey: 'mew', index: 0, copyIndex: 1, ruleFacts: trainingActionFacts(gCopy, 0, c1)}},
    ],
  },
};
console.log(JSON.stringify({nightPacket, copyPacket}));
"""
        data = _run_node_json(script)
        # 1) Root nightId per-variant facts AND distinct v8 encoded vectors!
        npkt = data['nightPacket']
        n_m0 = npkt['decision']['candidates'][0]['features']['ruleFacts']['options'][0]['before']['attacks'][0]
        n_m1 = npkt['decision']['candidates'][1]['features']['ruleFacts']['options'][0]['before']['attacks'][0]
        self.assertEqual(n_m0['damageUpperBound'], 0)
        self.assertFalse(n_m0['knockOutPossible'])
        self.assertEqual(n_m1['damageUpperBound'], 170)
        self.assertTrue(n_m1['knockOutPossible'])

        n_enc = self.encoder.encode(npkt, ChoiceController(npkt, allow_concede=False))
        self.assertFalse(np.allclose(n_enc.candidates[0], n_enc.candidates[1]))
        self.assertEqual(int(n_enc.candidate_cards[0, 1]), self.encoder.ids['nReshiram'])
        self.assertEqual(int(n_enc.candidate_cards[1, 1]), self.encoder.ids['nReshiram'])

        # 2) Root copyIndex per-variant facts AND borrowed opponent active card key!
        cpkt = data['copyPacket']
        c_m0 = cpkt['decision']['candidates'][0]['features']['ruleFacts']['options'][0]['before']['attacks'][0]
        c_m1 = cpkt['decision']['candidates'][1]['features']['ruleFacts']['options'][0]['before']['attacks'][0]
        self.assertEqual(c_m0['damageUpperBound'], 130)
        self.assertFalse(c_m0['knockOutPossible'])
        self.assertEqual(c_m1['damageUpperBound'], 280)
        self.assertTrue(c_m1['knockOutPossible'])

        c_enc = self.encoder.encode(cpkt, ChoiceController(cpkt, allow_concede=False))
        self.assertFalse(np.allclose(c_enc.candidates[0], c_enc.candidates[1]))
        self.assertEqual(int(c_enc.candidate_cards[0, 1]), self.encoder.ids['flareon'])
        self.assertEqual(int(c_enc.candidate_cards[1, 1]), self.encoder.ids['flareon'])

    def test_behavior_counts_bench_and_counter_kos_as_not_missed(self):
        from training.rl.behavior import Behavior, summarize_behavior
        beh = Behavior()
        pkt = {
            'player': 0,
            'observation': {'state': {'phase': 'play', 'players': [{'active': {'stack': [{'key': 'dragapult'}]}}]}},
            'decision': {
                'id': '1:5', 'kind': 'action',
                'candidates': [{
                    'action': {'type': 'attack', 'id': '0-dp', 'index': 0},
                    'features': {'cardKey': 'dragapult', 'ruleFacts': {
                        'kind': 'attack',
                        'options': [{'targetId': '0-dp', 'before': {'attacks': [{'index': 0, 'usable': True, 'knockOutPossible': True}]}}],
                    }},
                }],
            },
        }
        # Bench counter KO (Phantom Dive) with activeKO=False, knockOuts=0, counterKOs=1 -> NOT missed!
        beh.start(pkt, 0)
        beh.settle({'info': {'lastActionResult': {'id': '1:5', 'status': 'completed', 'attack': {'hpLoss': 200, 'knockOuts': 0, 'activeKO': False, 'counterKOs': 1}}}})
        # Bench direct KO (Shadow Bullet) with activeKO=False, knockOuts=1, counterKOs=0 -> NOT missed!
        beh.start(pkt, 0)
        beh.settle({'info': {'lastActionResult': {'id': '1:5', 'status': 'completed', 'attack': {'hpLoss': 30, 'knockOuts': 1, 'activeKO': False, 'counterKOs': 0}}}})
        # Truly missed KO (all 0 / False) -> missed!
        beh.start(pkt, 0)
        beh.settle({'info': {'lastActionResult': {'id': '1:5', 'status': 'completed', 'attack': {'hpLoss': 30, 'knockOuts': 0, 'activeKO': False, 'counterKOs': 0}}}})
        self.assertEqual(beh.opportunities, 3)
        self.assertEqual(beh.missed, 1)
        agg = summarize_behavior([{
            'learnerDeck': 'preset-dragapult', 'terminated': True, 'winner': 0, 'learnerSeat': 0,
            'reason': '拿完全部奖赏卡', 'behavior': beh.summary(),
        }])
        self.assertEqual(agg['directKnockOuts'], 1)
        self.assertEqual(agg['counterKnockOuts'], 1)
        self.assertEqual(agg['knockOuts'], 2)
        self.assertEqual(agg['attacksByCard']['dragapult']['directKnockOuts'], 1)
        self.assertEqual(agg['attacksByCard']['dragapult']['counterKnockOuts'], 1)
        self.assertEqual(agg['attacksByCard']['dragapult']['knockOuts'], 2)

    def test_all_11_decks_have_zero_encoding_collisions(self):
        from training.rl.deck_variants import resolve_deck_split
        from training.rl.history import PolicyHistory
        from training.rl.teacher import TeacherClient

        all_11 = list(resolve_deck_split('all11'))

        def semantic_sig(packet, controller, token):
            d = packet['decision']
            if token.kind == 'action':
                cand = d['candidates'][token.index]
                a = cand['action']
                ck = (cand.get('features') or {}).get('cardKey')
                if a['type'] == 'play':
                    return ('action', 'play', ck)
                if a['type'] == 'setupReturn':
                    return ('action', 'setupReturn', a.get('id'), ck)
                return (
                    'action', a['type'], ck,
                    a.get('id') if a['type'] in ('ability', 'attack') else None,
                    a.get('index'), a.get('copyIndex'), a.get('nightId'),
                )
            if token.kind == 'option':
                opt = d['choice']['options'][token.index]
                if (opt.get('card') or {}).get('hidden'):
                    return ('option', 'hidden')
                if opt.get('mon') or opt.get('field'):
                    f = opt.get('field') or {}
                    return ('option', 'mon', f.get('owner'), f.get('zone'), f.get('slot'), opt.get('id'), opt.get('label'))
                if opt.get('card'):
                    return ('option', 'card', opt['card'].get('key'), opt.get('label'), opt.get('energyUnits'))
                return ('option', 'misc', opt.get('id'), opt.get('label'), opt.get('value'))
            if token.kind == 'plan':
                plan = controller.plans[token.index]
                return ('plan', plan.get('count'), tuple(sorted(plan.get('ids', []))) if 'ids' in plan else None, plan.get('damage'), plan.get('knockOut'))
            return (token.kind, token.index)

        # Cover all 11 preset decks (train8 + heldout3), including N's Zoroark and Mew-ex copy matchups.
        matchups = [(all_11[i], all_11[(i + 4) % len(all_11)], 6100 + i) for i in range(len(all_11))]
        decisions = 0
        seen_decks = set()
        with PokemonEnv(size=1, max_steps=600, max_turns=90) as env, TeacherClient() as teacher:
            for d0, d1, seed in matchups:
                p = env.reset(seed=seed, decks=[d0, d1], first=seed % 2)
                histories = [PolicyHistory(), PolicyHistory()]
                while p['decision'] is not None:
                    seat = p['player']
                    seen_decks.add(d0 if seat == 0 else d1)
                    d = p['decision']
                    ctrl = ChoiceController(p, plan_resources=True, allow_concede=False)
                    enc = self.encoder.encode(p, ctrl, histories[seat])
                    tokens, legal = ctrl.menu()
                    legal_idxs = [i for i, ok in enumerate(legal) if ok]
                    sigs = {i: semantic_sig(p, ctrl, tokens[i]) for i in legal_idxs}
                    decisions += 1

                    # 1) No two semantically distinct legal candidates may share identical encoded vectors!
                    for a_pos in range(len(legal_idxs)):
                        i = legal_idxs[a_pos]
                        for b_pos in range(a_pos + 1, len(legal_idxs)):
                            j = legal_idxs[b_pos]
                            if sigs[i] == sigs[j]:
                                continue
                            collided = (
                                int(enc.candidate_modes[i]) == int(enc.candidate_modes[j])
                                and np.array_equal(enc.candidate_cards[i], enc.candidate_cards[j])
                                and np.allclose(enc.candidates[i], enc.candidates[j], atol=1e-6)
                            )
                            self.assertFalse(
                                collided,
                                f'Encoding collision in {d0}_vs_{d1} seed={seed} turn={p["observation"]["state"]["turn"]} '
                                f'kind={d["kind"]}: {sigs[i]} vs {sigs[j]}',
                            )

                    # 2) Non-card/non-mon choice menus with distinct labels must not collapse to mode_id == 0!
                    if d['kind'] == 'choice':
                        opts = d['choice'].get('options', [])
                        if opts and all(not o.get('card') and not o.get('mon') and not o.get('field') and o.get('value') is None for o in opts):
                            opt_idxs = [i for i in legal_idxs if tokens[i].kind == 'option']
                            labels = [opts[tokens[i].index].get('label') for i in opt_idxs]
                            modes = [int(enc.candidate_modes[i]) for i in opt_idxs]
                            if len(set(labels)) > 1:
                                self.assertFalse(len(set(modes)) == 1 and modes[0] == 0, f'Unmapped choice modes for {d["choice"].get("title")}: {labels}')

                    p = env.step(teacher.decide(p))

        self.assertEqual(seen_decks, set(all_11))
        self.assertGreater(decisions, 500)

    def test_v8_schema_and_legacy_v5_v7_checkpoints_still_load_readonly(self):
        self.assertEqual(self.encoder.metadata['encoderVersion'], ENCODER_VERSION)
        self.assertEqual(self.encoder.candidate_dim, self.v5_encoder.candidate_dim + 22)
        self.assertEqual(Encoder(self.catalog, encoder_version=7).candidate_dim, self.v5_encoder.candidate_dim + 19)
        stage1 = ROOT / 'models' / 'ppo-stage1-best.pt'
        if stage1.is_file():
            service = PPOInferenceService(stage1, deterministic=True, threads=1)
            meta = service.init(self.catalog)
            self.assertEqual(service.encoder.metadata['encoderVersion'], 5)
            self.assertGreater(meta['steps'], 0)


if __name__ == '__main__':
    unittest.main()
