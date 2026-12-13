import {top,inPlay} from '../dist/engine.js';
import {attackEnergyCosts} from '../server/ai-energy-costs.mjs';

// Public field-derived numbers, not priorities, damage rewards or hidden-card estimates.
export function trainingFieldFacts(g,seat){
 const setup=g.s.phase==='setup',monsters={};
 for(const [owner,p]of g.s.players.entries()){
  if(setup&&owner!==seat)continue;
  for(const m of inPlay(p)){
   const attacks=[...top(m).attacks.map((attack,index)=>({attack,index})),...(!setup&&g.toolAttack(m)?[{attack:g.toolAttack(m),index:99}]:[])];
   monsters[m.id]={maxHP:setup?top(m).hp:g.maxHP(m),retreatCost:setup?top(m).retreat:g.retreatCost(m),energyPool:g.energyPool(m),
    attacks:attacks.map(({attack,index})=>({index,costs:attackEnergyCosts(g,m,attack).map(({cost,missing})=>({cost,missing:missing.join('')}))}))};
  }
 }
 return {monsters};
}
