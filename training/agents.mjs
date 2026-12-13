import {Game} from '../dist/engine.js';
import {rankActions,fallbackAnswer,validAnswer} from '../server/ai-policy.mjs';
import {seededRandom} from './env.mjs';

// Baselines see exactly the same masked packet a learned policy receives.
export function baselineAgent(kind='fallback',seed=1){
 if(!['fallback','random'].includes(kind))throw Error('Unknown baseline agent');const rng=seededRandom(seed);
 return packet=>{
  const d=packet.decision;if(!d)throw Error('Episode has ended');const g=new Game(packet.observation.state),seat=packet.player;
  if(d.kind==='action'){
   const pool=d.candidates.filter(c=>c.action.type!=='concede');let chosen;
   if(kind==='fallback'){const best=rankActions({game:g},seat,pool.map(c=>c.action))[0];chosen=pool.find(c=>c.action===best?.action);}else chosen=pool[Math.floor(rng()*pool.length)];
   chosen??=d.candidates[0];return {decisionId:d.id,actionId:chosen.id};
  }
  const spec=d.choice,context=packet.info.actionContext;let ids;
  if(kind==='random'&&spec.energyCost===undefined){const shuffled=[...spec.options];for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];}const n=spec.min+Math.floor(rng()*(spec.max-spec.min+1));ids=shuffled.slice(0,n).map(o=>o.id);}
  else ids=fallbackAnswer(g,seat,spec,context);
  if(!validAnswer(spec,ids))throw Error('Baseline produced an invalid choice');return {decisionId:d.id,operation:'select',ids};
 };
}
