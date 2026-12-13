import {costText} from './ai-tactics.mjs';

export function attackEnergyCosts(g,m,attack){return (g.s.phase==='setup'?[attack.cost]:g.attackCosts(m,attack)).map(cost=>{
 const pool=[...g.energyPool(m)],missing=[];
 for(const type of [...cost].filter(t=>t!=='C')){let i=pool.indexOf(type);if(i<0)i=pool.indexOf('*');if(i<0)missing.push(type);else pool.splice(i,1);}
 missing.push(...Array(Math.max(0,[...cost].filter(t=>t==='C').length-pool.length)).fill('C'));
 return {cost,costText:costText(cost),missing,energySatisfied:missing.length===0};
});}
