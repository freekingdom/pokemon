import {CARDS,TYPES} from '../dist/data.js';
import {Game,def,top,inPlay} from '../dist/engine.js';

export const costText=cost=>[...cost].map(t=>TYPES[t]||t).join('、')||'无能量';
export function energyGap(g,m,a){
 const pool=g.energyPool(m);let missing=0;
 for(const t of [...g.attackCost(m,a)].filter(t=>t!=='C')){let i=pool.indexOf(t);if(i<0)i=pool.indexOf('*');if(i<0)missing++;else pool.splice(i,1);}
 return missing+Math.max(0,[...g.attackCost(m,a)].filter(t=>t==='C').length-pool.length);
}
// Pure hypothetical views: only public field state and the acting player's known cards.
function planningGame(g,seat,m,energy=null,key=null){
 const changed={...m,stack:key?[...m.stack,{key,id:'hypothetical-evolution'}]:m.stack,energies:energy?[...m.energies,energy]:m.energies};
 const p=g.p(seat),player={...p,active:changed,bench:inPlay(p).filter(x=>x.id!==m.id),hand:energy?p.hand.filter(c=>c.id!==energy.id):p.hand};
 return new Game({...g.s,current:seat,players:g.s.players.map((x,i)=>i===seat?player:x)});
}
export function attackPlan(g,seat,a){
 const view=new Game({...g.s,current:seat}),attack=view.attackFor(a.index,a.copyIndex??null,a.nightId??null);if(!attack)return {damage:0,score:-1,useful:false};
 let energyIds;
 if(['makeRain','bellowingThunder'].includes(attack.effect)){
  const required=new Set([...attack.cost].filter(t=>t!=='C'));
  const cards=attack.effect==='makeRain'?view.p().hand.filter(c=>def(c).basic).sort((a,b)=>Number(required.has(def(a).energy))-Number(required.has(def(b).energy))):view.fieldBasicEnergies().sort((a,b)=>(a.mon===view.p().active)-(b.mon===view.p().active)).map(x=>x.card);
  let bestDamage=0;
  for(let n=1;n<=cards.length;n++){const ids=cards.slice(0,n).map(c=>c.id),preview=view.previewAttack(a.index,ids,a.copyIndex??null,a.nightId??null),damage=Math.max(0,...preview.targets.map(t=>t.hpLoss));if(damage>bestDamage){energyIds=ids;bestDamage=damage;}if(preview.targets.some(t=>t.knockOut))break;}
  energyIds??=[];
 }
 const preview=view.previewAttack(a.index,energyIds??null,a.copyIndex??null,a.nightId??null),targets=preview.targets,damage=Math.max(0,...targets.map(t=>t.hpLoss)),ko=targets.some(t=>t.knockOut);
 const benefit=['itemlock','joltCharge','family','friend','draw1','draw2','discardDraw6','tm','turbo','flare','devo','millOne','messenger','reviveDuskull'].includes(attack.effect);
 const recoil=attack.effect==='burnSelf'&&view.p().active.damage+90>=view.maxHP(view.p().active);
 return {damage,ko,useful:damage>0||benefit,score:(ko?500:0)+damage+(benefit?35:0)-(recoil?300:0),label:preview.baseLabel,energyIds,action:{...a,...(energyIds?{energyIds}:{})}};
}

function goals(g,seat,m){
 const result=[null],known=new Set(Object.keys(g.p(seat).deckList||{}));g.p(seat).hand.forEach(c=>known.add(c.key));let names=[top(m).name];
 for(let depth=0;depth<2;depth++){const next=[];for(const key of known){const c=CARDS[key];if(c.kind==='pokemon'&&names.includes(c.from)&&!result.includes(key)){result.push(key);next.push(c.name);}}names=next;}
 return result;
}
export function attachmentValue(g,seat,m,energy){
 let best=0;
 for(const key of goals(g,seat,m)){
  const before=planningGame(g,seat,m,null,key),after=planningGame(g,seat,m,energy,key),attacker=before.p().active,future=key!==null;
  for(const [index,a]of top(attacker).attacks.entries()){
   const gap=energyGap(before,attacker,a),next=energyGap(after,after.p().active,a);let value=0;
   if(next<gap)value=35*(gap-next)+(next===0?65:0);
   const oldDamage=before.attackBase(attacker,a).damage,newDamage=after.attackBase(after.p().active,a).damage;
   // Extra Energy may be useful for scaling attacks, but not for hand-size or hand-discard attacks.
   if(gap===0&&next===0&&newDamage>oldDamage)value+=Math.min(70,newDamage-oldDamage);
   if(a.effect==='powerPress'&&after.energyCount(after.p().active)<after.attackCost(after.p().active,a).length+2)value=Math.max(value,15);
   if(value>0){value+=Math.min(80,newDamage/4);if(!future&&m.id===g.p(seat).active?.id)value+=20;value*=future?0.7:1;best=Math.max(best,value);}
  }
 }
 if(g.abilityEffect(m)==='adrena'&&def(energy).energy==='D'&&!g.provides(m,'D'))best=Math.max(best,85);
 if(energy.key==='mist'&&!m.energies.some(c=>c.key==='mist'))best=Math.max(best,15);
 if(energy.key==='jet'&&m.id!==g.p(seat).active?.id){const v=planningGame(g,seat,m,energy);if(top(m).attacks.some(a=>v.energyOK(v.p().active,v.attackCost(v.p().active,a))))best=Math.max(best,100);}
 return best;
}
export function bestAttachment(g,seat,energy){return Math.max(0,...inPlay(g.p(seat)).map(m=>attachmentValue(g,seat,m,energy)));}
export function attackThreat(g,seat,m){
 const view=planningGame(g,seat,m);let best=0;
 for(const index of [...top(m).attacks.map((a,i)=>i),99]){const action={type:'attack',id:m.id,index};try{view.check(action);const plan=attackPlan(view,seat,action);if(plan.useful)best=Math.max(best,(plan.ko?500:0)+plan.damage);}catch{}}
 return best;
}
export function choiceEnergy(g,seat,spec,context){
 const c=context?.cardId?g.p(seat).hand.find(c=>c.id===context.cardId):null;if(c&&def(c).kind==='energy')return c;
 return g.p(seat).hand.find(c=>def(c).kind==='energy'&&spec.title.includes(def(c).name));
}
