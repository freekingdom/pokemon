// Export inputs from recorded player projections, never from omniscient audit snapshots.
export function* trainingSamples(battle,{includeModel=false,includeFallback=false}={}){
 if(battle.status!=='finished'||!battle.initial_complete)return;
 const initial=battle.events.find(e=>e.type==='initial');if(!initial)return;
 const results=new Map(battle.events.filter(e=>e.type==='action_result').map(e=>[e.actionId,e.outcome])),choices=new Map(battle.events.filter(e=>e.type==='choice').map(e=>[e.seq,e]));
 const final=battle.events.at(-1).state;
 for(const event of battle.events){
  if(!['action','choice_answer'].includes(event.type)||results.get(event.actionId)!=='completed')continue;
  if(event.source!=='human'&&!(event.source==='model'&&includeModel)&&!(event.source==='fallback'&&includeFallback))continue;
  const point=event.type==='action'?event:choices.get(event.choiceSeq);if(!point?.observation)continue;
  const input=structuredClone(point.observation),keys=new Set(),remember=c=>{if(c?.key&&!c.hidden)keys.add(c.key);};
  for(const p of input.state.players){if(p.deckList)Object.keys(p.deckList).forEach(k=>keys.add(k));p.hand.forEach(remember);p.discard.forEach(remember);for(const m of [p.active,...p.bench].filter(Boolean)){m.stack.forEach(remember);m.energies.forEach(remember);remember(m.tool);}}
  remember(input.state.stadium?.card);for(const o of input.choice?.options||[]){remember(o.card);o.mon?.stack.forEach(remember);}input.choice?.view?.forEach(remember);
  input.cardRules=Object.fromEntries([...keys].filter(k=>initial.cards?.[k]).map(k=>[k,initial.cards[k]]));input.state.logs=input.state.logs.filter(l=>!/^\[AI(?:决策|调用)/.test(l.text));
  const output=event.type==='action'?{action:event.action}:Array.isArray(event.output)?{operation:'select',ids:event.output}:{operation:event.output===null?'cancel':'back',ids:[]};
  yield {version:1,battleId:battle.id,mode:battle.mode,verified:battle.source==='server',seq:event.seq,seat:event.seat,decisionSource:event.source,engineHash:battle.engine_hash,cardsHash:battle.cards_hash,input,output,outcome:{winner:final.winner,reason:final.reason}};
 }
}
