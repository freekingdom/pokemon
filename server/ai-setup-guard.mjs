export const SETUP_REVIEW_VISITS=3;
export const SETUP_PAUSE_VISITS=5;

// Count changes to the AI's own opening arrangement, never polling, another
// player's preparation or private opposing cards. Equivalent copies are the
// same arrangement; swapping their instance IDs cannot evade the guard.
export class AISetupGuard{
 constructor(){this.reset();}
 reset(game=null,review=false){this.game=game;this.positions=new Map();this.revision=null;this.result=null;this.review=review;this.manual=review;}
 observe(obs,game,revision){
  if(this.game!==game)this.reset(game);
  const own=obs.players?.find(p=>p.seat===obs.seat);
  if(obs.phase!=='setup'||obs.choice||!own||obs.setupDone?.[obs.seat]){this.reset(game);return null;}
  if(this.revision===revision)return this.result;
  this.revision=revision;
  const key=JSON.stringify({active:own.active?.card.key||null,bench:own.bench.map(m=>m.card.key).sort(),hand:own.hand.map(c=>c.key).sort()}),previous=this.positions.get(key);
  // A different arrangement after the review is progress. Start observing that
  // branch afresh, without dictating whether it is tactically preferable.
  if(this.review&&this.positions.size&&!this.positions.has(key)){this.positions.clear();this.review=false;this.manual=false;}
  const visits=(previous||0)+1;this.positions.delete(key);this.positions.set(key,visits);if(this.positions.size>128)this.positions.delete(this.positions.keys().next().value);
  const started=!this.review&&visits>=SETUP_REVIEW_VISITS;if(started)this.review=true;
  if(!this.review){this.result=null;return null;}
  const pause=visits>=SETUP_PAUSE_VISITS;
  this.result={stage:pause?'pause':'reconsider',sameOwnPositionVisits:visits,reviewStarted:started,manualRetry:this.manual,
   message:pause?'准备阶段多次回到相同摆放，重新评估后仍未推进，已暂停自动调用。':'准备阶段反复回到相同摆放。请重新审视近期实际操作和旧计划，再从完整合法候选中自主选择。摆放和收回不会抽牌或更换起手牌；持续往返将暂停自动调用。'};
  return this.result;
 }
 retry(game){const keys=this.game===game?[...this.positions.keys()]:[];this.reset(game,true);for(const key of keys)this.positions.set(key,0);}
}
