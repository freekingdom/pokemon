// Polling and reconnects can deliver several revisions for the same turn.
export class RoomTurnTracker{
 constructor(){this.reset();}
 reset(){this.notified=null;}
 update(view){
  const s=view?.state,seat=view?.seat;
  const active=view?.phase==='battle'&&s?.phase==='play'&&s.current===seat;
  const ready=active&&!view.busy&&!view.choice;
  const key=ready?`${view.code}:${seat}:${s.turn}`:null;
  const notify=ready&&key!==this.notified;
  if(notify)this.notified=key;
  return {active:!!ready,notify:!!notify,turn:ready?s.players[seat].turns:null};
 }
}
