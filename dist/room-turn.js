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

// Show the opening coin-toss / first-player result once when entering setup
// after the opponent (or AI) won the toss and decided immediately.
export class RoomInitiativeTracker{
 constructor(){this.reset();}
 reset(){this.notified=null;}
 update(view){
  const s=view?.state,seat=view?.seat;
  const validSeat=seat===0||seat===1;
  const validCoin=view?.coin===0||view?.coin===1;
  const validFirst=s?.first===0||s?.first===1;
  const me=validSeat?s?.players?.[seat]:null;
  const untouchedSetup=Boolean(me&&!s?.setupDone?.[seat]&&!me.active&&!(me.bench?.length));
  const active=Boolean(view?.phase==='battle'&&s?.phase==='setup'&&validSeat&&validCoin&&validFirst&&!view.busy&&!view.choice);
  const opponentDecided=active&&view.coin!==seat;
  const key=opponentDecided?`${view.code}:${seat}`:null;
  const notify=Boolean(opponentDecided&&untouchedSetup&&key!==this.notified);
  if(notify)this.notified=key;
  return {
   active:Boolean(opponentDecided&&untouchedSetup),
   notify,
   coinWinner:validCoin?view.coin:null,
   first:validFirst?s.first:null,
   isFirst:validSeat&&validFirst?s.first===seat:null,
  };
 }
}
