import test from 'node:test';
import assert from 'node:assert/strict';
import {createGameServer} from '../server.mjs';
import {DECKS,CARDS} from '../dist/data.js';

test('one HTTP server hosts static game and two authorized, isolated room sessions with live updates',async()=>{
 const server=createGameServer();await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const base=`http://127.0.0.1:${server.address().port}`;
 const request=async(path,body,token)=>{
  const response=await fetch(base+'/api/'+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(token?{Authorization:'Bearer '+token}:{})},...(body===undefined?{}:{body:JSON.stringify(body)})});
  return {status:response.status,data:await response.json()};
 };
 try{
  const html=await fetch(base);assert.equal(html.status,200);assert.equal(html.headers.get('cache-control'),'no-cache');assert.match(await html.text(),/room-client.js/);
  assert.equal((await fetch(base+'/server/rooms.mjs')).status,404);assert.equal((await request('health')).data.service,'pokemon-duel-rooms');
  const a=(await request('rooms',{})).data,b=(await request(`rooms/${a.code}/join`,{})).data;
  const endpoint=`rooms/${a.code}`;
  assert.equal((await request(endpoint+'/state')).status,400);
  assert.equal((await request(endpoint+'/state',undefined,'guessed')).status,400);
  const forbidden=await fetch(base+'/api/rooms',{method:'POST',headers:{Origin:'https://other.example','Content-Type':'application/json'},body:'{}'});assert.equal(forbidden.status,403);
  const initial=(await request(endpoint+'/state',undefined,a.token)).data;const update=request(endpoint+`/state?after=${initial.revision}`,undefined,a.token);
  await request(endpoint+'/deck',{deck:DECKS[5]},a.token);assert.ok((await update).data.revision>initial.revision);
  await request(endpoint+'/deck',{deck:DECKS[1]},b.token);let view=(await request(endpoint+'/state',undefined,a.token)).data;
  await request(endpoint+'/initiative',{first:1},view.coin===0?a.token:b.token);
  view=(await request(endpoint+'/state',undefined,a.token)).data;const opponent=(await request(endpoint+'/state',undefined,b.token)).data;
  assert.ok(view.state.players[0].hand.every(c=>c.key));assert.ok(view.state.players[1].hand.every(c=>c.hidden));assert.ok(opponent.state.players[0].hand.every(c=>c.hidden));
  const c=view.state.players[0].hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);
  assert.equal((await request(endpoint+'/action',{action:{type:'play',id:c.id},revision:view.revision},b.token)).status,400);
  assert.equal((await request(endpoint+'/action',{action:{type:'play',id:c.id},revision:view.revision},a.token)).status,200);
  const next=(await request(endpoint+'/state',undefined,a.token)).data;assert.equal(next.state.players[0].active.id,c.id);
  assert.equal((await request(endpoint+'/action',{action:{type:'end'},revision:view.revision},a.token)).status,400);
  // Reconnecting with the same credential restores the exact authenticated seat.
  assert.equal((await request(endpoint+'/state',undefined,a.token)).data.seat,0);assert.equal((await request(endpoint+'/state',undefined,b.token)).data.seat,1);
 }finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}
});
