import test from 'node:test';
import assert from 'node:assert/strict';
import {createGameServer} from '../server.mjs';
import {DECKS,CARDS} from '../dist/data.js';

async function service(run){const server=createGameServer();await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));try{await run(`http://127.0.0.1:${server.address().port}`);}finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}}
function browser(base){let cookie='';return async(path,body,token,extraHeaders={})=>{
 const response=await fetch(base+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(token?{Authorization:'Bearer '+token}:{}),...(cookie?{Cookie:cookie}:{}),...extraHeaders},...(body===undefined?{}:{body:JSON.stringify(body)})});
 const set=response.headers.get('set-cookie');if(set)cookie=set.split(';')[0];
 return {status:response.status,headers:response.headers,data:response.headers.get('content-type')?.startsWith('application/json')?await response.json():await response.text()};
};}
const basic=view=>view.state.players[view.seat].hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);

test('one server isolates two cookie identities, supports concurrent preparation and restores seats',()=>service(async base=>{
 const a=browser(base),b=browser(base),page=await a('/');assert.equal(page.status,200);assert.equal(page.headers.get('cache-control'),'no-cache');assert.match(page.data,/room-client.js/);assert.match(page.headers.get('set-cookie'),/HttpOnly; SameSite=Strict/);
 assert.equal((await a('/server/rooms.mjs')).status,404);assert.equal((await a('/api/health')).data.service,'pokemon-duel-rooms');
 const host=(await a('/api/rooms',{})).data,guest=(await b(`/api/rooms/${host.code}/join`,{})).data,endpoint=`/api/rooms/${host.code}`;
 assert.equal((await a(endpoint+'/state')).status,400);assert.equal((await a(endpoint+'/state',undefined,'guessed')).status,400);assert.equal((await b(endpoint+'/state',undefined,host.token)).status,400);
 assert.equal((await a('/api/rooms',{},undefined,{Origin:'https://other.example'})).status,403);
 assert.equal((await a('/api/rooms',{})).status,400);assert.equal((await b('/api/rooms',{})).status,400);
 // Current-room recovery needs the browser identity, not tab storage or the room bearer.
 assert.equal((await a('/api/rooms/current')).data.room.token,host.token);assert.equal((await b('/api/rooms/current')).data.room.token,guest.token);
 const initial=(await a(endpoint+'/state',undefined,host.token)).data,update=a(endpoint+`/state?after=${initial.revision}`,undefined,host.token);
 await a(endpoint+'/deck',{deck:DECKS[5]},host.token);assert.ok((await update).data.revision>initial.revision);
 await b(endpoint+'/deck',{deck:DECKS[1]},guest.token);let av=(await a(endpoint+'/state',undefined,host.token)).data;
 await (av.coin===0?a:b)(endpoint+'/initiative',{first:1},av.coin===0?host.token:guest.token);
 av=(await a(endpoint+'/state',undefined,host.token)).data;let bv=(await b(endpoint+'/state',undefined,guest.token)).data;
 assert.ok(av.state.players[1].hand.every(c=>c.hidden));assert.ok(bv.state.players[0].hand.every(c=>c.hidden));
 const ac=basic(av),bc=basic(bv);
 assert.equal((await b(endpoint+'/action',{action:{type:'play',id:ac.id},revision:bv.actionRevision},guest.token)).status,400);
 const results=await Promise.all([
  a(endpoint+'/action',{action:{type:'play',id:ac.id},revision:av.actionRevision},host.token),
  b(endpoint+'/action',{action:{type:'play',id:bc.id},revision:bv.actionRevision},guest.token)
 ]);assert.deepEqual(results.map(r=>r.status),[200,200]);
 av=(await a(endpoint+'/state',undefined,host.token)).data;bv=(await b(endpoint+'/state',undefined,guest.token)).data;
 assert.equal(av.state.players[0].active.id,ac.id);assert.equal(bv.state.players[1].active.id,bc.id);assert.equal(av.state.players[1].active,null);assert.equal(bv.state.players[0].active,null);
 await b(endpoint+'/action',{action:{type:'ready'},revision:bv.actionRevision},guest.token);
 av=(await a(endpoint+'/state',undefined,host.token)).data;assert.deepEqual(av.state.setupDone,[false,true]);assert.equal(av.state.phase,'setup');
 await a(endpoint+'/action',{action:{type:'ready'},revision:av.actionRevision},host.token);
 for(let n=0;n<30;n++){
  [av,bv]=await Promise.all([a(endpoint+'/state',undefined,host.token).then(x=>x.data),b(endpoint+'/state',undefined,guest.token).then(x=>x.data)]);
  if(!av.busy)break;
  const owner=av.choice?0:1,choice=(owner===0?av:bv).choice;assert.ok(choice);assert.equal((owner===0?bv:av).choice,null);
  await (owner===0?a:b)(endpoint+'/choice',{id:choice.id,answer:choice.options.slice(0,choice.min).map(o=>o.id)},owner===0?host.token:guest.token);
 }
 assert.equal(av.state.phase,'play');assert.equal(av.state.current,1);assert.equal(av.state.turn,1);assert.deepEqual(av.state.players.map(p=>p.prizes.length),[6,6]);assert.equal(av.busy,false);
 assert.equal((await a(endpoint+'/action',{action:{type:'end'},revision:av.actionRevision},host.token)).status,400);
 assert.equal((await a(endpoint+'/state',undefined,host.token)).data.seat,0);assert.equal((await b(endpoint+'/state',undefined,guest.token)).data.seat,1);
}));

test('cancellation wakes the other browser, invalidates the code and unlocks both memberships',()=>service(async base=>{
 const a=browser(base),b=browser(base),c=browser(base),host=(await a('/api/rooms',{})).data,guest=(await b(`/api/rooms/${host.code}/join`,{})).data,endpoint=`/api/rooms/${host.code}`;
 assert.equal((await b(endpoint+'/cancel',{},guest.token)).status,400);
 const view=(await b(endpoint+'/state',undefined,guest.token)).data,notice=b(endpoint+`/state?after=${view.revision}`,undefined,guest.token);
 assert.equal((await a(endpoint+'/cancel',{},host.token)).status,200);assert.equal((await notice).data.phase,'cancelled');
 assert.equal((await c(endpoint+'/join',{})).status,400);assert.equal((await a('/api/rooms/current')).data.room,null);assert.equal((await b('/api/rooms/current')).data.room,null);
 const next=(await a('/api/rooms',{})).data;assert.notEqual(next.code,host.code);assert.equal((await b(`/api/rooms/${next.code}/join`,{})).status,200);
}));

test('simultaneous room creation requests with the same browser cookie can claim only one room',()=>service(async base=>{
 const a=browser(base);await a('/api/rooms/current');const results=await Promise.all([a('/api/rooms',{}),a('/api/rooms',{})]);assert.deepEqual(results.map(r=>r.status).sort(),[201,400]);assert.ok((await a('/api/rooms/current')).data.room);
}));
