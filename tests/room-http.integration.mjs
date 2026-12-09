import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {createGameServer} from '../server.mjs';
import {DECKS,CARDS} from '../dist/data.js';

async function service(run,options={publicOrigin:''}){const server=createGameServer(undefined,options);await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));try{await run(`http://127.0.0.1:${server.address().port}`);}finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}}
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

test('default local HTTP keeps exact same-origin checks and ignores spoofed proxy headers',()=>service(async base=>{
 const a=browser(base),created=await a('/api/rooms',{},undefined,{Origin:base});assert.equal(created.status,201);assert.ok(!created.headers.get('set-cookie').includes('; Secure'));
 const origin=base.replace('http:','https:');assert.equal((await browser(base)('/api/rooms',{},undefined,{Origin:origin,'X-Forwarded-Proto':'https','X-Forwarded-Host':new URL(base).host})).status,403);
 assert.equal((await browser(base)('/api/rooms',{},undefined,{Origin:'https://other.example','X-Forwarded-Proto':'https','X-Forwarded-Host':'other.example'})).status,403);
}));

test('configured HTTPS origin admits create, join, deck, action and private choice through an HTTP reverse proxy',()=>service(async base=>{
 // The proxy terminates public HTTPS before forwarding HTTP with an internal Host.
 const proxy=http.createServer((req,res)=>{
  const upstream=http.request(base+req.url,{method:req.method,headers:{...req.headers,host:new URL(base).host,'x-forwarded-proto':'https','x-forwarded-host':'game.example:8443'}},reply=>{res.writeHead(reply.statusCode,reply.headers);reply.pipe(res);});
  upstream.on('error',()=>{res.writeHead(502);res.end();});req.pipe(upstream);
 });
 await new Promise(resolve=>proxy.listen(0,'127.0.0.1',resolve));
 try{
  const endpoint=`http://127.0.0.1:${proxy.address().port}`,origin='https://game.example:8443',request=client=>(path,body,token)=>client(path,body,token,{Origin:origin}),a=request(browser(endpoint)),b=request(browser(endpoint));
  const made=await a('/api/rooms',{});assert.equal(made.status,201);assert.match(made.headers.get('set-cookie'),/; Secure/);const host=made.data;
  const joined=await b(`/api/rooms/${host.code}/join`,{});assert.equal(joined.status,200);const guest=joined.data,room=`/api/rooms/${host.code}`;
  assert.equal((await a(room+'/deck',{deck:{name:'HTTPS附能测试',list:{ralts:4,psychic:56}}},host.token)).status,200);assert.equal((await b(room+'/deck',{deck:DECKS[1]},guest.token)).status,200);
  let view=(await a(room+'/state',undefined,host.token)).data;
  assert.equal((await (view.coin?b:a)(room+'/initiative',{first:0},view.coin?guest.token:host.token)).status,200);
  for(const [seat,client,credentials]of [[0,a,host],[1,b,guest]]){
   view=(await client(room+'/state',undefined,credentials.token)).data;assert.equal(view.seat,seat);assert.ok(view.state.players[1-seat].hand.every(c=>c.hidden));
   assert.equal((await client(room+'/action',{action:{type:'play',id:basic(view).id},revision:view.actionRevision},credentials.token)).status,200);
   view=(await client(room+'/state',undefined,credentials.token)).data;assert.equal((await client(room+'/action',{action:{type:'ready'},revision:view.actionRevision},credentials.token)).status,200);
  }
  for(let n=0;n<30;n++){
   const av=(await a(room+'/state',undefined,host.token)).data,bv=(await b(room+'/state',undefined,guest.token)).data;if(!av.busy){view=av;break;}
   const own=av.choice?av:bv,other=av.choice?bv:av;assert.equal(other.choice,null);const choice=own.choice;assert.ok(choice);assert.equal((await (own.seat?b:a)(room+'/choice',{id:choice.id,answer:choice.options.slice(0,choice.min).map(o=>o.id)},own.seat?guest.token:host.token)).status,200);
  }
  assert.equal(view.state.phase,'play');view=(await a(room+'/state',undefined,host.token)).data;
  const energy=view.state.players[0].hand.find(c=>c.key==='psychic');assert.ok(energy);
  assert.equal((await a(room+'/action',{action:{type:'play',id:energy.id},revision:view.actionRevision},host.token)).status,200);
  view=(await a(room+'/state',undefined,host.token)).data;const selection=view.choice;assert.ok(selection);assert.equal((await b(room+'/state',undefined,guest.token)).data.choice,null);
  assert.equal((await a(room+'/choice',{id:selection.id,answer:[selection.options[0].id]},host.token)).status,200);
  view=(await a(room+'/state',undefined,host.token)).data;assert.equal(view.state.players[0].active.energies[0].id,energy.id);
  assert.equal((await a(room+'/action',{action:{type:'end'},revision:view.actionRevision},host.token)).status,200);
  view=(await b(room+'/state',undefined,guest.token)).data;assert.equal(view.state.current,1);assert.equal((await a(room+'/cancel',{},host.token)).status,200);
 }finally{proxy.closeAllConnections();await new Promise(resolve=>proxy.close(resolve));}
},{publicOrigin:'https://GAME.example:8443/'}));

test('HTTPS origin rejects other sites, schemes, ports, null and forged forwarding without issuing identities',()=>service(async base=>{
 for(const origin of ['https://evil.example','http://game.example','https://game.example:8443','https://sub.game.example','https://game.example.evil.example','null','https://game.example/path']){
  const rejected=await browser(base)('/api/rooms',{},undefined,{Origin:origin,'X-Forwarded-Host':new URL(origin==='null'?'https://evil.example':origin).host,'X-Forwarded-Proto':origin.startsWith('https:')?'https':'http'});assert.equal(rejected.status,403,origin);assert.equal(rejected.headers.get('set-cookie'),null);
 }
 const client=browser(base),page=await client('/');assert.match(page.headers.get('set-cookie'),/; Secure/);assert.equal((await client('/api/health')).status,200);assert.equal((await client('/api/rooms',{},undefined,{Origin:'https://game.example'})).status,201);
},{publicOrigin:'https://game.example:443'}));

test('invalid public origin fails at startup; an HTTP public origin is supported without Secure cookies',async()=>{
 for(const publicOrigin of ['game.example','ftp://game.example','https://user:pass@game.example','https://game.example/game','https://game.example?x=1','https://game.example#test'])assert.throws(()=>createGameServer(undefined,{publicOrigin}),/PUBLIC_ORIGIN/);
 await service(async base=>{const result=await browser(base)('/api/rooms',{},undefined,{Origin:'http://game.example'});assert.equal(result.status,201);assert.ok(!result.headers.get('set-cookie').includes('; Secure'));},{publicOrigin:'http://game.example/'});
});
