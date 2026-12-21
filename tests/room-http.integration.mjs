import {DatabaseSync} from 'node:sqlite';
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {mkdtemp,rm,writeFile,readFile,readdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {createGameServer} from '../server.mjs';
import {DECKS,CARDS} from '../dist/data.js';
import {serveStatic} from '../server/static.mjs';
import {Game} from '../dist/engine.js';
import {BattleJournal} from '../dist/battle-records.js';

test('practice recordings are durable, idempotent, bound to the uploader and readable only through privileged archive endpoints',()=>service(async base=>{
 const owner=browser(base),other=browser(base),anonymous=browser(base,false),admin=browser(base,false);await owner('/api/collection');
 const g=new Game(null,()=>.25),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});g.newGame(0,[DECKS[0],DECKS[1]]);journal.initial();journal.begin(0,{type:'concede'});g.finish(1,'测试认输');journal.result();const body={id:journal.id,events,mode:'ai',source:'server',ownerId:'forged'};
 assert.equal((await anonymous('/api/recordings/practice',body)).status,401);assert.equal((await owner('/api/recordings/practice',body)).status,200);assert.equal((await owner('/api/recordings/practice',body)).data.lastSeq,3);assert.equal((await other('/api/recordings/practice',body)).status,403);assert.equal((await owner('/api/admin/battles')).status,403);assert.equal((await owner('/api/admin/battles/'+journal.id)).status,403);
 assert.equal((await admin('/api/auth/login',{username:'admin',password:'123456'})).status,200);const list=await admin('/api/admin/battles');assert.equal(list.status,200);assert.equal(list.data.battles[0].status,'finished');const record=(await admin('/api/admin/battles/'+journal.id)).data;assert.equal(record.source,'browser');assert.equal(record.mode,'practice');assert.deepEqual(record.events[0].state.players.map(p=>p.hand.length),[7,7]);assert.equal(record.events[1].observation.state.players[1].hand[0].key,undefined);assert.equal((await owner('/data/pokemon.sqlite')).status,404);
}));

test('admin archive pagination, filters and streamed training/raw downloads enforce privileges and preserve player visibility',()=>service(async base=>{
 const owner=browser(base),anonymous=browser(base,false),admin=browser(base,false);await owner('/api/collection');const g=new Game(null,()=>.25),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});g.newGame(0,[{...DECKS[0],name:'筛选卡组_%'},DECKS[1]]);journal.initial();journal.begin(0,{type:'concede'});g.finish(1,'测试结束');journal.result();await owner('/api/recordings/practice',{id:journal.id,events});
 for(const route of ['admin/battles?mode=practice','admin/battles/export-check','admin/battles/export?format=raw']){assert.equal((await anonymous('/api/'+route)).status,401);assert.equal((await owner('/api/'+route)).status,403);}
 await admin('/api/auth/login',{username:'admin',password:'123456'});const page=await admin('/api/admin/battles?mode=practice&status=finished&pageSize=1');assert.equal(page.status,200);assert.equal(page.data.total,1);assert.equal(page.data.eligible,1);assert.equal(page.data.battles[0].deck_a,'筛选卡组_%');assert.equal((await admin('/api/admin/battles?mode=ai')).data.total,0);assert.equal((await admin('/api/admin/battles?q='+encodeURIComponent('_%'))).data.total,1);assert.equal((await admin('/api/admin/battles?mode=invalid')).status,400);
 const preview=(await admin('/api/admin/battles/export-check?ids='+journal.id)).data;assert.equal(preview.eligible,1);const download=await admin('/api/admin/battles/export?ids='+journal.id);assert.equal(download.status,200);assert.match(download.headers.get('content-disposition'),/attachment.*jsonl/);assert.equal(download.headers.get('cache-control'),'no-store');const samples=download.data.trim().split('\n').map(s=>JSON.parse(s));assert.equal(samples.length,1);assert.ok(samples[0].input.state.players[1].hand.every(c=>c.hidden));assert.equal(samples[0].input.state.players[1].deckList,undefined);
 const raw=await admin('/api/admin/battles/export?format=raw&ids='+journal.id),audit=JSON.parse(raw.data.trim());assert.ok(audit.events[0].state.players[1].hand[0].key);assert.equal((await admin('/api/admin/battles/export?format=bad')).status,400);assert.equal((await admin('/api/admin/battles/export?ids=bad')).status,400);
}));

test('only an authenticated same-origin admin can delete archives; practice retries acknowledge deletion without restoring data',()=>service(async base=>{
 const owner=browser(base),other=browser(base),anonymous=browser(base,false),admin=browser(base,false);await owner('/api/collection');await other('/api/collection');const g=new Game(null,()=>.25),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});g.newGame(0,[DECKS[0],DECKS[1]]);journal.initial();const body={id:journal.id,events};await owner('/api/recordings/practice',body);
 const route='/api/admin/battles/delete',command={ids:[journal.id]};assert.equal((await anonymous(route,command)).status,401);assert.equal((await owner(route,command)).status,403);await admin('/api/auth/login',{username:'admin',password:'123456'});assert.equal((await admin(route,command,undefined,{Origin:'https://other.example'})).status,403);assert.equal((await admin(route,{ids:[]})).status,400);assert.equal((await admin(route,{ids:[journal.id,'bad']})).status,400);assert.equal((await admin('/api/admin/battles')).data.total,1);
 const deleted=await admin(route,command);assert.equal(deleted.status,200);assert.equal(deleted.headers.get('cache-control'),'no-store');assert.equal(deleted.data.deleted,1);assert.equal((await admin('/api/admin/battles/'+journal.id)).status,404);assert.equal((await admin('/api/admin/battles')).data.total,0);assert.equal((await admin('/api/admin/battles/export-check')).data.total,0);assert.equal((await admin('/api/admin/battles/export?format=raw')).data,'');
 assert.equal((await owner('/api/recordings/practice',body)).data.deleted,true);assert.equal((await other('/api/recordings/practice',body)).status,403);journal.begin(0,{type:'concede'});g.finish(1,'继续已删除记录的练习');journal.result();const retry=await owner('/api/recordings/practice',{id:journal.id,events:events.slice(1)});assert.equal(retry.status,200);assert.equal(retry.data.lastSeq,3);assert.equal((await admin('/api/admin/battles')).data.total,0);assert.equal((await admin(route,command)).data.deleted,0);
}));

test('practice gap responses expose an owned recovery cursor, and continuations preserve old records without trusting foreign owners',()=>service(async base=>{
 const owner=browser(base),other=browser(base),anonymous=browser(base,false),admin=browser(base,false);await owner('/api/collection');await other('/api/collection');const g=new Game(null,()=>.25),events=[],journal=new BattleJournal(g,{onEvent:e=>events.push(e)});g.newGame(0,[DECKS[0],DECKS[1]]);journal.initial();await owner('/api/recordings/practice',{id:journal.id,events});journal.seq++;const skipped=journal.capture('resume',{source:'rule'}),gap=await owner('/api/recordings/practice',{id:journal.id,events:[skipped]});assert.equal(gap.status,409);assert.equal(gap.data.code,'RECORDING_SEQUENCE_GAP');assert.equal(gap.data.expectedSeq,2);
 const next=new BattleJournal(g,{trackRandom:false}),event=next.initial(true,{recoveredFrom:journal.id}),body={previousId:journal.id,id:next.id,expectedSeq:2,event},route='/api/recordings/practice/recover';assert.equal((await anonymous(route,body)).status,401);assert.equal((await other(route,body)).status,403);assert.equal((await owner(route,body,undefined,{Origin:'https://other.example'})).status,403);assert.equal((await owner(route,{...body,expectedSeq:99})).status,409);assert.equal((await owner(route,body)).status,200);assert.equal((await owner(route,body)).data.lastSeq,1);
 await admin('/api/auth/login',{username:'admin',password:'123456'});const old=(await admin('/api/admin/battles/'+journal.id)).data,recovered=(await admin('/api/admin/battles/'+next.id)).data;assert.equal(old.status,'interrupted');assert.equal(old.events.length,2);assert.equal(old.initial_complete,0);assert.equal(recovered.initial_complete,0);assert.equal(recovered.events[0].type,'partial_start');assert.equal((await admin('/api/admin/battles/export-check')).data.eligible,0);
}));

async function service(run,options={publicOrigin:''}){const dir=await mkdtemp(path.join(tmpdir(),'pokemon-http-')),server=createGameServer(undefined,{...options,usersFile:path.join(dir,'users.json')});await server.authReady;await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));try{await run(`http://127.0.0.1:${server.address().port}`);}finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));await rm(dir,{recursive:true,force:true});}}
let userCounter=0;
function browser(base,autoLogin=true){let cookie='',initialized=false,cookieHeader=null;return async function client(route,body,token,extraHeaders={}){
 if(autoLogin&&!initialized){initialized=true;const username='tester'+(++userCounter),post=async(route,body,cookie='')=>{const r=await fetch(base+route,{method:'POST',headers:{'Content-Type':'application/json',...(cookie?{Cookie:cookie}:{})},body:JSON.stringify(body)});return {response:r,data:await r.json()};};
  const admin=await post('/api/auth/login',{username:'admin',password:'123456'});assert.equal(admin.response.status,200);const adminCookie=admin.response.headers.get('set-cookie').split(';')[0];
  assert.equal((await post('/api/auth/register',{username,password:'Trainer1!'})).response.status,201);
  const list=await fetch(base+'/api/admin/users',{headers:{Cookie:adminCookie}}).then(r=>r.json()),user=list.users.find(u=>u.username===username);
  assert.equal((await post(`/api/admin/users/${user.id}/review`,{status:'approved'},adminCookie)).response.status,200);
  const login=await post('/api/auth/login',{username,password:'Trainer1!'});assert.equal(login.response.status,200);cookieHeader=login.response.headers.get('set-cookie');cookie=cookieHeader.split(';')[0];
 }
 const response=await fetch(base+route,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(token?{Authorization:'Bearer '+token}:{}),...(cookie?{Cookie:cookie}:{}),...extraHeaders},...(body===undefined?{}:{body:JSON.stringify(body)})});
 const set=response.headers.get('set-cookie');if(set){cookie=set.split(';')[0];cookieHeader=set;}
 return {status:response.status,headers:response.headers,cookieHeader,data:response.headers.get('content-type')?.startsWith('application/json')?await response.json():await response.text()};
};}
const basic=view=>view.state.players[view.seat].hand.find(c=>CARDS[c.key].kind==='pokemon'&&CARDS[c.key].stage===0);

test('AI rooms require private saved decks, isolate robot credentials, enforce one room per mode and recover after refresh',()=>service(async base=>{
 const anonymous=browser(base,false),owner=browser(base),other=browser(base);
 assert.equal((await anonymous('/api/ai/status')).status,401);assert.equal((await anonymous('/api/ai/rooms',{deckId:DECKS[0].id,aiDeckId:DECKS[1].id})).status,401);
 const own=(await owner('/api/collection')).data.collection,foreign=(await other('/api/collection')).data.collection;
 foreign.decks=[{...foreign.decks[0],id:'only-other-ai-deck'}];foreign.selected=['only-other-ai-deck','only-other-ai-deck'];await other('/api/collection',{collection:foreign});
 for(const body of [{deckId:own.decks[0].id,aiDeckId:'only-other-ai-deck'},{deckId:'missing',aiDeckId:own.decks[1].id},{deckId:own.decks[0].id,aiDeck:{list:DECKS[1].list}}])assert.equal((await owner('/api/ai/rooms',body)).status,400);
 assert.equal((await owner('/api/rooms/current')).data.room,null);assert.equal((await owner('/api/ai/status')).data.model,'http-test-model');
 const made=await owner('/api/ai/rooms',{deckId:own.decks[0].id,aiDeckId:own.decks[1].id,baseUrl:'http://attacker.invalid'});assert.equal(made.status,201);assert.equal(made.data.mode,'ai');const host=made.data,route=`/api/rooms/${host.code}`;
 const multi=await owner('/api/rooms',{});
 assert.equal(multi.status,201);
 assert.equal((await owner('/api/rooms',{})).status,400);assert.equal((await owner('/api/ai/rooms',{deckId:own.decks[0].id,aiDeckId:own.decks[1].id})).status,400);assert.equal((await other(route+'/join',{})).status,400);assert.equal((await other(route+'/state',undefined,host.token)).status,400);
 const seats=(await owner('/api/rooms/current')).data.rooms;
 assert.equal(seats.multiplayer.token,multi.data.token);assert.equal(seats.ai.token,host.token);
 assert.equal((await owner('/api/rooms/current?mode=multiplayer')).data.room.code,multi.data.code);
 assert.equal((await owner('/api/rooms/current?mode=unknown')).status,400);
 assert.equal((await owner(route+'/ai-suspend',{},multi.data.token)).status,400);
 assert.equal((await owner('/api/rooms/'+multi.data.code+'/ai-suspend',{},multi.data.token)).status,400);
 assert.equal((await owner(route+'/ai-suspend',{},host.token)).status,200);
 assert.equal((await owner(route+'/state',undefined,host.token)).data.suspended,true);
 assert.equal((await owner(route+'/ai-continue',{},host.token)).status,200);
 const current=(await owner('/api/rooms/current?mode=ai')).data.room;assert.equal(current.mode,'ai');assert.equal(current.token,host.token);
 let view=(await owner(route+'/state',undefined,host.token)).data;assert.equal(view.mode,'ai');assert.equal(view.players[1].deckId,undefined);assert.equal(view.ai.model,'http-test-model');assert.ok(!JSON.stringify(view).includes('tokens'));
 if(view.phase==='initiative'&&view.coin===0)await owner(route+'/initiative',{first:0},host.token);
 for(let n=0;n<100;n++){view=(await owner(route+'/state',undefined,host.token)).data;if(view.state)break;await new Promise(r=>setTimeout(r,2));}
 assert.ok(view.state);assert.ok(view.state.players[1].hand.every(c=>c.hidden&&!c.key));assert.equal(view.state.players[1].active,null);assert.equal((await owner(route+'/cancel',{},host.token)).status,200);
 const after=(await owner('/api/rooms/current')).data.rooms;
 assert.equal(after.ai,null);assert.equal(after.multiplayer.code,multi.data.code);
 assert.equal((await owner('/api/rooms/'+multi.data.code+'/cancel',{},multi.data.token)).status,200);
 assert.equal((await owner('/api/rooms/current')).data.room,null);
 assert.deepEqual((await owner('/api/collection')).data.collection,own);
},{publicOrigin:'',aiClient:{model:'http-test-model',status:async()=>({available:false,model:'http-test-model',message:'test'}),decide:async()=>{throw Error('offline');}}}));

test('a setup loop pauses model calls across page refreshes and only its authenticated host can explicitly retry',async()=>{
 let calls=0,allowReady=false;
 const client={model:'loop-http-model',decide:async obs=>{
  calls++;if(obs.phase==='initiative')return {actionId:'first'};
  const ready=obs.candidates.find(c=>c.description==='准备完成');
  return {actionId:allowReady&&ready?ready.id:obs.candidates.find(c=>c.description.startsWith(obs.players[1].active?'收回准备阶段':'摆放')).id};
 }};
 await service(async base=>{
  const owner=browser(base),other=browser(base),anonymous=browser(base,false),collection=(await owner('/api/collection')).data.collection;
  collection.decks[0].list={genesect:1,metal:59};assert.equal((await owner('/api/collection',{collection})).status,200);
  const made=await owner('/api/ai/rooms',{deckId:collection.decks[0].id,aiDeckId:collection.decks[0].id});assert.equal(made.status,201);const host=made.data,route=`/api/rooms/${host.code}`;
  let view=(await owner(route+'/state',undefined,host.token)).data;if(view.phase==='initiative'&&view.coin===0)await owner(route+'/initiative',{first:0},host.token);
  for(let n=0;n<100;n++){view=(await owner(route+'/state',undefined,host.token)).data;if(view.ai.state==='paused')break;await new Promise(r=>setTimeout(r,2));}
  assert.equal(view.ai.state,'paused');assert.equal(view.ai.reason,'setup_loop');assert.equal(view.ai.canResume,true);assert.match(view.ai.message,/准备阶段/);const stopped=calls,board=structuredClone(view.state.players);
  for(let i=0;i<3;i++){const refreshed=(await owner(route+'/state',undefined,host.token)).data;assert.equal(refreshed.ai.state,'paused');assert.deepEqual(refreshed.state.players,board);}assert.equal(calls,stopped);
  assert.equal((await anonymous(route+'/ai-resume',{},host.token)).status,401);assert.equal((await other(route+'/ai-resume',{},host.token)).status,400);assert.equal((await owner(route+'/ai-resume',{},host.token,{Origin:'https://other.example'})).status,403);assert.equal((await owner(route+'/ai-resume',undefined,host.token)).status,405);assert.equal(calls,stopped);
  allowReady=true;assert.equal((await owner(route+'/ai-resume',{},host.token)).status,200);assert.equal((await owner(route+'/ai-resume',{},host.token)).status,400);
  for(let n=0;n<100;n++){view=(await owner(route+'/state',undefined,host.token)).data;if(view.state.setupDone[1])break;await new Promise(r=>setTimeout(r,2));}
  assert.equal(view.state.setupDone[1],true);assert.equal(view.state.setupDone[0],false);assert.notEqual(view.ai.state,'paused');assert.ok(calls>stopped);assert.equal(view.state.players[1].active,null,'opposing setup arrangement remains hidden');assert.ok(view.state.players[1].hand.every(c=>c.hidden));await owner(route+'/cancel',{},host.token);
 },{publicOrigin:'',aiClient:client});
});

test('one server isolates two cookie identities, supports concurrent preparation and restores seats',()=>service(async base=>{
 const a=browser(base),b=browser(base),page=await a('/');assert.equal(page.status,200);assert.equal(page.headers.get('cache-control'),'no-cache');assert.match(page.data,/room-client.js/);assert.match(page.cookieHeader,/HttpOnly; SameSite=Strict/);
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
 const a=browser(base),created=await a('/api/rooms',{},undefined,{Origin:base});assert.equal(created.status,201);assert.ok(!created.cookieHeader.includes('; Secure'));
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
  const made=await a('/api/rooms',{});assert.equal(made.status,201);assert.match(made.cookieHeader,/; Secure/);const host=made.data;
  const joined=await b(`/api/rooms/${host.code}/join`,{});assert.equal(joined.status,200);const guest=joined.data,room=`/api/rooms/${host.code}`;
  const own=(await a('/api/collection')).data.collection;own.decks.push({id:'https-own',name:'HTTPS附能测试',list:{ralts:4,psychic:56}});assert.equal((await a('/api/collection',{collection:own})).status,200);
  assert.equal((await a(room+'/deck',{deckId:'https-own'},host.token)).status,200);assert.equal((await b(room+'/deck',{deck:DECKS[1]},guest.token)).status,200);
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
  const rejected=await browser(base,false)('/api/rooms',{},undefined,{Origin:origin,'X-Forwarded-Host':new URL(origin==='null'?'https://evil.example':origin).host,'X-Forwarded-Proto':origin.startsWith('https:')?'https':'http'});assert.equal(rejected.status,403,origin);assert.equal(rejected.headers.get('set-cookie'),null);
 }
 const client=browser(base),page=await client('/');assert.match(page.cookieHeader,/; Secure/);assert.equal((await client('/api/health')).status,200);assert.equal((await client('/api/rooms',{},undefined,{Origin:'https://game.example'})).status,201);
},{publicOrigin:'https://game.example:443'}));

test('invalid public origin fails at startup; an HTTP public origin is supported without Secure cookies',async()=>{
 for(const publicOrigin of ['game.example','ftp://game.example','https://user:pass@game.example','https://game.example/game','https://game.example?x=1','https://game.example#test'])assert.throws(()=>createGameServer(undefined,{publicOrigin}),/PUBLIC_ORIGIN/);
 await service(async base=>{const result=await browser(base)('/api/rooms',{},undefined,{Origin:'http://game.example'});assert.equal(result.status,201);assert.ok(!result.cookieHeader.includes('; Secure'));},{publicOrigin:'http://game.example/'});
});

test('registration, admin approval, session cookies, password reset and password change work end to end',()=>service(async base=>{
 const anonymous=browser(base,false),admin=browser(base,false),user=browser(base,false),other=browser(base,false);
 assert.equal((await anonymous('/api/rooms',{})).status,401);assert.equal((await anonymous('/api/admin/users')).status,401);assert.equal((await anonymous('/api/auth/me')).data.user,null);
 for(const route of ['/data/pokemon.sqlite','/data/pokemon.sqlite-wal','/data/pokemon.sqlite-shm','/data/pokemon.sqlite.initialized','/data/users.json','/data/presets.json','/data/decks/admin.json','/data/backups/users.before-deck-split.json','/users.json','/presets.json','/server/users.mjs','/server/json-file.mjs'])assert.equal((await anonymous(route)).status,404);
 assert.equal((await user('/api/auth/register',{username:'newplayer',password:'Trainer1!',role:'admin',status:'approved'})).status,201);
 assert.equal((await user('/api/auth/login',{username:'newplayer',password:'Trainer1!'})).status,403);assert.equal((await user('/api/rooms',{})).status,401);
 const logged=await admin('/api/auth/login',{username:'admin',password:'123456'});assert.equal(logged.status,200);assert.match(logged.headers.get('set-cookie'),/HttpOnly; SameSite=Strict/);assert.equal(logged.headers.get('cache-control'),'no-store');assert.ok(!JSON.stringify(logged.data).includes('hash'));
 const users=(await admin('/api/admin/users')).data.users,newUser=users.find(u=>u.username==='newplayer');assert.equal(newUser.role,'user');assert.equal(newUser.status,'pending');assert.ok(!JSON.stringify(users).includes('password'));
 assert.equal((await admin(`/api/admin/users/${newUser.id}/review`,{status:'approved'})).status,200);
 assert.equal((await user('/api/auth/login',{username:'newplayer',password:'Trainer1!'})).status,200);assert.equal((await user('/api/auth/me')).data.user.username,'newplayer');assert.equal((await user('/api/admin/users')).status,403);assert.equal((await user(`/api/admin/users/${newUser.id}/reset`,{})).status,403);
 const host=(await user('/api/rooms',{})).data,roomPath=`/api/rooms/${host.code}`,beforeReset=(await user(roomPath+'/state',undefined,host.token)).data,oldPoll=user(roomPath+`/state?after=${beforeReset.revision}`,undefined,host.token);assert.equal((await admin(`/api/rooms/${host.code}/state`,undefined,host.token)).status,400);
 assert.equal((await other('/api/auth/login',{username:'newplayer',password:'Trainer1!'})).status,200);assert.equal((await other('/api/rooms/current')).data.room.code,host.code);assert.equal((await other('/api/rooms',{})).status,400);
 assert.equal((await admin(`/api/admin/users/${newUser.id}/reset`,{})).status,200);assert.equal((await user('/api/auth/me')).data.user,null);assert.equal((await user(`/api/rooms/${host.code}/state`,undefined,host.token)).status,401);assert.equal((await other('/api/auth/me')).data.user,null);
 assert.equal((await user('/api/auth/login',{username:'newplayer',password:'Trainer1!'})).status,401);assert.equal((await user('/api/auth/login',{username:'newplayer',password:'111111'})).status,200);
 assert.equal((await user(roomPath+'/cancel',{},host.token)).status,200);assert.equal((await oldPoll).status,401);
 assert.equal((await user('/api/auth/password',{username:'admin',password:'123456',newPassword:'Changed2!'})).status,403);
 assert.equal((await user('/api/auth/password',{username:'newplayer',password:'wrong!',newPassword:'Changed2!'})).status,401);
 assert.equal((await user('/api/auth/password',{username:'newplayer',password:'111111',newPassword:'Changed2!'})).status,200);assert.equal((await user('/api/rooms/current')).status,401);assert.equal((await user('/api/auth/login',{username:'newplayer',password:'111111'})).status,401);assert.equal((await user('/api/auth/login',{username:'newplayer',password:'Changed2!'})).status,200);
 assert.equal((await user('/api/auth/logout',{})).status,200);assert.equal((await user('/api/rooms/current')).status,401);
 // The logged-out change-password page still requires the original credentials.
 assert.equal((await user('/api/auth/password',{username:'newplayer',password:'Changed2!',newPassword:'Changed3!'})).status,200);assert.equal((await user('/api/auth/login',{username:'newplayer',password:'Changed3!'})).status,200);
}));

test('a new browser login immediately revokes old private APIs and room bearers, preserves room recovery and reports the reason',()=>service(async base=>{
 const old=browser(base),next=browser(base,false),opponent=browser(base),admin=browser(base,false),secondAdmin=browser(base,false);
 const identity=(await old('/api/auth/me')).data.user,collection=(await old('/api/collection')).data.collection,host=(await old('/api/rooms',{})).data;
 await opponent('/api/auth/me');
 assert.equal((await next('/api/auth/login',{username:identity.username,password:'wrong!'})).status,401);assert.equal((await old('/api/collection')).status,200);
 const route=`/api/rooms/${host.code}`,view=(await old(route+'/state',undefined,host.token)).data,poll=old(route+`/state?after=${view.revision}`,undefined,host.token);
 assert.equal((await next('/api/auth/login',{username:identity.username.toUpperCase(),password:'Trainer1!'})).status,200);
 const me=await old('/api/auth/me');assert.equal(me.data.user,null);assert.match(me.data.message,/其他浏览器或设备/);
 for(const [endpoint,body,token]of [['/api/collection'],['/api/collection',{collection}],['/api/rooms',{}],[route+'/deck',{deckId:collection.decks[0].id},host.token],[route+'/action',{action:{type:'end'},revision:0},host.token],[route+'/cancel',{},host.token]]){
  const denied=await old(endpoint,body,token);assert.equal(denied.status,401);assert.match(denied.data.error,/其他浏览器或设备/);
 }
 assert.deepEqual((await next('/api/collection')).data.collection,collection);assert.equal((await opponent('/api/collection')).status,200);
 const recovered=(await next('/api/rooms/current')).data.room;assert.equal(recovered.code,host.code);assert.equal((await next(route+'/state',undefined,recovered.token)).status,200);
 await old('/api/auth/logout',{});assert.equal((await next('/api/collection')).status,200);
 await admin('/api/auth/login',{username:'admin',password:'123456'});await secondAdmin('/api/auth/login',{username:'admin',password:'123456'});assert.equal((await admin('/api/admin/users')).status,401);assert.equal((await secondAdmin('/api/admin/users')).status,200);
 await next(route+'/cancel',{},recovered.token);const ended=await poll;assert.equal(ended.status,401);
}));

test('admin disable revokes all browsers, blocks private data and room actions, and enable requires a fresh login',()=>service(async base=>{
 const admin=browser(base,false),a=browser(base),b=browser(base,false),anonymous=browser(base,false);
 const identity=(await a('/api/auth/me')).data.user,collection=(await a('/api/collection')).data.collection,host=(await a('/api/rooms',{})).data,route=`/api/admin/users/${identity.id}/disabled`;
 await admin('/api/auth/login',{username:'admin',password:'123456'});await b('/api/auth/login',{username:identity.username,password:'Trainer1!'});
 assert.equal((await anonymous(route,{disabled:true})).status,401);assert.equal((await b(route,{disabled:true})).status,403);assert.equal((await admin(route,{disabled:'true'})).status,400);
 const adminIdentity=(await admin('/api/auth/me')).data.user;assert.equal((await admin(`/api/admin/users/${adminIdentity.id}/disabled`,{disabled:true})).status,400);
 assert.equal((await admin(route,{disabled:true})).data.user.status,'disabled');assert.equal((await a('/api/auth/me')).data.user,null);assert.equal((await b('/api/collection')).status,401);assert.equal((await a('/api/collection',{collection})).status,401);assert.equal((await a(`/api/rooms/${host.code}/cancel`,{},host.token)).status,401);
 const denied=await b('/api/auth/login',{username:identity.username,password:'Trainer1!'});assert.equal(denied.status,403);assert.match(denied.data.error,/禁用/);assert.equal((await b('/api/auth/password',{username:identity.username,password:'Trainer1!',newPassword:'Changed2!'})).status,403);
 assert.equal((await admin(route,{disabled:false})).data.user.status,'approved');assert.equal((await a('/api/collection')).status,401);assert.equal((await b('/api/collection')).status,401);await a('/api/auth/login',{username:identity.username,password:'Trainer1!'});assert.deepEqual((await a('/api/collection')).data.collection,collection);assert.equal((await a('/api/rooms/current')).data.room.code,host.code);assert.equal((await a(`/api/rooms/${host.code}/cancel`,{},host.token)).status,200);
}));

test('HTTP password endpoints reject weak new passwords even without client validation',()=>service(async base=>{
 const a=browser(base,false),admin=browser(base,false);await admin('/api/auth/login',{username:'admin',password:'123456'});
 for(const password of ['12345678','lowercase1!','UPPERCASE1!','Abcdefgh!','Abcdef12','Abcdef1! ']){const result=await a('/api/auth/register',{username:'weakuser',password});assert.equal(result.status,400);assert.match(result.data.error,/大写字母/);}
 assert.equal((await admin('/api/admin/users')).data.users.length,1);const identity=(await admin('/api/auth/me')).data.user;
 assert.equal((await admin('/api/auth/password',{username:'admin',password:'123456',newPassword:'12345678'})).status,400);assert.equal((await admin('/api/auth/me')).data.user.id,identity.id);
}));

test('auth mutations require same origin and JSON; malformed requests fail without granting a session',()=>service(async base=>{
 const a=browser(base,false);assert.equal((await a('/api/auth/login',{username:'admin',password:'123456'},undefined,{Origin:'https://evil.example'})).status,403);
 const noJson=await fetch(base+'/api/auth/login',{method:'POST',body:'username=admin&password=123456'});assert.equal(noJson.status,415);
 assert.equal((await a('/api/auth/register',null)).status,400);assert.equal((await a('/api/auth/login',[])).status,400);assert.equal((await a('/api/auth/me')).data.user,null);
 assert.equal((await a('/api/auth/login',{username:'admin',password:'123456'})).status,200);
}));

test('failed login attempts are rate limited per username',()=>service(async base=>{
 const a=browser(base,false);for(let i=0;i<30;i++)assert.equal((await a('/api/auth/login',{username:i%2?'UNKNOWN':'unknown',password:'Trainer1!'})).status,401);
 assert.equal((await a('/api/auth/login',{username:'unknown',password:'Trainer1!'})).status,429);assert.equal((await a('/api/auth/me')).data.user,null);
}));


test('global login attempt limit also bounds attempts spread across usernames',()=>service(async base=>{
 const a=browser(base,false);for(let i=0;i<300;i++)assert.equal((await a('/api/auth/login',{username:'name'+i,password:'short'})).status,400);
 assert.equal((await a('/api/auth/login',{username:'admin',password:'123456'})).status,429);
}));

test('shared presets are admin-only to write; personal collections are private and survive fresh sessions',()=>service(async base=>{
 const a=browser(base),b=browser(base),admin=browser(base,false),anonymous=browser(base,false);
 for(const route of ['/api/collection','/api/presets'])assert.equal((await anonymous(route)).status,401);
 const original=(await a('/api/presets')).data.presets,one=(await a('/api/collection')).data.collection,two=(await b('/api/collection')).data.collection;assert.deepEqual(one,two);assert.equal(one.decks.length,11);
 await admin('/api/auth/login',{username:'admin',password:'123456'});
 one.decks[0].name='只属于A的卡组';one.decks.push({id:'a-private-draft',name:'A的私人草稿',list:{ralts:1}});assert.equal((await a('/api/collection',{collection:one})).status,200);
 assert.ok(!JSON.stringify((await b('/api/collection')).data).includes('只属于A'));assert.ok(!JSON.stringify((await b('/api/presets')).data).includes('A的私人草稿'));assert.ok(!JSON.stringify((await admin('/api/admin/users')).data).includes('A的私人草稿'));
 const edited={...original.decks[0],name:'所有人看到的预组卡'};assert.equal((await b('/api/presets',{deck:edited,revision:original.revision})).status,403);assert.equal((await admin('/api/presets',{deck:edited,revision:original.revision})).status,200);assert.equal((await a('/api/presets')).data.presets.decks[0].name,edited.name);assert.equal((await b('/api/presets')).data.presets.decks[0].name,edited.name);
 const saved=(await a('/api/collection')).data.collection;assert.equal(saved.decks[0].name,'只属于A的卡组');assert.equal((await a('/api/collection',{collection:one})).status,409);
 // No caller can choose another user's collection with query parameters or body fields.
 assert.deepEqual((await b('/api/collection?userId=someone-else')).data.collection,two);
 await a('/api/auth/logout',{});assert.equal((await a('/api/collection')).status,401);
 // This fixture's username is deliberately read from the authenticated identity, never browser storage.
 const otherName=(await b('/api/auth/me')).data.user.username,users=(await admin('/api/admin/users')).data.users,owner=users.find(u=>u.username.startsWith('tester')&&u.username!==otherName);assert.ok(owner);
 const fresh=browser(base,false);assert.equal((await fresh('/api/auth/login',{username:owner.username,password:'Trainer1!'})).status,200);assert.deepEqual((await fresh('/api/collection')).data.collection,saved);
 for(const route of ['/data/pokemon.sqlite','/data/pokemon.sqlite-wal','/data/pokemon.sqlite-shm','/data/pokemon.sqlite.initialized','/data/users.json','/data/presets.json',`/data/decks/${owner.id}.json`,`/decks/${owner.id}.json`])assert.equal((await fresh(route)).status,404);
}));

test('SQLite decks survive a service restart and a fresh browser login',async t=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-restart-')),file=path.join(dir,'users.json');let server;
 async function start(){server=createGameServer(undefined,{publicOrigin:'',usersFile:file});await server.authReady;await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));return `http://127.0.0.1:${server.address().port}`;}
 async function stop(){server.closeAllConnections();await new Promise(resolve=>server.close(resolve));server=null;}
 t.after(async()=>{if(server)await stop();await rm(dir,{recursive:true,force:true});});
 const base=await start(),a=browser(base),b=browser(base),own=(await a('/api/collection')).data.collection,other=(await b('/api/collection')).data.collection,identity=(await a('/api/auth/me')).data.user;
 own.decks=[{id:'restart-draft',name:'重启后仍保留',list:{ralts:1}}];own.selected=['restart-draft','restart-draft'];const saved=(await a('/api/collection',{collection:own})).data.collection;assert.equal(saved.revision,2);
 const db=new DatabaseSync(path.join(dir,'pokemon.sqlite'),{readOnly:true});assert.equal(db.prepare('SELECT name FROM decks WHERE owner_id=?').get(identity.id).name,'重启后仍保留');assert.equal(db.prepare('PRAGMA integrity_check').get().integrity_check,'ok');db.close();
 const otherIdentity=(await b('/api/auth/me')).data.user;await stop();const nextBase=await start(),fresh=browser(nextBase,false),freshOther=browser(nextBase,false);assert.equal((await fresh('/api/collection')).status,401);
 assert.equal((await fresh('/api/auth/login',{username:identity.username,password:'Trainer1!'})).status,200);assert.deepEqual((await fresh('/api/collection')).data.collection,saved);
 assert.equal((await freshOther('/api/auth/login',{username:otherIdentity.username,password:'Trainer1!'})).status,200);assert.deepEqual((await freshOther('/api/collection')).data.collection,other);
 assert.equal((await freshOther(`/data/decks/${identity.id}.json`)).status,404);assert.equal((await fresh('/api/collection')).headers.get('cache-control'),'no-store');
});


test('room deck selection uses only server-saved personal decks, ignores supplied card lists and rejects shared-only or foreign decks',()=>service(async base=>{
 const a=browser(base),b=browser(base),admin=browser(base,false);await admin('/api/auth/login',{username:'admin',password:'123456'});
 const own=(await a('/api/collection')).data.collection,other=(await b('/api/collection')).data.collection;
 own.decks=[{...own.decks[0],id:'private-a',name:'A个人修改',list:{ralts:4,psychic:56}}];own.selected=['private-a','private-a'];assert.equal((await a('/api/collection',{collection:own})).status,200);
 other.decks=[{...other.decks[0],id:'private-b',name:'B个人卡组'}];other.selected=['private-b','private-b'];assert.equal((await b('/api/collection',{collection:other})).status,200);
 const made=(await a('/api/rooms',{})).data,joined=(await b(`/api/rooms/${made.code}/join`,{})).data,room=`/api/rooms/${made.code}`;
 for(const body of [{deckId:DECKS[0].id},{deck:DECKS[0]},{deckId:'private-b'},{deck:{name:'未保存卡表',list:{ralts:4,psychic:56}}}]){const denied=await a(room+'/deck',body,made.token);assert.equal(denied.status,400);assert.equal((await a(room+'/state',undefined,made.token)).data.players[0].ready,false);}
 assert.equal((await a(room+'/deck',{deck:{id:'private-a',name:'伪造名称',list:DECKS[0].list}},made.token)).status,200);
 assert.equal((await a(room+'/state',undefined,made.token)).data.players[0].name,'A个人修改');
 assert.equal((await b(room+'/deck',{deckId:'private-a'},joined.token)).status,400);assert.equal((await b(room+'/deck',{deckId:'private-b'},joined.token)).status,200);
 const view=(await a(room+'/state',undefined,made.token)).data;assert.equal((await (view.coin?b:a)(room+'/initiative',{first:0},view.coin?joined.token:made.token)).status,200);
 const started=(await a(room+'/state',undefined,made.token)).data;assert.deepEqual(started.state.players[0].deckList,{ralts:4,psychic:56});
}));

test('versioned WebP and original PNG use immutable cache; unversioned images revalidate without transferring bodies',()=>service(async base=>{
 const card=CARDS.charizard,preview=await fetch(base+'/'+card.imageWebp.slice(2));assert.equal(preview.status,200);assert.equal(preview.headers.get('content-type'),'image/webp');assert.equal(preview.headers.get('cache-control'),'public, max-age=31536000, immutable');const bytes=Buffer.from(await preview.arrayBuffer());assert.equal(bytes.subarray(8,12).toString(),'WEBP');
 const original=await fetch(base+'/'+card.imageOriginal.slice(2));assert.equal(original.status,200);assert.equal(original.headers.get('cache-control'),'public, max-age=31536000, immutable');assert.equal(original.headers.get('content-type'),'image/png');await original.arrayBuffer();
 const raw=await fetch(base+'/'+card.image.slice(2)),etag=raw.headers.get('etag'),modified=raw.headers.get('last-modified');assert.equal(raw.headers.get('cache-control'),'public, max-age=0, must-revalidate');const length=(await raw.arrayBuffer()).byteLength;
 for(const headers of [{'If-None-Match':etag},{'If-None-Match':'W/'+etag},{'If-None-Match':'"other", '+etag},{'If-Modified-Since':modified}]){const cached=await fetch(base+'/'+card.image.slice(2),{headers});assert.equal(cached.status,304);assert.equal((await cached.arrayBuffer()).byteLength,0);assert.equal(cached.headers.get('etag'),etag);}
 const head=await fetch(base+'/'+card.imageWebp.slice(2),{method:'HEAD'});assert.equal(head.status,200);assert.equal(Number(head.headers.get('content-length')),bytes.length);assert.equal((await head.arrayBuffer()).byteLength,0);
 const mismatch=await fetch(base+'/'+card.image.slice(2),{headers:{'If-None-Match':'"other"','If-Modified-Since':modified}});assert.equal(mismatch.status,200);assert.equal((await mismatch.arrayBuffer()).byteLength,length);
 const fake=await fetch(base+'/'+card.image.slice(2)+'?v=000000000000');assert.equal(fake.status,200);assert.ok(!fake.headers.get('cache-control').includes('immutable'));await fake.arrayBuffer();
}));

test('HTML and private APIs never inherit image caching, including errors and version-like queries',()=>service(async base=>{
 const page=await fetch(base+'/?v=000000000000');assert.equal(page.headers.get('cache-control'),'no-cache');await page.text();
 const missing=await fetch(base+'/assets/cards/webp/missing.000000000000.webp');assert.equal(missing.status,404);assert.ok(!missing.headers.get('cache-control').includes('immutable'));await missing.text();
 const a=browser(base);for(const route of ['/api/collection?v=000000000000','/api/auth/me','/api/rooms/current']){const response=await a(route);assert.equal(response.status,200);assert.equal(response.headers.get('cache-control'),'no-store');assert.equal(response.headers.get('etag'),null);}
}));

test('replacing image content invalidates old validators and old version URLs even for equal-size files',async()=>{
 const dir=await mkdtemp(path.join(tmpdir(),'pokemon-image-update-')),file=path.join(dir,'card.png'),a=Buffer.from('first-image-data'),b=Buffer.from('other-image-data');const hash=bytes=>createHash('sha256').update(bytes).digest('hex').slice(0,12);await writeFile(file,a);
 const server=http.createServer((req,res)=>serveStatic(req,res,file,new URL(req.url,'http://localhost'),'image/png').catch(()=>{res.writeHead(500);res.end();}));await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 try{const base=`http://127.0.0.1:${server.address().port}`,first=await fetch(base+'/?v='+hash(a)),etag=first.headers.get('etag');assert.ok(first.headers.get('cache-control').includes('immutable'));await first.arrayBuffer();await writeFile(file,b);
  const old=await fetch(base+'/?v='+hash(a),{headers:{'If-None-Match':etag}});assert.equal(old.status,200);assert.ok(!old.headers.get('cache-control').includes('immutable'));assert.notEqual(old.headers.get('etag'),etag);assert.deepEqual(Buffer.from(await old.arrayBuffer()),b);
  const fresh=await fetch(base+'/?v='+hash(b));assert.ok(fresh.headers.get('cache-control').includes('immutable'));await fresh.arrayBuffer();
 }finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));await rm(dir,{recursive:true,force:true});}
});
