import test from 'node:test';
import assert from 'node:assert/strict';
import {RoomClient} from '../dist/room-client.js';

function fixture(t){
 const cache=new Map(),requests=[],views=[],pending=[];
 const rooms={
  ai:{mode:'ai',aiEngine:'ppo',code:'900001',seat:0,active:true,token:'robot',suspended:true},
  multiplayer:{code:'100002',seat:1,active:true,token:'human'}
 };
 const storage={getItem:k=>cache.get(k)??null,setItem:(k,v)=>cache.set(k,v),removeItem:k=>cache.delete(k)};
 const mocks={localStorage:storage,sessionStorage:storage,window:{addEventListener(){}},fetch:async(url,opts)=>{
  requests.push([url,opts.headers.Authorization]);
  const json=data=>({ok:true,json:async()=>structuredClone(data)});
  if(url==='/api/rooms/current')return json({rooms});
  if(url.startsWith('/api/rooms/current?mode='))return json({room:rooms[url.split('=')[1]]});
  if(url.endsWith('/ai-continue'))rooms.ai.suspended=false;
  if(url.endsWith('/ai-suspend'))rooms.ai.suspended=true;
  if(url.includes('/state'))return new Promise(resolve=>pending.push(view=>resolve(json(view))));
  return json({ok:true});
 }};
 for(const [key,value] of Object.entries(mocks)){
  const old=Object.getOwnPropertyDescriptor(globalThis,key);
  Object.defineProperty(globalThis,key,{value,configurable:true,writable:true});
  t.after(()=>{if(old)Object.defineProperty(globalThis,key,old);else delete globalThis[key];});
 }
 const client=new RoomClient({onStatus(){},onView:view=>views.push(view)});
 client.setUser('owner');
 t.after(()=>{client.stop();for(const respond of pending)respond({});});
 return {rooms,cache,client,requests,views,pending};
}

test('only the selected seat authorizes a connection and a late AI view cannot replace multiplayer',async t=>{
 const {client,requests,views,pending}=fixture(t);
 await client.current();
 assert.equal(client.credentials,null);
 await client.restore('ai');
 assert.deepEqual(requests.at(-2),['/api/rooms/900001/ai-continue','Bearer robot']);
 assert.deepEqual(requests.at(-1),['/api/rooms/900001/state?after=-1','Bearer robot']);
 client.leave();await client.suspending;
 assert.deepEqual(requests.at(-1),['/api/rooms/900001/ai-suspend','Bearer robot']);
 assert.equal(client.saved('ai').suspended,true);
 await client.restore('multiplayer');
 assert.deepEqual(requests.at(-1),['/api/rooms/100002/state?after=-1','Bearer human']);
 pending.shift()({code:'900001',phase:'cancelled',mode:'ai'});
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(views.length,0);
 assert.equal(client.credentials.code,'100002');
 assert.equal(client.saved('ai').code,'900001');
 client.leave();assert.equal(requests.filter(([url])=>url.endsWith('/ai-suspend')).length,1);
});

test('a background refresh cannot replace the selected seat or refresh an unrelated mode',async t=>{
 const {client,rooms,requests}=fixture(t);
 await client.current();
 const changed=[];
 client.onMembership=modes=>changed.push(modes);
 rooms.ai.suspended=false;
 await client.current();
 assert.deepEqual(changed,[['ai']]);
 const original=fetch;
 let release;
 globalThis.fetch=(url,opts)=>url==='/api/rooms/current'
  ?new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>({rooms:{multiplayer:null,ai:null}})});})
  :original(url,opts);
 const refresh=client.current();
 rooms.multiplayer={code:'111111',seat:0,token:'fresh',active:true};
 await client.restore('multiplayer');
 release();await refresh;
 assert.equal(client.saved('ai').token,'robot');
 assert.equal(client.saved('multiplayer').token,'fresh');
 assert.deepEqual(requests.at(-1),['/api/rooms/111111/state?after=-1','Bearer fresh']);
});

test('room release, account change, and missing storage never select the other mode',async t=>{
 const {client,cache,rooms}=fixture(t);
 await client.current();
 assert.equal(cache.size,2);
 rooms.multiplayer=null;
 await assert.rejects(client.restore('multiplayer'),/双人/);
 assert.equal(client.credentials,null);assert.equal(cache.size,1);
 assert.equal(client.saved('ai').token,'robot');
 client.setUser('other');
 assert.equal(client.saved('ai'),null);assert.equal(cache.size,0);
 localStorage.setItem=()=>{throw Error('storage denied');};
 await client.current();assert.equal(client.saved('ai').token,'robot');
 client.forget('900001');assert.equal(client.saved('ai'),null);
});
