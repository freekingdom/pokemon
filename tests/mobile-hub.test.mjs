import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as settle} from 'node:timers/promises';
import {Game} from '../dist/engine.js';

let instance=0;
const key='pokemon-duel-v1:one';
const user={id:'one',username:'trainer',role:'user'};

// Run the actual app entry point, login handlers and navigation without a server.
async function browser(t,{initial=user,save,blocked=false,mobile=true,rooms={multiplayer:null,ai:null}}={}){
 const events={},listeners={},store=new Map(),calls=[];
 let account=initial;
 if(save!==undefined)store.set(key,save);
 const storage={
  getItem(k){if(blocked)throw Error('storage denied');return store.get(k)??null;},
  setItem(k,v){if(blocked)throw Error('storage denied');store.set(k,v);},
  removeItem(k){if(blocked)throw Error('storage denied');store.delete(k);}
 };
 const feedback={},toast={style:{}},root={innerHTML:'',querySelector:()=>({focus(){},addEventListener(){},classList:{add(){}}})};
 const app={innerHTML:'',querySelector:s=>s==='.auth-feedback'?feedback:null,querySelectorAll:()=>[],
  addEventListener(name,cb){(listeners[name]??=[]).push(cb);}};
 const masks=new Set();
 const mocks={
  document:{body:{dataset:{},append:m=>masks.add(m)},querySelector:s=>({'#app':app,'#modal-root':root,'#toast':toast}[s]??null),
   createElement(){const button={focus(){}};return {querySelector:()=>button,remove(){masks.delete(this);}};}},
  window:{matchMedia:()=>({matches:mobile}),addEventListener(name,cb){events[name]=cb;}},
  setInterval(){},localStorage:storage,sessionStorage:storage,
  FormData:class{*[Symbol.iterator](){yield ['username','trainer'];yield ['password','test-only'];}},
  async fetch(url,opts){
   calls.push(url);
   const routes={'/api/auth/me':{user:account},'/api/auth/login':{user},'/api/rooms/current':{rooms,room:rooms.multiplayer??rooms.ai},
    '/api/collection':{collection:{decks:[],selected:[null,null],version:1}},'/api/presets':{presets:{decks:[],revision:0}},'/api/ai/status':{}};
   if(url==='/api/recordings/practice'){
    const {id,events}=JSON.parse(opts.body);routes[url]={id,lastSeq:events.at(-1).seq};
   }
   assert.ok(Object.hasOwn(routes,url),url);
   return {ok:true,json:async()=>routes[url]};
  }
 };
 for(const [k,v] of Object.entries(mocks)){
  const old=Object.getOwnPropertyDescriptor(globalThis,k);
  t.after(()=>{if(old)Object.defineProperty(globalThis,k,old);else delete globalThis[k];});
  Object.defineProperty(globalThis,k,{value:v,writable:true,configurable:true});
 }
 await import('../dist/app.js?mobile-hub='+ ++instance);
 await settle();
 return {app,calls,store,masks,feedback,toast,root,
  async submit(){
   const form={matches:()=>false,closest:s=>s==='[data-auth-form]'?form:null,querySelector:()=>({})};
   for(const cb of listeners.submit)await cb({target:form,preventDefault(){}});
  },
  async click(cmd){
   const button={dataset:{cmd},closest:s=>s==='[data-cmd]'?button:null};
   for(const cb of listeners.click)await cb({target:button});
   await settle();
  },
  back:view=>events.popstate({state:view?{view}:null}),
  async switchUser(next){account=next;await events.focus();}
 };
}

test('mobile form login without a practice save reaches the hub and survives back navigation',async t=>{
 const f=await browser(t,{initial:null});
 assert.match(f.app.innerHTML,/欢迎回来/);
 await f.submit();
 assert.equal(f.feedback.textContent,undefined);
 assert.match(f.app.innerHTML,/mobile-hub/);
 assert.doesNotMatch(f.app.innerHTML,/data-cmd="resume"/);
 assert.ok(f.calls.includes('/api/rooms/current'));
 await f.click('resume'); // Stale command after the previous save became unavailable.
 assert.match(f.app.innerHTML,/mobile-hub/);
 assert.equal(f.toast.textContent,undefined);
 for(const [cmd,expected] of [['home',/练习，从这里开始/],['multiplayer',/multiplayer-page/],['ai',/ai-page/]]){
  await f.click(cmd);
  assert.match(f.app.innerHTML,expected);
  await f.back();
  assert.match(f.app.innerHTML,/mobile-hub/);
 }
});

for(const [label,options] of Object.entries({
 'blocked storage':{blocked:true},'invalid JSON':{save:'{'},'old version':{save:'{"version":0}'},
 'missing players':{save:'{"version":1,"phase":"play","recordingId":"old"}'},
 'missing setup flags':{save:JSON.stringify({...new Game().newGame(0),setupDone:null})},
 'missing stadium card':{save:JSON.stringify({...new Game().newGame(0),stadium:{}})},
 'broken seat':{save:JSON.stringify({...new Game().newGame(0),players:[null,null]})}
}))test('mobile session restore ignores '+label+' without deleting local data',async t=>{
 const f=await browser(t,options);
 assert.match(f.app.innerHTML,/mobile-hub/);
 assert.doesNotMatch(f.app.innerHTML,/data-cmd="resume"/);
 await f.click('home');
 assert.doesNotMatch(f.app.innerHTML,/data-cmd="resume"/);
 await f.click('hub');
 assert.match(f.app.innerHTML,/mobile-hub/);
 assert.equal(f.store.get(key),options.save);
});

test('a valid setup save resumes, and back or account switch leaves no stale handoff',async t=>{
 const save=JSON.stringify(new Game().newGame(0)),f=await browser(t,{save});
 assert.match(f.app.innerHTML,/继续上次单人练习/);
 assert.equal(f.store.get(key),save);
 await f.click('resume');
 assert.match(f.app.innerHTML,/game-shell/);
 assert.equal(f.masks.size,1);
 await f.back('hub');
 assert.equal(f.masks.size,0);
 assert.match(f.app.innerHTML,/继续上次单人练习/);
 await f.click('resume');
 assert.equal(f.masks.size,1);
 await f.switchUser({...user,id:'two'});
 assert.equal(f.masks.size,0);
 assert.equal(document.body.dataset.private,'false');
 assert.match(f.app.innerHTML,/mobile-hub/);
 assert.doesNotMatch(f.app.innerHTML,/data-cmd="resume"/);
 assert.ok(f.store.has(key));
});

test('expiring a session during handoff restores the login screen without a private overlay',async t=>{
 const f=await browser(t,{save:JSON.stringify(new Game().newGame(1))});
 await f.click('resume');
 assert.equal(f.masks.size,1);
 await f.switchUser(null);
 await settle();
 assert.match(f.app.innerHTML,/欢迎回来/);
 assert.equal(f.masks.size,0);
 assert.equal(document.body.dataset.private,'false');
});

test('a completed game is reviewable but is not offered as unfinished',async t=>{
 const game=new Game();game.newGame(0);game.finish(0,'test');
 const f=await browser(t,{save:JSON.stringify(game.s)});
 assert.match(f.app.innerHTML,/查看上次对局/);
 assert.doesNotMatch(f.app.innerHTML,/继续上次单人练习|未完成的本地对局/);
 await f.click('home');
 assert.match(f.app.innerHTML,/查看上次对局/);
 await f.click('resume');
 assert.match(f.root.innerHTML,/对局结束/);
 assert.equal(f.masks.size,0);
 assert.ok(!f.calls.includes('/api/recordings/practice'));
 assert.equal(f.store.get(key),JSON.stringify(game.s));
});

test('phone shows all three saves on the hub and isolates the two mode pages',async t=>{
 const rooms={multiplayer:{code:'123456',seat:0,token:'multi',active:true},ai:{mode:'ai',aiEngine:'ppo',code:'987654',seat:0,token:'ai',active:true,suspended:true}};
 const save=JSON.stringify(new Game().newGame(1));
 const f=await browser(t,{save,mobile:true,rooms});
 const hub=()=>{
  assert.match(f.app.innerHTML,/继续上次单人练习/);
  assert.match(f.app.innerHTML,/房间 123456/);
  assert.match(f.app.innerHTML,/PPO · 已暂停/);
  assert.match(f.app.innerHTML,/继续人机对战/);
  assert.doesNotMatch(f.app.innerHTML,/987654/);
 };
 hub();
 assert.equal(f.calls.some(s=>s.includes('/state')),false);
 await f.click('multiplayer');
 assert.match(f.app.innerHTML,/data-cmd="restoreRoom" data-mode="multiplayer"/);
 assert.doesNotMatch(f.app.innerHTML,/data-mode="ai"|987654/);
 await f.back();hub();
 await f.click('ai');
 assert.match(f.app.innerHTML,/data-cmd="restoreRoom" data-mode="ai"/);
 assert.doesNotMatch(f.app.innerHTML,/123456|987654/);
 await f.click('hub');hub();
 await f.click('home');
 assert.match(f.app.innerHTML,/继续练习/);
 assert.doesNotMatch(f.app.innerHTML,/restoreRoom/);
 assert.equal(f.store.get(key),save);
});

test('desktop skips the hub page, hides 对战大厅 from sidebar, and keeps all three mode saves isolated',async t=>{
 const rooms={multiplayer:{code:'123456',seat:0,token:'multi',active:true},ai:{mode:'ai',aiEngine:'ppo',code:'987654',seat:0,token:'ai',active:true,suspended:true}};
 const save=JSON.stringify(new Game().newGame(1));
 const f=await browser(t,{save,mobile:false,rooms});
 assert.doesNotMatch(f.app.innerHTML,/mobile-hub|对战大厅/);
 assert.match(f.app.innerHTML,/练习，从这里开始/);
 assert.match(f.app.innerHTML,/继续练习/);
 assert.doesNotMatch(f.app.innerHTML,/restoreRoom/);
 await f.click('multiplayer');
 assert.match(f.app.innerHTML,/data-cmd="restoreRoom" data-mode="multiplayer"/);
 assert.doesNotMatch(f.app.innerHTML,/data-mode="ai"|987654/);
 await f.click('ai');
 assert.match(f.app.innerHTML,/data-cmd="restoreRoom" data-mode="ai"/);
 assert.doesNotMatch(f.app.innerHTML,/123456|987654/);
 await f.click('hub');
 assert.doesNotMatch(f.app.innerHTML,/mobile-hub/);
 assert.match(f.app.innerHTML,/练习，从这里开始/);
 assert.equal(f.store.get(key),save);
});

test('desktop without saves opens practice directly with no hub or resume buttons',async t=>{
 const f=await browser(t,{mobile:false});
 assert.doesNotMatch(f.app.innerHTML,/mobile-hub|对战大厅/);
 assert.match(f.app.innerHTML,/练习，从这里开始/);
 assert.doesNotMatch(f.app.innerHTML,/data-cmd="(?:resume|restoreRoom)"/);
});

test('setup board clearly shows 先攻 and 后攻 badges on both desktop and mobile HUD',async t=>{
 const save=JSON.stringify(new Game().newGame(1));
 const mobile=await browser(t,{save,mobile:true});
 await mobile.click('resume');
 assert.match(mobile.app.innerHTML,/起手准备 · 你是先攻|起手准备 · 你是后攻/);
 assert.match(mobile.app.innerHTML,/order-badge order-first">先攻/);
 assert.match(mobile.app.innerHTML,/order-badge order-second">后攻/);

 const desktop=await browser(t,{save,mobile:false});
 await desktop.click('resume');
 assert.match(desktop.app.innerHTML,/setup-order-lead/);
 assert.match(desktop.app.innerHTML,/本局你是先攻|本局你是后攻/);
 assert.match(desktop.app.innerHTML,/order-badge order-first">先攻/);
 assert.match(desktop.app.innerHTML,/order-badge order-second">后攻/);
});

test('neoUpper energy shows distinct ACE SPEC visuals for Stage 2 active and pre-Stage 2 pending',async t=>{
 const g=new Game();g.newGame(0);
 g.s.phase='play';g.s.turn=3;g.s.current=0;
 g.s.players[0].active={id:'m1',stack:[{id:'c1',key:'dreepy'},{id:'c2',key:'drakloak'},{id:'c3',key:'dragapult'}],energies:[{id:'e1',key:'neoUpper'}],tool:null,damage:0,born:1,evolved:2,used:false};
 g.s.players[0].bench=[{id:'m2',stack:[{id:'c4',key:'dreepy'}],energies:[{id:'e2',key:'neoUpper'}],tool:null,damage:0,born:1,evolved:0,used:false}];
 g.s.players[1].active={id:'m3',stack:[{id:'c5',key:'budew'}],energies:[],tool:null,damage:0,born:1,evolved:0,used:false};
 const f=await browser(t,{save:JSON.stringify(g.s),mobile:true});
 await f.click('resume');
 assert.match(f.app.innerHTML,/has-neo-upper-active/);
 assert.match(f.app.innerHTML,/energy-ace-active[^>]*>★全×2/);
 assert.match(f.app.innerHTML,/fn-ace-badge active">★ 新冲天 · 全×2/);
 assert.match(f.app.innerHTML,/has-neo-upper-pending/);
 assert.match(f.app.innerHTML,/energy-ace-pending[^>]*>★无/);
});
