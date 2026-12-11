import test from 'node:test';
import assert from 'node:assert/strict';
import {createAuthUI} from '../dist/auth.js';

function fixture(t,initial){
 const originals={window:globalThis.window,fetch:globalThis.fetch,setInterval:globalThis.setInterval};
 t.after(()=>{for(const [key,value]of Object.entries(originals)){if(value===undefined)delete globalThis[key];else globalThis[key]=value;}});
 const events={},calls={login:0,logout:0,requests:0},app={innerHTML:'',addEventListener(){}};let payload=initial,tick,interval;
 globalThis.window={addEventListener(name,callback){events[name]=callback;}};
 globalThis.setInterval=(callback,ms)=>{tick=callback;interval=ms;};
 globalThis.fetch=async()=>{calls.requests++;return {ok:true,json:async()=>payload};};
 const ui=createAuthUI({app,header:()=>'',esc:String,confirmDialog:async()=>true,canLeave:async()=>true,onLogin:async()=>{calls.login++;},onLogout:()=>{calls.logout++;}});
 return {app,calls,ui,events,set(value){payload=value;},tick:()=>tick(),interval:()=>interval};
}

test('session checks return a replaced browser to login with the server reason; focus also checks immediately',async t=>{
 const f=fixture(t,{user:{id:'one',username:'trainer'}});await f.ui.init();assert.equal(f.calls.login,1);assert.equal(f.interval(),10000);
 f.set({user:null,message:'账号已在其他浏览器或设备登录，请重新登录。'});await f.events.focus();assert.equal(f.calls.logout,1);assert.match(f.app.innerHTML,/欢迎回来/);assert.match(f.app.innerHTML,/其他浏览器或设备/);
 const requests=f.calls.requests;await f.tick();assert.equal(f.calls.requests,requests);
});

test('periodic checks detect replacement without a user action, and refreshing preserves the explanation',async t=>{
 const f=fixture(t,{user:{id:'one',username:'trainer'}});await f.ui.init();f.set({user:null,message:'账号已在其他浏览器或设备登录，请重新登录。'});await f.tick();assert.equal(f.calls.logout,1);assert.match(f.app.innerHTML,/其他浏览器或设备/);
 await f.ui.init();assert.match(f.app.innerHTML,/欢迎回来/);assert.match(f.app.innerHTML,/其他浏览器或设备/);
});
