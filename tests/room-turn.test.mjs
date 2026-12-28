import test from 'node:test';
import assert from 'node:assert/strict';
import {RoomTurnTracker,RoomInitiativeTracker} from '../dist/room-turn.js';

const view=(overrides={})=>({code:'123456',seat:1,phase:'battle',busy:false,choice:null,state:{phase:'play',current:1,turn:2,players:[{turns:1},{turns:1}]},...overrides});
test('own first turn and later turns notify once, including when joining a running game',()=>{
 const t=new RoomTurnTracker(),v=view();
 assert.deepEqual(t.update(v),{active:true,notify:true,turn:1});
 assert.equal(t.update({...v,revision:20}).notify,false);
 assert.equal(t.update(structuredClone(v)).notify,false); // reconnect snapshot
 assert.equal(t.update({...v,state:{...v.state,current:0,turn:3}}).active,false);
 assert.deepEqual(t.update({...v,state:{...v.state,turn:4,players:[{turns:2},{turns:2}]}}),{active:true,notify:true,turn:2});
});
test('setup, opponent turns, end of game and cancelled rooms never notify',()=>{
 const t=new RoomTurnTracker(),v=view();
 for(const x of [null,{...v,state:null},{...v,state:{...v.state,phase:'setup'}},{...v,state:{...v.state,current:0}},{...v,state:{...v.state,phase:'finished'}},{...v,phase:'cancelled'}])assert.deepEqual(t.update(x),{active:false,notify:false,turn:null});
 assert.equal(t.update(v).notify,true);
});
test('wait for settlement and choices without losing or repeating the turn alert',()=>{
 const t=new RoomTurnTracker(),v=view();
 assert.equal(t.update({...v,busy:true}).notify,false);
 assert.equal(t.update({...v,choice:{id:'forced-choice'}}).notify,false);
 assert.equal(t.update(v).notify,true);
 assert.equal(t.update({...v,busy:true}).active,false);
 assert.equal(t.update(v).notify,false);
});
test('a new room or seat has its own alert, and leaving clears the tracker',()=>{
 const t=new RoomTurnTracker(),v=view();t.update(v);
 assert.equal(t.update({...v,code:'654321'}).notify,true);
 assert.equal(t.update({...v,seat:0,state:{...v.state,current:0}}).notify,true);
 t.reset();assert.equal(t.update(v).notify,true);
});

const setupView=(overrides={})=>({
 code:'888001',mode:'ai',seat:0,phase:'battle',coin:1,busy:false,choice:null,
 state:{phase:'setup',first:1,setupDone:[false,false],players:[{active:null,bench:[]},{active:null,bench:[]}]},
 ...overrides,
});

test('initiative tracker notifies once when AI or opponent wins coin and enters setup',()=>{
 const t=new RoomInitiativeTracker(),v=setupView();
 assert.deepEqual(t.update(v),{active:true,notify:true,coinWinner:1,first:1,isFirst:false});
 // Subsequent setup updates while opponent finishes setup stay active without re-notifying.
 assert.deepEqual(t.update({...v,revision:4,state:{...v.state,setupDone:[false,true]}}),{active:true,notify:false,coinWinner:1,first:1,isFirst:false});
 // Once player places a Pokemon or marks ready, banner/modal is no longer active.
 assert.equal(t.update({...v,state:{...v.state,players:[{active:{id:'p1'},bench:[]},{active:null,bench:[]}]}}).active,false);
 assert.equal(t.update({...v,state:{...v.state,setupDone:[true,false]}}).active,false);
});

test('initiative tracker skips modal when human won coin toss, in play phase, or already mid-setup',()=>{
 const t=new RoomInitiativeTracker();
 assert.equal(t.update(setupView({coin:0,state:{phase:'setup',first:0,setupDone:[false,false],players:[{active:null,bench:[]},{active:null,bench:[]}]}})).notify,false);
 assert.equal(t.update(setupView({state:{phase:'play',first:1,setupDone:[true,true],players:[{active:{id:'a'},bench:[]},{active:{id:'b'},bench:[]}]}})).notify,false);
 assert.equal(t.update(setupView({state:{phase:'setup',first:1,setupDone:[false,false],players:[{active:{id:'a'},bench:[]},{active:null,bench:[]}]}})).notify,false);
 // AI choosing to go second still notifies human that they are going first!
 assert.deepEqual(t.update(setupView({code:'888002',coin:1,state:{phase:'setup',first:0,setupDone:[false,false],players:[{active:null,bench:[]},{active:null,bench:[]}]}})),{active:true,notify:true,coinWinner:1,first:0,isFirst:true});
});

test('initiative tracker resets cleanly on new room or reset()',()=>{
 const t=new RoomInitiativeTracker(),v=setupView();
 assert.equal(t.update(v).notify,true);
 assert.equal(t.update(v).notify,false);
 assert.equal(t.update({...v,code:'888009'}).notify,true);
 t.reset();
 assert.equal(t.update(v).notify,true);
});
