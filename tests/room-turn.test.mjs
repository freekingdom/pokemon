import test from 'node:test';
import assert from 'node:assert/strict';
import {RoomTurnTracker} from '../dist/room-turn.js';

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
