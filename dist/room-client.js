// Room bearers use Authorization; an HttpOnly cookie binds the browser across tabs.
// Commands and state use the same origin; hosting later can keep the browser protocol unchanged.
const modes=['multiplayer','ai'];
const modeOf=seat=>seat?.mode==='ai'?'ai':'multiplayer';
export class RoomClient{
 constructor({onView,onStatus,onMembership,onUnauthorized}){
  Object.assign(this,{onView,onStatus,onMembership,onUnauthorized});
  this.credentials=null;this.view=null;this.connected=false;this.generation=0;
  this.userId=null;this.seats={};this.refreshId=0;this.suspending=Promise.resolve();
  window.addEventListener('storage',e=>{
   if(this.userId&&modes.some(mode=>e.key===this.key(mode)))this.current().catch(()=>{});
  });
  window.addEventListener('focus',()=>{if(this.userId&&!this.credentials)this.current().catch(()=>{});});
 }
 key(mode){return 'pokemon-room-seat:'+this.userId+':'+mode;}
 setUser(id){
  this.stop();this.refreshId++;
  if(this.userId&&this.userId!==id)for(const mode of modes)try{localStorage.removeItem(this.key(mode));}catch{}
  this.userId=id;this.seats={};
  // Never guess which account or mode owns an old, unscoped token.
  try{localStorage.removeItem('pokemon-room-seat');sessionStorage.removeItem('pokemon-room-seat');}catch{}
  if(!id)return;
  for(const mode of modes)try{
   const cached=JSON.parse(localStorage.getItem(this.key(mode)));
   if(cached?.active&&cached.token&&cached.code&&modeOf(cached)===mode)this.seats[mode]=cached;
  }catch{}
 }
 saved(mode){return this.seats[mode]??null;}
 store(mode,seat){
  const previous=this.saved(mode);
  if(seat&&modeOf(seat)!==mode)throw Error('对战模式不匹配，请刷新大厅。');
  const value=seat?{...seat,active:true}:null;
  if(JSON.stringify(previous)===JSON.stringify(value))return false;
  this.seats[mode]=value;
  try{if(value)localStorage.setItem(this.key(mode),JSON.stringify(value));else localStorage.removeItem(this.key(mode));}catch{}
  return true;
 }
 forget(code){
  for(const mode of modes)if(this.saved(mode)?.code===code&&this.store(mode,null))this.onMembership?.([mode]);
 }
 async current(){
  const generation=this.generation,id=++this.refreshId;
  const {rooms,room}=await this.request('rooms/current');
  if(generation!==this.generation||id!==this.refreshId)return;
  const changed=[];
  for(const mode of modes){
   const value=rooms?rooms[mode]:(room&&modeOf(room)===mode?room:null);
   if(this.store(mode,value))changed.push(mode);
  }
  if(changed.length)this.onMembership?.(changed);
 }
 async open(mode,path,body){
  const generation=this.generation;
  try{
   const seat=await this.request(path,body);
   if(generation!==this.generation)return false;
   if(modeOf(seat)!==mode)throw Error('对战模式不匹配。');
   this.connect(seat);return true;
  }catch(error){if(generation===this.generation)await this.current().catch(()=>{});throw error;}
 }
 async restore(mode){
  if(!modes.includes(mode))throw Error('请选择要恢复的对战。');
  const generation=this.generation;
  if(mode==='ai')await this.suspending;
  if(generation!==this.generation)return false;
  // Resolve this seat directly. A simultaneous background refresh must not select a stale cached seat.
  const {room:seat}=await this.request('rooms/current?mode='+mode);
  if(generation!==this.generation)return false;
  if(this.store(mode,seat))this.onMembership?.([mode]);
  if(!seat)throw Error(mode==='ai'?'没有进行中的人机对战。':'没有可恢复的双人房间。');
  if(mode==='ai'&&seat.suspended){
   await this.request(`rooms/${seat.code}/ai-continue`,{},undefined,seat);
   if(generation!==this.generation)return false;
  }
  this.connect(mode==='ai'?{...seat,suspended:false}:seat);return true;
 }
 async request(path,body,signal,credentials=this.credentials){
  const generation=this.generation;
  const response=await fetch('/api/'+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(credentials?{Authorization:'Bearer '+credentials.token}:{})},...(body===undefined?{}:{body:JSON.stringify(body)}),signal,cache:'no-store'});
  let data;try{data=await response.json();}catch{throw Error('当前服务尚未支持房间，请关闭旧服务并重新运行启动文件。');}if(!response.ok){const error=new Error(data.error||'请求未完成。');error.status=response.status;if(response.status===401&&generation===this.generation)this.onUnauthorized?.(error.message);throw error;}return data;
 }
 create(){return this.open('multiplayer','rooms',{});}
 createAI(deckId,aiDeckId,aiEngine='qwen',aiSpeed='normal'){return this.open('ai','ai/rooms',{deckId,aiDeckId,aiEngine,aiSpeed});}
 async join(code){if(!/^\d{6}$/.test(code))throw Error('请输入6位房间号。');return this.open('multiplayer',`rooms/${code}/join`,{});}
 connect(seat){this.stop();this.credentials=seat;this.store(modeOf(seat),seat);this.poll(this.generation);}
 leave(onError){
  const seat=this.credentials;
  this.stop();
  if(seat?.mode!=='ai'||this.saved('ai')?.code!==seat.code)return;
  const owner=this.userId;
  this.suspending=this.request(`rooms/${seat.code}/ai-suspend`,{},undefined,seat).then(()=>{
   if(owner===this.userId&&this.saved('ai')?.code===seat.code&&this.store('ai',{...seat,suspended:true}))this.onMembership?.(['ai']);
  }).catch(()=>{if(owner===this.userId)onError?.('未能确认人机暂停，请联网后查看对局。');});
 }
 stop(){this.generation++;this.abort?.abort();this.connected=false;this.credentials=null;this.view=null;}
 async poll(generation){
  let after=-1;
  while(generation===this.generation&&this.credentials){
   const controller=this.abort=new AbortController();const timeout=setTimeout(()=>controller.abort(),28000);
   try{
    const view=await this.request(`rooms/${this.credentials.code}/state?after=${after}`,undefined,this.abort.signal);
    if(generation!==this.generation)return;
    const changed=!this.view||this.view.revision!==view.revision;this.view=view;this.connected=true;this.onStatus(true);
    if(changed&&(view.phase==='cancelled'||view.state?.phase==='finished'))this.forget(view.code);
    else if(changed&&this.saved(modeOf(this.credentials))?.code===view.code&&view.mode==='ai')this.store('ai',{...this.credentials,suspended:!!view.suspended});
    after=view.revision;if(changed)this.onView(view);
   }catch(e){if(generation!==this.generation)return;this.connected=false;this.onStatus(false,e.message);
    if(e.status===400||e.status===401){this.forget(this.credentials?.code);this.stop();this.onStatus(false,e.message);return;}
    await new Promise(resolve=>setTimeout(resolve,1500));
   }finally{clearTimeout(timeout);}
  }
 }
 async send(command,body){if(!this.connected)throw Error('连接中断，正在重连，请稍后操作。');return this.request(`rooms/${this.credentials.code}/${command}`,body);}
 action(action){return this.send('action',{action,revision:this.view.actionRevision??this.view.revision});}
 answer(id,answer){return this.send('choice',{id,answer});}
 setAISpeed(speed){return this.send('ai-speed',{speed});}
}
