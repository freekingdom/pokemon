// Room bearers use Authorization; an HttpOnly cookie binds the browser across tabs.
// Commands and state use the same origin; hosting later can keep the browser protocol unchanged.
export class RoomClient{
 constructor({onView,onStatus,onMembership,onUnauthorized}){this.onUnauthorized=onUnauthorized;this.onView=onView;this.onStatus=onStatus;this.onMembership=onMembership;this.credentials=null;this.view=null;this.connected=false;this.generation=0;this.occupied=!!this.saved()?.active;
  window.addEventListener('storage',e=>{if(e.key==='pokemon-room-seat'){this.occupied=!!this.saved()?.active;this.onMembership?.();}});
 }
 saved(){try{return JSON.parse(localStorage.getItem('pokemon-room-seat')||sessionStorage.getItem('pokemon-room-seat'));}catch{return null;}}
 remember(seat,active=true){this.occupied=active;try{localStorage.setItem('pokemon-room-seat',JSON.stringify({...seat,active}));sessionStorage.removeItem('pokemon-room-seat');}catch{}this.onMembership?.();}
 forget(code){if(code&&this.saved()?.code!==code)return;this.occupied=false;try{localStorage.removeItem('pokemon-room-seat');sessionStorage.removeItem('pokemon-room-seat');}catch{}this.onMembership?.();}
 async current(){const generation=this.generation,previous=this.saved(),{room}=await this.request('rooms/current');if(generation===this.generation){if(room)this.remember(room);else if(previous?.active)this.forget(previous.code);else this.occupied=false;}return room;}
 async requireAvailable(){const room=await this.current();if(room)throw Error(`你已在房间 ${room.code} 中，请先结束对战或由房主取消房间。`);}
 async request(path,body,signal){
  const generation=this.generation;
  const response=await fetch('/api/'+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(this.credentials?{Authorization:'Bearer '+this.credentials.token}:{})},...(body===undefined?{}:{body:JSON.stringify(body)}),signal,cache:'no-store'});
  let data;try{data=await response.json();}catch{throw Error('当前服务尚未支持房间，请关闭旧服务并重新运行启动文件。');}if(!response.ok){const error=new Error(data.error||'请求未完成。');error.status=response.status;if(response.status===401&&generation===this.generation)this.onUnauthorized?.(error.message);throw error;}return data;
 }
 async create(){await this.requireAvailable();const seat=await this.request('rooms',{});this.connect(seat);}
 async createAI(deckId,aiDeckId,aiEngine='qwen',aiSpeed='normal'){await this.requireAvailable();const seat=await this.request('ai/rooms',{deckId,aiDeckId,aiEngine,aiSpeed});this.connect(seat);}
 async join(code){if(!/^\d{6}$/.test(code))throw Error('请输入6位房间号。');await this.requireAvailable();const seat=await this.request(`rooms/${code}/join`,{});this.connect(seat);}
 connect(seat){this.stop();this.credentials=seat;this.remember(seat,seat.active!==false);this.poll(this.generation);}
 stop(){this.generation++;this.abort?.abort();this.connected=false;this.credentials=null;this.view=null;}
 async poll(generation){
  let after=-1;
  while(generation===this.generation&&this.credentials){
   this.abort=new AbortController();const timeout=setTimeout(()=>this.abort?.abort(),28000);
   try{
    const view=await this.request(`rooms/${this.credentials.code}/state?after=${after}`,undefined,this.abort.signal);
    if(generation!==this.generation)return;
    const changed=!this.view||this.view.revision!==view.revision;this.view=view;this.connected=true;this.onStatus(true);
    if(changed&&view.phase!=='cancelled'){const saved=this.saved();if(!saved?.active||saved.code===view.code)this.remember(this.credentials,view.state?.phase!=='finished');}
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
