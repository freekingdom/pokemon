// Long polling keeps private credentials in Authorization headers and requires no dependencies.
// Commands and state use the same origin; hosting later can keep the browser protocol unchanged.
export class RoomClient{
 constructor({onView,onStatus}){this.onView=onView;this.onStatus=onStatus;this.credentials=null;this.view=null;this.connected=false;this.generation=0;}
 saved(){try{return JSON.parse(sessionStorage.getItem('pokemon-room-seat'));}catch{return null;}}
 async request(path,body,signal){
  const response=await fetch('/api/'+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{'Content-Type':'application/json'}),...(this.credentials?{Authorization:'Bearer '+this.credentials.token}:{})},...(body===undefined?{}:{body:JSON.stringify(body)}),signal,cache:'no-store'});
  let data;try{data=await response.json();}catch{throw Error('当前服务尚未支持房间，请关闭旧服务并重新运行启动文件。');}if(!response.ok){const error=new Error(data.error||'请求未完成。');error.status=response.status;throw error;}return data;
 }
 async create(){this.stop();const seat=await this.request('rooms',{});this.connect(seat);}
 async join(code){if(!/^\d{6}$/.test(code))throw Error('请输入6位房间号。');this.stop();const seat=await this.request(`rooms/${code}/join`,{});this.connect(seat);}
 connect(seat){this.stop();this.credentials=seat;sessionStorage.setItem('pokemon-room-seat',JSON.stringify(seat));this.poll(this.generation);}
 stop(){this.generation++;this.abort?.abort();this.connected=false;this.credentials=null;this.view=null;}
 async poll(generation){
  let after=-1;
  while(generation===this.generation&&this.credentials){
   this.abort=new AbortController();const timeout=setTimeout(()=>this.abort?.abort(),28000);
   try{
    const view=await this.request(`rooms/${this.credentials.code}/state?after=${after}`,undefined,this.abort.signal);
    if(generation!==this.generation)return;
    const changed=!this.view||this.view.revision!==view.revision;this.view=view;this.connected=true;this.onStatus(true);
    after=view.revision;if(changed)this.onView(view);
   }catch(e){if(generation!==this.generation)return;this.connected=false;this.onStatus(false,e.message);
    if(e.status===400||e.status===401){sessionStorage.removeItem('pokemon-room-seat');this.stop();this.onStatus(false,e.message);return;}
    await new Promise(resolve=>setTimeout(resolve,1500));
   }finally{clearTimeout(timeout);}
  }
 }
 async send(command,body){if(!this.connected)throw Error('连接中断，正在重连，请稍后操作。');return this.request(`rooms/${this.credentials.code}/${command}`,body);}
 action(action){return this.send('action',{action,revision:this.view.revision});}
 answer(id,answer){return this.send('choice',{id,answer});}
}
