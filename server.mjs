import http from 'node:http';
import {readFile,stat} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Rooms} from './server/rooms.mjs';
import {RuleError} from './dist/engine.js';

const root=path.join(path.dirname(fileURLToPath(import.meta.url)),'dist');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.png':'image/png','.jpg':'image/jpeg','.svg':'image/svg+xml','.ico':'image/x-icon'};
function normalizePublicOrigin(value){
 if(value===undefined||value==='')return null;
 try{
  const url=new URL(value);
  if(!['http:','https:'].includes(url.protocol)||url.username||url.password||url.pathname!=='/'||url.search||url.hash)throw Error();
  return url.origin;
 }catch{throw Error('PUBLIC_ORIGIN 必须是完整的 HTTP/HTTPS 网站地址，例如 https://cards.example.com；不能包含路径、账号或查询参数。');}
}
export function createGameServer(rooms=new Rooms(),{publicOrigin=process.env.PUBLIC_ORIGIN}={}){
 // A fixed external origin works behind TLS termination without trusting forwarded headers.
 const siteOrigin=normalizePublicOrigin(publicOrigin),secureCookie=siteOrigin?.startsWith('https:');
 const server=http.createServer(async(req,res)=>{
  res.setHeader('Cache-Control','no-cache');res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Referrer-Policy','no-referrer');
  const json=(value,status=200)=>{if(res.destroyed)return;res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(value));};
  try{
   const url=new URL(req.url,'http://localhost');
   const expectedOrigin=siteOrigin||`${req.socket.encrypted?'https':'http'}://${req.headers.host}`;
   if(url.pathname.startsWith('/api/')&&req.headers.origin&&req.headers.origin!==expectedOrigin)return json({error:'请求来源不匹配。'},403);
   const previous=req.headers.cookie?.match(/(?:^|;\s*)pokemon_player=([a-f0-9]{48})(?:;|$)/)?.[1],player=rooms.identify(previous);
   if(previous!==player)res.setHeader('Set-Cookie',`pokemon_player=${player}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000${secureCookie||req.socket.encrypted?'; Secure':''}`);
   if(url.pathname.startsWith('/api/')){
    // Same-origin JSON commands; room actions also require the seat bearer.
    if(url.pathname==='/api/health'&&req.method==='GET')return json({service:'pokemon-duel-rooms',version:1});
    let body={};if(req.method==='POST'){
     if(!req.headers['content-type']?.startsWith('application/json'))return json({error:'需要 JSON 请求。'},415);
     const chunks=[];let length=0;for await(const chunk of req){length+=chunk.length;if(length>65536)return json({error:'请求过大。'},413);chunks.push(chunk);}body=JSON.parse(Buffer.concat(chunks).toString('utf8')||'{}');
    }
    if(url.pathname==='/api/rooms/current'&&req.method==='GET')return json({room:rooms.current(player)});
    if(url.pathname==='/api/rooms'&&req.method==='POST')return json(rooms.create(player),201);
    const match=url.pathname.match(/^\/api\/rooms\/(\d{6})\/(join|state|deck|initiative|action|choice|cancel)$/);
    if(!match)return json({error:'接口不存在。'},404);
    const [,code,command]=match;
    if(command==='join'&&req.method==='POST')return json(rooms.join(code,player));
    const {r,seat}=rooms.auth(code,req.headers.authorization?.replace(/^Bearer /,''),player);
    if(command==='state'&&req.method==='GET'){
     if(url.searchParams.has('after')&&Number(url.searchParams.get('after'))===r.revision){
      await new Promise(resolve=>{let timer;const done=()=>{clearTimeout(timer);unsubscribe();res.off('close',done);resolve();};const unsubscribe=rooms.subscribe(r,done);timer=setTimeout(done,20000);res.on('close',done);});
     }
     return json(rooms.view(r,seat));
    }
    if(req.method!=='POST')return json({error:'请求方式无效。'},405);
    if(command==='deck')rooms.selectDeck(r,seat,body.deck);
    else if(command==='initiative')rooms.initiative(r,seat,body.first);
    else if(command==='action')rooms.action(r,seat,body.action,body.revision);
    else if(command==='choice')rooms.answer(r,seat,body.id,body.answer);
    else if(command==='cancel')rooms.cancel(r,seat);
    else return json({error:'请求方式无效。'},405);
    return json({ok:true});
   }
   if(!['GET','HEAD'].includes(req.method))return json({error:'请求方式无效。'},405);
   const name=decodeURIComponent(url.pathname)==='/'?'/index.html':decodeURIComponent(url.pathname),file=path.resolve(root,'.'+name);
   if(!file.startsWith(root+path.sep))return json({error:'不存在。'},404);
   const info=await stat(file);if(!info.isFile())return json({error:'不存在。'},404);
   res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream'});res.end(req.method==='HEAD'?undefined:await readFile(file));
  }catch(e){if(!res.headersSent)json({error:e instanceof RuleError?e.message:e instanceof SyntaxError?'请求内容无效。':'请求未完成。'},e instanceof RuleError?400:e.code==='ENOENT'?404:500);else res.end();}
 });
 server.requestTimeout=30000;return server;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const port=Number(process.env.PORT||process.argv[2]||4173),server=createGameServer();
 server.on('error',e=>{console.error(e.message);process.exitCode=1;});
 server.listen(port,'127.0.0.1',()=>console.log(`ROOM_SERVER_READY ${server.address().port}`));
 for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>{server.closeAllConnections();server.close(()=>process.exit(0));});
}
