import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Rooms} from './server/rooms.mjs';
import {Users,AuthError} from './server/users.mjs';
import {Collections} from './server/collections.mjs';
import {RuleError} from './dist/engine.js';
import {serveStatic} from './server/static.mjs';
import {resolveStoragePaths} from './server/storage-paths.mjs';
import {AIPlayers} from './server/ai.mjs';
import {Battles} from './server/battles.mjs';
import {archivePage,exportSelection,streamArchiveExport,deleteArchives} from './server/battle-admin.mjs';

const root=path.join(path.dirname(fileURLToPath(import.meta.url)),'dist');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.png':'image/png','.webp':'image/webp','.jpg':'image/jpeg','.svg':'image/svg+xml','.ico':'image/x-icon'};
function normalizePublicOrigin(value){
 if(value===undefined||value==='')return null;
 try{
  const url=new URL(value);
  if(!['http:','https:'].includes(url.protocol)||url.username||url.password||url.pathname!=='/'||url.search||url.hash)throw Error();
  return url.origin;
 }catch{throw Error('PUBLIC_ORIGIN 必须是完整的 HTTP/HTTPS 网站地址，例如 https://cards.example.com；不能包含路径、账号或查询参数。');}
}
export function createGameServer(rooms=new Rooms(),{publicOrigin=process.env.PUBLIC_ORIGIN,usersFile,databaseFile,users,aiClient,ppoClient,aiDefaultSpeed='fast'}={}){
 // A fixed external origin works behind TLS termination without trusting forwarded headers.
 const siteOrigin=normalizePublicOrigin(publicOrigin),secureCookie=siteOrigin?.startsWith('https:');
 if(!users){const paths=resolveStoragePaths({usersFile,databaseFile});users=new Users(paths.usersFile,{databaseFile:paths.databaseFile});}users.ready.catch(()=>{});const collections=new Collections(users);collections.ready.catch(()=>{});
 const battles=new Battles(users.storage);rooms.battles=battles;const ai=new AIPlayers(rooms,{defaultSpeed:aiDefaultSpeed,...(aiClient?{client:aiClient}:{}),...(ppoClient?{ppoClient}:{})});
 const attempts=new Map();
 function throttle(req,kind,name=''){const now=Date.now(),key=kind+':'+req.socket.remoteAddress+':'+String(name).trim().toLowerCase().slice(0,64);for(const [k,v]of attempts)if(v.until<=now)attempts.delete(k);let entry=attempts.get(key);if(!entry){if(attempts.size>=10000)throw new AuthError('请求过多，请稍后重试。',429);entry={count:0,until:now+(kind==='register'?3600000:900000)};attempts.set(key,entry);}if(++entry.count>(kind==='register'?60:kind.endsWith('-ip')?300:30))throw new AuthError('尝试次数过多，请稍后重试。',429);}
 const server=http.createServer(async(req,res)=>{
  res.setHeader('Cache-Control',req.url.startsWith('/api/')?'no-store':'no-cache');res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Referrer-Policy','no-referrer');
  const json=(value,status=200)=>{if(res.destroyed)return;res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(value));};
  try{
   const url=new URL(req.url,'http://localhost');
   const expectedOrigin=siteOrigin||`${req.socket.encrypted?'https':'http'}://${req.headers.host}`;
   if(url.pathname.startsWith('/api/')&&req.headers.origin&&req.headers.origin!==expectedOrigin)return json({error:'请求来源不匹配。'},403);
   const token=req.headers.cookie?.match(/(?:^|;\s*)pokemon_session=([a-f0-9]{64})(?:;|$)/)?.[1];
   const cookie=(value,maxAge)=>res.setHeader('Set-Cookie',`pokemon_session=${value}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${maxAge}${secureCookie||req.socket.encrypted?'; Secure':''}`);
   if(url.pathname.startsWith('/api/')){
    // Same-origin JSON commands; room actions also require the seat bearer.
    if(url.pathname==='/api/health'&&req.method==='GET')return json({service:'pokemon-duel-rooms',version:1});
    let body={};if(req.method==='POST'){
     if(!req.headers['content-type']?.startsWith('application/json'))return json({error:'需要 JSON 请求。'},415);
     const chunks=[];let length=0;for await(const chunk of req){length+=chunk.length;if(length>(['/api/recordings/practice','/api/recordings/practice/recover'].includes(url.pathname)?2097152:url.pathname==='/api/collection'?1048576:65536))return json({error:'请求过大。'},413);chunks.push(chunk);}body=JSON.parse(Buffer.concat(chunks).toString('utf8')||'{}');
    }
    if(!body||typeof body!=='object'||Array.isArray(body))return json({error:'请求内容无效。'},400);
    if(url.pathname==='/api/auth/me'&&req.method==='GET'){const user=await users.session(token),message=user?null:users.sessionMessage(token);return json({user,...(message?{message}:{})});}
    if(url.pathname==='/api/auth/register'&&req.method==='POST'){throttle(req,'register');await users.register(body);return json({message:'注册申请已提交，等待管理员审核。'},201);}
    if(url.pathname==='/api/auth/login'&&req.method==='POST'){throttle(req,'login',body.username);throttle(req,'login-ip');const session=await users.login(body);cookie(session.token,604800);return json({user:session.user});}
    if(url.pathname==='/api/auth/logout'&&req.method==='POST'){users.logout(token);cookie('',0);return json({ok:true});}
    if(url.pathname==='/api/auth/password'&&req.method==='POST'){throttle(req,'password',body.username);throttle(req,'password-ip');const current=await users.session(token);if(current&&current.username.toLowerCase()!==String(body.username).trim().toLowerCase())throw new AuthError('只能修改当前登录用户的密码。',403);await users.changePassword(body);cookie('',0);return json({message:'密码已修改，请使用新密码登录。'});}
    const user=await users.session(token);if(!user)throw new AuthError(users.sessionMessage(token)||'请先登录。',401);
    await battles.ready;
    // A stable account identity also enforces one unfinished room across browsers.
    const player='user:'+user.id;
    if(url.pathname==='/api/recordings/practice'&&req.method==='POST')return json(await battles.practice(user.id,body));
    if(url.pathname==='/api/recordings/practice/recover'&&req.method==='POST')return json(await battles.recoverPractice(user.id,body));
    if(url.pathname==='/api/admin/battles'&&req.method==='GET'){await users.admin(token);return json(archivePage(users.storage,url.searchParams));}
    if(url.pathname==='/api/admin/battles/delete'&&req.method==='POST'){await users.admin(token);return json(deleteArchives(users.storage,body));}
    if(url.pathname==='/api/admin/battles/export-check'&&req.method==='GET'){await users.admin(token);const {total,eligible,format}=exportSelection(users.storage,url.searchParams);return json({total,eligible,format});}
    if(url.pathname==='/api/admin/battles/export'&&req.method==='GET'){await users.admin(token);return await streamArchiveExport(res,users.storage,url.searchParams,()=>users.admin(token));}
    const battleMatch=url.pathname.match(/^\/api\/admin\/battles\/([a-f0-9-]+)$/i);if(battleMatch&&req.method==='GET'){await users.admin(token);return json(battles.get(battleMatch[1]));}
    if(url.pathname==='/api/admin/users'&&req.method==='GET')return json({users:await users.list(token)});
    const adminMatch=url.pathname.match(/^\/api\/admin\/users\/([a-f0-9-]+)\/(review|reset|disabled)$/);
    if(adminMatch&&req.method==='POST'){const [,id,command]=adminMatch;if(command==='review')return json({user:await users.review(token,id,body.status)});if(command==='disabled')return json({user:await users.setDisabled(token,id,body.disabled),message:body.disabled?'账号已禁用，现有登录已失效。':'账号已启用，该用户可以重新登录。'});await users.reset(token,id);return json({message:'密码已重置为111111，该用户需重新登录。'});}
    if(url.pathname==='/api/presets'&&req.method==='GET')return json({presets:await collections.presets()});
    if(url.pathname==='/api/presets'&&req.method==='POST')return json({presets:await collections.savePreset(token,body.deck,body.revision)});
    if(url.pathname==='/api/collection'&&req.method==='GET')return json({collection:await collections.personal(user.id)});
    if(url.pathname==='/api/collection'&&req.method==='POST')return json({collection:await collections.savePersonal(user.id,body.collection)});
    if(url.pathname==='/api/ai/status'&&req.method==='GET')return json(await ai.health({refresh:url.searchParams.get('refresh')==='1'}));
    if(url.pathname==='/api/ai/rooms'&&req.method==='POST'){
     throttle(req,'ai-create',user.id);const [humanDeck,botDeck]=await Promise.all([collections.battleDeck(user.id,body.deckId),collections.battleDeck(user.id,body.aiDeckId)]);
     return json(ai.create(player,humanDeck,botDeck,{engine:body.aiEngine??'qwen',...(body.aiSpeed!==undefined?{speed:body.aiSpeed}:{})}),201);
    }
    if(url.pathname==='/api/rooms/current'&&req.method==='GET'){
     const mode=url.searchParams.get('mode');
     if(mode!==null)return json({room:rooms.current(player,mode)});
     const multiplayer=rooms.current(player,'multiplayer'),aiRoom=rooms.current(player,'ai');
     return json({rooms:{multiplayer,ai:aiRoom},room:multiplayer??aiRoom});
    }
    if(url.pathname==='/api/rooms'&&req.method==='POST')return json(rooms.create(player),201);
    const match=url.pathname.match(/^\/api\/rooms\/(\d{6})\/(join|state|deck|initiative|action|choice|cancel|ai-resume|ai-speed|ai-suspend|ai-continue)$/);
    if(!match)return json({error:'接口不存在。'},404);
    const [,code,command]=match;
    if(command==='join'&&req.method==='POST')return json(rooms.join(code,player));
    const {r,seat}=rooms.auth(code,req.headers.authorization?.replace(/^Bearer /,''),player);
    if(command==='state'&&req.method==='GET'){
     rooms.flushRecordings(r);
     if(url.searchParams.has('after')&&Number(url.searchParams.get('after'))===r.revision){
      await new Promise(resolve=>{let timer;const done=()=>{clearTimeout(timer);unsubscribe();res.off('close',done);resolve();};const unsubscribe=rooms.subscribe(r,done);timer=setTimeout(done,20000);res.on('close',done);});
     }
     if(!await users.session(token))throw new AuthError(users.sessionMessage(token)||'登录已失效，请重新登录。',401);
     return json(rooms.view(r,seat));
    }
    if(req.method!=='POST')return json({error:'请求方式无效。'},405);
    if(command==='ai-suspend'||command==='ai-continue')ai.setSuspended(r,seat,command==='ai-suspend');
    else if(r.suspended&&command!=='cancel')return json({error:'人机对战已暂停，请先继续对局。'},409);
    else if(command==='deck')rooms.selectDeck(r,seat,await collections.battleDeck(user.id,body.deckId??body.deck?.id));
    else if(command==='initiative')rooms.initiative(r,seat,body.first);
    else if(command==='action')rooms.action(r,seat,body.action,body.revision);
    else if(command==='choice')rooms.answer(r,seat,body.id,body.answer);
    else if(command==='cancel')rooms.cancel(r,seat);
    else if(command==='ai-resume'){throttle(req,'ai-resume',user.id);ai.resume(r,seat);}
    else if(command==='ai-speed'){ai.setSpeed(r,seat,body.speed);}
    else return json({error:'请求方式无效。'},405);
    return json({ok:true});
   }
   if(!['GET','HEAD'].includes(req.method))return json({error:'请求方式无效。'},405);
   const name=decodeURIComponent(url.pathname)==='/'?'/index.html':decodeURIComponent(url.pathname),file=path.resolve(root,'.'+name);
   if(!file.startsWith(root+path.sep))return json({error:'不存在。'},404);
   await serveStatic(req,res,file,url,types[path.extname(file)]||'application/octet-stream');
  }catch(e){if(!res.headersSent)json({...(e.code==='RECORDING_SEQUENCE_GAP'?{code:e.code,expectedSeq:e.expectedSeq}:{}),error:e instanceof RuleError||e instanceof AuthError?e.message:e instanceof SyntaxError?'请求内容无效。':'请求未完成。'},e instanceof AuthError?e.status:e instanceof RuleError?400:e.code==='ENOENT'?404:500);else res.end();}
 });
 server.requestTimeout=30000;server.authReady=Promise.all([users.ready,collections.ready,battles.ready]);server.once('close',()=>{ai.close();for(const r of rooms.rooms.values())if(r.recordingId){rooms.flushRecordings(r);battles.interrupt(r.recordingId);r.journal=null;}users.close();});return server;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const port=Number(process.env.PORT||process.argv[2]||4173),server=createGameServer(undefined,{aiDefaultSpeed:process.env.AI_SPEED||'normal'});
 server.on('error',e=>{console.error(e.message);process.exitCode=1;});
 try{await server.authReady;server.listen(port,'127.0.0.1',()=>console.log(`ROOM_SERVER_READY ${server.address().port}`));}catch(e){console.error('数据存储初始化失败：'+e.message);process.exitCode=1;}
 for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>{server.closeAllConnections();server.close(()=>process.exit(0));});
}
