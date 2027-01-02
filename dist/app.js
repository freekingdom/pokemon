import {isStage6Deck,PPO_NEW_CARDS_MESSAGE} from './ppo-card-pool.js';
import {CARDS,DECKS,TYPES,KIND} from './data.js';
import {manualAbility,usableStadium,Game,RuleError,ActionCancelled,CHOICE_BACK,def,top,inPlay,energyPaymentValid} from './engine.js';
import {loadCollection,legacyDecksForImport,selectedDecks,validateDeck,deckStats} from './decks.js';
import {createCollectionUI} from './collection.js';
import {choiceGroups,choicePosition} from './choices.js';
import {RoomClient} from './room-client.js';
import {RoomTurnTracker,RoomInitiativeTracker} from './room-turn.js';
import {createAuthUI} from './auth.js';
import {PracticeRecording} from './practice-recording.js';
import {createBattleAdmin} from './battle-admin.js';
const $=s=>document.querySelector(s),app=$('#app'),root=$('#modal-root');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const storage={getItem:k=>localStorage.getItem(k),setItem:(k,v)=>localStorage.setItem(k,v)};
let currentUser=null;
const isMobileViewport=()=>typeof window!=='undefined'&&Boolean(window.matchMedia?.('(max-width: 680px)')?.matches);
const defaultScreen=()=>isMobileViewport()?'hub':'home';
let collection={version:1,decks:[],selected:[null,null]},sharedPresets={decks:[],revision:0},collectionSaving=false,screen=defaultScreen();

let restoringHistory=false;
function syncHistory(view){
 if(restoringHistory||!view||typeof history==='undefined'||!history.pushState)return;
 const cur=history.state?.view;
 if(cur===view)return;
 try{
  if(!cur)history.replaceState({view},'');
  else history.pushState({view},'');
 }catch{}
}


function setMode(mode){screen=mode;}
async function accountRequest(route,body,signal){const response=await fetch('/api/'+route,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json'},cache:'no-store',signal,...(body===undefined?{}:{body:JSON.stringify(body)})});let data;try{data=await response.json();}catch{throw Error('无法读取账号卡组，请更新并重启服务。');}if(!response.ok){const e=new Error(data.error||'卡组操作未完成。');e.status=response.status;e.code=data.code;e.expectedSeq=data.expectedSeq;throw e;}return data;}
async function refreshCollection(){const id=currentUser?.id,data=await accountRequest('collection');if(!id||id!==currentUser?.id)throw Error('登录账号已变化，请重新打开我的卡组。');collection=data.collection;return collection;}
async function refreshPresets(){const id=currentUser?.id,data=await accountRequest('presets');if(!id||id!==currentUser?.id)throw Error('登录账号已变化。');sharedPresets=data.presets;return sharedPresets;}
async function updateCollection(next){if(!currentUser||collectionSaving)return false;const id=currentUser.id;collectionSaving=true;try{const data=await accountRequest('collection',{collection:next});if(id!==currentUser?.id)return false;collection=data.collection;return true;}catch(e){if(e.status===401)await authUI.signedOut(e.message);else toast(e.message);return false;}finally{collectionSaving=false;}}
async function updatePreset(deck){if(currentUser?.role!=='admin')return false;const id=currentUser.id;try{const data=await accountRequest('presets',{deck,revision:sharedPresets.revision});if(id!==currentUser?.id)return false;sharedPresets=data.presets;return true;}catch(e){if(e.status===401)await authUI.signedOut(e.message);else toast(e.message);return false;}}
function legacyDecks(){return legacyDecksForImport(loadCollection(storage),collection);}

let KEY='pokemon-duel-v1';let game=new Game(),selected=null,handVisible=true,viewOwner=null,toastTimer,actionRunning=false,pendingChoice=null;
let practiceRecording=null;
function recordingFor(g,id){const ownerId=currentUser?.id;return new PracticeRecording(g,{...(id?{id}:{}),storage,key:KEY+':recording',request:(route,body,signal)=>{if(!ownerId||currentUser?.id!==ownerId)throw Error('登录已变化，请重新打开自己的练习存档。');return accountRequest(route,body,signal);},onWarning:toast,onRecovered:()=>{if(practiceRecording?.game===game)persist();}});}
// Invalid local data must not block sign-in. Leave the original save untouched.
function readPractice(key){
 let state;
 try{state=JSON.parse(localStorage.getItem(key));}catch{return null;}
 if(state?.version!==1||!['setup','play','finished'].includes(state.phase)||![0,1].includes(state.current))return null;
 if(!Array.isArray(state.logs)||!Array.isArray(state.players)||state.players.length!==2)return null;
 if(state.phase==='setup'&&(!Array.isArray(state.setupDone)||state.setupDone.length!==2))return null;
 if(state.phase==='finished'&&![0,1,'tie'].includes(state.winner))return null;
 const card=c=>typeof c?.key==='string'&&Object.hasOwn(CARDS,c.key);
 if(state.stadium&&!card(state.stadium.card))return null;
 const cards=list=>Array.isArray(list)&&list.every(card);
 const mon=m=>cards(m?.stack)&&m.stack.length>0&&CARDS[m.stack.at(-1).key].kind==='pokemon'&&cards(m.energies)&&(!m.tool||card(m.tool));
 if(!state.players.every(p=>p&&p.flags&&cards(p.deck)&&cards(p.hand)&&cards(p.prizes)&&cards(p.discard)
   &&Array.isArray(p.bench)&&p.bench.every(mon)&&(!p.active||mon(p.active))))return null;
 return state;
}
function savedPractice(){
 if(!saved)return null;
 const {recordingId,...state}=structuredClone(saved);
 return {g:new Game(state),recordingId};
}
let online=null,roomView=null,roomChoiceId=null,roomErrorId=null,roomSending=false,roomWasConnected=false;
const roomTurnTracker=new RoomTurnTracker();
const roomInitiativeTracker=new RoomInitiativeTracker();
function clearTurnNotice(){const notice=$('#room-turn-notice');if(notice){notice.close();notice.remove();}}
function clearInitiativeNotice(){const notice=$('#room-initiative-notice');if(notice){notice.close();notice.remove();}}
function updateInitiativeNotice(view){
 const status=roomInitiativeTracker.update(view);
 if(!status.active){clearInitiativeNotice();return;}
 if(!status.notify)return;
 clearTurnNotice();clearInitiativeNotice();
 const isAI=view.mode==='ai';
 const winnerLabel=isAI?(status.coinWinner===view.seat?'你':'AI'):`${status.coinWinner?'B':'A'} 方`;
 const winnerPickedFirst=status.first===status.coinWinner;
 const isFirst=status.isFirst;
 const coinText=isAI?(status.coinWinner===view.seat?'你':'AI'):(status.coinWinner?'B':'A');
 const ruleText=isFirst?'你是先攻：你的第 1 回合不能使用支援者，也不能攻击。':'你是后攻：你的第 1 回合可以使用支援者，也可以直接攻击。';
 const notice=document.createElement('dialog');notice.id='room-initiative-notice';notice.className=`room-turn-notice room-initiative-notice ${isFirst?'is-first':'is-second'}`;notice.setAttribute('aria-labelledby','room-initiative-title');notice.setAttribute('aria-describedby','room-initiative-description');
 notice.innerHTML=`<div class="eyebrow">COIN TOSS · 先后攻判定</div><div class="coin coin-flip" aria-hidden="true">${esc(coinText)}</div><div class="initiative-result-pill ${isFirst?'order-first':'order-second'}">${isFirst?'本局你是 先攻':'本局你是 后攻'}</div><h2 id="room-initiative-title">${isFirst?'本局先攻':'本局后攻'}</h2><p id="room-initiative-description" class="initiative-summary">投币结果：<strong>${esc(winnerLabel)}</strong> 赢得投币，并选择了<strong>${winnerPickedFirst?'先攻':'后攻'}</strong>。</p><div class="initiative-rule-box">${esc(ruleText)}</div><button class="primary" autofocus>知道了，开始摆放起手宝可梦</button>`;
 notice.querySelector('button').onclick=clearInitiativeNotice;notice.addEventListener('cancel',e=>{e.preventDefault();clearInitiativeNotice();});document.body.append(notice);notice.showModal();
}
function updateTurnNotice(view){
 const status=roomTurnTracker.update(view);
 if(!status.active){clearTurnNotice();return;}
 if(!status.notify)return;
 clearInitiativeNotice();clearTurnNotice();
 const hasOrder=view.state?.first===0||view.state?.first===1;
 const isFirstTurn=status.turn===1&&hasOrder;
 const isFirstSeat=view.state?.first===view.seat;
 const turnSuffix=isFirstTurn?` · ${isFirstSeat?'先攻':'后攻'}`:'';
 const turnDesc=isFirstTurn?(isFirstSeat?'回合开始已自动抽牌。先攻第 1 回合不能使用支援者或攻击，请先展开场面。':'回合开始已自动抽牌。后攻第 1 回合可以使用支援者与攻击。'):'回合开始已自动抽牌，现在可以操作你的宝可梦与手牌。';
 const notice=document.createElement('dialog');notice.id='room-turn-notice';notice.className='room-turn-notice';notice.setAttribute('aria-labelledby','room-turn-title');notice.setAttribute('aria-describedby','room-turn-description');
 notice.innerHTML=`<div class="eyebrow">YOUR TURN · ${view.seat?'B':'A'} 方</div><h2 id="room-turn-title">轮到你了</h2><div class="room-turn-count">第 ${status.turn} 回合${turnSuffix}</div><p id="room-turn-description">${turnDesc}</p><button class="primary" autofocus>开始我的回合</button>`;
 notice.querySelector('button').onclick=clearTurnNotice;notice.addEventListener('cancel',e=>{e.preventDefault();clearTurnNotice();});document.body.append(notice);notice.showModal();
}
const roomClient=new RoomClient({onView:receiveRoom,onStatus:roomConnection,onMembership:roomMembershipChanged,onUnauthorized:message=>authUI.signedOut(message||'登录已失效，请重新登录。')});
const roomActionKey=a=>`${a.type}:${a.id??''}:${a.index??''}`;
function roomMembershipChanged(modes){
 if(screen!=='hub'&&!modes.includes(screen))return;
 if(currentUser&&!online&&!game.s&&['hub','multiplayer','ai'].includes(screen)&&app.querySelector('.mobile-hub,.multiplayer-page,.ai-page'))landing();
}
function refreshRooms(){return roomClient.suspending.then(()=>roomClient.current()).catch(error=>{if(error.status!==401)toast('暂时无法同步对战状态，请联网后重试。');});}
function roomEntry(){const active=roomClient.saved('multiplayer');return `<section class="rooms-entry"><div class="eyebrow">TWO BROWSERS · PRIVATE HANDS</div><h2>${active?'你已有一个未结束的房间':'创建或加入房间'}</h2><p>${active?`房间 ${esc(active.code)} 尚未结束。请返回原房间，结束对战或由房主取消房间后再开始新房间。`:'只需启动一次服务。两个浏览器打开当前地址，各自选择卡组，手牌仅自己可见。'}</p><div class="room-actions"><button class="primary" data-cmd="createRoom" ${active?'disabled':''}>创建房间</button><input id="join-room-code" aria-label="6位房间号" placeholder="6位房间号" inputmode="numeric" maxlength="6" ${active?'disabled':''}><button data-cmd="joinRoom" ${active?'disabled':''}>加入房间</button>${active?'<button class="quiet" data-cmd="restoreRoom" data-mode="multiplayer">返回我的房间</button>':''}</div></section>`;}

function roomConnection(connected,error=''){
 const changed=roomWasConnected!==connected;roomWasConnected=connected;if(changed&&online&&game.s)render();
 const bar=$('#room-connection');if(bar){bar.classList.toggle('offline',!connected);bar.querySelector('[data-connection]').textContent=connected?'已连接 · 服务端同步中':'连接中断 · 正在重连';}
 if(!connected&&error&&!roomClient.credentials){roomHome();toast(error);}
}
function roomBanner(){
 if(!online)return;$('#room-connection')?.remove();
 const v=roomView,s=game.s,paused=online.mode==='ai'&&v?.ai?.state==='paused'&&v.ai.reason==='setup_loop';
 if(s&&roomClient.connected&&!paused)return;
 const bar=document.createElement('div');bar.id='room-connection';bar.className='room-status'+(roomClient.connected?'':' offline');
 if(paused)bar.className+=' ai-paused';
 const status=v?.busy?`等待${v.waitingFor===online.seat?'你':'对方'}完成选择`:s?.phase==='finished'?'本局已结束':s?.phase==='setup'?(s.setupDone[online.seat]?'你已准备完成，等待对方':'双方可同时摆放起手宝可梦'):s?(s.current===online.seat?'轮到你操作':'等待对方操作'):v?.phase==='initiative'?(v.coin===online.seat?'请你选择先后攻':'等待对方选择先后攻'):'等待双方选卡组';
 const aiTag=online.mode==='ai'&&v?.ai?.engineLabel?` · ${v.ai.engineLabel}`:'';
 const activeSpeed=v?.ai?.speed||aiSpeed;
 const speedControls=online.mode==='ai'&&online.seat===0&&s?.phase!=='finished'
  ?`<span class="ai-speed-bar" role="group" aria-label="AI 出牌速度"><small>速度</small>${AI_SPEED_OPTIONS.map(opt=>`<button type="button" class="quiet small ${activeSpeed===opt.id?'active':''}" data-cmd="setRoomAISpeed" data-speed="${opt.id}" aria-pressed="${activeSpeed===opt.id}" ${roomClient.connected?'':'disabled'}>${esc(opt.label)}</button>`).join('')}</span>`
  :'';
 const orderText=s&&(s.first===0||s.first===1)?` · ${s.first===online.seat?'先攻':'后攻'}`:'';
 bar.innerHTML=`<span>${online.mode==='ai'?'人机对战':`房间 <b>${esc(online.code)}</b>`}${esc(aiTag)} · 我是 ${online.seat?'B':'A'} 方${orderText} <small data-connection>${roomClient.connected?'已连接 · 服务端同步中':'连接中断 · 正在重连'}</small></span><span class="room-status-mid">${esc(status)}${online.mode==='ai'&&!paused?`<small class="ai-progress" role="status">${esc(v?.ai?.message||'AI 正在准备对局')}</small>`:''}</span><span class="room-status-tools">${speedControls}${online.seat===0&&s&&s.phase!=='finished'?`<button class="quiet small danger" data-cmd="cancelRoom">${online.mode==='ai'?'结束人机对战':'取消房间'}</button>`:''}</span>${paused?`<section class="ai-loop-notice" role="alert"><div><strong>AI 已暂停思考</strong><p>${esc(v.ai.message)}</p></div>${online.seat===0&&v.ai.canResume?`<button class="primary small" data-cmd="resumeAI" ${roomClient.connected?'':'disabled'}>让 AI 重新思考</button>`:''}</section>`:''}`;
 app.querySelector('header')?.after(bar);
}

function roomLobby(){
 if(online?.mode==='ai'){aiLobby();return;}
 setMode('multiplayer');
 const v=roomView,seat=online.seat,valid=collection.decks.filter(d=>validateDeck(d).valid);
 app.innerHTML=header()+`<main class="room-lobby"><div class="eyebrow">LOCAL ROOM · 双浏览器对战</div><h1>把房间号告诉另一位训练家</h1><div class="room-code">${esc(online.code)}</div><p class="room-hint">另一浏览器打开 <b>${esc(location.origin)}</b>，输入上面的6位房间号。你是 ${seat?'B':'A'} 方，双方只能选择各自账号「我的卡组」中的卡组。</p><div class="room-seats">${[0,1].map(i=>`<section class="room-seat ${i===seat?'mine':''}"><div class="eyebrow">PLAYER ${i?'B':'A'} ${i===seat?'· 你的座位':''}</div><h2>${v?.players[i].joined?'训练家已加入':'等待训练家加入'}</h2><p>${v?.players[i].ready?'已就绪 · '+esc(v.players[i].name):'尚未确认卡组'}</p>${i===seat&&(!v||v.phase==='lobby')?`<label>选择我的卡组<select id="room-deck">${valid.map(d=>`<option value="${esc(d.id)}" ${d.id===(v?.players[seat].deckId||collection.selected[seat])?'selected':''}>${esc(d.name)}</option>`).join('')}</select></label><button class="primary" data-cmd="roomDeck" ${valid.length?'':'disabled'}>${v?.players[i].ready?'更新我的卡组':'确认卡组并就绪'}</button>`:''}</section>`).join('')}</div>${v?.phase==='initiative'?`<section class="rooms-entry initiative-card"><div class="coin coin-flip" aria-hidden="true">${v.coin?'B':'A'}</div><h2>投币结果：${v.coin===seat?'你赢得投币！':`${v.coin?'B':'A'} 方赢得投币`}</h2>${v.coin===seat?'<div class="initiative-sub">请选择本局先攻或后攻，决定后双方摆放起手宝可梦。</div><div class="initiative-choice-grid"><button class="primary initiative-choice-btn" data-cmd="roomFirst" data-first="self"><strong>选择先攻</strong><small>先手展开 · 第 1 回合不能用支援者或攻击</small></button><button class="initiative-choice-btn" data-cmd="roomFirst" data-first="opponent"><strong>选择后攻</strong><small>后手发力 · 第 1 回合可用支援者与攻击</small></button></div>':'<div class="initiative-sub">等待对方选择先后攻，决定后将立即提示你的先后攻顺序。</div>'}</section>`:'<p class="room-hint">双方确认卡组后自动投币。仅可使用各自账号「我的卡组」中的卡组。预组卡需先加入个人卡组，之后独立编辑与对战。</p>'}<div class="room-actions"><button class="quiet" data-cmd="roomHome">回到双人对战</button>${seat===0?'<button class="danger" data-cmd="cancelRoom">取消房间</button>':''}</div><p class="room-hint">可在大厅的双人对战入口返回原座位。房间暂存在服务进程中，停止服务后会清空。</p></main>`;
 roomBanner();
}
function leaveRoom(){
 clearInitiativeNotice();roomInitiativeTracker.reset();clearTurnNotice();roomTurnTracker.reset();roomClient.leave(toast);
 online=null;roomView=null;roomChoiceId=null;roomErrorId=null;pendingChoice=null;
 root.innerHTML='';game=new Game();selected=null;actionRunning=false;document.body.dataset.private='false';
}
function roomHome(mode=online?.mode==='ai'?'ai':'multiplayer'){
 leaveRoom();setMode(mode);landing();refreshRooms();
}
function battleHome(){
 if(online){roomHome(isMobileViewport()?'hub':online.mode==='ai'?'ai':'multiplayer');return;}
 root.innerHTML='';game=new Game();selected=null;setMode(defaultScreen());landing();refreshRooms();
}
function receiveRoom(view){
 if(!currentUser)return;
 if(view.phase!=='cancelled'&&view.mode==='ai'&&view.suspended){roomClient.stop();roomHome(isMobileViewport()?'hub':'ai');return;}
 if(view.phase==='cancelled'){roomClient.forget(view.code);roomHome();toast('对局已取消，可以重新开始。');return;}
 const previousChoice=roomChoiceId;const finishedNow=view.state?.phase==='finished'&&game.s?.phase!=='finished';if(finishedNow){pendingChoice=null;root.innerHTML='';}
 setMode(view.mode==='ai'?'ai':'multiplayer');online={...roomClient.credentials,...(view.mode==='ai'?{mode:'ai'}:{})};roomView=view;viewOwner=online.seat;document.body.dataset.private='false';
 if(previousChoice&&previousChoice!==view.choice?.id){pendingChoice=null;root.innerHTML='';roomChoiceId=null;}
 if(view.error&&view.error.id!==roomErrorId){roomErrorId=view.error.id;toast(view.error.message);}
 if(!view.state){updateInitiativeNotice(view);updateTurnNotice(view);game=new Game();roomLobby();return;}
 game=new Game(view.state);render();
 if(view.choice&&view.choice.id!==roomChoiceId){
  roomChoiceId=view.choice.id;const id=roomChoiceId,generation=roomClient.generation;
  choose(view.choice).then(answer=>generation===roomClient.generation&&roomClient.answer(id,answer===CHOICE_BACK?'back':answer)).catch(e=>{if(generation!==roomClient.generation)return;toast(e.message);roomChoiceId=null;const seat=roomClient.credentials;if(seat)roomClient.connect(seat);});
 }
 updateInitiativeNotice(view);updateTurnNotice(view);
}
let saved=null;
const palette={R:'fire',G:'grass',W:'water',D:'dark',P:'psychic',C:'colorless',N:'dragon'};
const symbols={item:'◈',tool:'✦',supporter:'♟',stadium:'⌂',energy:'✺'};
function energy(cost){if(!cost)return '<span class="zero-energy">无需能量</span>';return [...cost].map(t=>`<span class="energy-dot ${t}" title="${TYPES[t]}能量">${TYPES[t]?.slice(0,1)||t}</span>`).join('');}
function attachedEnergyMeta(m,e){
 const c=def(e);
 if(e.key==='neoUpper'){
  const x=game.energyProfile(m,e),active=x.type==='*'&&x.count>1;
  return {
   cls:`energy-dot energy-pill energy-ace ${active?'energy-ace-active':'energy-ace-pending'}`,
   text:active?`★全×${x.count}`:'★无',
   title:active?`${c.name}（ACE SPEC）· 2阶进化生效：提供${x.count}个所有属性能量`:`${c.name}（ACE SPEC）· 当前提供1个无色能量，进化至2阶后变为2个所有属性能量`,
   chipCls:`energy-chip ace ${active?'active':'pending'}`,
   note:active?`全属性×${x.count} · 已生效`:'1 无色 · 进化至2阶变为全×2',
  };
 }
 if(['luminous','reversal','prismEnergy','legacyEnergy'].includes(e.key)){
  const x=game.energyProfile(m,e),rainbow=x.type==='*',multi=x.count>1;
  return {
   cls:`energy-dot${multi?' energy-pill':''}${rainbow?' energy-rainbow':' C'}`,
   text:`${rainbow?'全':'无'}${multi?'×'+x.count:''}`,
   title:`${c.name} · 提供${x.count}个${rainbow?'所有属性':'无色'}能量`,
   chipCls:`energy-chip${rainbow?' rainbow':''}`,
   note:rainbow?`全属性×${x.count}${e.key==='legacyEnergy'?' · 昏厥少拿1奖赏':''}`:e.key==='luminous'?'1 无色（含其他特殊能量）':e.key==='reversal'?'1 无色（未触发逆转）':'1 无色（非基础宝可梦）',
  };
 }
 if(e.key==='mist'){
  return {cls:'energy-dot energy-mist',text:'雾',title:`${c.name} · 提供1个无色能量，防止对手招式效果（伤害除外）`,chipCls:'energy-chip mist',note:'1 无色 · 防招式效果'};
 }
 const t=c.energy||'C';
 return {cls:`energy-dot ${t}`,text:TYPES[t]?.slice(0,1)||t,title:`${c.name} · 提供1个${TYPES[t]||'无色'}能量`,chipCls:'energy-chip',note:''};
}
function attachedEnergyHTML(m,e){const meta=attachedEnergyMeta(m,e);return `<span class="${meta.cls}" title="${esc(meta.title)}">${esc(meta.text)}</span>`;}
function attachedEnergyChipsHTML(m){
 if(!m.energies.length)return '<span>未附能；招式旁的能量图标表示使用费用。</span>';
 return `<div class="attached-energy-list">${m.energies.map(e=>{const meta=attachedEnergyMeta(m,e);return `<span class="${meta.chipCls}"><span class="${meta.cls}" aria-hidden="true">${esc(meta.text)}</span><span><b>${esc(def(e).name)}</b>${meta.note?`<small>${esc(meta.note)}</small>`:''}</span></span>`;}).join('')}</div>`;
}
function neoUpperState(m){
 const card=m?.energies?.find(e=>e.key==='neoUpper');
 if(!card)return null;
 return game.energyProfile(m,card).count>1?'active':'pending';
}
function cardHTML(card,{mon=null,hidden=false,click='',extra='',labelSuffix='',lazy=false}={}){
 if(hidden)return `<button class="card back" ${click} aria-label="背面卡牌"><span class="ball"></span><span class="card-foot">POKÉMON</span></button>`;
 const c=def(card),maxHp=mon?game.maxHP(mon):c.hp;const type=palette[c.type]||'';const title=(c.kind==='pokemon'?`${c.name}，HP ${c.hp}，${c.set}`:`${c.name}，${KIND[c.kind]}`)+(labelSuffix?' · '+labelSuffix:'');
 const neo=mon?neoUpperState(mon):null,neoCls=neo?`has-neo-upper-${neo}`:'';
 if(c.image)return `<button class="card scan ${neoCls} ${extra}" ${click} title="${esc(title)}" aria-label="${esc(title)}"><img class="scan-image" src="${esc(c.imageWebp||c.image)}" loading="${lazy?'lazy':'eager'}" decoding="async" width="${c.imageWidth||300}" height="${c.imageHeight||419}" alt="${esc(c.name)} · 简中 ${esc(c.set)} ${esc(c.cardIndex)}" draggable="false">${mon?.damage?`<span class="damage-badge">伤害 ${mon.damage}</span>`:''}${mon?.status||mon?.burned||mon?.poisoned?`<span class="chip">${[mon.status?({confused:'混乱',asleep:'睡眠',paralyzed:'麻痹'}[mon.status]||mon.status):'',mon.burned?'灼伤':'',mon.poisoned?'中毒':''].filter(Boolean).join(' · ')}</span>`:''}${mon?`<span class="attachments">${mon.energies.map(e=>attachedEnergyHTML(mon,e)).join('')}${mon.tool?'<span class="tool-badge" title="'+esc(def(mon.tool).name)+'">'+esc(def(mon.tool).name)+'</span>':''}</span><span class="hpbar"><i style="width:${Math.max(0,100*(maxHp-mon.damage)/maxHp)}%"></i></span>`:''}</button>`;
 const art=c.textOnly?`<span class="rule-symbol">${esc(c.kind==='pokemon'?TYPES[c.type]:KIND[c.kind])}<small>${esc(c.cardIndex)}</small></span>`:c.kind==='pokemon'?`<img src="./assets/${c.num}.png" alt="${esc(c.name)}" draggable="false">`:`<span class="trainer-symbol">${c.kind==='energy'?(TYPES[c.energy]?.slice(0,1)||'✺'):symbols[c.kind]}</span>`;
 return `<button class="card ${c.textOnly?'rules-face ':''}${c.kind==='pokemon'?type:c.kind==='energy'?'energy '+type:'trainer'} ${neoCls} ${extra}" ${click} title="${esc(title)}" aria-label="${esc(title)}"><span class="card-head"><span class="card-name">${esc(c.name)}</span>${c.hp?`<span class="card-hp">${mon?Math.max(0,maxHp-mon.damage):maxHp}<small>HP</small></span>`:''}</span><span class="card-art">${art}</span><span class="card-kind">${c.kind==='pokemon'?(c.stage?c.stage+'阶进化':'基础宝可梦'):KIND[c.kind]} ${c.ex?'· ex':''}${c.ace?' · ACE SPEC':''}</span>${mon?.damage?`<span class="damage-badge">−${mon.damage}</span>`:''}${mon?.status||mon?.burned||mon?.poisoned?`<span class="chip">${[mon.status?({confused:'混乱',asleep:'睡眠',paralyzed:'麻痹'}[mon.status]||mon.status):'',mon.burned?'灼伤':'',mon.poisoned?'中毒':''].filter(Boolean).join(' · ')}</span>`:''}${mon?`<span class="attachments">${mon.energies.map(e=>attachedEnergyHTML(mon,e)).join('')}${mon.tool?'<span class="energy-dot" title="'+esc(def(mon.tool).name)+'">✦</span>':''}</span><span class="hpbar"><i style="width:${Math.max(0,100*(maxHp-mon.damage)/maxHp)}%"></i></span>`:`<span class="card-foot">${c.kind==='pokemon'?c.ability?'特性 · '+c.ability.name:c.attacks[0]?.name:c.kind==='energy'?TYPES[c.energy]+'能量':c.ace?'ACE SPEC':'TRAINER'}</span>`}</button>`;
}
function accountTools(){if(!currentUser)return '';const adminBtns=currentUser.role==='admin'?'<button class="quiet small" data-auth="admin">用户管理</button><button class="quiet small" data-auth="battles">对战记录</button>':'';const authBtns=`${adminBtns}<button class="quiet small" data-auth="password">修改密码</button><button class="quiet small" data-auth="logout">退出登录</button>`;return `<div class="account-tools"><span class="account-name desktop-account-item" title="${esc(currentUser.username)}">${esc(currentUser.username)}</span>${!game.s?`<span class="desktop-account-tools">${authBtns}</span><details class="mobile-account-menu"><summary aria-label="账号菜单"><span>${esc(currentUser.username)}</span><span class="caret" aria-hidden="true">▾</span></summary><div class="mobile-account-dropdown">${authBtns}</div></details>`:`<span class="account-name mobile-only-name" title="${esc(currentUser.username)}">${esc(currentUser.username)}</span>`}</div>`;}
const navIcons={hub:'<path d="M3 10 12 3l9 7v11h-6v-7H9v7H3z"/>',ai:'<rect x="4" y="7" width="16" height="13" rx="3"/><path d="M12 3v4M8 12h.01M16 12h.01M8 16h8"/>',home:'<path d="m9 6 9 6-9 6Z"/><circle cx="12" cy="12" r="10"/>',multiplayer:'<circle cx="9" cy="8" r="3"/><path d="M3 21v-2a6 6 0 0 1 12 0v2M16 5a3 3 0 0 1 0 6m2 4a5 5 0 0 1 3 4v2"/>',catalog:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',myDecks:'<rect x="7" y="7" width="14" height="14" rx="2"/><path d="M17 3H5a2 2 0 0 0-2 2v12m8-6h6m-6 4h6"/>',rules:'<path d="M12 5C9 3 5 3 2 4v16c3-1 7-1 10 1 3-2 7-2 10-1V4c-3-1-7-1-10 1Zm0 0v16"/>'};
function siteSidebar(active){return `<aside class="site-sidebar" aria-label="功能导航"><div class="sidebar-label">对战空间</div><nav class="collection-nav" aria-label="主导航">${[['home','练习'],['multiplayer','双人对战'],['ai','人机对战'],['catalog','卡牌商场'],['myDecks','我的卡组'],['rules','规则说明']].map(([cmd,label])=>`<button class="sidebar-link ${active===cmd?'active':''}" data-cmd="${cmd}" ${active===cmd?'aria-current="page"':''}><svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${navIcons[cmd]}</svg><span>${label}</span></button>`).join('')}</nav><div class="sidebar-footer"><span class="sidebar-dot"></span>简中卡牌 · 手动对战</div></aside>`;}
function header(){const active=online?.mode==='ai'?'ai':online?'multiplayer':screen;const pageNames={home:'单人练习',multiplayer:'双人对战',ai:'人机对战',catalog:'卡牌商场',myDecks:'我的卡组',battleRecords:'对战记录',admin:'用户管理',password:'账号设置'};const subTitle=online?(online.mode==='ai'?'人机房间':'联机房间'):(pageNames[active]||'');let mobileBattleHud='',desktopSpeedBar='',desktopCancelBtn='';if(game.s){const s=game.s,me=online?online.seat:pendingChoice?.closed?pendingChoice.owner:s.current,p=game.p(me),setup=s.phase==='setup',isMyTurn=!setup&&(!online||s.current===me),aiBusy=online?.mode==='ai'&&(roomView?.ai?.state==='thinking'||(roomView?.busy&&roomView?.waitingFor!==me));const turnLabel=s.phase==='finished'?'对局结束':setup?(online&&s.setupDone[me]?`等待对方${s.first===me?' · 先攻':s.first===1-me?' · 后攻':''}`:`起手准备${s.first===me?' · 你是先攻':s.first===1-me?' · 你是后攻':''}`):aiBusy?'AI 思考中…':isMyTurn?`第 ${p.turns} 回合${p.turns===1&&(s.first===me||s.first===1-me)?` · ${s.first===me?'先攻':'后攻'}`:' · 你的回合'}`:'对方回合';const turnTone=s.phase==='finished'?'done':aiBusy?'ai':isMyTurn?'mine':'opp';const activeSpeed=roomView?.ai?.speed||aiSpeed;if(online?.mode==='ai'&&online.seat===0&&s.phase!=='finished'){desktopSpeedBar=`<span class="ai-speed-bar" role="group" aria-label="AI 出牌速度"><small>速度</small>${AI_SPEED_OPTIONS.map(opt=>`<button type="button" class="quiet small ${activeSpeed===opt.id?'active':''}" data-cmd="setRoomAISpeed" data-speed="${opt.id}" aria-pressed="${activeSpeed===opt.id}" ${roomClient.connected?'':'disabled'}>${esc(opt.label)}</button>`).join('')}</span>`;}if(online&&online.seat===0&&s.phase!=='finished'){desktopCancelBtn=`<button class="quiet small danger" data-cmd="cancelRoom">${online.mode==='ai'?'结束人机对战':'取消房间'}</button>`;}const aiSpeedMenu=online?.mode==='ai'&&online.seat===0&&s.phase!=='finished'?`<div class="mobile-menu-sep"></div><div class="mobile-menu-label">AI 出牌速度</div><div class="mobile-menu-speeds">${AI_SPEED_OPTIONS.map(opt=>`<button type="button" class="small ${activeSpeed===opt.id?'active':''}" data-cmd="setRoomAISpeed" data-speed="${opt.id}">${esc(opt.label)}</button>`).join('')}</div>`:'';mobileBattleHud=`<div class="mobile-battle-hud"><details class="mobile-battle-menu"><summary aria-label="对局菜单">☰</summary><div class="mobile-battle-dropdown"><button data-cmd="battleHome">回到大厅</button><button data-cmd="deck" data-player="${me}">查看我的卡表</button><button data-cmd="hide">${handVisible?'隐藏手牌':'显示手牌'}</button><button data-cmd="rules">规则说明</button>${online?'':'<button data-cmd="exportSave">导出存档</button>'}${aiSpeedMenu}</div></details><div class="mobile-turn-pill tone-${turnTone}"><span class="turn-pulse" aria-hidden="true"></span><span>${esc(turnLabel)}</span></div><div class="mobile-hud-right"><button class="mobile-hud-btn" data-cmd="logs" aria-label="对战记录">记录</button>${s.phase!=='finished'?`<button class="mobile-hud-btn mobile-concede-btn" data-cmd="concede" aria-label="认输" ${online&&roomView?.busy?'disabled':''}>认输</button>`:''}</div></div>`;}return `<header class="site-header${game.s?' battle-header':''}"><div class="brand"${!game.s?' data-cmd="hub"':''}><span class="ball"></span><div><strong>宝可梦对战</strong><small>POKÉMON CARD BATTLE</small></div></div><div class="header-actions">${game.s?`${desktopSpeedBar}<button class="quiet small" data-cmd="rules">规则说明</button><nav class="battle-actions" aria-label="对战操作"><button class="quiet small" data-cmd="battleHome">回到首页</button>${online?'':'<button class="quiet small" data-cmd="exportSave">导出存档</button>'}${desktopCancelBtn}${game.s.phase!=='finished'?`<button class="quiet small danger" data-cmd="concede" ${online&&roomView?.busy?'disabled':''}>认输</button>`:''}</nav>`:''}${accountTools()}</div>${mobileBattleHud}</header>${!game.s?`${siteSidebar(active)}<div class="mobile-subbar"><button class="quiet small mobile-back-btn" data-cmd="hub">← 返回大厅</button>${subTitle?`<span class="mobile-subbar-title">${subTitle}</span>`:''}</div>`:''}`;}

function multiplayerLanding(){
 screen='multiplayer';syncHistory('multiplayer');
 app.innerHTML=header()+`<main class="landing multiplayer-page"><section class="intro"><div><div class="eyebrow">MULTIPLAYER · PRIVATE HANDS</div><h1>双人对战</h1><p>两位训练家，各自在自己的浏览器操作。<br>通过房间号相遇，分别选择卡组，开始对战。</p></div><span class="mode-label">双人对战 · 独立手牌</span></section>${roomEntry()}<p class="room-hint">双方打开同一个服务地址，一方创建房间，另一方输入房间号加入。每位训练家只能查看自己的手牌，所有出牌按规则检查。</p></main>`;
}

const AI_ENGINE_KEY='pokemon-duel-ai-engine';
const AI_SPEED_KEY='pokemon-duel-ai-speed';
const AI_SPEED_OPTIONS=[
 {id:'slow',label:'慢速',desc:'主动作间隔 1.6 秒，方便逐张看清'},
 {id:'normal',label:'适中',desc:'主动作间隔 0.9 秒，节奏清晰'},
 {id:'fast',label:'极速',desc:'无停顿，立即执行完每一步'},
];
let aiSpeed='normal';
try{const savedSpeed=localStorage.getItem(AI_SPEED_KEY);if(['slow','normal','fast'].includes(savedSpeed))aiSpeed=savedSpeed;}catch{}
function setAISpeedPref(speed){if(!['slow','normal','fast'].includes(speed))return;aiSpeed=speed;try{localStorage.setItem(AI_SPEED_KEY,speed);}catch{}}
let logShowMeta=false,logNewestFirst=true;
const isAiMetaLog=entry=>/^\[AI决策/.test(String(entry?.text||''));
const filterLogs=(logs,showMeta)=>showMeta?logs:logs.filter(l=>!isAiMetaLog(l));
const PPO_DECK_IDS=['preset-festival','preset-gholdengo'];
const deckSignature=list=>list&&typeof list==='object'?Object.entries(list).filter(([,n])=>Number.isInteger(n)&&n>0).sort(([a],[b])=>a.localeCompare(b)).map(([k,n])=>`${k}:${n}`).join('|'):'';
const PPO_SIGNATURES=new Set(PPO_DECK_IDS.map(id=>DECKS.find(d=>d.id===id)).filter(Boolean).map(d=>deckSignature(d.list)));
const isPpoDeck=deck=>Boolean(deck&&PPO_SIGNATURES.has(deckSignature(deck.list)));
const AI_ENGINE_OPTIONS=[
 {id:'ppo-search',label:'PPO + 暗表搜索',tag:'跨回合前瞻 · 零规则',desc:'不完全信息暗表采样与跨回合搜索，不写单卡规则，每步思考约 1–3 秒。'},
 {id:'ppo',label:'PPO 模型',tag:'限定祭典乐舞／赛富豪',desc:'使用本地训练的强化学习模型与分步选择策略。'},
 {id:'qwen',label:'千问模型',tag:'支持全部卡组',desc:'连接本地千问大模型，支持所有标准个人卡组。'},
 {id:'fallback',label:'规则策略',tag:'内置即时规则',desc:'不依赖外部模型，使用内置战术规则即时应战。'},
];
const isPpoChoice=engine=>engine==='ppo'||engine==='ppo-search';
let aiEngine='ppo-search';
try{const savedEngine=sessionStorage.getItem(AI_ENGINE_KEY);if(['ppo','ppo-search','qwen','fallback'].includes(savedEngine))aiEngine=savedEngine;}catch{}
function setAIEngine(engine){if(!['ppo','ppo-search','qwen','fallback'].includes(engine))return;aiEngine=engine;try{sessionStorage.setItem(AI_ENGINE_KEY,engine);}catch{}}
let aiHealth=null,aiHealthPending=false,aiRenderedPpoAllowAll=false,aiRenderedPpoExpanded=false;
function aiEngineStatus(engine=aiEngine){
 const fallbackInfo={available:true,label:'规则策略',message:'内置规则策略随时可用，无需加载外部模型。'};
 if(engine==='fallback')return aiHealth?.engines?.fallback||fallbackInfo;
 const info=aiHealth?.engines?.[engine]||(engine==='qwen'?aiHealth:null);
 if(info)return info;
 const label=engine==='ppo'?'PPO 模型':engine==='ppo-search'?'PPO + 暗表搜索':'千问模型';
 return {available:false,label,message:isPpoChoice(engine)?`正在检测本地 ${label}…`:'正在检测本地千问模型…'};
}
function ppoAllowsAllDecks(){
 const info=aiEngineStatus('ppo');
 return Boolean(info?.allowAllDecks);
}
function ppoSupportsExpandedCards(){
 const info=aiEngineStatus('ppo');
 return Boolean(info?.supportsExpandedCards);
}
function syncAIStatusUI(){
 const info=aiEngineStatus(aiEngine);
 if(screen==='ai'&&(ppoAllowsAllDecks()!==aiRenderedPpoAllowAll||ppoSupportsExpandedCards()!==aiRenderedPpoExpanded)){aiLanding(true);return;}
 const title=$('#ai-model-title'),status=$('#ai-model-status');
 if(title)title.textContent=aiEngine==='ppo'?'PPO 强化学习陪练':aiEngine==='ppo-search'?'PPO 暗表搜索陪练':aiEngine==='fallback'?'内置规则陪练':'千问陪练';
 if(status){status.textContent=info.message||'';status.classList.toggle('connected',Boolean(info.available));}
}
async function checkAIStatus(refresh=false){
 if(aiHealthPending)return;aiHealthPending=true;const owner=currentUser?.id;
 try{const data=await accountRequest(refresh?'ai/status?refresh=1':'ai/status');if(currentUser?.id!==owner)return;aiHealth=data;syncAIStatusUI();}
 catch(e){if(e.status===401)await authUI.signedOut(e.message);else{const status=$('#ai-model-status');if(status)status.textContent='模型状态暂时无法读取；仍可使用规则策略开始对战。';}}
 finally{aiHealthPending=false;}
}
function aiLanding(skipStatusCheck=false){
 screen='ai';syncHistory('ai');if(isMobileViewport()&&aiEngine==='qwen')aiEngine='ppo-search';const valid=collection.decks.filter(d=>validateDeck(d).valid),active=roomClient.saved('ai');
 const allowAll=ppoAllowsAllDecks(),allowExpanded=ppoSupportsExpandedCards();aiRenderedPpoAllowAll=allowAll;aiRenderedPpoExpanded=allowExpanded;
 const ppoOnly=isPpoChoice(aiEngine)&&!allowAll,eligible=ppoOnly?valid.filter(isPpoDeck):valid;
 const pickDefault=(preferred,otherIndex)=>{
  if(eligible.some(d=>d.id===preferred))return preferred;
  return eligible[otherIndex]?.id||eligible[0]?.id||'';
 };
 const humanSelected=pickDefault(collection.selected[0],0);
 const botSelected=pickDefault(collection.selected[1],eligible.length>1?1:0);
 const picker=(id,selected)=>`<select id="${id}">${valid.map(d=>{const ok=!ppoOnly||isPpoDeck(d);return `<option value="${esc(d.id)}" ${d.id===selected?'selected':''} ${ok?'':'disabled'}>${esc(d.name)}${isPpoChoice(aiEngine)&&!allowExpanded&&!isStage6Deck(d)?'（含新增卡牌）':''}${ok?'':'（PPO 暂不支持）'}</option>`;}).join('')}</select>`;
 const info=aiEngineStatus(aiEngine),canStart=eligible.length>0&&(!ppoOnly||Boolean(humanSelected&&botSelected));
 const engineCardTitle=aiEngine==='ppo'?'PPO 强化学习陪练':aiEngine==='ppo-search'?'PPO 暗表搜索陪练':aiEngine==='fallback'?'内置规则陪练':'千问陪练';
 const engineOptions=AI_ENGINE_OPTIONS.map(opt=>{
  if(opt.id==='ppo'&&allowAll)return {...opt,tag:allowExpanded?'支持全部卡牌与卡组':'支持全部卡组',desc:allowExpanded?'使用本地全卡池强化学习模型，支持全部卡牌与合法 60 张卡组。':'使用本地多卡组强化学习模型，支持全部合法 60 张卡组。'};
  if(opt.id==='ppo-search'){
   const s9Info=aiEngineStatus('ppo-search');
   return {...opt,tag:s9Info?.stage9ValueNetLoaded?'跨回合暗表搜索 · ValueNet':'跨回合前瞻 · 零规则'};
  }
  return opt;
 });
 app.innerHTML=header()+`<main class="landing ai-page"><section class="intro"><div><div class="eyebrow">AI BATTLE · YOUR NEXT CHALLENGE</div><h1>与 AI 来一场对战</h1><p>选好策略引擎与双方卡组，按照自己的节奏练习。<br>AI 会独立完成出牌、检索和分步目标选择。</p></div><span class="mode-label">人机对战 · 独立手牌</span></section><section class="ai-engine-picker" aria-label="AI 策略选择"><div class="eyebrow">AI ENGINE · 策略选择</div><div class="ai-engine-grid">${engineOptions.map(opt=>`<button type="button" class="ai-engine-option ${aiEngine===opt.id?'active':''}" data-cmd="selectAIEngine" data-engine="${opt.id}" aria-pressed="${aiEngine===opt.id}"><strong>${esc(opt.label)}</strong><span class="ai-engine-tag">${esc(opt.tag)}</span><small>${esc(opt.desc)}</small></button>`).join('')}</div></section><section class="ai-speed-picker" aria-label="AI 出牌速度"><div class="eyebrow">AI PACE · 出牌节奏</div><div class="ai-speed-grid">${AI_SPEED_OPTIONS.map(opt=>`<button type="button" class="ai-speed-option ${aiSpeed===opt.id?'active':''}" data-cmd="selectAISpeed" data-speed="${opt.id}" aria-pressed="${aiSpeed===opt.id}"><strong>${esc(opt.label)}</strong><small>${esc(opt.desc)}</small></button>`).join('')}</div></section><section class="ai-model-card"><div class="ai-emblem" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">${navIcons.ai}</svg></div><div><h2 id="ai-model-title">${esc(engineCardTitle)}</h2><p id="ai-model-status" role="status" class="${info.available?'connected':''}">${esc(info.message||'')}</p></div><button class="quiet small" data-cmd="aiStatus">重新检测</button></section>${ppoOnly?'<p class="ai-deck-limit-note">当前 PPO 模型仅支持「祭典乐舞」与「赛富豪」两套标准卡组（卡表须与预设一致）；如需其他卡组，请切换到「千问模型」或「规则策略」。</p>':''}<div class="room-seats ai-deck-seats"><section class="room-seat mine"><div class="eyebrow">YOU · 你的一方</div><h2>我的卡组</h2><p>亲自操作自己的手牌与场面。</p><label for="ai-human-deck">选择使用的卡组</label>${picker('ai-human-deck',humanSelected)}</section><section class="room-seat"><div class="eyebrow">AI · 你的对手</div><h2>给 AI 选择卡组</h2><p>尝试不同对手，也可以用同一副卡组切磋。</p><label for="ai-bot-deck">选择 AI 使用的卡组</label>${picker('ai-bot-deck',botSelected)}</section></div>${valid.length?(ppoOnly&&!eligible.length?'<p class="deck-home-error">你的「我的卡组」中还没有标准卡表的「祭典乐舞」或「赛富豪」。请先从「卡牌商场 → 预组卡」添加，或切换到千问／规则策略。</p>':''):'<p class="deck-home-error">暂无可对战的个人卡组。请先到「我的卡组」补齐60张，或从预组卡添加。</p>'}<section class="start-box"><div><h3>${active?'你还有一局未结束的人机对战':'准备好，就开始吧'}</h3><p>${active?'请先返回原对局，结束或取消后再开始。':aiEngine==='ppo-search'?'双方卡组均来自你的「我的卡组」。AI 仅基于公开可见信息与合法查奖进行暗表前瞻推演，不写单卡规则；关键步思考约 1–3 秒。':aiEngine==='ppo'?(allowAll?'双方卡组均来自你的「我的卡组」，支持全部预组与合法自定义 60 张卡组。若模型异常或超时，会自动回退至规则策略并记录原因。':'双方均使用「祭典乐舞」或「赛富豪」卡组。若模型异常或超时，会自动回退至规则策略并记录原因。'):aiEngine==='fallback'?'双方卡组均来自你的「我的卡组」，由内置规则策略直接应战。':'双方卡组均来自你的「我的卡组」。模型暂不可用时，AI 会使用规则策略继续。'}</p></div><div>${active?'<button class="primary" data-cmd="restoreRoom" data-mode="ai">继续人机对战</button>':`<button class="primary" data-cmd="startAI" ${canStart?'':'disabled'}>开始人机对战</button>`}</div></section><p class="room-hint">AI 只能看到规则允许的信息。返回大厅会暂停人机对战，重启服务会清空对局。</p></main>`;
 if(!skipStatusCheck)checkAIStatus();
}
function aiLobby(){
 setMode('ai');const v=roomView;
 const isMyCoin=v?.phase==='initiative'&&v.coin===online.seat;
 app.innerHTML=header()+`<main class="room-lobby ai-page"><div class="eyebrow">AI BATTLE · 人机对战${v?.ai?.engineLabel?' · '+esc(v.ai.engineLabel):''}</div><h1>对手已就位</h1><p class="room-hint">${esc(v?.players[0]?.name||'你的卡组')} 对战 ${esc(v?.players[1]?.name||'AI')}。投币后决定先后攻，随后双方同时摆放起手宝可梦。</p><section class="rooms-entry initiative-card">${v?.phase==='initiative'?`<div class="coin coin-flip" aria-hidden="true">${v.coin?'AI':'你'}</div>`:''}<h2>${v?.phase==='initiative'?(isMyCoin?'投币结果：你赢得投币！':'投币结果：AI 赢得投币'):'正在投币决定先后攻…'}</h2>${isMyCoin?'<div class="initiative-sub">请选择本局先攻或后攻，选择后立即进入起手摆场。</div><div class="initiative-choice-grid"><button class="primary initiative-choice-btn" data-cmd="roomFirst" data-first="self"><strong>选择先攻</strong><small>先手展开 · 第 1 回合不能用支援者或攻击</small></button><button class="initiative-choice-btn" data-cmd="roomFirst" data-first="opponent"><strong>选择后攻</strong><small>后手发力 · 第 1 回合可用支援者与攻击</small></button></div>':'<div class="initiative-sub">正在等待 AI 决定先后攻，完成后会弹出明确提示。</div>'}</section><div class="room-actions"><button class="quiet" data-cmd="roomHome">回到人机对战</button><button class="danger" data-cmd="cancelRoom">取消对局</button></div></main>`;
 roomBanner();
}
function hubLanding(){
 screen='hub';syncHistory('hub');
 const multi=roomClient.saved('multiplayer'),ai=roomClient.saved('ai');
 const engine={ppo:'PPO','ppo-search':'PPO·搜索',qwen:'千问',fallback:'规则策略'}[ai?.aiEngine]||'AI';
 const progress=saved?.phase==='setup'?'准备阶段':'第 '+saved?.turn+' 回合';
 const tile=(mode,title,description,resume,cmd='restoreRoom')=>`<div class="hub-mode${resume?' active':''}">
  <button class="hub-card ${mode==='ai'?'featured':''}" data-cmd="${mode}">
   <span class="hub-icon"><svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${navIcons[mode]}</svg></span>
   <span class="hub-copy"><strong>${title}</strong><small>${esc(description)}</small></span><span class="hub-arrow" aria-hidden="true">›</span>
  </button>
  ${resume?`<button class="hub-continue" data-mode="${mode}" data-cmd="${cmd}">${resume}<span aria-hidden="true"> →</span></button>`:''}
 </div>`;
 const finished=saved?.phase==='finished';
 const deckCount=collection.decks.length;
 const adminRow=currentUser?.role==='admin'?`<div class="hub-admin-row"><button class="hub-mini-card" data-auth="battles"><strong>对战记录</strong><small>查看归档与导出</small></button><button class="hub-mini-card" data-auth="admin"><strong>用户管理</strong><small>审核与账号管理</small></button></div>`:'';
 app.innerHTML=header()+`<main class="mobile-hub"><section class="hub-hero"><div class="eyebrow">POKÉMON CARD BATTLE</div><h1>选择对战与功能</h1><p>三种模式各保留一局进度，随时切换。</p></section>
 <section class="hub-primary-list" aria-label="主要对战模式">
 ${tile('home','单人练习',saved?(finished?'本局已结束，可查看结果和记录':progress+' · 本机保存'):'共用设备，轮流操作',saved&&(finished?'查看上次对局':'继续上次单人练习'),'resume')}
 ${tile('ai','人机对战',ai?engine+' · '+(ai.suspended?'已暂停':'对局中'):'选择模型或规则策略',ai&&'继续人机对战')}
 ${tile('multiplayer','双人对战',multi?'房间 '+multi.code+' · '+(multi.seat?'B 方':'A 方'):'创建房间或输入房间号',multi&&'返回双人房间')}
 </section><section class="hub-tools" aria-label="常用工具"><button class="hub-tile" data-cmd="myDecks"><svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${navIcons.myDecks}</svg><strong>我的卡组</strong><small>${deckCount} 套卡组</small></button><button class="hub-tile" data-cmd="catalog"><svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${navIcons.catalog}</svg><strong>卡牌商场</strong><small>浏览与构筑</small></button><button class="hub-tile" data-cmd="rules"><svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${navIcons.rules}</svg><strong>规则说明</strong><small>基础与结算</small></button></section>${adminRow}</main>`;
}
function landing(){
 delete document.body.dataset.inspectOpen;
 delete document.body.dataset.inBattle;
 if(online){roomLobby();return;}
 if(screen==='hub'&&isMobileViewport()){hubLanding();return;}
 if(screen==='multiplayer'){multiplayerLanding();return;}
 if(screen==='ai'){aiLanding();return;}
 screen='home';syncHistory('home');const finished=saved?.phase==='finished',decks=selectedDecks(collection),valid=decks.length===2&&decks.every(d=>validateDeck(d).valid);
 app.innerHTML=header()+`<main class="landing"><section class="intro"><div><div class="eyebrow">PRACTICE · THE TABLE IS YOURS</div><h1>练习，从这里开始</h1><p>从当前账号「我的卡组」选择双方卡组，轮流操作。<br>每一个决定，都由你们亲手完成。</p></div><span class="mode-label">练习 · 同一设备</span></section><section class="versus">${decks.map((d,i)=>{const stats=deckStats(d.list),hero=(d.list.leafeon?'leafeon':d.list.ragingBolt?'ragingBolt':d.list.nZoroark?'nZoroark':d.list.gardevoir?'gardevoir':d.list.dusknoir?'dusknoir':d.list.joltik?'joltik':d.list.gholdengo?'gholdengo':d.list.froslass?'froslass':d.list.dragapult?'dragapult':d.list.charizard?'charizard':d.list.dipplin?'dipplin':null)||Object.keys(d.list).find(k=>CARDS[k].ex)||Object.keys(d.list).find(k=>CARDS[k].kind==='pokemon')||'rabsca';return `<article class="deck-hero ${i?'grass':''}"><div class="deck-copy"><span class="eyebrow">PLAYER ${i?'B':'A'} · 手动操作</span><h2>${esc(d.name)}</h2><p>${esc(d.subtitle||'自定义卡组')}</p><div class="deck-count"><span>宝可梦 ${stats.pokemon}</span><span>训练家 ${stats.trainer}</span><span>能量 ${stats.energy}</span></div></div>${CARDS[hero].image?`<img class="hero-img cn-hero" src="${esc(CARDS[hero].imageWebp||CARDS[hero].image)}" decoding="async" width="${CARDS[hero].imageWidth||300}" height="${CARDS[hero].imageHeight||419}" alt="${esc(CARDS[hero].name)}">`:`<span class="hero-img cn-hero rule-cover">${esc(CARDS[hero].name)}</span>`}<button data-cmd="deck" data-player="${i}">查看 ${stats.total} 张卡表</button><label class="battle-deck-select">${i?'B':'A'}方卡组<select data-select-deck="${i}" aria-label="${i?'B':'A'}方使用卡组">${collection.decks.map(x=>`<option value="${esc(x.id)}" ${x.id===d.id?'selected':''} ${validateDeck(x).valid?'':'disabled'}>${esc(x.name)}${validateDeck(x).valid?'':'（草稿）'}</option>`).join('')}</select></label></article>`;}).join('')}</section>${valid?'':`<div class="deck-home-error">${decks.length?'所选卡组尚未通过检查，请到「我的卡组」补齐，或选择其他可对战的卡组。':'你还没有卡组。请到「我的卡组」新建，或从卡牌商场的「预组卡」中添加。'}</div>`}<section class="start-box"><div><h3>${saved?'上次的对战还在这里':!decks.length?'先添加一副卡组':'卡组就绪，等待训练家入场'}</h3><p>${finished?'本局已结束，可查看结果和记录。':saved?'自动保存于当前浏览器，可以继续未完成的对局。':'随机洗牌、随机抽牌。每次行动都会先检查使用条件。'}</p></div><div>${saved?`<button class="quiet" data-cmd="resume">${finished?'查看上次对局':'继续练习'}</button> `:''}<button class="primary" data-cmd="start" ${valid?'':'disabled'}>${saved?'开始新练习':'开始练习'}</button></div></section><div class="collection-home-link"><div><h3>让卡组有更多可能</h3><p>${Object.keys(CARDS).length}种简中卡牌，按分类挑选。保留起始卡组，也可以新建与编辑。</p></div><button data-cmd="catalog">浏览卡牌商场 →</button></div><div class="landing-footer"><span class="feature"><span>⟳</span> 随机洗牌与投币</span><span class="feature"><span>✓</span> 出牌规则检查</span><span class="feature"><span>◈</span> 双方手动决策</span><span class="feature"><span>▣</span> 本地自动保存</span></div><p class="disclaimer">非官方同人对战工具。不按国际赛制轮换替换卡牌。卡牌插画 © Pokémon / Nintendo / Creatures / GAME FREAK。无需联网对手，轮流交接本设备。</p></main>`;
}
function cardAction(card,owner,zone,mon=null){const isSel=selected?.id===card.id&&selected?.zone===zone&&selected?.owner===owner;return cardHTML(card,{mon,extra:isSel?'is-selected':'',click:`data-cmd="inspect" data-id="${card.id}" data-owner="${owner}" data-zone="${zone}"`});}
function boardMon(m,owner,hidden=false){const isSel=!hidden&&selected?.id===m.id&&selected?.zone==='field'&&selected?.owner===owner;return cardHTML(m.stack.at(-1),{mon:m,hidden,extra:isSel?'is-selected':'',click:hidden?'':`data-cmd="inspect" data-id="${m.id}" data-owner="${owner}" data-zone="field"`});}
function orderTag(seat){const first=game.s?.first;if(first!==0&&first!==1)return '';const isFirst=first===seat;return `<span class="order-badge ${isFirst?'order-first':'order-second'}">${isFirst?'先攻':'后攻'}</span>`;}
function playerBar(i,isOpp=false){const p=game.p(i);const pips=Array.from({length:6},(_,k)=>`<i class="${k<p.prizes.length?'on':''}"></i>`).join('');return `<div class="playerbar ${isOpp?'playerbar-opp':'playerbar-me'}"><div class="playerbar-name"><strong style="color:${i?'var(--mint)':'var(--orange)'}">${i?'B':'A'} · ${esc(p.name)}</strong>${orderTag(i)}</div><div class="stats"><button data-cmd="prizes" data-player="${i}" class="prize-num"><span class="prize-pips" aria-hidden="true">${pips}</span><span class="stat-label">奖赏 </span>${p.prizes.length}</button><button data-cmd="deckCount" data-player="${i}" class="stat-deck"><span class="stat-label">牌库 </span><span class="stat-short">库</span>${p.deck.length}</button><button data-cmd="discard" data-player="${i}" class="stat-discard"><span class="stat-label">弃牌 </span><span class="stat-short">弃</span>${p.discard.length}</button><button data-cmd="handCount" data-player="${i}" class="stat-hand"><span class="stat-label">手牌 </span><span class="stat-short">手</span>${p.hand.length}</button></div></div>`;}
function bench(p,i,hidden,isOpp=false){const limit=game.benchLimit(p);return `<div class="bench ${limit>5?'expanded':''} ${isOpp?'bench-opp':'bench-me'}">${Array.from({length:Math.max(limit,p.bench.length)},(_,n)=>p.bench[n]?boardMon(p.bench[n],i,hidden):`<div class="slot"><span>备战区</span></div>`).join('')}</div>`;}
function active(p,i,hidden,isOpp=false){const m=p.active,neo=m&&!hidden?neoUpperState(m):null;return `<div class="active-line ${isOpp?'active-opp':'active-me'} ${m&&!hidden?'has-mon':''}"><div class="field-note field-note-left">${m&&!hidden?`<b class="fn-name">${top(m).name}</b><br><span class="fn-sub">${top(m).ability?'特性 · '+top(m).ability.name:'战斗宝可梦'}</span><br class="${m.tool?'':'fn-tool-empty'}"><span class="fn-sub fn-tool ${m.tool?'':'fn-tool-empty'}">${m.tool?'道具 · '+def(m.tool).name:'未附着道具'}</span>`:'<span class="fn-empty">战斗场</span>'}</div><div class="active-unit">${m?boardMon(m,i,hidden):'<div class="slot active-slot"></div>'}</div><div class="field-note field-note-right">${m&&!hidden?`<b class="fn-hp">${Math.max(0,game.maxHP(m)-m.damage)} / ${game.maxHP(m)} HP</b><br><span class="fn-sub">能量 ${m.energies.length} 张${game.energyCount(m)!==m.energies.length?`（${game.energyCount(m)}个）`:``}</span>${neo?`<br><span class="fn-ace-badge ${neo}">${neo==='active'?'★ 新冲天 · 全×2':'★ 新冲天 · 2阶生效'}</span>`:''}<br><span class="fn-sub">撤退 ${game.retreatCost(m)} 能量</span>`:'<span class="fn-empty">等待基础宝可梦</span>'}</div></div>`;}
function render(){
 if(!game.s){delete document.body.dataset.inBattle;landing();return;}document.body.dataset.inBattle='true';syncHistory('battle');const s=game.s,me=online?online.seat:pendingChoice?.closed?pendingChoice.owner:s.current,p=game.p(me),op=1-me,other=game.p(op),setup=s.phase==='setup';const hideOther=setup;const hasOrder=s.first===0||s.first===1,myFirst=s.first===me;const setupOrderLead=hasOrder?`<strong class="setup-order-lead ${myFirst?'is-first':'is-second'}">本局你是${myFirst?'先攻（第 1 回合不能使用支援者或攻击）':'后攻（第 1 回合可使用支援者与攻击）'}</strong><br>`:'';
 const statusBanners=`${p.flags.combo?'<div class="status-banner">祭典乐舞 · 连续攻击阶段。点击战斗宝可梦再次攻击，或结束回合。</div>':''}${p.itemLockTurn===s.turn?'<div class="status-banner item-lock-banner">痒痒花粉：本回合不能从手牌使用物品；支援者、道具与竞技场仍按各自规则使用。</div>':''}${s.stadium?.card.key==='jamming'?'<div class="status-banner">阻碍之塔：双方附着的宝可梦道具效果全部消除，包括学习器、腰带和气球。</div>':''}`;
 app.innerHTML=header()+`<main class="game-shell"><aside class="side"><h2>对战控制台</h2><div class="turn-info"><span class="eyebrow">${setup?'PREPARATION':online&&me!==s.current?'OPPONENT TURN':'YOUR TURN'}</span><div class="turn-number">${setup?'准备阶段':`第 ${p.turns} 回合`}</div><p class="turn-player-row"><span>${me?'B':'A'} · ${esc(p.name)}</span>${orderTag(me)}</p></div>${statusBanners?`<div class="side-banners">${statusBanners}</div>`:''}<div class="rule-flags">${[['energy','本回合附能','能'],['supporter','支援者','支'],['retreated','撤退','撤'],['stadium','竞技场出牌','场']].map(([k,n,short])=>`<div class="flag ${p.flags[k]?'used':''}" title="${n}"><span class="flag-full">${n}</span><span class="flag-short" aria-hidden="true">${short}</span><b>${p.flags[k]?'已使用':'可使用'}</b></div>`).join('')}</div>${setup?`<button class="primary" data-cmd="ready">${online&&s.setupDone[me]?'已准备完成':'准备完成'}</button>`:'<button class="primary" data-cmd="end">结束回合</button><button data-cmd="retreat"><span class="btn-full">撤退并交换</span><span class="btn-short" aria-hidden="true">撤退</span></button>'}<button class="mobile-logs-btn" data-cmd="logs">对战记录</button><div class="divider"></div><button class="quiet secondary-side" data-cmd="deck" data-player="${me}">查看我的卡表</button><button class="quiet secondary-side" data-cmd="hide">${handVisible?'暂时隐藏手牌':'显示我的手牌'}</button><p class="tips">${setup?'点击手牌中的基础宝可梦放入战斗场或备战区。首只会成为战斗宝可梦，可点场上的卡收回重选。':'点击手牌查看效果和使用条件；点击场上宝可梦使用特性或招式。<br><br>每次操作先检查规则，攻击后自动结算奖赏与回合。'}</p></aside><section class="board-main">${statusBanners?`<div class="mobile-banners">${statusBanners}</div>`:''}${playerBar(op,true)}<div class="table">${bench(other,op,hideOther,true)}${active(other,op,hideOther,true)}<div class="battle-divider"><button class="stadium-btn ${s.stadium?'has-stadium':''}" data-cmd="stadiumInfo">${s.stadium?def(s.stadium.card).name:'竞技场 · 暂无'}</button></div>${active(p,me,false,false)}${bench(p,me,false,false)}</div>${playerBar(me,false)}<div class="hand-area"><div class="hand-header"><strong>我的手牌 <span class="muted">${p.hand.length}</span></strong><button class="quiet small" data-cmd="hide">${handVisible?'隐藏手牌':'显示手牌'}</button></div><div class="hand ${p.hand.length<=4?'hand-compact':''}">${p.hand.length?p.hand.map(c=>handVisible?cardAction(c,me,'hand'):cardHTML(c,{hidden:true})).join(''):'<div class="empty-hand">手牌为空</div>'}</div></div></section><div class="inspect-backdrop" data-cmd="clearInspect" aria-hidden="true"></div><aside class="inspector" id="inspector"></aside></main>`;
 if(pendingChoice?.closed){
  const banner=document.createElement('div');banner.className='pending-choice-bar';
  banner.innerHTML=`<span>查看牌桌 · ${esc(p.name)}<br><small>${esc(pendingChoice.title)}</small></span><div class="choice-actions">${pendingChoice.backLabel?`<button class="quiet" data-cmd="backChoice">${esc(pendingChoice.backLabel)}</button>`:''}${pendingChoice.canCancel?'<button class="quiet" data-cmd="cancelChoice">取消本次操作</button>':''}<button class="primary" data-cmd="reopenChoice">重新选择</button></div>`;
  app.querySelector('header').after(banner);
  app.querySelectorAll('[data-cmd="end"],[data-cmd="retreat"],[data-cmd="ready"],[data-cmd="hide"],[data-cmd="menu"]').forEach(b=>b.disabled=true);
 }
 if(online){roomBanner();for(const type of ['ready','end','retreat'])app.querySelectorAll(`[data-cmd="${type}"]`).forEach(b=>b.disabled=!ruleFor({type}).ok);}
 renderInspector();
 if(s.phase==='finished'&&!actionRunning&&(!online||!root.innerHTML))showWinner();
}
function selectedInfo(){if(!selected)return null;const p=game.p(selected.owner);if(selected.zone==='field'){const m=inPlay(p).find(m=>m.id===selected.id);return m?{card:m.stack.at(-1),mon:m}:null;}const c=p.hand.find(c=>c.id===selected.id);return c?{card:c,mon:null}:null;}
function ruleFor(a){if(online){if(!roomClient.connected)return {ok:false,msg:'连接中断，正在重连。'};return roomView?.legal[roomActionKey(a)]||{ok:false,msg:'请等待服务端同步。'};}try{game.check(a);return {ok:true,msg:'使用条件通过 · 确认后继续选择目标'};}catch(e){return {ok:false,msg:e.message};}}
function damagePreviewHTML(index,compact=false,energyIds=null,copyIndex=null,nightId=null){
 if(online&&online.seat!==game.s.current)return '';
 const preview=game.previewAttack(index,energyIds,copyIndex,nightId);if(!preview)return '';
 const targets=compact?preview.targets.slice(0,1):preview.targets;
 return `<div class="damage-preview" aria-label="单次攻击伤害预览"><div class="damage-preview-label">单次攻击伤害预览</div>${targets.map(t=>`<section class="damage-target"><div class="damage-target-title"><span>${esc(t.position)} · ${esc(t.targetName)}</span><strong>${t.damage}<small>伤害</small></strong></div><div class="damage-breakdown">${t.steps.map((s,i)=>`<div><span>${esc(i===0?preview.baseLabel:s.label)}</span><b>${s.operation==='add'?'＋':s.operation==='subtract'?'－':s.operation==='multiply'?'×':''}${s.amount}</b></div>`).join('')}</div><div class="damage-hp">剩余 HP：${t.hpBefore} → <b>${t.hpAfter}</b> / ${t.maxHp}<br>本次扣除 ${t.hpLoss} HP${t.knockOut?' · <strong class="ko-label">将昏厥</strong>':''}</div>${t.notes.map(n=>`<p class="damage-note">${esc(n)}</p>`).join('')}</section>`).join('')}${compact&&preview.targets.length>1?`<p class="damage-note">另有 ${preview.targets.length-1} 个备战目标可选，攻击确认时会列出各目标伤害。</p>`:''}${preview.notes.map(n=>`<p class="damage-note">${esc(n)}</p>`).join('')}</div>`;
}
async function confirmAttack(index){
 let copyIndex,nightId;if(top(game.p().active).attacks[index]?.effect==='copy'){const ids=await choose({title:'基因侵入：选择对方战斗宝可梦的1个招式',options:game.copyOptions().map(a=>({id:String(a.index),label:`${a.name} ${a.damageText||a.damage||'—'}`})),min:1,max:1,owner:game.s.current,canCancel:true});if(!ids)return null;copyIndex=+ids[0];}
 if(game.attackFor(index,copyIndex??null)?.effect==='nightJoker'){const ids=await choose({title:'暗夜王牌：选择自己备战N的宝可梦的招式',options:game.nightChoices(),min:1,max:1,owner:game.s.current,canCancel:true});if(!ids)return null;nightId=ids[0];}
 return new Promise(resolve=>{
 const effect=game.attackFor(index,copyIndex??null,nightId??null)?.effect,rain=['makeRain','bellowingThunder'].includes(effect),field=effect==='bellowingThunder',fieldOptions=field?game.fieldBasicEnergies():[],energies=rain?(field?fieldOptions.map(x=>x.card):game.p().hand.filter(c=>def(c).basic)):[],chosen=new Set();
 const show=()=>{
  const ids=rain?[...chosen]:null,preview=game.previewAttack(index,ids,copyIndex??null,nightId??null);
  dialog(`确认使出「${esc(preview?.name||'招式')}」？`,`${rain?`<p class="dialog-desc">选择要弃掉的${field?'场上':'手牌'}基本能量，已选 ${chosen.size} 张。每张${field?70:50}基础伤害；再次点击可以取消选择。确认攻击前不会弃牌。</p><div class="choice-grid">${energies.map((c,i)=>`<div class="choice-item ${chosen.has(c.id)?'selected':''}">${cardHTML(c,{click:`data-rain-energy="${i}" aria-pressed="${chosen.has(c.id)}"`,labelSuffix:field?`${top(fieldOptions[i].mon).name} · 已附着能量 ${i+1}`:`手牌能量 ${i+1}`})}${field?`<span class="choice-hint">${esc(top(fieldOptions[i].mon).name)} · ${fieldOptions[i].mon===game.p().active?'战斗场':'备战区 '+(game.p().bench.indexOf(fieldOptions[i].mon)+1)}</span>`:''}</div>`).join('')||'<p>没有可选的基本能量，本次基础伤害为0。</p>'}</div>`:''}${damagePreviewHTML(index,false,ids,copyIndex??null,nightId??null)}<p class="dialog-desc">确认后结算本次攻击；祭典乐舞的第二击会单独确认。</p>`,'<button id="cancel-attack">取消</button> <button class="orange" id="confirm-attack">确认攻击</button>');
  root.querySelectorAll('[data-rain-energy]').forEach(el=>el.onclick=()=>{const id=energies[+el.dataset.rainEnergy].id;if(chosen.has(id))chosen.delete(id);else chosen.add(id);show();});
  $('#cancel-attack').onclick=()=>{root.innerHTML='';resolve(null);};$('#confirm-attack').onclick=()=>{root.innerHTML='';resolve({...(rain?{energyIds:[...chosen]}:{}),...(copyIndex!==undefined?{copyIndex}:{}),...(nightId!==undefined?{nightId}:{})});};
 };show();
});}
function recentLogsBlock(){
 const clean=filterLogs(game.s.logs,false);
 const items=clean.slice(-12).reverse().map(l=>`<p><span class="log-turn-badge">${l.turn?`T${l.turn}`:'准备'}</span><span>${esc(l.text)}</span></p>`).join('')||'<p class="muted">暂无对战记录</p>';
 return `<div class="log-preview"><div class="log-preview-head"><h3>最近对战记录</h3><button class="small quiet" data-cmd="logs">按回合查看全部</button></div><div class="log-preview-list">${items}</div></div>`;
}
function attackPreviewFoldHTML(index){
 if(online&&online.seat!==game.s.current)return '';
 const preview=game.previewAttack(index);if(!preview||!preview.targets?.length)return '';
 const t=preview.targets[0],ko=t.knockOut?' · <strong class="ko-label">将昏厥</strong>':'';
 return `<details class="damage-fold"><summary><span>预计 <b>${t.damage}</b> 伤 · ${esc(t.targetName)} ${t.hpBefore}→${t.hpAfter}${ko}</span><small>明细</small></summary>${damagePreviewHTML(index,true)}</details>`;
}
function renderInspector(){
 const el=$('#inspector');if(!el){delete document.body.dataset.inspectOpen;return;}const info=selectedInfo();
 if(!info){el.classList.remove('sheet-open');delete document.body.dataset.inspectOpen;el.innerHTML=`<h2>卡牌详情</h2><div class="inspect-placeholder"><div class="ball"></div>选择一张卡牌<br>查看效果、规则与可用操作</div>${recentLogsBlock()}`;return;}
 const {card,mon}=info,c=def(card),weak=mon?game.weakness(mon):c.weak,reviewing=Boolean(pendingChoice?.closed),own=selected.owner===(online?online.seat:reviewing?pendingChoice.owner:game.s.current),setup=game.s.phase==='setup';let actions='';
 if(own&&selected.zone==='hand'&&!reviewing){
  const r=ruleFor({type:'play',id:card.id});actions=`<button class="primary" data-cmd="playSelected" ${r.ok?'':'disabled'}>${setup?'放入场上':c.kind==='energy'?'附着能量':c.kind==='pokemon'?(c.stage?'进化':'放入备战区'):c.kind==='tool'?'附着道具':'使用这张卡'}</button><div class="rule-result">${r.ok?'✓':'⊘'} ${esc(r.msg)}</div>`;
 }
 if(own&&mon&&!reviewing){if(setup)actions=`<button data-cmd="setupReturn" ${ruleFor({type:'setupReturn',id:mon.id}).ok?'':'disabled'}>收回手牌，重新选择</button>`;else if(c.ability&&manualAbility(c.ability.effect)){const r=ruleFor({type:'ability',id:mon.id});actions=`<button class="primary" data-cmd="ability" ${r.ok?'':'disabled'}>使用特性 · ${esc(c.ability.name)}</button><div class="rule-result">${r.ok?'✓':'⊘'} ${esc(r.msg)}</div>`;}}
 const isActive=mon&&mon===game.p(selected.owner).active;
 const attackCostHelp=a=>a.cost==='C'?'<p class="energy-help">1个任意属性无色能量即可支付。</p>':'';
 const attackControl=(index,r)=>`<button class="attack-btn ${r.ok?'orange':''}" data-cmd="attack" data-index="${index}" data-id="${mon.id}" ${r.ok?'':'disabled'}>${index===99?'使出学习器 · '+esc(def(mon.tool).name.replace('招式学习器 ','')):'使出招式 · '+esc(c.attacks[index].name)}</button>${r.ok?'':`<div class="rule-result attack-rule" role="status">⊘ ${esc(r.msg)}</div>`}`;
 const attacks=c.attacks?.map((a,i)=>{const actualCost=mon?game.attackCost(mon,a):a.cost;const r=own&&mon&&!setup&&!reviewing?ruleFor({type:'attack',index:i,id:mon.id}):null;const dmgText=['wave','makeRain','bellowingThunder','landThunder','greenStorm','unifiedBeatdown','tripleStab','handRush'].includes(a.effect)?(a.effect==='wave'?'20×':a.effect==='makeRain'?'50×':a.effect==='bellowingThunder'?'70×':a.effect==='landThunder'||a.effect==='unifiedBeatdown'?'30×':a.effect==='greenStorm'?'60×':'10×'):['darkness','revenge','psychic','shockingWeb','fullMoon','myriadLeaf'].includes(a.effect)?a.damage+'+':a.damage||'—';return `<div class="attack-row${r?.ok?' attack-ready':''}"><div class="attack-head"><div class="attack-name"><span>${esc(a.name)}</span><strong>${dmgText}</strong></div><div class="attack-cost">${energy(actualCost)}</div></div>${r?attackControl(i,r):''}${r&&isActive?attackPreviewFoldHTML(i):''}${a.text?`<p>${esc(a.text)}</p>`:''}${attackCostHelp({cost:actualCost})}</div>`;}).join('')||'';
 let tm='';if(own&&['tm','tmTurbo','tmDevo'].includes(mon?.tool?.key)&&!setup&&!reviewing){const r=ruleFor({type:'attack',index:99,id:mon.id}),tool=def(mon.tool),tmAtk=game.toolAttack(mon),tmCost=tmAtk?game.attackCost(mon,tmAtk):'C',name=tool.name.replace('招式学习器 ','');tm=`<div class="attack-row${r?.ok?' attack-ready':''}"><div class="attack-head"><div class="attack-name"><span>学习器 · ${esc(name)}</span></div><div class="attack-cost">${energy(tmCost)}</div></div>${attackControl(99,r)}<p>${esc(tool.text)}</p>${mon.tool.key==='tm'?'<p class="energy-help">进化最多2只备战宝可梦；从牌库进化不会触发手牌进化特性。</p>':''}${attackCostHelp({cost:tmCost})}</div>`;}
 el.classList.add('sheet-open');document.body.dataset.inspectOpen='true';
 el.innerHTML=`<div class="sheet-handle" aria-hidden="true"></div><div class="inspect-head"><h2>${selected.zone==='hand'?'手牌详情':(own?'我方':'对方')+(isActive?'战斗宝可梦':'备战宝可梦')}</h2><div class="inspect-head-btns">${c.image?'<button class="quiet small" data-cmd="zoom">放大看图</button>':''}<button class="quiet small" data-cmd="clearInspect">收起</button></div></div><div class="inspect-hero"><div class="inspect-card"${c.image?' data-cmd="zoom" title="点击查看高清卡面大图"':''}>${cardHTML(card,{mon})}</div><div class="inspect-hero-info"><h3 class="inspect-title">${esc(c.name)}</h3><div class="inspect-sub">${KIND[c.kind]}${c.set?' · '+c.set+(c.cardIndex?'/'+c.cardIndex:''):''}${c.type?' · '+TYPES[c.type]:''}</div>${c.kind==='pokemon'?`<div class="inspect-meta"><span>弱点 ${weak?TYPES[weak]+'×2':'无'}</span><span>抗性 ${c.resist?TYPES[c.resist]+'−30':'无'}</span><span>撤退 ${c.retreat}</span></div>`:''}${mon?`<div class="attached-energy ${mon.energies.length?'':'empty'}" aria-label="已附着能量"><b>已附能：${mon.energies.length}张${game.energyCount(mon)!==mon.energies.length?`（供${game.energyCount(mon)}）`:``}</b>${attachedEnergyChipsHTML(mon)}</div>`:''}</div></div>${actions?`<div class="inspect-actions">${actions}</div>`:''}${attacks}${tm}${c.ability?`<div class="ability-text effect-text"><b>特性 · ${c.ability.name}</b>${mon&&!game.abilityEffect(mon)?'<strong>暗夜振翼生效：此特性已被消除。</strong>':''}${esc(c.ability.text)}</div>`:''}${c.text?`<p class="effect-text">${esc(c.text)}</p>`:''}${mon?.tool?`<p class="effect-text">道具：${esc(def(mon.tool).name)}${game.toolKey(mon)?'':'（阻碍之塔使其效果消除）'}<br><small>${esc(def(mon.tool).text)}</small></p>`:''}${recentLogsBlock()}`;
}
function toast(text){clearTimeout(toastTimer);$('#toast').textContent=text;$('#toast').style.display='block';toastTimer=setTimeout(()=>$('#toast').style.display='none',5000);}
function persist(){if(online||!game.s)return;saved={...structuredClone(game.s),...(practiceRecording?.game===game?{recordingId:practiceRecording.id}:{})};try{localStorage.setItem(KEY,JSON.stringify(saved));}catch{toast('浏览器存储不可用，请保持本页打开。');}}
function dialog(title,body,footer='<button class="primary" data-close>知道了</button>'){root.innerHTML=`<div class="modal-shade"><section class="dialog" role="dialog" aria-modal="true" aria-label="${esc(title)}"><h2>${title}</h2>${body}<div class="dialog-footer"><span></span><div>${footer}</div></div></section></div>`;root.querySelector('[data-close]')?.addEventListener('click',()=>root.innerHTML='');root.querySelector('button')?.focus();}
let cancelHandoff=null;
async function handoff(owner,text='轮到下一位训练家操作。'){
 if(online){viewOwner=online.seat;document.body.dataset.private='false';return true;}
 document.body.dataset.private='true';viewOwner=null;const mask=document.createElement('div');mask.className='private-screen';mask.innerHTML=`<div><div class="ball"></div><div class="eyebrow">PASS THE DEVICE</div><h2 style="margin-top:14px">${owner?'B':'A'} · ${esc(game.p(owner).name)}</h2><p>${esc(text)}<br>请将设备交给这位训练家，再打开其私人操作界面。</p><button class="primary">我已接过设备</button></div>`;document.body.append(mask);
 const button=mask.querySelector('button');button.focus();
 return new Promise(resolve=>{
  const close=accepted=>{
   button.onclick=null;mask.remove();cancelHandoff=null;
   document.body.dataset.private='false';viewOwner=accepted?owner:null;
   resolve(accepted);
  };
  cancelHandoff=()=>close(false);
  button.onclick=()=>close(true);
 });
}
function choiceOptionsHTML(spec,chosen){
 const renderItem=(o,i)=>{const position=choicePosition(o);return `<div class="choice-item ${chosen.has(o.id)?'selected':''}" data-option="${i}">${o.card?cardHTML(o.card,{mon:o.mon,hidden:spec.hidden,labelSuffix:position}):`<button class="choice-text">${esc(o.label)}</button>`}${position?`<span class="choice-position">${esc(position)} · ${esc(o.label||def(o.card).name)}</span>`:''}${spec.hidden?`<span class="choice-label">${esc(spec.hiddenLabel||'奖赏卡')} ${i+1}</span>`:''}${o.hint?`<span class="choice-hint">${esc(o.hint)}</span>`:''}</div>`;};
 const groups=choiceGroups(spec.options,spec.owner);
 if(groups)return groups.map(group=>`<section class="choice-section choice-zone-${group.zone}" aria-label="${esc(group.title)}"><h3>${esc(group.title)}<small>${group.items.length} 个可选目标</small></h3><div class="choice-row">${group.items.map(({option,index})=>renderItem(option,index)).join('')}</div></section>`).join('');
 return spec.options.map(renderItem).join('')||'<p class="muted">没有符合条件的卡牌。确认后继续结算。</p>';
}
async function choose(spec){
 const recording=!online&&practiceRecording?.game===game?practiceRecording:null;
 if(recording){recording.journal.choice(spec);await recording.tryFlush();}
 const answer=await chooseUI(spec);
 if(recording){recording.journal.answer(answer);await recording.tryFlush();}return answer;
}
async function chooseUI(spec){
 if(spec.owner!==viewOwner&&!await handoff(spec.owner,'这里有需要你完成的选择。'))throw new ActionCancelled();
 document.body.dataset.private=String(!online&&spec.owner!==game.s.current);
 return new Promise(resolve=>{
  const chosen=new Set();let choiceScroll=0;
  const valid=()=>chosen.size>=spec.min&&(spec.energyCost===undefined||energyPaymentValid(spec.options,[...chosen],spec.energyCost));
  const cancelChoice=()=>{if(!spec.canCancel)return;pendingChoice=null;root.innerHTML='';document.body.dataset.private='false';resolve(null);};
  const backChoice=()=>{if(!spec.backLabel)return;pendingChoice=null;root.innerHTML='';document.body.dataset.private='false';resolve(CHOICE_BACK);};
  const closeChoice=()=>{
   choiceScroll=root.querySelector('.choice-grid')?.scrollTop||0;
   chosen.clear();pendingChoice.closed=true;selected=null;handVisible=true;
   root.innerHTML='';document.body.dataset.private='false';render();
   app.querySelector('[data-cmd="reopenChoice"]')?.focus();
  };
  const showChoice=()=>{
  pendingChoice.closed=false;selected=null;
  document.body.dataset.private=String(!online&&spec.owner!==game.s.current);render();
  root.innerHTML=`<div class="modal-shade"><section class="dialog" role="dialog" aria-modal="true" aria-label="${esc(spec.title)}"><div class="choice-titlebar"><span class="eyebrow">${spec.owner?'PLAYER B':'PLAYER A'} · 手动选择</span><button class="quiet small" id="close-choice">关闭</button></div><h2 style="margin-top:10px">${esc(spec.title)}</h2><p class="dialog-desc">${spec.min===spec.max?`请选择 ${spec.min} 项。`:`选择 ${spec.min} 至 ${spec.max} 项。${spec.min===0?'可不选，确认后继续。':''}`} 此操作已检查使用条件。</p><div class="choice-grid ${choiceGroups(spec.options,spec.owner)?'grouped':''}">${choiceOptionsHTML(spec,chosen)}</div>${spec.view?`<div class="choice-extra">本次看到的全部牌（不可选择的卡仅供查看）</div><div class="view-grid">${spec.view.map(c=>cardHTML(c)).join('')}</div>`:''}<div class="dialog-footer"><span id="chosen-count">已选 ${chosen.size} / ${spec.max}</span><button id="confirm-choice" class="primary" ${valid()?'':'disabled'}>${spec.max?'确认选择':'继续结算'}</button></div></section></div>`;
  root.querySelector('.choice-grid').scrollTop=choiceScroll;
  const footer=root.querySelector('.dialog-footer');
  const actions=document.createElement('div');actions.className='choice-actions';
  if(spec.backLabel){const back=document.createElement('button');back.id='back-choice';back.className='quiet';back.textContent=spec.backLabel;back.onclick=backChoice;actions.append(back);}
  if(spec.canCancel){const cancel=document.createElement('button');cancel.id='cancel-choice';cancel.className='quiet';cancel.textContent='取消本次操作';cancel.onclick=cancelChoice;actions.append(cancel);}
  actions.append($('#confirm-choice'));footer.append(actions);
  if(spec.canCancel){const help=document.createElement('p');help.className='dialog-desc';help.textContent='尚未结算，可取消本次操作，恢复卡牌与使用次数。';footer.before(help);}
  if(spec.backHelp){const help=document.createElement('p');help.className='dialog-desc';help.textContent=spec.backHelp;footer.before(help);}
  $('#close-choice').onclick=closeChoice;
  root.querySelectorAll('[data-option]').forEach(el=>el.onclick=()=>{const id=spec.options[+el.dataset.option].id;if(chosen.has(id))chosen.delete(id);else if(spec.max===1){chosen.clear();chosen.add(id);}else if(chosen.size<spec.max)chosen.add(id);else{toast(`最多选择${spec.max}项。`);return;}root.querySelectorAll('[data-option]').forEach(el=>el.classList.toggle('selected',chosen.has(spec.options[+el.dataset.option].id)));$('#chosen-count').textContent=`已选 ${chosen.size} / ${spec.max}`;$('#confirm-choice').disabled=!valid();});
  $('#confirm-choice').onclick=()=>{pendingChoice=null;root.innerHTML='';resolve([...chosen]);};root.querySelector('button')?.focus();
  };
  pendingChoice={owner:spec.owner,title:spec.title,closed:false,reopen:showChoice,canCancel:spec.canCancel,cancel:cancelChoice,backLabel:spec.backLabel,back:backChoice};
  showChoice();
 });
}
async function perform(a){
 if(online){if(roomSending)return;roomSending=true;try{await roomClient.action(a);}catch(e){toast(e.message);}finally{roomSending=false;}return;}
 if(actionRunning)return;actionRunning=true;const activeGame=game,before=game.s.current;
 try{
  if(practiceRecording)await practiceRecording.flush();
  if(game!==activeGame)return;
  game.check(a);
  if(practiceRecording)await practiceRecording.begin(game.s.current,a);
  if(game!==activeGame)return;
  await game.act(a,choose);
  if(game!==activeGame)return;
  practiceRecording?.journal.result();selected=null;handVisible=true;persist();
  await practiceRecording?.tryFlush();
  if(game!==activeGame)return;
  root.innerHTML='';render();
  if(game.s.phase==='finished'){actionRunning=false;showWinner();return;}
  if(game.s.current!==before||viewOwner!==game.s.current)await handoff(game.s.current,game.s.phase==='setup'?'请手动选择开局宝可梦。':'回合交接已完成，抽牌已按规则结算。');
  if(game===activeGame)render();
 }
 catch(e){if(game!==activeGame)return;if(practiceRecording?.journal.actionId)practiceRecording.journal.result(e instanceof ActionCancelled?'cancelled':'failed',e instanceof RuleError?e.message:'操作未完成');persist();await practiceRecording?.tryFlush();if(game!==activeGame)return;pendingChoice=null;root.innerHTML='';document.body.dataset.private='false';if(e instanceof ActionCancelled){selected=null;handVisible=true;}else console.error(e);toast(e instanceof RuleError?e.message:'操作未完成：'+e.message);render();}finally{if(game===activeGame){pendingChoice=null;actionRunning=false;}}
}
async function start(){
 if(actionRunning||collectionSaving)return;
 try{await refreshCollection();}catch(e){if(e.status===401)await authUI.signedOut(e.message);else toast(e.message);return;}
 if(saved){const yes=await confirmDialog('开始新的对局？','新对局会覆盖当前浏览器中的自动存档。');if(!yes)return;}
 if(!practiceRecording&&saved?.recordingId){const old=savedPractice();practiceRecording=recordingFor(old.g,old.recordingId);}if(practiceRecording)try{await practiceRecording.flush();}catch(e){toast('请先恢复连接，同步上次练习的对局记录。');return;}
 const decks=structuredClone(selectedDecks(collection));if(decks.length!==2)return toast('请先在我的卡组中添加卡组。');for(const d of decks){const r=validateDeck(d);if(!r.valid)return toast(r.errors.join(' '));}
 const coin=game.rng()<.5?0:1;
 dialog('投币决定先后攻',`<div class="coin">${coin?'B':'A'}</div><p class="effect-text" style="text-align:center">随机投币结果：<b>${esc(decks[coin].name)}</b> 获得选择权。<br>请选择先攻或后攻，然后双方轮流摆放起手宝可梦。</p>`,'<button data-first="0" class="primary">选择先攻</button> <button data-first="1">选择后攻</button>');
 root.querySelectorAll('[data-first]').forEach(b=>b.onclick=async()=>{if(actionRunning)return;actionRunning=true;try{const first=b.dataset.first==='0'?coin:1-coin;root.innerHTML='';game=new Game();practiceRecording=recordingFor(game);game.newGame(first,decks);practiceRecording.journal.initial(false,{coinWinner:coin,first,source:'human'});await practiceRecording.flush();viewOwner=null;selected=null;persist();render();await handoff(0,'请手动选择开局战斗宝可梦与备战宝可梦。');}catch(e){persist();toast('开局记录暂未同步，请恢复连接后继续练习。');render();}finally{actionRunning=false;}});
}
function confirmDialog(title,text){return new Promise(resolve=>{dialog(title,`<p class="effect-text">${esc(text)}</p>`,'<button id="no">取消</button> <button class="primary" id="yes">确认</button>');$('#no').onclick=()=>{root.innerHTML='';resolve(false);};$('#yes').onclick=()=>{root.innerHTML='';resolve(true);};});}
function showDeck(i){if(online&&i!==online.seat)return toast('对方卡表不公开。');const p=game.s?.players[i],d=p?{name:p.name,list:p.deckList||DECKS[i].list}:selectedDecks(collection)[i],kinds=['pokemon','supporter','item','tool','stadium','energy'];dialog(`${esc(d.name)} · ${deckStats(d.list).total} 张卡表`,`<p class="dialog-desc">${p?'本局开始时使用的卡表。后续编辑不会影响本局。':'当前为这位训练家选用的卡表，可在「我的卡组」中编辑。'}</p><table class="deck-table">${kinds.map(k=>`<tr class="category"><td colspan="3">${KIND[k]}</td></tr>${Object.entries(d.list).filter(([key])=>CARDS[key].kind===k).map(([key,n])=>`<tr><td>${esc(CARDS[key].name)} ${CARDS[key].ace?'<span class="badge-ace">ACE</span>':''}</td><td class="muted">${CARDS[key].set||''}</td><td class="count">${n}</td></tr>`).join('')}`).join('')}</table>`);}
function rules(){dialog('对战规则与操作方式',`<p class="dialog-desc">可在同一设备轮流操作，或在两个浏览器创建／加入房间、分别选择自己的卡组。所有检索、弃牌、附着对象、攻击和奖赏卡选择均手动完成。</p><ol class="rules-list"><li>每副卡组60张，起手7张；没有基础宝可梦则重抽。对方可按重抽次数差选择额外抽牌。双方手动摆场后各放6张奖赏卡。</li><li>每回合开始自动抽1张。每回合通常可附能1次、使用支援者1张、撤退1次、打出竞技场1张。物品、道具与合法特性可按各自效果使用。</li><li>先攻玩家第1回合不能使用支援者或攻击。双方第1回合都不能通常进化；刚登场或本回合已进化的宝可梦不能再次通常进化。突进进化的伊布在战斗场时，可在最初或刚登场的回合进化；伊布ex的虹色因子仅允许从手牌进化为由伊布进化的宝可梦ex，仍遵守通常时机。神奇糖果同样受此限制。</li><li>攻击前检查能量数量与属性，伤害计入道具、支援者、弱点与抗性。攻击后自动结束回合；祭典乐舞允许连续攻击2次，期间只能继续攻击或结束。</li><li>宝可梦昏厥后由对应训练家选择奖赏卡与补位。普通宝可梦通常给1张奖赏，ex给2张。拿完奖赏、对方没有场上宝可梦或对方回合开始无法抽牌即获胜。</li><li>零之大空洞在场时，自己有太晶宝可梦的一方最多可放8只备战宝可梦；失去条件时本人选择弃到5只，弃掉的宝可梦及其附着卡全部进入弃牌区，不算昏厥、不拿奖赏。双方都要弃牌时由竞技场持有者先选。</li><li>中毒：每次宝可梦检查放置1个伤害指示物，可与混乱、灼伤并存；进入备战区、进化或恢复全部特殊状态可解除。</li><li>灼伤：每次宝可梦检查放置2个伤害指示物，然后投币，正面解除；进入备战区、进化或恢复全部特殊状态可解除灼伤。</li><li>宝可梦交替：选择自己的1只备战宝可梦换入战斗场，不弃能量、不消耗撤退次数，可解除原战斗宝可梦的特殊状态与招式效果。没有备战宝可梦时不能使用。</li><li>能量回收：从自己弃牌区选择1至2张基本能量，展示后加入手牌；不能选择特殊能量或回收对方卡牌。弃牌区没有基本能量时不能使用。</li><li>博士的研究：将其余手牌全部弃掉，再抽7张；牌库不足7张时尽量抽取，不会当场判负。遵守先攻首回合禁用支援者及每回合1张支援者的限制。</li><li>裁判令双方手牌洗回牌库各抽4张；宝可梦捕捉器投币正面时由使用者选择对手备战换入战斗场；改造之锤仅弃掉对手场上1张特殊能量，不投币。</li><li>紧急滑板减少1个撤退费用，剩余HP为30及以下时免撤退费，受阻碍之塔影响。</li><li>强力吹风机仅铁包袱在备战区且对手有备战宝可梦时使用，由对手选择换入目标，随后弃掉铁包袱及全部附着卡，不算昏厥。暗夜振翼仅消除对手战斗宝可梦的其他特性，离场后即时恢复。</li><li>高科技雷达弃掉另外1张手牌，检索最多2张未来宝可梦并展示。支配锁链每回合同名限1次，选择恶属性备战宝可梦（桃歹郎ex除外）换入战斗场并令其中毒，不占撤退次数。</li><li>从牌库检索特定种类的卡牌可选择不取卡，之后仍洗牌。尚在选择效果、目标或费用时，可用「取消本次操作」恢复卡牌与使用次数；「关闭」仅收起窗口查看牌桌。已查看牌库、抽牌、投币或结算效果后，须完成当前操作。</li><li>同设备模式交接时遮住手牌并自动存档。房间模式由一个本地服务连接两个浏览器，只发送各自可见的牌面；刷新原标签页可重连，停止服务会清空房间。</li></ol><p class="effect-text">按卡面效果与通用实体卡对战规则实现，保留你给定的卡组，不做赛季轮换筛选。当前卡池支持混乱、灼伤与中毒；湿气、花之纱幔、球形护盾、太晶保护和薄雾能量自动生效。双方同时达成相同数量胜利条件时显示加赛提示。</p><p class="dialog-desc">规则参考：<a href="https://www.pokemon.com/static-assets/content-assets/cms2/pdf/trading-card-game/rulebook/par_rulebook_en.pdf" target="_blank" rel="noreferrer">官方规则书</a> · <a href="https://asia.pokemon-card.com/ph/card-search/" target="_blank" rel="noreferrer">官方卡牌数据库</a><br>卡图与原文按你提供的 ptcg-cn-db 仓库所列数据源匹配，并已下载保存在本地。<a href="https://github.com/Bingtuu/ptcg-cn-db" target="_blank" rel="noreferrer">来源仓库</a>。非官方同人游戏。</p>`);}
function showLogs(){
 const hasMeta=game.s.logs.some(isAiMetaLog);
 const filtered=filterLogs(game.s.logs,logShowMeta);
 const groups=[];
 for(const entry of filtered){
  const key=entry.turn||0;
  let last=groups.at(-1);
  if(!last||last.turn!==key){last={turn:key,entries:[]};groups.push(last);}
  last.entries.push(entry);
 }
 const orderedGroups=logNewestFirst?[...groups].reverse():groups;
 const body=`<div class="log-toolbar">${hasMeta?`<button type="button" class="quiet small ${logShowMeta?'':'active'}" data-log-meta="0">仅看对战动作</button><button type="button" class="quiet small ${logShowMeta?'active':''}" data-log-meta="1">含 AI 决策明细</button>`:''}<button type="button" class="quiet small" data-log-order>${logNewestFirst?'最新回合在前 ↓':'按时间正序 ↑'}</button><span class="log-count">共 ${filtered.length} 条</span></div><div class="log-list log-grouped">${orderedGroups.map(g=>`<section class="log-turn-group"><div class="log-turn-head"><strong>${g.turn?`第 ${g.turn} 回合`:'准备阶段'}</strong><small>${g.entries.length} 条操作</small></div>${g.entries.map((l,idx)=>`<p class="${isAiMetaLog(l)?'log-meta-row':''}"><span class="log-step-num">${idx+1}.</span><span>${esc(l.text)}</span></p>`).join('')}</section>`).join('')||'<p class="muted">暂无对战记录。</p>'}</div>`;
 dialog('对战记录（按回合整理）',body,'<button data-export class="quiet">导出完整记录</button> <button data-close class="primary">关闭</button>');
 root.querySelectorAll('[data-log-meta]').forEach(btn=>btn.onclick=()=>{logShowMeta=btn.dataset.logMeta==='1';showLogs();});
 const orderBtn=root.querySelector('[data-log-order]');if(orderBtn)orderBtn.onclick=()=>{logNewestFirst=!logNewestFirst;showLogs();};
 root.querySelector('[data-export]').onclick=()=>download('对战记录.txt',game.s.logs.map(l=>`[${l.turn?'回合'+l.turn:'准备'}] ${l.text}`).join('\n'),'text/plain');
}
function download(name,data,type){const url=URL.createObjectURL(new Blob([data],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function showWinner(){const s=game.s;dialog('对局结束',`<div class="winner">${s.winner==='tie'?'需要加赛':esc(game.p(s.winner).name)+' 获胜'}</div><p class="effect-text" style="text-align:center">${esc(s.reason)}</p>`,'<button class="quiet" data-winner-home>回到首页</button> <button data-review>查看记录</button> <button class="primary" data-new>再来一局</button>');root.querySelector('.dialog-footer').classList.add('result-footer');root.querySelector('[data-winner-home]').onclick=battleHome;root.querySelector('[data-review]').onclick=showLogs;root.querySelector('[data-new]').onclick=()=>{root.innerHTML='';if(online){roomHome();return;}start();};}
async function handle(el){if(!currentUser)return;const cmd=el.dataset.cmd;
 if(cmd==='aiStatus'){await checkAIStatus(true);return;}
 if(cmd==='selectAIEngine'){setAIEngine(el.dataset.engine);aiLanding();return;}
 if(cmd==='selectAISpeed'){setAISpeedPref(el.dataset.speed);aiLanding();return;}
 if(cmd==='setRoomAISpeed'){
  if(roomSending||online?.mode!=='ai'||online.seat!==0)return;
  const speed=el.dataset.speed;setAISpeedPref(speed);
  try{await roomClient.setAISpeed(speed);}catch(e){toast(e.message);}return;
 }
 if(cmd==='resumeAI'){
  if(roomSending||online?.mode!=='ai'||online.seat!==0)return;roomSending=true;el.disabled=true;
  try{await roomClient.send('ai-resume',{});}catch(e){toast(e.message);}finally{roomSending=false;el.disabled=false;}return;
 }
 if(cmd==='startAI'){
  if(roomSending)return;const deckId=$('#ai-human-deck')?.value,aiDeckId=$('#ai-bot-deck')?.value;roomSending=true;el.disabled=true;
  try{await refreshCollection();if(isPpoChoice(aiEngine)&&!ppoSupportsExpandedCards()&&[deckId,aiDeckId].some(id=>!isStage6Deck(collection.decks.find(d=>d.id===id)))){toast(PPO_NEW_CARDS_MESSAGE);return;}if(!await roomClient.createAI(deckId,aiDeckId,aiEngine,aiSpeed))return;online={...roomClient.credentials};roomView=null;game=new Game();roomLobby();}catch(e){if(e.status===401)await authUI.signedOut(e.message);else toast(e.message);}finally{roomSending=false;el.disabled=false;}return;
 }
 if(cmd==='createRoom'||cmd==='joinRoom'||cmd==='restoreRoom'){
  if(roomSending)return;
  roomSending=true;
  try{
   await refreshCollection();
   const connected=cmd==='createRoom'?await roomClient.create():cmd==='joinRoom'?await roomClient.join($('#join-room-code').value.trim()):await roomClient.restore(el.dataset.mode);
   if(!connected)return;
   online={...roomClient.credentials};roomView=null;game=new Game();roomLobby();
  }catch(e){toast(e.message);}finally{roomSending=false;}return;
 }
 if(cmd==='roomHome'){roomHome();return;}
 if(cmd==='cancelRoom'&&online?.seat===0){const ai=online.mode==='ai';if(await confirmDialog(ai?'结束人机对战？':'取消这个房间？',ai?'结束后无法继续这局人机对战。':'取消后房间立即关闭，原房间号失效，双方都不能继续这一局。'))await roomClient.send('cancel',{});return;}
 if(cmd==='roomDeck'){const deckId=$('#room-deck')?.value;if(!collection.decks.some(d=>d.id===deckId))return toast('请先在「我的卡组」中添加可对战的卡组。');await roomClient.send('deck',{deckId});return;}
 if(cmd==='roomFirst'){await roomClient.send('initiative',{first:el.dataset.first==='self'?online.seat:1-online.seat});return;}
 if(cmd==='battleHome'&&online){battleHome();return;}
 if(cmd==='concede'&&online){
  if(roomSending||roomView?.busy||game.s?.phase==='finished')return;
  if(await confirmDialog('确认认输？','认输后对方立即获胜。')){root.innerHTML='';await perform({type:'concede'});}return;
 }

 if(['hub','home','multiplayer','ai','catalog','myDecks'].includes(cmd)&&!game.s){
  if(roomSending||collectionSaving||!await library.canLeave())return;
  battleAdmin.reset();
  if(online&&cmd===(online.mode==='ai'?'ai':'multiplayer')){await refreshCollection();roomLobby();return;}
  if(online)leaveRoom();
  if(['hub','home','multiplayer','ai'].includes(cmd)){const nextMode=cmd==='hub'&&!isMobileViewport()?'home':cmd;await refreshCollection();library.reset();setMode(nextMode);landing();if(nextMode!=='home')refreshRooms();}
  else{screen=cmd;library.open(cmd==='catalog'?'catalog':'decks');}return;
 }
 if(cmd==='reopenChoice'&&pendingChoice?.closed){pendingChoice.reopen();return;}
 if(cmd==='cancelChoice'&&pendingChoice?.closed&&pendingChoice.canCancel){pendingChoice.cancel();return;}
 if(cmd==='backChoice'&&pendingChoice?.closed&&pendingChoice.backLabel){pendingChoice.back();return;}
 if((actionRunning||pendingChoice)&&(!pendingChoice?.closed||!['inspect','clearInspect','zoom','rules','logs','discard','prizes','deck','deckCount','handCount','stadiumInfo'].includes(cmd)))return;
 if(cmd==='start'){screen='home';return start();}
 if(cmd==='resume'){
  if(game.s||online)return;
  const old=savedPractice();
  if(!old)return landing();
  game=old.g;selected=null;
  if(game.s.phase==='finished'){render();return;}
  practiceRecording=recordingFor(game,old.recordingId);
  if(!old.recordingId)practiceRecording.journal.initial(true);else practiceRecording.resume();
  persist();await practiceRecording.tryFlush();
  if(game!==old.g)return;
  render();await handoff(game.s.current,'继续上次保存的对局。');return;
 }
 if(cmd==='rules')return rules();if(cmd==='deck')return showDeck(+el.dataset.player);
 if(!game.s)return;
 if(cmd==='inspect'){const prev=selected;selected={id:el.dataset.id,owner:+el.dataset.owner,zone:el.dataset.zone};for(const c of app.querySelectorAll('.card.is-selected'))c.classList.remove('is-selected');el.closest('.card')?.classList.add('is-selected');if(prev?.id===selected.id&&prev?.zone===selected.zone){renderInspector();return;}renderInspector();return;}
 if(cmd==='clearInspect'){selected=null;for(const c of app.querySelectorAll('.card.is-selected'))c.classList.remove('is-selected');renderInspector();return;}
 if(cmd==='zoom'){const info=selectedInfo();if(info){const c=def(info.card);dialog(esc(c.name),`<div class="zoom-card"><img src="${esc(c.imageOriginal||c.image)}" decoding="async" width="${c.imageWidth||300}" height="${c.imageHeight||419}" alt="${esc(c.name)}简中卡面"></div><p class="dialog-desc">${esc(c.set)} / ${esc(c.cardIndex)} · 卡面原文以图示为准</p>`);}return;}
 if(cmd==='playSelected')return perform({type:'play',id:selected.id});
 if(cmd==='setupReturn')return perform({type:'setupReturn',id:selected.id});
 if(cmd==='ready')return perform({type:'ready'});
 if(cmd==='ability')return perform({type:'ability',id:selected.id});
 if(cmd==='attack'){const a=+el.dataset.index,id=el.dataset.id;const check=ruleFor({type:'attack',index:a,id});if(!check.ok){toast(check.msg);return;}const options=await confirmAttack(a);if(options)return perform({type:'attack',index:a,id,...options});return;}
 if(cmd==='end'){if(await confirmDialog('结束当前回合？','结束后轮到对方，并自动结算回合开始抽牌。'))return perform({type:'end'});return;}
 if(cmd==='retreat')return perform({type:'retreat'});
 if(cmd==='hide'){handVisible=!handVisible;if(!handVisible){selected=null;render();}else{if(online||await handoff(game.s.current,'打开当前训练家的手牌。'))render();}return;}
 if(cmd==='logs')return showLogs();
 if(cmd==='deckCount')return toast(`牌库剩余${game.p(+el.dataset.player).deck.length}张；顺序隐藏，回合开始自动随机洗牌后的顺序抽牌。`);
 if(cmd==='handCount')return toast(`${game.p(+el.dataset.player).name}的手牌为${game.p(+el.dataset.player).hand.length}张；对方手牌内容隐藏。`);
 if(cmd==='prizes'){const p=game.p(+el.dataset.player);dialog(`${esc(p.name)}的奖赏卡`,`<p class="dialog-desc">还剩${p.prizes.length}张。击倒对手宝可梦后，系统会请你手动选择奖赏卡。</p><div class="view-grid">${p.prizes.map(c=>cardHTML(c,{hidden:true})).join('')}</div>`);return;}
 if(cmd==='discard'){const p=game.p(+el.dataset.player);dialog(`${esc(p.name)} · 弃牌区 ${p.discard.length} 张`,`<div class="choice-grid">${p.discard.map(c=>`<div>${cardHTML(c)}<span class="choice-label">${esc(def(c).name)}</span><p style="font-size:12px;max-width:108px;color:#aabcc6;line-height:1.6">${esc(def(c).text||def(c).ability?.text||'')}</p></div>`).join('')||'<p class="muted">弃牌区为空。</p>'}</div>`);return;}
 if(cmd==='stadiumInfo'){
  const x=game.s.stadium;if(!x)return toast('场上暂无竞技场。');const c=def(x.card),r=pendingChoice?.closed?{ok:false,msg:'正在查看牌桌，请先完成卡牌选择。'}:ruleFor({type:'stadium'});dialog(c.name,`<p class="effect-text">${esc(c.text)}</p>${usableStadium(x.card.key)?`<p class="rule-result">${r.ok?'✓':'⊘'} ${esc(r.msg)}</p>`:''}`,`${usableStadium(x.card.key)?`<button class="primary" data-use-stadium ${r.ok?'':'disabled'}>使用${esc(c.name)}</button> `:''}<button data-close>关闭</button>`);root.querySelector('[data-use-stadium]')?.addEventListener('click',()=>{root.innerHTML='';perform({type:'stadium'});});return;
 }
 if(cmd==='battleHome'){battleHome();return;}
 if(cmd==='exportSave'&&!online){download('宝可梦对局存档.json',JSON.stringify(game.s,null,2),'application/json');return;}
 if(cmd==='concede'&&game.s.phase!=='finished'){if(await confirmDialog('确认认输？',`${game.p().name}认输后，${game.opp().name}将立即获胜，本局对战结束。`))await perform({type:'concede'});return;}
}
const library=createCollectionUI({app,header,cardHTML,esc,toast,dialog,confirmDialog,getCollection:()=>collection,onPage:page=>{screen=page;syncHistory(page);},updateCollection,getPresets:()=>sharedPresets,refreshPresets,updatePreset,getUser:()=>currentUser,refreshCollection,legacyDecks});
const battleAdmin=createBattleAdmin({app,header,confirmDialog,getUser:()=>currentUser,request:accountRequest,onUnauthorized:message=>authUI.signedOut(message)});
app.addEventListener('change',async e=>{const el=e.target.closest('[data-select-deck]');if(!el)return;const d=collection.decks.find(d=>d.id===el.value);if(!d||!validateDeck(d).valid)return;const next=structuredClone(collection);next.selected[+el.dataset.selectDeck]=d.id;if(await updateCollection(next))landing();});
app.addEventListener('click',e=>{for(const m of app.querySelectorAll('.mobile-account-menu[open],.mobile-battle-menu[open]'))if(!m.contains(e.target)||e.target.closest('[data-cmd]'))m.removeAttribute('open');const authEl=e.target.closest('[data-auth]');if(authEl&&['admin','password'].includes(authEl.dataset.auth))syncHistory(authEl.dataset.auth);const libEl=e.target.closest('[data-lib]');if(libEl&&['guide','edit','new'].includes(libEl.dataset.lib))syncHistory('lib:'+libEl.dataset.lib);const el=e.target.closest('[data-cmd]');if(el)handle(el).catch(e=>toast(e.message));});
window.addEventListener('popstate',async e=>{
 if(!currentUser)return;
 const currentView=game.s?'battle':screen;
 if(root.innerHTML&&!pendingChoice){root.innerHTML='';syncHistory(currentView);return;}
 if(game.s&&document.body.dataset.inspectOpen==='true'){selected=null;renderInspector();syncHistory('battle');return;}
 if(game.s){
  if(actionRunning||roomSending||pendingChoice){syncHistory('battle');toast('当前步骤正在结算，请完成后再返回。');return;}
  const target=e.state?.view;
  restoringHistory=true;
  try{
   if(online)leaveRoom();
   cancelHandoff?.();root.innerHTML='';game=new Game();selected=null;actionRunning=false;document.body.dataset.private='false';
   const dest=target&&target!=='battle'?target:defaultScreen();
   if(dest==='catalog'||dest==='myDecks'){screen=dest;library.open(dest==='catalog'?'catalog':'decks');}
   else if(dest==='battleRecords'&&currentUser.role==='admin'){screen='battleRecords';await battleAdmin.show();}
   else{library.reset();setMode(['hub','home','multiplayer','ai'].includes(dest)?(dest==='hub'&&!isMobileViewport()?'home':dest):defaultScreen());landing();if(screen!=='home')refreshRooms();}
  }finally{restoringHistory=false;}
  return;
 }
 if(roomSending||collectionSaving||!await library.canLeave()){syncHistory(currentView);return;}
 const target=e.state?.view||defaultScreen();
 restoringHistory=true;
 try{
  battleAdmin.reset();
  if(online)leaveRoom();
  if(target==='catalog'||target==='myDecks'){screen=target;library.open(target==='catalog'?'catalog':'decks');}
  else if(target==='battleRecords'&&currentUser.role==='admin'){screen='battleRecords';await battleAdmin.show();}
  else{library.reset();setMode(['hub','home','multiplayer','ai'].includes(target)?(target==='hub'&&!isMobileViewport()?'home':target):defaultScreen());landing();if(screen!=='home')refreshRooms();}
 }finally{restoringHistory=false;}
});
const authUI=createAuthUI({app,header,esc,confirmDialog,onBattleRecords:async()=>{screen='battleRecords';syncHistory('battleRecords');await battleAdmin.show();},async canLeave(){if(collectionSaving)return false;if(!await library.canLeave())return false;library.reset();battleAdmin.reset();if(online)leaveRoom();return true;},
 async onLogin(user){
  const [personal,shared]=await Promise.all([accountRequest('collection'),accountRequest('presets')]);
  cancelHandoff?.();pendingChoice=null;actionRunning=false;root.innerHTML='';document.body.dataset.private='false';
  currentUser=user;practiceRecording=null;roomClient.setUser(user.id);setMode(defaultScreen());
  online=null;roomView=null;roomChoiceId=null;clearInitiativeNotice();roomInitiativeTracker.reset();clearTurnNotice();roomTurnTracker.reset();
  game=new Game();selected=null;collection=personal.collection;sharedPresets=shared.presets;
  KEY='pokemon-duel-v1:'+user.id;saved=readPractice(KEY);
  await refreshRooms();if(currentUser?.id===user.id)render();
 },
 onLogout(){cancelHandoff?.();library.reset();battleAdmin.reset();currentUser=null;practiceRecording=null;collection={version:1,decks:[],selected:[null,null]};sharedPresets={decks:[],revision:0};saved=null;roomClient.setUser(null);clearInitiativeNotice();roomInitiativeTracker.reset();clearTurnNotice();roomTurnTracker.reset();online=null;roomView=null;roomChoiceId=null;pendingChoice=null;actionRunning=false;root.innerHTML='';game=new Game();selected=null;document.body.dataset.private='false';delete document.body.dataset.inBattle;}
});
app.innerHTML='<main class="account-page"><p class="auth-feedback" role="status">正在检查登录状态…</p></main>';
authUI.init();
