import {PASSWORD_RULES,passwordError} from './password-policy.js';

export function createAuthUI({app,header,esc,confirmDialog,onLogin,onLogout,canLeave,onBattleRecords=async()=>{}}){
 let user=null,mode='login',busy=false,notice='',name='';
 async function request(route,body){
  const response=await fetch('/api/'+route,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json'},cache:'no-store',...(body===undefined?{}:{body:JSON.stringify(body)})});
  let data;try{data=await response.json();}catch{throw Error('服务尚未支持用户功能，请更新并重启服务。');}
  if(!response.ok){const error=new Error(data.error||'请求未完成。');error.status=response.status;throw error;}return data;
 }
 const field=(label,key,type='text',value='',extra='',strong=false)=>`<label>${label}<input name="${key}" type="${type}" value="${esc(value)}" ${extra} required ${type==='password'?`minlength="${strong?8:6}" maxlength="128" ${strong?'data-strong-password aria-describedby="password-requirements"':''}`:'minlength="3" maxlength="32"'}></label>`;
 function passwordHints(value=''){return `<div class="password-requirements" id="password-requirements"><p>新密码要求</p><ul>${PASSWORD_RULES.map(rule=>`<li class="${rule.test(value)?'met':''}"><span aria-hidden="true">${rule.test(value)?'✓':'○'}</span> ${esc(rule.label)}</li>`).join('')}</ul></div>`;}
 function form(){const change=mode==='password',register=mode==='register';return `<form data-auth-form="${mode}"><h2>${change?'修改密码':register?'注册账号':'欢迎回来'}</h2><p class="auth-desc">${change?'验证原用户名和密码后，设置新密码。':register?'提交申请后，由管理员审核开通。':'登录你的账号，继续组卡与对战。'}</p>${field('用户名','username','text',user?.username||name,`autocomplete="username" ${user?'readonly':''}`)}${field(change?'原密码':'密码','password','password','','autocomplete="'+(register?'new-password':'current-password')+'"',register)}${register?passwordHints():''}${change?field('新密码','newPassword','password','','autocomplete="new-password"',true)+passwordHints()+field('确认新密码','confirmPassword','password','','autocomplete="new-password"'):''}<p class="auth-feedback" role="status">${esc(notice)}</p><button type="submit" class="primary">${change?'确认修改密码':register?'提交注册申请':'登录'}</button>${!register&&!change?'<button type="button" class="quiet auth-link" data-auth="password">修改密码</button>':''}</form>`;}
 function page(next='login',message=''){mode=next;notice=message;app.innerHTML=user?header()+`<main class="account-page"><div class="account-heading"><div class="eyebrow">MY ACCOUNT</div><h1>账号设置</h1><p>${esc(user.username)} · ${user.role==='admin'?'管理员':'普通用户'}</p></div><section class="auth-card">${form()}</section></main>`:`<main class="auth-layout"><section class="auth-intro"><div class="auth-brand"><span class="ball"></span><strong>宝可梦对战</strong></div><div class="eyebrow">POKÉMON CARD BATTLE</div><h1>下一场对战，<br>从这里开始。</h1><p>收藏你的组合，遇见新的对手。<br>登录后进入练习、卡牌商场与双人对战。</p><div class="auth-emblem" aria-hidden="true"><span class="ball"></span></div></section><section class="auth-card"><nav class="auth-tabs" aria-label="账号入口"><button data-auth="login" class="${mode==='login'?'active':''}">登录</button><button data-auth="register" class="${mode==='register'?'active':''}">注册</button></nav>${form()}${mode==='password'?'<button class="quiet auth-link" data-auth="login">返回登录</button>':''}</section></main>`;}
 function feedback(message){const el=app.querySelector('.auth-feedback');if(el)el.textContent=message;}
 async function signedOut(message=''){user=null;onLogout();page('login',message);}
 async function refresh(){if(!user)return;const expected=user.id;try{const data=await request('auth/me');if(user?.id!==expected)return;if(!data.user)await signedOut(data.message||'登录已失效，请重新登录。');else if(data.user.id!==expected){user=data.user;try{await onLogin(user);}catch(e){await signedOut(e.message);}}}catch{}}
 const statuses={pending:'待审核',approved:'已通过',rejected:'已拒绝',disabled:'已禁用'};
 function userRows(users,pending){return users.map(u=>`<tr><td><strong>${esc(u.username)}</strong>${u.role==='admin'?'<small>管理员</small>':''}</td><td><span class="account-status ${u.status}">${statuses[u.status]}</span></td><td>${esc(new Date(u.createdAt).toLocaleString('zh-CN'))}</td><td class="user-actions">${pending?`<button class="small primary" data-auth="approve" data-id="${esc(u.id)}">通过</button><button class="small quiet" data-auth="reject" data-id="${esc(u.id)}">拒绝</button>`:u.role==='user'?`<button class="small quiet" data-auth="reset" data-id="${esc(u.id)}" data-name="${esc(u.username)}">重置密码</button>${['approved','disabled'].includes(u.status)?`<button class="small ${u.status==='disabled'?'primary':'quiet danger'}" data-auth="${u.status==='disabled'?'enable':'disable'}" data-id="${esc(u.id)}" data-name="${esc(u.username)}">${u.status==='disabled'?'启用账号':'禁用账号'}</button>`:''}`:'—'}</td></tr>`).join('');}
 function table(users,pending){return users.length?`<div class="users-table-wrap"><table class="users-table"><thead><tr><th>用户名</th><th>状态</th><th>注册时间</th><th>操作</th></tr></thead><tbody>${userRows(users,pending)}</tbody></table></div>`:`<p class="users-empty">${pending?'暂无待审核的注册申请。':'暂无用户。'}</p>`;}
 async function admin(message=''){
  if(user?.role!=='admin')return;
  app.innerHTML=header()+`<main class="account-page admin-page"><nav class="admin-switch" aria-label="管理功能"><button class="active" data-auth="admin" aria-current="page">用户管理</button><button class="quiet" data-auth="battles">对战记录管理</button></nav><div class="account-heading"><div><div class="eyebrow">USER MANAGEMENT</div><h1>用户管理</h1><p>审核注册申请，禁用或启用账号，重置用户密码。</p></div><button class="quiet" data-auth="admin">刷新列表</button></div><p class="auth-feedback" role="status">${esc(message||'正在读取用户列表…')}</p><div id="users-content"></div></main>`;
  try{const {users}=await request('admin/users');if(!app.querySelector('#users-content'))return;const pending=users.filter(u=>u.status==='pending');app.querySelector('#users-content').innerHTML=`<section class="users-section"><h2>待审核申请 <span>${pending.length}</span></h2>${table(pending,true)}</section><section class="users-section"><h2>用户列表 <span>${users.length}</span></h2>${table(users,false)}</section>`;feedback(message);}catch(e){if(e.status===401)return signedOut(e.message);feedback(e.message);}
 }
 app.addEventListener('input',e=>{if(!e.target.matches('[data-strong-password]'))return;const hints=app.querySelector('#password-requirements');if(hints)hints.outerHTML=passwordHints(e.target.value);});
 app.addEventListener('submit',async e=>{
  const form=e.target.closest('[data-auth-form]');if(!form)return;e.preventDefault();if(busy)return;busy=true;const button=form.querySelector('[type="submit"]');button.disabled=true;
  try{const values=Object.fromEntries(new FormData(form));name=values.username;
   if(mode==='login'){const data=await request('auth/login',values);user=data.user;try{await onLogin(user);}catch(e){user=null;onLogout();throw e;}}
   else if(mode==='register'){const error=passwordError(values.password);if(error)throw Error(error);const data=await request('auth/register',values);page('login',data.message);}
   else{const error=passwordError(values.newPassword);if(error)throw Error(error);if(values.newPassword!==values.confirmPassword)throw Error('两次输入的新密码不一致。');const data=await request('auth/password',values);await signedOut(data.message);}
  }catch(e){feedback(e.message);}finally{busy=false;if(button.isConnected)button.disabled=false;}
 });
 app.addEventListener('click',async e=>{
  const el=e.target.closest('[data-auth]');if(!el||busy)return;
  const cmd=el.dataset.auth;
  if(!['approve','reject','reset','disable','enable'].includes(cmd)&&!await canLeave())return;
  busy=true;
  try{
   if(cmd==='logout'){await request('auth/logout',{});await signedOut();}
   else if(cmd==='admin')await admin();
   else if(cmd==='battles'&&user?.role==='admin')await onBattleRecords();
   else if(['login','register','password'].includes(cmd))page(cmd);
   else if(cmd==='approve'||cmd==='reject'){if(cmd==='reject'&&!await confirmDialog('拒绝这次注册申请？','该用户将无法登录。'))return;await request(`admin/users/${el.dataset.id}/review`,{status:cmd==='approve'?'approved':'rejected'});await admin(cmd==='approve'?'审核已通过，该用户现在可以登录。':'已拒绝注册申请。');}
   else if(cmd==='disable'||cmd==='enable'){const disabled=cmd==='disable';if(!await confirmDialog(`${disabled?'禁用':'启用'}「${el.dataset.name}」的账号？`,disabled?'该用户将无法登录，现有登录会话会失效，个人卡组仍保留。':'该用户可以重新登录，原有登录会话不会恢复。'))return;const data=await request(`admin/users/${el.dataset.id}/disabled`,{disabled});await admin(data.message);}
   else if(cmd==='reset'){if(!await confirmDialog(`重置「${el.dataset.name}」的密码？`,'密码将设为111111，该用户现有登录会话会失效。'))return;const data=await request(`admin/users/${el.dataset.id}/reset`,{});await admin(data.message);}
  }catch(e){if(e.status===401)await signedOut(e.message);else feedback(e.message);}finally{busy=false;}
 });
 window.addEventListener('focus',refresh);setInterval(refresh,10000);
 return {page,admin,signedOut,async init(){try{const data=await request('auth/me');if(data.user){user=data.user;try{await onLogin(user);}catch(e){user=null;onLogout();throw e;}}else page('login',data.message||'');}catch(e){user=null;onLogout();page('login',e.message);}}};
}
