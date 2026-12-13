// Diagnostics contain classified facts, never raw prompts, replies, URLs or paths.
export class AIModelError extends Error{
 constructor(code,message,details={}){super(message);this.name='AIModelError';this.code=code;this.details=details;}
}
export function backendFailure(text){
 if(/out of memory|not enough.*memory|requires more.*memory|failed to allocate|unable to allocate|insufficient.*memory/i.test(text))return ['backend_memory','模型服务内存不足'];
 if(/model.*not found|model.*does not exist|pull.*model/i.test(text))return ['backend_model_missing','模型服务未找到所配置的模型'];
 if(/context.*(?:exceed|limit|large)|input.*(?:too long|too large)|prompt.*too long/i.test(text))return ['backend_context','模型服务报告输入超过上下文限制'];
 if(/load.*model|loading.*model|runner.*(?:exit|fail|crash)/i.test(text))return ['backend_runner','模型加载或推理进程失败'];
 return ['backend_error','模型服务返回错误'];
}
export function failureDiagnostics(error,{stage='transport',cancelled=false,timedOut=false}={}){
 if(cancelled)return {errorCode:'cancelled',errorStage:stage,errorMessage:'本次调用已取消'};
 if(timedOut)return {errorCode:'timeout',errorStage:stage,errorMessage:'模型响应超时'};
 if(error instanceof AIModelError)return {errorCode:error.code,errorStage:stage,errorMessage:error.message,...error.details};
 const network={ECONNREFUSED:'模型服务拒绝连接',ENOTFOUND:'模型服务地址无法解析',EAI_AGAIN:'模型服务地址暂时无法解析',ECONNRESET:'模型连接被重置',ETIMEDOUT:'模型连接超时',EHOSTUNREACH:'模型服务主机不可达',ENETUNREACH:'模型服务网络不可达',UND_ERR_CONNECT_TIMEOUT:'模型连接超时',UND_ERR_HEADERS_TIMEOUT:'等待模型响应头超时',UND_ERR_SOCKET:'模型连接意外中断'};
 const networkCode=(e,depth=0)=>!e||depth>3?null:network[e.code]?e.code:networkCode(e.cause,depth+1)||(Array.isArray(e.errors)?e.errors.map(e=>networkCode(e,depth+1)).find(Boolean):null),raw=networkCode(error);
 if(network[raw])return {errorCode:'network_error',errorStage:stage,networkCode:raw,errorMessage:network[raw]};
 return {errorCode:'client_error',errorStage:stage,errorMessage:stage==='transport'?'模型请求或响应传输失败':'模型客户端处理失败'};
}
