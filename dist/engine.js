import {CARDS as C,DECKS,TYPES} from './data.js';
import {validateDeck} from './decks.js';
import {DeckKnowledge} from './deck-knowledge.js';
export class RuleError extends Error{}
export class ActionCancelled extends RuleError{}
export const CHOICE_BACK=Symbol('choice-back');
const assert=(ok,msg)=>{if(!ok)throw new RuleError(msg);};
export const def=card=>C[card.key];
export const top=mon=>def(mon.stack.at(-1));
export const inPlay=p=>[p.active,...p.bench].filter(Boolean);
export const energyPaymentValid=(options,ids,cost)=>{const units=ids.map(id=>options.find(o=>o.id===id)?.energyUnits||0),total=units.reduce((a,b)=>a+b,0);return total>=cost&&units.every(n=>total-n<cost);};
const remove=(arr,id)=>{const i=arr.findIndex(x=>x.id===id);assert(i>=0,'目标已不存在。');return arr.splice(i,1)[0];};
export const usableStadium=key=>['artazon','spikemuth','levincia','nightAcademy','townStore','grandTree'].includes(key);
export const manualAbility=effect=>['quick','attract','adrena','flip','groove','recon','coinBonus','metalSignal','restart','tandem','cursedBlast','psychicEmbrace','trade','tealDance','fanCall','squawk','transformStart','hyperBlower','subjugatingChains','happySwitch','runDraw','overvolt','toxicPowder','teleportBack'].includes(effect);
export class Game{
 constructor(state=null,rng=null){this.s=state;this.rng=rng||(()=>{const a=new Uint32Array(1);crypto.getRandomValues(a);return a[0]/4294967296;});this.busy=false;this.deckKnowledge=new DeckKnowledge();}
 // A choice may cancel staging, but cannot undo revealed information or resolved effects.
 commitAction(){if(this.pendingAction)this.pendingAction.canCancel=false;}
 random(){this.commitAction();return this.rng();}
 shuffle(a){this.commitAction();const seat=this.s?.players.findIndex(p=>p.deck===a);if(seat>=0)this.deckKnowledge.shuffle(seat,this.s.turn);for(let i=a.length-1;i>0;i--){const j=Math.floor(this.rng()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
 takeFromDeck(p,id){const card=remove(p.deck,id);this.deckKnowledge.remove(this.s.players.indexOf(p),id);return card;}
 log(text){this.s.logs.push({turn:this.s.turn,text});}
 makeMon(card){return {id:card.id,stack:[card],energies:[],tool:null,damage:0,born:this.s.turn,evolved:-1,used:-1,status:null};}
 newGame(first,decks=DECKS.slice(0,2)){
  this.deckKnowledge=new DeckKnowledge();
  assert(first===0||first===1,'先攻玩家无效。');assert(Array.isArray(decks)&&decks.length===2,'请选择双方卡组。');
  for(const d of decks){const result=validateDeck(d);assert(result.valid,result.errors.join(' '));}
  this.s={version:1,phase:'setup',turn:0,first,current:0,setupDone:[false,false],stadium:null,winner:null,reason:'',logs:[],players:decks.map((d,p)=>{
   let n=0;const deck=Object.entries(d.list).flatMap(([key,count])=>Array.from({length:count},()=>({key,id:`${p}-${n++}`})));
   return {name:d.name,deckList:structuredClone(d.list),deckId:d.id||null,deck:this.shuffle(deck),hand:[],discard:[],prizes:[],active:null,bench:[],turns:0,mulligans:0,flags:{},lastKO:false,lastDamageKO:false,koNow:false,damageKoNow:false};
  })};
  for(const p of this.s.players){let attempts=0;do{if(p.hand.length){this.log(`${p.name}公开无基础宝可梦的起手牌：${p.hand.map(c=>def(c).name).join('、')}。`);p.deck.push(...p.hand.splice(0));this.shuffle(p.deck);p.mulligans++;}p.hand.push(...p.deck.splice(0,7));assert(++attempts<1000,'重抽次数异常，请重新开局。');}while(!p.hand.some(c=>def(c).kind==='pokemon'&&def(c).stage===0));}
  this.log(`随机洗牌完成。${decks[first].name}先攻。双方抽取7张起手牌。`);
  this.s.players.forEach(p=>{if(p.mulligans)this.log(`${p.name}因无基础宝可梦重抽${p.mulligans}次。`);});
  return this.s;
 }
 p(i=this.s.current){return this.s.players[i];} opp(){return this.p(1-this.s.current);}
 benchLimit(p=this.p()){return this.s.stadium?.card.key==='areaZero'&&inPlay(p).some(m=>top(m).tera)?8:5;}
 fieldBasicEnergies(p=this.p()){return inPlay(p).flatMap(mon=>mon.energies.filter(card=>def(card).kind==='energy'&&def(card).basic).map(card=>({card,mon})));}
 async enforceBenchLimits(choose,first=this.s.current){
  for(const i of [first,1-first]){const p=this.p(i),limit=this.benchLimit(p),excess=p.bench.length-limit;if(excess<=0)continue;this.commitAction();const ids=await this.pick(choose,`零之大空洞：选择${excess}只备战宝可梦弃掉，保留${limit}只（不算昏厥）`,p.bench.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),excess,excess,i);for(const id of ids){const m=remove(p.bench,id);p.discard.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));this.log(`零之大空洞：${p.name}弃掉备战${top(m).name}及其附着卡牌，不拿取奖赏卡。`);}}
 }
 draw(p,n,required=false){this.commitAction();if(required&&!p.deck.length){this.finish(this.s.players.indexOf(p)^1,'对手在回合开始时无法抽牌');return 0;}const cards=p.deck.splice(0,n);this.deckKnowledge.consume(this.s.players.indexOf(p),cards.length,this.s.turn);p.hand.push(...cards);return cards.length;}
 finish(winner,reason){this.s.phase='finished';this.s.winner=winner;this.s.reason=reason;this.log(`${this.p(winner).name}获胜：${reason}。`);}
 mon(id,owner=this.s.current){const m=inPlay(this.p(owner)).find(x=>x.id===id);assert(m,'请选择场上的宝可梦。');return m;}
 canEvolve(m,c){const before=top(m),next=def(c),matches=next.from===before.name||(this.abilityEffect(m)==='rainbowDNA'&&next.ex&&next.from==='伊布');return matches&&((this.abilityEffect(m)==='boostEvolution'&&m===this.p().active)||(this.p().turns>1&&m.born<this.s.turn&&m.evolved<this.s.turn));}
 canCandy(m,c){return this.p().turns>1&&m.born<this.s.turn&&m.evolved<this.s.turn&&top(m).stage===0&&def(c).stage===2&&(def(c).basicFrom===top(m).name||Object.values(C).some(mid=>mid.kind==='pokemon'&&mid.stage===1&&mid.from===top(m).name&&mid.name===def(c).from));}
 energyProfile(m,card){
  if(card.key==='prismEnergy')return {type:top(m).stage===0?'*':'C',count:1};
  if(card.key==='legacyEnergy')return {type:'*',count:1};
  if(card.key==='neoUpper')return top(m).stage===2?{type:'*',count:2}:{type:'C',count:1};
  if(card.key==='reversal'){const owner=this.owner(m),boost=owner>=0&&top(m).stage>0&&!top(m).ex&&this.p(owner).prizes.length>this.p(1-owner).prizes.length;return boost?{type:'*',count:3}:{type:'C',count:1};}
  if(card.key==='luminous')return {type:m.energies.some(e=>e.id!==card.id&&!def(e).basic)?'C':'*',count:1};
  return {type:def(card).energy,count:1};
 }
 energyPool(m){return m.energies.flatMap(e=>{const x=this.energyProfile(m,e);return Array(x.count).fill(x.type);});}
 energyCount(m){return this.energyPool(m).length;}
 psychicEmbraceTargets(){return inPlay(this.p()).filter(m=>top(m).type==='P'&&m.damage+20<this.maxHP(m));}
 provides(m,type){return this.energyPool(m).some(t=>t===type||t==='*');}
 energyOK(m,cost){const pool=this.energyPool(m);for(const t of [...cost].filter(t=>t!=='C')){let i=pool.indexOf(t);if(i<0)i=pool.indexOf('*');if(i<0)return false;pool.splice(i,1);}return pool.length>=[...cost].filter(t=>t==='C').length;}
 toolAttack(m){return {tm:{name:'进化',cost:'C',effect:'tm',damage:0},tmTurbo:{name:'能量涡轮',cost:'C',effect:'turbo',damage:0},tmDevo:{name:'退化',cost:'C',effect:'devo',damage:0}}[this.toolKey(m)]||null;}
 attackCosts(m,a){
  if(a.effect==='gutsSwing'&&(m.status||m.burned||m.poisoned))return [''];
  const owner=this.owner(m),originalCost=a.effect==='bloodmoon'&&this.abilityEffect(m)==='seasoned'?'C'.repeat(Math.max(0,a.cost.length-(6-this.p(1-(owner<0?this.s.current:owner)).prizes.length))):a.cost;let cost=originalCost;if(this.s.stadium?.card.key==='leagueHQ'&&top(m).stage===0)cost+='C';if(this.toolKey(m)==='counterGain'&&owner>=0&&this.p(owner).prizes.length>this.p(1-owner).prizes.length)cost=cost.replace('C','');return this.toolKey(m)==='sparklingCrystal'&&top(m).tera&&cost.length?[...new Set([...cost].map((_,i)=>cost.slice(0,i)+cost.slice(i+1)))]:[cost];}
 attackCost(m,a){const costs=this.attackCosts(m,a);return costs.find(cost=>this.energyOK(m,cost))??costs[0];}
 clearAttackEffects(m){delete m.attackBlockedTurn;delete m.attackBlockedReason;delete m.retreatBlockedTurn;delete m.damageReductionTurn;delete m.crownOpalTurn;delete m.charmReductionTurn;}
 toolKey(m){return this.s.stadium?.card.key==='jamming'?null:m.tool?.key;}
 owner(m){return this.s.players.findIndex(p=>inPlay(p).some(x=>x.id===m.id));}
 // Printed card text stays intact; continuous suppression is derived from the current field.
 abilityEffect(m){if(!m)return null;if(this.s.stadium?.card.key==='watchtower'&&top(m).type==='C')return null;if(!top(m).future&&(top(m).ex||top(m).ruleBox)&&this.s.players.some(p=>p.active&&top(p.active).ability?.effect==='initialization'&&(this.p(1-this.owner(p.active)).active?top(this.p(1-this.owner(p.active)).active).ability?.effect:null)!=='midnightFlutter'))return null;const effect=top(m).ability?.effect,owner=this.owner(m),opposing=owner>=0?this.p(1-owner).active:null;return owner>=0&&this.p(owner).active===m&&opposing&&top(opposing).ability?.effect==='midnightFlutter'&&effect!=='midnightFlutter'?null:effect;}
 maxHP(m){return top(m).hp+(top(m).stage===0&&this.toolKey(m)==='braveryCharm'?50:0)+(this.toolKey(m)==='heroCape'||this.toolKey(m)==='luxuriousCape'&&!top(m).ex&&!top(m).ruleBox?100:0)+(this.toolKey(m)==='ancientBooster'&&top(m).ancient?60:0)-(top(m).stage===2&&this.s.stadium?.card.key==='gravityMountain'?30:0);}
 weakness(m){const owner=this.owner(m);return top(m).type==='N'&&owner>=0&&inPlay(this.p(1-owner)).some(x=>this.abilityEffect(x)==='fairyZone')?'P':top(m).weak;}
 retreatCost(m){const p=this.p(this.owner(m)<0?this.s.current:this.owner(m)),tool=this.toolKey(m);if((top(m).n&&this.s.stadium?.card.key==='nCastle')||(top(m).stage===0&&inPlay(p).some(x=>this.abilityEffect(x)==='skyline'))||(top(m).future&&tool==='futureBooster')||(tool==='rescueBoard'&&this.maxHP(m)-m.damage<=30))return 0;const gems=this.s.players.filter(q=>q.active&&this.toolKey(q.active)==='gravityGem').length;
  const beach=this.s.stadium?.card.key==='beachCourt'&&top(m).stage===0?1:0;
  return Math.max(0,top(m).retreat+gems-beach-(tool==='balloon'?2:tool==='rescueBoard'?1:0));}
 nightOptions(){return this.p().bench.filter(m=>top(m).n).flatMap(m=>top(m).attacks.map((a,index)=>({...a,id:`${m.id}/${index}`,sourceId:m.id,sourceName:top(m).name}))).filter(a=>!['nightJoker','copy'].includes(a.effect));}
 nightChoices(){return this.nightOptions().map(a=>{const m=this.mon(a.sourceId);return {id:a.id,card:m.stack.at(-1),mon:m,field:{owner:this.s.current,zone:'bench',slot:this.p().bench.indexOf(m)+1},label:`${a.sourceName} · ${a.name}`,hint:`${a.name} ${a.damageText||'—'} · 借用后以使用者自身计算伤害和效果`};});}
 copyOptions(){return top(this.opp().active).attacks.map((a,index)=>({...a,index})).filter(a=>a.effect!=='copy'&&(a.effect!=='nightJoker'||this.nightOptions().length));}
 attackFor(index,copyIndex=null,nightId=null){const m=this.p().active;let a=index===99?this.toolAttack(m):top(m).attacks[index];if(a?.effect==='copy'&&copyIndex!==null)a=top(this.opp().active).attacks[copyIndex];if(a?.effect==='nightJoker'&&nightId!==null)a=this.nightOptions().find(x=>x.id===nightId);return a;}
 sphereProtect(m){return this.s.players.some(p=>p.bench.includes(m)&&inPlay(p).some(x=>this.abilityEffect(x)==='sphere'));}
 protectedEffect(m){return this.abilityEffect(m)==='veil'||m.energies.some(e=>e.key==='mist')||this.sphereProtect(m);}
 stadiumProtect(m){if(this.toolKey(m)==='ancientBooster'&&top(m).ancient)return true;return this.s.stadium?.card.key==='grounds'&&m.energies.length>0;}
 clearConditions(){for(const p of this.s.players)for(const m of inPlay(p)){if(this.toolKey(m)==='ancientBooster'&&top(m).ancient){m.status=null;m.burned=false;m.poisoned=false;}if(this.stadiumProtect(m)){m.status=null;m.burned=false;m.poisoned=false;}if(this.abilityEffect(m)==='insomnia'&&m.status==='asleep')m.status=null;}}
 switchTo(p,id){const m=remove(p.bench,id);if(p.active){p.active.status=null;p.active.burned=false;p.active.poisoned=false;this.clearAttackEffects(p.active);p.bench.push(p.active);}p.active=m;this.log(`${p.name}的${top(m).name}进入战斗场。`);}
 evolve(m,card){this.commitAction();m.stack.push(card);m.evolved=this.s.turn;m.status=null;m.burned=false;m.poisoned=false;this.clearAttackEffects(m);this.log(`${this.p().name}将${def(card).name}进化登场。`);}
 options(cards){return cards.map(card=>({id:card.id,card,label:def(card).name}));}
 async pick(choose,title,options,min=1,max=1,owner=this.s.current,extra={}){
  // Locate actual field targets centrally, including custom attack/ability selectors.
  options=options.map(option=>{for(const [i,p] of this.s.players.entries()){
   const m=inPlay(p).find(m=>m.id===option.id);if(m)return {...option,mon:option.mon||m,field:{owner:i,zone:m===p.active?'active':'bench',slot:m===p.active?0:p.bench.indexOf(m)+1}};
  }return option;});
  if(extra.hidden||extra.view||options.some(o=>o.card&&this.s.players.some(p=>p.deck.some(c=>c.id===o.card.id))))this.commitAction();
  assert(options.length>=min,'没有满足规则的目标。');const canCancel=!!this.pendingAction?.canCancel;let ids;
  do{ids=await choose({title,options,min,max:Math.min(max,options.length),owner,...extra,canCancel});
   if(ids===null&&canCancel)throw new ActionCancelled('已取消本次操作，卡牌与使用次数均未消耗。');
  }while(ids===null); // Mandatory resolution stays pending if a client requests cancellation.
  if(ids===CHOICE_BACK&&extra.backLabel)return CHOICE_BACK;
  assert(Array.isArray(ids)&&ids.length>=min&&ids.length<=Math.min(max,options.length)&&new Set(ids).size===ids.length&&ids.every(id=>options.some(o=>o.id===id)),'选择数量或目标不符合规则。');if(extra.energyCost!==undefined)assert(energyPaymentValid(options,ids,extra.energyCost),'请选择足够支付撤退费用的能量，不要多弃能量。');return ids;
 }
 async pickCards(choose,title,cards,min=1,max=1,owner=this.s.current,extra={}){const ids=await this.pick(choose,title,this.options(cards),min,max,owner,extra);return ids.map(id=>cards.find(c=>c.id===id));}
 async pickMon(choose,title,mons,owner=this.s.current){return (await this.pick(choose,title,mons.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),1,1,owner))[0];}
 async search(choose,title,filter,max=1,toBench=false,required=false,reveal=true){this.commitAction();const p=this.p();const cards=await this.pickCards(choose,title,p.deck.filter(filter),required?1:0,toBench?Math.min(max,this.benchLimit(p)-p.bench.length):max);for(const c of cards){this.takeFromDeck(p,c.id);if(toBench)p.bench.push(this.makeMon(c));else p.hand.push(c);}this.shuffle(p.deck);this.log(`${p.name}检索${cards.length?(reveal?cards.map(c=>def(c).name).join('、'):`${cards.length}张卡牌（无需向对手展示）`):'未选取卡牌'}${toBench&&cards.length?'，从牌库直接放入备战区（不经过手牌）':''}，并洗牌。`);if(toBench&&cards.some(c=>def(c).ability?.effect==='entry'))this.log('飞身入场未触发：摔角鹰人由牌库直接进入备战区，该特性需要从手牌使出。');return cards;}
 checkSetup(action,owner=this.s.current){
  const s=this.s,p=this.p(owner);assert(s.phase==='setup','当前不是准备阶段。');
  assert(!s.setupDone[owner],'你已准备完成，请等待对方。');
  assert(['play','ready','setupReturn'].includes(action.type),'准备阶段只能放置基础宝可梦。');
  if(action.type==='ready'){assert(p.active,'必须选择1只基础宝可梦作为战斗宝可梦。');return;}
  if(action.type==='setupReturn'){this.mon(action.id,owner);return;}
  const c=p.hand.find(c=>c.id===action.id);assert(c&&def(c).kind==='pokemon'&&def(c).stage===0,'开局只能放置基础宝可梦。');assert(!p.active||p.bench.length<this.benchLimit(p),'备战区已满。');
 }
 // Preparation edits affect only this player's zones; they do not claim the turn.
 setupAction(a,owner=this.s.current){
  this.checkSetup(a,owner);const p=this.p(owner);
  if(a.type==='ready'){this.s.setupDone[owner]=true;return;}
  if(a.type==='setupReturn'){const m=this.mon(a.id,owner);if(m===p.active)p.active=null;else remove(p.bench,m.id);p.hand.push(...m.stack);return;}
  const m=this.makeMon(remove(p.hand,a.id));m.born=-1;if(!p.active)p.active=m;else p.bench.push(m);
 }
 check(action){
  const s=this.s;assert(s&&s.phase!=='finished','对局尚未开始或已结束。');const p=this.p(),o=this.opp();
  if(action.type==='concede'){assert(['setup','play'].includes(s.phase),'当前无法认输。');return;}
  if(s.phase==='setup')return this.checkSetup(action,s.current);
  assert(s.phase==='play','当前无法执行这个操作。');assert(p.active,'请先补上战斗宝可梦。');
  if(p.flags.combo){assert(['attack','end'].includes(action.type),'已进入连续攻击结算，只能再次攻击或结束回合。');}
  if(action.type==='end')return;
  if(action.type==='retreat'){assert(!p.flags.retreated,'每回合只能撤退1次。');assert(p.active.retreatBlockedTurn!==s.turn,'受到穷追不舍影响，这只宝可梦本回合无法撤退。');assert(!['asleep','paralyzed'].includes(p.active.status),'睡眠或麻痹时不能撤退。');assert(p.bench.length,'备战区没有可交换的宝可梦。');assert(this.energyCount(p.active)>=this.retreatCost(p.active),'附着能量不足以支付撤退费用。');return;}
  if(action.type==='stadium'){assert(usableStadium(s.stadium?.card.key),'场上没有可以主动使用的竞技场。');assert(s.stadium.usedTurn!==s.turn,'本回合已经使用过这张竞技场。');if(s.stadium.card.key==='nightAcademy'){assert(p.hand.length,'没有可放回的手牌。');return;}
   if(s.stadium.card.key==='grandTree')assert(this.treeTargets().length,'需要己方首回合后，且已在场至少一回合的基础宝可梦。');
   if(s.stadium.card.key==='levincia')assert(p.discard.some(c=>def(c).basic&&def(c).energy==='L'),'弃牌区没有基本雷能量。');else assert(p.deck.length,'牌库为空。');if(s.stadium.card.key==='artazon')assert(p.bench.length<this.benchLimit(p),'备战区已满。');return;}
  if(action.type==='ability'){
   const m=this.mon(action.id),e=this.abilityEffect(m);assert(top(m).ability,'这只宝可梦没有特性。');assert(e,'暗夜振翼生效，这只战斗宝可梦的特性已被消除。');assert(e==='psychicEmbrace'||m.used!==s.turn,'这只宝可梦本回合已经使用过此特性。');
   assert(manualAbility(e),'这是自动生效或登场时使用的特性，无需在此手动发动。');
   if(e==='happySwitch')assert(inPlay(p).length>1&&this.fieldBasicEnergies(p).length,'需要基本能量及另一只己方宝可梦。');
   if(e==='runDraw')assert(p.deck.length,'牌库为空，无法抽牌。');
   if(e==='teleportBack')assert(m===p.active,'传送者只能在战斗场使用。');
   if(e==='toxicPowder')assert(this.toolKey(m)==='ancientBooster','需要有效的驱劲能量 古代。');
   if(e==='overvolt')assert(!s.players.some(q=>inPlay(q).some(x=>this.abilityEffect(x)==='damp')),'湿气阻止自身昏厥特性。');
   if(e==='hyperBlower')assert(p.bench.includes(m)&&o.bench.length,'强力吹风机需要铁包袱在备战区，且对手有备战宝可梦。');
   if(e==='subjugatingChains'){assert(!p.flags.subjugatingChains,'支配锁链每回合同名特性最多使用1次。');assert(p.bench.some(x=>top(x).type==='D'&&top(x).name!=='桃歹郎ex'),'没有可换入战斗场的恶属性备战宝可梦（不能选择桃歹郎ex）。');}
   if(e==='tealDance')assert(p.hand.some(c=>def(c).basic&&def(c).energy==='G'),'碧草之舞需要手牌中有基本草能量。');
   if(e==='fanCall')assert(p.turns===1&&!p.flags.fanCall&&p.deck.length,'风扇呼唤仅自己的第一个回合可用，且同名特性每回合限1次。');
   if(e==='squawk')assert(p.turns===1&&!p.flags.squawk&&(p.hand.length||p.deck.length),'英武重抽仅自己的第一个回合可用，且同名特性每回合限1次。');
   if(e==='transformStart')assert(p.turns===1&&p.active===m&&p.deck.length,'变身启动仅自己的第一个回合、百变怪在战斗场且牌库非空时可用。');
   if(e==='trade')assert(p.hand.length&&p.deck.length,'交易需要至少1张手牌可弃，且牌库不能空。');
   if(e==='psychicEmbrace'){assert(p.discard.some(c=>def(c).basic&&def(c).energy==='P'),'弃牌区没有基本超能量。');assert(this.psychicEmbraceTargets().length,'没有可附能的超宝可梦：放置2个伤害指示物后必须仍有HP。');}
   if(e==='cursedBlast')assert(!s.players.some(p=>inPlay(p).some(m=>this.abilityEffect(m)==='damp')),'湿气生效，双方会令自身昏厥的特性均无法使用。');
   if(e==='restart')assert(p.hand.length<3&&p.deck.length,'再起动需要手牌少于3张，且牌库不能空。');
   if(e==='tandem')assert(p.bench.length<this.benchLimit(p)&&p.deck.length,'备战区已满或牌库为空，不能使用串联装置。');
   if(['coinBonus','metalSignal'].includes(e))assert(p.deck.length,'牌库为空，无法使用此特性。');
   if(e==='recon')assert(p.deck.length,'牌库为空，无法使用侦察指令。');
   if(e==='quick')assert(!p.flags.quick&&p.deck.length,'音速搜索每回合最多1次，且牌库不能空。');
   if(e==='attract')assert(p.active===m&&p.deck.length,'揽客必须在战斗场使用，且牌库不能空。');
   if(e==='adrena')assert(this.provides(m,'D')&&inPlay(p).some(x=>x.damage>0),'需要为愿增猿附着恶能量，且己方场上必须有伤害指示物。');
   if(e==='flip')assert(p.lastKO&&!p.flags.flip&&p.deck.length,'仅上个对手回合己方有宝可梦昏厥时可用，且每回合最多1次。');
   if(e==='groove')assert(this.abilityEffect(p.active)==='festival'&&p.deck.length,'战斗宝可梦必须拥有祭典乐舞特性，且牌库不能空。');return;
  }
  if(action.type==='attack'){
   if(action.id)assert(p.active.id===action.id,'这只宝可梦在备战区，只有战斗场的宝可梦可以使用招式。');
   assert(!(p.turns===1&&s.current===s.first),'先攻玩家的第一个回合不能攻击。');assert(!['asleep','paralyzed'].includes(p.active.status),'睡眠或麻痹时无法攻击。');
   assert(p.active.attackBlockedTurn!==s.turn,`受到${p.active.attackBlockedReason||'血月'}的效果影响，这只宝可梦本回合无法使用招式。`);
   if(action.index===99&&['tm','tmTurbo','tmDevo'].includes(p.active.tool?.key))assert(this.toolAttack(p.active),'阻碍之塔在场，招式学习器的效果被消除，无法使用招式。');
   const a=action.index===99?this.toolAttack(p.active):top(p.active).attacks[action.index];assert(a,'没有这个招式。');assert(!p.flags.combo||action.index!==99,'祭典乐舞只允许连续使用宝可梦自身的招式。');assert(this.energyOK(p.active,this.attackCost(p.active,a)),'能量不足，或能量属性不符合招式需求。');if(a.effect==='turbo')assert(p.bench.length,'能量涡轮需要至少1只备战宝可梦。');if(a.effect==='devo')assert(inPlay(o).some(m=>m.stack.length>1),'对手场上没有已进化的宝可梦。');
   if(a.effect==='angelite')assert(p.angeliteBlockedTurn!==s.turn,'下个自己的回合不能使用天使之石。');
   if(a.effect==='copy')assert(this.copyOptions().length,'对方战斗宝可梦没有可复制的招式（不能再次选择复制招式）。');
   if(action.copyIndex!==undefined)assert(a.effect==='copy'&&Number.isInteger(action.copyIndex)&&this.copyOptions().some(x=>x.index===action.copyIndex),'请选择对手战斗宝可梦所拥有的可复制招式。');
   const effective=this.attackFor(action.index,action.copyIndex??null);if(effective?.effect==='nightJoker')assert(this.nightOptions().length,'备战区没有可借用招式的N的宝可梦。');
   if(action.nightId!==undefined)assert(effective?.effect==='nightJoker'&&typeof action.nightId==='string'&&this.nightOptions().some(x=>x.id===action.nightId),'请选择自己备战区N的宝可梦的招式。');
   const resolved=this.attackFor(action.index,action.copyIndex??null,action.nightId??null);if(resolved?.effect==='unifiedBeatdown')assert(!(p.turns===1&&s.current!==s.first),'同盟打击在后攻玩家的第一个回合无法使用。');
   if(action.energyIds!==undefined){const effect=this.attackFor(action.index,action.copyIndex??null,action.nightId??null)?.effect,eligible=effect==='bellowingThunder'?this.fieldBasicEnergies(p).map(x=>x.card):effect==='makeRain'?p.hand.filter(c=>def(c).basic):[];assert(['makeRain','bellowingThunder'].includes(effect)&&Array.isArray(action.energyIds)&&new Set(action.energyIds).size===action.energyIds.length&&action.energyIds.every(id=>eligible.some(c=>c.id===id)),'只能选择招式指定区域的基本能量，且不能重复选择。');}return;
  }
  assert(action.type==='play','不支持的操作。');const card=p.hand.find(c=>c.id===action.id);assert(card,'该卡不在当前玩家手牌中。');const c=def(card),key=c.key;
  if(c.ace)assert(!inPlay(o).some(m=>this.abilityEffect(m)==='aceCancel'&&m.tool),'对手盖诺赛克特的ACE消除器生效，不能从手牌使出ACE SPEC。');
  if(['item','tool'].includes(c.kind))assert(this.abilityEffect(o.active)!=='seaCurse','海之咒术生效，不能从手牌使出物品或附着宝可梦道具。');
  if(c.kind==='item')assert(p.itemLockTurn!==s.turn,`受到${p.itemLockName||'痒痒花粉'}的物品封锁影响，本回合不能从手牌使用物品。`);
  if(c.kind==='pokemon'){if(c.stage===0)assert(p.bench.length<this.benchLimit(p),`备战区最多${this.benchLimit(p)}只宝可梦，已满。`);else assert(inPlay(p).some(m=>this.canEvolve(m,card)),'没有可进化的目标：首回合、刚登场或本回合已进化的宝可梦都不能进化。');return;}
  if(c.kind==='energy'){assert(!p.flags.energy,'每回合只能从手牌附着1张能量。');return;}
  if(c.kind==='supporter'){assert(!p.flags.supporter,'每回合最多使用1张支援者。');assert(key==='carmine'||!(p.turns===1&&s.current===s.first),'先攻玩家第一个回合不能使用支援者。');}
  if(c.kind==='tool')assert(inPlay(p).some(m=>!m.tool),'每只宝可梦只能附着1张宝可梦道具。');
  if(c.kind==='stadium'){assert(!p.flags.stadium,'每回合最多从手牌使用1张竞技场。');assert(s.stadium?.card.key!==key,'不能打出与场上同名的竞技场。');}
  if(key==='electricGenerator')assert(p.deck.length&&p.bench.some(m=>top(m).type==='L'),'需要非空牌库和备战雷属性宝可梦。');
  if(key==='brock')assert(p.deck.length,'牌库为空。');
  if(key==='eri')assert(o.hand.length,'对手没有手牌。');
  if(key==='sacredAsh')assert(p.discard.some(x=>def(x).kind==='pokemon'),'弃牌区没有宝可梦。');
  if(key==='preciousTrolley')assert(p.bench.length<this.benchLimit(p),'备战区已满。');
  if(key==='penny')assert(inPlay(p).some(m=>top(m).stage===0),'没有基础宝可梦可回收。');
  if(key==='morty')assert(p.hand.length>=2&&o.bench.length&&p.deck.length,'松叶的信心需要弃牌、对手备战和可抽的牌。');
  if(key==='toolScrapper')assert(s.players.some(q=>inPlay(q).some(m=>m.tool)),'场上没有宝可梦道具。');
  if(['jacq','masterBall','preciousTrolley','explorer'].includes(key))assert(p.deck.length,'牌库为空。');
  if(key==='heavyBall')assert(p.prizes.length,'没有奖赏卡。');
  if(key==='briar')assert(o.prizes.length===2,'白蕾雅只有在对手剩余奖赏卡为2张时才可使用。');
  if(key==='glassTrumpet'){assert(inPlay(p).some(m=>top(m).tera),'玻璃喇叭需要自己场上有太晶宝可梦。');assert(p.bench.some(m=>top(m).type==='C')&&p.discard.some(c=>def(c).basic),'玻璃喇叭需要无属性备战宝可梦和弃牌区基本能量。');}
  if(key==='energySwitch')assert(inPlay(p).length>1&&this.fieldBasicEnergies(p).length,'能量转移需要己方至少2只宝可梦，且场上有已附着的基本能量。');
  if(key==='sada'){assert(inPlay(p).some(m=>top(m).ancient),'场上没有古代宝可梦。');assert(p.discard.some(c=>def(c).basic),'弃牌区没有基本能量，不能使用奥琳博士的气魄。');}
  if(key==='switch')assert(p.bench.length,'备战区没有可交换的宝可梦。');
  if(key==='energyRetrieval')assert(p.discard.some(c=>def(c).kind==='energy'&&def(c).basic),'弃牌区没有基本能量，不能使用能量回收。');
  if(key==='research')assert(p.deck.length||p.hand.length>1,'没有可弃掉的其他手牌或可抽取的卡牌。');
  if(key==='palPad')assert(p.discard.some(c=>def(c).kind==='supporter'),'弃牌区没有支援者可放回牌库。');
  if(key==='nPP'){assert(p.discard.some(c=>def(c).basic),'弃牌区没有基本能量。');assert(p.bench.some(m=>top(m).n),'备战区没有N的宝可梦。');}
  if(key==='ultra')assert(p.hand.length>=3,'高级球需要弃掉另外2张手牌。');
  if(key==='secretbox')assert(p.hand.length>=4,'秘密箱需要弃掉另外3张手牌。');
  if(key==='superretrieval'){assert(p.hand.length>=3,'超级能量回收需要弃掉另外2张手牌。');assert(p.discard.some(c=>def(c).basic),'弃牌区没有基本能量，不能使用超级能量回收。');}
  if(key==='vessel')assert(p.hand.length>=2,'大地容器需要弃掉另外1张手牌。');
  if(key==='technoRadar'){assert(p.hand.length>=2,'高科技雷达需要弃掉另外1张手牌。');assert(p.deck.length,'牌库为空，无法使用高科技雷达。');}
  if(['cilan','arven','ultra','pad','energysearch','bug','crispin','secretbox','cipher','pokegear','vessel','energypro','hilda','colressTenacity'].includes(key))assert(p.deck.length,'牌库为空，无法使用此卡。');
  if(key==='hammer')assert(inPlay(o).some(m=>m.energies.length),'对手场上没有可弃掉的能量，无法使用粉碎之锤。');
  if(key==='enhancedHammer')assert(inPlay(o).some(m=>m.energies.some(c=>def(c).kind==='energy'&&!def(c).basic)),'对手场上没有可弃掉的特殊能量。');
  if(key==='lillie')assert(p.deck.length||p.hand.length>1,'没有可洗回或抽取的卡牌。');
  if(['iono','stamp','judge'].includes(key))assert(p.deck.length||p.hand.length>1||o.deck.length||o.hand.length,'无法产生任何效果。');
  if(key==='candy')assert(p.hand.some(c=>inPlay(p).some(m=>this.canCandy(m,c))),'手牌中需有匹配的2阶宝可梦，且基础宝可梦不能首回合、刚登场或本回合已进化。');
  if(['catcher','boss','pokemonCatcher'].includes(key))assert(o.bench.length,'对手没有备战宝可梦。');
  if(key==='prime')assert(o.bench.length&&p.bench.length,'顶尖捕捉器需要双方都有备战宝可梦。');
  if(key==='catcher')assert(p.prizes.length>o.prizes.length,'只有自己剩余奖赏卡比对手多时才能使用反击捕捉器。');
  if(key==='stamp')assert(p.lastKO,'上个对手回合己方没有宝可梦昏厥，不能使用不公印章。');
  if(['poffin','nest'].includes(key))assert(p.bench.length<this.benchLimit(p)&&p.deck.length,'备战区已满或牌库为空。');
  if(['rod','lana','stretcher'].includes(key))assert(p.discard.some(c=>this.recoverable(c,key==='lana')),'弃牌区没有符合条件的宝可梦或基本能量。');
  if(key==='picnic')assert(this.s.players.some(p=>inPlay(p).some(m=>m.damage>0)),'场上没有可以恢复的伤害。');
 }
 recoverable(c,noRule=false){const d=def(c);return (d.kind==='pokemon'&&(!noRule||!d.ex))||(d.kind==='energy'&&d.basic);}
 async act(action,choose){assert(!this.busy,'请先完成当前选择。');this.check(action);this.busy=true;this.pendingAction={canCancel:['play','ability','retreat'].includes(action.type)};const snapshot=structuredClone(this.s),knowledge=structuredClone(this.deckKnowledge.seats);try{await this.execute(action,choose);if(this.s.phase!=='finished')await this.enforceBenchLimits(choose);this.clearConditions();if(this.s.phase==='play'&&this.s.players.some(p=>inPlay(p).some(m=>m.damage>=this.maxHP(m))))await this.resolveKOs(choose,false);return this.s;}catch(e){this.s=snapshot;this.deckKnowledge.seats=knowledge;throw e;}finally{this.pendingAction=null;this.busy=false;}}
 treeTargets(){
  return this.p().turns>1?inPlay(this.p()).filter(m=>top(m).stage===0&&m.born<this.s.turn&&m.evolved<this.s.turn):[];
 }
 async growTree(choose){
  const p=this.p(),m=this.mon(await this.pickMon(choose,'伟大巨树：选择基础宝可梦',this.treeTargets()));
  this.commitAction();
  for(const stage of [1,2]){
   const options=p.deck.filter(c=>def(c).stage===stage&&(stage===1?this.canEvolve(m,c):def(c).from===top(m).name));
   const [chosen]=await this.pickCards(choose,`伟大巨树：可以选择${stage}阶进化`,options,0,1);
   if(!chosen)break;
   this.evolve(m,this.takeFromDeck(p,chosen.id));
  }
  this.shuffle(p.deck);
 }
 async distributeEnergy(choose,title,cards,targets,zone){
  const p=this.p();
  for(const card of cards){
   const target=this.mon(await this.pickMon(choose,`${title}：将${def(card).name}附着给谁？`,targets));
   target.energies.push(zone===p.deck?this.takeFromDeck(p,card.id):remove(zone,card.id));
   this.log(`${title}为${top(target).name}附着${def(card).name}。`);
  }
 }
 async execute(a,choose){
  const p=this.p(),o=this.opp(),s=this.s;
  if(a.type==='concede'){this.finish(1-s.current,`${p.name}认输`);return;}
  if(s.phase==='setup'){
   this.setupAction(a,s.current);
   if(a.type==='ready'){
    if(!s.setupDone[1-s.current]){s.current=1-s.current;return;}
    for(const p of s.players)p.prizes.push(...p.deck.splice(0,6));
    for(let i=0;i<2;i++){const q=this.p(i),bonus=Math.max(0,this.p(1-i).mulligans-q.mulligans);if(bonus){const n=+(await this.pick(choose,`对手多重抽${bonus}次，选择额外抽牌数`,Array.from({length:bonus+1},(_,n)=>({id:String(n),label:`额外抽${n}张`})),1,1,i))[0];this.draw(q,n);this.log(`${q.name}因对手重抽额外抽${n}张。`);if(n&&q.bench.length<this.benchLimit(q)){const cards=await this.pickCards(choose,'可以把手中的基础宝可梦补入备战区',q.hand.filter(c=>def(c).kind==='pokemon'&&def(c).stage===0),0,this.benchLimit(q)-q.bench.length,i);for(const c of cards)q.bench.push(this.makeMon(remove(q.hand,c.id)));}}}
    s.phase='play';s.current=s.first;this.beginTurn();return;
   }
   return;
  }
  if(a.type==='end'){await this.endTurn(choose);return;}
  if(a.type==='stadium'){
   const stadium=s.stadium.card.key;
   if(stadium==='nightAcademy'){
    const [card]=await this.pickCards(choose,'夜间学院：选择1张手牌放到牌库顶',p.hand);
    p.deck.unshift(remove(p.hand,card.id));
    this.deckKnowledge.remember(s.current,[card,...this.deckKnowledge.seats[s.current].cards],stadium,s.turn);
    this.log('夜间学院将1张手牌放到牌库顶。');
   }else if(stadium==='townStore')await this.search(choose,'城镇百货：选择1张宝可梦道具',c=>def(c).kind==='tool');
   else if(stadium==='grandTree')await this.growTree(choose);
   else if(stadium==='levincia'){const cards=await this.pickCards(choose,'酿光市：选择最多2张基本雷能量',p.discard.filter(c=>def(c).basic&&def(c).energy==='L'),0,2);this.commitAction();for(const c of cards)p.hand.push(remove(p.discard,c.id));this.log(`酿光市回收${cards.length}张基本雷能量。`);}else if(s.stadium.card.key==='spikemuth')await this.search(choose,'尖钉镇道馆：选择1张玛俐的宝可梦',c=>def(c).marnie);else await this.search(choose,'深钵镇：选择1只没有规则框的基础宝可梦',c=>def(c).kind==='pokemon'&&def(c).stage===0&&!def(c).ex,1,true);s.stadium.usedTurn=s.turn;return;}
  if(a.type==='retreat'){
   const id=await this.pickMon(choose,'选择新的战斗宝可梦',p.bench),cost=this.retreatCost(p.active),options=p.active.energies.map(card=>({id:card.id,card,label:def(card).name,energyUnits:this.energyProfile(p.active,card).count,hint:`提供${this.energyProfile(p.active,card).count}个能量`}));
   let min=0,provided=0;for(const n of options.map(o=>o.energyUnits).sort((a,b)=>b-a)){if(provided>=cost)break;provided+=n;min++;}
   const ids=await this.pick(choose,`撤退：选择支付${cost}个能量的附着卡牌`,options,min,Math.min(cost,options.length),s.current,{energyCost:cost});for(const id of ids)p.discard.push(remove(p.active.energies,id));p.flags.retreated=true;this.switchTo(p,id);return;
  }
  if(a.type==='ability'){await this.ability(this.mon(a.id),choose);await this.resolveKOs(choose,false);return;}
  if(a.type==='attack'){await this.attack(a.index,choose,a.energyIds,a.copyIndex,a.nightId);return;}
  const card=p.hand.find(c=>c.id===a.id),c=def(card),key=card.key;
  if(c.kind==='pokemon'){
   if(!c.stage){this.commitAction();const m=this.makeMon(remove(p.hand,card.id));p.bench.push(m);this.log(`${p.name}将${c.name}放入备战区。`);if(c.ability?.effect==='entry'){await this.flyingEntry(choose);await this.resolveKOs(choose,false);}if(c.ability?.effect==='vernier')await this.rapidVernier(m,choose);}
   else{const id=await this.pickMon(choose,`选择进化为${c.name}的宝可梦`,inPlay(p).filter(m=>this.canEvolve(m,card)));const m=this.mon(id);this.evolve(m,remove(p.hand,card.id));if(this.abilityEffect(m)==='infernal')await this.infernal(choose);if(this.abilityEffect(m)==='punk')await this.punk(choose);if(this.abilityEffect(m)==='jewelSearch')await this.jewelSearch(choose);}
   return;
  }
  if(c.kind==='energy'){
   const id=await this.pickMon(choose,`将${c.name}附着给哪只宝可梦？`,inPlay(p));const m=this.mon(id);m.energies.push(remove(p.hand,card.id));p.flags.energy=true;this.log(`${p.name}为${top(m).name}附着${c.name}。`);if(key==='enrichingEnergy')this.draw(p,4);if(key==='jet'&&m!==p.active)this.switchTo(p,id);return;
  }
  if(c.kind==='tool'){
   const id=await this.pickMon(choose,`为哪只宝可梦附上${c.name}？`,inPlay(p).filter(m=>!m.tool));this.mon(id).tool=remove(p.hand,card.id);this.clearConditions();this.log(`${p.name}附上${c.name}。`);return;
  }
  if(c.kind==='stadium'){const previous=s.stadium;if(s.stadium)this.p(s.stadium.owner).discard.push(s.stadium.card);s.stadium={card:remove(p.hand,card.id),owner:s.current,usedTurn:-1};p.flags.stadium=true;this.log(`${p.name}打出${c.name}。`);await this.enforceBenchLimits(choose,previous?.card.key==='areaZero'?previous.owner:s.current);return;}
  // Trainer effects are one transaction: a cancelled selection restores every zone.
  p.discard.push(remove(p.hand,card.id));if(c.kind==='supporter')p.flags.supporter=true;this.log(`${p.name}使用${c.name}。`);
  const pok=c=>def(c).kind==='pokemon',basic=c=>pok(c)&&def(c).stage===0;
  if(key==='electricGenerator'){
   const seen=p.deck.slice(0,5),eligible=seen.filter(x=>def(x).basic&&def(x).energy==='L');
   const cards=await this.pickCards(choose,'电气发生器：选择最多2张基本雷能量',eligible,0,2,s.current,{view:seen});
   await this.distributeEnergy(choose,c.name,cards,p.bench.filter(m=>top(m).type==='L'),p.deck);
   this.shuffle(p.deck);
  }else if(key==='brock'){
   const [mode]=await this.pick(choose,c.name,[{id:'basic',label:'最多2张基础宝可梦'},{id:'evolved',label:'1张进化宝可梦'}]);
   await this.search(choose,c.name,mode==='basic'?basic:x=>pok(x)&&def(x).stage>0,mode==='basic'?2:1);
  }else if(key==='eri'){
   const cards=await this.pickCards(choose,'枇琶：选择最多2张物品弃掉',o.hand.filter(x=>def(x).kind==='item'),0,2,s.current,{view:[...o.hand]});
   for(const x of cards)o.discard.push(remove(o.hand,x.id));
   this.log(`枇琶弃掉${cards.length?cards.map(x=>def(x).name).join('、'):'0张物品'}。`);
  }else if(key==='sacredAsh'){
   const cards=await this.pickCards(choose,'圣灰：选择最多5张宝可梦',p.discard.filter(pok),1,5);
   for(const x of cards)p.deck.push(remove(p.discard,x.id));
   this.shuffle(p.deck);
   this.log(`圣灰将${cards.map(x=>def(x).name).join('、')}洗回牌库。`);
  }else if(key==='carmine'){p.discard.push(...p.hand.splice(0));this.draw(p,5);}
  else if(key==='lacey'){p.deck.push(...p.hand.splice(0));this.shuffle(p.deck);this.draw(p,o.prizes.length<=3?8:4);}
  else if(key==='jacq')await this.search(choose,'吉尼亚：选择最多2张进化宝可梦',c=>pok(c)&&def(c).stage>0,2);
  else if(key==='masterBall')await this.search(choose,'大师球：选择1张宝可梦',pok);
  else if(key==='preciousTrolley')await this.search(choose,'贵重推车：选择任意数量的基础宝可梦进入备战区',basic,this.benchLimit(p)-p.bench.length,true);
  else if(key==='explorer'){const seen=p.deck.slice(0,6),found=await this.pickCards(choose,'探险家的向导：选择2张加入手牌',seen,Math.min(2,seen.length),Math.min(2,seen.length),s.current,{view:seen});for(const c of seen)(found.includes(c)?p.hand:p.discard).push(this.takeFromDeck(p,c.id));}
  else if(key==='morty'){const cost=(await this.pickCards(choose,'松叶的信心：弃掉1张手牌',p.hand))[0];p.discard.push(remove(p.hand,cost.id));this.draw(p,o.bench.length);}
  else if(key==='penny'||key==='scoopCyclone'){const m=this.mon(await this.pickMon(choose,c.name,inPlay(p).filter(m=>key==='scoopCyclone'||top(m).stage===0)));this.commitAction();if(m===p.active)p.active=null;else remove(p.bench,m.id);p.hand.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));await this.enforceBenchLimits(choose);if(!inPlay(p).length)this.finish(1-s.current,'对手场上没有宝可梦');else await this.promote(p,choose);}
  else if(key==='toolScrapper'){const ms=s.players.flatMap(q=>inPlay(q)).filter(m=>m.tool),ids=await this.pick(choose,'道具拆除器：选择最多2张宝可梦道具',ms.map(m=>({id:m.tool.id,card:m.tool,label:def(m.tool).name})),1,2);for(const id of ids){const m=ms.find(m=>m.tool?.id===id);this.p(this.owner(m)).discard.push(m.tool);m.tool=null;}}
  else if(key==='heavyBall'){this.commitAction();const found=await this.pickCards(choose,'洗翠的沉重球：选择最多1张基础宝可梦',p.prizes.filter(basic),0,1,s.current,{view:p.prizes});if(found.length){p.hand.push(remove(p.prizes,found[0].id));p.prizes.push(remove(p.discard,card.id));}this.shuffle(p.prizes);}
  else if(key==='briar'){p.flags.briar=true;this.log('白蕾雅：本回合太晶宝可梦的招式伤害令对手战斗宝可梦昏厥时，多拿1张奖赏卡。');}
  else if(key==='glassTrumpet'){
   const eligible=p.discard.filter(c=>def(c).basic),targets=p.bench.filter(m=>top(m).type==='C'),ids=await this.pick(choose,'玻璃喇叭：选择最多2只不同的无属性备战宝可梦',targets.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),1,Math.min(2,eligible.length,targets.length));
   const chosen=[];for(const id of ids){const card=(await this.pickCards(choose,`玻璃喇叭：给${top(this.mon(id)).name}选择1张基本能量`,eligible.filter(c=>!chosen.some(x=>x.card.id===c.id))))[0];chosen.push({id,card});}this.commitAction();for(const {id,card}of chosen)this.mon(id).energies.push(remove(p.discard,card.id));this.log(`玻璃喇叭为${ids.length}只无属性备战宝可梦各附着1张基本能量，不占通常附能次数。`);
  }else if(key==='energySwitch'){
   await this.transferBasicEnergy(choose);
  }else if(key==='sada'){
   const eligible=p.discard.filter(c=>def(c).basic),max=Math.min(2,eligible.length,inPlay(p).filter(m=>top(m).ancient).length),ids=await this.pick(choose,'奥琳博士的气魄：选择最多2只不同的古代宝可梦',inPlay(p).filter(m=>top(m).ancient).map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),1,max);
   const chosen=[];for(const id of ids){const card=(await this.pickCards(choose,`奥琳博士的气魄：给${top(this.mon(id)).name}选择1张弃牌区基本能量`,eligible.filter(c=>!chosen.some(x=>x.card.id===c.id))))[0];chosen.push({id,card});}this.commitAction();for(const {id,card}of chosen)this.mon(id).energies.push(remove(p.discard,card.id));const n=this.draw(p,3);this.log(`奥琳博士的气魄为${ids.length}只古代宝可梦各附着1张基本能量，并抽${n}张牌。`);
  }else if(key==='switch')this.switchTo(p,await this.pickMon(choose,'宝可梦交替：选择新的战斗宝可梦（不弃能、不消耗撤退次数）',p.bench));
  else if(key==='energyRetrieval'){
   const found=await this.pickCards(choose,'能量回收：选择最多2张基本能量加入手牌',p.discard.filter(c=>def(c).kind==='energy'&&def(c).basic),1,2);for(const card of found)p.hand.push(remove(p.discard,card.id));this.log(`能量回收展示并加入手牌：${found.map(card=>def(card).name).join('、')}。`);
  }else if(key==='research'){
   this.commitAction();const discarded=p.hand.splice(0);p.discard.push(...discarded);this.log(`博士的研究弃掉${discarded.length}张手牌${discarded.length?'：'+discarded.map(card=>def(card).name).join('、'):''}。`);const drawn=this.draw(p,7);this.log(`${p.name}通过博士的研究抽${drawn}张牌${drawn<7?'（牌库不足，尽量抽取）':''}。`);
  }else if(key==='arven'){
   this.commitAction();
   const picked=[];for(const kind of ['item','tool'])picked.push(...await this.pickCards(choose,`派帕：选择最多1张${kind==='item'?'物品':'宝可梦道具'}`,p.deck.filter(c=>def(c).kind===kind),0,1));for(const c of picked)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`派帕找到${picked.map(c=>def(c).name).join('、')||'0张卡牌'}。`);
  }else if(key==='cilan')await this.search(choose,'席蓝：选择最多3张宝可梦ex',c=>def(c).kind==='pokemon'&&def(c).ex,3);
  else if(key==='palPad'){const found=await this.pickCards(choose,'朋友手册：选择最多2张支援者洗回牌库',p.discard.filter(c=>def(c).kind==='supporter'),0,2);for(const c of found)p.deck.push(remove(p.discard,c.id));this.shuffle(p.deck);this.log(`朋友手册展示并洗回：${found.map(c=>def(c).name).join('、')||'未选择卡牌'}。`);}
  else if(key==='nPP'){const energy=(await this.pickCards(choose,'N的PP提升剂：选择1张弃牌区基本能量',p.discard.filter(c=>def(c).basic)))[0],target=this.mon(await this.pickMon(choose,'N的PP提升剂：附着给哪只备战N的宝可梦？',p.bench.filter(m=>top(m).n)));this.commitAction();target.energies.push(remove(p.discard,energy.id));this.log(`N的PP提升剂为${top(target).name}附着${def(energy).name}，不占通常附能次数。`);}
  else if(key==='colressTenacity'){
   this.commitAction();const found=[];for(const kind of ['stadium','energy'])found.push(...await this.pickCards(choose,`阿克罗玛的执念：选择最多1张${kind==='stadium'?'竞技场':'能量（包含特殊能量）'}`,p.deck.filter(c=>def(c).kind===kind),0,1));for(const c of found)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`阿克罗玛的执念展示并加入手牌：${found.map(c=>def(c).name).join('、')||'0张卡牌'}，并洗牌。`);
  }else if(key==='hilda'){
   this.commitAction();const found=[];for(const kind of ['evolution','energy'])found.push(...await this.pickCards(choose,`斗子：选择最多1张${kind==='evolution'?'进化宝可梦':'能量（包含特殊能量）'}`,p.deck.filter(c=>kind==='energy'?def(c).kind==='energy':def(c).kind==='pokemon'&&def(c).stage>0),0,1));for(const c of found)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`斗子展示并加入手牌：${found.map(c=>def(c).name).join('、')||'未选择卡牌'}。`);
  }else if(key==='ultra'){
   const costs=await this.pickCards(choose,'高级球：选择必须弃掉的2张手牌',p.hand,2,2);for(const c of costs)p.discard.push(remove(p.hand,c.id));this.log(`高级球费用：弃掉${costs.map(c=>def(c).name).join('、')}。`);await this.search(choose,'高级球：选择1张宝可梦（可检索失败）',pok);
  }else if(key==='secretbox'){
   const costs=await this.pickCards(choose,'秘密箱：选择必须弃掉的3张手牌',p.hand,3,3);for(const c of costs)p.discard.push(remove(p.hand,c.id));this.log(`秘密箱费用：弃掉${costs.map(c=>def(c).name).join('、')}。`);this.commitAction();
   const found=[];for(const kind of ['item','tool','supporter','stadium'])found.push(...await this.pickCards(choose,`秘密箱：选择最多1张${{item:'物品',tool:'宝可梦道具',supporter:'支援者',stadium:'竞技场'}[kind]}`,p.deck.filter(c=>def(c).kind===kind),0,1));for(const c of found)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`秘密箱展示并加入手牌：${found.map(c=>def(c).name).join('、')||'0张卡牌'}。`);
  }else if(key==='superretrieval'){
   const eligible=p.discard.filter(c=>def(c).basic),costs=await this.pickCards(choose,'超级能量回收：弃掉另外2张手牌',p.hand,2,2);for(const c of costs)p.discard.push(remove(p.hand,c.id));this.commitAction();
   const found=await this.pickCards(choose,'超级能量回收：回收最多4张基本能量（本次费用不可选）',eligible,0,4);for(const c of found)p.hand.push(remove(p.discard,c.id));this.log(`超级能量回收展示并回收：${found.map(c=>def(c).name).join('、')||'0张卡牌'}。`);
  }else if(key==='technoRadar'){
   const cost=(await this.pickCards(choose,'高科技雷达：弃掉另外1张手牌',p.hand))[0];p.discard.push(remove(p.hand,cost.id));this.log(`高科技雷达费用：弃掉${def(cost).name}。`);await this.search(choose,'高科技雷达：选择最多2张未来宝可梦',c=>def(c).kind==='pokemon'&&def(c).future,2);
  }else if(key==='vessel'){
   const cost=(await this.pickCards(choose,'大地容器：弃掉另外1张手牌',p.hand))[0];p.discard.push(remove(p.hand,cost.id));await this.search(choose,'大地容器：选择最多2张基本能量',c=>def(c).basic,2);
  }else if(key==='energypro'){
   this.commitAction();const found=[];for(let n=0;n<8;n++){const cards=await this.pickCards(choose,`能量输送PRO：选择第${n+1}种基本能量（可不选，结束检索）`,p.deck.filter(c=>def(c).basic&&!found.some(x=>def(x).energy===def(c).energy)),0,1);if(!cards.length)break;found.push(cards[0]);}for(const c of found)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`能量输送PRO展示并加入手牌：${found.map(c=>def(c).name).join('、')||'0张卡牌'}。`);
  }else if(key==='cipher'){
   this.commitAction();const n=Math.min(2,p.deck.length),cards=await this.pickCards(choose,'暗码迷的解读：选择2张卡牌（无需向对手展示）',p.deck,n,n);for(const c of cards)this.takeFromDeck(p,c.id);this.shuffle(p.deck);let firstCard;if(cards.length===2){const first=(await this.pickCards(choose,'暗码迷的解读：选择放在牌库最上方、下次先抽到的卡牌',cards))[0];firstCard=first;p.deck.unshift(first,cards.find(c=>c.id!==first.id));}else p.deck.unshift(...cards);this.deckKnowledge.remember(s.current,cards.length===2?[firstCard,...cards.filter(c=>c.id!==firstCard.id)]:cards,'cipher',s.turn);this.log(`暗码迷的解读将${cards.length}张卡牌按所选顺序放回牌库顶（不公开卡名）。`);
  }else if(key==='pokegear'){
   const seen=p.deck.slice(0,7);this.deckKnowledge.remember(s.current,seen,key,s.turn);const cards=await this.pickCards(choose,'宝可装置3.0：从牌库顶7张选最多1张支援者',seen.filter(c=>def(c).kind==='supporter'),0,1,s.current,{view:seen});for(const c of cards)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`宝可装置3.0展示并加入手牌：${cards.map(c=>def(c).name).join('、')||'0张卡牌'}。`);
  }else if(key==='crispin'){
   this.commitAction();
   const picked=[];for(let n=0;n<2;n++){const cards=await this.pickCards(choose,`赤松：选择第${n+1}张不同属性的基本能量（可不选）`,p.deck.filter(c=>def(c).basic&&!picked.some(x=>def(x).energy===def(c).energy)),0,1);if(!cards.length)break;picked.push(cards[0]);}
   if(picked.length){this.log(`赤松展示：${picked.map(c=>def(c).name).join('、')}。`);const hand=(await this.pickCards(choose,'赤松：选择1张能量加入手牌',picked))[0];p.hand.push(this.takeFromDeck(p,hand.id));for(const energy of picked.filter(c=>c.id!==hand.id)){const id=await this.pickMon(choose,'赤松：将剩余的能量附着给哪只宝可梦？',inPlay(p));this.mon(id).energies.push(this.takeFromDeck(p,energy.id));this.log(`赤松为${top(this.mon(id)).name}附着${def(energy).name}（不占通常附能次数）。`);}}
   this.shuffle(p.deck);
  }else if(key==='hammer'){
   const heads=this.random()<.5;this.log(`粉碎之锤投币：${heads?'正面':'反面，未弃掉能量'}。`);if(heads){const id=await this.pickMon(choose,'粉碎之锤：选择对手场上附有能量的宝可梦',inPlay(o).filter(m=>m.energies.length));const m=this.mon(id,1-s.current),energy=(await this.pickCards(choose,'粉碎之锤：选择要弃掉的1个能量',m.energies))[0];o.discard.push(remove(m.energies,energy.id));this.log(`弃掉${top(m).name}的${def(energy).name}。`);}
  }else if(key==='enhancedHammer'){
   const candidates=inPlay(o).filter(m=>m.energies.some(c=>def(c).kind==='energy'&&!def(c).basic)),m=this.mon(await this.pickMon(choose,'改造之锤：选择对手附有特殊能量的宝可梦',candidates),1-s.current),energy=(await this.pickCards(choose,'改造之锤：选择要弃掉的1张特殊能量',m.energies.filter(c=>def(c).kind==='energy'&&!def(c).basic)))[0];o.discard.push(remove(m.energies,energy.id));this.log(`改造之锤弃掉${top(m).name}的${def(energy).name}。`);
  }else if(key==='pokemonCatcher'){
   const heads=this.random()<.5;this.log(`宝可梦捕捉器投币：${heads?'正面':'反面，未交换宝可梦'}。`);if(heads)this.switchTo(o,await this.pickMon(choose,'宝可梦捕捉器：选择对手新的战斗宝可梦',o.bench));
  }else if(key==='pad')await this.search(choose,'宝可平板：选择没有规则框的宝可梦',c=>pok(c)&&!def(c).ex);
  else if(key==='energysearch')await this.search(choose,'能量输送：选择基本能量',c=>def(c).basic);
  else if(key==='poffin')await this.search(choose,'友好宝芬：选择最多2只HP不超过70的基础宝可梦',c=>basic(c)&&def(c).hp<=70,2,true);
  else if(key==='nest')await this.search(choose,'巢穴球：选择1只基础宝可梦直接放入备战区',basic,1,true);
  else if(key==='bug'){
   const seen=p.deck.slice(0,7);this.deckKnowledge.remember(s.current,seen,key,s.turn);const cards=await this.pickCards(choose,'捕虫套装：从牌库顶7张中选择最多2张草宝可梦或基本草能量',seen.filter(c=>(pok(c)&&def(c).type==='G')||c.key==='grass'),0,2,this.s.current,{view:seen});for(const c of cards)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`捕虫套装找到${cards.map(c=>def(c).name).join('、')||'0张卡牌'}，其余洗回。`);
  }else if(key==='candy'){
   const evo=(await this.pickCards(choose,'神奇糖果：选择手中的2阶宝可梦',p.hand.filter(c=>inPlay(p).some(m=>this.canCandy(m,c)))))[0];const id=await this.pickMon(choose,'神奇糖果：选择对应的基础宝可梦',inPlay(p).filter(m=>this.canCandy(m,evo)));this.evolve(this.mon(id),remove(p.hand,evo.id));if(this.abilityEffect(this.mon(id))==='infernal')await this.infernal(choose);if(this.abilityEffect(this.mon(id))==='punk')await this.punk(choose);
  }else if(key==='boss'||key==='catcher'){const id=await this.pickMon(choose,'选择要拉到战斗场的对方备战宝可梦',o.bench);this.switchTo(o,id);}
  else if(key==='prime'){const theirs=await this.pickMon(choose,'顶尖捕捉器：选择对方新的战斗宝可梦',o.bench),ours=await this.pickMon(choose,'顶尖捕捉器：选择我方新的战斗宝可梦',p.bench);this.switchTo(o,theirs);this.switchTo(p,ours);}
  else if(key==='rod'||key==='lana'||key==='stretcher'){
   const cards=await this.pickCards(choose,`${c.name}：选择弃牌区的卡牌`,p.discard.filter(c=>this.recoverable(c,key==='lana')),1,key==='stretcher'?1:3);for(const c of cards)(key==='rod'?p.deck:p.hand).push(remove(p.discard,c.id));if(key==='rod')this.shuffle(p.deck);this.log(`回收${cards.map(c=>def(c).name).join('、')}。`);
  }else if(key==='lillie'){p.deck.push(...p.hand.splice(0));this.shuffle(p.deck);const n=p.prizes.length===6?8:6,got=this.draw(p,n);this.log(`${p.name}重新洗手并抽${got}张${got<n?'（牌库不足，尽量抽取）':''}。`);}
  else if(key==='iono'){for(const q of [p,o]){q.deck.push(...this.shuffle(q.hand.splice(0)));this.draw(q,q.prizes.length);}this.log('双方手牌洗匀置于牌库底，并按各自剩余奖赏数抽牌。');}
  else if(key==='stamp'||key==='judge'){for(const q of [p,o]){q.deck.push(...q.hand.splice(0));this.shuffle(q.deck);}const n=this.draw(p,key==='judge'?4:5),m=this.draw(o,key==='judge'?4:2);this.log(`${c.name}：${p.name}抽${n}张，${o.name}抽${m}张。`);}
  else if(key==='picnic'){for(const q of [p,o])for(const m of inPlay(q))m.damage=Math.max(0,m.damage-30);}
  else if(key==='blackbelt')p.flags.bonus=40;
  else if(key==='kieran'){
   const mode=(await this.pick(choose,'乌栗：选择效果',[...(p.bench.length?[{id:'switch',label:'与备战宝可梦交换'}]:[]),{id:'damage',label:'本回合对战斗宝可梦ex／V的招式伤害＋30'}]))[0];if(mode==='damage')p.flags.bonus=30;else this.switchTo(p,await this.pickMon(choose,'选择新的战斗宝可梦',p.bench));
  }else if(key==='turo'){
   const id=await this.pickMon(choose,'弗图博士的剧本：选择收回的宝可梦',inPlay(p));this.commitAction();const m=this.mon(id);p.hand.push(...m.stack);p.discard.push(...m.energies,...(m.tool?[m.tool]:[]));if(m===p.active){p.active=null;if(!p.bench.length)this.finish(1-s.current,'对手场上没有宝可梦');else{await this.enforceBenchLimits(choose);if(!inPlay(p).length)this.finish(1-s.current,'对手场上没有宝可梦');else await this.promote(p,choose);}}else remove(p.bench,id);
  }
 }
 async flyingEntry(choose){
  const bench=this.opp().bench;if(!bench.length)return;
  const yes=(await this.pick(choose,'飞身入场：是否放置伤害指示物？',[{id:'yes',label:'使用飞身入场'},{id:'no',label:'不使用'}]))[0];if(yes!=='yes')return;
  const n=Math.min(2,bench.length),ids=await this.pick(choose,`飞身入场：选择${n}只不同的对方备战宝可梦`,bench.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),n,n);
  for(const id of ids){const m=this.mon(id,1-this.s.current);m.damage+=10;this.log(`飞身入场为${top(m).name}放置1个伤害指示物（特性效果）。`);}
 }
 async infernal(choose){const p=this.p();const cards=await this.pickCards(choose,'烈炎支配（可选）：选择最多3张基本火能量',p.deck.filter(c=>c.key==='fire'),0,3);for(const c of cards){const id=await this.pickMon(choose,`烈炎支配：将第${cards.indexOf(c)+1}张火能量附着给谁？`,inPlay(p));this.mon(id).energies.push(this.takeFromDeck(p,c.id));}this.shuffle(p.deck);this.log(`烈炎支配附着${cards.length}张基本火能量，并洗牌。`);}
 async rapidVernier(m,choose){const p=this.p(),use=(await this.pick(choose,'快速游标：是否将铁斑叶ex换入战斗场？',[{id:'yes',label:'使用快速游标，交换并选择转附能量'},{id:'no',label:'不使用'}]))[0];if(use!=='yes')return;this.switchTo(p,m.id);const options=p.bench.flatMap(source=>source.energies.map(card=>({id:card.id,card,label:def(card).name,hint:`来自${top(source).name} · 备战位${p.bench.indexOf(source)+1}`}))),ids=await this.pick(choose,'快速游标：选择任意数量的能量转附给铁斑叶ex',options,0,options.length);for(const id of ids){const source=p.bench.find(x=>x.energies.some(c=>c.id===id));m.energies.push(remove(source.energies,id));}this.log(`快速游标转附${ids.length}张能量（不占通常附能或撤退次数）。`);}
 async punk(choose){this.commitAction();const p=this.p(),cards=await this.pickCards(choose,'庞克泵感（可选）：选择最多5张基本恶能量',p.deck.filter(c=>c.key==='dark'),0,5);for(const c of cards){const id=await this.pickMon(choose,'庞克泵感：将基本恶能量附着给哪只玛俐的宝可梦？',inPlay(p).filter(m=>top(m).marnie));this.mon(id).energies.push(this.takeFromDeck(p,c.id));}this.shuffle(p.deck);this.log(`庞克泵感附着${cards.length}张基本恶能量（不占通常附能次数），并洗牌。`);}
 async jewelSearch(choose){
  const p=this.p();if(!inPlay(p).some(m=>top(m).tera)||!p.deck.length)return;
  const yes=(await this.pick(choose,'寻找宝石：是否检索最多2张训练家？',[{id:'yes',label:'使用寻找宝石'},{id:'no',label:'不使用'}]))[0];if(yes==='yes')await this.search(choose,'寻找宝石：选择最多2张训练家',c=>['supporter','item','tool','stadium'].includes(def(c).kind),2);
 }
 async transferBasicEnergy(choose,title='能量转移'){
  const options=this.fieldBasicEnergies();
  const [id]=await this.pick(choose,`${title}：选择自己场上1张已附着的基本能量`,options.map(({card,mon})=>({
   id:card.id,card,label:def(card).name,hint:`来自${top(mon).name} · ${mon===this.p().active?'战斗场':'备战区 '+(this.p().bench.indexOf(mon)+1)}`
  })));
  const source=options.find(x=>x.card.id===id);
  const target=this.mon(await this.pickMon(choose,`${title}：转附给另一只宝可梦`,inPlay(this.p()).filter(m=>m!==source.mon)));
  target.energies.push(remove(source.mon.energies,id));
  this.log(`${title}将${def(source.card).name}从${top(source.mon).name}转附给${top(target).name}，不占通常附能次数。`);
 }
 async ability(m,choose){const p=this.p(),e=this.abilityEffect(m);m.used=this.s.turn;this.log(`${p.name}发动${top(m).name}的${top(m).ability.name}。`);
  if(e==='runDraw'||e==='teleportBack'){
   if(e==='runDraw')this.draw(p,3);
   if(m===p.active)p.active=null;else remove(p.bench,m.id);
   p.deck.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));
   this.shuffle(p.deck);
   if(!inPlay(p).length)this.finish(1-this.s.current,'对手场上没有宝可梦');
   else await this.promote(p,choose);
  }else if(e==='happySwitch')await this.transferBasicEnergy(choose,'幸福切换');
  else if(e==='toxicPowder'){
   for(const q of this.s.players)if(!this.stadiumProtect(q.active))q.active.poisoned=true;
  }else if(e==='overvolt'){
   const cards=await this.pickCards(choose,'过量放电：选择最多3张基本能量',p.discard.filter(x=>def(x).basic),0,3);
   await this.distributeEnergy(choose,'过量放电',cards,inPlay(p).filter(x=>top(x).type==='L'),p.discard);
   m.damage=this.maxHP(m);
  }else if(e==='hyperBlower'){
   this.commitAction();const opponent=this.opp(),owner=1-this.s.current;this.switchTo(opponent,await this.pickMon(choose,'强力吹风机：请选择自己的新战斗宝可梦',opponent.bench,owner));remove(p.bench,m.id);p.discard.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));this.log('强力吹风机：铁包袱及全部附着卡牌放于弃牌区，不视为昏厥、不拿奖赏。');
  }else if(e==='subjugatingChains'){
   const id=await this.pickMon(choose,'支配锁链：选择换入战斗场的恶属性宝可梦（桃歹郎ex除外）',p.bench.filter(x=>top(x).type==='D'&&top(x).name!=='桃歹郎ex'));this.commitAction();p.flags.subjugatingChains=true;this.switchTo(p,id);p.active.poisoned=true;this.log(`支配锁链令${top(p.active).name}中毒（不占撤退次数，同名特性每回合1次）。`);
  }else if(e==='tealDance'){const card=(await this.pickCards(choose,'碧草之舞：选择1张手牌基本草能量',p.hand.filter(c=>def(c).basic&&def(c).energy==='G')))[0];this.commitAction();m.energies.push(remove(p.hand,card.id));const n=this.draw(p,1);this.log(`碧草之舞附着基本草能量并抽${n}张牌，不占通常附能次数。`);}
  else if(e==='fanCall'){p.flags.fanCall=true;await this.search(choose,'风扇呼唤：选择最多3张HP不超过100的无色宝可梦',c=>def(c).kind==='pokemon'&&def(c).type==='C'&&def(c).hp<=100,3);}
  else if(e==='squawk'){this.commitAction();p.flags.squawk=true;p.discard.push(...p.hand.splice(0));const n=this.draw(p,6);this.log(`英武重抽弃掉全部手牌并抽${n}张牌（同名特性限1次）。`);}
  else if(e==='transformStart'){this.commitAction();const cards=await this.pickCards(choose,'变身启动：选择基础宝可梦替换百变怪（可检索失败）',p.deck.filter(c=>def(c).kind==='pokemon'&&def(c).stage===0&&def(c).name!=='百变怪'),0,1);if(cards.length){const next=this.takeFromDeck(p,cards[0].id);p.discard.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));p.active=this.makeMon(next);this.log(`变身启动将百变怪及全部附着卡弃掉，${def(next).name}从牌库进入战斗场，不触发从手牌登场的特性。`);}this.shuffle(p.deck);}
  else if(e==='quick'||e==='groove'){await this.search(choose,`${top(m).ability.name}：选择任意1张卡牌`,()=>true,1,false,true,false);if(e==='quick')p.flags.quick=true;}
  else if(e==='attract'){const seen=p.deck.slice(0,6);this.deckKnowledge.remember(this.s.current,seen,'attract',this.s.turn);const cards=await this.pickCards(choose,'揽客：从牌库顶6张中选最多1张支援者',seen.filter(c=>def(c).kind==='supporter'),0,1,this.s.current,{view:seen});for(const c of cards)p.hand.push(this.takeFromDeck(p,c.id));this.shuffle(p.deck);this.log(`揽客找到${cards.map(c=>def(c).name).join('、')||'0张卡牌'}。`);}
  else if(e==='recon'){
   const seen=p.deck.slice(0,2);const previousKnown=structuredClone(this.deckKnowledge.seats[this.s.current]);this.deckKnowledge.remember(this.s.current,seen,'recon',this.s.turn);const chosen=(await this.pickCards(choose,'侦察指令：从牌库顶2张选1张加入手牌，其余置于牌库底',seen))[0];
   p.hand.push(this.takeFromDeck(p,chosen.id));for(const c of seen.filter(c=>c.id!==chosen.id))p.deck.push(this.takeFromDeck(p,c.id));this.deckKnowledge.seats[this.s.current]=previousKnown;this.deckKnowledge.consume(this.s.current,seen.length,this.s.turn);this.log('侦察指令将1张卡牌加入手牌，其余置于牌库底（不公开卡名、不洗牌）。');
  }
  else if(e==='flip'){p.flags.flip=true;const n=this.draw(p,3);this.log(`${p.name}抽${n}张。`);}
  else if(e==='coinBonus'){const n=this.draw(p,m===p.active?2:1);this.log(`嘉奖硬币：${p.name}抽${n}张（${m===p.active?'战斗场，最多2张':'备战区，最多1张'}）。`);}
  else if(e==='metalSignal')await this.search(choose,'金属信号：选择最多2张钢属性进化宝可梦',c=>def(c).kind==='pokemon'&&def(c).stage>0&&def(c).type==='M',2);
  else if(e==='restart'){const n=this.draw(p,Math.max(0,3-p.hand.length));this.log(`再起动抽${n}张，当前手牌${p.hand.length}张。`);}
  else if(e==='tandem')await this.search(choose,'串联装置：选择最多2只雷属性基础宝可梦直接进入备战区',c=>def(c).kind==='pokemon'&&def(c).stage===0&&def(c).type==='L',2,true);
  else if(e==='trade'){const cost=(await this.pickCards(choose,'交易：选择弃掉的1张手牌',p.hand))[0];this.commitAction();p.discard.push(remove(p.hand,cost.id));const n=this.draw(p,2);this.log(`交易弃掉${def(cost).name}，抽${n}张牌。`);}
  else if(e==='psychicEmbrace'){
   const target=this.mon(await this.pickMon(choose,'精神拥抱：选择附能并放置2个伤害指示物的超宝可梦',this.psychicEmbraceTargets())),energy=(await this.pickCards(choose,'精神拥抱：从弃牌区选择1张基本超能量',p.discard.filter(c=>def(c).basic&&def(c).energy==='P')))[0];this.commitAction();target.energies.push(remove(p.discard,energy.id));target.damage+=20;this.log(`精神拥抱为${top(target).name}附着基本超能量，并放置2个伤害指示物；不占通常附能次数。`);
  }
  else if(e==='cursedBlast'){
   const n=top(m).blastCounters,target=this.mon(await this.pickMon(choose,`咒怨炸弹：选择放置${n}个伤害指示物的对手宝可梦（自身会昏厥）`,inPlay(this.opp())),1-this.s.current);this.commitAction();m.damage=this.maxHP(m);target.damage+=n*10;this.log(`咒怨炸弹：${top(m).name}自身昏厥，给${top(target).name}放置${n}个伤害指示物（特性效果，不计算弱点、抗性或招式保护）。`);
  }
  else if(e==='adrena'){
   const from=this.mon(await this.pickMon(choose,'亢奋脑力：从哪只己方宝可梦移动伤害指示物？',inPlay(p).filter(m=>m.damage>0)));
   const n=+(await this.pick(choose,'选择移动的伤害指示物数量',Array.from({length:Math.min(3,Math.floor(from.damage/10))},(_,i)=>({id:String(i+1),label:`${i+1}个（${(i+1)*10}伤害）`})) ))[0];
   const to=this.mon(await this.pickMon(choose,'亢奋脑力：选择对方宝可梦',inPlay(this.opp())),1-this.s.current);from.damage-=n*10;to.damage+=n*10;this.log(`移动${n}个伤害指示物至${top(to).name}。`);
  }
 }
 discardStadium(){if(this.s.stadium){const x=this.s.stadium;this.p(x.owner).discard.push(x.card);this.log(`${def(x.card).name}被弃掉。`);this.s.stadium=null;return x.owner;}}
 attackBase(attacker,attack,energyCount=null){
  const owner=this.s.players.findIndex(p=>inPlay(p).includes(attacker)),p=this.p(owner<0?this.s.current:owner),o=this.p(owner<0?1-this.s.current:1-owner);
  if(['psychicPlus30','psychicPlus50'].includes(attack.effect)){
   const n=o.active?this.energyCount(o.active):0,bonus=attack.effect==='psychicPlus30'?30:50;
   return {damage:10+n*bonus,label:`精神强念：10＋${n}×${bonus}`};
  }
  if(attack.effect==='balloonBlast')return {damage:Math.floor(attacker.damage/10)*30,label:'气球炸弹'};
  if(attack.effect==='irritatedBurst'){const taken=6-o.prizes.length;return {damage:taken*60,label:`焦躁爆破：对手已拿${taken}张奖赏×60`};}
  if(attack.effect==='darkness'){const taken=6-o.prizes.length;return {damage:180+taken*30,label:`燃烧黑暗：180＋对手已拿${taken}张奖赏×30`};}
  if(attack.effect==='backdraft'){const n=o.discard.filter(c=>def(c).basic).length;return {damage:n*30,label:`复燃：对手弃牌区${n}张基本能量×30`};}
  if(attack.effect==='rage20'){const n=Math.floor(attacker.damage/10);return {damage:n*20,label:`力量愤怒：使用者自身${n}个伤害指示物×20`};}
  if(attack.effect==='greenStorm'){const n=inPlay(o).reduce((sum,m)=>sum+this.energyCount(m),0);return {damage:n*60,label:`绿叶风暴：对手全场${n}个能量×60`};}
  if(attack.effect==='unifiedBeatdown')return {damage:p.bench.length*30,label:`同盟打击：${p.bench.length}只备战宝可梦×30`};
  if(attack.effect==='wave')return {damage:p.bench.length*20,label:`朋友环：${p.bench.length}只备战宝可梦×20`};
  if(attack.effect==='revenge')return {damage:attack.damage+(p.lastDamageKO?90:0),label:p.lastDamageKO?'嫉妒业火：50＋上回合招式伤害昏厥加成90':'嫉妒业火：上回合未满足加成条件'};
  if(attack.effect==='psychic'){const n=o.active?this.energyCount(o.active):0,multiplier=attack.energyMultiplier||30;return {damage:attack.damage+n*multiplier,label:`精神强念：${attack.damage}＋对手战斗宝可梦的${n}个能量×${multiplier}`};}
  if(attack.effect==='scream'){const n=Math.floor(attacker.damage/10);return {damage:n*20,label:`凶暴吼叫：自身${n}个伤害指示物×20`};}
  if(attack.effect==='powerPress'){const bonus=this.energyCount(attacker)>=this.attackCost(attacker,attack).length+2?80:0;return {damage:80+bonus,label:`力量压制：80＋${bonus?'比费用多至少2个能量80':'能量不足以追加伤害0'}`};}
  if(attack.effect==='iceshard')return {damage:10+(top(o.active).type==='F'?30:0),label:top(o.active).type==='F'?'冰砾：10＋对手为斗属性30':'冰砾：对手不是斗属性，不追加伤害'};
  if(attack.effect==='bellowingThunder'){const n=energyCount??this.fieldBasicEnergies(p).length;return {damage:n*70,label:`极雷轰：${energyCount===null?'最多可弃':'选定弃掉'}${n}张场上基本能量×70`};}
  if(attack.effect==='myriadLeaf'){const n=this.energyCount(attacker)+(o.active?this.energyCount(o.active):0);return {damage:30+n*30,label:`万叶阵雨：30＋双方战斗宝可梦${n}个能量×30`};}
  if(attack.effect==='landThunder')return {damage:this.energyCount(attacker)*30,label:`落雷风暴：使用者自身${this.energyCount(attacker)}个能量×30`};
  if(attack.effect==='landingAttack'&&!this.s.stadium)return {damage:0,label:'突击登陆：没有竞技场，招式失败'};
  if(attack.effect==='tripleStab')return {damage:energyCount??30,label:'三刺击：抛掷3次硬币，每次正面10伤害（预览为上限）'};
  if(attack.effect==='makeRain'){const n=energyCount??p.hand.filter(c=>def(c).basic).length;return {damage:n*50,label:`淘金潮：${energyCount===null?'最多可弃':'选定弃掉'}${n}张手牌基本能量×50`};}
  if(attack.effect==='handRush')return {damage:p.hand.length*10,label:`宝物突进：${p.hand.length}张手牌×10`};
  if(attack.effect==='shockingWeb'){const bonus=this.provides(attacker,'L')?80:0;return {damage:50+bonus,label:`麻麻网：50＋${bonus?'附有雷能量80':'未附雷能量0'}`};}
  if(attack.effect==='fullMoon')return {damage:20+(p.bench.length+o.bench.length)*20,label:`满月回旋曲：20＋双方${p.bench.length+o.bench.length}只备战×20`};
  return {damage:attack.damage||0,label:'招式基础伤害'};
 }
 calculateDamage(attacker,target,base,bench=false,attack=null){
  const owner=this.s.players.findIndex(p=>inPlay(p).includes(attacker)),defender=this.s.players.findIndex(p=>inPlay(p).includes(target));
  const p=this.p(owner<0?this.s.current:owner),o=this.p(defender<0?1-this.s.current:defender),a=top(attacker),t=top(target);
  const steps=[{label:'基础伤害',operation:'base',amount:base,result:base}],notes=[],tool=this.toolKey(attacker);
  if(attacker.tool&&!tool)notes.push('阻碍之塔在场，附着的宝可梦道具效果被消除。');
  let damage=base,prevented=false;
  const add=(label,amount)=>{if(amount){damage+=amount;steps.push({label,operation:'add',amount,result:damage});}};
  const pierce=attack?.effect==='demolish';
  if(!pierce&&((this.abilityEffect(target)==='safeguard'&&(a.ex||a.ruleBox))||(this.abilityEffect(target)==='cornerstone'&&this.abilityEffect(attacker))||(this.s.stadium?.card.key==='neutralization'&&!t.ex&&!t.ruleBox&&(a.ex||a.ruleBox)))){prevented=true;damage=0;steps.push({label:'招式伤害保护',operation:'prevent',amount:0,result:0});}
  else if(bench&&((owner!==defender&&this.sphereProtect(target))||t.tera||(!t.ex&&inPlay(o).some(m=>this.abilityEffect(m)==='flower')))){
   prevented=true;damage=0;steps.push({label:this.sphereProtect(target)?'球形护盾：备战区不受对手招式伤害和效果':t.tera?'太晶保护：备战区不受招式伤害':'花之纱幔：保护无规则的备战宝可梦',operation:'prevent',amount:0,result:0});
  }else if(!pierce&&target.crownOpalTurn===this.s.turn&&a.stage===0&&a.type!=='C'){prevented=true;damage=0;steps.push({label:'皇冠蛋白石：不受无属性以外的基础宝可梦的招式伤害',operation:'prevent',amount:0,result:0});}
  else if(!bench&&base>0){
   if(t.ex){
    add(p.flags.bonus===30?'乌栗':p.flags.bonus===40?'空手道王的修炼':'本回合伤害加成',p.flags.bonus||0);
    if(tool==='maxbelt')add('极限腰带',50);
    if(tool==='brave'&&!a.ex)add('英勇手镯',30);
   }else if(p.flags.bonus||['maxbelt','brave'].includes(tool))notes.push('对手不是宝可梦ex，对ex的伤害加成不生效。');
   if(tool==='brave'&&a.ex)notes.push('英勇手镯不为拥有规则的宝可梦增加伤害。');
   if(tool==='defiance'&&p.prizes.length>o.prizes.length)add('不服输头带：剩余奖赏卡较多',30);
   if(tool==='bindingMochi'&&attacker.poisoned)add('锁链粘糕',40);
   if(tool==='vitality')add('活力头带',10);
   if(tool==='futureBooster'&&a.future)add('驱劲能量 未来',20);
   if(this.abilityEffect(attacker)==='compound'&&this.abilityEffect(target))add('复眼：对手拥有特性',50);
   if(attacker.charmReductionTurn===this.s.turn){damage=Math.max(0,damage-100);steps.push({label:'魔法魅惑',operation:'subtract',amount:100,result:damage});}
   if(!pierce&&!attack?.ignoreWeakness&&this.weakness(target)===a.type){damage*=2;steps.push({label:`${TYPES[a.type]}属性弱点${t.type==='N'&&this.weakness(target)==='P'?'（妖精领域）':''}`,operation:'multiply',amount:2,result:damage});}
   if(!pierce&&!attack?.ignoreWeakness&&t.resist===a.type){damage-=30;steps.push({label:`${TYPES[a.type]}属性抗性`,operation:'subtract',amount:30,result:damage});}
  }else if(base<=0)notes.push('基础伤害为0，本次不适用伤害加成。');
  if(!pierce&&!prevented&&base>0&&owner!==defender){
   const guard=this.toolKey(target);
   if((guard==='rigidBand'&&t.stage===1)||(guard==='rockChestplate'&&t.type==='F')){
    damage-=30;steps.push({label:C[guard].name,operation:'subtract',amount:30,result:damage});
   }
  }
  if(!pierce&&!prevented&&base>0&&target.damageReductionTurn===this.s.turn){damage-=30;steps.push({label:'防卫充能：弱点、抗性之后减伤',operation:'subtract',amount:30,result:Math.max(0,damage)});}
  if(bench&&base>0&&!prevented&&attacker.charmReductionTurn===this.s.turn){damage=Math.max(0,damage-100);steps.push({label:'魔法魅惑',operation:'subtract',amount:100,result:damage});}
  if(bench)notes.push('备战目标不计算弱点、抗性或仅对战斗场生效的伤害加成。');
  damage=Math.max(0,damage);
  const maxHp=this.maxHP(target),hpBefore=Math.max(0,maxHp-target.damage),endured=this.abilityEffect(target)==='endure'&&target.damage===0&&damage>=maxHp;
  const hpAfter=endured?10:Math.max(0,hpBefore-damage);if(endured)notes.push('顽强之心：满HP承受招式伤害，本次改为剩余10HP。');
  return {damage,base,steps,notes,prevented,endured,hpBefore,hpAfter,hpLoss:hpBefore-hpAfter,knockOut:hpBefore>0&&hpAfter===0,targetId:target.id,targetName:t.name,maxHp,bench};
 }
 previewAttack(index,energyIds=null,copyIndex=null,nightId=null){
  const p=this.p(),o=this.opp(),m=p.active;if(!m)return null;
  const a=this.attackFor(index,copyIndex,nightId);if(!a)return null;
  const noDamage=['luckyAttach','strangeHacking','tm','turbo','devo','family','friend','flare','stadium','draw1','messenger','charmVoice','joltCharge','copy','nightJoker','reviveDuskull','millOne','discardDraw6','angelite','moonMirage','ghostEye','exRain'].includes(a.effect),base=noDamage?{damage:0,label:'此招式不造成直接伤害'}:this.attackBase(m,a,['makeRain','bellowingThunder'].includes(a.effect)&&energyIds!==null?energyIds.length:null);
  const targets=(['snipe','scream','landThunder','shadowbullet','fireCannon','torrentialPump'].includes(a.effect)?inPlay(o):[o.active]).filter(Boolean).map(t=>({...this.calculateDamage(m,t,t!==o.active&&a.effect==='torrentialPump'?120:a.effect==='shadowbullet'&&t!==o.active?30:base.damage,t!==o.active,a),position:t===o.active?'对方战斗场':`对方备战区 ${o.bench.indexOf(t)+1}`}));
  const notes=[];
  if(this.toolKey(m)==='sparklingCrystal'&&top(m).tera)notes.push('璀璨结晶令招式费用减少任意1个属性的能量；不会减少招式效果要求移动或弃掉的能量。');
  if(a.effect==='torrentialPump')notes.push('激流水泵可选择将自身附着的3个能量洗回牌库，再对手动选择的1只备战造成120伤害；不足3个时尽量放回。备战伤害受太晶与保护效果影响。');
  if(a.effect==='mossAgate')notes.push('苔纹玛瑙还会回复自己所有备战宝可梦各100HP，不回复使用者。');
  if(a.effect==='unifiedBeatdown')notes.push('同盟打击在后攻玩家的最初回合不能使用。');
  if(a.effect==='crownOpal')notes.push('皇冠蛋白石在下一个对手回合防止无属性以外基础宝可梦的招式伤害；仍会受到招式效果影响。');
  if(p.flags.briar&&top(m).tera)notes.push('白蕾雅生效：本次招式伤害令对手战斗宝可梦昏厥时，多拿1张奖赏卡。');
  if(a.effect==='strangeHacking'||a.effect==='luckyAttach')notes.push(a.text);
  if(o.active&&targets.some(t=>t.targetId===o.active.id&&t.damage>0)){
   const n=this.retaliation(o.active);if(n)notes.push(`攻击者将被放置${n/10}个伤害指示物。`);
  }
  if(noDamage)notes.push('该招式只结算卡面效果，不直接扣除对手HP。');
  if(a.effect==='phantom'){
   notes.push(o.bench.length?'幻影潜袭另将6个伤害指示物（合计60HP）手动分配给对方备战宝可梦；不计算弱点、抗性和伤害加成。':'对方没有备战宝可梦，本次只结算战斗场伤害。');
   for(const target of o.bench)if(this.protectedEffect(target))notes.push(`${top(target).name}受到招式效果保护，向它放置的伤害指示物会被防止。`);
  }
  if(a.effect==='hexHurl')notes.push('飞来横祸另将2个伤害指示物任意分配给对手备战宝可梦；薄雾能量及球形护盾可防止对应的招式效果。');
  if(a.effect==='coolingJet')notes.push('冷却喷射：受到招式效果的进化宝可梦在下一个对手回合无法使用招式；基础宝可梦不受此限制，进化或进入备战区会解除。');
  if(a.effect==='itemlock')notes.push(`${a.name}还会令对手下个回合不能从手牌使用物品；支援者、道具、竞技场不受此限制。`);
  if(a.effect==='shadowbullet')notes.push('暗影子弹还会对手动选择的1只备战宝可梦造成30点伤害（只选1只），适用备战伤害保护。');
  if(a.effect==='bloodmoon')notes.push(`老练招式：本次实际需要${this.attackCost(m,a).length}个无色能量。使用血月后，下一个自己的回合不能使用招式；离开战斗场或进化可解除该效果。`);
  if(a.effect==='devo')notes.push('退化会移除对手所有已进化宝可梦最上方的1张卡；既有能量、道具和伤害保留。薄雾能量、闪焰之幕和球形护盾可阻止对应目标退化。');
  if(a.effect==='bellowingThunder')notes.push('极雷轰只弃掉自己场上选定的基本能量，每张70伤害；不弃手牌、特殊能量或对方能量。确认前可修改所选能量。');
  if(a.effect==='burnSelf')notes.push('烫伤怒涛另对自身造成90伤害（不计算自身弱点抗性），并令对手战斗宝可梦灼伤；灼伤每次宝可梦检查放置2个伤害指示物，再投币，正面解除。');
  if(a.effect==='makeRain')notes.push(energyIds===null?'当前显示弃掉全部手牌基本能量时的伤害上限；点击攻击后可逐张选择，按所选数量更新预览，确认前不会弃牌。':`本次将弃掉选定的${energyIds.length}张手牌基本能量，已附着的能量不会被弃掉。`);
  if(a.effect==='protectCharge')notes.push('防卫充能还会令自己在下一个对手回合受到的招式伤害减少30（弱点、抗性之后）；离开战斗场或进化会解除。');
  if(a.effect==='fireCannon')notes.push('焚身加农炮：弃掉使用者自身附着的全部能量，并手动选择对手1只备战宝可梦也造成90伤害；备战不计算弱点抗性。');
  if(a.effect==='nightJoker')notes.push('暗夜王牌：先选择自己备战区N的宝可梦的招式，再显示借用后的伤害；只需满足暗夜王牌费用。');
  if(nightId!==null)notes.push(`暗夜王牌借用「${a.name}」：以使用者自身的属性、伤害指示物、能量和道具计算；不会消耗备战宝可梦的能量。`);
  if(a.effect==='copy')notes.push('基因侵入需先选择对手战斗宝可梦的招式，选择后会显示该招式按梦幻ex属性与场面计算的伤害。');
  if(copyIndex!==null)notes.push(`基因侵入复制「${a.name}」的伤害和效果；仍以梦幻ex自身的属性、能量、道具和特性计算，只需满足基因侵入的3无色费用。`);
  if(a.effect==='joltCharge')notes.push('电电充能：手动选择基本草、雷能量各最多2张，再逐张分配给己方任意宝可梦，使用后结束回合。');
  if(a.effect==='scream')notes.push('凶暴吼叫：手动选择对手战斗场或备战区的1只宝可梦，自身每个伤害指示物造成20伤害；备战目标不计算弱点抗性。');
  if(a.effect==='miracleForce')notes.push('奇迹之力：伤害结算后恢复自身全部特殊状态；混乱仍须先通过攻击判定，睡眠或麻痹时不能攻击。');
  if(a.effect==='reviveDuskull')notes.push('渡魂：从己方弃牌区选择最多3张夜巡灵，按剩余备战位置直接放入备战区，不经过手牌。');
  if(a.effect==='amp')notes.push('多谢款待造成招式伤害昏厥时，额外拿1张奖赏；顽强之心存活时不会拿取。');
  if(a.effect==='discard3')notes.push('黄晶伏特伤害结算后，必须手动选择自身附着的3个能量弃掉。');
  if(inPlay(p).some(m=>this.abilityEffect(m)==='wonderkiss'))notes.push('对手战斗宝可梦昏厥时，奇迹之吻自动投币；正面额外拿1张奖赏，不叠加。');
  if(m.status==='confused')notes.push('当前处于混乱：以下为投币正面时的伤害；反面时攻击失败，自己放置3个伤害指示物。');
  if(this.abilityEffect(m)==='festival'&&this.s.stadium?.card.key==='grounds'&&!noDamage)notes.push(p.flags.combo?'这是祭典乐舞的第二次攻击，以下仍是本次单独攻击的伤害。':'以下只计算一击；祭典乐舞可再攻击一次，若击倒后更换目标，第二击需重新计算。');
  return {name:a.name,baseLabel:base.label,noDamage,targets,notes};
 }
 retaliation(m){
  return (Number(this.toolKey(m)==='rockyHelmet')+m.energies.filter(e=>e.key==='spikyEnergy').length)*20;
 }
 damage(attacker,target,base,bench=false,attack=null){const result=this.calculateDamage(attacker,target,base,bench,attack);target.damage+=result.endured?result.hpLoss:result.damage;this.log(`${top(target).name}受到${result.damage}点${bench?'备战':''}伤害${result.steps.some(s=>s.operation==='multiply')?'（弱点×2）':''}${result.prevented?'（保护效果生效）':''}${result.endured?'（顽强之心，剩余10HP）':''}。`);
  if(!bench&&target===this.opp().active&&result.damage>0){
   const amount=this.retaliation(target);
   if(amount){attacker.damage+=amount;this.log(`反伤为${top(attacker).name}放置${amount/10}个伤害指示物。`);}
  }
  return result.damage;
 }
 async phantomCounters(choose,total=6,name='幻影潜袭'){
  const bench=this.opp().bench;if(!bench.length)return;let remaining=total;const assigned=new Map();
  while(remaining){
   const targets=await this.pick(choose,`${name}：选择放置伤害指示物的备战目标（还剩${remaining}个）`,bench.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name,hint:this.protectedEffect(m)?'招式效果保护生效：放置的指示物会被防止':`已分配${assigned.get(m.id)||0}个；每个指示物扣除10HP`})),1,1,this.s.current,assigned.size?{backLabel:'重新分配全部',backHelp:`分配尚未结算，可以清空已选数量，重新分配全部${total}个指示物。`}:{});
   if(targets===CHOICE_BACK){assigned.clear();remaining=total;continue;}
   const id=targets[0];
   const counts=await this.pick(choose,`${name}：向${top(this.mon(id,1-this.s.current)).name}分配几个？`,Array.from({length:remaining},(_,i)=>({id:String(i+1),label:`${i+1}个伤害指示物（${(i+1)*10}HP）` })),1,1,this.s.current,{backLabel:'重新选择宝可梦',backHelp:'数量确认前可以返回更换目标；此前已分配的数量会保留。'});
   if(counts===CHOICE_BACK)continue;
   const count=+counts[0];
   assigned.set(id,(assigned.get(id)||0)+count);remaining-=count;
  }
  for(const [id,count] of assigned){const m=this.mon(id,1-this.s.current);if(this.protectedEffect(m))this.log(`${top(m).name}受到招式效果保护，防止放置${count}个伤害指示物。`);else{m.damage+=count*10;this.log(`${name}为${top(m).name}放置${count}个伤害指示物（${count*10}HP，不属于招式伤害）。`);}}
 }
 async redistributeCounters(choose){
  const o=this.opp(),eligible=inPlay(o).filter(m=>!this.protectedEffect(m));
  if(eligible.includes(o.active)&&!this.stadiumProtect(o.active))o.active.status='confused';
  if(eligible.length<2)return;
  // Only original counters can be moved. Resolve knockouts after all transfers.
  const remaining=new Map(eligible.map(m=>[m,m.damage/10]));
  while(eligible.some(m=>remaining.get(m)>0)){
   const [id]=await this.pick(choose,'奇异侵入：选择移出指示物的目标，或不选以结束',
    eligible.filter(m=>remaining.get(m)>0).map(m=>({id:m.id,mon:m,card:m.stack.at(-1),label:top(m).name,hint:`可移动${remaining.get(m)}个`})),0,1);
   if(!id)break;
   const src=this.mon(id,1-this.s.current);
   const dest=this.mon(await this.pickMon(choose,'奇异侵入：选择接收目标',eligible.filter(m=>m!==src)),1-this.s.current);
   const [count]=await this.pick(choose,'奇异侵入：移动几个？',Array.from({length:remaining.get(src)},(_,i)=>({id:String(i+1),label:`${i+1}个`})));
   remaining.set(src,remaining.get(src)-Number(count));
   src.damage-=count*10;dest.damage+=count*10;
   this.log(`从${top(src).name}向${top(dest).name}移动${count}个伤害指示物。`);
  }
 }
 async attack(index,choose,energyIds,copyIndex,nightId){
  const p=this.p(),o=this.opp(),m=p.active,tm=index===99,original=tm?this.toolAttack(m):top(m).attacks[index];let a=original;
  if(m.status==='confused'){const heads=this.rng()<.5;this.log(`混乱判定：${heads?'正面，继续攻击':'反面，自身受到30伤害'}。`);if(!heads){m.damage+=30;await this.resolveKOs(choose,false);if(this.s.phase!=='finished')await this.endTurn(choose);return;}}
  if(original.effect==='copy'){if(copyIndex===undefined)copyIndex=+(await this.pick(choose,'基因侵入：选择对方战斗宝可梦的1个招式',this.copyOptions().map(a=>({id:String(a.index),label:`${a.name} ${a.damageText||a.damage||'—'}`}))))[0];a=this.attackFor(index,copyIndex);this.log(`基因侵入选择「${a.name}」，以梦幻ex自身计算伤害与效果。`);}
  if(a.effect==='nightJoker'){if(nightId===undefined)nightId=(await this.pick(choose,'暗夜王牌：选择自己备战N的宝可梦的招式',this.nightChoices()))[0];a=this.attackFor(index,copyIndex??null,nightId);this.log(`暗夜王牌借用${a.sourceName}的「${a.name}」，以使用者自身计算伤害与效果。`);}
  if(a.effect==='unifiedBeatdown')assert(!(p.turns===1&&this.s.current!==this.s.first),'同盟打击在后攻玩家的第一个回合无法使用。');
  this.log(`${p.name}的${top(m).name}使用「${original.name}」${original!==a?`，复制${a.name}`:''}。`);
  const e=a.effect,directDamage=new Set();let target=o.active,base=a.damage,rainCount=null;
  if(e==='angelite'){const ids=await this.pick(choose,'天使之石：选择2只对手备战宝可梦洗回牌库',o.bench.map(m=>({id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name})),Math.min(2,o.bench.length),Math.min(2,o.bench.length));for(const id of ids){const m=o.bench.find(m=>m.id===id);if(this.protectedEffect(m))continue;remove(o.bench,id);o.deck.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));}this.shuffle(o.deck);p.angeliteBlockedTurn=this.s.turn+2;await this.enforceBenchLimits(choose);await this.endTurn(choose);return;}
  if(e==='moonMirage'){const cards=await this.pickCards(choose,'月光幻影：拿取1张奖赏卡',p.prizes,Math.min(1,p.prizes.length),1,this.s.current,{hidden:true});for(const c of cards)p.hand.push(remove(p.prizes,c.id));p.discard.push(...m.energies.splice(0));if(!p.prizes.length){this.finish(this.s.current,'拿完全部奖赏卡');return;}await this.endTurn(choose);return;}
  if(e==='exRain'){for(const t of inPlay(o).filter(t=>top(t).ex)){if(this.damage(m,t,60,t!==o.active,{...a,ignoreWeakness:true})>0)directDamage.add(t.id);}await this.resolveKOs(choose,directDamage);if(this.s.phase!=='finished')await this.endTurn(choose);return;}
  if(e==='ghostEye'){if(!this.protectedEffect(target))target.damage+=70;await this.resolveKOs(choose,false);if(this.s.phase!=='finished')await this.endTurn(choose);return;}
  if(e==='bellowingThunder'){const options=this.fieldBasicEnergies(p),ids=energyIds===undefined?await this.pick(choose,'极雷轰：选择自己场上要弃掉的基本能量（每张70伤害）',options.map(({card,mon})=>({id:card.id,card,label:def(card).name,hint:`来自${top(mon).name}`})),0,options.length):energyIds;rainCount=ids.length;for(const id of ids){const source=options.find(x=>x.card.id===id);p.discard.push(remove(source.mon.energies,id));}this.log(`极雷轰弃掉${ids.length}张场上基本能量，基础伤害${ids.length*70}。`);}
  if(e==='tripleStab'){rainCount=0;for(let i=0;i<3;i++){const heads=this.random()<.5;if(heads)rainCount+=10;this.log(`三刺击第${i+1}次投币：${heads?'正面':'反面'}。`);}}
  if(e==='makeRain'){const cards=energyIds===undefined?await this.pickCards(choose,'淘金潮：选择本次要弃掉的手牌基本能量（每张50伤害）',p.hand.filter(c=>def(c).basic),0,p.hand.filter(c=>def(c).basic).length):energyIds.map(id=>p.hand.find(c=>c.id===id));rainCount=cards.length;for(const c of cards)p.discard.push(remove(p.hand,c.id));this.log(`淘金潮弃掉${cards.length}张手牌基本能量：${cards.map(c=>def(c).name).join('、')||'未弃牌'}；基础伤害${cards.length*50}。`);}
  if(e==='luckyAttach'){
   const available=p.hand.filter(c=>def(c).basic);
   if(available.length)await this.distributeEnergy(choose,a.name,await this.pickCards(choose,'幸运附着：选择基本能量',available),inPlay(p),p.hand);
  }else if(e==='strangeHacking')await this.redistributeCounters(choose);
  else if(e==='discardDraw6'){this.commitAction();p.discard.push(...p.hand.splice(0));const n=this.draw(p,6);this.log(`飞溅咆哮弃掉全部手牌并抽${n}张牌。`);}
  else if(e==='millOne'){this.commitAction();const card=o.deck.shift();this.deckKnowledge.consume(1-this.s.current,card?1:0,this.s.turn);if(card){o.discard.push(card);this.log(`踏平弃掉对手牌库顶的${def(card).name}。`);}}
  else if(e==='landingAttack'&&!this.s.stadium)this.log('突击登陆：场上没有竞技场，招式失败。');
  else if(e==='tm'){
   const done=new Set();for(let n=0;n<2;n++){
    const candidates=p.bench.filter(m=>!done.has(m.id)&&p.deck.some(c=>def(c).kind==='pokemon'&&def(c).from===top(m).name));
    const ids=await this.pick(choose,`进化：选择第${n+1}只备战宝可梦（可不选）`,candidates.map(m=>({id:m.id,card:m.stack.at(-1),label:top(m).name})),0,1);if(!ids.length)break;
    const mon=this.mon(ids[0]);const cards=await this.pickCards(choose,`进化：从牌库选择${top(mon).name}的进化`,p.deck.filter(c=>def(c).from===top(mon).name),0,1);if(cards.length){this.evolve(mon,this.takeFromDeck(p,cards[0].id));if(cards[0].key==='charizard')this.log(`喷火龙ex通过学习器从牌库进化：未触发烈炎支配（需要从手牌进化），保留原有附着能量${mon.energies.length}张。`);done.add(mon.id);}else break;
   }this.shuffle(p.deck);
  }else if(e==='turbo'){
   this.commitAction();const cards=await this.pickCards(choose,'能量涡轮：选择最多2张基本能量',p.deck.filter(c=>def(c).basic),0,2);for(const c of cards){const id=await this.pickMon(choose,'能量涡轮：将基本能量附着给哪只备战宝可梦？',p.bench);this.mon(id).energies.push(this.takeFromDeck(p,c.id));}this.shuffle(p.deck);this.log(`能量涡轮为备战区附着${cards.length}张基本能量，并洗牌。`);
  }else if(e==='devo'){
   // All targets are affected simultaneously; an active Rabsca still protects the bench for this effect.
   const targets=inPlay(o).filter(m=>m.stack.length>1).map(target=>({target,prevented:this.protectedEffect(target)}));
   for(const {target,prevented} of targets){if(prevented){this.log(`${top(target).name}受到招式效果保护，退化被防止。`);continue;}const name=top(target).name;o.hand.push(target.stack.pop());target.status=null;target.burned=false;target.poisoned=false;this.clearAttackEffects(target);this.log(`${name}退化为${top(target).name}，移除的进化卡加入手牌；能量、道具和伤害保留。`);}
  }else if(e==='family')await this.search(choose,'呼朋引伴：选择最多2只基础宝可梦',c=>def(c).kind==='pokemon'&&def(c).stage===0,2,true);
  else if(e==='joltCharge'){const found=[];for(const type of ['G','L'])found.push(...await this.pickCards(choose,`电电充能：选择最多2张基本${TYPES[type]}能量`,p.deck.filter(c=>def(c).basic&&def(c).energy===type),0,2));for(const card of found){const id=await this.pickMon(choose,`电电充能：将${def(card).name}附着给哪只宝可梦？`,inPlay(p));this.mon(id).energies.push(this.takeFromDeck(p,card.id));}this.shuffle(p.deck);this.log(`电电充能附着${found.length}张基本能量，不占通常附能次数。`);}
  else if(e==='friend')await this.search(choose,'找朋友：选择1张宝可梦',c=>def(c).kind==='pokemon');
  else if(e==='reviveDuskull'){const cards=await this.pickCards(choose,'渡魂：从弃牌区选择最多3张夜巡灵',p.discard.filter(c=>def(c).name==='夜巡灵'),0,Math.max(0,Math.min(3,this.benchLimit(p)-p.bench.length)));for(const c of cards)p.bench.push(this.makeMon(remove(p.discard,c.id)));this.log(`渡魂将${cards.length}张夜巡灵从弃牌区直接放入备战区。`);}
  else if(e==='draw1'){const n=this.draw(p,1);this.log(`${p.name}通过${a.name}抽${n}张。`);}
  else if(e==='messenger')await this.search(choose,'小使者：选择最多2张基本能量',c=>def(c).basic,2);
  else if(e==='charmVoice'&&o.hand.length){const chosen=(await this.pickCards(choose,'撒娇之声：在不看正面的前提下选对手1张手牌',o.hand,1,1,this.s.current,{hidden:true,hiddenLabel:'对手手牌'}))[0];await this.pick(choose,'撒娇之声：查看所选手牌，确认后放回对手牌库',[],0,0,this.s.current,{view:[chosen]});o.deck.push(remove(o.hand,chosen.id));this.shuffle(o.deck);this.log('撒娇之声将所选的1张对手手牌放回其牌库并洗牌。');}
  else if(e==='charmVoice')this.log('对手手牌为空，撒娇之声未移动卡牌。');
  else if(e==='flare'){const cards=await this.pickCards(choose,'闪焰生成：从弃牌区选最多2张基本火能量',p.discard.filter(c=>c.key==='fire'),0,2);if(cards.length){const id=await this.pickMon(choose,'将这些火能量附着给哪只宝可梦？',inPlay(p));for(const c of cards)this.mon(id).energies.push(remove(p.discard,c.id));}}
  else if(e==='stadium'){const owner=this.discardStadium();await this.enforceBenchLimits(choose,owner??this.s.current);}
  else{
   if(['snipe','scream','landThunder'].includes(e)){
    const preview=this.previewAttack(index,null,copyIndex??null,nightId??null);
    const id=(await this.pick(choose,`${a.name}：选择对手的1只宝可梦`,inPlay(o).map(m=>{const t=preview.targets.find(t=>t.targetId===m.id);return {id:m.id,card:m.stack.at(-1),mon:m,label:top(m).name,hint:`${t.position} · ${t.damage}伤害 · HP ${t.hpBefore} → ${t.hpAfter}${t.knockOut?'（昏厥）':''}`};})))[0];
    target=this.mon(id,1-this.s.current);
   }
   base=this.attackBase(m,a,rainCount).damage;
   if(this.damage(m,target,base,target!==o.active,a)>0)directDamage.add(target.id);
   if(e==='selfConfuse'&&!this.stadiumProtect(m))m.status='confused';
   if(e==='hammerMill'&&o.deck.length){
    const card=this.takeFromDeck(o,o.deck[0].id);o.discard.push(card);
    this.log(`臂锤弃掉对手牌库顶的${def(card).name}。`);
   }
   if(e==='returnSix'&&p.hand.length<6&&p.deck.length){
    const [answer]=await this.pick(choose,'报恩：抽到6张手牌？',[{id:'yes',label:'抽牌'},{id:'no',label:'跳过'}]);
    if(answer==='yes')this.draw(p,6-p.hand.length);
   }
   if(e==='magicalCharm'&&!this.protectedEffect(target))target.charmReductionTurn=this.s.turn+1;
   if(e==='aquamarine'){m.attackBlockedTurn=this.s.turn+2;m.attackBlockedReason='海蓝宝石';}
   if(e==='tackleSelf'){m.damage+=10;this.log('突击给使用者自身造成10伤害，不计算自身弱点、抗性。');}
   if(e==='mossAgate'){for(const mon of p.bench)mon.damage=Math.max(0,mon.damage-100);this.log('苔纹玛瑙回复自己所有备战宝可梦各100HP。');}
   if(e==='burningCharge'){const cards=await this.pickCards(choose,'燃烧充能：选择牌库中最多2张基本能量',p.deck.filter(c=>def(c).basic),0,2);if(cards.length){const mon=this.mon(await this.pickMon(choose,'燃烧充能：附着给自己的哪只宝可梦？',inPlay(p)));for(const card of cards)mon.energies.push(this.takeFromDeck(p,card.id));}this.shuffle(p.deck);this.log(`燃烧充能从牌库附着${cards.length}张基本能量并洗牌，不占通常附能次数。`);}
   if(e==='crownOpal'){m.crownOpalTurn=this.s.turn+1;this.log('皇冠蛋白石：下一个对手回合防止无属性以外基础宝可梦的招式伤害。');}
   if(e==='torrentialPump'&&m.energies.length){const answer=await this.pick(choose,'激流水泵：是否将自身3个能量洗回牌库，追加备战120伤害？',[{id:'yes',label:'放回能量，追加备战伤害'},{id:'no',label:'不放回能量'}]);if(answer[0]==='yes'){
    const cost=Math.min(3,this.energyCount(m)),options=m.energies.map(card=>({id:card.id,card,label:def(card).name,energyUnits:this.energyProfile(m,card).count,hint:`提供${this.energyProfile(m,card).count}个能量`}));let min=0,provided=0;for(const n of options.map(o=>o.energyUnits).sort((a,b)=>b-a)){if(provided>=cost)break;provided+=n;min++;}
    const ids=await this.pick(choose,`激流水泵：选择放回牌库的${cost}个能量`,options,min,Math.min(cost,options.length),this.s.current,{energyCost:cost});for(const id of ids)p.deck.push(remove(m.energies,id));this.shuffle(p.deck);this.log(`激流水泵将${ids.length}张附着能量洗回自己的牌库。`);if(o.bench.length){const id=await this.pickMon(choose,'激流水泵：选择受到120伤害的1只对方备战宝可梦',o.bench),bench=this.mon(id,1-this.s.current);if(this.damage(m,bench,120,true)>0)directDamage.add(bench.id);}
   }}
   if(e==='burnSelf'){m.damage+=90;this.log(`${top(m).name}因烫伤怒涛自身受到90伤害。`);if(!this.protectedEffect(target)&&!this.stadiumProtect(target)){target.burned=true;this.log(`${top(target).name}陷入灼伤。`);}}
   if(e==='motivate'&&p.bench.length){const cards=await this.pickCards(choose,'鼓足干劲：选择弃牌区最多2张基本能量',p.discard.filter(c=>def(c).basic),0,2);if(cards.length){const mon=this.mon(await this.pickMon(choose,'鼓足干劲：将能量附着给1只备战宝可梦',p.bench));for(const card of cards)mon.energies.push(remove(p.discard,card.id));}}
   if(e==='voltaicCyclone'&&m.energies.length&&p.bench.length){const c=(await this.pickCards(choose,'伏特旋风：选择转附的能量',m.energies))[0],id=await this.pickMon(choose,'伏特旋风：选择备战宝可梦',p.bench);this.mon(id).energies.push(remove(m.energies,c.id));}
   if(e==='fireCannon'){p.discard.push(...m.energies.splice(0));this.log('焚身加农炮弃掉使用者自身的全部附着能量。');if(o.bench.length){const id=await this.pickMon(choose,'焚身加农炮：选择受到90伤害的1只对方备战宝可梦',o.bench),bench=this.mon(id,1-this.s.current);if(this.damage(m,bench,90,true)>0)directDamage.add(bench.id);}}
   if(e==='shadowbullet'&&o.bench.length){const id=await this.pickMon(choose,'暗影子弹：选择受到30点伤害的1只对方备战宝可梦',o.bench);const bench=this.mon(id,1-this.s.current);if(this.damage(m,bench,30,true)>0)directDamage.add(bench.id);}
   if(e==='phantom')await this.phantomCounters(choose);
   if(e==='hexHurl')await this.phantomCounters(choose,2,'飞来横祸');
   if(e==='coolingJet'&&top(target).stage>0&&!this.protectedEffect(target)){target.attackBlockedTurn=this.s.turn+1;target.attackBlockedReason=a.name;this.log(`${top(target).name}受到冷却喷射影响，下一个回合无法使用招式。`);}
   if(e==='miracleForce'){m.status=null;m.burned=false;m.poisoned=false;this.log('奇迹之力：恢复自身的全部特殊状态。');}
   if(e==='trap'&&!this.protectedEffect(target)){target.retreatBlockedTurn=this.s.turn+1;this.log(`${top(target).name}下个回合无法撤退。`);}
   if(e==='bloodmoon'){m.attackBlockedTurn=this.s.turn+2;m.attackBlockedReason='血月';this.log('血月：下一个自己的回合，这只宝可梦不能使用招式。');}
   if(e==='nextLock'){m.attackBlockedTurn=this.s.turn+2;m.attackBlockedReason=a.name;this.log(`${a.name}：下一个自己的回合不能使用招式，离开战斗场或进化可解除。`);}
   if(e==='protectCharge'){m.damageReductionTurn=this.s.turn+1;this.log('防卫充能：下一个对手回合受到的招式伤害减少30。');}
   if(e==='payday'){const n=this.draw(p,1);this.log(`聚宝功抽${n}张。`);}
   if(e==='itemlock'){o.itemLockTurn=this.s.turn+1;o.itemLockName=a.name;this.log(`${a.name}：对手下个回合不能从手牌使用物品。`);}
   if(e==='confuse'&&!this.protectedEffect(target)&&!this.stadiumProtect(target)){target.status='confused';this.log(`${top(target).name}陷入混乱。`);}
   if(e==='whirlpool'){
    const heads=this.rng()<.5;this.log(`潮旋投币：${heads?'正面':'反面'}。`);if(heads&&target.energies.length&&!this.protectedEffect(target)){const cards=await this.pickCards(choose,'潮旋：弃掉对手战斗宝可梦的1个能量',target.energies);o.discard.push(remove(target.energies,cards[0].id));}
   }
   if(e==='discard1'&&m.energies.length){const cards=await this.pickCards(choose,'大字爆炎：弃掉自己的1个能量',m.energies);p.discard.push(remove(m.energies,cards[0].id));}
   if(e==='discard3'){const n=Math.min(3,m.energies.length),cards=await this.pickCards(choose,'黄晶伏特：弃掉自身附着的3个能量',m.energies,n,n);for(const c of cards)p.discard.push(remove(m.energies,c.id));}
   if(e==='draw2'){const n=this.draw(p,2);this.log(`${p.name}抽${n}张。`);}
   if(e==='guststadium'&&this.s.stadium){const ids=await this.pick(choose,'狂风呼啸：是否弃掉竞技场？',[{id:'yes',label:'弃掉竞技场'},{id:'no',label:'保留竞技场'}]);if(ids[0]==='yes'){const owner=this.discardStadium();await this.enforceBenchLimits(choose,owner??this.s.current);}}
  }
  if(target===o.active&&this.abilityEffect(target)==='spikes'&&directDamage.has(target.id)&&target.damage>=this.maxHP(target)){m.damage+=60;this.log(`炸裂针刺给${top(m).name}放置6个伤害指示物（特性效果）。`);}
  if(this.s.players.some(p=>p.bench.length>this.benchLimit(p)))await this.enforceBenchLimits(choose);await this.resolveKOs(choose,directDamage,false,e==='amp'?target.id:null);if(this.s.phase==='finished')return;
  if(!tm&&p.active===m&&this.abilityEffect(m)==='festival'&&this.s.stadium?.card.key==='grounds'&&!p.flags.combo){p.flags.combo=true;this.log('祭典乐舞：可再次攻击。不能在两次攻击之间出牌、使用特性或撤退。');return;}
  await this.endTurn(choose);
 }
 async promote(p,choose){if(p.active||!p.bench.length)return;const owner=this.s.players.indexOf(p);this.switchTo(p,await this.pickMon(choose,`${p.name}：请选择新的战斗宝可梦`,p.bench,owner));}
 async expShare(p,source,choose){const owner=this.s.players.indexOf(p),holders=p.bench.filter(m=>m.damage<this.maxHP(m)&&this.toolKey(m)==='expShare');for(const holder of holders){const cards=source.energies.filter(c=>def(c).basic);if(!cards.length)break;const found=await this.pickCards(choose,`学习装置：是否将昏厥战斗宝可梦的1张基本能量转附给${top(holder).name}？`,cards,0,1,owner);for(const c of found)holder.energies.push(remove(source.energies,c.id));if(found.length)this.log(`学习装置将${def(found[0]).name}转附给${top(holder).name}。`);}}
 async resolveKOs(choose,attackDamage,checkup=false,bonusTarget=null){
  const s=this.s,taken=[0,0],activeKO=[false,false];let ko=[false,false];
  const briarTarget=this.p().flags.briar&&this.p().active&&top(this.p().active).tera?this.opp().active?.id:null;
  // KO-triggered abilities must exist at the moment of the KO, before Flutter Mane leaves.
  const wonderKiss=s.players.map(p=>new Set(inPlay(p).filter(m=>this.abilityEffect(m)==='wonderkiss').map(m=>m.id)));
  const knocked=s.players.map(p=>inPlay(p).filter(m=>m.damage>=this.maxHP(m)));if(knocked.some(a=>a.length))this.commitAction();
  for(let i=0;i<2;i++){const p=this.p(i),m=p.active;if(m&&knocked[i].includes(m)&&i!==s.current&&(attackDamage===true||attackDamage instanceof Set&&attackDamage.has(m.id)))await this.expShare(p,m,choose);}
  for(let i=0;i<2;i++){const p=this.p(i);for(const m of knocked[i]){const direct=i!==s.current&&(attackDamage===true||attackDamage instanceof Set&&attackDamage.has(m.id));taken[1-i]+=top(m).ex?2:1;if(direct&&this.toolKey(m)==='luxuriousCape'&&!top(m).ex&&!top(m).ruleBox)taken[1-i]++;if(direct&&m.energies.some(c=>c.key==='legacyEnergy')&&!p.legacyUsed){taken[1-i]--;p.legacyUsed=true;}if(i!==s.current&&m.id===briarTarget&&(attackDamage===true||attackDamage instanceof Set&&attackDamage.has(m.id))){taken[1-i]++;this.log('白蕾雅：太晶宝可梦的招式伤害令对手战斗宝可梦昏厥，多拿1张奖赏卡。');}if(m.id===bonusTarget&&(attackDamage===true||attackDamage instanceof Set&&attackDamage.has(m.id))){taken[1-i]++;this.log('多谢款待：因招式伤害昏厥，多拿1张奖赏卡。');}ko[i]=true;if(!checkup)p.koTurn=s.turn;if(attackDamage===true||(attackDamage instanceof Set&&attackDamage.has(m.id)))p.damageKoTurn=s.turn;p.discard.push(...m.stack,...m.energies,...(m.tool?[m.tool]:[]));if(p.active===m){activeKO[i]=true;p.active=null;}else remove(p.bench,m.id);this.log(`${p.name}的${top(m).name}昏厥${checkup?'（宝可梦检查）':''}。`);}}
  await this.enforceBenchLimits(choose);
  for(let i=0;i<2;i++)if(activeKO[1-i]&&inPlay(this.p(i)).some(m=>wonderKiss[i].has(m.id))){const heads=this.random()<.5;if(heads)taken[i]++;this.log(`${this.p(i).name}的奇迹之吻投币：${heads?'正面，多拿1张奖赏卡':'反面，未增加奖赏'}（同名特性不叠加）。`);}
  const scores=[0,1].map(i=>Number(taken[i]>0&&taken[i]>=this.p(i).prizes.length)+Number(ko[1-i]&&!inPlay(this.p(1-i)).length));
  const high=Math.max(...scores),wins=high?[0,1].filter(i=>scores[i]===high):[];
  if(wins.length===2){s.phase='finished';s.winner='tie';s.reason='双方同时达成胜利条件，按规则需进行加赛';this.log(s.reason);return;}
  for(let i=0;i<2;i++)if(taken[i]){const p=this.p(i),n=Math.min(taken[i],p.prizes.length);const cards=await this.pickCards(choose,`${p.name}：拿取${n}张奖赏卡`,p.prizes,n,n,i,{hidden:true});for(const c of cards)p.hand.push(remove(p.prizes,c.id));this.log(`${p.name}拿取${n}张奖赏卡。`);}
  if(wins.length){const i=wins[0];this.finish(i,!this.p(i).prizes.length?'拿完全部奖赏卡':'对手场上没有宝可梦');return;}
  for(const p of s.players)await this.promote(p,choose);
 }
 beginTurn(){const s=this.s,p=this.p();s.turn++;p.turns++;p.flags={};p.lastKO=p.koTurn===s.turn-1;p.lastDamageKO=p.damageKoTurn===s.turn-1;this.log(`${p.name}的第${p.turns}回合。`);this.draw(p,1,true);if(s.phase!=='finished')this.log(`${p.name}回合开始，抽1张牌。`);}
 async checkup(choose){this.clearConditions();const mons=this.s.players.flatMap(p=>inPlay(p)),n=mons.filter(m=>this.abilityEffect(m)==='freezing').length;let changed=false;
  for(const m of mons)if(m.poisoned&&!this.stadiumProtect(m)){changed=true;m.damage+=this.s.stadium?.card.key==='perilousJungle'&&top(m).type!=='D'?30:10;this.log(`中毒：${top(m).name}放置1个伤害指示物。`);}
  for(const m of mons)if(m.burned&&!this.stadiumProtect(m)){changed=true;m.damage+=20;const heads=this.random()<.5;if(heads)m.burned=false;this.log(`灼伤：${top(m).name}放置2个伤害指示物；投币${heads?'正面，解除灼伤':'反面，灼伤继续'}。`);}
  if(n){changed=true;this.log(`宝可梦检查：${n}只雪妖女的冻结帷幕生效。`);for(const m of mons)if(this.abilityEffect(m)&&top(m).name!=='雪妖女'){m.damage+=n*10;this.log(`冻结帷幕给${top(m).name}放置${n}个伤害指示物（特性效果）。`);}}
  if(changed)await this.resolveKOs(choose,false,true);
 }
 async endTurn(choose){const p=this.p();if(p.active&&this.toolKey(p.active)==='hourglass'&&p.discard.some(c=>def(c).basic)){const cards=await this.pickCards(choose,'力之沙漏：回合结束，是否为战斗宝可梦附着1张弃牌区基本能量？',p.discard.filter(c=>def(c).basic),0,1);for(const c of cards)p.active.energies.push(remove(p.discard,c.id));if(cards.length)this.log(`力之沙漏为${top(p.active).name}附着${def(cards[0]).name}。`);}for(const m of inPlay(p))if(['tm','tmTurbo','tmDevo'].includes(this.toolKey(m))){this.log(`回合结束，弃掉${def(m.tool).name}。`);p.discard.push(m.tool);m.tool=null;}await this.checkup(choose);if(this.s.phase==='finished')return;this.s.current=1-this.s.current;this.beginTurn();}
}
