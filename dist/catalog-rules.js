// Simplified Chinese print identities from ptcg-cn-db's Cryst data source.
// Effect handlers stay here. Verified CN text and scans override fallback metadata in data.js.
const attack = (name,cost,damage,effect='',text='') => ({
 name,cost,damage,effect,text,damageText:damage?String(damage)+(effect.startsWith('psychicPlus')?'+':''):''
});
const ability = (name,effect,text) => ({name,effect,text});
const pokemon = (name,print,type,hp,retreat,weak,attacks,extra={}) => ({
 name,print,kind:'pokemon',type,hp,retreat,weak,attacks,stage:0,from:null,resist:null,ability:null,...extra
});
const trainer = (name,print,kind,text,aliases=[],extra={}) => ({name,print,kind,text,aliases,...extra});
const energy = (name,print,text,aliases=[],ace=false) => trainer(name,print,'energy',text,aliases,{energy:'C',type:'C',ace});
const reflect='在战斗场受到对手的招式伤害时，给攻击者放置2个伤害指示物。';
const locked='下个自己的回合无法攻击。';
export const CATALOG_RULES={
 magnemite:pokemon('小磁怪','CSV9C/055','L',60,1,'F',[attack('光亮弹','L',20)]),
 magneton:pokemon('三合一磁怪','CSV9C/056','L',100,1,'F',[attack('雷电球','LC',40)],{
  stage:1,from:'小磁怪',ability:ability('过量放电','overvolt','每回合1次。将弃牌区最多3张基本能量分给己方雷属性宝可梦。自身昏厥。')}),
 dunsparce:pokemon('土龙弟弟','CSV3C/098','C',70,1,'F',[
  attack('找朋友','C',0,'friend','从牌库找1张宝可梦，展示后加入手牌并洗牌。'),attack('咬住','CCC',50)]),
 dudunsparce:pokemon('土龙节节','CSV7C/162','C',140,3,'F',[attack('大地粉碎','CCC',90)],{
  stage:1,from:'土龙弟弟',ability:ability('逃跑抽取','runDraw','每回合1次。抽3张，再将自身、进化前的卡和附着卡一起洗回牌库。')}),
 chansey:pokemon('吉利蛋','CSV8C/164','C',120,2,'F',[
  attack('幸运附着','C',0,'luckyAttach','从手牌附着1张基本能量给己方任意宝可梦。'),attack('潜力','CCC',80,'nextLock',locked)]),
 blissey:pokemon('幸福蛋ex','CSV8C/230','C',300,4,'F',[attack('报恩','CCC',180,'returnSix','可以抽到手牌有6张。')],{
  ex:true,stage:1,from:'吉利蛋',ability:ability('幸福切换','happySwitch','每回合1次。将己方场上1张基本能量转给另一只己方宝可梦。')}),
 timburr:pokemon('搬运小匠','CSV10.5C/131','F',70,2,'P',[attack('踢倒','F',10),attack('怪力','FCC',50)]),
 gurdurr:pokemon('铁骨土人','CSV10.5C/132','F',100,3,'P',[attack('踢倒','F',30),attack('臂锤','FCC',60,'hammerMill','弃掉对手牌库顶1张牌。')],{stage:1,from:'搬运小匠'}),
 conkeldurr:pokemon('修建老匠','CSV8C/112','F',180,3,'P',[
  attack('暴走','F',80,'selfConfuse','自身混乱。'),attack('坚毅挥打','FCCC',250,'gutsSwing','自身处于特殊状态时，可忽略能量要求。')],{stage:2,from:'铁骨土人',basicFrom:'搬运小匠'}),
 bruteBonnet:pokemon('猛恶菇','CSV9.5C/113','D',120,3,'G',[attack('暴走重锤','DDC',120,'nextLock',locked)],{
  ancient:true,ability:ability('烈毒粉尘','toxicPowder','每回合1次。装有驱劲能量 古代时，可使双方战斗宝可梦中毒。')}),
 abra:pokemon('凯西','CSV9.5C/062','P',40,1,'D',[attack('光束','P',10)],{
  resist:'F',ability:ability('传送者','teleportBack','每回合1次。若在战斗场，可将自身及附着卡一起洗回牌库。')}),
 kadabra:pokemon('勇基拉','CSV9.5C/063','P',80,1,'D',[attack('精神强念','P',10,'psychicPlus30','对方战斗宝可梦每有1个能量，追加30伤害。')],{resist:'F',stage:1,from:'凯西'}),
 alakazam:pokemon('胡地','CSV9.5C/064','P',140,1,'D',[
  attack('奇异侵入','P',0,'strangeHacking','令对手战斗宝可梦混乱。可在对手场上重新分配任意数量的伤害指示物。'),
  attack('精神强念','P',10,'psychicPlus50','对方战斗宝可梦每有1个能量，追加50伤害。')],{resist:'F',stage:2,from:'勇基拉',basicFrom:'凯西'}),
 electricGenerator:trainer('电气发生器','CSV1C/107','item','看牌库顶5张，将其中最多2张基本雷能量分给己方备战雷属性宝可梦，然后洗牌。'),
 sacredAsh:trainer('圣灰','CSVH6C/033','item','展示弃牌区最多5张宝可梦，并洗回牌库。'),
 brock:trainer('小刚的发掘','CSVM2bC/025','supporter','从牌库找最多2张基础宝可梦或1张进化宝可梦，展示后加入手牌并洗牌。',['小刚的侦查']),
 eri:trainer('枇琶','CSV7C/248','supporter','查看对手手牌，弃掉其中最多2张物品。',['比瓦']),
 rockyHelmet:trainer('凸凸头盔','CSVH3aC/013','tool',reflect),
 rockChestplate:trainer('岩石胸甲','CSV1C/114','tool','斗属性宝可梦受到的对方招式伤害减少30。'),
 rigidBand:trainer('坚硬束带','CSV2C/114','tool','1阶进化宝可梦受到的对方招式伤害减少30。',['硬硬束带']),
 bindingMochi:trainer('锁链粘糕','CSVNC/033','tool','自身中毒时，对对方战斗宝可梦造成的招式伤害增加40。',['锁链糬','锁链麻糬']),
 gravityGem:trainer('重力之玉','CSV9C/192','tool','持有者在战斗场时，双方的撤退费用各增加1。',['重力玉']),
 beachCourt:trainer('海滩场地','CSV4C/165','stadium','双方基础宝可梦的撤退费用减少1。',['沙滩场地']),
 townStore:trainer('城镇百货','CSV5C/128','stadium','每位玩家在自己的回合限用1次。从牌库找1张宝可梦道具，展示后加入手牌并洗牌。',['城镇百货公司']),
 nightAcademy:trainer('夜间学院','CSV8C/205','stadium','每位玩家在自己的回合限用1次。把1张手牌放到自己牌库顶。'),
 grandTree:trainer('伟大巨树','CSV9C/205','stadium','每位玩家在自己的回合限用1次。用牌库中的1阶卡进化己方基础宝可梦，还可继续进化到2阶。然后洗牌。自己的首回合和刚出场的基础宝可梦不能使用。',['伟大之树'],{ace:true}),
 prismEnergy:energy('棱镜能量','CSV10.5C/086','提供1个无色能量。附着在基础宝可梦上时可视为任意属性的1个能量。'),
 spikyEnergy:energy('尖钉能量','CSV10C/287','提供1个无色能量。'+reflect,['刺刺能量']),
 enrichingEnergy:energy('富裕能量','CSV9C/208','提供1个无色能量。从手牌附着时抽4张。',[],true),
};
for(const c of Object.values(CATALOG_RULES)){
 [c.set,c.cardIndex]=c.print.split('/');
 c.sourceUrl='https://tcg.mik.moe/card/'+c.print;
 c.textOnly=true;
}
