import {CARD_PRINTS} from './card-prints.js';
const P=(name,set,num,type,hp,stage,from,retreat,attacks,ability=null,extra={})=>({name,set,num,type,hp,stage,from,retreat,attacks,ability,kind:'pokemon',...extra});
const A=(name,cost,damage=0,effect='',text='')=>({name,cost,damage,effect,text});
const B=(name,effect,text)=>({name,effect,text});
const T=(name,kind,text,extra={})=>({name,kind,text,...extra});
export const CARDS={
 charmander:P('小火龙','CSVM1aC',4,'R',70,0,null,1,[A('烧光','R',0,'stadium','将场上的竞技场弃掉。'),A('吐火','RR',30)],null,{weak:'W'}),
 chiyu:P('古玉鱼','CSVH5C',1004,'R',110,0,null,1,[A('闪焰生成','R',0,'flare','从弃牌区选最多2张基本火能量，附于自己的1只宝可梦。'),A('嫉妒的业火','RR',50,'revenge','若上个对手回合自己的宝可梦被招式伤害击倒，追加90伤害。')],null,{weak:'W'}),
 charmeleon151:P('火恐龙','151C',5,'R',100,1,'小火龙',2,[A('火焰','R',20),A('大字爆炎','RRR',90,'discard1','弃掉这只宝可梦的1个能量。')],null,{weak:'W'}),
 charmeleon:P('火恐龙','CSVM1aC',5,'R',90,1,'小火龙',2,[A('火焰','RR',50)],B('火焰之幕','veil','防止对手招式对这只宝可梦的所有效果（伤害除外）。'),{weak:'W'}),
 psyduck:P('可达鸭','CSV10C',54,'W',70,0,null,1,[A('冲撞','CC',20)],B('湿气','damp','场上双方会使自身昏厥的特性全部消失。'),{weak:'L'}),
 psyduckPromo:P('可达鸭','SV-P',54,'W',70,0,null,1,[A('冲撞','CC',20)],B('湿气','damp','场上双方会使自身昏厥的特性全部消失。'),{weak:'L'}),
 munkidori:P('愿增猿','SV-P',1014,'P',110,0,null,1,[A('念力扭曲','PC',60,'confuse','使对手战斗宝可梦混乱。')],B('亢奋脑力','adrena','每回合1次，附有恶能量时，将己方1只宝可梦的最多3个伤害指示物移至对手1只宝可梦。'),{weak:'D',resist:'F'}),
 fez:P('吉雉鸡ex','CSVM2aC',1016,'D',210,0,null,1,[A('残忍箭矢','CCC',100,'snipe','对手的1只宝可梦受到100伤害，备战不计算弱点与抗性。')],B('化危为吉','flip','上个对手回合己方有宝可梦昏厥时，抽3张。每回合双方各最多使用1次此同名特性。'),{weak:'F',ex:true}),
 charizard:P('喷火龙ex','CSV5C',6,'D',330,2,'火恐龙',2,[A('燃烧黑暗','RR',180,'darkness','对手每已拿取1张奖赏卡，追加30伤害。')],B('烈炎支配','infernal','从手牌进化时可从牌库选择最多3张基本火能量，任意附给己方宝可梦。'),{weak:'G',ex:true,tera:true}),
 tatsugiri:P('米立龙','CBB5C',978,'N',70,0,null,1,[A('冲浪','RW',50)],B('揽客','attract','每回合1次，在战斗场时查看牌库顶6张，选1张支援者加入手牌，其余洗回牌库。')),
 pidgey:P('波波','CSVM1aC',16,'C',50,0,null,1,[A('呼朋引伴','C',0,'family','从牌库选择最多2只基础宝可梦放入备战区。'),A('撞击','CC',20)],null,{weak:'L',resist:'F'}),
 pidgey2:P('波波','CSV4C',16,'C',60,0,null,1,[A('起风','C',20)],null,{weak:'L',resist:'F'}),
 pidgeotto:P('比比鸟','CSVM1aC',17,'C',80,1,'波波',0,[A('拍落','C',20)],null,{weak:'L',resist:'F'}),
 pidgeot:P('大比鸟ex','CSVM1aC',18,'C',280,2,'比比鸟',0,[A('狂风呼啸','CC',120,'guststadium','可以弃掉场上的竞技场。')],B('音速搜索','quick','每回合1次，从牌库选任意1张加入手牌后洗牌。同名特性每回合最多1次。'),{weak:'L',resist:'F',ex:true}),
 applinDragon:P('啃果虫','CSV8C',840,'N',40,0,null,1,[A('找朋友','C',0,'friend','从牌库选择1张宝可梦加入手牌。'),A('滚动冲撞','GR',30)]),
 applinGrass:P('啃果虫','CSV9.5C',840,'G',40,0,null,1,[A('喷射液','G',20)],null,{weak:'R'}),
 shaymin:P('谢米','CSV10C',492,'G',80,0,null,1,[A('踢倒','CC',30)],B('花之纱幔','flower','防止对手招式对己方备战区没有规则框的宝可梦造成的所有伤害。'),{weak:'R'}),
 grookey:P('敲音猴','30thP',810,'G',70,0,null,1,[A('木枝突刺','GG',40)],null,{weak:'R'}),
 dipplin:P('裹蜜虫','CSV9.5C',1011,'G',80,1,'啃果虫',2,[A('朋友环','G',0,'wave','造成己方备战宝可梦数量×20的伤害。')],B('祭典乐舞','festival','祭典会场在场时，可连续使出这只宝可梦自身的招式2次。首次击倒对手时，等对方补位后再攻击。'),{weak:'R'}),
 thwackey:P('啪咚猴','CSV9.5C',811,'G',100,1,'敲音猴',2,[A('拍打','GG',50)],B('咚咚大鼓','groove','每回合1次，战斗宝可梦拥有祭典乐舞特性时，从牌库选任意1张加入手牌后洗牌。'),{weak:'R'}),
 goldeen:P('角金鱼','CSV9.5C',118,'W',50,0,null,1,[A('潮旋','CC',10,'whirlpool','投币，正面则弃掉对手战斗宝可梦的1个能量。')],B('祭典乐舞','festival','祭典会场在场时，可连续使用自身的招式2次。'),{weak:'L'}),
 seaking:P('金鱼王','CSV9.5C',119,'W',110,1,'角金鱼',1,[A('快速抽牌','C',60,'draw2','抽2张牌。')],B('祭典乐舞','festival','祭典会场在场时，可连续使用自身的招式2次。'),{weak:'L'}),
 rellor:P('虫滚泥','CSV9C',953,'G',40,0,null,1,[A('招来','C',0,'draw1','从自己牌库上方抽取1张卡牌。'),A('滚动','G',10)],null,{weak:'R'}),
 rabsca:P('虫甲圣','CSV9.5C',954,'G',70,1,'虫滚泥',1,[A('精神强念','G',10,'psychic','追加造成对手战斗宝可梦身上附着的能量数量×30伤害。')],B('球形护盾','sphere','只要这只宝可梦在场上，自己所有的备战宝可梦，不受到对手宝可梦的招式的伤害和效果影响。'),{weak:'R'}),
 budew:P('含羞苞','CSV9.5C',406,'G',30,0,null,0,[A('痒痒花粉','',10,'itemlock','在下一个对手的回合，对手无法从手牌使出物品。')],null,{weak:'R'}),
 hawlucha:P('摔角鹰人','CSV1C',701,'F',70,0,null,1,[A('翅膀攻击','FCC',70)],B('飞身入场','entry','从手牌放入备战区时，可向对手的2只备战宝可梦各放置1个伤害指示物。'),{weak:'P'}),
 dreepy:P('多龙梅西亚','CSV8C',885,'N',70,0,null,1,[A('小哀怨','P',10),A('咬住','RP',40)]),
 drakloak:P('多龙奇','CSV8C',886,'N',90,1,'多龙梅西亚',1,[A('龙之头击','RP',70)],B('侦察指令','recon','每回合1次，查看牌库顶2张，选1张加入手牌，其余放回牌库底。')),
 dragapult:P('多龙巴鲁托ex','CSV9.5C',887,'N',320,2,'多龙奇',1,[A('喷射头击','C',70),A('幻影潜袭','RP',200,'phantom','将6个伤害指示物，以任意方式放置于对手的备战宝可梦身上。')],null,{ex:true,tera:true}),
 maractus:P('沙铃仙人掌','CSV10C',556,'G',110,0,null,2,[A('穷追不舍','C',20,'trap')],B('炸裂针刺','spikes','在战斗场受到招式伤害而昏厥时，给攻击者放置6个伤害指示物。'),{weak:'R'}),
 snorunt:P('雪童子','CSV6C',361,'W',60,0,null,1,[A('冰砾','W',10,'iceshard')],null,{weak:'M'}),
 froslass:P('雪妖女','CSV7C',478,'W',90,1,'雪童子',1,[A('冰霜粉碎','WC',60)],B('冻结帷幕','freezing','每次宝可梦检查，双方拥有特性的宝可梦（雪妖女除外）各放置1个伤害指示物。'),{weak:'M'}),
 marnieImpidimp:P('玛俐的捣蛋小妖','CSV10C',859,'D',70,0,null,1,[A('骗取','C',0,'draw1'),A('推打','D',10)],null,{weak:'G',marnie:true}),
 marnieMorgrem:P('玛俐的诈唬魔','CSV10C',860,'D',100,1,'玛俐的捣蛋小妖',1,[A('推打','DD',60)],null,{weak:'G',marnie:true}),
 marnieGrimmsnarl:P('玛俐的长毛巨魔ex','CSV10C',861,'D',320,2,'玛俐的诈唬魔',2,[A('暗影子弹','DD',180,'shadowbullet')],B('庞克泵感','punk','从手牌进化时，从牌库将最多5张基本恶能量附给己方玛俐的宝可梦。'),{weak:'G',marnie:true,ex:true}),
 bloodmoon:P('月月熊 赫月ex','CSV8C',901,'C',260,0,null,3,[A('血月','CCCCC',240,'bloodmoon')],B('老练招式','seasoned','对手每已获得1张奖赏，血月的无色能量费用减少1个。'),{weak:'F',ex:true}),
 spikemuth:T('尖钉镇道馆','stadium','双方每回合各1次，从牌库选择1张玛俐的宝可梦，展示后加入手牌，并洗牌。'),
 nest:T('巢穴球','item','从牌库选择1只基础宝可梦直接放入备战区，并洗牌。'),
 secretbox:T('秘密箱','item','弃掉另外3张手牌，从牌库选择物品、宝可梦道具、支援者、竞技场各最多1张，展示后加入手牌并洗牌。',{ace:true}),
 tmTurbo:T('招式学习器 能量涡轮','tool','1无色：从牌库选择最多2张基本能量，任意附给备战宝可梦，并洗牌。回合结束时弃掉此道具。'),
 tmDevo:T('招式学习器 退化','tool','1无色：将对手所有已进化宝可梦最上方的进化卡各1张放回手牌。回合结束时弃掉此道具。'),
 togepi:P('波克比','CSV4C',175,'P',50,0,null,1,[A('撒娇之声','C',0,'charmVoice'),A('滚动冲撞','CC',20)],null,{weak:'M'}),
 gimmighoul:P('索财灵','CSVM2cC',999,'P',70,0,null,2,[A('小使者','C',0,'messenger'),A('撞击','CCC',50)],null,{weak:'D',resist:'F'}),
 togekiss:P('波克基斯','SVP',468,'P',140,2,'波克基古',1,[A('高速之翼','CCC',140)],B('奇迹之吻','wonderkiss','对手战斗宝可梦昏厥时投币，正面多拿1张奖赏；不叠加。'),{weak:'M',basicFrom:'波克比'}),
 genesect:P('盖诺赛克特ex','CSV10.5C',649,'M',220,0,null,2,[A('防卫充能','MMC',150,'protectCharge')],B('金属信号','metalSignal','每回合1次，检索最多2张钢属性进化宝可梦，展示入手并洗牌。'),{weak:'R',resist:'G',ex:true}),
 galarMeowth:P('伽勒尔 喵喵','30thC',52,'M',70,0,null,1,[A('聚宝功','C',10,'payday'),A('宝物突进','M',0,'handRush')],null,{weak:'R',resist:'G'}),
 gholdengo:P('赛富豪ex','CSVM2cC',1000,'M',260,1,'索财灵',2,[A('淘金潮','M',0,'makeRain')],B('嘉奖硬币','coinBonus','每回合1次抽1张；在战斗场额外抽1张。'),{weak:'R',resist:'G',ex:true}),
 cipher:T('暗码迷的解读','supporter','从牌库选择任意2张，重洗其余牌库，将所选卡牌按任意顺序放回牌库顶。'),
 levincia:T('酿光市','stadium','双方在自己的回合各1次，从弃牌区选最多2张基本雷能量，展示后加入手牌。'),
 pokegear:T('宝可装置3.0','item','查看牌库顶7张，选择最多1张支援者，展示后加入手牌，并重洗剩余牌库。'),
 superretrieval:T('超级能量回收','item','弃掉另外2张手牌，回收弃牌区最多4张基本能量；不能选本次费用弃掉的能量。'),
 vessel:T('大地容器','item','弃掉另外1张手牌，检索最多2张基本能量，展示后加入手牌并洗牌。'),
 energypro:T('能量输送PRO','item','检索任意数量、属性各不相同的基本能量，展示后加入手牌并洗牌。',{ace:true}),
 fighting:T('基本斗能量','energy','提供1个斗能量。',{energy:'F',basic:true,type:'F'}),
 lightning:T('基本雷能量','energy','提供1个雷能量。',{energy:'L',basic:true,type:'L'}),
 metal:T('基本钢能量','energy','提供1个钢能量。',{energy:'M',basic:true,type:'M'}),
 water:T('基本水能量','energy','提供1个水能量。',{energy:'W',basic:true,type:'W'}),
 ironLeaves:P('铁斑叶ex','SVP',1010,'G',220,0,null,1,[A('棱镜利刃','GGC',180,'nextLock')],B('快速游标','vernier','从手牌放入备战区时可换入战斗场，将己方场上任意数量能量转附给自己。'),{weak:'R',ex:true,future:true}),
 galvantula:P('电蜘蛛','CSV8C',596,'G',100,1,'电电虫',1,[A('麻麻网','GC',50,'shockingWeb')],B('复眼','compound','对拥有特性的对手战斗宝可梦造成伤害增加50。'),{weak:'R'}),
 miraidon:P('密勒顿ex','CSV1C',1008,'L',220,0,null,1,[A('光子引爆','LLC',220,'nextLock')],B('串联装置','tandem','每回合1次，检索最多2只雷属性基础宝可梦直接放入备战区并洗牌。'),{weak:'F',ex:true}),
 ironHands:P('铁臂膀ex','CSV6C',992,'L',230,0,null,4,[A('臂膀压制','LLC',160),A('多谢款待','LCCC',120,'amp')],null,{weak:'F',ex:true,future:true}),
 joltik:P('电电虫','CBB5C',595,'L',30,0,null,1,[A('电电充能','C',0,'joltCharge')],null,{weak:'F'}),
 pikachu:P('皮卡丘ex','CSV9C',25,'L',200,0,null,1,[A('黄晶伏特','GLM',300,'discard3')],B('顽强之心','endure','满HP受到招式伤害昏厥时，改为剩余10HP。'),{weak:'F',ex:true,tera:true}),
 mew:P('梦幻ex','151C',151,'P',180,0,null,0,[A('基因侵入','CCC',0,'copy')],B('再起动','restart','每回合1次抽牌直到手牌3张。'),{weak:'D',resist:'F',ex:true}),
 latias:P('拉帝亚斯ex','CSV9C',380,'P',210,0,null,2,[A('无限之刃','PPC',200,'nextLock')],B('天际线','skyline','己方基础宝可梦撤退费用全免。'),{weak:'D',resist:'F',ex:true}),
 lillieClefairy:P('莉莉艾的皮皮ex','CSV10C',35,'P',190,0,null,1,[A('满月回旋曲','PC',20,'fullMoon')],B('妖精领域','fairyZone','对手龙属性宝可梦弱点变为超×2。'),{weak:'M',ex:true}),
 genesectPlain:P('盖诺赛克特','CSV9C',649,'M',110,0,null,1,[A('磁力爆破','MCC',100)],B('ACE消除器','aceCancel','附有道具时，对手不能从手牌使出ACE SPEC。'),{weak:'R',resist:'G'}),
 prime:T('顶尖捕捉器','item','交换对方战斗宝可梦后，交换自己战斗宝可梦。',{ace:true}),
 expShare:T('学习装置','tool','己方战斗宝可梦受到对手招式伤害昏厥时，可将它的1张基本能量转附给携带者。'),
 braveryCharm:T('勇气护符','tool','携带者为基础宝可梦时，最大HP增加50。'),
 futureBooster:T('驱劲能量 未来','tool','未来宝可梦撤退费用全免，对对方战斗场的招式伤害增加20。'),
 crispin:T('赤松','supporter','从牌库选择属性各不相同的基本能量最多2张，展示后将其中1张加入手牌，剩余的附着给自己的宝可梦，之后洗牌。'),
 jamming:T('阻碍之塔','stadium','双方所有宝可梦身上附着的宝可梦道具的效果全部消除。'),
 hammer:T('粉碎之锤','item','投1次硬币，正面则弃掉对手场上1只宝可梦身上的1个能量。'),
 psychic:T('基本超能量','energy','提供1个超能量。',{energy:'P',basic:true,type:'P'}),
 arven:T('派帕','supporter','从牌库选择最多1张物品与最多1张宝可梦道具，加入手牌后洗牌。'),
 iono:T('奇树','supporter','双方将手牌洗匀放在牌库底，然后各抽取自己剩余奖赏卡数量的牌。'),
 boss:T('老大的指令','supporter','选择对手的1只备战宝可梦，与其战斗宝可梦交换。'),
 turo:T('弗图博士的剧本','supporter','将己方1只宝可梦及其进化前的宝可梦放回手牌，附着的能量和道具弃掉。'),
 lillie:T('莉莉艾的决心','supporter','将手牌洗回牌库，抽6张牌。自己的奖赏卡正好剩6张时，改为抽8张。'),
 lana:T('水莲的照顾','supporter','从弃牌区选择合计最多3张没有规则框的宝可梦与基本能量，加入手牌。'),
 kieran:T('乌栗','supporter','选择1项：交换己方战斗宝可梦；或本回合对对手战斗宝可梦ex／V造成的招式伤害增加30。'),
 blackbelt:T('空手道王的修炼','supporter','本回合己方招式对对手战斗宝可梦ex的伤害增加40（计算弱点与抗性前）。'),
 artazon:T('深钵镇','stadium','双方每回合各1次，从牌库选择1只没有规则框的基础宝可梦，放入备战区。'),
 grounds:T('祭典会场','stadium','双方附有能量的宝可梦恢复所有特殊状态，并不会陷入特殊状态。'),
 candy:T('神奇糖果','item','从手牌将2阶进化宝可梦直接放到对应的基础宝可梦上。首回合或本回合刚登场的基础宝可梦不能使用。'),
 catcher:T('反击捕捉器','item','仅己方剩余奖赏卡比对方多时可用。将对方1只备战宝可梦与其战斗宝可梦交换。'),
 ultra:T('高级球','item','先弃掉其他2张手牌，再从牌库检索1张宝可梦加入手牌，之后洗牌。'),
 rod:T('厉害钓竿','item','从弃牌区选合计最多3张宝可梦与基本能量，洗回牌库。'),
 energysearch:T('能量输送','item','从牌库选择1张基本能量加入手牌后洗牌。'),
 poffin:T('友好宝芬','item','从牌库选择最多2只HP不超过70的基础宝可梦，放入备战区。'),
 picnic:T('野餐篮','item','双方所有宝可梦各恢复30HP。'),
 stamp:T('不公印章','item','仅上个对手回合己方有宝可梦昏厥时可用。双方手牌各洗回牌库，自己抽5张，对手抽2张。',{ace:true}),
 bug:T('捕虫套装','item','查看牌库顶7张，选合计最多2张草属性宝可梦与基本草能量，加入手牌，其余洗回牌库。'),
 stretcher:T('夜间担架','item','从弃牌区选1张宝可梦或基本能量，加入手牌。'),
 pad:T('宝可平板','item','从牌库选1张没有规则框的宝可梦加入手牌，之后洗牌。'),
 tm:T('招式学习器 进化','tool','获得招式「进化」：1无色能量，从牌库选择最多2张能分别进化己方备战宝可梦的卡，使其进化。回合结束时弃掉此道具。'),
 maxbelt:T('极限腰带','tool','对对手战斗宝可梦ex造成的招式伤害增加50（计算弱点与抗性前）。',{ace:true}),
 brave:T('英勇手镯','tool','附着于没有规则框的宝可梦时，对对手战斗宝可梦ex造成的招式伤害增加30。'),
 vitality:T('活力头带','tool','对对手战斗宝可梦造成的招式伤害增加10。'),
 balloon:T('气球','tool','撤退费用减少2。'),
 duskull:P('夜巡灵','CSV8C',355,'P',60,0,null,1,[A('渡魂','P',0,'reviveDuskull'),A('喃喃自语','PP',30)],null,{weak:'D',resist:'F'}),
 dusclops:P('彷徨夜灵','CSV8C',356,'P',90,1,'夜巡灵',2,[A('磷火','PP',50)],B('咒怨炸弹','cursedBlast','令自身昏厥，给对手1只宝可梦放置5个伤害指示物。'),{weak:'D',resist:'F',blastCounters:5}),
 dusknoir:P('黑夜魔灵','CSV8C',477,'P',160,2,'彷徨夜灵',3,[A('影子束缚','PPC',150,'trap')],B('咒怨炸弹','cursedBlast','令自身昏厥，给对手1只宝可梦放置13个伤害指示物。'),{weak:'D',resist:'F',blastCounters:13}),
 ralts:P('拉鲁拉丝','CSV2C',280,'P',70,0,null,1,[A('精神射击','PC',30)],null,{weak:'D',resist:'F'}),
 kirlia:P('奇鲁莉安','CSV2C',281,'P',90,1,'拉鲁拉丝',1,[A('魔法射击','PC',30),{...A('精神强念','PPC',60,'psychic'),energyMultiplier:20}],null,{weak:'D',resist:'F'}),
 gardevoir:P('沙奈朵ex','CSV2C',282,'P',310,2,'奇鲁莉安',2,[A('奇迹之力','PPC',190,'miracleForce')],B('精神拥抱','psychicEmbrace','从弃牌区将1张基本超能量附于己方超宝可梦，放置2个伤害指示物；不能令其昏厥，回合内可使用任意次。'),{weak:'D',resist:'F',ex:true}),
 screamTail:P('吼叫尾','CSVL2C',985,'P',90,0,null,1,[A('巴掌','P',30),A('凶暴吼叫','PC',0,'scream')],null,{weak:'D',resist:'F',ancient:true}),
 frillish:P('轻飘飘','CSV10.6C',592,'P',80,0,null,3,[A('大海之影','P',20,'itemlock')],null,{weak:'D',resist:'F'}),
 jellicent:P('胖嘟嘟ex','CSV10.6C',593,'P',270,1,'轻飘飘',3,[A('力量压制','PC',80,'powerPress')],B('海之咒术','seaCurse','在战斗场时，对手不能从手牌使出物品或附着宝可梦道具。'),{weak:'D',resist:'F',ex:true}),
 hilda:T('斗子','supporter','从牌库选择进化宝可梦和能量各1张，展示后加入手牌，并洗牌。'),
 neoUpper:T('新冲天能量','energy','提供1个无色能量；附着于2阶进化宝可梦时，提供2个所有属性能量。',{energy:'C',type:'C',ace:true}),
 luminous:T('夜光能量','energy','提供1个所有属性能量；附着其他特殊能量时，改为1个无色能量。',{energy:'C',type:'C'}),
 fire:T('基本火能量','energy','提供1个火能量。',{energy:'R',basic:true,type:'R'}),
 dark:T('基本恶能量','energy','提供1个恶能量。',{energy:'D',basic:true,type:'D'}),
 grass:T('基本草能量','energy','提供1个草能量。',{energy:'G',basic:true,type:'G'}),
 jet:T('喷射能量','energy','提供1个无色能量。从手牌附到备战宝可梦时，将它与战斗宝可梦交换。',{energy:'C',type:'C'}),
 mist:T('薄雾能量','energy','提供1个无色能量，防止对手招式对所附宝可梦的所有效果（伤害除外）。',{energy:'C',type:'C'}),
};
// Exact print variants from the requested Dragapult deck, sharing effect implementations.
CARDS.munkidoriCSV8=structuredClone(CARDS.munkidori);
CARDS.fezCSV8=structuredClone(CARDS.fez);
CARDS.munkidoriM2c=structuredClone(CARDS.munkidori);
CARDS.fezM2c=structuredClone(CARDS.fez);
CARDS.munkidoriM2b=structuredClone(CARDS.munkidori);
CARDS.dreepyM2b=structuredClone(CARDS.dreepy);
CARDS.drakloakM2b=structuredClone(CARDS.drakloak);
CARDS.hawlucha95=structuredClone(CARDS.hawlucha);
CARDS.gardevoirL1=structuredClone(CARDS.gardevoir);
CARDS.munkidoriCBB6=structuredClone(CARDS.munkidori);
for(const [key,c] of Object.entries(CARDS)){
 const print=CARD_PRINTS[key];
 if(print){
  const {attacks,ability,...metadata}=print;Object.assign(c,metadata);
  if(attacks)c.attacks=attacks.map((a,i)=>{const original=c.attacks[i]||{}, {damageBase,...rest}=a;return {...original,...rest,damage:damageBase??original.damage??0};});
  if(c.kind==='pokemon')c.ability=ability?{...c.ability,...ability}:null;
 }
 c.key=key;
}
export const DECKS=[
 {id:'preset-fire',name:'炽焰喷火龙',subtitle:'烈炎支配 · 音速搜索',color:'fire',ace:'maxbelt',list:{charmander:3,chiyu:1,charmeleon151:1,charmeleon:1,psyduck:1,munkidori:1,fez:1,charizard:2,tatsugiri:1,pidgey:1,pidgey2:1,pidgeotto:2,pidgeot:2,arven:3,iono:2,boss:2,turo:1,lillie:4,artazon:2,candy:3,catcher:1,ultra:4,rod:2,energysearch:1,poffin:4,tm:2,maxbelt:1,dark:1,fire:6,jet:2,mist:1}},
 {id:'preset-festival',name:'祭典乐舞',subtitle:'朋友环 · 咚咚大鼓',color:'grass',ace:'stamp',list:{applinDragon:2,applinGrass:2,shaymin:1,grookey:4,dipplin:3,thwackey:4,goldeen:2,psyduckPromo:1,seaking:1,iono:1,boss:2,lana:1,kieran:3,blackbelt:1,lillie:4,grounds:4,picnic:1,poffin:4,stamp:1,bug:3,stretcher:1,pad:4,balloon:1,vitality:1,brave:2,grass:5,jet:1}},
 {id:'preset-dragapult',name:'多龙巴鲁托',subtitle:'幻影潜袭 · 侦察指令',color:'dragon',ace:'stamp',list:{budew:2,munkidoriCSV8:2,hawlucha:1,fezCSV8:1,dreepy:4,drakloak:4,dragapult:3,iono:3,boss:3,crispin:3,lillie:4,jamming:2,catcher:2,ultra:3,hammer:3,poffin:4,stamp:1,stretcher:2,pad:4,dark:3,fire:3,psychic:3}},
 {id:'preset-froslass',name:'雪妖女',subtitle:'冻结帷幕 · 庞克泵感',color:'grass',ace:'secretbox',list:{budew:1,maractus:1,snorunt:3,froslass:2,munkidoriCSV8:4,marnieImpidimp:3,marnieMorgrem:2,marnieGrimmsnarl:2,bloodmoon:1,arven:4,iono:3,boss:3,lillie:4,spikemuth:3,nest:1,candy:1,catcher:2,rod:1,poffin:1,secretbox:1,stretcher:2,pad:2,balloon:1,tmTurbo:1,tm:1,tmDevo:1,dark:9}},
 {id:'preset-gholdengo',name:'赛富豪',subtitle:'淘金潮 · 嘉奖硬币',color:'grass',ace:'energypro',list:{togepi:1,munkidoriM2c:1,gimmighoul:4,togekiss:1,fezM2c:1,genesect:2,galarMeowth:1,gholdengo:4,arven:3,boss:3,turo:1,cipher:4,artazon:1,levincia:1,nest:3,candy:1,pokegear:1,picnic:1,superretrieval:4,vessel:1,poffin:4,stretcher:1,energypro:1,pad:1,balloon:3,dark:1,fighting:1,fire:1,grass:1,lightning:2,metal:3,psychic:1,water:1}},
 {id:'preset-joltik',name:'电电虫',subtitle:'电电充能 · 多谢款待',color:'grass',ace:'prime',list:{ironLeaves:1,galvantula:1,miraidon:2,ironHands:2,joltik:2,pikachu:2,mew:1,latias:1,lillieClefairy:1,fezCSV8:1,genesectPlain:1,bloodmoon:1,arven:4,iono:1,boss:4,crispin:4,nest:4,ultra:3,pokegear:3,vessel:1,prime:1,stretcher:1,expShare:1,braveryCharm:1,balloon:1,futureBooster:1,grass:5,lightning:5,metal:2,psychic:2}},
 {id:'preset-selfdestruct-dragapult',name:'自爆多龙',subtitle:'咒怨炸弹 · 幻影潜袭',color:'dragon',ace:'neoUpper',list:{budew:2,munkidoriM2b:1,duskull:2,latias:1,dusclops:2,dusknoir:1,hawlucha95:1,fezCSV8:1,dreepyM2b:4,drakloakM2b:4,dragapult:3,bloodmoon:1,iono:4,boss:3,turo:1,hilda:1,lillie:4,jamming:2,catcher:3,ultra:3,poffin:4,stretcher:2,pad:3,fire:1,psychic:2,luminous:3,neoUpper:1}},
 {id:'preset-gardevoir',name:'沙奈朵',subtitle:'精神拥抱 · 海之咒术',color:'grass',ace:'secretbox',list:{ralts:3,mew:1,screamTail:1,munkidoriCBB6:3,lillieClefairy:1,frillish:2,kirlia:2,jellicent:1,gardevoir:1,gardevoirL1:1,fezCSV8:1,arven:2,iono:4,turo:1,lillie:4,artazon:2,nest:2,candy:2,catcher:1,ultra:4,rod:1,vessel:3,secretbox:1,stretcher:2,braveryCharm:1,balloon:1,tm:1,tmDevo:1,dark:3,psychic:7}}
];
export const TYPES={R:'火',G:'草',W:'水',D:'恶',P:'超',L:'雷',F:'斗',M:'钢',C:'无色',N:'龙'};
export const KIND={pokemon:'宝可梦',supporter:'支援者',item:'物品',tool:'宝可梦道具',stadium:'竞技场',energy:'能量'};
