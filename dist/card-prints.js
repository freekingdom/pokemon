// Simplified Chinese prints. Source and full raw records: card-source.json
export const CARD_PRINTS = {
  "charmander": {
    "name": "小火龙",
    "set": "CSVM1aC",
    "cardIndex": "001",
    "image": "./assets/cards/charmander.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/001",
    "rawText": "【火】 烧光 \n将场上的竞技场放于弃牌区。\n\n【火】【火】 吐火 30\n\n\n",
    "hp": 70,
    "type": "R",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "烧光",
        "cost": "R",
        "damageText": "",
        "damageBase": null,
        "text": "将场上的竞技场放于弃牌区。"
      },
      {
        "name": "吐火",
        "cost": "RR",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      }
    ],
    "ability": null
  },
  "chiyu": {
    "name": "古玉鱼",
    "set": "CSVH5C",
    "cardIndex": "009",
    "image": "./assets/cards/chiyu.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/009",
    "rawText": "【火】 闪焰生成 \n选择自己弃牌区中最多2张「基本【火】能量」，附着于自己的1只宝可梦身上。\n\n【火】【火】 嫉妒业火 50+\n在上一个对手的回合，如果因为招式的伤害，而导致自己的宝可梦【昏厥】的话，则追加造成90伤害。\n\n",
    "hp": 110,
    "type": "R",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "闪焰生成",
        "cost": "R",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己弃牌区中最多2张「基本【火】能量」，附着于自己的1只宝可梦身上。"
      },
      {
        "name": "嫉妒业火",
        "cost": "RR",
        "damageText": "50+",
        "damageBase": 50,
        "text": "在上一个对手的回合，如果因为招式的伤害，而导致自己的宝可梦【昏厥】的话，则追加造成90伤害。"
      }
    ],
    "ability": null
  },
  "charmeleon151": {
    "name": "火恐龙",
    "set": "151C",
    "cardIndex": "005",
    "image": "./assets/cards/charmeleon151.png",
    "sourceUrl": "https://tcg.mik.moe/card/151C/005",
    "rawText": "【火】 烈焰 20\n\n\n【火】【火】【火】 大字爆炎 90\n选择这只宝可梦身上附着的1个能量，放于弃牌区。\n\n",
    "hp": 100,
    "type": "R",
    "stage": 1,
    "from": "小火龙",
    "retreat": 2,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "烈焰",
        "cost": "R",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      },
      {
        "name": "大字爆炎",
        "cost": "RRR",
        "damageText": "90",
        "damageBase": 90,
        "text": "选择这只宝可梦身上附着的1个能量，放于弃牌区。"
      }
    ],
    "ability": null
  },
  "charmeleon": {
    "name": "火恐龙",
    "set": "CSVM1aC",
    "cardIndex": "002",
    "image": "./assets/cards/charmeleon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/002",
    "rawText": "特性: 闪焰之幕\n这只宝可梦，不受到对手宝可梦所使用招式的效果影响。\n\n【火】【火】 烈焰 50\n\n\n",
    "hp": 90,
    "type": "R",
    "stage": 1,
    "from": "小火龙",
    "retreat": 2,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "烈焰",
        "cost": "RR",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": {
      "name": "闪焰之幕",
      "text": "这只宝可梦，不受到对手宝可梦所使用招式的效果影响。"
    }
  },
  "psyduck": {
    "name": "可达鸭",
    "set": "CSV10C",
    "cardIndex": "043",
    "image": "./assets/cards/psyduck.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/043",
    "rawText": "特性: 湿气\n只要这只宝可梦在场上，就将双方所有宝可梦的令自身【昏厥】的效果的特性全部消除。\n\n【无】【无】 冲撞 20\n\n\n",
    "hp": 70,
    "type": "W",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": null,
    "attacks": [
      {
        "name": "冲撞",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": {
      "name": "湿气",
      "text": "只要这只宝可梦在场上，就将双方所有宝可梦的令自身【昏厥】的效果的特性全部消除。"
    }
  },
  "psyduckPromo": {
    "name": "可达鸭",
    "set": "SVP",
    "cardIndex": "479",
    "image": "./assets/cards/psyduckPromo.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/479",
    "rawText": "特性: 湿气\n只要这只宝可梦在场上，就将双方所有宝可梦的令自身【昏厥】的效果的特性全部消除。\n\n【无】【无】 冲撞 20\n\n\n",
    "hp": 70,
    "type": "W",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": null,
    "attacks": [
      {
        "name": "冲撞",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": {
      "name": "湿气",
      "text": "只要这只宝可梦在场上，就将双方所有宝可梦的令自身【昏厥】的效果的特性全部消除。"
    }
  },
  "munkidori": {
    "name": "愿增猿",
    "set": "SVP",
    "cardIndex": "414",
    "image": "./assets/cards/munkidori.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/414",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "fez": {
    "name": "吉雉鸡ex",
    "set": "CSVM2aC",
    "cardIndex": "006",
    "image": "./assets/cards/fez.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2aC/006",
    "rawText": "特性: 化危为吉\n在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。\n\n【无】【无】【无】 残忍箭矢 \n给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 210,
    "type": "D",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "残忍箭矢",
        "cost": "CCC",
        "damageText": "",
        "damageBase": null,
        "text": "给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": {
      "name": "化危为吉",
      "text": "在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。"
    }
  },
  "charizard": {
    "name": "喷火龙ex",
    "set": "CSV5C",
    "cardIndex": "075",
    "image": "./assets/cards/charizard.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV5C/075",
    "rawText": "特性: 烈炎支配\n在自己的回合，当将这张卡牌从手牌使出并进行进化时，可使用1次。选择自己牌库中最多3张「基本【火】能量」，以任意方式附着于自己的宝可梦身上。并重洗牌库。\n\n【火】【火】 燃烧黑暗 180+\n追加造成对手已经获得的奖赏卡张数×30伤害。\n\n",
    "hp": 330,
    "type": "D",
    "stage": 2,
    "from": "火恐龙",
    "retreat": 2,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "燃烧黑暗",
        "cost": "RR",
        "damageText": "180+",
        "damageBase": 180,
        "text": "追加造成对手已经获得的奖赏卡张数×30伤害。"
      }
    ],
    "ability": {
      "name": "烈炎支配",
      "text": "在自己的回合，当将这张卡牌从手牌使出并进行进化时，可使用1次。选择自己牌库中最多3张「基本【火】能量」，以任意方式附着于自己的宝可梦身上。并重洗牌库。"
    }
  },
  "tatsugiri": {
    "name": "米立龙",
    "set": "CBB5C",
    "cardIndex": "2801",
    "image": "./assets/cards/tatsugiri.png",
    "sourceUrl": "https://tcg.mik.moe/card/CBB5C/2801",
    "rawText": "特性: 揽客\n如果这只宝可梦在战斗场上的话，则在自己的回合可以使用1次。查看自己牌库上方6张卡牌，选择其中1张支援者，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。\n\n【火】【水】 冲浪 50\n\n\n",
    "hp": 70,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "冲浪",
        "cost": "RW",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": {
      "name": "揽客",
      "text": "如果这只宝可梦在战斗场上的话，则在自己的回合可以使用1次。查看自己牌库上方6张卡牌，选择其中1张支援者，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。"
    }
  },
  "pidgey": {
    "name": "波波",
    "set": "CSVM1aC",
    "cardIndex": "008",
    "image": "./assets/cards/pidgey.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/008",
    "rawText": "【无】 呼朋引伴 \n选择自己牌库中最多2张【基础】宝可梦，放于备战区。并重洗牌库。\n\n【无】【无】 撞击 20\n\n\n",
    "hp": 50,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "呼朋引伴",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己牌库中最多2张【基础】宝可梦，放于备战区。并重洗牌库。"
      },
      {
        "name": "撞击",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "pidgey2": {
    "name": "波波",
    "set": "CSV4C",
    "cardIndex": "099",
    "image": "./assets/cards/pidgey2.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV4C/099",
    "rawText": "【无】 起风 20\n\n\n",
    "hp": 60,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "起风",
        "cost": "C",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "pidgeotto": {
    "name": "比比鸟",
    "set": "CSVM1aC",
    "cardIndex": "009",
    "image": "./assets/cards/pidgeotto.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/009",
    "rawText": "【无】 振翅 20\n\n\n",
    "hp": 80,
    "type": "C",
    "stage": 1,
    "from": "波波",
    "retreat": 0,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "振翅",
        "cost": "C",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "pidgeot": {
    "name": "大比鸟ex",
    "set": "CSVM1aC",
    "cardIndex": "010",
    "image": "./assets/cards/pidgeot.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/010",
    "rawText": "特性: 音速搜索\n在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「音速搜索」的话，则无法使用这个特性。\n\n【无】【无】 狂风呼啸 120\n若希望，可将场上的竞技场放于弃牌区。\n\n",
    "hp": 280,
    "type": "C",
    "stage": 2,
    "from": "比比鸟",
    "retreat": 0,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "狂风呼啸",
        "cost": "CC",
        "damageText": "120",
        "damageBase": 120,
        "text": "若希望，可将场上的竞技场放于弃牌区。"
      }
    ],
    "ability": {
      "name": "音速搜索",
      "text": "在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「音速搜索」的话，则无法使用这个特性。"
    }
  },
  "applinDragon": {
    "name": "啃果虫",
    "set": "CSV8C",
    "cardIndex": "155",
    "image": "./assets/cards/applinDragon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/155",
    "rawText": "【无】 找朋友 \n选择自己牌库中的1张宝可梦，在给对手看过之后，加入手牌。并重洗牌库。\n\n【草】【火】 滚动冲撞 30\n\n\n",
    "hp": 40,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "找朋友",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己牌库中的1张宝可梦，在给对手看过之后，加入手牌。并重洗牌库。"
      },
      {
        "name": "滚动冲撞",
        "cost": "GR",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      }
    ],
    "ability": null
  },
  "applinGrass": {
    "name": "啃果虫",
    "set": "CSV9.5C",
    "cardIndex": "011",
    "image": "./assets/cards/applinGrass.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/011",
    "rawText": "【草】 汁液喷吐 20\n\n\n",
    "hp": 40,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "汁液喷吐",
        "cost": "G",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "shaymin": {
    "name": "谢米",
    "set": "CSV10C",
    "cardIndex": "007",
    "image": "./assets/cards/shaymin.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/007",
    "rawText": "特性: 花之纱幔\n只要这只宝可梦在场上，自己所有备战宝可梦（除「拥有规则的宝可梦」外）不会受到对手招式的伤害。\n\n【无】【无】 踢飞 30\n\n\n",
    "hp": 80,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "踢飞",
        "cost": "CC",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      }
    ],
    "ability": {
      "name": "花之纱幔",
      "text": "只要这只宝可梦在场上，自己所有备战宝可梦（除「拥有规则的宝可梦」外）不会受到对手招式的伤害。"
    }
  },
  "grookey": {
    "name": "敲音猴",
    "set": "30thP",
    "cardIndex": "022",
    "image": "./assets/cards/grookey.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thP/022",
    "rawText": "【草】【草】 木枝突刺 40\n\n\n",
    "hp": 70,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "木枝突刺",
        "cost": "GG",
        "damageText": "40",
        "damageBase": 40,
        "text": ""
      }
    ],
    "ability": null
  },
  "dipplin": {
    "name": "裹蜜虫",
    "set": "CSV9.5C",
    "cardIndex": "012",
    "image": "./assets/cards/dipplin.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/012",
    "rawText": "特性: 祭典乐舞\n如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）\n\n【草】 朋友环 20×\n造成自己备战宝可梦数量×20伤害。\n\n",
    "hp": 80,
    "type": "G",
    "stage": 1,
    "from": "啃果虫",
    "retreat": 2,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "朋友环",
        "cost": "G",
        "damageText": "20×",
        "damageBase": 20,
        "text": "造成自己备战宝可梦数量×20伤害。"
      }
    ],
    "ability": {
      "name": "祭典乐舞",
      "text": "如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）"
    }
  },
  "thwackey": {
    "name": "啪咚猴",
    "set": "CSV9.5C",
    "cardIndex": "010",
    "image": "./assets/cards/thwackey.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/010",
    "rawText": "特性: 咚咚大鼓\n如果自己的战斗宝可梦是拥有特性「祭典乐舞」的宝可梦的话，则在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。\n\n【草】【草】 敲打 50\n\n\n",
    "hp": 100,
    "type": "G",
    "stage": 1,
    "from": "敲音猴",
    "retreat": 2,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "敲打",
        "cost": "GG",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": {
      "name": "咚咚大鼓",
      "text": "如果自己的战斗宝可梦是拥有特性「祭典乐舞」的宝可梦的话，则在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。"
    }
  },
  "goldeen": {
    "name": "角金鱼",
    "set": "CSV9.5C",
    "cardIndex": "033",
    "image": "./assets/cards/goldeen.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/033",
    "rawText": "特性: 祭典乐舞\n如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）\n\n【无】【无】 潮旋 10\n抛掷1次硬币如果为正面，则选择对手战斗宝可梦身上附着的1个能量，放于弃牌区。\n\n",
    "hp": 50,
    "type": "W",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": null,
    "attacks": [
      {
        "name": "潮旋",
        "cost": "CC",
        "damageText": "10",
        "damageBase": 10,
        "text": "抛掷1次硬币如果为正面，则选择对手战斗宝可梦身上附着的1个能量，放于弃牌区。"
      }
    ],
    "ability": {
      "name": "祭典乐舞",
      "text": "如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）"
    }
  },
  "seaking": {
    "name": "金鱼王",
    "set": "CSV9.5C",
    "cardIndex": "034",
    "image": "./assets/cards/seaking.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/034",
    "rawText": "特性: 祭典乐舞\n如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）\n\n【无】 快速抽取 60\n从自己牌库上方抽取2张卡牌。\n\n",
    "hp": 110,
    "type": "W",
    "stage": 1,
    "from": "角金鱼",
    "retreat": 1,
    "weak": "L",
    "resist": null,
    "attacks": [
      {
        "name": "快速抽取",
        "cost": "C",
        "damageText": "60",
        "damageBase": 60,
        "text": "从自己牌库上方抽取2张卡牌。"
      }
    ],
    "ability": {
      "name": "祭典乐舞",
      "text": "如果场上有「祭典会场」的话，则这只宝可梦，可以连续使用2次拥有的招式。（如果第1次的招式令对手的战斗宝可梦【昏厥】的话，则在下一只对手的宝可梦被放于战斗场后，继续使用第2次招式。）"
    }
  },
  "arven": {
    "name": "派帕",
    "set": "CSVM1aC",
    "cardIndex": "028",
    "image": "./assets/cards/arven.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/028",
    "rawText": "选择自己牌库中「物品」和「宝可梦道具」各1张，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "选择自己牌库中「物品」和「宝可梦道具」各1张，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "iono": {
    "name": "奇树",
    "set": "CSVM1aC",
    "cardIndex": "025",
    "image": "./assets/cards/iono.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/025",
    "rawText": "双方玩家，各将自己所有的手牌反面朝上重洗，放回牌库下方。然后，各从牌库上方抽取与自己剩余奖赏卡张数相同数量的卡牌。",
    "text": "双方玩家，各将自己所有的手牌反面朝上重洗，放回牌库下方。然后，各从牌库上方抽取与自己剩余奖赏卡张数相同数量的卡牌。"
  },
  "boss": {
    "name": "老大的指令",
    "set": "CSVM1aC",
    "cardIndex": "029",
    "image": "./assets/cards/boss.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/029",
    "rawText": "选择对手的1只备战宝可梦，将其与战斗宝可梦互换。",
    "text": "选择对手的1只备战宝可梦，将其与战斗宝可梦互换。"
  },
  "turo": {
    "name": "弗图博士的剧本",
    "set": "CSVM1aC",
    "cardIndex": "027",
    "image": "./assets/cards/turo.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/027",
    "rawText": "选择自己场上的1只宝可梦，放回手牌。（除宝可梦以外的卡牌，全部放于弃牌区。）",
    "text": "选择自己场上的1只宝可梦，放回手牌。（除宝可梦以外的卡牌，全部放于弃牌区。）"
  },
  "lillie": {
    "name": "莉莉艾的决心",
    "set": "30thDC",
    "cardIndex": "040",
    "image": "./assets/cards/lillie.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thDC/040",
    "rawText": "将自己的手牌全部放回牌库并重洗牌库。然后，从牌库上方抽取6张卡牌。如果自己的剩余奖赏卡张数为6张的话，则抽取的张数变为8张。",
    "text": "将自己的手牌全部放回牌库并重洗牌库。然后，从牌库上方抽取6张卡牌。如果自己的剩余奖赏卡张数为6张的话，则抽取的张数变为8张。"
  },
  "lana": {
    "name": "水莲的照顾",
    "set": "CSV9.5C",
    "cardIndex": "189",
    "image": "./assets/cards/lana.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/189",
    "rawText": "选择自己弃牌区中的宝可梦（除「拥有规则的宝可梦」外）和基本能量合计最多3张，在给对手看过之后，加入手牌。",
    "text": "选择自己弃牌区中的宝可梦（除「拥有规则的宝可梦」外）和基本能量合计最多3张，在给对手看过之后，加入手牌。"
  },
  "kieran": {
    "name": "乌栗",
    "set": "CSV9.5C",
    "cardIndex": "190",
    "image": "./assets/cards/kieran.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/190",
    "rawText": "这张卡牌，从2个效果中选择1个使用。\n\n◆将自己的战斗宝可梦与备战宝可梦互换。\n\n◆在这个回合，自己宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】・V」造成的伤害「+30」。",
    "text": "这张卡牌，从2个效果中选择1个使用。\n\n◆将自己的战斗宝可梦与备战宝可梦互换。\n\n◆在这个回合，自己宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】・V」造成的伤害「+30」。"
  },
  "blackbelt": {
    "name": "空手道王的修炼",
    "set": "CSV9.5C",
    "cardIndex": "188",
    "image": "./assets/cards/blackbelt.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/188",
    "rawText": "在这个回合，自己宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】」造成的伤害「+40」。",
    "text": "在这个回合，自己宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】」造成的伤害「+40」。"
  },
  "artazon": {
    "name": "深钵镇",
    "set": "CSVM1aC",
    "cardIndex": "032",
    "image": "./assets/cards/artazon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/032",
    "rawText": "双方玩家，每次在自己的回合有1次机会，可选择自己牌库中的1张【基础】宝可梦（除「拥有规则的宝可梦」外），放于备战区。并重洗牌库。",
    "text": "双方玩家，每次在自己的回合有1次机会，可选择自己牌库中的1张【基础】宝可梦（除「拥有规则的宝可梦」外），放于备战区。并重洗牌库。"
  },
  "grounds": {
    "name": "祭典会场",
    "set": "CSV9.5C",
    "cardIndex": "201",
    "image": "./assets/cards/grounds.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/201",
    "rawText": "双方所有身上附着了能量的宝可梦，不会陷入特殊状态，已经处于的特殊状态，也全部恢复。",
    "text": "双方所有身上附着了能量的宝可梦，不会陷入特殊状态，已经处于的特殊状态，也全部恢复。"
  },
  "candy": {
    "name": "神奇糖果",
    "set": "CSVM1aC",
    "cardIndex": "016",
    "image": "./assets/cards/candy.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/016",
    "rawText": "选择自己手牌中的1张【2阶进化】宝可梦，放于自己场上能够进化成该宝可梦的【基础】宝可梦身上，跳过【1阶进化】进行进化。（在自己最初的回合，以及对这个回合刚出场的宝可梦无法使用。）",
    "text": "选择自己手牌中的1张【2阶进化】宝可梦，放于自己场上能够进化成该宝可梦的【基础】宝可梦身上，跳过【1阶进化】进行进化。（在自己最初的回合，以及对这个回合刚出场的宝可梦无法使用。）"
  },
  "catcher": {
    "name": "反击捕捉器",
    "set": "CSVM1aC",
    "cardIndex": "011",
    "image": "./assets/cards/catcher.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/011",
    "rawText": "这张卡牌，只有在自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多时才可使用。\n\n选择对手的1只备战宝可梦，将其与战斗宝可梦互换。",
    "text": "这张卡牌，只有在自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多时才可使用。\n\n选择对手的1只备战宝可梦，将其与战斗宝可梦互换。"
  },
  "ultra": {
    "name": "高级球",
    "set": "CSVM1aC",
    "cardIndex": "015",
    "image": "./assets/cards/ultra.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/015",
    "rawText": "这张卡牌，只有将自己的2张手牌放于弃牌区后才可使用。\n\n选择自己牌库中的1张宝可梦，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "这张卡牌，只有将自己的2张手牌放于弃牌区后才可使用。\n\n选择自己牌库中的1张宝可梦，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "rod": {
    "name": "厉害钓竿",
    "set": "CSVM1aC",
    "cardIndex": "012",
    "image": "./assets/cards/rod.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/012",
    "rawText": "选择自己弃牌区中的宝可梦和基本能量合计最多3张，在给对手看过之后，放回牌库并重洗牌库。",
    "text": "选择自己弃牌区中的宝可梦和基本能量合计最多3张，在给对手看过之后，放回牌库并重洗牌库。"
  },
  "energysearch": {
    "name": "能量输送",
    "set": "CSVH5C",
    "cardIndex": "036",
    "image": "./assets/cards/energysearch.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/036",
    "rawText": "选择自己牌库中的1张基本能量，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "选择自己牌库中的1张基本能量，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "poffin": {
    "name": "友好宝芬",
    "set": "CSVM1aC",
    "cardIndex": "013",
    "image": "./assets/cards/poffin.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/013",
    "rawText": "选择自己牌库中，最多2张HP在「70」及以下的【基础】宝可梦，放于备战区。并重洗牌库。",
    "text": "选择自己牌库中，最多2张HP在「70」及以下的【基础】宝可梦，放于备战区。并重洗牌库。"
  },
  "picnic": {
    "name": "野餐篮",
    "set": "CSVM2aC",
    "cardIndex": "020",
    "image": "./assets/cards/picnic.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2aC/020",
    "rawText": "将双方所有宝可梦的HP，各回复「30」。",
    "text": "将双方所有宝可梦的HP，各回复「30」。"
  },
  "stamp": {
    "name": "不公印章",
    "set": "CSV8C",
    "cardIndex": "173",
    "image": "./assets/cards/stamp.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/173",
    "rawText": "这张卡牌，只有在上一个对手的回合，自己的宝可梦【昏厥】时才可使用。\n\n双方玩家，各将所有手牌放回牌库并重洗牌库。然后，自己从牌库上方抽取5张卡牌，对手从牌库上方抽取2张卡牌。",
    "text": "这张卡牌，只有在上一个对手的回合，自己的宝可梦【昏厥】时才可使用。\n\n双方玩家，各将所有手牌放回牌库并重洗牌库。然后，自己从牌库上方抽取5张卡牌，对手从牌库上方抽取2张卡牌。"
  },
  "bug": {
    "name": "捕虫套装",
    "set": "CSV9.5C",
    "cardIndex": "170",
    "image": "./assets/cards/bug.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/170",
    "rawText": "查看自己牌库上方7张卡牌，选择其中的【草】宝可梦和「基本【草】能量」合计最多2张，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。",
    "text": "查看自己牌库上方7张卡牌，选择其中的【草】宝可梦和「基本【草】能量」合计最多2张，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。"
  },
  "stretcher": {
    "name": "夜间担架",
    "set": "CSV9.5C",
    "cardIndex": "171",
    "image": "./assets/cards/stretcher.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/171",
    "rawText": "选择自己弃牌区中的1张宝可梦或1张基本能量，在给对手看过之后，加入手牌。",
    "text": "选择自己弃牌区中的1张宝可梦或1张基本能量，在给对手看过之后，加入手牌。"
  },
  "pad": {
    "name": "宝可平板",
    "set": "30thDC",
    "cardIndex": "031",
    "image": "./assets/cards/pad.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thDC/031",
    "rawText": "选择自己牌库中的1张宝可梦（除「拥有规则的宝可梦」外），在给对手看过之后加入手牌。并重洗牌库。",
    "text": "选择自己牌库中的1张宝可梦（除「拥有规则的宝可梦」外），在给对手看过之后加入手牌。并重洗牌库。"
  },
  "tm": {
    "name": "招式学习器 进化",
    "set": "CSV9.5C",
    "cardIndex": "180",
    "image": "./assets/cards/tm.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/180",
    "rawText": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 进化\n选择自己最多2只备战宝可梦，从自己牌库中选择从该宝可梦进化而来的卡牌各1张，各放于其身上进行进化。并重洗牌库。",
    "text": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 进化\n选择自己最多2只备战宝可梦，从自己牌库中选择从该宝可梦进化而来的卡牌各1张，各放于其身上进行进化。并重洗牌库。"
  },
  "maxbelt": {
    "name": "极限腰带",
    "set": "CSV9.5C",
    "cardIndex": "179",
    "image": "./assets/cards/maxbelt.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/179",
    "rawText": "身上放有这张卡牌的宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】」造成的伤害「+50」。",
    "text": "身上放有这张卡牌的宝可梦所使用的招式，给对手战斗场上的「宝可梦【ex】」造成的伤害「+50」。"
  },
  "brave": {
    "name": "英勇手镯",
    "set": "CSV10.6C",
    "cardIndex": "082",
    "image": "./assets/cards/brave.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.6C/082",
    "rawText": "身上放有这张卡牌的宝可梦（除「拥有规则的宝可梦」外）所使用的招式给对手战斗场上的「宝可梦【ex】」造成的伤害「+30」。",
    "text": "身上放有这张卡牌的宝可梦（除「拥有规则的宝可梦」外）所使用的招式给对手战斗场上的「宝可梦【ex】」造成的伤害「+30」。"
  },
  "vitality": {
    "name": "活力头带",
    "set": "CSVM1aC",
    "cardIndex": "019",
    "image": "./assets/cards/vitality.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/019",
    "rawText": "身上放有这张卡牌的宝可梦所使用的招式，给对手的战斗宝可梦造成的伤害「+10」。",
    "text": "身上放有这张卡牌的宝可梦所使用的招式，给对手的战斗宝可梦造成的伤害「+10」。"
  },
  "balloon": {
    "name": "气球",
    "set": "CSV10.5C",
    "cardIndex": "082",
    "image": "./assets/cards/balloon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.5C/082",
    "rawText": "身上放有这张卡牌的宝可梦【撤退】所需能量减少2个。",
    "text": "身上放有这张卡牌的宝可梦【撤退】所需能量减少2个。"
  },
  "fire": {
    "name": "基本火能量",
    "set": "CSVH5C",
    "cardIndex": "FIR",
    "image": "./assets/cards/fire.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/FIR",
    "rawText": ""
  },
  "dark": {
    "name": "基本恶能量",
    "set": "30thDC",
    "cardIndex": "DAR",
    "image": "./assets/cards/dark.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thDC/DAR",
    "rawText": ""
  },
  "grass": {
    "name": "基本草能量",
    "set": "CSVH5C",
    "cardIndex": "GRA",
    "image": "./assets/cards/grass.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/GRA",
    "rawText": ""
  },
  "jet": {
    "name": "喷射能量",
    "set": "CSV9.5C",
    "cardIndex": "206",
    "image": "./assets/cards/jet.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/206",
    "rawText": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n当将这张卡牌从手牌附着于备战宝可梦身上时，将该宝可梦与战斗宝可梦互换。",
    "text": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n当将这张卡牌从手牌附着于备战宝可梦身上时，将该宝可梦与战斗宝可梦互换。"
  },
  "mist": {
    "name": "薄雾能量",
    "set": "CSVM1aC",
    "cardIndex": "033",
    "image": "./assets/cards/mist.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/033",
    "rawText": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n身上附着了这张卡牌的宝可梦，不受到对手宝可梦所使用的招式的效果影响。（已经受到的效果，不会消失。）",
    "text": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n身上附着了这张卡牌的宝可梦，不受到对手宝可梦所使用的招式的效果影响。（已经受到的效果，不会消失。）"
  },
  "rellor": {
    "name": "虫滚泥",
    "set": "CSV9C",
    "cardIndex": "016",
    "image": "./assets/cards/rellor.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/016",
    "rawText": "【无】 招来 \n从自己牌库上方抽取1张卡牌。\n\n【草】 滚动 10\n\n\n",
    "hp": 40,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "招来",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "从自己牌库上方抽取1张卡牌。"
      },
      {
        "name": "滚动",
        "cost": "G",
        "damageText": "10",
        "damageBase": 10,
        "text": ""
      }
    ],
    "ability": null
  },
  "rabsca": {
    "name": "虫甲圣",
    "set": "CSV9.5C",
    "cardIndex": "016",
    "image": "./assets/cards/rabsca.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/016",
    "rawText": "特性: 球形护盾\n只要这只宝可梦在场上，自己所有的备战宝可梦，不受到对手宝可梦的招式的伤害和效果影响。\n\n【草】 精神强念 10+\n追加造成对手战斗宝可梦身上附着的能量数量×30伤害。\n\n",
    "hp": 70,
    "type": "G",
    "stage": 1,
    "from": "虫滚泥",
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "精神强念",
        "cost": "G",
        "damageText": "10+",
        "damageBase": 10,
        "text": "追加造成对手战斗宝可梦身上附着的能量数量×30伤害。"
      }
    ],
    "ability": {
      "name": "球形护盾",
      "text": "只要这只宝可梦在场上，自己所有的备战宝可梦，不受到对手宝可梦的招式的伤害和效果影响。"
    }
  },
  "budew": {
    "name": "含羞苞",
    "set": "CSV9.5C",
    "cardIndex": "004",
    "image": "./assets/cards/budew.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/004",
    "rawText": "【0】 痒痒花粉 10\n在下一个对手的回合，对手无法从手牌使出物品。\n\n",
    "hp": 30,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 0,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "痒痒花粉",
        "cost": "",
        "damageText": "10",
        "damageBase": 10,
        "text": "在下一个对手的回合，对手无法从手牌使出物品。"
      }
    ],
    "ability": null
  },
  "munkidoriCSV8": {
    "name": "愿增猿",
    "set": "CSV8C",
    "cardIndex": "094",
    "image": "./assets/cards/munkidoriCSV8.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/094",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "hawlucha": {
    "name": "摔角鹰人",
    "set": "CSV1C",
    "cardIndex": "079",
    "image": "./assets/cards/hawlucha.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV1C/079",
    "rawText": "特性: 飞身入场\n在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。给对手的2只备战宝可梦身上，各放置1个伤害指示物。\n\n【斗】【无】【无】 翅膀攻击 70\n\n\n",
    "hp": 70,
    "type": "F",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "P",
    "resist": null,
    "attacks": [
      {
        "name": "翅膀攻击",
        "cost": "FCC",
        "damageText": "70",
        "damageBase": 70,
        "text": ""
      }
    ],
    "ability": {
      "name": "飞身入场",
      "text": "在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。给对手的2只备战宝可梦身上，各放置1个伤害指示物。"
    }
  },
  "fezCSV8": {
    "name": "吉雉鸡ex",
    "set": "CSV8C",
    "cardIndex": "135",
    "image": "./assets/cards/fezCSV8.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/135",
    "rawText": "特性: 化危为吉\n在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。\n\n【无】【无】【无】 残忍箭矢 \n给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 210,
    "type": "D",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "残忍箭矢",
        "cost": "CCC",
        "damageText": "",
        "damageBase": null,
        "text": "给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": {
      "name": "化危为吉",
      "text": "在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。"
    }
  },
  "dreepy": {
    "name": "多龙梅西亚",
    "set": "CSV8C",
    "cardIndex": "157",
    "image": "./assets/cards/dreepy.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/157",
    "rawText": "【超】 小哀怨 10\n\n\n【火】【超】 咬住 40\n\n\n",
    "hp": 70,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "小哀怨",
        "cost": "P",
        "damageText": "10",
        "damageBase": 10,
        "text": ""
      },
      {
        "name": "咬住",
        "cost": "RP",
        "damageText": "40",
        "damageBase": 40,
        "text": ""
      }
    ],
    "ability": null
  },
  "drakloak": {
    "name": "多龙奇",
    "set": "CSV8C",
    "cardIndex": "158",
    "image": "./assets/cards/drakloak.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/158",
    "rawText": "特性: 侦察指令\n在自己的回合可以使用1次。查看自己牌库上方2张卡牌，选择其中1张卡牌，加入手牌。将剩余的卡牌，放回牌库下方。\n\n【火】【超】 龙之头击 70\n\n\n",
    "hp": 90,
    "type": "N",
    "stage": 1,
    "from": "多龙梅西亚",
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "龙之头击",
        "cost": "RP",
        "damageText": "70",
        "damageBase": 70,
        "text": ""
      }
    ],
    "ability": {
      "name": "侦察指令",
      "text": "在自己的回合可以使用1次。查看自己牌库上方2张卡牌，选择其中1张卡牌，加入手牌。将剩余的卡牌，放回牌库下方。"
    }
  },
  "dragapult": {
    "name": "多龙巴鲁托ex",
    "set": "CSV9.5C",
    "cardIndex": "134",
    "image": "./assets/cards/dragapult.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/134",
    "rawText": "【无】 喷射头击 70\n\n\n【火】【超】 幻影潜袭 200\n将6个伤害指示物，以任意方式放置于对手的备战宝可梦身上。\n\n",
    "hp": 320,
    "type": "N",
    "stage": 2,
    "from": "多龙奇",
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "喷射头击",
        "cost": "C",
        "damageText": "70",
        "damageBase": 70,
        "text": ""
      },
      {
        "name": "幻影潜袭",
        "cost": "RP",
        "damageText": "200",
        "damageBase": 200,
        "text": "将6个伤害指示物，以任意方式放置于对手的备战宝可梦身上。"
      }
    ],
    "ability": null
  },
  "crispin": {
    "name": "赤松",
    "set": "CSV9.5C",
    "cardIndex": "183",
    "image": "./assets/cards/crispin.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/183",
    "rawText": "选择自己牌库中，属性各不相同的基本能量最多2张，在给对手看过之后，将其中1张加入手牌，将剩余的能量附着于自己的宝可梦身上。并重洗牌库。",
    "text": "选择自己牌库中，属性各不相同的基本能量最多2张，在给对手看过之后，将其中1张加入手牌，将剩余的能量附着于自己的宝可梦身上。并重洗牌库。"
  },
  "jamming": {
    "name": "阻碍之塔",
    "set": "CSV9.5C",
    "cardIndex": "202",
    "image": "./assets/cards/jamming.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/202",
    "rawText": "双方所有宝可梦身上放有的「宝可梦道具」的效果，全部消除。",
    "text": "双方所有宝可梦身上放有的「宝可梦道具」的效果，全部消除。"
  },
  "hammer": {
    "name": "粉碎之锤",
    "set": "30thDC",
    "cardIndex": "029",
    "image": "./assets/cards/hammer.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thDC/029",
    "rawText": "抛掷1次硬币，如果为正面，则选择对手场上的宝可梦身上附着的1个能量，放于弃牌区。",
    "text": "抛掷1次硬币，如果为正面，则选择对手场上的宝可梦身上附着的1个能量，放于弃牌区。"
  },
  "psychic": {
    "name": "基本超能量",
    "set": "CSVH5C",
    "cardIndex": "PSY",
    "image": "./assets/cards/psychic.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/PSY",
    "rawText": ""
  },
  "maractus": {
    "name": "沙铃仙人掌",
    "set": "CSV10C",
    "cardIndex": "008",
    "image": "./assets/cards/maractus.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/008",
    "rawText": "特性: 炸裂针刺\n当这只宝可梦在战斗场上受到对手宝可梦的招式的伤害而【昏厥】时，给使用了招式的宝可梦身上放置6个伤害指示物。\n\n【无】 穷追不舍 20\n在下一个对手的回合，受到这个招式影响的宝可梦无法撤退。\n\n",
    "hp": 110,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "穷追不舍",
        "cost": "C",
        "damageText": "20",
        "damageBase": 20,
        "text": "在下一个对手的回合，受到这个招式影响的宝可梦无法撤退。"
      }
    ],
    "ability": {
      "name": "炸裂针刺",
      "text": "当这只宝可梦在战斗场上受到对手宝可梦的招式的伤害而【昏厥】时，给使用了招式的宝可梦身上放置6个伤害指示物。"
    }
  },
  "snorunt": {
    "name": "雪童子",
    "set": "CSV6C",
    "cardIndex": "032",
    "image": "./assets/cards/snorunt.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV6C/032",
    "rawText": "【水】 冰砾 10+\n如果对手的战斗宝可梦为【斗】宝可梦的话，则追加造成30伤害。\n\n",
    "hp": 60,
    "type": "W",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "M",
    "resist": null,
    "attacks": [
      {
        "name": "冰砾",
        "cost": "W",
        "damageText": "10+",
        "damageBase": 10,
        "text": "如果对手的战斗宝可梦为【斗】宝可梦的话，则追加造成30伤害。"
      }
    ],
    "ability": null
  },
  "froslass": {
    "name": "雪妖女",
    "set": "CSV7C",
    "cardIndex": "059",
    "image": "./assets/cards/froslass.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV7C/059",
    "rawText": "特性: 冻结帷幕\n只要这只宝可梦在场上，每当宝可梦检查时，给双方所有拥有特性的宝可梦（除「雪妖女」外）身上，各放置1个伤害指示物。\n\n【水】【无】 冰霜粉碎 60\n\n\n",
    "hp": 90,
    "type": "W",
    "stage": 1,
    "from": "雪童子",
    "retreat": 1,
    "weak": "M",
    "resist": null,
    "attacks": [
      {
        "name": "冰霜粉碎",
        "cost": "WC",
        "damageText": "60",
        "damageBase": 60,
        "text": ""
      }
    ],
    "ability": {
      "name": "冻结帷幕",
      "text": "只要这只宝可梦在场上，每当宝可梦检查时，给双方所有拥有特性的宝可梦（除「雪妖女」外）身上，各放置1个伤害指示物。"
    }
  },
  "marnieImpidimp": {
    "name": "玛俐的捣蛋小妖",
    "set": "CSV10C",
    "cardIndex": "146",
    "image": "./assets/cards/marnieImpidimp.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/146",
    "rawText": "【无】 骗取 \n从自己牌库上方抽取1张卡牌。\n\n【恶】 推打 10\n\n\n",
    "hp": 70,
    "type": "D",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "骗取",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "从自己牌库上方抽取1张卡牌。"
      },
      {
        "name": "推打",
        "cost": "D",
        "damageText": "10",
        "damageBase": 10,
        "text": ""
      }
    ],
    "ability": null
  },
  "marnieMorgrem": {
    "name": "玛俐的诈唬魔",
    "set": "CSV10C",
    "cardIndex": "147",
    "image": "./assets/cards/marnieMorgrem.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/147",
    "rawText": "【恶】【恶】 推打 60\n\n\n",
    "hp": 100,
    "type": "D",
    "stage": 1,
    "from": "玛俐的捣蛋小妖",
    "retreat": 1,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "推打",
        "cost": "DD",
        "damageText": "60",
        "damageBase": 60,
        "text": ""
      }
    ],
    "ability": null
  },
  "marnieGrimmsnarl": {
    "name": "玛俐的长毛巨魔ex",
    "set": "CSV10C",
    "cardIndex": "148",
    "image": "./assets/cards/marnieGrimmsnarl.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/148",
    "rawText": "特性: 庞克泵感\n在自己的回合，当将这张卡牌从手牌使出并进行进化时，可以使用1次。选择自己牌库中最多5张「基本【恶】能量」，以任意方式附着于自己的「玛俐的宝可梦」身上。并重洗牌库。\n\n【恶】【恶】 暗影子弹 180\n给对手的1只备战宝可梦也造成30伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 320,
    "type": "D",
    "stage": 2,
    "from": "玛俐的诈唬魔",
    "retreat": 2,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "暗影子弹",
        "cost": "DD",
        "damageText": "180",
        "damageBase": 180,
        "text": "给对手的1只备战宝可梦也造成30伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": {
      "name": "庞克泵感",
      "text": "在自己的回合，当将这张卡牌从手牌使出并进行进化时，可以使用1次。选择自己牌库中最多5张「基本【恶】能量」，以任意方式附着于自己的「玛俐的宝可梦」身上。并重洗牌库。"
    }
  },
  "bloodmoon": {
    "name": "月月熊 赫月ex",
    "set": "CSV8C",
    "cardIndex": "172",
    "image": "./assets/cards/bloodmoon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/172",
    "rawText": "特性: 老练招式\n这只宝可梦使用「血月」所需能量会减少与对手已经获得的奖赏卡张数相同数量的【无】能量。\n\n【无】【无】【无】【无】【无】 血月 240\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 260,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "血月",
        "cost": "CCCCC",
        "damageText": "240",
        "damageBase": 240,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": {
      "name": "老练招式",
      "text": "这只宝可梦使用「血月」所需能量会减少与对手已经获得的奖赏卡张数相同数量的【无】能量。"
    }
  },
  "spikemuth": {
    "name": "尖钉镇道馆",
    "set": "CSV10C",
    "cardIndex": "216",
    "image": "./assets/cards/spikemuth.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/216",
    "rawText": "双方玩家每次在自己的回合有1次机会，可以选择自己牌库中的1张「玛俐的宝可梦」，在给对手看过之后加入手牌。并重洗牌库。",
    "text": "双方玩家每次在自己的回合有1次机会，可以选择自己牌库中的1张「玛俐的宝可梦」，在给对手看过之后加入手牌。并重洗牌库。"
  },
  "nest": {
    "name": "巢穴球",
    "set": "CSVM1aC",
    "cardIndex": "014",
    "image": "./assets/cards/nest.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/014",
    "rawText": "选择自己牌库中的1张【基础】宝可梦，放于备战区。并重洗牌库。",
    "text": "选择自己牌库中的1张【基础】宝可梦，放于备战区。并重洗牌库。"
  },
  "secretbox": {
    "name": "秘密箱",
    "set": "CSV8C",
    "cardIndex": "176",
    "image": "./assets/cards/secretbox.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/176",
    "rawText": "这张卡牌，只有将自己的3张手牌放于弃牌区后才可使用。\n \n选择自己牌库中「物品」「宝可梦道具」「支援者」「竞技场」各1张，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "这张卡牌，只有将自己的3张手牌放于弃牌区后才可使用。\n \n选择自己牌库中「物品」「宝可梦道具」「支援者」「竞技场」各1张，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "tmTurbo": {
    "name": "招式学习器 能量涡轮",
    "set": "CSV4C",
    "cardIndex": "119",
    "image": "./assets/cards/tmTurbo.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV4C/119",
    "rawText": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 能量涡轮\n选择自己牌库中最多2张基本能量，以任意方式附着于备战宝可梦身上。并重洗牌库。",
    "text": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 能量涡轮\n选择自己牌库中最多2张基本能量，以任意方式附着于备战宝可梦身上。并重洗牌库。"
  },
  "tmDevo": {
    "name": "招式学习器 退化",
    "set": "CSV9.5C",
    "cardIndex": "181",
    "image": "./assets/cards/tmDevo.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/181",
    "rawText": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 退化\n从对手所有已经进化的宝可梦身上，各移除1张「进化卡」使其退化。将被移除的卡牌，放回对手的手牌。",
    "text": "身上放有这张卡牌的宝可梦，可以使用这张卡牌上的招式。[需要满足使用招式所需能量。]\n放于宝可梦身上的这张卡牌，将在自己的回合结束时被放于弃牌区。\n\n【无】 退化\n从对手所有已经进化的宝可梦身上，各移除1张「进化卡」使其退化。将被移除的卡牌，放回对手的手牌。"
  },
  "togepi": {
    "name": "波克比",
    "set": "CSV4C",
    "cardIndex": "045",
    "image": "./assets/cards/togepi.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV4C/045",
    "rawText": "【无】 撒娇之声 \n在不看正面的前提下选择对手1张手牌，查看该卡牌的正面后，放回对手牌库并重洗牌库。\n\n【无】【无】 滚动冲撞 20\n\n\n",
    "hp": 50,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "M",
    "resist": null,
    "attacks": [
      {
        "name": "撒娇之声",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "在不看正面的前提下选择对手1张手牌，查看该卡牌的正面后，放回对手牌库并重洗牌库。"
      },
      {
        "name": "滚动冲撞",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "munkidoriM2c": {
    "name": "愿增猿",
    "set": "CSVM2cC",
    "cardIndex": "005",
    "image": "./assets/cards/munkidoriM2c.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/005",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "gimmighoul": {
    "name": "索财灵",
    "set": "CSVM2cC",
    "cardIndex": "004",
    "image": "./assets/cards/gimmighoul.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/004",
    "rawText": "【无】 小使者 \n选择自己牌库中最多2张基本能量，在给对手看过之后，加入手牌。并重洗牌库。\n\n【无】【无】【无】 撞击 50\n\n\n",
    "hp": 70,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "小使者",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己牌库中最多2张基本能量，在给对手看过之后，加入手牌。并重洗牌库。"
      },
      {
        "name": "撞击",
        "cost": "CCC",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": null
  },
  "togekiss": {
    "name": "波克基斯",
    "set": "SVP",
    "cardIndex": "367",
    "image": "./assets/cards/togekiss.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/367",
    "rawText": "特性: 奇迹之吻\n只要这只宝可梦在场上，每当对手的战斗宝可梦【昏厥】时，自己抛掷1次硬币。如果为正面，则多拿取1张奖赏卡。这个效果，无论拥有这个特性的宝可梦有多少只，都不会叠加。\n\n【无】【无】【无】 高速之翼 140\n\n\n",
    "hp": 140,
    "type": "P",
    "stage": 2,
    "from": "波克基古",
    "retreat": 1,
    "weak": "M",
    "resist": null,
    "attacks": [
      {
        "name": "高速之翼",
        "cost": "CCC",
        "damageText": "140",
        "damageBase": 140,
        "text": ""
      }
    ],
    "ability": {
      "name": "奇迹之吻",
      "text": "只要这只宝可梦在场上，每当对手的战斗宝可梦【昏厥】时，自己抛掷1次硬币。如果为正面，则多拿取1张奖赏卡。这个效果，无论拥有这个特性的宝可梦有多少只，都不会叠加。"
    }
  },
  "fezM2c": {
    "name": "吉雉鸡ex",
    "set": "CSVM2cC",
    "cardIndex": "006",
    "image": "./assets/cards/fezM2c.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/006",
    "rawText": "特性: 化危为吉\n在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。\n\n【无】【无】【无】 残忍箭矢 \n给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 210,
    "type": "D",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "残忍箭矢",
        "cost": "CCC",
        "damageText": "",
        "damageBase": null,
        "text": "给对手的1只宝可梦，造成100伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": {
      "name": "化危为吉",
      "text": "在上一个对手的回合，如果自己的宝可梦【昏厥】的话，则在自己的回合可以使用1次。从自己牌库上方抽取3张卡牌。在这个回合，如果已经使用了其他的「化危为吉」的话，则无法使用这个特性。"
    }
  },
  "genesect": {
    "name": "盖诺赛克特ex",
    "set": "CSV10.5C",
    "cardIndex": "069",
    "image": "./assets/cards/genesect.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.5C/069",
    "rawText": "特性: 金属信号\n在自己的回合可以使用1次。选择自己牌库中最多2张【钢】属性的进化宝可梦，在给对手看过之后加入手牌。并重洗牌库。\n\n【钢】【钢】【无】 防卫充能 150\n在下一个对手的回合，这只宝可梦所受到的招式的伤害「-30」。\n\n",
    "hp": 220,
    "type": "M",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "R",
    "resist": "G",
    "attacks": [
      {
        "name": "防卫充能",
        "cost": "MMC",
        "damageText": "150",
        "damageBase": 150,
        "text": "在下一个对手的回合，这只宝可梦所受到的招式的伤害「-30」。"
      }
    ],
    "ability": {
      "name": "金属信号",
      "text": "在自己的回合可以使用1次。选择自己牌库中最多2张【钢】属性的进化宝可梦，在给对手看过之后加入手牌。并重洗牌库。"
    }
  },
  "galarMeowth": {
    "name": "伽勒尔 喵喵",
    "set": "30thC",
    "cardIndex": "080",
    "image": "./assets/cards/galarMeowth.png",
    "sourceUrl": "https://tcg.mik.moe/card/30thC/080",
    "rawText": "【无】 聚宝功 10\n从自己牌库上方抽取1张卡牌。\n\n【钢】 宝物突进 10×\n造成自己手牌张数×10伤害。\n\n",
    "hp": 70,
    "type": "M",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": "G",
    "attacks": [
      {
        "name": "聚宝功",
        "cost": "C",
        "damageText": "10",
        "damageBase": 10,
        "text": "从自己牌库上方抽取1张卡牌。"
      },
      {
        "name": "宝物突进",
        "cost": "M",
        "damageText": "10×",
        "damageBase": 10,
        "text": "造成自己手牌张数×10伤害。"
      }
    ],
    "ability": null
  },
  "gholdengo": {
    "name": "赛富豪ex",
    "set": "CSVM2cC",
    "cardIndex": "007",
    "image": "./assets/cards/gholdengo.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/007",
    "rawText": "特性: 嘉奖硬币\n在自己的回合可以使用1次。从自己牌库上方抽取1张卡牌。如果这只宝可梦在战斗场上的话，则额外抽取1张卡牌。\n\n【钢】 淘金潮 50×\n将自己手牌中任意数量的基本能量放于弃牌区，造成其张数×50伤害。\n\n",
    "hp": 260,
    "type": "M",
    "stage": 1,
    "from": "索财灵",
    "retreat": 2,
    "weak": "R",
    "resist": "G",
    "attacks": [
      {
        "name": "淘金潮",
        "cost": "M",
        "damageText": "50×",
        "damageBase": 50,
        "text": "将自己手牌中任意数量的基本能量放于弃牌区，造成其张数×50伤害。"
      }
    ],
    "ability": {
      "name": "嘉奖硬币",
      "text": "在自己的回合可以使用1次。从自己牌库上方抽取1张卡牌。如果这只宝可梦在战斗场上的话，则额外抽取1张卡牌。"
    }
  },
  "cipher": {
    "name": "暗码迷的解读",
    "set": "CSVM2cC",
    "cardIndex": "024",
    "image": "./assets/cards/cipher.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/024",
    "rawText": "选择自己牌库中任意2张卡牌。将剩余的牌库重洗，将选择的卡牌以任意顺序重新排列，放回牌库上方。",
    "text": "选择自己牌库中任意2张卡牌。将剩余的牌库重洗，将选择的卡牌以任意顺序重新排列，放回牌库上方。"
  },
  "levincia": {
    "name": "酿光市",
    "set": "CSV10C",
    "cardIndex": "217",
    "image": "./assets/cards/levincia.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/217",
    "rawText": "双方玩家每次在自己的回合有1次机会，可以选择自己弃牌区中最多2张「基本【雷】能量」，在给对手看过之后加入手牌。",
    "text": "双方玩家每次在自己的回合有1次机会，可以选择自己弃牌区中最多2张「基本【雷】能量」，在给对手看过之后加入手牌。"
  },
  "pokegear": {
    "name": "宝可装置3.0",
    "set": "CSVM2cC",
    "cardIndex": "019",
    "image": "./assets/cards/pokegear.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/019",
    "rawText": "查看自己牌库上方7张卡牌，选择其中1张支援者，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。",
    "text": "查看自己牌库上方7张卡牌，选择其中1张支援者，在给对手看过之后，加入手牌。将剩余的卡牌放回牌库并重洗牌库。"
  },
  "superretrieval": {
    "name": "超级能量回收",
    "set": "CSVM2cC",
    "cardIndex": "012",
    "image": "./assets/cards/superretrieval.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/012",
    "rawText": "这张卡牌，只有将自己的2张手牌放于弃牌区后才可使用。\n\n选择自己弃牌区中最多4张基本能量，在给对手看过之后，加入手牌。（无法选择因为这张卡牌的效果而被放于弃牌区的能量。）",
    "text": "这张卡牌，只有将自己的2张手牌放于弃牌区后才可使用。\n\n选择自己弃牌区中最多4张基本能量，在给对手看过之后，加入手牌。（无法选择因为这张卡牌的效果而被放于弃牌区的能量。）"
  },
  "vessel": {
    "name": "大地容器",
    "set": "CSVM2cC",
    "cardIndex": "013",
    "image": "./assets/cards/vessel.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/013",
    "rawText": "这张卡牌，只有将自己的1张手牌放于弃牌区后才可使用。\n\n选择自己牌库中最多2张基本能量，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "这张卡牌，只有将自己的1张手牌放于弃牌区后才可使用。\n\n选择自己牌库中最多2张基本能量，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "energypro": {
    "name": "能量输送PRO",
    "set": "CSV9C",
    "cardIndex": "176",
    "image": "./assets/cards/energypro.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/176",
    "rawText": "从自己牌库中，选择任意数量的属性各不相同的基本能量，在给对手看过之后，加入手牌，并重洗牌库。",
    "text": "从自己牌库中，选择任意数量的属性各不相同的基本能量，在给对手看过之后，加入手牌，并重洗牌库。"
  },
  "fighting": {
    "name": "基本斗能量",
    "set": "SVP",
    "cardIndex": "FIG",
    "image": "./assets/cards/fighting.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/FIG",
    "rawText": ""
  },
  "lightning": {
    "name": "基本雷能量",
    "set": "SVP",
    "cardIndex": "LIG",
    "image": "./assets/cards/lightning.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/LIG",
    "rawText": ""
  },
  "metal": {
    "name": "基本钢能量",
    "set": "SVP",
    "cardIndex": "MET",
    "image": "./assets/cards/metal.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/MET",
    "rawText": ""
  },
  "water": {
    "name": "基本水能量",
    "set": "SVP",
    "cardIndex": "WAT",
    "image": "./assets/cards/water.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/WAT",
    "rawText": ""
  },
  "ironLeaves": {
    "name": "铁斑叶ex",
    "set": "SVP",
    "cardIndex": "223",
    "image": "./assets/cards/ironLeaves.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/223",
    "rawText": "特性: 快速游标\n在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。将这只宝可梦与战斗宝可梦互换。如果成功执行互换了的话，则选择任意数量的自己场上宝可梦身上附着的能量，转附于这只宝可梦身上。\n\n【草】【草】【无】 棱镜利刃 180\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 220,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "棱镜利刃",
        "cost": "GGC",
        "damageText": "180",
        "damageBase": 180,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": {
      "name": "快速游标",
      "text": "在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。将这只宝可梦与战斗宝可梦互换。如果成功执行互换了的话，则选择任意数量的自己场上宝可梦身上附着的能量，转附于这只宝可梦身上。"
    }
  },
  "galvantula": {
    "name": "电蜘蛛",
    "set": "CSV8C",
    "cardIndex": "010",
    "image": "./assets/cards/galvantula.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/010",
    "rawText": "特性: 复眼\n这只宝可梦所使用的招式，给对手战斗场上的拥有特性的宝可梦造成的伤害「+50」。\n\n【草】【无】 麻麻网 50+\n如果这只宝可梦身上附着了【雷】能量的话，则追加造成80伤害。\n\n",
    "hp": 100,
    "type": "G",
    "stage": 1,
    "from": "电电虫",
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "麻麻网",
        "cost": "GC",
        "damageText": "50+",
        "damageBase": 50,
        "text": "如果这只宝可梦身上附着了【雷】能量的话，则追加造成80伤害。"
      }
    ],
    "ability": {
      "name": "复眼",
      "text": "这只宝可梦所使用的招式，给对手战斗场上的拥有特性的宝可梦造成的伤害「+50」。"
    }
  },
  "miraidon": {
    "name": "密勒顿ex",
    "set": "CSV1C",
    "cardIndex": "050",
    "image": "./assets/cards/miraidon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV1C/050",
    "rawText": "特性: 串联装置\n在自己的回合可以使用1次。选择自己牌库中最多2张【雷】属性的【基础】宝可梦，放于备战区。并重洗牌库。\n\n【雷】【雷】【无】 光子引爆 220\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 220,
    "type": "L",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "光子引爆",
        "cost": "LLC",
        "damageText": "220",
        "damageBase": 220,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": {
      "name": "串联装置",
      "text": "在自己的回合可以使用1次。选择自己牌库中最多2张【雷】属性的【基础】宝可梦，放于备战区。并重洗牌库。"
    }
  },
  "ironHands": {
    "name": "铁臂膀ex",
    "set": "CSV6C",
    "cardIndex": "051",
    "image": "./assets/cards/ironHands.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV6C/051",
    "rawText": "【雷】【雷】【无】 臂膀压制 160\n\n\n【雷】【无】【无】【无】 多谢款待 120\n如果因为这个招式的伤害，对手的宝可梦【昏厥】的话，则多拿取1张奖赏卡。\n\n",
    "hp": 230,
    "type": "L",
    "stage": 0,
    "from": null,
    "retreat": 4,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "臂膀压制",
        "cost": "LLC",
        "damageText": "160",
        "damageBase": 160,
        "text": ""
      },
      {
        "name": "多谢款待",
        "cost": "LCCC",
        "damageText": "120",
        "damageBase": 120,
        "text": "如果因为这个招式的伤害，对手的宝可梦【昏厥】的话，则多拿取1张奖赏卡。"
      }
    ],
    "ability": null
  },
  "joltik": {
    "name": "电电虫",
    "set": "CBB5C",
    "cardIndex": "1501",
    "image": "./assets/cards/joltik.png",
    "sourceUrl": "https://tcg.mik.moe/card/CBB5C/1501",
    "rawText": "【无】 电电充能 \n选择自己牌库中的「基本【草】能量」和「基本【雷】能量」各最多2张，以任意方式附着于自己宝可梦身上。并重洗牌库。\n\n",
    "hp": 30,
    "type": "L",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "电电充能",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己牌库中的「基本【草】能量」和「基本【雷】能量」各最多2张，以任意方式附着于自己宝可梦身上。并重洗牌库。"
      }
    ],
    "ability": null
  },
  "pikachu": {
    "name": "皮卡丘ex",
    "set": "CSV9C",
    "cardIndex": "054",
    "image": "./assets/cards/pikachu.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/054",
    "rawText": "特性: 顽强之心\n当这只宝可梦的HP为全满的状态下，这只宝可梦受到招式的伤害而【昏厥】时，这只宝可梦不会【昏厥】，而是以剩余HP为「10」的状态留在场上。\n\n【草】【雷】【钢】 黄晶伏特 300\n选择这只宝可梦身上附着的3个能量，放于弃牌区。\n\n",
    "hp": 200,
    "type": "L",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "黄晶伏特",
        "cost": "GLM",
        "damageText": "300",
        "damageBase": 300,
        "text": "选择这只宝可梦身上附着的3个能量，放于弃牌区。"
      }
    ],
    "ability": {
      "name": "顽强之心",
      "text": "当这只宝可梦的HP为全满的状态下，这只宝可梦受到招式的伤害而【昏厥】时，这只宝可梦不会【昏厥】，而是以剩余HP为「10」的状态留在场上。"
    }
  },
  "mew": {
    "name": "梦幻ex",
    "set": "151C",
    "cardIndex": "151",
    "image": "./assets/cards/mew.png",
    "sourceUrl": "https://tcg.mik.moe/card/151C/151",
    "rawText": "特性: 再起动\n在自己的回合可以使用1次。从牌库上方抽取卡牌，直到自己的手牌变为3张为止。\n\n【无】【无】【无】 基因侵入 \n选择对手战斗宝可梦所拥有的1个招式，作为这个招式使用。\n\n",
    "hp": 180,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 0,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "基因侵入",
        "cost": "CCC",
        "damageText": "",
        "damageBase": null,
        "text": "选择对手战斗宝可梦所拥有的1个招式，作为这个招式使用。"
      }
    ],
    "ability": {
      "name": "再起动",
      "text": "在自己的回合可以使用1次。从牌库上方抽取卡牌，直到自己的手牌变为3张为止。"
    }
  },
  "latias": {
    "name": "拉帝亚斯ex",
    "set": "CSV9C",
    "cardIndex": "078",
    "image": "./assets/cards/latias.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/078",
    "rawText": "特性: 天际线\n只要这只宝可梦在场上，自己所有【基础】宝可梦【撤退】所需能量，全部消除。\n\n【超】【超】【无】 无限之刃 200\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 210,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "无限之刃",
        "cost": "PPC",
        "damageText": "200",
        "damageBase": 200,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": {
      "name": "天际线",
      "text": "只要这只宝可梦在场上，自己所有【基础】宝可梦【撤退】所需能量，全部消除。"
    }
  },
  "lillieClefairy": {
    "name": "莉莉艾的皮皮ex",
    "set": "CSV10C",
    "cardIndex": "082",
    "image": "./assets/cards/lillieClefairy.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/082",
    "rawText": "特性: 妖精领域\n只要这只宝可梦在场上，对手场上所有【龙】宝可梦的弱点全部变为【超】属性。［弱点按「×2」计算伤害。］\n\n【超】【无】 满月回旋曲 20+\n追加造成双方备战宝可梦数量×20伤害。\n\n",
    "hp": 190,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "M",
    "resist": null,
    "attacks": [
      {
        "name": "满月回旋曲",
        "cost": "PC",
        "damageText": "20+",
        "damageBase": 20,
        "text": "追加造成双方备战宝可梦数量×20伤害。"
      }
    ],
    "ability": {
      "name": "妖精领域",
      "text": "只要这只宝可梦在场上，对手场上所有【龙】宝可梦的弱点全部变为【超】属性。［弱点按「×2」计算伤害。］"
    }
  },
  "genesectPlain": {
    "name": "盖诺赛克特",
    "set": "CSV9C",
    "cardIndex": "133",
    "image": "./assets/cards/genesectPlain.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/133",
    "rawText": "特性: ACE消除器\n如果这只宝可梦身上放有「宝可梦道具」的话，则对手无法从手牌使出「【ACE SPEC】」卡牌。\n\n【钢】【无】【无】 磁力爆破 100\n\n\n",
    "hp": 110,
    "type": "M",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": "G",
    "attacks": [
      {
        "name": "磁力爆破",
        "cost": "MCC",
        "damageText": "100",
        "damageBase": 100,
        "text": ""
      }
    ],
    "ability": {
      "name": "ACE消除器",
      "text": "如果这只宝可梦身上放有「宝可梦道具」的话，则对手无法从手牌使出「【ACE SPEC】」卡牌。"
    }
  },
  "prime": {
    "name": "顶尖捕捉器",
    "set": "CSVM2cC",
    "cardIndex": "018",
    "image": "./assets/cards/prime.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/018",
    "rawText": "选择对手的1只备战宝可梦，将其与战斗宝可梦互换。然后，将自己的战斗宝可梦与备战宝可梦互换。",
    "text": "选择对手的1只备战宝可梦，将其与战斗宝可梦互换。然后，将自己的战斗宝可梦与备战宝可梦互换。"
  },
  "expShare": {
    "name": "学习装置",
    "set": "CSVH5C",
    "cardIndex": "046",
    "image": "./assets/cards/expShare.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/046",
    "rawText": "每当自己的战斗宝可梦，受到对手宝可梦的招式的伤害而【昏厥】时，可选择该战斗宝可梦身上附着的1张基本能量，转附于身上放有这张卡牌的宝可梦身上。",
    "text": "每当自己的战斗宝可梦，受到对手宝可梦的招式的伤害而【昏厥】时，可选择该战斗宝可梦身上附着的1张基本能量，转附于身上放有这张卡牌的宝可梦身上。"
  },
  "braveryCharm": {
    "name": "勇气护符",
    "set": "CSV8C",
    "cardIndex": "260",
    "image": "./assets/cards/braveryCharm.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/260",
    "rawText": "身上放有这张卡牌的【基础】宝可梦的最大HP「+50」。",
    "text": "身上放有这张卡牌的【基础】宝可梦的最大HP「+50」。"
  },
  "futureBooster": {
    "name": "驱劲能量 未来",
    "set": "CSV6C",
    "cardIndex": "119",
    "image": "./assets/cards/futureBooster.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV6C/119",
    "rawText": "身上放有这张卡牌的「未来」宝可梦，【撤退】所需能量全部消除，所使用的招式，给对手的战斗宝可梦造成的伤害「+20」。",
    "text": "身上放有这张卡牌的「未来」宝可梦，【撤退】所需能量全部消除，所使用的招式，给对手的战斗宝可梦造成的伤害「+20」。"
  },
  "duskull": {
    "name": "夜巡灵",
    "set": "CSV8C",
    "cardIndex": "081",
    "image": "./assets/cards/duskull.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/081",
    "rawText": "【超】 渡魂 \n选择自己弃牌区中最多3张「夜巡灵」，放于备战区。\n\n【超】【超】 喃喃自语 30\n\n\n",
    "hp": 60,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "渡魂",
        "cost": "P",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己弃牌区中最多3张「夜巡灵」，放于备战区。"
      },
      {
        "name": "喃喃自语",
        "cost": "PP",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      }
    ],
    "ability": null
  },
  "dusclops": {
    "name": "彷徨夜灵",
    "set": "CSV8C",
    "cardIndex": "082",
    "image": "./assets/cards/dusclops.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/082",
    "rawText": "特性: 咒怨炸弹\n在自己的回合可以使用1次，如果使用了，则令这只宝可梦【昏厥】。给对手的1只宝可梦身上，放置5个伤害指示物。\n\n【超】【超】 磷火 50\n\n\n",
    "hp": 90,
    "type": "P",
    "stage": 1,
    "from": "夜巡灵",
    "retreat": 2,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "磷火",
        "cost": "PP",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": {
      "name": "咒怨炸弹",
      "text": "在自己的回合可以使用1次，如果使用了，则令这只宝可梦【昏厥】。给对手的1只宝可梦身上，放置5个伤害指示物。"
    }
  },
  "dusknoir": {
    "name": "黑夜魔灵",
    "set": "CSV8C",
    "cardIndex": "083",
    "image": "./assets/cards/dusknoir.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/083",
    "rawText": "特性: 咒怨炸弹\n在自己的回合可以使用1次，如果使用了，则令这只宝可梦【昏厥】。给对手的1只宝可梦身上，放置13个伤害指示物。\n\n【超】【超】【无】 影子束缚 150\n在下一个对手的回合，受到这个招式影响的宝可梦，无法撤退。\n\n",
    "hp": 160,
    "type": "P",
    "stage": 2,
    "from": "彷徨夜灵",
    "retreat": 3,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "影子束缚",
        "cost": "PPC",
        "damageText": "150",
        "damageBase": 150,
        "text": "在下一个对手的回合，受到这个招式影响的宝可梦，无法撤退。"
      }
    ],
    "ability": {
      "name": "咒怨炸弹",
      "text": "在自己的回合可以使用1次，如果使用了，则令这只宝可梦【昏厥】。给对手的1只宝可梦身上，放置13个伤害指示物。"
    }
  },
  "munkidoriM2b": {
    "name": "愿增猿",
    "set": "CSVM2bC",
    "cardIndex": "002",
    "image": "./assets/cards/munkidoriM2b.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2bC/002",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "dreepyM2b": {
    "name": "多龙梅西亚",
    "set": "CSVM2bC",
    "cardIndex": "005",
    "image": "./assets/cards/dreepyM2b.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2bC/005",
    "rawText": "【超】 小哀怨 10\n\n\n【火】【超】 咬住 40\n\n\n",
    "hp": 70,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "小哀怨",
        "cost": "P",
        "damageText": "10",
        "damageBase": 10,
        "text": ""
      },
      {
        "name": "咬住",
        "cost": "RP",
        "damageText": "40",
        "damageBase": 40,
        "text": ""
      }
    ],
    "ability": null
  },
  "drakloakM2b": {
    "name": "多龙奇",
    "set": "CSVM2bC",
    "cardIndex": "006",
    "image": "./assets/cards/drakloakM2b.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2bC/006",
    "rawText": "特性: 侦察指令\n在自己的回合可以使用1次。查看自己牌库上方2张卡牌，选择其中1张卡牌，加入手牌。将剩余的卡牌，放回牌库下方。\n\n【火】【超】 龙之头击 70\n\n\n",
    "hp": 90,
    "type": "N",
    "stage": 1,
    "from": "多龙梅西亚",
    "retreat": 1,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "龙之头击",
        "cost": "RP",
        "damageText": "70",
        "damageBase": 70,
        "text": ""
      }
    ],
    "ability": {
      "name": "侦察指令",
      "text": "在自己的回合可以使用1次。查看自己牌库上方2张卡牌，选择其中1张卡牌，加入手牌。将剩余的卡牌，放回牌库下方。"
    }
  },
  "hawlucha95": {
    "name": "摔角鹰人",
    "set": "CSV9.5C",
    "cardIndex": "095",
    "image": "./assets/cards/hawlucha95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/095",
    "rawText": "特性: 飞身入场\n在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。给对手的2只备战宝可梦身上，各放置1个伤害指示物。\n\n【斗】【无】【无】 翅膀攻击 70\n\n\n",
    "hp": 70,
    "type": "F",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "P",
    "resist": null,
    "attacks": [
      {
        "name": "翅膀攻击",
        "cost": "FCC",
        "damageText": "70",
        "damageBase": 70,
        "text": ""
      }
    ],
    "ability": {
      "name": "飞身入场",
      "text": "在自己的回合，当将这张卡牌从手牌使出放于备战区时，可使用1次。给对手的2只备战宝可梦身上，各放置1个伤害指示物。"
    }
  },
  "hilda": {
    "name": "斗子",
    "set": "CSV10.6C",
    "cardIndex": "085",
    "image": "./assets/cards/hilda.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.6C/085",
    "rawText": "选择自己牌库中的进化宝可梦和能量各1张，在给对手看过之后加入手牌。并重洗牌库。",
    "text": "选择自己牌库中的进化宝可梦和能量各1张，在给对手看过之后加入手牌。并重洗牌库。"
  },
  "neoUpper": {
    "name": "新冲天能量",
    "set": "CSVM2bC",
    "cardIndex": "033",
    "image": "./assets/cards/neoUpper.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2bC/033",
    "rawText": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n如果被附着于【2阶进化】宝可梦身上的话，则被视作2个所有属性的能量。",
    "text": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n如果被附着于【2阶进化】宝可梦身上的话，则被视作2个所有属性的能量。"
  },
  "luminous": {
    "name": "夜光能量",
    "set": "CSVM2bC",
    "cardIndex": "034",
    "image": "./assets/cards/luminous.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2bC/034",
    "rawText": "只要这张卡牌，被附着于宝可梦身上，就被视作1个所有属性的能量。\n\n如果身上附着了这张卡牌的宝可梦，身上还附着了除这张卡牌以外的特殊能量的话，则这张卡牌被视作1个【无】能量。",
    "text": "只要这张卡牌，被附着于宝可梦身上，就被视作1个所有属性的能量。\n\n如果身上附着了这张卡牌的宝可梦，身上还附着了除这张卡牌以外的特殊能量的话，则这张卡牌被视作1个【无】能量。"
  },
  "ralts": {
    "name": "拉鲁拉丝",
    "set": "CSV2C",
    "cardIndex": "053",
    "image": "./assets/cards/ralts.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV2C/053",
    "rawText": "【超】【无】 精神射击 30\n\n\n",
    "hp": 70,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神射击",
        "cost": "PC",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      }
    ],
    "ability": null
  },
  "kirlia": {
    "name": "奇鲁莉安",
    "set": "CSV2C",
    "cardIndex": "054",
    "image": "./assets/cards/kirlia.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV2C/054",
    "rawText": "【超】【无】 魔法射击 30\n\n\n【超】【超】【无】 精神强念 60+\n追加造成对手战斗宝可梦身上附着的能量数量×20伤害。\n\n",
    "hp": 90,
    "type": "P",
    "stage": 1,
    "from": "拉鲁拉丝",
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "魔法射击",
        "cost": "PC",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      },
      {
        "name": "精神强念",
        "cost": "PPC",
        "damageText": "60+",
        "damageBase": 60,
        "text": "追加造成对手战斗宝可梦身上附着的能量数量×20伤害。"
      }
    ],
    "ability": null
  },
  "gardevoir": {
    "name": "沙奈朵ex",
    "set": "CSV2C",
    "cardIndex": "055",
    "image": "./assets/cards/gardevoir.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV2C/055",
    "rawText": "特性: 精神拥抱\n在自己的回合可以使用任意次。选择自己弃牌区中的1张「基本【超】能量」，附着于自己的【超】宝可梦身上。然后，在被附着的宝可梦身上放置2个伤害指示物。（对会被【昏厥】的宝可梦，无法使用这个特性。）\n\n【超】【超】【无】 奇迹之力 190\n将这只宝可梦的特殊状态，全部恢复。\n\n",
    "hp": 310,
    "type": "P",
    "stage": 2,
    "from": "奇鲁莉安",
    "retreat": 2,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "奇迹之力",
        "cost": "PPC",
        "damageText": "190",
        "damageBase": 190,
        "text": "将这只宝可梦的特殊状态，全部恢复。"
      }
    ],
    "ability": {
      "name": "精神拥抱",
      "text": "在自己的回合可以使用任意次。选择自己弃牌区中的1张「基本【超】能量」，附着于自己的【超】宝可梦身上。然后，在被附着的宝可梦身上放置2个伤害指示物。（对会被【昏厥】的宝可梦，无法使用这个特性。）"
    }
  },
  "gardevoirL1": {
    "name": "沙奈朵ex",
    "set": "CSVL1C",
    "cardIndex": "026",
    "image": "./assets/cards/gardevoirL1.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVL1C/026",
    "rawText": "特性: 精神拥抱\n在自己的回合可以使用任意次。选择自己弃牌区中的1张「基本【超】能量」，附着于自己的【超】宝可梦身上。然后，在被附着的宝可梦身上放置2个伤害指示物。（对会被【昏厥】的宝可梦，无法使用这个特性。）\n\n【超】【超】【无】 奇迹之力 190\n将这只宝可梦的特殊状态，全部恢复。\n\n",
    "hp": 310,
    "type": "P",
    "stage": 2,
    "from": "奇鲁莉安",
    "retreat": 2,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "奇迹之力",
        "cost": "PPC",
        "damageText": "190",
        "damageBase": 190,
        "text": "将这只宝可梦的特殊状态，全部恢复。"
      }
    ],
    "ability": {
      "name": "精神拥抱",
      "text": "在自己的回合可以使用任意次。选择自己弃牌区中的1张「基本【超】能量」，附着于自己的【超】宝可梦身上。然后，在被附着的宝可梦身上放置2个伤害指示物。（对会被【昏厥】的宝可梦，无法使用这个特性。）"
    }
  },
  "screamTail": {
    "name": "吼叫尾",
    "set": "CSVL2C",
    "cardIndex": "104",
    "image": "./assets/cards/screamTail.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVL2C/104",
    "rawText": "【超】 巴掌 30\n\n\n【超】【无】 凶暴吼叫 \n给对手的1只宝可梦，造成这只宝可梦身上放置的伤害指示物数量×20伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 90,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "巴掌",
        "cost": "P",
        "damageText": "30",
        "damageBase": 30,
        "text": ""
      },
      {
        "name": "凶暴吼叫",
        "cost": "PC",
        "damageText": "",
        "damageBase": null,
        "text": "给对手的1只宝可梦，造成这只宝可梦身上放置的伤害指示物数量×20伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": null
  },
  "munkidoriCBB6": {
    "name": "愿增猿",
    "set": "CBB6C",
    "cardIndex": "2701",
    "image": "./assets/cards/munkidoriCBB6.png",
    "sourceUrl": "https://tcg.mik.moe/card/CBB6C/2701",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "frillish": {
    "name": "轻飘飘",
    "set": "CSV10.6C",
    "cardIndex": "041",
    "image": "./assets/cards/frillish.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.6C/041",
    "rawText": "【超】 大海之影 20\n在下一个对手的回合，对手无法从手牌使出物品。\n\n",
    "hp": 80,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "大海之影",
        "cost": "P",
        "damageText": "20",
        "damageBase": 20,
        "text": "在下一个对手的回合，对手无法从手牌使出物品。"
      }
    ],
    "ability": null
  },
  "jellicent": {
    "name": "胖嘟嘟ex",
    "set": "CSV10.6C",
    "cardIndex": "042",
    "image": "./assets/cards/jellicent.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10.6C/042",
    "rawText": "特性: 海之咒术\n只要这只宝可梦在战斗场上，对手无法从手牌使出「物品」，也无法使出「宝可梦道具」放于宝可梦身上。\n\n【超】【无】 力量压制 80+\n如果身上附着的能量比使用这个招式所需能量多2个的话，则追加造成80伤害。\n\n",
    "hp": 270,
    "type": "P",
    "stage": 1,
    "from": "轻飘飘",
    "retreat": 3,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "力量压制",
        "cost": "PC",
        "damageText": "80+",
        "damageBase": 80,
        "text": "如果身上附着的能量比使用这个招式所需能量多2个的话，则追加造成80伤害。"
      }
    ],
    "ability": {
      "name": "海之咒术",
      "text": "只要这只宝可梦在战斗场上，对手无法从手牌使出「物品」，也无法使出「宝可梦道具」放于宝可梦身上。"
    }
  },
  "nDarumaka": {
    "name": "N的火红不倒翁",
    "set": "CSV10C",
    "cardIndex": "040",
    "image": "./assets/cards/nDarumaka.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/040",
    "rawText": "【无】【无】 滚动冲撞 20\n\n\n【火】【火】【无】 火焰 50\n\n\n",
    "hp": 80,
    "type": "R",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "滚动冲撞",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      },
      {
        "name": "火焰",
        "cost": "RRC",
        "damageText": "50",
        "damageBase": 50,
        "text": ""
      }
    ],
    "ability": null
  },
  "nDarmanitan": {
    "name": "N的达摩狒狒",
    "set": "CSV10C",
    "cardIndex": "041",
    "image": "./assets/cards/nDarmanitan.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/041",
    "rawText": "【无】【无】 复燃 30×\n造成对手弃牌区中基本能量张数×30伤害。\n\n【火】【火】【无】 焚身加农炮 90\n将这只宝可梦身上附着的能量全部放于弃牌区，给对手的1只备战宝可梦也造成90伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 140,
    "type": "R",
    "stage": 1,
    "from": "N的火红不倒翁",
    "retreat": 3,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "复燃",
        "cost": "CC",
        "damageText": "30×",
        "damageBase": 30,
        "text": "造成对手弃牌区中基本能量张数×30伤害。"
      },
      {
        "name": "焚身加农炮",
        "cost": "RRC",
        "damageText": "90",
        "damageBase": 90,
        "text": "将这只宝可梦身上附着的能量全部放于弃牌区，给对手的1只备战宝可梦也造成90伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": null
  },
  "nZorua": {
    "name": "N的索罗亚",
    "set": "CSV10C",
    "cardIndex": "144",
    "image": "./assets/cards/nZorua.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/144",
    "rawText": "【恶】 抓 20\n\n\n",
    "hp": 70,
    "type": "D",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "抓",
        "cost": "D",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "nZoroark": {
    "name": "N的索罗亚克ex",
    "set": "CSV10C",
    "cardIndex": "145",
    "image": "./assets/cards/nZoroark.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/145",
    "rawText": "特性: 交易\n在自己的回合，如果将自己的1张手牌放于弃牌区的话，则可以使用1次。从自己牌库上方抽取2张卡牌。\n\n【恶】【恶】 暗夜王牌 \n选择自己备战区中的「N的宝可梦」所拥有的1个招式，作为这个招式使用。\n\n",
    "hp": 280,
    "type": "D",
    "stage": 1,
    "from": "N的索罗亚",
    "retreat": 2,
    "weak": "G",
    "resist": null,
    "attacks": [
      {
        "name": "暗夜王牌",
        "cost": "DD",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己备战区中的「N的宝可梦」所拥有的1个招式，作为这个招式使用。"
      }
    ],
    "ability": {
      "name": "交易",
      "text": "在自己的回合，如果将自己的1张手牌放于弃牌区的话，则可以使用1次。从自己牌库上方抽取2张卡牌。"
    }
  },
  "nReshiram": {
    "name": "N的莱希拉姆",
    "set": "CSV10C",
    "cardIndex": "166",
    "image": "./assets/cards/nReshiram.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/166",
    "rawText": "【火】【雷】 力量愤怒 20×\n造成这只宝可梦身上放置的伤害指示物数量×20伤害。\n\n【火】【火】【雷】【无】 纯真火焰 170\n\n\n",
    "hp": 130,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "力量愤怒",
        "cost": "RL",
        "damageText": "20×",
        "damageBase": 20,
        "text": "造成这只宝可梦身上放置的伤害指示物数量×20伤害。"
      },
      {
        "name": "纯真火焰",
        "cost": "RRLC",
        "damageText": "170",
        "damageBase": 170,
        "text": ""
      }
    ],
    "ability": null
  },
  "munkidori95": {
    "name": "愿增猿",
    "set": "CSV9.5C",
    "cardIndex": "082",
    "image": "./assets/cards/munkidori95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/082",
    "rawText": "特性: 亢奋脑力\n如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。\n\n【超】【无】 精神幻觉 60\n令对手的战斗宝可梦陷入【混乱】状态。\n\n",
    "hp": 110,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "精神幻觉",
        "cost": "PC",
        "damageText": "60",
        "damageBase": 60,
        "text": "令对手的战斗宝可梦陷入【混乱】状态。"
      }
    ],
    "ability": {
      "name": "亢奋脑力",
      "text": "如果这只宝可梦身上附着了【恶】能量的话，则在自己的回合可以使用1次。选择自己场上1只宝可梦身上放置的最多3个伤害指示物，转放于对手场上1只宝可梦身上。"
    }
  },
  "nPP": {
    "name": "N的PP提升剂",
    "set": "CSV10C",
    "cardIndex": "190",
    "image": "./assets/cards/nPP.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/190",
    "rawText": "选择自己弃牌区中的1张基本能量，附着于备战区中的「N的宝可梦」身上。",
    "text": "选择自己弃牌区中的1张基本能量，附着于备战区中的「N的宝可梦」身上。"
  },
  "nCastle": {
    "name": "N的城堡",
    "set": "CSV10C",
    "cardIndex": "215",
    "image": "./assets/cards/nCastle.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV10C/215",
    "rawText": "将双方场上所有「N的宝可梦」【撤退】所需能量全部消除。",
    "text": "将双方场上所有「N的宝可梦」【撤退】所需能量全部消除。"
  },
  "cilan": {
    "name": "席蓝",
    "set": "CSV9C",
    "cardIndex": "198",
    "image": "./assets/cards/cilan.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/198",
    "rawText": "选择自己牌库中最多3张「宝可梦【ex】」，在给对手看过之后，加入手牌。并重洗牌库。",
    "text": "选择自己牌库中最多3张「宝可梦【ex】」，在给对手看过之后，加入手牌。并重洗牌库。"
  },
  "palPad": {
    "name": "朋友手册",
    "set": "CSV1C",
    "cardIndex": "111",
    "image": "./assets/cards/palPad.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV1C/111",
    "rawText": "选择自己弃牌区中最多2张支援者，在给对手看过之后，放回牌库并重洗牌库。",
    "text": "选择自己弃牌区中最多2张支援者，在给对手看过之后，放回牌库并重洗牌库。"
  },
  "defiance": {
    "name": "不服输头带",
    "set": "CSV1C",
    "cardIndex": "117",
    "image": "./assets/cards/defiance.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV1C/117",
    "rawText": "如果自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多的话，则身上放有这张卡牌的宝可梦所使用的招式，给对手的战斗宝可梦造成的伤害「+30」。",
    "text": "如果自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多的话，则身上放有这张卡牌的宝可梦所使用的招式，给对手的战斗宝可梦造成的伤害「+30」。"
  },
  "hourglass": {
    "name": "力之沙漏",
    "set": "CSV8C",
    "cardIndex": "188",
    "image": "./assets/cards/hourglass.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/188",
    "rawText": "在自己的回合结束时，如果身上放有这张卡牌的宝可梦在战斗场上的话，则可选择自己弃牌区中的1张基本能量，附着于那只宝可梦身上。",
    "text": "在自己的回合结束时，如果身上放有这张卡牌的宝可梦在战斗场上的话，则可选择自己弃牌区中的1张基本能量，附着于那只宝可梦身上。"
  },
  "reversal": {
    "name": "逆转能量",
    "set": "CSV2C",
    "cardIndex": "128",
    "image": "./assets/cards/reversal.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV2C/128",
    "rawText": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n如果自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多的话，则这张卡牌，只要被附着于进化宝可梦身上（除「拥有规则的宝可梦」外），就被视作3个所有属性的能量。",
    "text": "只要这张卡牌，被附着于宝可梦身上，就被视作1个【无】能量。\n\n如果自己的剩余奖赏卡张数，比对手的剩余奖赏卡张数多的话，则这张卡牌，只要被附着于进化宝可梦身上（除「拥有规则的宝可梦」外），就被视作3个所有属性的能量。"
  },
  "switch": {
    "name": "宝可梦交替",
    "set": "CSVM1aC",
    "cardIndex": "017",
    "image": "./assets/cards/switch.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/017",
    "rawText": "将自己的战斗宝可梦与备战宝可梦互换。",
    "text": "将自己的战斗宝可梦与备战宝可梦互换。"
  },
  "energyRetrieval": {
    "name": "能量回收",
    "set": "CSVM2cC",
    "cardIndex": "010",
    "image": "./assets/cards/energyRetrieval.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM2cC/010",
    "rawText": "选择自己弃牌区中最多2张基本能量，在给对手看过之后，加入手牌。",
    "text": "选择自己弃牌区中最多2张基本能量，在给对手看过之后，加入手牌。"
  },
  "research": {
    "name": "博士的研究",
    "set": "CSVM1aC",
    "cardIndex": "026",
    "image": "./assets/cards/research.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVM1aC/026",
    "rawText": "将自己的手牌全部放于弃牌区，从牌库上方抽取7张卡牌。",
    "text": "将自己的手牌全部放于弃牌区，从牌库上方抽取7张卡牌。"
  },
  "ogerpon": {
    "name": "厄诡椪 碧草面具ex",
    "set": "CSV8C",
    "cardIndex": "028",
    "image": "./assets/cards/ogerpon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/028",
    "rawText": "特性: 碧草之舞\n在自己的回合可以使用1次。选择自己手牌中的1张「基本【草】能量」，附着于这只宝可梦身上。然后，从自己牌库上方抽取1张卡牌。\n\n【草】【草】【草】 万叶阵雨 30+\n追加造成双方战斗宝可梦身上附着的能量数量×30伤害。\n\n",
    "hp": 210,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "万叶阵雨",
        "cost": "GGG",
        "damageText": "30+",
        "damageBase": 30,
        "text": "追加造成双方战斗宝可梦身上附着的能量数量×30伤害。"
      }
    ],
    "ability": {
      "name": "碧草之舞",
      "text": "在自己的回合可以使用1次。选择自己手牌中的1张「基本【草】能量」，附着于这只宝可梦身上。然后，从自己牌库上方抽取1张卡牌。"
    }
  },
  "ogerpon95": {
    "name": "厄诡椪 碧草面具ex",
    "set": "CSV9.5C",
    "cardIndex": "021",
    "image": "./assets/cards/ogerpon95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/021",
    "rawText": "特性: 碧草之舞\n在自己的回合可以使用1次。选择自己手牌中的1张「基本【草】能量」，附着于这只宝可梦身上。然后，从自己牌库上方抽取1张卡牌。\n\n【草】【草】【草】 万叶阵雨 30+\n追加造成双方战斗宝可梦身上附着的能量数量×30伤害。\n\n",
    "hp": 210,
    "type": "G",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "万叶阵雨",
        "cost": "GGG",
        "damageText": "30+",
        "damageBase": 30,
        "text": "追加造成双方战斗宝可梦身上附着的能量数量×30伤害。"
      }
    ],
    "ability": {
      "name": "碧草之舞",
      "text": "在自己的回合可以使用1次。选择自己手牌中的1张「基本【草】能量」，附着于这只宝可梦身上。然后，从自己牌库上方抽取1张卡牌。"
    }
  },
  "mewPromo": {
    "name": "梦幻ex",
    "set": "SVP",
    "cardIndex": "003",
    "image": "./assets/cards/mewPromo.png",
    "sourceUrl": "https://tcg.mik.moe/card/SVP/003",
    "rawText": "特性: 再起动\n在自己的回合可以使用1次。从牌库上方抽取卡牌，直到自己的手牌变为3张为止。\n\n【无】【无】【无】 基因侵入 \n选择对手战斗宝可梦所拥有的1个招式，作为这个招式使用。\n\n",
    "hp": 180,
    "type": "P",
    "stage": 0,
    "from": null,
    "retreat": 0,
    "weak": "D",
    "resist": "F",
    "attacks": [
      {
        "name": "基因侵入",
        "cost": "CCC",
        "damageText": "",
        "damageBase": null,
        "text": "选择对手战斗宝可梦所拥有的1个招式，作为这个招式使用。"
      }
    ],
    "ability": {
      "name": "再起动",
      "text": "在自己的回合可以使用1次。从牌库上方抽取卡牌，直到自己的手牌变为3张为止。"
    }
  },
  "slitherWing": {
    "name": "爬地翅",
    "set": "CSV6C",
    "cardIndex": "082",
    "image": "./assets/cards/slitherWing.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV6C/082",
    "rawText": "【斗】 踏平 \n将对手牌库上方1张卡牌放于弃牌区。\n\n【斗】【斗】 烫伤怒涛 120\n给这只宝可梦也造成90伤害。令对手的战斗宝可梦陷入【灼伤】状态。\n\n",
    "hp": 140,
    "type": "F",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": "P",
    "resist": null,
    "attacks": [
      {
        "name": "踏平",
        "cost": "F",
        "damageText": "",
        "damageBase": null,
        "text": "将对手牌库上方1张卡牌放于弃牌区。"
      },
      {
        "name": "烫伤怒涛",
        "cost": "FF",
        "damageText": "120",
        "damageBase": 120,
        "text": "给这只宝可梦也造成90伤害。令对手的战斗宝可梦陷入【灼伤】状态。"
      }
    ],
    "ability": null
  },
  "ragingBolt95": {
    "name": "猛雷鼓ex",
    "set": "CSV9.5C",
    "cardIndex": "138",
    "image": "./assets/cards/ragingBolt95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/138",
    "rawText": "【无】 飞溅咆哮 \n将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。\n\n【雷】【斗】 极雷轰 70×\n将自己场上宝可梦身上附着的任意数量的基本能量放于弃牌区，造成其张数×70伤害。\n\n",
    "hp": 240,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "飞溅咆哮",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。"
      },
      {
        "name": "极雷轰",
        "cost": "LF",
        "damageText": "70×",
        "damageBase": 70,
        "text": "将自己场上宝可梦身上附着的任意数量的基本能量放于弃牌区，造成其张数×70伤害。"
      }
    ],
    "ability": null
  },
  "ragingBolt": {
    "name": "猛雷鼓ex",
    "set": "CSV7C",
    "cardIndex": "154",
    "image": "./assets/cards/ragingBolt.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV7C/154",
    "rawText": "【无】 飞溅咆哮 \n将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。\n\n【雷】【斗】 极雷轰 70×\n将自己场上宝可梦身上附着的任意数量的基本能量放于弃牌区，造成其张数×70伤害。\n\n",
    "hp": 240,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "飞溅咆哮",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。"
      },
      {
        "name": "极雷轰",
        "cost": "LF",
        "damageText": "70×",
        "damageBase": 70,
        "text": "将自己场上宝可梦身上附着的任意数量的基本能量放于弃牌区，造成其张数×70伤害。"
      }
    ],
    "ability": null
  },
  "ragingBoltPlain": {
    "name": "猛雷鼓",
    "set": "CSV8C",
    "cardIndex": "161",
    "image": "./assets/cards/ragingBoltPlain.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/161",
    "rawText": "【雷】【斗】 落雷风暴 \n给对手的1只宝可梦，造成这只宝可梦身上附着的能量数量×30伤害。[备战宝可梦不计算弱点、抗性。]\n\n【雷】【斗】【无】 龙之头击 130\n\n\n",
    "hp": 130,
    "type": "N",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": null,
    "resist": null,
    "attacks": [
      {
        "name": "落雷风暴",
        "cost": "LF",
        "damageText": "",
        "damageBase": null,
        "text": "给对手的1只宝可梦，造成这只宝可梦身上附着的能量数量×30伤害。[备战宝可梦不计算弱点、抗性。]"
      },
      {
        "name": "龙之头击",
        "cost": "LFC",
        "damageText": "130",
        "damageBase": 130,
        "text": ""
      }
    ],
    "ability": null
  },
  "squawkabilly": {
    "name": "怒鹦哥ex",
    "set": "CSV2C",
    "cardIndex": "105",
    "image": "./assets/cards/squawkabilly.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV2C/105",
    "rawText": "特性: 英武重抽\n只有在最初的自己的回合可以使用1次。将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。在这个回合，如果已经使用了其他的「英武重抽」的话，则无法使用这个特性。\n\n【无】 鼓足干劲 20\n选择自己弃牌区中最多2张基本能量，附着于1只备战宝可梦身上。\n\n",
    "hp": 160,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "鼓足干劲",
        "cost": "C",
        "damageText": "20",
        "damageBase": 20,
        "text": "选择自己弃牌区中最多2张基本能量，附着于1只备战宝可梦身上。"
      }
    ],
    "ability": {
      "name": "英武重抽",
      "text": "只有在最初的自己的回合可以使用1次。将自己的手牌全部放于弃牌区，从牌库上方抽取6张卡牌。在这个回合，如果已经使用了其他的「英武重抽」的话，则无法使用这个特性。"
    }
  },
  "ditto": {
    "name": "百变怪",
    "set": "151C",
    "cardIndex": "132",
    "image": "./assets/cards/ditto.png",
    "sourceUrl": "https://tcg.mik.moe/card/151C/132",
    "rawText": "特性: 变身启动\n如果这只宝可梦在战斗场上的话，则仅在最初的自己的回合可以使用1次。选择自己牌库中的1张【基础】宝可梦（除「百变怪」外）。然后，将这只宝可梦，以及放于其身上的所有卡牌放于弃牌区，将被选择的宝可梦放于这只宝可梦原先的位置。并重洗牌库。\n\n【无】 粘粑粑 10\n\n\n",
    "hp": 60,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "粘粑粑",
        "cost": "C",
        "damageText": "10",
        "damageBase": 10,
        "text": ""
      }
    ],
    "ability": {
      "name": "变身启动",
      "text": "如果这只宝可梦在战斗场上的话，则仅在最初的自己的回合可以使用1次。选择自己牌库中的1张【基础】宝可梦（除「百变怪」外）。然后，将这只宝可梦，以及放于其身上的所有卡牌放于弃牌区，将被选择的宝可梦放于这只宝可梦原先的位置。并重洗牌库。"
    }
  },
  "bloodmoon95": {
    "name": "月月熊 赫月ex",
    "set": "CSV9.5C",
    "cardIndex": "154",
    "image": "./assets/cards/bloodmoon95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/154",
    "rawText": "特性: 老练招式\n这只宝可梦使用「血月」所需能量会减少与对手已经获得的奖赏卡张数相同数量的【无】能量。\n\n【无】【无】【无】【无】【无】 血月 240\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 260,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 3,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "血月",
        "cost": "CCCCC",
        "damageText": "240",
        "damageBase": 240,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": {
      "name": "老练招式",
      "text": "这只宝可梦使用「血月」所需能量会减少与对手已经获得的奖赏卡张数相同数量的【无】能量。"
    }
  },
  "hoothoot": {
    "name": "咕咕",
    "set": "CSV9C",
    "cardIndex": "154",
    "image": "./assets/cards/hoothoot.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/154",
    "rawText": "【无】 三刺击 10×\n抛掷3次硬币，造成正面次数×10伤害。\n\n",
    "hp": 70,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "三刺击",
        "cost": "C",
        "damageText": "10×",
        "damageBase": 10,
        "text": "抛掷3次硬币，造成正面次数×10伤害。"
      }
    ],
    "ability": null
  },
  "fanRotom": {
    "name": "旋转洛托姆",
    "set": "CSV9C",
    "cardIndex": "161",
    "image": "./assets/cards/fanRotom.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/161",
    "rawText": "特性: 风扇呼唤\n只有在最初的自己的回合可以使用1次。选择自己牌库中，最多3张HP在「100」及以下的【无】宝可梦，在给对手看过之后，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「风扇呼唤」的话，则无法使用这个特性。\n\n【无】 突击登陆 70\n如果场上没有竞技场的话，则这个招式失败。\n\n",
    "hp": 70,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "突击登陆",
        "cost": "C",
        "damageText": "70",
        "damageBase": 70,
        "text": "如果场上没有竞技场的话，则这个招式失败。"
      }
    ],
    "ability": {
      "name": "风扇呼唤",
      "text": "只有在最初的自己的回合可以使用1次。选择自己牌库中，最多3张HP在「100」及以下的【无】宝可梦，在给对手看过之后，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「风扇呼唤」的话，则无法使用这个特性。"
    }
  },
  "fanRotom95": {
    "name": "旋转洛托姆",
    "set": "CSV9.5C",
    "cardIndex": "148",
    "image": "./assets/cards/fanRotom95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/148",
    "rawText": "特性: 风扇呼唤\n只有在最初的自己的回合可以使用1次。选择自己牌库中，最多3张HP在「100」及以下的【无】宝可梦，在给对手看过之后，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「风扇呼唤」的话，则无法使用这个特性。\n\n【无】 突击登陆 70\n如果场上没有竞技场的话，则这个招式失败。\n\n",
    "hp": 70,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "突击登陆",
        "cost": "C",
        "damageText": "70",
        "damageBase": 70,
        "text": "如果场上没有竞技场的话，则这个招式失败。"
      }
    ],
    "ability": {
      "name": "风扇呼唤",
      "text": "只有在最初的自己的回合可以使用1次。选择自己牌库中，最多3张HP在「100」及以下的【无】宝可梦，在给对手看过之后，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「风扇呼唤」的话，则无法使用这个特性。"
    }
  },
  "hoothoot95": {
    "name": "咕咕",
    "set": "CSV9.5C",
    "cardIndex": "141",
    "image": "./assets/cards/hoothoot95.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/141",
    "rawText": "特性: 不眠\n这只宝可梦不会陷入【睡眠】状态。\n\n【无】【无】 撞击 20\n\n\n",
    "hp": 80,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "撞击",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": {
      "name": "不眠",
      "text": "这只宝可梦不会陷入【睡眠】状态。"
    }
  },
  "noctowl": {
    "name": "猫头夜鹰",
    "set": "CSV9C",
    "cardIndex": "155",
    "image": "./assets/cards/noctowl.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9C/155",
    "rawText": "特性: 寻找宝石\n在自己的回合，当将这张卡牌从手牌使出并进行进化时，如果自己场上有「太晶」宝可梦的话，则可以使用1次。选择自己牌库中最多2张训练家，在给对手看过之后，加入手牌。并重洗牌库。\n\n【无】【无】 高速之翼 60\n\n\n",
    "hp": 100,
    "type": "C",
    "stage": 1,
    "from": "咕咕",
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "高速之翼",
        "cost": "CC",
        "damageText": "60",
        "damageBase": 60,
        "text": ""
      }
    ],
    "ability": {
      "name": "寻找宝石",
      "text": "在自己的回合，当将这张卡牌从手牌使出并进行进化时，如果自己场上有「太晶」宝可梦的话，则可以使用1次。选择自己牌库中最多2张训练家，在给对手看过之后，加入手牌。并重洗牌库。"
    }
  },
  "sada": {
    "name": "奥琳博士的气魄",
    "set": "CSV9.5C",
    "cardIndex": "187",
    "image": "./assets/cards/sada.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/187",
    "rawText": "选择自己最多2只「古代」宝可梦，各附着1张弃牌区中的基本能量。然后，从自己牌库上方抽取3张卡牌。",
    "text": "选择自己最多2只「古代」宝可梦，各附着1张弃牌区中的基本能量。然后，从自己牌库上方抽取3张卡牌。"
  },
  "areaZero": {
    "name": "零之大空洞",
    "set": "CSV9.5C",
    "cardIndex": "203",
    "image": "./assets/cards/areaZero.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/203",
    "rawText": "自己场上有「太晶」宝可梦的玩家，可以放于备战区的宝可梦数量变为8只。\n\n（当这张卡牌被放于弃牌区，或者自己场上没有「太晶」宝可梦时，将备战宝可梦放于弃牌区，直到备战宝可梦的数量变为5只为止。双方都要将备战宝可梦放于弃牌区的话，则由这张卡牌的持有者开始执行。）",
    "text": "自己场上有「太晶」宝可梦的玩家，可以放于备战区的宝可梦数量变为8只。\n\n（当这张卡牌被放于弃牌区，或者自己场上没有「太晶」宝可梦时，将备战宝可梦放于弃牌区，直到备战宝可梦的数量变为5只为止。双方都要将备战宝可梦放于弃牌区的话，则由这张卡牌的持有者开始执行。）"
  },
  "energySwitch": {
    "name": "能量转移",
    "set": "CSVH5C",
    "cardIndex": "035",
    "image": "./assets/cards/energySwitch.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSVH5C/035",
    "rawText": "选择自己场上宝可梦身上附着的1个基本能量，转附于自己其他宝可梦身上。",
    "text": "选择自己场上宝可梦身上附着的1个基本能量，转附于自己其他宝可梦身上。"
  },
  "leafeon": {
    "name": "叶伊布ex",
    "set": "CSV9.5C",
    "cardIndex": "006",
    "image": "./assets/cards/leafeon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/006",
    "rawText": "【草】【无】 绿叶风暴 60×\n造成对手所有宝可梦身上附着的能量数量×60伤害。\n\n【草】【火】【水】 苔纹玛瑙 230\n将自己所有备战宝可梦的HP，各回复「100」。\n\n",
    "hp": 270,
    "type": "G",
    "stage": 1,
    "from": "伊布",
    "retreat": 2,
    "weak": "R",
    "resist": null,
    "attacks": [
      {
        "name": "绿叶风暴",
        "cost": "GC",
        "damageText": "60×",
        "damageBase": 60,
        "text": "造成对手所有宝可梦身上附着的能量数量×60伤害。"
      },
      {
        "name": "苔纹玛瑙",
        "cost": "GRW",
        "damageText": "230",
        "damageBase": 230,
        "text": "将自己所有备战宝可梦的HP，各回复「100」。"
      }
    ],
    "ability": null
  },
  "flareon": {
    "name": "火伊布ex",
    "set": "CSV9.5C",
    "cardIndex": "023",
    "image": "./assets/cards/flareon.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/023",
    "rawText": "【火】【无】 燃烧充能 130\n选择自己牌库中最多2张基本能量，附着于自己的1只宝可梦身上。并重洗牌库。\n\n【火】【水】【雷】 红玉髓 280\n在下一个自己的回合，这只宝可梦无法使用招式。\n\n",
    "hp": 270,
    "type": "R",
    "stage": 1,
    "from": "伊布",
    "retreat": 2,
    "weak": "W",
    "resist": null,
    "attacks": [
      {
        "name": "燃烧充能",
        "cost": "RC",
        "damageText": "130",
        "damageBase": 130,
        "text": "选择自己牌库中最多2张基本能量，附着于自己的1只宝可梦身上。并重洗牌库。"
      },
      {
        "name": "红玉髓",
        "cost": "RWL",
        "damageText": "280",
        "damageBase": 280,
        "text": "在下一个自己的回合，这只宝可梦无法使用招式。"
      }
    ],
    "ability": null
  },
  "wellspring": {
    "name": "厄诡椪 水井面具ex",
    "set": "CSV8C",
    "cardIndex": "067",
    "image": "./assets/cards/wellspring.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/067",
    "rawText": "【无】 啜泣 20\n在下一个对手的回合，受到这个招式影响的宝可梦，无法撤退。\n\n【水】【无】【无】 激流水泵 100\n若希望，可选择这只宝可梦身上附着的3个能量，放回牌库并重洗牌库。在这种情况下，给对手的1只备战宝可梦，也造成120伤害。[备战宝可梦不计算弱点、抗性。]\n\n",
    "hp": 210,
    "type": "W",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": null,
    "attacks": [
      {
        "name": "啜泣",
        "cost": "C",
        "damageText": "20",
        "damageBase": 20,
        "text": "在下一个对手的回合，受到这个招式影响的宝可梦，无法撤退。"
      },
      {
        "name": "激流水泵",
        "cost": "WCC",
        "damageText": "100",
        "damageBase": 100,
        "text": "若希望，可选择这只宝可梦身上附着的3个能量，放回牌库并重洗牌库。在这种情况下，给对手的1只备战宝可梦，也造成120伤害。[备战宝可梦不计算弱点、抗性。]"
      }
    ],
    "ability": null
  },
  "pidgey151": {
    "name": "波波",
    "set": "151C",
    "cardIndex": "016",
    "image": "./assets/cards/pidgey151.png",
    "sourceUrl": "https://tcg.mik.moe/card/151C/016",
    "rawText": "【无】 呼朋引伴 \n选择自己牌库中最多2张【基础】宝可梦，放于备战区。并重洗牌库。\n\n【无】【无】 撞击 20\n\n\n",
    "hp": 50,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "呼朋引伴",
        "cost": "C",
        "damageText": "",
        "damageBase": null,
        "text": "选择自己牌库中最多2张【基础】宝可梦，放于备战区。并重洗牌库。"
      },
      {
        "name": "撞击",
        "cost": "CC",
        "damageText": "20",
        "damageBase": 20,
        "text": ""
      }
    ],
    "ability": null
  },
  "terapagos": {
    "name": "太乐巴戈斯ex",
    "set": "CSV9.5C",
    "cardIndex": "156",
    "image": "./assets/cards/terapagos.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/156",
    "rawText": "【无】【无】 同盟打击 30×\n这个招式，在后攻玩家的最初回合无法使用。造成自己备战宝可梦数量×30伤害。\n\n【草】【水】【雷】 皇冠蛋白石 180\n在下一个对手的回合，这只宝可梦不会受到【基础】宝可梦（除【无】宝可梦外）的招式的伤害。\n\n",
    "hp": 230,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 2,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "同盟打击",
        "cost": "CC",
        "damageText": "30×",
        "damageBase": 30,
        "text": "这个招式，在后攻玩家的最初回合无法使用。造成自己备战宝可梦数量×30伤害。"
      },
      {
        "name": "皇冠蛋白石",
        "cost": "GWL",
        "damageText": "180",
        "damageBase": 180,
        "text": "在下一个对手的回合，这只宝可梦不会受到【基础】宝可梦（除【无】宝可梦外）的招式的伤害。"
      }
    ],
    "ability": null
  },
  "eevee": {
    "name": "伊布",
    "set": "CSV9.5C",
    "cardIndex": "139",
    "image": "./assets/cards/eevee.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/139",
    "rawText": "特性: 突进进化\n只要这只宝可梦，在战斗场上，则即使是最初的自己的回合，以及刚被放出的回合也可进行进化。\n\n【无】【无】 突击 30\n给这只宝可梦也造成10伤害。\n\n",
    "hp": 50,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "突击",
        "cost": "CC",
        "damageText": "30",
        "damageBase": 30,
        "text": "给这只宝可梦也造成10伤害。"
      }
    ],
    "ability": {
      "name": "突进进化",
      "text": "只要这只宝可梦，在战斗场上，则即使是最初的自己的回合，以及刚被放出的回合也可进行进化。"
    }
  },
  "eeveeEx": {
    "name": "伊布ex",
    "set": "CSV9.5C",
    "cardIndex": "140",
    "image": "./assets/cards/eeveeEx.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/140",
    "rawText": "特性: 虹色因子\n这只宝可梦，可以从手牌中使出从「伊布」进化而来的「宝可梦【ex】」，放于这只宝可梦身上进行进化。（在自己最初的回合，以及刚出场的回合无法进化。）\n\n【火】【水】【雷】 石英闪耀 200\n\n\n",
    "hp": 200,
    "type": "C",
    "stage": 0,
    "from": null,
    "retreat": 1,
    "weak": "F",
    "resist": null,
    "attacks": [
      {
        "name": "石英闪耀",
        "cost": "RWL",
        "damageText": "200",
        "damageBase": 200,
        "text": ""
      }
    ],
    "ability": {
      "name": "虹色因子",
      "text": "这只宝可梦，可以从手牌中使出从「伊布」进化而来的「宝可梦【ex】」，放于这只宝可梦身上进行进化。（在自己最初的回合，以及刚出场的回合无法进化。）"
    }
  },
  "pidgeot4": {
    "name": "大比鸟ex",
    "set": "CSV4C",
    "cardIndex": "101",
    "image": "./assets/cards/pidgeot4.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV4C/101",
    "rawText": "特性: 音速搜索\n在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「音速搜索」的话，则无法使用这个特性。\n\n【无】【无】 狂风呼啸 120\n若希望，可将场上的竞技场放于弃牌区。\n\n",
    "hp": 280,
    "type": "C",
    "stage": 2,
    "from": "比比鸟",
    "retreat": 0,
    "weak": "L",
    "resist": "F",
    "attacks": [
      {
        "name": "狂风呼啸",
        "cost": "CC",
        "damageText": "120",
        "damageBase": 120,
        "text": "若希望，可将场上的竞技场放于弃牌区。"
      }
    ],
    "ability": {
      "name": "音速搜索",
      "text": "在自己的回合可以使用1次。选择自己牌库中任意1张卡牌，加入手牌。并重洗牌库。在这个回合，如果已经使用了其他的「音速搜索」的话，则无法使用这个特性。"
    }
  },
  "briar": {
    "name": "白蕾雅",
    "set": "CSV9.5C",
    "cardIndex": "197",
    "image": "./assets/cards/briar.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/197",
    "rawText": "这张卡牌，只有在对手的剩余奖赏卡张数为2张时才可使用。\n\n在这个回合，如果因为自己「太晶」宝可梦所使用的招式的伤害，而导致对手战斗宝可梦【昏厥】了的话，则多拿取1张奖赏卡。",
    "text": "这张卡牌，只有在对手的剩余奖赏卡张数为2张时才可使用。\n\n在这个回合，如果因为自己「太晶」宝可梦所使用的招式的伤害，而导致对手战斗宝可梦【昏厥】了的话，则多拿取1张奖赏卡。"
  },
  "gravityMountain": {
    "name": "重力山",
    "set": "CSV8C",
    "cardIndex": "261",
    "image": "./assets/cards/gravityMountain.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV8C/261",
    "rawText": "双方场上的所有【2阶进化】宝可梦的最大HP，各「-30」。",
    "text": "双方场上的所有【2阶进化】宝可梦的最大HP，各「-30」。"
  },
  "glassTrumpet": {
    "name": "玻璃喇叭",
    "set": "CSV9.5C",
    "cardIndex": "160",
    "image": "./assets/cards/glassTrumpet.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/160",
    "rawText": "这张卡牌，只有在自己场上有「太晶」宝可梦时才可使用。\n\n选择自己备战区中最多2只【无】宝可梦，各附着1张弃牌区中的基本能量。",
    "text": "这张卡牌，只有在自己场上有「太晶」宝可梦时才可使用。\n\n选择自己备战区中最多2只【无】宝可梦，各附着1张弃牌区中的基本能量。"
  },
  "sparklingCrystal": {
    "name": "璀璨结晶",
    "set": "CSV9.5C",
    "cardIndex": "172",
    "image": "./assets/cards/sparklingCrystal.png",
    "sourceUrl": "https://tcg.mik.moe/card/CSV9.5C/172",
    "rawText": "身上放有这张卡牌的「太晶」宝可梦使用招式时，使用那个招式所需能量，减少1个。（减少的可以是任意属性的能量。）",
    "text": "身上放有这张卡牌的「太晶」宝可梦使用招式时，使用那个招式所需能量，减少1个。（减少的可以是任意属性的能量。）"
  }
};
