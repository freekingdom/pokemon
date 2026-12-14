# 第一阶段：祭典乐舞与赛富豪 PPO

这是一套从随机权重开始的专用策略模型，不加载千问权重，不调用 Ollama，不读写正式数据库。不随项目服务启动，也没有后台定时训练。当前只提供代码与测试，不附带已训练模型。

## 1. 安装隔离依赖

在项目根目录运行，需要现有 Node.js 和 Python 3.9及以上：

```sh
python3 -m venv .runtime/ppo-venv
.runtime/ppo-venv/bin/python -m pip install -r training/requirements.txt
```

依赖只用于离线 PPO，普通网页服务与无依赖 Python 环境桥接仍按原方式运行。训练配置在 `training/configs/stage1.json`，固定使用代码中内置的 `preset-festival` 和 `preset-gholdengo` 卡表，独立于管理员修改的预组卡与用户个人卡组。

## 2. 先检查，不开始训练

```sh
.runtime/ppo-venv/bin/python -m training.train_ppo --check
```

检查依赖、规则指纹、初始局面编码、网络维度和合法候选，并报告参数数量、Python 架构和MPS可用性。不会创建优化器、更新权重、创建训练目录或保存检查点。省略 `--train/--check` 会报参数错误，不会自行开始。

默认 CPU、2个计算线程、2个向量环境。若安装的是 Intel 架构 Python，M2机器上的MPS可能不可用，以检查结果为准；CPU仍可执行。可用时用 `--device mps` 显式选择MPS，或 `--device auto` 检测；未对所有设备组合做性能保证。

## 3. 自行决定何时启动训练

**下面的命令才会采集对局并更新模型参数：**

```sh
.runtime/ppo-venv/bin/python -m training.train_ppo --train --total-steps 300000 --output ../pokemon-training/stage1-effects-v5
```

不传 `--output` 时，在代码目录之外的 `../pokemon-training/<唯一运行编号>` 创建新目录。已有目录不会被新训练覆盖；恢复时也会核对运行编号。输出与应用的用户、卡组、对局数据库分开。

主要默认值：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `total_steps` | 300000 | 从开局累计到目标的学习方决策数，按完整对局收尾 |
| `envs` | 2 | 单进程Node向量环境数量，不是CPU工作进程数 |
| `threads` | 2 | PyTorch CPU计算线程 |
| `rollout_steps` | 1024 | 每轮至少采集的已结算、学习方选择数 |
| `max_steps` | 600 | 每局最多接受的引擎动作与效果选择数 |
| `max_turns` | 100 | 每局全局回合号上限 |
| `hidden` / `embedding` | 256 / 32 | 编码网络尺寸，实际参数数以检查输出为准 |
| `learning_rate` | 0.0003 | Adam学习率 |
| `gamma` | 1.0 | 不因一条战术需要更多目标子步骤而额外折扣 |
| `gae_lambda` | 0.95 | GAE在已结算引擎动作之间衰减，目标／资源子步骤不额外衰减 |
| `epochs` / `minibatch_size` | 4 / 64 | 每轮PPO更新次数与小批决策行预算，单个长动作允许超出预算 |
| `entropy_coef` | 0.01 | 合法动作内的探索奖励项 |
| `eval_every` | 10 | 每10次更新自动只读评测；设0可关闭 |
| `eval_games_per_case` | 5 | 自动评测每个分组的局数，每种选择模式80局，合计160局 |
| `loop_review_after` / `loop_stop_after` | 3 / 8 | 同回合相同决策局面重复次数：提示模型／结束循环采样 |
| `loop_penalty` / `loop_penalty_cap` | 0.02 / 0.25 | 重复无进展的基础扣分／每局累计上限 |
| `loop_failure_return` | -1.0 | 持续循环结束采样的训练反馈，与真实胜负分开 |
| `trace_top_k` | 5 | 每步评测保留概率最高的候选数；0表示全部合法候选 |

每次更新前收完整局，可能超出 `rollout_steps` 或指定总步数；不会把上一版权重采集的未完成轨迹直接接到新权重后继续用于同轮PPO。学习方轮换两套卡组、座位和先后攻，对手按完整8种组合的周期交替使用随机与规则策略。第一阶段尚未加入自我对战对手池。

## 4. 策略与合法性

网络输入是当前玩家视角的数值特征：自己的手牌与初始牌表、双方公开弃牌、按位置关联的宝可梦／道具／能量、实际HP／费用缺口、回合状态、已知牌顶、当前公开查看内容和正在选择的资源集合。对手隐藏牌身份、实际牌库顺序、奖赏身份、用户名、随机种子与原始日志文本不进入特征。准备阶段不利用对手隐藏摆放后的手牌数量推测布局。网络仍为前馈网络，v2增加最近12次自身动作／目标选择、来源卡与目标卡、取消／返回／完成结果，以及重复局面计数、距上次访问的步数、候选尝试与取消次数；没有循环神经网络或无限历史记忆。

卡牌使用可学习嵌入与结构化卡面属性；候选动作内容与局面一起进入共享评分网络，另有价值分支估计学习方长期收益。每个候选编号只作提交时映射，不把临时 `a0/o0` 当作固定战术类别；普通候选顺序改变时，评分随候选内容对应改变。候选批次按长度补齐并掩码，不截掉合法动作。

v3补齐决策信息：进化／神奇糖果和附能／道具候选附带所有合法目标的前后HP、特性可用性、实际能量缺口及伤害上限；根动作按所有目标的均值／最小值／最大值描述，目标子步骤保留该目标的精确事实。伤害使用引擎预览，备战伤害明确以换入为条件，弃能和投币伤害标记为上限，不假定未来抽牌、检索、登场附能或未知对手手牌。附能会扣除手牌弹药，气球会改变撤退费用，进化保留伤害与附着牌并按引擎解除状态。

价值网络也接收当前待结算动作类型、来源卡和之前已提交的可见资源／目标信息；根动作阶段清空这些待结算特征，避免上一张牌污染当前决策。公开的非卡牌模式选项使用稳定的标签编码，例如乌栗的换位／增伤不再变成相同的候选向量；临时ID和隐藏奖赏标签不用于编码。这些是信息和表示修复，不给进化、攻击或某个模式预设优先级。

v5 对「淘金潮」和「极雷轰」先选弃能数量，再按需选具体卡牌。每个数量都给出按当前局面计算的伤害、实际可扣 HP、目标剩余 HP、能否击倒和剩余可用能量。弃 0 张和全弃都只有一种集合。其他数量由模型逐张指定，选足自动提交。牌面允许取消或返回时仍可操作。仅在无取消、无返回、无隐藏或查看内容且只有一种合法单选或空选结果时跳过模型调用。自动提交保留引擎记录，不占 PPO 决策步数。

「老大的指令」、撤退和乌栗等动作提供公开的换位目标和换位后攻击信息。回收类动作展示弃牌区可用资源，弗图博士的剧本显示收回、丢弃和最后一只宝可梦离场的影响。支付、检索或回收基本能量时计算已选部分对手牌的净变化。战斗场的赛富豪 ex 能使用「淘金潮」时，还会显示以这些可见资源计算的伤害上限，不假设后续检索一定成功。

其他多选资源在Python适配器内逐张选择，网络可在满足数量／支付条件时选择完成；达到最大数量后仅提交网络刚选出的集合。撤退支付使用动态规划检查是否仍可完成合法的不可多付组合，支持多单位特殊能量；不能重复选同一张卡。允许时提供取消／返回。所有提交仍由Node规则引擎复核。

**掩码只约束合法性。** 不按规则策略筛掉“差动作”，不强制铺场、进化、附能、攻击、准备完成或结束回合；合法的认输和收回也提供给网络。模型的候选分数由训练学习，不调用回退策略给学习方选动作。随机／规则策略只作为对手与评测基线；两种基线不主动认输，随机基线对能量支付随机采样合法组合，不使用战术评分。

真实终局胜者+1、败者-1、平局0，普通操作为0。没有攻击、进化或铺场加分。熵项鼓励在合法选择中探索，不规定战术。双方分开处理，只有学习方动作进入其PPO轨迹；对手触发的学习方补位仍由学习网络选择。

无进展反馈沿用可见局面指纹。同一回合内按可见场面、手牌资源、使用限制、合法候选和已选集合识别相同决策局面，忽略临时编号、日志和隐藏牌。首次正常取消不扣分。在同一局面连续取消，第2次起依次扣0.02、0.04、0.06、最多0.08，即使换卡再取消也计入。完成操作或局面变化后重新计数。取消在引擎回滚时结算一次。其他往返（例如反复返回）从同一局面第3次访问起每次扣0.02。两类反馈共用每局0.25的上限。第8次访问停止本局采样，原因是 `policy_loop`，给训练器-1的明确失败反馈，bootstrap为0；环境本身仍为 `truncated=true`、`winner=null`、双方游戏奖励0。导致该循环的选择保留为失败反馈，未结算部分标记 `loop_interrupted`。不会自动换成攻击、铺场或结束回合，也不会删除合法取消、返回或收回候选。

外部步数／回合上限仍不作输赢标注，以学习方遮蔽视角的价值估计做bootstrap。若限制触发时引擎回滚未完成动作，按 `engineActionId` 丢弃该整个动作中学习方的子步骤，同时恢复进入该动作前的历史，避免把取消后的检索内容或已选资源带入回滚局面的价值估计。完整取消的动作保留，并明确标注 `cancelled`，不会当作出牌成功。`episodes.jsonl` 区分实际 `reward`、训练 `terminalLearningReward`、`appliedLoopPenalty`、`bootstrapValue` 和 `feedbackMode`。

v4把一次引擎动作及其后续资源与目标选择作为一组。模型仍按当前可见信息逐步选择，只有本方决策参与更新。组内不额外衰减，使用根动作开始时的估值计算共同策略优势。更新时将各步条件概率的对数差相加，对整条路径的概率比只裁剪一次。小批不拆分同一动作，价值损失和熵先在组内取平均。优势只按均方根缩放，避免减去负批次均值后把零反馈变成正反馈。

回滚不推进回报时间。取消路径的策略优势只包含本次无进展扣分，以及触发循环停止时的失败反馈。价值分支和此前已完成动作仍可看到后续回报。训练进度继续按已保留的学习方决策行数统计，`metrics.jsonl` 另有 `transactions` 和 `cancelledTransactions`。诊断见 [问题检查](PPO_DIAGNOSTICS.md)。

## 5. 输出、恢复与兼容性

运行目录包括：

```text
manifest.json          配置、规则／编码指纹和运行编号
latest.pt              最近完成更新的原子检查点
checkpoints/*.pt       按已结算学习步数保存的历史检查点
metrics.jsonl          PPO损失、熵、KL、梯度和进度
episodes.jsonl         每局卡组／座位／先攻／对手／种子／胜负／截断
evaluations/*.json     定期评测的汇总、分组与单局结果
evaluations/*.trace.jsonl 每步操作、动作概率、取消／完成结果与循环诊断
```

停止可以用 Ctrl+C。未完成采样批次不更新，最近完成的检查点保留；首次更新前中断时没有可恢复权重。恢复命令：

```sh
.runtime/ppo-venv/bin/python -m training.train_ppo --train --resume ../pokemon-training/stage1-effects-v5/latest.pt --total-steps 300000
```

总步数包含已有进度。恢复使用保存的配置，可覆盖总步数和设备，不同时接受新的 `--config`。检查点保存权重、优化器、CPU采样随机流、下一局编号与进度；仅在整批更新边界恢复，不尝试恢复半局。规则、卡表、训练协议、编码／选择器／网络代码不匹配会拒绝加载，需保留相应代码版本，不能强行把旧模型用于不同编码。

**v5 扩展了网络输入和动作表示，需要新建训练目录。** 只有指纹匹配的 v5 检查点可以续训。已知兼容的 v3、v4 检查点可用旧维度和旧选择方式只读评测，沿用当前评测统计与循环反馈。严格复现旧协议需使用对应版本的原代码。

### 训练时查看行为

每轮更新的终端输出和 `metrics.jsonl` 都有 `behavior`，统计这一批完整收集的对局，包括截断前已结算的动作。`episodes.jsonl` 保存逐局计数。评测在 `summary.behavior`、各对手和分组中提供同样的汇总。分母为零时比例为 `null`。所有统计只用于观察，不参与奖励和动作筛选。

| 字段 | 统计口径 |
| --- | --- |
| `mainEvolution` | 裹蜜虫和赛富豪 ex 分开统计。至少完成一次该进化的局数除以出现过合法进化机会的局数 |
| `damagingAttackRate` | 实际扣掉对方 HP 的攻击次数除以已结算攻击次数。仅含直接招式伤害，排除溢出、指示物和中毒 |
| `knockoutOpportunities`、`missedKnockouts`、`missedKnockoutRate` | 模型选择攻击、结束回合或认输时，如果当前已有不依赖随机判定的直接击倒招式，记一次机会。该次未击倒对方战斗宝可梦记一次错过。只看单次决策，不预测后续连击，不判定战术优劣 |
| `resourceAttacks`、`noEnergyAttacks`、`zeroSpentWithEnergy`、`spentEnergy` | 按数量弃能的已结算攻击次数、无能量可弃次数、有能量却弃 0 张的次数、累计弃能张数 |
| `attacksByCard` | 各攻击者的攻击次数、实际扣血、击倒数和扣血占比 `hpLossShare` |
| `repeatCancellationRate` | 同一局面连续取消中第 2 次及后续次数占全部取消的比例 |
| `prizeWinShare` | 拿完奖赏获胜的局数占全部胜局的比例 |
| `automaticChoices` | 唯一且必须提交的选择被自动处理的次数 |

在项目根目录另开终端查看最近一轮和后续更新。

```sh
tail -n 1 -f ../pokemon-training/stage1-effects-v5/metrics.jsonl
```

## 6. 独立评测

```sh
.runtime/ppo-venv/bin/python -m training.evaluate_ppo --checkpoint ../pokemon-training/stage1-effects-v5/latest.pt --games-per-case 25 --both-modes --output ../pokemon-training/stage1-effects-v5/eval-300k.json
```

总分组为：2套学习方卡组 × 2个座位 × 2种先攻归属 × 2种对手 = 16。每组25局，每种模式400局，双模式共800局。评测种子在独立于训练的32位种子区间中生成；同场景的随机／规则对手使用相同初始局面种子。

输出包括总结果、按对手结果和16种细分结果，以及完成／截断局数、完成局胜率、全部尝试胜率、完成局胜率的95% Wilson区间、平均步数与学习方认输次数。新增 `policyLoops`、`externalTruncations`、`cancellations` 和 `repeatCancellations`，循环截断不计为真实败局或平局，但计入全部尝试分母。数量很少的评测不能证明竞技水平。

定期评测和独立评测的 `--both-modes` 都使用相同开局种子分别跑概率采样和最高概率选择，输出文件分别加 `-sampled` 和 `-deterministic` 后缀。例如上述命令输出 `eval-300k-sampled.json`、`eval-300k-deterministic.json` 和两份对应的 `.trace.jsonl`。单模式独立评测默认按策略概率采样，`--deterministic` 改为最高概率选择，报告会注明。评测不创建优化器、不更新权重，并恢复调用前的训练采样随机流。输出文件已存在时拒绝覆盖。

单模式指定 `--output .../eval-300k.json` 时，同目录自动流式生成 `eval-300k.trace.jsonl`；也可用 `--trace-output` 指定新路径。未指定报告路径时，轨迹放在代码之外的 `../pokemon-training/evaluations/` 唯一文件。默认记录前5个合法候选的概率，`--trace-top-k 0` 记录全部合法候选；无论前几名是否包括所选动作，都会保留实际 `chosenProbability` 和合法认输候选的 `concedeProbability`。

轨迹按 `episodeId` 分局，含 `episode_start`、`policy_step`、`automatic_choice`、`opponent_step`、`engine_result`、`loop_stop`、`episode_end`。`policy_step` 保存玩家可见局面、实际选择、概率、熵、价值估计、近期动作及重复信息；用 `engineActionId` 关联后续引擎完成／取消／中断结果。多选过程的内部选择也记录。对手步骤只保留动作类型和公开场面，不导出其隐藏手牌或检索选项。轨迹用于排查模型行为，不能把取消、中断或低质量决策直接当成专家训练示范。

v4轨迹记录取消时的 `cancelStreak` 和 `cancelPenalty`，保留所选候选的 `ruleFacts` 和效果阶段的 `pendingAction`，用于核对模型收到的事实与待结算上下文，不保存未公开对手资源。

可显式使用 `--untrained` 评测随机初始化网络以检查接线；这不产生训练权重，不代表已学习的策略。网页已提供独立的 PPO 模型选项，使用 `training.ppo_inference` 只读推理进程；千问与规则策略仍可单独选择。PPO 网页对局目前限定双方使用祭典乐舞或赛富豪的标准卡表，部署配置见[项目说明](../README.md#ppo-网页人机对战)。

## Fallback 行为克隆与 PPO 初始化

行为克隆采集双方 Fallback 的动作、目标和资源选择，按整局划分训练集与验证集。示范只使用行动方可见信息；截断对局可保留动作示范，但不以未知结果训练价值头。以下命令需主动执行，检查模式不会采集训练数据或创建优化器：

```bash
.runtime/ppo-venv/bin/python -m training.bc_ppo --check
.runtime/ppo-venv/bin/python -m training.bc_ppo \
  --train --games 300 --epochs 12 \
  --output ../pokemon-training/bc-run
```

`best.pt` 按验证集交叉熵选择，`latest.pt` 保存最后一轮。先使用独立种子和两种选择模式评测，再决定是否继续 PPO。初始化新 PPO 运行使用 `--init-weights`，只加载模型参数，不恢复行为克隆的优化器和训练进度：

```bash
.runtime/ppo-venv/bin/python -m training.train_ppo \
  --train --init-weights ../pokemon-training/bc-run/best.pt \
  --total-steps 300000 --output ../pokemon-training/bc-ppo-run
.runtime/ppo-venv/bin/python -m training.evaluate_ppo \
  --checkpoint ../pokemon-training/bc-ppo-run/latest.pt \
  --both-modes --seed 20261216 --games-per-case 10 \
  --output ../pokemon-training/bc-ppo-run/eval-seed-20261216.json
```

使用新输出目录保留既有模型；继续同一 PPO 运行使用 `--resume`。`--cancel-credit joint` 和 `--cancel-credit cancel_only` 可用于新运行的取消信用分配对照，默认配置选择后者，正常完成动作仍按事务联合更新。KL 诊断同时记录触发早停的小批次，以及正常动作、取消步骤和取消前缀的概率变化。

## 7. 测试

```sh
.runtime/ppo-venv/bin/python -B -m unittest discover -s tests -p 'test_training*.py'
npm test
```

优化器测试仅使用合成数值样本；真实引擎测试使用冻结／未训练网络采样和评测，并核对权重未变化。包括合法支付的穷举对照、隐藏信息不影响编码、候选排列对应性、回报符号、截断bootstrap／回滚排除、规则指纹检查、检查点与随机流恢复、以及检查命令不创建优化器。测试不会启动正式对局训练任务。

循环回归另覆盖首次取消免费、取消／返回持续循环的有限停止、循环反馈不被回滚过滤丢失、普通截断历史恢复、动作概率与实际分布一致、轨迹隐藏信息隔离和排他写入。

v3回归覆盖进化预览与真实规则结算一致、备战攻击条件、神奇糖果跨阶段目标、附能扣除手牌弹药、隐藏区禁止枚举、模式选项区分、价值网络的待结算上下文，以及取消零收益与多子步骤回报不被稀释。真实对局样本只用于冻结检查，不进入优化器。
