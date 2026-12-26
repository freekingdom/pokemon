# Stage7 · AutoDL 训练手册

## 推荐新路线：冻结主干 Teacher BC 预热 56 张新卡 → 局部温和解冻 → 带 CancelGuard 的 Stage7 PPO

直接从零初始化的 56 张新卡跳过 BC 开 100 万步 PPO 容易造成老 11 套卡组灾难性遗忘。推荐使用内置的两阶段预热流程（[stage7_bc_warmup.py](file:///Users/wangmenglian/Desktop/pokemon-duel/training/stage7_bc_warmup.py)）：

1. **采样（默认 640 局升级版 Teacher，严格每套牌 50/50 先后手与座位均衡）**：自动把数据集落盘到 `$WARMUP_OUT/dataset.pt`，每轮 epoch 自动保存 `resume_state.pt`，支持 `bash stage7.sh warmup-resume` 断点续训不重采。
2. **Phase 1（冻结主干 + 锁定老 183 张卡，默认 4 epoch，`lr 1e-3 → 2e-4`）**：仅训练 56 张新卡的 `card_embedding` 新行和 25 列 `card_rules_encoder` 新增效果列；每步优化后强制还原老卡与主干切片，保证**老 11 套卡组 0.0 比特级零漂移**，产出 `phase1-frozen-best.pt`。
3. **Phase 2（局部低学习率解冻 + KL 锚定，默认 1 epoch，`UNFREEZE_SCOPE=partial`，`lr 2e-5 → 5e-6`，`anchor_kl_coef=0.25`）**：继续冻结整个状态编码器（`entity_blocks`、`board_proj`、`bag_proj`、`critic`）与老 183 张卡，仅温和微调 `cand_proj` / `cand_cross` / `actor` 与 56 张新卡（可选 `UNFREEZE_SCOPE=full` 全网解冻，或 `UNFREEZE_EPOCHS=0` 纯零漂移模式），产出 `best.pt`。
4. **Stage 7 PPO（自动开启 `CancelGuard`，首轮默认 `TOTAL_STEPS=500000`、`lr 1.5e-5 → 5e-6`）**：先跑 50 万步看 ~5 次定期评测确认老 11 套稳住且新 8 套上涨，再 `bash stage7.sh resume --total-steps 3000000` 续训。`stage7.sh pack` 会一并打包 `self_play_pool/anchor.pt`，下载后可直接本地复测。

```bash
# 1. 预检 + 端到端短训冒烟
bash stage7.sh warmup-check
bash stage7.sh warmup-smoke

# 2. 方式 A：先跑 BC 预热（中断可用 warmup-resume 续训），评测验收后再开 PPO
nohup bash stage7.sh warmup > ../stage7-warmup.log 2>&1 < /dev/null &
# 预热完直接用 stage7.sh eval 验收（已原生支持 BC 权重）：
CKPT=../stage7-bc-warmup/best.pt RUN_DIR=../stage7-bc-warmup bash stage7.sh eval
# 验收通过后开首轮 50 万步带 CancelGuard 的 Stage 7 PPO：
INIT=../stage7-bc-warmup/best.pt RUN_DIR=../stage7-run-v2 \
  nohup bash stage7.sh train --lr 1.5e-5 --lr-end 5e-6 --total-steps 500000 > ../stage7-train-v2.log 2>&1 < /dev/null &
# 确认趋势稳健后追加到 300 万步：
RUN_DIR=../stage7-run-v2 nohup bash stage7.sh resume --total-steps 3000000 >> ../stage7-train-v2.log 2>&1 < /dev/null &

# 3. 方式 B：一步连跑「BC 预热（自动支持断点恢复）→ 首轮 50 万步带 CancelGuard 的 PPO」
RUN_DIR=../stage7-run-v2 nohup bash stage7.sh full > ../stage7-full.log 2>&1 < /dev/null &
```

常用环境变量：`WARMUP_DIR`（默认 `../stage7-bc-warmup`）、`WARMUP_GAMES`（默认 `640`）、`FREEZE_EPOCHS`（默认 `4`）、`UNFREEZE_EPOCHS`（默认 `1`）、`UNFREEZE_SCOPE`（默认 `partial`，可选 `full`）、`TOTAL_STEPS`（默认 `500000`）、`PPO_LR`（默认 `1.5e-5`）、`PPO_LR_END`（默认 `5e-6`）。

## 已有 U165 权重时使用防循环修复版

上传 `pokemon-stage7-guard.tar.gz` 到 `/root/autodl-tmp`。解压到同级新目录，直接读取原有 `stage7-run/latest.pt`。不需要重新训练或运行旧的恢复脚本。

```bash
cd /root/autodl-tmp
tar -xzf pokemon-stage7-guard.tar.gz
cd pokemon-stage7-guard
ENVS=20 nohup bash stage7.sh eval --full --learners preset-eevee-box preset-joltik preset-gardevoir --opponents u1300 init teacher --repeats 3 > ../stage7-guard-eval.log 2>&1 < /dev/null &
```

`tail -f ../stage7-guard-eval.log` 查看进展。每个 evaluated 条目带有 cancelGuard 统计，games 是触发局数，decisions 是应用保护的决策次数，retreat 是涉及撤退的决策次数，policyLoops 是我方循环截断局数。每项统计会按对手重新计算。加 `--no-cancel-guard` 可按原方案对照。已有报告里的 latest.pt 也能用，缺少对手池时仅在随包 U1361 的权重摘要完全匹配时加载。独立评测把结果写入新的 independent 子目录，禁止同时使用相同的输出目录。

在相同可见局面连续回滚时，记录每种动作的实际取消次数。同一种动作取消 3 次后，若有认输之外的其他选择，则在本次主动作决策中暂时排除该动作。连续取消达到 5 次时，暂时排除该局面取消过的所有动作，防止在多张卡之间切换。阈值按默认第 8 次访问时截断设置。回合改变或完成操作后重新计数。候选重新排序或同名手牌更换编号不会绕过保护。不删除取消、返回、支付选项，不改变引擎规则。仍保留步数、回合和重复局面的安全上限。

新建 Stage7 训练自动启用保护，只作用于学习方，模型采样与 PPO 更新共用相同的动作掩码，定期评测采用同一保护。配置保存代码指纹，断点恢复保留原训练方案。因此旧断点的 `resume` 继续使用旧逻辑。若要用旧权重开始修复版训练，请用 `INIT` 指定权重并设置新的 `RUN_DIR`，这种方式会重建优化器和对手池。只测试修复效果时直接执行上面的 eval 即可。

## 首次启动（全新训练）

上传 `pokemon-stage7.tar.gz` 到 AutoDL 的 `/root/autodl-tmp/`。使用之前运行 Stage6 的 Python 环境，推荐 Node.js 22.13 以上、带 CUDA 的 PyTorch 2.2 以上及 NumPy 1.26。无需下载卡图、BC 数据或旧的自博弈池。解压到独立目录，保留原有 Stage6 数据。

```bash
cd /root/autodl-tmp
tar -xzf pokemon-stage7.tar.gz
cd pokemon-stage7
bash stage7.sh check
bash stage7.sh smoke
```

检查结果应包含 `"device": "cuda"`、`"cardVocabulary": 240`、`"newCards": 56`、`"missing": []`、`"initWeightsValidated": true`。240 含一个空位。短训使用两个环境，跑到至少 128 个学习方决策后结束并重新加载断点，目录为 `../stage7-smoke.随机后缀/run`，与正式目录分开。若缺少 Python 库，先激活原训练环境。缺少 NumPy 时可在该环境执行 `python -m pip install 'numpy>=1.26,<2'`。不要在可用的 CUDA 环境里重装 Torch。

启动首轮正式训练，持续写入日志。

```bash
cd /root/autodl-tmp/pokemon-stage7
nohup bash stage7.sh train > ../stage7-train.log 2>&1 < /dev/null &
echo $!
tail -f ../stage7-train.log
```

用 Ctrl+C 退出日志查看。另一个终端可执行以下命令（无需 GPU）。

```bash
cd /root/autodl-tmp/pokemon-stage7
bash stage7.sh status
```

默认并行环境 20 个，PyTorch 线程 4 个，教师最多 8 个进程。若 CPU 核数或内存有限，可在首次启动时改用 `ENVS=8 nohup bash stage7.sh train > ../stage7-train.log 2>&1 < /dev/null &`。运行中不能同时再启动另一个写入相同目录的任务。训练需要实例保持运行，单纯断开终端不影响 nohup 任务。初次采样和定期评测期间可能几分钟才有新日志。看到所有对手的 evaluated 条目且状态达到目标，表示本轮结束。

## 断点恢复

输出目录是 `/root/autodl-tmp/stage7-run/`。保留整个目录以及解压出的项目。确认原进程已经退出，并且有 `latest.pt` 后执行以下命令。

```bash
cd /root/autodl-tmp/pokemon-stage7
nohup bash stage7.sh resume >> ../stage7-train.log 2>&1 < /dev/null &
tail -f ../stage7-train.log
```

恢复会使用原配置、累计步数、优化器、随机状态和冻结对手池。需要降低并行度时，在 nohup 前加 `ENVS_OVERRIDE=8`。若第一次更新还没产生断点，可指定全新的目录，如 `RUN_DIR=/root/autodl-tmp/stage7-run-b bash stage7.sh train`，此后 status、resume、eval 和 pack 也要使用同一 RUN_DIR。

不要用 Stage6 的 latest.pt 执行 resume。首轮从迁移后的 U1361 参数开始，优化器和计数器重新初始化。每次更新完成原子保存 latest.pt。每 25 次更新和训练终点另存 checkpoints/步数.pt。1,000,000 是目标学习方决策数，采样会等并行对局结束，实际步数会略多。中途停止只保留最后完整更新。如果在最终评测期间中断，权重已保存，直接用 eval 补评。达到目标后追加到 150 万总步数可使用 `bash stage7.sh resume --total-steps 1500000`，学习率保持原计划的终值。调整采样、奖励或重新安排学习率时应使用不同的 RUN_DIR，并通过 INIT 指向上轮的兼容权重，创建新的训练阶段。

## 评测与导出

训练每 25 次更新及完成时，固定 19 套己方牌组各选一个对手牌组，交叉双方座位和先手权。每个策略对手 76 局，三个策略共 228 局。u1300 是迁移后的 U1300，init 是本次启动时的权重（默认 U1361），teacher 是规则教师。旧模型的新增卡参数还未训练。定期评测供观察趋势，每个对阵仅 4 局，不能据此认定克制或直接替换正式模型。它与 Stage6 的 11×11 汇总口径不同。

完成后可在同一目录先针对弱项跑独立评测。默认使用不同于定期评测的固定种子，可通过 --seed 修改。指定 CKPT 可评测某个历史检查点。

```bash
bash stage7.sh eval --learners preset-eevee-box preset-joltik preset-gardevoir --repeats 5
bash stage7.sh pack
```

结果在 `stage7-run/independent/`。需要更可靠的全对阵验证时，可选择 `bash stage7.sh eval --full --opponents u1300 init`，默认 19×19×4×2 共 2,888 局，耗时更长。加 --full 后可以同时用 --learners 只跑指定的行。验证其他权重时用相同种子、牌组、并行度和对手。建议额外使用新的种子复核选出的候选权重。

下载 `/root/autodl-tmp/stage7-run-reports-时间.tar.gz`，包含最新模型、牌表、规则目录快照、训练指标、逐局记录和评测。报告包不含历史快照和自博弈池，不能单独用于断点恢复。关闭或释放实例前如需以后恢复，另行备份整个 stage7-run 及原项目目录。

## 训练配方与自定义牌组

编辑 `training/configs/stage7.json` 及 `training/configs/stage7-decks.json` 后先 check，再新建运行。resume 从检查点读取已冻结的配置及牌表，修改本地牌表不会改变已有运行。

- 初始学习率 3e-5，线性降至 1e-5。保持实体注意力 128 维、4 头、2 层。沿用胜负奖励和循环惩罚，诊断不改变奖励。
- 学习方每 100 局随机打乱组别，50 局从 11 套原预设等概率抽，另给伊布 Box 10 局、电电虫 9 局、沙奈朵 6 局，25 局抽自定义构筑。整数权重总计 100。专项为额外份额。原预设默认不作随机替换。
- 约 55% 对历史池、25% 对迁移后的 U1300、20% 对教师。配置中的 80% self_play 包含固定对手，固定对手占其中 31.25%。池每 10 次更新加入一个快照，累计最多 16 个模型。初始阶段历史池只有起点模型。
- 镜像率 20%。非镜像时按 25% 概率从不同的自定义构筑选对手，其余从不同的原预设选。训练使用低位种子区间，评测使用高位区间。
- 8 套新卡构筑为训练用起始牌表，已验证 60 张合法性，尚无实战强度保证。自定义 JSON 是数组，元素包含唯一 id、name、正数 weight 和 list。list 是卡牌英文 key 到张数的映射。可复制已有条目并修改。可通过 stage7.deck_file 指向其他文件，支持单份对象和带 decks 列表的导出文件。只训练部分新卡时可明确设置 require_all_new 为 false。保留的牌组必须合法。
- 默认全覆盖检查按 Stage6 冻结词表的差集计算。加入新卡时要先更新引擎、牌表与本轮参考权重。迁移工具只支持 v8 同架构、旧卡规则特征不变、牌池严格扩充。卡牌按 key、规则投影按效果名对齐，新增 ID 和新增效果列从零起步，共享原有静态特征。对旧卡表向量和 132 个旧牌局决策执行对照。需要本地重建时，在原项目里使用原始 Stage6 权重，将下面的输出指定为尚不存在的文件。已打包两份权重，不需要在 AutoDL 重做。

```bash
python -m training.stage7_migrate models/008192284.pt models/stage7-u1361.pt
python -m training.stage7_migrate models/ppo-stage6-all11-u1300-best.pt models/stage7-u1300.pt
```

后续扩容可用 --source-catalog 指向前一轮输出的 catalog.json 迁移上一轮 PPO 权重。再从 Stage6 原 U1300 迁移对照权重，调整配置引用，新开运行。发生旧规则、编码结构或架构不兼容时工具会停止，不能跳过校验。

## 日志说明

- metrics.jsonl 的 stage7 字段按每次更新汇总组别、对手、牌组和新卡接触情况。status 按整个运行累加。inDeck、seenInHand、used 是学习方含该卡、决策时看见过该手牌、完成相关操作的对局数。使用统计包括出牌、攻击、主动特性、上场进化和附能，不能囊括所有被动效果。
- episodes.jsonl 记录每局的能量去向、进化卡名、攻击回合、充能后第一和第二个己方回合是否攻击。仅统计存在的后续回合。energyEvents 按动作结算后仍在场的能量变化计数。extraEnergyAboveKO 仅统计引擎提供明确弃能伤害方案时，超过预计击倒所需的弃能数。它是排查线索，不等同于误操作。
- 本包只用于训练，不启动网页或替换正式模型。新牌网页对战仍保留 Stage6 兼容限制。待新模型评测通过后再接入。

## Stage 7.2：弱卡组定向 BC 撬锁 + 新卡加权续训（`stage7-phase2.json`）

在首轮 50 万步验证老 11 套稳固（`stage7-run-v2/latest.pt`）后，针对局部锁死的弱项卡组（如 `preset-joltik` 充能偏锁密勒顿）与训练局数不足的新卡组，可执行二阶段定向流程：

1. **定向 BC 撬锁（`nudge`）**：
   - 以 `NUDGE_INIT=../stage7-run-v2/latest.pt` 为起点，默认采集 `400` 局（`70%` 聚焦 `preset-joltik,s7-generator,s7-alakazam,s7-poison,s7-blissey,s7-ancient,s7-thorns`，严格 50/50 先后手与座位；`30%` 其余 12 套回放）。
   - 开启 `--replay-kl-only`：焦点卡组席位使用升级版 Teacher 监督 + KL 锚定（`anchor_kl=0.25`）；非焦点强卡席位**零 Teacher CE 拉扯**，仅施加 `replay_kl=1.0` 纯 KL 锚定到起点权重，同时保持状态编码器、Critic 与老 184 张卡嵌入完全冻结（`--freeze-epochs 0 --unfreeze-epochs 1 --unfreeze-scope partial`）。
2. **新卡加权 PPO（`training/configs/stage7-phase2.json`）**：
   - 将 `custom` 权重从 `25%` 提升至 `40%`（`balanced=38, preset-joltik=9, preset-eevee-box=8, preset-gardevoir=5`），`custom_opponent_ratio=0.35`，`opponent_mix` 调整为 `self_play=0.75 / teacher=0.25`，学习率 `1.2e-5 -> 4e-6`，`entropy_coef=0.012`，默认 `1,500,000` 步。

```bash
# 1. 自检定向撬锁与 Phase 2 配置
NUDGE_INIT=/root/autodl-tmp/stage7-run-v2/latest.pt bash stage7.sh nudge-check

# 2. 一键执行：定向 BC 撬锁 -> 150 万步 Stage 7.2 PPO（支持断点续跑）
NUDGE_INIT=/root/autodl-tmp/stage7-run-v2/latest.pt \
NUDGE_DIR=/root/autodl-tmp/stage7-bc-nudge \
PHASE2_DIR=/root/autodl-tmp/stage7-run-phase2 \
bash stage7.sh phase2
```
