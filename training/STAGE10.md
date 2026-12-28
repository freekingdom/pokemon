# Stage 10 增量迁移、双边评测和自博弈

在已有项目根目录运行。补丁不包含模型、训练集和账号数据。以下示例使用 AutoDL 上的旧权重路径，按实际文件调整。运行前请确认当前代码、权重和卡池版本一致。

## 当前卡池试跑

```bash
cd /root/autodl-tmp/pokemon-stage7-guard
export CKPT=/root/autodl-tmp/stage9-exit-r2/best.pt
export STAGE10_VALUE=/root/autodl-tmp/stage9-value-v3/best.pt
export STAGE10_DECKS=preset-dragapult,preset-selfdestruct-dragapult,preset-fire,preset-gardevoir,preset-froslass,preset-eevee-box

# 6 套 × 每套 2 个种子 × 交换座位 2 次，共 24 局
STAGE10_GAMES_PER_DECK=2 STAGE10_HORIZON=3 STAGE10_MAX_SIM_STEPS=72 \
  bash stage7.sh stage10-duel --opp-turn-horizon 2 --cancel-guard

# 双方都限定在上述 6 套中，采集 12 局并蒸馏 1 轮
export STAGE10_EXIT_DIR="/root/autodl-tmp/stage10-exit-$(date +%Y%m%d-%H%M%S)"
STAGE9_EXIT_GAMES=12 STAGE9_EXIT_WORKERS=2 STAGE9_EXIT_ENVS_PER_WORKER=2 \
  STAGE9_EXIT_EPOCHS=1 bash stage7.sh stage10-exit

# 复用同一批真实对局训练 V4
STAGE10_VALUE_POLICY="$CKPT" STAGE10_VALUE_WARM="$STAGE10_VALUE" \
  STAGE10_VALUE_EPOCHS=1 STAGE10_VALUE_DIR="$STAGE10_EXIT_DIR/v4" \
  bash stage7.sh stage10-value-v4 --load-dataset "$STAGE10_EXIT_DIR/value_dataset.pt"
```

试跑只验证流程。正式训练请使用新目录，按所需规模调整局数、轮数和并发。取消 STAGE10_DECKS 后使用全部已配置卡组。

## 评测与采样

- `stage10-duel` 默认镜像对局，同一种子固定发牌、卡组位置和先手，交换策略再打一局。只比较双方搜索，默认参数相同，示例只改变搜索回合数。看 `summary.json` 中的 `search.paired`、两边的搜索次数、失败分支和逐卡组结果。每套设 25 个种子时，6 套共 300 局。
- `stage10-ablate --opponent-search --paired-seats` 额外运行我方纯网络对照，两组对手都开启搜索。`--cancel-guard` 同时作用于双方。对手可单独指定 `--opponent-checkpoint` 和 `--opponent-value-checkpoint`。
- 比较 Python 搜索版本时，将可信且接口兼容的旧实现放在 `training/rl/is_mcts_old.py`，附加 `--opponent-search-module is_mcts_old`。双方共用当前 JS 引擎、暗表采样器和通信协议。报告保存双方模型、搜索模块及公共依赖的 SHA-256。
- `stage10-exit` 输出策略数据 `dataset.pt`、估值数据 `value_dataset.pt` 与训练结果。按整局划分训练集和验证集。查看 `manifest.json` 的 `dataset` 中的 `failedBranches`、`truncated`、`policyLoops` 和 `searchedSamplesPerHour`。双边采样增加每局样本，实际效率取决于机器和搜索预算。
- 直接调用 `python -m training.stage9_exit --both-sides-search` 时，`--decks` 只限制主方。加 `--restrict-both-sides` 限制双方，或用 `--opponent-decks` 指定独立对手卡组。复用已有数据时不再选择采集卡组。

## 扩卡与退环境

保持历史卡牌键、旧卡定义和特征编码兼容。退环境时修改训练牌表和允许列表，保留旧卡的编码位置。当前 239 张卡的源快照是 `training/compat/stage9-catalog.json`。新卡加入引擎后，在项目根目录运行以下命令，输出到独立目录。

```bash
dest=/root/autodl-tmp/stage10-expanded
mkdir -p "$dest"
bash stage7.sh stage10-migrate ../stage9-exit-r2/best.pt "$dest/policy.pt"
bash stage7.sh stage10-migrate ../stage9-value-v3/best.pt "$dest/value.pt"
bash stage7.sh stage10-migrate models/stage7-u1300.pt "$dest/u1300.pt"
bash stage7.sh stage10-migrate --snapshot-catalog "$dest/catalog.json"
```

如没有 models/stage7-u1300.pt，可从仓库的原始 Stage 6 参考权重直接迁移，以下命令替代上面的 U1300 迁移命令。

```bash
bash stage7.sh stage10-migrate models/ppo-stage6-all11-u1300-best.pt "$dest/u1300.pt" \
  --source-catalog training/compat/stage6-catalog.json
```

V4 权重也可作为价值网络迁移的输入。再次扩卡时用 `--source-catalog` 指定与源权重匹配的上一版快照。新权重用于初始化或推理，不带旧优化器状态。旧编码的训练数据需要重新采集。

每份权重旁的 `.pt.json` 记录旧卡表示、双精度参考输出和单精度实测差异。默认旧卡表示、双精度误差上限为 1e-6，单精度上限为 1e-5。使用 `--strict-fp32` 将单精度上限收紧到 1e-6。单精度矩阵扩宽后舍入可能变化。正式迁移请保留引擎局面验证，检查 `verified` 为 true。

使用新权重时更新 CKPT、STAGE10_VALUE、STAGE10_VALUE_POLICY、STAGE10_VALUE_WARM。复制原配置并将 `stage7.reference` 指向新 u1300.pt，更新预设牌组、权重和自定义牌表，设置 STAGE10_CFG 与 STAGE10_VALUE_CONFIG 指向新配置。若只替换部分牌组，也需保证配置中的所有牌组合法。

评测、自博弈和 V4 入口允许新增卡暂未入组。可在 JSON 配置顶层添加 `stage10_pool`。可选的 `legal_cards` 是完整白名单，`excluded_cards` 是禁用清单，`required_cards` 是要求至少在一个配置牌组中出现的清单，均为卡牌键数组。没有配置名单时不自动判断赛制或标记。原 Stage 7 PPO 保持原有检查。
